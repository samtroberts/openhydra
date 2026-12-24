//! Swarm event loop — runs on a background tokio task.
//!
//! Receives commands from the Python thread via mpsc and drives the
//! libp2p swarm. Results are sent back via oneshot channels.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

use futures::StreamExt;
use libp2p::request_response;
use libp2p::swarm::SwarmEvent;
use libp2p::{kad, Multiaddr, PeerId};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, error, info, trace, warn};

use crate::behaviour::{OpenHydraBehaviour, OpenHydraBehaviourEvent};

/// Private swarms' protocol, the node's side ([`crate::swarm_proto`]).
#[path = "event_loop_swarm.rs"]
mod swarm_ops;
pub use swarm_ops::{SwarmLookup, SwarmSource, SWARM_FALLBACK_PEERS};
use crate::dht;
use crate::proxy::{self, ProxyRequest, ProxyResponse};
use crate::registry_proto::{RegistryQuery, RegistryReply};
use crate::routing_cache;
use crate::types::{
    DiscoveredPeer, KnownProvider, NatInfo, NetCounters, PeerRecord, PeerStatus, StatusSnapshot,
};

// ── Fix 2: Transport classification ────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransportType {
    QuicDirect,
    TcpDirect,
    TcpRelay,
}

fn classify_transport(addr_str: &str) -> TransportType {
    if addr_str.contains("p2p-circuit") {
        return TransportType::TcpRelay;
    }
    // A genuine *direct* connection always carries a transport layer (`/tcp/` or
    // `/udp/`). A bare `/p2p/<peer>` address (no transport, no circuit) is how a
    // *relayed* inbound connection is frequently represented on the LISTENER side
    // — libp2p's `send_back_addr` there is just the source peer id. Classifying
    // that as `TcpDirect` inflated a provider's `direct_conns`, so C-N1 could
    // close a real relay believing a direct path existed. Without a transport
    // component we cannot prove the connection is direct → treat it as relay (the
    // conservative, and in practice correct, verdict). Live-caught 2026-07-12.
    let has_transport = addr_str.contains("/tcp/") || addr_str.contains("/udp/");
    if !has_transport {
        return TransportType::TcpRelay;
    }
    if addr_str.contains("/quic") {
        return TransportType::QuicDirect;
    }
    TransportType::TcpDirect
}

/// F-3: name the connection tier of an established connection for per-tier
/// success metrics. Maps (transport, address-family) to one of the ladder
/// rungs from WS-F's adaptive connection ladder so we can see which rung
/// actually carries traffic (direct-v6 preferred → relay last resort).
fn connection_tier(transport: TransportType, is_ipv6: bool) -> &'static str {
    match transport {
        TransportType::TcpRelay => "relay",
        TransportType::QuicDirect => if is_ipv6 { "direct_quic_v6" } else { "direct_quic_v4" },
        TransportType::TcpDirect => if is_ipv6 { "direct_tcp_v6" } else { "direct_tcp_v4" },
    }
}

/// F-3: all tier names, in ladder-preference order. Used so the metrics dict
/// always reports every tier (0 if never used), making success *rates*
/// computable without guessing which keys exist.
const CONNECTION_TIERS: [&str; 5] = [
    "direct_tcp_v6", "direct_quic_v6", "direct_tcp_v4", "direct_quic_v4", "relay",
];

#[derive(Debug, Default)]
struct PeerConnectionInfo {
    quic_direct_v4: u32,
    quic_direct_v6: u32,
    tcp_direct: u32,
    tcp_relay: u32,
    /// C-N1: ConnectionIds of the *relayed* (circuit) connections to this peer.
    /// `request_response::send_request` dispatches via `NotifyHandler::Any`, so
    /// while a peer has both a direct and a relay connection the chosen path is
    /// arbitrary and throughput silently caps at relay speed. Tracking the relay
    /// ids lets a *stabilized* direct path close them precisely (see the
    /// `relay_close_deadline` grace window) so only the fast path remains.
    relay_conn_ids: Vec<libp2p::swarm::ConnectionId>,
    /// v6-pref (C-N1 follow-on): ConnectionIds of the *v4* QUIC direct connections
    /// to this peer. Same problem as the relay case one rung up — with both a v4
    /// and a v6 QUIC direct, `NotifyHandler::Any` keeps dispatching over the
    /// (churn-prone, NAT-port-translated) v4 path instead of the stabler v6.
    /// Tracking the v4 ids lets a *stabilized* v6 direct retire them (see
    /// `v4_close_deadline`) so traffic settles on v6.
    quic_v4_conn_ids: Vec<libp2p::swarm::ConnectionId>,
    /// The remote IP of each *direct* connection to this peer, as we observed it (not what the peer
    /// advertises): which network it really sits on, for choosing independent audit partners.
    direct_ips: HashMap<libp2p::swarm::ConnectionId, String>,
}

/// Whether a new connection's remote IP goes in the peer's `direct_ips`: a direct connection's, and
/// also one to an OpenHydra relay's own address that is counted as relayed (`reclassified`): the
/// address is still the server's own, and without it the app couldn't place its bootstraps (live
/// test 7 Dec, D4). A real relay circuit's is never recorded: its address is the relay's, not the
/// peer's.
fn records_direct_ip(transport: TransportType, reclassified: bool) -> bool {
    transport != TransportType::TcpRelay || reclassified
}

impl PeerConnectionInfo {
    fn has_direct(&self) -> bool {
        self.quic_direct_v4 > 0 || self.quic_direct_v6 > 0 || self.tcp_direct > 0
    }

    fn direct_count(&self) -> u32 {
        self.quic_direct_v4 + self.quic_direct_v6 + self.tcp_direct
    }
}

/// How requests to a peer with these connections travel now: `direct` when it has a direct
/// connection (a request goes on one whenever there is one), `relayed` when it has only relayed
/// ones, `None` when it has none.
fn path_now(info: Option<&PeerConnectionInfo>) -> Option<&'static str> {
    let info = info?;
    if info.direct_count() > 0 {
        Some("direct")
    } else if info.tcp_relay > 0 {
        Some("relayed")
    } else {
        None
    }
}

/// C-N1: whether a peer with this connection mix should arm the relay-close
/// grace window — it has both a direct path and at least one relay connection,
/// so once the direct path proves stable the relay is redundant overhead.
fn should_arm_relay_close(info: &PeerConnectionInfo) -> bool {
    info.has_direct() && !info.relay_conn_ids.is_empty()
}

/// v6-first upgrade gate (2026-07-12): whether to (still) pursue a v6 QUIC
/// hole-punch to this peer. The goal is a *v6* QUIC direct — its firewall punch
/// has no NAT port translation, so it is far more stable than a v4 CGNAT hole.
/// We are "done" only once we already hold a v6 QUIC direct; a v4 QUIC direct is
/// NOT sufficient. Previously the gate accepted ANY QUIC direct (incl. v4), so a
/// node that reached a peer over v4 first never attempted the v6 upgrade and rode
/// a churning v4 path (live-caught 2026-07-12, netcup↔Mac). The back-off at the
/// call site still bounds wasted dials when the peer's v6 can't be reached.
fn should_pursue_v6_upgrade(info: Option<&PeerConnectionInfo>) -> bool {
    info.map_or(true, |i| i.quic_direct_v6 == 0)
}

/// C-N1: relay ConnectionIds to close for a peer whose grace window elapsed.
/// Empty when the direct path has since dropped — in that case we still depend
/// on the relay and must keep it (belt-and-suspenders to the un-arm on close).
fn relays_to_close(info: &PeerConnectionInfo) -> Vec<libp2p::swarm::ConnectionId> {
    if info.has_direct() {
        info.relay_conn_ids.clone()
    } else {
        Vec::new()
    }
}

/// v6-pref: whether to arm the v4-close grace window — the peer holds BOTH a v6
/// QUIC direct and at least one v4 QUIC direct, so once the v6 proves stable the
/// v4 is redundant and traffic should settle on v6. Mirrors
/// [`should_arm_relay_close`] one rung up (relay < v4-direct < v6-direct).
fn should_arm_v4_close(info: &PeerConnectionInfo) -> bool {
    info.quic_direct_v6 > 0 && !info.quic_v4_conn_ids.is_empty()
}

/// v6-pref: v4 QUIC ConnectionIds to retire for a peer whose grace window
/// elapsed. Empty once the v6 direct has dropped — then we still want the v4
/// (belt-and-suspenders to the un-arm on close), same safety as [`relays_to_close`].
fn v4s_to_close(info: &PeerConnectionInfo) -> Vec<libp2p::swarm::ConnectionId> {
    if info.quic_direct_v6 > 0 {
        info.quic_v4_conn_ids.clone()
    } else {
        Vec::new()
    }
}

type PendingRelayForward = (PeerId, Vec<u8>, oneshot::Sender<Result<Vec<u8>, String>>, std::time::Instant);

/// C-N2: partition queued relay-forwards into kept vs expired. Entries older
/// than `ttl` get an `Err` reply (so a blocking caller unblocks instead of
/// hanging on a relay dial that never connected) and are dropped; fresh entries
/// are returned in order. `now` is injected for testability.
fn sweep_relay_forwards(
    forwards: Vec<PendingRelayForward>,
    ttl: std::time::Duration,
    now: std::time::Instant,
) -> Vec<PendingRelayForward> {
    let mut kept = Vec::with_capacity(forwards.len());
    for (pid, data, reply, enqueued_at) in forwards {
        if now.saturating_duration_since(enqueued_at) < ttl {
            kept.push((pid, data, reply, enqueued_at));
        } else {
            let _ = reply.send(Err("relay dial timed out".into()));
        }
    }
    kept
}

/// The error a queued forward fails with when its peer's last dial failed (callers match on it to
/// retry after a short wait: a provider that just joined becomes reachable within seconds).
pub const DIAL_FAILED_UNREACHABLE: &str = "dial failed (peer unreachable)";
/// A dial that failed only because the relays refused it for their limits
/// ([`crate::transport::dial_refused_by_relay_limits`]). Deliberately not [`DIAL_FAILED_UNREACHABLE`],
/// so the consumer doesn't retry it within seconds and spend more of the relays' budget.
pub const DIAL_FAILED_RELAY_LIMIT: &str =
    "dial failed (the relays are refusing this gateway's dials for now: too many recent attempts)";

/// How long relayed dials to a peer wait after one ended unreachable: doubling from 2 s to 16 s, and
/// at least 20 s after the relays refused one for their limits. GPU test 2026-10-29: a consumer
/// retried a dead provider ~10 times in 30 s, each time through all 4 relays, and so used up its
/// circuit allowance there (30 per 2 min per source peer, libp2p's default) — the provider was
/// unreachable for another minute after it came back. A forward to a peer in its back-off fails at
/// once with the same error, so the caller's retry schedule is unchanged but costs no relay budget.
fn next_relay_dial_backoff(prev: Option<std::time::Duration>, relay_limit: bool) -> std::time::Duration {
    use std::time::Duration;
    let next = prev.map_or(Duration::from_secs(2), |d| (d * 2).min(Duration::from_secs(16)));
    if relay_limit { next.max(Duration::from_secs(20)) } else { next }
}

/// A peer's relayed-dial back-off: no relayed dial before `until`; `step` is the last wait;
/// `set_unix_ms` is when it was set (a record the peer signed later means it's back); `why` is the
/// error forwards get meanwhile.
#[derive(Debug, Clone, Copy)]
struct RelayDialBackoff {
    until: std::time::Instant,
    step: std::time::Duration,
    set_unix_ms: u64,
    why: &'static str,
}

/// How often a bootstrap may be re-dialled from a new port after an address-in-use refusal, unless
/// a connection to it came up since (20 Dec, Windows: an idle node's pull redialled from a new port
/// and connected; waking seconds later, its dial from the listen port met the same TIME_WAIT, and
/// the redial was held back for 30 s).
const IN_USE_REDIAL_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// Peers in relayed-dial back-off at most (a back-off is dropped when it expires, on the reaper tick).
const MAX_RELAY_DIAL_BACKOFFS: usize = 4096;

/// Dials in flight per peer: see [`LoopState::dials_in_flight`].
type DialsInFlight = HashMap<PeerId, std::collections::HashSet<libp2p::swarm::ConnectionId>>;

/// `Swarm::dial`, noting the dial as in flight for its peer. libp2p reports `SwarmEvent::Dialing`
/// only for dials a behaviour starts (Kademlia, relay, AutoNAT), never for ours, so without this
/// a dial of ours (a queued forward's own) would be invisible, and another dial to the same peer
/// failing would fail the forward while its own dial was still running (review 2026-10-14, M4).
trait DialTracked {
    fn dial_tracked(&mut self, dials: &mut DialsInFlight, opts: impl Into<libp2p::swarm::dial_opts::DialOpts>) -> Result<(), libp2p::swarm::DialError>;
}

impl<B: libp2p::swarm::NetworkBehaviour> DialTracked for libp2p::Swarm<B> {
    fn dial_tracked(&mut self, dials: &mut DialsInFlight, opts: impl Into<libp2p::swarm::dial_opts::DialOpts>) -> Result<(), libp2p::swarm::DialError> {
        let opts = opts.into();
        let (peer, conn) = (opts.get_peer_id(), opts.connection_id());
        // A dial refused here (`Err`) ends without a `SwarmEvent`: its caller handles it.
        self.dial(opts)?;
        if let Some(peer) = peer {
            dials.entry(peer).or_default().insert(conn);
        }
        Ok(())
    }
}

/// A dial to `peer` (connection `conn`) just ended without a connection: forget it, and say whether
/// that leaves the peer with no dial still in flight and no connection — then nothing can carry the
/// forwards queued for it, and they fail now rather than wait out [`RELAY_FORWARD_TTL`] (a dial
/// without a relay reservation or known address fails in milliseconds; the caller then retries with
/// a fresh lookup). Another dial still pending (a Kademlia query dialing the same peer, say) can
/// still connect, so then they wait.
fn dial_ended_unreachable(
    dials: &mut DialsInFlight,
    peer: PeerId,
    conn: libp2p::swarm::ConnectionId,
    connected: bool,
) -> bool {
    let none_left = match dials.get_mut(&peer) {
        Some(set) => {
            set.remove(&conn);
            set.is_empty()
        }
        None => true,
    };
    if none_left {
        dials.remove(&peer);
    }
    none_left && !connected
}

/// Q3a (RESTART-RESTORE-1222, 22 Dec 2026): whether the 15 s bootstrap retry passes over `peer` because
/// a dial of this node's to it is in flight. On a wake the wake's redial goes out and, on the first
/// loop pass after it, the retry (its deadline ran out while idle; the home not connected yet) dialled
/// the home again: two connections, the second from a new port, which nothing closed. Only with work
/// item D on (`d_clock`: D's clock); with `--punch-tcp-repair off` or `--punch-legacy` the retry is
/// today's, race included (the kill switch's contract). A connected bootstrap is passed over already
/// ("already direct"). The marks end on every way a dial ends, and by age at the latest.
fn retry_skips_dialling(d_clock: Option<u64>, marks: &mut crate::listen_port::BootstrapDialMarks, peer: &PeerId) -> bool {
    d_clock.is_some_and(|now| marks.in_flight(peer, now))
}

/// A dial to a bootstrap whose connection is closed if it turns out to be a second one to that
/// bootstrap (`LoopState::bootstrap_dial_ids`): noted only once the dial went out. One refused
/// before it started (`Err`: its peer condition, the idle gate) never brings a connection, so its id
/// stayed in the set for good (adversarial review 29 Nov); one that went out leaves the set when its
/// connection comes up or the dial fails.
fn dial_bootstrap<B: libp2p::swarm::NetworkBehaviour>(
    swarm: &mut libp2p::Swarm<B>,
    dials: &mut DialsInFlight,
    ids: &mut std::collections::HashSet<libp2p::swarm::ConnectionId>,
    opts: libp2p::swarm::dial_opts::DialOpts,
) -> Result<(), libp2p::swarm::DialError> {
    let id = opts.connection_id();
    swarm.dial_tracked(dials, opts)?;
    ids.insert(id);
    Ok(())
}

/// [`dial_bootstrap`], and with work item D on its "in flight" mark for the 15 s retry (Q3a).
fn dial_bootstrap_marked(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, opts: libp2p::swarm::dial_opts::DialOpts) -> Result<(), libp2p::swarm::DialError> {
    let (peer, conn) = (opts.get_peer_id(), opts.connection_id());
    dial_bootstrap(swarm, &mut state.dials_in_flight, &mut state.bootstrap_dial_ids, opts)?;
    if let (Some(peer), Some(now)) = (peer, d_now(state)) {
        state.bootstrap_dial_marks.dialled(peer, conn, now);
    }
    Ok(())
}

/// Work item D's clock (ms), when D is on.
fn d_now(state: &LoopState) -> Option<u64> {
    state.tcp_guard.as_ref().map(|g| g.with(|_, now| now))
}

/// Fail the forwards queued for `peer` (its dial failed and nothing else can reach it); keep the rest.
fn fail_relay_forwards_for(forwards: Vec<PendingRelayForward>, peer: PeerId, why: &str) -> (Vec<PendingRelayForward>, usize) {
    let mut kept = Vec::with_capacity(forwards.len());
    let mut failed = 0;
    for (pid, data, reply, enqueued_at) in forwards {
        if pid == peer {
            let _ = reply.send(Err(format!("proxy_forward: {why}")));
            failed += 1;
        } else {
            kept.push((pid, data, reply, enqueued_at));
        }
    }
    (kept, failed)
}

/// Snapshot returned by GetConnectionInfo command (Fix 4).
pub struct ConnectionInfoSnapshot {
    pub has_quic: bool,
    pub has_tcp_direct: bool,
    pub has_relay: bool,
    pub preferred_transport: String,
}

/// Debounce interval for TriggerRepunch (Fix 4).
const REPUNCH_DEBOUNCE: std::time::Duration = std::time::Duration::from_secs(15);

/// C-N1: how long a direct connection must survive before we close the peer's
/// relay connection(s). Direct paths are most likely to flap in the window right
/// after a hole-punch, which is exactly when we still want the warm relay as a
/// fallback — so we only give up the relay once direct has proven stable.
const RELAY_CLOSE_GRACE: std::time::Duration = std::time::Duration::from_secs(25);
/// C-N1: how often the grace-window sweep runs to close now-stable relays.
const RELAY_CLOSE_TICK: std::time::Duration = std::time::Duration::from_secs(5);

/// How long an *inbound* duplicate QUIC connection lives before the dedup closes it. An AutoNAT v2
/// server tests our address by dialing it back on a fresh port — a second QUIC connection from a
/// peer we already hold one to. Closing it on arrival kills the test, so a node whose only
/// connection to the server is QUIC never gets an address confirmed: it stays a Kademlia client,
/// the bootstrap keeps it out of its routing table, and nobody learns a direct address for it
/// (gateways fall back to relay circuits). The dial-back takes a few round trips; this leaves room.
const QUIC_INBOUND_DUP_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// What the QUIC dedup does with a new QUIC-direct connection to a peer that already has one on the
/// same address family: a duplicate we dialed closes at once; one the peer dialed (`is_listener`)
/// gets [`QUIC_INBOUND_DUP_GRACE`] first, since it may be an AutoNAT dial-back.
#[derive(Debug, PartialEq, Eq)]
enum QuicDupAction {
    CloseNow,
    CloseAfterGrace,
}

fn quic_dup_action(is_listener: bool) -> QuicDupAction {
    if is_listener {
        QuicDupAction::CloseAfterGrace
    } else {
        QuicDupAction::CloseNow
    }
}

/// The deferred QUIC duplicates whose grace ran out (`due`: connection, peer, IPv6?): which to close,
/// and which stay as their peer's QUIC connection on that family. One is still redundant while the
/// peer holds another QUIC connection on that address family; if the original closed in the meantime
/// the "duplicate" is the only one, and stays.
/// Counted together: two duplicates of one peer due in the same sweep, after its original closed,
/// would each still see two connections, and both would be closed, leaving none (review 2026-10-14,
/// L11): each one closed here counts as gone for the next.
///
/// When both ends dial each other at once (a hole punch from each side), each has its own outbound
/// connection and the other's inbound one, and each would close the inbound one after the grace,
/// so both go. Of such a pair the one the lower peer id dialled stays: the side with the higher id
/// (`local` above the peer) leaves its inbound duplicate alone when it's one of just two, and the
/// other side, closing its own inbound duplicate, closes ours (A4 review 2026-10-29).
fn quic_dups_due(
    due: &[(libp2p::swarm::ConnectionId, PeerId, bool)],
    peers: &HashMap<PeerId, PeerConnectionInfo>,
    local: &PeerId,
) -> (Vec<libp2p::swarm::ConnectionId>, Vec<(libp2p::swarm::ConnectionId, PeerId, bool)>) {
    let mut closing: HashMap<(PeerId, bool), u32> = HashMap::new();
    let (mut close, mut stay) = (Vec::new(), Vec::new());
    for &(cid, pid, v6) in due {
        let Some(info) = peers.get(&pid) else { continue };
        let open = if v6 { info.quic_direct_v6 } else { info.quic_direct_v4 };
        let already = closing.entry((pid, v6)).or_default();
        let left = open.saturating_sub(*already);
        if left >= 3 || (left == 2 && *local < pid) {
            *already += 1;
            close.push(cid);
        } else {
            stay.push((cid, pid, v6));
        }
    }
    (close, stay)
}

/// C-N2: max age of a queued relay-forward before the reaper fails it and drops
/// the reply channel + buffered bytes (bounds the leak when a relay dial never
/// connects). Tied to the reaper tick, so effective sweep is TTL..TTL+reaper.
const RELAY_FORWARD_TTL: std::time::Duration = std::time::Duration::from_secs(30);
/// C-N2: hard cap on queued relay-forwards so a peer we can never dial can't
/// grow the queue without bound.
const MAX_PENDING_RELAY_FORWARDS: usize = 512;

/// Called once with whether a response reached its peer (see [`SwarmCommand::RespondProxy`]). Runs
/// on the event loop, so it must be quick and must not wait on the swarm.
pub type OnSent = Box<dyn FnOnce(bool) + Send>;

/// Responses sent but not yet confirmed that a caller asked to be told about, at most, and per peer:
/// one peer that reads its responses slowly can't take every place (review round 4 X4-13).
const MAX_PENDING_SENT: usize = 4096;
const MAX_PENDING_SENT_PER_PEER: usize = 256;

/// Commands sent from the Python thread to the swarm event loop.
pub enum SwarmCommand {
    /// Publish a peer record to Kademlia DHT.
    Announce {
        record: PeerRecord,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Discover peers serving a given model_id.
    Discover {
        model_id: String,
        reply: oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>,
    },
    /// M6: publish a `MODEL_WITHDRAWN` tombstone for one model this node has stopped
    /// serving (the operator un-shared it) so consumers evict just that `(peer, model)`
    /// entry immediately rather than waiting out the discover-record TTL. Best-effort:
    /// a publish failure (no mesh peers yet) is non-fatal — the model simply expires on
    /// the old TTL path, exactly as before this message existed.
    WithdrawModel {
        model_id: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// C11: drop this model's discover-cache entry so the next `Discover` asks the bootstrap's
    /// registry afresh. The consumer sends this when every candidate from a
    /// (possibly cached) discovery failed, so a stale cache hit can't strand the request.
    InvalidateDiscover {
        model_id: String,
        reply: oneshot::Sender<()>,
    },
    /// C7: ask a connected bootstrap's provider registry (the home first) "who serves this model?".
    /// Since phase 4 the lookup `Discover` makes; also asked directly. Records are re-verified before use; a `Vec` (possibly empty) is
    /// returned, never an error for "no connected bootstrap" — the caller treats it as a fallback.
    QueryRegistry {
        model_id: String,
        reply: oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>,
    },
    /// Private swarms (2 Dec 2026): leave a sealed blob on a bootstrap (the first in hold order that
    /// keeps it), and keep it here, to hand to the swarm's members who ask. Replies with the
    /// verdict ("ok", or why not); an error when no bootstrap could take it.
    SwarmPut {
        blob: crate::swarm_blob::SealedBlob,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// The sealed blobs of a lookup ([`SwarmLookup`]): from the bootstraps, or from given members.
    SwarmGet {
        lookup: SwarmLookup,
        reply: oneshot::Sender<Result<Vec<crate::swarm_blob::SealedBlob>, String>>,
    },
    /// Online enrollment (2 Dec 2026): take enrollment messages from now on into `inbox`, for the
    /// agent to answer ([`SwarmCommand::EnrollRespond`]).
    EnableEnroll {
        inbox: Arc<EnrollInboxShared>,
        reply: oneshot::Sender<()>,
    },
    /// The agent's answer to an inbound enrollment message.
    EnrollRespond {
        token: u64,
        reply: crate::swarm_enroll::EnrollReply,
    },
    /// Send an enrollment message to a swarm owner's node at `addrs` (its invite's).
    EnrollSend {
        peer: PeerId,
        addrs: Vec<Multiaddr>,
        wire: crate::swarm_enroll::EnrollWire,
        reply: oneshot::Sender<Result<crate::swarm_enroll::EnrollReply, String>>,
    },
    /// Get current NAT status.
    NatStatus {
        reply: oneshot::Sender<NatInfo>,
    },
    /// How requests to one peer travel now ([`path_now`]): cheaper than a whole status snapshot,
    /// asked once per answer.
    PeerPath {
        peer: String,
        reply: oneshot::Sender<Option<&'static str>>,
    },
    /// Fix plan G: the swarm tags to read at each catalogue pull (an idle gateway's light touch).
    SwarmWatch {
        tags: Vec<String>,
        reply: oneshot::Sender<()>,
    },
    /// Fix plan G: the newest answer for the watched tags (when, unix ms, and the blobs), taken.
    SwarmWatched {
        reply: oneshot::Sender<Option<(u64, Vec<crate::swarm_blob::SealedBlob>)>>,
    },
    /// Fix plan A: hold `relays` reservations (0: none) so this node's private swarms can reach it,
    /// and stay connected (not idle) while it does.
    SetSwarmReach {
        relays: usize,
        reply: oneshot::Sender<()>,
    },
    /// Phase 3 (7 Dec 2026): where a private swarm's provider says it is now (its signed locator,
    /// checked by the agent): kept for our own dials to it ([`swarm_ops::provider_addrs`]) until
    /// the locator's `expires_at_ms` (unix ms; `None`: the longest a provider locator lives,
    /// [`crate::swarm_blob::PROVIDER_LOCATOR_MAX_LIFE_MS`]), and in place of those its previous
    /// locator gave. Replies with how many addresses were kept.
    SwarmProviderAddrs {
        peer: PeerId,
        addrs: Vec<Multiaddr>,
        expires_at_ms: Option<u64>,
        reply: oneshot::Sender<usize>,
    },
    /// Review 7 Dec (C2): a swarm provider left (no longer a provider of any swarm this node is in):
    /// the addresses its locators gave go (those learned another way stay).
    SwarmProviderGone {
        peer: PeerId,
        reply: oneshot::Sender<()>,
    },
    /// P0 introspection: one read-only snapshot of the node's live network state
    /// (NAT, Kademlia, peers, reservations, counters) for the agent's status endpoint.
    Status {
        reply: oneshot::Sender<StatusSnapshot>,
    },
    /// List the distinct model ids currently known (PEX-learned / discovered providers in
    /// `known_peers`). Powers the gateway's `GET /v1/models`.
    KnownModels {
        reply: oneshot::Sender<Vec<String>>,
    },
    /// Models whose last known provider withdrew them (`MODEL_WITHDRAWN`) within
    /// [`WITHDRAWN_MODEL_MEMORY`] and that no known provider serves now: lists that smooth over
    /// churn (the gateway's sticky `/v1/models`) drop these at once instead of keeping them.
    RecentlyWithdrawn {
        reply: oneshot::Sender<Vec<String>>,
    },
    /// The model ids one provider (by libp2p id) is known to serve: from its own signed records.
    ModelsOf {
        libp2p_peer_id: String,
        reply: oneshot::Sender<Vec<String>>,
    },
    /// Every (model, provider) pair in `known_peers`, for the gateway's `openhydra/auto` choice.
    KnownProviders {
        reply: oneshot::Sender<Vec<KnownProvider>>,
    },
    /// Resolve a reachable address for a peer (direct or via relay).
    ResolveAddress {
        peer_id: String,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// Send raw bytes to a peer via the gRPC proxy protocol.
    /// Used by the local TCP proxy listener.
    ProxyForward {
        peer_id: String,
        data: Vec<u8>,
        reply: oneshot::Sender<Result<Vec<u8>, String>>,
    },
    /// Fire-and-forget variant of ProxyForward — sends raw bytes to a peer
    /// via libp2p but does NOT block for an ACK/response. The sender
    /// returns immediately after enqueuing; the response (if any) is
    /// silently discarded when it arrives. Used by cross-ISP push mode
    /// to eliminate the ~200ms synchronous ACK wait per token.
    ProxyForwardNoWait {
        peer_id: String,
        data: Vec<u8>,
    },
    /// Start a local TCP proxy that tunnels to a remote peer via libp2p.
    /// Returns "127.0.0.1:<port>" for gRPC to connect to.
    OpenProxy {
        target_libp2p_peer_id: String,
        local_grpc_port: u16,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// Send a response to an inbound proxy request.
    RespondProxy {
        request_id: String,
        data: Vec<u8>,
        /// Told whether the response reached the peer (libp2p `ResponseSent`), or didn't (an
        /// inbound failure, an expired or unknown request). A local reply counts as reached.
        on_sent: Option<OnSent>,
    },
    /// Check if a peer is currently connected.
    IsConnected {
        peer_id: String,
        reply: oneshot::Sender<bool>,
    },
    /// Snapshot of DCUtR hole-punch counters (PR-2).
    /// Returns `(successes, failures, direct_peers_count)`.
    GetDcutrStats {
        reply: oneshot::Sender<(u64, u64, u64)>,
    },
    /// F-3: per-tier connection-success metrics. Returns
    /// `(Vec<(tier_name, count)>, dcutr_successes, dcutr_failures)` — one entry
    /// per ladder rung (always all rungs, 0 if unused) plus the DCUtR
    /// hole-punch outcome counters.
    GetTierMetrics {
        reply: oneshot::Sender<(Vec<(String, u64)>, u64, u64)>,
    },
    /// Publish a raw bytes payload on the Gossipsub topic
    /// ``openhydra/swarm/v1/events`` (PR-3 / B1). The Python
    /// ``GossipClient`` is responsible for the JSON codec and
    /// event-type semantics.
    PublishEvent {
        payload: Vec<u8>,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Issue an active ``Dial`` to the given libp2p peer id (B1 rendezvous).
    /// The dial is fire-and-forget at this layer — success / failure is
    /// surfaced via the usual ``ConnectionEstablished`` / ``DialFailure``
    /// swarm events that already drive our direct-peers set and DCUtR
    /// counters.
    ///
    /// Returns ``Ok(())`` when the dial was successfully enqueued and
    /// ``Err`` with a short reason when the peer id was malformed or the
    /// dial slot couldn't be acquired.
    DialPeer {
        peer_id: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Explicitly populate Kademlia's routing table with ``(peer_id, multiaddr)``.
    ///
    /// Bridges a known gap in the libp2p Kademlia behaviour: ``discover()``
    /// returns ``DiscoveredPeer`` records with ``relay_address`` strings
    /// to the Python caller, but does NOT automatically add those addresses
    /// to the Swarm's per-peer address book. Without this, ``dial_peer``
    /// fails with "no addresses for peer" even when Kademlia has just
    /// returned a valid multiaddr for that same peer_id.
    ///
    /// This command lets Python explicitly call
    /// ``swarm.behaviour_mut().kademlia.add_address(&pid, ma)`` after each
    /// ``discover()`` call — closing the gap that blocked the 2026-04-24
    /// True Petals cross-VPC benchmark (Mac coordinator dialing GPU2
    /// through a Linode relay).
    ///
    /// Returns ``Ok(())`` on successful enqueue. Reports a short error
    /// on peer_id or multiaddr parse failure so the Python side can log
    /// it and continue with the remaining peers.
    AddAddress {
        peer_id: String,
        multiaddr: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Dial `peer_id` on these addresses (and only these: no relay circuit) whenever it isn't
    /// connected, and never back off from it ([`crate::pinned`]). Replaces any earlier pin of the peer; an empty
    /// list unpins it. The addresses must already be checked ([`crate::pinned::self_provider_addr`]).
    PinPeerAddrs {
        peer_id: PeerId,
        addrs: Vec<Multiaddr>,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Drain the oldest queued inbound gossip message, if any (PR-3 / B1).
    /// Returns ``None`` when the queue is empty. The returned tuple is
    /// ``(sender_libp2p_peer_id, payload_bytes)`` — callers that need the
    /// sender identity for the ``PEER_DEAD`` 2-observer quorum can read
    /// it directly off the gossip hop rather than trusting an embedded
    /// claim inside the JSON.
    PollEvent {
        reply: oneshot::Sender<Option<(String, Vec<u8>)>>,
    },
    /// Phase 2: Open a TCP-to-libp2p tunnel to a remote peer.
    OpenTunnel {
        peer_id: String,
        reply: oneshot::Sender<Result<String, String>>,
    },
    /// Phase 2: Close an active tunnel to a remote peer.
    CloseTunnel {
        peer_id: String,
    },
    /// Phase 2: Poll for DCUtR success events.
    PollDcutrEvent {
        reply: oneshot::Sender<Option<String>>,
    },
    /// Phase 2: Poll for tunnel close events.
    PollTunnelCloseEvent {
        reply: oneshot::Sender<Option<String>>,
    },
    /// Dial a raw multiaddr (for manual hole-punch testing).
    DialAddress {
        multiaddr: String,
        reply: oneshot::Sender<Result<(), String>>,
    },
    /// Get detailed connection info for a peer (Fix 4).
    GetConnectionInfo {
        peer_id: String,
        reply: oneshot::Sender<Option<ConnectionInfoSnapshot>>,
    },
    /// Trigger a QUIC re-punch for a degraded peer (Fix 4).
    TriggerRepunch {
        peer_id: PeerId,
    },
    /// The agent accepted a serve request from `peer_id` (every gate passed): dial its claimed IPv6
    /// addresses back (A4), which is what opens our own router's firewall to it.
    ServeAccepted {
        peer_id: PeerId,
    },
    /// Close every connection with `peer` now (the app's "Disconnect"). Nothing stops either side
    /// connecting again; answers with whether there was a connection to close.
    DisconnectPeer {
        peer: PeerId,
        reply: oneshot::Sender<bool>,
    },
    /// Phase 2b: read the model list from a bootstrap now (the `refresh` command and the app's
    /// Refresh button); answers with how many models the list has.
    RefreshModels {
        reply: oneshot::Sender<Result<usize, String>>,
    },
    /// Tests only: act as on a network change (an interface address came or went), which a
    /// loopback test can't cause ([`crate::handle::NetworkHandle::simulate_network_change_for_tests`]).
    #[doc(hidden)]
    SimulateNetworkChange,
    /// Tests only: ask `peer` (at `addr`) for a snapshot of the provider records it knows, as a node
    /// does when no bootstrap answers ([`crate::handle::NetworkHandle::snapshot_from_for_tests`]).
    #[doc(hidden)]
    SnapshotFrom { peer: PeerId, addr: Multiaddr },
    /// Tests only: connect to `peer` at `addr`.
    #[doc(hidden)]
    DialForTests { peer: PeerId, addr: Multiaddr },
    /// Tests only, and only in builds with the `test-hooks` feature (this crate's own tests): the
    /// hole-punch test hooks ([`crate::punch::TestHook`]).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    PunchTestHook(crate::punch::TestHook),
    /// Graceful shutdown.
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

/// Maximum number of queued inbound proxy requests (audit 2.4).
///
/// Any connected peer can stream framed messages faster than Python drains
/// `poll_proxy_request`. Without a bound the `VecDeque` grows without limit
/// (memory-exhaustion DoS). Drop-oldest on overflow, mirroring the gossip
/// inbound queue (`GOSSIP_INBOUND_QUEUE_MAX`). Sized generously so it only
/// trips under genuine flooding, never normal backpressure.
pub const PROXY_QUEUE_MAX: usize = 4096;

/// Phase 2.4: TTL for inbound proxy response channels. A legitimate proxy
/// request is answered in well under this; anything older is a leaked channel
/// (Python responder crashed/dropped) and is swept by the reaper. Comfortably
/// above any real per-token round-trip so it never trips on a live request.
const PROXY_CHANNEL_TTL: std::time::Duration = std::time::Duration::from_secs(120);

/// Phase 2.4: max concurrent unanswered proxy requests a single peer may hold.
/// Bounds per-peer fairness (PROXY_QUEUE_MAX bounds total). Sized generously so
/// it only trips under genuine per-peer flooding, never normal pipelining.
const MAX_INFLIGHT_PER_PEER: usize = 256;

/// Thread-safe queue for inbound proxy requests, shared between the
/// event loop (producer) and Python poll_proxy_request (consumer).
/// Bypasses the command channel to avoid event-loop round-trip latency.
/// An inbound proxy request handed to the agent: `(request_id, source_peer, data)`.
/// E-S8: `source_peer` is the libp2p-authenticated peer that sent the request (or
/// our own peer id for loopback), so the agent can rate-limit per real identity —
/// a trustworthy key, unlike anything inside the (unverified) request bytes.
pub type InboundProxyItem = (String, String, Vec<u8>);

pub struct SharedProxyQueue {
    queue: Mutex<VecDeque<InboundProxyItem>>,
    condvar: Condvar,
}

impl SharedProxyQueue {
    pub fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            condvar: Condvar::new(),
        }
    }

    pub fn push(&self, item: InboundProxyItem) {
        let mut q = self.queue.lock().unwrap();
        // Audit 2.4: drop-oldest on overflow so a flooding peer cannot grow
        // this queue without bound.
        if q.len() >= PROXY_QUEUE_MAX {
            q.pop_front();
            warn!("shared_proxy_queue_overflow: dropped oldest inbound request");
        }
        q.push_back(item);
        self.condvar.notify_one();
    }

    pub fn pop(&self, timeout: std::time::Duration) -> Option<InboundProxyItem> {
        let mut q = self.queue.lock().unwrap();
        if let Some(item) = q.pop_front() {
            return Some(item);
        }
        let (mut q, _) = self.condvar.wait_timeout(q, timeout).unwrap();
        q.pop_front()
    }
}

/// State tracked by the event loop.
struct LoopState {
    /// Cached NAT info from AutoNAT probes.
    nat_info: NatInfo,
    /// F-9: whether outbound IPv6 actually works (one-shot startup probe).
    /// When false, we skip dialing IPv6 addresses/relay circuits so a
    /// v6-incapable or partial-v6 host doesn't burn dial timeouts on
    /// unreachable `/ip6/` addresses learned via identify/Kademlia.
    ipv6_capable: bool,
    /// Known peers from Kademlia queries, keyed by OpenHydra peer_id.
    known_peers: HashMap<String, PeerRecord>,
    /// Models withdrawn by their last known provider, and when (see `RecentlyWithdrawn`).
    withdrawn_models: HashMap<String, std::time::Instant>,
    /// `PROVIDER_GONE` reports gathering per provider: the bootstraps that sent one, the newest
    /// record time they named, and when the first came (unix ms).
    provider_gone: HashMap<PeerId, (Vec<PeerId>, u64, u64)>,
    /// Providers a quorum of bootstraps reported gone, by libp2p id: (newest record time they
    /// held, first report unix ms). For [`GONE_MEMORY_MS`] no older-or-equal record of theirs is
    /// cached again (a stale copy from a DHT store or a registry would bring the ghost back).
    gone_providers: HashMap<String, (u64, u64)>,
    /// When each (model, provider peer) was last announced to us, for [`WITHDRAWN_MODEL_MEMORY`]:
    /// a provider's record can lapse here for a while; a withdrawal by another then isn't the model
    /// leaving the network (review 2026-10-14, L8).
    model_seen: HashMap<(String, String), std::time::Instant>,
    /// When each `known_peers` entry was last received here (local clock): what the cache cap
    /// evicts by, since a record's own signed time isn't set by every node (round 9 C9-1).
    known_received: HashMap<String, u64>,
    /// When we lost our last connection to each peer whose provider records we hold (local clock,
    /// ms). Its records stay for [`LOST_PEER_GRACE_MS`] in case the connection comes back, as a
    /// dropped one usually does at once (#30); cleared when it does.
    lost_at_ms: HashMap<PeerId, u64>,
    /// This node's libp2p id: its own records are never evicted from `known_peers`.
    local_libp2p: String,
    /// C11: model_id → (unix_ms of our last *completed* discover, net_generation then). A
    /// fresh entry lets `handle_discover` answer from `known_peers` without asking the bootstrap's
    /// registry again. Invalidated by `DISCOVER_CACHE_TTL_MS` and by a
    /// net-generation change (roam/wake) — so we never serve a stale relay path after moving.
    discover_cache: HashMap<String, (u64, u64)>,
    /// Models whose next discover asks the bootstrap's registry instead of answering from
    /// `known_peers` (`InvalidateDiscover`: every known candidate just failed for the caller), with
    /// the `discover_seq` of that invalidate: only a lookup started after it clears it (review 1 Dec:
    /// another caller's discover used it up, and the caller that had found every provider failing got
    /// the same dead set back).
    discover_wait_for_lookup: HashMap<String, u64>,
    /// Counter ordering invalidates and lookups.
    discover_seq: u64,
    /// The registry lookup running for each model (one per model: callers that need one while it
    /// runs join it; review 1 Dec), and which model each request is for.
    discover_lookups: HashMap<String, DiscoverLookup>,
    discover_by_request: HashMap<request_response::OutboundRequestId, String>,
    /// Discovers that woke the node and wait for a bootstrap connection (as `registry_waiting`).
    discover_waiting: Vec<(String, oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>, std::time::Instant)>,
    /// Fix plan G: swarm lookups that woke the node, waiting (as discovers do) for its bootstrap
    /// connection: asked at once, their dial lost to the wake's own and the bootstrap backed off.
    swarm_get_waiting: Vec<(SwarmLookup, oneshot::Sender<Result<Vec<crate::swarm_blob::SealedBlob>, String>>, std::time::Instant)>,
    /// Each open direct connection's peer and remote address (relayed ones are left out):
    /// identify's claims are only trusted for the IP a connection really comes from, and a
    /// rebootstrap skips bootstraps already connected on that transport ([`bootstrap_redials`]).
    conn_remote_addrs: HashMap<libp2p::swarm::ConnectionId, (PeerId, Multiaddr, std::time::Instant)>,
    /// When one of our interface addresses last went away (a roam, an interface down): connections
    /// made before it may run over a network we've left ([`bootstrap_redials`]).
    last_addr_loss: Option<std::time::Instant>,
    /// External addresses discovered by AutoNAT / Identify.
    external_addrs: Vec<Multiaddr>,
    /// R-DHT-4: external addresses currently mapped by UPnP/NAT-PMP (the IGD
    /// behaviour confirms them once, on first map, but does NOT re-emit on
    /// renewal). Tracked here so the re-assert ticker can restore a UPnP address
    /// that the R-DHT-2 AutoNAT-`Private` demotion retracted, once AutoNAT is no
    /// longer asserting we're unreachable. Entries are added on `NewExternalAddr`
    /// and removed on `ExpiredExternalAddr` (the mapping genuinely lapsed).
    upnp_external_addrs: std::collections::HashSet<Multiaddr>,
    /// R-DHT-2/4: whether AutoNAT currently holds a confidence-latched `Private`
    /// verdict. While true, the UPnP re-assert is suppressed — a genuinely broken
    /// port map keeps AutoNAT at `Private`, so it must never be re-promoted into a
    /// black hole; the re-assert only fires once AutoNAT clears (Public/Unknown).
    autonat_private: bool,
    /// P0 introspection: mirrors the last `kademlia.set_mode(..)` call (libp2p exposes
    /// no getter). true = Server (reachable; lives in others' routing tables).
    kad_server_mode: bool,
    /// Relay addresses we've reserved.
    #[allow(dead_code)]
    relay_addrs: Vec<Multiaddr>,
    /// Pending proxy forward requests: request_id → reply channel.
    pending_proxy: HashMap<request_response::OutboundRequestId, oneshot::Sender<Result<Vec<u8>, String>>>,
    /// Proxy requests sent and not yet answered (or failed), per peer, and each one's peer: at most
    /// [`MAX_PROXY_INFLIGHT_PER_PEER`] go out at once (#31).
    proxy_inflight: HashMap<PeerId, usize>,
    proxy_request_peer: HashMap<request_response::OutboundRequestId, PeerId>,
    /// Proxy requests waiting for one of their peer's in-flight requests to finish, oldest first.
    proxy_waiting: HashMap<PeerId, std::collections::VecDeque<WaitingProxy>>,
    /// C7: pending registry queries: outbound request_id → reply channel. The reply is completed
    /// when the bootstrap's `RegistryReply` (or an outbound failure) arrives.
    pending_registry: HashMap<request_response::OutboundRequestId, oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>>,
    /// Private swarms (2 Dec 2026): blob uploads under way, blob lookups under way (by their requests),
    /// the blobs this node put or fetched (answered to members who ask), and the rate for those answers.
    /// Private swarms' protocol: uploads and lookups under way, what this node holds to answer
    /// members, online enrollment ([`swarm_ops::SwarmNet`]).
    swarm_net: swarm_ops::SwarmNet,
    /// Phase 2b (`on_demand`): whether this consumer closes its connections when idle; the gate
    /// that holds back dials while it is; when it was last used; the catalogue it pulled; and the
    /// pull under way.
    consumer_mode: crate::on_demand::ConsumerConnection,
    idle_gate: crate::ip_limits::IdleGate,
    last_use: std::time::Instant,
    catalogue: crate::on_demand::Catalogue,
    catalogue_supported: bool,
    pull: Option<crate::on_demand::Pull>,
    next_pull_at: std::time::Instant,
    pull_turn: usize,
    /// Failed pulls in a row, for the back-off ([`crate::on_demand::pull_retry_delay`]).
    pull_failures: u32,
    /// Bootstraps that answered without a catalogue lately ([`crate::on_demand::NoCatalogue`]).
    no_catalogue: crate::on_demand::NoCatalogue,
    /// Bootstraps that answered "busy, try later" lately ([`crate::on_demand::Busy`]).
    catalogue_busy: crate::on_demand::Busy,
    /// Whether this node runs as a provider (`NodeConfig::provides`): it reserves from start-up
    /// and never goes idle.
    provides: bool,
    /// When the node went idle (unix ms): the provider records it holds are kept while it is idle
    /// and their age resumes from waking ([`wake`]).
    idle_since_ms: Option<u64>,
    /// The network changed while the node was idle: waking runs a full [`rebootstrap`].
    net_changed_while_idle: bool,
    pending_catalogue: HashMap<request_response::OutboundRequestId, PeerId>,
    refresh_waiters: Vec<oneshot::Sender<Result<usize, String>>>,
    /// Registry queries waiting for a bootstrap connection after the node woke, until when.
    registry_waiting: Vec<(String, oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>, std::time::Instant)>,
    woke_at: Option<std::time::Instant>,
    /// Peers dialled through the relays their records name only, and those relays: if that fails,
    /// once more through every relay before their queued requests fail.
    record_relay_dials: HashMap<PeerId, Vec<PeerId>>,
    /// (peer, relay) pairs where a dial through the relay the peer's record named failed lately: the
    /// next dial to that peer goes through every relay at once ([`NAMED_RELAY_FAILED_FOR`]).
    named_relay_failed: HashMap<(PeerId, PeerId), std::time::Instant>,
    /// Peers whose requests wait for a relay connection after the node woke ([`release_wake_dials`]).
    wake_dials: std::collections::HashSet<PeerId>,
    /// Local gRPC port for inbound proxy requests.
    local_grpc_port: u16,
    /// Pending inbound proxy responses: request_id → (libp2p ResponseChannel, proxy_respond_tx sender)
    /// When Python calls RespondProxy, we find the channel here and send_response.
    // Phase 2.4: value carries (Instant, source PeerId). The Instant lets the
    // reaper TTL-sweep channels whose Python responder never replied (bounding
    // the leak vs relying only on libp2p's timeout); the PeerId lets the request
    // handler enforce a per-peer inflight cap (fairness — one peer can't fill
    // the global PROXY_QUEUE_MAX slots) by counting this peer's live channels.
    inbound_proxy_channels: HashMap<
        String,
        (request_response::ResponseChannel<ProxyResponse>, std::time::Instant, PeerId, request_response::InboundRequestId),
    >,
    /// Responses sent whose caller wants to know they reached the peer, by libp2p request id: told on
    /// `ResponseSent` or an inbound failure.
    /// With the peer it went to and when (swept after [`PROXY_CHANNEL_TTL`], in case libp2p reports
    /// neither outcome).
    pending_sent: HashMap<request_response::InboundRequestId, (OnSent, PeerId, std::time::Instant)>,
    /// Counter for generating unique inbound request IDs.
    inbound_proxy_counter: u64,
    /// Proxy forward requests waiting for a relay connection to be established.
    /// (target_peer_id, data, reply_channel, enqueued_at)
    /// C-N2: the `Instant` lets the reaper TTL-sweep entries whose relay dial
    /// never connects (`OutgoingConnectionError` retries but a permanently
    /// undialable peer would otherwise leak the reply channel + bytes forever).
    pending_relay_forwards:
        Vec<(PeerId, Vec<u8>, oneshot::Sender<Result<Vec<u8>, String>>, std::time::Instant)>,
    /// Outbound dials in flight, per peer (from `SwarmEvent::Dialing` until the connection is
    /// established or the dial fails): a failed dial fails the peer's queued forwards only when no
    /// other dial to it is still pending.
    dials_in_flight: DialsInFlight,
    /// Relayed-dial back-off per peer (see [`next_relay_dial_backoff`]).
    relay_dial_backoff: HashMap<PeerId, RelayDialBackoff>,
    /// Peers dialled directly on addresses this node was told ([`crate::pinned`]): the gateway's own
    /// provider on loopback. Never in Kademlia, the address book or any answer.
    pinned: crate::pinned::PinnedPeers,
    /// When each bootstrap was last re-dialled from a new port after an address-in-use refusal.
    in_use_redials: HashMap<PeerId, std::time::Instant>,
    /// C-N1: peers with both a direct and a relay connection, mapped to the
    /// instant at which the relay may be closed (direct-established-at + grace).
    /// Cleared if the direct path drops inside the window (so we keep the relay).
    relay_close_deadline: HashMap<PeerId, std::time::Instant>,
    /// v6-pref (C-N1 follow-on): peers with both a v6 and a v4 QUIC direct, mapped
    /// to the instant at which the v4 may be retired (v6-established-at + grace).
    /// Cleared if the v6 direct drops inside the window (so we keep the v4).
    v4_close_deadline: HashMap<PeerId, std::time::Instant>,
    /// Inbound duplicate QUIC connections waiting out [`QUIC_INBOUND_DUP_GRACE`] before the dedup
    /// closes them: connection -> (peer, is_ipv6, deadline).
    quic_dup_close_deadline: HashMap<libp2p::swarm::ConnectionId, (PeerId, bool, std::time::Instant)>,
    /// DCUtR hole punch counters.
    dcutr_successes: u64,
    dcutr_failures: u64,
    /// Hole-punch outcomes, both sides', for the status's `punch` block (hole-punch plan, work item G,
    /// 20 Dec 2026).
    punch: crate::punch::PunchBook,
    /// This node's own outside addresses, verified (hole-punch plan, work item A); shared with DCUtR
    /// and the TCP transport. `None` with `--punch-address-book off` (DCUtR keeps its own list).
    own_addrs: Option<Arc<crate::own_addrs::OwnAddrs>>,
    /// Work item B (hole-punch plan): the observation dials, a fresh QUIC v4 address before a punch.
    /// `None` with `--punch-fresh-quic off`, `--punch-legacy` or the address book off.
    observe: Option<crate::observe_dial::ObserveDials>,
    /// Hole-punch plan work item E: the router kind, measured from the bootstraps' reports in the
    /// address book (`None` with it off).
    router: Option<crate::router_kind::RouterKind>,
    /// Work item E's test hook: one bootstrap's reports of this node rewritten to another port.
    #[cfg(feature = "test-hooks")]
    router_rewrite: Vec<(PeerId, u16)>,
    /// Work item B: each bootstrap's QUIC v4 address, from its identify, on the IP this node reaches
    /// it at ([`crate::observe_dial::target_addr`]).
    observe_targets: HashMap<PeerId, Multiaddr>,
    /// Work item C (hole-punch plan): the punch as a retried procedure per peer. `None` with
    /// `--punch-retry off`, `--punch-legacy` or the address book off (DCUtR then starts an exchange at
    /// once on each inbound relayed connection, as before).
    retry: Option<crate::punch_retry::Procedures>,
    /// Work item C (owner's follow-up on empty rounds): whether the address book had something live to
    /// offer at the last look while a peer was paused after empty rounds (`None`: no such pause).
    retry_book_live: Option<bool>,
    /// Work item D: the TCP guard `build_swarm` made for this node (`None` with D off), the home
    /// bootstrap's connection from the listening port, the TCP dials to bootstraps (connection → peer),
    /// and a sharing node's reservation being moved off a closed duplicate (relay, mark until, closed at).
    tcp_guard: Option<std::sync::Arc<crate::tcp_guard::TcpGuard>>,
    tcp_home: Option<crate::listen_port::HomeRepair>,
    /// Q3a (22 Dec, with D on): this node's bootstrap dials in flight, for the 15 s retry.
    bootstrap_dial_marks: crate::listen_port::BootstrapDialMarks,
    tcp_bootstrap_dials: HashMap<libp2p::swarm::ConnectionId, PeerId>,
    /// One home connection (22 Dec, with D on): this node's own direct QUIC connections to bootstraps.
    quic_bootstrap_dials: HashMap<libp2p::swarm::ConnectionId, PeerId>,
    tcp_reserve_again: Option<(PeerId, std::time::Instant, std::time::Instant)>,
    tcp_reserve_gap: Option<(PeerId, std::time::Instant)>,
    /// Work item D, one home connection (22 Dec): the reservation listener asked over the home's TCP
    /// connection while its QUIC one is still open (listener, relay, accepted yet).
    tcp_quic_move: Option<(libp2p::core::transport::ListenerId, PeerId, bool)>,
    /// Work item C, consumer-side extra 1 (`--punch-hold-relay-dial`): relayed dials held for a fresh
    /// QUIC address, with the observation dial they wait for and the latest moment they go.
    held_relay_dials: Vec<HeldRelayDial>,
    /// Work item C, consumer-side extra 2 (`--punch-retry-circuit`): the extra circuits' dials, whose
    /// failure is no failure of the peer's requests.
    retry_circuit_dials: HashMap<libp2p::swarm::ConnectionId, PeerId>,
    /// Tier-2 connection reversal (off unless `NodeConfig.enable_connection_reversal`).
    enable_connection_reversal: bool,
    /// `--no-openhydra-relays` ([`crate::relay::disable_openhydra_relays`]): never reserve on
    /// OpenHydra's relays (the transport refuses it anyway; this keeps them out of the choice).
    no_openhydra_relays: bool,
    /// Per-peer reversal dial back-off (mirrors `quic_holepunch_attempts`).
    reversal_attempts: HashMap<PeerId, u32>,
    /// Peers we've reverse-dialed, awaiting a direct connection (the success signal).
    reversal_pending: std::collections::HashSet<PeerId>,
    /// KPI counters: reversal dials issued / relay→direct upgrades achieved.
    reversal_dials: u64,
    reversal_successes: u64,
    /// F-3: cumulative per-tier connection-success counts, keyed by the
    /// `connection_tier()` rung name. Surfaced via GetTierMetrics so operators
    /// can see which ladder rung (direct-v6 … relay) actually carries
    /// connections — the data that justifies (or refutes) ladder tuning.
    tier_connect_success: std::collections::HashMap<&'static str, u64>,
    /// Fix 2: per-peer transport-type-aware connection tracking.
    peer_connections: HashMap<PeerId, PeerConnectionInfo>,
    /// Peers with a connection to us over a loopback / private-network address (and how many): only
    /// such a peer's own non-global listen addresses are taken from identify (see
    /// [`identify_addr_admissible`]).
    local_link_peers: HashMap<PeerId, u32>,
    /// What each trusted relay's identify says its own addresses are ([`relay_self_addrs`]).
    relay_self_addrs: HashMap<PeerId, Vec<Multiaddr>>,
    /// The addresses we reached each trusted relay at directly.
    relay_dialled_addrs: HashMap<PeerId, Vec<Multiaddr>>,
    /// Dials to peers mDNS discovered: which to make, their bounds and back-off ([`crate::mdns::LanDialer`]).
    lan_dialer: crate::mdns::LanDialer,
    /// When to re-publish our provider records for a LAN peer that just joined ([`note_lan_subscriber`]).
    lan_announce: LanAnnounce,
    /// Reply channels for local proxy forwards (Ouroboros: target == self).
    local_proxy_replies: HashMap<String, oneshot::Sender<Result<Vec<u8>, String>>>,
    /// Fix 4: debounce tracking for TriggerRepunch.
    last_repunch: HashMap<PeerId, std::time::Instant>,
    /// Fix 4: cached QUIC IPv6 addresses per peer (learned from Identify).
    peer_quic_addrs: HashMap<PeerId, Vec<Multiaddr>>,
    /// F7: per-peer auto-QUIC-hole-punch attempt counter. Backs off after
    /// repeated failures so a UDP-hostile path doesn't churn the connection
    /// (the EU-relay case: 5s QUIC timeouts every ~90s). Reset on a successful
    /// QUIC-direct connection.
    quic_holepunch_attempts: HashMap<PeerId, u32>,
    /// Phase 2: DCUtR success event queue (peer_ids as strings).
    dcutr_event_queue: VecDeque<String>,
    /// Phase 2: tunnel close event queue.
    tunnel_close_queue: VecDeque<String>,
    /// PR-3 (B1): inbound gossip messages awaiting Python poll. Each entry
    /// is ``(sender_libp2p_peer_id, payload_bytes)``. Bounded ring — the
    /// Rust side drops the oldest when the queue exceeds
    /// ``GOSSIP_INBOUND_QUEUE_MAX`` to prevent unbounded memory growth
    /// when Python is slow to poll.
    gossip_inbound_queue: std::collections::VecDeque<(String, Vec<u8>)>,
    /// F-5: RESERVATION retry state per relay: (attempt_count, next_attempt_at, the circuit to
    /// reserve on). Retries OUR OWN reservation (``listen_on`` a circuit) so we stay reachable
    /// when a relay rejects or drops it. Without backoff a flapping relay caused either a tight
    /// re-listen loop or (on a hard listen_on error) a permanent strand for the whole session (the
    /// EU-relay gap). Keyed by relay, not by circuit address: a reservation reports one circuit
    /// per relay transport, and retrying each of them reserved on one relay several times at
    /// once, which libp2p resolves by closing all but one, each close scheduling more (the
    /// roaming churn, 2026-10-29). Cleared when a circuit through that relay comes up.
    relay_reservation_retries: HashMap<PeerId, (u32, tokio::time::Instant, Multiaddr)>,
    /// Our live circuit listeners and the relay each reserves on: at most one per relay. Every
    /// reservation request goes through [`request_reservation`], which checks this first.
    relay_listeners: HashMap<libp2p::core::transport::ListenerId, PeerId>,
    /// LAN peers we've re-announced for since they connected (see `note_lan_subscriber`); cleared on
    /// full disconnect.
    lan_announced: std::collections::HashSet<PeerId>,
    /// Consecutive failed pings per connection to one of our relays (see [`relay_connection_dead`]).
    relay_ping_failures: HashMap<libp2p::swarm::ConnectionId, u32>,
    /// Our direct connections to our relays: when each was established and where its relay sees
    /// us (see [`relay_connection_dead`]).
    relay_conns: HashMap<libp2p::swarm::ConnectionId, RelayConn>,
    /// P2: startup bootstrap dials waiting for a TCP listen address to dial from
    /// ([`startup_dials_ready`]), and until when they wait.
    startup_dials: Vec<(PeerId, Multiaddr)>,
    startup_dials_until: Option<tokio::time::Instant>,
    /// Whether we've announced, and whether the first relay reservation and the first gossip peer
    /// on our topic have come yet. A provider announces at once on startup, before it holds a
    /// reservation or has a gossip peer, so its first announce reached nobody (`put_record`
    /// timeout, gossip `InsufficientPeers`) and it was found only at the next re-announce, up to
    /// 2 min later (2026-10-29); each of those moments re-announces once.
    announced: bool,
    reservation_seen: bool,
    gossip_peer_seen: bool,
    /// When a reservation last made us re-announce (at most every [`REANNOUNCE_FOR_RESERVATION_EVERY`]).
    reannounced_for_reservation_at: Option<std::time::Instant>,
    /// A re-announce for a reservation that came back, waiting for its moment
    /// ([`reannounce_for_reservation_when`]).
    reannounce_for_reservation_due_at: Option<std::time::Instant>,
    /// Our relayed connections, to whom (see [`relayed_connection_dead`]).
    relayed_conns: HashMap<libp2p::swarm::ConnectionId, PeerId>,
    /// Consecutive failed pings per relayed connection.
    relayed_ping_failures: HashMap<libp2p::swarm::ConnectionId, u32>,
    /// Responses being written, to whom, since when: from `send_response` to libp2p's
    /// `ResponseSent` or inbound failure.
    responses_writing: HashMap<request_response::InboundRequestId, (PeerId, std::time::Instant)>,
    /// P1: our direct IPv6 QUIC connections to our relays, and the relay each goes to.
    relay_v6_quic_conns: HashMap<libp2p::swarm::ConnectionId, PeerId>,
    /// P1: the relays we have dialled over IPv6 QUIC since the last rebootstrap (see
    /// [`relay_v6_quic_dial`]).
    relay_v6_quic_dialled: std::collections::HashSet<PeerId>,
    /// P1: the connections our P1 dials opened (only these are closed after identify; a relay's own
    /// IPv6 QUIC connection to us, such as a dial-back, is left alone).
    relay_v6_quic_p1: std::collections::HashSet<libp2p::swarm::ConnectionId>,
    /// P1: when each of those connections is closed, set once identify has run on it.
    relay_v6_quic_close_at: HashMap<libp2p::swarm::ConnectionId, std::time::Instant>,
    /// Work item 2 (28 Nov): peers that refused a direct connection of ours (full for our address,
    /// [`refused_by_peer`]), and when; shared with the `ip_limits` behaviour, which holds back
    /// direct dials to them. For [`DIRECT_REFUSED_BACKOFF`] they are reached through a relay only.
    direct_refused: crate::ip_limits::RefusedPeers,
    /// Phase 2: which relays this node reserves on ([`crate::relay::ReservePolicy`]), and whether
    /// it reserves now (from the start for `AllRelays`; from the first announce for `WhenSharing`).
    reserve_policy: crate::relay::ReservePolicy,
    reserving: bool,
    /// Fix plan A: how many relays to hold a reservation on so this node's private swarms can reach
    /// it (an owner with members, open invites or requests waiting), set while it runs; 0: none.
    /// Such a node reserves, so counts as sharing (it never idles), but, not otherwise sharing,
    /// holds this many reservations (one) rather than [`RESERVE_ON`].
    swarm_reach: usize,
    /// Phase 2: when we first connected directly to each relay we're connected to; the first
    /// [`RESERVE_ON`] to connect (we dial them all at once, so the nearest) are the ones reserved on.
    relay_connected_at: HashMap<PeerId, std::time::Instant>,
    /// Phase 3: which bootstrap this node holds (`bootstrap_hold`), where it is remembered, when each
    /// bootstrap's current direct connection came up, the relay each relayed connection of ours runs
    /// through, and when the last sweep of extra bootstrap connections ran.
    hold: crate::bootstrap_hold::BootstrapHold,
    home_file: Option<std::path::PathBuf>,
    bootstrap_up_since: HashMap<PeerId, std::time::Instant>,
    relayed_via: HashMap<libp2p::swarm::ConnectionId, PeerId>,
    /// What each connected peer's identify says it sees this node at: for the app's map only
    /// (`StatusSnapshot::observed_addr`), never an address of ours ([`crate::observed`]).
    observed: crate::observed::Observations,
    hold_swept_at: Option<std::time::Instant>,
    hold_relay_dial_at: Option<std::time::Instant>,
    hold_home_missing: Option<std::time::Instant>,
    /// Phase 3 re-measure (7 Dec 2026): when the next one starts, and when the running one's dials
    /// went out ([`drive_remeasure`]).
    hold_remeasure_at: Option<std::time::Instant>,
    hold_remeasure_probe: Option<std::time::Instant>,
    /// When a bootstrap joining our topic last made us re-announce ([`reannounce_for_bootstrap`]).
    reannounced_for_bootstrap_at: Option<std::time::Instant>,
    /// How far this machine's clock is from its bootstrap's, and when to check next (`clock_skew`).
    clock_skew: crate::clock_skew::ClockSkew,
    /// Phase 4 note 1: provider records peers sent when no bootstrap answered, until a connection
    /// to their provider confirms them; how often each peer may ask us for a page; our questions
    /// out (request → the peer, pages read so far); and whether to ask (no bootstrap answered).
    unconfirmed: crate::peer_snapshot::Unconfirmed,
    snapshot_rate: crate::peer_snapshot::AnswerRate,
    snapshot_hourly: crate::peer_snapshot::HourlyPages,
    snapshot_source: crate::peer_snapshot::PageSource,
    pending_snapshots: HashMap<request_response::OutboundRequestId, (PeerId, usize, Option<crate::registry_proto::SyncCursor>)>,
    snapshot_due: bool,
    /// Phase 2: relays that dropped or refused our reservation while we stayed connected, and when;
    /// passed over for [`RELAY_AVOID`] while another relay can be had.
    relay_avoid: HashMap<PeerId, std::time::Instant>,
    /// When each direct connection we dialled to a peer (not one of our relays) came up, to tell a
    /// refusal ([`refused_by_peer`]).
    dialled_direct_since: HashMap<libp2p::swarm::ConnectionId, std::time::Instant>,
    /// A copy of each proxy request for [`RESENDABLE_FOR`] after it went out, and the connection it
    /// went out on (once known), so one that a refused connection took down can be sent again
    /// through a relay (the peer never saw it).
    resendable: HashMap<request_response::OutboundRequestId, (Vec<u8>, std::time::Instant, Option<libp2p::swarm::ConnectionId>)>,
    /// Our direct connections the peer refused lately ([`refused_by_peer`]), and when.
    refused_conns: HashMap<libp2p::swarm::ConnectionId, std::time::Instant>,
    /// Requests a refused connection took down, waiting to be sent again ([`drive_resends`]).
    resend_queue: Vec<Resend>,
    /// Requests whose stream failed with their young direct connection before that connection's
    /// close said whether it was a refusal (TCP has no close code): held until it does
    /// ([`release_held_failures`]).
    held_failures: Vec<HeldFailure>,
    /// Circuit listeners this node closed itself to hold no more than its target of reservations
    /// ([`reservation_to_release`]): their close is no lost reservation.
    released_listeners: std::collections::HashSet<libp2p::core::transport::ListenerId>,
    /// The relay our last announced record names ([`record_relay_circuit`]): losing its
    /// reservation makes the record name a dead circuit, so it re-announces soon.
    record_named_relay: Option<PeerId>,
    /// Node-wide budget for IPv6 hole-punch rounds: (window start, rounds in it). See
    /// [`MAX_PUNCH_ROUNDS_PER_MINUTE`].
    punch_window: (std::time::Instant, u32),
    /// Relays a "couldn't reserve" hint was logged for (once each).
    relay_hints_given: std::collections::HashSet<String>,
    // ── #42: network-change resilience ────────────────────────────────
    /// User-supplied bootstrap peers, retained so `rebootstrap()` can re-dial
    /// them on a network change (the startup list is otherwise consumed by the
    /// run-loop locals). Identity is stable across a roam; only addresses churn.
    bootstrap_peers: Vec<(PeerId, Multiaddr)>,
    /// #4 (bootstrap scaling plan): each bootstrap's addresses of the other family, held back while
    /// the first choice is dialled ([`bootstrap_dial_plan`]); dialled when that dial fails, or when
    /// no connection is up [`BOOTSTRAP_FALLBACK_AFTER`] after it started (`bootstrap_fallback_at`).
    bootstrap_fallback: HashMap<PeerId, Vec<Multiaddr>>,
    bootstrap_fallback_at: HashMap<PeerId, std::time::Instant>,
    /// Bootstraps whose first choice failed on this network: dialled over the other family until
    /// the next rebootstrap.
    bootstrap_first_failed: std::collections::HashSet<PeerId>,
    /// Start-up dials to bootstraps: when two of them connect to one bootstrap (first choice and
    /// fallback both), the later connection is closed.
    bootstrap_dial_ids: std::collections::HashSet<libp2p::swarm::ConnectionId>,
    /// #8: how many models each gossip author lists ([`crate::ingress_caps`]).
    ingress_caps: crate::ingress_caps::IngressCaps,
    /// Closing idle Kademlia connections (`kad_idle`): the peers this node really uses, ...
    app_peers: crate::kad_idle::AppPeers,
    /// ... the peers whose identify says they know such closes ([`crate::kad_idle::AGENT_TOKEN`]),
    kad_idle_peers: std::collections::HashSet<PeerId>,
    /// ... those of them that close an idle QUIC connection with its own code
    /// ([`crate::kad_idle::CODE_TOKEN`]),
    kad_idle_code_peers: std::collections::HashSet<PeerId>,
    /// ... the code each of our QUIC connections will be closed with,
    quic_close: crate::kad_idle::QuicCloseCodes,
    /// ... the connections this node closed as idle (until their close arrives),
    idle_closed: std::collections::HashSet<libp2p::swarm::ConnectionId>,
    /// ... when it last looked for some, and how many it has closed.
    last_idle_sweep: std::time::Instant,
    idle_closes: u64,
    /// Peers with a reservation on our relay server (opt-in peer relay): never closed as idle, a
    /// close would end their reservation (review 23 Nov). Forgotten when it times out or the peer's
    /// last connection closes (the relay drops a reservation with its connection, silently).
    relay_reserved: std::collections::HashSet<PeerId>,
    /// Circuits open through our relay server, per (source, destination): their peers are never
    /// closed as idle. Per pair, not per peer, so a close the relay reports twice (once as the
    /// connection goes, once as the circuit's stream fails) can't take a live circuit's count to 0.
    relay_circuits: HashMap<(PeerId, PeerId), usize>,
    /// The relays this node reserves on and dials others through (`relay::relay_addrs`): its
    /// bootstraps, plus the production relays on the public network.
    relays: Vec<Multiaddr>,
    /// Monotonically bumped every time connectivity is rebuilt (`rebootstrap()`).
    /// Read by the provider run-loop (via `NetworkHandle::network_generation`)
    /// to trigger an immediate model re-announce so the DHT record carries the
    /// new relay addresses under the *same* pinned PeerId. Shared with the handle.
    net_generation: Arc<std::sync::atomic::AtomicU64>,
    /// The latest ping round trip to each peer (shared with the handle, for consumers choosing
    /// between providers).
    peer_rtts: Arc<crate::rtt::PeerRtts>,
    /// Circuit listen-addrs we currently hold a live reservation for (inserted
    /// on NewListenAddr, removed on Expired/Closed). Lets `rebootstrap()`
    /// re-request only the *missing* reservations instead of blindly
    /// `listen_on`-ing every relay again — which would leak duplicate circuit
    /// listeners (the F6 hazard).
    reserved_circuits: std::collections::HashSet<String>,
    /// Last time `rebootstrap()` ran — cooldown so a burst of triggers (a roam
    /// emits many NewListenAddr) collapses into one rebuild.
    last_rebootstrap: Option<tokio::time::Instant>,
    /// Debounced reactive-rebootstrap deadline. A real (non-loopback,
    /// non-circuit) listener change sets this to now+debounce; the heal ticker
    /// fires the rebuild once it's due, so a burst settles into one heal.
    pending_rebootstrap_at: Option<tokio::time::Instant>,
    /// When the connectivity watchdog first observed 0 connected peers (None =
    /// healthy). Sustained degradation past the grace window triggers a
    /// rebootstrap — the wake-from-sleep / roam catch-all.
    degraded_since: Option<tokio::time::Instant>,
    /// How many times connectivity was rebuilt (metric / log).
    rebootstrap_count: u64,
    /// #42 follow-up (zombie connections): consecutive proxy outbound *path*
    /// failures (timeout / closed / dial / io) per peer. During the live roam
    /// test the consumer kept dispatching onto dead pre-roam connections for
    /// 6+ minutes — `send_request` picks ANY existing connection, and zombie
    /// TCP/circuit conns linger long after the peer left that network. When a
    /// peer's streak reaches `ZOMBIE_FAILURE_THRESHOLD`, its connections are
    /// force-closed and a fresh relay redial is issued so the next dispatch
    /// rides a live path. Reset on any successful response.
    proxy_failure_streak: HashMap<PeerId, u32>,
    /// #43-W1: count of auto QUIC-v6 hole-punch dials issued (pairs with the
    /// `direct_quic_v6` tier-success metric to show punches that actually land).
    quic_v6_holepunch_dials: u64,
    /// WS-F F-4: peer-relay leech table (None unless peer-relay mode is on).
    /// The RelayServer event handler records byte-cap cap-outs here.
    peer_relay_leech: Option<std::sync::Arc<std::sync::Mutex<crate::relay::LeechTable>>>,
}

/// PR-3: upper bound on pending inbound gossip messages.
/// The swarm-wide event rate is tiny (one ``PEER_DEAD`` per real failure,
/// plus the occasional ``REQUEST_HOLE_PUNCH``) so a soft cap of 256 is
/// roughly an hour of breathing room before oldest-drop kicks in.
const GOSSIP_INBOUND_QUEUE_MAX: usize = 256;

/// R-DHT-1 (gossip provider PEX): the gossipsub envelope `type` a provider uses
/// to advertise its signed `PeerRecord` swarm-wide. Consumers fast-path this in
/// Rust (verify + author-check + cache into `known_peers`) so discovery keeps
/// working even when the Kademlia DHT is fully degraded — BitTorrent's PEX
/// property. Travels on the same single topic as the other control events.
pub const PROVIDER_ANNOUNCE_TYPE: &str = "PROVIDER_ANNOUNCE";

/// How old a gossip message may be and still be forwarded (#7): the gossip duplicate window
/// ([`crate::swarm::GOSSIP_DUPLICATE_CACHE`], 300 s) less a minute for clocks that disagree. Every
/// node that saw a message saw it no longer ago than its age, so a copy forwarded within this is
/// still in their duplicate caches and dropped there; one forwarded later (by a node waking from a
/// pause longer than the window) would be taken as new and flooded again. Older messages are still
/// used where they arrive (a record is accepted up to an hour old), just not passed on.
pub const GOSSIP_FORWARD_MAX_AGE_MS: u64 = 240_000;

/// Whether a gossip message (parsed) is fresh enough to forward ([`GOSSIP_FORWARD_MAX_AGE_MS`]): by
/// its record's signed time for an announce, by its `timestamp` (seconds) for a notice. One that
/// carries no time (an older node's) is forwarded, as before.
pub fn gossip_forwardable(v: &serde_json::Value, now_ms: u64) -> bool {
    let at_ms = match v.get("type").and_then(|t| t.as_str()) {
        Some(PROVIDER_ANNOUNCE_TYPE) => v.get("record").and_then(|r| r.get("updated_unix_ms")).and_then(|t| t.as_u64()),
        _ => v.get("timestamp").and_then(|t| t.as_u64()).map(|secs| secs.saturating_mul(1000)),
    };
    match at_ms {
        None | Some(0) => true,
        Some(at) => now_ms.saturating_sub(at) <= GOSSIP_FORWARD_MAX_AGE_MS,
    }
}

/// M6 (per-model tombstone): the gossipsub envelope `type` a provider publishes to
/// withdraw a *single* model it has stopped serving (e.g. the operator toggled it off
/// in the desktop) while the node itself stays up serving its other models. Consumers
/// fast-path this in Rust — author-check + evict just the `(peer, model)` entry from
/// `known_peers` — so an un-shared model disappears from browse lists immediately
/// instead of lingering out its ~300s discover-record TTL. Distinct from `PEER_DEPARTED`,
/// which evicts the *whole* peer on clean shutdown. Purely additive: a node that predates
/// this type ignores the message and keeps its TTL-expiry behaviour.
pub const MODEL_WITHDRAWN_TYPE: &str = "MODEL_WITHDRAWN";

/// A bootstrap's notice that a provider it held in its registry has had no connection to it for a
/// while (a crash, a pulled cable: nothing the provider could announce itself). Fields:
/// `libp2p_peer_id`, `last_record_ms` (the newest record time the bootstrap held for it; 0 for an
/// undated one) and `timestamp` (unix seconds). GPU test 2026-10-30: without it, a consumer that
/// never connected to a dead provider listed it for up to ~10 min (300 s record TTL + 300 s sticky
/// browse list).
pub const PROVIDER_GONE_TYPE: &str = "PROVIDER_GONE";
/// Distinct bootstraps that must report a provider gone before a consumer drops it (fewer if it
/// knows fewer): one bootstrap losing its own path to a provider is not the provider dying.
const PROVIDER_GONE_QUORUM: usize = 2;
/// How old a `PROVIDER_GONE` may be, and how long reports are kept while the quorum gathers.
pub const PROVIDER_GONE_MAX_AGE_SECS: u64 = 120;
/// Providers with reports gathering at most (the oldest go first).
const MAX_PROVIDER_GONE_PENDING: usize = 4096;
/// How long a provider reported gone stays remembered (see `LoopState::gone_providers`): past the
/// DHT record TTL and the registry TTL (300 s each), so no stale copy outlives it.
const GONE_MEMORY_MS: u64 = 600_000;

/// Whether `record` is from a provider reported gone and no newer than what was reported then.
/// Undated records (older nodes) can't be told apart from a fresh announce, so they're never
/// refused here — refusing them would hide such a provider for the whole memory after it came
/// back; they only get the receive-time eviction. Pure.
fn is_gone_record(gone: &HashMap<String, (u64, u64)>, record: &PeerRecord, now_ms: u64) -> bool {
    match gone.get(&record.libp2p_peer_id) {
        Some((last, first)) if now_ms.saturating_sub(*first) < GONE_MEMORY_MS => {
            record.updated_unix_ms != 0 && record.updated_unix_ms <= *last
        }
        _ => false,
    }
}

/// M6/F1 (replay hardening): how far a `MODEL_WITHDRAWN` message's `timestamp` may be from the
/// receiver's clock (either direction) and still be honoured. The timestamp lives inside the
/// signed gossip payload, so an attacker replaying a captured withdrawal cannot refresh it — once
/// the original is older than this window the replay is ignored, while a legitimate re-publish
/// (the provider re-issues over a few announce passes, each a fresh signed message) always carries
/// a current timestamp and passes. The window is two-sided to tolerate modest clock skew between
/// nodes; it is deliberately generous (a false-reject merely falls back to the ~300s TTL, and a
/// false-accept is a bounded browse-list flip) and matches the 120s re-announce cadence.
pub const MODEL_WITHDRAWN_MAX_AGE_SECS: u64 = 120;

/// R-DHT-1 audit fix: how long a `known_peers` entry we are NOT connected to may
/// survive in the reaper. A PEX-learned provider is, by definition, one we have
/// no live connection to (we heard it over gossip via a relay) — reaping it
/// purely on connection status defeated gossip discovery. We instead keep it
/// while it's *fresh* (its signed `updated_unix_ms` is within this window),
/// matching the 300 s DHT record TTL; a provider that stops (re)announcing then
/// ages out, while a live one is kept refreshed by each gossip.
const KNOWN_PEER_TTL_MS: u64 = 300_000;
/// How old a `PEER_DEPARTED` may be and still be acted on: the gossip forward window (a copy can
/// still be travelling that long), no longer.
const PEER_DEPARTED_MAX_AGE_SECS: u64 = GOSSIP_FORWARD_MAX_AGE_MS / 1000;

/// Evict the records of `libp2p_peer_id` its departure at `departed_at_ms` (its signed time) is
/// newer than, or that carry no time (an older node's); one it signed since (it came back) stays.
/// Returns how many went.
fn evict_departed(known_peers: &mut HashMap<String, PeerRecord>, libp2p_peer_id: &str, departed_at_ms: u64) -> usize {
    let before = known_peers.len();
    known_peers.retain(|_, r| r.libp2p_peer_id != libp2p_peer_id || (r.updated_unix_ms != 0 && r.updated_unix_ms > departed_at_ms));
    before - known_peers.len()
}

/// How long a stopping node keeps its swarm running after publishing its departure, so the notice
/// is sent before it goes (#19).
const DEPARTURE_FLUSH: std::time::Duration = std::time::Duration::from_millis(800);

/// How long a provider's records outlive our last connection to it (#30). A connection that drops
/// is usually back within seconds (the next request or a redial reopens it), and the provider with
/// it; deleting its records at once left a gateway answering "no provider" until the provider's
/// next announcement, up to two minutes later. A provider that really left goes after this (a
/// departure notice removes it at once), checked every [`REAPER_EVERY`].
const LOST_PEER_GRACE_MS: u64 = 30_000;
/// How often the reaper runs.
const REAPER_EVERY: std::time::Duration = std::time::Duration::from_secs(15);

/// Whether the reaper keeps a provider record: while we're connected to the provider; not once we
/// lost our connection to it [`LOST_PEER_GRACE_MS`] ago with no record from it since; otherwise
/// for [`KNOWN_PEER_TTL_MS`] after we last received the record.
fn keep_known_peer(connected: bool, received_at_ms: Option<u64>, lost_at_ms: Option<u64>, now_ms: u64) -> bool {
    if connected {
        return true;
    }
    if let Some(lost) = lost_at_ms {
        let heard_since = received_at_ms.is_some_and(|at| at > lost);
        if !heard_since && now_ms.saturating_sub(lost) >= LOST_PEER_GRACE_MS {
            return false;
        }
    }
    received_at_ms.is_some_and(|at| now_ms.saturating_sub(at) < KNOWN_PEER_TTL_MS)
}

/// [`keep_known_peer`] for a node that may be `idle`. While idle no gossip renews records, so their
/// plain age says nothing and they are kept (they age on from waking, [`resume_ages`]); but a
/// provider whose connection was lost before the node went idle, and not heard from within
/// [`LOST_PEER_GRACE_MS`], is gone as when awake. Keeping every record while idle kept those for as
/// long as the node stayed idle (adversarial review 29 Nov).
fn keep_known_peer_when(idle: bool, connected: bool, received_at_ms: Option<u64>, lost_at_ms: Option<u64>, now_ms: u64) -> bool {
    if !idle {
        return keep_known_peer(connected, received_at_ms, lost_at_ms, now_ms);
    }
    if connected {
        return true;
    }
    !lost_at_ms.is_some_and(|lost| !received_at_ms.is_some_and(|at| at > lost) && now_ms.saturating_sub(lost) >= LOST_PEER_GRACE_MS)
}

/// How far in the future a provider record's signed time may be (clock skew) before it is refused,
/// so a far-future one can't stay "newest" (round 8 N8-2); the same limit as the DHT's
/// [`dht::MAX_RECORD_FUTURE_MS`]. The reaper ages records by when we received them.
const MAX_RECORD_SKEW_MS: u64 = dht::MAX_RECORD_FUTURE_MS;
/// Provider records kept per libp2p id (one per model it serves); past it, its least recently
/// received goes. Above any one machine's model list, so a big library doesn't churn (C9-3).
const MAX_KNOWN_RECORDS_PER_PEER: usize = 256;
/// Provider records kept overall; past it, the least recently received goes.
const MAX_KNOWN_RECORDS: usize = 16_384;

/// Cache a verified provider record in `state.known_peers`, stamped received now: refused (`None`)
/// when it is dated too far ahead, over an hour old, or older than the one held; else
/// `Some(whether it is new)`. Bounded per peer and overall by
/// receive time (round 9 C9-1: a record's own time is 0 from most nodes), never evicting this
/// node's own records.
fn install_known_peer(state: &mut LoopState, record: &PeerRecord, now_ms: u64) -> Option<bool> {
    if is_gone_record(&state.gone_providers, record, now_ms) {
        return None;
    }
    let installed = install_known_peer_in(&mut state.known_peers, &mut state.known_received, &state.local_libp2p, record, now_ms);
    // A duplicate says nothing new about the provider (it may be a replay): no side effects.
    if matches!(installed, Some(Install::New | Install::Renewed)) {
        // It signed this after a dial to it failed: it's (back) up, so let the next forward dial.
        if let Ok(pid) = record.libp2p_peer_id.parse::<PeerId>() {
            if state.relay_dial_backoff.get(&pid).is_some_and(|b| record.updated_unix_ms > b.set_unix_ms) {
                state.relay_dial_backoff.remove(&pid);
            }
        }
        note_model_seen(&mut state.model_seen, &record.model_id, &record.libp2p_peer_id, std::time::Instant::now());
    }
    installed.map(|i| i == Install::New)
}

/// What [`install_known_peer_in`] did with a record it accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Install {
    /// Not cached before.
    New,
    /// Replaced a held record with a newer one (or renewed an undated one): the provider is alive.
    Renewed,
    /// The same dated record again (a re-forwarded or replayed copy): kept as it was, renews nothing.
    Duplicate,
}

fn install_known_peer_in(
    known: &mut HashMap<String, PeerRecord>,
    received: &mut HashMap<String, u64>,
    local: &str,
    record: &PeerRecord,
    now_ms: u64,
) -> Option<Install> {
    if record.updated_unix_ms > now_ms.saturating_add(MAX_RECORD_SKEW_MS) {
        return None;
    }
    // Callers verify first (dht::verify_peer_record includes this); kept here too so no path can
    // cache a record with an odd model name.
    if dht::check_record_content(record).is_err() || dht::check_record_age(record, now_ms).is_err() {
        return None;
    }
    let key = known_peer_key(record);
    // Never older over newer, and only a NEWER record renews the reaper's clock: a re-forwarded or
    // replayed copy of a provider's last announce (gossip, a DHT store, a registry reply) would
    // otherwise keep a dead provider listed forever, or put a roamed provider's old address back
    // (review 2026-10-30). Records from nodes that don't date them (time 0) renew on receipt, as
    // before, until those nodes are gone.
    if let Some(held) = known.get(&key) {
        if record.updated_unix_ms < held.updated_unix_ms {
            return None;
        }
        if record.updated_unix_ms == held.updated_unix_ms && record.updated_unix_ms != 0 {
            return Some(Install::Duplicate);
        }
    }
    let is_new = !known.contains_key(&key);
    if is_new {
        if received.len() > known.len() {
            received.retain(|k, _| known.contains_key(k)); // entries removed elsewhere
        }
        let oldest = |known: &HashMap<String, PeerRecord>, received: &HashMap<String, u64>, same_peer: bool| {
            known
                .iter()
                .filter(|(_, r)| r.libp2p_peer_id != local && (!same_peer || r.libp2p_peer_id == record.libp2p_peer_id))
                .min_by_key(|(k, _)| received.get(*k).copied().unwrap_or(0))
                .map(|(k, _)| k.clone())
        };
        if record.libp2p_peer_id != local
            && known.values().filter(|r| r.libp2p_peer_id == record.libp2p_peer_id).count() >= MAX_KNOWN_RECORDS_PER_PEER
        {
            if let Some(k) = oldest(known, received, true) {
                known.remove(&k);
                received.remove(&k);
            }
        }
        if known.len() >= MAX_KNOWN_RECORDS {
            if let Some(k) = oldest(known, received, false) {
                known.remove(&k);
                received.remove(&k);
            }
        }
    }
    received.insert(key.clone(), now_ms);
    known.insert(key, record.clone());
    Some(if is_new { Install::New } else { Install::Renewed })
}

/// C11: how long a *completed* `discover` for a model stays fresh enough to answer from the
/// `known_peers` cache without asking the registry again. Coalesces a request burst (a chat
/// session / an agent loop) so only ~1 request per window pays the lookup (the DHT lookup it was
/// written for went with phase 4). A miss no longer waits on the lookup when providers are already known (see
/// `handle_discover`), so this sets how often a model in use is re-resolved in the background:
/// kept short so a provider only the DHT knows (cross-NAT) shows up promptly. Failover + the
/// reaper cover a stale hit, and a net-generation change invalidates it outright.
const DISCOVER_CACHE_TTL_MS: u64 = 30_000;

/// Current wall-clock time in Unix milliseconds (0 if the clock is before the
/// epoch, which never happens in practice).
fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl LoopState {
    fn new() -> Self {
        Self {
            nat_info: NatInfo {
                nat_type: "unknown".into(),
                external_ip: String::new(),
                external_ipv4: String::new(),
                external_ipv6: String::new(),
                external_port: 0,
                is_public: false,
            },
            ipv6_capable: probe_ipv6_capable(),
            known_peers: HashMap::new(),
            withdrawn_models: HashMap::new(),
            provider_gone: HashMap::new(),
            gone_providers: HashMap::new(),
            model_seen: HashMap::new(),
            known_received: HashMap::new(),
            lost_at_ms: HashMap::new(),
            local_libp2p: String::new(),
            discover_cache: HashMap::new(),
            discover_wait_for_lookup: HashMap::new(),
            discover_seq: 0,
            discover_lookups: HashMap::new(),
            discover_by_request: HashMap::new(),
            discover_waiting: Vec::new(),
            swarm_get_waiting: Vec::new(),
            conn_remote_addrs: HashMap::new(),
            last_addr_loss: None,
            external_addrs: Vec::new(),
            upnp_external_addrs: std::collections::HashSet::new(),
            autonat_private: false,
            kad_server_mode: false, // nodes start as Kad clients (R-DHT-2)
            relay_addrs: Vec::new(),
            pending_proxy: HashMap::new(),
            proxy_inflight: HashMap::new(),
            proxy_request_peer: HashMap::new(),
            proxy_waiting: HashMap::new(),
            pending_registry: HashMap::new(),
            swarm_net: Default::default(),
            // Tests build their state here: held, as before phase 2b.
            consumer_mode: crate::on_demand::ConsumerConnection::Held,
            idle_gate: Default::default(),
            last_use: std::time::Instant::now(),
            catalogue: Default::default(),
            catalogue_supported: false,
            pull: None,
            next_pull_at: std::time::Instant::now() + crate::on_demand::PULL_MIN,
            pull_turn: 0,
            pull_failures: 0,
            no_catalogue: Default::default(),
            catalogue_busy: Default::default(),
            provides: false,
            idle_since_ms: None,
            net_changed_while_idle: false,
            pending_catalogue: HashMap::new(),
            refresh_waiters: Vec::new(),
            registry_waiting: Vec::new(),
            woke_at: None,
            record_relay_dials: Default::default(),
            named_relay_failed: HashMap::new(),
            wake_dials: Default::default(),
            local_grpc_port: 50051,
            inbound_proxy_channels: HashMap::new(),
            pending_sent: HashMap::new(),
            inbound_proxy_counter: 0,
            pending_relay_forwards: Vec::new(),
            dials_in_flight: HashMap::new(),
            relay_dial_backoff: HashMap::new(),
            pinned: Default::default(),
            in_use_redials: HashMap::new(),
            relay_close_deadline: HashMap::new(),
            v4_close_deadline: HashMap::new(),
            quic_dup_close_deadline: HashMap::new(),
            dcutr_successes: 0,
            dcutr_failures: 0,
            punch: crate::punch::PunchBook::default(),
            own_addrs: None,
            observe: None,
            router: None,
            #[cfg(feature = "test-hooks")]
            router_rewrite: Vec::new(),
            observe_targets: HashMap::new(),
            retry: None,
            retry_book_live: None,
            tcp_guard: None,
            tcp_home: None,
            bootstrap_dial_marks: Default::default(),
            tcp_bootstrap_dials: HashMap::new(),
            quic_bootstrap_dials: HashMap::new(),
            tcp_reserve_again: None,
            tcp_reserve_gap: None,
            tcp_quic_move: None,
            held_relay_dials: Vec::new(),
            retry_circuit_dials: HashMap::new(),
            enable_connection_reversal: false,
            no_openhydra_relays: false,
            reversal_attempts: HashMap::new(),
            reversal_pending: std::collections::HashSet::new(),
            reversal_dials: 0,
            reversal_successes: 0,
            tier_connect_success: std::collections::HashMap::new(),
            peer_connections: HashMap::new(),
            local_link_peers: HashMap::new(),
            relay_self_addrs: HashMap::new(),
            relay_dialled_addrs: HashMap::new(),
            lan_dialer: crate::mdns::LanDialer::new(),
            lan_announce: LanAnnounce::default(),
            local_proxy_replies: HashMap::new(),
            last_repunch: HashMap::new(),
            peer_quic_addrs: HashMap::new(),
            quic_holepunch_attempts: HashMap::new(),
            dcutr_event_queue: VecDeque::new(),
            tunnel_close_queue: VecDeque::new(),
            gossip_inbound_queue: std::collections::VecDeque::new(),
            relay_reservation_retries: HashMap::new(),
            relay_listeners: HashMap::new(),
            relay_ping_failures: HashMap::new(),
            lan_announced: std::collections::HashSet::new(),
            relay_conns: HashMap::new(),
            announced: false,
            reservation_seen: false,
            reannounced_for_reservation_at: None,
            reannounce_for_reservation_due_at: None,
            gossip_peer_seen: false,
            relayed_conns: HashMap::new(),
            relayed_ping_failures: HashMap::new(),
            responses_writing: HashMap::new(),
            startup_dials: Vec::new(),
            startup_dials_until: None,
            relay_v6_quic_conns: HashMap::new(),
            relay_v6_quic_dialled: Default::default(),
            relay_v6_quic_p1: Default::default(),
            relay_v6_quic_close_at: HashMap::new(),
            direct_refused: Default::default(),
            // Tests build their state here: every relay, as before phase 2. A node gets its own
            // policy from its config (`run_event_loop`).
            reserve_policy: crate::relay::ReservePolicy::AllRelays,
            reserving: true,
            swarm_reach: 0,
            relay_connected_at: HashMap::new(),
            hold: crate::bootstrap_hold::BootstrapHold::default(),
            home_file: None,
            bootstrap_up_since: HashMap::new(),
            relayed_via: HashMap::new(),
            observed: Default::default(),
            hold_swept_at: None,
            hold_relay_dial_at: None,
            hold_home_missing: None,
            hold_remeasure_at: None,
            hold_remeasure_probe: None,
            reannounced_for_bootstrap_at: None,
            clock_skew: Default::default(),
            unconfirmed: Default::default(),
            snapshot_rate: Default::default(),
            snapshot_hourly: Default::default(),
            snapshot_source: Default::default(),
            pending_snapshots: HashMap::new(),
            snapshot_due: false,
            relay_avoid: HashMap::new(),
            dialled_direct_since: HashMap::new(),
            resendable: HashMap::new(),
            refused_conns: HashMap::new(),
            resend_queue: Vec::new(),
            held_failures: Vec::new(),
            released_listeners: Default::default(),
            record_named_relay: None,
            punch_window: (std::time::Instant::now(), 0),
            relay_hints_given: std::collections::HashSet::new(),
            // #42: set to the shared handle in run_event_loop; a real interface
            // change or watchdog rebuild bumps it.
            bootstrap_peers: Vec::new(),
            bootstrap_fallback: HashMap::new(),
            bootstrap_fallback_at: HashMap::new(),
            bootstrap_first_failed: Default::default(),
            bootstrap_dial_ids: Default::default(),
            ingress_caps: Default::default(),
            app_peers: Default::default(),
            kad_idle_peers: Default::default(),
            kad_idle_code_peers: Default::default(),
            quic_close: Default::default(),
            idle_closed: Default::default(),
            relay_reserved: Default::default(),
            relay_circuits: Default::default(),
            last_idle_sweep: std::time::Instant::now(),
            idle_closes: 0,
            relays: Vec::new(),
            net_generation: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            peer_rtts: Arc::new(crate::rtt::PeerRtts::default()),
            reserved_circuits: std::collections::HashSet::new(),
            last_rebootstrap: None,
            pending_rebootstrap_at: None,
            degraded_since: None,
            rebootstrap_count: 0,
            proxy_failure_streak: HashMap::new(),
            quic_v6_holepunch_dials: 0,
            peer_relay_leech: None,
        }
    }
}

/// Run the swarm event loop until shutdown.
pub async fn run_event_loop(
    mut swarm: libp2p::Swarm<OpenHydraBehaviour>,
    mut cmd_rx: mpsc::Receiver<SwarmCommand>,
    proxy_queue: Arc<SharedProxyQueue>,
    bootstrap_peers: Vec<(PeerId, Multiaddr)>,
    // The relays to reserve on and dial through (`relay::relay_addrs`).
    relays: Vec<Multiaddr>,
    keypair: libp2p::identity::Keypair,
    // WS-F F-4: shared leech table for the peer-relay server (None unless this
    // node opted into peer-relay mode). The RelayServer event handler records
    // byte-cap cap-outs into it; the relay::Config's LeechRateLimiter reads it.
    peer_relay_leech: Option<std::sync::Arc<std::sync::Mutex<crate::relay::LeechTable>>>,
    // R-DHT-6: where to persist/reload the Kademlia routing table. `None`
    // disables persistence (e.g. tests). Set by `start_node` to a file beside
    // the identity key.
    routing_cache_path: Option<std::path::PathBuf>,
    // Tier-2 connection reversal flag (NodeConfig.enable_connection_reversal).
    enable_connection_reversal: bool,
    // #42: shared network-generation counter. Bumped on every `rebootstrap()`
    // so the provider run-loop can re-announce its DHT record (fresh relay
    // addresses, same pinned PeerId) the moment connectivity is rebuilt.
    net_generation: Arc<std::sync::atomic::AtomicU64>,
    // The latest ping round trip to each peer, shared with the handle.
    peer_rtts: Arc<crate::rtt::PeerRtts>,
    // #43-W2: opt-in PCP v6 firewall-pinhole wiring (None = disabled).
    pcp_bind: Option<crate::pcp::PcpBind>,
    // The own provider's loopback addresses (`crate::pinned`), shared with the Kademlia filter.
    pinned: crate::pinned::PinnedPeers,
    // The peers this node really uses (requests, push streams), shared with the push streams.
    app_peers: crate::kad_idle::AppPeers,
    // The code each QUIC connection will be closed with, shared with the transport.
    quic_close: crate::kad_idle::QuicCloseCodes,
    // Which relays to reserve on (phase 2).
    reserve_policy: crate::relay::ReservePolicy,
    // Whether an idle consumer closes its connections (phase 2b).
    consumer_mode: crate::on_demand::ConsumerConnection,
    // Whether this node runs as a provider (`NodeConfig::provides`).
    provides: bool,
) {
    let mut state = LoopState::new();
    state.reserve_policy = reserve_policy;
    state.provides = provides;
    state.direct_refused = swarm.behaviour().ip_limits.refused_peers();
    state.consumer_mode = consumer_mode;
    state.idle_gate = swarm.behaviour().ip_limits.idle_gate();
    // A provider reserves from start-up (as its relays connect), not from its first announce: one
    // sharing only private or device-scoped models never announces globally (adversarial review
    // 29 Nov: it never reserved, so nobody behind NAT could reach it).
    state.reserving = reserve_policy == crate::relay::ReservePolicy::AllRelays || provides;
    state.pinned = pinned;
    state.app_peers = app_peers;
    state.quic_close = quic_close;
    state.local_libp2p = swarm.local_peer_id().to_base58();
    state.enable_connection_reversal = enable_connection_reversal;
    state.no_openhydra_relays = crate::relay::openhydra_relays_disabled();
    state.peer_relay_leech = peer_relay_leech; // WS-F F-4
    // #42: retain the bootstrap list + share the generation counter so
    // `rebootstrap()` can re-dial and signal the provider on a network change.
    state.bootstrap_peers = bootstrap_peers.clone();
    state.relays = relays;
    state.net_generation = net_generation;
    // Phase 3: with two or more bootstraps, hold the nearest (remembered beside the routing cache).
    state.home_file = routing_cache_path.as_ref().map(|p| p.with_extension("home"));
    let remembered = state.home_file.as_deref().and_then(|p| crate::bootstrap_hold::load_home(p, now_unix_ms() / 1000));
    let hold_on = crate::on_demand::distinct_bootstraps(&bootstrap_peers).len() >= 2;
    state.hold = crate::bootstrap_hold::BootstrapHold::new(hold_on, remembered);
    // Spreading (7 Dec 2026): the signed bootstrap list's regions, for the bootstraps this node has.
    let regions: std::collections::HashMap<PeerId, String> = crate::on_demand::distinct_bootstraps(&bootstrap_peers)
        .into_iter()
        .filter_map(|b| Some((b, crate::bootstrap_list::region_of(&b)?)))
        .collect();
    if hold_on && !regions.is_empty() {
        info!(n = regions.len(), "phase 3: spreading over the bootstraps of the nearest region");
        state.hold.set_spread(*swarm.local_peer_id(), regions);
    }
    new_hold_race(&mut state, std::time::Instant::now(), &[]);
    if hold_on {
        info!(?remembered, "phase 3: holding the nearest bootstrap");
    }
    state.peer_rtts = peer_rtts;
    // Hole-punch plan work item A: the address book `build_swarm` made for this node (if it is on).
    state.own_addrs = crate::own_addrs::registered(swarm.local_peer_id());
    if let Some(book) = &state.own_addrs {
        let public = on_public_network(&state);
        book.with(|b, _| b.set_public_network(public));
        info!(public, "hole punch: offering addresses from the verified address book");
        // Work item B feeds that book.
        if crate::observe_dial::enabled(&crate::punch::config()) {
            state.observe = Some(crate::observe_dial::ObserveDials::new());
            info!("hole punch: a fresh QUIC address before each punch (observation dials, at most 4 a minute, 24 an hour)");
        }
        // Work item E reads it.
        if crate::router_kind::enabled(&crate::punch::config()) {
            state.router = Some(crate::router_kind::RouterKind::new());
            info!("hole punch: measuring the router kind from what two or more bootstraps see (acted on only when two measurements agree)");
        }
        // Work item C reads it (`build_swarm` switched DCUtR's own start off to match).
        if crate::punch_retry::enabled(&crate::punch::config()) {
            let sw = crate::punch::PunchSwitches::from_config(&crate::punch::config());
            let seed = rand::random::<u64>();
            state.retry = Some(crate::punch_retry::Procedures::new(
                seed,
                crate::punch_retry::Os::this(),
                crate::punch_retry::Extras { hold_relay_dial: sw.hold_relay_dial, retry_circuit: sw.retry_circuit },
            ));
            info!(hold_relay_dial = sw.hold_relay_dial, retry_circuit = sw.retry_circuit, "hole punch: a failed punch is tried again on the same relayed connection");
        }
    }
    // Hole-punch plan work item D: the TCP guard `build_swarm` put under libp2p-tcp (if it is on).
    state.tcp_guard = crate::tcp_guard::registered(swarm.local_peer_id());
    if state.tcp_guard.is_some() {
        state.tcp_home = Some(crate::listen_port::HomeRepair::with_seed(rand::random::<u64>()));
        info!("hole punch: TCP repairs on (punch dials from the listening port only; the home connection kept on it)");
    }
    // Cover the startup window with the rebootstrap cooldown: the inline startup
    // sequence below IS a bootstrap, so a reactive trigger from the initial
    // NewListenAddr burst must not immediately re-run it.
    state.last_rebootstrap = Some(tokio::time::Instant::now());

    // #43-W2: opt-in PCP v6 firewall-pinhole maintainer. When an operator
    // supplied the CPE gateway, spawn a task that periodically opens our listen
    // ports inbound on the global v6 and reports each confirmed external addr
    // over `pcp_candidate_rx`; the select arm below adds them as external
    // addresses so AutoNAT probes them (→ promotion), mirroring the UPnP path.
    let (pcp_candidate_tx, mut pcp_candidate_rx) = mpsc::unbounded_channel::<Multiaddr>();
    if let Some(bind) = pcp_bind {
        if bind.ports.is_empty() {
            warn!(gateway = %bind.gateway, "pcp: no concrete listen ports to pinhole; PCP disabled");
        } else {
            info!(gateway = %bind.gateway, ports = ?bind.ports,
                "pcp: starting v6 firewall-pinhole maintainer (#43-W2)");
            tokio::spawn(crate::pcp::run_maintainer(bind.gateway, bind.ports, pcp_candidate_tx));
        }
    }

    // The Kademlia bootstrap (populate the routing table from the bootstrap peers) starts once the
    // startup dials below are out (P2): it dials the bootstraps itself when they aren't connected or
    // being dialled yet, and its dials, made before the listen addresses come up, would leave from
    // ephemeral ports (2026-10-29 retest: 3 of 4 bootstraps saw such a second connection).

    // Explicitly dial every bootstrap peer to force a direct connection.
    // kademlia.add_address() only populates the routing table — it does
    // NOT guarantee a connection.  Without an explicit dial the swarm
    // may never establish a direct QUIC link and will fall back to relay.
    // P2: TCP dials wait for a TCP listen address to dial from (see `startup_dials_ready`).
    // #4: one address family per bootstrap (IPv4, else IPv6; see `bootstrap_dial_plan`).
    let (startup_plan, fallback) = bootstrap_dial_plan(&bootstrap_peers, &state.bootstrap_first_failed, BOOTSTRAP_PREFER_V6);
    state.bootstrap_fallback = fallback;
    for (peer_id, addr) in &startup_plan {
        // (Not a v6 one on a host without working IPv6: it fails at once anyway, and waiting for a v6
        // listen address that never comes would hold up the Kademlia bootstrap.)
        if matches!(dial_transport(addr), Some((v6, _, false)) if state.ipv6_capable || v6 != Some(true)) {
            state.startup_dials.push((*peer_id, addr.clone()));
            continue;
        }
        let dial_addr = addr.clone().with(libp2p::multiaddr::Protocol::P2p(*peer_id));
        info!(%peer_id, %dial_addr, "bootstrap_dial: explicitly dialing bootstrap peer");
        let opts = bootstrap_dial_opts(*peer_id, addr);
        arm_bootstrap_fallback(&mut state, *peer_id);
        if let Err(e) = dial_bootstrap_marked(&mut swarm, &mut state, opts) {
            warn!(%peer_id, %dial_addr, %e, "bootstrap_dial: failed");
        }
    }
    if state.startup_dials.is_empty() {
        start_kad_bootstrap(&mut swarm);
    } else {
        state.startup_dials_until = Some(tokio::time::Instant::now() + STARTUP_DIAL_WAIT);
    }

    // R-DHT-6: warm-start the routing table from the persisted cache so a fresh
    // process rejoins with known-good contacts instead of leaning entirely on the
    // bootstrap relays. Best-effort: a missing/corrupt cache just yields nothing.
    if let Some(ref cache_path) = routing_cache_path {
        let warm = routing_cache::load(cache_path);
        let n = warm.len();
        for (peer_id, addr) in warm {
            // A relayed entry (from a cache written before the 20 Nov identify rule) is a peer that
            // doesn't answer DHT requests: kept for our own dials only.
            if addr.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)) {
                swarm.behaviour_mut().address_book.insert(peer_id, addr);
            } else {
                swarm.behaviour_mut().kademlia.add_address(&peer_id, addr);
            }
        }
        if n > 0 {
            info!(contacts = n, ?cache_path, "R-DHT-6: warm-started routing table from cache");
        }
    }

    // Relay reservations are requested after a short delay (see below)
    // to ensure Kademlia has connected to the bootstrap peers first.
    // The relay client behaviour sends the reservation request on an
    // existing connection — without one, it dials via TCP which doesn't
    // install the relay reservation handler.
    let mut relay_reservation_pending = true;
    let relay_reservation_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);

    // Bootstrap peer retry: periodically re-dial user-supplied bootstrap
    // peers (non-relay) that haven't established a direct connection.
    // This enables simultaneous-open hole-punching: both peers keep
    // dialing each other until both outbound packets cross in-flight
    // and punch through both NATs.  Only user-supplied peers (those
    // whose address is NOT a known relay IP) are retried.
    let non_relay_bootstrap: Vec<(PeerId, Multiaddr)> = bootstrap_peers
        .iter()
        .filter(|(_, addr)| {
            let addr_str = addr.to_string();
            let ip = extract_ip_from_multiaddr_str(&addr_str);
            let is_relay = ip
                .as_ref()
                .map(|ip| crate::relay::is_bootstrap_relay_ip(ip))
                .unwrap_or(false);
            !is_relay
        })
        .cloned()
        .collect();
    let mut bootstrap_retry_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(15);
    // Phase 7.2: Cap bootstrap retries at 20 to prevent infinite loops.
    let mut bootstrap_retry_count: u32 = 0;
    const MAX_BOOTSTRAP_RETRIES: u32 = 20;

    // Phase 1.4: Periodic known_peers reaper — safety net that catches
    // ghosts missed by individual eviction paths (1.1, 1.2, 1.3, 1.6, 1.7).
    let mut reaper_interval = tokio::time::interval(REAPER_EVERY);
    reaper_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // C-N1: grace-window sweep — closes a peer's relay connection(s) once its
    // direct path has survived RELAY_CLOSE_GRACE, so request_response can no
    // longer arbitrarily pin traffic to the (slower) relay.
    let mut relay_close_ticker = tokio::time::interval(RELAY_CLOSE_TICK);
    relay_close_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // R-DHT-6: periodically snapshot the routing table to disk (BitTorrent-style)
    // so the next start warm-rejoins. 5 min cadence — frequent enough to capture
    // a useful contact set, infrequent enough to be negligible I/O. First tick
    // fires immediately; we skip persisting an empty table on that one.
    let mut routing_save_ticker = tokio::time::interval(std::time::Duration::from_secs(300));
    routing_save_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // R-DHT-4: periodically re-assert UPnP-mapped external addresses. The IGD
    // behaviour confirms a mapping only once (not on renewal), so if an
    // AutoNAT-`Private` demotion retracted the address, nothing would restore it
    // until a full remap. This ticker re-adds any tracked UPnP address that has
    // fallen out of the confirmed set — but ONLY while AutoNAT is not asserting
    // `Private` (a genuinely-broken map keeps AutoNAT at `Private`, so it is never
    // re-promoted into a black hole). 120 s ≫ AutoNAT's confidence-latch time, so
    // AutoNAT always wins the race against a truly-unreachable map.
    let mut upnp_reassert_ticker = tokio::time::interval(std::time::Duration::from_secs(120));
    upnp_reassert_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // F6: B5's periodic re-listen was removed. It called `listen_on(circuit)`
    // every 30 min unconditionally, creating a NEW listener each time without
    // closing the old one (~144 leaked listeners/day → eventual per-peer
    // reservation-cap denial). rust-libp2p's relay::client already auto-renews
    // reservations for active listeners, and the reactive ExpiredListenAddr /
    // ListenerClosed handlers below re-listen if a reservation actually drops —
    // so the periodic re-listen was redundant and leaky.

    // F-5: relay-RESERVATION retry driver — fires often enough to honour the
    // reservation-retry backoff. Each circuit's retry is gated on its own
    // next_attempt_at, so this ticker is cheap (it only acts on due entries).
    let mut relay_retry_ticker = tokio::time::interval(std::time::Duration::from_millis(250));
    relay_retry_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // The LAN announcer's tick.
    let mut discover_ticker = tokio::time::interval(std::time::Duration::from_millis(250));
    discover_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // #42: network-change heal ticker — drives the connectivity watchdog
    // (rebuild after sustained loss of all peers, i.e. wake/roam) and fires any
    // debounced reactive rebootstrap. 5 s is snappy enough to recover a roam
    // within the debounce+grace budget while staying negligible when healthy.
    let mut heal_ticker = tokio::time::interval(std::time::Duration::from_secs(5));
    heal_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        // Retry dialing non-relay bootstrap peers every 15s until connected or retry cap hit.
        if !non_relay_bootstrap.is_empty()
            && !state.idle_gate.is_idle()
            && bootstrap_retry_count < MAX_BOOTSTRAP_RETRIES
            && tokio::time::Instant::now() >= bootstrap_retry_deadline
        {
            bootstrap_retry_count += 1;
            bootstrap_retry_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(15);
            let mut all_connected = true;
            let held = held_bootstraps(&state, std::time::Instant::now());
            // (Q3a's marks end with their dials and by age, not when Phase 3's home moves: 22 Dec,
            // `ss-k3-k0`; see `BootstrapDialMarks`.)
            let d_clock = d_now(&state);
            for (peer_id, addr) in &non_relay_bootstrap {
                let already_direct = state.peer_connections.get(peer_id)
                    .map_or(false, |info| info.has_direct());
                // Phase 3: once a home is held, only the held bootstraps are retried.
                if already_direct || (state.hold.home().is_some() && !held.contains(peer_id)) {
                    continue;
                }
                all_connected = false;
                // Q3a (22 Dec 2026, under work item D's switch): not while a dial of this node's to it
                // is in flight (a wake's redial a moment ago), so a wake never dials its home twice.
                if retry_skips_dialling(d_clock, &mut state.bootstrap_dial_marks, peer_id) {
                    debug!(%peer_id, "bootstrap_retry: a dial to it is in flight; not dialled again");
                    continue;
                }
                let dial_addr = addr.clone().with(libp2p::multiaddr::Protocol::P2p(*peer_id));
                info!(
                    %peer_id, %dial_addr,
                    attempt = bootstrap_retry_count,
                    max = MAX_BOOTSTRAP_RETRIES,
                    "bootstrap_retry: re-dialing (not yet direct)"
                );
                let retry_dial: libp2p::swarm::dial_opts::DialOpts = dial_addr.clone().into();
                let retry_conn = retry_dial.connection_id();
                match swarm.dial_tracked(&mut state.dials_in_flight, retry_dial) {
                    Ok(()) => {
                        if let Some(now) = d_clock {
                            state.bootstrap_dial_marks.dialled(*peer_id, retry_conn, now);
                        }
                    }
                    Err(e) => warn!(%peer_id, %e, "bootstrap_retry: dial failed"),
                }
            }
            // Reset counter when all bootstrap peers are connected.
            if all_connected {
                bootstrap_retry_count = 0;
            }
            if bootstrap_retry_count >= MAX_BOOTSTRAP_RETRIES {
                warn!(
                    "bootstrap_retries_exhausted: gave up after {} attempts, some bootstrap peers unreachable",
                    MAX_BOOTSTRAP_RETRIES
                );
            }
        }
        // P2: startup bootstrap dials that found no TCP listen address to dial from in time go out
        // from a new port, which identify then reports with our listen port.
        if state.startup_dials_until.is_some_and(|t| tokio::time::Instant::now() >= t) {
            state.startup_dials_until = None;
            for (peer_id, addr) in std::mem::take(&mut state.startup_dials) {
                info!(%peer_id, %addr, "bootstrap_dial: no TCP listen address yet, dialing from a new port");
                // Not when it's connected (or being dialled) already: Kademlia may have reached it
                // meanwhile, and a second connection costs the bootstrap ~100–300 KB (27 Nov).
                let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer_id)
                    .addresses(vec![addr.clone()])
                    .condition(libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing)
                    .allocate_new_port()
                    .build();
                arm_bootstrap_fallback(&mut state, peer_id);
                if let Err(e) = dial_bootstrap_marked(&mut swarm, &mut state, opts) {
                    debug!(%peer_id, %addr, %e, "bootstrap_dial: not dialled");
                }
            }
            start_kad_bootstrap(&mut swarm);
        }
        // Delayed relay reservation: wait for Kademlia to connect to
        // bootstrap peers, then request relay reservations via listen_on.
        if relay_reservation_pending && tokio::time::Instant::now() >= relay_reservation_deadline {
            relay_reservation_pending = false;
            // Dedup reservation targets by relay PeerId. BOOTSTRAP_RELAYS lists
            // each relay twice (its v4 AND v6 address). Reserving on the SAME
            // relay peer via both stacks makes libp2p hold ONE reservation per
            // relay peer and EOF the duplicate listener (`listener_closed …
            // Reservation(Io(UnexpectedEof))`, addresses=[]). The F-5 handler
            // then retries that doomed duplicate forever, and each retry
            // disrupts the working reservation to the same relay → permanent
            // reservation churn → the NATted peer never holds a stable
            // reservation and is unreachable via relay. Reserve ONCE per relay
            // (first address wins; v4 is listed first and is universally
            // reachable — and the only option for v6-less peers like cloud T4s).
            reserve_on_relays(&mut swarm, &mut state, "startup");
        }

        tokio::select! {
            // Process commands from Python.
            cmd = cmd_rx.recv() => {
                // Phase 2b: a command that uses the network counts as use, and wakes an idle node.
                if cmd.as_ref().is_some_and(uses_network) {
                    note_use(&mut swarm, &mut state);
                }
                match cmd {
                    Some(SwarmCommand::Announce { record, reply }) => {
                        own_announce_here(&mut state, &record.model_id);
                        handle_announce(&mut swarm, &record, reply, &mut state, &keypair);
                    }
                    Some(SwarmCommand::WithdrawModel { model_id, reply }) => {
                        withdraw_own_here(&mut state, &swarm.local_peer_id().to_base58(), &model_id, std::time::Instant::now());
                        handle_withdraw_model(&mut swarm, &model_id, reply);
                    }
                    Some(SwarmCommand::Discover { model_id, reply }) => {
                        handle_discover(&mut swarm, &model_id, reply, &mut state);
                    }
                    Some(SwarmCommand::InvalidateDiscover { model_id, reply }) => {
                        // C11 bypass: forget this model's cached discovery, and make the next
                        // Discover ask the bootstrap's registry instead of answering from the
                        // providers already known (every one of them just failed for the caller).
                        state.discover_cache.remove(&model_id);
                        // Bounded against junk model ids: when full, a new model just isn't flagged
                        // (its retry answers from known providers) rather than evicting others' flags.
                        state.discover_seq += 1;
                        if state.discover_wait_for_lookup.len() < 4096 || state.discover_wait_for_lookup.contains_key(&model_id) {
                            state.discover_wait_for_lookup.insert(model_id, state.discover_seq);
                        }
                        let _ = reply.send(());
                    }
                    Some(SwarmCommand::QueryRegistry { model_id, reply }) => {
                        handle_query_registry(&mut swarm, &model_id, reply, &mut state);
                    }
                    Some(SwarmCommand::SwarmPut { blob, reply }) => {
                        swarm_ops::put(&mut swarm, &mut state, blob, reply);
                    }
                    Some(SwarmCommand::SwarmGet { lookup, reply }) => {
                        let no_bootstrap = matches!(lookup.from, SwarmSource::Bootstraps) && !hold_order(&state).iter().any(|b| live_connected(&swarm, &state, b));
                        if lookup.wake && no_bootstrap && state.woke_at.is_some_and(|t| t.elapsed() < crate::on_demand::WAKE_WAIT) && state.swarm_get_waiting.len() < 64 {
                            state.swarm_get_waiting.push((lookup, reply, std::time::Instant::now() + crate::on_demand::WAKE_WAIT));
                        } else {
                            swarm_ops::get(&mut swarm, &mut state, lookup, reply);
                        }
                    }
                    Some(SwarmCommand::SwarmWatch { mut tags, reply }) => {
                        tags.truncate(crate::swarm_store::MAX_TAGS_PER_QUERY);
                        state.swarm_net.watch_tags = tags;
                        let _ = reply.send(());
                    }
                    Some(SwarmCommand::SwarmWatched { reply }) => {
                        let _ = reply.send(state.swarm_net.watched.take());
                    }
                    Some(SwarmCommand::SetSwarmReach { relays, reply }) => {
                        set_swarm_reach(&mut swarm, &mut state, relays);
                        let _ = reply.send(());
                    }
                    Some(SwarmCommand::SwarmProviderAddrs { peer, addrs, expires_at_ms, reply }) => {
                        let until = swarm_ops::locator_until(expires_at_ms, now_unix_ms(), std::time::Instant::now());
                        let _ = reply.send(swarm_ops::provider_addrs(&mut swarm, &state, peer, addrs, until));
                    }
                    Some(SwarmCommand::SwarmProviderGone { peer, reply }) => {
                        swarm.behaviour_mut().address_book.forget_locator(&peer);
                        let _ = reply.send(());
                    }
                    Some(SwarmCommand::EnableEnroll { inbox, reply }) => {
                        state.swarm_net.enroll_inbox = Some(inbox);
                        let _ = reply.send(());
                    }
                    Some(SwarmCommand::EnrollRespond { token, reply }) => {
                        swarm_ops::enroll_respond(&mut swarm, &mut state, token, reply);
                    }
                    Some(SwarmCommand::EnrollSend { peer, addrs, wire, reply }) => {
                        swarm_ops::enroll_send(&mut swarm, &mut state, peer, addrs, wire, reply);
                    }
                    Some(SwarmCommand::NatStatus { reply }) => {
                        let _ = reply.send(state.nat_info.clone());
                    }
                    Some(SwarmCommand::PeerPath { peer, reply }) => {
                        let path = peer.parse::<PeerId>().ok().and_then(|p| path_now(state.peer_connections.get(&p)));
                        let _ = reply.send(path);
                    }
                    Some(SwarmCommand::Status { reply }) => {
                        // P0 introspection: assemble the read-only snapshot from state the
                        // loop already tracks. No hot-path cost — runs only when asked.
                        let peers = state
                            .peer_connections
                            .iter()
                            .map(|(pid, info)| {
                                let direct = info.direct_count() > 0;
                                let relayed = info.tcp_relay > 0;
                                PeerStatus {
                                    peer_id: pid.to_string(),
                                    quic_direct_v4: info.quic_direct_v4,
                                    quic_direct_v6: info.quic_direct_v6,
                                    tcp_direct: info.tcp_direct,
                                    tcp_relay: info.tcp_relay,
                                    direct_ips: {
                                        let mut ips: Vec<String> = info.direct_ips.values().cloned().collect();
                                        ips.sort();
                                        ips.dedup();
                                        ips
                                    },
                                    failure_streak: state
                                        .proxy_failure_streak
                                        .get(pid)
                                        .copied()
                                        .unwrap_or(0),
                                    rtt_ms: state.peer_rtts.get(&pid.to_base58()).map(|d| u32::try_from(d.as_millis()).unwrap_or(u32::MAX)),
                                    addrs: swarm
                                        .behaviour()
                                        .address_book
                                        .addresses(pid)
                                        .iter()
                                        .filter(|a| !a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)))
                                        .take(4)
                                        .map(|a| a.to_string())
                                        .collect(),
                                    relayed_via: relays_of(&info.relay_conn_ids, &state.relayed_via),
                                    path: match (direct, relayed) {
                                        (true, true) => "mixed",
                                        (true, false) => "direct",
                                        (false, true) => "relay",
                                        (false, false) => "none",
                                    }
                                    .to_string(),
                                }
                            })
                            .collect();
                        let known_models = known_model_ids(&state);
                        let known_providers = state
                            .known_peers
                            .values()
                            .filter(|r| openhydra_protocol::model_id::is_valid_model_id(&r.model_id))
                            .map(|r| KnownProvider {
                                model_id: r.model_id.clone(),
                                openhydra_peer_id: r.peer_id.clone(),
                                libp2p_peer_id: r.libp2p_peer_id.clone(),
                                public_key: r.public_key.clone(),
                                updated_unix_ms: r.updated_unix_ms,
                                source: crate::source_link::from_record_value(&r.runtime_model_id).map(|l| l.to_link()).unwrap_or_default(),
                            })
                            .collect();
                        let kad_routing_peers = swarm
                            .behaviour_mut()
                            .kademlia
                            .kbuckets()
                            .map(|b| b.num_entries())
                            .sum();
                        let topic = libp2p::gossipsub::IdentTopic::new(crate::swarm::GOSSIPSUB_TOPIC).hash();
                        let gossip = &swarm.behaviour().gossipsub;
                        let gossip_topic_peers: Vec<String> = gossip
                            .all_peers()
                            .filter(|(_, topics)| topics.contains(&&topic))
                            .map(|(p, _)| p.to_base58())
                            .collect();
                        let gossip_mesh_peers: Vec<String> = gossip.mesh_peers(&topic).map(|p| p.to_base58()).collect();
                        let recently_withdrawn = recently_withdrawn(&mut state.withdrawn_models, &state.known_peers, std::time::Instant::now());
                        // OpenHydra's own servers, while on the public network (a private
                        // deployment never uses them), and every server this node uses: whose word
                        // on this node's observed address counts as a server's.
                        let openhydra_servers: Vec<PeerId> = if on_public_network(&state) { crate::relay::bootstrap_relay_peer_ids() } else { Vec::new() };
                        let server_ids = observation_servers(&state);
                        let observed_addr = state.observed.pick(&server_ids);
                        let snapshot = StatusSnapshot {
                            openhydra_servers: openhydra_servers.iter().map(|p| p.to_base58()).collect(),
                            observed_addr,
                            punch: {
                                let mut p = match &state.own_addrs {
                                    Some(book) => {
                                        let (offers, total, withheld) = book.with(|b, now| b.status(now));
                                        state.punch.status_from_book(offers, total, withheld, crate::punch::PunchSwitches::from_config(&crate::punch::config()))
                                    }
                                    None => state.punch.status(
                                        &swarm.behaviour().dcutr.oh_candidates(),
                                        crate::punch::PunchSwitches::from_config(&crate::punch::config()),
                                    ),
                                };
                                // Work item B: the observation dials and why each was made or not.
                                if let (Some(book), Some(o)) = (&state.own_addrs, state.observe.as_mut()) {
                                    let (held, now) = book.with(|b, now| (b.confirmed_live_quic_v4(now).is_some(), now));
                                    p.fresh_quic = Some(o.status(held, now));
                                }
                                // Work item C: each procedure, and each punch's next try as it stands now.
                                if let Some(r) = state.retry.as_ref() {
                                    let now = retry_now(&state);
                                    p.retry = Some(r.status(now));
                                    for e in p.peers.iter_mut() {
                                        let next = e.peer_id.parse::<PeerId>().ok().and_then(|id| r.next_for(&id, now));
                                        if let Some(n) = next {
                                            e.next_try_in_s = n.in_s();
                                            e.next_try_why = Some(n.why.as_str().to_string());
                                        }
                                    }
                                }
                                // Work item D: the home connection from the listening port, the guard.
                                p.tcp_repair = tcp_repair_status(&swarm, &state);
                                // Work item E: the router kind.
                                if let Some(rk) = state.router.as_ref() {
                                    p.router = rk.status(retry_now(&state));
                                }
                                // Work item F: which IPv6 addresses of this device are announced.
                                p.ipv6 = crate::ipv6_announce::status(swarm.listeners());
                                p
                            },
                            on_demand: crate::types::OnDemandStatus {
                                mode: format!("{:?}", state.consumer_mode).to_lowercase(),
                                idle: state.idle_gate.is_idle(),
                                catalogue_models: state.catalogue.current(std::time::Instant::now()).len(),
                                catalogue_age_s: state.catalogue.at.map(|t| t.elapsed().as_secs()),
                                catalogue_supported: state.catalogue_supported,
                            },
                            gossip_topic_peers,
                            gossip_mesh_peers,
                            recently_withdrawn,
                            home_bootstrap: state.hold.home().map(|p| p.to_base58()),
                            bootstrap_ids: crate::on_demand::distinct_bootstraps(&state.bootstrap_peers).iter().map(|p| p.to_base58()).collect(),
                            clock_skew_ms: state.clock_skew.skew_ms,
                            clock_skew_state: state.clock_skew.state.as_str().to_string(),
                            unconfirmed_models: state.unconfirmed.models(now_unix_ms()),
                            avoided_bootstraps: state.hold.avoided_now(std::time::Instant::now()).iter().map(|p| p.to_base58()).collect(),
                            nat: state.nat_info.clone(),
                            autonat_private: state.autonat_private,
                            ipv6_capable: state.ipv6_capable,
                            kad_server_mode: state.kad_server_mode,
                            kad_routing_peers,
                            network_generation: state
                                .net_generation
                                .load(std::sync::atomic::Ordering::Relaxed),
                            listen_addrs: swarm.listeners().map(|a| a.to_string()).collect(),
                            external_addrs: state
                                .external_addrs
                                .iter()
                                .map(|a| a.to_string())
                                .collect(),
                            relay_reservations: state
                                .reserved_circuits
                                .iter()
                                .cloned()
                                .collect(),
                            peers,
                            known_models,
                            known_providers,
                            counters: NetCounters {
                                dcutr_successes: state.dcutr_successes,
                                dcutr_failures: state.dcutr_failures,
                                reversal_dials: state.reversal_dials,
                                reversal_successes: state.reversal_successes,
                                tier_connect_success: state
                                    .tier_connect_success
                                    .iter()
                                    .map(|(k, v)| (k.to_string(), *v))
                                    .collect(),
                                gossip_bytes_in: gossip_count(&libp2p::gossipsub::openhydra_counters::RPC_BYTES_IN),
                                gossip_copies_checked: gossip_count(&libp2p::gossipsub::openhydra_counters::COPIES_CHECKED),
                                gossip_unique: gossip_count(&libp2p::gossipsub::openhydra_counters::UNIQUE_MESSAGES),
                                gossip_duplicates: gossip_count(&libp2p::gossipsub::openhydra_counters::DUPLICATES),
                            },
                        };
                        let _ = reply.send(snapshot);
                    }
                    Some(SwarmCommand::RecentlyWithdrawn { reply }) => {
                        let _ = reply.send(recently_withdrawn(
                            &mut state.withdrawn_models,
                            &state.known_peers,
                            std::time::Instant::now(),
                        ));
                    }
                    Some(SwarmCommand::KnownModels { reply }) => {
                        let _ = reply.send(known_model_ids(&state));
                    }
                    Some(SwarmCommand::ModelsOf { libp2p_peer_id, reply }) => {
                        let mut models: Vec<String> = state
                            .known_peers
                            .values()
                            .filter(|r| r.libp2p_peer_id == libp2p_peer_id)
                            .map(|r| r.model_id.clone())
                            .filter(|m| openhydra_protocol::model_id::is_valid_model_id(m))
                            .collect();
                        models.sort();
                        models.dedup();
                        let _ = reply.send(models);
                    }
                    Some(SwarmCommand::KnownProviders { reply }) => {
                        let mut providers: Vec<KnownProvider> = state
                            .known_peers
                            .values()
                            .filter(|r| openhydra_protocol::model_id::is_valid_model_id(&r.model_id))
                            .map(|r| KnownProvider {
                                model_id: r.model_id.clone(),
                                // Verified records carry their key's own OpenHydra id (dht::verify_peer_record).
                                openhydra_peer_id: r.peer_id.clone(),
                                libp2p_peer_id: r.libp2p_peer_id.clone(),
                                public_key: r.public_key.clone(),
                                updated_unix_ms: r.updated_unix_ms,
                                source: crate::source_link::from_record_value(&r.runtime_model_id).map(|l| l.to_link()).unwrap_or_default(),
                            })
                            .collect();
                        providers.sort_by(|a, b| (&a.model_id, &a.libp2p_peer_id).cmp(&(&b.model_id, &b.libp2p_peer_id)));
                        providers.dedup_by(|a, b| a.model_id == b.model_id && a.libp2p_peer_id == b.libp2p_peer_id);
                        let _ = reply.send(providers);
                    }
                    Some(SwarmCommand::ResolveAddress { peer_id, reply }) => {
                        handle_resolve(&state, &peer_id, reply);
                    }
                    Some(SwarmCommand::ProxyForward { peer_id, data, reply }) => {
                        handle_proxy_forward(&mut swarm, &peer_id, data, reply, &mut state, &proxy_queue);
                    }
                    Some(SwarmCommand::ProxyForwardNoWait { peer_id, data }) => {
                        handle_proxy_forward_no_wait(&mut swarm, &peer_id, data, &mut state, &proxy_queue);
                    }
                    Some(SwarmCommand::IsConnected { peer_id, reply }) => {
                        let has_direct = match peer_id.parse::<PeerId>() {
                            Ok(pid) => state.peer_connections.get(&pid)
                                .map_or(false, |info| info.has_direct()),
                            Err(_) => false,
                        };
                        let _ = reply.send(has_direct);
                    }
                    Some(SwarmCommand::GetDcutrStats { reply }) => {
                        let direct_count = state.peer_connections.values()
                            .filter(|info| info.has_direct())
                            .count() as u64;
                        let snapshot = (
                            state.dcutr_successes,
                            state.dcutr_failures,
                            direct_count,
                        );
                        let _ = reply.send(snapshot);
                    }
                    Some(SwarmCommand::GetTierMetrics { reply }) => {
                        // Report every ladder rung (0 if unused) so success
                        // rates are computable Python-side without guessing keys.
                        let tiers: Vec<(String, u64)> = CONNECTION_TIERS
                            .iter()
                            .map(|name| (
                                (*name).to_string(),
                                state.tier_connect_success.get(name).copied().unwrap_or(0),
                            ))
                            .collect();
                        let _ = reply.send((
                            tiers,
                            state.dcutr_successes,
                            state.dcutr_failures,
                        ));
                    }
                    Some(SwarmCommand::PublishEvent { payload, reply }) => {
                        // PR-3: publish raw bytes on the Gossipsub topic.
                        // The Python side has already JSON-encoded the
                        // message and decided on event_type semantics.
                        let topic = libp2p::gossipsub::IdentTopic::new(
                            crate::swarm::GOSSIPSUB_TOPIC,
                        );
                        let res = swarm
                            .behaviour_mut()
                            .gossipsub
                            .publish(topic, payload)
                            .map(|_| ())
                            .map_err(|e| format!("gossipsub publish: {e}"));
                        let _ = reply.send(res);
                    }
                    Some(SwarmCommand::PollEvent { reply }) => {
                        let item = state.gossip_inbound_queue.pop_front();
                        let _ = reply.send(item);
                    }
                    Some(SwarmCommand::DialPeer { peer_id, reply }) => {
                        // B1 rendezvous: enqueue an active dial to the
                        // peer id carried on a REQUEST_HOLE_PUNCH gossip
                        // event. Because libp2p already knows the peer's
                        // candidate addresses (via Kademlia / Identify
                        // / direct registration), we don't need to pass
                        // multiaddrs — just the PeerId. The resulting
                        // simultaneous dial from *both* sides is what
                        // forces DCUtR hole-punch against symmetric NAT.
                        // libp2p's default ``DialOpts`` uses
                        // ``PeerCondition::Disconnected`` which *rejects* a
                        // new dial when the peer is already connected via
                        // relay — precisely the state we're in when a
                        // REQUEST_HOLE_PUNCH gossip event fires. Force
                        // ``PeerCondition::Always`` so the dial is enqueued
                        // anyway. The libp2p transport stack will attempt
                        // an upgrade through DCUtR once the simultaneous
                        // connect from both sides lands, promoting the
                        // relayed connection into a direct one.
                        use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
                        let res = match peer_id.parse::<PeerId>() {
                            Ok(pid) => {
                                let opts = DialOpts::peer_id(pid)
                                    .condition(PeerCondition::Always)
                                    .build();
                                match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
                                    Ok(()) => {
                                        info!(%pid, "b1_hole_punch_dial_issued");
                                        Ok(())
                                    }
                                    Err(e) => Err(format!("dial error: {e}")),
                                }
                            }
                            Err(e) => Err(format!("invalid peer_id: {e}")),
                        };
                        let _ = reply.send(res);
                    }
                    Some(SwarmCommand::PinPeerAddrs { peer_id, addrs, reply }) => {
                        let _ = reply.send(pin_peer_addrs(&mut swarm, &mut state, peer_id, addrs));
                    }
                    Some(SwarmCommand::AddAddress { peer_id, multiaddr, reply }) => {
                        // Feed the ``(peer_id, multiaddr)`` pair into Kademlia's
                        // routing table so a subsequent ``DialPeer`` /
                        // ``ProxyForward`` can find a dialable address for this
                        // peer. The libp2p Swarm consults Kademlia during
                        // dial-address resolution, so this one API call closes
                        // the "no addresses for peer" dial failure surfaced in
                        // the 2026-04-24 cross-VPC benchmark.
                        let res = match (peer_id.parse::<PeerId>(), multiaddr.parse::<Multiaddr>()) {
                            (Ok(pid), Ok(ma)) => {
                                let update = swarm.behaviour_mut().kademlia.add_address(&pid, ma.clone());
                                info!(%pid, %ma, ?update, "add_address_applied");
                                Ok(())
                            }
                            (Err(e), _) => Err(format!("invalid peer_id: {e}")),
                            (_, Err(e)) => Err(format!("invalid multiaddr: {e}")),
                        };
                        let _ = reply.send(res);
                    }
                    Some(SwarmCommand::OpenProxy { target_libp2p_peer_id, local_grpc_port, reply }) => {
                        state.local_grpc_port = local_grpc_port;
                        handle_open_proxy(&mut swarm, &target_libp2p_peer_id, reply, &mut state);
                    }
                    Some(SwarmCommand::RespondProxy { request_id, data, on_sent }) => {
                        if let Some(reply) = state.local_proxy_replies.remove(&request_id) {
                            let sent = reply.send(Ok(data)).is_ok();
                            if let Some(f) = on_sent {
                                f(sent);
                            }
                        } else if let Some((channel, _, peer, rid)) = state.inbound_proxy_channels.remove(&request_id) {
                            match swarm.behaviour_mut().grpc_proxy.send_response(channel, ProxyResponse(data)) {
                                Ok(()) => {
                                    if state.responses_writing.len() < MAX_PENDING_SENT {
                                        state.responses_writing.insert(rid, (peer, std::time::Instant::now()));
                                    }
                                    if let Some(f) = on_sent {
                                        let mine = state.pending_sent.values().filter(|(_, p, _)| *p == peer).count();
                                        if state.pending_sent.len() < MAX_PENDING_SENT && mine < MAX_PENDING_SENT_PER_PEER {
                                            state.pending_sent.insert(rid, (f, peer, std::time::Instant::now()));
                                        } else {
                                            f(false); // can't track it: don't claim it arrived
                                        }
                                    }
                                }
                                Err(e) => {
                                    warn!("proxy respond failed: {:?}", e);
                                    if let Some(f) = on_sent {
                                        f(false);
                                    }
                                }
                            }
                        } else {
                            warn!("proxy respond: unknown request_id={}", request_id);
                            if let Some(f) = on_sent {
                                f(false);
                            }
                        }
                    }
                    Some(SwarmCommand::OpenTunnel { peer_id, reply }) => {
                        handle_open_tunnel(&peer_id, reply, &mut state);
                    }
                    Some(SwarmCommand::CloseTunnel { peer_id }) => {
                        handle_close_tunnel(&peer_id, &mut state);
                    }
                    Some(SwarmCommand::PollDcutrEvent { reply }) => {
                        let item = state.dcutr_event_queue.pop_front();
                        let _ = reply.send(item);
                    }
                    Some(SwarmCommand::PollTunnelCloseEvent { reply }) => {
                        let item = state.tunnel_close_queue.pop_front();
                        let _ = reply.send(item);
                    }
                    Some(SwarmCommand::DialAddress { multiaddr, reply }) => {
                        use libp2p::swarm::dial_opts::DialOpts;
                        let res = match multiaddr.parse::<Multiaddr>() {
                            Ok(ma) => {
                                let opts = DialOpts::unknown_peer_id()
                                    .address(ma.clone())
                                    .build();
                                match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
                                    Ok(()) => {
                                        info!(%ma, "manual_dial_address_issued");
                                        Ok(())
                                    }
                                    Err(e) => Err(format!("dial error: {e}")),
                                }
                            }
                            Err(e) => Err(format!("invalid multiaddr: {e}")),
                        };
                        let _ = reply.send(res);
                    }
                    Some(SwarmCommand::GetConnectionInfo { peer_id, reply }) => {
                        let snapshot = match peer_id.parse::<PeerId>() {
                            Ok(pid) => {
                                state.peer_connections.get(&pid).map(|info| {
                                    let has_quic = info.quic_direct_v4 > 0 || info.quic_direct_v6 > 0;
                                    let preferred = if has_quic {
                                        "quic_direct".to_string()
                                    } else if info.tcp_direct > 0 {
                                        "tcp_direct".to_string()
                                    } else if info.tcp_relay > 0 {
                                        "tcp_relay".to_string()
                                    } else {
                                        "none".to_string()
                                    };
                                    ConnectionInfoSnapshot {
                                        has_quic,
                                        has_tcp_direct: info.tcp_direct > 0,
                                        has_relay: info.tcp_relay > 0,
                                        preferred_transport: preferred,
                                    }
                                })
                            }
                            Err(_) => None,
                        };
                        let _ = reply.send(snapshot);
                    }
                    Some(SwarmCommand::ServeAccepted { peer_id }) => {
                        pursue_v6_holepunch_debounced(&mut swarm, &mut state, peer_id, "serve");
                    }
                    Some(SwarmCommand::TriggerRepunch { peer_id }) => {
                        handle_trigger_repunch(&mut swarm, peer_id, &mut state);
                    }
                    Some(SwarmCommand::DisconnectPeer { peer, reply }) => {
                        let _ = reply.send(swarm.disconnect_peer_id(peer).is_ok());
                    }
                    Some(SwarmCommand::RefreshModels { reply }) => {
                        state.refresh_waiters.push(reply);
                        start_pull(&mut swarm, &mut state, std::time::Instant::now());
                    }
                    Some(SwarmCommand::SimulateNetworkChange) => {
                        arm_reactive_rebootstrap(&mut state, "test: simulated network change");
                    }
                    Some(SwarmCommand::SnapshotFrom { peer, addr }) => {
                        swarm.add_peer_address(peer, addr);
                        ask_for_snapshot(&mut swarm, &mut state, peer, None, 1);
                    }
                    Some(SwarmCommand::DialForTests { peer, addr }) => {
                        let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer).addresses(vec![addr]).build();
                        if let Err(e) = swarm.dial(opts) {
                            debug!(%peer, %e, "test dial not started");
                        }
                    }
                    #[cfg(feature = "test-hooks")]
                    Some(SwarmCommand::PunchTestHook(hook)) => match hook {
                        // Into DCUtR's candidate list, as if identify had reported it.
                        crate::punch::TestHook::Candidate(addr) => {
                            use libp2p::swarm::NetworkBehaviour as _;
                            swarm.behaviour_mut().dcutr.on_swarm_event(libp2p::swarm::FromSwarm::NewExternalAddrCandidate(
                                libp2p::swarm::NewExternalAddrCandidate { addr: &addr },
                            ));
                            // And into the address book, as a bootstrap's report from the listening socket.
                            let port = crate::own_addrs::parse(&addr).map(|p| p.port).unwrap_or(0);
                            test_candidate(&state, &addr, crate::own_addrs::ObserverKind::Bootstrap, crate::own_addrs::Socket::Listening(port));
                        }
                        crate::punch::TestHook::CandidateFrom { addr, kind, socket } => test_candidate(&state, &addr, kind, socket),
                        crate::punch::TestHook::CloseCandidate(addr) => {
                            if let Some(book) = &state.own_addrs {
                                book.with(|b, now| b.close_test_observation(&addr, now));
                            }
                        }
                        crate::punch::TestHook::FreshQuic => {
                            want_fresh_quic(&mut swarm, &mut state, crate::observe_dial::Trigger::Procedure, None);
                        }
                        crate::punch::TestHook::CloseQuicV4 => {
                            let ids: Vec<libp2p::swarm::ConnectionId> = state
                                .conn_remote_addrs
                                .iter()
                                .filter(|(id, (_, a, _))| {
                                    crate::own_addrs::parse(a).is_some_and(|p| p.transport == crate::own_addrs::Transport::Quic && p.family == crate::own_addrs::Family::V4)
                                        && !state.observe.as_ref().is_some_and(|o| o.is_ours(id))
                                })
                                .map(|(id, _)| *id)
                                .collect();
                            for id in ids {
                                state.idle_closed.insert(id);
                                swarm.close_connection(id);
                            }
                        }
                        crate::punch::TestHook::RouterRewrite { bootstrap, port } => {
                            state.router_rewrite.retain(|(b, _)| *b != bootstrap);
                            state.router_rewrite.push((bootstrap, port));
                        }
                        crate::punch::TestHook::DialFault { peer, punches, kind } => {
                            if let Some(f) = crate::punch_fault::registered(swarm.local_peer_id()) {
                                f.arm(peer, punches, kind);
                            }
                        }
                        crate::punch::TestHook::Clock(clock) => {
                            if let Some(book) = &state.own_addrs {
                                let before = book.with(|_, now| now) as i64;
                                book.set_clock(clock.clone());
                                // Work item E's times move with the book's (reports carry the book's times).
                                let after = book.with(|_, now| now) as i64;
                                if let Some(r) = state.router.as_mut() {
                                    r.shift_time(after - before);
                                }
                            }
                            if let Some(g) = &state.tcp_guard {
                                g.set_clock(clock.clone());
                            }
                            state.punch.set_clock(clock)
                        }
                    },
                    // Phase 4.1: Graceful shutdown — publish PEER_DEPARTED
                    // gossip and remove self from Kademlia before exiting.
                    Some(SwarmCommand::Shutdown { reply }) => {
                        info!("swarm shutting down — cleaning up DHT records");

                        // 0. No more commands: closed now, so a request sent during the flush below
                        // fails at once ("not running"), and the ones already queued are dropped (their
                        // callers told "dropped reply channel") instead of waiting out the flush.
                        cmd_rx.close();
                        while cmd_rx.try_recv().is_ok() {}

                        // 1. Publish self-departure gossip so other peers
                        // can immediately evict us (Phase 4.2 receiver side).
                        let departure_payload = format!(
                            r#"{{"type":"PEER_DEPARTED","libp2p_peer_id":"{}","timestamp":{}}}"#,
                            swarm.local_peer_id(),
                            std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_secs(),
                        );
                        let topic = libp2p::gossipsub::IdentTopic::new(
                            crate::swarm::GOSSIPSUB_TOPIC,
                        );
                        match swarm
                            .behaviour_mut()
                            .gossipsub
                            .publish(topic, departure_payload.into_bytes())
                        {
                            Ok(_) => info!("published PEER_DEPARTED gossip"),
                            Err(e) => warn!(%e, "failed to publish PEER_DEPARTED"),
                        }

                        // 2. Remove self from Kademlia routing table.
                        let local_peer_id = *swarm.local_peer_id();
                        swarm.behaviour_mut().kademlia.remove_peer(&local_peer_id);

                        // 3. Keep the swarm running a moment, so the departure actually goes out
                        // (#19: returning at once dropped it, queued but unsent).
                        let until = tokio::time::Instant::now() + DEPARTURE_FLUSH;
                        loop {
                            tokio::select! {
                                _ = futures::StreamExt::select_next_some(&mut swarm) => {}
                                _ = tokio::time::sleep_until(until) => break,
                            }
                        }

                        let _ = reply.send(());
                        return;
                    }
                    None => {
                        info!("command channel closed, shutting down swarm");
                        return;
                    }
                }
            }
            // Phase 1.4: Periodic known_peers reaper — removes entries whose
            // libp2p_peer_id is no longer connected. Safety net for ghosts
            // that slip through individual eviction paths.
            _ = reaper_interval.tick() => {
                let before = state.known_peers.len();
                let now_ms = now_unix_ms();
                state.unconfirmed.reap(now_ms);
                let received = &state.known_received;
                let lost = &state.lost_at_ms;
                // Phase 2b: an idle node hears no gossip, so its records would all age out while it
                // waits, and `openhydra/auto` then found no provider on the first request after
                // (adversarial review 29 Nov). They are kept while idle and age on from waking
                // ([`resume_ages`]); waking reconnects and gossip renews them.
                let idle = state.idle_gate.is_idle();
                state.known_peers.retain(|key, record| {
                    if record.libp2p_peer_id.is_empty() {
                        return true; // keep records without libp2p binding
                    }
                    match record.libp2p_peer_id.parse::<PeerId>() {
                        // Keep if we have a live connection (the original ghost-peer
                        // guard) OR if the record is still fresh. The freshness arm
                        // is the R-DHT-1 audit fix: a PEX-learned provider we never
                        // connected to must survive on its TTL, or this reaper would
                        // evict it ~60 s after we learned it and break gossip
                        // discovery for any re-announce interval > 60 s. Fresh = received in the
                        // window (each re-announce renews it): the record's own time was 0 from
                        // every node before 2026-10-29, so this arm never kept anything and a
                        // consumer with no connection to a provider lost it a minute after
                        // hearing of it (GPU test 2026-10-29), and a clock that's off mustn't
                        // decide it either.
                        Ok(pid) => keep_known_peer_when(
                            idle,
                            swarm.is_connected(&pid),
                            received.get(key).copied(),
                            lost.get(&pid).copied(),
                            now_ms,
                        ),
                        Err(_) => false, // unparseable peer_id = stale
                    }
                });
                let now_instant = std::time::Instant::now();
                state.relay_dial_backoff.retain(|_, b| b.until > now_instant);
                // Entries whose record went elsewhere (disconnect purge, departures, withdrawals).
                let known = &state.known_peers;
                state.known_received.retain(|k, _| known.contains_key(k));
                // Lost peers past their grace have been dealt with above.
                state.lost_at_ms.retain(|_, at| now_ms.saturating_sub(*at) < LOST_PEER_GRACE_MS);
                // Proxy requests whose callers gave up while waiting for a slot (#31).
                state.proxy_waiting.retain(|_, q| {
                    q.retain(|(_, reply)| !reply.as_ref().is_some_and(|r| r.is_closed()));
                    !q.is_empty()
                });
                let removed = before - state.known_peers.len();
                if removed > 0 {
                    info!(removed, remaining = state.known_peers.len(), "known_peers reaper sweep");
                }
                // C11: prune the discover cache on the same tick so it stays bounded — drops
                // entries past DISCOVER_CACHE_TTL_MS or from a superseded net-generation.
                prune_discover_cache(
                    &mut state.discover_cache,
                    now_ms,
                    state.net_generation.load(std::sync::atomic::Ordering::Relaxed),
                    DISCOVER_CACHE_TTL_MS,
                );
                // Phase 2.4: TTL-sweep leaked inbound proxy response channels.
                // Normally a channel is removed when the Python responder replies
                // (~lines 814/1022). If the responder crashes/drops, the channel
                // and its buffers leak until libp2p's protocol timeout — this
                // bounds that to PROXY_CHANNEL_TTL. Dropping the ResponseChannel
                // closes it, so the remote peer fails fast instead of hanging.
                let pc_before = state.inbound_proxy_channels.len();
                state.inbound_proxy_channels.retain(|_, (_, t, _, _)| t.elapsed() < PROXY_CHANNEL_TTL);
                state.responses_writing.retain(|_, (_, t)| t.elapsed() < RESPONSE_WRITING_TTL);
                // Responses libp2p never reported on: told they didn't arrive (review round 4 S4-12).
                let stale: Vec<_> =
                    state.pending_sent.iter().filter(|(_, (_, _, t))| t.elapsed() >= PROXY_CHANNEL_TTL).map(|(k, _)| *k).collect();
                for k in stale {
                    if let Some((f, _, _)) = state.pending_sent.remove(&k) {
                        f(false);
                    }
                }
                let pc_swept = pc_before - state.inbound_proxy_channels.len();
                if pc_swept > 0 {
                    warn!(swept = pc_swept, remaining = state.inbound_proxy_channels.len(),
                          "inbound_proxy_channels TTL sweep (leaked unanswered channels)");
                }
                // C-N2: TTL-sweep queued relay-forwards whose relay dial never
                // connected. Without this a permanently-undialable target leaks
                // its reply channel + buffered bytes forever (the drain only
                // happens on ConnectionEstablished). Failing the reply lets the
                // caller error out instead of hanging.
                let rf_before = state.pending_relay_forwards.len();
                let drained = std::mem::take(&mut state.pending_relay_forwards);
                state.pending_relay_forwards =
                    sweep_relay_forwards(drained, RELAY_FORWARD_TTL, std::time::Instant::now());
                sweep_resends(&mut state, RELAY_FORWARD_TTL, std::time::Instant::now());
                let rf_swept = rf_before - state.pending_relay_forwards.len();
                if rf_swept > 0 {
                    warn!(swept = rf_swept, remaining = state.pending_relay_forwards.len(),
                          "pending_relay_forwards TTL sweep (relay dial never connected)");
                }
            }
            // C-N1: close now-stable peers' relay connections so only the fast
            // direct path remains (request_response's NotifyHandler::Any can no
            // longer pin traffic to the relay).
            _ = relay_close_ticker.tick() => {
                let now = std::time::Instant::now();
                // QUIC dedup: close inbound duplicates whose grace ran out, if still redundant.
                let dup_due: Vec<_> = state
                    .quic_dup_close_deadline
                    .iter()
                    .filter(|(_, (_, _, deadline))| now >= *deadline)
                    .map(|(&cid, &(pid, v6, _))| (cid, pid, v6))
                    .collect();
                for (cid, _, _) in &dup_due {
                    state.quic_dup_close_deadline.remove(cid);
                }
                let (close, stay) = quic_dups_due(&dup_due, &state.peer_connections, swarm.local_peer_id());
                for cid in close {
                    debug!(?cid, "quic_dedup: closing inbound duplicate QUIC connection after grace");
                    let _ = swarm.close_connection(cid);
                }
                // A duplicate that outlived the original is the peer's QUIC connection now: a v4 one
                // is tracked as such, so a stable v6 direct can still retire it (v6-pref).
                for (cid, pid, v6) in stay {
                    if let Some(info) = state.peer_connections.get_mut(&pid) {
                        if !v6 && !info.quic_v4_conn_ids.contains(&cid) {
                            info.quic_v4_conn_ids.push(cid);
                        }
                    }
                }
                let due: Vec<PeerId> = state
                    .relay_close_deadline
                    .iter()
                    .filter(|(_, &deadline)| now >= deadline)
                    .map(|(&pid, _)| pid)
                    .collect();
                for pid in due {
                    state.relay_close_deadline.remove(&pid);
                    // Re-check live state: only close relays if a direct path is
                    // still up (it may have dropped and been un-armed already —
                    // this is the belt to that suspenders) and relays still exist.
                    let relay_ids = state
                        .peer_connections
                        .get(&pid)
                        .map(relays_to_close)
                        .unwrap_or_default();
                    if relay_ids.is_empty() {
                        continue;
                    }
                    for cid in &relay_ids {
                        // ConnectionClosed will decrement tcp_relay and drop the
                        // id from relay_conn_ids — no bookkeeping needed here.
                        let _ = swarm.close_connection(*cid);
                    }
                    info!(%pid, closed = relay_ids.len(),
                          "C-N1: closed relay connection(s) — direct path stabilized");
                }

                // v6-pref: retire now-redundant v4 QUIC directs for peers whose v6
                // direct has stabilised, so traffic settles on the v6 rung.
                let v4_due: Vec<PeerId> = state
                    .v4_close_deadline
                    .iter()
                    .filter(|(_, &deadline)| now >= deadline)
                    .map(|(&pid, _)| pid)
                    .collect();
                for pid in v4_due {
                    state.v4_close_deadline.remove(&pid);
                    // Re-check: only retire v4 if the v6 direct is still up (else we
                    // just un-armed and depend on v4 again — belt to that suspenders).
                    let v4_ids = state
                        .peer_connections
                        .get(&pid)
                        .map(v4s_to_close)
                        .unwrap_or_default();
                    if v4_ids.is_empty() {
                        continue;
                    }
                    for cid in &v4_ids {
                        // ConnectionClosed decrements quic_direct_v4 + drops the id.
                        let _ = swarm.close_connection(*cid);
                    }
                    info!(%pid, closed = v4_ids.len(),
                          "v6-pref: retired v4 QUIC direct(s) — v6 path stabilized");
                }
            }
            // R-DHT-6: snapshot the routing table to disk for warm restarts.
            _ = routing_save_ticker.tick() => {
                if let Some(ref cache_path) = routing_cache_path {
                    let entries: Vec<(PeerId, Vec<Multiaddr>)> = swarm
                        .behaviour_mut()
                        .kademlia
                        .kbuckets()
                        .flat_map(|bucket| {
                            bucket
                                .iter()
                                .map(|e| {
                                    (
                                        *e.node.key.preimage(),
                                        e.node.value.iter().cloned().collect::<Vec<_>>(),
                                    )
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    // Skip writing an empty table (e.g. the immediate first tick
                    // before any contacts are learned) — don't clobber a good cache.
                    if !entries.is_empty() {
                        match routing_cache::save(cache_path, &entries) {
                            Ok(()) => debug!(contacts = entries.len(), "R-DHT-6: persisted routing table"),
                            Err(e) => warn!(%e, "R-DHT-6: routing table persist failed"),
                        }
                    }
                }
            }
            // R-DHT-4: re-assert UPnP external addresses (recover from a transient
            // AutoNAT-Private demotion). Suppressed while AutoNAT holds Private.
            _ = upnp_reassert_ticker.tick() => {
                if !state.upnp_external_addrs.is_empty() {
                    let confirmed: std::collections::HashSet<Multiaddr> =
                        swarm.external_addresses().cloned().collect();
                    let missing = upnp_addrs_to_reassert(
                        &state.upnp_external_addrs,
                        &confirmed,
                        state.autonat_private,
                    );
                    let restored_global = missing.iter().any(is_globally_reachable_addr);
                    for addr in missing {
                        info!(%addr, "R-DHT-4: re-asserting UPnP external addr (AutoNAT not Private)");
                        own_addr_confirmed(&state, &addr, crate::own_addrs::ObserverKind::PortMapping);
                        swarm.add_external_address(addr);
                    }
                    // Audit fix: under R-DHT-2 explicit Kad mode, re-adding an
                    // external address no longer auto-promotes — so the re-assert
                    // must also restore server mode. A UPnP mapping is a positive
                    // reachability signal and we only get here when AutoNAT isn't
                    // asserting Private, so promoting is correct.
                    if restored_global {
                        swarm.behaviour_mut().kademlia.set_mode(Some(kad::Mode::Server));
                        state.kad_server_mode = true;
                    }
                }
            }
            // F6: B5 periodic relay-renewal removed (see comment at ticker
            // decl). Reservation renewal is handled by libp2p auto-renewal +
            // the reactive ExpiredListenAddr / ListenerClosed handlers.
            // F-5: drive any due relay-RESERVATION retries (re-listen on
            // circuits whose reservation was lost).
            // Work item C, extra 1 (off by default): a relayed dial held for a fresh QUIC address goes
            // out when its wait (≤300 ms) is over, more precisely than the 250 ms ticker.
            _ = tokio::time::sleep_until(tokio::time::Instant::from_std(next_held_relay_dial(&state).unwrap_or_else(|| std::time::Instant::now() + std::time::Duration::from_secs(3600)))), if !state.held_relay_dials.is_empty() => {
                drive_held_relay_dials(&mut swarm, &mut state);
            }
            _ = relay_retry_ticker.tick() => {
                drive_reservation_retries(&mut swarm, &mut state);
                drive_reservation_reannounce(&mut state, std::time::Instant::now());
                drive_bootstrap_fallbacks(&mut swarm, &mut state);
                drive_bootstrap_hold(&mut swarm, &mut state);
                drive_clock_check(&mut swarm, &mut state);
                drive_snapshot(&mut swarm, &mut state);
                drive_relay_v6_quic_closes(&mut swarm, &mut state);
                drive_observe_closes(&mut swarm, &mut state);
                drive_retry(&mut swarm, &mut state);
                prune_refusals(&mut state, std::time::Instant::now());
                sweep_held_failures(&mut state, std::time::Instant::now());
                // Resends waiting for a connection they can go on (`resend_path_ready`): a new
                // direct connection that wasn't refused becomes one once it outlives the window.
                let waiting: std::collections::HashSet<PeerId> = state.resend_queue.iter().map(|r| r.peer).collect();
                for peer in waiting {
                    drive_resends(&mut swarm, &mut state, peer);
                }
            }
            _ = discover_ticker.tick() => {
                drive_lan_announce(&mut swarm, &mut state);
            }
            // #42: connectivity watchdog + debounced reactive rebootstrap.
            _ = heal_ticker.tick() => {
                drive_on_demand(&mut swarm, &mut state, std::time::Instant::now());
                drive_heal(&mut swarm, &mut state);
                drive_tcp_home(&mut swarm, &mut state);
                drive_lan_dials(&mut swarm, &mut state);
                // Private swarms: uploads waiting out a bootstrap's "come back later".
                swarm_ops::tick(&mut swarm, &mut state);
                if state.last_idle_sweep.elapsed() >= crate::kad_idle::SWEEP_EVERY {
                    state.last_idle_sweep = std::time::Instant::now();
                    drive_kad_idle_close(&mut swarm, &mut state);
                }
            }
            // #43-W2: a PCP pinhole confirmed an inbound v6 addr — advertise it
            // as an external candidate so AutoNAT probes it and, if reachable,
            // promotes us (the same path UPnP/AutoNAT use).
            Some(addr) = pcp_candidate_rx.recv() => {
                if !state.external_addrs.iter().any(|a| a == &addr) {
                    info!(%addr, "pcp: adding confirmed external v6 addr (AutoNAT will verify)");
                    own_addr_confirmed(&state, &addr, crate::own_addrs::ObserverKind::PortMapping);
                    swarm.add_external_address(addr.clone());
                    state.external_addrs.push(addr);
                }
            }
            // Process swarm events.
            event = swarm.select_next_some() => {
                handle_swarm_event(event, &mut swarm, &mut state, &proxy_queue);
            }
        }
    }
}

/// The least time between two re-announces made because a reservation came back.
const REANNOUNCE_FOR_RESERVATION_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// The most a re-announce for a reservation that came back waits beyond its window
/// ([`reannounce_for_reservation_when`]).
const REANNOUNCE_FOR_RESERVATION_JITTER: std::time::Duration = std::time::Duration::from_secs(20);

/// When a reservation that came back at `now` makes us re-announce, the last such at `last`: at
/// the end of the [`REANNOUNCE_FOR_RESERVATION_EVERY`] window (now, if it is over), plus up to
/// [`REANNOUNCE_FOR_RESERVATION_JITTER`] (`unit` in [0, 1)).
fn reannounce_for_reservation_when(last: Option<std::time::Instant>, now: std::time::Instant, unit: f64) -> std::time::Instant {
    let window_end = last.map_or(now, |t| t + REANNOUNCE_FOR_RESERVATION_EVERY).max(now);
    window_end + REANNOUNCE_FOR_RESERVATION_JITTER.mul_f64(unit.clamp(0.0, 1.0))
}

/// Make a scheduled re-announce for a reservation that came back, once due.
fn drive_reservation_reannounce(state: &mut LoopState, now: std::time::Instant) {
    if state.reannounce_for_reservation_due_at.is_some_and(|at| now >= at) {
        state.reannounce_for_reservation_due_at = None;
        if state.announced {
            info!("relay reservation back: re-announcing");
            bump_net_generation(state);
            state.reannounced_for_reservation_at = Some(now);
        }
    }
}

/// Whether a one-time readiness step (`seen`) happens now for the first time with an announce
/// already made before it; marks it seen either way.
fn first_time(seen: &mut bool, announced: bool) -> bool {
    !std::mem::replace(seen, true) && announced
}

/// A gossip load counter's value (see `openhydra_counters` in the patched gossip library).
fn gossip_count(c: &std::sync::atomic::AtomicU64) -> u64 {
    c.load(std::sync::atomic::Ordering::Relaxed)
}

/// How often a bootstrap joining our topic may make us re-announce.
const REANNOUNCE_FOR_BOOTSTRAP_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// Phase 3 (review 1 Dec): whether `peer` subscribing to our topic should make this node, if it
/// announces, announce again now: `peer` is one of its bootstraps (a new home after a move, a
/// provider's new second relay), whose registry lists only what it hears from nodes connected to it.
/// Without this, it listed us only at our next announcement, up to 2 minutes later. At most once per
/// [`REANNOUNCE_FOR_BOOTSTRAP_EVERY`] (bootstraps coming back together after an outage).
fn reannounce_for_bootstrap(state: &mut LoopState, peer: &PeerId, now: std::time::Instant) -> bool {
    if !state.announced || !state.bootstrap_peers.iter().any(|(b, _)| b == peer) {
        return false;
    }
    // Only one this node holds (with the rule on): a short-lived extra (a Kademlia dial, closed again
    // 20 s later) would make it announce network-wide every few seconds (review 1 Dec).
    if state.hold.enabled && !held_bootstraps(state, now).contains(peer) {
        return false;
    }
    if state.reannounced_for_bootstrap_at.is_some_and(|t| now.saturating_duration_since(t) < REANNOUNCE_FOR_BOOTSTRAP_EVERY) {
        return false;
    }
    state.reannounced_for_bootstrap_at = Some(now);
    true
}

/// Tell the provider to re-announce (it re-announces when the generation advances).
fn bump_net_generation(state: &LoopState) {
    state.net_generation.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Handle an announce command: sign the peer record, PUT it into Kademlia,
/// and register as a provider for the model (Tasks 2.1, 6.2).
fn handle_announce(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    record: &PeerRecord,
    reply: oneshot::Sender<Result<(), String>>,
    state: &mut LoopState,
    keypair: &libp2p::identity::Keypair,
) {
    state.announced = true;
    start_reserving(swarm, state);
    // Signed with the time it was made, so a newer announce replaces an older one everywhere and a
    // replayed old one is refused (GPU test 2026-10-29: nothing set this, so every record was dated
    // 1970 and the hour-old limit refused them all).
    let mut record = record.clone();
    record.updated_unix_ms = now_unix_ms();
    // Name one of our relays in the record (signed with it), so a consumer dials its circuit
    // through that relay instead of through every relay, most of which hold no reservation of
    // ours under policy B (load test 28 Nov: 300–700 refused circuit requests per bootstrap a run).
    if record.relay_address.is_empty() {
        if let Some(circuit) = record_relay_circuit(&state.reserved_circuits, &state.relay_connected_at) {
            record.relay_address = circuit;
        }
    }
    state.record_named_relay = record.relay_address.parse::<Multiaddr>().ok().as_ref().and_then(circuit_relay);
    let record = &record;
    // Task 6.2: sign the record with our Ed25519 keypair.
    let signed_record = match dht::sign_peer_record(record, keypair) {
        Ok(r) => r,
        Err(e) => {
            warn!("announce sign failed: {e}");
            // Fall back to unsigned record.
            record.clone()
        }
    };
    // Phase 4 (1 Dec 2026): announcements go by gossip only. Kademlia keeps finding peers, but holds
    // no model records: no `put_record`, no `start_providing`. The bootstraps keep what they hear in
    // their registries (shared between them), which is where consumers look a model up.
    install_known_peer(state, &signed_record, now_unix_ms());
    info!(model_id = %signed_record.model_id, peer_id = %signed_record.peer_id, "announced (gossip)");
    publish_provider_pex(swarm, &signed_record);
    let _ = reply.send(Ok(()));
}

/// R-DHT-1: publish a signed `PeerRecord` as a `PROVIDER_ANNOUNCE` gossipsub
/// message so the swarm learns this provider independently of the DHT (PEX).
/// Best-effort: a publish error is logged at debug and swallowed — callers must
/// not let it fail the announce.
fn publish_provider_pex(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, record: &PeerRecord) {
    let envelope = serde_json::json!({
        "type": PROVIDER_ANNOUNCE_TYPE,
        "record": record,
    });
    let payload = match serde_json::to_vec(&envelope) {
        Ok(p) => p,
        Err(e) => {
            warn!(%e, "provider_pex: failed to encode envelope");
            return;
        }
    };
    let topic = libp2p::gossipsub::IdentTopic::new(crate::swarm::GOSSIPSUB_TOPIC);
    match swarm.behaviour_mut().gossipsub.publish(topic, payload) {
        Ok(_) => debug!(
            model_id = %record.model_id,
            peer_id = %record.peer_id,
            "provider_pex: gossiped PROVIDER_ANNOUNCE"
        ),
        // InsufficientPeers is expected right after startup before the mesh forms;
        // the periodic re-announce will publish again once peers are connected.
        Err(e) => debug!(%e, "provider_pex: gossip publish skipped"),
    }
}

/// M6: publish a `MODEL_WITHDRAWN` tombstone for `model_id` served by this node. The
/// message is authored by our (signed) gossip identity, so a receiver can trust that the
/// author == the `libp2p_peer_id` being withdrawn and evict only that `(peer, model)`
/// entry. Best-effort — an `InsufficientPeers` publish error before the mesh forms is
/// swallowed (the model still expires on the discover-record TTL), matching the
/// [`publish_provider_pex`] contract.
/// This node withdraws its own `model`: what it knows of the network says so at once, as it would for
/// another provider's withdrawal it heard (gossip never brings a node its own message back). Its own
/// record of the model is forgotten, and the model is "recently withdrawn" unless another provider
/// serves it, so this computer's status (the app's model list) drops it now rather than when the
/// record would have lapsed (18 Dec 2026: a model found to be a decision model stayed in the app's
/// chat picker for minutes).
fn withdraw_own_here(state: &mut LoopState, me: &str, model: &str, now: std::time::Instant) {
    evict_withdrawn_model(&mut state.known_peers, me, model);
    note_withdrawn_model(&mut state.withdrawn_models, &state.known_peers, &mut state.model_seen, model, me, now);
}

/// This node announces `model`: served here (again), so not "recently withdrawn".
fn own_announce_here(state: &mut LoopState, model: &str) {
    state.withdrawn_models.remove(model);
}

fn handle_withdraw_model(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    model_id: &str,
    reply: oneshot::Sender<Result<(), String>>,
) {
    let envelope = serde_json::json!({
        "type": MODEL_WITHDRAWN_TYPE,
        "libp2p_peer_id": swarm.local_peer_id().to_base58(),
        "model_id": model_id,
        "timestamp": now_unix_ms() / 1000,
    });
    let payload = match serde_json::to_vec(&envelope) {
        Ok(p) => p,
        Err(e) => {
            let _ = reply.send(Err(format!("withdraw encode: {e}")));
            return;
        }
    };
    let topic = libp2p::gossipsub::IdentTopic::new(crate::swarm::GOSSIPSUB_TOPIC);
    match swarm.behaviour_mut().gossipsub.publish(topic, payload) {
        Ok(_) => {
            info!(%model_id, "published MODEL_WITHDRAWN tombstone");
            let _ = reply.send(Ok(()));
        }
        // InsufficientPeers (no mesh yet) is not an error worth surfacing: the model
        // will fall off consumers' lists on the normal TTL. Report success so the
        // provider's re-announce loop doesn't treat a benign no-mesh as a failure.
        Err(e) => {
            debug!(%e, %model_id, "MODEL_WITHDRAWN publish skipped (no mesh peers)");
            let _ = reply.send(Ok(()));
        }
    }
}

/// R-DHT-1: ingest an inbound `PROVIDER_ANNOUNCE` gossip message (PEX). Verifies
/// the embedded signed record AND that the gossip author equals the record's
/// `libp2p_peer_id` (see [`dht::pex_record_is_authentic`]) before caching it into
/// `known_peers`, where `handle_discover` can return it without the DHT.
fn handle_provider_pex(
    state: &mut LoopState,
    parsed: &serde_json::Value,
    source: Option<PeerId>,
) -> bool {
    // The verified gossip author. Strict signing guarantees this is present for
    // accepted messages, but guard anyway — no author means no trust anchor.
    let source_str = match source {
        Some(pid) => pid.to_base58(),
        None => {
            debug!("provider_pex: dropping advert with no signed author");
            return false;
        }
    };
    let record: PeerRecord = match parsed.get("record") {
        Some(v) => match serde_json::from_value(v.clone()) {
            Ok(r) => r,
            Err(e) => {
                debug!(%e, "provider_pex: malformed record in advert");
                return false;
            }
        },
        None => {
            debug!("provider_pex: advert missing record field");
            return false;
        }
    };
    // The record we already hold, again (each provider's announce reaches us by several paths):
    // nothing to check or change (#9: re-checking its signature took 19% of a relay's CPU at
    // saturation). Still only from its own author, and only while within the age a record is
    // accepted at. Not an undated record (an older node's): its every receipt renews it (see
    // `install_known_peer_in`), which skipping would stop (review 19 Nov).
    let now = now_unix_ms();
    // For measuring how often providers change (run with RUST_LOG=openhydra_pex_observe=debug):
    // every announcement received, with a fingerprint of what it says apart from its time.
    if tracing::enabled!(target: "openhydra_pex_observe", tracing::Level::DEBUG) {
        let mut what = record.clone();
        what.updated_unix_ms = 0;
        what.signature = String::new();
        what.load_pct = 0.0;
        what.queue_depth = 0;
        what.throughput_tok_s = 0.0;
        let fingerprint = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            serde_json::to_string(&what).unwrap_or_default().hash(&mut h);
            h.finish()
        };
        tracing::debug!(target: "openhydra_pex_observe", peer = %record.libp2p_peer_id, model = %record.model_id,
            updated_ms = record.updated_unix_ms, fingerprint = format!("{fingerprint:016x}"), bytes = parsed.to_string().len(), "announce");
    }
    if record.updated_unix_ms != 0
        && record.libp2p_peer_id == source_str
        && dht::check_record_age(&record, now).is_ok()
        && state.known_peers.get(&known_peer_key(&record)).is_some_and(|held| *held == record)
    {
        return true;
    }
    if let Err(e) = dht::pex_record_is_authentic(&record, &source_str) {
        warn!(%source_str, %e, "provider_pex: rejected advert (failed authenticity)");
        return false;
    }
    let Some(is_new) = install_known_peer(state, &record, now_unix_ms()) else {
        debug!(%source_str, "provider_pex: rejected advert (dated ahead, over an hour old, or older than the one held)");
        return false;
    };
    if is_new {
        info!(
            model_id = %record.model_id,
            peer_id = %record.peer_id,
            libp2p = %record.libp2p_peer_id,
            "provider_pex: learned new provider via gossip"
        );
    } else {
        debug!(peer_id = %record.peer_id, "provider_pex: refreshed cached provider");
    }
    true
}

/// M6/F1: is a `MODEL_WITHDRAWN` timestamp (unix seconds) close enough to `now_secs` to honour?
/// Two-sided so clock skew in either direction is tolerated; `abs_diff` can't underflow. Pure, so
/// the replay-window policy is unit-testable without a swarm.
fn withdrawal_is_fresh(timestamp_secs: u64, now_secs: u64, max_age_secs: u64) -> bool {
    now_secs.abs_diff(timestamp_secs) <= max_age_secs
}

/// M6: evict every `known_peers` entry for `(libp2p_peer_id, model_id)` — the data half of
/// handling a `MODEL_WITHDRAWN` tombstone, kept pure so the eviction is unit-testable without a
/// swarm (the author-authenticity check stays at the call site, where `message.source` lives).
/// Returns how many entries were removed (0 = we never knew this model from this peer). Matches
/// on the record fields, not the map key, so it's independent of the `known_peer_key` scheme.
fn evict_withdrawn_model(
    known_peers: &mut HashMap<String, PeerRecord>,
    libp2p_peer_id: &str,
    model_id: &str,
) -> usize {
    let before = known_peers.len();
    known_peers
        .retain(|_, record| !(record.libp2p_peer_id == libp2p_peer_id && record.model_id == model_id));
    before - known_peers.len()
}

/// How long a withdrawn model is remembered (as long as the gateway's sticky model list keeps one).
pub const WITHDRAWN_MODEL_MEMORY: std::time::Duration = std::time::Duration::from_secs(300);

/// Count one bootstrap's `PROVIDER_GONE` for `provider`, sent at `report_ms` (its signed time);
/// `Some((last_record_ms, first_report_ms))` once `quorum` distinct bootstraps have reported it (the
/// reports are then forgotten). The first report's own time, not when it arrived, is the cutoff for
/// undated records: a replayed report (any peer can re-send one within its freshness window) then
/// can't evict what the provider announced after it (review 2026-10-30). Pure.
fn note_provider_gone(
    pending: &mut HashMap<PeerId, (Vec<PeerId>, u64, u64)>,
    provider: PeerId,
    reporter: PeerId,
    last_record_ms: u64,
    quorum: usize,
    now_ms: u64,
    report_ms: u64,
) -> Option<(u64, u64)> {
    pending.retain(|_, (_, _, at)| now_ms.saturating_sub(*at) <= PROVIDER_GONE_MAX_AGE_SECS * 1000);
    if !pending.contains_key(&provider) && pending.len() >= MAX_PROVIDER_GONE_PENDING {
        if let Some(oldest) = pending.iter().min_by_key(|(_, (_, _, at))| *at).map(|(p, _)| *p) {
            pending.remove(&oldest);
        }
    }
    let report_ms = report_ms.min(now_ms);
    let entry = pending.entry(provider).or_insert_with(|| (Vec::new(), 0, report_ms));
    entry.2 = entry.2.min(report_ms);
    if !entry.0.contains(&reporter) {
        entry.0.push(reporter);
    }
    entry.1 = entry.1.max(last_record_ms);
    if entry.0.len() >= quorum.max(1) {
        let (_, last, first) = pending.remove(&provider)?;
        return Some((last, first));
    }
    None
}

/// Drop `provider`'s cached records that a quorum of bootstraps reported gone: those no newer than
/// the newest record the bootstraps held (`last_record_ms`), and undated ones not received since
/// the first report (`first_at_ms`) — a provider that is in fact alive has announced since, and its
/// newer record stays. Returns the models dropped. Pure.
fn evict_gone_provider(
    known: &mut HashMap<String, PeerRecord>,
    received: &HashMap<String, u64>,
    provider: &str,
    last_record_ms: u64,
    first_at_ms: u64,
) -> Vec<String> {
    let mut models = Vec::new();
    known.retain(|key, r| {
        let gone = r.libp2p_peer_id == provider
            && if r.updated_unix_ms == 0 {
                received.get(key).map_or(true, |at| *at <= first_at_ms)
            } else {
                r.updated_unix_ms <= last_record_ms
            };
        if gone {
            models.push(r.model_id.clone());
        }
        !gone
    });
    models.sort();
    models.dedup();
    models
}

/// At most this many models remembered as withdrawn, and (model, provider) announcements remembered
/// for it (review 2026-10-14, L7: the map only shrank when a gateway listed its models).
const MAX_WITHDRAWN_MODELS: usize = 4096;
const MAX_MODEL_SEEN: usize = 32_768;

/// Note that `peer` announced `model` (now): see `LoopState::model_seen`.
fn note_model_seen(seen: &mut HashMap<(String, String), std::time::Instant>, model: &str, peer: &str, now: std::time::Instant) {
    let key = (model.to_string(), peer.to_string());
    if !seen.contains_key(&key) && seen.len() >= MAX_MODEL_SEEN {
        seen.retain(|_, at| now.duration_since(*at) <= WITHDRAWN_MODEL_MEMORY);
        if seen.len() >= MAX_MODEL_SEEN {
            return; // full of fresh announcements: this one isn't remembered
        }
    }
    seen.insert(key, now);
}

/// After a withdrawal by `peer` evicted `model`: remember it if no other provider serves it
/// (then it has really left the network, rather than lost one of its providers) - none known now,
/// and none announced it within [`WITHDRAWN_MODEL_MEMORY`] (its record may have lapsed here). The
/// withdrawing peer's own announcement is forgotten: it no longer serves the model, so when the last
/// of several providers withdraws, the model goes at once (second review 2026-10-19).
fn note_withdrawn_model(
    withdrawn: &mut HashMap<String, std::time::Instant>,
    known_peers: &HashMap<String, PeerRecord>,
    seen: &mut HashMap<(String, String), std::time::Instant>,
    model: &str,
    peer: &str,
    now: std::time::Instant,
) {
    seen.remove(&(model.to_string(), peer.to_string()));
    if known_peers.values().any(|r| r.model_id == model) {
        return;
    }
    let others_lately = seen
        .iter()
        .any(|((m, p), at)| m == model && p != peer && now.duration_since(*at) <= WITHDRAWN_MODEL_MEMORY);
    if others_lately {
        return;
    }
    withdrawn.retain(|_, at| now.duration_since(*at) <= WITHDRAWN_MODEL_MEMORY);
    if withdrawn.len() >= MAX_WITHDRAWN_MODELS {
        if let Some(oldest) = withdrawn.iter().min_by_key(|(_, at)| **at).map(|(m, _)| m.clone()) {
            withdrawn.remove(&oldest);
        }
    }
    withdrawn.insert(model.to_string(), now);
}

/// The remembered withdrawals still within [`WITHDRAWN_MODEL_MEMORY`] whose model no known provider
/// serves now (a re-share brings it back); older ones are forgotten.
fn recently_withdrawn(
    withdrawn: &mut HashMap<String, std::time::Instant>,
    known_peers: &HashMap<String, PeerRecord>,
    now: std::time::Instant,
) -> Vec<String> {
    withdrawn.retain(|_, at| now.duration_since(*at) <= WITHDRAWN_MODEL_MEMORY);
    let mut out: Vec<String> =
        withdrawn.keys().filter(|m| !known_peers.values().any(|r| &r.model_id == *m)).cloned().collect();
    out.sort();
    out
}

/// C11: is our last completed discover for `model` still within `ttl_ms` and the same
/// net-generation? Pure, so the cache-freshness policy is unit-testable without a swarm.
fn discover_cache_fresh(
    cache: &HashMap<String, (u64, u64)>,
    model: &str,
    now_ms: u64,
    cur_gen: u64,
    ttl_ms: u64,
) -> bool {
    matches!(cache.get(model), Some(&(at_ms, at_gen)) if at_gen == cur_gen && now_ms.saturating_sub(at_ms) < ttl_ms)
}

/// How [`handle_discover`] answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiscoverMode {
    /// A recent lookup is cached: answer from the known providers, no new lookup.
    CacheHit,
    /// Answer from the known providers now and run a lookup in the background.
    AnswerThenRefresh,
    /// Nothing known, or the caller just found every known provider failing: wait for the lookup.
    WaitForLookup,
}

fn discover_mode(providers_known: bool, cache_fresh: bool, wait_for_lookup: bool) -> DiscoverMode {
    match (providers_known, wait_for_lookup, cache_fresh) {
        (false, _, _) | (true, true, _) => DiscoverMode::WaitForLookup,
        (true, false, true) => DiscoverMode::CacheHit,
        (true, false, false) => DiscoverMode::AnswerThenRefresh,
    }
}

/// C11: drop discover-cache entries past `ttl_ms` or from a superseded net-generation, so the
/// map stays bounded to models discovered in the last TTL under the current generation — it
/// can't grow unbounded across distinct (client-supplied) model_ids, nor accumulate dead
/// entries after each roam/wake bumps the generation. Keep-condition mirrors
/// [`discover_cache_fresh`]. Run on the periodic reaper tick.
fn prune_discover_cache(cache: &mut HashMap<String, (u64, u64)>, now_ms: u64, cur_gen: u64, ttl_ms: u64) {
    cache.retain(|_model, &mut (at_ms, at_gen)| at_gen == cur_gen && now_ms.saturating_sub(at_ms) < ttl_ms);
}

/// Build `DiscoveredPeer`s from records, stamping the R-DHT-8 liveness hint (is there a live
/// libp2p connection to each provider right now). Shared by the C11 cache-hit early-reply and
/// the query-completion reply path so both surface the same connected/failover signal.
fn discovered_from_records(state: &LoopState, records: &[PeerRecord]) -> Vec<DiscoveredPeer> {
    let mut peers: Vec<DiscoveredPeer> = records.iter().map(record_to_discovered).collect();
    for p in &mut peers {
        if let Ok(pid) = p.libp2p_peer_id.parse::<PeerId>() {
            p.connected = state.peer_connections.contains_key(&pid);
        }
    }
    peers
}

/// Handle a discover command: find providers for the model via Kademlia
/// provider API (Task 2.1: Option C).
fn handle_discover(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    model_id: &str,
    reply: oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>,
    state: &mut LoopState,
) {
    // C11: a recent lookup for this model (on this network) is answered from the providers known.
    let now_ms = now_unix_ms();
    let cur_gen = state.net_generation.load(std::sync::atomic::Ordering::Relaxed);
    let known = known_for_discover(swarm, state, model_id);
    let mode = discover_mode(
        !known.is_empty(),
        discover_cache_fresh(&state.discover_cache, model_id, now_ms, cur_gen, DISCOVER_CACHE_TTL_MS),
        state.discover_wait_for_lookup.contains_key(model_id),
    );
    match mode {
        DiscoverMode::CacheHit => {
            debug!(model_id, n = known.len(), "discover: C11 cache hit");
            let _ = reply.send(Ok(known));
        }
        // Phase 4 (1 Dec 2026): Kademlia holds no model records; the lookup is the home bootstrap's
        // registry (shared between the bootstraps). Known providers: answered now, refreshed behind.
        DiscoverMode::AnswerThenRefresh => {
            debug!(model_id, n = known.len(), "discover: answered from known providers, refreshing from the registry");
            let _ = reply.send(Ok(known));
            start_discover_lookup(swarm, state, model_id, None);
        }
        // Nothing known, or every known one just failed: the registry's answer (with them).
        DiscoverMode::WaitForLookup => start_discover_lookup(swarm, state, model_id, Some(reply)),
    }
}

/// What a discover answers with: the providers known for `model_id` (not this node), or, when none
/// is, those only a peer's snapshot named (phase 4 note 1).
fn known_for_discover(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, model_id: &str) -> Vec<DiscoveredPeer> {
    let local_id = swarm.local_peer_id().to_base58();
    let seed: Vec<PeerRecord> = state
        .known_peers
        .values()
        .filter(|r| r.model_id == model_id && r.libp2p_peer_id != local_id)
        .cloned()
        .collect();
    discovered_from_records(state, &seed)
}

/// A registry lookup for a discover of `model_id`.
struct DiscoverLookup {
    id: request_response::OutboundRequestId,
    /// `discover_seq` when it started: it clears an invalidate made before it, never one after.
    seq: u64,
    waiters: Vec<oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>>,
}

/// Whether a lookup started at `lookup_seq` clears the wait flag an invalidate set at `flag_seq`:
/// only one that started after it (one already running when every candidate failed predates the
/// failure).
fn lookup_clears_wait(flag_seq: Option<u64>, lookup_seq: u64) -> bool {
    flag_seq.is_none_or(|f| lookup_seq >= f)
}

/// Run a registry lookup for `model_id`, or join the one running (unless it started before the
/// model's latest invalidate: then a new one replaces it, the old one's answer still installing its
/// records). `waiter` (none: a background refresh) is answered when it ends. With no bootstrap to
/// ask: just after waking, it waits for one (`discover_waiting`); otherwise it is answered with what
/// is known.
fn start_discover_lookup(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    model_id: &str,
    waiter: Option<oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>>,
) {
    let flag = state.discover_wait_for_lookup.get(model_id).copied();
    if let Some(running) = state.discover_lookups.get_mut(model_id) {
        if lookup_clears_wait(flag, running.seq) {
            running.waiters.extend(waiter);
            debug!(model_id, "discover: joined the lookup running");
            return;
        }
    }
    let Some(pid) = hold_order(state).into_iter().find(|b| live_connected(swarm, state, b)) else {
        if let Some(w) = waiter {
            if state.woke_at.is_some_and(|t| t.elapsed() < crate::on_demand::WAKE_WAIT) && state.discover_waiting.len() < 256 {
                state.discover_waiting.push((model_id.to_string(), w, std::time::Instant::now() + crate::on_demand::WAKE_WAIT));
            } else {
                let _ = w.send(Ok(known_or_unconfirmed(swarm, state, model_id)));
            }
        }
        return;
    };
    let id = swarm
        .behaviour_mut()
        .registry_query
        .send_request(&pid, RegistryQuery { model_id: model_id.to_string(), ..Default::default() });
    let mut waiters: Vec<_> = waiter.into_iter().collect();
    // One it replaces (started before the invalidate): its callers wait for this one instead.
    if let Some(old) = state.discover_lookups.remove(model_id) {
        waiters.extend(old.waiters);
    }
    state.discover_lookups.insert(model_id.to_string(), DiscoverLookup { id, seq: state.discover_seq, waiters });
    state.discover_by_request.insert(id, model_id.to_string());
    debug!(%pid, model_id, "discover: asking the registry");
}

/// The providers known for `model_id`, else the unconfirmed ones.
fn known_or_unconfirmed(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, model_id: &str) -> Vec<DiscoveredPeer> {
    let known = known_for_discover(swarm, state, model_id);
    if !known.is_empty() {
        return known;
    }
    discovered_from_records(state, &state.unconfirmed.for_model(model_id, now_unix_ms()))
}

/// A discover lookup's request `id` ended (`answered`: the registry replied; its records are
/// installed already). The lookup it was, if still the model's, ends: its waiters get the providers
/// known now (newest records), the cache is marked fresh, and an invalidate made before it started is
/// cleared.
fn finish_discover_lookup(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, id: request_response::OutboundRequestId, answered: bool) {
    let Some(model) = state.discover_by_request.remove(&id) else { return };
    if state.discover_lookups.get(&model).is_none_or(|l| l.id != id) {
        return; // replaced: its records are in, the lookup that replaced it answers
    }
    let lookup = state.discover_lookups.remove(&model).expect("present");
    if answered {
        let cur_gen = state.net_generation.load(std::sync::atomic::Ordering::Relaxed);
        state.discover_cache.insert(model.clone(), (now_unix_ms(), cur_gen));
        if lookup_clears_wait(state.discover_wait_for_lookup.get(&model).copied(), lookup.seq) {
            state.discover_wait_for_lookup.remove(&model);
        }
    }
    let peers = known_or_unconfirmed(swarm, state, &model);
    for w in lookup.waiters {
        let _ = w.send(Ok(peers.clone()));
    }
}

/// Handle a resolve_address command.
fn handle_resolve(
    state: &LoopState,
    peer_id: &str,
    reply: oneshot::Sender<Result<String, String>>,
) {
    // Look up the peer in our known_peers cache. `known_peers` is now keyed by (peer_id,
    // model_id), and the reachability fields (relay_address/host/port) are node-level — identical
    // across a node's models — so match by the record's peer_id and take any of its entries.
    if let Some(record) = state.known_peers.values().find(|r| r.peer_id == peer_id) {
        if record.requires_relay && !record.relay_address.is_empty() {
            // Peer needs relay — return the relay circuit address.
            let _ = reply.send(Ok(record.relay_address.clone()));
        } else {
            // Direct connection.
            let _ = reply.send(Ok(format!("{}:{}", record.host, record.port)));
        }
    } else {
        let _ = reply.send(Err(format!("peer {peer_id} not found in cache")));
    }
}

/// A peer we hold no live connection to failed an outgoing dial: drop it from the Kademlia
/// routing table so routing stops preferring that dead path (a later serve re-discovers it on
/// demand). (No-op if the peer is in fact still connected.)
///
/// It deliberately does **NOT** touch `known_peers`. An outgoing dial to a NAT'd / relayed
/// provider fails routinely (DCUtR attempts, relay churn, transient direct-dial failures), and
/// wiping the cache here dropped the provider's *entire* model set on every such hiccup — so a
/// multi-model provider collapsed to ~1 model in the browse list / desktop Models view (regression
/// vs v0.3.13, which only evicted after a 5-dial retry ladder). `known_peers` has its own liveness
/// reaper (retain-if-connected-or-fresh, `KNOWN_PEER_TTL_MS`) kept warm by PEX, so a genuinely
/// departed peer still ages out within the TTL while a transiently-unreachable one survives.
///
/// The address book (addresses kept for our own reconnects) loses only `failed`, the addresses a dial
/// just tried and couldn't reach: a ping failure, Kademlia finding no route, or a single-address dial
/// (a hole-punch, a reversal) failing says nothing about the peer's other addresses, which are what a
/// reconnect after a drop needs (review 2026-10-29: they were all wiped).
fn evict_unreachable_peer(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, pid: PeerId, failed: &[Multiaddr]) {
    if swarm.is_connected(&pid) {
        return;
    }
    swarm.behaviour_mut().kademlia.remove_peer(&pid);
    for addr in failed {
        swarm.behaviour_mut().address_book.remove(&pid, addr);
    }
    debug!(%pid, "removed unreachable peer from the routing table (known_peers left to the TTL reaper)");
}

/// The addresses a failed dial tried, as libp2p reports them (only transport failures name them).
fn dial_error_addrs(error: &libp2p::swarm::DialError) -> Vec<Multiaddr> {
    match error {
        libp2p::swarm::DialError::Transport(errs) => errs.iter().map(|(a, _)| a.clone()).collect(),
        _ => Vec::new(),
    }
}

/// F-5: backoff schedule (in ms) for relay-RESERVATION retries.
///
/// ``attempt`` is 1-based (the attempt number we just made / are scheduling
/// the wait after). Fast initial retries then exponential backoff, capped at
/// 120 s: 1s, 2s, 4s, 8s, 16s, 32s, 64s, 120s × 5, then every 10 minutes from the 13th
/// attempt. So a flapping or down relay neither tight-loops the event loop nor strands us
/// permanently — we keep probing, every 2 minutes for a while, then every 10, and recover
/// within a couple seconds of a brief blip. Pure + unit-tested.
fn reservation_retry_delay_ms(attempt: u32) -> u64 {
    // A relay that has refused us this often (about 13 minutes of retries) may never take us — a
    // private bootstrap that doesn't run a relay, or one at its limit: try it every 10 minutes from
    // then on, which still finds it once it's back.
    if attempt > RESERVATION_RETRIES_BEFORE_SLOW {
        return 600_000;
    }
    // Cap the shift so ``1 << shift`` can't overflow and the value saturates
    // at the 120 s ceiling well before then.
    let shift = attempt.saturating_sub(1).min(7);
    let ms = 1000u64.saturating_mul(1u64 << shift);
    ms.min(120_000)
}

/// Reservation retries on one relay after which they slow to every 10 minutes and are logged once
/// an hour (see [`reservation_retry_delay_ms`]).
const RESERVATION_RETRIES_BEFORE_SLOW: u32 = 12;

/// Whether retry `attempt` is worth a warning: the first [`RESERVATION_RETRIES_BEFORE_SLOW`], then
/// one an hour.
fn reservation_retry_loud(attempt: u32) -> bool {
    attempt <= RESERVATION_RETRIES_BEFORE_SLOW || attempt % 6 == 0
}

/// F-5: record that a relay reservation for ``circuit_addr`` is lost and
/// schedule the next retry with backoff. Idempotent-ish: advances the attempt
/// counter and pushes the next-attempt deadline out per the backoff schedule.
/// For a node whose relays are only its own bootstraps (not on OpenHydra's public network): when a
/// reservation on one fails, what to tell its operator (review 2026-10-14, L9). A bootstrap that
/// doesn't run a relay leaves a node behind NAT unreachable, and nothing said so. `None` on the
/// public network (OpenHydra's relays are there too).
fn private_relay_hint(relays: &[Multiaddr], circuit: &Multiaddr, reason: &str) -> Option<String> {
    let production = crate::relay::bootstrap_relay_peer_ids();
    if crate::relay::relay_peer_ids(relays).iter().any(|p| production.contains(p)) {
        return None;
    }
    let relay: Multiaddr = circuit.iter().take_while(|p| !matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)).collect();
    Some(format!(
        "couldn't reserve a relay slot on {relay} ({reason}). This node relays only through its own bootstraps (none is OpenHydra's): \
         if they don't run a relay, peers behind NAT can't reach it. Run them as openhydra-bootstrap (which relays; \
         on a private network give it --external with the address peers reach it at), or pass --public-relays on to use \
         OpenHydra's relays too."
    ))
}

/// The relay a circuit address goes through: the peer id just before `/p2p-circuit`.
/// The relays (peer ids, sorted, once each) that a peer's relayed connections run through.
fn relays_of(relay_conns: &[libp2p::swarm::ConnectionId], relayed_via: &HashMap<libp2p::swarm::ConnectionId, PeerId>) -> Vec<String> {
    let mut out: Vec<String> = relay_conns.iter().filter_map(|c| relayed_via.get(c)).map(|p| p.to_base58()).collect();
    out.sort();
    out.dedup();
    out
}

fn circuit_relay(addr: &Multiaddr) -> Option<PeerId> {
    let mut last = None;
    for p in addr.iter() {
        match p {
            libp2p::multiaddr::Protocol::P2p(id) => last = Some(id),
            libp2p::multiaddr::Protocol::P2pCircuit => return last,
            _ => {}
        }
    }
    None
}

/// The circuit to reserve on `relay` at: its first address in `relays` (the one startup uses;
/// v4 is listed first and is universally reachable), else `seen` cut at `/p2p-circuit`.
fn reservation_circuit(relays: &[Multiaddr], relay: PeerId, seen: Option<&Multiaddr>) -> Option<Multiaddr> {
    let circuit = libp2p::multiaddr::Protocol::P2pCircuit;
    relays
        .iter()
        .find(|a| a.iter().any(|p| p == libp2p::multiaddr::Protocol::P2p(relay)))
        .map(|a| a.clone().with(circuit.clone()))
        .or_else(|| {
            let seen = seen?;
            let mut out = Multiaddr::empty();
            for p in seen.iter() {
                let done = p == circuit;
                out.push(p);
                if done {
                    return Some(out);
                }
            }
            None
        })
}

/// #4: a reservation goes over the address family we are connected to that relay by (our newest
/// direct connection to it), or the relay list's first address would be used: IPv4, even when only
/// IPv6 connected (local test 27 Nov: the reservation kept failing over a dead IPv4 address).
fn reservation_family(state: &LoopState, relay: PeerId, circuit: Multiaddr) -> Multiaddr {
    let is_v6 = |a: &Multiaddr| matches!(dial_transport(a), Some((Some(true), _, _)));
    let connected_v6 = state
        .conn_remote_addrs
        .values()
        .filter(|(p, a, _)| *p == relay && !a.iter().any(|x| matches!(x, libp2p::multiaddr::Protocol::P2pCircuit)))
        .max_by_key(|(_, _, since)| *since)
        .and_then(|(_, a, _)| dial_transport(a).and_then(|(v6, _, _)| v6));
    let Some(want_v6) = connected_v6 else { return circuit };
    if is_v6(&circuit) == want_v6 {
        return circuit;
    }
    let id = libp2p::multiaddr::Protocol::P2p(relay);
    state
        .relays
        .iter()
        .find(|a| is_v6(a) == want_v6 && a.iter().any(|p| p == id))
        .map(|a| a.clone().with(libp2p::multiaddr::Protocol::P2pCircuit))
        .unwrap_or(circuit)
}

fn relay_has_listener(state: &LoopState, relay: PeerId) -> bool {
    state.relay_listeners.values().any(|r| *r == relay)
}

/// Ask `relay` for a reservation at `circuit`, unless one of our listeners already holds or is
/// requesting one there: a second would make libp2p close one of them (the F6 hazard). Returns
/// whether a request went out.
fn request_reservation(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    relay: PeerId,
    circuit: Multiaddr,
    why: &'static str,
) -> bool {
    if not_reserved_on(state, relay) || relay_has_listener(state, relay) {
        return false;
    }
    let circuit = reservation_family(state, relay, circuit);
    match swarm.listen_on(circuit.clone()) {
        Ok(id) => {
            state.relay_listeners.insert(id, relay);
            info!(addr = %circuit, why, "listening via relay (reservation requested)");
            true
        }
        Err(e) => {
            warn!(addr = %circuit, error = %e, why, "relay listen failed");
            schedule_reservation_retry(state, relay, circuit);
            false
        }
    }
}

/// `--no-openhydra-relays`: `relay` is one of OpenHydra's, never reserved on (nor retried).
fn not_reserved_on(state: &LoopState, relay: PeerId) -> bool {
    state.no_openhydra_relays && crate::relay::bootstrap_relay_peer_ids().contains(&relay)
}

/// Phase 2: how many relays a sharing node reserves on. One left a provider unreachable for about
/// a quarter of requests while its relay was down (prototype, N3); two lost none.
const RESERVE_ON: usize = 2;
/// Phase 2: how long a relay that dropped or refused our reservation is passed over.
const RELAY_AVOID: std::time::Duration = std::time::Duration::from_secs(300);

/// The relays to reserve on now and the circuit for each. `AllRelays`: every relay in
/// `state.relays` with no listener of ours on it, once, at its first listed address. `WhenSharing`:
/// none until the node shares; then this node's own bootstraps that aren't OpenHydra's
/// ([`own_bootstrap_relays`], always), and enough of the others to hold [`RESERVE_ON`] in all, from
/// the relays we're connected to directly, first connected first (the nearest: they're all dialled
/// at once), passing over ones that refused us lately ([`RELAY_AVOID`]).
fn relays_to_reserve(state: &LoopState) -> Vec<(PeerId, Multiaddr)> {
    let every = every_relay_to_reserve(state);
    if state.reserve_policy == crate::relay::ReservePolicy::AllRelays {
        return every;
    }
    if !state.reserving {
        return Vec::new();
    }
    let now = std::time::Instant::now();
    let own = own_bootstrap_relays(state);
    let mut candidates: Vec<(std::time::Instant, PeerId, Multiaddr)> = every
        .into_iter()
        .filter(|(relay, _)| !state.relay_avoid.get(relay).is_some_and(|at| now.duration_since(*at) < RELAY_AVOID))
        .filter_map(|(relay, circuit)| Some((*state.relay_connected_at.get(&relay)?, relay, circuit)))
        .collect();
    candidates.sort_by_key(|(at, ..)| *at);
    let (required, others): (Vec<_>, Vec<_>) = candidates.into_iter().partition(|(_, relay, _)| own.contains(relay));
    // Own bootstraps without a listener count as wanted whether or not they can be had now: a lost
    // one is retried, not replaced by another relay. Not one refusing us (`relay_avoid`): counted,
    // it left the node on one reservation for as long as it refused (adversarial review 29 Nov).
    let avoided = |r: &PeerId| state.relay_avoid.get(r).is_some_and(|at| now.duration_since(*at) < RELAY_AVOID);
    let own_unheld = own.iter().filter(|r| !relay_has_listener(state, **r) && !avoided(r)).count();
    let need = reserve_on_count(state).saturating_sub(relays_reserved_on(state) + own_unheld);
    required
        .into_iter()
        .chain(others.into_iter().take(need))
        .map(|(_, relay, circuit)| (relay, circuit))
        .collect()
}

/// Phase 2: this node's own bootstraps that aren't OpenHydra's (a private deployment's, or one the
/// operator added), among its relays: always reserved on under policy B, since a consumer that knows
/// only those reaches us only through them (adversarial review 29 Nov: the two nearest relays could
/// both be OpenHydra's).
///
/// Only on the public network, where OpenHydra's relays are among this node's (`relay::relay_addrs`
/// adds them exactly then): on a private deployment or a load rig every bootstrap is "own", and the
/// rule reserved on all of them, which is policy B off (adversarial review 29 Nov). There the plain
/// rule holds: the nearest [`RESERVE_ON`].
fn own_bootstrap_relays(state: &LoopState) -> Vec<PeerId> {
    let production = crate::relay::bootstrap_relay_peer_ids();
    let relays = crate::relay::relay_peer_ids(&state.relays);
    if !relays.iter().any(|r| production.contains(r)) {
        return Vec::new();
    }
    crate::on_demand::distinct_bootstraps(&state.bootstrap_peers)
        .into_iter()
        .filter(|b| !production.contains(b) && relays.contains(b))
        .collect()
}

/// Phase 2: how many relays a sharing node holds a reservation on: [`RESERVE_ON`], or more when it
/// has more of its own bootstraps ([`own_bootstrap_relays`]).
fn reserve_target(state: &LoopState) -> usize {
    reserve_on_count(state).max(own_bootstrap_relays(state).len())
}

/// How many relays to reserve on, own bootstraps aside: [`RESERVE_ON`] for a sharing node; for one
/// reachable only for its private swarms (fix plan A), the count it was given (one), at most that.
fn reserve_on_count(state: &LoopState) -> usize {
    if state.swarm_reach > 0 && !state.announced && !state.provides {
        state.swarm_reach.min(RESERVE_ON)
    } else {
        RESERVE_ON
    }
}

/// Fix plan A: hold `relays` reservations for this node's private swarms, or (0) stop. Turned on,
/// the node reserves now and stays connected (woken if idle); turned off, a node that doesn't
/// otherwise share lets its reservations go and may idle again.
fn set_swarm_reach(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, relays: usize) {
    if state.swarm_reach == relays {
        return;
    }
    let was = state.swarm_reach;
    state.swarm_reach = relays;
    if relays > 0 {
        info!(relays, "private swarm owner: reserving so members can reach this node");
        if state.idle_gate.is_idle() {
            wake(swarm, state);
        }
        state.last_use = std::time::Instant::now();
        state.reserving = true;
        reserve_on_relays(swarm, state, "private swarm");
        release_extra_reservation(swarm, state);
        return;
    }
    info!(was, "private swarm owner: nothing to keep reachable for");
    let otherwise = state.announced || state.provides || state.reserve_policy == crate::relay::ReservePolicy::AllRelays;
    if otherwise {
        return;
    }
    state.reserving = false;
    for (id, _) in std::mem::take(&mut state.relay_listeners) {
        state.released_listeners.insert(id);
        swarm.remove_listener(id);
    }
    state.relay_reservation_retries.clear();
}

/// How many relays we hold or are requesting a reservation on.
fn relays_reserved_on(state: &LoopState) -> usize {
    state.relay_listeners.values().collect::<std::collections::HashSet<_>>().len()
}

/// Phase 2: the circuit listener to close now that more relays are reserved on than the target
/// ([`reserve_target`]), if any: an own bootstrap counts within the target, so when its reservation
/// lands after two OpenHydra relays were reserved (they connect first), one of those goes: the one
/// we connected to last (the farthest). Without this a node held three (adversarial review 29 Nov).
/// Never an own bootstrap's, and never under `AllRelays`.
fn reservation_to_release(state: &LoopState) -> Option<libp2p::core::transport::ListenerId> {
    if state.reserve_policy != crate::relay::ReservePolicy::WhenSharing || relays_reserved_on(state) <= reserve_target(state) {
        return None;
    }
    let own = own_bootstrap_relays(state);
    // Only once the own bootstraps asked are held: one still being requested may be refused.
    let landed = |r: &PeerId| state.reserved_circuits.iter().any(|c| c.parse::<Multiaddr>().ok().as_ref().and_then(circuit_relay) == Some(*r));
    if own.iter().any(|r| relay_has_listener(state, *r) && !landed(r)) {
        return None;
    }
    state
        .relay_listeners
        .iter()
        .filter(|(_, relay)| !own.contains(relay))
        .max_by_key(|(_, relay)| state.relay_connected_at.get(relay).copied())
        .map(|(id, _)| *id)
}

/// Close the reservation past the target, if any ([`reservation_to_release`]). Its close is ours,
/// not a lost reservation: no retry and no replacement follow (`released_listeners`).
fn release_extra_reservation(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let Some(id) = reservation_to_release(state) else { return };
    if let Some(relay) = state.relay_listeners.remove(&id) {
        info!(%relay, "holding one reservation more than the target; releasing the farthest");
        state.relay_reservation_retries.remove(&relay);
    }
    state.released_listeners.insert(id);
    swarm.remove_listener(id);
}

/// The relay `relay`'s reservation was lost: if our last announced record names it, that record
/// now names a dead circuit, so re-announce soon (jittered, as for a reservation coming back), naming
/// another relay. Only a reservation coming back scheduled one, and a node whose named relay went
/// kept naming it until its next periodic re-announce (adversarial review 29 Nov).
fn named_relay_lost(state: &mut LoopState, relay: PeerId, now: std::time::Instant, unit: f64) {
    if !state.announced || state.record_named_relay != Some(relay) {
        return;
    }
    let at = reannounce_for_reservation_when(state.reannounced_for_reservation_at, now, unit);
    let at = state.reannounce_for_reservation_due_at.map_or(at, |t| t.min(at));
    state.reannounce_for_reservation_due_at = Some(at);
    debug!(%relay, "the relay our record names lost our reservation: re-announce scheduled");
}

/// Every relay in `state.relays` with no listener of ours on it, once, at its first listed address.
/// With `--no-openhydra-relays`, OpenHydra's own relays aren't among them.
fn every_relay_to_reserve(state: &LoopState) -> Vec<(PeerId, Multiaddr)> {
    let mut out: Vec<(PeerId, Multiaddr)> = Vec::new();
    for relay_multiaddr in &state.relays {
        let Some(relay) = relay_multiaddr.iter().find_map(|p| match p {
            libp2p::multiaddr::Protocol::P2p(id) => Some(id),
            _ => None,
        }) else {
            continue;
        };
        if not_reserved_on(state, relay) || relay_has_listener(state, relay) || out.iter().any(|(r, _)| *r == relay) {
            continue;
        }
        out.push((relay, relay_multiaddr.clone().with(libp2p::multiaddr::Protocol::P2pCircuit)));
    }
    out
}

/// Reserve once on every relay in `state.relays` that we don't hold or request a reservation on.
fn reserve_on_relays(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    why: &'static str,
) {
    for (relay, circuit) in relays_to_reserve(state) {
        request_reservation(swarm, state, relay, circuit, why);
    }
}

/// A reservation on `relay` was lost or `refused`. `AllRelays`: retry that relay, backed off (F-5).
/// `WhenSharing`: reserve on another relay instead when one can be had, passing this one over for
/// [`RELAY_AVOID`] only if it refused the reservation (a lost connection, as on a network change,
/// says nothing against the relay, even while another connection to it stays: adversarial review
/// 29 Nov); retry it, backed off, when no other can. Never at once on the same relay: a listener
/// that keeps closing would make that a tight loop.
fn reservation_lost(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    relay: PeerId,
    circuit: Multiaddr,
    refused: bool,
) {
    if state.reserve_policy == crate::relay::ReservePolicy::WhenSharing {
        if !state.reserving {
            return;
        }
        if refused {
            state.relay_avoid.insert(relay, std::time::Instant::now());
        }
        let picks: Vec<(PeerId, Multiaddr)> = relays_to_reserve(state).into_iter().filter(|(r, _)| *r != relay).collect();
        let replaced = !picks.is_empty() && !own_bootstrap_relays(state).contains(&relay);
        for (other, circuit) in picks {
            request_reservation(swarm, state, other, circuit, "replacing a lost reservation");
        }
        if replaced {
            // Its backed-off retry isn't wanted any more: it would make a third reservation.
            state.relay_reservation_retries.remove(&relay);
            info!(%relay, refused, "reservation lost; reserving on another relay");
            return;
        }
    }
    schedule_reservation_retry(state, relay, circuit);
}

/// Whether a closed reservation listener's error is the relay refusing the reservation (it denied
/// it, is at its limit, or runs no relay), not the connection it went over failing.
fn reservation_refused(e: &std::io::Error) -> bool {
    use libp2p::relay::outbound::hop::ReserveError;
    let mut refused = false;
    crate::transport::walk_errors(e, &mut |err| {
        if matches!(
            err.downcast_ref::<ReserveError>(),
            Some(ReserveError::Refused | ReserveError::ResourceLimitExceeded | ReserveError::Unsupported)
        ) {
            refused = true;
        }
    });
    refused
}

/// Phase 2: the node shares now (its first announce): reserve, as `WhenSharing` holds off until then.
fn start_reserving(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if state.reserving {
        // Reserving for private swarms only (fix plan A): sharing now wants the usual count.
        if state.swarm_reach > 0 {
            reserve_on_relays(swarm, state, "sharing");
        }
        return;
    }
    state.reserving = true;
    info!(relays = RESERVE_ON, "sharing: reserving relay slots so peers can reach us");
    reserve_on_relays(swarm, state, "sharing");
}

fn schedule_reservation_retry(state: &mut LoopState, relay: PeerId, circuit: Multiaddr) {
    let now = tokio::time::Instant::now();
    let entry = state
        .relay_reservation_retries
        .entry(relay)
        .or_insert((0, now, circuit));
    entry.0 = entry.0.saturating_add(1);
    let delay = reservation_retry_delay_ms(entry.0);
    entry.1 = now + std::time::Duration::from_millis(delay);
    if reservation_retry_loud(entry.0) {
        warn!(
            circuit = %entry.2, attempt = entry.0, backoff_ms = delay,
            "relay reservation lost — retry scheduled with backoff (F-5)",
        );
    } else {
        debug!(circuit = %entry.2, attempt = entry.0, backoff_ms = delay, "relay reservation retry scheduled (F-5)");
    }
}

/// A circuit listener closed: which relays now need a reservation (the ones it was on, if no other
/// listener of ours is on them), with the circuit to reserve at. A listener that closes before
/// reporting an address (a refused or duplicate request) is known by its id.
fn relays_to_re_reserve(
    state: &mut LoopState,
    listener: libp2p::core::transport::ListenerId,
    addresses: &[Multiaddr],
) -> Vec<(PeerId, Multiaddr)> {
    let mut relays: Vec<(PeerId, Option<Multiaddr>)> = Vec::new();
    if let Some(relay) = state.relay_listeners.remove(&listener) {
        relays.push((relay, None));
    }
    for addr in addresses {
        if let Some(relay) = circuit_relay(addr) {
            match relays.iter_mut().find(|(r, _)| *r == relay) {
                Some((_, seen)) => {
                    seen.get_or_insert_with(|| addr.clone());
                }
                None => relays.push((relay, Some(addr.clone()))),
            }
        }
    }
    relays
        .into_iter()
        .filter(|(relay, _)| !relay_has_listener(state, *relay))
        .filter_map(|(relay, seen)| Some((relay, reservation_circuit(&state.relays, relay, seen.as_ref())?)))
        .collect()
}

/// F-5: re-issue any due relay-reservation ``listen_on`` requests. Driven by
/// the existing `relay_retry_ticker` (250 ms). A relay is retried only once
/// its scheduled deadline passes, so repeated failure events coalesce into a
/// single spaced attempt instead of a tight loop; and not while a listener of
/// ours is still on it.
fn drive_reservation_retries(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
) {
    // Phase 2b: an idle node's dials are held back, so a retry would only be refused (a warning
    // each); they stay due and go once it wakes. (A node that reserves never goes idle, `sharing`;
    // this covers a reservation lost just as the node went idle.)
    if state.relay_reservation_retries.is_empty() || state.idle_gate.is_idle() {
        return;
    }
    let now = tokio::time::Instant::now();
    prune_unwanted_retries(state);
    for (relay, circuit) in due_reservation_retries(state, now) {
        // Checked again before each: one made earlier in this pass may have reached the target.
        if !retry_still_wanted(state, relay) {
            state.relay_reservation_retries.remove(&relay);
            continue;
        }
        if request_reservation(swarm, state, relay, circuit, "F-5 retry") {
            // Wait for the outcome: success clears the entry, a failure closes the listener,
            // which schedules the next (longer) wait. Until then nothing is due.
            if let Some(entry) = state.relay_reservation_retries.get_mut(&relay) {
                entry.1 = now + std::time::Duration::from_millis(reservation_retry_delay_ms(entry.0));
            }
        }
    }
}

/// Phase 2: whether a backed-off retry on `relay` is still wanted: always with every relay, and
/// for one of our own bootstraps ([`own_bootstrap_relays`]); else while fewer than the target are
/// held. A retry of a relay replaced meanwhile would add a reservation past the target
/// (adversarial review 29 Nov: a node could end with four).
fn retry_still_wanted(state: &LoopState, relay: PeerId) -> bool {
    state.reserve_policy == crate::relay::ReservePolicy::AllRelays
        || own_bootstrap_relays(state).contains(&relay)
        || relays_reserved_on(state) < reserve_target(state)
}

/// Phase 2: drop the retries no longer wanted ([`retry_still_wanted`]) once the target is held,
/// and any for a relay we hold a reservation on again.
fn prune_unwanted_retries(state: &mut LoopState) {
    if state.reserve_policy == crate::relay::ReservePolicy::AllRelays || relays_reserved_on(state) < reserve_target(state) {
        return;
    }
    let own = own_bootstrap_relays(state);
    let held: std::collections::HashSet<PeerId> = state.relay_listeners.values().copied().collect();
    state.relay_reservation_retries.retain(|r, _| own.contains(r) && !held.contains(r));
}

/// Failed pings, as libp2p reports them, after which a connection to one of our relays counts as
/// dead. libp2p keeps the first failure on a connection silent (libp2p-ping handler.rs), so 2
/// reported means 3 failed pings in a row: with 15 s pings and a 20 s timeout, about a minute.
const RELAY_PING_FAILURES_BEFORE_CLOSE: u32 = 2;

/// One of our direct connections to a relay.
#[derive(Debug, Clone)]
struct RelayConn {
    since: std::time::Instant,
    /// The IP the relay sees us at on it (identify's observed address), and whether that was one of
    /// our own interface addresses at the time (no NAT in between).
    seen_as: Option<(std::net::IpAddr, bool)>,
}

/// The IPs of our listen addresses (our interface addresses).
fn our_listen_ips(swarm: &libp2p::Swarm<OpenHydraBehaviour>) -> std::collections::HashSet<std::net::IpAddr> {
    swarm.listeners().filter_map(multiaddr_ip).collect()
}

/// Whether relay connection `connection` runs over a network this node has left: the relay saw us
/// at one of our own addresses and it isn't ours any more (no NAT: IPv6, or a public IPv4 on the
/// interface), or a newer relay connection sees us from another IPv4 /16 (behind NAT, the public
/// address changed). A container bridge going down, or an IPv6 temporary address the connection
/// doesn't use expiring, changes neither, so it never counts (review 2026-10-29).
fn relay_conn_on_old_network(
    conns: &HashMap<libp2p::swarm::ConnectionId, RelayConn>,
    connection: libp2p::swarm::ConnectionId,
    ours: &std::collections::HashSet<std::net::IpAddr>,
) -> bool {
    let Some(RelayConn { since, seen_as: Some((seen, was_ours)) }) = conns.get(&connection) else {
        return false;
    };
    if *was_ours && !ours.contains(seen) {
        return true;
    }
    let std::net::IpAddr::V4(seen) = seen else { return false };
    let slash16 = |ip: &std::net::Ipv4Addr| (ip.octets()[0], ip.octets()[1]);
    conns.values().any(|c| {
        c.since > *since
            && matches!(c.seen_as, Some((std::net::IpAddr::V4(other), _)) if slash16(&other) != slash16(seen))
    })
}

/// Count a failed ping on `connection`; true when it should be closed: a direct connection to one of
/// our relays that has failed [`RELAY_PING_FAILURES_BEFORE_CLOSE`] reported pings in a row (a success
/// resets the count) and runs over a network we've left ([`relay_conn_on_old_network`]). After a
/// network change the relay connections made on the old network can sit for many minutes with every
/// ping failing, holding the reservations' listeners open, so no new reservation is made and nothing
/// reaches us through the relay. Failed pings alone don't close a connection: a slow uplink carrying a
/// big relayed result can make pings fail on a connection that still works, and closing it would kill
/// every circuit through the relay. A peer that doesn't speak ping says nothing.
fn relay_connection_dead(
    state: &mut LoopState,
    peer: PeerId,
    connection: libp2p::swarm::ConnectionId,
    failure: &libp2p::ping::Failure,
    ours: &std::collections::HashSet<std::net::IpAddr>,
) -> bool {
    if matches!(failure, libp2p::ping::Failure::Unsupported)
        || !crate::relay::relay_peer_ids(&state.relays).contains(&peer)
    {
        return false;
    }
    let n = state.relay_ping_failures.entry(connection).or_insert(0);
    *n += 1;
    if *n < RELAY_PING_FAILURES_BEFORE_CLOSE {
        return false;
    }
    let old = relay_conn_on_old_network(&state.relay_conns, connection, ours);
    if old {
        state.relay_ping_failures.remove(&connection);
    }
    old
}

/// How long a response being written counts as under way when libp2p never reports on it: longer
/// than any write (a big result over a slow uplink), so a busy connection isn't taken for idle.
const RESPONSE_WRITING_TTL: std::time::Duration = std::time::Duration::from_secs(1800);

/// Whether anything is under way with `peer`: a request of ours waiting for its answer
/// (`pending_outbound` asks libp2p about one of our request ids), a request of its waiting for ours,
/// a response still being written to it, or a forward queued for it.
fn peer_busy(state: &LoopState, peer: PeerId, pending_outbound: impl Fn(&request_response::OutboundRequestId) -> bool) -> bool {
    state.inbound_proxy_channels.values().any(|(_, _, p, _)| *p == peer)
        || state.responses_writing.values().any(|(p, _)| *p == peer)
        || state.pending_relay_forwards.iter().any(|(p, ..)| *p == peer)
        || state.resend_queue.iter().any(|r| r.peer == peer)
        || state.pending_proxy.keys().any(|id| pending_outbound(id))
        || state.proxy_inflight.contains_key(&peer)
        || state.proxy_waiting.contains_key(&peer)
}

/// Count a failed ping on `connection`; true when it should be closed: a relayed connection that
/// has failed [`RELAY_PING_FAILURES_BEFORE_CLOSE`] reported pings in a row while nothing is under
/// way with its peer (`busy`, see [`peer_busy`]). When a provider moves to another network, the
/// circuit a consumer had to it ends on the relay's connection to the provider's old network,
/// which nothing closes for minutes; the consumer's next request rode it and timed out, and it was
/// replaced only ~2 min later (2026-10-29). A connection carrying a transfer can fail pings and
/// still work (pings queue behind the data), so a busy one is left to the request's own timeout;
/// closing an idle one costs nothing, the next request dials a fresh circuit. Connections to our
/// relays have their own rule ([`relay_connection_dead`]); a peer without ping says nothing.
fn relayed_connection_dead(
    state: &mut LoopState,
    peer: PeerId,
    connection: libp2p::swarm::ConnectionId,
    failure: &libp2p::ping::Failure,
    busy: bool,
) -> bool {
    if matches!(failure, libp2p::ping::Failure::Unsupported) || state.relayed_conns.get(&connection) != Some(&peer) {
        return false;
    }
    let n = state.relayed_ping_failures.entry(connection).or_insert(0);
    *n += 1;
    if *n < RELAY_PING_FAILURES_BEFORE_CLOSE || busy {
        return false;
    }
    state.relayed_ping_failures.remove(&connection);
    true
}

/// The relays whose retry is due at `now` and has no listener of ours on it yet.
fn due_reservation_retries(state: &LoopState, now: tokio::time::Instant) -> Vec<(PeerId, Multiaddr)> {
    state
        .relay_reservation_retries
        .iter()
        .filter(|(relay, (_, next, _))| now >= *next && !relay_has_listener(state, **relay))
        // Phase 2: a lost relay was replaced meanwhile; its retry isn't wanted.
        .filter(|(relay, _)| retry_still_wanted(state, **relay))
        .map(|(relay, (_, _, circuit))| (*relay, circuit.clone()))
        .collect()
}

/// F-5: a circuit through a relay came up — the reservation on that relay succeeded, so stop
/// retrying it.
fn clear_reservation_retry(state: &mut LoopState, addr: &Multiaddr) {
    if let Some(relay) = circuit_relay(addr) {
        state.relay_reservation_retries.remove(&relay);
    }
}

/// The relay circuit to name in our record ([`handle_announce`]), from the circuit listen addresses
/// we hold: through the relay we connected to first (`connected_at`; all are dialled at once, so the
/// nearest), an IPv4 TCP one of its first (every peer can dial it), then any; the same one each time.
/// The alphabetically first address named whichever relay sorted first, however far (adversarial
/// review 29 Nov).
fn record_relay_circuit(
    held: &std::collections::HashSet<String>,
    connected_at: &HashMap<PeerId, std::time::Instant>,
) -> Option<String> {
    let mut circuits: Vec<&String> = held.iter().filter(|a| a.contains("/p2p-circuit")).collect();
    circuits.sort();
    let since = |a: &str| a.parse::<Multiaddr>().ok().as_ref().and_then(circuit_relay).and_then(|r| connected_at.get(&r).copied());
    let v4_tcp = |a: &str| a.starts_with("/ip4/") && a.contains("/tcp/");
    circuits
        .into_iter()
        .min_by_key(|a| (since(a).is_none(), since(a), !v4_tcp(a)))
        .map(|a| a.to_string())
}

/// How long a relay that a peer's record named, and that didn't reach it, is passed over for that
/// peer: its next dial goes through every relay at once instead of failing through the named one
/// first (adversarial review 29 Nov: a record naming a dead relay cost every request a failed dial).
const NAMED_RELAY_FAILED_FOR: std::time::Duration = std::time::Duration::from_secs(60);
/// (peer, relay) pairs remembered so at most.
const MAX_NAMED_RELAY_FAILED: usize = 4096;

/// A dial to `peer` through the relays its record names (`relays`) failed at `now`.
fn note_named_relays_failed(state: &mut LoopState, peer: PeerId, relays: &[PeerId], now: std::time::Instant) {
    state.named_relay_failed.retain(|_, at| now.saturating_duration_since(*at) < NAMED_RELAY_FAILED_FOR);
    for relay in relays {
        if state.named_relay_failed.len() < MAX_NAMED_RELAY_FAILED || state.named_relay_failed.contains_key(&(peer, *relay)) {
            state.named_relay_failed.insert((peer, *relay), now);
        }
    }
}

/// A connection to `peer` came up at `remote`: if it runs through a relay, that relay reached the
/// peer, so it is no longer passed over for it. Only that relay: the others that failed lately
/// still did (adversarial review 29 Nov: any connection wiped the peer's whole entry, so the
/// fallback through every relay succeeding brought the dead named relay straight back). A direct
/// connection says nothing about the relays; their entries expire on their own.
fn clear_named_relay_failed(state: &mut LoopState, peer: PeerId, remote: &Multiaddr) {
    if let Some(relay) = circuit_relay(remote) {
        state.named_relay_failed.remove(&(peer, relay));
    }
}

/// The relay circuits a provider's own records name for it (checked as on the way in), to dial it
/// through those relays only, and those relays. A named relay we know ourselves (one of our relays)
/// is dialled at the addresses we know it by, IPv6 ones only where IPv6 works: the record's own
/// circuit could be an `/ip6` one that fails first on an IPv4-only consumer, or a `/dns4` one, which
/// the check on the way in drops (adversarial review 29 Nov). One that didn't reach this peer lately
/// ([`NAMED_RELAY_FAILED_FOR`]) is left out.
fn record_circuits(state: &LoopState, peer: &PeerId) -> (Vec<Multiaddr>, Vec<PeerId>) {
    let trusted = trusted_relay_pids(state);
    let me = peer.to_string();
    let now = std::time::Instant::now();
    let mut out: Vec<Multiaddr> = Vec::new();
    let mut named: Vec<PeerId> = Vec::new();
    for r in state.known_peers.values().filter(|r| r.libp2p_peer_id == me && !r.relay_address.is_empty()) {
        let Some(relay) = r.relay_address.parse::<Multiaddr>().ok().as_ref().and_then(circuit_relay) else { continue };
        if state.named_relay_failed.get(&(*peer, relay)).is_some_and(|at| now.saturating_duration_since(*at) < NAMED_RELAY_FAILED_FOR) {
            continue;
        }
        let id = libp2p::multiaddr::Protocol::P2p(relay);
        let known: Vec<Multiaddr> = state.relays.iter().filter(|a| a.iter().any(|p| p == id)).cloned().collect();
        let mut circuits = relay_circuit_addrs(&known, *peer, state.ipv6_capable);
        if known.is_empty() {
            if let Some(ma) = crate::relay::safe_injectable_circuit_addr(&r.relay_address, peer, &trusted) {
                let ma = if ma.iter().any(|p| p == libp2p::multiaddr::Protocol::P2p(*peer)) { ma } else { ma.with(libp2p::multiaddr::Protocol::P2p(*peer)) };
                circuits.push(ma);
            }
        }
        if circuits.is_empty() {
            continue;
        }
        for c in circuits {
            if !out.contains(&c) {
                out.push(c);
            }
        }
        if !named.contains(&relay) {
            named.push(relay);
        }
    }
    (out, named)
}

// ── Phase 2b: on-demand consumers (`on_demand`) ────────────────────────────

/// Whether a command uses the network for the caller (so counts as use, and wakes an idle node).
/// Introspection (status, known models, connection info) doesn't. Serving does: an accepted serve
/// request and its response are the node in use, and the idle gate must never hold back the
/// dial-back a serve makes (adversarial review 29 Nov).
fn uses_network(cmd: &SwarmCommand) -> bool {
    matches!(
        cmd,
        SwarmCommand::Announce { .. }
            | SwarmCommand::Discover { .. }
            | SwarmCommand::QueryRegistry { .. }
            | SwarmCommand::EnrollSend { .. }
            | SwarmCommand::ResolveAddress { .. }
            | SwarmCommand::ProxyForward { .. }
            | SwarmCommand::ProxyForwardNoWait { .. }
            | SwarmCommand::OpenProxy { .. }
            | SwarmCommand::DialPeer { .. }
            | SwarmCommand::DialAddress { .. }
            | SwarmCommand::OpenTunnel { .. }
            | SwarmCommand::TriggerRepunch { .. }
            | SwarmCommand::ServeAccepted { .. }
            | SwarmCommand::RespondProxy { .. }
    ) || matches!(cmd, SwarmCommand::SwarmGet { lookup, .. } if lookup.wake)
}

/// The node is used now: note it, and wake it if idle.
fn note_use(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    state.last_use = std::time::Instant::now();
    if state.idle_gate.is_idle() {
        wake(swarm, state);
    }
}

/// Wake an idle node: let dials out again and reconnect to the bootstraps, as at start-up; after a
/// network change while it was idle, the full [`rebootstrap`] (adversarial review 29 Nov: the heal
/// tick dropped the change while idle, and waking alone redialled the bootstraps but left the
/// reservations, P1 and the provider's re-announce as they were on the old network).
fn wake(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    state.idle_gate.set_idle(false);
    state.woke_at = Some(std::time::Instant::now());
    if let Some(since) = state.idle_since_ms.take() {
        resume_ages(&mut state.known_received, since, now_unix_ms());
    }
    if std::mem::take(&mut state.net_changed_while_idle) {
        info!("on-demand: used again after a network change; rebuilding connectivity");
        rebootstrap(swarm, state, "woke after a network change while idle");
        return;
    }
    info!("on-demand: used again; reconnecting");
    if let Err(e) = swarm.behaviour_mut().kademlia.bootstrap() {
        debug!(%e, "on-demand: kademlia bootstrap deferred");
    }
    let (mut redials, mut fallback) = bootstrap_redials(state);
    // Phase 3: back to the home (and a sharing node's relays), not to every bootstrap.
    if let Some(keep) = hold_wake_set(state) {
        redials.retain(|(p, _)| keep.contains(p));
        fallback.retain(|p, _| keep.contains(p));
    }
    state.bootstrap_fallback_at.clear();
    state.bootstrap_fallback = fallback;
    for (peer_id, _) in &redials {
        arm_bootstrap_fallback(state, *peer_id);
    }
    for (peer_id, addr) in redials {
        let opts = bootstrap_redial_opts(state, peer_id, &addr);
        if let Err(e) = dial_bootstrap_marked(swarm, state, opts) {
            debug!(%peer_id, %e, "on-demand: bootstrap dial not started");
        }
    }
}

/// The provider records an idle node held (`received`, unix ms) age from waking, not from when they
/// came: while idle no gossip renews them, and the reaper (which skips them while idle) would drop
/// them all at the first tick after a long idle, before the providers' next announces arrive
/// (adversarial review 29 Nov: `openhydra/auto` had no providers left on an idle consumer).
/// Their age goes on from where it was when the node went idle, at `idle_since_ms`.
fn resume_ages(received: &mut HashMap<String, u64>, idle_since_ms: u64, now_ms: u64) {
    let idle = now_ms.saturating_sub(idle_since_ms);
    for at in received.values_mut() {
        *at = at.saturating_add(idle).min(now_ms);
    }
}

/// Whether a request, stream or lookup of this node's is in flight: requests and forwards, ones
/// waiting to be sent again, an open push stream (opened straight on the connection, past the
/// commands, so only its hold shows it: adversarial review 29 Nov, a long pushed response was cut
/// when the node went idle under it), and a pull someone waits on.
fn busy(state: &LoopState) -> bool {
    !state.proxy_inflight.is_empty()
        || !state.pending_proxy.is_empty()
        || !state.pending_relay_forwards.is_empty()
        || !state.resend_queue.is_empty()
        || !state.held_failures.is_empty()
        || !state.inbound_proxy_channels.is_empty()
        || !state.pending_registry.is_empty()
        || state.swarm_net.busy()
        || !state.registry_waiting.is_empty()
        || !state.discover_waiting.is_empty()
        || !state.swarm_get_waiting.is_empty()
        || state.discover_lookups.values().any(|l| !l.waiters.is_empty())
        || state.app_peers.any_open()
        || (state.pull.is_some() && !state.refresh_waiters.is_empty())
}

/// Whether this node shares, for [`crate::on_demand::Activity`]: it announced, it runs as a
/// provider, it reserves relay slots, or it runs a relay for others (`--peer-relay`).
///
/// Reserving under either policy: with `--reserve-relays all` a node reserves on every relay from
/// the start so that it can be reached, and going idle would close the very connections its
/// reservations ride; its retries were then refused by the idle gate, a warning each (adversarial
/// review 29 Nov). Such a node chose to be reachable, so it stays connected, as before phase 2b.
/// A peer relay's clients hold reservations on it and circuits through it: closing their
/// connections when idle ended those (adversarial review 29 Nov), and a client connecting to an idle
/// relay would be turned away ([`close_new_conn_while_idle`]).
fn sharing(state: &LoopState) -> bool {
    state.announced || state.provides || state.reserving || state.peer_relay_leech.is_some()
}

/// Whether every connection we hold to `peer` is one this node is closing (`idle_closed`: going
/// idle, after a pull, an idle Kademlia one): such a connection still counts as connected until its
/// close arrives, but nothing new may go on it, and a redial must not be skipped for it
/// (adversarial review 29 Nov: right after going idle, waking found its bootstraps and relays
/// "connected" and redialled none). False with no connection at all.
fn only_closing(state: &LoopState, peer: &PeerId) -> bool {
    let mut ids = state
        .conn_remote_addrs
        .iter()
        .filter(|(_, (p, ..))| p == peer)
        .map(|(id, _)| *id)
        .chain(state.relayed_conns.iter().filter(|(_, p)| *p == peer).map(|(id, _)| *id))
        .peekable();
    ids.peek().is_some() && ids.all(|id| state.idle_closed.contains(&id))
}

/// Whether `peer` is connected by a connection that isn't being closed ([`only_closing`]).
fn live_connected(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, peer: &PeerId) -> bool {
    swarm.is_connected(peer) && !only_closing(state, peer)
}

/// The dial condition for `peer` given its connections: a peer connected only by connections being
/// closed is dialled anyway (but not twice), else only when it isn't connected or being dialled.
fn redial_condition(state: &LoopState, peer: &PeerId) -> libp2p::swarm::dial_opts::PeerCondition {
    if only_closing(state, peer) {
        libp2p::swarm::dial_opts::PeerCondition::NotDialing
    } else {
        libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing
    }
}

/// A bootstrap dial on waking: [`bootstrap_dial_opts`], but made even while its last connection is
/// still closing from going idle ([`redial_condition`]).
fn bootstrap_redial_opts(state: &LoopState, peer: PeerId, addr: &Multiaddr) -> libp2p::swarm::dial_opts::DialOpts {
    libp2p::swarm::dial_opts::DialOpts::peer_id(peer)
        .addresses(vec![addr.clone()])
        .condition(redial_condition(state, &peer))
        .build()
}

/// Whether a connection to `peer` that came up while the node is idle is closed at once: anything
/// but what going idle keeps ([`kept_while_idle`]) and the bootstrap the pull under way asks. A dial
/// in flight when the node went idle, or a peer dialling in (Kademlia), would otherwise keep a
/// connection open for as long as the node stays idle (adversarial review 29 Nov).
fn close_new_conn_while_idle(state: &LoopState, peer: &PeerId) -> bool {
    state.idle_gate.is_idle()
        && !kept_while_idle(state, peer)
        && !state.pull.as_ref().is_some_and(|p| p.bootstrap == *peer)
}

/// Whether dial `conn` to `peer` failing fails the pull under way: the pull waits for a connection
/// to that bootstrap, none is up, and no other dial to it is still in flight. A pull can wait on a
/// dial it didn't make (start-up's or waking's, one per address family), and the first of those to
/// fail used to fail it while another was still connecting (adversarial review 29 Nov).
fn pull_dial_failed(state: &LoopState, peer: PeerId, conn: libp2p::swarm::ConnectionId, connected: bool) -> bool {
    state.pull.as_ref().is_some_and(|pull| pull.dialled && pull.bootstrap == peer)
        && !connected
        && !state.dials_in_flight.get(&peer).is_some_and(|d| d.iter().any(|c| *c != conn))
}

/// Whether an idle node keeps its connection to `peer`: its own provider (pinned), a peer it has a
/// push stream open with, and a peer on its LAN that isn't one of its bootstraps or relays. A
/// bootstrap on a private address (a private deployment, a cloud network) is still a bootstrap:
/// keeping it as a LAN peer kept every idle node connected (adversarial review 29 Nov).
fn kept_while_idle(state: &LoopState, peer: &PeerId) -> bool {
    if !pinned_addrs(state, peer).is_empty() || state.app_peers.is_open(peer) {
        return true;
    }
    let infrastructure = state.bootstrap_peers.iter().any(|(b, _)| b == peer)
        || crate::relay::relay_peer_ids(&state.relays).contains(peer);
    state.local_link_peers.contains_key(peer) && !infrastructure
}

/// Go idle: hold back dials, close every connection but those [`kept_while_idle`]. The routing
/// table and the provider records stay (the closes are idle ones), so waking needs no new lookup.
fn go_idle(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    state.idle_gate.set_idle(true);
    state.idle_since_ms = Some(now_unix_ms());
    let peers: Vec<PeerId> = swarm.connected_peers().copied().filter(|p| !kept_while_idle(state, p)).collect();
    let ids: Vec<libp2p::swarm::ConnectionId> = state
        .conn_remote_addrs
        .iter()
        .filter(|(_, (p, ..))| peers.contains(p))
        .map(|(id, _)| *id)
        .chain(state.relayed_conns.iter().filter(|(_, p)| peers.contains(p)).map(|(id, _)| *id))
        .collect();
    state.idle_closed.extend(ids);
    // Q3a: every bootstrap dial's mark ends (the dials are cancelled or come back to nothing).
    state.bootstrap_dial_marks.clear();
    // Work item B: the observation dials close with everything else (this node closes them).
    if let Some(o) = state.observe.as_mut() {
        o.closing_all();
    }
    // Work item C: every procedure ends; nothing runs while idle.
    let now = retry_now(state);
    if let Some(r) = state.retry.as_mut() {
        r.set_idle(true, now);
    }
    for p in &peers {
        let _ = swarm.disconnect_peer_id(*p);
    }
    info!(closed = peers.len(), "on-demand: idle; closing connections until used again");
}

/// Phase 2b's timer (every heal tick): go idle when due, and pull the list when due.
fn drive_on_demand(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, now: std::time::Instant) {
    // Registry queries that waited for a connection after waking, and found none.
    let (expired, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut state.registry_waiting).into_iter().partition(|(_, _, until)| now >= *until);
    state.registry_waiting = waiting;
    for (_, reply, _) in expired {
        let _ = reply.send(Ok(Vec::new()));
    }
    // Discovers that waited for one: answered with what is known.
    let (expired, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut state.discover_waiting).into_iter().partition(|(_, _, until)| now >= *until);
    state.discover_waiting = waiting;
    for (model, reply, _) in expired {
        let _ = reply.send(Ok(known_or_unconfirmed(swarm, state, &model)));
    }
    // Swarm lookups that waited for one: asked now, whatever is connected.
    let (expired, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut state.swarm_get_waiting).into_iter().partition(|(_, _, until)| now >= *until);
    state.swarm_get_waiting = waiting;
    for (lookup, reply, _) in expired {
        swarm_ops::get(swarm, state, lookup, reply);
    }
    // Requests that waited for a relay after waking, and the wait is over.
    if !state.wake_dials.is_empty() && state.woke_at.map_or(true, |t| t.elapsed() >= crate::on_demand::WAKE_WAIT) {
        release_wake_dials(swarm, state);
    }
    // A pull that took too long.
    if state.pull.as_ref().is_some_and(|p| now.saturating_duration_since(p.started) >= crate::on_demand::PULL_TIMEOUT) {
        debug!("catalogue: pull timed out");
        pull_failed(swarm, state, now);
    }
    if state.consumer_mode == crate::on_demand::ConsumerConnection::Held && state.refresh_waiters.is_empty() {
        return;
    }
    let activity = crate::on_demand::Activity {
        sharing: sharing(state),
        busy: busy(state),
        catalogue_supported: state.catalogue_supported,
    };
    // Something under way is use: the idle clock starts when it ends, not at the command that began
    // it (a long request, a long push stream).
    if activity.busy {
        state.last_use = now;
    }
    if !state.idle_gate.is_idle() && crate::on_demand::should_go_idle(state.consumer_mode, activity, state.last_use, now) {
        go_idle(swarm, state);
    }
    if state.consumer_mode == crate::on_demand::ConsumerConnection::OnDemand && !activity.sharing && now >= state.next_pull_at {
        start_pull(swarm, state, now);
    }
}

/// Start a pull of the catalogue now, unless one is under way ([`pull_from_next`]).
fn start_pull(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, now: std::time::Instant) {
    if state.pull.is_some() {
        return;
    }
    state.next_pull_at = now + crate::on_demand::pull_delay(rand::random::<f64>());
    if state.bootstrap_peers.is_empty() {
        finish_refresh(state, Err("no bootstraps configured".into()));
        return;
    }
    pull_from_next(swarm, state, now, Vec::new());
}

/// Ask the next bootstrap in turn for the catalogue ([`crate::on_demand::next_bootstrap`]: one not
/// asked in this pull and not passed over, a connected one first): over the connection we have, or
/// dialled on every address it is configured with (one may be unreachable from here: IPv6 on a
/// network without it), let through the idle gate. `tried`: the bootstraps this pull asked before;
/// `started` stays the pull's own start, so [`crate::on_demand::PULL_TIMEOUT`] bounds the whole pass.
fn pull_from_next(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, started: std::time::Instant, tried: Vec<PeerId>) {
    let now = std::time::Instant::now();
    let order = hold_order(state);
    // Phase 3: the home first, then the nearest others; without it, in turn.
    let turn = if state.hold.enabled { 0 } else { state.pull_turn };
    let next = crate::on_demand::next_bootstrap(
        &order,
        turn,
        &tried,
        |b| state.no_catalogue.backed_off(b, now) || state.catalogue_busy.backed_off(b, now),
        |b| live_connected(swarm, state, b),
    );
    let Some((b, connected)) = next else {
        pull_gave_up(state, now);
        return;
    };
    state.pull_turn = state.pull_turn.wrapping_add(1);
    if connected {
        state.pull = Some(crate::on_demand::Pull::new(b, started, false, tried));
        send_catalogue_query(swarm, state, b, None);
        return;
    }
    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(b)
        .addresses(crate::on_demand::bootstrap_addrs(&state.bootstrap_peers, &b))
        .condition(redial_condition(state, &b))
        .build();
    let id = opts.connection_id();
    // Only an idle node needs the allowance: an awake one's dial goes anyway, and the allowance it
    // didn't use stayed, up to the gate's cap (adversarial review 29 Nov).
    if state.idle_gate.is_idle() {
        state.idle_gate.allow(id);
    }
    state.pull = Some(crate::on_demand::Pull::new(b, started, true, tried));
    match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
        Ok(()) => {}
        // Being dialled already (start-up or waking): the pull waits for that connection, whose
        // arrival sends the query (and whose failure ends this try), within the pull's time
        // (adversarial review 29 Nov: the refresh used to fail at once here).
        Err(libp2p::swarm::DialError::DialPeerConditionFalse(_)) => {
            state.idle_gate.revoke(id);
            debug!(%b, "catalogue: that bootstrap is being dialled already; waiting for its connection");
        }
        Err(e) => {
            state.idle_gate.revoke(id);
            debug!(%b, %e, "catalogue: bootstrap dial not started");
            pull_failed(swarm, state, now);
        }
    }
}

/// Ask bootstrap `b` for the catalogue page after `after` (none: the first).
fn send_catalogue_query(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, b: PeerId, after: Option<String>) {
    let q = RegistryQuery {
        model_id: String::new(),
        catalogue: Some(crate::registry_proto::CatalogueQuery {
            if_none_match: if after.is_none() { state.catalogue.tag.clone() } else { None },
            after,
        }),
        ..Default::default()
    };
    let id = swarm.behaviour_mut().registry_query.send_request(&b, q);
    state.pending_catalogue.insert(id, b);
}

/// A catalogue page came from `peer`: the next page, or the pull is done.
fn catalogue_page_arrived(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    page: Option<crate::registry_proto::CataloguePage>,
    retry_after_s: Option<u32>,
    now: std::time::Instant,
) {
    // Only for the pull under way, from the bootstrap it asks: an answer from one it moved on from
    // would mix into it (adversarial review 29 Nov).
    if !state.pull.as_ref().is_some_and(|p| p.bootstrap == peer) {
        debug!(%peer, "catalogue: an answer no pull waits for; ignored");
        return;
    }
    let Some(page) = page else {
        // "Busy, try later" (rate limited, or just started): a passing failure. The bootstrap
        // serves the list, so it isn't marked as one without it, the node keeps counting on the
        // catalogue and doesn't wake; it asks another, and this one again when it said to
        // (adversarial review 29 Nov: a restarted bootstrap's warm-up answers woke every idle node).
        if let Some(secs) = retry_after_s {
            debug!(%peer, retry_after_s = secs, "catalogue: that bootstrap is busy; asking again later");
            state.catalogue_busy.note(peer, secs, now);
            pull_failed(swarm, state, now);
            return;
        }
        // A bootstrap that doesn't serve the catalogue (0.3.25 and before): passed over for a while,
        // and once every bootstrap has answered so in a row, the node no longer counts on it.
        debug!(%peer, "catalogue: this bootstrap doesn't serve it");
        let all = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
        let none_serve = state.no_catalogue.note(peer, now, &all);
        // Before the pull ends: a refresh waiting on it then gets the list gossip keeps, not an
        // error (adversarial review 29 Nov: the last "no catalogue" answer ended the pull while the
        // node still counted on the catalogue).
        if none_serve && state.catalogue_supported {
            info!("catalogue: no bootstrap serves it now; staying connected for gossip");
            state.catalogue_supported = false;
            if state.idle_gate.is_idle() {
                wake(swarm, state);
            }
        }
        pull_failed(swarm, state, now);
        return;
    };
    state.catalogue_supported = true;
    state.no_catalogue.served(&peer);
    let first_page = state.pull.as_ref().is_some_and(|p| p.tag.is_none());
    if page.unchanged {
        if first_page {
            state.catalogue.confirm(now);
            pull_done(swarm, state);
        } else {
            pull_failed(swarm, state, now);
        }
        return;
    }
    let tag = page.tag.clone();
    let Some(step) = state.pull.as_mut().map(|pull| pull.take_page(page.entries, &page.tag, page.next)) else { return };
    match step {
        crate::on_demand::PageStep::Next(after) => send_catalogue_query(swarm, state, peer, Some(after)),
        crate::on_demand::PageStep::Restart => {
            debug!(%peer, "catalogue: it changed between pages; from the first page again");
            send_catalogue_query(swarm, state, peer, None);
        }
        crate::on_demand::PageStep::Done => {
            let (entries, truncated) = state.pull.as_mut().map(|p| (std::mem::take(&mut p.entries), p.truncated)).unwrap_or_default();
            if truncated {
                debug!(%peer, "catalogue: cut short at the limits; kept untagged so the next pull reads it whole");
            }
            state.catalogue.replace(entries, (!truncated).then_some(tag), now);
            pull_done(swarm, state);
        }
        crate::on_demand::PageStep::Fail => {
            debug!(%peer, "catalogue: its pages don't fit together");
            pull_failed(swarm, state, now);
        }
    }
}

/// Close the bootstrap connection a pull used, if the node is idle.
fn close_after_pull(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, bootstrap: PeerId) {
    if state.idle_gate.is_idle() && swarm.is_connected(&bootstrap) {
        let ids: Vec<_> = state.conn_remote_addrs.iter().filter(|(_, (p, ..))| *p == bootstrap).map(|(id, _)| *id).collect();
        state.idle_closed.extend(ids);
        let _ = swarm.disconnect_peer_id(bootstrap);
    }
}

/// The pull finished: close the bootstrap again if the node is idle, and answer the refreshes.
fn pull_done(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if let Some(pull) = state.pull.take() {
        debug!(bootstrap = %pull.bootstrap, models = state.catalogue.models.len(), "catalogue: pulled");
        // Fix plan G: the watched swarm tags ride the same connection; it closes once they answer.
        if !swarm_ops::watch_from(swarm, state, pull.bootstrap) {
            close_after_pull(swarm, state, pull.bootstrap);
        }
    }
    state.pull_failures = 0;
    let n = state.catalogue.models.len();
    finish_refresh(state, Ok(n));
}

/// The pull failed at its bootstrap (no answer, no catalogue there, a dial that failed): the next
/// bootstrap now, until each has been tried once in this pull and while the pull's time is not up
/// (regression test 29 Nov: one unreachable IPv6 address failed a refresh outright while the other
/// bootstraps were up).
fn pull_failed(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, now: std::time::Instant) {
    let Some(pull) = state.pull.take() else { return };
    state.pending_catalogue.retain(|_, p| *p != pull.bootstrap);
    close_after_pull(swarm, state, pull.bootstrap);
    if now.saturating_duration_since(pull.started) < crate::on_demand::PULL_TIMEOUT {
        pull_from_next(swarm, state, pull.started, pull.tried);
        return;
    }
    pull_gave_up(state, now);
}

/// No bootstrap answered this pull with the list: the next one after a jittered back-off
/// ([`crate::on_demand::pull_retry_delay`]), and the refreshes answered.
fn pull_gave_up(state: &mut LoopState, now: std::time::Instant) {
    state.pull = None;
    // Phase 4 note 1: no bootstrap gave the list: ask a few of the peers this node is connected to.
    state.snapshot_due = true;
    // Bootstraps that said when to come back: then (a little spread), not on the failure back-off.
    if let Some(free) = state.catalogue_busy.next_free(now) {
        state.next_pull_at = crate::on_demand::after_busy(free, now, rand::random::<f64>());
    } else {
        state.pull_failures = state.pull_failures.saturating_add(1);
        state.next_pull_at = now + crate::on_demand::pull_retry_delay(state.pull_failures, rand::random::<f64>());
    }
    // No bootstrap has served the list yet (0.3.25 and before): the node then stays connected and
    // its list is the one gossip keeps current, so a refresh answers with that, not an error (app
    // test on the live network 29 Nov: every Refresh click failed against today's bootstraps).
    if !state.catalogue_supported {
        debug!("catalogue: no bootstrap serves it; the refresh answers with the models gossip knows");
        let n = known_model_ids(state).len();
        finish_refresh(state, Ok(n));
        return;
    }
    finish_refresh(state, Err("no bootstrap answered with the model list".into()));
}

/// The models this node knows of: from provider records it holds, and from the catalogue while
/// it is current, less those withdrawn lately that no provider record names (the catalogue was
/// pulled before the withdrawal; adversarial review 29 Nov). Records are checked on the way in
/// (verify_peer_record); filtering again keeps an odd name out of /v1/models if any path missed it.
///
/// While the node is idle and its catalogue current, a model only provider records name shows only
/// if the catalogue lists it too, or its provider is still connected (the own provider, a LAN peer):
/// no gossip renews or withdraws records while idle, so they can name models nobody serves any more,
/// which the pulled catalogue knows (adversarial review 29 Nov).
fn known_model_ids(state: &LoopState) -> Vec<String> {
    let now = std::time::Instant::now();
    let withdrawn = |m: &String| {
        state.withdrawn_models.get(m).is_some_and(|at| now.saturating_duration_since(*at) <= WITHDRAWN_MODEL_MEMORY)
    };
    let check_records = state.idle_gate.is_idle() && state.catalogue.is_current(now);
    let record_current = |r: &PeerRecord| {
        !check_records
            || state.catalogue.lists(&r.model_id, now)
            || r.libp2p_peer_id.parse::<PeerId>().is_ok_and(|p| {
                state.conn_remote_addrs.iter().any(|(id, (q, ..))| *q == p && !state.idle_closed.contains(id))
                    || state.relayed_conns.iter().any(|(id, q)| *q == p && !state.idle_closed.contains(id))
            })
    };
    let mut models: Vec<String> = state
        .known_peers
        .values()
        .filter(|r| record_current(r))
        .map(|r| r.model_id.clone())
        .chain(state.catalogue.current(now).into_iter().filter(|m| !withdrawn(m)))
        .filter(|m| openhydra_protocol::model_id::is_valid_model_id(m))
        .collect();
    models.sort();
    models.dedup();
    models
}

/// Answer the waiting `refresh` callers.
fn finish_refresh(state: &mut LoopState, result: Result<usize, String>) {
    for reply in std::mem::take(&mut state.refresh_waiters) {
        let _ = reply.send(result.clone());
    }
}

/// P1: how long the IPv6 QUIC connection to a relay stays open after identify has run on it. Its
/// only job is to have that relay observe our IPv6 QUIC address: identify reports it to us, and
/// DCUtR keeps it as a candidate after the connection closes (until the listen address it belongs to
/// expires). Held, it cost the relay about one QUIC connection (~300 KB) per node: 386 MB instead of
/// 220 MB at 1,100 users (load test 28 Nov). A few seconds let identify's exchange finish both ways.
/// It is dialled again only after a rebootstrap (a network change, including a new IPv6 address).
const RELAY_V6_QUIC_HOLD: std::time::Duration = std::time::Duration::from_secs(5);
/// P1: the longest the connection stays from when it came up, if identify never runs on it (a relay
/// that doesn't answer identify on it would otherwise keep it, about 300 KB on the relay, for good;
/// adversarial review 29 Nov). Identify takes a round trip or two.
const RELAY_V6_QUIC_MAX_HOLD: std::time::Duration = std::time::Duration::from_secs(30);

/// P1: the longest a busy relay puts off closing the connection, from when it came up: twice its
/// hard deadline ([`RELAY_V6_QUIC_MAX_HOLD`]). Registry and catalogue queries take a round trip or
/// two, so a minute only runs out on a node that never stops asking.
const RELAY_V6_QUIC_BUSY_CAP: std::time::Duration = std::time::Duration::from_secs(60);

/// P1: whether a due close of the connection that came up at `since` is put off at `now` because
/// its relay is `busy` with us: only until [`RELAY_V6_QUIC_BUSY_CAP`] from `since`.
fn p1_close_put_off(busy: bool, since: std::time::Instant, now: std::time::Instant) -> bool {
    busy && now.saturating_duration_since(since) < RELAY_V6_QUIC_BUSY_CAP
}

/// P1: when the connection closes, now that identify ran on it at `now`: [`RELAY_V6_QUIC_HOLD`]
/// from now, or sooner if its hard deadline (`set`, [`RELAY_V6_QUIC_MAX_HOLD`] from when it came
/// up) is sooner.
fn relay_v6_quic_close_when(set: Option<std::time::Instant>, now: std::time::Instant) -> std::time::Instant {
    let after_identify = now + RELAY_V6_QUIC_HOLD;
    set.map_or(after_identify, |t| t.min(after_identify))
}

/// Whether request-response work is under way with `peer` that a P1 connection may carry: a proxy
/// request either way ([`peer_busy`]), one arriving, or a registry or catalogue query of ours (the
/// relays are the bootstraps, which answer those).
fn p1_peer_busy(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, peer: PeerId) -> bool {
    let b = swarm.behaviour();
    peer_busy(state, peer, |id| b.grpc_proxy.is_pending_outbound(&peer, id))
        || b.grpc_proxy.oh_receiving_from(&peer)
        || state.pending_registry.keys().any(|id| b.registry_query.is_pending_outbound(&peer, id))
        || state.pending_catalogue.iter().any(|(id, p)| *p == peer && b.registry_query.is_pending_outbound(&peer, id))
}

/// P1: close the relay IPv6 QUIC connections whose hold ([`RELAY_V6_QUIC_HOLD`]) is over.
fn drive_relay_v6_quic_closes(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let now = std::time::Instant::now();
    for id in relay_v6_quic_due(&mut state.relay_v6_quic_close_at, now) {
        // Only while another direct connection to that relay stays: if this one has become our only
        // way to it (the other dropped meanwhile), it is our relay connection now, and stays.
        if !has_other_direct_conn(&state.conn_remote_addrs, id) {
            debug!(?id, "P1: kept: it is our only connection to that relay");
            state.relay_v6_quic_p1.remove(&id);
            continue;
        }
        // Not while a request may be riding it: request-response picks any of the peer's
        // connections, and closing this one would fail the request (adversarial review 29 Nov). But
        // not past [`RELAY_V6_QUIC_BUSY_CAP`] either: a node always busy with its relay put the close
        // off for good, about 300 KB on the relay per node (second adversarial review 29 Nov). A
        // request it takes down then fails as on any lost connection, and is retried by its caller.
        if let Some((relay, _, since)) = state.conn_remote_addrs.get(&id).cloned() {
            if p1_close_put_off(p1_peer_busy(swarm, state, relay), since, now) {
                state.relay_v6_quic_close_at.insert(id, now + RELAY_V6_QUIC_HOLD);
                continue;
            }
        }
        debug!(?id, "P1: relay has seen our IPv6 QUIC address; closing that connection");
        state.idle_closed.insert(id);
        swarm.close_connection(id);
    }
}

/// Whether the peer of direct connection `id` has another direct connection to us, in `conns`
/// (connection → peer, remote address, since).
fn has_other_direct_conn(
    conns: &HashMap<libp2p::swarm::ConnectionId, (PeerId, Multiaddr, std::time::Instant)>,
    id: libp2p::swarm::ConnectionId,
) -> bool {
    let Some((peer, ..)) = conns.get(&id) else { return false };
    conns.iter().any(|(other, (p, ..))| *other != id && p == peer)
}

/// Work item 2: how long a peer that refused our direct connection is reached through a relay only.
/// Long enough not to redial into its limit (a refusal comes back within milliseconds), short
/// enough to go direct again once it has room.
const DIRECT_REFUSED_BACKOFF: std::time::Duration = crate::ip_limits::RefusedPeers::BACKOFF;
/// A direct connection the peer closes this soon after it came up was refused: over TCP there is no
/// close code to say so, and a node at its limit for our address (0.3.25 and before) closes QUIC
/// with code 0 too. Nothing else closes a connection we dialled this soon from the peer's side: a
/// duplicate is closed by its dialler, or by the listener after a grace (`quic_dup_action`).
const REFUSED_WITHIN: std::time::Duration = std::time::Duration::from_secs(1);
/// How long a sent proxy request is kept for a resend ([`take_resend`]): a refusal arrives a round
/// trip after the connection came up.
const RESENDABLE_FOR: std::time::Duration = std::time::Duration::from_secs(3);
/// Larger requests aren't kept for a resend (they fail as before).
const RESENDABLE_MAX_BYTES: usize = 256 * 1024;
/// How long a copy is kept for a request still waiting for a connection to go out on (a dial): its
/// [`RESENDABLE_FOR`] starts only once it went out.
const RESEND_COPY_WAITS_FOR: std::time::Duration = std::time::Duration::from_secs(60);
/// How long a request's failure is held for its connection's close to say whether it was a
/// refusal ([`HeldFailure`]): the close follows the stream's failure within a round trip.
const HELD_FAILURE_FOR: std::time::Duration = std::time::Duration::from_secs(5);

/// Whether a request's copy for a resend is still kept at `now`: [`RESENDABLE_FOR`] from when it went
/// out on connection `conn` (`at` is then that moment), or while it waits for a connection
/// ([`RESEND_COPY_WAITS_FOR`] from dispatch). Timed from dispatch, a request whose dial took longer
/// than the window lost its copy before it was ever sent (adversarial review 29 Nov).
fn resend_copy_kept(at: std::time::Instant, conn: Option<libp2p::swarm::ConnectionId>, now: std::time::Instant) -> bool {
    let window = if conn.is_some() { RESENDABLE_FOR } else { RESEND_COPY_WAITS_FOR };
    now.saturating_duration_since(at) < window
}

/// The QUIC application code the peer closed a connection with, if it closed it that way.
fn peer_close_code(cause: Option<&libp2p::swarm::ConnectionError>) -> Option<u64> {
    if let Some(libp2p::swarm::ConnectionError::IO(e)) = cause {
        if let Some(libp2p::quic::Error::Connection(c)) = muxer_error(e).and_then(|i| i.downcast_ref::<libp2p::quic::Error>()) {
            return c.application_code();
        }
    }
    None
}

/// Whether a direct connection we dialled, closed with `cause` after `lived`, was refused by the
/// peer: closed with [`crate::ip_limits::REFUSED_CLOSE_CODE`], or closed by the peer within
/// [`REFUSED_WITHIN`] of coming up.
fn refused_by_peer(cause: Option<&libp2p::swarm::ConnectionError>, lived: std::time::Duration) -> bool {
    peer_close_code(cause) == Some(u64::from(crate::ip_limits::REFUSED_CLOSE_CODE))
        || (lived < REFUSED_WITHIN && closed_by_peer(cause))
}

/// Work item 2: the addresses to dial `peer` on while it refuses our direct connections over some
/// family, and the relays its record names among them (for [`note_record_relay_dial`]); `None`
/// when no refusal holds. The relays its record names (every relay when it names none we can use:
/// adversarial review 29 Nov, the relay-only dial went through every relay, most holding no
/// reservation of the peer's under policy B), plus its IPv6 QUIC addresses when only IPv4 refused us
/// and IPv6 works here: the limit is per address, and our IPv6 address isn't the full one.
fn refused_dial_addrs(state: &LoopState, peer: &PeerId, now: std::time::Instant) -> Option<(Vec<Multiaddr>, Vec<PeerId>)> {
    let (v4, v6) = (state.direct_refused.active_over(peer, false, now), state.direct_refused.active_over(peer, true, now));
    if !v4 && !v6 {
        return None;
    }
    let (mut addrs, mut named) = record_circuits(state, peer);
    if addrs.is_empty() {
        addrs = relay_circuit_addrs(&state.relays, *peer, state.ipv6_capable);
        named.clear();
    }
    if !v6 && state.ipv6_capable {
        for a in state.peer_quic_addrs.get(peer).into_iter().flatten().filter(|a| is_ipv6_multiaddr(a)) {
            let a = if a.iter().any(|p| p == libp2p::multiaddr::Protocol::P2p(*peer)) { a.clone() } else { a.clone().with(libp2p::multiaddr::Protocol::P2p(*peer)) };
            if !addrs.contains(&a) {
                addrs.push(a);
            }
        }
    }
    Some((addrs, named))
}

/// Forget refusals and request copies that are over.
fn prune_refusals(state: &mut LoopState, now: std::time::Instant) {
    state.direct_refused.prune(now);
    state.resendable.retain(|_, (_, sent, conn)| resend_copy_kept(*sent, *conn, now));
    state.refused_conns.retain(|_, at| now.duration_since(*at) < RESENDABLE_FOR);
}

/// Whether direct connection `conn` runs over IPv6 (unknown: `None`).
fn conn_is_v6(state: &LoopState, conn: libp2p::swarm::ConnectionId) -> Option<bool> {
    let (_, addr, _) = state.conn_remote_addrs.get(&conn)?;
    multiaddr_ip(addr).map(|ip| ip.is_ipv6())
}

/// `peer` refused our direct connection `conn` at `now`: it is reached through a relay for a while
/// over that connection's address family (both when it isn't known), and requests that went out on
/// that connection may be sent again ([`take_resend`]).
fn note_refusal(state: &mut LoopState, peer: PeerId, conn: libp2p::swarm::ConnectionId, v6: Option<bool>, now: std::time::Instant) {
    match v6 {
        Some(v6) => state.direct_refused.note(peer, v6, now),
        None => {
            state.direct_refused.note(peer, false, now);
            state.direct_refused.note(peer, true, now);
        }
    }
    state.refused_conns.insert(conn, now);
}

/// The copy of a failed proxy request to send again through a relay, if its failure was a refused
/// connection: it went out at most [`RESENDABLE_FOR`] ago, on a connection the peer refused, and
/// failed with that connection. The peer refused it before any of its protocols ran, so it never saw
/// the request. Only a request that went out on the refused connection itself: going by the time of
/// the refusal alone also covered requests on the peer's other connections, which then ran twice
/// (adversarial review 29 Nov).
fn take_resend(
    state: &mut LoopState,
    peer: &PeerId,
    request_id: &request_response::OutboundRequestId,
    error: &request_response::OutboundFailure,
) -> Option<Vec<u8>> {
    let (data, sent, conn) = state.resendable.remove(request_id)?;
    let conn = conn?;
    let now = std::time::Instant::now();
    if now.duration_since(sent) >= RESENDABLE_FOR {
        return None;
    }
    // The refusal's own code on the request's stream: the request's stream failed while the
    // connection was being closed, before its close (and so the refusal) reached us (load test
    // 28 Nov). The code alone says the peer ran nothing on that connection.
    if let request_response::OutboundFailure::Io(e) = error {
        if refusal_in(e) {
            let v6 = conn_is_v6(state, conn);
            note_refusal(state, *peer, conn, v6, now);
            return Some(data);
        }
    }
    resend_due(conn, &state.refused_conns, lost_with_its_connection(error)).then_some(data)
}

/// Whether a stream's I/O error is its QUIC connection closed with the refusal code
/// ([`crate::ip_limits::REFUSED_CLOSE_CODE`]).
fn refusal_in(e: &std::io::Error) -> bool {
    let refused = |c: &quinn::ConnectionError| {
        matches!(c, quinn::ConnectionError::ApplicationClosed(a) if a.error_code == quinn::VarInt::from_u32(crate::ip_limits::REFUSED_CLOSE_CODE))
    };
    let mut inner = e.get_ref();
    while let Some(err) = inner {
        if let Some(w) = err.downcast_ref::<quinn::WriteError>() {
            return matches!(w, quinn::WriteError::ConnectionLost(c) if refused(c));
        }
        if let Some(r) = err.downcast_ref::<quinn::ReadError>() {
            return matches!(r, quinn::ReadError::ConnectionLost(c) if refused(c));
        }
        if let Some(c) = err.downcast_ref::<quinn::ConnectionError>() {
            return refused(c);
        }
        inner = err.downcast_ref::<std::io::Error>().and_then(|io| io.get_ref());
    }
    false
}

/// Whether a proxy request failed because its connection went: closed under it, or its stream cut
/// off with the connection (load test 28 Nov: a refusal that arrived while the request's stream was
/// opening came as `Io(NotConnected: ConnectionLost(ApplicationClosed(refused)))`, and wasn't resent).
fn lost_with_its_connection(error: &request_response::OutboundFailure) -> bool {
    use std::io::ErrorKind as K;
    match error {
        request_response::OutboundFailure::ConnectionClosed => true,
        request_response::OutboundFailure::Io(e) => {
            matches!(e.kind(), K::NotConnected | K::ConnectionReset | K::ConnectionAborted | K::BrokenPipe | K::UnexpectedEof)
        }
        _ => false,
    }
}

/// [`take_resend`]'s rule for a request that went out on connection `conn` and failed with it
/// (`closed`): the peer refused that very connection (`refused`).
fn resend_due(
    conn: libp2p::swarm::ConnectionId,
    refused: &HashMap<libp2p::swarm::ConnectionId, std::time::Instant>,
    closed: bool,
) -> bool {
    closed && refused.contains_key(&conn)
}

/// Whether a request that failed with `error` on connection `conn` waits for that connection's close
/// before it fails: the failure is the connection going, the connection is a direct one we dialled
/// that is still open and younger than [`REFUSED_WITHIN`], and no close code said it was a refusal
/// (that is resent at once, [`take_resend`]). Over TCP the stream fails before the close arrives,
/// and only the close (how soon) can tell a refusal; deciding at the stream's failure failed every
/// such request instead of resending it (adversarial review 29 Nov).
fn hold_failure_for_close(state: &LoopState, conn: libp2p::swarm::ConnectionId, error: &request_response::OutboundFailure, now: std::time::Instant) -> bool {
    let coded = matches!(error, request_response::OutboundFailure::Io(e) if refusal_in(e));
    lost_with_its_connection(error)
        && !coded
        && !state.refused_conns.contains_key(&conn)
        && state.conn_remote_addrs.contains_key(&conn)
        && state.dialled_direct_since.get(&conn).is_some_and(|t| now.saturating_duration_since(*t) < REFUSED_WITHIN)
}

/// A proxy request whose stream failed with its connection before the connection's close came
/// ([`hold_failure_for_close`]): resent if the close turns out to be a refusal, else failed with
/// its own error ([`release_held_failures`]).
struct HeldFailure {
    peer: PeerId,
    conn: libp2p::swarm::ConnectionId,
    data: Vec<u8>,
    reply: oneshot::Sender<Result<Vec<u8>, String>>,
    error: String,
    at: std::time::Instant,
}

/// Connection `conn` closed (and [`refused_by_peer`] has judged it): the requests held for it are
/// sent again through a relay if it was refused, and fail with their own error if not.
fn release_held_failures(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, conn: libp2p::swarm::ConnectionId) {
    if !state.held_failures.iter().any(|h| h.conn == conn) {
        return;
    }
    let (mine, rest): (Vec<HeldFailure>, Vec<HeldFailure>) = std::mem::take(&mut state.held_failures).into_iter().partition(|h| h.conn == conn);
    state.held_failures = rest;
    let refused = state.refused_conns.contains_key(&conn);
    for h in mine {
        if refused {
            info!(peer = %h.peer, "proxy request lost to a refused connection; sending it again through a relay");
            resend_through_relay(swarm, state, h.peer, conn, h.data, h.reply);
        } else {
            let _ = h.reply.send(Err(h.error));
        }
    }
}

/// Held failures whose connection's close never came within [`HELD_FAILURE_FOR`] fail as they were.
fn sweep_held_failures(state: &mut LoopState, now: std::time::Instant) {
    let (old, kept): (Vec<HeldFailure>, Vec<HeldFailure>) =
        std::mem::take(&mut state.held_failures).into_iter().partition(|h| now.saturating_duration_since(h.at) >= HELD_FAILURE_FOR);
    state.held_failures = kept;
    for h in old {
        let _ = h.reply.send(Err(h.error));
    }
}

/// Whether a resend to `peer` can go out on the connections it has now. Request-response picks any
/// of them, so each must be one a refusal can't take down: relayed, or direct and older than
/// [`REFUSED_WITHIN`] (a refusal comes within milliseconds). A resend that went out on a second new
/// direct connection could be refused again, and a resend is never resent (adversarial review
/// 29 Nov). Connections being closed don't count.
fn resend_path_ready(state: &LoopState, peer: &PeerId, now: std::time::Instant) -> bool {
    let mut any = false;
    for (id, (p, ..)) in &state.conn_remote_addrs {
        if p != peer || state.idle_closed.contains(id) {
            continue;
        }
        if state.refused_conns.contains_key(id) || state.dialled_direct_since.get(id).is_some_and(|t| now.saturating_duration_since(*t) < REFUSED_WITHIN) {
            return false;
        }
        any = true;
    }
    any || state.relayed_conns.iter().any(|(id, p)| p == peer && !state.idle_closed.contains(id))
}

/// Whether `peer` has a relayed connection that isn't being closed.
fn has_live_relayed_conn(state: &LoopState, peer: &PeerId) -> bool {
    state.relayed_conns.iter().any(|(id, p)| p == peer && !state.idle_closed.contains(id))
}

/// A proxy request a refused connection took down, waiting to be sent again ([`drive_resends`]).
struct Resend {
    peer: PeerId,
    /// The refused connection, until it has closed: the copy mustn't go out on it. It still counts
    /// as connected while it closes, and request-response would pick it again (adversarial review
    /// 29 Nov: the resend went back onto the dying connection and failed with it).
    wait_for: Option<libp2p::swarm::ConnectionId>,
    data: Vec<u8>,
    reply: oneshot::Sender<Result<Vec<u8>, String>>,
    at: std::time::Instant,
}

/// Send a proxy request again that refused connection `refused` took down: once that connection
/// has closed, on a connection the peer still has, else over a relay-only dial ([`drive_resends`]).
/// Sent this way it is never sent again: one resend at most.
fn resend_through_relay(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    refused: libp2p::swarm::ConnectionId,
    data: Vec<u8>,
    reply: oneshot::Sender<Result<Vec<u8>, String>>,
) {
    if state.resend_queue.len() >= MAX_PENDING_RELAY_FORWARDS {
        let _ = reply.send(Err("proxy_forward: relay queue full".into()));
        return;
    }
    state.resend_queue.push(Resend { peer, wait_for: Some(refused), data, reply, at: std::time::Instant::now() });
    drive_resends(swarm, state, peer);
}

/// Send `peer`'s waiting resends whose refused connection has closed: on a connection it still
/// has, else once one comes, after one relay-only dial (one already under way will do). Run when a
/// resend is queued, and as `peer`'s connections come and go.
fn drive_resends(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, peer: PeerId) {
    if !state.resend_queue.iter().any(|r| r.peer == peer) {
        return;
    }
    let mut keep = Vec::new();
    for mut r in std::mem::take(&mut state.resend_queue) {
        if r.peer != peer {
            keep.push(r);
            continue;
        }
        if r.reply.is_closed() {
            continue;
        }
        if r.wait_for.is_some_and(|c| state.conn_remote_addrs.contains_key(&c)) {
            keep.push(r);
            continue;
        }
        r.wait_for = None;
        let now = std::time::Instant::now();
        if live_connected(swarm, state, &peer) && resend_path_ready(state, &peer, now) {
            info!(%peer, "sending a request a refused connection took down again");
            dispatch_proxy_request(swarm, state, peer, r.data, Some(r.reply), false);
            continue;
        }
        // No connection it can safely go on: a relayed one, dialled through relays alone (made even
        // while a new direct connection is up: that one may be refused too). Checked again as
        // connections come and go, and on the relay retry tick.
        if !has_live_relayed_conn(state, &peer) && state.dials_in_flight.get(&peer).map_or(true, |d| d.is_empty()) {
            let (addrs, named) = refused_dial_addrs(state, &peer, now).unwrap_or_else(|| {
                let (c, n) = record_circuits(state, &peer);
                if c.is_empty() { (relay_circuit_addrs(&state.relays, peer, state.ipv6_capable), Vec::new()) } else { (c, n) }
            });
            let opts = relay_only_dial_opts_when(peer, addrs, libp2p::swarm::dial_opts::PeerCondition::NotDialing);
            match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
                Ok(()) => note_record_relay_dial(state, peer, named),
                Err(e) => {
                    warn!(%peer, error = %e, "proxy_forward: relay dial after a refusal failed");
                    let _ = r.reply.send(Err("proxy_forward: relay dial failed".into()));
                    continue;
                }
            }
        }
        keep.push(r);
    }
    // Others queued meanwhile (a dial that failed at once fails them through `fail_resends_for`).
    keep.append(&mut state.resend_queue);
    state.resend_queue = keep;
}

/// Fail the resends waiting for a connection to `peer` (its dial failed and nothing else can reach
/// it); how many.
fn fail_resends_for(state: &mut LoopState, peer: PeerId, why: &str) -> usize {
    let (failed, kept): (Vec<Resend>, Vec<Resend>) =
        std::mem::take(&mut state.resend_queue).into_iter().partition(|r| r.peer == peer && r.wait_for.is_none());
    state.resend_queue = kept;
    let n = failed.len();
    for r in failed {
        let _ = r.reply.send(Err(format!("proxy_forward: {why}")));
    }
    n
}

/// Resends that waited longer than `ttl` fail, as a queued forward does ([`sweep_relay_forwards`]).
fn sweep_resends(state: &mut LoopState, ttl: std::time::Duration, now: std::time::Instant) {
    let (old, kept): (Vec<Resend>, Vec<Resend>) =
        std::mem::take(&mut state.resend_queue).into_iter().partition(|r| now.saturating_duration_since(r.at) >= ttl);
    state.resend_queue = kept;
    for r in old {
        let _ = r.reply.send(Err("relay dial timed out".into()));
    }
}

/// The connections in `close_at` that are due at `now`, removed from it.
fn relay_v6_quic_due(
    close_at: &mut HashMap<libp2p::swarm::ConnectionId, std::time::Instant>,
    now: std::time::Instant,
) -> Vec<libp2p::swarm::ConnectionId> {
    let due: Vec<_> = close_at.iter().filter(|(_, t)| **t <= now).map(|(id, _)| *id).collect();
    for id in &due {
        close_at.remove(id);
    }
    due
}

/// The relay's own IPv6 QUIC address in one of our circuit addresses:
/// `/ip6/<global>/udp/<port>/quic-v1/p2p/<relay>/p2p-circuit…` gives `<relay>` and the part before
/// `/p2p-circuit`. A reservation reports a circuit for each address the relay gives for itself.
fn circuit_relay_v6_quic(addr: &Multiaddr) -> Option<(PeerId, Multiaddr)> {
    use libp2p::multiaddr::Protocol;
    let mut it = addr.iter();
    let Protocol::Ip6(ip) = it.next()? else { return None };
    if is_non_global_ip(std::net::IpAddr::V6(ip)) {
        return None;
    }
    let Protocol::Udp(port) = it.next()? else { return None };
    let Protocol::QuicV1 = it.next()? else { return None };
    let Protocol::P2p(relay) = it.next()? else { return None };
    let Protocol::P2pCircuit = it.next()? else { return None };
    let out = Multiaddr::empty()
        .with(Protocol::Ip6(ip))
        .with(Protocol::Udp(port))
        .with(Protocol::QuicV1)
        .with(Protocol::P2p(relay));
    Some((relay, out))
}

/// P1: the relay to dial over IPv6 QUIC, and where, now that our listener `listener` reported
/// circuit address `circuit`. DCUtR offers only addresses peers have seen us at (identify), and a
/// node's bootstrap and relay connections are TCP, so without an IPv6 QUIC connection to some peer
/// its IPv6 QUIC address is never offered and hole punching over IPv6 — the way through CGNAT —
/// never starts (diagnosis 2026-10-29: only nodes that happened to reach an inbound-reachable IPv6
/// peer had one). Dialled after the reservation is held, so the reservation stays on the
/// connection it was made on. Nothing when IPv6 doesn't work here, the listener isn't one of our
/// reservations, we already have an IPv6 QUIC connection to that relay, or we dialled it since the
/// last rebootstrap (the connection is short-lived: [`RELAY_V6_QUIC_HOLD`]).
fn relay_v6_quic_dial(
    state: &LoopState,
    listener: libp2p::core::transport::ListenerId,
    circuit: &Multiaddr,
) -> Option<(PeerId, Multiaddr)> {
    if !state.ipv6_capable {
        return None;
    }
    let (relay, addr) = circuit_relay_v6_quic(circuit)?;
    if state.relay_listeners.get(&listener) != Some(&relay)
        || state.relay_v6_quic_conns.values().any(|r| *r == relay)
        || state.relay_v6_quic_dialled.contains(&relay)
    {
        return None;
    }
    Some((relay, addr))
}

/// P1 for the reservations held ([`LoopState::reserved_circuits`]): each relay with a listener of
/// ours whose circuits name its own global IPv6 QUIC address, once, unless we have an IPv6 QUIC
/// connection to it or dialled it since the last rebootstrap ([`relay_v6_quic_dial`]'s rules).
fn reservation_p1_dials(state: &LoopState) -> Vec<(PeerId, Multiaddr)> {
    if !state.ipv6_capable {
        return Vec::new();
    }
    let mut circuits: Vec<&String> = state.reserved_circuits.iter().collect();
    circuits.sort();
    let mut out: Vec<(PeerId, Multiaddr)> = Vec::new();
    for c in circuits {
        let Some((relay, addr)) = c.parse::<Multiaddr>().ok().as_ref().and_then(circuit_relay_v6_quic) else { continue };
        if relay_has_listener(state, relay)
            && !state.relay_v6_quic_conns.values().any(|r| *r == relay)
            && !state.relay_v6_quic_dialled.contains(&relay)
            && !out.iter().any(|(r, _)| *r == relay)
        {
            out.push((relay, addr));
        }
    }
    out
}

/// Work item F (P2 F.2.3): after the system rotated its temporary IPv6 address (`added`, a new
/// listen address in a /64 already listened in), P1 once more for the new address: the relays this
/// node reserves on are dialled over IPv6 QUIC again; for a node without a reservation the next
/// identify from a relay does it. Only for a QUIC address that may be announced (one event per new
/// address: its TCP twin does nothing).
fn p1_after_v6_rotation(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, added: &Multiaddr) {
    if !crate::ipv6_announce::announceable_v6_quic(added) {
        return;
    }
    info!(%added, "IPv6: a new temporary address in the same network; no network change, P1 again");
    state.relay_v6_quic_dialled.clear();
    for (relay, addr) in reservation_p1_dials(state) {
        dial_relay_v6_quic(swarm, state, relay, addr);
    }
}

/// Whether we listen on a global IPv6 QUIC address (P1 needs one).
fn has_global_v6_quic_listener(swarm: &libp2p::Swarm<OpenHydraBehaviour>) -> bool {
    any_global_v6_quic_listener(swarm.listeners())
}

/// Whether `listeners` hold a global IPv6 QUIC address of our own. A relay circuit doesn't count:
/// `/ip6/<relay>/udp/…/quic-v1/p2p/<relay>/p2p-circuit` names the relay's address, not ours (load
/// test 28 Nov: every node holding a reservation over a relay's IPv6 address passed this check
/// without listening on IPv6 at all, and dialled its relay from a throwaway socket, about one QUIC
/// connection per user on the bootstrap, and an address no peer could punch to).
fn any_global_v6_quic_listener<'a>(mut listeners: impl Iterator<Item = &'a Multiaddr>) -> bool {
    listeners.any(|a| {
        is_v6_quic(a)
            && multiaddr_ip(a).is_some_and(|ip| !is_non_global_ip(ip))
            && !a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit))
    })
}

/// P1: dial `relay` at its IPv6 QUIC address `addr`, from our listen socket (QUIC's default), so
/// the relay sees the address peers can punch to. Once per relay until the next rebootstrap; the
/// connection closes once identify has run on it ([`RELAY_V6_QUIC_HOLD`]).
///
/// Marked as made only when the dial went out: one held back (the node idle) or refused before it
/// started used up the one dial per rebootstrap, so it never came (adversarial review 29 Nov). It is
/// made again by the next identify from that relay or reservation, as after waking.
fn dial_relay_v6_quic(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, relay: PeerId, addr: Multiaddr) {
    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(relay)
        .addresses(vec![addr.clone()])
        .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
        .build();
    let id = opts.connection_id();
    match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
        Ok(()) => {
            state.relay_v6_quic_dialled.insert(relay);
            state.relay_v6_quic_p1.insert(id);
            info!(%relay, %addr, "P1: dialling a relay over IPv6 QUIC so peers learn our IPv6 QUIC address")
        }
        Err(e) => debug!(%relay, %addr, error = %e, "P1: IPv6 QUIC dial to relay not started"),
    }
}

/// P1 for a node that holds no reservation (phase 2: it doesn't share): the IPv6 QUIC address of
/// `relay` to dial, from the addresses it listens on (`listen_addrs`, identify), once since the last
/// rebootstrap and to one relay only. Hole punching needs the addresses peers have seen us at from
/// both ends (DCUtR exchanges them), so a node that only uses the network needs its IPv6 QUIC address
/// seen too: its one bootstrap connection is IPv4 TCP. Nothing when IPv6 doesn't work here, we
/// reserve (P1 then follows each reservation, [`relay_v6_quic_dial`]), or the relay lists no global
/// IPv6 QUIC address.
fn unreserved_v6_quic_dial(state: &LoopState, relay: PeerId, listen_addrs: &[Multiaddr]) -> Option<Multiaddr> {
    if !state.ipv6_capable
        || state.reserving
        || !state.relay_v6_quic_dialled.is_empty()
        || !state.relay_v6_quic_conns.is_empty()
    {
        return None;
    }
    let addr = listen_addrs
        .iter()
        .find(|a| is_v6_quic(a) && multiaddr_ip(a).is_some_and(|ip| !is_non_global_ip(ip)) && !a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)))?;
    let bare: Multiaddr = addr.iter().filter(|p| !matches!(p, libp2p::multiaddr::Protocol::P2p(_))).collect();
    Some(bare.with(libp2p::multiaddr::Protocol::P2p(relay)))
}

/// Whether a direct connection's remote address is IPv6 QUIC.
fn is_v6_quic(addr: &Multiaddr) -> bool {
    use libp2p::multiaddr::Protocol;
    let mut it = addr.iter();
    matches!(it.next(), Some(Protocol::Ip6(_)))
        && matches!(it.next(), Some(Protocol::Udp(_)))
        && matches!(it.next(), Some(Protocol::QuicV1))
}

// ── Work item B (hole-punch plan): a fresh QUIC v4 address before the punch ──────────────────

/// Work item B: a fresh outside QUIC v4 address is about to be needed: a punch with `peer` is about
/// to start (`trigger`). Decided by the owner's rules ([`crate::observe_dial::ObserveDials::decide`]:
/// the skip rule, one dial at a time, 4 a minute and 24 an hour), and the dial made: a QUIC v4
/// connection to a bootstrap this node is connected to (the home first), from the listening UDP
/// socket (port reuse, as P1's IPv6 dial; never `d57535d`'s new-port endpoint), its handshake within
/// 1.5 s. Identify's answer on it goes into the address book as a bootstrap's observation on an open
/// listening-socket connection; it is closed 2 s after that answer, or when the punch it serves ends ([`drive_observe_closes`]).
///
/// The interface work item C calls before a round (`Trigger::Procedure`): the answer says whether a
/// dial went out ([`crate::observe_dial::Asked::Dialling`]: then
/// [`crate::observe_dial::ObserveDials::progress`] on its connection tells when the address is in),
/// or why not. `None` with the switch off.
fn want_fresh_quic(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    trigger: crate::observe_dial::Trigger,
    peer: Option<PeerId>,
) -> Option<crate::observe_dial::Asked> {
    use crate::observe_dial::{Asked, Decided, Decision, Why};
    use crate::own_addrs::{Family, Transport};
    let book = state.own_addrs.clone()?;
    state.observe.as_ref()?;
    // The bootstraps in the order to try: the home, the ranking, then as configured; only those
    // connected by a connection not being closed (an observation dial's own doesn't count).
    let mut order: Vec<PeerId> = state.hold.ranked();
    for b in crate::on_demand::distinct_bootstraps(&state.bootstrap_peers) {
        if !order.contains(&b) {
            order.push(b);
        }
    }
    let connected: std::collections::HashSet<PeerId> = order.iter().copied().filter(|b| live_connected(swarm, state, b)).collect();
    let target = crate::observe_dial::pick_target(state.hold.home(), &order, |b| connected.contains(b), &state.observe_targets);
    // Work item E: while the UDP verdict is open, a companion to a second bootstrap at another IP
    // (connected ones first), so two servers see the listening UDP socket at once.
    let companion: Option<(PeerId, Multiaddr)> = match (&target, state.router.as_ref()) {
        (Some((t, ta)), Some(rk)) if rk.wants_udp_pair(retry_now(state)) => {
            let ip_of = |a: &Multiaddr| multiaddr_ip(a);
            let (connected_first, others): (Vec<PeerId>, Vec<PeerId>) = order.iter().copied().filter(|b| b != t).partition(|b| connected.contains(b));
            connected_first.into_iter().chain(others).find_map(|b| {
                let a = state.observe_targets.get(&b)?;
                let (x, y) = (ip_of(a)?, ip_of(ta)?);
                (x != y || x.is_loopback()).then(|| (b, a.clone()))
            })
        }
        _ => None,
    };
    let idle = state.idle_gate.is_idle();
    let (situation, now) = book.with(|b, now| {
        (
            crate::observe_dial::Situation {
                idle,
                listening_quic_v4: b.listening_port(Transport::Quic, Family::V4).is_some(),
                confirmed_quic_v4: b.confirmed_live_quic_v4(now),
                target,
            },
            now,
        )
    });
    let obs = state.observe.as_mut()?;
    let decision = obs.decide(trigger, peer, &situation, now);
    Some(match &decision {
        Decision::Dial { target, addr } => {
            let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(*target)
                .addresses(vec![addr.clone()])
                .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
                .build()
                .with_attempt_timeout(std::time::Duration::from_millis(crate::observe_dial::HANDSHAKE_TIMEOUT_MS));
            let id = opts.connection_id();
            match swarm.dial(opts) {
                Ok(()) => {
                    obs.started(id, trigger, peer, *target, now);
                    info!(bootstrap = %target, %addr, ?peer, ?trigger, "fresh QUIC address: observation dial from the listening port");
                    // Work item E's companion, inside B's limits.
                    if let Some((t2, a2)) = companion.filter(|_| obs.companion_allowed(now)) {
                        let opts2 = libp2p::swarm::dial_opts::DialOpts::peer_id(t2)
                            .addresses(vec![a2.clone()])
                            .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
                            .build()
                            .with_attempt_timeout(std::time::Duration::from_millis(crate::observe_dial::HANDSHAKE_TIMEOUT_MS));
                        let id2 = opts2.connection_id();
                        if swarm.dial(opts2).is_ok() {
                            obs.started_companion(id2, id, trigger, t2, now);
                            if let Some(rk) = state.router.as_mut() {
                                rk.companion_started();
                            }
                            info!(bootstrap = %t2, addr = %a2, "router kind: a companion observation dial to a second bootstrap");
                        }
                    }
                    Asked::Dialling(id)
                }
                Err(e) => {
                    obs.not_started(trigger, peer, now);
                    debug!(bootstrap = %target, %addr, error = %e, "fresh QUIC address: observation dial not started");
                    Asked::NoDial { decided: Decided::Skipped, why: Why::DialNotStarted, conn: None }
                }
            }
        }
        Decision::NoDial { decided, why, conn } => {
            debug!(?peer, ?trigger, decided = decided.as_str(), why = why.as_str(), "fresh QUIC address: no observation dial");
            Asked::NoDial { decided: *decided, why: *why, conn: *conn }
        }
    })
}

/// Work item B: before a relayed dial to `peer` (not the own provider on loopback, which is never
/// punched).
fn fresh_quic_before_relayed_dial(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, peer: PeerId) {
    if pinned_addrs(state, &peer).is_empty() {
        want_fresh_quic(swarm, state, crate::observe_dial::Trigger::RelayedDial, Some(peer));
    }
}

/// Work item B: close the observation dials that are due (2 s after their answer or when their punch ended, 15 s after they
/// came up without one). Never put off: no standing QUIC link (owner's decision 7).
fn drive_observe_closes(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let Some(book) = state.own_addrs.clone() else { return };
    let Some(obs) = state.observe.as_mut() else { return };
    for id in obs.due(book.with(|_, now| now)) {
        debug!(?id, "fresh QUIC address: closing the observation dial");
        state.idle_closed.insert(id);
        swarm.close_connection(id);
    }
}

// ── Work item C: the punch as a retried procedure per peer ───────────────────

/// Work item C, consumer-side extra 1: a relayed dial held (at most [`HOLD_RELAY_DIAL_MAX`]) for the
/// fresh QUIC address of the observation dial `obs`.
struct HeldRelayDial {
    peer: PeerId,
    opts: libp2p::swarm::dial_opts::DialOpts,
    named: Vec<PeerId>,
    obs: libp2p::swarm::ConnectionId,
    until: std::time::Instant,
}

/// The longest a relayed dial is held for a fresh QUIC address (owner's decision 9: up to 300 ms).
const HOLD_RELAY_DIAL_MAX: std::time::Duration = std::time::Duration::from_millis(300);

/// Work item C's clock: the address book's (the punch clock the tests drive), in ms.
fn retry_now(state: &LoopState) -> u64 {
    use crate::punch::Clock as _;
    match &state.own_addrs {
        Some(book) => book.with(|_, now| now),
        None => crate::punch::SystemClock.now_mono_ms(),
    }
}

/// Run work item C's actions (and those they lead to): ask B, start exchanges, extra circuits, closes.
fn run_retry(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, actions: Vec<crate::punch_retry::Action>) {
    use crate::punch_retry::{Action, Trigger, Why};
    let mut queue: std::collections::VecDeque<Action> = actions.into();
    while let Some(a) = queue.pop_front() {
        let now = retry_now(state);
        match a {
            Action::Prepare { peer, relayed: _, trigger } => {
                // B's trigger name: the first round on a relayed connection's arrival is B's own.
                let t = match trigger {
                    Trigger::Arrival => crate::observe_dial::Trigger::RelayedInbound,
                    Trigger::Procedure | Trigger::NewRelayed => crate::observe_dial::Trigger::Procedure,
                };
                let obs = match want_fresh_quic(swarm, state, t, Some(peer)) {
                    Some(crate::observe_dial::Asked::Dialling(c)) => Some(c),
                    Some(crate::observe_dial::Asked::NoDial { why: crate::observe_dial::Why::InFlight, conn: Some(c), .. }) => Some(c),
                    _ => None,
                };
                if let Some(r) = state.retry.as_mut() {
                    queue.extend(r.prepared(peer, obs, now));
                }
            }
            Action::Start { peer, relayed } => {
                // P1 A.2.4 rule 8: nothing live to offer, no exchange (DCUtR would send a fallback).
                let live = state.own_addrs.as_ref().is_none_or(|b| b.with(|b, now| !b.offer(Some(&peer), false, now).addrs.is_empty()));
                let started = live && swarm.behaviour_mut().dcutr.start_exchange(peer, relayed);
                let Some(r) = state.retry.as_mut() else { continue };
                if started {
                    r.started(peer, relayed, now);
                    debug!(%peer, ?relayed, "hole punch: exchange started");
                } else if !live {
                    r.not_started(peer, Why::NoLiveAddrHere, now);
                    info!(%peer, "hole punch: no exchange, this device has no live address to offer; tried again later");
                    // The owner's follow-up on empty rounds: the pause gets its own line (no punch ran, so
                    // there is no outcome line), in the punch log the quiet filter keeps.
                    if let Some(n) = r.next_for(&peer, now).filter(|n| n.why == Why::EmptyRounds) {
                        tracing::info!(
                            target: "openhydra_network::punch",
                            "hole punch paused peer={peer} empty_rounds={} next_try={}s next_try_why={}",
                            crate::punch_retry::PAUSE_AFTER_EMPTY,
                            n.in_s().unwrap_or(0),
                            n.why.as_str()
                        );
                    }
                    // The round made no exchange: its observation dial (B) has served its purpose.
                    if let Some(o) = state.observe.as_mut() {
                        o.punch_ended(&peer, now);
                    }
                    drive_observe_closes(swarm, state);
                } else {
                    r.not_started(peer, Why::ExchangeRunning, now);
                    debug!(%peer, ?relayed, "hole punch: exchange not started (one still runs, or the connection is gone)");
                }
            }
            Action::Circuit { peer, addr } => {
                // Extra 2: a fresh address for the exchange the new circuit brings, then the circuit.
                want_fresh_quic(swarm, state, crate::observe_dial::Trigger::Procedure, Some(peer));
                let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer)
                    .addresses(vec![addr.clone()])
                    .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
                    .build();
                let id = opts.connection_id();
                match swarm.dial(opts) {
                    Ok(()) => {
                        state.retry_circuit_dials.insert(id, peer);
                        info!(%peer, "hole punch: a new circuit to prompt the peer's next punch (consumer-side extra)");
                    }
                    Err(e) => {
                        if let Some(r) = state.retry.as_mut() {
                            r.circuit_not_dialled(peer);
                        }
                        debug!(%peer, %e, "hole punch: extra circuit not dialled");
                    }
                }
            }
            Action::CloseRelayed { peer, conn } => {
                debug!(%peer, ?conn, "hole punch: closing the older relayed connection after the new circuit");
                state.idle_closed.insert(conn);
                swarm.close_connection(conn);
            }
        }
    }
}

/// Work item C: whether something is in flight with `peer` (a request either way, a push stream).
fn retry_pending_with(
    inflight: &HashMap<PeerId, usize>,
    inbound: &HashMap<String, (request_response::ResponseChannel<ProxyResponse>, std::time::Instant, PeerId, request_response::InboundRequestId)>,
    app: &crate::kad_idle::AppPeers,
    peer: &PeerId,
) -> bool {
    inflight.get(peer).copied().unwrap_or(0) > 0 || inbound.values().any(|(_, _, p, _)| p == peer) || app.is_open(peer)
}

/// Work item C, trigger 2: a request to or from `peer`. A request `going_out` on the answering side
/// (a relayed-only connection this node dialled) also asks B for a fresh QUIC address (P1 B.2.4's
/// second trigger, which B left to C), so the peer's next round finds one.
fn retry_used(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, peer: PeerId, going_out: bool) {
    if state.retry.is_none() {
        return;
    }
    let now = retry_now(state);
    let relayed_only = state.peer_connections.get(&peer).is_some_and(|i| i.tcp_relay > 0 && !i.has_direct());
    let answering = relayed_only && state.retry.as_ref().is_some_and(|r| r.answers(&peer));
    let actions = state.retry.as_mut().map(|r| r.used(peer, now)).unwrap_or_default();
    if going_out && answering && pinned_addrs(state, &peer).is_empty() {
        want_fresh_quic(swarm, state, crate::observe_dial::Trigger::Procedure, Some(peer));
    }
    run_retry(swarm, state, actions);
}

/// Work item D: the home bootstrap, for its connection from the listening port: Phase 3's home, or
/// (the rule off: one bootstrap) the first configured bootstrap that is connected.
fn tcp_home_peer(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState) -> Option<PeerId> {
    if state.hold.enabled {
        return state.hold.home();
    }
    state.bootstrap_peers.iter().map(|(p, _)| *p).find(|p| live_connected(swarm, state, p))
}

/// Work item D: whether the home bootstrap's connection is on the listening port, so nothing is to be
/// restored. THE one place this is decided (the restore's facts, and through them the status, read it
/// from here). Today: a connection from the listening port to the home's configured TCP address is open
/// (`view`, the guard's ledger). (Fix 1 of 22 Dec, pending the restart investigation, would also count
/// an inbound connection from the home that arrived on the listening port; it belongs here.)
fn tcp_home_on_listening_port(_ledger: &crate::tcp_guard::Ledger, _home: std::net::SocketAddr, view: &crate::tcp_guard::PairView, _now: u64) -> bool {
    view.open
}

/// Work item D, one home connection (22 Dec): this node's own direct QUIC connections to its home that
/// are not being closed and are none of the short dials that close themselves (work item B's
/// observation dials and E's companions, P1's IPv6 dial to a relay). A connection the bootstrap opened
/// (its address test's dial-back) is not one: it is the bootstrap's to close. Oldest first.
fn tcp_home_quic_conns(state: &LoopState, home: PeerId) -> Vec<libp2p::swarm::ConnectionId> {
    let mut conns: Vec<(std::time::Instant, libp2p::swarm::ConnectionId)> = state
        .quic_bootstrap_dials
        .iter()
        .filter(|(c, p)| **p == home && !state.idle_closed.contains(*c) && !state.relay_v6_quic_p1.contains(*c) && !state.observe.as_ref().is_some_and(|o| o.is_ours(c)))
        .filter_map(|(c, _)| Some((state.conn_remote_addrs.get(c)?.2, *c)))
        .collect();
    conns.sort_by_key(|(since, _)| *since);
    conns.into_iter().map(|(_, c)| c).collect()
}

/// Work item D: what the home's restore goes by now.
fn tcp_home_facts(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, guard: &crate::tcp_guard::TcpGuard) -> crate::listen_port::Facts {
    let home = tcp_home_peer(swarm, state);
    let home_addr = home.and_then(|h| {
        state
            .bootstrap_peers
            .iter()
            .filter(|(p, _)| *p == h)
            .filter_map(|(_, a)| crate::tcp_guard::tcp_socket_addr(a))
            .find(|a| a.is_ipv4())
    });
    let (view, listening_open) = match home_addr {
        Some(a) => guard.with(|l, now| {
            let v = l.view(a, now);
            let on = tcp_home_on_listening_port(l, a, &v, now);
            (Some(v), on)
        }),
        None => (None, false),
    };
    let ours = |c: &libp2p::swarm::ConnectionId| state.tcp_home.as_ref().is_some_and(|r| r.is_ours(c));
    let duplicates = home
        .map(|h| {
            state
                .tcp_bootstrap_dials
                .iter()
                .filter(|(c, p)| **p == h && !state.idle_closed.contains(*c) && !ours(c))
                .map(|(c, _)| *c)
                .collect()
        })
        .unwrap_or_default();
    let quic_home = home.map(|h| tcp_home_quic_conns(state, h)).unwrap_or_default();
    crate::listen_port::Facts {
        quic_home,
        idle: state.idle_gate.is_idle(),
        moving: state.hold.moving_to.is_some(),
        home,
        home_addr,
        home_live: home.is_some_and(|h| live_connected(swarm, state, &h)),
        listen_port: view.and_then(|v| v.listen_port),
        listening_open,
        lock: view.and_then(|v| v.lock),
        lock_since: view.and_then(|v| v.lock_since),
        relayed_through_home: home.is_some_and(|h| state.relayed_via.values().any(|r| *r == h))
            || !state.pending_relay_forwards.is_empty()
            || !state.wake_dials.is_empty()
            || !state.held_relay_dials.is_empty(),
        // (22 Dec: a listener on the home, whatever the reserve policy: under `AllRelays` a node holds
        // one without `reserving`, and its reservation must move before its connection closes too.)
        reserved_on_home: home.is_some_and(|h| relay_has_listener(state, h)),
        duplicates,
    }
}

/// Work item D, every heal tick: the home bootstrap's connection from the listening port, restored
/// when the address pair's lock ends, and the new-port duplicate closed once the restored one answered.
fn drive_tcp_home(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let Some(guard) = state.tcp_guard.clone() else { return };
    let facts = tcp_home_facts(swarm, state, &guard);
    let now = guard.with(|l, now| {
        l.prune(now);
        now
    });
    let acts = state.tcp_home.as_mut().map(|r| r.tick(&facts, now)).unwrap_or_default();
    for act in acts {
        match act {
            crate::listen_port::Act::Dial { peer, addr } => {
                guard.with(|l, now| l.reuse_only(addr, now));
                let ma = Multiaddr::from(addr.ip()).with(libp2p::multiaddr::Protocol::Tcp(addr.port()));
                let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer)
                    .addresses(vec![ma])
                    .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
                    .build();
                let id = opts.connection_id();
                match swarm.dial(opts) {
                    Ok(()) => {
                        info!(%peer, listen_port = ?facts.listen_port, lock = ?facts.lock.map(|(_, w)| w.as_str()), "tcp repair: the home connection is not from the listening port; dialling the home from it");
                        if let Some(r) = state.tcp_home.as_mut() {
                            r.dialled(Some(id), facts.lock, now);
                        }
                    }
                    Err(e) => {
                        debug!(%peer, %e, "tcp repair: the dial from the listening port was not started");
                        if let Some(r) = state.tcp_home.as_mut() {
                            r.dialled(None, facts.lock, now);
                        }
                    }
                }
            }
            crate::listen_port::Act::CloseRestored { peer, conn } => {
                // Fix 2 (22 Dec): relayed connections held the duplicate 10 min; the restored connection
                // (which carries none of them) goes instead: this node's own close, never a loss.
                info!(%peer, "tcp repair: relayed connections through the home held the new-port duplicate for 10 min; closing the restored connection instead");
                state.idle_closed.insert(conn);
                swarm.close_connection(conn);
            }
            crate::listen_port::Act::PreferTcp { peer, conn, reserve } => {
                // One home connection (22 Dec): the relay client sends over the TCP connection from
                // now on; a reservation is asked again over it, and the QUIC one closes only once the
                // bootstrap took it (`reservation_moved`).
                let preferred = swarm.behaviour_mut().relay_client.prefer_connection(&peer, conn);
                info!(%peer, preferred, reserve, "tcp repair: the relay client uses the listening-port connection to the home from now on");
                if !reserve {
                    continue;
                }
                let asked = reservation_circuit(&state.relays, peer, None).map(|c| reservation_family(state, peer, c)).and_then(|circuit| match swarm.listen_on(circuit.clone()) {
                    Ok(id) if preferred => {
                        state.relay_listeners.insert(id, peer);
                        state.tcp_quic_move = Some((id, peer, false));
                        info!(addr = %circuit, why = "tcp repair: the reservation moves off the QUIC connection to the home", "listening via relay (reservation requested)");
                        Some(())
                    }
                    Ok(id) => {
                        // (Not preferred: it would go over the QUIC connection again.)
                        state.released_listeners.insert(id);
                        swarm.remove_listener(id);
                        None
                    }
                    Err(e) => {
                        debug!(%peer, %e, "tcp repair: the reservation over the listening-port connection was not asked");
                        None
                    }
                });
                if asked.is_none() {
                    if let Some(r) = state.tcp_home.as_mut() {
                        r.reservation_moved(false, now);
                    }
                }
            }
            crate::listen_port::Act::CloseQuic { peer, conns, at_bound, release } => {
                // The reservation is on the TCP connection by now (or there was none): the old
                // listener, which rode the QUIC connection, is let go as this node's own (no retry, no
                // replacement), then the QUIC connections close (this node's own close).
                if release {
                    let moved = state.tcp_quic_move.filter(|(_, r, ok)| *r == peer && *ok).map(|(id, _, _)| id);
                    let old: Vec<libp2p::core::transport::ListenerId> = state.relay_listeners.iter().filter(|(id, r)| **r == peer && Some(**id) != moved).map(|(id, _)| *id).collect();
                    for id in old {
                        state.relay_listeners.remove(&id);
                        state.released_listeners.insert(id);
                        swarm.remove_listener(id);
                    }
                }
                state.tcp_quic_move = None;
                info!(%peer, closed = conns.len(), at_bound, "tcp repair: closing the QUIC connection to the home; the listening-port connection is its only one");
                for c in conns {
                    state.idle_closed.insert(c);
                    swarm.close_connection(c);
                }
            }
            crate::listen_port::Act::CloseDuplicates { peer, conns, reservation } => {
                info!(%peer, closed = conns.len(), reservation, "tcp repair: the home connection is back on the listening port; closing the new-port duplicate");
                if reservation {
                    let t = std::time::Instant::now();
                    state.tcp_reserve_again = Some((peer, t + std::time::Duration::from_secs(30), t));
                }
                for c in conns {
                    state.idle_closed.insert(c);
                    swarm.close_connection(c);
                }
            }
        }
    }
}

/// Work item D: whether a failed dial was refused by this system as an address pair still in use
/// (`AddrInUse`; `AddrNotAvailable`, Linux's), on any of its addresses.
/// TCP punch order: the decisions the TCP guard made for this punch's dials to the peer's TCP
/// addresses, oldest first, consecutive repeats once, at most 4 (`None`: no TCP punch dial).
fn tcp_order_text(guard: &crate::tcp_guard::TcpGuard, outcome: &crate::punch::Outcome) -> Option<String> {
    let remotes: Vec<std::net::SocketAddr> = outcome.offered_by_peer.iter().filter_map(crate::tcp_guard::tcp_socket_addr).collect();
    if remotes.is_empty() {
        return None;
    }
    // The punch's own dials: since it began (its duration), with 2 s to spare; rounds are 10 s apart.
    let orders = guard.with(|l, now| l.orders_since(&remotes, now.saturating_sub(outcome.took_ms.unwrap_or(0).saturating_add(2_000))));
    let mut texts: Vec<String> = Vec::new();
    for o in orders {
        let t = o.text();
        if texts.last() != Some(&t) {
            texts.push(t);
        }
    }
    texts.truncate(4);
    (!texts.is_empty()).then(|| texts.join(","))
}

/// Work item D: why the home's restore dial failed: a pair still in use on this system (the short
/// retry), the home's end (fix 4: refused, reset, closed in the handshake, no answer, another peer
/// there), or this device (a local limit, the dial aborted or not made: the back-off).
fn restore_failure(error: &libp2p::swarm::DialError) -> crate::listen_port::RestoreFailure {
    use crate::listen_port::RestoreFailure;
    if tcp_lock_refusal(error) {
        return RestoreFailure::Locked;
    }
    match error {
        libp2p::swarm::DialError::Transport(_) | libp2p::swarm::DialError::WrongPeerId { .. } => RestoreFailure::ByHome,
        _ => RestoreFailure::Here,
    }
}

fn tcp_lock_refusal(error: &libp2p::swarm::DialError) -> bool {
    let libp2p::swarm::DialError::Transport(errors) = error else { return false };
    errors.iter().any(|(_, e)| {
        let libp2p::TransportError::Other(io) = e else { return false };
        let mut lock = matches!(io.kind(), std::io::ErrorKind::AddrInUse | std::io::ErrorKind::AddrNotAvailable);
        crate::transport::walk_errors(io, &mut |e| {
            if e.downcast_ref::<std::io::Error>().is_some_and(|e| matches!(e.kind(), std::io::ErrorKind::AddrInUse | std::io::ErrorKind::AddrNotAvailable)) {
                lock = true;
            }
        });
        lock
    })
}

/// Work item D: a reservation listener on `relay` closed because this node closed the duplicate it
/// rode: ask the reservation again on the same relay at once (once; the mark lasts 30 s).
fn take_tcp_reserve_again(state: &mut LoopState, relay: PeerId) -> bool {
    match state.tcp_reserve_again {
        Some((r, until, closed_at)) if r == relay => {
            state.tcp_reserve_again = None;
            if std::time::Instant::now() < until {
                state.tcp_reserve_gap = Some((relay, closed_at));
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Work item D: the `punch.tcp_repair` status block (`None` with D off).
fn tcp_repair_status(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState) -> Option<crate::listen_port::TcpRepairStatus> {
    let guard = state.tcp_guard.as_ref()?;
    let r = state.tcp_home.as_ref()?;
    let facts = tcp_home_facts(swarm, state, guard);
    let (counters, pairs, listen_port_v4, now) = guard.with(|l, now| (l.counters.clone(), l.pair_count(), l.listen_port_v4(), now));
    Some(crate::listen_port::TcpRepairStatus {
        listen_port_v4,
        home: r.status(&facts, now),
        book_listening_tcp_v4: state.own_addrs.as_ref().map(|b| b.with(|b, _| b.tcp_listening_connections(crate::own_addrs::Family::V4))),
        counters: r.counters.clone(),
        guard: counters,
        pairs,
        last_reservation_gap_ms: r.last_reservation_gap_ms,
        quic_home: facts.quic_home.len(),
    })
}

/// Work item E: the bootstraps' reports in the address book, measured (after a bootstrap's identify
/// answer was filed).
fn router_feed(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let (Some(book), Some(_)) = (state.own_addrs.clone(), state.router.as_ref()) else { return };
    let (reports, now) = book.with(|b, now| (b.bootstrap_reports(now), now));
    let reports: Vec<crate::router_kind::Report> = reports
        .into_iter()
        .filter_map(|r| {
            let ip = state.conn_remote_addrs.get(&r.conn).and_then(|(_, a, _)| multiaddr_ip(a));
            Some(crate::router_kind::Report {
                conn: r.conn,
                observer: crate::router_kind::ObserverKey::of(r.observer, ip)?,
                transport: r.transport,
                family: r.family,
                local_port: r.local_port,
                ip: r.ip,
                port: r.port,
                at_ms: r.at_ms,
                ours: r.ours,
            })
        })
        .collect();
    let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers).len();
    if let Some(c) = state.router.as_mut().and_then(|rk| rk.feed(&reports, configured, now)) {
        router_changed(swarm, state, c);
    }
}

/// Work item E's test hook (feature `test-hooks`): a bootstrap's report of this node's address as a
/// router that gives that destination its own port would make it. Without the feature, as reported.
fn test_rewritten_observation(state: &LoopState, observer: PeerId, addr: &Multiaddr) -> Multiaddr {
    #[cfg(feature = "test-hooks")]
    if let Some(&(_, port)) = state.router_rewrite.iter().find(|(b, _)| *b == observer) {
        {
            use libp2p::multiaddr::Protocol;
            return addr
                .iter()
                .map(|p| match p {
                    Protocol::Udp(_) => Protocol::Udp(port),
                    Protocol::Tcp(_) => Protocol::Tcp(port),
                    p => p,
                })
                .collect();
        }
    }
    let _ = (state, observer);
    addr.clone()
}

/// Work item E's line for a new verdict.
fn router_verdict_line(state: &LoopState, c: &crate::router_kind::Change) {
    if let Some(rk) = state.router.as_ref() {
        info!(target: "openhydra_network::punch", "{}", crate::router_kind::verdict_line(c, rk));
    }
}

/// Work item E: a new router verdict. The line, and work item C's release (DECISIONS: a new router
/// verdict ends the empty rounds' pause; and every stop: the router kind's, the 8 failures').
fn router_changed(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, c: crate::router_kind::Change) {
    router_verdict_line(state, &c);
    if state.retry.is_some() {
        let now = retry_now(state);
        let (inflight, inbound, app) = (&state.proxy_inflight, &state.inbound_proxy_channels, &state.app_peers);
        let pending = |p: &PeerId| retry_pending_with(inflight, inbound, app, p);
        let actions = state.retry.as_mut().map(|r| r.router_verdict_changed(now, &pending)).unwrap_or_default();
        run_retry(swarm, state, actions);
    }
}

/// Work item C, every 250 ms: due rounds, preparations over, exchanges past their safety, extra
/// circuits, and extra 1's held dials past their wait.
fn drive_retry(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    drive_held_relay_dials(swarm, state);
    // Work item E: a verdict without fresh evidence for 24 h goes.
    if state.router.is_some() {
        let now = retry_now(state);
        if let Some(c) = state.router.as_mut().and_then(|r| r.tick(now)) {
            router_changed(swarm, state, c);
        }
    }
    if state.retry.is_none() {
        return;
    }
    let now = retry_now(state);
    let idle = state.idle_gate.is_idle();
    let (inflight, inbound, app, obs) = (&state.proxy_inflight, &state.inbound_proxy_channels, &state.app_peers, &state.observe);
    let pending = |p: &PeerId| retry_pending_with(inflight, inbound, app, p);
    let obs_waiting = |c: libp2p::swarm::ConnectionId| {
        matches!(obs.as_ref().and_then(|o| o.progress(&c)), Some(crate::observe_dial::Progress::Dialling | crate::observe_dial::Progress::Up))
    };
    let Some(r) = state.retry.as_mut() else { return };
    r.set_idle(idle, now);
    let mut actions = r.tick(now, &pending, &obs_waiting);
    // The owner's follow-up on empty rounds: peers paused after empty rounds go again at once when this
    // device's address book gains a live entry (device-wide; the caps spread the rounds out).
    if r.has_empty_pauses() {
        let live = state.own_addrs.as_ref().is_some_and(|b| b.with(|b, now| !b.offer(None, false, now).addrs.is_empty()));
        if state.retry_book_live == Some(false) && live && !idle {
            info!("hole punch: this device has a live address again; peers paused after empty rounds go again");
            actions.extend(r.release_empty_pauses(now, &pending));
        }
        state.retry_book_live = Some(live);
    } else {
        state.retry_book_live = None;
    }
    run_retry(swarm, state, actions);
}

/// Work item C, extra 1: dial the held relayed dials whose observation is in, has ended, or whose
/// wait is over.
fn drive_held_relay_dials(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if state.held_relay_dials.is_empty() {
        return;
    }
    let now = std::time::Instant::now();
    let obs = &state.observe;
    let waiting = |c: &libp2p::swarm::ConnectionId| {
        matches!(obs.as_ref().and_then(|o| o.progress(c)), Some(crate::observe_dial::Progress::Dialling | crate::observe_dial::Progress::Up))
    };
    let (due, held): (Vec<HeldRelayDial>, Vec<HeldRelayDial>) = std::mem::take(&mut state.held_relay_dials).into_iter().partition(|h| now >= h.until || !waiting(&h.obs));
    state.held_relay_dials = held;
    for h in due {
        let peer = h.peer;
        match swarm.dial_tracked(&mut state.dials_in_flight, h.opts) {
            Ok(()) => {
                note_record_relay_dial(state, peer, h.named);
                debug!(%peer, "hole punch: held relayed dial goes out");
            }
            Err(e) => {
                warn!(%peer, error = %e, "proxy_forward: relay dial failed");
                let drained = std::mem::take(&mut state.pending_relay_forwards);
                let (kept, _) = fail_relay_forwards_for(drained, peer, DIAL_FAILED_UNREACHABLE);
                state.pending_relay_forwards = kept;
            }
        }
    }
}

/// The next held relayed dial's deadline (the event loop's timer for extra 1: the 250 ms ticker is
/// too coarse for a 300 ms hold).
fn next_held_relay_dial(state: &LoopState) -> Option<std::time::Instant> {
    state.held_relay_dials.iter().map(|h| h.until).min()
}

/// Work item C, extra 1 (`--punch-hold-relay-dial`, off by default): a relayed dial to `peer` that
/// asks B for a fresh QUIC address first, and waits for it at most min(3 × the home's round trip,
/// 300 ms) when B makes a dial. Returns the options back when the dial is not held (go now).
fn hold_relay_dial(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    opts: libp2p::swarm::dial_opts::DialOpts,
    named: Vec<PeerId>,
) -> Option<(libp2p::swarm::dial_opts::DialOpts, Vec<PeerId>)> {
    let on = state.retry.as_ref().is_some_and(|r| r.extras().hold_relay_dial);
    if !on || !pinned_addrs(state, &peer).is_empty() {
        return Some((opts, named));
    }
    let obs = match want_fresh_quic(swarm, state, crate::observe_dial::Trigger::RelayedDial, Some(peer)) {
        Some(crate::observe_dial::Asked::Dialling(c)) => c,
        _ => return Some((opts, named)),
    };
    let home_rtt = state.hold.home().and_then(|h| state.peer_rtts.get(&h.to_base58()));
    let wait = home_rtt.map_or(HOLD_RELAY_DIAL_MAX, |rtt| (rtt * 3).min(HOLD_RELAY_DIAL_MAX));
    state.held_relay_dials.push(HeldRelayDial { peer, opts, named, obs, until: std::time::Instant::now() + wait });
    if let Some(r) = state.retry.as_mut() {
        r.note_held_dial();
    }
    debug!(%peer, ?wait, "hole punch: relayed dial held for a fresh QUIC address (consumer-side extra)");
    None
}

/// Phase 3 with work item B: whether the close of connection `closing` means `peer` has lost its last
/// connection (`still_connected`: the swarm still holds one). An observation dial is none of its
/// connections: its own close (`obs_closing`: this node's own close, or the bootstrap's shed or
/// refusal) is never a loss, so never "full"; and one still open doesn't hide a real loss.
fn bootstrap_connection_lost(state: &LoopState, peer: PeerId, closing: libp2p::swarm::ConnectionId, obs_closing: bool, still_connected: bool) -> bool {
    !obs_closing && (!still_connected || only_observation_dials_left(state, peer, closing))
}

/// Work item B: whether every connection to `peer` other than `closing` is an observation dial (at
/// least one): then `peer` has lost its last real connection with `closing`.
fn only_observation_dials_left(state: &LoopState, peer: PeerId, closing: libp2p::swarm::ConnectionId) -> bool {
    let Some(obs) = state.observe.as_ref() else { return false };
    let mut others = state.conn_remote_addrs.iter().filter(|(id, (p, ..))| *p == peer && **id != closing).map(|(id, _)| *id).peekable();
    others.peek().is_some() && others.all(|id| obs.is_ours(&id))
}

// ── #42: network-change resilience ────────────────────────────────────────
/// How long connectivity must stay degraded (0 connected peers) before the
/// watchdog rebuilds it. Long enough that a brief blip doesn't trigger a
/// needless rebuild, short enough to recover a roam/wake promptly.
const DEGRADED_GRACE: std::time::Duration = std::time::Duration::from_secs(20);
/// Debounce window that collapses a burst of listener changes (a roam emits
/// several NewListenAddr/Expired in quick succession) into one rebuild.
const REBOOTSTRAP_DEBOUNCE: std::time::Duration = std::time::Duration::from_secs(3);
/// Minimum spacing between rebuilds — a cooldown so triggers that keep firing
/// (a flapping interface) can't spin the bootstrap sequence.
const REBOOTSTRAP_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(30);

/// Is `addr` a real (non-loopback, non-circuit) interface address — i.e. does
/// its appearance/disappearance signal an actual network change? Loopback
/// (127.0.0.1 / ::1) churns on nothing meaningful, and `/p2p-circuit` addrs are
/// relay reservations owned by the F-5 path, not interface events. Pure.
fn is_real_interface_addr(addr: &Multiaddr) -> bool {
    if addr.to_string().contains("/p2p-circuit") {
        return false;
    }
    !addr.iter().any(|p| match p {
        libp2p::multiaddr::Protocol::Ip4(ip) => ip.is_loopback(),
        libp2p::multiaddr::Protocol::Ip6(ip) => ip.is_loopback(),
        _ => false,
    })
}

/// Arm a debounced rebootstrap after a real interface change. Coalesces a burst
/// (roam) into a single rebuild fired `REBOOTSTRAP_DEBOUNCE` after the last
/// trigger; the heal ticker does the firing.
fn arm_reactive_rebootstrap(state: &mut LoopState, reason: &str) {
    state.pending_rebootstrap_at = Some(tokio::time::Instant::now() + REBOOTSTRAP_DEBOUNCE);
    debug!(reason, "network-change: reactive rebootstrap armed (debounced)");
}

/// An interface went away — drop the direct external addresses tied to it and
/// demote to Kad client so AutoNAT re-confirms on the *new* network rather than
/// advertising a dead address. Circuit/relay external addrs are left to the F-5
/// reservation path. Called on a real (non-circuit) listener close/expiry.
fn expire_direct_external_addrs(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
) {
    let stale: Vec<Multiaddr> = state
        .external_addrs
        .iter()
        .filter(|a| !a.to_string().contains("/p2p-circuit"))
        .cloned()
        .collect();
    if stale.is_empty() {
        return;
    }
    for a in &stale {
        swarm.remove_external_address(a);
        own_addr_unconfirmed(state, a);
    }
    state
        .external_addrs
        .retain(|a| a.to_string().contains("/p2p-circuit"));
    // No verified-reachable direct addr remains → back to client. Removing them (above) makes the
    // patched AutoNAT client test them again, quickly for two minutes (it used to keep a tested
    // address tested for good, so a node whose address came back unchanged stayed a client), and it
    // re-promotes once one is confirmed.
    swarm
        .behaviour_mut()
        .kademlia
        .set_mode(Some(kad::Mode::Client));
    state.kad_server_mode = false;
    state.autonat_private = false;
    state.nat_info.nat_type = "unknown".into();
    state.nat_info.is_public = false;
    info!(
        dropped = stale.len(),
        "network-change: expired stale direct external addrs, demoted to Kad client"
    );
}

/// An address's transport as far as port reuse goes: its IP family (`None` for a DNS name that
/// can resolve to either), whether that IP is loopback, and whether it's QUIC (else TCP).
fn dial_transport(addr: &Multiaddr) -> Option<(Option<bool>, bool, bool)> {
    use libp2p::multiaddr::Protocol;
    let mut it = addr.iter();
    let (v6, loopback) = match it.next()? {
        Protocol::Ip4(ip) => (Some(false), ip.is_loopback()),
        Protocol::Ip6(ip) => (Some(true), ip.is_loopback()),
        Protocol::Dns4(_) => (Some(false), false),
        Protocol::Dns6(_) => (Some(true), false),
        Protocol::Dns(_) => (None, false),
        _ => return None,
    };
    let quic = match it.next()? {
        Protocol::Tcp(_) => false,
        Protocol::Udp(_) => matches!(it.next(), Some(Protocol::QuicV1)),
        _ => return None,
    };
    Some((v6, loopback, quic))
}

/// IPv4 ranges virtual interfaces use — Docker bridges (172.16.0.0/12), Tailscale and carrier NAT
/// (100.64.0.0/10), libvirt (192.168.122.0/24), macOS virtualization (192.168.64.0/24) — and
/// link-local: such an address coming or going says nothing about the network we're on.
pub(crate) fn is_virtual_v4(ip: std::net::Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_link_local()
        || (o[0] == 172 && (16..32).contains(&o[1]))
        || (o[0] == 100 && (64..128).contains(&o[1]))
        || (o[0] == 192 && o[1] == 168 && (o[2] == 122 || o[2] == 64))
}

/// Whether losing listen address `gone` means we left the network it was on, given the listen
/// addresses still up: an IPv4 address outside the virtual ranges when no other such IPv4 address
/// is left, or a global IPv6 address when no other one in its /64 is left. An IPv6 temporary
/// address rotating (its /64 stays) or a container bridge going down doesn't count (review
/// 2026-10-29: both made a rebootstrap redial bootstraps still connected, from ephemeral ports).
fn addr_loss_leaves_network(gone: &Multiaddr, remaining: &[Multiaddr]) -> bool {
    use std::net::IpAddr;
    let others = remaining.iter().filter_map(multiaddr_ip);
    match multiaddr_ip(gone) {
        Some(IpAddr::V4(ip)) if !ip.is_loopback() && !is_virtual_v4(ip) => {
            !others.into_iter().any(|r| matches!(r, IpAddr::V4(r) if r != ip && !r.is_loopback() && !is_virtual_v4(r)))
        }
        Some(IpAddr::V6(ip)) if !is_non_global_ip(IpAddr::V6(ip)) => {
            let net = |a: std::net::Ipv6Addr| a.segments()[..4].to_vec();
            !others.into_iter().any(|r| matches!(r, IpAddr::V6(r) if r != ip && net(r) == net(ip)))
        }
        _ => false,
    }
}

/// P2: the bootstraps a rebootstrap dials: those with no direct connection of ours made since we
/// last lost an interface address (an older one may run over a network we've left and be dead without
/// knowing it yet), each over one address family (#4, [`bootstrap_dial_plan`]); with the IPv6
/// addresses held back for a failed IPv4 dial. libp2p doesn't skip connected ones (a dial from a bare
/// address carries no peer condition), and a second TCP connection to the same bootstrap from our
/// listen port can't share the first one's addresses and ports, so libp2p-tcp makes it from an
/// ephemeral port instead (lib.rs, AddrNotAvailable), whose observed address DCUtR then offers to
/// peers (diagnosis 2026-10-29).
fn bootstrap_redials(state: &LoopState) -> BootstrapDialPlan {
    let connected = |peer: &PeerId, addr: &Multiaddr| {
        let Some((v6, _, quic)) = dial_transport(addr) else { return false };
        // A connection this node is closing (going idle) is no connection for this: right after
        // going idle, waking redialled none (adversarial review 29 Nov).
        state.conn_remote_addrs.iter().any(|(id, (p, remote, since))| {
            p == peer
                && !state.idle_closed.contains(id)
                && state.last_addr_loss.is_none_or(|lost| *since > lost)
                && dial_transport(remote).is_some_and(|(rv6, _, rquic)| rquic == quic && (v6.is_none() || rv6 == v6))
        })
    };
    // A bootstrap connected over any of its addresses needs nothing more: one connection each (#4).
    let unconnected: Vec<(PeerId, Multiaddr)> = state
        .bootstrap_peers
        .iter()
        .filter(|(peer, _)| !state.bootstrap_peers.iter().any(|(p, a)| p == peer && connected(p, a)))
        .cloned()
        .collect();
    bootstrap_dial_plan(&unconnected, &state.bootstrap_first_failed, BOOTSTRAP_PREFER_V6)
}

/// Bootstrap addresses to dial now, and per bootstrap its IPv6 ones held back ([`bootstrap_dial_plan`]).
pub(crate) type BootstrapDialPlan = (Vec<(PeerId, Multiaddr)>, HashMap<PeerId, Vec<Multiaddr>>);

/// A start-up dial to a bootstrap, by its peer id: libp2p skips it when that peer is connected or
/// being dialled already, and Kademlia's own dials (which skip a peer being dialled) see it. A dial
/// from a bare address is invisible to both, so the two connected twice (27 Nov: 935 of 1,100 nodes
/// held two TCP connections to the bootstrap).
fn bootstrap_dial_opts(peer: PeerId, addr: &Multiaddr) -> libp2p::swarm::dial_opts::DialOpts {
    libp2p::swarm::dial_opts::DialOpts::peer_id(peer)
        .addresses(vec![addr.clone()])
        .condition(libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing)
        .build()
}

/// #8: the network (`ip_limits::origin_key`) of `peer`'s newest direct connection to us, if it has
/// one: an author whose address we know, so its network's ingress caps apply here.
/// When `peer`'s oldest open direct (not relayed) connection opened, and the network it comes from
/// ([`crate::ip_limits::origin_key`]): what a snapshot answer goes by.
fn direct_connection_of(state: &LoopState, peer: &PeerId) -> (Option<std::time::Instant>, Option<String>) {
    let oldest = state
        .conn_remote_addrs
        .values()
        .filter(|(p, addr, _)| p == peer && !addr.iter().any(|x| matches!(x, libp2p::multiaddr::Protocol::P2pCircuit)))
        .min_by_key(|(_, _, since)| *since);
    match oldest {
        Some((_, addr, since)) => (Some(*since), multiaddr_ip(addr).map(crate::ip_limits::origin_key)),
        None => (None, None),
    }
}

fn author_network(state: &LoopState, peer: &PeerId) -> Option<String> {
    state
        .conn_remote_addrs
        .values()
        .filter(|(p, addr, _)| p == peer && !addr.iter().any(|x| matches!(x, libp2p::multiaddr::Protocol::P2pCircuit)))
        .max_by_key(|(_, _, since)| *since)
        .and_then(|(_, addr, _)| multiaddr_ip(addr))
        .map(crate::ip_limits::origin_key)
}

/// #8: the peer ids of our configured bootstraps (`state.relays`): gossip they hand on passed their
/// ingress caps already ([`crate::ingress_caps::Origin::ViaTrusted`]).
fn trusted_forwarders(relays: &[Multiaddr]) -> std::collections::HashSet<PeerId> {
    relays
        .iter()
        .filter_map(|a| a.iter().find_map(|p| match p {
            libp2p::multiaddr::Protocol::P2p(id) => Some(id),
            _ => None,
        }))
        .collect()
}

/// #8: whether a sound gossip message by `author`, handed on by `propagation_source`, is over the
/// ingress caps: its network's gossip rate when the author is connected directly, and for its own
/// announcement the model caps, by where it came from ([`crate::ingress_caps::gossip_origin`]): a
/// new author handed on by a peer that isn't one of `bootstraps` is charged to, and counted under,
/// that forwarder's network (second adversarial review, 29 Nov). The gossip handler's own path.
fn gossip_over_ingress_caps(
    state: &mut LoopState,
    author: &PeerId,
    propagation_source: &PeerId,
    bootstraps: &std::collections::HashSet<PeerId>,
    parsed: Option<&serde_json::Value>,
    now_ms: u64,
) -> bool {
    let net = author_network(state, author);
    if let Some(n) = net.as_deref() {
        if state.ingress_caps.network_message(n, now_ms).is_err() {
            return true;
        }
    }
    let Some(v) = parsed.filter(|v| {
        v.get("type").and_then(|t| t.as_str()) == Some(PROVIDER_ANNOUNCE_TYPE)
            && v.pointer("/record/libp2p_peer_id").and_then(|p| p.as_str()) == Some(author.to_base58().as_str())
    }) else {
        return false;
    };
    let model = v.pointer("/record/model_id").and_then(|m| m.as_str()).unwrap_or("");
    let mut forwarder_net = None;
    let origin = crate::ingress_caps::gossip_origin(net.as_deref(), propagation_source, bootstraps, &mut forwarder_net, |p| {
        author_network(state, p).unwrap_or_else(|| format!("relayed:{p}"))
    });
    match state.ingress_caps.announce(author, model, origin, now_ms) {
        Ok(()) => false,
        Err(why) => {
            debug!(%author, model, why = why.as_str(), "provider_pex: advert over the ingress caps; not listed or passed on");
            true
        }
    }
}

/// The gossip handler's ingress-caps path, as it decides the origin from `state.relays` and the
/// connections it holds (second adversarial review, 29 Nov).
#[cfg(test)]
mod gossip_ingress_tests {
    use super::*;

    fn announce(author: &PeerId) -> serde_json::Value {
        serde_json::json!({ "type": PROVIDER_ANNOUNCE_TYPE, "record": { "libp2p_peer_id": author.to_base58(), "model_id": "m" } })
    }

    #[test]
    fn our_bootstraps_forwards_are_trusted_and_anyone_elses_charged_by_the_forwarders_network() {
        let mut state = LoopState::new();
        let boot = PeerId::random();
        state.relays = vec![format!("/ip4/198.51.100.1/tcp/4001/p2p/{boot}").parse().unwrap()];
        let bootstraps = trusted_forwarders(&state.relays);
        let now = 1_800_000_000_000;
        for _ in 0..200 {
            let a = PeerId::random();
            assert!(!gossip_over_ingress_caps(&mut state, &a, &boot, &bootstraps, Some(&announce(&a)), now), "handed on by a bootstrap");
        }
        // Two forwarders connected from one address share its bucket.
        let (f1, f2) = (PeerId::random(), PeerId::random());
        let at = std::time::Instant::now();
        state.conn_remote_addrs.insert(libp2p::swarm::ConnectionId::new_unchecked(1), (f1, "/ip4/203.0.113.5/tcp/1".parse().unwrap(), at));
        state.conn_remote_addrs.insert(libp2p::swarm::ConnectionId::new_unchecked(2), (f2, "/ip4/203.0.113.5/tcp/2".parse().unwrap(), at));
        let per_forwarder = crate::ingress_caps::UNTRUSTED_NEW_PER_FORWARDER_BURST as usize;
        let mut passed = 0;
        for i in 0..2 * per_forwarder {
            let a = PeerId::random();
            let via = if i % 2 == 0 { &f1 } else { &f2 };
            passed += !gossip_over_ingress_caps(&mut state, &a, via, &bootstraps, Some(&announce(&a)), now) as usize;
        }
        assert_eq!(passed, per_forwarder);
        // One reached through a relay has a bucket of its own; an author connected directly is
        // counted under its own network instead.
        let a = PeerId::random();
        assert!(!gossip_over_ingress_caps(&mut state, &a, &PeerId::random(), &bootstraps, Some(&announce(&a)), now));
        let direct = PeerId::random();
        state.conn_remote_addrs.insert(libp2p::swarm::ConnectionId::new_unchecked(3), (direct, "/ip4/192.0.2.9/tcp/1".parse().unwrap(), at));
        assert!(!gossip_over_ingress_caps(&mut state, &direct, &f1, &bootstraps, Some(&announce(&direct)), now), "its own network's bucket");
    }
}

/// #4 (bootstrap scaling plan, phase 1): which of the bootstraps' addresses to dial now, and which to
/// hold back. The built-in list gives each bootstrap an IPv4 and an IPv6 address, and a node used to
/// connect over both: two connections on every bootstrap for every user (41 MB more per bootstrap at
/// 577 users, load run 31 Oct). Now each bootstrap is dialled over one family: IPv4 (or a name that
/// resolves to either), or IPv6 first when `prefer_v6` (off: [`BOOTSTRAP_PREFER_V6`]). The other family's addresses are held back, per bootstrap, for the caller
/// to dial if the first fails or doesn't connect soon ([`BOOTSTRAP_FALLBACK_AFTER`]); a bootstrap
/// whose first choice already failed on this network (`first_failed`) is dialled over the other.
pub(crate) fn bootstrap_dial_plan(
    peers: &[(PeerId, Multiaddr)],
    first_failed: &std::collections::HashSet<PeerId>,
    prefer_v6: bool,
) -> BootstrapDialPlan {
    let is_v6 = |a: &Multiaddr| matches!(dial_transport(a), Some((Some(true), _, _)));
    let mut now = Vec::new();
    let mut held: HashMap<PeerId, Vec<Multiaddr>> = HashMap::new();
    for (peer, addr) in peers {
        let has_v6 = peers.iter().any(|(p, a)| p == peer && is_v6(a));
        let has_other = peers.iter().any(|(p, a)| p == peer && !is_v6(a));
        // The family dialled first: IPv6 when preferred and listed, else the other.
        let first_v6 = if has_v6 && has_other { prefer_v6 } else { has_v6 };
        // Its first choice failed here: the other family, until the next rebootstrap.
        let dial_v6 = if has_v6 && has_other && first_failed.contains(peer) { !first_v6 } else { first_v6 };
        if is_v6(addr) == dial_v6 {
            now.push((*peer, addr.clone()));
        } else if !first_failed.contains(peer) {
            held.entry(*peer).or_default().push(addr.clone());
        }
    }
    (now, held)
}

/// Whether a bootstrap is dialled over IPv6 first (where the host has it). No: a node learns that an
/// address family is reachable only over a connection in it (the bootstrap sees the address it comes
/// from, AutoNAT dials it back), so with its one bootstrap connection over IPv6 a provider's IPv4
/// addresses were never confirmed and it advertised relay addresses only. Load test 28 Nov, 1,100
/// users: 22% of requests failed against 1.5% IPv4-first, relayed circuits 3,630 against ~1,160, and
/// about half of users have no IPv6 to reach such a provider by. IPv4 first covers both families: the
/// bootstrap confirms IPv4, and a provider's IPv6 QUIC dial to its relay covers IPv6 (P1).
pub(crate) const BOOTSTRAP_PREFER_V6: bool = false;

/// How long a start-up dial to a bootstrap's first-choice family gets before its other family is
/// dialled as well (as "Happy Eyeballs" does, RFC 8305): a host can have an IPv6 route that doesn't
/// work. If both connect, the later connection is closed (`bootstrap_dial_ids`).
const BOOTSTRAP_FALLBACK_AFTER: std::time::Duration = std::time::Duration::from_millis(250);

/// Start `peer`'s fallback clock as its first-choice dial goes out (not when the plan is made: a
/// node behind NAT holds its start-up TCP dials up to [`STARTUP_DIAL_WAIT`], and its fallback then
/// went first; local test 27 Nov).
fn arm_bootstrap_fallback(state: &mut LoopState, peer: PeerId) {
    if state.bootstrap_fallback.contains_key(&peer) {
        state.bootstrap_fallback_at.entry(peer).or_insert_with(|| std::time::Instant::now() + BOOTSTRAP_FALLBACK_AFTER);
    }
}

/// Dial the held-back family of each bootstrap not connected [`BOOTSTRAP_FALLBACK_AFTER`] after its
/// first-choice dial (driven by the 250 ms relay retry tick, so within half a second).
fn drive_bootstrap_fallbacks(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if state.bootstrap_fallback_at.is_empty() {
        return;
    }
    let now = std::time::Instant::now();
    let due: Vec<PeerId> = state.bootstrap_fallback_at.iter().filter(|(_, at)| now >= **at).map(|(p, _)| *p).collect();
    for pid in due {
        state.bootstrap_fallback_at.remove(&pid);
        if swarm.is_connected(&pid) {
            state.bootstrap_fallback.remove(&pid);
            continue;
        }
        dial_bootstrap_fallback(swarm, state, pid, "no connection yet");
    }
}

/// Dial `pid`'s held-back family (see [`bootstrap_dial_plan`]), alongside a first-choice dial
/// still under way (`PeerCondition::Disconnected`).
fn dial_bootstrap_fallback(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, pid: PeerId, why: &str) {
    let Some(addrs) = state.bootstrap_fallback.remove(&pid) else { return };
    state.bootstrap_fallback_at.remove(&pid);
    let addrs: Vec<Multiaddr> = addrs
        .into_iter()
        .filter(|a| state.ipv6_capable || !matches!(dial_transport(a), Some((Some(true), _, _))))
        .collect();
    if addrs.is_empty() {
        return;
    }
    for a in &addrs {
        swarm.behaviour_mut().kademlia.add_address(&pid, a.clone());
    }
    info!(%pid, ?addrs, why, "bootstrap_dial: dialing its other address family");
    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(pid)
        .addresses(addrs)
        .condition(libp2p::swarm::dial_opts::PeerCondition::Disconnected)
        .build();
    if let Err(e) = dial_bootstrap_marked(swarm, state, opts) {
        debug!(%pid, %e, "bootstrap_dial: other family not dialled");
    }
}

/// Phase 3: how many bootstraps this node holds: its home, or for a sharing node as many as it
/// reserves relays on (the nearest, home first).
fn hold_count(state: &LoopState) -> usize {
    if state.reserving {
        reserve_target(state)
    } else {
        1
    }
}

/// Phase 3: the bootstraps this node holds now ([`crate::bootstrap_hold::BootstrapHold::held`]):
/// the home, and for a sharing node the relays it has reservations on, then the nearest.
fn held_bootstraps(state: &LoopState, now: std::time::Instant) -> Vec<PeerId> {
    let reserved: Vec<PeerId> = state.relay_listeners.values().copied().collect();
    state.hold.held(hold_count(state), &reserved, now)
}

/// Phase 3, option B (23 Dec 2026): tell the hold which bootstraps a sharing node holds or asks for a
/// relay reservation on (none for a node that doesn't share), and how many it holds, before it decides
/// a move: a home with a reservation stays on the bootstraps reserved on ([`crate::bootstrap_hold::BootstrapHold::set_reserved`]).
fn sync_hold_reserved(state: &mut LoopState) {
    let reserved: Vec<PeerId> = if state.reserving { state.relay_listeners.values().copied().collect() } else { Vec::new() };
    let target = hold_count(state);
    state.hold.set_reserved(&reserved, target);
}

/// Phase 3: the bootstraps in the order the node prefers them: the home, then the rest of this
/// race's ranking, then the configured order. Without the rule, the configured order.
fn hold_order(state: &LoopState) -> Vec<PeerId> {
    let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
    if !state.hold.enabled {
        return configured;
    }
    let mut order: Vec<PeerId> = state.hold.home().into_iter().collect();
    for b in state.hold.ranked().into_iter().chain(configured) {
        if !order.contains(&b) {
            order.push(b);
        }
    }
    order
}

/// Phase 3: the bootstraps waking from idle reconnects to (the held ones; the next home when there
/// is none), or `None` when the rule is off or no bootstrap has connected yet (then every one, a race).
fn hold_wake_set(state: &LoopState) -> Option<Vec<PeerId>> {
    if !state.hold.enabled || state.hold.ranked().is_empty() {
        return None;
    }
    let now = std::time::Instant::now();
    let mut keep = held_bootstraps(state, now);
    if keep.is_empty() {
        let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
        keep.extend(state.hold.next_home(&configured, now, |_| false));
    }
    Some(keep)
}

/// Phase 3: whether this node still uses its connection to bootstrap `b`: a relay reservation on
/// it (held or requested), a relayed connection of ours through it, a catalogue pull or registry
/// query to it, or a request of ours to it.
fn bootstrap_needed(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, b: &PeerId) -> bool {
    relay_has_listener(state, *b)
        || state.relay_listeners.values().any(|r| r == b)
        || state.relayed_via.values().any(|r| r == b)
        || state.pull.as_ref().is_some_and(|p| p.bootstrap == *b)
        || state.pending_catalogue.values().any(|p| p == b)
        || state.pending_registry.keys().any(|id| swarm.behaviour().registry_query.is_pending_outbound(b, id))
        || state.swarm_net.pending_to(swarm.behaviour(), b)
        || state.app_peers.wanted(b)
}

/// How often extra bootstrap connections are looked for, and a sharing node short of its relays
/// dials the next nearest.
const HOLD_SWEEP_EVERY: std::time::Duration = std::time::Duration::from_secs(5);
const HOLD_RELAY_DIAL_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// Phase 3, on the 250 ms tick: move to the next bootstrap when the home is lost (after its jitter);
/// a sharing node short of relays dials the next nearest bootstrap; every [`HOLD_SWEEP_EVERY`],
/// close the connections to bootstraps that aren't held or needed ([`bootstrap_needed`]) once
/// they've had their [`crate::bootstrap_hold::EXTRA_HOLD`]. Nothing while idle (its connections are
/// closed on purpose) or with the rule off.
fn drive_bootstrap_hold(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if !state.hold.enabled || state.idle_gate.is_idle() {
        state.hold_home_missing = None;
        return;
    }
    let now = std::time::Instant::now();
    let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
    sync_hold_reserved(state);
    // A home with no connection and no dial to it for a few seconds (its connection ended in a way
    // not counted as losing it, an idle timeout say): move on, to it again if it is still nearest.
    match state.hold.home() {
        Some(h) if !live_connected(swarm, state, &h) && !state.dials_in_flight.contains_key(&h) => {
            let since = *state.hold_home_missing.get_or_insert(now);
            if now.duration_since(since) >= crate::bootstrap_hold::HOME_MISSING_FOR {
                state.hold_home_missing = None;
                info!(%h, "phase 3: home bootstrap not connected; moving on");
                state.hold.home_missing(now);
            }
        }
        _ => state.hold_home_missing = None,
    }
    state.hold.note_holding(now);
    // Move to the next home.
    if state.hold.home().is_none()
        && state.hold.moving_to.is_none()
        && state.hold.failover_at.is_some_and(|at| now >= at)
    {
        state.hold.failover_at = None;
        let connected: Vec<PeerId> = configured.iter().copied().filter(|b| live_connected(swarm, state, b)).collect();
        let next = state.hold.plan_move(&configured, now, |b| connected.contains(b));
        if let Some(b) = next {
            if live_connected(swarm, state, &b) {
                if state.hold.connected(b, now) {
                    info!(%b, "phase 3: home bootstrap (already connected)");
                    if let Some(path) = state.home_file.clone() {
                        crate::bootstrap_hold::save_home(&path, &b, now_unix_ms() / 1000);
                    }
                }
            } else {
                info!(%b, "phase 3: dialing the next bootstrap");
                state.hold.moving_to = Some(b);
                dial_held_bootstrap(swarm, state, b);
            }
        }
    }
    // A sharing node keeps its relays on the nearest bootstraps: short of them, dial the next.
    if state.reserving
        && state.hold.home().is_some()
        && relays_reserved_on(state) < reserve_target(state)
        && state.hold_relay_dial_at.is_none_or(|t| now.duration_since(t) >= HOLD_RELAY_DIAL_EVERY)
    {
        let next = hold_order(state)
            .into_iter()
            .find(|b| !live_connected(swarm, state, b) && !state.hold.avoided(b, now) && crate::relay::relay_peer_ids(&state.relays).contains(b));
        if let Some(b) = next {
            state.hold_relay_dial_at = Some(now);
            debug!(%b, "phase 3: short of relays; dialing the next nearest bootstrap");
            dial_held_bootstrap(swarm, state, b);
        }
    }
    drive_remeasure(swarm, state, now, &configured);
    // Close the extras.
    if state.hold_swept_at.is_some_and(|t| now.duration_since(t) < HOLD_SWEEP_EVERY) {
        return;
    }
    state.hold_swept_at = Some(now);
    let up: Vec<(PeerId, std::time::Instant)> = state
        .bootstrap_up_since
        .iter()
        .filter(|(b, _)| live_connected(swarm, state, b))
        .map(|(b, t)| (*b, *t))
        .collect();
    let held = held_bootstraps(state, now);
    let extras = state.hold.extras_to_close(&up, &held, |b| bootstrap_needed(swarm, state, b), now);
    for b in extras {
        let ids: Vec<libp2p::swarm::ConnectionId> = state
            .conn_remote_addrs
            .iter()
            .filter(|(id, (p, ..))| *p == b && !state.idle_closed.contains(id))
            .map(|(id, _)| *id)
            .collect();
        debug!(%b, n = ids.len(), "phase 3: closing a bootstrap connection this node doesn't hold");
        for id in ids {
            state.idle_closed.insert(id);
            swarm.close_connection(id);
        }
    }
}

/// Phase 3: a new race for the nearest bootstrap (start-up, a network change). The race dialled
/// every bootstrap, so it is a re-measure's probe already: [`crate::bootstrap_hold::REMEASURE_SETTLE`]
/// on, [`drive_remeasure`] reads the first pings (no dials) and the in-region choice is made from
/// round trips, as every later re-measure makes it (review 7 Dec, A1: start-up judged it from connect
/// times, and the re-measure moved the node after every start). The next scheduled re-measure is a
/// first one again.
fn new_hold_race(state: &mut LoopState, now: std::time::Instant, still_connected: &[PeerId]) {
    state.hold.start_epoch(now, still_connected);
    state.hold_remeasure_at = None;
    state.hold_remeasure_probe = Some(now);
}

/// Phase 3 re-measure (7 Dec 2026): now and then ([`crate::bootstrap_hold::remeasure_delay`]), with
/// a home and no move under way, dial the bootstraps not connected (as a sharing node's next relay is
/// dialled), and [`crate::bootstrap_hold::REMEASURE_SETTLE`] later read the ping round trip to each
/// one connected; [`crate::bootstrap_hold::BootstrapHold::remeasured`] decides whether to move. The
/// connections it opened close as extras ([`crate::bootstrap_hold::EXTRA_HOLD`]) like any other.
fn drive_remeasure(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    now: std::time::Instant,
    configured: &[PeerId],
) {
    if state.hold.home().is_none() || state.hold.moving_to.is_some() {
        return;
    }
    let at = *state.hold_remeasure_at.get_or_insert_with(|| now + crate::bootstrap_hold::remeasure_delay(true));
    match state.hold_remeasure_probe {
        None if now >= at => {
            state.hold_remeasure_probe = Some(now);
            // Work item E: a re-measure is a new epoch (the UDP verdict gets one companion refresh).
            if let Some(r) = state.router.as_mut() {
                r.new_epoch();
            }
            let to_dial: Vec<PeerId> =
                configured.iter().copied().filter(|b| !live_connected(swarm, state, b) && !state.hold.avoided(b, now)).collect();
            debug!(n = to_dial.len(), "phase 3: re-measuring the bootstraps");
            for b in to_dial {
                dial_held_bootstrap(swarm, state, b);
            }
        }
        Some(started) if now.saturating_duration_since(started) >= crate::bootstrap_hold::REMEASURE_SETTLE => {
            state.hold_remeasure_probe = None;
            // A scheduled re-measure sets the next some hours on; the race's read ([`new_hold_race`])
            // leaves the first one where it is.
            if at <= started {
                state.hold_remeasure_at = Some(now + crate::bootstrap_hold::remeasure_delay(false));
            }
            let rtts: Vec<(PeerId, std::time::Duration)> = configured
                .iter()
                .filter(|b| live_connected(swarm, state, b))
                .filter_map(|b| Some((*b, state.peer_rtts.get(&b.to_base58())?)))
                .collect();
            let from = state.hold.home();
            if let Some(b) = state.hold.remeasured(&rtts, now) {
                info!(%b, ?from, "phase 3: re-measure: moving home to a nearer bootstrap or back to this node's pick");
                state.clock_skew.check_soon(now);
                if let Some(path) = state.home_file.clone() {
                    crate::bootstrap_hold::save_home(&path, &b, now_unix_ms() / 1000);
                }
            } else {
                debug!(measured = rtts.len(), "phase 3: re-measure: staying");
            }
        }
        _ => {}
    }
}

/// Phase 3: dial bootstrap `b` over one address family (the other held back, as at start-up), every
/// address of that family in one dial (review 1 Dec: one dial per address, each refused at once as
/// "already dialling" but the first, passed the bootstrap over). Its failure passes it over
/// ([`crate::bootstrap_hold::BootstrapHold::dialing`]); a dial already under way to it (Kademlia's,
/// waking's) is no failure.
fn dial_held_bootstrap(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, b: PeerId) {
    let mine: Vec<(PeerId, Multiaddr)> = state.bootstrap_peers.iter().filter(|(p, _)| *p == b).cloned().collect();
    let (now_dials, held) = bootstrap_dial_plan(&mine, &state.bootstrap_first_failed, BOOTSTRAP_PREFER_V6);
    for (p, addrs) in held {
        state.bootstrap_fallback.insert(p, addrs);
    }
    let addrs: Vec<Multiaddr> = now_dials.into_iter().map(|(_, a)| a).collect();
    if addrs.is_empty() {
        return;
    }
    state.hold.dialing(b);
    arm_bootstrap_fallback(state, b);
    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(b)
        .addresses(addrs)
        .condition(redial_condition(state, &b))
        .build();
    match dial_bootstrap_marked(swarm, state, opts) {
        Ok(()) => {}
        Err(libp2p::swarm::DialError::DialPeerConditionFalse(_)) => {
            debug!(%b, "phase 3: a dial to it is under way already");
        }
        Err(e) => {
            debug!(%b, %e, "phase 3: bootstrap dial not started");
            state.hold.dial_failed(b, std::time::Instant::now());
        }
    }
}

/// Phase 3: the bootstraps connected over the network this node is on now (a connection made after
/// it last lost an interface address, not being closed): what a rebuild keeps in the ranking.
fn fresh_bootstrap_connections(state: &LoopState) -> Vec<PeerId> {
    let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
    configured
        .into_iter()
        .filter(|b| {
            state.conn_remote_addrs.iter().any(|(id, (p, _, since))| {
                p == b && !state.idle_closed.contains(id) && state.last_addr_loss.is_none_or(|lost| *since > lost)
            })
        })
        .collect()
}

/// A registry reply from `peer` carried its clock: compare, if `peer` is one of this node's own
/// bootstraps (another's time is never taken), and say so when the state changes.
fn note_server_time(state: &mut LoopState, peer: PeerId, server_ms: u64) {
    if !state.bootstrap_peers.iter().any(|(b, _)| *b == peer) {
        return;
    }
    // One bootstrap's clock, the home's when there is one: two bootstraps a few minutes apart made
    // the state flip with every pull that went to the other (review 1 Dec).
    if state.hold.home().is_some_and(|h| h != peer) {
        return;
    }
    use crate::clock_skew::SkewState;
    let Some(before) = state.clock_skew.observe(now_unix_ms(), server_ms) else { return };
    let skew = state.clock_skew.skew_ms.unwrap_or(0);
    let what = crate::clock_skew::describe(skew);
    match state.clock_skew.state {
        SkewState::Error => error!(%peer, skew_ms = skew, "clock: {what}: provider records this node and other nodes exchange are refused (each refuses records dated more than 5 min ahead of its clock), so it finds fewer providers or none, and as a provider it isn't listed; set the system clock right (NTP)"),
        SkewState::Warn => warn!(%peer, skew_ms = skew, "clock: {what}: set the system clock right (NTP) before it drifts far enough (5 min) for provider records to be refused"),
        SkewState::Ok if before != SkewState::Unknown => info!(%peer, skew_ms = skew, "clock: back within 2 min of the bootstrap's"),
        _ => debug!(%peer, skew_ms = skew, "clock: within 2 min of the bootstrap's"),
    }
}

/// The clock check: soon after a home bootstrap connects, then hourly, a lookup of nothing (one
/// line each way) to the home, whose reply carries its time. Not while idle: the model-list pulls an
/// idle consumer makes carry the time already, and a check mustn't wake it. Skipped while no
/// bootstrap is connected (the next connection asks for one).
fn drive_clock_check(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if state.idle_gate.is_idle() {
        return;
    }
    if !hold_order(state).iter().any(|b| live_connected(swarm, state, b)) {
        return;
    }
    if !state.clock_skew.take_due(std::time::Instant::now()) {
        return;
    }
    let (tx, _rx) = oneshot::channel();
    handle_query_registry(swarm, "", tx, state);
}

/// Phase 4 note 1: no bootstrap gave the model list (`pull_gave_up`): ask up to
/// [`crate::peer_snapshot::ASK_PEERS`] of the peers this node is connected to (not its bootstraps)
/// for the provider records they know. Not while idle (no connections to ask over).
fn drive_snapshot(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if !std::mem::take(&mut state.snapshot_due) || state.idle_gate.is_idle() {
        return;
    }
    use rand::seq::SliceRandom;
    let bootstraps = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
    let mut peers: Vec<PeerId> = swarm.connected_peers().copied().filter(|p| !bootstraps.contains(p)).collect();
    peers.shuffle(&mut rand::thread_rng());
    // Better peers first (review 2 Dec): a DHT server in our routing table (reachable, there a while),
    // then a peer we use for requests; a fresh connection from anyone last.
    let routed: std::collections::HashSet<PeerId> = swarm
        .behaviour_mut()
        .kademlia
        .kbuckets()
        .flat_map(|b| b.iter().map(|e| *e.node.key.preimage()).collect::<Vec<_>>())
        .collect();
    peers.sort_by_key(|p| std::cmp::Reverse((routed.contains(p) as u8) * 2 + state.app_peers.wanted(p) as u8));
    for p in peers.into_iter().take(crate::peer_snapshot::ASK_PEERS) {
        ask_for_snapshot(swarm, state, p, None, 1);
    }
}

/// Ask `peer` for snapshot page number `pages` (after `after`).
fn ask_for_snapshot(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    after: Option<crate::registry_proto::SyncCursor>,
    pages: usize,
) {
    let q = RegistryQuery { sync: Some(crate::registry_proto::SyncQuery { after: after.clone() }), ..Default::default() };
    let id = swarm.behaviour_mut().registry_query.send_request(&peer, q);
    state.pending_snapshots.insert(id, (peer, pages, after));
    debug!(%peer, pages, "snapshot: asking a peer");
}

/// A peer's snapshot page: each record verified (signature, content, signed within the age limit)
/// and held as unconfirmed unless this node knows it already; then the next page, up to
/// [`crate::peer_snapshot::MAX_PAGES`].
fn snapshot_arrived(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    pages: usize,
    after: Option<crate::registry_proto::SyncCursor>,
    page: Option<crate::registry_proto::SyncPage>,
) {
    let Some(page) = page else {
        debug!(%peer, "snapshot: the peer didn't answer with one");
        return;
    };
    if !crate::peer_snapshot::page_is_sound(&page, after.as_ref()) {
        debug!(%peer, n = page.items.len(), "snapshot: an unsound page (too long, or a cursor going back); dropped");
        return;
    }
    let now_ms = now_unix_ms();
    // The network the peer is on, not its peer id (review 2 Dec): identities cost nothing.
    let source = author_network(state, &peer).unwrap_or_else(|| format!("relayed:{peer}"));
    let (mut held, mut refused) = (0usize, 0usize);
    for item in page.items {
        let r = item.record;
        let ok = r.libp2p_peer_id != state.local_libp2p
            && dht::verify_peer_record(&r).is_ok()
            && dht::check_record_content(&r).is_ok()
            && dht::check_record_age(&r, now_ms).is_ok();
        if !ok {
            refused += 1;
            continue;
        }
        if state.known_peers.contains_key(&known_peer_key(&r)) {
            continue;
        }
        if state.unconfirmed.insert(r, &source) {
            held += 1;
        }
    }
    debug!(%peer, held, refused, unconfirmed = state.unconfirmed.len(), "snapshot: page read");
    if let Some(after) = page.next {
        if pages < crate::peer_snapshot::MAX_PAGES {
            ask_for_snapshot(swarm, state, peer, Some(after), pages + 1);
        }
    }
}

fn start_kad_bootstrap(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>) {
    if let Err(e) = swarm.behaviour_mut().kademlia.bootstrap() {
        warn!("kademlia bootstrap failed (no peers yet?): {e}");
    }
}

/// P2: how long startup waits for a TCP listen address to dial the bootstraps from before dialling
/// from a new port instead. The listen addresses usually come up within milliseconds.
const STARTUP_DIAL_WAIT: std::time::Duration = std::time::Duration::from_secs(2);

/// P2: the startup bootstrap dials that can go now that TCP listen address `listen` is up: TCP
/// dials to the same IP family (any family for a DNS name) and the same loopback-ness, which
/// libp2p-tcp makes from `listen`'s port. libp2p-tcp starts reusing a wildcard listener's port
/// only once it reports the address, so a TCP dial made before that leaves from an ephemeral port
/// and the bootstraps see us there: DCUtR then offers peers that address, which nothing listens
/// on (diagnosis 2026-10-29). QUIC dials bind the listen socket at once and never wait.
/// Returns the dials that can go; `pending` keeps the rest.
fn startup_dials_ready(pending: &mut Vec<(PeerId, Multiaddr)>, listen: &Multiaddr) -> Vec<(PeerId, Multiaddr)> {
    let Some((Some(lv6), lloop, false)) = dial_transport(listen) else { return Vec::new() };
    let (ready, rest): (Vec<_>, Vec<_>) = pending.drain(..).partition(|(_, addr)| {
        matches!(dial_transport(addr), Some((v6, loopback, false)) if v6.map_or(true, |v6| v6 == lv6) && loopback == lloop)
    });
    *pending = rest;
    ready
}

/// Rebuild connectivity under the *same* pinned identity — the network changed
/// (roam / wake / interface up-down), so the routing table, bootstrap
/// connections and relay reservations are stale. Idempotent and cheap.
///
/// (A) re-establish connectivity: re-seed Kademlia, re-dial every bootstrap peer
/// **including the relays** (the `non_relay_bootstrap` startup retry deliberately
/// skips relays, so nothing else re-dials a relay whose connection died on a
/// roam), and re-request any relay reservation we no longer hold. Clears the
/// hole-punch / reversal back-off so a fresh network gets fresh punch attempts.
/// (B) signal the provider: bump `net_generation` so it re-announces its record
/// with the new addresses (same PeerId, new relay path).
fn rebootstrap(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    reason: &str,
) {
    state.rebootstrap_count += 1;
    state.last_rebootstrap = Some(tokio::time::Instant::now());
    // Work item D (owner, 20 Dec): a network change ends a short retry or a give-up of the home restore.
    if let Some(r) = state.tcp_home.as_mut() {
        r.network_changed();
    }
    // Q3a: and every bootstrap dial's mark.
    state.bootstrap_dial_marks.clear();
    // Work item F (router gate's finding, 21 Dec): this device's IPv6 addresses read again at once; the
    // deprecation latch is kept for those still present (never cleared).
    if crate::ipv6_announce::switched_on() {
        crate::ipv6_announce::network_changed();
    }
    // Work item E: a new network, the router kind measured again (C's network change below ends its
    // stops already).
    let router_now = retry_now(state);
    if let Some(c) = state.router.as_mut().and_then(|r| r.network_change(router_now)) {
        router_verdict_line(state, &c);
    }
    // Work item C, trigger 4: rounds under way are abandoned (not counted), and every procedure with a
    // relayed connection in use starts again at round 1.
    if state.retry.is_some() {
        let now = retry_now(state);
        let (inflight, inbound, app) = (&state.proxy_inflight, &state.inbound_proxy_channels, &state.app_peers);
        let pending = |p: &PeerId| retry_pending_with(inflight, inbound, app, p);
        let actions = state.retry.as_mut().map(|r| r.network_change(now, &pending)).unwrap_or_default();
        run_retry(swarm, state, actions);
    }
    // Phase 3: a new network, a new race for the nearest bootstrap (bootstraps that couldn't be
    // dialled on the old one get a fresh chance; `start_epoch`). The ones still connected on this
    // network keep their places, the home among them.
    let still = fresh_bootstrap_connections(state);
    new_hold_race(state, std::time::Instant::now(), &still);
    // And the other back-offs earned on the old network (review 1 Dec): relays that refused us
    // (`RELAY_AVOID`, 5 min), and the model-list pull's failure back-off (up to 5 min): pulled again
    // within a few seconds (spread, so a whole office roaming together doesn't pull at once).
    state.relay_avoid.clear();
    state.pull_failures = 0;
    if state.pull.is_none() {
        let soon = std::time::Instant::now() + std::time::Duration::from_millis(1000 + rand::random::<u64>() % 4000);
        state.next_pull_at = state.next_pull_at.min(soon);
    }
    info!(
        reason,
        count = state.rebootstrap_count,
        "rebootstrap: rebuilding connectivity (network change)"
    );

    // Re-seed Kademlia from the bootstrap peers.
    if let Err(e) = swarm.behaviour_mut().kademlia.bootstrap() {
        debug!(%e, "rebootstrap: kademlia.bootstrap deferred (no peers yet)");
    }

    // Re-dial the bootstrap peers (relays included) to re-establish the direct links a roam/wake
    // tore down, skipping those still connected (P2, see `bootstrap_redials`). On a new network
    // IPv4 may work again where it failed before (#4).
    state.bootstrap_first_failed.clear();
    let (redials, fallback) = bootstrap_redials(state);
    state.bootstrap_fallback_at.clear();
    state.bootstrap_fallback = fallback;
    for (peer_id, _) in &redials {
        arm_bootstrap_fallback(state, *peer_id);
    }
    for (peer_id, addr) in redials {
        let dial_addr = addr.clone().with(libp2p::multiaddr::Protocol::P2p(peer_id));
        if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, dial_addr.clone()) {
            debug!(%peer_id, %dial_addr, %e, "rebootstrap: bootstrap re-dial failed");
        }
    }

    // Re-request only the relay reservations we don't hold or request already: reserving on a
    // relay we have a listener on would leak a duplicate (F6). (This used to compare against the
    // circuits we hold, which end in our own peer id, so it never matched and re-requested every
    // relay.)
    reserve_on_relays(swarm, state, "rebootstrap");

    // #43-W1: a new network is a fresh chance to hole-punch — clear the QUIC-v6
    // punch and reversal back-off so shelved peers get re-attempted.
    state.quic_holepunch_attempts.clear();
    state.reversal_attempts.clear();
    // P1: and to have our new IPv6 QUIC address seen by a relay.
    state.relay_v6_quic_dialled.clear();

    // H (F-9): re-probe IPv6 capability on every rebootstrap (roam/wake). It was previously
    // evaluated only once at startup, so a node that booted on a v4-only link and roamed onto
    // a v6-capable one would forgo the v6-first path (and the mirror case would keep dialing
    // unreachable v6 relays) for the rest of the process lifetime. The probe is traffic-free.
    let was_v6 = state.ipv6_capable;
    state.ipv6_capable = probe_ipv6_capable();
    if state.ipv6_capable != was_v6 {
        info!(
            ipv6_capable = state.ipv6_capable,
            "F-9: IPv6 capability changed on rebootstrap (re-probed)"
        );
    }

    // P1 for the reservations we kept across the change: only a circuit's `NewListenAddr` dialled
    // it, and a reservation that survives a new IPv6 address reports none, so its relay never saw
    // the new address (adversarial review 29 Nov).
    if has_global_v6_quic_listener(swarm) {
        for (relay, addr) in reservation_p1_dials(state) {
            dial_relay_v6_quic(swarm, state, relay, addr);
        }
    }

    // (B) signal the provider to re-announce (fresh relay addr, same PeerId).
    state
        .net_generation
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Run `rebootstrap` unless one ran within the cooldown. Central choke so the
/// watchdog and the reactive trigger can't double-fire a rebuild.
fn maybe_rebootstrap(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    reason: &str,
) -> bool {
    if let Some(last) = state.last_rebootstrap {
        if last.elapsed() < REBOOTSTRAP_COOLDOWN {
            debug!(reason, "rebootstrap suppressed (cooldown)");
            return false;
        }
    }
    rebootstrap(swarm, state, reason);
    true
}

/// The connectivity watchdog tick: rebuild if we've had zero connected peers for
/// longer than `DEGRADED_GRACE` (wake-from-sleep / roam catch-all), and fire any
/// due debounced reactive rebootstrap. Runs on the heal ticker.
fn drive_heal(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let now = tokio::time::Instant::now();
    // Phase 2b: an idle node has no connections on purpose; it reconnects when used. A network
    // change meanwhile isn't dropped: waking runs the full rebuild for it ([`wake`]).
    if state.idle_gate.is_idle() {
        state.degraded_since = None;
        if state.pending_rebootstrap_at.take().is_some() {
            state.net_changed_while_idle = true;
        }
        return;
    }
    // Fire a due debounced reactive rebootstrap first (a real interface change).
    if let Some(at) = state.pending_rebootstrap_at {
        if now >= at {
            state.pending_rebootstrap_at = None;
            if !maybe_rebootstrap(swarm, state, "reactive: interface change") {
                // A second change inside the cooldown (A → B → C within 30 s) still needs its
                // rebuild: run it once the cooldown ends rather than dropping it.
                if let Some(last) = state.last_rebootstrap {
                    state.pending_rebootstrap_at = Some(last + REBOOTSTRAP_COOLDOWN);
                }
            }
        }
    }
    // Connectivity watchdog: sustained 0 connected peers ⇒ rebuild.
    let connected = swarm.network_info().num_peers() > 0;
    if connected {
        state.degraded_since = None;
    } else {
        let since = *state.degraded_since.get_or_insert(now);
        if now.duration_since(since) >= DEGRADED_GRACE {
            maybe_rebootstrap(swarm, state, "watchdog: no connected peers");
            // Reset the timer so we wait a full grace window (plus the cooldown)
            // before the next watchdog-driven attempt.
            state.degraded_since = Some(now);
        }
    }
}

// ── #42 follow-up: zombie-connection liveness gating ───────────────────────
/// Consecutive proxy outbound *path* failures to one peer before its
/// connections are presumed zombies and force-closed. 2 balances the live
/// failure modes: a single timeout can be a transiently slow provider (a long
/// generation, a CGNAT blip), but two in a row on the same peer — while
/// `send_request` is free to pick any of its connections — means every path we
/// hold is suspect. The roam incident this fixes burned 6+ minutes of
/// consecutive timeouts against connections whose network the peer had left.
const ZOMBIE_FAILURE_THRESHOLD: u32 = 2;

/// Record a proxy outbound failure for `peer` and decide whether to evict its
/// connections. `dead_path` = the failure class implicates the transport path
/// (timeout / connection closed / dial failure / io) rather than the protocol
/// (an `UnsupportedProtocols` peer is alive and answering — never evict on it).
/// Returns `true` when the streak reaches [`ZOMBIE_FAILURE_THRESHOLD`]; the
/// streak resets so a re-established peer starts clean. Pure + unit-tested.
fn record_proxy_failure(
    streaks: &mut HashMap<PeerId, u32>,
    peer: PeerId,
    dead_path: bool,
) -> bool {
    if !dead_path {
        return false;
    }
    let streak = streaks.entry(peer).or_insert(0);
    *streak += 1;
    if *streak >= ZOMBIE_FAILURE_THRESHOLD {
        streaks.remove(&peer);
        true
    } else {
        false
    }
}

/// A proxy round-trip to `peer` succeeded — its current path is live, so any
/// accumulated failure streak is stale. Pure + unit-tested.
fn record_proxy_success(streaks: &mut HashMap<PeerId, u32>, peer: &PeerId) {
    streaks.remove(peer);
}


fn handle_swarm_event(
    event: SwarmEvent<OpenHydraBehaviourEvent>,
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    proxy_queue: &SharedProxyQueue,
) {
    match event {
        // ── Kademlia ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Kademlia(kad_event)) => {
            handle_kad_event(kad_event, swarm, state);
        }

        // ── AutoNAT v1 ──
        // ── AutoNAT v2 (R-DHT-11; the only AutoNAT — v1 retired) ──
        // Per-address verdict from a v2 server: `Ok` ⇒ this *specific* address is
        // reachable by an arbitrary peer (the reliable promotion signal v1 lacked;
        // also covers IPv6 explicitly). `Err` ⇒ that address is not reachable. This
        // handler also owns the two side-effects v1's `StatusChanged` used to own:
        // populating `nat_info` (surfaced via the NatStatus query) and toggling
        // `autonat_private` (which gates the R-DHT-4 UPnP re-assert).
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::AutonatV2Client(ev)) => {
            match &ev.result {
                Ok(()) if is_globally_reachable_addr(&ev.tested_addr) => {
                    info!(addr = %ev.tested_addr, server = %ev.server,
                        "R-DHT-11: AutoNAT v2 confirmed reachable → promoting to Kad server");
                    if !state.external_addrs.iter().any(|a| a == &ev.tested_addr) {
                        state.external_addrs.push(ev.tested_addr.clone());
                    }
                    state.autonat_private = false; // R-DHT-4: re-assert may resume
                    // Reachable on a direct global addr ⇒ "open". Record the
                    // verified external IP (classified by family) for the
                    // NatStatus query consumers (was v1's NatStatus::Public path).
                    state.nat_info.nat_type = "open".into();
                    state.nat_info.is_public = true;
                    if let Some(ip) = extract_ip_from_multiaddr(&ev.tested_addr) {
                        state.nat_info.external_ip = ip.clone();
                        if ip.contains(':') {
                            state.nat_info.external_ipv6 = ip;
                        } else {
                            state.nat_info.external_ipv4 = ip;
                        }
                    }
                    swarm.add_external_address(ev.tested_addr.clone());
                    own_addr_confirmed(state, &ev.tested_addr, crate::own_addrs::ObserverKind::AddressTest);
                    swarm.behaviour_mut().kademlia.set_mode(Some(kad::Mode::Server));
                    state.kad_server_mode = true;
                }
                Ok(()) => {
                    debug!(addr = %ev.tested_addr, "R-DHT-11: AutoNAT v2 OK but non-global addr; not promoting");
                }
                Err(e) => {
                    // This address is not reachable. Retract it if we'd confirmed
                    // it, and demote to client if no direct external remains.
                    debug!(addr = %ev.tested_addr, server = %ev.server, ?e,
                        "R-DHT-11: AutoNAT v2 says address not reachable");
                    if state.external_addrs.iter().any(|a| a == &ev.tested_addr) {
                        swarm.remove_external_address(&ev.tested_addr);
                        own_addr_unconfirmed(state, &ev.tested_addr);
                        state.external_addrs.retain(|a| a != &ev.tested_addr);
                        let has_direct = state
                            .external_addrs
                            .iter()
                            .any(|a| !a.to_string().contains("/p2p-circuit"));
                        if !has_direct {
                            // No verified-reachable direct address remains: we're
                            // effectively private. Demote to client, mark
                            // nat_info accordingly, and suppress the UPnP re-assert
                            // (this was v1's NatStatus::Private path — but driven
                            // by a concrete failed dial-back rather than a v1
                            // `Private` verdict that for unreachable nodes only
                            // ever timed out into `Unknown`).
                            swarm.behaviour_mut().kademlia.set_mode(Some(kad::Mode::Client));
                            state.kad_server_mode = false;
                            // "unreachable", not a router kind (20 Dec 2026): a failed dial-back is
                            // the normal case behind any home router, and the old word "symmetric"
                            // was shown as the router's type. The value goes only into this node's
                            // own status (records carry their own `nat_type`, never this one).
                            state.nat_info.nat_type = "unreachable".into();
                            state.nat_info.is_public = false;
                            state.autonat_private = true; // R-DHT-4: suppress re-assert
                        }
                    }
                }
            }
        }

        // ── Identify ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Identify(identify_event)) => {
            // Work item A: an identify answered, either way, is traffic both ways on that connection.
            if let libp2p::identify::Event::Received { connection_id, .. } | libp2p::identify::Event::Sent { connection_id, .. } = &identify_event {
                if let Some(book) = &state.own_addrs {
                    book.with(|b, now| b.two_way_traffic(*connection_id, now));
                }
            }
            // Work item D: the home answered on its restored connection.
            if let (libp2p::identify::Event::Received { connection_id, .. }, Some(r), Some(g)) = (&identify_event, state.tcp_home.as_mut(), &state.tcp_guard) {
                let ours = r.restored() == Some(*connection_id);
                r.identified(*connection_id, g.with(|_, now| now));
                // 22 Dec: with no TCP duplicate it settles at once, so a reservation riding a QUIC
                // connection beside it moves before the next heal tick (a bootstrap over its soft limit
                // sheds an unused connection after 5 s).
                if ours {
                    drive_tcp_home(swarm, state);
                }
            }
            if let libp2p::identify::Event::Received { peer_id, info, connection_id } = identify_event {
                debug!(%peer_id, protocol = %info.protocol_version, "identify received");
                // A peer we dialled because mDNS found it, that doesn't speak OpenHydra's protocol, is
                // another libp2p node on the LAN (mDNS is libp2p's shared service): drop that
                // connection and leave the peer alone for a while. Only our LAN dials: an inbound
                // connection, or a bootstrap (which doesn't serve that protocol), is never touched.
                let openhydra = info.protocols.iter().any(|p| *p == crate::proxy::PROXY_PROTOCOL);
                let same_network = crate::relay::remote_network_id(&info.agent_version) == our_network_id(state);
                if state.lan_dialer.is_lan_dial(&connection_id)
                    && !(openhydra && same_network)
                    && state.lan_dialer.foreign(&connection_id, std::time::Instant::now())
                {
                    if openhydra {
                        info!(%peer_id, net = crate::relay::remote_network_id(&info.agent_version), "LAN peer is on another OpenHydra network; dropping the connection mDNS made");
                    } else {
                        info!(%peer_id, "LAN peer isn't an OpenHydra node; dropping the connection mDNS made");
                    }
                    let _ = swarm.close_connection(connection_id);
                    return;
                }
                // A LAN peer of our network: tell it what we serve shortly, rather than at the next
                // re-announce (up to 2 minutes). Without a reachable bootstrap there's no other way
                // for it to learn (review 2026-10-29: a consumer that joined a LAN after the provider
                // waited 58 s for its first answer). Over the internet, peers find providers through
                // the DHT and the bootstraps' registry, so it's for LAN peers only.
                if openhydra && same_network {
                    state.lan_dialer.accepted(&connection_id);
                }
                // P1: the relay has seen our IPv6 QUIC address and told us; the connection has done
                // its job.
                if state.relay_v6_quic_p1.contains(&connection_id) {
                    let at = relay_v6_quic_close_when(state.relay_v6_quic_close_at.get(&connection_id).copied(), std::time::Instant::now());
                    state.relay_v6_quic_close_at.insert(connection_id, at);
                }
                if state.relay_conns.contains_key(&connection_id) {
                    if let Some(addr) = unreserved_v6_quic_dial(state, peer_id, &info.listen_addrs).filter(|_| has_global_v6_quic_listener(swarm)) {
                        dial_relay_v6_quic(swarm, state, peer_id, addr);
                    }
                    let ours = our_listen_ips(swarm);
                    if let Some(c) = state.relay_conns.get_mut(&connection_id) {
                        c.seen_as = multiaddr_ip(&info.observed_addr).map(|ip| (ip, ours.contains(&ip)));
                    }
                }
                // A LAN peer is one mDNS lists *and* that reaches us over a private address. A private
                // address alone isn't enough: inside one cloud network, a company network or a
                // carrier's NAT every peer has one, and then every new connection re-published our
                // records to the whole network, at most every 10 s each (20 Nov: ~4 times the
                // announce traffic in a 1,500-node test, which with connection churn overloaded the
                // public nodes). Over the internet and in such networks, peers find providers through
                // the DHT, the bootstraps' registry and the periodic announce.
                let on_lan = state.local_link_peers.contains_key(&peer_id) && state.lan_dialer.knows(&peer_id);
                debug!(%peer_id, openhydra, same_network, on_lan, due = ?state.lan_announce.due, "identify: LAN re-announce check");
                // Once per peer while it stays connected: identify also runs every 5 minutes and on
                // every push, and each re-announce floods the whole network (review 2026-10-29).
                if openhydra && same_network && on_lan && state.lan_announced.insert(peer_id) {
                    note_lan_subscriber(&mut state.lan_announce, std::time::Instant::now());
                }
                let local_link = state.local_link_peers.contains_key(&peer_id);
                // What a peer claims about itself is not trusted (2026-10-27 review: any peer could
                // put up to 32 addresses of its choosing, other people's machines included, into our
                // routing table and so into every DHT answer we give). The routing table only gets
                // its circuit addresses through a relay we use (the D-S5 rule signed records follow),
                // which bounds them by the relays we trust; Kademlia lists a directly reachable peer
                // itself once it has dialled it.
                // A trusted relay's own addresses: places it's known at, for the circuit check.
                if trusted_relay_pids(state).contains_peer(&peer_id) {
                    let own = relay_self_addrs(&info.listen_addrs, on_public_network(state));
                    state.relay_self_addrs.insert(peer_id, own);
                }
                let trusted = trusted_relay_pids(state);
                // Only a peer that answers DHT requests belongs in the routing table. A client-mode
                // peer (a node behind NAT reachable only through its relay) doesn't list our Kad
                // protocol; putting its circuit address in anyway made every DHT query dial it
                // through the relay and hole-punch, for an answer that never came (20 Nov: ~250 such
                // peers filled public providers' tables within minutes of a 1,500-node start, and
                // the dials were part of a connection storm that ran them out of memory).
                let serves_dht = info.protocols.iter().any(|p| *p == crate::swarm::KAD_PROTOCOL);
                if crate::kad_idle::peer_supports(&info.agent_version) {
                    state.kad_idle_peers.insert(peer_id);
                } else {
                    state.kad_idle_peers.remove(&peer_id);
                }
                if crate::kad_idle::peer_sends_idle_code(&info.agent_version) {
                    state.kad_idle_code_peers.insert(peer_id);
                } else {
                    state.kad_idle_code_peers.remove(&peer_id);
                }
                // Its relay circuits are kept for our own dials only (the address book), for every
                // peer: a DHT server is directly reachable, and its circuits in the routing table made
                // lookups dial it by relay and hand the circuits on in DHT answers (21 Nov: 23.6% of
                // Kademlia's dials had only relay addresses; the routing table refuses circuits now,
                // `swarm::kad_address_filter`). The direct-first dialler tries them only if the
                // direct addresses fail.
                for addr in identify_routing_addrs(&info.listen_addrs, &peer_id, &trusted, state.ipv6_capable) {
                    swarm.behaviour_mut().address_book.insert(peer_id, addr);
                }
                // Its direct addresses on the IP this connection really comes from are kept for our
                // own dials to this peer (a reconnect after a drop): the address book, which is never
                // put in DHT answers. (`Swarm::add_peer_address` stores nothing: 2026-10-29.) For a
                // DHT server, the globally reachable ones also go into the routing table, in place
                // of its circuits.
                let conn_addr = state.conn_remote_addrs.get(&connection_id).map(|(_, a, _)| a);
                let direct = identify_dial_addrs(&info.listen_addrs, conn_addr, local_link, state.ipv6_capable);
                for addr in kad_addrs_from_identify(serves_dht, on_public_network(state), &direct) {
                    swarm.behaviour_mut().kademlia.add_address(&peer_id, addr);
                }
                for addr in direct {
                    swarm.behaviour_mut().address_book.insert(peer_id, addr);
                }
                // R-DHT-2 (revised after the 2026-06-15 live test): do NOT confirm
                // an Identify *observed* address as external. An observed addr is
                // only what one peer claims to see; for a CGNAT/symmetric or
                // firewalled node it is not reachable by an arbitrary querier, and
                // confirming it optimistically created a black-hole server that
                // AutoNAT could not reliably tear down — a `Private` verdict for an
                // unreachable node times out into `Unknown`, so the demotion never
                // fired. libp2p still surfaces observed addrs as
                // `NewExternalAddrCandidate`s; AutoNAT v2 probes those and only a
                // positive per-address verdict promotes us (see the
                // AutonatV2Client handler).
                debug!(addr = %info.observed_addr, "identify observed addr (AutoNAT candidate; not auto-confirmed)");
                // Kept only to place this node on the app's map (the local status), never as an
                // address of ours: see `crate::observed`.
                state.observed.note(peer_id, &info.observed_addr);
                // Work item A: into the verified address book, with its connection (raw: identify's
                // translated candidates are never used for a hole punch).
                if let Some(book) = state.own_addrs.clone() {
                    let server = observation_servers(state).contains(&peer_id);
                    let kind = if server { crate::own_addrs::ObserverKind::Bootstrap } else { crate::own_addrs::ObserverKind::Peer };
                    // Where a relay can be reached from tells where the peers that come through it are.
                    if server {
                        book.with(|b, _| b.server_listen_addrs(peer_id, &info.listen_addrs));
                    }
                    let observed = test_rewritten_observation(state, peer_id, &info.observed_addr);
                    if let Err(why) = book.with(|b, now| b.observed(connection_id, peer_id, kind, &observed, now)) {
                        debug!(%peer_id, addr = %info.observed_addr, why, "address book: observation not kept");
                    }
                }
                // Work item B: a bootstrap's QUIC v4 address (the observation dial's target), and an
                // observation dial's answer (the address exchange: it closes 2 s from now, or when its punch ends).
                if state.observe.is_some() && state.bootstrap_peers.iter().any(|(b, _)| *b == peer_id) {
                    if let Some(ip) = state.conn_remote_addrs.get(&connection_id).and_then(|(_, a, _)| multiaddr_ip(a)) {
                        if let Some(a) = crate::observe_dial::target_addr(peer_id, ip, &info.listen_addrs) {
                            state.observe_targets.insert(peer_id, a);
                        }
                    }
                }
                if let (Some(book), Some(o)) = (&state.own_addrs, state.observe.as_mut()) {
                    if o.is_ours(&connection_id) {
                        o.observed(connection_id, book.with(|_, now| now));
                        info!(%peer_id, addr = %info.observed_addr, "fresh QUIC address: the bootstrap saw this node at");
                    }
                }
                // Work item E: a server's report is in the book: measure.
                if state.router.is_some() && observation_servers(state).contains(&peer_id) {
                    router_feed(swarm, state);
                }

                // Fix 2/4: cache QUIC IPv6 addresses and auto-dial for hole-punch.
                // F-9: on a host with no working IPv6, never collect (and thus
                // never auto-dial) peer QUIC v6 addrs — those dials are the
                // costly ones (QUIC handshake timeouts on unreachable v6).
                let quic_v6_addrs: Vec<Multiaddr> = if !state.ipv6_capable {
                    Vec::new()
                } else {
                    holepunch_v6_addrs(&info.listen_addrs)
                };
                // Stored for every peer, dialled only with a reason (they're the peer's own claims,
                // so dialling them for every peer that connects let anyone point us at other
                // machines, 2026-10-27 review): here, that it's a provider we know. A provider
                // dials back when a peer sends it a request (see `pursue_v6_holepunch`).
                let known_provider = {
                    let pid = peer_id.to_base58();
                    state.known_peers.values().any(|r| r.libp2p_peer_id == pid)
                };
                if store_claimed_v6_addrs(state, peer_id, &quic_v6_addrs) {
                    if known_provider {
                        pursue_v6_holepunch(swarm, state, peer_id, "identify");
                    }
                }
                // What the punch dialled, for connection reversal not to dial again.
                let quic_v6_addrs = if known_provider { quic_v6_addrs } else { Vec::new() };

                // ── Connection reversal (Tier 2) ──
                // If enabled and we hold no *direct* connection to this peer (only a
                // relay), dial the globally-routable direct addresses they advertised.
                // Our outbound dial traverses our own NAT even on symmetric CGNAT — the
                // one escape DCUtR can't provide. Safe by construction: we only dial a
                // peer we're already in an authenticated session with, only addrs libp2p
                // surfaced via Identify, only globally-routable ones, with per-peer
                // back-off. See docs/PEER_CONNECTIVITY.md.
                if state.enable_connection_reversal {
                    let has_direct = state
                        .peer_connections
                        .get(&peer_id)
                        .is_some_and(|c| c.has_direct());
                    if !has_direct {
                        let candidates = reversal_candidate_addrs(
                            &info.listen_addrs,
                            state.ipv6_capable,
                            &quic_v6_addrs,
                        );
                        if !candidates.is_empty() {
                            const MAX_REVERSAL_ATTEMPTS: u32 = 3;
                            let attempts = state.reversal_attempts.entry(peer_id).or_insert(0);
                            if *attempts < MAX_REVERSAL_ATTEMPTS {
                                *attempts += 1;
                                state.reversal_pending.insert(peer_id);
                                for addr in &candidates {
                                    use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
                                    // (Work item D: from a new port, as every plain dial to a peer.)
                                    let opts = plain_dial_port(DialOpts::peer_id(peer_id).addresses(vec![addr.clone()]).condition(PeerCondition::Always)).build();
                                    match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
                                        Ok(()) => {
                                            state.reversal_dials += 1;
                                            info!(%peer_id, %addr, "connection_reversal_dial");
                                        }
                                        Err(e) => {
                                            debug!(%peer_id, %addr, %e, "connection_reversal_dial_failed")
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // ── mDNS ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Mdns(mdns_event)) => {
            match mdns_event {
                libp2p::mdns::Event::Discovered(peers) => {
                    // Dial what mDNS finds, so peers on a LAN connect with no bootstrap reachable
                    // (review 2026-10-29: these were only logged). Not into the routing table by hand:
                    // on the public network the routing table refuses private addresses anyway (the
                    // patched libp2p-kad's filter), so none goes into a DHT answer.
                    for (peer_id, addr) in peers {
                        debug!(%peer_id, %addr, "mDNS discovered peer");
                        state.lan_dialer.discovered(peer_id, addr);
                    }
                    if state.lan_dialer.round_due(std::time::Instant::now()) {
                        drive_lan_dials(swarm, state);
                    }
                }
                // Phase 1.7: mDNS expiry — evict peers that are no longer
                // reachable on LAN.
                libp2p::mdns::Event::Expired(peers) => {
                    for (peer_id, addr) in peers {
                        info!(%peer_id, %addr, "mDNS address expired");
                        // Drop that one LAN route, not the whole peer: its other addresses (another
                        // interface, its public address, a relay) still work, and evicting the peer
                        // here dropped them too (review 2026-10-29). `known_peers` stays with the TTL
                        // reaper. Not from the routing table while connected: Kademlia drops a peer
                        // with its last address, and a missed mDNS refresh (common on WiFi) would
                        // drop a live one.
                        state.lan_dialer.expired(&peer_id, &addr);
                        swarm.behaviour_mut().address_book.remove(&peer_id, &addr);
                        if !swarm.is_connected(&peer_id) {
                            swarm.behaviour_mut().kademlia.remove_address(&peer_id, &addr);
                        }
                    }
                }
            }
        }

        // ── Relay Client ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::RelayClient(relay_event)) => {
            match relay_event {
                libp2p::relay::client::Event::ReservationReqAccepted {
                    relay_peer_id, renewal, ..
                } => {
                    info!(%relay_peer_id, "relay reservation accepted");
                    if !renewal && first_time(&mut state.reservation_seen, state.announced) {
                        info!(%relay_peer_id, "first relay reservation: re-announcing (the first announce went out before peers could reach us)");
                        bump_net_generation(state);
                        state.reannounced_for_reservation_at = Some(std::time::Instant::now());
                    } else if !renewal && state.announced {
                        // A reservation back after one was lost (the relay restarted, or we moved to
                        // another): that relay's registry, and the consumers reading the model list
                        // from it, learn of us soon, not at the next re-announce up to 2 minutes away
                        // (load test 29 Nov: a restarted bootstrap's registry took ~2 min to refill).
                        // Soon, not at once: a restarted relay brings all its providers back together
                        // (jitter), and one inside the 30 s window waits for its end rather than being
                        // dropped (adversarial review 29 Nov: a record naming a dead relay stayed).
                        let at = reannounce_for_reservation_when(state.reannounced_for_reservation_at, std::time::Instant::now(), rand::random::<f64>());
                        let at = state.reannounce_for_reservation_due_at.map_or(at, |t| t.min(at));
                        state.reannounce_for_reservation_due_at = Some(at);
                        debug!(%relay_peer_id, in_ms = at.saturating_duration_since(std::time::Instant::now()).as_millis() as u64, "relay reservation back: re-announce scheduled");
                    }
                }
                libp2p::relay::client::Event::OutboundCircuitEstablished {
                    relay_peer_id, ..
                } => {
                    info!(%relay_peer_id, "outbound circuit established through relay");
                }
                libp2p::relay::client::Event::InboundCircuitEstablished {
                    src_peer_id, ..
                } => {
                    info!(%src_peer_id, "inbound circuit established from peer");
                }
            }
        }

        // ── WS-F F-4: peer-relay SERVER events (only fire when peer-relay mode
        // is on; Toggle::None emits none). Mirrors the bootstrap relay's F-6
        // leech trigger: a circuit that blew its byte budget locks the source
        // peer out so the LeechRateLimiter denies its next reservations.
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::RelayServer(relay_srv_event)) => {
            note_relay_server_use(state, &relay_srv_event);
            if let libp2p::relay::Event::CircuitClosed { src_peer_id, error, .. } = &relay_srv_event {
                if error
                    .as_ref()
                    .map(|e| e.to_string().contains(crate::relay::MAX_CIRCUIT_BYTES_ERROR))
                    .unwrap_or(false)
                {
                    if let Some(table) = &state.peer_relay_leech {
                        let now = crate::relay::unix_secs_now();
                        if let Ok(mut t) = table.lock() {
                            let until = t.record_cap_out(*src_peer_id, now, crate::relay::wallclock_jitter_frac());
                            t.prune(now);
                            warn!(%src_peer_id, lockout_until = until, "peer-relay leech: circuit exceeded byte budget — locked out (F-4/F-6)");
                        }
                    }
                }
            }
            debug!(?relay_srv_event, "peer-relay server event");
        }

        // ── DCUtR ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Dcutr(dcutr_event)) => {
            let peer = dcutr_event.remote_peer_id;
            match dcutr_event.result {
                Ok(conn_id) => {
                    state.dcutr_successes += 1;
                    // G6: do NOT synthesize a direct-connection counter here. The upgraded
                    // connection (usually QUIC-v6, the preferred punch) fires its own
                    // `ConnectionEstablished`, which is the *sole* source of truth for
                    // `peer_connections` counts. A phantom `tcp_direct` with no `ConnectionId`
                    // binding was never balanced by the matching `ConnectionClosed` (that closed
                    // connection decrements `quic_direct_*`, not `tcp_direct`), so it stuck at 1
                    // forever — `has_direct()` then lied and the C-N1 relay-close sweep could
                    // tear down the peer's *only* working (relay) path. Removing the push to the
                    // never-drained `dcutr_event_queue` here also closes its unbounded growth.
                    info!(
                        %peer, ?conn_id,
                        successes = state.dcutr_successes,
                        failures = state.dcutr_failures,
                        "DCUtR: direct connection established (hole punch success)"
                    );
                }
                Err(ref e) => {
                    state.dcutr_failures += 1;
                    // Kept for a release beside the outcome line below: scripts read it.
                    warn!(
                        %peer, error = %e,
                        successes = state.dcutr_successes,
                        failures = state.dcutr_failures,
                        "DCUtR: hole punch failed, staying on relay"
                    );
                }
            }
            // Hole-punch plan, work item G (20 Dec 2026): what this side saw of the punch, on the side
            // that started it and, since the patched DCUtR reports it there too, on the side that
            // answered it: kept for the status's `punch` block, and written as one INFO line under
            // `openhydra_network::punch`, which the app's quiet log filter keeps.
            let relay = state.relayed_via.get(&dcutr_event.detail.relayed_connection).map(|p| p.to_base58());
            let mut outcome = crate::punch::outcome_from_dcutr(&dcutr_event, relay);
            // Work item A: what the address book knew of each address when it was sent.
            if let Some(book) = &state.own_addrs {
                let sent: Vec<String> = outcome.offered_here.iter().map(|a| a.to_string()).collect();
                outcome.offered_here_notes = book.with(|b, _| b.notes_for(&dcutr_event.remote_peer_id, &sent));
            }
            // Work item B: what was decided about a fresh QUIC address for this peer.
            outcome.fresh_quic = state.observe.as_ref().and_then(|o| o.note_for(&dcutr_event.remote_peer_id));
            // Work item D: when the TCP guard's ledger expects the addresses refused "in use" to be free.
            let tcp_lock = state.tcp_guard.as_ref().and_then(|g| {
                g.with(|l, now| {
                    let until = dcutr_event
                        .detail
                        .failed
                        .iter()
                        .filter(|f| f.io_kinds.iter().any(|k| matches!(k, std::io::ErrorKind::AddrInUse | std::io::ErrorKind::AddrNotAvailable)))
                        .filter_map(|f| crate::tcp_guard::tcp_socket_addr(&f.addr))
                        .filter_map(|a| l.view(a, now).lock)
                        .map(|(t, _)| t)
                        .max()?;
                    Some((until, now))
                })
            });
            outcome.tcp_lock_s = tcp_lock.map(|(until, now)| u32::try_from(until.saturating_sub(now).div_ceil(1000)).unwrap_or(u32::MAX));
            // TCP punch order (owner, 21 Dec 2026): the order this side's TCP punch dials of this punch
            // took (at once after an unanswered SYN of its own to the pair, or after the wait).
            outcome.tcp_order = state.tcp_guard.as_ref().and_then(|g| tcp_order_text(g, &outcome));
            // Work item E: this device's confirmed router verdicts (the reasons, and C's stop).
            outcome.router = state.router.as_ref().map(|r| r.facts());
            // Work item C: the procedure takes the outcome and says when (and why) it tries next.
            if state.retry.is_some() {
                let now = retry_now(state);
                let direct = matches!(outcome.ended, crate::punch::Ended::Direct);
                let in_use = crate::punch::reason_of(&outcome) == Some(crate::punch::Reason::InUse);
                let started = matches!(outcome.role, crate::punch::Role::Started);
                let cannot_form = outcome.router.is_some_and(|f| crate::router_kind::cannot_form(f, &outcome.offered_here, &outcome.offered_by_peer));
                if let Some(r) = state.retry.as_mut() {
                    let next = r.outcome_full(peer, dcutr_event.detail.relayed_connection, started, direct, in_use, tcp_lock.map(|(t, _)| t), cannot_form, now);
                    outcome.try_n = Some(next.try_n);
                    outcome.next_try_in_s = next.in_s();
                    outcome.next_try_why = Some(next.why.as_str().to_string());
                }
            }
            // Work item B (decision 8 as revised after the load run): the observation dial made for this
            // punch closes now that the punch has ended, if its 2 s after the answer have not run out.
            if state.observe.is_some() {
                let now = retry_now(state);
                if let Some(o) = state.observe.as_mut() {
                    o.punch_ended(&peer, now);
                }
                drive_observe_closes(swarm, state);
            }
            // Work item C's tests: one punch fewer for the dial-fault hook.
            #[cfg(feature = "test-hooks")]
            if let Some(f) = crate::punch_fault::registered(swarm.local_peer_id()) {
                f.punch_ended(&peer);
            }
            let entry = state.punch.record(&outcome);
            crate::punch::log_outcome(&entry);
        }

        // ── gRPC Proxy ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::GrpcProxy(proxy_event)) => {
            handle_grpc_proxy_event(proxy_event, swarm, state, proxy_queue);
        }

        // ── C7 Registry query (consumer side) ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::RegistryQuery(reg_event)) => {
            handle_registry_query_event(reg_event, swarm, state);
        }

        // ── Private swarms' protocol ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::SwarmReq(e)) => {
            swarm_ops::event(e, swarm, state);
        }

        // ── Gossipsub (PR-3 / B1) ──
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Gossipsub(gossip_event)) => {
            if let libp2p::gossipsub::Event::Message {
                propagation_source,
                message_id,
                message,
            } = gossip_event
            {
                // #7: passed on (gossipsub validates through us, `validate_messages`) only while
                // fresh enough that every node it reaches still remembers it; used here either way.
                let parsed = serde_json::from_slice::<serde_json::Value>(&message.data).ok();
                let now_ms = now_unix_ms();
                // #8 (bootstrap scaling plan): the same check a bootstrap makes (review 2026-10-30), so
                // a malformed, forged, oversized or unknown message isn't passed on by honest nodes
                // either (load test L9, 27 Nov: they forwarded junk, and five junk senders cost a
                // bootstrap 75% of a CPU through those copies). `Keep`: used here, not passed on (#7).
                let bootstraps = trusted_forwarders(&state.relays);
                // #8: and the ingress caps: models per author, and for an author connected to us
                // directly, its network's gossip rate, new authors and models (load test L5b: the
                // flood reached users through the honest nodes the flooders were connected to); for
                // a new author handed on by a peer that isn't one of our bootstraps, a node-wide
                // rate (adversarial review 29 Nov: one connection could bring announces signed by
                // thousands of fresh keys past every per-network cap). Our bootstraps applied the
                // caps themselves, and no probation here (`IngressCaps::default`): a bootstrap's is
                // the one that counts.
                // (Checked first: they cost little, and a message's author is already verified, so an
                // author over them only spends its own allowance; a flood then costs no signature
                // checks, which took a generator to 78% CPU in load test L3, 27 Nov.)
                // Order: the cheap structural check, then the rate and caps, then an announce's
                // signature. (A Reject and an Ignore both drop the message: gossipsub scoring is off,
                // see `GossipVerdict`.)
                let structure = crate::gossip_check::check_gossip_structure(&message.data, message.source, &bootstraps, now_ms);
                let sound = matches!(structure, crate::gossip_check::GossipVerdict::Accept | crate::gossip_check::GossipVerdict::Keep(_));
                let capped = match (sound, message.source) {
                    (true, Some(author)) => gossip_over_ingress_caps(state, &author, &propagation_source, &bootstraps, parsed.as_ref(), now_ms),
                    _ => false,
                };
                let verdict = if !sound {
                    structure
                } else if capped {
                    crate::gossip_check::GossipVerdict::Ignore("over the ingress caps")
                } else {
                    let known = &state.known_peers;
                    crate::gossip_check::check_gossip(&message.data, message.source, &bootstraps, now_ms, &|r: &PeerRecord| {
                        known.get(&known_peer_key(r)).is_some_and(|held| held == r)
                    })
                };
                let rejected = matches!(verdict, crate::gossip_check::GossipVerdict::Reject(_));
                // Over the caps: not passed on, and not used here either (load test L9, 27 Nov: junk
                // over the rate skipped the check and was still handled, a flood's worth of work).
                // Nor one the structure check ignored (a stale announce): `handle_provider_pex` would
                // check its signature before refusing it (adversarial review 29 Nov).
                let dropped = rejected || capped || !crate::gossip_check::usable_after_structure(structure);
                let forward = verdict == crate::gossip_check::GossipVerdict::Accept && !capped;
                // Diagnostic (target oh_gossip_types): every delivered gossip message, by type, author,
                // model and the record's own time, with its sequence number.
                if tracing::enabled!(target: "oh_gossip_types", tracing::Level::DEBUG) {
                    let p = parsed.as_ref();
                    let ty = p.and_then(|v| v.get("type")).and_then(|v| v.as_str()).unwrap_or("?");
                    let rec = p.and_then(|v| v.get("record"));
                    let model = rec.and_then(|r| r.get("model_id")).and_then(|v| v.as_str()).unwrap_or("");
                    let upd = rec.and_then(|r| r.get("updated_unix_ms")).and_then(|v| v.as_u64()).unwrap_or(0);
                    debug!(target: "oh_gossip_types", ty, source = ?message.source, model, updated_ms = upd, seqno = ?message.sequence_number, via = %propagation_source, bytes = message.data.len(), "gossip in");
                }
                let acceptance = if forward {
                    libp2p::gossipsub::MessageAcceptance::Accept
                } else if rejected {
                    libp2p::gossipsub::MessageAcceptance::Reject
                } else {
                    libp2p::gossipsub::MessageAcceptance::Ignore
                };
                // A rejected or capped message is used for nothing here either.
                let parsed = if dropped { None } else { parsed };
                let _ = swarm.behaviour_mut().gossipsub.report_message_validation_result(&message_id, &propagation_source, acceptance);
                // Phase 4.2: Fast-path eviction for PEER_DEPARTED messages.
                // Parse and evict before queuing for Python to minimize the
                // ghost peer window on clean shutdown.
                //
                // SECURITY (audit F2): only honour a departure announcement
                // when the *signed message author* is the very peer being
                // declared departed. Gossipsub runs with
                // ``MessageAuthenticity::Signed`` + ``ValidationMode::Strict``
                // (see bootstrap_bin.rs), so ``message.source`` is the
                // cryptographically-verified author. Without this check any
                // peer could broadcast forged departures for every honest peer
                // and continuously purge the whole network's routing tables
                // (discovery DoS). A peer may only announce *its own*
                // departure; genuine third-party death is handled reactively
                // by the ConnectionClosed → abort_sessions_for_peer path.
                // R-DHT-1: PROVIDER_ANNOUNCE (gossip PEX) is consumed entirely in
                // Rust — verified and cached into `known_peers` — and deliberately
                // NOT forwarded to Python. Providers re-announce on a timer, so
                // queuing every advert would crowd real PEER_DEAD /
                // REQUEST_HOLE_PUNCH events out of the bounded inbound queue. This
                // flag suppresses the queue push below for fully-handled messages.
                let mut handled_internally = false;
                if let Some(parsed) = parsed {
                    let msg_type = parsed.get("type").and_then(|v| v.as_str());
                    if msg_type == Some(PROVIDER_ANNOUNCE_TYPE) {
                        handled_internally = true;
                        if !capped && handle_provider_pex(state, &parsed, message.source) {
                            if let Some(source) = message.source {
                                pursue_v6_holepunch_debounced(swarm, state, source, "record");
                            }
                        }
                    } else if msg_type == Some("PEER_DEPARTED") {
                        if let Some(departed_id_str) = parsed.get("libp2p_peer_id").and_then(|v| v.as_str()) {
                            if let Ok(departed_pid) = departed_id_str.parse::<PeerId>() {
                                // #19 (review 19 Nov): taken only while fresh (a recorded one replayed
                                // later is ignored), and only the records it is newer than go: a
                                // provider that restarted under the same identity keeps the records
                                // it announced since.
                                let at_ms = parsed.get("timestamp").and_then(|v| v.as_u64()).map(|s| s.saturating_mul(1000));
                                let fresh = at_ms.is_some_and(|at| withdrawal_is_fresh(at / 1000, now_unix_ms() / 1000, PEER_DEPARTED_MAX_AGE_SECS));
                                if message.source == Some(departed_pid) && fresh {
                                    let at = at_ms.unwrap_or(0);
                                    let evicted = evict_departed(&mut state.known_peers, departed_id_str, at);
                                    state.unconfirmed.forget_provider(departed_id_str);
                                    if !state.known_peers.values().any(|r| r.libp2p_peer_id == departed_id_str) {
                                        swarm.behaviour_mut().kademlia.remove_peer(&departed_pid);
                                    }
                                    info!(%departed_pid, evicted, "evicted departed peer via PEER_DEPARTED gossip");
                                } else if message.source == Some(departed_pid) {
                                    debug!(%departed_pid, "ignored a stale or undated PEER_DEPARTED (replay?)");
                                } else {
                                    warn!(
                                        ?message.source, %departed_pid,
                                        "rejected PEER_DEPARTED: author does not match subject"
                                    );
                                }
                            }
                        }
                    } else if msg_type == Some(PROVIDER_GONE_TYPE) {
                        // SECURITY: only from a bootstrap we were configured with (gossip is signed
                        // and strict, so `message.source` is the verified author), only fresh, and
                        // only once PROVIDER_GONE_QUORUM of them agree; never for a peer we're
                        // connected to (we know better); and only records no newer than the
                        // bootstraps saw, so a live provider's next announce wins.
                        handled_internally = true;
                        let bootstraps: Vec<PeerId> = state
                            .relays
                            .iter()
                            .filter_map(|a| a.iter().find_map(|p| match p {
                                libp2p::multiaddr::Protocol::P2p(id) => Some(id),
                                _ => None,
                            }))
                            .collect::<std::collections::BTreeSet<_>>() // one per bootstrap, not per address
                            .into_iter()
                            .collect();
                        let subject = parsed.get("libp2p_peer_id").and_then(|v| v.as_str()).and_then(|s| s.parse::<PeerId>().ok());
                        let ts = parsed.get("timestamp").and_then(|v| v.as_u64());
                        let last_record_ms = parsed.get("last_record_ms").and_then(|v| v.as_u64()).unwrap_or(0);
                        match (message.source, subject, ts) {
                            (Some(reporter), Some(gone), Some(ts))
                                if bootstraps.contains(&reporter)
                                    && withdrawal_is_fresh(ts, now_unix_ms() / 1000, PROVIDER_GONE_MAX_AGE_SECS)
                                    && gone != *swarm.local_peer_id() =>
                            {
                                let mut quorum = PROVIDER_GONE_QUORUM.min(bootstraps.len());
                                quorum = quorum.max(1);
                                let now_ms = now_unix_ms();
                                if let Some((last, first)) = note_provider_gone(&mut state.provider_gone, gone, reporter, last_record_ms, quorum, now_ms, ts.saturating_mul(1000)) {
                                    if swarm.is_connected(&gone) {
                                        debug!(%gone, "PROVIDER_GONE ignored: we're connected to it");
                                    } else {
                                        let id = gone.to_base58();
                                        state.gone_providers.retain(|_, (_, at)| now_ms.saturating_sub(*at) < GONE_MEMORY_MS);
                                        if state.gone_providers.len() < MAX_PROVIDER_GONE_PENDING {
                                            state.gone_providers.insert(id.clone(), (last, first));
                                        }
                                        let mut models = evict_gone_provider(&mut state.known_peers, &state.known_received, &id, last, first);
                                        state.unconfirmed.forget_provider(&id);
                                        // And what it served that's no longer cached here (a disconnect
                                        // already dropped its records): the browse list's sticky cache
                                        // keeps those for minutes unless they're marked gone too (e2e
                                        // test 30 Oct: the consumer next to a killed provider listed it 180 s+).
                                        models.extend(state.model_seen.keys().filter(|(_, p)| *p == id).map(|(m, _)| m.clone()));
                                        models.sort();
                                        models.dedup();
                                        swarm.behaviour_mut().kademlia.remove_peer(&gone);
                                        if !models.is_empty() {
                                            info!(%gone, ?models, "evicted a provider the bootstraps report gone");
                                        }
                                        for m in &models {
                                            note_withdrawn_model(&mut state.withdrawn_models, &state.known_peers, &mut state.model_seen, m, &id, std::time::Instant::now());
                                        }
                                    }
                                }
                            }
                            (source, _, _) => debug!(?source, "PROVIDER_GONE ignored (not from a bootstrap of ours, stale or malformed)"),
                        }
                    } else if msg_type == Some(MODEL_WITHDRAWN_TYPE) {
                        // M6: a provider withdrawing a SINGLE model (it un-shared one but
                        // stays up serving the rest). Handle entirely in Rust — evict only
                        // the matching `(peer, model)` entry from `known_peers` so the model
                        // drops out of browse lists at once instead of on the TTL.
                        //
                        // SECURITY: identical trust model to PEER_DEPARTED above — signed +
                        // strict gossip makes `message.source` the verified author, and we
                        // require it to equal the `libp2p_peer_id` being withdrawn. A peer may
                        // only withdraw its OWN model; a forged withdrawal for another peer is
                        // rejected. Unlike PEER_DEPARTED we deliberately do NOT touch Kademlia:
                        // the peer is still alive and still serves its other models.
                        handled_internally = true;
                        let withdrawn_id = parsed.get("libp2p_peer_id").and_then(|v| v.as_str());
                        let withdrawn_model = parsed.get("model_id").and_then(|v| v.as_str());
                        // F1: the timestamp is required (our publisher always sets it, and it is
                        // signed) — a withdrawal without one is malformed/forged, so drop it.
                        let ts = parsed.get("timestamp").and_then(|v| v.as_u64());
                        if let (Some(id_str), Some(model), Some(ts)) =
                            (withdrawn_id, withdrawn_model, ts)
                        {
                            match id_str.parse::<PeerId>() {
                                Ok(pid) if message.source == Some(pid) => {
                                    // F1: reject a stale (replayed) withdrawal before evicting. The
                                    // signed timestamp can't be refreshed by a replayer; a genuine
                                    // re-publish (F2) carries a current one.
                                    if !withdrawal_is_fresh(ts, now_unix_ms() / 1000, MODEL_WITHDRAWN_MAX_AGE_SECS) {
                                        debug!(%pid, %model, ts, "ignored stale MODEL_WITHDRAWN (replay?)");
                                    } else if {
                                        state.unconfirmed.withdraw(id_str, model, ts.saturating_mul(1000), now_unix_ms());
                                        evict_withdrawn_model(&mut state.known_peers, id_str, model) > 0
                                    } {
                                        info!(%pid, %model, "evicted model via MODEL_WITHDRAWN gossip");
                                        note_withdrawn_model(&mut state.withdrawn_models, &state.known_peers, &mut state.model_seen, model, id_str, std::time::Instant::now());
                                    }
                                }
                                Ok(pid) => warn!(
                                    ?message.source, %pid, %model,
                                    "rejected MODEL_WITHDRAWN: author does not match subject"
                                ),
                                Err(e) => debug!(%e, "MODEL_WITHDRAWN: unparseable libp2p_peer_id"),
                            }
                        }
                    }
                }

                // Queue the payload for Python to poll. ``propagation_source``
                // is the immediate gossip hop (NOT necessarily the original
                // author) — we surface it so Python can build a 2-observer
                // quorum from distinct hop sources when needed. R-DHT-1:
                // Rust-consumed messages (PROVIDER_ANNOUNCE) skip the queue.
                // (Only what passed the check: the queue is for message types this node doesn't handle
                // itself, and an unknown type isn't one an OpenHydra node publishes.)
                if !handled_internally && verdict == crate::gossip_check::GossipVerdict::Accept && !capped {
                    if state.gossip_inbound_queue.len() >= GOSSIP_INBOUND_QUEUE_MAX {
                        state.gossip_inbound_queue.pop_front();
                        warn!("gossipsub_queue_overflow: dropped oldest message");
                    }
                    state
                        .gossip_inbound_queue
                        .push_back((propagation_source.to_string(), message.data));
                }
            } else if let libp2p::gossipsub::Event::Subscribed { peer_id, topic } = gossip_event {
                if topic.as_str() == crate::swarm::GOSSIPSUB_TOPIC {
                    if first_time(&mut state.gossip_peer_seen, state.announced) {
                        info!(%peer_id, "first gossip peer: re-announcing (the first announce had nobody to tell)");
                        bump_net_generation(state);
                    } else if reannounce_for_bootstrap(state, &peer_id, std::time::Instant::now()) {
                        info!(%peer_id, "a bootstrap joined the topic: re-announcing");
                        bump_net_generation(state);
                    }
                }
            }
        }

        // Ping keepalive — log failures and evict unreachable peers
        // (Phase 1.6). Success is silent to avoid flooding logs.
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Ping(ping_event)) => {
            if let Ok(rtt) = ping_event.result {
                state.peer_rtts.record(&ping_event.peer.to_base58(), rtt);
                // Option B (23 Dec): a bootstrap's round trips, for the re-measure's median.
                if state.hold.enabled && state.bootstrap_peers.iter().any(|(b, _)| *b == ping_event.peer) {
                    state.hold.record_rtt(ping_event.peer, rtt, std::time::Instant::now());
                }
            }
            if ping_event.result.is_ok() {
                state.relay_ping_failures.remove(&ping_event.connection);
                state.relayed_ping_failures.remove(&ping_event.connection);
                // Work item A: a ping answered is traffic both ways on that connection (evidence for
                // the longer QUIC lifetime when more than 2 s after it opened).
                if let Some(book) = &state.own_addrs {
                    book.with(|b, now| b.two_way_traffic(ping_event.connection, now));
                }
            }
            if let Err(ref e) = ping_event.result {
                let peer = ping_event.peer;
                warn!(%peer, error = %e, "ping failed");
                if relay_connection_dead(state, peer, ping_event.connection, e, &our_listen_ips(swarm)) {
                    // Our reservation rides this connection; closing it closes the reservation's
                    // listener, and that schedules a fresh reservation on the relay.
                    warn!(%peer, connection = ?ping_event.connection, "closing a relay connection that stopped answering pings");
                    swarm.close_connection(ping_event.connection);
                }
                let busy = peer_busy(state, peer, |id| swarm.behaviour().grpc_proxy.is_pending_outbound(&peer, id));
                if relayed_connection_dead(state, peer, ping_event.connection, e, busy) {
                    warn!(%peer, connection = ?ping_event.connection, "closing an idle relayed connection that stopped answering pings");
                    swarm.close_connection(ping_event.connection);
                }
                // Drop the dead route but keep `known_peers`: a ping failure to a relayed/NAT'd
                // peer is transient, and wiping the cache here collapsed multi-model providers.
                // The TTL reaper (fresh-or-connected) ages out a genuinely gone peer.
                evict_unreachable_peer(swarm, peer, &[]);
            }
        }

        // ── UPnP (R-DHT-4) ──
        // The mapped-address *confirmation* is handled automatically: the upnp
        // behaviour emits `ToSwarm::ExternalAddrConfirmed`, which the swarm routes
        // to the `SwarmEvent::ExternalAddrConfirmed` handler below (→ R-DHT-2 Kad
        // server promotion). These generated events are informational/diagnostic.
        SwarmEvent::Behaviour(OpenHydraBehaviourEvent::Upnp(upnp_event)) => {
            match upnp_event {
                libp2p::upnp::Event::NewExternalAddr(addr) => {
                    info!(%addr, "R-DHT-4: UPnP mapped a public address");
                    // A successful UPnP map on a publicly-routable gateway is a
                    // positive reachability signal → explicitly promote (auto-mode
                    // is off; see swarm.rs). The libp2p-upnp behaviour only confirms
                    // on a routable gateway (NonRoutableGateway otherwise), but
                    // re-check global routability as defence in depth.
                    if is_globally_reachable_addr(&addr) {
                        swarm.behaviour_mut().kademlia.set_mode(Some(kad::Mode::Server));
                        state.kad_server_mode = true;
                    }
                    // Remember it so the re-assert ticker can restore the advertised
                    // address if an AutoNAT-Private demotion later retracts it (the
                    // IGD behaviour only confirms once, not on renewal).
                    own_addr_confirmed(state, &addr, crate::own_addrs::ObserverKind::PortMapping);
                    state.upnp_external_addrs.insert(addr);
                }
                libp2p::upnp::Event::ExpiredExternalAddr(addr) => {
                    info!(%addr, "R-DHT-4: UPnP mapping expired");
                    // The lease genuinely lapsed — stop re-asserting it.
                    own_addr_unconfirmed(state, &addr);
                    state.upnp_external_addrs.remove(&addr);
                }
                libp2p::upnp::Event::GatewayNotFound => {
                    debug!("R-DHT-4: no UPnP/IGD gateway found (expected off home routers)");
                }
                libp2p::upnp::Event::NonRoutableGateway => {
                    debug!("R-DHT-4: UPnP gateway is itself NATed (CGNAT/double-NAT) — no public mapping");
                }
            }
        }

        // ── Connection lifecycle ──
        SwarmEvent::NewListenAddr { listener_id, address } => {
            info!(%address, "listening on");
            // R-DHT-2 (revised after the 2026-06-15 live test): a globally-routable
            // *listen* address is NOT proof of inbound reachability. The live test
            // showed a home node with a global IPv6 (2406:…) still sits behind a
            // default-deny router firewall — externally unreachable — yet the old
            // "confirm the global listen addr → promote" path made it a black-hole
            // server, and AutoNAT could not reliably demote it (the `Private` verdict
            // for an unreachable node never latched; it timed out into `Unknown`).
            // So we no longer confirm listen addresses as external here. Promotion
            // now requires a positive AutoNAT v2 per-address verdict — the only
            // signal that actually proves an arbitrary querier can reach us — or a
            // UPnP mapping (see the AutonatV2Client / UPnP handlers). "No verdict" → stay
            // client (safe), never a black hole. DCUtR is unaffected: it offers the
            // addresses peers observed us at (identify), regardless of confirmation.
            //
            // F-5: a circuit listen addr coming up means the reservation
            // succeeded — clear any pending backoff retry for it.
            if address.to_string().contains("/p2p-circuit") {
                clear_reservation_retry(state, &address);
                // Work item D, one home connection (22 Dec): the reservation asked over the home's TCP
                // connection was taken; the QUIC connection beside it may go.
                if let Some((id, relay, false)) = state.tcp_quic_move {
                    if id == listener_id {
                        state.tcp_quic_move = Some((id, relay, true));
                        let now = d_now(state).unwrap_or(0);
                        if let Some(r) = state.tcp_home.as_mut() {
                            r.reservation_moved(true, now);
                        }
                        drive_tcp_home(swarm, state);
                    }
                }
                // Work item D: a reservation moved off a closed duplicate is back: how long it took.
                if let Some((relay, closed_at)) = state.tcp_reserve_gap {
                    if circuit_relay(&address) == Some(relay) {
                        state.tcp_reserve_gap = None;
                        let gap_ms = u64::try_from(closed_at.elapsed().as_millis()).unwrap_or(u64::MAX);
                        if let Some(r) = state.tcp_home.as_mut() {
                            r.last_reservation_gap_ms = Some(gap_ms);
                        }
                        info!(%relay, gap_ms, "tcp repair: the reservation is back, on the listening-port connection");
                    }
                }
                // #42: track live reservations so rebootstrap re-requests only
                // the missing ones (avoids leaking duplicate circuit listeners).
                state.reserved_circuits.insert(address.to_string());
                if let Some((relay, addr)) = relay_v6_quic_dial(state, listener_id, &address).filter(|_| has_global_v6_quic_listener(swarm)) {
                    dial_relay_v6_quic(swarm, state, relay, addr);
                }
                // Phase 2: an own bootstrap's reservation landing past the target releases one.
                release_extra_reservation(swarm, state);
            } else {
                if let Some(book) = &state.own_addrs {
                    book.with(|b, now| b.listen_added(&address, now));
                }
                for (peer_id, addr) in startup_dials_ready(&mut state.startup_dials, &address) {
                    let dial_addr = addr.clone().with(libp2p::multiaddr::Protocol::P2p(peer_id));
                    info!(%peer_id, %dial_addr, from = %address, "bootstrap_dial: explicitly dialing bootstrap peer");
                    let opts = bootstrap_dial_opts(peer_id, &addr);
                    arm_bootstrap_fallback(state, peer_id);
                    if let Err(e) = dial_bootstrap_marked(swarm, state, opts) {
                        debug!(%peer_id, %dial_addr, %e, "bootstrap_dial: not dialled");
                    }
                }
                if state.startup_dials.is_empty() && state.startup_dials_until.take().is_some() {
                    start_kad_bootstrap(swarm);
                }
                if is_real_interface_addr(&address) && crate::ipv6_announce::rotation_added(&address, swarm.listeners()) {
                    // Work item F (P2 F.2.2): a new IPv6 address in a /64 already listened in is the
                    // system rotating its temporary address, not a network change: no rebuild; P1
                    // again so relays (and through them peers) see the new one.
                    p1_after_v6_rotation(swarm, state, &address);
                } else if is_real_interface_addr(&address) {
                    // #42: a real interface came up (roam / wake / new link) — arm a
                    // debounced rebuild so the routing table, bootstrap connections
                    // and relay reservations refresh for the new network.
                    arm_reactive_rebootstrap(state, "new listen addr");
                }
            }
        }
        SwarmEvent::ConnectionEstablished { peer_id, connection_id, endpoint, num_established, .. } => {
            // Work item B: an observation dial's connection. This node closes it within seconds, so
            // it counts as closing from the start: nothing new is meant to go on it, it keeps no
            // bootstrap "connected" for the rules below, and its close says nothing about the
            // bootstrap (a refused or shed one included).
            let obs_dial = match (&state.own_addrs, state.observe.as_mut()) {
                (Some(book), Some(o)) if o.is_ours(&connection_id) => {
                    o.established(connection_id, book.with(|_, now| now));
                    true
                }
                _ => false,
            };
            if obs_dial {
                state.idle_closed.insert(connection_id);
                debug!(%peer_id, ?connection_id, addr = %endpoint.get_remote_address(), "fresh QUIC address: observation dial connected");
            }
            // Work item D: the TCP dials to bootstraps (the home's duplicates are among them), and the
            // home's restore from the listening port coming up.
            if endpoint.is_dialer() && !endpoint.is_relayed() && state.bootstrap_peers.iter().any(|(b, _)| *b == peer_id) {
                if crate::tcp_guard::tcp_socket_addr(endpoint.get_remote_address()).is_some() {
                    state.tcp_bootstrap_dials.insert(connection_id, peer_id);
                } else if state.tcp_home.is_some() && matches!(dial_transport(endpoint.get_remote_address()), Some((_, _, true))) {
                    // One home connection (22 Dec): this node's QUIC connections to bootstraps.
                    state.quic_bootstrap_dials.insert(connection_id, peer_id);
                }
            }
            if let (Some(r), Some(g)) = (state.tcp_home.as_mut(), &state.tcp_guard) {
                if r.dial() == Some(connection_id) {
                    let addr = crate::tcp_guard::tcp_socket_addr(endpoint.get_remote_address());
                    let (open, now) = g.with(|l, now| (addr.is_some_and(|a| l.view(a, now).open), now));
                    if r.established(connection_id, open, now) {
                        info!(%peer_id, "tcp repair: the home connection is from the listening port again");
                    } else {
                        info!(%peer_id, "tcp repair: the dial to the home did not leave from the listening port; closed, tried again later");
                        state.idle_closed.insert(connection_id);
                        swarm.close_connection(connection_id);
                    }
                }
            }
            let tcp_restore = state.tcp_home.as_ref().is_some_and(|r| r.is_ours(&connection_id));
            // #4: a bootstrap reached, so no fallback for it; and if both of its families connected
            // (first choice and fallback), this later one goes.
            if state.bootstrap_fallback_at.remove(&peer_id).is_some() {
                state.bootstrap_fallback.remove(&peer_id);
            }
            if state.bootstrap_dial_ids.remove(&connection_id) && num_established.get() > 1 {
                debug!(%peer_id, ?connection_id, "bootstrap_dial: already connected to it; closing the second connection");
                swarm.close_connection(connection_id);
            }
            state.relay_dial_backoff.remove(&peer_id);
            state.record_relay_dials.remove(&peer_id);
            clear_named_relay_failed(state, peer_id, endpoint.get_remote_address());
            // Back within the grace: its provider records stay (#30).
            state.lost_at_ms.remove(&peer_id);
            // Phase 4 note 1: a provider only a peer's snapshot named is reached: its records are
            // known now, as any other provider's.
            let confirmed = state.unconfirmed.take_provider(&peer_id.to_base58(), now_unix_ms());
            if !confirmed.is_empty() {
                let now_ms = now_unix_ms();
                for r in &confirmed {
                    install_known_peer(state, r, now_ms);
                }
                info!(%peer_id, models = confirmed.len(), "snapshot: provider reached; its records are confirmed");
            }
            state.lan_dialer.established(&connection_id, std::time::Instant::now());
            if endpoint.is_relayed() {
                state.relayed_conns.insert(connection_id, peer_id);
            } else if endpoint.is_dialer() && !obs_dial && !crate::relay::relay_peer_ids(&state.relays).contains(&peer_id) {
                // (Work item B: an observation dial's close is never a refusal by the bootstrap.)
                state.dialled_direct_since.insert(connection_id, std::time::Instant::now());
            }
            if !endpoint.is_relayed() && crate::relay::relay_peer_ids(&state.relays).contains(&peer_id) {
                state.relay_connected_at.entry(peer_id).or_insert_with(std::time::Instant::now);
                if !state.wake_dials.is_empty() {
                    release_wake_dials(swarm, state);
                }
                // Work item B: an observation dial is none of the relay connections (their network
                // checks compare the address each relay sees; P1's IPv6 dial follows them).
                if !obs_dial {
                    state.relay_conns.insert(connection_id, RelayConn { since: std::time::Instant::now(), seen_as: None });
                }
                if is_v6_quic(endpoint.get_remote_address()) {
                    state.relay_v6_quic_conns.insert(connection_id, peer_id);
                }
                // P1: closed at the latest this long after it came up, identify or not.
                if state.relay_v6_quic_p1.contains(&connection_id) {
                    state.relay_v6_quic_close_at.insert(connection_id, std::time::Instant::now() + RELAY_V6_QUIC_MAX_HOLD);
                }
            }
            // An address we reached a relay of ours at directly is one it's known at (the circuit
            // check, relay.rs), whatever form (DNS name, IPv6) it was configured in.
            if let libp2p::core::ConnectedPoint::Dialer { address, .. } = &endpoint {
                if !endpoint.is_relayed() && trusted_relay_pids(state).contains_peer(&peer_id) {
                    let reached = state.relay_dialled_addrs.entry(peer_id).or_default();
                    if !reached.contains(address) && reached.len() < MAX_RELAY_SELF_ADDRS {
                        reached.push(address.clone());
                    }
                }
            }
            if let Some(set) = state.dials_in_flight.get_mut(&peer_id) {
                set.remove(&connection_id);
                if set.is_empty() {
                    state.dials_in_flight.remove(&peer_id);
                }
            }
            // Q3a: a bootstrap dial's mark ends with any connection to that bootstrap.
            state.bootstrap_dial_marks.connected(peer_id, connection_id);
            // The address this connection really runs over (relayed ones have no IP of the peer's):
            // what identify's claims are checked against.
            if !endpoint.is_relayed() {
                state.conn_remote_addrs.insert(connection_id, (peer_id, endpoint.get_remote_address().clone(), std::time::Instant::now()));
            }
            // Work item A: the connection's socket, for the observations identify will bring on it.
            if let Some(book) = &state.own_addrs {
                book.with(|b, now| b.on_established(connection_id, &endpoint, now));
                // Work item A's decision 5 as corrected (20 Dec 2026): how the peer is reached decides
                // who gets this device's loopback and home-network addresses.
                if let Some(link) = own_addr_link(&endpoint) {
                    book.with(|b, _| b.peer_link(connection_id, peer_id, link));
                }
            }
            // Phase 2b: the bootstrap a pull dialled (or any, for registry queries that waited).
            if state.bootstrap_peers.iter().any(|(b, _)| *b == peer_id) {
                if state.pull.as_ref().is_some_and(|p| p.bootstrap == peer_id) && !state.pending_catalogue.values().any(|p| *p == peer_id) {
                    send_catalogue_query(swarm, state, peer_id, None);
                }
                for (model, reply, _) in std::mem::take(&mut state.registry_waiting) {
                    handle_query_registry(swarm, &model, reply, state);
                }
                for (model, reply, _) in std::mem::take(&mut state.discover_waiting) {
                    start_discover_lookup(swarm, state, &model, Some(reply));
                }
                for (lookup, reply, _) in std::mem::take(&mut state.swarm_get_waiting) {
                    swarm_ops::get(swarm, state, lookup, reply);
                }
            }
            // Phase 2: a sharing node short of its relays reserves on this one if it's among the first to
            // connect (after the line above: the reservation goes over the family this connection uses).
            if !endpoint.is_relayed()
                && !obs_dial
                && state.reserve_policy == crate::relay::ReservePolicy::WhenSharing
                && state.reserving
                && state.relay_connected_at.contains_key(&peer_id)
            {
                reserve_on_relays(swarm, state, "relay connected");
            }
            let addr_str = match &endpoint {
                libp2p::core::ConnectedPoint::Dialer { address, .. } => address.to_string(),
                libp2p::core::ConnectedPoint::Listener { send_back_addr, .. } => send_back_addr.to_string(),
            };
            let transport = classify_transport(&addr_str);
            let endpoint_ip = extract_ip_from_multiaddr_str(&addr_str);
            if is_local_link(&addr_str, endpoint_ip.as_deref()) {
                *state.local_link_peers.entry(peer_id).or_insert(0) += 1;
                if let Some(book) = &state.own_addrs {
                    book.with(|b, _| b.set_lan_peer(peer_id, true));
                }
            }
            // Phase 2b: a connection that came up while the node is idle (a dial in flight when it went
            // idle, a peer dialling in) closes again, unless going idle would have kept it.
            if close_new_conn_while_idle(state, &peer_id) {
                debug!(%peer_id, ?connection_id, "on-demand: idle; closing a connection that came up meanwhile");
                state.idle_closed.insert(connection_id);
                swarm.close_connection(connection_id);
            } else if endpoint.is_relayed() {
                // Phase 3: the relay a relayed connection of ours runs through stays connected.
                if let Some(relay) = circuit_relay(endpoint.get_remote_address()) {
                    state.relayed_via.insert(connection_id, relay);
                }
                // Work item C's tests: the dial-fault hook applies to this peer from now on.
                #[cfg(feature = "test-hooks")]
                if let Some(f) = crate::punch_fault::registered(swarm.local_peer_id()) {
                    f.relayed_with(peer_id);
                }
                if state.retry.is_some() {
                    // Work item C: the procedure with this peer decides when a punch runs (on this
                    // side it starts them: after B's fresh address, on one relayed connection).
                    let now = retry_now(state);
                    let circuit = endpoint.is_dialer().then(|| endpoint.get_remote_address().clone());
                    let direct = state.peer_connections.get(&peer_id).is_some_and(|i| i.has_direct());
                    let actions = state.retry.as_mut().map(|r| r.relayed_up(peer_id, connection_id, !endpoint.is_dialer(), circuit, direct, now)).unwrap_or_default();
                    run_retry(swarm, state, actions);
                } else if !endpoint.is_dialer() {
                    // Work item B: a peer reached us through a relay, and this side starts the punch
                    // on it: a fresh QUIC v4 address for it.
                    want_fresh_quic(swarm, state, crate::observe_dial::Trigger::RelayedInbound, Some(peer_id));
                }
            } else if !obs_dial && state.bootstrap_peers.iter().any(|(b, _)| *b == peer_id) {
                // Connected: a later address-in-use refusal may be redialled at once.
                state.in_use_redials.remove(&peer_id);
                // Phase 3: a bootstrap connected; the first this epoch (or the remembered one, about
                // as near) is the home.
                let now = std::time::Instant::now();
                state.bootstrap_up_since.entry(peer_id).or_insert(now);
                // A clock check soon after a home connects (or the only bootstrap, the rule off); not for
                // work item D's second connection to the home.
                if (state.hold.home().is_none_or(|h| h == peer_id) || !state.hold.enabled) && !tcp_restore {
                    state.clock_skew.check_soon(now);
                }
                sync_hold_reserved(state);
                if state.hold.connected(peer_id, now) {
                    state.clock_skew.check_soon(now);
                    info!(%peer_id, ranked = ?state.hold.ranked(), "phase 3: home bootstrap");
                    if let Some(path) = state.home_file.clone() {
                        crate::bootstrap_hold::save_home(&path, &peer_id, now_unix_ms() / 1000);
                    }
                }
            }
            let is_relay_ip = endpoint_ip
                .as_ref()
                .map(|ip| crate::relay::is_bootstrap_relay_ip(ip))
                .unwrap_or(false);

            // Reclassify: if the IP is a bootstrap relay but no /p2p-circuit/,
            // treat as relay (fixes false direct classification).
            let reclassified = is_relay_ip && transport != TransportType::TcpRelay;
            let transport = if is_relay_ip && transport != TransportType::TcpRelay {
                TransportType::TcpRelay
            } else {
                transport
            };

            // Connection reversal: a *direct* connection to a peer we reverse-dialed
            // is a relay→direct upgrade — count it and clear the back-off.
            if transport != TransportType::TcpRelay && state.reversal_pending.remove(&peer_id) {
                state.reversal_successes += 1;
                state.reversal_attempts.remove(&peer_id);
                info!(%peer_id, %addr_str, successes = state.reversal_successes,
                    "connection_reversal_success");
            }

            // F-3: count this established connection under its ladder tier.
            // Done before the peer_connections borrow below to keep the field
            // borrows disjoint. Every establishment counts (incl. AF-dup QUIC
            // that gets closed just after) — the metric measures which rung
            // reaches "established", which is the success signal we want.
            if !obs_dial {
                let _tier_is_ipv6 = endpoint_ip.as_ref().map_or(false, |ip| ip.contains(':'));
                *state
                    .tier_connect_success
                    .entry(connection_tier(transport, _tier_is_ipv6))
                    .or_insert(0) += 1;
            }

            // Work item B: an observation dial is not one of the peer's connections for these counts
            // (QUIC duplicates, direct and relay paths): it would be closed as a duplicate QUIC
            // connection where the bootstrap's address isn't known as one, and it closes on its own.
            if !obs_dial {
                let is_our_relay = crate::relay::relay_peer_ids(&state.relays).contains(&peer_id);
                let info = state.peer_connections.entry(peer_id).or_default();
                if records_direct_ip(transport, reclassified) {
                    if let Some(ip) = &endpoint_ip {
                        info.direct_ips.insert(connection_id, ip.clone());
                    }
                }

                // Fix 2: AF-aware QUIC dedup — if we already have a QUIC-direct
                // connection on the *same* address family, close the new one to
                // prevent 16+ parallel connections.
                // Must increment BEFORE closing: ConnectionClosed will decrement,
                // so the original connection's count stays >= 1.
                let is_ipv6 = endpoint_ip.as_ref().map_or(false, |ip| ip.contains(':'));
                if transport == TransportType::QuicDirect {
                    let same_af_count = if is_ipv6 { info.quic_direct_v6 } else { info.quic_direct_v4 };
                    if same_af_count >= 1 {
                        if is_ipv6 {
                            info.quic_direct_v6 += 1;
                        } else {
                            info.quic_direct_v4 += 1;
                        }
                        let is_listener = matches!(endpoint, libp2p::core::ConnectedPoint::Listener { .. });
                        match quic_dup_action(is_listener) {
                            QuicDupAction::CloseNow => {
                                debug!(%peer_id, %addr_str, v4=info.quic_direct_v4, v6=info.quic_direct_v6,
                                    "quic_dedup: closing duplicate QUIC connection (same AF)");
                                let _ = swarm.close_connection(connection_id);
                            }
                            QuicDupAction::CloseAfterGrace => {
                                debug!(%peer_id, %addr_str, v4=info.quic_direct_v4, v6=info.quic_direct_v6,
                                    grace_secs = QUIC_INBOUND_DUP_GRACE.as_secs(),
                                    "quic_dedup: inbound duplicate QUIC connection (same AF) — closing after grace (may be an AutoNAT dial-back)");
                                state.quic_dup_close_deadline.insert(
                                    connection_id,
                                    (peer_id, is_ipv6, std::time::Instant::now() + QUIC_INBOUND_DUP_GRACE),
                                );
                            }
                        }
                    } else {
                        if is_ipv6 {
                            info.quic_direct_v6 += 1;
                            info!(%peer_id, %addr_str, v6=info.quic_direct_v6, "quic_direct_v6_connected");
                        } else {
                            info.quic_direct_v4 += 1;
                            // v6-pref: remember this v4 QUIC id so a later stable v6
                            // direct can retire it precisely (see v4_close_deadline).
                            info.quic_v4_conn_ids.push(connection_id);
                            info!(%peer_id, %addr_str, v4=info.quic_direct_v4, "quic_direct_v4_connected");
                        }
                    }
                } else {
                    match transport {
                        TransportType::QuicDirect => unreachable!(), // handled above
                        TransportType::TcpDirect => {
                            info.tcp_direct += 1;
                            info!(%peer_id, %addr_str, tcp=info.tcp_direct, "tcp_direct_connected");
                        }
                        TransportType::TcpRelay => {
                            info.tcp_relay += 1;
                            // C-N1: remember this relay connection so a later stable
                            // direct path can close it precisely.
                            info.relay_conn_ids.push(connection_id);
                            debug!(%peer_id, %addr_str, relay=info.tcp_relay, "tcp_relay_connected");
                        }
                    }
                }

                // C-N1: if this peer now has BOTH a direct and a relay connection,
                // arm the grace window after which the relay is closed. Only arm once
                // (keep the earliest deadline) so a burst of duplicate connections
                // can't keep pushing the close out. `info` is still borrowed here.
                if should_arm_relay_close(info) {
                    state
                        .relay_close_deadline
                        .entry(peer_id)
                        .or_insert_with(|| std::time::Instant::now() + RELAY_CLOSE_GRACE);
                }

                // v6-pref: if this peer now has BOTH a v6 and a v4 QUIC direct, arm the
                // grace window after which the redundant v4 is retired so traffic
                // settles on v6. Same earliest-wins arming as the relay case.
                // (Never for one of our relays: its v4 connection may hold our reservation, and P1 adds
                // a v6 QUIC connection to it on purpose.)
                if should_arm_v4_close(info) && !is_our_relay {
                    state
                        .v4_close_deadline
                        .entry(peer_id)
                        .or_insert_with(|| std::time::Instant::now() + RELAY_CLOSE_GRACE);
                }
            }

            // Work item C: a direct connection to a peer with a procedure: nothing more to try.
            if !obs_dial && !endpoint.is_relayed() && state.peer_connections.get(&peer_id).is_some_and(|i| i.has_direct()) {
                let now = retry_now(state);
                if let Some(r) = state.retry.as_mut() {
                    r.direct_up(peer_id, now);
                }
            }

            // Send any queued proxy forwards that were waiting for this connection.
            let mut flushed_for_peer = false;
            let mut remaining = Vec::new();
            for (target, data, reply, enqueued_at) in std::mem::take(&mut state.pending_relay_forwards) {
                if target == peer_id {
                    info!(%peer_id, "sending queued proxy forward after relay connection");
                    flushed_for_peer = true;
                    send_proxy_request(swarm, state, peer_id, data, Some(reply));
                } else {
                    remaining.push((target, data, reply, enqueued_at));
                }
            }
            state.pending_relay_forwards = remaining;
            // Work item 2: requests kept for a resend learn the connection they went out on, and
            // resends waiting for a connection go on this one.
            note_request_connections(swarm, state, peer_id);
            drive_resends(swarm, state, peer_id);

            // C-N6: a forward we just flushed rode this connection only because it
            // was the one available. If that was a *relay* connection and we still
            // have no direct path, kick off a DCUtR hole-punch now so the NEXT
            // forward to this peer can take the fast direct path (C-N1 then retires
            // the relay once direct proves stable). A one-shot request_response call
            // already dispatched can't be re-targeted, so this upgrades subsequent
            // traffic, not the in-flight request.
            if flushed_for_peer
                && transport == TransportType::TcpRelay
                && state.peer_connections.get(&peer_id).map_or(true, |i| !i.has_direct())
            {
                handle_trigger_repunch(swarm, peer_id, state);
            }
        }
        SwarmEvent::ConnectionClosed { peer_id, connection_id, endpoint, cause, .. } => {
            // A connection closed as idle (`kad_idle`), by us or by a peer that does that, says
            // nothing about the peer: below, its routing entry and records stay.
            // A close by the peer counts only when the peer closed on purpose (`closed_by_peer`):
            // a crash, a reset or a timeout is a loss whatever the peer runs (review 22 Nov). Over
            // QUIC, from a peer that closes idle connections with its own code, only that code
            // counts, so its quit is a loss too (25 Nov; `closed_as_idle_by_peer`).
            // So does a close by the swarm's own idle timeout, and an orderly close of a relayed
            // connection by its peer (adversarial review 30 Nov): since gossip no longer holds relayed
            // connections open, both ends close an idle one after 300 s, the first by its timeout and
            // the other seeing the peer close it. Taking either for a lost peer dropped the provider
            // from routing and, 30 s later, its records, until its next announcement. A relayed
            // connection that resets or fails is still a loss.
            // Work item B: an observation dial's close (by this node 2 s after the answer or when its punch ended, or by the
            // bootstrap: shed or refused): recorded there, and nothing more about the bootstrap.
            let obs_closed = match (&state.own_addrs, state.observe.as_mut()) {
                (Some(book), Some(o)) => o.closed(connection_id, book.with(|_, now| now)),
                _ => None,
            };
            if let Some(p) = obs_closed {
                debug!(%peer_id, ?connection_id, progress = p.as_str(), ?cause, "fresh QUIC address: observation dial closed");
            }
            let closed_as_idle = state.idle_closed.remove(&connection_id)
                || close_is_idle(state.relayed_conns.contains_key(&connection_id), cause.as_ref())
                || (state.kad_idle_peers.contains(&peer_id)
                    && !state.app_peers.wanted(&peer_id)
                    && closed_as_idle_by_peer(cause.as_ref(), state.kad_idle_code_peers.contains(&peer_id)));
            state.relay_ping_failures.remove(&connection_id);
            state.relayed_via.remove(&connection_id);
            // Work item D.
            state.tcp_bootstrap_dials.remove(&connection_id);
            state.quic_bootstrap_dials.remove(&connection_id);
            if let Some(r) = state.tcp_home.as_mut() {
                // Closed by the other end (or lost), not by this node or its own idle timeout: for the
                // restored connection before it settled, a restore the home shed (fix 4, 22 Dec).
                if !closed_as_idle && cause.is_some() {
                    let now = state.tcp_guard.as_ref().map(|g| g.with(|_, now| now)).unwrap_or(0);
                    r.closed_by_home(connection_id, now);
                } else {
                    r.closed(connection_id);
                }
            }
            if !swarm.is_connected(&peer_id) {
                state.observed.forget(&peer_id);
            }
            // Phase 3: a bootstrap's last connection gone; the home's means moving to the next. An
            // observation dial (work item B) is not one of its connections here: one still open
            // doesn't hide this loss, and its own close is never a loss (nor "full").
            let bootstrap_gone = bootstrap_connection_lost(state, peer_id, connection_id, obs_closed.is_some(), swarm.is_connected(&peer_id));
            if bootstrap_gone && state.bootstrap_peers.iter().any(|(b, _)| *b == peer_id) {
                let now = std::time::Instant::now();
                let up_for = state.bootstrap_up_since.remove(&peer_id).map(|t| now.saturating_duration_since(t));
                let ours = closed_as_idle || state.idle_gate.is_idle();
                match state.hold.lost(peer_id, now, up_for, closed_orderly_by_peer(cause.as_ref()), ours) {
                    crate::bootstrap_hold::Lost::Nothing => {}
                    crate::bootstrap_hold::Lost::Home => info!(%peer_id, ?up_for, "phase 3: home bootstrap lost; moving to the next"),
                    crate::bootstrap_hold::Lost::HomeFull => warn!(%peer_id, ?up_for, "phase 3: home bootstrap closed us at once (full); passing it over"),
                }
            }
            state.relay_conns.remove(&connection_id);
            state.relay_v6_quic_conns.remove(&connection_id);
            state.relay_v6_quic_close_at.remove(&connection_id);
            state.relay_v6_quic_p1.remove(&connection_id);
            if let Some(since) = state.dialled_direct_since.remove(&connection_id) {
                if refused_by_peer(cause.as_ref(), since.elapsed()) {
                    info!(%peer_id, lived_ms = since.elapsed().as_millis() as u64, backoff_s = DIRECT_REFUSED_BACKOFF.as_secs(),
                        "peer refused our direct connection (full for our address); reaching it through a relay");
                    let v6 = multiaddr_ip(endpoint.get_remote_address()).map(|ip| ip.is_ipv6());
                    note_refusal(state, peer_id, connection_id, v6, std::time::Instant::now());
                }
            }
            state.relayed_conns.remove(&connection_id);
            state.relayed_ping_failures.remove(&connection_id);
            state.conn_remote_addrs.remove(&connection_id);
            if let Some(book) = &state.own_addrs {
                book.with(|b, now| b.connection_closed(connection_id, now));
            }
            state.lan_dialer.closed(&connection_id, std::time::Instant::now());
            // Work item 2: requests held for this connection's close, now that it is judged.
            release_held_failures(swarm, state, connection_id);
            // Work item 2: resends that waited for this (refused) connection to go.
            drive_resends(swarm, state, peer_id);
            let addr_str = match &endpoint {
                libp2p::core::ConnectedPoint::Dialer { address, .. } => address.to_string(),
                libp2p::core::ConnectedPoint::Listener { send_back_addr, .. } => send_back_addr.to_string(),
            };
            let transport = classify_transport(&addr_str);
            let endpoint_ip = extract_ip_from_multiaddr_str(&addr_str);
            if is_local_link(&addr_str, endpoint_ip.as_deref()) {
                if let Some(n) = state.local_link_peers.get_mut(&peer_id) {
                    *n = n.saturating_sub(1);
                    if *n == 0 {
                        state.local_link_peers.remove(&peer_id);
                        if let Some(book) = &state.own_addrs {
                            book.with(|b, _| b.set_lan_peer(peer_id, false));
                        }
                    }
                }
            }
            let is_relay_ip = endpoint_ip
                .as_ref()
                .map(|ip| crate::relay::is_bootstrap_relay_ip(ip))
                .unwrap_or(false);
            let transport = if is_relay_ip && transport != TransportType::TcpRelay {
                TransportType::TcpRelay
            } else {
                transport
            };

            state.quic_dup_close_deadline.remove(&connection_id);
            // Work item B: an observation dial was never counted among the peer's connections.
            if let Some(info) = state.peer_connections.get_mut(&peer_id).filter(|_| obs_closed.is_none()) {
                info.direct_ips.remove(&connection_id);
                match transport {
                    TransportType::QuicDirect => {
                        let is_ipv6 = endpoint_ip.as_ref().map_or(false, |ip| ip.contains(':'));
                        if is_ipv6 {
                            info.quic_direct_v6 = info.quic_direct_v6.saturating_sub(1);
                        } else {
                            info.quic_direct_v4 = info.quic_direct_v4.saturating_sub(1);
                            // v6-pref: forget this v4 id (closed on its own or retired
                            // by the grace sweep).
                            info.quic_v4_conn_ids.retain(|&c| c != connection_id);
                        }
                    }
                    TransportType::TcpDirect => info.tcp_direct = info.tcp_direct.saturating_sub(1),
                    TransportType::TcpRelay => {
                        info.tcp_relay = info.tcp_relay.saturating_sub(1);
                        // C-N1: forget this relay id (whether it closed on its own
                        // or because the grace sweep closed it).
                        info.relay_conn_ids.retain(|&c| c != connection_id);
                    }
                }
                // C-N1: if the peer no longer has a direct path, cancel any armed
                // relay-close — we now depend on the relay again.
                if !info.has_direct() {
                    state.relay_close_deadline.remove(&peer_id);
                }
                // v6-pref: if the v6 direct dropped, cancel any armed v4-close — we
                // depend on the v4 again.
                if info.quic_direct_v6 == 0 {
                    state.v4_close_deadline.remove(&peer_id);
                }
                if info.quic_direct_v4 == 0 && info.quic_direct_v6 == 0 && info.tcp_direct == 0 && info.tcp_relay == 0 {
                    state.peer_connections.remove(&peer_id);
                    state.relay_close_deadline.remove(&peer_id);
                    state.v4_close_deadline.remove(&peer_id);
                    debug!(%peer_id, "peer_fully_disconnected");
                }
            }
            // Work item C: a relayed connection gone (the procedure ends with the last); a direct one
            // gone (with none left and a relayed one still up: round 1 again at once; a TCP one leaves
            // its address pair locked a while on the side that closed first).
            if obs_closed.is_none() && state.retry.is_some() {
                let now = retry_now(state);
                let still_direct = state.peer_connections.get(&peer_id).is_some_and(|i| i.has_direct());
                let tcp = (transport == TransportType::TcpDirect).then(|| !closed_by_peer(cause.as_ref()));
                let (inflight, inbound, app) = (&state.proxy_inflight, &state.inbound_proxy_channels, &state.app_peers);
                let pending = retry_pending_with(inflight, inbound, app, &peer_id);
                let actions = match state.retry.as_mut() {
                    Some(r) if endpoint.is_relayed() => r.relayed_down(peer_id, connection_id, now),
                    Some(r) if matches!(transport, TransportType::TcpDirect | TransportType::QuicDirect) => r.direct_down(peer_id, still_direct, tcp, pending, now),
                    _ => Vec::new(),
                };
                run_retry(swarm, state, actions);
            }
            // Clean up when fully disconnected: evict from Kademlia routing
            // table, known_peers cache, and tensor stream cache.
            // This is the PRIMARY ghost peer elimination path (Phase 1.1).
            if !swarm.is_connected(&peer_id) {
                state.peer_connections.remove(&peer_id);
                state.relay_connected_at.remove(&peer_id);
                // A round trip stands for a live path; with no connection left there is none.
                state.peer_rtts.forget(&peer_id.to_base58());
                state.hold.forget_rtt(&peer_id);

                if closed_as_idle {
                    // Closed because nothing used it (`kad_idle`): not a lost peer. A peer that really
                    // left goes with its departure notice, the bootstraps' gone notice, its records'
                    // age, or Kademlia's own failed dials.
                    debug!(%peer_id, "an idle connection closed; the peer's routing entry and records stay");
                } else {
                    // Ghost-peer purge: Kademlia routing table
                    swarm.behaviour_mut().kademlia.remove_peer(&peer_id);
                    debug!(%peer_id, "evicted from kademlia routing table");

                    // Its provider records outlive the connection for LOST_PEER_GRACE_MS (#30): a
                    // dropped connection is usually back within seconds, and deleting them at once
                    // left us answering "no provider" until the provider's next announcement. The
                    // reaper deletes them once the grace runs out with no connection and no record
                    // since.
                    let libp2p_id_str = peer_id.to_string();
                    if state.known_peers.values().any(|record| record.libp2p_peer_id == libp2p_id_str) {
                        state.lost_at_ms.insert(peer_id, now_unix_ms());
                        debug!(%peer_id, "lost our last connection to a provider; its records stay for the grace period");
                    }
                }
                state.kad_idle_peers.remove(&peer_id);
                state.kad_idle_code_peers.remove(&peer_id);
                // Its reservation on our relay server ended with its connection (review 25 Nov).
                state.relay_reserved.remove(&peer_id);

                // E-N3: prune the remaining per-peer maps that keyed off this
                // peer. These grew unbounded because the disconnect cleanup
                // evicted peer_connections / known_peers / kademlia but left
                // last_repunch (debounce timestamps) and peer_quic_addrs (learned
                // QUIC addrs) behind — one entry leaked per peer ever seen.
                state.last_repunch.remove(&peer_id);
                state.lan_announced.remove(&peer_id);
                state.peer_quic_addrs.remove(&peer_id);
                // H (E-N3 follow-up): the sibling back-off maps keyed per peer were missed by
                // the original E-N3 prune and leaked one entry per peer ever seen on a stable
                // node. Evict them here too so every per-peer map clears on full disconnect.
                state.quic_holepunch_attempts.remove(&peer_id);
                state.reversal_attempts.remove(&peer_id);
            }
        }
        SwarmEvent::ExternalAddrConfirmed { address } => {
            info!(%address, "external address confirmed");
            let is_circuit = address.to_string().contains("/p2p-circuit");
            if !state.external_addrs.contains(&address) {
                state.external_addrs.push(address.clone());
            }
            // A3 DCUtR fix: only flip the peer to ``is_public`` when the
            // confirmed address is a *direct* multiaddr. A ``/p2p-circuit/``
            // confirmation means "a relay forwarded traffic for us" — not
            // "we are publicly reachable". Previously any confirmation
            // (including circuit) marked the peer public, which suppressed
            // AutoNAT's Private verdict and kept DCUtR dormant.
            if !is_circuit {
                let kind = if state.upnp_external_addrs.contains(&address) { crate::own_addrs::ObserverKind::PortMapping } else { crate::own_addrs::ObserverKind::AddressTest };
                own_addr_confirmed(state, &address, kind);
                state.nat_info.is_public = true;
                state.nat_info.nat_type = "open".into();
                if let Some(ip) = extract_ip_from_multiaddr(&address) {
                    state.nat_info.external_ip = ip.clone();
                    // Classify by address family.
                    if ip.contains(':') {
                        state.nat_info.external_ipv6 = ip;
                    } else {
                        state.nat_info.external_ipv4 = ip;
                    }
                }
            } else {
                // Record the relay path for observability but leave NAT
                // status untouched so AutoNAT probes continue to drive the
                // public/private classification.
                debug!(
                    "circuit external address recorded but not marking public"
                );
            }
        }
        // An address that no longer holds (a relay circuit whose relay connection closed) leaves
        // the list `/status` reports.
        SwarmEvent::ExternalAddrExpired { address } => {
            info!(%address, "external address expired");
            own_addr_unconfirmed(state, &address);
            state.external_addrs.retain(|a| a != &address);
            // The last address we were reachable at going (a UPnP lease lapsing, say): a server
            // nobody can reach any more would hand out its own address in DHT answers and take
            // queries it can't answer, so back to client. AutoNAT or a new mapping promotes again.
            if should_demote_to_client(state) {
                info!(%address, "no reachable direct address left: Kademlia client mode");
                swarm.behaviour_mut().kademlia.set_mode(Some(kad::Mode::Client));
                state.kad_server_mode = false;
                state.nat_info.is_public = false;
                state.nat_info.nat_type = "unknown".into();
            }
        }
        // A failed outgoing dial to a peer we hold no live connection to → drop it from the
        // routing table (dead path). Do NOT wipe `known_peers` here — that collapsed multi-model
        // providers on transient dial failures; the TTL reaper owns cache lifecycle. See
        // [`evict_unreachable_peer`].
        SwarmEvent::OutgoingConnectionError { peer_id, connection_id, error } => {
            // Q3a: a bootstrap dial's mark ends with its dial (failed, timed out, cancelled).
            state.bootstrap_dial_marks.ended(connection_id);
            // A dial `ip_limits` holds back (the node idle, `HeldWhileIdle`; the peer refused us
            // lately, `RefusedUsLately`) never comes here: libp2p 0.45 denies it inside `Swarm::dial`,
            // which returns it as `Err` with no event (swarm lib.rs, `handle_pending_outbound_connection`),
            // and a behaviour's own dial is denied the same way. So each dial call site handles it
            // (adversarial review 29 Nov: the branches that looked for them here never ran, and are gone).
            // P1: that dial is over (it went out, so it counts as this rebootstrap's one; a dial
            // that never started doesn't, `dial_relay_v6_quic`).
            state.relay_v6_quic_p1.remove(&connection_id);
            state.bootstrap_dial_ids.remove(&connection_id);
            // Work item B: an observation dial that failed (no handshake within 1.5 s, an error) is
            // recorded there and is nothing else: not "QUIC is blocked", and not a word about the
            // bootstrap (no pass-over, no back-off, no routing change).
            if state.observe.as_mut().is_some_and(|o| o.failed(connection_id)) {
                info!(?peer_id, %error, "fresh QUIC address: the observation dial failed; the punch uses the addresses already known");
                return;
            }
            // Work item D: the home's restore from the listening port failed (refused inside a lock, no
            // answer): tried again when the lock ends or after its back-off, and nothing else (never from
            // a new port, no pass-over, no back-off of the bootstrap: it is connected anyway).
            if let (Some(r), Some(g)) = (state.tcp_home.as_mut(), &state.tcp_guard) {
                if r.dial() == Some(connection_id) {
                    let addr = state.bootstrap_peers.iter().filter(|(p, _)| Some(*p) == peer_id).find_map(|(_, a)| crate::tcp_guard::tcp_socket_addr(a).filter(|a| a.is_ipv4()));
                    let (lock, now) = g.with(|l, now| (addr.and_then(|a| l.view(a, now).lock), now));
                    // The owner's follow-up of 20 Dec: refused as still locked (`AddrInUse`, Linux's
                    // `AddrNotAvailable`; the guard's own dial reports both as `AddrInUse`) → the short
                    // retry. Fix 4 (22 Dec): refused or shed by the home (refused, reset, closed in the
                    // handshake, no answer) → wait for a network change, a wake or 30 min. A failure on
                    // this device (a local limit, aborted) → the back-off.
                    let why = restore_failure(&error);
                    r.dial_failed_as(connection_id, why, lock, now);
                    info!(?peer_id, %error, ?why, lock = ?lock.map(|(_, w)| w.as_str()), "tcp repair: the dial from the listening port to the home failed; tried again later");
                    return;
                }
            }
            // Work item C, extra 2: the extra circuit failed. The peer is still reached over the relayed
            // connection it was to replace: no back-off, no failed requests, no eviction.
            if let Some(peer) = state.retry_circuit_dials.remove(&connection_id) {
                if let Some(r) = state.retry.as_mut() {
                    r.circuit_not_dialled(peer);
                }
                debug!(%peer, %error, "hole punch: the extra circuit failed");
                return;
            }
            // A bootstrap dial refused because our port's previous connection to it is still in
            // TIME_WAIT (just restarted, or a connection this node closed itself moments ago): dialled
            // again at once from a new port below, at most once per bootstrap per IN_USE_REDIAL_EVERY.
            // Decided here, before Phase 3 looks: that dial goes on (review 2 Dec: a move to a
            // bootstrap whose extra connection the node had closed 13 s before passed it over, and the
            // redial then connected it anyway, held but never home).
            let in_use_redial: Option<(PeerId, Vec<Multiaddr>)> = peer_id
                .filter(|p| state.bootstrap_peers.iter().any(|(b, _)| b == p) && !state.lan_dialer.is_lan_dial(&connection_id))
                .map(|pid| {
                    let addrs: Vec<Multiaddr> = crate::transport::addrs_refused_as_in_use(&error)
                        .into_iter()
                        .map(|a: Multiaddr| a.into_iter().filter(|p| !matches!(p, libp2p::multiaddr::Protocol::P2p(_))).collect())
                        .collect();
                    (pid, addrs)
                })
                .filter(|(pid, addrs)| !addrs.is_empty() && state.in_use_redials.get(pid).map_or(true, |t| t.elapsed() >= IN_USE_REDIAL_EVERY));
            // Phase 3: a dial of the rule's that couldn't connect (a move, a next relay): passed over,
            // unless another dial to it is still under way (the other address family, a wake dial) or
            // about to be (the redial above).
            if let Some(p) = peer_id.filter(|p| !swarm.is_connected(p)) {
                let others = state.dials_in_flight.get(&p).is_some_and(|d| d.iter().any(|c| *c != connection_id))
                    || in_use_redial.as_ref().is_some_and(|(pid, _)| *pid == p);
                if !others {
                    state.hold.dial_failed(p, std::time::Instant::now());
                }
            }
            // Phase 2b: the bootstrap a pull dialled can't be reached: the next one, soon.
            let redialled = |p: PeerId| in_use_redial.as_ref().is_some_and(|(r, _)| *r == p);
            if peer_id.is_some_and(|p| !redialled(p) && pull_dial_failed(state, p, connection_id, swarm.is_connected(&p))) {
                pull_failed(swarm, state, std::time::Instant::now());
            }
            if state.lan_dialer.is_lan_dial(&connection_id) {
                // A LAN dial that failed says nothing about the peer's other routes (a firewall that
                // refuses LAN connections, or someone on the LAN announcing that peer at their own
                // address): back it off, and touch nothing else (review 2026-10-29).
                debug!(?peer_id, %error, "LAN dial failed");
                state.lan_dialer.failed(&connection_id, std::time::Instant::now());
                return;
            }
            if peer_id.is_some_and(|p| !pinned_addrs(state, &p).is_empty()) {
                // The own provider isn't running (sharing off): routine, and asked every few seconds.
                debug!(?peer_id, %error, "outgoing_connection_error (pinned peer)");
            } else {
                warn!(?peer_id, %error, "outgoing_connection_error");
            }
            // The TIME_WAIT redial decided above.
            if let Some(pid) = peer_id.filter(|p| state.bootstrap_peers.iter().any(|(b, _)| b == p)) {
                if let Some((_, addrs)) = in_use_redial.filter(|(p, _)| *p == pid) {
                    state.in_use_redials.insert(pid, std::time::Instant::now());
                    info!(%pid, ?addrs, "bootstrap_dial: local address in use (restart), dialing from a new port");
                    let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(pid)
                        .addresses(addrs)
                        .condition(libp2p::swarm::dial_opts::PeerCondition::Always)
                        .allocate_new_port()
                        .build();
                    // Idle, the node lets out only a pull's dial: this redial replaces it, so it is let
                    // out too (20 Dec, Windows: the idle close leaves the port in TIME_WAIT for minutes,
                    // longer than the time to the next pull; the gate refused this redial and the pull
                    // waited out its time, so an idle gateway's swarm lists weren't read).
                    let id = opts.connection_id();
                    if state.idle_gate.is_idle() && state.pull.as_ref().is_some_and(|p| p.dialled && p.bootstrap == pid) {
                        state.idle_gate.allow(id);
                    }
                    if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, opts) {
                        state.idle_gate.revoke(id);
                        warn!(%pid, %e, "bootstrap_dial: failed");
                        // Nothing else will connect the pull's bootstrap: the pull moves on now.
                        if pull_dial_failed(state, pid, connection_id, swarm.is_connected(&pid)) {
                            pull_failed(swarm, state, std::time::Instant::now());
                        }
                    }
                } else if !swarm.is_connected(&pid) && state.bootstrap_fallback.contains_key(&pid) {
                    // #4: its first-choice family failed and nothing connects us to it: the other.
                    state.bootstrap_first_failed.insert(pid);
                    dial_bootstrap_fallback(swarm, state, pid, "first choice failed");
                }
            }
            if let Some(pid) = peer_id {
                let connected = swarm.is_connected(&pid);
                if !connected {
                    evict_unreachable_peer(swarm, pid, &dial_error_addrs(&error));
                }
                // Nothing else can reach it now: fail its queued forwards at once (the caller
                // retries with a fresh lookup) instead of after RELAY_FORWARD_TTL.
                // Its record's relays didn't reach it: every relay, once, before its requests fail.
                let ended = dial_ended_unreachable(&mut state.dials_in_flight, pid, connection_id, connected);
                let named = if ended { state.record_relay_dials.remove(&pid) } else { None };
                if let Some(relays) = named {
                    // Those relays didn't reach it: for a while its next dial goes through every
                    // relay at once rather than failing through them first (adversarial review 29 Nov).
                    note_named_relays_failed(state, pid, &relays, std::time::Instant::now());
                    let waiting = state.pending_relay_forwards.iter().any(|(p, ..)| *p == pid)
                        || state.resend_queue.iter().any(|r| r.peer == pid && r.wait_for.is_none());
                    if waiting {
                        info!(%pid, "proxy_forward: not reached through its record's relays; trying every relay");
                        let opts = every_relay_dial_opts(state, pid);
                        if swarm.dial_tracked(&mut state.dials_in_flight, opts).is_ok() {
                            return;
                        }
                    }
                }
                if ended {
                    let relay_limit = crate::transport::dial_refused_by_relay_limits(&error);
                    let why = if relay_limit { DIAL_FAILED_RELAY_LIMIT } else { DIAL_FAILED_UNREACHABLE };
                    // Never for a pinned peer: a loopback dial is cheap, and the own provider that was
                    // down a moment ago must be reachable the moment it's up.
                    let pinned = !pinned_addrs(state, &pid).is_empty();
                    if !pinned && (state.relay_dial_backoff.len() < MAX_RELAY_DIAL_BACKOFFS || state.relay_dial_backoff.contains_key(&pid)) {
                        let step = next_relay_dial_backoff(state.relay_dial_backoff.get(&pid).map(|b| b.step), relay_limit);
                        state.relay_dial_backoff.insert(pid, RelayDialBackoff {
                            until: std::time::Instant::now() + step,
                            step,
                            set_unix_ms: now_unix_ms(),
                            why,
                        });
                        debug!(%pid, ?step, "relayed dials to this peer backed off");
                    }
                    let drained = std::mem::take(&mut state.pending_relay_forwards);
                    let (kept, failed) = fail_relay_forwards_for(drained, pid, why);
                    state.pending_relay_forwards = kept;
                    let failed = failed + fail_resends_for(state, pid, why);
                    if failed > 0 {
                        info!(%pid, failed, "proxy_forward: dial failed, no other dial in flight — failing queued forwards now");
                    }
                }
            }
        }
        // A connection a limit turned away is routine (and can come by the thousand): not a warning.
        SwarmEvent::IncomingConnectionError { error: error @ libp2p::swarm::ListenError::Denied { .. }, .. } => {
            debug!(%error, "incoming_connection_denied");
        }
        // A handshake that fails is the other side's problem or a port scan, and hole punching makes
        // dozens a minute (GPU test 2026-10-29: the providers' logs were full of them): not a warning.
        SwarmEvent::IncomingConnectionError { error: error @ libp2p::swarm::ListenError::Transport(_), .. } => {
            debug!(%error, "incoming_connection_error");
        }
        SwarmEvent::IncomingConnectionError { error, .. } => {
            warn!(%error, "incoming_connection_error");
        }
        // B1: Explicit handlers for relay-critical events (previously silent).
        SwarmEvent::ExpiredListenAddr { address, .. } => {
            warn!(%address, "listen_addr_expired");
            if address.to_string().contains("/p2p-circuit") {
                // #42: reservation is no longer live — stop treating it as held (unless another
                // listener of ours still holds it: work item D's reservation move, 22 Dec).
                if !swarm.listeners().any(|a| *a == address) {
                    state.reserved_circuits.remove(&address.to_string());
                }
                // (Defensive: libp2p-relay 0.18's listener doesn't expire circuit addresses on its own;
                // they go with ListenerClosed.) The listener that held it renews it, or closes (and
                // ListenerClosed schedules the retry). Only a relay none of our listeners is on needs one from here; listening
                // again on a relay we still have a listener on is what started the churn.
                if let Some(relay) = circuit_relay(&address) {
                    if relay_has_listener(state, relay) {
                        info!(%address, "relay reservation expired; its listener renews it");
                    } else if let Some(circuit) = reservation_circuit(&state.relays, relay, Some(&address)) {
                        named_relay_lost(state, relay, std::time::Instant::now(), rand::random::<f64>());
                        reservation_lost(swarm, state, relay, circuit, false);
                    }
                }
            } else if let Some(book) = state.own_addrs.clone().filter(|_| !is_real_interface_addr(&address)) {
                // Work item A: a loopback or virtual interface's address: only its own entries go suspect.
                book.with(|b, now| b.listen_expired(&address, now));
            } else if is_real_interface_addr(&address) && crate::ipv6_announce::rotation_gone(&address, swarm.listeners()) {
                // Work item F (P2 F.2.2): an old temporary IPv6 address gone while its /64 stays: the
                // book lets its entries go; no network change.
                if let Some(book) = &state.own_addrs {
                    book.with(|b, now| b.listen_expired(&address, now));
                }
            } else if is_real_interface_addr(&address) {
                if let Some(book) = &state.own_addrs {
                    book.with(|b, now| b.listen_expired(&address, now));
                }
                // #42: a real interface address went away (roam / interface
                // down) — expire the stale direct external addrs tied to it and
                // arm a debounced rebuild for the new network.
                let remaining: Vec<Multiaddr> = swarm.listeners().cloned().collect();
                if addr_loss_leaves_network(&address, &remaining) {
                    state.last_addr_loss = Some(std::time::Instant::now());
                    // Work item E: the verdicts were about the network just left.
                    if address.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::Ip4(_))) {
                        let now = retry_now(state);
                        if let Some(c) = state.router.as_mut().and_then(|r| r.listen_lost_v4(now)) {
                            router_changed(swarm, state, c);
                        }
                    }
                }
                expire_direct_external_addrs(swarm, state);
                arm_reactive_rebootstrap(state, "expired listen addr");
            }
        }
        SwarmEvent::ListenerClosed { listener_id, addresses, reason } => {
            warn!(?addresses, ?reason, "listener_closed");
            let mut real_interface_closed = false;
            // Work item D, one home connection (22 Dec): the reservation asked over the home's TCP
            // connection was refused (or its listener went): the QUIC connection stays, the move is
            // asked again under the move rule.
            if let Some((id, _, accepted)) = state.tcp_quic_move {
                if id == listener_id {
                    state.tcp_quic_move = None;
                    if !accepted {
                        let now = d_now(state).unwrap_or(0);
                        if let Some(r) = state.tcp_home.as_mut() {
                            r.reservation_moved(false, now);
                        }
                    }
                }
            }
            for addr in &addresses {
                if addr.to_string().contains("/p2p-circuit") {
                    // #42: reservation dropped — no longer held. (Unless another listener of ours
                    // holds the same circuit: work item D's move onto the home's TCP connection holds a
                    // second reservation on that relay until the QUIC one is let go.)
                    if !swarm.listeners().any(|a| a == addr) {
                        state.reserved_circuits.remove(&addr.to_string());
                    }
                    if let Err(e) = &reason {
                        if let Some(hint) = private_relay_hint(&state.relays, addr, &e.to_string()) {
                            if state.relay_hints_given.insert(addr.to_string()) {
                                warn!("{hint}");
                            }
                        }
                    }
                } else {
                    // Work item A: a closed listener's addresses are gone like expired ones.
                    if let Some(book) = &state.own_addrs {
                        book.with(|b, now| b.listen_expired(addr, now));
                    }
                    if is_real_interface_addr(addr) {
                        real_interface_closed = true;
                    }
                }
            }
            let remaining: Vec<Multiaddr> = swarm.listeners().cloned().collect();
            let left_network = addresses.iter().any(|a| addr_loss_leaves_network(a, &remaining));
            // F-5: a closed circuit listener means the reservation dropped or was refused. Schedule
            // one backed-off retry per relay it was on (not one per address it reported), and none
            // for a relay another listener of ours is still on. An immediate re-listen against a
            // flapping or capped relay tight-loops the event loop and spams the relay; the
            // relay_retry_ticker re-listens once the backoff window elapses.
            let refused = reason.as_ref().err().is_some_and(reservation_refused);
            if state.released_listeners.remove(&listener_id) {
                // One we closed ourselves (`release_extra_reservation`): nothing was lost.
                debug!(?listener_id, "released reservation closed");
            } else {
                for (relay, circuit) in relays_to_re_reserve(state, listener_id, &addresses) {
                    // Work item D: this node closed the duplicate the reservation rode; the relay is
                    // still connected (from the listening port): the reservation again there, at once.
                    if take_tcp_reserve_again(state, relay)
                        && request_reservation(swarm, state, relay, circuit.clone(), "tcp repair: the reservation moves to the listening-port connection")
                    {
                        continue;
                    }
                    state.tcp_reserve_gap = None;
                    named_relay_lost(state, relay, std::time::Instant::now(), rand::random::<f64>());
                    reservation_lost(swarm, state, relay, circuit, refused);
                }
            }
            if real_interface_closed {
                // #42: a real interface listener closed (roam / wake) — expire
                // stale direct external addrs and arm a debounced rebuild.
                if left_network {
                    state.last_addr_loss = Some(std::time::Instant::now());
                }
                expire_direct_external_addrs(swarm, state);
                arm_reactive_rebootstrap(state, "listener closed");
            }
        }
        SwarmEvent::ListenerError { error, .. } => {
            warn!(%error, "listener_error");
        }
        SwarmEvent::Dialing { peer_id, connection_id } => {
            debug!(?peer_id, "dialing");
            if let Some(pid) = peer_id {
                state.dials_in_flight.entry(pid).or_default().insert(connection_id);
            }
        }
        _ => {
            trace!("unhandled_swarm_event");
        }
    }
}

/// Whether we're a Kademlia server with no direct external address left (circuits don't count:
/// reaching us through a relay doesn't make us reachable).
fn should_demote_to_client(state: &LoopState) -> bool {
    state.kad_server_mode && !state.external_addrs.iter().any(|a| !a.to_string().contains("/p2p-circuit"))
}

/// Handle Kademlia events.
fn handle_kad_event(
    event: kad::Event,
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
) {
    match event {
        // D-S3: with StoreInserts::FilterBoth, inbound PUTs are NOT auto-stored —
        // we must explicitly accept them, which lets us verify signed records
        // before storing/replicating so this node never amplifies poison.
        kad::Event::InboundRequest { request } => {
            handle_inbound_kad_request(request, swarm, state);
        }
        kad::Event::RoutingUpdated { peer, addresses, is_new_peer, .. } => {
            debug!(%peer, "kademlia routing updated");
            // Diagnostic (target oh_kad_diag): who enters the routing table, and by which address.
            debug!(target: "oh_kad_diag", %peer, is_new_peer, addresses = ?addresses.iter().collect::<Vec<_>>(), "routing table add");
        }
        // Phase 1.2: UnroutablePeer is the strongest signal that a peer
        // should be evicted — Kademlia itself declares it unreachable.
        kad::Event::UnroutablePeer { peer } => {
            if pinned_addrs(state, &peer).is_empty() {
                warn!(%peer, "kademlia reports peer unroutable — dropping route, keeping cache");
            } else {
                // Expected: its only address here is the loopback one Kademlia is not allowed to keep.
                debug!(%peer, "kademlia reports pinned peer unroutable (its loopback address is kept out)");
            }
            // Routing-only: keep `known_peers` (TTL reaper owns lifecycle). Wiping here collapsed
            // multi-model providers whenever Kademlia transiently declared a relayed peer unroutable.
            evict_unreachable_peer(swarm, peer, &[]);
        }
        _ => {
            debug!(?event, "unhandled kademlia event");
        }
    }
}

/// D-S5: the set of relay peer ids this node trusts as circuit hops — the
/// runtime `--bootstrap`/relay peers ∪ the hardcoded `BOOTSTRAP_RELAYS`. A
/// provider's advertised `relay_address` is only injected into the routing table
/// if its relay hop is in this set (so a runtime-configured relay like netcup is
/// accepted while an arbitrary/attacker relay is rejected).
fn trusted_relay_pids(state: &LoopState) -> crate::relay::TrustedRelays {
    let mut trusted = crate::relay::TrustedRelays::default();
    for (pid, addr) in &state.bootstrap_peers {
        trusted.add_for(*pid, addr.clone());
    }
    // The relays this node uses (the production ones only on the public network: a private
    // deployment never dials a circuit through them).
    for addr in &state.relays {
        trusted.add(addr);
    }
    // And the addresses those relays report for themselves (review 2026-10-29: peers reserve
    // through whichever relay address they dialled, which the configured list may not have).
    for (pid, addrs) in state.relay_self_addrs.iter().chain(&state.relay_dialled_addrs) {
        if trusted.contains_peer(pid) {
            for addr in addrs {
                trusted.add_for(*pid, addr.clone());
            }
        }
    }
    trusted
}

/// Which network this node is on ([`crate::relay::network_id`]), as its identify tells peers.
fn our_network_id(state: &LoopState) -> String {
    crate::relay::network_id(&state.bootstrap_peers, on_public_network(state))
}

/// Close the connections only the DHT used, once idle (`kad_idle`): Kademlia dialled them, nothing
/// else of ours uses the peer, and the peer knows such a close isn't a loss. Every
/// [`crate::kad_idle::SWEEP_EVERY`], from the heal tick.
fn drive_kad_idle_close(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let now = std::time::Instant::now();
    let mesh: std::collections::HashSet<PeerId> = swarm.behaviour().gossipsub.all_mesh_peers().copied().collect();
    let relays = trusted_relay_pids(state);
    let pinned: std::collections::HashSet<PeerId> =
        state.pinned.read().unwrap_or_else(|e| e.into_inner()).keys().copied().collect();
    state.quic_close.prune();
    let mut close = Vec::new();
    for (cid, (peer, remote, opened)) in &state.conn_remote_addrs {
        let kad = &swarm.behaviour().kademlia;
        let age = now.saturating_duration_since(*opened);
        let facts = crate::kad_idle::ConnFacts {
            kad_dialled: kad.kad_dialled(cid),
            age,
            since_kad_use: kad.last_activity(peer).map_or(age, |t| now.saturating_duration_since(t)),
            peer_supports: state.kad_idle_peers.contains(peer),
            kept: state.bootstrap_peers.iter().any(|(b, _)| b == peer)
                || relays.contains_peer(peer)
                || pinned.contains(peer)
                || state.lan_dialer.knows(peer)
                || mesh.contains(peer)
                || state.relay_reserved.contains(peer)
                || state.relay_circuits.keys().any(|(src, dst)| src == peer || dst == peer),
            app_used: state.app_peers.wanted(peer),
            in_flight: false,
        };
        // Only for one that would close: whether anything is under way with the peer (ours or its
        // requests, a response being written, a queued forward; review 22 Nov: counting only our
        // own requests let a connection serving a long job be closed under it).
        if crate::kad_idle::should_close(&facts) {
            // ... and nothing arriving: a request whose stream is open but not yet read shows nowhere
            // else (review 23 Nov).
            let busy = peer_busy(state, *peer, |id| swarm.behaviour().grpc_proxy.is_pending_outbound(peer, id))
                || swarm.behaviour().grpc_proxy.oh_receiving_from(peer);
            if !busy {
                close.push((*cid, *peer, remote.clone()));
            }
        }
    }
    for (cid, peer, remote) in close {
        // A QUIC one goes out with the idle close code, so the peer can tell it from a quit.
        state.quic_close.close_as_idle(&peer, &remote);
        if swarm.close_connection(cid) {
            state.idle_closed.insert(cid);
            state.idle_closes += 1;
            debug!(target: "oh_kad_idle", me = %swarm.local_peer_id(), %peer, connection_id = ?cid, "closed an idle Kademlia connection");
        }
    }
}

/// Who uses our relay server (opt-in peer relay), for the idle sweep: a peer with a reservation, and
/// both ends of every open circuit.
fn note_relay_server_use(state: &mut LoopState, event: &libp2p::relay::Event) {
    use libp2p::relay::Event as E;
    match event {
        E::CircuitReqAccepted { src_peer_id, dst_peer_id } => {
            *state.relay_circuits.entry((*src_peer_id, *dst_peer_id)).or_default() += 1;
        }
        E::CircuitClosed { src_peer_id, dst_peer_id, .. } => {
            let pair = (*src_peer_id, *dst_peer_id);
            if let Some(n) = state.relay_circuits.get_mut(&pair) {
                *n -= 1;
                if *n == 0 {
                    state.relay_circuits.remove(&pair);
                }
            }
        }
        E::ReservationReqAccepted { src_peer_id, .. } => {
            state.relay_reserved.insert(*src_peer_id);
        }
        E::ReservationTimedOut { src_peer_id } => {
            state.relay_reserved.remove(src_peer_id);
        }
        _ => {}
    }
}

/// Dial the LAN peers mDNS lists that are due a dial ([`crate::mdns::LanDialer::due`]). On every
/// discovery and on the heal tick, so a peer skipped or backed off is tried again.
fn drive_lan_dials(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    // Phase 2b: while idle the gate would refuse them; they stay due and go once the node wakes.
    if state.idle_gate.is_idle() {
        return;
    }
    // Nothing to gain dialling a peer we already reach over the LAN, or directly by any path.
    let due = state.lan_dialer.due(
        |p| state.local_link_peers.contains_key(p) || state.peer_connections.get(p).is_some_and(|c| c.has_direct()),
        std::time::Instant::now(),
    );
    for (peer_id, addrs) in due {
        // `NotDialing`, not `Disconnected…`: a peer we reach only through a relay is worth a direct
        // LAN connection too.
        let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(peer_id)
            .condition(libp2p::swarm::dial_opts::PeerCondition::NotDialing)
            .addresses(addrs.clone())
            .build();
        let id = opts.connection_id();
        match swarm.dial(opts) {
            Ok(()) => {
                info!(%peer_id, "dialling a peer mDNS found on the LAN");
                state.lan_dialer.dialled(id, peer_id, &addrs);
            }
            Err(e) => debug!(%peer_id, %e, "mDNS peer not dialled"),
        }
    }
}

/// Whether this node is on OpenHydra's public network: its relays include the production ones,
/// which `relay::relay_addrs` adds exactly when `relay::uses_public_network` says so.
fn on_public_network(state: &LoopState) -> bool {
    let production = crate::relay::bootstrap_relay_peer_ids();
    crate::relay::relay_peer_ids(&state.relays).iter().any(|p| production.contains(p))
}

/// The servers whose word on this node's own address counts alone: the bootstraps and relays it
/// uses, and OpenHydra's own while on the public network (the app's map, `crate::observed`, and the
/// verified address book, work item A).
fn observation_servers(state: &LoopState) -> Vec<PeerId> {
    let mut ids: Vec<PeerId> = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);
    ids.extend(crate::relay::relay_peer_ids(&state.relays));
    if on_public_network(state) {
        ids.extend(crate::relay::bootstrap_relay_peer_ids());
    }
    ids
}

/// Work item A: how a connection reaches its peer: directly (the remote IP) or through a relay (the
/// relay's id, from the circuit address on either side of the endpoint).
fn own_addr_link(endpoint: &libp2p::core::ConnectedPoint) -> Option<crate::own_addrs::Link> {
    use libp2p::multiaddr::Protocol;
    let relay_of = |a: &Multiaddr| {
        let mut last = None;
        for p in a.iter() {
            match p {
                Protocol::P2p(id) => last = Some(id),
                Protocol::P2pCircuit => return last,
                _ => {}
            }
        }
        None
    };
    if endpoint.is_relayed() {
        let local = match endpoint {
            libp2p::core::ConnectedPoint::Listener { local_addr, .. } => relay_of(local_addr),
            libp2p::core::ConnectedPoint::Dialer { .. } => None,
        };
        return relay_of(endpoint.get_remote_address()).or(local).map(crate::own_addrs::Link::Relayed);
    }
    multiaddr_ip(endpoint.get_remote_address()).map(crate::own_addrs::Link::Direct)
}

/// Work item A: the address test or a port mapping confirmed `addr` (a direct one).
fn own_addr_confirmed(state: &LoopState, addr: &Multiaddr, kind: crate::own_addrs::ObserverKind) {
    if let Some(book) = &state.own_addrs {
        book.with(|b, now| b.confirmed(addr, kind, now));
    }
}

/// Work item A: a confirmation of `addr` no longer holds.
fn own_addr_unconfirmed(state: &LoopState, addr: &Multiaddr) {
    if let Some(book) = &state.own_addrs {
        book.with(|b, _| b.unconfirmed(addr));
    }
}

/// The test hook's observation (feature `test-hooks`): `addr` reported by an observer of `kind`
/// from `socket`, on a test connection of its own.
#[cfg(feature = "test-hooks")]
fn test_candidate(state: &LoopState, addr: &Multiaddr, kind: crate::own_addrs::ObserverKind, socket: crate::own_addrs::Socket) {
    if let Some(book) = &state.own_addrs {
        book.with(|b, now| {
            if b.test_observation(addr, PeerId::random(), kind, socket, now).is_none() && !matches!(kind, crate::own_addrs::ObserverKind::AddressTest | crate::own_addrs::ObserverKind::PortMapping) {
                tracing::warn!(%addr, "test hook: the address book did not take this address");
            }
        });
    }
}

/// What a trusted relay's identify says about its own addresses that we take as places it's known
/// at: direct ones only, at most [`MAX_RELAY_SELF_ADDRS`]; on the public network global ones only
/// (identify also sends loopback and private listen addresses, and a trusted relay's id in front of
/// one would point queriers at their own machine or LAN).
fn relay_self_addrs(listen_addrs: &[Multiaddr], public_network: bool) -> Vec<Multiaddr> {
    listen_addrs
        .iter()
        .filter(|a| !a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)))
        .filter(|a| !public_network || crate::swarm::routable_on_public_network(a))
        .filter(|a| matches!(a.iter().next(), Some(libp2p::multiaddr::Protocol::Ip4(_) | libp2p::multiaddr::Protocol::Ip6(_))))
        .take(MAX_RELAY_SELF_ADDRS)
        .cloned()
        .collect()
}

/// D-S3: accept-or-drop an inbound Kademlia PUT under `StoreInserts::FilterBoth`.
///
/// With filtering on, libp2p does NOT auto-store inbound records; each arrives
/// here as an `InboundRequest` carrying the record, and we must explicitly write
/// it back to the store to keep it (and let Kad replicate it onward). We verify
/// the signed `PeerRecord` first — a forged/undecodable one is dropped, so this
/// node never stores or re-replicates poison. Provider records carry no
/// signature (the real signed record is fetched + verified on the read side), so
/// they are stored as-is to preserve PEX/provider discovery.
fn handle_inbound_kad_request(
    request: kad::InboundRequest,
    _swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    _state: &mut LoopState,
) {
    match request {
        // Phase 4 (1 Dec 2026): Kademlia holds no model records. A record or provider record sent to
        // us (`FilterBoth` hands each to us to decide) is not stored.
        kad::InboundRequest::PutRecord { source, record: Some(_), .. } => {
            debug!(%source, "kad_put refused: no records are kept (phase 4)");
        }
        kad::InboundRequest::AddProvider { record: Some(provider) } => {
            debug!(provider = %provider.provider, "kad_add_provider refused: no records are kept (phase 4)");
        }
        // Read-side inbound requests (FindNode/GetProvider/GetRecord) need no action.
        _ => {}
    }
}

/// Verify a freshly-learned provider record and make it usable, returning whether it was
/// accepted. Used by the C7 registry-query path (the DHT record-fetch path went with phase 4) so
/// every newly-learned record goes through the identical trust +
/// dialability steps — there is exactly one place that decides "is this record safe to use?":
///
/// * H1 — reject records that fail `verify_peer_record` before trusting any field (DHT/registry
///   poisoning: an unverified record's multiaddr must never reach the routing table).
/// * D-S5 — install the peer's relay-circuit address into Kademlia only if it is safely
///   injectable (names this peer, via a trusted relay), so a signed-but-dishonest address can't
///   seed the routing table with a victim host. Without an installed address `proxy_forward`
///   fails with "no addresses for peer".
/// * Cache the verified record in `known_peers` (feeds the C11 seed / passive discovery).
fn accept_and_install_record(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer_record: &PeerRecord,
) -> bool {
    if let Err(e) = dht::verify_peer_record(peer_record) {
        warn!(%e, "record_rejected: verify failed");
        return false;
    }
    // A stale copy of a provider the bootstraps reported gone: not even its address goes back into
    // the routing table (review 2026-10-30).
    if is_gone_record(&state.gone_providers, peer_record, now_unix_ms()) {
        return false;
    }
    if !peer_record.relay_address.is_empty() && !peer_record.libp2p_peer_id.is_empty() {
        if let Ok(pid) = peer_record.libp2p_peer_id.parse::<PeerId>() {
            let trusted = trusted_relay_pids(state);
            match crate::relay::safe_injectable_circuit_addr(&peer_record.relay_address, &pid, &trusted) {
                // Kept for our own dials to it only (the address book), not put in the routing
                // table: a provider reachable only through a relay doesn't answer DHT requests, and
                // in the table every DHT query nearby would dial it through the relay for nothing
                // and hand it to other peers in FIND_NODE answers (20 Nov; see the identify rule).
                Some(ma) => {
                    let new = swarm.behaviour_mut().address_book.insert(pid, ma.clone());
                    debug!(%pid, %ma, new, "discover_kept_relay_address");
                }
                None => {
                    warn!(%pid, addr = %peer_record.relay_address,
                          "record: rejected non-injectable relay_address (D-S5)");
                }
            }
        }
    }
    let installed = install_known_peer(state, peer_record, now_unix_ms()).is_some();
    if installed {
        if let Ok(pid) = peer_record.libp2p_peer_id.parse::<PeerId>() {
            pursue_v6_holepunch_debounced(swarm, state, pid, "record");
        }
    }
    installed
}

/// C7 command handler: ask a connected bootstrap "who serves `model_id`?". Picks the first
/// bootstrap we currently have a live connection to (bootstraps run the Inbound registry
/// responder and the query rides that existing connection), sends the request, and parks the
/// reply until the response/failure event lands. If no bootstrap is connected there is nothing
/// to ask — reply with an empty `Vec` (best-effort: the caller falls back to whatever passive
/// discovery already returned), not an error.
fn handle_query_registry(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    model_id: &str,
    reply: oneshot::Sender<Result<Vec<DiscoveredPeer>, String>>,
    state: &mut LoopState,
) {
    // Phase 3: the home first (then the nearest others), so a lookup doesn't keep another bootstrap's
    // connection in use.
    // A connection being closed (going idle, an extra the sweep closed) is none: the query would fail
    // with it (review 1 Dec).
    let target = hold_order(state).into_iter().find(|pid| live_connected(swarm, state, pid));
    let Some(pid) = target else {
        // Phase 2b: just woke up, its bootstrap connections still coming: wait for one.
        if state.woke_at.is_some_and(|t| t.elapsed() < crate::on_demand::WAKE_WAIT) && state.registry_waiting.len() < 256 {
            debug!(model_id, "registry: waiting for a bootstrap connection (just woke)");
            state.registry_waiting.push((model_id.to_string(), reply, std::time::Instant::now() + crate::on_demand::WAKE_WAIT));
            return;
        }
        debug!(model_id, "registry: no connected bootstrap to query — returning empty");
        let _ = reply.send(Ok(Vec::new()));
        return;
    };
    let req_id = swarm
        .behaviour_mut()
        .registry_query
        .send_request(&pid, RegistryQuery { model_id: model_id.to_string(), ..Default::default() });
    state.pending_registry.insert(req_id, reply);
    debug!(%pid, model_id, "registry: querying bootstrap");
}

/// Inbound enrollment messages waiting for the agent, shared with its [`crate::handle::EnrollInbox`].
#[derive(Default)]
pub struct EnrollInboxShared {
    pub queue: std::sync::Mutex<std::collections::VecDeque<crate::swarm_enroll::InboundEnroll>>,
    pub ready: std::sync::Condvar,
}

/// C7 event handler (consumer side): route registry request/response events. Responses carry the
/// bootstrap's self-signed provider records — each is re-verified and made dialable via
/// [`accept_and_install_record`] (the bootstrap is not a trust anchor) before being surfaced.
fn handle_registry_query_event(
    event: request_response::Event<RegistryQuery, RegistryReply>,
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
) {
    match event {
        request_response::Event::Message { peer, message } => match message {
            // This node advertises Outbound support only, so it should never receive an inbound
            // query. If a peer sends one anyway, answer empty rather than leave the stream hung.
            // Phase 4 note 1: a peer's snapshot query is answered with a page of the provider records
            // this node knows (fresh ones), within its rate; anything else, and a query over the rate
            // or while idle, empty (as a node that doesn't answer it).
            request_response::Message::Request { request, channel, .. } => {
                let mut reply = RegistryReply::default();
                if let Some(q) = request.sync.as_ref() {
                    let now = std::time::Instant::now();
                    // Review 2 Dec (accepted risk 3): a direct connection a minute old, and one full
                    // read per network an hour, before the per-second limits.
                    let (since, network) = direct_connection_of(state, &peer);
                    if let Some(why) = crate::peer_snapshot::refuse_asker(since, now) {
                        debug!(%peer, why, "snapshot: not answering");
                    } else if !state.idle_gate.is_idle()
                        && state.snapshot_rate.take(peer, now)
                        && network.is_some_and(|n| state.snapshot_hourly.take(&n, now))
                    {
                        let page = state.snapshot_source.page(state.known_peers.values(), q.after.as_ref(), now, now_unix_ms());
                        debug!(%peer, n = page.items.len(), "snapshot: answering a peer");
                        reply.sync = Some(page);
                    }
                } else {
                    debug!(%peer, model = %request.model_id, "registry: a query only bootstraps answer; answering empty");
                }
                let _ = swarm.behaviour_mut().registry_query.send_response(channel, reply);
            }
            request_response::Message::Response { request_id, response } => {
                if let Some(server_ms) = response.server_time_ms {
                    note_server_time(state, peer, server_ms);
                }
                if let Some((asked, pages, after)) = state.pending_snapshots.remove(&request_id) {
                    snapshot_arrived(swarm, state, asked, pages, after, response.sync);
                    return;
                }
                if state.discover_by_request.contains_key(&request_id) {
                    for rec in &response.records {
                        accept_and_install_record(swarm, state, rec);
                    }
                    finish_discover_lookup(swarm, state, request_id, response.retry_after_s.is_none());
                    return;
                }
                if state.pending_catalogue.remove(&request_id).is_some() {
                    catalogue_page_arrived(swarm, state, peer, response.catalogue, response.retry_after_s, std::time::Instant::now());
                    return;
                }
                if let Some(reply) = state.pending_registry.remove(&request_id) {
                    let mut verified: Vec<PeerRecord> = Vec::new();
                    for rec in response.records {
                        if accept_and_install_record(swarm, state, &rec) {
                            verified.push(rec);
                        }
                    }
                    debug!(%peer, returned = verified.len(), "registry: query answered");
                    let peers = discovered_from_records(state, &verified);
                    let _ = reply.send(Ok(peers));
                }
            }
        },
        request_response::Event::OutboundFailure { peer, request_id, error, .. } => {
            if state.pending_snapshots.remove(&request_id).is_some() {
                debug!(%peer, %error, "snapshot: query failed");
                return;
            }
            if state.discover_by_request.contains_key(&request_id) {
                debug!(%peer, %error, "discover: registry lookup failed");
                finish_discover_lookup(swarm, state, request_id, false);
                return;
            }
            if state.pending_catalogue.remove(&request_id).is_some() {
                debug!(%peer, %error, "catalogue: query failed");
                pull_failed(swarm, state, std::time::Instant::now());
                return;
            }
            if let Some(reply) = state.pending_registry.remove(&request_id) {
                let _ = reply.send(Err(format!("registry query to {peer} failed: {error}")));
            }
        }
        request_response::Event::InboundFailure { .. }
        | request_response::Event::ResponseSent { .. } => {}
    }
}

/// A re-publish of our provider records for LAN peers that just subscribed: due a moment after the
/// first one (so its gossip subscription is in place), at most once per [`LAN_ANNOUNCE_EVERY`].
#[derive(Debug, Default)]
struct LanAnnounce {
    due: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
}

/// How long after a LAN peer subscribes our records go out.
const LAN_ANNOUNCE_DELAY: std::time::Duration = std::time::Duration::from_millis(1500);
/// At most one LAN re-publish per this long (a burst of joins is one re-publish).
const LAN_ANNOUNCE_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

fn note_lan_subscriber(a: &mut LanAnnounce, now: std::time::Instant) {
    if a.due.is_some() {
        return;
    }
    let earliest = a.last.map_or(now, |l| l + LAN_ANNOUNCE_EVERY);
    a.due = Some(earliest.max(now + LAN_ANNOUNCE_DELAY));
}

/// Whether the LAN re-publish is due at `now` (it then counts as done).
fn lan_announce_due(a: &mut LanAnnounce, now: std::time::Instant) -> bool {
    match a.due {
        Some(d) if now >= d => {
            a.due = None;
            a.last = Some(now);
            true
        }
        _ => false,
    }
}

/// Re-publish this node's own provider records on the gossip topic (a LAN peer just joined).
fn drive_lan_announce(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    if !lan_announce_due(&mut state.lan_announce, std::time::Instant::now()) {
        return;
    }
    let own: Vec<PeerRecord> =
        state.known_peers.values().filter(|r| r.libp2p_peer_id == state.local_libp2p).cloned().collect();
    if !own.is_empty() {
        debug!(n = own.len(), "provider_pex: re-publishing for a LAN peer that just joined");
    }
    for record in &own {
        publish_provider_pex(swarm, record);
    }
}

/// C7-flicker fix: the `known_peers` cache key. Keyed by **`(node, model_id)`**, not the node
/// alone — a single provider node announces one record PER model it serves, so keying on the node
/// made each model clobber the previous one and a multi-model provider could only ever surface ONE
/// model at a time (it flickered between them). The node is its **libp2p** peer id: verified
/// against the record's key and full-length, where the 64-bit OpenHydra id can be shared by two
/// keys found to collide, which would let one provider's entry shadow the other's. (The OpenHydra
/// id only if a record somehow has no libp2p id.) The unit separator can't appear in either id or a
/// model handle, so the composite is unambiguous.
fn known_peer_key(record: &PeerRecord) -> String {
    let node = if record.libp2p_peer_id.is_empty() { &record.peer_id } else { &record.libp2p_peer_id };
    format!("{}\u{1f}{}", node, record.model_id)
}

/// Convert a PeerRecord into a DiscoveredPeer.
fn record_to_discovered(r: &PeerRecord) -> DiscoveredPeer {
    // Prefer IPv4 host, fall back to IPv6 if empty.
    let effective_host = if r.host.is_empty() && !r.host_ipv6.is_empty() {
        r.host_ipv6.clone()
    } else {
        r.host.clone()
    };
    let reachable_address = if r.requires_relay && !r.relay_address.is_empty() {
        r.relay_address.clone()
    } else {
        format!("{}:{}", effective_host, r.port)
    };
    DiscoveredPeer {
        peer_id: r.peer_id.clone(),
        libp2p_peer_id: r.libp2p_peer_id.clone(),
        host: effective_host,
        host_ipv6: r.host_ipv6.clone(),
        port: r.port,
        model_id: r.model_id.clone(),
        layer_start: r.layer_start,
        layer_end: r.layer_end,
        total_layers: r.total_layers,
        nat_type: r.nat_type.clone(),
        requires_relay: r.requires_relay,
        relay_address: r.relay_address.clone(),
        runtime_backend: r.runtime_backend.clone(),
        runtime_model_id: r.runtime_model_id.clone(),
        // protocol.md §4 (M1.2) — carry the capability fields through discover().
        canonical_model_id: r.canonical_model_id.clone(),
        context_length: r.context_length,
        max_output_tokens: r.max_output_tokens,
        throughput_tok_s: r.throughput_tok_s,
        queue_depth: r.queue_depth,
        hardware_class: r.hardware_class.clone(),
        load_pct: r.load_pct,
        reputation_score: r.reputation_score,
        // M2.1 — carry the provider's ed25519 public key (hex) so the consumer can
        // address a co-signed receipt at its identity after a whole-model route.
        public_key: r.public_key.clone(),
        reachable_address,
        // R-DHT-8: liveness is stamped by `maybe_reply_discover` (which has the
        // live connection table); default false here.
        connected: false,
        // A public (DHT) discovery is never a private-swarm route.
        swarm_public_key: String::new(),
        // Nor a holder-card route.
        holder_key: String::new(),
        // The link the record states, when this build reads it (a value without `source:` never is).
        source: crate::source_link::from_record_value(&r.runtime_model_id).map(|l| l.to_link()).unwrap_or_default(),
        announced_ms: r.updated_unix_ms,
    }
}


/// R-DHT-2 (server-mode promotion gate): is this multiaddr a *globally reachable*
/// direct address — one we may safely confirm as external and thereby promote
/// ourselves into a Kademlia **server**?
///
/// libp2p-kad 0.46 runs in automatic mode: the instant the swarm has ANY
/// confirmed external address, Kademlia flips to `Mode::Server` (stores records,
/// answers queries). Confirming a non-routable address therefore advertises us as
/// a server reachable at an address no remote node can actually dial — queries
/// routed to us **black-hole**, degrading the DHT for everyone (the exact failure
/// §2 of the remediation plan forbids).
///
/// So we confirm ONLY addresses in a globally-routable IP range:
/// * IPv4 — reject private (RFC1918), CGNAT (100.64/10), loopback, link-local,
///   unspecified, broadcast, documentation. A NAT'd peer's LAN listen addr
///   (`192.168.x`, `10.x`) is rejected here — it must NOT promote us to server.
/// * IPv6 — reject loopback, unspecified, link-local (fe80::/10), unique-local
///   (fc00::/7 ULA), documentation (2001:db8::/32). A global IPv6 is accepted —
///   it is normally un-NATed and the underrated near-term reachability win (R-DHT-3).
/// * Any `/p2p-circuit` address — reject. A relay forwarding for us is not us
///   being reachable.
///
/// This gate decides *eligibility* only. The actual promotion is still driven by
/// confirmation events: a global listen/observed address plus an AutoNAT `Public`
/// verdict (full/restricted-cone NAT and public hosts reach `Public`; symmetric
/// NAT / CGNAT reach `Private` and stay clients — §2).
/// Whether `addr` is a directly globally-routable address (rejects circuit, private,
/// CGNAT, loopback, link-local, ULA, and documentation ranges). Shared with the bootstrap
/// binary, which uses it to confirm its public *listen* addresses as external (a bootstrap
/// is unambiguously public, so unlike a peer it may trust its listen addrs — see
/// `bootstrap_bin`'s `NewListenAddr` handler).
/// Tier-2 connection-reversal candidates: from a peer's advertised `listen_addrs`,
/// the globally-routable, locally-dialable direct addresses to reverse-dial — minus
/// any already handled elsewhere (`already_dialed`, e.g. the QUIC-v6 hole-punch set).
/// Drops `/p2p-circuit` explicitly, plus (via `is_globally_reachable_addr`) private,
/// CGNAT, loopback, link-local and ULA ranges; and IPv6 on a v6-incapable host.
fn reversal_candidate_addrs(
    listen_addrs: &[Multiaddr],
    ipv6_capable: bool,
    already_dialed: &[Multiaddr],
) -> Vec<Multiaddr> {
    listen_addrs
        .iter()
        .filter(|a| !already_dialed.contains(a))
        .filter(|a| !a.to_string().contains("p2p-circuit"))
        .filter(|a| ipv6_capable || !is_ipv6_multiaddr(a))
        .filter(|a| is_globally_reachable_addr(a))
        .take(MAX_IDENTIFY_DIAL_ADDRS)
        .cloned()
        .collect()
}

#[cfg(test)]
mod reversal_tests {
    use super::*;

    fn ma(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    #[test]
    fn reversal_candidates_keep_only_routable_dialable_new_addrs() {
        let listen = vec![
            ma("/ip4/1.1.1.1/udp/4001/quic-v1"),            // public v4 → keep
            ma("/ip4/192.168.1.5/tcp/4001"),                // private → drop
            ma("/ip4/100.64.0.9/udp/4001/quic-v1"),         // CGNAT → drop
            ma("/ip6/2606:4700:4700::1111/udp/4001/quic-v1"), // public v6
            ma("/ip4/45.79.190.172/tcp/4001/p2p-circuit"),  // relay circuit → drop
        ];

        // v6-capable host, nothing pre-dialed → keep both public addrs.
        let got = reversal_candidate_addrs(&listen, true, &[]);
        assert!(got.contains(&ma("/ip4/1.1.1.1/udp/4001/quic-v1")));
        assert!(got.contains(&ma("/ip6/2606:4700:4700::1111/udp/4001/quic-v1")));
        assert_eq!(got.len(), 2);

        // v6-incapable host drops the v6 addr.
        let got4 = reversal_candidate_addrs(&listen, false, &[]);
        assert_eq!(got4, vec![ma("/ip4/1.1.1.1/udp/4001/quic-v1")]);

        // Already-dialed addrs are excluded (no double-dial vs the QUIC-v6 path).
        let pre = vec![ma("/ip6/2606:4700:4700::1111/udp/4001/quic-v1")];
        let got_excl = reversal_candidate_addrs(&listen, true, &pre);
        assert_eq!(got_excl, vec![ma("/ip4/1.1.1.1/udp/4001/quic-v1")]);
    }
}

pub fn is_globally_reachable_addr(addr: &Multiaddr) -> bool {
    reachable_addr_check(addr, SIM_172_16_IS_PUBLIC.load(std::sync::atomic::Ordering::Relaxed))
}

static SIM_172_16_IS_PUBLIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Simulator only (`oh_sim --vpc-is-public`): count 172.16.0.0/12 as globally reachable for every
/// node this process starts. The AWS simulation puts its "public" nodes on VPC addresses
/// (172.31.x), which [`is_globally_reachable_addr`] treats as private, so no simulated agent was ever promoted to a
/// DHT server and the simulated DHT was only the bootstraps (20 Nov). 10/8 and 192.168/16 stay
/// private: the simulation's NAT homes (10.x) and home LANs keep behaving as they do for real. Not
/// reachable from the agent's command line; a process-wide setting like [`crate::node::disable_mdns`].
pub fn sim_treat_172_16_as_public() {
    SIM_172_16_IS_PUBLIC.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// [`is_globally_reachable_addr`], with 172.16.0.0/12 counted as public when `vpc_public`.
fn reachable_addr_check(addr: &Multiaddr, vpc_public: bool) -> bool {
    if addr.to_string().contains("/p2p-circuit") {
        return false;
    }
    let mut saw_ip = false;
    for proto in addr.iter() {
        match proto {
            libp2p::multiaddr::Protocol::Ip4(ip) => {
                saw_ip = true;
                // 100.64.0.0/10 — carrier-grade NAT (RFC6598). Not in std's
                // is_private(), but just as un-routable from the public internet.
                let o = ip.octets();
                let is_cgnat = o[0] == 100 && (o[1] & 0xc0) == 64;
                let sim_public = vpc_public && o[0] == 172 && (o[1] & 0xf0) == 16;
                if (ip.is_private() && !sim_public)
                    || ip.is_loopback()
                    || ip.is_link_local()
                    || ip.is_unspecified()
                    || ip.is_broadcast()
                    || ip.is_documentation()
                    || is_cgnat
                {
                    return false;
                }
            }
            libp2p::multiaddr::Protocol::Ip6(ip) => {
                saw_ip = true;
                let seg = ip.segments();
                let is_link_local = (seg[0] & 0xffc0) == 0xfe80; // fe80::/10
                let is_unique_local = (seg[0] & 0xfe00) == 0xfc00; // fc00::/7
                let is_documentation = seg[0] == 0x2001 && seg[1] == 0x0db8; // 2001:db8::/32
                if ip.is_loopback()
                    || ip.is_unspecified()
                    || is_link_local
                    || is_unique_local
                    || is_documentation
                {
                    return false;
                }
            }
            _ => {}
        }
    }
    saw_ip
}

/// R-DHT-4: decide which UPnP-mapped external addresses to re-assert this tick.
///
/// Returns the tracked UPnP addresses that have dropped out of the swarm's
/// `confirmed` external set (so re-adding them is meaningful, not a redundant
/// re-confirmation) — **but an empty list whenever AutoNAT currently holds a
/// `Private` verdict**. A genuinely-broken port map keeps AutoNAT at `Private`,
/// so suppressing the re-assert there is what stops a black hole from being
/// re-promoted; once AutoNAT clears (Public/Unknown) the address is restored.
fn upnp_addrs_to_reassert(
    upnp: &std::collections::HashSet<Multiaddr>,
    confirmed: &std::collections::HashSet<Multiaddr>,
    autonat_private: bool,
) -> Vec<Multiaddr> {
    if autonat_private {
        return Vec::new();
    }
    upnp.iter()
        .filter(|a| !confirmed.contains(*a))
        .cloned()
        .collect()
}

/// Extract an IP string from a multiaddr like `/ip4/1.2.3.4/tcp/4001`.
fn extract_ip_from_multiaddr(addr: &Multiaddr) -> Option<String> {
    for proto in addr.iter() {
        match proto {
            libp2p::multiaddr::Protocol::Ip4(ip) => return Some(ip.to_string()),
            libp2p::multiaddr::Protocol::Ip6(ip) => return Some(ip.to_string()),
            _ => {}
        }
    }
    None
}

/// An address that isn't a host's on the public internet: on this machine or a private network
/// (loopback, unspecified, RFC 1918, CGNAT 100.64/10, link-local, IPv6 unique-local), or one the
/// special-purpose registries mark as not globally reachable (review 7 Dec, C1: a provider's signed
/// locator could make members send QUIC packets to a multicast group on their own network): IPv4
/// 0/8, 192.0.0/24, the documentation ranges (192.0.2/24, 198.51.100/24, 203.0.113/24), 198.18/15,
/// multicast 224/4 and 240/4 (broadcast with it); IPv6 multicast ff00::/8, documentation
/// 2001:db8::/32 and 3fff::/20, discard-only 100::/64, local-use NAT64 64:ff9b:1::/48; and NAT64
/// 64:ff9b::/96, 6to4 2002::/16 and IPv4-mapped addresses judged by the IPv4 address they carry.
pub(crate) fn is_non_global_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || (o[0] == 100 && (o[1] & 0xc0) == 64)
                || o[0] == 0
                || (o[0], o[1], o[2]) == (192, 0, 0)
                || (o[0], o[1], o[2]) == (192, 0, 2)
                || (o[0], o[1], o[2]) == (198, 51, 100)
                || (o[0], o[1], o[2]) == (203, 0, 113)
                || (o[0] == 198 && (o[1] & 0xfe) == 18)
                || v4.is_multicast()
                || o[0] >= 240
        }
        std::net::IpAddr::V6(v6) => {
            let s = v6.segments();
            let carried = |hi: u16, lo: u16| std::net::Ipv4Addr::new((hi >> 8) as u8, hi as u8, (lo >> 8) as u8, lo as u8);
            v6.is_loopback()
                || v6.is_unspecified()
                || (s[0] & 0xfe00) == 0xfc00
                || (s[0] & 0xffc0) == 0xfe80
                || (s[0] & 0xff00) == 0xff00
                || (s[0], s[1]) == (0x2001, 0x0db8)
                // Teredo (2001::/32): a tunnel, not this device's own reach (work item F, P2 F.2.3).
                || (s[0], s[1]) == (0x2001, 0x0000)
                || (s[0] & 0xfff0) == 0x3ff0
                || s[..4] == [0x0100, 0, 0, 0]
                || s[..3] == [0x0064, 0xff9b, 0x0001]
                || (s[..6] == [0x0064, 0xff9b, 0, 0, 0, 0] && is_non_global_ip(carried(s[6], s[7]).into()))
                || (s[0] == 0x2002 && is_non_global_ip(carried(s[1], s[2]).into()))
                || v6.to_ipv4_mapped().is_some_and(|v4| is_non_global_ip(v4.into()))
        }
    }
}

/// Whether a connection (by its remote address) is over loopback or a private network, not a relay.
fn is_local_link(addr_str: &str, ip: Option<&str>) -> bool {
    !addr_str.contains("p2p-circuit") && ip.and_then(|i| i.parse::<std::net::IpAddr>().ok()).is_some_and(is_non_global_ip)
}

/// Circuit addresses a peer's identify may add to the routing table (per peer, at most).
const MAX_IDENTIFY_CIRCUIT_ADDRS: usize = 8;
/// A trusted relay's own addresses taken from its identify (per relay, at most).
const MAX_RELAY_SELF_ADDRS: usize = 16;
/// Direct addresses kept from a peer's identify for our own dials to it (per peer, at most).
const MAX_IDENTIFY_DIAL_ADDRS: usize = 4;
/// Claimed IPv6 QUIC addresses dialled per hole-punch attempt (per peer, at most).
const MAX_HOLEPUNCH_V6_ADDRS: usize = 2;

/// A peer's circuit addresses from its identify, through a relay we use (the D-S5 check signed
/// records go through), so a peer behind a home router stays reachable. Kept for our own dials only
/// (the address book); the routing table takes no circuit (`swarm::kad_address_filter`, 21 Nov).
fn identify_routing_addrs(
    listen_addrs: &[Multiaddr],
    peer: &PeerId,
    trusted_relays: &crate::relay::TrustedRelays,
    ipv6_capable: bool,
) -> Vec<Multiaddr> {
    let mut out: Vec<Multiaddr> = Vec::new();
    for a in listen_addrs.iter().filter(|a| ipv6_capable || !is_ipv6_multiaddr(a)) {
        if let Some(ma) = crate::relay::safe_injectable_circuit_addr(&a.to_string(), peer, trusted_relays) {
            if !out.contains(&ma) {
                out.push(ma);
            }
        }
        if out.len() >= MAX_IDENTIFY_CIRCUIT_ADDRS {
            break;
        }
    }
    out
}

/// The direct addresses from a peer's identify kept for our own dials to it: only on the IP the
/// connection really comes from (`conn_addr`; none for a relayed one), so a peer can only point at
/// itself, and only admissible ones (a LAN peer's LAN address is fine for a LAN dial).
/// The routing-table addresses a peer's identify gives: for a DHT server, its direct addresses on its
/// connection's IP ([`identify_dial_addrs`]) that are globally reachable (others will dial them from
/// elsewhere); nothing for a peer that doesn't serve the DHT.
/// On a private network (`public_network` false) any of them, as Kademlia's own address filter
/// takes (review 22 Nov: a 10.x deployment otherwise got no routing entries this way).
fn kad_addrs_from_identify(serves_dht: bool, public_network: bool, direct: &[Multiaddr]) -> Vec<Multiaddr> {
    if !serves_dht {
        return Vec::new();
    }
    direct.iter().filter(|a| !public_network || is_globally_reachable_addr(a)).cloned().collect()
}

/// Whether a connection's close `cause` says the peer closed it: over QUIC, an application close
/// (a crashed process sends none: its connections time out, which is a loss); over TCP, the
/// peer's end of the socket closing (yamux's orderly end, a broken pipe, a reset). TCP cannot tell
/// a close the peer meant from its process dying (the kernel closes the socket either way): such a
/// crash counts as a close here, and the peer goes with the bootstraps' gone notice, its records'
/// age or Kademlia's failed dials. A timeout (the host vanished or moved) or our own close is not.
/// Whether a close by the peer counts as an idle close (`kad_idle`): one it meant
/// ([`closed_by_peer`]), and over QUIC, from a peer that closes idle connections with its own code
/// (`code_known`, [`crate::kad_idle::CODE_TOKEN`]), one with that code. TCP (yamux) has no code.
fn closed_as_idle_by_peer(cause: Option<&libp2p::swarm::ConnectionError>, code_known: bool) -> bool {
    if code_known {
        if let Some(libp2p::swarm::ConnectionError::IO(e)) = cause {
            if let Some(libp2p::quic::Error::Connection(c)) = muxer_error(e).and_then(|i| i.downcast_ref::<libp2p::quic::Error>()) {
                return c.application_code() == Some(u64::from(crate::kad_idle::IDLE_CLOSE_CODE));
            }
        }
    }
    closed_by_peer(cause)
}

/// The muxer's own error under a connection's IO error, through any `io::Error` layers a transport
/// wrapper added.
fn muxer_error(e: &std::io::Error) -> Option<&(dyn std::error::Error + Send + Sync + 'static)> {
    let mut inner = e.get_ref()?;
    while let Some(io) = inner.downcast_ref::<std::io::Error>() {
        inner = io.get_ref()?;
    }
    Some(inner)
}

/// Whether the swarm closed a connection because nothing kept it alive for the idle timeout.
fn closed_by_own_idle_timeout(cause: Option<&libp2p::swarm::ConnectionError>) -> bool {
    matches!(cause, Some(libp2p::swarm::ConnectionError::KeepAliveTimeout))
}

/// Whether a connection's close (by `cause`) was for being idle, from its cause alone: our own idle
/// timeout, or a relayed connection the peer closed on purpose (the peer's idle timeout; review 30
/// Nov). A direct connection the peer closed counts only through `kad_idle` (the caller).
fn close_is_idle(relayed: bool, cause: Option<&libp2p::swarm::ConnectionError>) -> bool {
    closed_by_own_idle_timeout(cause) || (relayed && closed_by_peer(cause))
}

fn closed_by_peer(cause: Option<&libp2p::swarm::ConnectionError>) -> bool {
    let Some(libp2p::swarm::ConnectionError::IO(e)) = cause else { return false };
    let Some(inner) = muxer_error(e) else { return false };
    if let Some(q) = inner.downcast_ref::<libp2p::quic::Error>() {
        return matches!(q, libp2p::quic::Error::Connection(c) if c.closed_by_peer());
    }
    // yamux: its orderly end has only its text to go by; a socket error is in its source chain.
    if inner.to_string() == "connection is closed" {
        return true;
    }
    let mut source = inner.source();
    while let Some(err) = source {
        if let Some(io) = err.downcast_ref::<std::io::Error>() {
            // Windows reports a TCP peer's close as "connection aborted" (10053; Windows run 10 Dec).
            return matches!(
                io.kind(),
                std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::UnexpectedEof
            );
        }
        source = err.source();
    }
    false
}

/// Whether the peer ended the connection on purpose: [`closed_by_peer`] without the socket errors
/// (a reset, a broken pipe, an end of stream with no orderly close), which a network blip causes as
/// well. Phase 3 takes a bootstrap that ends our connection soon after it came up as full; a blip
/// must not count (review 1 Dec).
fn closed_orderly_by_peer(cause: Option<&libp2p::swarm::ConnectionError>) -> bool {
    let Some(libp2p::swarm::ConnectionError::IO(e)) = cause else { return false };
    let Some(inner) = muxer_error(e) else { return false };
    if let Some(q) = inner.downcast_ref::<libp2p::quic::Error>() {
        return matches!(q, libp2p::quic::Error::Connection(c) if c.closed_by_peer());
    }
    inner.to_string() == "connection is closed"
}

fn identify_dial_addrs(
    listen_addrs: &[Multiaddr],
    conn_addr: Option<&Multiaddr>,
    local_link: bool,
    ipv6_capable: bool,
) -> Vec<Multiaddr> {
    let Some(conn_ip) = conn_addr.and_then(multiaddr_ip) else { return Vec::new() };
    listen_addrs
        .iter()
        .filter(|a| !a.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit)))
        .filter(|a| ipv6_capable || !is_ipv6_multiaddr(a))
        .filter(|a| identify_addr_admissible(a, local_link))
        .filter(|a| multiaddr_ip(a) == Some(conn_ip))
        .take(MAX_IDENTIFY_DIAL_ADDRS)
        .cloned()
        .collect()
}

/// A peer's claimed IPv6 QUIC addresses worth a hole-punch dial: global unicast only (no loopback,
/// unique-local, link-local, multicast, documentation or IPv4-mapped), never a circuit, at most
/// [`MAX_HOLEPUNCH_V6_ADDRS`].
fn holepunch_v6_addrs(listen_addrs: &[Multiaddr]) -> Vec<Multiaddr> {
    use libp2p::multiaddr::Protocol;
    listen_addrs
        .iter()
        .filter(|a| {
            let mut v6 = None;
            let mut quic = false;
            for p in a.iter() {
                match p {
                    Protocol::Ip6(ip) => v6 = Some(ip),
                    Protocol::QuicV1 => quic = true,
                    Protocol::P2pCircuit | Protocol::Ip4(_) => return false,
                    _ => {}
                }
            }
            quic && v6.is_some_and(|ip| {
                let seg = ip.segments();
                !(ip.is_loopback()
                    || ip.is_unspecified()
                    || ip.is_multicast()
                    || ip.to_ipv4_mapped().is_some()
                    || (seg[0] & 0xfe00) == 0xfc00
                    || (seg[0] & 0xffc0) == 0xfe80
                    || (seg[0] == 0x2001 && seg[1] == 0x0db8))
            })
        })
        .take(MAX_HOLEPUNCH_V6_ADDRS)
        .cloned()
        .collect()
}

/// A hole-punch dial to a claimed address that only counts if this very peer answers.
fn holepunch_dial_opts(peer: PeerId, addr: Multiaddr) -> libp2p::swarm::dial_opts::DialOpts {
    use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
    DialOpts::peer_id(peer).addresses(vec![addr]).condition(PeerCondition::Always).build()
}

/// The IP in a multiaddr, if it has one.
fn multiaddr_ip(addr: &Multiaddr) -> Option<std::net::IpAddr> {
    addr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::Ip4(ip) => Some(ip.into()),
        libp2p::multiaddr::Protocol::Ip6(ip) => Some(ip.into()),
        _ => None,
    })
}

/// Whether a peer's identify listen address goes into the routing table, where other nodes learn it
/// and dial it. A local-only transport (a Unix socket, memory) never does; an unspecified address
/// never does; a loopback or private-network address only from a peer we reach over loopback or the
/// same private network (`local_link`) — from anyone else it would point other nodes at their own
/// machine or LAN.
fn identify_addr_admissible(addr: &Multiaddr, local_link: bool) -> bool {
    use libp2p::multiaddr::Protocol;
    let mut ip = None;
    for p in addr.iter() {
        match p {
            Protocol::Unix(_) | Protocol::Memory(_) => return false,
            Protocol::Ip4(v4) if ip.is_none() => ip = Some(std::net::IpAddr::V4(v4)),
            Protocol::Ip6(v6) if ip.is_none() => ip = Some(std::net::IpAddr::V6(v6)),
            _ => {}
        }
    }
    match ip {
        Some(ip) if ip.is_unspecified() => false,
        Some(ip) if is_non_global_ip(ip) => local_link,
        _ => true,
    }
}

/// Extract an IP string from a multiaddr string representation.
/// Parses `/ip4/1.2.3.4/...` or `/ip6/::1/...` without requiring
/// a full Multiaddr parse (which can fail on partial addresses).
fn extract_ip_from_multiaddr_str(addr_str: &str) -> Option<String> {
    for segment in addr_str.split('/') {
        // The IP follows "/ip4/" or "/ip6/" — grab the next segment.
        if segment == "ip4" || segment == "ip6" {
            continue;
        }
        // Check if this segment looks like an IPv4 address.
        if segment.contains('.') && segment.chars().all(|c| c.is_ascii_digit() || c == '.') {
            return Some(segment.to_string());
        }
        // Check if this looks like an IPv6 address (contains colons).
        if segment.contains(':') && !segment.contains("p2p") {
            return Some(segment.to_string());
        }
    }
    // Fallback: try parsing as full multiaddr.
    if let Ok(addr) = addr_str.parse::<Multiaddr>() {
        return extract_ip_from_multiaddr(&addr);
    }
    None
}

// ── gRPC proxy event handling ─────────────────────────────────────────

/// Most proxy requests out to one peer at once (#31). A connection carries at most
/// [`crate::proxy::MAX_CONCURRENT_STREAMS`] requests both ways together, and past it libp2p fails
/// the request ("max sub-streams reached"); held stream polls (long-poll) and queued opens each
/// keep one open for seconds. Below that, leaving room for the peer's requests to us; more wait
/// here for one to finish.
const MAX_PROXY_INFLIGHT_PER_PEER: usize = crate::proxy::MAX_CONCURRENT_STREAMS * 3 / 4;
/// Most proxy requests waiting for one peer; past it a request fails at once.
const MAX_PROXY_WAITING_PER_PEER: usize = 1024;

/// A proxy request waiting for a free slot to its peer: the bytes, and where its reply goes
/// (`None`: fire-and-forget).
type WaitingProxy = (Vec<u8>, Option<oneshot::Sender<Result<Vec<u8>, String>>>);

/// libp2p's error for a request refused because its connection already carries as many as it may.
fn is_local_stream_limit(e: &std::io::Error) -> bool {
    e.to_string().contains("max sub-streams reached")
}

/// multistream-select's error for a peer that refused the protocol: with lazy negotiation (the
/// patched swarm, for OpenHydra's request protocols) it arrives as an I/O error once the reply is
/// read, not as `UnsupportedProtocols`.
fn is_negotiation_refusal(e: &std::io::Error) -> bool {
    e.to_string().contains("Protocol negotiation failed")
}

/// Marks a proxy failure whose request never reached the peer's application, so the caller knows
/// nothing was started there (the consumer then neither resumes nor closes a stream).
pub const NEVER_SENT: &str = "(request never sent)";

/// The error text a failed proxy request is answered with: its failure, marked [`NEVER_SENT`] when
/// the request can't have reached the peer's application.
fn proxy_failure_text(error: &request_response::OutboundFailure) -> String {
    let never_sent = match error {
        request_response::OutboundFailure::DialFailure | request_response::OutboundFailure::UnsupportedProtocols => true,
        request_response::OutboundFailure::Io(e) => is_local_stream_limit(e) || is_negotiation_refusal(e),
        _ => false,
    };
    if never_sent {
        format!("proxy outbound: {error:?} {NEVER_SENT}")
    } else {
        format!("proxy outbound: {error:?}")
    }
}

/// Send a proxy request to `peer` now, or queue it until one of the peer's in-flight requests
/// finishes when [`MAX_PROXY_INFLIGHT_PER_PEER`] are out (#31).
fn send_proxy_request(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    data: Vec<u8>,
    reply: Option<oneshot::Sender<Result<Vec<u8>, String>>>,
) {
    state.app_peers.note(peer);
    // Work item C, trigger 2: a request goes out.
    retry_used(swarm, state, peer, true);
    if state.proxy_inflight.get(&peer).copied().unwrap_or(0) >= proxy_slots(state, peer) {
        let waiting = state.proxy_waiting.entry(peer).or_default();
        if waiting.len() >= MAX_PROXY_WAITING_PER_PEER {
            if let Some(reply) = reply {
                let _ = reply.send(Err("proxy_forward: too many requests waiting for this peer".into()));
            }
            return;
        }
        debug!(%peer, waiting = waiting.len() + 1, "proxy request waits for a free slot to its peer");
        waiting.push_back((data, reply));
        return;
    }
    dispatch_proxy_request(swarm, state, peer, data, reply, true);
}

/// Send a proxy request to `peer` now. When `resendable`, a copy is kept with the connection it went
/// out on, so a refusal of that connection can send it once more ([`take_resend`]); a resend itself
/// isn't (adversarial review 29 Nov: a resent request could be resent again, without end). A resend
/// skips the wait for a free slot: it held one already, and waiting would lose that it was resent.
fn dispatch_proxy_request(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    data: Vec<u8>,
    reply: Option<oneshot::Sender<Result<Vec<u8>, String>>>,
    resendable: bool,
) {
    let copy = resend_copy(&data, resendable, reply.is_some());
    let req_id = swarm.behaviour_mut().grpc_proxy.send_request(&peer, ProxyRequest(data));
    if let Some(copy) = copy {
        // The connection it went out on (none yet while request-response waits for one: filled in
        // when the connection comes, `note_request_connections`).
        let conn = swarm.behaviour().grpc_proxy.oh_connection_of(&peer, &req_id);
        state.resendable.insert(req_id, (copy, std::time::Instant::now(), conn));
    }
    *state.proxy_inflight.entry(peer).or_default() += 1;
    state.proxy_request_peer.insert(req_id, peer);
    if let Some(reply) = reply {
        state.pending_proxy.insert(req_id, reply);
    }
}

/// The copy of a proxy request kept for a resend: none for a request that is itself a resend (at
/// most one resend), one past [`RESENDABLE_MAX_BYTES`], or a fire-and-forget one (`answered` false):
/// a resend needs the caller's reply channel, so its copy could never be used (adversarial review
/// 29 Nov).
fn resend_copy(data: &[u8], resendable: bool, answered: bool) -> Option<Vec<u8>> {
    (resendable && answered && data.len() <= RESENDABLE_MAX_BYTES).then(|| data.to_vec())
}

/// A connection to `peer` came up: the requests kept for a resend that waited for one now know the
/// connection they went out on.
fn note_request_connections(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, peer: PeerId) {
    let grpc = &swarm.behaviour().grpc_proxy;
    let peers = &state.proxy_request_peer;
    let now = std::time::Instant::now();
    for (id, (_, at, conn)) in state.resendable.iter_mut() {
        if conn.is_none() && peers.get(id) == Some(&peer) {
            *conn = grpc.oh_connection_of(&peer, id);
            if conn.is_some() {
                // Its resend window starts now that it went out.
                *at = now;
            }
        }
    }
}

/// How many proxy requests may be out to `peer` at once: [`MAX_PROXY_INFLIGHT_PER_PEER`], less any
/// room the peer's own requests to us are taking on the shared per-connection limit.
fn proxy_slots(state: &LoopState, peer: PeerId) -> usize {
    let inbound = state.inbound_proxy_channels.values().filter(|(_, _, p, _)| *p == peer).count();
    MAX_PROXY_INFLIGHT_PER_PEER.min(crate::proxy::MAX_CONCURRENT_STREAMS.saturating_sub(inbound + 1)).max(1)
}

/// A proxy request was answered or failed: its peer has a slot free, which the oldest request
/// still wanted takes (one whose caller has given up is dropped, not sent). Only when `usable`
/// (the peer is connected and that connection isn't being closed): otherwise every request still
/// waiting for the peer takes the reconnect path instead (one dial, queued for the connection it
/// opens), rather than each going out on a connection that is gone and failing at once (#31
/// review: a dropped connection drained the whole queue as dial failures).
fn proxy_request_finished(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    proxy_queue: &SharedProxyQueue,
    request_id: request_response::OutboundRequestId,
    usable: bool,
) {
    let Some(peer) = state.proxy_request_peer.remove(&request_id) else { return };
    if let Some(n) = state.proxy_inflight.get_mut(&peer) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            state.proxy_inflight.remove(&peer);
            // Phase 2b: the node was in use until now, not only when the request went out: a long
            // request mustn't let it go idle seconds after its reply (adversarial review 29 Nov).
            state.last_use = std::time::Instant::now();
        }
    }
    if !usable {
        let Some(waiting) = state.proxy_waiting.remove(&peer) else { return };
        // A connection still up is being closed (zombie eviction, which also dials the peer again),
        // and a dial already under way will bring a connection: either way queue for that one.
        let mut dialing = swarm.is_connected(&peer)
            || state.dials_in_flight.get(&peer).is_some_and(|d| !d.is_empty());
        for (data, reply) in waiting {
            let Some(reply) = reply.filter(|r| !r.is_closed()) else { continue };
            if !dialing {
                // The first one dials (or fails as a dial would, in back-off) and queues itself.
                handle_proxy_forward(swarm, &peer.to_string(), data, reply, state, proxy_queue);
                dialing = state.pending_relay_forwards.iter().any(|(p, ..)| *p == peer);
            } else if state.pending_relay_forwards.len() >= MAX_PENDING_RELAY_FORWARDS {
                let _ = reply.send(Err("proxy_forward: relay queue full".into()));
            } else {
                state.pending_relay_forwards.push((peer, data, reply, std::time::Instant::now()));
            }
        }
        return;
    }
    while state.proxy_inflight.get(&peer).copied().unwrap_or(0) < proxy_slots(state, peer) {
        let Some(waiting) = state.proxy_waiting.get_mut(&peer) else { break };
        let Some((data, reply)) = waiting.pop_front() else {
            state.proxy_waiting.remove(&peer);
            break;
        };
        if waiting.is_empty() {
            state.proxy_waiting.remove(&peer);
        }
        if reply.as_ref().is_some_and(|r| r.is_closed()) {
            continue;
        }
        send_proxy_request(swarm, state, peer, data, reply);
    }
}

fn handle_grpc_proxy_event(
    event: request_response::Event<ProxyRequest, ProxyResponse>,
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    proxy_queue: &SharedProxyQueue,
) {
    match event {
        request_response::Event::Message { peer, message } => {
            // A peer we exchange inference requests with: its connections are never closed as idle.
            state.app_peers.note(peer);
            // Work item C, trigger 2: a request (or its answer) comes in.
            retry_used(swarm, state, peer, false);
            match message {
                request_response::Message::Request { request_id: rid, request, channel } => {
                    // Phase 2.4: per-peer inflight cap. Count this peer's live
                    // (unanswered) channels; if it already holds the cap, shed the
                    // request by dropping `channel` (the peer's request times out).
                    // PROXY_QUEUE_MAX bounds total memory; this bounds per-peer
                    // fairness so one peer can't monopolise the queue. Count is
                    // derived from the channel map (no separate counter to leak).
                    // handle_swarm_event ends after this match, so the early
                    // return cleanly finishes handling this rejected event.
                    let peer_inflight = state
                        .inbound_proxy_channels
                        .values()
                        .filter(|(_, _, p, _)| *p == peer)
                        .count();
                    if peer_inflight >= MAX_INFLIGHT_PER_PEER {
                        warn!(%peer, inflight = peer_inflight, cap = MAX_INFLIGHT_PER_PEER,
                              "per-peer inflight cap exceeded — shedding proxy request");
                        drop(channel);
                        return;
                    }
                    // Every inbound proxy request is a serve-protocol message (SERVE_REQUEST /
                    // SERVE_STREAM / FETCH_* / RECEIPT_REQUEST) or another agent-layer method.
                    // Route it to the shared proxy queue -> InboundProxyItem -> the agent's
                    // poll_inbound, which decodes the 1-byte method and replies. The agent's serve
                    // decode is length-guarded / Err-not-panic, so raw untrusted bodies are handled
                    // safely at that layer (the pre-pivot dispatcher/forward_msg parsers are gone).
                    //
                    // F4 (audit): the removed dispatcher used to answer two method bytes inline —
                    // METHOD_PING (0x05) and METHOD_GET_STATUS (0x06). Those now fall through to
                    // the agent, whose dispatch returns a framed "unsupported method" Error. No
                    // in-tree peer sends them (libp2p's own ping handles liveness); if a future
                    // need arises, add the inline responder in the agent's dispatch `_` arm.
                    state.inbound_proxy_counter += 1;
                    // Phase 2b: serving is use.
                    state.last_use = std::time::Instant::now();
                    let req_id = format!("proxy-{}", state.inbound_proxy_counter);
                    // F6b: trace (not info — this fires for EVERY inbound request) for debugging.
                    trace!(%peer, id = %req_id, bytes = request.0.len(), "proxy request queued for the agent");
                    proxy_queue.push((req_id.clone(), peer.to_string(), request.0));
                    state.inbound_proxy_channels.insert(req_id, (channel, std::time::Instant::now(), peer.clone(), rid));
                }
                request_response::Message::Response { request_id, response } => {
                    state.resendable.remove(&request_id);
                    let usable = swarm.is_connected(&peer);
                    proxy_request_finished(swarm, state, proxy_queue, request_id, usable);
                    if let Some(reply) = state.pending_proxy.remove(&request_id) {
                        // Outbound response received — deliver to waiting proxy forward.
                        // #zombie: a successful round-trip proves the current path is
                        // live — clear any accumulated failure streak for this peer.
                        record_proxy_success(&mut state.proxy_failure_streak, &peer);
                        let _ = reply.send(Ok(response.0));
                    }
                }
            }
        }
        request_response::Event::OutboundFailure { peer, request_id, error, .. } => {
            // Work item 2: the connection it went out on was refused (the peer is full for our
            // address): the peer never saw it, so it goes again through a relay, and isn't counted
            // as a failure of the path.
            let refused_conn = state.resendable.get(&request_id).and_then(|(_, _, c)| *c);
            // Its young direct connection went with it, and that connection's close hasn't said yet
            // whether it was a refusal (over TCP only how soon it closed tells): wait for the close.
            let held = refused_conn
                .filter(|c| hold_failure_for_close(state, *c, &error, std::time::Instant::now()))
                .filter(|_| state.pending_proxy.contains_key(&request_id));
            if let Some(conn) = held {
                if let (Some((data, ..)), Some(reply)) = (state.resendable.remove(&request_id), state.pending_proxy.remove(&request_id)) {
                    debug!(%peer, ?error, "proxy request lost with a new direct connection; waiting for its close to tell a refusal");
                    let usable = swarm.is_connected(&peer);
                    proxy_request_finished(swarm, state, proxy_queue, request_id, usable);
                    state.held_failures.push(HeldFailure { peer, conn, data, reply, error: proxy_failure_text(&error), at: std::time::Instant::now() });
                    return;
                }
            }
            if let Some((data, conn)) = take_resend(state, &peer, &request_id, &error).zip(refused_conn) {
                if let Some(reply) = state.pending_proxy.remove(&request_id) {
                    info!(%peer, "proxy request lost to a refused connection; sending it again through a relay");
                    let usable = swarm.is_connected(&peer);
                    proxy_request_finished(swarm, state, proxy_queue, request_id, usable);
                    resend_through_relay(swarm, state, peer, conn, data, reply);
                    return;
                }
            }
            state.resendable.remove(&request_id);
            warn!(%peer, ?error, "proxy outbound failure");
            if let Some(reply) = state.pending_proxy.remove(&request_id) {
                let _ = reply.send(Err(proxy_failure_text(&error)));
            }
            // #zombie (#42 live-roam finding): `send_request` picks ANY existing
            // connection, so zombie pre-roam connections mask a roamed peer's
            // fresh path until they reap (observed: 6+ min of timeouts). Classify
            // path failures vs protocol failures; after ZOMBIE_FAILURE_THRESHOLD
            // consecutive path failures, force-close every connection to the
            // peer and redial fresh relay circuits so the NEXT dispatch rides a
            // live path (the roamed peer's new reservation is reachable — its
            // re-announced record was never the problem, our stale conns were).
            let dead_path = match &error {
                request_response::OutboundFailure::Timeout
                | request_response::OutboundFailure::ConnectionClosed
                | request_response::OutboundFailure::DialFailure => true,
                // The connection's own limit on requests at once says nothing about the path
                // (#31): counting it closed a busy gateway's connections to a healthy provider.
                // Nor does a peer that doesn't speak the protocol (lazy negotiation reports it as an
                // I/O error, not as UnsupportedProtocols): it is alive and answering.
                request_response::OutboundFailure::Io(e) => !is_local_stream_limit(e) && !is_negotiation_refusal(e),
                _ => false,
            };
            let evicted = record_proxy_failure(&mut state.proxy_failure_streak, peer, dead_path);
            // Its slot goes to the next waiting request only over a connection still up and not
            // being closed below; otherwise the waiting ones take the reconnect path (#31 review).
            let usable = !evicted && swarm.is_connected(&peer);
            proxy_request_finished(swarm, state, proxy_queue, request_id, usable);
            if evicted {
                warn!(%peer, threshold = ZOMBIE_FAILURE_THRESHOLD,
                    "zombie_evict: consecutive proxy path failures — closing presumed-dead connections and redialing via relay");
                let _ = swarm.disconnect_peer_id(peer);
                // The own provider is redialled on its loopback address, never through a relay.
                let pinned = pinned_addrs(state, &peer);
                let opts = if pinned.is_empty() {
                    relay_dial_opts(peer, relay_circuit_addrs(&state.relays, peer, state.ipv6_capable))
                } else {
                    pinned_dial_opts(peer, pinned, libp2p::swarm::dial_opts::PeerCondition::Always)
                };
                if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, opts) {
                    debug!(%peer, %e, "zombie_evict: relay redial enqueue failed");
                }
            }
        }
        request_response::Event::InboundFailure { error, request_id, .. } => {
            warn!(?error, "proxy inbound failure");
            state.responses_writing.remove(&request_id);
            if let Some((f, _, _)) = state.pending_sent.remove(&request_id) {
                f(false);
            }
        }
        request_response::Event::ResponseSent { peer, request_id, .. } => {
            // Noted again when the reply goes out: a long request must not leave the peer looking
            // unused (review of #16, finding 2).
            state.app_peers.note(peer);
            retry_used(swarm, state, peer, false);
            state.responses_writing.remove(&request_id);
            if let Some((f, _, _)) = state.pending_sent.remove(&request_id) {
                f(true);
            }
        }
    }
}

/// Send a proxy forward request to a peer via request_response.
///
/// If the peer isn't directly connected, initiates a relay circuit dial
/// and queues the request to be sent after the connection is established.
fn handle_proxy_forward(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    peer_id_str: &str,
    data: Vec<u8>,
    reply: oneshot::Sender<Result<Vec<u8>, String>>,
    state: &mut LoopState,
    proxy_queue: &SharedProxyQueue,
) {
    let peer_id: PeerId = match peer_id_str.parse() {
        Ok(p) => p,
        Err(e) => {
            let _ = reply.send(Err(format!("invalid peer_id: {e}")));
            return;
        }
    };

    if peer_id == *swarm.local_peer_id() {
        info!("proxy_forward: target is self — routing locally");
        state.inbound_proxy_counter += 1;
        let req_id = format!("proxy-local-{}", state.inbound_proxy_counter);
        let self_id = swarm.local_peer_id().to_string();
        proxy_queue.push((req_id.clone(), self_id, data));
        state.local_proxy_replies.insert(req_id, reply);
        return;
    }

    // Blocking proxy_forward always uses request-response: it's proven
    // reliable over both direct and relay connections. Tensor stream is
    // only used in the fire-and-forget path (proxy_forward_no_wait / push mode).
    // Phase 2b: not on connections being closed (the node just went idle): dialled afresh below.
    if live_connected(swarm, state, &peer_id) {
        // Truthful dispatch log. `send_request` dispatches via NotifyHandler::Any,
        // so when a peer has BOTH a direct and a relay connection the chosen path
        // is arbitrary — the old single "direct"/"relay" label (derived from
        // has_direct()) hid that ambiguity and could claim "direct" while the
        // request actually rode the relay. Log the real connection composition
        // instead; "ambiguous(direct+relay)" flags exactly the case where the
        // (still-unfixed) connection-selection bug bites.
        let (direct_conns, relay_conns) = state
            .peer_connections
            .get(&peer_id)
            .map(|i| (i.direct_count(), i.tcp_relay))
            .unwrap_or((0, 0));
        let path = if direct_conns > 0 && relay_conns > 0 {
            "ambiguous(direct+relay)"
        } else if direct_conns > 0 {
            "direct"
        } else if relay_conns > 0 {
            "relay"
        } else {
            "unknown"
        };
        // #zombie: surface the live failure streak so ops can see a suspect
        // path before the eviction threshold trips.
        let failure_streak = state.proxy_failure_streak.get(&peer_id).copied().unwrap_or(0);
        info!(%peer_id, path, direct_conns, relay_conns, failure_streak, bytes = data.len(), "proxy_forward dispatch");
        send_proxy_request(swarm, state, peer_id, data, Some(reply));
        // A4: the provider dials us back over IPv6 once it accepts this request; punching toward
        // it now too means both ends' firewalls see outbound packets at the same time, which is
        // what a hole punch through two stateful firewalls needs (its rounds were one-sided).
        if direct_conns == 0 {
            pursue_v6_holepunch_debounced(swarm, state, peer_id, "request");
            // The own provider reached only through a relay (a dial elsewhere found its relay
            // address): this request rides it, the next one the loopback connection this opens.
            dial_pinned_if_only_relayed(swarm, state, peer_id);
        }
    } else {
        info!(%peer_id, "proxy_forward: peer not connected, dialing it");
        // Finding A: dial the peer ONCE via every bootstrap-relay circuit as a
        // multi-address DialOpts, instead of looping and breaking on the first
        // swarm.dial()==Ok. swarm.dial() returns Ok the instant the dial is
        // *enqueued*, not when it connects — so the old break-on-first always
        // picked BOOTSTRAP_RELAYS[0] (US) regardless of which relay the target
        // had actually reserved on, and never fell through to EU/AP. A single
        // multi-addr dial lets libp2p race all circuits and connect via
        // whichever one holds the target's reservation.
        // C-N2: shed if the queue is already at its cap — a peer we can never
        // dial must not grow it without bound.
        if state.pending_relay_forwards.len() >= MAX_PENDING_RELAY_FORWARDS {
            warn!(%peer_id, cap = MAX_PENDING_RELAY_FORWARDS,
                  "proxy_forward: pending_relay_forwards at cap — shedding");
            let _ = reply.send(Err("proxy_forward: relay queue full".into()));
            return;
        }
        let pinned = pinned_addrs(state, &peer_id);
        if let Some(b) = state
            .relay_dial_backoff
            .get(&peer_id)
            .filter(|b| pinned.is_empty() && b.until > std::time::Instant::now())
        {
            // A dial to it just failed: answer as that dial did, without spending relay budget.
            if state.dials_in_flight.get(&peer_id).map_or(true, |d| d.is_empty()) {
                debug!(%peer_id, "proxy_forward: peer in relayed-dial back-off — failing at once");
                let _ = reply.send(Err(format!("proxy_forward: {}", b.why)));
                return;
            }
        }
        // Phase 2b: just woke, and no relay connection back yet: a circuit dialled now fails at once
        // (the relay client's own dial to the relay meets ours, already under way), so the request
        // waits for the first relay connection, at most `on_demand::WAKE_WAIT` (load test 29 Nov:
        // the first request after waking took 2.6 s of instant failures and retries).
        if pinned.is_empty() && waking_without_relay(swarm, state) {
            debug!(%peer_id, "proxy_forward: just woke; dialling once a relay is connected");
            state.wake_dials.insert(peer_id);
            state.pending_relay_forwards.push((peer_id, data, reply, std::time::Instant::now()));
            return;
        }
        // Work item C, extra 1: a relayed dial already held for a fresh address takes this one along.
        if state.held_relay_dials.iter().any(|h| h.peer == peer_id) {
            state.pending_relay_forwards.push((peer_id, data, reply, std::time::Instant::now()));
            return;
        }
        let (opts, named) = forward_dial_opts(state, peer_id);
        // Work item C, extra 1 (off by default): held until B's fresh address is in (≤300 ms).
        let Some((opts, named)) = hold_relay_dial(swarm, state, peer_id, opts, named) else {
            state.pending_relay_forwards.push((peer_id, data, reply, std::time::Instant::now()));
            return;
        };
        match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
            Ok(()) => {
                note_record_relay_dial(state, peer_id, named);
                state
                    .pending_relay_forwards
                    .push((peer_id, data, reply, std::time::Instant::now()));
                // Work item B: the relayed connection this dial makes brings a punch.
                fresh_quic_before_relayed_dial(swarm, state, peer_id);
            }
            Err(e) => {
                warn!(%peer_id, error=%e, "proxy_forward: relay dial failed");
                let _ = reply.send(Err("proxy_forward: relay dial failed".into()));
            }
        }
    }
}

/// How a request dials a peer it isn't connected to. The own provider on its loopback addresses
/// alone: a relay circuit can't reach it when they can't (it's on this machine), and waiting for
/// circuits to time out made every request fail 5 s late while it was down. A peer that refused our
/// direct connection lately (work item 2) through relays only. Else through the relays its record
/// names, when it names any, with its direct addresses (through every relay only if that fails,
/// `record_relay_dials`); else through every relay. With the relays named, when it went through
/// some ([`note_record_relay_dial`] once the dial is out).
///
/// A peer connected only by connections being closed (the node just went idle) is dialled anyway:
/// the request mustn't go on a closing connection (adversarial review 29 Nov).
fn forward_dial_opts(state: &LoopState, peer_id: PeerId) -> (libp2p::swarm::dial_opts::DialOpts, Vec<PeerId>) {
    use libp2p::swarm::dial_opts::PeerCondition;
    let cond = if only_closing(state, &peer_id) { PeerCondition::NotDialing } else { PeerCondition::Disconnected };
    let pinned = pinned_addrs(state, &peer_id);
    if !pinned.is_empty() {
        return (pinned_dial_opts(peer_id, pinned, cond), Vec::new());
    }
    if let Some((addrs, named)) = refused_dial_addrs(state, &peer_id, std::time::Instant::now()) {
        return (relay_only_dial_opts_when(peer_id, addrs, cond), named);
    }
    let (circuits, named) = record_circuits(state, &peer_id);
    if circuits.is_empty() {
        (relay_dial_opts_when(peer_id, relay_circuit_addrs(&state.relays, peer_id, state.ipv6_capable), cond), Vec::new())
    } else {
        (relay_dial_opts_when(peer_id, circuits, cond), named)
    }
}

/// The dial after a dial through the relays `peer`'s record names failed: through every relay, and
/// with its direct addresses unless it refuses our direct connections ([`refused_dial_addrs`]).
fn every_relay_dial_opts(state: &LoopState, peer: PeerId) -> libp2p::swarm::dial_opts::DialOpts {
    let circuits = relay_circuit_addrs(&state.relays, peer, state.ipv6_capable);
    if state.direct_refused.active(&peer, std::time::Instant::now()) {
        relay_only_dial_opts(peer, circuits)
    } else {
        relay_dial_opts(peer, circuits)
    }
}

/// A dial to `peer` through the relays its record names (`named`; none: not such a dial) went out:
/// noted only now, as one that never started would never end and leave it behind (adversarial
/// review 29 Nov).
fn note_record_relay_dial(state: &mut LoopState, peer: PeerId, named: Vec<PeerId>) {
    if !named.is_empty() {
        state.record_relay_dials.insert(peer, named);
    }
}

/// Whether the node woke within `on_demand::WAKE_WAIT` and has no relay connection back yet. A
/// relay connection still closing from going idle isn't one: a circuit dialled over it fails with it
/// (adversarial review 29 Nov).
fn waking_without_relay(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState) -> bool {
    state.woke_at.is_some_and(|t| t.elapsed() < crate::on_demand::WAKE_WAIT)
        && !crate::relay::relay_peer_ids(&state.relays).iter().any(|r| live_connected(swarm, state, r))
}

/// Dial the peers whose requests waited for a relay connection after waking (a relay connected, or
/// the wait is over).
fn release_wake_dials(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    for peer in std::mem::take(&mut state.wake_dials) {
        if swarm.is_connected(&peer) || !state.pending_relay_forwards.iter().any(|(p, ..)| *p == peer) {
            continue;
        }
        let (opts, named) = forward_dial_opts(state, peer);
        if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, opts).map(|()| note_record_relay_dial(state, peer, named)) {
            warn!(%peer, error = %e, "proxy_forward: dial after waking failed");
            let drained = std::mem::take(&mut state.pending_relay_forwards);
            let (kept, _) = fail_relay_forwards_for(drained, peer, DIAL_FAILED_UNREACHABLE);
            state.pending_relay_forwards = kept;
        } else {
            // Work item B: the first relayed dial after waking from the on-demand idle.
            fresh_quic_before_relayed_dial(swarm, state, peer);
        }
    }
}

/// True if a multiaddr contains an `/ip6/` component (F-9 gating).
pub(crate) fn is_ipv6_multiaddr(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::Ip6(_)))
}

/// F-9: one-shot probe for working outbound IPv6. Binds the v6 wildcard and
/// `connect`s a UDP socket to a global v6 address — this sets the default
/// destination WITHOUT sending any packet, and the kernel returns
/// `ENETUNREACH`/`EHOSTUNREACH` immediately when there is no usable v6 route
/// (no-v6 hosts AND partial-v6 hosts where the address is assigned but
/// unroutable). Traffic-free, dependency-free, ~instant.
pub(crate) fn probe_ipv6_capable() -> bool {
    use std::net::UdpSocket;
    // A global address in the IPv6 documentation range (2001:db8::/32, RFC 3849):
    // the kernel routes it by the default route like any global address, so the
    // answer is the same as for a real one, and since no packet is sent, nobody
    // is contacted - nor seems to be in an audit of what this node connects to
    // (it was Cloudflare's DNS, review 2026-10-14). Port irrelevant.
    let ok = UdpSocket::bind("[::]:0")
        .and_then(|s| s.connect("[2001:db8::1]:9"))
        .is_ok();
    info!(ipv6_capable = ok, "F-9: outbound IPv6 capability probe");
    ok
}

/// Finding A helper: build a `/<relay>/p2p-circuit/p2p/<target>` multiaddr for
/// every known bootstrap relay, so a single dial can race all of them. F-9:
/// when the host has no working IPv6, drop the `/ip6/` relay circuits — dialing
/// them would only burn timeouts on unreachable addresses.
fn relay_circuit_addrs(relays: &[Multiaddr], peer_id: PeerId, ipv6_capable: bool) -> Vec<Multiaddr> {
    relays
        .iter()
        .filter(|relay| ipv6_capable || !is_ipv6_multiaddr(relay))
        .map(|relay| {
            relay
                .clone()
                .with(libp2p::multiaddr::Protocol::P2pCircuit)
                .with(libp2p::multiaddr::Protocol::P2p(peer_id))
        })
        .collect()
}

/// The addresses `peer` is pinned to that this node can dial now ([`crate::pinned::dialable`]).
fn pinned_addrs(state: &LoopState, peer: &PeerId) -> Vec<Multiaddr> {
    let quic = crate::transport::quic_enabled();
    let m = state.pinned.read().unwrap_or_else(|e| e.into_inner());
    m.get(peer).map(|a| crate::pinned::dialable(a, quic)).unwrap_or_default()
}

/// A dial to a pinned peer on exactly `addrs`: no relay circuit, and none of the addresses the
/// behaviours know for it.
fn pinned_dial_opts(
    peer: PeerId,
    addrs: Vec<Multiaddr>,
    condition: libp2p::swarm::dial_opts::PeerCondition,
) -> libp2p::swarm::dial_opts::DialOpts {
    libp2p::swarm::dial_opts::DialOpts::peer_id(peer).condition(condition).addresses(addrs).build()
}

/// Pin `peer` to `addrs` ([`SwarmCommand::PinPeerAddrs`]) and dial them at once if it isn't connected
/// directly, so the own provider is connected before the first request needs it. Refused when none
/// of the addresses can be dialled here (a QUIC-only pin with QUIC off): the peer would silently go
/// back to relay dials.
fn pin_peer_addrs(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    addrs: Vec<Multiaddr>,
) -> Result<(), String> {
    if peer == *swarm.local_peer_id() {
        return Err("can't pin this node's own peer id".into());
    }
    if addrs.is_empty() {
        state.pinned.write().unwrap_or_else(|e| e.into_inner()).remove(&peer);
        info!(%peer, "pinned addresses cleared");
        return Ok(());
    }
    // Checked again here (the handle checks them too): only loopback ever gets pinned.
    let addrs = addrs
        .iter()
        .map(|a| crate::pinned::self_provider_addr(a, &peer))
        .collect::<Result<Vec<_>, String>>()?;
    let dial = crate::pinned::dialable(&addrs, crate::transport::quic_enabled());
    if dial.is_empty() {
        return Err("none of these addresses can be dialled on this network (QUIC is off here: give a TCP address)".into());
    }
    state.pinned.write().unwrap_or_else(|e| e.into_inner()).insert(peer, addrs);
    state.relay_dial_backoff.remove(&peer);
    purge_refused_kad_addrs(swarm, state, peer);
    info!(%peer, addrs = ?dial, "pinned addresses set");
    if !swarm.is_connected(&peer) {
        let opts = pinned_dial_opts(peer, dial, libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing);
        if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, opts) {
            // Not an error for the caller: the next request dials again.
            debug!(%peer, error = %e, "pinned dial not started");
        }
    } else {
        dial_pinned_if_only_relayed(swarm, state, peer);
    }
    Ok(())
}

/// Every address Kademlia holds for `peer` that its filter now refuses ([`crate::pinned::kad_allows`])
/// goes: one restored from the routing cache or added before the pin (any loopback port or family,
/// not just the pinned ones). A configured bootstrap is exempt, as in the filter.
fn purge_refused_kad_addrs(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState, peer: PeerId) {
    let bootstraps = state.bootstrap_peers.iter().map(|(b, _)| *b).collect();
    let n = crate::pinned::purge_refused(&mut swarm.behaviour_mut().kademlia, &state.pinned, &bootstraps, peer);
    if n > 0 {
        info!(%peer, n, "removed the pinned peer's loopback addresses from the routing table");
    }
}

/// When `peer` is pinned and connected only through relays, dial its pinned addresses (unless a dial
/// to it is already under way), so its traffic moves to the direct loopback connection.
fn dial_pinned_if_only_relayed(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, peer: PeerId) {
    let pinned = pinned_addrs(state, &peer);
    let direct = state.peer_connections.get(&peer).map_or(0, |i| i.direct_count());
    if pinned.is_empty() || direct > 0 || state.dials_in_flight.get(&peer).is_some_and(|d| !d.is_empty()) {
        return;
    }
    info!(%peer, "pinned peer connected only through a relay: dialling its pinned address");
    let opts = pinned_dial_opts(peer, pinned, libp2p::swarm::dial_opts::PeerCondition::NotDialing);
    if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, opts) {
        debug!(%peer, error = %e, "pinned dial not started");
    }
}

/// Finding A helper: a single multi-address dial to `peer_id` over the given
/// relay-circuit addresses. `PeerCondition::Disconnected` so we only dial when
/// there is no established connection (we're in the not-connected branch).
/// The addresses the behaviours know for the peer (its Kademlia routing-table
/// entry, i.e. direct listen addresses) are raced alongside the circuits —
/// without `extend_addresses_through_behaviour` libp2p discards them and a
/// directly reachable peer is only ever tried through a relay.
fn relay_dial_opts(
    peer_id: PeerId,
    addrs: Vec<Multiaddr>,
) -> libp2p::swarm::dial_opts::DialOpts {
    relay_dial_opts_when(peer_id, addrs, libp2p::swarm::dial_opts::PeerCondition::Disconnected)
}

/// [`relay_dial_opts`] under dial condition `cond`.
fn relay_dial_opts_when(
    peer_id: PeerId,
    addrs: Vec<Multiaddr>,
    cond: libp2p::swarm::dial_opts::PeerCondition,
) -> libp2p::swarm::dial_opts::DialOpts {
    use libp2p::swarm::dial_opts::DialOpts;
    let opts = DialOpts::peer_id(peer_id)
        .condition(cond)
        .addresses(addrs)
        .extend_addresses_through_behaviour()
        // The circuits come first, and on a dual-stack host there are eight (four relays, both
        // families): at libp2p's default of eight dials at once, the direct addresses only got a turn
        // after a circuit failed. Room for them to race too (review 2026-10-14, L10).
        .override_dial_concurrency_factor(RELAY_DIAL_CONCURRENCY);
    plain_dial_port(opts).build()
}

/// Work item D (P2 D.2.5): a plain dial to a peer leaves from a new port, so it never holds the address
/// pair (listening port, peer) a punch needs (the 19 Dec 21:09 shape: this dial's SYN from the
/// listening port, unanswered for up to 8 s, while the punch's dial to the same pair was refused). A
/// direct address in it is still raced; a QUIC one goes through `d57535d`'s new-port endpoint. With D
/// off, as before (port reuse).
fn plain_dial_port(opts: libp2p::swarm::dial_opts::WithPeerIdWithAddresses) -> libp2p::swarm::dial_opts::WithPeerIdWithAddresses {
    if crate::tcp_guard::enabled(&crate::punch::config()) {
        opts.allocate_new_port()
    } else {
        opts
    }
}

/// A dial to `peer` through the relay circuits `addrs` alone: none of the direct addresses the
/// behaviours know for it (work item 2: it refused our direct connection lately).
fn relay_only_dial_opts(peer_id: PeerId, addrs: Vec<Multiaddr>) -> libp2p::swarm::dial_opts::DialOpts {
    relay_only_dial_opts_when(peer_id, addrs, libp2p::swarm::dial_opts::PeerCondition::Disconnected)
}

/// [`relay_only_dial_opts`] under dial condition `cond`.
fn relay_only_dial_opts_when(
    peer_id: PeerId,
    addrs: Vec<Multiaddr>,
    cond: libp2p::swarm::dial_opts::PeerCondition,
) -> libp2p::swarm::dial_opts::DialOpts {
    use libp2p::swarm::dial_opts::DialOpts;
    let opts = DialOpts::peer_id(peer_id).condition(cond).addresses(addrs).override_dial_concurrency_factor(RELAY_DIAL_CONCURRENCY);
    plain_dial_port(opts).build()
}

/// How many of a relay dial's addresses are tried at once (see [`relay_dial_opts`]).
const RELAY_DIAL_CONCURRENCY: std::num::NonZeroU8 = match std::num::NonZeroU8::new(16) {
    Some(n) => n,
    None => unreachable!(),
};

/// Fire-and-forget variant of handle_proxy_forward.
///
/// Sends data to a peer via request_response but does NOT store a reply
/// channel in `pending_proxy`. When the response arrives, the
/// `pending_proxy.remove()` call in the response handler returns `None`
/// and the response is silently discarded — exactly the desired behaviour
/// for fire-and-forget cross-ISP push mode.
///
/// For Ouroboros (self-targeted) forwards: queues in `proxy_queue`
/// without a `local_proxy_replies` entry. The respond_proxy for the
/// "proxy-local-*" request will hit the `warn!("unknown request_id")`
/// branch — harmless; the Python caller doesn't expect a response.
///
/// For not-yet-connected peers: creates a dummy oneshot pair and pushes
/// into `pending_relay_forwards`. When the connection establishes and
/// the actual send happens, the reply goes to the dummy receiver which
/// has already been dropped — silently discarded.
fn handle_proxy_forward_no_wait(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    peer_id_str: &str,
    data: Vec<u8>,
    state: &mut LoopState,
    proxy_queue: &SharedProxyQueue,
) {
    let peer_id: PeerId = match peer_id_str.parse() {
        Ok(p) => p,
        Err(e) => {
            warn!("proxy_forward_no_wait: invalid peer_id: {e}");
            return;
        }
    };

    if peer_id == *swarm.local_peer_id() {
        debug!("proxy_forward_no_wait: target is self — routing locally (no reply)");
        state.inbound_proxy_counter += 1;
        let req_id = format!("proxy-local-{}", state.inbound_proxy_counter);
        let self_id = swarm.local_peer_id().to_string();
        proxy_queue.push((req_id, self_id, data));
        return;
    }

    // C3: Log transport type at dispatch time.
    let transport = state.peer_connections.get(&peer_id)
        .map(|info| if info.has_direct() { "direct" } else { "relay" })
        .unwrap_or("unknown");

    // Fire-and-forget over request_response.
    if swarm.is_connected(&peer_id) {
        debug!(%peer_id, %transport, bytes = data.len(), "proxy_forward_no_wait via request_response");
        send_proxy_request(swarm, state, peer_id, data, None);
    } else {
        info!(%peer_id, "proxy_forward_no_wait: peer not connected, dialing it");
        // Finding A: one multi-address dial across all relay circuits (see
        // handle_proxy_forward) instead of break-on-first-queued (always US).
        // C-N2: same cap guard as the blocking path (fire-and-forget, so just
        // drop rather than reply on overflow).
        if state.pending_relay_forwards.len() >= MAX_PENDING_RELAY_FORWARDS {
            warn!(%peer_id, cap = MAX_PENDING_RELAY_FORWARDS,
                  "proxy_forward_no_wait: pending_relay_forwards at cap — dropping");
            return;
        }
        let pinned = pinned_addrs(state, &peer_id);
        if pinned.is_empty()
            && state.relay_dial_backoff.get(&peer_id).is_some_and(|b| b.until > std::time::Instant::now())
            && state.dials_in_flight.get(&peer_id).map_or(true, |d| d.is_empty())
        {
            debug!(%peer_id, "proxy_forward_no_wait: peer in relayed-dial back-off — dropped");
            return;
        }
        // Work item C, extra 1: as a blocking forward.
        if state.held_relay_dials.iter().any(|h| h.peer == peer_id) {
            let (dummy_tx, _dummy_rx) = oneshot::channel();
            state.pending_relay_forwards.push((peer_id, data, dummy_tx, std::time::Instant::now()));
            return;
        }
        // As a blocking forward dials ([`forward_dial_opts`]).
        let (opts, named) = forward_dial_opts(state, peer_id);
        let Some((opts, named)) = hold_relay_dial(swarm, state, peer_id, opts, named) else {
            let (dummy_tx, _dummy_rx) = oneshot::channel();
            state.pending_relay_forwards.push((peer_id, data, dummy_tx, std::time::Instant::now()));
            return;
        };
        match swarm.dial_tracked(&mut state.dials_in_flight, opts) {
            Ok(()) => {
                note_record_relay_dial(state, peer_id, named);
                let (dummy_tx, _dummy_rx) = oneshot::channel();
                state
                    .pending_relay_forwards
                    .push((peer_id, data, dummy_tx, std::time::Instant::now()));
                fresh_quic_before_relayed_dial(swarm, state, peer_id);
            }
            Err(e) => {
                warn!(%peer_id, error=%e, "proxy_forward_no_wait: relay dial failed — data dropped");
            }
        }
    }
}

/// Open a local TCP proxy that tunnels to a remote peer via libp2p.
fn handle_open_proxy(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    target_peer_id: &str,
    reply: oneshot::Sender<Result<String, String>>,
    state: &mut LoopState,
) {
    let target: PeerId = match target_peer_id.parse() {
        Ok(p) => p,
        Err(e) => {
            let _ = reply.send(Err(format!("invalid peer_id: {e}")));
            return;
        }
    };

    // Dial the peer so the connection is ready when proxy requests arrive.
    if let Err(e) = swarm.dial_tracked(&mut state.dials_in_flight, target) {
        warn!(%target, error=%e, "proxy dial failed");
    }

    // Start the local TCP listener in a background task.
    let target_str = target.to_string();
    tokio::spawn(async move {
        match proxy::start_proxy_listener().await {
            Ok((listener, addr)) => {
                let _ = reply.send(Ok(addr.clone()));
                info!(proxy=%addr, target=%target_str, "proxy ready");
                // Note: the actual forwarding happens via SwarmCommand::ProxyForward
                // from Python — the TCP listener is handled in Python by calling
                // open_proxy() which returns the address, then the coordinator
                // connects gRPC to that address. But gRPC doesn't go through our
                // TCP listener — it goes directly to the address. We need a different
                // approach: the proxy is the P2PNode itself, not a TCP listener.
                //
                // Instead, Python will call proxy_forward(peer_id, bytes) for each
                // gRPC call. The local TCP proxy approach won't work for gRPC because
                // HTTP/2 is stateful and multiplexed.
                drop(listener); // Not used — see note above.
            }
            Err(e) => {
                let _ = reply.send(Err(format!("proxy listener: {e}")));
            }
        }
    });
}

/// Dial a peer's claimed IPv6 QUIC addresses (stored from its identify) to get a v6 direct
/// connection, unless we already hold one. Callers decide whether there's a reason to:
///
/// * `identify`: the peer is a provider we know (consumer side);
/// * `serve`: the agent accepted a serve request from the peer, every gate passed (provider side;
///   [`SwarmCommand::ServeAccepted`]). Home routers commonly drop unsolicited inbound v6 (ACT does),
///   so a consumer's dials alone never reach a provider behind one; the provider's own dial is what
///   opens its firewall to the consumer. Measured 29 Oct, ACT Asus: only the other side sending, 0
///   of 14 packets arrive; both, they pass within 0.33 s. Only an accepted serve counts — not any
///   bytes a connected peer sends (review 2026-10-29);
/// * `record`: a provider's record arrived after its identify, so the identify trigger missed it.
///
/// The dial names the peer, so only that peer can count as answering (the packets go out regardless);
/// public relays are skipped; nothing without working IPv6; at most `MAX_QUIC_HOLEPUNCH_ATTEMPTS`
/// rounds per peer until it disconnects, a v6 direct forms, or the network changes (`rebootstrap`
/// clears the counts), and at most [`MAX_PUNCH_ROUNDS_PER_MINUTE`] rounds node-wide.
fn pursue_v6_holepunch(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer_id: PeerId,
    trigger: &'static str,
) {
    let targets = v6_holepunch_targets(state, peer_id);
    dial_v6_targets(swarm, state, peer_id, targets, trigger);
}

fn dial_v6_targets(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer_id: PeerId,
    targets: Vec<Multiaddr>,
    trigger: &'static str,
) {
    for addr in targets {
        let ma = addr.clone();
        // The peer's id is required: whoever answers at a claimed address must be this peer. Not
        // counted as a dial in flight: a punch failing says nothing about whether the peer can be
        // reached, so it mustn't keep a queued forward waiting for its outcome (A4 review).
        match swarm.dial(holepunch_dial_opts(peer_id, addr)) {
            Ok(()) => {
                state.quic_v6_holepunch_dials += 1;
                debug!(%peer_id, %ma, trigger, "auto_quic_holepunch_dial");
            }
            Err(e) => debug!(%peer_id, %ma, %e, trigger, "auto_quic_holepunch_dial_failed"),
        }
    }
}

/// F7 / #43-W1: punch rounds per peer. The cap was 3; raised to 8 for the v6 case: a
/// stateful-firewall v6 punch is reliable once correctly timed (no port translation, unlike v4
/// CGNAT), so a firewalled-v6 peer shouldn't be shelved after 3 uncoordinated misses.
const MAX_QUIC_HOLEPUNCH_ATTEMPTS: u32 = 8;

/// Node-wide cap on IPv6 hole-punch rounds a minute (each dials at most
/// [`MAX_HOLEPUNCH_V6_ADDRS`] addresses), whatever the trigger: these dial addresses peers claim, so
/// many peers (or many peer ids) can't turn us into a packet source at their command.
const MAX_PUNCH_ROUNDS_PER_MINUTE: u32 = 30;

/// Store `peer`'s claimed IPv6 QUIC addresses for hole-punching, leaving out any another connected
/// peer already claims (one host can't honestly be two peers at one address and port; dialling such
/// an address for each of many peer ids would multiply the packets sent to it). Returns whether any
/// were stored. The trade-off: the first connected claimant keeps an address, so a peer claiming a
/// host's address first blocks punches toward that host while it stays connected, and a node that
/// restarts with a new peer id while its old connection lingers gets none until it re-identifies.
fn store_claimed_v6_addrs(state: &mut LoopState, peer: PeerId, addrs: &[Multiaddr]) -> bool {
    let fresh: Vec<Multiaddr> = addrs
        .iter()
        .filter(|a| !state.peer_quic_addrs.iter().any(|(p, held)| *p != peer && held.contains(a)))
        .cloned()
        .collect();
    if fresh.is_empty() {
        return false;
    }
    state.peer_quic_addrs.insert(peer, fresh);
    true
}

/// The addresses [`pursue_v6_holepunch`] dials now (counting the round), or none.
fn v6_holepunch_targets(state: &mut LoopState, peer_id: PeerId) -> Vec<Multiaddr> {
    // F-9: no working IPv6 here (re-probed on every rebootstrap), so nothing to dial.
    if !state.ipv6_capable {
        return Vec::new();
    }
    let Some(addrs) = state.peer_quic_addrs.get(&peer_id).filter(|a| !a.is_empty()).cloned() else {
        return Vec::new();
    };
    // v6-first: a v4 QUIC direct doesn't count as done.
    if !should_pursue_v6_upgrade(state.peer_connections.get(&peer_id)) {
        state.quic_holepunch_attempts.remove(&peer_id);
        return Vec::new();
    }
    // F7: public bootstrap relays are reachable as they are; punching them churned connections
    // on UDP-hostile paths.
    let is_relay = addrs.iter().any(|a| {
        a.iter().any(|p| match p {
            libp2p::multiaddr::Protocol::Ip6(ip) => crate::relay::is_bootstrap_relay_ip(&ip.to_string()),
            libp2p::multiaddr::Protocol::Ip4(ip) => crate::relay::is_bootstrap_relay_ip(&ip.to_string()),
            _ => false,
        })
    });
    if is_relay {
        debug!(%peer_id, "auto_quic_holepunch_skip: public relay");
        return Vec::new();
    }
    // Work item 2: it refused our direct IPv6 connection lately (full for our address). A refusal
    // over IPv4 says nothing about IPv6, the way past a carrier NAT.
    if state.direct_refused.active_over(&peer_id, true, std::time::Instant::now()) {
        debug!(%peer_id, "auto_quic_holepunch_skip: refused us lately");
        return Vec::new();
    }
    let attempts = state.quic_holepunch_attempts.entry(peer_id).or_insert(0);
    if *attempts >= MAX_QUIC_HOLEPUNCH_ATTEMPTS {
        debug!(%peer_id, attempts = *attempts, "auto_quic_holepunch_skip: backed off");
        return Vec::new();
    }
    let now = std::time::Instant::now();
    if now.duration_since(state.punch_window.0) >= std::time::Duration::from_secs(60) {
        state.punch_window = (now, 0);
    }
    if state.punch_window.1 >= MAX_PUNCH_ROUNDS_PER_MINUTE {
        debug!(%peer_id, "auto_quic_holepunch_skip: node-wide budget spent");
        return Vec::new();
    }
    state.punch_window.1 += 1;
    *attempts += 1;
    addrs
}

/// [`pursue_v6_holepunch`] for the triggers that can fire in bursts (every request; every record
/// refresh): at most once per [`REPUNCH_DEBOUNCE`] per peer, shared with `TriggerRepunch`.
fn pursue_v6_holepunch_debounced(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer_id: PeerId,
    trigger: &'static str,
) {
    let targets = debounced_v6_targets(state, peer_id, std::time::Instant::now());
    dial_v6_targets(swarm, state, peer_id, targets, trigger);
}

/// [`v6_holepunch_targets`] for a debounced trigger at `now`: none while the peer's wait runs; the
/// wait starts only when a punch actually goes out (a refused one — budget, cap, no IPv6 — doesn't
/// use it up).
fn debounced_v6_targets(state: &mut LoopState, peer_id: PeerId, now: std::time::Instant) -> Vec<Multiaddr> {
    if !state.peer_quic_addrs.contains_key(&peer_id)
        || !should_pursue_v6_upgrade(state.peer_connections.get(&peer_id))
        || state.last_repunch.get(&peer_id).is_some_and(|t| now.duration_since(*t) < REPUNCH_DEBOUNCE)
    {
        return Vec::new();
    }
    let targets = v6_holepunch_targets(state, peer_id);
    if !targets.is_empty() {
        state.last_repunch.insert(peer_id, now);
    }
    targets
}

// ── Fix 4: TriggerRepunch with debounce ────────────────────────────────

/// A re-punch asked for (the agent's `TriggerRepunch`, or a forward that just rode a new relay
/// connection): the same guards as every other punch (working IPv6, no direct path yet, the
/// per-peer cap, the node-wide budget, the debounce). It used to dial the peer's claimed addresses
/// past all of them (A4 review 2026-10-29).
fn handle_trigger_repunch(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    peer_id: PeerId,
    state: &mut LoopState,
) {
    pursue_v6_holepunch_debounced(swarm, state, peer_id, "repunch");
    // Work item C (P1 C.2.3): re-pointed at the procedure, as its trigger 2 (a due round begins).
    retry_used(swarm, state, peer_id, true);
}

// ── CP-3: Ring event handling + re-injection ─────────────────────────




// ── CP-4: Batch dispatch ──────────────────────────────────────────────



// ── Phase 2: Tunnel stubs ─────────────────────────────────────────────

fn handle_open_tunnel(
    _peer_id: &str,
    reply: oneshot::Sender<Result<String, String>>,
    _state: &mut LoopState,
) {
    let _ = reply.send(Err("tunnel not yet implemented — use proxy_forward".into()));
}

fn handle_close_tunnel(
    _peer_id: &str,
    _state: &mut LoopState,
) {
    debug!("close_tunnel: not yet implemented");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The relays' circuits as a reservation on EU reports them after a roam (28/29 Oct logs): one
    /// per transport, all through the same relay.
    fn eu_circuits(me: &PeerId) -> Vec<Multiaddr> {
        let eu = "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT";
        ["/ip4/172.105.69.49/tcp/4001", "/ip4/172.105.69.49/udp/4001/quic-v1", "/ip6/2a01:7e01::2000:84ff:fec5:4520/tcp/4001", "/ip6/2a01:7e01::2000:84ff:fec5:4520/udp/4001/quic-v1"]
            .iter()
            .map(|a| format!("{a}/p2p/{eu}/p2p-circuit/p2p/{me}").parse().unwrap())
            .collect()
    }

    fn eu() -> PeerId {
        "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT".parse().unwrap()
    }

    #[test]
    fn startup_tcp_dials_wait_for_a_listen_address_of_their_family() {
        let a = PeerId::random();
        let b = PeerId::random();
        let v4: Multiaddr = "/ip4/45.79.190.172/tcp/4001".parse().unwrap();
        let v6: Multiaddr = "/ip6/2600:3c03::1/tcp/4001".parse().unwrap();
        let dns: Multiaddr = "/dns/bootstrap-us.openhydra.co/tcp/4001".parse().unwrap();
        let lo: Multiaddr = "/ip4/127.0.0.1/tcp/4001".parse().unwrap();
        let mut pending = vec![(a, v4.clone()), (a, v6.clone()), (b, dns.clone()), (b, lo.clone())];
        // Loopback listen addresses serve only loopback dials; QUIC and circuit ones none.
        assert_eq!(startup_dials_ready(&mut pending, &"/ip6/::1/tcp/4987".parse().unwrap()), vec![]);
        assert_eq!(startup_dials_ready(&mut pending, &"/ip4/192.168.0.3/udp/4987/quic-v1".parse().unwrap()), vec![]);
        assert_eq!(startup_dials_ready(&mut pending, &"/ip4/127.0.0.1/tcp/4987".parse().unwrap()), vec![(b, lo)]);
        // The v4 interface address: v4 and the DNS name go, v6 waits for its own.
        assert_eq!(startup_dials_ready(&mut pending, &"/ip4/192.168.0.3/tcp/4987".parse().unwrap()), vec![(a, v4), (b, dns)]);
        assert_eq!(pending, vec![(a, v6.clone())]);
        assert_eq!(startup_dials_ready(&mut pending, &"/ip6/2406:7400:56::3/tcp/4987".parse().unwrap()), vec![(a, v6)]);
        assert!(pending.is_empty());
    }

    #[test]
    fn a_rebootstrap_skips_bootstraps_already_connected_on_that_transport_since_the_last_move() {
        let mut state = LoopState::new();
        state.ipv6_capable = false; // IPv4 first (the IPv6-first case is in the dial plan's test)
        let a = PeerId::random();
        let b = PeerId::random();
        let a4: Multiaddr = "/ip4/45.79.190.172/tcp/4001".parse().unwrap();
        let a6: Multiaddr = "/ip6/2600:3c03::1/tcp/4001".parse().unwrap();
        let b4: Multiaddr = "/dns4/bootstrap-eu.openhydra.co/tcp/4001".parse().unwrap();
        state.bootstrap_peers = vec![(a, a4.clone()), (a, a6.clone()), (b, b4.clone())];
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let t0 = std::time::Instant::now();
        // a over v4 TCP; b only over v4 QUIC (another transport); a over v6 QUIC (another transport).
        state.conn_remote_addrs.insert(conn(1), (a, "/ip4/45.79.190.172/tcp/4001".parse().unwrap(), t0));
        state.conn_remote_addrs.insert(conn(2), (b, "/ip4/172.105.69.49/udp/4001/quic-v1".parse().unwrap(), t0));
        state.conn_remote_addrs.insert(conn(3), (a, "/ip6/2600:3c03::1/udp/4001/quic-v1".parse().unwrap(), t0));
        // a is connected (v4 TCP): nothing more for it (#4); b's QUIC one doesn't count for its TCP address.
        assert_eq!(bootstrap_redials(&state).0, vec![(b, b4.clone())]);
        // A /dns4 address is connected once a v4 TCP connection to that peer is.
        state.conn_remote_addrs.insert(conn(4), (b, "/ip4/172.105.69.49/tcp/4001".parse().unwrap(), t0));
        assert!(bootstrap_redials(&state).0.is_empty());
        // After we lost an interface address, older connections don't count: dial each over IPv4,
        // with a's IPv6 address held back for a failed IPv4 dial.
        state.last_addr_loss = Some(t0 + std::time::Duration::from_secs(1));
        let (now, held) = bootstrap_redials(&state);
        assert_eq!(now, vec![(a, a4.clone()), (b, b4.clone())]);
        assert_eq!(held.get(&a), Some(&vec![a6.clone()]));
        // A connection made since then does (its v6 QUIC one, older, doesn't).
        state.conn_remote_addrs.insert(conn(5), (a, "/ip6/2600:3c03::1/tcp/4001".parse().unwrap(), t0 + std::time::Duration::from_secs(2)));
        assert_eq!(bootstrap_redials(&state).0, vec![(b, b4)]);
    }

    #[test]
    fn a_reservation_goes_over_the_family_we_are_connected_to_the_relay_by() {
        let mut state = LoopState::new();
        let r: PeerId = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap();
        let v4: Multiaddr = format!("/ip4/45.79.190.172/tcp/4001/p2p/{r}").parse().unwrap();
        let v6: Multiaddr = format!("/ip6/2600:3c03::2000:68ff:fe81:55b0/tcp/4001/p2p/{r}").parse().unwrap();
        state.relays = vec![v4.clone(), v6.clone()];
        let c4 = v4.clone().with(libp2p::multiaddr::Protocol::P2pCircuit);
        let c6 = v6.clone().with(libp2p::multiaddr::Protocol::P2pCircuit);
        assert_eq!(reservation_family(&state, r, c4.clone()), c4, "not connected yet: as listed");
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let t0 = std::time::Instant::now();
        state.conn_remote_addrs.insert(conn(1), (r, "/ip6/2600:3c03::2000:68ff:fe81:55b0/tcp/4001".parse().unwrap(), t0));
        assert_eq!(reservation_family(&state, r, c4.clone()), c6, "connected over IPv6");
        state.conn_remote_addrs.insert(conn(2), (r, "/ip4/45.79.190.172/tcp/4001".parse().unwrap(), t0 + std::time::Duration::from_secs(1)));
        assert_eq!(reservation_family(&state, r, c6.clone()), c4, "the newest connection, IPv4");
        state.relays = vec![v6];
        assert_eq!(reservation_family(&state, r, c6.clone()), c6, "no IPv4 address listed: as given");
    }

    #[test]
    fn each_bootstrap_is_dialled_over_one_address_family() {
        let a = PeerId::random();
        let b = PeerId::random();
        let c = PeerId::random();
        let a4: Multiaddr = "/ip4/45.79.190.172/tcp/4001".parse().unwrap();
        let a6: Multiaddr = "/ip6/2600:3c03::1/tcp/4001".parse().unwrap();
        let b6: Multiaddr = "/ip6/2a01:7e01::1/tcp/4001".parse().unwrap();
        let c_dns: Multiaddr = "/dns/bootstrap.example/tcp/4001".parse().unwrap();
        let c6: Multiaddr = "/dns6/bootstrap.example/tcp/4001".parse().unwrap();
        let peers = vec![(a, a4.clone()), (a, a6.clone()), (b, b6.clone()), (c, c_dns.clone()), (c, c6.clone())];
        let none = std::collections::HashSet::new();
        // A host with IPv6: each over IPv6, the other family held back.
        let (now, held) = bootstrap_dial_plan(&peers, &none, true);
        assert_eq!(now, vec![(a, a6.clone()), (b, b6.clone()), (c, c6.clone())]);
        assert_eq!(held.len(), 2);
        assert_eq!(held[&a], vec![a4.clone()]);
        assert_eq!(held[&c], vec![c_dns.clone()]);
        // Without: IPv4 (or a name that resolves to either); b has only IPv6, so IPv6.
        let (now, held) = bootstrap_dial_plan(&peers, &none, false);
        assert_eq!(now, vec![(a, a4.clone()), (b, b6.clone()), (c, c_dns.clone())]);
        assert_eq!(held[&a], vec![a6.clone()]);
        assert_eq!(held[&c], vec![c6.clone()]);
        // a's first choice failed on this network: the other family straight away, nothing held.
        let failed: std::collections::HashSet<PeerId> = [a].into_iter().collect();
        let (now, held) = bootstrap_dial_plan(&peers, &failed, true);
        assert_eq!(now, vec![(a, a4.clone()), (b, b6.clone()), (c, c6.clone())]);
        assert!(!held.contains_key(&a));
        let (now, _) = bootstrap_dial_plan(&peers, &failed, false);
        assert!(now.contains(&(a, a6.clone())) && !now.contains(&(a, a4.clone())));
        // A bootstrap with one address is dialled over it, failure or not.
        let (now, held) = bootstrap_dial_plan(&[(a, a4.clone())], &failed, true);
        assert_eq!(now, vec![(a, a4)]);
        assert!(held.is_empty());
    }

    #[test]
    fn a_departure_evicts_only_the_records_it_is_newer_than() {
        let rec = |peer: &str, model: &str, ms: u64| PeerRecord { libp2p_peer_id: peer.into(), model_id: model.into(), updated_unix_ms: ms, ..Default::default() };
        let mut known = HashMap::new();
        for r in [rec("P", "a", 1_000), rec("P", "b", 0), rec("P", "c", 5_000), rec("Q", "a", 1_000)] {
            known.insert(known_peer_key(&r), r);
        }
        // P departed at 3 s, then came back and announced "c" at 5 s.
        assert_eq!(evict_departed(&mut known, "P", 3_000), 2, "the older one and the undated one");
        let mut left: Vec<_> = known.values().map(|r| (r.libp2p_peer_id.clone(), r.model_id.clone())).collect();
        left.sort();
        assert_eq!(left, vec![("P".to_string(), "c".to_string()), ("Q".to_string(), "a".to_string())]);
    }

    #[test]
    /// Phase 4 (1 Dec 2026): a record with no signed time (from a node older than 29 Oct) is refused,
    /// signature and all: no node that old is left, and such a record could be replayed for ever.
    fn an_undated_record_is_refused_since_phase_4() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let me = key.public().to_peer_id();
        let unsigned = PeerRecord { peer_id: "node".into(), model_id: "m".into(), host: "1.2.3.4".into(), port: 4001, libp2p_peer_id: me.to_base58(), updated_unix_ms: 0, ..Default::default() };
        let record = dht::sign_peer_record(&unsigned, &key).unwrap();
        let advert = serde_json::json!({"type": PROVIDER_ANNOUNCE_TYPE, "record": record});
        let mut state = LoopState::new();
        assert!(!handle_provider_pex(&mut state, &advert, Some(me)));
        assert!(state.known_peers.is_empty());
        // Dated, the same record is taken.
        let dated = dht::sign_peer_record(&PeerRecord { updated_unix_ms: now_unix_ms(), ..unsigned }, &key).unwrap();
        assert!(handle_provider_pex(&mut state, &serde_json::json!({"type": PROVIDER_ANNOUNCE_TYPE, "record": dated}), Some(me)));
        assert_eq!(state.known_peers.len(), 1);
    }

    #[test]
    fn gossip_is_forwarded_only_while_every_node_still_remembers_it() {
        let now = 10_000_000_000u64;
        let announce = |ms: u64| serde_json::json!({"type": PROVIDER_ANNOUNCE_TYPE, "record": {"updated_unix_ms": ms}});
        assert!(gossip_forwardable(&announce(now), now));
        assert!(gossip_forwardable(&announce(now - GOSSIP_FORWARD_MAX_AGE_MS), now));
        assert!(!gossip_forwardable(&announce(now - GOSSIP_FORWARD_MAX_AGE_MS - 1), now), "older than the window allows");
        assert!(gossip_forwardable(&announce(0), now), "an undated record (an older node's) as before");
        let notice = |secs: u64| serde_json::json!({"type": "PEER_DEPARTED", "timestamp": secs});
        assert!(gossip_forwardable(&notice(now / 1000 - 60), now));
        assert!(!gossip_forwardable(&notice(now / 1000 - 600), now));
        assert!(gossip_forwardable(&serde_json::json!({"type": "PEER_DEPARTED"}), now), "no time: as before");
        // The window fits inside the duplicate cache's, with room for clocks that disagree.
        assert!(GOSSIP_FORWARD_MAX_AGE_MS + 60_000 <= crate::swarm::GOSSIP_DUPLICATE_CACHE.as_millis() as u64);
    }

    #[test]
    fn the_record_already_held_is_accepted_again_without_a_second_check_and_only_from_its_author() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let me = key.public().to_peer_id();
        let unsigned = PeerRecord {
            peer_id: "node".into(),
            model_id: "qwen2.5-7b".into(),
            host: "1.2.3.4".into(),
            port: 4001,
            libp2p_peer_id: me.to_base58(),
            updated_unix_ms: now_unix_ms(),
            ..Default::default()
        };
        let record = dht::sign_peer_record(&unsigned, &key).unwrap();
        let advert = serde_json::json!({"type": PROVIDER_ANNOUNCE_TYPE, "record": record});
        let mut state = LoopState::new();
        assert!(handle_provider_pex(&mut state, &advert, Some(me)), "checked and installed");
        assert_eq!(state.known_peers.get(&known_peer_key(&record)), Some(&record));
        // The same record again: accepted (and so forwarded) as before.
        assert!(handle_provider_pex(&mut state, &advert, Some(me)));
        // From anyone else it is still refused.
        assert!(!handle_provider_pex(&mut state, &advert, Some(PeerId::random())));
        // A changed copy is checked, and fails (its signature no longer matches).
        let mut forged = record.clone();
        forged.host = "6.6.6.6".into();
        let forged = serde_json::json!({"type": PROVIDER_ANNOUNCE_TYPE, "record": forged});
        assert!(!handle_provider_pex(&mut state, &forged, Some(me)));
        assert_eq!(state.known_peers.get(&known_peer_key(&record)), Some(&record), "the held one stays");
    }

    #[test]
    fn the_first_reservation_and_gossip_peer_re_announce_once_and_only_after_an_announce() {
        let mut seen = false;
        assert!(!first_time(&mut seen, false), "nothing announced yet: nothing to repeat");
        assert!(!first_time(&mut seen, true), "only the first time counts");
        let mut seen = false;
        assert!(first_time(&mut seen, true));
        assert!(!first_time(&mut seen, true));
        // The bump is what makes the provider re-announce.
        let state = LoopState::new();
        let before = state.net_generation.load(std::sync::atomic::Ordering::Relaxed);
        bump_net_generation(&state);
        assert_eq!(state.net_generation.load(std::sync::atomic::Ordering::Relaxed), before + 1);
    }

    #[test]
    fn a_server_whose_last_direct_address_expires_goes_back_to_client() {
        let mut state = LoopState::new();
        let upnp: Multiaddr = "/ip4/49.207.231.148/tcp/4001".parse().unwrap();
        let circuit: Multiaddr = "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit".parse().unwrap();
        state.kad_server_mode = true;
        state.external_addrs = vec![upnp.clone(), circuit.clone()];
        assert!(!should_demote_to_client(&state), "still reachable at the mapping");
        state.external_addrs.retain(|a| a != &upnp); // the lease lapsed
        assert!(should_demote_to_client(&state), "only a circuit left");
        state.kad_server_mode = false;
        assert!(!should_demote_to_client(&state), "a client stays one");
    }

    #[test]
    fn only_losing_the_network_counts_as_an_address_loss() {
        let ma = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let wifi4 = ma("/ip4/192.168.0.4/tcp/4993");
        let tmp6 = ma("/ip6/2406:7400:56:9e97:f1ce:9282:52ec:c9f0/udp/4993/quic-v1");
        let other6 = ma("/ip6/2406:7400:56:9e97:3abd:5d47:eb85:335f/tcp/4993");
        let docker = ma("/ip4/172.17.0.1/tcp/4993");
        let virbr = ma("/ip4/192.168.122.1/tcp/4993");
        let lo = ma("/ip4/127.0.0.1/tcp/4993");
        // Leaving the Wi-Fi: only virtual and loopback addresses are left.
        assert!(addr_loss_leaves_network(&wifi4, &[docker.clone(), virbr.clone(), lo.clone(), other6.clone()]));
        // Ethernet still up next to it: not a move.
        assert!(!addr_loss_leaves_network(&wifi4, &[ma("/ip4/10.0.0.7/tcp/4993")]));
        // The Wi-Fi's own other listen addresses (its QUIC one) don't keep it.
        assert!(addr_loss_leaves_network(&wifi4, &[ma("/ip4/192.168.0.4/udp/4993/quic-v1")]));
        // A container bridge or a VM network going: never.
        assert!(!addr_loss_leaves_network(&docker, &[]));
        assert!(!addr_loss_leaves_network(&virbr, &[]));
        assert!(!addr_loss_leaves_network(&ma("/ip4/100.101.1.2/tcp/1"), &[]));
        // An IPv6 temporary address rotating (another one in its /64 stays): not a move; the last
        // one in the /64 going: a move. Link-local and loopback never count.
        assert!(!addr_loss_leaves_network(&tmp6, &[other6.clone(), wifi4.clone()]));
        assert!(addr_loss_leaves_network(&tmp6, &[ma("/ip6/2401:4900:c907:8361::4/tcp/4993")]));
        assert!(!addr_loss_leaves_network(&ma("/ip6/fe80::1/tcp/4993"), &[]));
        assert!(!addr_loss_leaves_network(&lo, &[]));
    }

    #[test]
    fn a_relay_ipv6_quic_connection_closes_once_its_hold_is_over() {
        use libp2p::swarm::ConnectionId;
        let now = std::time::Instant::now();
        let mut close_at = HashMap::new();
        close_at.insert(ConnectionId::new_unchecked(1), now + RELAY_V6_QUIC_HOLD);
        close_at.insert(ConnectionId::new_unchecked(2), now + RELAY_V6_QUIC_HOLD * 2);
        assert!(relay_v6_quic_due(&mut close_at, now).is_empty());
        assert_eq!(relay_v6_quic_due(&mut close_at, now + RELAY_V6_QUIC_HOLD), vec![ConnectionId::new_unchecked(1)]);
        assert_eq!(close_at.len(), 1, "a due connection is taken off the list once");
        assert!(relay_v6_quic_due(&mut close_at, now + RELAY_V6_QUIC_HOLD).is_empty());
        assert_eq!(relay_v6_quic_due(&mut close_at, now + RELAY_V6_QUIC_HOLD * 3), vec![ConnectionId::new_unchecked(2)]);
        assert!(close_at.is_empty());
    }

    #[test]
    fn a_held_reservation_makes_one_ipv6_quic_dial_to_its_relay() {
        let me = PeerId::random();
        let circuits = eu_circuits(&me);
        let mut state = LoopState::new();
        state.ipv6_capable = true;
        let listener = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(listener, eu());
        let want: Multiaddr = "/ip6/2a01:7e01::2000:84ff:fec5:4520/udp/4001/quic-v1/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT".parse().unwrap();
        // Only the relay's IPv6 QUIC circuit names an address to dial; v4 and TCP ones don't.
        for c in &circuits[..3] {
            assert_eq!(relay_v6_quic_dial(&state, listener, c), None, "{c}");
        }
        assert_eq!(relay_v6_quic_dial(&state, listener, &circuits[3]), Some((eu(), want.clone())));
        // A non-global IPv6 relay address is never dialled.
        let ula: Multiaddr = format!("/ip6/fd00::1/udp/4001/quic-v1/p2p/{}/p2p-circuit/p2p/{me}", eu()).parse().unwrap();
        assert_eq!(relay_v6_quic_dial(&state, listener, &ula), None);
        // Not one of our reservation listeners (or a listener on another relay): nothing.
        assert_eq!(relay_v6_quic_dial(&state, libp2p::core::transport::ListenerId::next(), &circuits[3]), None);
        state.relay_listeners.insert(listener, PeerId::random());
        assert_eq!(relay_v6_quic_dial(&state, listener, &circuits[3]), None);
        state.relay_listeners.insert(listener, eu());
        // No working IPv6 here: nothing.
        state.ipv6_capable = false;
        assert_eq!(relay_v6_quic_dial(&state, listener, &circuits[3]), None);
        state.ipv6_capable = true;
        // Dialled since the last rebootstrap: not again, however long ago (the connection is
        // short-lived by design). A rebootstrap clears the set.
        state.relay_v6_quic_dialled.insert(eu());
        assert_eq!(relay_v6_quic_dial(&state, listener, &circuits[3]), None);
        state.relay_v6_quic_dialled.clear();
        assert!(relay_v6_quic_dial(&state, listener, &circuits[3]).is_some());
        // Already connected to it over IPv6 QUIC: nothing.
        state.relay_v6_quic_conns.insert(libp2p::swarm::ConnectionId::new_unchecked(7), eu());
        assert_eq!(relay_v6_quic_dial(&state, listener, &circuits[3]), None);
        assert!(is_v6_quic(&"/ip6/2a01:7e01::1/udp/4001/quic-v1".parse().unwrap()));
        assert!(!is_v6_quic(&"/ip6/2a01:7e01::1/tcp/4001".parse().unwrap()));
        assert!(!is_v6_quic(&"/ip4/1.2.3.4/udp/4001/quic-v1".parse().unwrap()));
    }

    #[test]
    fn a_circuit_names_its_relay_and_the_circuit_to_reserve_at() {
        let me = PeerId::random();
        let circuits = eu_circuits(&me);
        assert!(circuits.iter().all(|c| circuit_relay(c) == Some(eu())));
        assert_eq!(circuit_relay(&"/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT".parse().unwrap()), None);
        let relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        // The configured address (v4 TCP, listed first) wins over whichever circuit closed.
        let want: Multiaddr = "/ip4/172.105.69.49/tcp/4001/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT/p2p-circuit".parse().unwrap();
        assert_eq!(reservation_circuit(&relays, eu(), Some(&circuits[3])), Some(want));
        // A relay we weren't configured with: the circuit as seen, without our own id.
        let want: Multiaddr = "/ip6/2a01:7e01::2000:84ff:fec5:4520/udp/4001/quic-v1/p2p/12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT/p2p-circuit".parse().unwrap();
        assert_eq!(reservation_circuit(&[], eu(), Some(&circuits[3])), Some(want));
    }

    #[test]
    fn a_lost_reservation_is_retried_once_per_relay_not_once_per_circuit() {
        let me = PeerId::random();
        let mut state = LoopState::new();
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let l = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(l, eu());
        // The reservation's listener closes reporting all four circuits (what a roam does).
        let again = relays_to_re_reserve(&mut state, l, &eu_circuits(&me));
        assert_eq!(again.len(), 1, "{again:?}");
        assert_eq!(again[0].0, eu());
        assert!(state.relay_listeners.is_empty());
        for (relay, circuit) in again {
            schedule_reservation_retry(&mut state, relay, circuit.clone());
            schedule_reservation_retry(&mut state, relay, circuit);
        }
        assert_eq!(state.relay_reservation_retries.len(), 1, "one entry per relay");
        assert_eq!(state.relay_reservation_retries[&eu()].0, 2, "a second failure lengthens the wait");
        // A circuit through the relay coming up ends the retries.
        clear_reservation_retry(&mut state, &eu_circuits(&me)[1]);
        assert!(state.relay_reservation_retries.is_empty());
    }

    #[test]
    fn a_relay_connection_is_closed_for_failed_pings_only_when_it_runs_over_a_network_we_left() {
        let mut state = LoopState::new();
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let t0 = std::time::Instant::now();
        let at = |s: u64| t0 + std::time::Duration::from_secs(s);
        let timeout = libp2p::ping::Failure::Timeout;
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let ip = |s: &str| -> std::net::IpAddr { s.parse().unwrap() };
        let ours: std::collections::HashSet<std::net::IpAddr> = [ip("192.168.0.4"), ip("2406:7400:56:9e97::4")].into();
        // Behind NAT on ACT, a busy connection failing pings, nothing changed: never closed.
        state.relay_conns.insert(conn(1), RelayConn { since: at(0), seen_as: Some((ip("49.207.231.148"), false)) });
        for _ in 0..6 {
            assert!(!relay_connection_dead(&mut state, eu(), conn(1), &timeout, &ours));
        }
        // A newer relay connection from the same /16 (a CGNAT pool handing out another address): still not.
        state.relay_conns.insert(conn(2), RelayConn { since: at(10), seen_as: Some((ip("49.207.9.9"), false)) });
        assert!(!relay_connection_dead(&mut state, eu(), conn(1), &timeout, &ours));
        // After a move to Airtel a newer connection sees us from another /16: the old one goes, at
        // the 2nd reported failure; the new one is never judged by the older one.
        state.relay_ping_failures.clear();
        state.relay_conns.insert(conn(3), RelayConn { since: at(100), seen_as: Some((ip("106.192.224.140"), false)) });
        assert!(!relay_connection_dead(&mut state, eu(), conn(1), &timeout, &ours));
        assert!(relay_connection_dead(&mut state, eu(), conn(1), &timeout, &ours));
        for _ in 0..3 {
            assert!(!relay_connection_dead(&mut state, eu(), conn(3), &timeout, &ours), "the newest isn't from an old network");
        }
        // No NAT: the relay saw one of our own addresses, and it's gone.
        state.relay_conns.insert(conn(4), RelayConn { since: at(0), seen_as: Some((ip("2406:7400:56:9e97::4"), true)) });
        assert!(!relay_connection_dead(&mut state, eu(), conn(4), &timeout, &ours));
        assert!(!relay_connection_dead(&mut state, eu(), conn(4), &timeout, &ours), "still ours: not closed");
        let left: std::collections::HashSet<std::net::IpAddr> = [ip("10.120.222.114"), ip("2401:4900:c907::4")].into();
        assert!(relay_connection_dead(&mut state, eu(), conn(4), &timeout, &left));
        // A connection whose relay hasn't said where it sees us, a peer without ping, a non-relay: never.
        state.relay_conns.insert(conn(5), RelayConn { since: at(0), seen_as: None });
        for _ in 0..3 {
            assert!(!relay_connection_dead(&mut state, eu(), conn(5), &timeout, &left));
            assert!(!relay_connection_dead(&mut state, eu(), conn(1), &libp2p::ping::Failure::Unsupported, &ours));
            assert!(!relay_connection_dead(&mut state, PeerId::random(), conn(1), &timeout, &ours));
        }
    }

    #[test]
    fn an_idle_relayed_connection_is_closed_for_failed_pings_a_busy_one_never() {
        let mut state = LoopState::new();
        let p = PeerId::random();
        let conn = libp2p::swarm::ConnectionId::new_unchecked;
        let timeout = libp2p::ping::Failure::Timeout;
        state.relayed_conns.insert(conn(1), p);
        // Busy (a transfer under way): never, however many pings fail.
        for _ in 0..5 {
            assert!(!relayed_connection_dead(&mut state, p, conn(1), &timeout, true));
        }
        // Idle once it's done: closed at the next failure, the count already past the limit.
        assert!(relayed_connection_dead(&mut state, p, conn(1), &timeout, false));
        // A fresh idle one: the 2nd reported failure closes it; a success in between resets.
        assert!(!relayed_connection_dead(&mut state, p, conn(1), &timeout, false));
        state.relayed_ping_failures.remove(&conn(1)); // what a successful ping does
        assert!(!relayed_connection_dead(&mut state, p, conn(1), &timeout, false));
        assert!(relayed_connection_dead(&mut state, p, conn(1), &timeout, false));
        // A direct connection, another peer's connection, a peer without ping: never.
        for _ in 0..3 {
            assert!(!relayed_connection_dead(&mut state, p, conn(2), &timeout, false));
            assert!(!relayed_connection_dead(&mut state, PeerId::random(), conn(1), &timeout, false));
            assert!(!relayed_connection_dead(&mut state, p, conn(1), &libp2p::ping::Failure::Unsupported, false));
        }
        // What counts as busy.
        let never = |_: &request_response::OutboundRequestId| false;
        assert!(!peer_busy(&state, p, never));
        // (libp2p request ids can't be made in a test; a response being written and an inbound
        // request are counted the same way as this.)
        let (tx, _rx) = oneshot::channel();
        state.pending_relay_forwards.push((p, vec![], tx, std::time::Instant::now()));
        assert!(peer_busy(&state, p, never), "a forward queued for it");
        assert!(!peer_busy(&state, PeerId::random(), never));
    }

    #[test]
    fn a_failed_dial_names_only_the_addresses_it_tried() {
        let a: Multiaddr = "/ip4/203.0.113.7/tcp/4001".parse().unwrap();
        let b: Multiaddr = "/ip6/2001:db8::7/udp/4001/quic-v1".parse().unwrap();
        let err = libp2p::swarm::DialError::Transport(vec![
            (a.clone(), libp2p::TransportError::MultiaddrNotSupported(a.clone())),
            (b.clone(), libp2p::TransportError::MultiaddrNotSupported(b.clone())),
        ]);
        assert_eq!(dial_error_addrs(&err), vec![a, b]);
        assert!(dial_error_addrs(&libp2p::swarm::DialError::NoAddresses).is_empty(), "no address tried: none forgotten");
        assert!(dial_error_addrs(&libp2p::swarm::DialError::Aborted).is_empty());
    }

    #[test]
    fn relays_are_reserved_on_once_each_at_their_first_address() {
        let mut state = LoopState::new();
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let want: std::collections::HashSet<PeerId> = crate::relay::relay_peer_ids(&state.relays).into_iter().collect();
        assert_eq!(want.len(), 4);
        let picks = relays_to_reserve(&state);
        assert_eq!(picks.len(), want.len(), "one per relay, though each is listed twice: {picks:?}");
        for (relay, circuit) in &picks {
            let first = state.relays.iter().find(|a| a.iter().any(|p| p == libp2p::multiaddr::Protocol::P2p(*relay))).unwrap();
            assert_eq!(circuit, &first.clone().with(libp2p::multiaddr::Protocol::P2pCircuit));
        }
        // A relay with a listener of ours (held or still being requested) isn't asked again.
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), eu());
        let picks = relays_to_reserve(&state);
        assert_eq!(picks.len(), want.len() - 1);
        assert!(picks.iter().all(|(r, _)| *r != eu()));
    }

    #[test]
    fn a_due_retry_waits_while_a_listener_is_on_the_relay() {
        let mut state = LoopState::new();
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let circuit = reservation_circuit(&state.relays, eu(), None).unwrap();
        schedule_reservation_retry(&mut state, eu(), circuit.clone());
        let later = tokio::time::Instant::now() + std::time::Duration::from_secs(600);
        assert!(due_reservation_retries(&state, tokio::time::Instant::now()).is_empty(), "not yet");
        assert_eq!(due_reservation_retries(&state, later), vec![(eu(), circuit)]);
        let l = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(l, eu());
        assert!(due_reservation_retries(&state, later).is_empty(), "a request is out");
        state.relay_listeners.remove(&l);
        assert_eq!(due_reservation_retries(&state, later).len(), 1, "and it failed: retry");
    }

    #[test]
    fn an_address_two_peers_claim_is_kept_for_neither_new_claimant() {
        let mut state = LoopState::new();
        let (a, b) = (PeerId::random(), PeerId::random());
        let shared: Multiaddr = "/ip6/2406:7400:56:9e97::1/udp/4001/quic-v1".parse().unwrap();
        let own: Multiaddr = "/ip6/2406:7400:56:9e97::2/udp/4001/quic-v1".parse().unwrap();
        assert!(store_claimed_v6_addrs(&mut state, a, &[shared.clone()]));
        assert!(!store_claimed_v6_addrs(&mut state, b, &[shared.clone()]), "already a's");
        assert!(store_claimed_v6_addrs(&mut state, b, &[shared.clone(), own.clone()]));
        assert_eq!(state.peer_quic_addrs[&b], vec![own]);
        assert!(store_claimed_v6_addrs(&mut state, a, &[shared.clone()]), "a re-identifying keeps its own");
    }

    #[test]
    fn hole_punch_rounds_are_capped_node_wide_and_need_ipv6() {
        let mut state = LoopState::new();
        state.ipv6_capable = true;
        let addr: Multiaddr = "/ip6/2406:7400:56:9e97::1/udp/4001/quic-v1".parse().unwrap();
        let mut rounds = 0;
        for i in 0..(MAX_PUNCH_ROUNDS_PER_MINUTE + 5) {
            let p = PeerId::random();
            let a: Multiaddr = format!("/ip6/2406:7400:56:9e97::{:x}/udp/4001/quic-v1", i + 10).parse().unwrap();
            state.peer_quic_addrs.insert(p, vec![a]);
            rounds += (!v6_holepunch_targets(&mut state, p).is_empty()) as u32;
        }
        assert_eq!(rounds, MAX_PUNCH_ROUNDS_PER_MINUTE);
        // Without working IPv6, nothing at all.
        let mut state = LoopState::new();
        state.ipv6_capable = false;
        let p = PeerId::random();
        state.peer_quic_addrs.insert(p, vec![addr]);
        assert!(v6_holepunch_targets(&mut state, p).is_empty());
    }

    #[test]
    fn a_duplicate_listener_closing_leaves_the_live_one_alone() {
        let me = PeerId::random();
        let mut state = LoopState::new();
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let (live, dup) = (libp2p::core::transport::ListenerId::next(), libp2p::core::transport::ListenerId::next());
        state.relay_listeners.insert(live, eu());
        state.relay_listeners.insert(dup, eu());
        // libp2p keeps one reservation per relay and ends the other request, before any address.
        assert!(relays_to_re_reserve(&mut state, dup, &[]).is_empty(), "the relay still has a listener");
        assert!(relay_has_listener(&state, eu()));
        // The live one closing later (its connection went) does need a retry.
        assert_eq!(relays_to_re_reserve(&mut state, live, &eu_circuits(&me)).len(), 1);
        // And a request refused before reporting an address is still retried, known by its id.
        let refused = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(refused, eu());
        assert_eq!(relays_to_re_reserve(&mut state, refused, &[]).len(), 1);
        // A non-relay listener closing is no business of this.
        assert!(relays_to_re_reserve(&mut state, libp2p::core::transport::ListenerId::next(), &["/ip4/0.0.0.0/tcp/4001".parse().unwrap()]).is_empty());
    }

    #[test]
    fn a_v6_punch_dials_stored_addresses_until_a_v6_direct_or_the_cap() {
        let mut state = LoopState::new();
        state.ipv6_capable = true;
        let peer = PeerId::random();
        assert!(v6_holepunch_targets(&mut state, peer).is_empty(), "no addresses stored");
        let addr: Multiaddr = "/ip6/2406:7400:56:9e97::1/udp/4001/quic-v1".parse().unwrap();
        state.peer_quic_addrs.insert(peer, vec![addr.clone()]);
        for _ in 0..MAX_QUIC_HOLEPUNCH_ATTEMPTS {
            assert_eq!(v6_holepunch_targets(&mut state, peer), vec![addr.clone()]);
        }
        assert!(v6_holepunch_targets(&mut state, peer).is_empty(), "backed off after the cap");
        // A v4 QUIC direct isn't enough: with the count cleared, it still dials.
        state.quic_holepunch_attempts.clear();
        state.peer_connections.insert(peer, PeerConnectionInfo { quic_direct_v4: 1, ..Default::default() });
        assert_eq!(v6_holepunch_targets(&mut state, peer), vec![addr.clone()], "a v4 direct doesn't stop it");
        // A v6 one does, and clears the count.
        state.peer_connections.insert(peer, PeerConnectionInfo { quic_direct_v6: 1, ..Default::default() });
        assert!(v6_holepunch_targets(&mut state, peer).is_empty());
        assert!(!state.quic_holepunch_attempts.contains_key(&peer), "count cleared");
    }

    #[test]
    fn a_v6_punch_never_targets_a_public_relay() {
        let mut state = LoopState::new();
        state.ipv6_capable = true;
        let peer = PeerId::random();
        let ip = crate::relay::BOOTSTRAP_RELAY_IPS.iter().find(|ip| ip.contains(':')).expect("a v6 relay");
        state.peer_quic_addrs.insert(peer, vec![format!("/ip6/{ip}/udp/4001/quic-v1").parse().unwrap()]);
        assert!(v6_holepunch_targets(&mut state, peer).is_empty());
    }

    #[test]
    fn a_burst_of_requests_punches_once_per_debounce() {
        let mut state = LoopState::new();
        state.ipv6_capable = true;
        let peer = PeerId::random();
        let t0 = std::time::Instant::now();
        assert!(debounced_v6_targets(&mut state, peer, t0).is_empty(), "nothing stored: nothing to punch");
        state.peer_quic_addrs.insert(peer, vec!["/ip6/2401:4900:c907::1/udp/4941/quic-v1".parse().unwrap()]);
        assert_eq!(debounced_v6_targets(&mut state, peer, t0).len(), 1);
        assert!(debounced_v6_targets(&mut state, peer, t0 + std::time::Duration::from_secs(1)).is_empty());
        assert!(debounced_v6_targets(&mut state, peer, t0 + REPUNCH_DEBOUNCE - std::time::Duration::from_millis(1)).is_empty());
        assert_eq!(debounced_v6_targets(&mut state, peer, t0 + REPUNCH_DEBOUNCE).len(), 1);
        state.peer_connections.insert(peer, PeerConnectionInfo { quic_direct_v6: 1, ..Default::default() });
        assert!(debounced_v6_targets(&mut state, peer, t0 + REPUNCH_DEBOUNCE * 3).is_empty(), "already have v6 direct");
    }

    #[test]
    fn a_refused_punch_does_not_use_up_the_wait() {
        let mut state = LoopState::new();
        state.ipv6_capable = false;
        let peer = PeerId::random();
        state.peer_quic_addrs.insert(peer, vec!["/ip6/2401:4900:c907::1/udp/4941/quic-v1".parse().unwrap()]);
        let t0 = std::time::Instant::now();
        assert!(debounced_v6_targets(&mut state, peer, t0).is_empty(), "no IPv6: refused");
        assert!(!state.last_repunch.contains_key(&peer));
        state.ipv6_capable = true;
        assert_eq!(debounced_v6_targets(&mut state, peer, t0 + std::time::Duration::from_secs(1)).len(), 1, "so a punch can go out at once");
    }

    /// Review 7 Dec (C1): what the special-purpose registries mark as not globally reachable isn't
    /// global; NAT64 and 6to4 are judged by the IPv4 address they carry.
    #[test]
    fn special_purpose_addresses_are_not_global() {
        let ip = |s: &str| s.parse::<std::net::IpAddr>().unwrap();
        for not_global in [
            "0.1.2.3", "100.64.0.1", "100.127.255.254", "169.254.1.1", "192.0.0.9", "192.0.2.1", "198.51.100.1", "203.0.113.1",
            "198.18.0.1", "198.19.255.254", "224.0.0.251", "239.255.255.250", "240.0.0.1", "255.255.255.255",
            "ff02::fb", "ff05::1:3", "2001:db8::1", "3fff::1", "100::1", "64:ff9b:1::1",
            "64:ff9b::c0a8:101", "64:ff9b::efff:fffa", "2002:c0a8:101::1", "2002:e000:fb::1", "::ffff:224.0.0.251",
        ] {
            assert!(is_non_global_ip(ip(not_global)), "{not_global} is not global");
        }
        for global in [
            "1.2.3.4", "8.8.8.8", "45.79.190.172", "100.128.0.1", "198.17.255.1", "198.20.0.1", "192.0.1.1", "223.255.255.1",
            "2a01:4f8::1", "2600:3c03::2000:68ff:fe81:55b0", "64:ff9b::808:808", "2002:808:808::1", "::ffff:8.8.8.8", "2001:db9::1",
        ] {
            assert!(!is_non_global_ip(ip(global)), "{global} is global");
        }
    }

    #[test]
    fn identify_addresses_cannot_point_other_nodes_at_their_own_network() {
        let a = |s: &str| s.parse::<Multiaddr>().unwrap();
        // Public addresses always pass; a relay circuit too.
        assert!(identify_addr_admissible(&a("/ip4/1.2.3.7/tcp/4001"), false));
        assert!(identify_addr_admissible(&a("/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit"), false));
        assert!(identify_addr_admissible(&a("/dns4/example.org/tcp/4001"), false));
        // Loopback / private / CGNAT / link-local / ULA: only from a peer reached that way.
        for local in ["/ip4/127.0.0.1/tcp/4001", "/ip4/192.168.1.10/tcp/22", "/ip4/10.0.0.1/udp/4001/quic-v1",
                      "/ip4/100.64.1.1/tcp/1", "/ip4/169.254.1.1/tcp/1", "/ip6/::1/tcp/1", "/ip6/fd00::1/tcp/1", "/ip6/fe80::1/tcp/1"] {
            assert!(!identify_addr_admissible(&a(local), false), "{local} from a remote peer");
            assert!(identify_addr_admissible(&a(local), true), "{local} from a LAN peer");
        }
        // Never: unspecified, or a local-only transport.
        assert!(!identify_addr_admissible(&a("/ip4/0.0.0.0/tcp/4001"), true));
        assert!(!identify_addr_admissible(&a("/unix/tmp%2Fsock"), true));
        // Connections: a relayed one is never "local link", whatever the relay's address.
        assert!(is_local_link("/ip4/192.168.1.2/tcp/4001", Some("192.168.1.2")));
        assert!(!is_local_link("/ip4/192.168.1.2/tcp/4001/p2p/x/p2p-circuit", Some("192.168.1.2")));
        assert!(!is_local_link("/ip4/8.8.8.8/tcp/4001", Some("8.8.8.8")));
    }


    #[test]
    fn c11_discover_cache_fresh_policy() {
        let ttl = DISCOVER_CACHE_TTL_MS;
        let mut cache: HashMap<String, (u64, u64)> = HashMap::new();
        // model "m" discovered at t=1_000_000 under net-generation 7.
        cache.insert("m".into(), (1_000_000, 7));

        // Within TTL, same generation → fresh (early-reply eligible).
        assert!(discover_cache_fresh(&cache, "m", 1_000_000 + ttl - 1, 7, ttl));
        assert!(discover_cache_fresh(&cache, "m", 1_000_000, 7, ttl));

        // Past TTL → stale (re-query).
        assert!(!discover_cache_fresh(&cache, "m", 1_000_000 + ttl, 7, ttl));
        assert!(!discover_cache_fresh(&cache, "m", 2_000_000, 7, ttl));

        // Net-generation changed (roam/wake) → invalidated even if within TTL.
        assert!(!discover_cache_fresh(&cache, "m", 1_000_000 + 1, 8, ttl));

        // Unknown model → not fresh.
        assert!(!discover_cache_fresh(&cache, "other", 1_000_000, 7, ttl));

        // Clock skew (now < stored) must not underflow into a false "fresh".
        assert!(discover_cache_fresh(&cache, "m", 999_999, 7, ttl)); // saturating_sub → 0 < ttl
    }

    #[test]
    fn discover_answers_from_known_providers_unless_they_all_just_failed() {
        use DiscoverMode::*;
        assert_eq!(discover_mode(true, true, false), CacheHit);
        assert_eq!(discover_mode(true, false, false), AnswerThenRefresh, "no wait on the registry when providers are known");
        assert_eq!(discover_mode(true, true, true), WaitForLookup, "the retry after every candidate failed asks the registry");
        assert_eq!(discover_mode(true, false, true), WaitForLookup);
        assert_eq!(discover_mode(false, false, false), WaitForLookup);
        assert_eq!(discover_mode(false, true, false), WaitForLookup);
    }

    #[test]
    fn a_lan_join_republishes_soon_and_a_burst_only_once() {
        let t0 = std::time::Instant::now();
        let mut a = LanAnnounce::default();
        note_lan_subscriber(&mut a, t0);
        assert!(!lan_announce_due(&mut a, t0), "not before the subscription settles");
        assert!(lan_announce_due(&mut a, t0 + LAN_ANNOUNCE_DELAY));
        // More joins right after: one more re-publish, not before LAN_ANNOUNCE_EVERY.
        for ms in [100, 200, 300] {
            note_lan_subscriber(&mut a, t0 + LAN_ANNOUNCE_DELAY + std::time::Duration::from_millis(ms));
        }
        assert!(!lan_announce_due(&mut a, t0 + LAN_ANNOUNCE_DELAY + std::time::Duration::from_secs(5)));
        assert!(lan_announce_due(&mut a, t0 + LAN_ANNOUNCE_DELAY + LAN_ANNOUNCE_EVERY));
        assert!(!lan_announce_due(&mut a, t0 + LAN_ANNOUNCE_DELAY + LAN_ANNOUNCE_EVERY * 2), "nothing new since");
    }

    /// GPU test 2026-10-29: records carried no time, and the reaper kept an unconnected provider
    /// only by that time, so a consumer lost every provider it had only heard of over gossip a
    /// minute later. It goes by when the record arrived now.
    #[test]
    fn reaper_keeps_a_gossip_learned_provider_for_its_ttl() {
        let now = 10_000_000;
        assert!(keep_known_peer(false, Some(now - 60_000), None, now), "heard a minute ago, never connected");
        assert!(keep_known_peer(false, Some(now - KNOWN_PEER_TTL_MS + 1), None, now));
        assert!(!keep_known_peer(false, Some(now - KNOWN_PEER_TTL_MS), None, now), "not heard of for the whole TTL");
        assert!(!keep_known_peer(false, None, None, now));
        assert!(keep_known_peer(true, None, None, now), "connected");
    }

    /// #30 (18 Nov): a cut connection to a provider deleted its records at once, so a gateway that
    /// reconnected within seconds still answered "no provider" until the next announcement.
    #[test]
    fn a_provider_outlives_a_lost_connection_for_the_grace_only() {
        let now = 10_000_000;
        let heard = Some(now - 50_000);
        // Lost moments ago: kept, connected again or not.
        assert!(keep_known_peer(false, heard, Some(now - 5_000), now));
        assert!(keep_known_peer(true, heard, Some(now - 5_000), now));
        // Lost for the whole grace with no record since: gone, though the record is still fresh.
        assert!(!keep_known_peer(false, heard, Some(now - LOST_PEER_GRACE_MS), now));
        // ...unless we're connected again, or heard from it after losing the connection.
        assert!(keep_known_peer(true, heard, Some(now - LOST_PEER_GRACE_MS), now));
        assert!(keep_known_peer(false, Some(now - 1_000), Some(now - LOST_PEER_GRACE_MS), now));
    }

    /// Review (18 Nov): failures that can't have reached the peer's application are labelled so,
    /// and a peer refusing a lazily negotiated protocol is told apart from a dead path.
    #[test]
    fn never_sent_failures_are_labelled_and_a_refused_protocol_is_not_a_dead_path() {
        let refused = std::io::Error::from(libp2p::core::upgrade::NegotiationError::Failed);
        assert!(is_negotiation_refusal(&refused));
        let limit = std::io::Error::new(std::io::ErrorKind::Other, "max sub-streams reached");
        for f in [
            request_response::OutboundFailure::DialFailure,
            request_response::OutboundFailure::UnsupportedProtocols,
            request_response::OutboundFailure::Io(refused),
            request_response::OutboundFailure::Io(limit),
        ] {
            assert!(proxy_failure_text(&f).ends_with(NEVER_SENT), "{f:?}");
        }
        for f in [request_response::OutboundFailure::Timeout, request_response::OutboundFailure::ConnectionClosed] {
            assert!(!proxy_failure_text(&f).contains(NEVER_SENT), "{f:?}");
        }
    }

    /// Review (18 Nov): the outbound cap leaves room for the peer's own requests on the shared
    /// per-connection limit.
    #[test]
    fn the_outbound_cap_leaves_room_for_the_peers_requests() {
        let state = LoopState::new();
        let peer = PeerId::random();
        assert_eq!(proxy_slots(&state, peer), MAX_PROXY_INFLIGHT_PER_PEER);
    }

    /// #31 (18 Nov): libp2p's "max sub-streams reached" is the connection's own limit, not a dead
    /// path; counting it closed a busy gateway's connections to a healthy provider.
    #[test]
    fn the_connections_own_request_limit_is_not_a_dead_path() {
        let limit = std::io::Error::new(std::io::ErrorKind::Other, "max sub-streams reached");
        assert!(is_local_stream_limit(&limit));
        assert!(!is_local_stream_limit(&std::io::Error::new(std::io::ErrorKind::BrokenPipe, "broken pipe")));
        assert!(MAX_PROXY_INFLIGHT_PER_PEER < crate::proxy::MAX_CONCURRENT_STREAMS);
    }

    /// Review 2026-10-30: a replayed or re-forwarded copy of a provider's last record must neither
    /// renew it (a dead provider would stay listed for ever) nor replace a newer one (a roamed
    /// provider's old address would come back).
    #[test]
    fn provider_gone_needs_a_quorum_of_distinct_bootstraps() {
        let mut pending = HashMap::new();
        let (p, b1, b2) = (PeerId::random(), PeerId::random(), PeerId::random());
        let now = 1_000_000_000;
        assert_eq!(note_provider_gone(&mut pending, p, b1, 50, 2, now, now), None);
        assert_eq!(note_provider_gone(&mut pending, p, b1, 60, 2, now + 1, now + 1), None, "the same bootstrap twice is one report");
        assert_eq!(note_provider_gone(&mut pending, p, b2, 40, 2, now + 2, now + 2), Some((60, now)), "newest record time named");
        assert!(pending.is_empty());
        // Reports older than the window don't count towards a later quorum.
        assert_eq!(note_provider_gone(&mut pending, p, b1, 1, 2, now, now), None);
        assert_eq!(note_provider_gone(&mut pending, p, b2, 1, 2, now + PROVIDER_GONE_MAX_AGE_SECS * 1000 + 1, now + PROVIDER_GONE_MAX_AGE_SECS * 1000 + 1), None);
        // With one bootstrap configured, its report is enough.
        assert_eq!(note_provider_gone(&mut HashMap::new(), p, b1, 7, 1, now, now), Some((7, now)));
        // The cutoff is the earliest report's own time, not when it arrived (a replay arrives late).
        let mut late = HashMap::new();
        assert_eq!(note_provider_gone(&mut late, p, b1, 3, 2, now + 50_000, now + 50_000), None);
        assert_eq!(note_provider_gone(&mut late, p, b2, 3, 2, now + 60_000, now), Some((3, now)));
    }

    #[test]
    fn a_gone_provider_is_not_cached_again_from_a_stale_copy() {
        let rec = |t: u64| PeerRecord { libp2p_peer_id: "P".into(), model_id: "m".into(), updated_unix_ms: t, ..Default::default() };
        let mut gone = HashMap::new();
        gone.insert("P".to_string(), (150u64, 1_000u64));
        assert!(is_gone_record(&gone, &rec(150), 2_000), "the record the bootstraps saw");
        assert!(!is_gone_record(&gone, &rec(0), 2_000), "undated: can't tell, never refused");
        assert!(!is_gone_record(&gone, &rec(151), 2_000), "announced since: alive");
        assert!(!is_gone_record(&gone, &rec(100), 1_000 + GONE_MEMORY_MS), "forgotten after the memory");
        assert!(!is_gone_record(&gone, &PeerRecord { libp2p_peer_id: "Q".into(), ..rec(1) }, 2_000));
    }

    #[test]
    fn a_gone_provider_loses_only_records_no_newer_than_the_bootstraps_saw() {
        let rec = |lp: &str, m: &str, t: u64| PeerRecord { libp2p_peer_id: lp.into(), model_id: m.into(), updated_unix_ms: t, ..Default::default() };
        let mut known = HashMap::new();
        let mut received = HashMap::new();
        for r in [rec("P", "a", 100), rec("P", "b", 200), rec("Q", "a", 100), rec("P", "legacy", 0), rec("P", "legacy2", 0)] {
            let k = known_peer_key(&r);
            received.insert(k.clone(), if r.model_id == "legacy2" { 5_000 } else { 1_000 });
            known.insert(k, r);
        }
        // Bootstraps held P's records up to time 150; reports began at 2_000 (ms).
        let gone = evict_gone_provider(&mut known, &received, "P", 150, 2_000);
        assert_eq!(gone, vec!["a".to_string(), "legacy".to_string()]);
        let left: Vec<_> = known.values().map(|r| (r.libp2p_peer_id.as_str(), r.model_id.as_str())).collect();
        assert!(left.contains(&("P", "b")), "announced after what the bootstraps saw: alive");
        assert!(left.contains(&("P", "legacy2")), "an undated record received after the reports began");
        assert!(left.contains(&("Q", "a")), "another provider of the same model");
    }

    #[test]
    fn a_peers_path_now_is_direct_whenever_it_has_a_direct_connection() {
        assert_eq!(path_now(None), None, "not connected");
        assert_eq!(path_now(Some(&PeerConnectionInfo::default())), None);
        let relay = PeerConnectionInfo { tcp_relay: 1, ..Default::default() };
        assert_eq!(path_now(Some(&relay)), Some("relayed"));
        let both = PeerConnectionInfo { tcp_relay: 1, quic_direct_v6: 1, ..Default::default() };
        assert_eq!(path_now(Some(&both)), Some("direct"), "a request goes on the direct one");
        let tcp = PeerConnectionInfo { tcp_direct: 2, ..Default::default() };
        assert_eq!(path_now(Some(&tcp)), Some("direct"));
    }

    #[test]
    fn relayed_dial_backoff_doubles_to_a_cap_and_respects_relay_limits() {
        use std::time::Duration;
        let s = |d: u64| Duration::from_secs(d);
        assert_eq!(next_relay_dial_backoff(None, false), s(2));
        assert_eq!(next_relay_dial_backoff(Some(s(2)), false), s(4));
        assert_eq!(next_relay_dial_backoff(Some(s(8)), false), s(16));
        assert_eq!(next_relay_dial_backoff(Some(s(16)), false), s(16), "capped");
        assert_eq!(next_relay_dial_backoff(None, true), s(20), "the relays said no: let their budget refill");
        assert_eq!(next_relay_dial_backoff(Some(s(16)), true), s(20));
    }

    #[test]
    fn a_pinned_peer_is_dialled_on_its_pinned_addresses_alone() {
        // Exactly its pinned addresses: no relay circuit, nothing the behaviours add.
        let p = PeerId::random();
        let lo: Multiaddr = "/ip4/127.0.0.1/tcp/4111".parse().unwrap();
        let opts = pinned_dial_opts(p, vec![lo.clone()], libp2p::swarm::dial_opts::PeerCondition::Disconnected);
        assert_eq!(opts.get_peer_id(), Some(p));
        // (DialOpts keeps its address list and the extend flag private: read them off its Debug.)
        let dbg = format!("{opts:?}");
        assert!(dbg.contains(&format!("addresses: [{lo}]")), "{dbg}");
        assert!(dbg.contains("extend_addresses_through_behaviour: false"), "{dbg}");
    }

    #[test]
    fn only_a_newer_record_renews_or_replaces() {
        let (mut known, mut received) = (HashMap::new(), HashMap::new());
        let now = 10_000_000_000;
        let rec = |t: u64, host: &str| PeerRecord {
            libp2p_peer_id: "p".into(), model_id: "m".into(), host: host.into(), updated_unix_ms: t, ..Default::default()
        };
        assert_eq!(install_known_peer_in(&mut known, &mut received, "me", &rec(now - 10_000, "new"), now - 10_000), Some(Install::New));
        let key = known_peer_key(&rec(0, ""));
        // The same record again later: kept, not renewed.
        assert_eq!(install_known_peer_in(&mut known, &mut received, "me", &rec(now - 10_000, "new"), now), Some(Install::Duplicate));
        assert_eq!(received[&key], now - 10_000);
        // An older one: refused, the newer address stays.
        assert_eq!(install_known_peer_in(&mut known, &mut received, "me", &rec(now - 20_000, "old"), now), None);
        assert_eq!(known[&key].host, "new");
        // A legacy (time 0) copy can't roll a dated record back either.
        assert_eq!(install_known_peer_in(&mut known, &mut received, "me", &rec(0, "legacy"), now), None);
        assert_eq!(known[&key].host, "new");
        // A newer one replaces and renews.
        assert_eq!(install_known_peer_in(&mut known, &mut received, "me", &rec(now - 1_000, "newer"), now), Some(Install::Renewed));
        assert_eq!((known[&key].host.as_str(), received[&key]), ("newer", now));
        // Over an hour old: refused outright.
        let (mut k2, mut r2) = (HashMap::new(), HashMap::new());
        assert_eq!(install_known_peer_in(&mut k2, &mut r2, "me", &rec(now - dht::MAX_RECORD_AGE_MS - 1, "x"), now), None);
        // Undated records (from nodes older than 29 Oct) are refused since phase 4.
        assert_eq!(install_known_peer_in(&mut k2, &mut r2, "me", &rec(0, "a"), now - 5), None);
        assert!(k2.is_empty());
    }

    fn ma(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    #[test]
    fn identify_puts_only_circuits_through_our_relays_in_the_routing_table() {
        let (peer, relay, stranger) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut trusted = crate::relay::TrustedRelays::default();
        trusted.add(&ma(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}")));
        let ours = ma(&format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{peer}"));
        let theirs = ma(&format!("/ip4/9.9.9.9/tcp/4001/p2p/{stranger}/p2p-circuit/p2p/{peer}"));
        let claims = vec![
            ma("/ip4/8.8.8.8/tcp/4001"),        // a direct claim: never into the table
            ma("/ip6/2606:4700::1111/udp/4001/quic-v1"),
            theirs,                              // a circuit through a relay we don't use
            ours.clone(),
        ];
        let got = identify_routing_addrs(&claims, &peer, &trusted, true);
        assert_eq!(got.len(), 1);
        assert!(got[0].to_string().contains(&relay.to_base58()), "{got:?}");
        // The relay's real peer id in front of other machines' addresses (review 2026-10-29, which
        // this test used to accept): none goes into the table, however many it claims.
        let flood: Vec<Multiaddr> = (0..50)
            .map(|i| ma(&format!("/ip4/45.79.190.{i}/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{peer}")))
            .filter(|a| !a.to_string().starts_with("/ip4/45.79.190.172/"))
            .collect();
        assert!(identify_routing_addrs(&flood, &peer, &trusted, true).is_empty());
        // Many genuine ones (a relay known at several addresses) are still capped.
        for i in 0..20 {
            trusted.add_for(relay, ma(&format!("/ip4/45.79.191.{i}/tcp/4001")));
        }
        let many: Vec<Multiaddr> = (0..20)
            .map(|i| ma(&format!("/ip4/45.79.191.{i}/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{peer}")))
            .collect();
        assert_eq!(identify_routing_addrs(&many, &peer, &trusted, true).len(), MAX_IDENTIFY_CIRCUIT_ADDRS);
    }

    #[test]
    fn a_relays_own_addresses_are_taken_global_only_on_the_public_network() {
        let claims = vec![
            ma("/ip4/127.0.0.1/tcp/4001"),
            ma("/ip4/10.0.0.5/tcp/4001"),
            ma("/ip4/172.17.0.1/tcp/4001"),
            ma("/ip4/45.79.190.172/udp/4001/quic-v1"),
            ma("/ip6/2600:3c03::2000:68ff:fe81:55b0/tcp/4001"),
            ma(&format!("/ip4/1.2.3.4/tcp/4001/p2p/{}/p2p-circuit", PeerId::random())),
        ];
        let public = relay_self_addrs(&claims, true);
        assert_eq!(public, vec![claims[3].clone(), claims[4].clone()]);
        let private = relay_self_addrs(&claims, false);
        assert_eq!(private.len(), 5, "a private deployment's relays are its own: their LAN addresses count");
    }

    #[test]
    fn identify_dial_addresses_only_on_the_ip_the_connection_comes_from() {
        let conn = ma("/ip4/54.116.38.169/tcp/51868");
        let claims = vec![
            ma("/ip4/54.116.38.169/tcp/4001"),
            ma("/ip4/54.116.38.169/udp/4001/quic-v1"),
            ma("/ip4/1.2.3.4/tcp/22"),          // someone else's machine
            ma("/ip4/10.0.0.5/tcp/4001"),       // a private address, not a LAN peer
        ];
        let got = identify_dial_addrs(&claims, Some(&conn), false, true);
        assert_eq!(got, vec![claims[0].clone(), claims[1].clone()]);
        assert!(identify_dial_addrs(&claims, None, false, true).is_empty(), "a relayed connection gives none");
        let many: Vec<Multiaddr> = (4000..4020).map(|p| ma(&format!("/ip4/54.116.38.169/tcp/{p}"))).collect();
        assert_eq!(identify_dial_addrs(&many, Some(&conn), false, true).len(), MAX_IDENTIFY_DIAL_ADDRS);
        // A LAN peer's own LAN address is fine for a LAN dial.
        let lan = ma("/ip4/192.168.1.6/tcp/60000");
        assert_eq!(identify_dial_addrs(&[ma("/ip4/192.168.1.6/tcp/4111")], Some(&lan), true, true).len(), 1);
    }

    #[test]
    fn only_a_dht_servers_global_direct_addresses_go_into_the_routing_table() {
        let ma = |s: &str| s.parse::<Multiaddr>().unwrap();
        let direct = vec![ma("/ip4/45.79.190.172/udp/4001/quic-v1"), ma("/ip4/192.168.1.6/tcp/4111")];
        assert_eq!(kad_addrs_from_identify(true, true, &direct), vec![ma("/ip4/45.79.190.172/udp/4001/quic-v1")]);
        assert!(kad_addrs_from_identify(false, true, &direct).is_empty(), "a peer that doesn't serve the DHT gives none");
        assert_eq!(kad_addrs_from_identify(true, false, &direct), direct, "a private network takes its private addresses");
        assert!(kad_addrs_from_identify(false, false, &direct).is_empty());
    }

    #[test]
    fn holepunch_dials_only_a_few_global_ipv6_quic_addresses() {
        let claims = vec![
            ma("/ip6/::1/udp/4001/quic-v1"),
            ma("/ip6/fd00::1/udp/4001/quic-v1"),
            ma("/ip6/fe80::1/udp/4001/quic-v1"),
            ma("/ip6/::ffff:1.2.3.4/udp/4001/quic-v1"),
            ma("/ip6/ff02::1/udp/4001/quic-v1"),
            ma("/ip6/2001:db8::1/udp/4001/quic-v1"),
            ma("/ip6/2401:4900:1cb9:a4e7::1/tcp/4001"), // not QUIC
            ma("/ip6/2401:4900:1cb9:a4e7::1/udp/4001/quic-v1"),
            ma("/ip6/2401:4900:1cb9:a4e7::2/udp/4001/quic-v1"),
            ma("/ip6/2401:4900:1cb9:a4e7::3/udp/4001/quic-v1"),
        ];
        let got = holepunch_v6_addrs(&claims);
        assert_eq!(got, vec![claims[7].clone(), claims[8].clone()]);
    }

    #[test]
    fn c11_prune_discover_cache_bounds_the_map() {
        let ttl = DISCOVER_CACHE_TTL_MS;
        let now = 1_000_000u64;
        let mut cache: HashMap<String, (u64, u64)> = HashMap::new();
        cache.insert("fresh".into(), (now - 1, 5)); // within TTL, current gen → keep
        cache.insert("stale".into(), (now - ttl - 1, 5)); // past TTL → drop
        cache.insert("oldgen".into(), (now - 1, 4)); // superseded net-generation → drop
        prune_discover_cache(&mut cache, now, 5, ttl);
        let mut keys: Vec<String> = cache.keys().cloned().collect();
        keys.sort();
        assert_eq!(keys, vec!["fresh".to_string()]);
    }

    #[test]
    fn two_providers_sharing_an_openhydra_id_keep_separate_entries() {
        // Two keys whose 64-bit OpenHydra ids collide still have distinct libp2p ids.
        let rec = |libp2p: &str| PeerRecord {
            peer_id: "0123456789abcdef".into(),
            model_id: "qwen".into(),
            libp2p_peer_id: libp2p.into(),
            ..Default::default()
        };
        let mut known: HashMap<String, PeerRecord> = HashMap::new();
        known.insert(known_peer_key(&rec("12D3KooWa")), rec("12D3KooWa"));
        known.insert(known_peer_key(&rec("12D3KooWb")), rec("12D3KooWb"));
        assert_eq!(known.len(), 2, "neither shadows the other's routing entry");
    }

    #[test]
    fn known_peer_key_keeps_every_model_of_a_multi_model_provider() {
        // The flicker bug: a provider node serving N models announces N records that all share
        // its node `peer_id`. Keyed by peer_id alone they clobbered each other (one model shown,
        // flickering). Keyed by (peer_id, model_id) all coexist.
        let rec = |model: &str| PeerRecord {
            peer_id: "node-A".into(),
            model_id: model.into(),
            libp2p_peer_id: "12D3KooWnodeA".into(),
            ..Default::default()
        };
        let mut known: HashMap<String, PeerRecord> = HashMap::new();
        known.insert(known_peer_key(&rec("qwen3.5-4b-mlx")), rec("qwen3.5-4b-mlx"));
        known.insert(known_peer_key(&rec("nomic-embed")), rec("nomic-embed"));
        // Both survive — no clobber.
        assert_eq!(known.len(), 2);
        let mut models: Vec<String> = known.values().map(|r| r.model_id.clone()).collect();
        models.sort();
        assert_eq!(models, vec!["nomic-embed".to_string(), "qwen3.5-4b-mlx".to_string()]);
        // Re-announcing the same (peer, model) refreshes in place, not a third row.
        known.insert(known_peer_key(&rec("nomic-embed")), rec("nomic-embed"));
        assert_eq!(known.len(), 2);
        // A value-based evict (how disconnect/reap work) drops ALL of the node's models at once.
        known.retain(|_, r| r.libp2p_peer_id != "12D3KooWnodeA");
        assert!(known.is_empty());
    }

    /// Round 8 N8-2 / round 9 C9-1: a record dated far ahead is refused; one peer's records, and
    /// all of them, are bounded by when they were received, never evicting our own.
    #[test]
    fn known_provider_records_are_bounded_and_never_dated_ahead() {
        let now = 10_000_000;
        let rec = |peer: &str, model: &str, at: u64| PeerRecord {
            peer_id: format!("n-{peer}"),
            model_id: model.into(),
            libp2p_peer_id: peer.into(),
            updated_unix_ms: at,
            ..Default::default()
        };
        let mut known: HashMap<String, PeerRecord> = HashMap::new();
        let mut received: HashMap<String, u64> = HashMap::new();
        let mut put = |r: PeerRecord, t: u64| install_known_peer_in(&mut known, &mut received, "ME", &r, t);
        assert_eq!(put(rec("A", "m", now + MAX_RECORD_SKEW_MS + 1), now), None);
        assert_eq!(put(rec("A", "m", 0), now), None, "undated: refused since phase 4");
        assert_eq!(put(rec("A", "m", now), now), Some(Install::New), "an honest record");
        assert_eq!(put(rec("A", "m", now + 1), now + 1), Some(Install::Renewed), "a refresh");
        assert_eq!(put(rec("ME", "mine", now), now), Some(Install::New));
        assert_eq!(put(rec("C", "x\" onclick=\"y", now), now), None, "an odd model name is never cached");
        // A flood of one peer's records, dated "now" by its signer, received after A's: its own
        // least recently received go, nobody else's.
        for i in 0..MAX_KNOWN_RECORDS_PER_PEER as u64 + 5 {
            put(rec("B", &format!("fake-{i}"), now), now + 10 + i);
        }
        drop(put);
        assert_eq!(known.values().filter(|r| r.libp2p_peer_id == "B").count(), MAX_KNOWN_RECORDS_PER_PEER);
        assert!(!known.values().any(|r| r.model_id == "fake-0"), "B's earliest went");
        assert!(known.values().any(|r| r.libp2p_peer_id == "A"), "A's honest record stays");
        assert!(known.values().any(|r| r.libp2p_peer_id == "ME"), "our own stays");
        assert_eq!(received.len(), known.len());
    }

    // ── M6: per-model MODEL_WITHDRAWN tombstone eviction ─────────────────
    fn m6_rec(libp2p: &str, model: &str) -> PeerRecord {
        PeerRecord {
            peer_id: format!("node-for-{libp2p}"),
            model_id: model.into(),
            libp2p_peer_id: libp2p.into(),
            ..Default::default()
        }
    }

    #[test]
    fn m6_evict_withdrawn_model_drops_only_the_matching_peer_and_model() {
        let mut known: HashMap<String, PeerRecord> = HashMap::new();
        // Peer A serves two models; peer B serves one of the same model names.
        for r in [
            m6_rec("12D3KooWA", "qwen3-coder"),
            m6_rec("12D3KooWA", "llama3.1"),
            m6_rec("12D3KooWB", "qwen3-coder"),
        ] {
            known.insert(known_peer_key(&r), r);
        }
        assert_eq!(known.len(), 3);

        // A withdraws just "qwen3-coder": only A's qwen3-coder goes. A's llama3.1 stays
        // (A is still up serving it), and B's qwen3-coder is untouched (different peer).
        let evicted = evict_withdrawn_model(&mut known, "12D3KooWA", "qwen3-coder");
        assert_eq!(evicted, 1);
        assert_eq!(known.len(), 2);
        let mut left: Vec<(String, String)> = known
            .values()
            .map(|r| (r.libp2p_peer_id.clone(), r.model_id.clone()))
            .collect();
        left.sort();
        assert_eq!(
            left,
            vec![
                ("12D3KooWA".to_string(), "llama3.1".to_string()),
                ("12D3KooWB".to_string(), "qwen3-coder".to_string()),
            ]
        );
    }

    #[test]
    fn m6_evict_withdrawn_model_unknown_pair_is_a_noop() {
        let mut known: HashMap<String, PeerRecord> = HashMap::new();
        let r = m6_rec("12D3KooWA", "qwen3-coder");
        known.insert(known_peer_key(&r), r);
        // A model we never learned from that peer → nothing removed, map intact.
        assert_eq!(evict_withdrawn_model(&mut known, "12D3KooWA", "not-served"), 0);
        assert_eq!(evict_withdrawn_model(&mut known, "12D3KooWZ", "qwen3-coder"), 0);
        assert_eq!(known.len(), 1);
    }

    #[test]
    fn m6_desired_diff_yields_exactly_the_unshared_models() {
        // Mirrors announce_models_inner's tombstone diff: last pass advertised {a, b, c};
        // this pass's intent is {a, c}; so exactly {b} is withdrawn, and {a,c} becomes the new
        // baseline (no tombstone for a still-shared or a newly-shared model).
        use std::collections::BTreeSet;
        let last: BTreeSet<String> =
            ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let desired: BTreeSet<String> =
            ["a", "c", "d"].iter().map(|s| s.to_string()).collect();
        let withdrawn: Vec<String> = last.difference(&desired).cloned().collect();
        assert_eq!(withdrawn, vec!["b".to_string()]);
    }

    #[test]
    fn m6_f1_withdrawal_freshness_window() {
        let max = MODEL_WITHDRAWN_MAX_AGE_SECS;
        let now = 1_000_000u64;
        // Exactly-now and within the window (either direction) → fresh.
        assert!(withdrawal_is_fresh(now, now, max));
        assert!(withdrawal_is_fresh(now - max, now, max)); // oldest still-accepted
        assert!(withdrawal_is_fresh(now + max, now, max)); // future-skew boundary
        assert!(withdrawal_is_fresh(now - max + 1, now, max));
        // Older than the window → stale (a replay lands here once the original ages out).
        assert!(!withdrawal_is_fresh(now - max - 1, now, max));
        assert!(!withdrawal_is_fresh(now - 3600, now, max));
        // Absurd future timestamp → also rejected (can't outrun the age check).
        assert!(!withdrawal_is_fresh(now + max + 1, now, max));
        // Clock at 0 vs a real timestamp must not underflow into a false "fresh".
        assert!(!withdrawal_is_fresh(1_000_000, 0, max));
    }

    #[test]
    fn test_globally_reachable_addr_gate() {
        let g = |s: &str| is_globally_reachable_addr(&s.parse::<Multiaddr>().unwrap());

        // Globally routable — eligible to promote us to a Kad server.
        assert!(g("/ip4/45.79.190.172/tcp/4001"));
        assert!(g("/ip6/2a03:4000:41:ed1::1/tcp/4001"));
        assert!(g("/ip4/8.8.8.8/udp/4001/quic-v1"));

        // Private / LAN (RFC1918) — a NAT'd peer's listen addr must NOT promote.
        assert!(!g("/ip4/192.168.1.5/tcp/4001"));
        assert!(!g("/ip4/10.0.0.9/tcp/4001"));
        assert!(!g("/ip4/172.16.4.4/tcp/4001"));
        // CGNAT (100.64/10) and link-local / loopback / unspecified.
        assert!(!g("/ip4/100.64.1.1/tcp/4001"));
        assert!(!g("/ip4/169.254.1.1/tcp/4001"));
        assert!(!g("/ip4/127.0.0.1/tcp/4001"));
        assert!(!g("/ip4/0.0.0.0/tcp/4001"));

        // IPv6 non-global: ULA (fc00::/7), link-local (fe80::/10), loopback, doc.
        assert!(!g("/ip6/fd00::1/tcp/4001"));
        assert!(!g("/ip6/fe80::1/tcp/4001"));
        assert!(!g("/ip6/::1/tcp/4001"));
        assert!(!g("/ip6/2001:db8::1/tcp/4001"));

        // A relay-circuit address is never "us being reachable".
        assert!(!g("/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit"));
    }

    #[test]
    fn only_the_simulator_switch_makes_172_16_public() {
        let check = |s: &str, sim: bool| reachable_addr_check(&s.parse::<Multiaddr>().unwrap(), sim);
        // Off (every real node): 172.16.0.0/12 is private, as before.
        assert!(!check("/ip4/172.31.72.84/udp/4001/quic-v1", false));
        // On: all of 172.16.0.0/12 and nothing past it.
        assert!(check("/ip4/172.31.72.84/udp/4001/quic-v1", true));
        assert!(check("/ip4/172.16.0.1/tcp/4001", true));
        // Just outside the range (public addresses anyway): the switch changes nothing.
        for edge in ["/ip4/172.32.0.1/tcp/4001", "/ip4/172.15.255.255/tcp/4001"] {
            assert_eq!(check(edge, true), check(edge, false), "{edge}");
        }
        // The NAT homes (10/8), home LANs (192.168/16), CGNAT and loopback stay private.
        assert!(!check("/ip4/10.101.0.2/tcp/4001", true));
        assert!(!check("/ip4/192.168.0.5/tcp/4001", true));
        assert!(!check("/ip4/100.64.1.1/tcp/4001", true));
        assert!(!check("/ip4/127.0.0.1/tcp/4001", true));
        // A relay circuit through a 172.31 relay is still not "us being reachable".
        assert!(!check("/ip4/172.31.72.89/udp/4001/quic-v1/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit", true));
    }

    #[test]
    fn test_is_real_interface_addr() {
        let r = |s: &str| is_real_interface_addr(&s.parse::<Multiaddr>().unwrap());

        // Real interface addrs (LAN or global, v4 or v6) — their up/down IS a
        // network change and should arm a rebootstrap.
        assert!(r("/ip4/192.168.1.5/tcp/4001"));
        assert!(r("/ip4/45.79.190.172/udp/4001/quic-v1"));
        assert!(r("/ip6/2406:7400:56:7e7::e4c6/tcp/4001"));
        assert!(r("/ip4/10.0.0.9/tcp/4001"));

        // Loopback churns on nothing meaningful — must NOT trigger a rebuild.
        assert!(!r("/ip4/127.0.0.1/tcp/4001"));
        assert!(!r("/ip6/::1/udp/4001/quic-v1"));

        // Relay-circuit reservations are the F-5 path's job, not interface events.
        assert!(!r(
            "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit"
        ));
    }

    #[test]
    fn test_zombie_failure_gating() {
        let mut streaks: HashMap<PeerId, u32> = HashMap::new();
        let p = PeerId::random();

        // A protocol-level failure (peer alive, e.g. UnsupportedProtocols)
        // never counts toward eviction and leaves no streak behind.
        assert!(!record_proxy_failure(&mut streaks, p, false));
        assert!(streaks.is_empty());

        // First dead-path failure: suspect but tolerated (could be one slow
        // generation). Second consecutive: evict — and the streak resets so a
        // re-established peer starts clean.
        assert!(!record_proxy_failure(&mut streaks, p, true));
        assert_eq!(streaks.get(&p), Some(&1));
        assert!(record_proxy_failure(&mut streaks, p, true));
        assert!(streaks.is_empty());

        // A successful round-trip clears an in-progress streak: the next
        // failure starts over at 1 instead of tripping the threshold.
        assert!(!record_proxy_failure(&mut streaks, p, true));
        record_proxy_success(&mut streaks, &p);
        assert!(!record_proxy_failure(&mut streaks, p, true));
        assert_eq!(streaks.get(&p), Some(&1));

        // Streaks are per-peer: q's failures don't advance p's streak.
        let q = PeerId::random();
        assert!(!record_proxy_failure(&mut streaks, q, true));
        assert!(record_proxy_failure(&mut streaks, p, true)); // p reaches 2
        assert_eq!(streaks.get(&q), Some(&1)); // q untouched at 1

        // A protocol failure mid-streak doesn't advance OR reset the count.
        assert!(!record_proxy_failure(&mut streaks, q, false));
        assert_eq!(streaks.get(&q), Some(&1));
    }

    #[test]
    fn test_upnp_reassert_decision() {
        let a: Multiaddr = "/ip4/45.79.190.172/tcp/4001".parse().unwrap();
        let b: Multiaddr = "/ip6/2a03:4000:41:ed1::1/tcp/4001".parse().unwrap();
        let upnp: std::collections::HashSet<Multiaddr> = [a.clone(), b.clone()].into_iter().collect();

        // AutoNAT not Private, both addrs already confirmed → nothing to re-assert.
        let confirmed: std::collections::HashSet<Multiaddr> = [a.clone(), b.clone()].into_iter().collect();
        assert!(upnp_addrs_to_reassert(&upnp, &confirmed, false).is_empty());

        // AutoNAT not Private, `a` dropped from the confirmed set → re-assert just `a`.
        let confirmed: std::collections::HashSet<Multiaddr> = [b.clone()].into_iter().collect();
        assert_eq!(upnp_addrs_to_reassert(&upnp, &confirmed, false), vec![a.clone()]);

        // AutoNAT Private → suppress entirely, even though `a` is missing (a broken
        // map keeps AutoNAT Private; must not be re-promoted into a black hole).
        assert!(upnp_addrs_to_reassert(&upnp, &confirmed, true).is_empty());

        // No tracked UPnP addresses → nothing to do.
        assert!(upnp_addrs_to_reassert(&std::collections::HashSet::new(), &confirmed, false).is_empty());
    }

    #[test]
    fn test_is_ipv6_multiaddr() {
        // F-9: detect /ip6/ in plain and relay-circuit multiaddrs.
        let v4: Multiaddr = "/ip4/1.2.3.4/tcp/4001".parse().unwrap();
        let v6: Multiaddr = "/ip6/2001:db8::1/tcp/4001".parse().unwrap();
        let v4_circuit: Multiaddr =
            "/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit"
                .parse().unwrap();
        let v6_circuit: Multiaddr =
            "/ip6/2001:db8::1/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb/p2p-circuit"
                .parse().unwrap();
        assert!(!is_ipv6_multiaddr(&v4));
        assert!(is_ipv6_multiaddr(&v6));
        assert!(!is_ipv6_multiaddr(&v4_circuit));
        assert!(is_ipv6_multiaddr(&v6_circuit));
    }

    #[test]
    fn test_relay_circuit_addrs_v6_gating() {
        // F-9: BOOTSTRAP_RELAYS has both v4 and v6 entries per relay. With
        // ipv6_capable=false the result must contain ZERO /ip6/ circuits;
        // with =true it must contain at least one (proves we didn't drop them
        // unconditionally). Every entry must be a p2p-circuit to the target.
        let target: PeerId =
            "12D3KooWRL36gMob4EcmXGb1wWd1HnzihPd8KBpiNdxF59kDUhCN".parse().unwrap();

        let relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let no_v6 = relay_circuit_addrs(&relays, target, false);
        assert!(!no_v6.is_empty(), "should still have v4 relay circuits");
        assert!(
            no_v6.iter().all(|a| !is_ipv6_multiaddr(a)),
            "ipv6_capable=false must drop all /ip6/ circuits",
        );
        assert!(
            no_v6.iter().all(|a| a.iter()
                .any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit))),
            "every entry must be a p2p-circuit",
        );

        let with_v6 = relay_circuit_addrs(&relays, target, true);
        assert!(with_v6.len() > no_v6.len(), "v6-capable yields more circuits");
        assert!(
            with_v6.iter().any(|a| is_ipv6_multiaddr(a)),
            "ipv6_capable=true must keep /ip6/ circuits",
        );
    }

    #[test]
    fn test_connection_tier_classification() {
        // F-3: (transport, is_ipv6) → ladder rung name; every result must be a
        // known tier so the metrics dict keys are stable.
        assert_eq!(connection_tier(TransportType::QuicDirect, true), "direct_quic_v6");
        assert_eq!(connection_tier(TransportType::QuicDirect, false), "direct_quic_v4");
        assert_eq!(connection_tier(TransportType::TcpDirect, true), "direct_tcp_v6");
        assert_eq!(connection_tier(TransportType::TcpDirect, false), "direct_tcp_v4");
        // Relay is AF-agnostic (always reported as "relay").
        assert_eq!(connection_tier(TransportType::TcpRelay, true), "relay");
        assert_eq!(connection_tier(TransportType::TcpRelay, false), "relay");
        // All produced names are in the canonical CONNECTION_TIERS set.
        for t in [TransportType::QuicDirect, TransportType::TcpDirect, TransportType::TcpRelay] {
            for v6 in [true, false] {
                assert!(CONNECTION_TIERS.contains(&connection_tier(t, v6)),
                    "tier {:?}/{} not in CONNECTION_TIERS", t, v6);
            }
        }
    }

    #[test]
    fn test_reservation_retry_delay_backoff_schedule() {
        // F-5: fast initial retries then exponential backoff capped at 120s.
        assert_eq!(reservation_retry_delay_ms(1), 1_000);   // 1s
        assert_eq!(reservation_retry_delay_ms(2), 2_000);   // 2s
        assert_eq!(reservation_retry_delay_ms(3), 4_000);   // 4s
        assert_eq!(reservation_retry_delay_ms(4), 8_000);   // 8s
        assert_eq!(reservation_retry_delay_ms(5), 16_000);  // 16s
        assert_eq!(reservation_retry_delay_ms(6), 32_000);  // 32s
        assert_eq!(reservation_retry_delay_ms(7), 64_000);  // 64s
        // Capped at 120s from attempt 8 onward — and never overflows for
        // large/pathological attempt counts.
        assert_eq!(reservation_retry_delay_ms(8), 120_000);
        assert_eq!(reservation_retry_delay_ms(12), 120_000);
        // A relay that keeps refusing: every 10 minutes, logged once an hour.
        assert_eq!(reservation_retry_delay_ms(13), 600_000);
        assert_eq!(reservation_retry_delay_ms(50), 600_000);
        assert_eq!(reservation_retry_delay_ms(u32::MAX), 600_000);
        assert!((1..=12).all(reservation_retry_loud));
        assert_eq!((13..=36).filter(|a| reservation_retry_loud(*a)).count(), 4, "one an hour");
        // Monotonic non-decreasing.
        let mut prev = 0u64;
        for a in 1..=20u32 {
            let d = reservation_retry_delay_ms(a);
            assert!(d >= prev, "backoff must be non-decreasing at attempt {a}");
            prev = d;
        }
    }

    #[test]
    fn test_shared_proxy_queue_caps_at_max() {
        // Audit 2.4: pushing past PROXY_QUEUE_MAX drops oldest, never grows
        // unbounded.
        let q = SharedProxyQueue::new();
        for i in 0..(PROXY_QUEUE_MAX + 100) {
            q.push((format!("req-{i}"), "12D3KooWsrc".to_string(), vec![0u8; 4]));
        }
        let len = q.queue.lock().unwrap().len();
        assert_eq!(len, PROXY_QUEUE_MAX, "queue must be capped at PROXY_QUEUE_MAX");
        // Oldest dropped: the first surviving item is req-100, not req-0.
        let front = q.queue.lock().unwrap().front().unwrap().0.clone();
        assert_eq!(front, "req-100");
    }

    #[test]
    fn test_record_to_discovered_direct() {
        let r = PeerRecord {
            peer_id: "mac-a".into(),
            model_id: "qwen".into(),
            host: "192.168.1.10".into(),
            port: 50051,
            layer_start: 0,
            layer_end: 12,
            total_layers: 24,
            requires_relay: false,
            ..Default::default()
        };
        let d = record_to_discovered(&r);
        assert_eq!(d.reachable_address, "192.168.1.10:50051");
        assert_eq!(d.layer_start, 0);
        assert_eq!(d.layer_end, 12);
    }

    #[test]
    fn test_record_to_discovered_relay() {
        let r = PeerRecord {
            peer_id: "mac-b".into(),
            model_id: "qwen".into(),
            host: "10.0.0.5".into(),
            port: 50051,
            requires_relay: true,
            relay_address: "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooW.../p2p-circuit".into(),
            ..Default::default()
        };
        let d = record_to_discovered(&r);
        assert_eq!(d.reachable_address, r.relay_address);
        assert!(d.requires_relay);
    }

    #[test]
    fn test_extract_ip() {
        let addr: Multiaddr = "/ip4/1.2.3.4/tcp/4001".parse().unwrap();
        assert_eq!(extract_ip_from_multiaddr(&addr), Some("1.2.3.4".into()));
    }

    #[test]
    fn test_extract_ip_from_multiaddr_str() {
        assert_eq!(
            extract_ip_from_multiaddr_str("/ip4/45.79.190.172/tcp/4001"),
            Some("45.79.190.172".into()),
        );
        assert_eq!(
            extract_ip_from_multiaddr_str("/ip4/192.168.1.11/tcp/4001"),
            Some("192.168.1.11".into()),
        );
        assert_eq!(
            extract_ip_from_multiaddr_str(
                "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL/p2p-circuit/p2p/12D3KooW9xM53"
            ),
            Some("45.79.190.172".into()),
        );
    }

    #[test]
    fn test_relay_ip_detection() {
        assert!(crate::relay::is_bootstrap_relay_ip("45.79.190.172"));
        assert!(crate::relay::is_bootstrap_relay_ip("172.105.69.49"));
        assert!(crate::relay::is_bootstrap_relay_ip("172.104.164.98"));
        assert!(!crate::relay::is_bootstrap_relay_ip("192.168.1.11"));
        assert!(!crate::relay::is_bootstrap_relay_ip("10.192.11.51"));
    }

    // ── Fix 2 tests ──

    #[test]
    fn test_classify_transport_quic_direct() {
        assert_eq!(
            classify_transport("/ip6/2409:40f4:1e:b425::/udp/4001/quic-v1"),
            TransportType::QuicDirect,
        );
    }

    #[test]
    fn test_classify_transport_quic_v4() {
        assert_eq!(
            classify_transport("/ip4/192.168.1.10/udp/4001/quic-v1"),
            TransportType::QuicDirect,
        );
    }

    #[test]
    fn test_classify_transport_tcp_direct() {
        assert_eq!(
            classify_transport("/ip4/192.168.1.10/tcp/4001"),
            TransportType::TcpDirect,
        );
    }

    #[test]
    fn test_classify_transport_tcp_relay_circuit() {
        assert_eq!(
            classify_transport("/ip4/45.79.190.172/tcp/4001/p2p/12D3KooW.../p2p-circuit/p2p/12D3KooW..."),
            TransportType::TcpRelay,
        );
    }

    /// D4 (live test 7 Dec): a link to a relay's own address, counted as relayed, keeps its
    /// address; a relayed circuit's never does.
    #[test]
    fn a_reclassified_relay_link_keeps_its_address() {
        assert!(records_direct_ip(TransportType::QuicDirect, false));
        assert!(records_direct_ip(TransportType::TcpDirect, false));
        assert!(records_direct_ip(TransportType::TcpRelay, true), "reclassified: the server's own address");
        assert!(!records_direct_ip(TransportType::TcpRelay, false), "a circuit: the relay's address, not the peer's");
    }

    #[test]
    fn test_classify_transport_relay_ip_without_circuit() {
        // Without /p2p-circuit/ in the string, even relay IP classifies as TcpDirect.
        // The reclassification in ConnectionEstablished handles this case.
        assert_eq!(
            classify_transport("/ip4/45.79.190.172/tcp/4001"),
            TransportType::TcpDirect,
        );
    }

    #[test]
    fn test_classify_transport_bare_p2p_is_not_direct() {
        // Live-caught 2026-07-12: a relayed inbound connection's listener-side
        // send_back_addr is a bare `/p2p/<peer>` (no transport, no circuit). It
        // must NOT be counted as direct (that inflated provider direct_conns and
        // could make C-N1 close a real relay). No `/tcp/` or `/udp/` → relay.
        assert_eq!(
            classify_transport("/p2p/12D3KooWSkRDF79TqQ476KaisamEZqgTkR1W6rKyDta7jCjwXZcZ"),
            TransportType::TcpRelay,
        );
        // A genuine QUIC direct (has /udp/ + /quic-v1) still classifies correctly.
        assert_eq!(
            classify_transport("/ip4/85.209.48.209/udp/4101/quic-v1/p2p/12D3KooWSkRD"),
            TransportType::QuicDirect,
        );
    }

    #[test]
    fn test_peer_connection_info() {
        let mut info = PeerConnectionInfo::default();
        assert!(!info.has_direct());
        info.quic_direct_v4 = 1;
        assert!(info.has_direct());
        info.quic_direct_v4 = 0;
        info.quic_direct_v6 = 1;
        assert!(info.has_direct());
        info.quic_direct_v6 = 0;
        info.tcp_direct = 1;
        assert!(info.has_direct());
        info.tcp_direct = 0;
        info.tcp_relay = 1;
        assert!(!info.has_direct());
    }

    // ── C-N1: grace-delayed relay close ────────────────────────────────────

    #[test]
    fn v6_upgrade_pursued_until_a_v6_quic_direct_exists() {
        // v6-first: keep pursuing v6 even when a v4 QUIC direct already exists.
        let mut info = PeerConnectionInfo::default();
        assert!(should_pursue_v6_upgrade(None), "no tracked conn → pursue");
        assert!(should_pursue_v6_upgrade(Some(&info)), "no direct yet → pursue");
        info.quic_direct_v4 = 1;
        assert!(
            should_pursue_v6_upgrade(Some(&info)),
            "a v4 QUIC direct must NOT stop the v6 upgrade (the fix)"
        );
        info.tcp_direct = 1;
        assert!(should_pursue_v6_upgrade(Some(&info)), "a tcp direct doesn't count either");
        info.quic_direct_v6 = 1;
        assert!(
            !should_pursue_v6_upgrade(Some(&info)),
            "once we hold a v6 QUIC direct we're done — don't churn"
        );
    }

    #[test]
    fn a_peers_relays_are_those_its_relayed_connections_run_through() {
        use libp2p::swarm::ConnectionId;
        let (r1, r2) = (PeerId::random(), PeerId::random());
        let mut via = HashMap::new();
        via.insert(ConnectionId::new_unchecked(1), r1);
        via.insert(ConnectionId::new_unchecked(2), r2);
        via.insert(ConnectionId::new_unchecked(3), r1);
        // Connection 4 is a direct one to a relay's own address counted as relayed: it has no relay hop.
        let ids = [ConnectionId::new_unchecked(3), ConnectionId::new_unchecked(1), ConnectionId::new_unchecked(4)];
        assert_eq!(relays_of(&ids, &via), vec![r1.to_base58()], "once each, and only real circuits");
        let mut both = vec![r1.to_base58(), r2.to_base58()];
        both.sort();
        assert_eq!(relays_of(&[ConnectionId::new_unchecked(2), ConnectionId::new_unchecked(1)], &via), both);
        assert!(relays_of(&[], &via).is_empty(), "a direct-only peer has none");
    }

    #[test]
    fn relay_close_arms_only_when_both_direct_and_relay_present() {
        use libp2p::swarm::ConnectionId;
        let mut info = PeerConnectionInfo::default();
        // Relay only → don't arm (we have no faster path to fall back from).
        info.tcp_relay = 1;
        info.relay_conn_ids.push(ConnectionId::new_unchecked(1));
        assert!(!should_arm_relay_close(&info));
        // Direct arrives → now redundant relay, arm the close.
        info.quic_direct_v4 = 1;
        assert!(should_arm_relay_close(&info));
        // Direct only (no relay tracked) → nothing to close.
        info.tcp_relay = 0;
        info.relay_conn_ids.clear();
        assert!(!should_arm_relay_close(&info));
    }

    #[test]
    fn relays_to_close_returns_ids_only_while_direct_survives() {
        use libp2p::swarm::ConnectionId;
        let mut info = PeerConnectionInfo::default();
        info.quic_direct_v4 = 1;
        info.tcp_relay = 2;
        info.relay_conn_ids = vec![ConnectionId::new_unchecked(7), ConnectionId::new_unchecked(9)];
        // Direct up → both relay ids are eligible for closing.
        assert_eq!(relays_to_close(&info), info.relay_conn_ids);
        // Direct dropped in the window → keep the relay, close nothing.
        info.quic_direct_v4 = 0;
        assert!(relays_to_close(&info).is_empty());
    }

    // ── v6-pref (C-N1 follow-on): retire v4 QUIC once v6 stabilizes ────────

    #[test]
    fn v4_close_arms_only_when_both_v6_and_v4_quic_present() {
        use libp2p::swarm::ConnectionId;
        let mut info = PeerConnectionInfo::default();
        // v4 only → don't arm (no v6 to prefer).
        info.quic_direct_v4 = 1;
        info.quic_v4_conn_ids.push(ConnectionId::new_unchecked(3));
        assert!(!should_arm_v4_close(&info));
        // v6 arrives alongside v4 → arm (v4 is now redundant).
        info.quic_direct_v6 = 1;
        assert!(should_arm_v4_close(&info));
        // v6 only (no v4 tracked) → nothing to retire.
        info.quic_direct_v4 = 0;
        info.quic_v4_conn_ids.clear();
        assert!(!should_arm_v4_close(&info));
    }

    #[test]
    fn v4s_to_close_returns_ids_only_while_v6_survives() {
        use libp2p::swarm::ConnectionId;
        let mut info = PeerConnectionInfo::default();
        info.quic_direct_v6 = 1;
        info.quic_direct_v4 = 2;
        info.quic_v4_conn_ids = vec![ConnectionId::new_unchecked(4), ConnectionId::new_unchecked(6)];
        // v6 up → both v4 ids eligible for retirement.
        assert_eq!(v4s_to_close(&info), info.quic_v4_conn_ids);
        // v6 dropped in the window → keep the v4, retire nothing.
        info.quic_direct_v6 = 0;
        assert!(v4s_to_close(&info).is_empty());
    }

    // ── withdrawn models (sticky model lists drop them at once) ───────────

    #[test]
    fn a_model_is_remembered_as_withdrawn_only_when_nobody_serves_it() {
        let rec = |peer: &str, model: &str| PeerRecord { libp2p_peer_id: peer.into(), model_id: model.into(), ..Default::default() };
        let mut known: HashMap<String, PeerRecord> = HashMap::new();
        known.insert("a/m".into(), rec("a", "m"));
        known.insert("b/m".into(), rec("b", "m"));
        known.insert("a/n".into(), rec("a", "n"));
        let mut withdrawn = HashMap::new();
        let mut seen = HashMap::new();
        let t0 = std::time::Instant::now();
        // a withdraws m, but b still serves it: m hasn't left the network.
        assert_eq!(evict_withdrawn_model(&mut known, "a", "m"), 1);
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "m", "a", t0);
        assert!(recently_withdrawn(&mut withdrawn, &known, t0).is_empty());
        // a withdraws n, its only provider: remembered.
        evict_withdrawn_model(&mut known, "a", "n");
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "n", "a", t0);
        assert_eq!(recently_withdrawn(&mut withdrawn, &known, t0), vec!["n".to_string()]);
        // Re-shared: no longer reported (the record is back).
        known.insert("a/n".into(), rec("a", "n"));
        assert!(recently_withdrawn(&mut withdrawn, &known, t0).is_empty());
        known.remove("a/n");
        // Forgotten after the memory window.
        let later = t0 + WITHDRAWN_MODEL_MEMORY + std::time::Duration::from_secs(1);
        assert!(recently_withdrawn(&mut withdrawn, &known, later).is_empty());
        assert!(withdrawn.is_empty());
    }

    #[test]
    fn a_withdrawal_doesnt_hide_a_model_another_provider_announced_lately() {
        // Review 2026-10-14 L8: b's record for m lapsed here, then a withdrew m: b still serves it.
        let known: HashMap<String, PeerRecord> = HashMap::new();
        let mut seen = HashMap::new();
        let mut withdrawn = HashMap::new();
        let t0 = std::time::Instant::now();
        note_model_seen(&mut seen, "m", "b", t0);
        note_model_seen(&mut seen, "m", "a", t0);
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "m", "a", t0 + std::time::Duration::from_secs(60));
        assert!(withdrawn.is_empty(), "b announced m a minute ago");
        // Only a ever served n: its withdrawal hides n at once.
        note_model_seen(&mut seen, "n", "a", t0);
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "n", "a", t0);
        assert!(withdrawn.contains_key("n"));
        // b's announcement long past: m's withdrawal counts.
        let later = t0 + WITHDRAWN_MODEL_MEMORY + std::time::Duration::from_secs(1);
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "m", "a", later);
        assert!(withdrawn.contains_key("m"));
        // L7: older withdrawals are pruned as new ones come, and the map is bounded.
        assert!(!withdrawn.contains_key("n"), "n's was past the memory window");
        for i in 0..MAX_WITHDRAWN_MODELS + 10 {
            note_withdrawn_model(&mut withdrawn, &known, &mut seen, &format!("x{i}"), "a", later);
        }
        assert!(withdrawn.len() <= MAX_WITHDRAWN_MODELS);
    }

    #[test]
    fn when_the_last_of_two_providers_withdraws_the_model_goes_at_once() {
        // Second review 2026-10-19: b withdraws m (a still serves it), then a does: nobody serves it.
        let known: HashMap<String, PeerRecord> = HashMap::new();
        let mut seen = HashMap::new();
        let mut withdrawn = HashMap::new();
        let t0 = std::time::Instant::now();
        note_model_seen(&mut seen, "m", "a", t0);
        note_model_seen(&mut seen, "m", "b", t0);
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "m", "b", t0 + std::time::Duration::from_secs(10));
        assert!(withdrawn.is_empty(), "a announced m lately");
        note_withdrawn_model(&mut withdrawn, &known, &mut seen, "m", "a", t0 + std::time::Duration::from_secs(20));
        assert!(withdrawn.contains_key("m"), "both have withdrawn it");
    }

    #[test]
    fn two_due_duplicates_never_close_a_peers_last_quic_connection() {
        use libp2p::swarm::ConnectionId;
        let pid = PeerId::random();
        let mut peers = HashMap::new();
        // The original v4 connection closed during the grace; two inbound duplicates remain, due together.
        peers.insert(pid, PeerConnectionInfo { quic_direct_v4: 2, ..Default::default() });
        let (d1, d2) = (ConnectionId::new_unchecked(11), ConnectionId::new_unchecked(12));
        // (Seen from a node whose id is below the peer's: it closes inbound duplicates.)
        let low = lower_than(&pid);
        let (close, stay) = quic_dups_due(&[(d1, pid, false), (d2, pid, false)], &peers, &low);
        assert_eq!(close, vec![d1], "one closes, one stays");
        assert_eq!(stay, vec![(d2, pid, false)]);
        // With the original still open (three in all), both duplicates close.
        peers.insert(pid, PeerConnectionInfo { quic_direct_v4: 3, ..Default::default() });
        let (close, stay) = quic_dups_due(&[(d1, pid, false), (d2, pid, false)], &peers, &low);
        assert_eq!(close, vec![d1, d2]);
        assert!(stay.is_empty());
        // Another family is counted apart.
        peers.insert(pid, PeerConnectionInfo { quic_direct_v4: 2, quic_direct_v6: 1, ..Default::default() });
        let (close, _) = quic_dups_due(&[(d1, pid, false), (d2, pid, true)], &peers, &low);
        assert_eq!(close, vec![d1]);
    }

    /// A peer id below `pid` (ids compare by their bytes).
    fn lower_than(pid: &PeerId) -> PeerId {
        loop {
            let p = PeerId::random();
            if p < *pid {
                return p;
            }
        }
    }

    #[test]
    fn when_both_ends_dial_at_once_the_connection_the_lower_id_dialled_stays() {
        use libp2p::swarm::ConnectionId;
        let a = PeerId::random();
        let b = lower_than(&a); // b < a
        let (x, y) = (ConnectionId::new_unchecked(21), ConnectionId::new_unchecked(22));
        // x: dialled by b; y: dialled by a. Each side has both, one v6 pair.
        let mut at_a = HashMap::new();
        at_a.insert(b, PeerConnectionInfo { quic_direct_v6: 2, ..Default::default() });
        let mut at_b = HashMap::new();
        at_b.insert(a, PeerConnectionInfo { quic_direct_v6: 2, ..Default::default() });
        // At a (the higher id), its inbound duplicate is x, b's: it stays.
        let (close, _) = quic_dups_due(&[(x, b, true)], &at_a, &a);
        assert!(close.is_empty(), "the higher id leaves the lower id's connection alone");
        // At b (the lower id), its inbound duplicate is y, a's: it closes. x survives on both ends.
        let (close, _) = quic_dups_due(&[(y, a, true)], &at_b, &b);
        assert_eq!(close, vec![y]);
        // More than a pair is closed down as before, whoever is higher.
        at_a.insert(b, PeerConnectionInfo { quic_direct_v6: 3, ..Default::default() });
        let (close, _) = quic_dups_due(&[(x, b, true)], &at_a, &a);
        assert_eq!(close, vec![x]);
    }

    #[test]
    fn a_private_nodes_failed_reservation_says_what_to_do() {
        let own: Multiaddr = format!("/ip4/10.0.0.5/tcp/4001/p2p/{}", PeerId::random()).parse().unwrap();
        let circuit = own.clone().with(libp2p::multiaddr::Protocol::P2pCircuit);
        let hint = private_relay_hint(&[own.clone()], &circuit, "no reservation").unwrap();
        assert!(hint.contains(&own.to_string()) && hint.contains("--public-relays on"), "{hint}");
        // On the public network OpenHydra's relays are there too: nothing to say.
        let us: Multiaddr = crate::relay::BOOTSTRAP_RELAYS[0].parse().unwrap();
        assert!(private_relay_hint(&[us, own], &circuit, "no reservation").is_none());
    }

    // ── QUIC dedup vs AutoNAT v2 dial-back ─────────────────────────────────

    #[test]
    fn quic_dedup_defers_inbound_duplicates_so_autonat_dial_backs_complete() {
        // The AutoNAT server's dial-back arrives as an inbound (listener-side) second QUIC
        // connection; closing it at once failed every test of a QUIC-only node's address.
        assert_eq!(quic_dup_action(true), QuicDupAction::CloseAfterGrace);
        // A duplicate we dialed ourselves still closes immediately.
        assert_eq!(quic_dup_action(false), QuicDupAction::CloseNow);
        // Long enough for a dial-back's few round trips, short next to the 300s idle timeout.
        assert!(QUIC_INBOUND_DUP_GRACE >= std::time::Duration::from_secs(5));
        assert!(QUIC_INBOUND_DUP_GRACE <= std::time::Duration::from_secs(60));
    }

    #[test]
    fn quic_dup_closes_after_grace_only_while_another_same_af_connection_remains() {
        let redundant = |info: PeerConnectionInfo, v6: bool| {
            let pid = PeerId::random();
            let peers = HashMap::from([(pid, info)]);
            !quic_dups_due(&[(libp2p::swarm::ConnectionId::new_unchecked(1), pid, v6)], &peers, &lower_than(&pid)).0.is_empty()
        };
        // original + deferred duplicate
        assert!(redundant(PeerConnectionInfo { quic_direct_v4: 2, ..Default::default() }, false));
        assert!(!redundant(PeerConnectionInfo { quic_direct_v4: 2, ..Default::default() }, true), "no v6 connections: nothing to dedup");
        // The original closed during the grace window: the duplicate is now the only one — keep it.
        assert!(!redundant(PeerConnectionInfo { quic_direct_v4: 1, ..Default::default() }, false));
        assert!(redundant(PeerConnectionInfo { quic_direct_v4: 1, quic_direct_v6: 2, ..Default::default() }, true));
    }

    // ── queued forwards fail when the last dial to their peer fails ────────

    #[test]
    fn a_failed_dial_fails_queued_forwards_only_when_nothing_else_can_reach_the_peer() {
        use libp2p::swarm::ConnectionId;
        let peer = PeerId::random();
        let (c1, c2) = (ConnectionId::new_unchecked(1), ConnectionId::new_unchecked(2));
        let mut dials: HashMap<PeerId, std::collections::HashSet<ConnectionId>> = HashMap::new();
        dials.entry(peer).or_default().extend([c1, c2]);
        // Our relay dial fails while a second dial (a Kademlia query, say) is still pending: wait.
        assert!(!dial_ended_unreachable(&mut dials, peer, c1, false));
        // The last one fails too, no connection: fail the queued forwards now.
        assert!(dial_ended_unreachable(&mut dials, peer, c2, false));
        assert!(dials.is_empty(), "nothing left tracked for the peer");
        // A dial fails but the peer is connected some other way: the forwards ride that connection.
        dials.entry(peer).or_default().insert(c1);
        assert!(!dial_ended_unreachable(&mut dials, peer, c1, true));
        // An error for a dial we never saw start (no Dialing event): judged on the connection alone.
        assert!(dial_ended_unreachable(&mut dials, PeerId::random(), c2, false));
    }

    #[tokio::test]
    async fn our_own_dials_are_tracked_so_another_dial_failing_doesnt_fail_the_forward() {
        use futures::StreamExt;
        use libp2p::core::transport::{MemoryTransport, Transport};
        use libp2p::swarm::dial_opts::{DialOpts, PeerCondition};
        use libp2p::swarm::{dummy, ConnectionId, SwarmEvent};
        let key = libp2p::identity::Keypair::generate_ed25519();
        let transport = MemoryTransport::default()
            .upgrade(libp2p::core::upgrade::Version::V1)
            .authenticate(libp2p::noise::Config::new(&key).unwrap())
            .multiplex(libp2p::yamux::Config::default())
            .boxed();
        let cfg = libp2p::swarm::Config::with_tokio_executor();
        let mut swarm = libp2p::Swarm::new(transport, dummy::Behaviour, PeerId::from(key.public()), cfg);
        let peer = PeerId::random();
        // Nothing listens there: the dial fails, but only after it has started.
        let nowhere: Multiaddr = format!("/memory/{}", rand::random::<u64>()).parse().unwrap();
        let opts = DialOpts::peer_id(peer).addresses(vec![nowhere]).condition(PeerCondition::Always).build();
        let ours = opts.connection_id();
        let mut dials: DialsInFlight = HashMap::new();
        swarm.dial_tracked(&mut dials, opts).unwrap();
        assert!(dials.get(&peer).is_some_and(|s| s.contains(&ours)), "our dial is tracked");
        // Another dial to the peer (a Kademlia query's) fails first: ours is still running, so wait.
        assert!(!dial_ended_unreachable(&mut dials, peer, ConnectionId::new_unchecked(999_999), false));
        // Ours fails: now nothing can reach the peer.
        let failed = loop {
            if let SwarmEvent::OutgoingConnectionError { connection_id, peer_id: Some(p), .. } = swarm.select_next_some().await {
                assert_eq!(p, peer);
                break connection_id;
            }
        };
        assert_eq!(failed, ours);
        assert!(dial_ended_unreachable(&mut dials, peer, failed, false));
    }

    #[tokio::test]
    async fn failing_a_peers_forwards_answers_them_and_keeps_the_others() {
        let (a, b) = (PeerId::random(), PeerId::random());
        let now = std::time::Instant::now();
        let (ta, ra) = oneshot::channel();
        let (ta2, ra2) = oneshot::channel();
        let (tb, mut rb) = oneshot::channel();
        let forwards = vec![(a, vec![1], ta, now), (b, vec![2], tb, now), (a, vec![3], ta2, now)];
        let (kept, failed) = fail_relay_forwards_for(forwards, a, "dial failed");
        assert_eq!(failed, 2);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].0, b);
        assert!(ra.await.unwrap().unwrap_err().contains("dial failed"));
        assert!(ra2.await.unwrap().is_err());
        assert!(rb.try_recv().is_err(), "b's forward is still waiting");
    }

    // ── C-N2: pending_relay_forwards TTL sweep ─────────────────────────────

    #[test]
    fn relay_forward_sweep_expires_old_and_fails_reply_keeps_fresh() {
        let now = std::time::Instant::now();
        let old_at = now - std::time::Duration::from_secs(60);
        let pid = PeerId::random();
        let (tx_old, mut rx_old) = oneshot::channel::<Result<Vec<u8>, String>>();
        let (tx_new, mut rx_new) = oneshot::channel::<Result<Vec<u8>, String>>();
        let forwards = vec![
            (pid, vec![1, 2, 3], tx_old, old_at),
            (pid, vec![4, 5, 6], tx_new, now),
        ];
        let kept = sweep_relay_forwards(forwards, std::time::Duration::from_secs(30), now);
        // Only the fresh entry survives.
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].1, vec![4, 5, 6]);
        // The expired entry's caller got an error (unblocked, not left hanging).
        assert!(matches!(rx_old.try_recv(), Ok(Err(_))));
        // The fresh entry's channel is still open (no reply sent yet).
        assert!(matches!(rx_new.try_recv(), Err(oneshot::error::TryRecvError::Empty)));
    }

    #[test]
    fn relay_forward_sweep_keeps_all_when_none_expired() {
        let now = std::time::Instant::now();
        let pid = PeerId::random();
        let (tx, _rx) = oneshot::channel::<Result<Vec<u8>, String>>();
        let forwards = vec![(pid, vec![9], tx, now)];
        let kept = sweep_relay_forwards(forwards, std::time::Duration::from_secs(30), now);
        assert_eq!(kept.len(), 1);
    }

    /// The cause the other side sees when a peer closes a connection on purpose over `listen`
    /// (a QUIC or TCP address on loopback), from real swarms.
    async fn cause_seen_when_the_peer_closes(listen: &str) -> Option<libp2p::swarm::ConnectionError> {
        cause_seen_when_the_peer_closes_as(listen, false).await
    }

    /// The same, the closer's QUIC built as the agent's (`transport::build_quic_transport`), closing
    /// as the idle sweep does when `idle` (with the idle close code), or as any other close.
    async fn cause_seen_when_the_peer_closes_as(listen: &str, idle: bool) -> Option<libp2p::swarm::ConnectionError> {
        use futures::StreamExt;
        use libp2p::swarm::{dummy, SwarmEvent};
        let codes = crate::kad_idle::QuicCloseCodes::default();
        let build = |codes: Option<crate::kad_idle::QuicCloseCodes>| {
            libp2p::SwarmBuilder::with_new_identity()
                .with_tokio()
                .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
                .unwrap()
                .with_other_transport(|key| crate::transport::build_quic_transport(key, codes).unwrap())
                .unwrap()
                .with_behaviour(|_| dummy::Behaviour)
                .unwrap()
                .with_swarm_config(|c| c.with_idle_connection_timeout(std::time::Duration::from_secs(60)))
                .build()
        };
        let (mut a, mut b) = (build(Some(codes.clone())), build(None));
        b.listen_on(listen.parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = b.select_next_some().await {
                break address;
            }
        };
        a.dial(addr.with(libp2p::multiaddr::Protocol::P2p(*b.local_peer_id()))).unwrap();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut a_conn = None;
        let mut b_up = false;
        loop {
            tokio::select! {
                e = a.select_next_some() => {
                    if let SwarmEvent::ConnectionEstablished { connection_id, endpoint, .. } = e {
                        a_conn = Some((connection_id, endpoint.get_remote_address().clone()));
                    }
                }
                e = b.select_next_some() => match e {
                    SwarmEvent::ConnectionEstablished { .. } => b_up = true,
                    SwarmEvent::ConnectionClosed { cause, .. } => return cause,
                    _ => {}
                },
                _ = tokio::time::sleep_until(deadline) => panic!("no close seen over {listen}"),
            }
            if b_up {
                if let Some((c, remote)) = a_conn.take() {
                    if idle {
                        assert_eq!(codes.close_as_idle(b.local_peer_id(), &remote), remote.to_string().contains("quic"));
                    }
                    assert!(a.close_connection(c));
                }
            }
        }
    }

    /// A circuit close the relay reports twice (review 25 Nov) doesn't end another circuit's hold on
    /// a peer; the last real close does.
    #[test]
    fn a_doubled_circuit_close_leaves_other_circuits_counted() {
        use libp2p::relay::Event as E;
        let (a, b, c) = (PeerId::random(), PeerId::random(), PeerId::random());
        let mut state = LoopState::new();
        let kept = |s: &LoopState, p: &PeerId| s.relay_circuits.keys().any(|(x, y)| x == p || y == p);
        note_relay_server_use(&mut state, &E::CircuitReqAccepted { src_peer_id: a, dst_peer_id: b });
        note_relay_server_use(&mut state, &E::CircuitReqAccepted { src_peer_id: a, dst_peer_id: c });
        for _ in 0..2 {
            note_relay_server_use(&mut state, &E::CircuitClosed { src_peer_id: a, dst_peer_id: b, error: None });
        }
        assert!(kept(&state, &a) && kept(&state, &c) && !kept(&state, &b));
        note_relay_server_use(&mut state, &E::CircuitClosed { src_peer_id: a, dst_peer_id: c, error: None });
        assert!(state.relay_circuits.is_empty());
    }

    /// Adversarial review 30 Nov: an idle relayed connection is closed by both ends' 300 s timers,
    /// the first by its own and the other seeing the peer close it; neither is a lost peer.
    #[tokio::test]
    async fn an_idle_close_of_a_relayed_connection_is_not_a_loss_by_either_end() {
        use libp2p::swarm::ConnectionError;
        let peer_closed = cause_seen_when_the_peer_closes("/ip4/127.0.0.1/tcp/0").await;
        assert!(close_is_idle(true, peer_closed.as_ref()), "relayed, closed by the peer on purpose: idle ({peer_closed:?})");
        assert!(!close_is_idle(false, peer_closed.as_ref()), "the same close of a direct connection: decided elsewhere (kad_idle)");
        assert!(close_is_idle(true, Some(&ConnectionError::KeepAliveTimeout)), "our own idle timeout");
        assert!(close_is_idle(false, Some(&ConnectionError::KeepAliveTimeout)), "our own idle timeout, direct too");
        let timed_out = ConnectionError::IO(std::io::Error::from(std::io::ErrorKind::TimedOut));
        assert!(!close_is_idle(true, Some(&timed_out)), "a relayed connection that timed out is still a loss");
        assert!(!close_is_idle(true, None), "our own close is not the peer's idle close");
    }

    /// Windows run 10 Dec (D9): on Windows a TCP peer's close reaches yamux as "connection aborted"
    /// (WSAECONNABORTED, 10053) where macOS and Linux see a reset or an end of stream: the same close
    /// by the peer, so the same answer (an idle relayed connection closed by the peer is no loss).
    #[test]
    fn a_peers_close_seen_as_aborted_on_windows_is_a_close_by_the_peer() {
        use libp2p::swarm::ConnectionError;
        #[derive(Debug)]
        struct Muxer(std::io::Error);
        impl std::fmt::Display for Muxer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "i/o error: {}", self.0)
            }
        }
        impl std::error::Error for Muxer {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }
        let seen = |kind| ConnectionError::IO(std::io::Error::other(Muxer(std::io::Error::from(kind))));
        for kind in [std::io::ErrorKind::ConnectionAborted, std::io::ErrorKind::ConnectionReset, std::io::ErrorKind::UnexpectedEof] {
            assert!(closed_by_peer(Some(&seen(kind))), "{kind:?}");
            assert!(close_is_idle(true, Some(&seen(kind))), "{kind:?}");
        }
        assert!(!closed_by_peer(Some(&seen(std::io::ErrorKind::TimedOut))), "a timeout is a loss");
    }

    #[tokio::test]
    async fn a_close_the_peer_meant_is_told_from_a_crash() {
        for listen in ["/ip4/127.0.0.1/udp/0/quic-v1", "/ip4/127.0.0.1/tcp/0"] {
            let cause = cause_seen_when_the_peer_closes(listen).await;
            assert!(closed_by_peer(cause.as_ref()), "{listen}: {cause:?}");
        }
        use libp2p::swarm::ConnectionError;
        assert!(!closed_by_peer(None), "our own close");
        assert!(!closed_by_peer(Some(&ConnectionError::KeepAliveTimeout)));
        let bare = ConnectionError::IO(std::io::Error::from(std::io::ErrorKind::ConnectionReset));
        assert!(!closed_by_peer(Some(&bare)), "not from a muxer");
        let timed_out = ConnectionError::IO(std::io::Error::new(std::io::ErrorKind::Other, "connection timed out"));
        assert!(!closed_by_peer(Some(&timed_out)));
    }

    /// Over QUIC an idle close carries its own code, and from a peer known to send it only that code
    /// is an idle close: any other close it meant (a quit) is a loss. Over TCP, which has no code, a
    /// close the peer meant is idle either way; from a peer not known to send the code, too.
    #[tokio::test]
    async fn an_idle_close_is_told_from_a_quit_over_quic() {
        let quic = "/ip4/127.0.0.1/udp/0/quic-v1";
        let idle = cause_seen_when_the_peer_closes_as(quic, true).await;
        assert!(closed_as_idle_by_peer(idle.as_ref(), true), "{idle:?}");
        assert!(closed_as_idle_by_peer(idle.as_ref(), false), "{idle:?}");
        let quit = cause_seen_when_the_peer_closes_as(quic, false).await;
        assert!(!closed_as_idle_by_peer(quit.as_ref(), true), "{quit:?}");
        assert!(closed_as_idle_by_peer(quit.as_ref(), false), "{quit:?}");
        for idle in [true, false] {
            let tcp = cause_seen_when_the_peer_closes_as("/ip4/127.0.0.1/tcp/0", idle).await;
            assert!(closed_as_idle_by_peer(tcp.as_ref(), true), "{tcp:?}");
        }
        assert!(!closed_as_idle_by_peer(None, true));
        let reset = libp2p::swarm::ConnectionError::IO(std::io::Error::from(std::io::ErrorKind::ConnectionReset));
        assert!(!closed_as_idle_by_peer(Some(&reset), true));
    }

    /// What the dialler sees when the node it dials is at its limit for the dialler's address: over
    /// QUIC the refusal's own code (sent from the dropped connection, patched libp2p-quic), over TCP a
    /// close by the peer at once. Either way [`refused_by_peer`] takes it as a refusal; a connection
    /// that lived longer and was closed without the code is not one.
    #[tokio::test]
    async fn a_refused_connection_says_so_to_the_dialler() {
        for listen in ["/ip4/127.0.0.1/udp/0/quic-v1", "/ip4/127.0.0.1/tcp/0"] {
            let (cause, lived) = cause_seen_when_refused(listen).await;
            assert!(refused_by_peer(cause.as_ref(), lived), "{listen}: {cause:?} after {lived:?}");
            if listen.contains("quic") {
                assert_eq!(peer_close_code(cause.as_ref()), Some(u64::from(crate::ip_limits::REFUSED_CLOSE_CODE)), "{cause:?}");
                assert!(refused_by_peer(cause.as_ref(), std::time::Duration::from_secs(30)), "the code is enough");
            } else {
                assert!(!refused_by_peer(cause.as_ref(), std::time::Duration::from_secs(30)), "over TCP only a quick close is");
            }
        }
        assert!(!refused_by_peer(None, std::time::Duration::ZERO), "our own close");
    }

    /// The close cause, and how long it lived, of a second connection to a node that takes one per
    /// address.
    async fn cause_seen_when_refused(listen: &str) -> (Option<libp2p::swarm::ConnectionError>, std::time::Duration) {
        use futures::StreamExt;
        use libp2p::swarm::{dial_opts::DialOpts, dummy, SwarmEvent};
        let codes = crate::kad_idle::QuicCloseCodes::default();
        let config = crate::ip_limits::IpLimitsConfig {
            max_pending_per_ip: 8,
            max_established_per_ip: 1,
            max_established_per_v6: 1,
            exempt_loopback: false,
        };
        let mut b = libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
            .unwrap()
            .with_other_transport(|key| crate::transport::build_quic_transport(key, Some(codes.clone())).unwrap())
            .unwrap()
            .with_behaviour(|_| crate::ip_limits::Behaviour::new(config).with_close_codes(codes.clone()))
            .unwrap()
            .with_swarm_config(|c| c.with_idle_connection_timeout(std::time::Duration::from_secs(60)))
            .build();
        let mut a = libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
            .unwrap()
            .with_other_transport(|key| crate::transport::build_quic_transport(key, None).unwrap())
            .unwrap()
            .with_behaviour(|_| dummy::Behaviour)
            .unwrap()
            .with_swarm_config(|c| c.with_idle_connection_timeout(std::time::Duration::from_secs(60)))
            .build();
        b.listen_on(listen.parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = b.select_next_some().await {
                break address;
            }
        };
        let dial = |a: &mut libp2p::Swarm<dummy::Behaviour>, peer| {
            a.dial(DialOpts::peer_id(peer).addresses(vec![addr.clone()]).condition(libp2p::swarm::dial_opts::PeerCondition::Always).build()).unwrap()
        };
        let peer = *b.local_peer_id();
        dial(&mut a, peer);
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut up = std::collections::HashMap::new();
        loop {
            tokio::select! {
                e = a.select_next_some() => match e {
                    SwarmEvent::ConnectionEstablished { connection_id, num_established, .. } => {
                        up.insert(connection_id, std::time::Instant::now());
                        if num_established.get() == 1 {
                            dial(&mut a, peer);
                        }
                    }
                    SwarmEvent::ConnectionClosed { connection_id, cause, .. } => {
                        return (cause, up[&connection_id].elapsed());
                    }
                    _ => {}
                },
                _ = b.select_next_some() => {}
                _ = tokio::time::sleep_until(deadline) => panic!("no refusal seen over {listen}"),
            }
        }
    }

    /// A request lost to a refused connection is sent again only when it went out on that very
    /// connection and failed with it; anything else fails as before (adversarial review 29 Nov: a
    /// request on another of the peer's connections was resent too, and ran twice). A refusal holds
    /// for [`DIRECT_REFUSED_BACKOFF`].
    #[test]
    fn only_a_request_a_refusal_took_down_is_sent_again() {
        use libp2p::swarm::ConnectionId;
        let sent = std::time::Instant::now();
        let (refused_conn, other) = (ConnectionId::new_unchecked(1), ConnectionId::new_unchecked(2));
        let mut refused = HashMap::new();
        refused.insert(refused_conn, sent);
        assert!(resend_due(refused_conn, &refused, true), "on the refused connection, failed with it");
        assert!(!resend_due(other, &refused, true), "on another connection: fails as before");
        assert!(!resend_due(refused_conn, &refused, false), "a timeout or another failure isn't the refusal's");
        assert!(!resend_due(refused_conn, &HashMap::new(), true), "no refusal: fails as before");

        let mut state = LoopState::new();
        let peer = PeerId::random();
        let at = sent;
        state.direct_refused.note(peer, false, at);
        assert!(refused_dial_addrs(&state, &peer, at + DIRECT_REFUSED_BACKOFF - std::time::Duration::from_secs(1)).is_some());
        assert!(refused_dial_addrs(&state, &peer, at + DIRECT_REFUSED_BACKOFF).is_none());
        assert!(refused_dial_addrs(&state, &PeerId::random(), at).is_none());
        prune_refusals(&mut state, at + DIRECT_REFUSED_BACKOFF);
        assert_eq!(state.direct_refused.len(), 0);
    }

    /// While a peer refuses us, a request dials it through relay circuits only: its direct
    /// addresses from the behaviours aren't added.
    #[test]
    fn a_relay_only_dial_names_only_the_circuits() {
        let peer = PeerId::random();
        let circuits = relay_circuit_addrs(&["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap()], peer, false);
        let opts = relay_only_dial_opts(peer, circuits.clone());
        assert_eq!(opts.get_peer_id(), Some(peer));
        let dbg = format!("{opts:?}");
        assert!(dbg.contains("extend_addresses_through_behaviour: false"), "{dbg}");
        let race = format!("{:?}", relay_dial_opts(peer, circuits));
        assert!(race.contains("extend_addresses_through_behaviour: true"), "{race}");
    }

    /// Work item D (owner, 20 Dec): only a lock-type refusal starts the restore's short retry.
    #[test]
    fn only_a_pair_still_in_use_counts_as_a_lock_refusal() {
        use libp2p::swarm::DialError;
        let a: Multiaddr = "/ip4/203.0.113.7/tcp/4001".parse().unwrap();
        let err = |k: std::io::ErrorKind| DialError::Transport(vec![(a.clone(), libp2p::TransportError::Other(std::io::Error::from(k)))]);
        assert!(tcp_lock_refusal(&err(std::io::ErrorKind::AddrInUse)), "macOS, Windows, the guard's own dial");
        assert!(tcp_lock_refusal(&err(std::io::ErrorKind::AddrNotAvailable)), "Linux");
        let wrapped = DialError::Transport(vec![(a.clone(), libp2p::TransportError::Other(std::io::Error::new(std::io::ErrorKind::Other, std::io::Error::from(std::io::ErrorKind::AddrInUse))))]);
        assert!(tcp_lock_refusal(&wrapped));
        for k in [std::io::ErrorKind::ConnectionRefused, std::io::ErrorKind::TimedOut, std::io::ErrorKind::ConnectionReset, std::io::ErrorKind::Other] {
            assert!(!tcp_lock_refusal(&err(k)), "{k:?} is not a lock");
        }
        assert!(!tcp_lock_refusal(&DialError::NoAddresses));
    }

    /// Q3a (22 Dec): with D on, the 15 s retry passes over a bootstrap with a dial in flight; with D off
    /// (the kill switch: today's behaviour) it dials it again, as before.
    #[test]
    fn the_bootstrap_retry_passes_over_a_bootstrap_being_dialled_only_with_d_on() {
        let (home, other) = (PeerId::random(), PeerId::random());
        let mut marks = crate::listen_port::BootstrapDialMarks::default();
        assert!(!retry_skips_dialling(Some(0), &mut marks, &home), "nothing in flight: dialled");
        let conn = libp2p::swarm::dial_opts::DialOpts::peer_id(home).build().connection_id();
        marks.dialled(home, conn, 1_000);
        assert!(retry_skips_dialling(Some(1_001), &mut marks, &home), "the wake's dial in flight: passed over");
        assert!(!retry_skips_dialling(Some(1_001), &mut marks, &other), "another bootstrap: dialled");
        assert!(!retry_skips_dialling(None, &mut marks, &home), "D off: today's second dial");
        // The dial ended: dialled again if still needed.
        marks.ended(conn);
        assert!(!retry_skips_dialling(Some(1_002), &mut marks, &home));
    }

    /// One home connection (22 Dec): after this node closed the QUIC connection to its home, its TCP
    /// connection from the listening port open, no path that dials a bootstrap dials the home again
    /// (no ping-pong). The paths with a decision of their own here: D itself (the closed connection is
    /// no QUIC home connection any more), the 15 s retry and the mDNS dialler (they pass over a peer
    /// with a direct connection: TCP is one), Phase 3 (`DisconnectedAndNotDialing` for a peer whose
    /// connection is not being closed), P1's IPv6 dial (once per relay until a network change).
    /// Kademlia, gossipsub/PEX and the relay client dial with libp2p's default
    /// `DisconnectedAndNotDialing`, so a connected home is never dialled; identify and AutoNAT v2 dial
    /// nothing of their own; B's observation dial is the punch-time dial it was before the restart
    /// (closed 2 s after its answer); a wake comes after the idle close, which closes every
    /// bootstrap connection. The end-to-end test `single_home_after_restart` watches the bootstrap
    /// for any new connection from the node after the close.
    #[test]
    fn after_the_quic_home_connection_closes_no_dial_path_redials_the_home() {
        let home = PeerId::random();
        let mut state = LoopState::new();
        let id = || libp2p::swarm::dial_opts::DialOpts::peer_id(home).build().connection_id();
        let (tcp, quic, p1, obs) = (id(), id(), id(), id());
        let t0 = std::time::Instant::now();
        let at = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let inbound = id();
        state.conn_remote_addrs.insert(tcp, (home, at("/ip4/203.0.113.7/tcp/4001"), t0));
        state.tcp_bootstrap_dials.insert(tcp, home);
        for (c, a) in [(quic, "/ip4/203.0.113.7/udp/4001/quic-v1"), (p1, "/ip6/2001:db8::7/udp/4001/quic-v1"), (obs, "/ip4/203.0.113.7/udp/4001/quic-v1")] {
            state.conn_remote_addrs.insert(c, (home, at(a), t0));
            state.quic_bootstrap_dials.insert(c, home);
        }
        state.relay_v6_quic_p1.insert(p1);
        state.idle_closed.insert(obs); // B's observation dial: closing from the start
        // The bootstrap's own QUIC dial-back (inbound): not this node's to close.
        state.conn_remote_addrs.insert(inbound, (home, at("/ip4/203.0.113.7/udp/4001/quic-v1"), t0));
        // The home's QUIC connection is the one that stays: P1's and B's close themselves.
        assert_eq!(tcp_home_quic_conns(&state, home), vec![quic]);
        // The close is this node's own: from then on nothing for D to close (or move) again.
        state.idle_closed.insert(quic);
        assert!(tcp_home_quic_conns(&state, home).is_empty());
        state.conn_remote_addrs.remove(&quic);
        state.quic_bootstrap_dials.remove(&quic);
        state.idle_closed.remove(&quic);
        assert!(tcp_home_quic_conns(&state, home).is_empty());
        // The 15 s retry and the mDNS dialler: a direct connection (TCP) → passed over.
        let info = PeerConnectionInfo { tcp_direct: 1, ..Default::default() };
        assert!(info.has_direct());
        // Phase 3 and the wake's redial: only a peer with no connection that stays.
        assert!(!only_closing(&state, &home));
        assert!(matches!(redial_condition(&state, &home), libp2p::swarm::dial_opts::PeerCondition::DisconnectedAndNotDialing));
        // P1: once per relay until a network change (dialled already at the first reservation).
        state.ipv6_capable = true;
        let listener = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(listener, home);
        state.relay_v6_quic_dialled.insert(home);
        let circuit: Multiaddr = format!("/ip6/2001:db8::7/udp/4001/quic-v1/p2p/{home}/p2p-circuit/p2p/{}", PeerId::random()).parse().unwrap();
        assert_eq!(relay_v6_quic_dial(&state, listener, &circuit), None, "P1 is not made again by the reservation's move");
        // Q3a's marks and the retry: a mark set by any of them still ends with its dial (D on).
        let mut marks = crate::listen_port::BootstrapDialMarks::default();
        assert!(!retry_skips_dialling(Some(0), &mut marks, &home));
    }

    /// The switch off (`--punch-tcp-repair off`, `--punch-legacy`): no TCP guard, so no restore machine:
    /// no one-home-connection step, no shed retry, and the retry's marks are not consulted (today's
    /// retry, race included). A loop state starts so and only D's start-up gives it a machine.
    #[test]
    fn with_d_off_none_of_the_one_home_rules_run() {
        let state = LoopState::new();
        assert!(state.tcp_guard.is_none() && state.tcp_home.is_none() && state.tcp_quic_move.is_none());
        for c in [crate::punch::PunchConfig { tcp_repair: false, ..Default::default() }, crate::punch::PunchConfig { legacy: true, ..Default::default() }] {
            assert!(!crate::tcp_guard::enabled(&c), "{c:?}");
        }
        assert!(crate::tcp_guard::enabled(&crate::punch::PunchConfig::default()));
        let home = PeerId::random();
        let mut marks = crate::listen_port::BootstrapDialMarks::default();
        marks.dialled(home, libp2p::swarm::dial_opts::DialOpts::peer_id(home).build().connection_id(), 1_000);
        assert!(!retry_skips_dialling(None, &mut marks, &home), "D off: the retry dials as today");
        assert!(retry_skips_dialling(Some(2_000), &mut marks, &home), "D on: passed over while the dial runs");
    }

    /// Fix 4 (22 Dec): a restore refused or shed at the home's end waits for a trigger; a lock refusal by
    /// this system keeps the short retry; a failure on this device keeps the back-off.
    #[test]
    fn a_restore_failure_is_the_lock_the_homes_or_this_devices() {
        use crate::listen_port::RestoreFailure;
        use libp2p::swarm::DialError;
        let a: Multiaddr = "/ip4/203.0.113.7/tcp/4001".parse().unwrap();
        let err = |k: std::io::ErrorKind| DialError::Transport(vec![(a.clone(), libp2p::TransportError::Other(std::io::Error::from(k)))]);
        assert_eq!(restore_failure(&err(std::io::ErrorKind::AddrInUse)), RestoreFailure::Locked);
        assert_eq!(restore_failure(&err(std::io::ErrorKind::AddrNotAvailable)), RestoreFailure::Locked);
        for k in [std::io::ErrorKind::ConnectionRefused, std::io::ErrorKind::ConnectionReset, std::io::ErrorKind::UnexpectedEof, std::io::ErrorKind::TimedOut, std::io::ErrorKind::Other] {
            assert_eq!(restore_failure(&err(k)), RestoreFailure::ByHome, "{k:?}");
        }
        let other = PeerId::random();
        assert_eq!(restore_failure(&DialError::WrongPeerId { obtained: other, endpoint: libp2p::core::ConnectedPoint::Dialer { address: a.clone(), role_override: libp2p::core::Endpoint::Dialer, port_use: libp2p::core::transport::PortUse::Reuse } }), RestoreFailure::ByHome);
        assert_eq!(restore_failure(&DialError::Aborted), RestoreFailure::Here);
        assert_eq!(restore_failure(&DialError::NoAddresses), RestoreFailure::Here);
    }

    /// Work item D (P2 D.2.5, on by default): a plain dial to a peer leaves from a new port, so it never
    /// holds the address pair a punch needs; a bootstrap dial keeps the listening port (its mapping).
    #[test]
    fn plain_dials_to_peers_leave_from_a_new_port_and_bootstrap_dials_keep_the_listening_port() {
        assert!(crate::tcp_guard::enabled(&crate::punch::config()), "on by default");
        let peer = PeerId::random();
        let circuits = relay_circuit_addrs(&["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap()], peer, false);
        for opts in [relay_dial_opts(peer, circuits.clone()), relay_only_dial_opts(peer, circuits)] {
            let dbg = format!("{opts:?}");
            assert!(dbg.contains("port_use: New"), "{dbg}");
        }
        let boot = format!("{:?}", bootstrap_dial_opts(peer, &"/ip4/45.79.190.172/tcp/4001".parse().unwrap()));
        assert!(boot.contains("port_use: Reuse"), "{boot}");
        let state = LoopState::new();
        let redial = format!("{:?}", bootstrap_redial_opts(&state, peer, &"/ip4/45.79.190.172/tcp/4001".parse().unwrap()));
        assert!(redial.contains("port_use: Reuse"), "{redial}");
    }

    /// Phase 2 (policy B): a node reserves nothing until it shares; then on the first two relays it
    /// connected to, passing over one that dropped it lately, and only as many as it is short of.
    #[test]
    fn a_sharing_node_reserves_on_the_two_relays_it_reached_first() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = false;
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let mut ids: Vec<PeerId> = Vec::new();
        for id in crate::relay::relay_peer_ids(&state.relays) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        assert_eq!(ids.len(), 4);
        let now = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        // Connected in this order: ids[2], ids[0], ids[3]; ids[1] not at all.
        state.relay_connected_at.insert(ids[2], now);
        state.relay_connected_at.insert(ids[0], now + s(1));
        state.relay_connected_at.insert(ids[3], now + s(2));
        assert!(relays_to_reserve(&state).is_empty(), "not sharing: no reservation");
        state.reserving = true;
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![ids[2], ids[0]], "the first two to connect");
        // One held: one more, the next in order.
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), ids[2]);
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![ids[0]]);
        // That one dropped us while we stayed connected: the next one instead.
        state.relay_avoid.insert(ids[0], std::time::Instant::now());
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![ids[3]]);
        // Two held: nothing more.
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), ids[3]);
        assert!(relays_to_reserve(&state).is_empty());
        // A relay we aren't connected to isn't picked, even with room.
        state.relay_listeners.clear();
        state.relay_connected_at.clear();
        assert!(relays_to_reserve(&state).is_empty());
        // The probe and older behaviour: every relay, sharing or not.
        state.reserve_policy = crate::relay::ReservePolicy::AllRelays;
        state.reserving = false;
        assert_eq!(relays_to_reserve(&state).len(), 4);
    }

    /// `--no-openhydra-relays`: OpenHydra's relays stay this node's relays as far as the public
    /// network goes (still dialled as bootstraps, still "the public network"), but none is ever
    /// picked for a reservation, under either policy; the node's own bootstrap still is.
    #[test]
    fn no_openhydra_relays_reserves_only_on_its_own_bootstraps() {
        let own = PeerId::random();
        let own_addr: Multiaddr = format!("/ip4/198.51.100.7/tcp/4001/p2p/{own}").parse().unwrap();
        let mut state = LoopState::new();
        state.relays = crate::relay::relay_addrs(&[(own, own_addr)], crate::relay::PublicRelays::On);
        let production = crate::relay::bootstrap_relay_peer_ids();
        assert!(crate::relay::relay_peer_ids(&state.relays).iter().any(|r| production.contains(r)));
        let now = std::time::Instant::now();
        for r in crate::relay::relay_peer_ids(&state.relays) {
            state.relay_connected_at.insert(r, now);
        }
        state.reserve_policy = crate::relay::ReservePolicy::AllRelays;
        assert!(relays_to_reserve(&state).len() > 1, "without the switch: OpenHydra's relays too");
        state.no_openhydra_relays = true;
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![own]);
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = true;
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![own]);
        assert!(production.iter().all(|r| not_reserved_on(&state, *r)) && !not_reserved_on(&state, own));
        // Still on the public network: the relays (bootstraps) it dials and trusts are unchanged.
        assert!(on_public_network(&state));
    }

    /// Phase 2: a lost relay's backed-off retry isn't made once two relays are held again (it was
    /// replaced meanwhile); with every relay (`AllRelays`) it still is.
    #[test]
    fn a_replaced_relay_is_not_retried() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let mut ids: Vec<PeerId> = Vec::new();
        for id in crate::relay::relay_peer_ids(&state.relays) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        let circuit = reservation_circuit(&state.relays, ids[0], None).unwrap();
        schedule_reservation_retry(&mut state, ids[0], circuit.clone());
        let later = tokio::time::Instant::now() + std::time::Duration::from_secs(600);
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), ids[1]);
        assert_eq!(due_reservation_retries(&state, later), vec![(ids[0], circuit.clone())], "one held: retried");
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), ids[2]);
        assert!(due_reservation_retries(&state, later).is_empty(), "two held: replaced");
        state.reserve_policy = crate::relay::ReservePolicy::AllRelays;
        assert_eq!(due_reservation_retries(&state, later), vec![(ids[0], circuit)]);
    }

    /// P1 for a node that doesn't reserve: one IPv6 QUIC dial, to one relay, at a global IPv6 QUIC
    /// address the relay listens on; none while it reserves (P1 follows each reservation then), or
    /// once one has been made since the last rebootstrap, or without working IPv6.
    #[test]
    fn a_node_that_does_not_reserve_still_has_its_ipv6_quic_address_seen() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = false;
        state.ipv6_capable = true;
        let a = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let listen = vec![
            a("/ip4/172.105.69.49/tcp/4001"),
            a("/ip4/172.105.69.49/udp/4001/quic-v1"),
            a("/ip6/fd00::1/udp/4001/quic-v1"),
            a("/ip6/2a01:7e01::2000:84ff:fec5:4520/tcp/4001"),
            a("/ip6/2a01:7e01::2000:84ff:fec5:4520/udp/4001/quic-v1"),
        ];
        let want = a(&format!("/ip6/2a01:7e01::2000:84ff:fec5:4520/udp/4001/quic-v1/p2p/{}", eu()));
        assert_eq!(unreserved_v6_quic_dial(&state, eu(), &listen), Some(want));
        assert_eq!(unreserved_v6_quic_dial(&state, eu(), &listen[..4]), None, "no global IPv6 QUIC address");
        state.relay_v6_quic_dialled.insert(PeerId::random());
        assert_eq!(unreserved_v6_quic_dial(&state, eu(), &listen), None, "one relay only, once");
        state.relay_v6_quic_dialled.clear();
        state.reserving = true;
        assert_eq!(unreserved_v6_quic_dial(&state, eu(), &listen), None, "reserving: P1 follows the reservations");
        state.reserving = false;
        state.ipv6_capable = false;
        assert_eq!(unreserved_v6_quic_dial(&state, eu(), &listen), None);
    }

    #[test]
    fn the_reserve_policy_parses() {
        use crate::relay::ReservePolicy as R;
        assert_eq!(R::parse("sharing"), Some(R::WhenSharing));
        assert_eq!(R::parse(" ALL "), Some(R::AllRelays));
        assert_eq!(R::parse("some"), None);
        assert_eq!(R::default(), R::WhenSharing);
    }

    /// A relay circuit over the relay's IPv6 QUIC address isn't a listener of ours on IPv6 QUIC.
    #[test]
    fn a_circuit_over_a_relays_ipv6_quic_address_is_not_our_listener() {
        let a = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let circuit = a(&format!("/ip6/2a01:7e01::2000:84ff:fec5:4520/udp/4001/quic-v1/p2p/{}/p2p-circuit", eu()));
        let ours = a("/ip6/2406:7400:56:9e97::4/udp/4001/quic-v1");
        let lan = a("/ip6/fd00::4/udp/4001/quic-v1");
        let v4 = a("/ip4/49.207.1.2/udp/4001/quic-v1");
        assert!(!any_global_v6_quic_listener([&circuit, &lan, &v4].into_iter()));
        assert!(any_global_v6_quic_listener([&circuit, &ours].into_iter()));
    }

    /// A request whose stream went with its connection counts as lost with the connection (a
    /// refusal arriving while the stream opened); a timeout or a refused protocol doesn't.
    #[test]
    fn a_stream_cut_off_with_its_connection_is_lost_with_it() {
        use request_response::OutboundFailure as F;
        let io = |k| F::Io(std::io::Error::new(k, "ConnectionLost(ApplicationClosed)"));
        assert!(lost_with_its_connection(&F::ConnectionClosed));
        assert!(lost_with_its_connection(&io(std::io::ErrorKind::NotConnected)));
        assert!(lost_with_its_connection(&io(std::io::ErrorKind::ConnectionReset)));
        assert!(!lost_with_its_connection(&F::Timeout));
        assert!(!lost_with_its_connection(&F::DialFailure));
        assert!(!lost_with_its_connection(&io(std::io::ErrorKind::Other)));
    }

    /// P1's connection is closed only while another direct connection to that relay stays.
    #[test]
    fn a_p1_connection_that_became_the_only_one_to_its_relay_stays() {
        use libp2p::swarm::ConnectionId;
        let now = std::time::Instant::now();
        let a: Multiaddr = "/ip6/2a01:7e01::1/udp/4001/quic-v1".parse().unwrap();
        let mut conns = HashMap::new();
        conns.insert(ConnectionId::new_unchecked(1), (eu(), a.clone(), now));
        assert!(!has_other_direct_conn(&conns, ConnectionId::new_unchecked(1)), "only one: keep it");
        conns.insert(ConnectionId::new_unchecked(2), (PeerId::random(), a.clone(), now));
        assert!(!has_other_direct_conn(&conns, ConnectionId::new_unchecked(1)), "another peer's doesn't count");
        conns.insert(ConnectionId::new_unchecked(3), (eu(), a, now));
        assert!(has_other_direct_conn(&conns, ConnectionId::new_unchecked(1)));
        assert!(!has_other_direct_conn(&conns, ConnectionId::new_unchecked(9)), "unknown: keep");
    }

    /// A request's stream that failed with the refusal's code on its connection is a refusal's,
    /// however it is wrapped; another code, or none, isn't.
    #[test]
    fn the_refusal_code_on_a_failed_stream_is_recognised() {
        let close = |code: u32| quinn::ConnectionError::ApplicationClosed(quinn::ApplicationClose {
            error_code: quinn::VarInt::from_u32(code),
            reason: Default::default(),
        });
        let write = |code| std::io::Error::from(quinn::WriteError::ConnectionLost(close(code)));
        let read = |code| std::io::Error::from(quinn::ReadError::ConnectionLost(close(code)));
        assert!(refusal_in(&write(crate::ip_limits::REFUSED_CLOSE_CODE)));
        assert!(refusal_in(&read(crate::ip_limits::REFUSED_CLOSE_CODE)));
        assert!(refusal_in(&std::io::Error::new(std::io::ErrorKind::Other, write(crate::ip_limits::REFUSED_CLOSE_CODE))), "wrapped once more");
        assert!(!refusal_in(&write(crate::kad_idle::IDLE_CLOSE_CODE)));
        assert!(!refusal_in(&write(0)));
        assert!(!refusal_in(&std::io::Error::from(std::io::ErrorKind::NotConnected)));
    }

    /// A provider names one of its circuits in its record: an IPv4 TCP one when it holds one, the
    /// same one each time; none when it holds no reservation.
    #[test]
    fn a_provider_names_an_ipv4_tcp_circuit_of_its_own() {
        let held = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<std::collections::HashSet<String>>();
        let r = "12D3KooWEzegXr4qcj37EWF2aQo9vp121MGrCaCwYcJF2oTkW3WT";
        let v6 = format!("/ip6/2a01:7e01::1/udp/4001/quic-v1/p2p/{r}/p2p-circuit");
        let v4 = format!("/ip4/172.105.69.49/tcp/4001/p2p/{r}/p2p-circuit");
        let none = HashMap::new();
        assert_eq!(record_relay_circuit(&held(&[&v6, &v4]), &none), Some(v4.clone()));
        assert_eq!(record_relay_circuit(&held(&[&v6]), &none), Some(v6.clone()));
        assert_eq!(record_relay_circuit(&held(&["/ip4/1.2.3.4/tcp/4001"]), &none), None, "not a circuit");
        assert_eq!(record_relay_circuit(&held(&[]), &none), None);
    }

    /// A reservation back after a loss re-announces at most every 30 s (a flapping relay mustn't
    /// make us re-announce on every accept); one inside the window is put off to its end, not
    /// dropped; and each waits a random 0–20 s, so a restarted relay's providers don't all
    /// re-announce at once (adversarial review 29 Nov).
    #[test]
    fn a_reservation_coming_back_re_announces_at_most_every_30_s() {
        let t = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        assert_eq!(reannounce_for_reservation_when(None, t, 0.0), t, "none yet: now");
        assert_eq!(reannounce_for_reservation_when(Some(t), t + s(29), 0.0), t + REANNOUNCE_FOR_RESERVATION_EVERY, "inside the window: at its end");
        assert_eq!(reannounce_for_reservation_when(Some(t), t + s(31), 0.0), t + s(31), "window over: now");
        for unit in [0.0, 0.3, 0.999, 1.0, 7.0] {
            let at = reannounce_for_reservation_when(None, t, unit);
            assert!(at >= t && at <= t + REANNOUNCE_FOR_RESERVATION_JITTER, "jitter within 0-20 s: {unit}");
        }
        assert!(reannounce_for_reservation_when(None, t, 0.5) > t);
        let mut state = LoopState::new();
        state.announced = true;
        state.reannounce_for_reservation_due_at = Some(t + s(5));
        let g = state.net_generation.load(std::sync::atomic::Ordering::Relaxed);
        drive_reservation_reannounce(&mut state, t + s(4));
        assert_eq!(state.net_generation.load(std::sync::atomic::Ordering::Relaxed), g, "not yet");
        drive_reservation_reannounce(&mut state, t + s(5));
        assert_eq!(state.net_generation.load(std::sync::atomic::Ordering::Relaxed), g + 1, "made once due");
        assert_eq!(state.reannounced_for_reservation_at, Some(t + s(5)));
        assert!(state.reannounce_for_reservation_due_at.is_none());
    }
}

/// Fixes from the adversarial review of the bootstrap-scaling work (29 Nov 2026).
#[cfg(test)]
mod scaling_review_tests {
    use super::*;

    fn production_relays() -> (Vec<Multiaddr>, Vec<PeerId>) {
        let relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let mut ids: Vec<PeerId> = Vec::new();
        for id in crate::relay::relay_peer_ids(&relays) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        (relays, ids)
    }

    fn sharing_state() -> LoopState {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = true;
        state
    }

    /// A node's own bootstrap (not OpenHydra's) is always among the relays it reserves on, and the
    /// nearest of the others fill up to two in all.
    #[test]
    fn an_own_bootstrap_is_always_reserved_on() {
        let own = PeerId::random();
        let mut state = sharing_state();
        state.bootstrap_peers = vec![(own, "/ip4/192.0.2.10/tcp/4001".parse().unwrap())];
        state.relays = crate::relay::relay_addrs(&state.bootstrap_peers, crate::relay::PublicRelays::On);
        let (_, prod) = production_relays();
        let now = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        // The production relays all connected before the own bootstrap.
        for (i, id) in prod.iter().enumerate() {
            state.relay_connected_at.insert(*id, now + s(i as u64));
        }
        state.relay_connected_at.insert(own, now + s(10));
        assert_eq!(own_bootstrap_relays(&state), vec![own]);
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![own, prod[0]], "the own bootstrap, and the nearest other");
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), own);
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![prod[0]]);
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), prod[0]);
        assert!(relays_to_reserve(&state).is_empty(), "two held");
        // The own one lost: retried, not replaced by another production relay.
        state.relay_listeners.retain(|_, r| *r != own);
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![own]);
        // A node on OpenHydra's bootstraps only has none of its own.
        let mut public = sharing_state();
        public.relays = production_relays().0;
        public.bootstrap_peers = vec![(prod[0], "/ip4/45.79.190.172/tcp/4001".parse().unwrap())];
        assert!(own_bootstrap_relays(&public).is_empty());
        assert_eq!(reserve_target(&public), RESERVE_ON);
    }

    /// Once the target is held, the retries of relays replaced meanwhile go, before any is made; an
    /// own bootstrap's stays, and is counted within the two: when it lands, the farthest OpenHydra
    /// relay is released, so the node ends with two, not three (second adversarial review 29 Nov:
    /// this test asserted "two held: no third" and kept the own retry that made a third).
    #[test]
    fn retries_stop_once_two_reservations_are_held() {
        let own = PeerId::random();
        let mut state = sharing_state();
        state.bootstrap_peers = vec![(own, "/ip4/192.0.2.10/tcp/4001".parse().unwrap())];
        state.relays = crate::relay::relay_addrs(&state.bootstrap_peers, crate::relay::PublicRelays::On);
        let (_, prod) = production_relays();
        for r in [prod[0], prod[1], own] {
            let circuit = reservation_circuit(&state.relays, r, None).unwrap();
            schedule_reservation_retry(&mut state, r, circuit);
        }
        let later = tokio::time::Instant::now() + std::time::Duration::from_secs(600);
        let now = std::time::Instant::now();
        state.relay_connected_at.insert(prod[2], now);
        state.relay_connected_at.insert(prod[3], now + std::time::Duration::from_secs(1));
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), prod[2]);
        assert!(retry_still_wanted(&state, prod[0]), "one held of two");
        assert_eq!(due_reservation_retries(&state, later).len(), 3);
        let far = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(far, prod[3]);
        assert!(!retry_still_wanted(&state, prod[0]), "two held: no third OpenHydra one");
        assert!(retry_still_wanted(&state, own), "the own bootstrap is always wanted");
        prune_unwanted_retries(&mut state);
        let left: Vec<PeerId> = state.relay_reservation_retries.keys().copied().collect();
        assert_eq!(left, vec![own]);
        assert_eq!(due_reservation_retries(&state, later).iter().map(|(r, _)| *r).collect::<Vec<_>>(), vec![own]);
        assert_eq!(reservation_to_release(&state), None, "two held, the own one not among them: none to release");
        // The own one is requested: nothing released until it is held.
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), own);
        assert_eq!(reservation_to_release(&state), None, "the own one may still be refused");
        // It lands: the farthest OpenHydra relay goes.
        let me = PeerId::random();
        state.reserved_circuits.insert(format!("/ip4/192.0.2.10/tcp/4001/p2p/{own}/p2p-circuit/p2p/{me}"));
        assert_eq!(reservation_to_release(&state), Some(far), "the own one counts within the two");
        state.relay_listeners.remove(&far);
        assert_eq!(reservation_to_release(&state), None, "two held: the own one and the nearest");
        state.reserve_policy = crate::relay::ReservePolicy::AllRelays;
        assert!(retry_still_wanted(&state, prod[0]), "every relay: always");
        state.relay_listeners.insert(far, prod[3]);
        assert_eq!(reservation_to_release(&state), None, "every relay: none released");
    }

    /// A refused reservation is told from a lost connection.
    #[test]
    fn a_refused_reservation_is_told_from_a_lost_connection() {
        use libp2p::relay::outbound::hop::ReserveError;
        let wrap = |e: ReserveError| std::io::Error::new(std::io::ErrorKind::Other, libp2p::relay::client::transport::Error::Reservation(e));
        assert!(reservation_refused(&wrap(ReserveError::Refused)));
        assert!(reservation_refused(&wrap(ReserveError::ResourceLimitExceeded)));
        assert!(reservation_refused(&wrap(ReserveError::Unsupported)));
        assert!(!reservation_refused(&wrap(ReserveError::Io(std::io::ErrorKind::UnexpectedEof.into()))), "the connection went");
        assert!(!reservation_refused(&std::io::Error::from(std::io::ErrorKind::ConnectionReset)));
    }

    /// The record names the circuit through the relay this node connected to first (the nearest),
    /// not whichever address sorts first.
    #[test]
    fn a_record_names_the_circuit_of_the_relay_connected_first() {
        let (near, far) = (PeerId::random(), PeerId::random());
        let held: std::collections::HashSet<String> = [
            format!("/ip4/1.1.1.1/tcp/4001/p2p/{far}/p2p-circuit"),
            format!("/ip6/2001:db8::9/udp/4001/quic-v1/p2p/{near}/p2p-circuit"),
            format!("/ip4/9.9.9.9/tcp/4001/p2p/{near}/p2p-circuit"),
        ]
        .into_iter()
        .collect();
        let now = std::time::Instant::now();
        let mut at = HashMap::new();
        at.insert(near, now);
        at.insert(far, now + std::time::Duration::from_secs(1));
        assert_eq!(record_relay_circuit(&held, &at), Some(format!("/ip4/9.9.9.9/tcp/4001/p2p/{near}/p2p-circuit")), "the nearest relay, its IPv4 TCP circuit");
        at.insert(far, now - std::time::Duration::from_secs(1));
        assert_eq!(record_relay_circuit(&held, &at), Some(format!("/ip4/1.1.1.1/tcp/4001/p2p/{far}/p2p-circuit")));
    }

    fn record_naming(provider: PeerId, relay_address: String) -> PeerRecord {
        PeerRecord {
            peer_id: "oh-provider".into(),
            model_id: "qwen3:8b".into(),
            libp2p_peer_id: provider.to_string(),
            relay_address,
            ..Default::default()
        }
    }

    /// A circuit a record names through one of our relays is dialled at the addresses we know that
    /// relay by (no IPv6 ones without working IPv6), and a relay that didn't reach the peer lately is
    /// left out, so the next dial goes through every relay.
    #[test]
    fn named_circuits_use_our_own_relay_addresses_and_skip_a_relay_that_failed() {
        let mut state = LoopState::new();
        let (relays, prod) = production_relays();
        state.relays = relays;
        state.ipv6_capable = false;
        let provider = PeerId::random();
        let relay = prod[1];
        state.known_peers.insert("k".into(), record_naming(provider, format!("/ip6/2a01:7e01::1/udp/4001/quic-v1/p2p/{relay}/p2p-circuit")));
        let (circuits, named) = record_circuits(&state, &provider);
        assert_eq!(named, vec![relay]);
        assert!(!circuits.is_empty());
        for c in &circuits {
            assert!(!is_ipv6_multiaddr(c), "no IPv6 circuit on an IPv4-only host: {c}");
            assert_eq!(circuit_relay(c), Some(relay));
            assert!(c.iter().any(|p| p == libp2p::multiaddr::Protocol::P2p(provider)));
        }
        note_named_relays_failed(&mut state, provider, &named, std::time::Instant::now());
        let (circuits, named) = record_circuits(&state, &provider);
        assert!(circuits.is_empty() && named.is_empty(), "that relay failed lately: every relay instead");
        let (_, named) = forward_dial_opts(&state, provider);
        assert!(named.is_empty(), "a dial through every relay names none");
        // After a minute it is tried again.
        state.named_relay_failed.insert((provider, relay), std::time::Instant::now() - NAMED_RELAY_FAILED_FOR);
        assert_eq!(record_circuits(&state, &provider).1, vec![relay]);
    }

    /// A request that is itself a resend keeps no copy: at most one resend.
    #[test]
    fn a_resend_is_never_sent_again() {
        assert_eq!(resend_copy(b"req", true, true), Some(b"req".to_vec()));
        assert_eq!(resend_copy(b"req", false, true), None, "a resend");
        assert_eq!(resend_copy(&vec![0u8; RESENDABLE_MAX_BYTES + 1], true, true), None, "too big");
    }

    /// A refusal is noted for the family of the connection refused (both when it isn't known), and
    /// the connection itself is remembered for the resend rule.
    #[test]
    fn a_refusal_is_noted_for_its_address_family_and_connection() {
        use libp2p::swarm::ConnectionId;
        let mut state = LoopState::new();
        let (peer, now) = (PeerId::random(), std::time::Instant::now());
        let c = ConnectionId::new_unchecked(7);
        state.conn_remote_addrs.insert(c, (peer, "/ip4/203.0.113.1/udp/4001/quic-v1".parse().unwrap(), now));
        let v6 = conn_is_v6(&state, c);
        assert_eq!(v6, Some(false));
        note_refusal(&mut state, peer, c, v6, now);
        assert!(state.direct_refused.active_over(&peer, false, now) && !state.direct_refused.active_over(&peer, true, now));
        assert!(resend_due(c, &state.refused_conns, true));
        let other = PeerId::random();
        note_refusal(&mut state, other, ConnectionId::new_unchecked(8), None, now);
        assert!(state.direct_refused.active_over(&other, false, now) && state.direct_refused.active_over(&other, true, now), "unknown: both");
        prune_refusals(&mut state, now + RESENDABLE_FOR);
        assert!(state.refused_conns.is_empty());
    }

    /// Provider records an idle node held age on from where they were when it went idle.
    #[test]
    fn records_held_while_idle_age_on_from_waking() {
        let mut received = HashMap::new();
        received.insert("a".to_string(), 1_000u64);
        received.insert("b".to_string(), 9_000u64);
        resume_ages(&mut received, 10_000, 610_000);
        assert_eq!(received["a"], 601_000, "9 s old when idle: 9 s old on waking");
        assert_eq!(received["b"], 609_000);
        assert!(keep_known_peer(false, Some(received["a"]), None, 610_000), "kept after ten minutes idle");
        let mut late = HashMap::new();
        late.insert("c".to_string(), 700_000u64);
        resume_ages(&mut late, 10_000, 610_000);
        assert_eq!(late["c"], 610_000, "never in the future");
    }

    /// Going idle keeps the own provider, a peer a push stream is open with, and a LAN peer, but not
    /// a bootstrap or relay on a private address.
    #[test]
    fn an_idle_node_keeps_lan_peers_but_not_its_bootstraps() {
        let mut state = LoopState::new();
        let (relays, prod) = production_relays();
        state.relays = relays;
        let (boot, lan, streamed, stranger) = (PeerId::random(), PeerId::random(), PeerId::random(), PeerId::random());
        state.bootstrap_peers = vec![(boot, "/ip4/172.31.21.29/tcp/4001".parse().unwrap())];
        for p in [boot, lan, prod[0]] {
            state.local_link_peers.insert(p, 1);
        }
        assert!(!kept_while_idle(&state, &boot), "a bootstrap on a private address");
        assert!(!kept_while_idle(&state, &prod[0]), "a relay");
        assert!(kept_while_idle(&state, &lan), "a LAN peer");
        assert!(!kept_while_idle(&state, &stranger));
        let _held = state.app_peers.hold(streamed);
        assert!(kept_while_idle(&state, &streamed), "a push stream is open with it");
    }

    /// An open push stream, a pull someone waits on, and a resend waiting all count as in use.
    #[test]
    fn open_streams_and_waited_on_pulls_keep_the_node_busy() {
        let mut state = LoopState::new();
        assert!(!busy(&state));
        let held = state.app_peers.hold(PeerId::random());
        assert!(busy(&state), "a push stream is open");
        drop(held);
        assert!(!busy(&state));
        state.pull = Some(crate::on_demand::Pull::new(PeerId::random(), std::time::Instant::now(), true, Vec::new()));
        assert!(!busy(&state), "a timer's pull, nobody waiting");
        let (tx, _rx) = oneshot::channel();
        state.refresh_waiters.push(tx);
        assert!(busy(&state), "a refresh waits on it");
        state.pull = None;
        state.refresh_waiters.clear();
        let (tx, _rx) = oneshot::channel();
        state.resend_queue.push(Resend { peer: PeerId::random(), wait_for: None, data: Vec::new(), reply: tx, at: std::time::Instant::now() });
        assert!(busy(&state), "a resend waits");
    }

    /// A provider counts as sharing from the start: it never goes idle.
    #[test]
    fn a_provider_shares_before_it_announces() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = false;
        assert!(!sharing(&state));
        state.provides = true;
        assert!(sharing(&state));
        let a = crate::on_demand::Activity { sharing: sharing(&state), busy: false, catalogue_supported: true };
        let t0 = std::time::Instant::now();
        assert!(!crate::on_demand::should_go_idle(crate::on_demand::ConsumerConnection::OnDemand, a, t0, t0 + crate::on_demand::IDLE_AFTER));
    }

    /// 18 Dec 2026 (L14 defect 6): a model this node withdraws (switched off, a decision model) leaves
    /// its own list at once, the catalogue's copy too, and is "recently withdrawn" (the app's list drops
    /// it); announced again, it is back. Another provider serving it keeps it listed.
    #[test]
    fn a_model_this_node_withdraws_leaves_its_own_list_at_once() {
        let mut state = LoopState::new();
        let now = std::time::Instant::now();
        let me = PeerId::random();
        state.catalogue.replace(
            vec![
                crate::registry_proto::CatalogueEntry { model_id: "m".into(), providers: 1 },
                crate::registry_proto::CatalogueEntry { model_id: "k".into(), providers: 1 },
            ],
            Some("t".into()),
            now,
        );
        let mut own = record_naming(me, String::new());
        own.model_id = "m".into();
        state.known_peers.insert("own".into(), own);
        assert_eq!(known_model_ids(&state), ["k", "m"]);
        withdraw_own_here(&mut state, &me.to_base58(), "m", now);
        assert_eq!(known_model_ids(&state), ["k"]);
        assert_eq!(recently_withdrawn(&mut state.withdrawn_models, &state.known_peers, now), ["m"]);
        own_announce_here(&mut state, "m");
        assert_eq!(known_model_ids(&state), ["k", "m"], "announced again");
        assert!(recently_withdrawn(&mut state.withdrawn_models, &state.known_peers, now).is_empty());
        let mut other = record_naming(PeerId::random(), String::new());
        other.model_id = "m".into();
        state.known_peers.insert("other".into(), other);
        withdraw_own_here(&mut state, &me.to_base58(), "m", now);
        assert_eq!(known_model_ids(&state), ["k", "m"], "another computer serves it");
        assert!(recently_withdrawn(&mut state.withdrawn_models, &state.known_peers, now).is_empty());
    }

    /// A model withdrawn lately leaves the list even while the catalogue pulled before still names it;
    /// one a provider record still names stays.
    #[test]
    fn a_withdrawn_model_leaves_the_list_though_the_catalogue_names_it() {
        let mut state = LoopState::new();
        let now = std::time::Instant::now();
        state.catalogue.replace(
            vec![
                crate::registry_proto::CatalogueEntry { model_id: "gone".into(), providers: 1 },
                crate::registry_proto::CatalogueEntry { model_id: "kept".into(), providers: 1 },
            ],
            Some("t".into()),
            now,
        );
        assert_eq!(known_model_ids(&state), vec!["gone".to_string(), "kept".to_string()]);
        state.withdrawn_models.insert("gone".into(), now);
        assert_eq!(known_model_ids(&state), vec!["kept".to_string()]);
        let mut r = record_naming(PeerId::random(), String::new());
        r.model_id = "gone".into();
        state.known_peers.insert("k".into(), r);
        assert_eq!(known_model_ids(&state).len(), 2, "a provider serves it again");
        state.known_peers.clear();
        state.withdrawn_models.insert("gone".into(), now - WITHDRAWN_MODEL_MEMORY - std::time::Duration::from_secs(1));
        assert_eq!(known_model_ids(&state).len(), 2, "the withdrawal is forgotten");
    }

    /// P1 closes after identify, or at a hard deadline from when it came up if identify never runs.
    #[test]
    fn p1_closes_at_its_deadline_without_identify() {
        let t = std::time::Instant::now();
        assert_eq!(relay_v6_quic_close_when(None, t), t + RELAY_V6_QUIC_HOLD);
        let hard = t + std::time::Duration::from_secs(2);
        assert_eq!(relay_v6_quic_close_when(Some(hard), t), hard, "the hard deadline is sooner");
        let later = t + RELAY_V6_QUIC_MAX_HOLD;
        assert_eq!(relay_v6_quic_close_when(Some(later), t), t + RELAY_V6_QUIC_HOLD);
        assert!(RELAY_V6_QUIC_MAX_HOLD > RELAY_V6_QUIC_HOLD);
    }

    /// After a network change, each relay we hold a reservation on is dialled over IPv6 QUIC again.
    #[test]
    fn a_rebootstrap_redials_p1_for_each_reservation_kept() {
        let mut state = LoopState::new();
        state.ipv6_capable = true;
        let (a, b) = (PeerId::random(), PeerId::random());
        let me = PeerId::random();
        state.reserved_circuits.insert(format!("/ip6/2a01:7e01::1/udp/4001/quic-v1/p2p/{a}/p2p-circuit/p2p/{me}"));
        state.reserved_circuits.insert(format!("/ip4/1.2.3.4/tcp/4001/p2p/{a}/p2p-circuit/p2p/{me}"));
        state.reserved_circuits.insert(format!("/ip6/2a01:7e01::2/udp/4001/quic-v1/p2p/{b}/p2p-circuit/p2p/{me}"));
        state.relay_listeners.insert(libp2p::core::transport::ListenerId::next(), a);
        let dials = reservation_p1_dials(&state);
        assert_eq!(dials.len(), 1, "only a relay we hold a listener on");
        assert_eq!(dials[0].0, a);
        assert_eq!(dials[0].1, format!("/ip6/2a01:7e01::1/udp/4001/quic-v1/p2p/{a}").parse::<Multiaddr>().unwrap());
        state.relay_v6_quic_dialled.insert(a);
        assert!(reservation_p1_dials(&state).is_empty(), "dialled since the rebootstrap");
        state.relay_v6_quic_dialled.clear();
        state.ipv6_capable = false;
        assert!(reservation_p1_dials(&state).is_empty());
    }
}

/// Fixes from the second adversarial review of the bootstrap-scaling work (29 Nov 2026).
#[cfg(test)]
mod second_review_tests {
    use super::*;

    /// A swarm of the node's own behaviour, listening nowhere (mDNS off), for the handlers that need
    /// one. Its idle gate is the one the state must use.
    fn test_swarm() -> libp2p::Swarm<OpenHydraBehaviour> {
        let dir = tempfile::tempdir().unwrap();
        let id = crate::identity::Identity::generate(&dir.path().join("id.key")).unwrap();
        let opts = crate::swarm::SwarmOptions { listen_addrs: Vec::new(), enable_mdns: false, ..Default::default() };
        crate::swarm::build_swarm(&id, opts).unwrap().0
    }

    /// A state on the swarm's idle gate, with one bootstrap `b` it is pulling the catalogue from.
    fn pulling_from(swarm: &libp2p::Swarm<OpenHydraBehaviour>, b: PeerId) -> LoopState {
        let mut state = LoopState::new();
        state.idle_gate = swarm.behaviour().ip_limits.idle_gate();
        state.consumer_mode = crate::on_demand::ConsumerConnection::OnDemand;
        state.bootstrap_peers = vec![(b, "/ip4/127.0.0.1/tcp/9".parse().unwrap())];
        state.pull = Some(crate::on_demand::Pull::new(b, std::time::Instant::now(), true, Vec::new()));
        state
    }

    fn page(entries: Vec<(&str, u32)>, tag: &str) -> crate::registry_proto::CataloguePage {
        crate::registry_proto::CataloguePage {
            entries: entries.into_iter().map(|(m, n)| crate::registry_proto::CatalogueEntry { model_id: m.into(), providers: n }).collect(),
            next: None,
            tag: tag.into(),
            unchanged: false,
        }
    }

    /// #1: "busy, try later" is a passing failure: the bootstrap isn't marked as one without the
    /// catalogue, the node keeps counting on the catalogue, stays idle, and pulls again when told.
    #[tokio::test]
    async fn a_busy_answer_is_a_passing_failure() {
        let mut swarm = test_swarm();
        let b = PeerId::random();
        let mut state = pulling_from(&swarm, b);
        state.catalogue_supported = true;
        state.idle_gate.set_idle(true);
        let now = std::time::Instant::now();
        catalogue_page_arrived(&mut swarm, &mut state, b, None, Some(30), now);
        assert!(state.catalogue_supported, "still counts on the catalogue");
        assert!(!state.no_catalogue.backed_off(&b, now), "not marked as a bootstrap without it");
        assert!(state.idle_gate.is_idle(), "not woken");
        assert!(state.catalogue_busy.backed_off(&b, now + std::time::Duration::from_secs(29)));
        assert!(state.pull.is_none());
        let wait = state.next_pull_at.saturating_duration_since(now);
        assert!(wait >= std::time::Duration::from_secs(30) && wait <= std::time::Duration::from_secs(33), "when it said: {wait:?}");
        assert_eq!(state.pull_failures, 0, "no failure back-off");
    }

    /// #2: the last bootstrap answering "no catalogue" clears support before the pull ends, so the
    /// refresh waiting on it gets the list gossip keeps, not an error.
    #[tokio::test]
    async fn the_last_no_catalogue_answer_gives_a_waiting_refresh_the_gossip_list() {
        let mut swarm = test_swarm();
        let b = PeerId::random();
        let mut state = pulling_from(&swarm, b);
        state.catalogue_supported = true;
        let (tx, mut rx) = oneshot::channel();
        state.refresh_waiters.push(tx);
        catalogue_page_arrived(&mut swarm, &mut state, b, None, None, std::time::Instant::now());
        assert!(!state.catalogue_supported);
        assert_eq!(rx.try_recv().unwrap(), Ok(0), "the gossip list, not an error");
    }

    /// #3: a pull waiting on dials it didn't make fails only once none is left in flight.
    #[test]
    fn a_pull_fails_only_when_no_dial_to_its_bootstrap_is_left() {
        use libp2p::swarm::ConnectionId;
        let b = PeerId::random();
        let mut state = LoopState::new();
        state.pull = Some(crate::on_demand::Pull::new(b, std::time::Instant::now(), true, Vec::new()));
        let (v4, v6) = (ConnectionId::new_unchecked(41), ConnectionId::new_unchecked(42));
        state.dials_in_flight.insert(b, [v4, v6].into_iter().collect());
        assert!(!pull_dial_failed(&state, b, v6, false), "the IPv4 dial is still connecting");
        state.dials_in_flight.insert(b, [v4].into_iter().collect());
        assert!(pull_dial_failed(&state, b, v4, false), "the last one failed");
        assert!(!pull_dial_failed(&state, b, v4, true), "connected meanwhile");
        assert!(!pull_dial_failed(&state, PeerId::random(), v4, false), "another peer");
    }

    /// #4: a pull that left entries out keeps no tag, so the next pull isn't answered "unchanged".
    #[tokio::test]
    async fn a_cut_short_catalogue_is_stored_without_its_tag() {
        let mut swarm = test_swarm();
        let b = PeerId::random();
        let mut state = pulling_from(&swarm, b);
        catalogue_page_arrived(&mut swarm, &mut state, b, Some(page(vec![("qwen3:8b", 1), ("bad\nid", 1)], "t1")), None, std::time::Instant::now());
        assert_eq!(state.catalogue.models.len(), 1);
        assert_eq!(state.catalogue.tag, None, "cut short: untagged");
        state.pull = Some(crate::on_demand::Pull::new(b, std::time::Instant::now(), true, Vec::new()));
        catalogue_page_arrived(&mut swarm, &mut state, b, Some(page(vec![("qwen3:8b", 1)], "t2")), None, std::time::Instant::now());
        assert_eq!(state.catalogue.tag.as_deref(), Some("t2"), "whole: tagged");
    }

    /// #5: an awake node's pull dial leaves no allowance in the idle gate.
    #[tokio::test]
    async fn an_awake_pull_leaves_no_allowance() {
        let mut swarm = test_swarm();
        let b = PeerId::random();
        let mut state = pulling_from(&swarm, b);
        state.pull = None;
        let gate = swarm.behaviour().ip_limits.idle_gate();
        for _ in 0..5 {
            pull_from_next(&mut swarm, &mut state, std::time::Instant::now(), Vec::new());
            state.pull = None;
            state.dials_in_flight.clear();
        }
        assert_eq!(gate.allowances(), 0);
    }

    /// #6: connections being closed don't count as connected for a redial.
    #[test]
    fn connections_being_closed_are_no_connection_for_a_redial() {
        use libp2p::swarm::ConnectionId;
        let b = PeerId::random();
        let mut state = LoopState::new();
        state.bootstrap_peers = vec![(b, "/ip4/192.0.2.7/tcp/4001".parse().unwrap())];
        let c = ConnectionId::new_unchecked(61);
        state.conn_remote_addrs.insert(c, (b, "/ip4/192.0.2.7/tcp/4001".parse().unwrap(), std::time::Instant::now()));
        assert!(bootstrap_redials(&state).0.is_empty(), "connected");
        assert!(!only_closing(&state, &b));
        state.idle_closed.insert(c);
        assert!(only_closing(&state, &b));
        assert_eq!(bootstrap_redials(&state).0.len(), 1, "its only connection is closing: dialled again");
        // The exact variant (mutation check 30 Nov: `contains("NotDialing")` also matched
        // `DisconnectedAndNotDialing`, which would wait for the closing connection to go).
        assert!(matches!(redial_condition(&state, &b), PeerCondition::NotDialing));
        assert!(matches!(dial_condition(&bootstrap_redial_opts(&state, b, &state.bootstrap_peers[0].1)), PeerCondition::NotDialing));
        assert!(matches!(dial_condition(&forward_dial_opts(&state, b).0), PeerCondition::NotDialing), "a request doesn't wait for the closing one");
        let r = ConnectionId::new_unchecked(62);
        state.relayed_conns.insert(r, b);
        assert!(!only_closing(&state, &b), "a live relayed connection");
        assert!(!only_closing(&state, &PeerId::random()), "no connection at all");
        // With a live connection, a redial waits for it to go; a request uses it.
        assert!(matches!(redial_condition(&state, &b), PeerCondition::DisconnectedAndNotDialing));
        assert!(matches!(dial_condition(&bootstrap_redial_opts(&state, b, &state.bootstrap_peers[0].1)), PeerCondition::DisconnectedAndNotDialing));
        assert!(matches!(dial_condition(&forward_dial_opts(&state, b).0), PeerCondition::Disconnected));
    }

    use libp2p::swarm::dial_opts::PeerCondition;

    /// The condition `opts` was built with. libp2p keeps it crate-private, so it is read from the
    /// `Debug` form, whole: a name that is only part of the field's value is no match.
    fn dial_condition(opts: &libp2p::swarm::dial_opts::DialOpts) -> PeerCondition {
        let debug = format!("{opts:?}");
        let value = debug
            .split_once("condition: ")
            .and_then(|(_, rest)| rest.split([',', ' ', '}']).next())
            .unwrap_or_else(|| panic!("no condition in {debug}"));
        match value {
            "Disconnected" => PeerCondition::Disconnected,
            "NotDialing" => PeerCondition::NotDialing,
            "DisconnectedAndNotDialing" => PeerCondition::DisconnectedAndNotDialing,
            "Always" => PeerCondition::Always,
            other => panic!("unknown condition {other:?} in {debug}"),
        }
    }

    /// #7: a connection that comes up while the node is idle is closed (handled as the event loop
    /// does), unless going idle would keep it.
    #[tokio::test]
    async fn a_connection_coming_up_while_idle_is_closed() {
        use futures::StreamExt;
        let mut swarm = test_swarm();
        swarm.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        let addr = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = swarm.select_next_some().await {
                break address;
            }
        };
        let mut state = LoopState::new();
        state.idle_gate = swarm.behaviour().ip_limits.idle_gate();
        state.idle_gate.set_idle(true);
        let queue = SharedProxyQueue::new();
        let mut other = libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
            .unwrap()
            .with_behaviour(|_| libp2p::swarm::dummy::Behaviour)
            .unwrap()
            .with_swarm_config(|c| c.with_idle_connection_timeout(std::time::Duration::from_secs(60)))
            .build();
        // One of its bootstraps (a dial of ours in flight when it went idle, or the bootstrap's own):
        // on loopback any other peer would count as a LAN peer, which going idle keeps.
        state.bootstrap_peers = vec![(*other.local_peer_id(), addr.clone())];
        other.dial(addr).unwrap();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        let mut established = None;
        loop {
            tokio::select! {
                e = swarm.select_next_some() => {
                    let closed = matches!(&e, SwarmEvent::ConnectionClosed { connection_id, .. } if Some(*connection_id) == established);
                    if let SwarmEvent::ConnectionEstablished { connection_id, .. } = &e {
                        established = Some(*connection_id);
                    }
                    handle_swarm_event(e, &mut swarm, &mut state, &queue);
                    if let Some(id) = established {
                        if !closed {
                            assert!(state.idle_closed.contains(&id), "closed as soon as it came up");
                        }
                    }
                    if closed {
                        break;
                    }
                }
                _ = other.select_next_some() => {}
                _ = tokio::time::sleep_until(deadline) => panic!("the connection that came up while idle stayed open"),
            }
        }
        assert!(!swarm.is_connected(other.local_peer_id()));
        // What going idle keeps is kept: the pull's bootstrap, a LAN peer.
        let b = PeerId::random();
        state.pull = Some(crate::on_demand::Pull::new(b, std::time::Instant::now(), true, Vec::new()));
        assert!(!close_new_conn_while_idle(&state, &b));
        let lan = PeerId::random();
        state.local_link_peers.insert(lan, 1);
        assert!(!close_new_conn_while_idle(&state, &lan));
        state.idle_gate.set_idle(false);
        assert!(!close_new_conn_while_idle(&state, &PeerId::random()), "awake: nothing closed");
    }

    /// #8: a bootstrap dial refused before it started leaves nothing in `bootstrap_dial_ids`.
    #[tokio::test]
    async fn a_bootstrap_dial_that_never_started_is_not_remembered() {
        let mut swarm = test_swarm();
        let mut dials: DialsInFlight = HashMap::new();
        let mut ids = std::collections::HashSet::new();
        // No address to dial: refused at once.
        let opts = libp2p::swarm::dial_opts::DialOpts::peer_id(PeerId::random()).build();
        assert!(dial_bootstrap(&mut swarm, &mut dials, &mut ids, opts).is_err());
        assert!(ids.is_empty());
        let opts = bootstrap_dial_opts(PeerId::random(), &"/ip4/127.0.0.1/tcp/9".parse().unwrap());
        let id = opts.connection_id();
        assert!(dial_bootstrap(&mut swarm, &mut dials, &mut ids, opts).is_ok());
        assert!(ids.contains(&id), "one that went out is");
    }

    /// #9: a node running a peer relay counts as sharing: it never goes idle.
    #[test]
    fn a_peer_relay_shares() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = false;
        assert!(!sharing(&state));
        state.peer_relay_leech = Some(Arc::new(std::sync::Mutex::new(crate::relay::LeechTable::new())));
        assert!(sharing(&state), "runs a relay for others");
    }

    /// #10: a node reserving on every relay counts as sharing: it never goes idle.
    #[test]
    fn a_node_reserving_on_every_relay_shares() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::AllRelays;
        state.reserving = true;
        assert!(sharing(&state), "reserves on every relay");
    }

    /// #10: an idle node makes no reservation retry (its dial would be refused); it stays due.
    #[tokio::test]
    async fn an_idle_node_makes_no_reservation_retry() {
        let mut swarm = test_swarm();
        let mut state = LoopState::new();
        state.idle_gate = swarm.behaviour().ip_limits.idle_gate();
        let (relays, prod) = scaling_review_tests_relays();
        state.relays = relays;
        let circuit = reservation_circuit(&state.relays, prod[0], None).unwrap();
        state.relay_reservation_retries.insert(prod[0], (1, tokio::time::Instant::now() - std::time::Duration::from_secs(1), circuit));
        state.idle_gate.set_idle(true);
        drive_reservation_retries(&mut swarm, &mut state);
        assert!(state.relay_listeners.is_empty(), "no reservation requested while idle");
        assert!(state.relay_reservation_retries.contains_key(&prod[0]), "still due");
        state.idle_gate.set_idle(false);
        drive_reservation_retries(&mut swarm, &mut state);
        assert_eq!(state.relay_listeners.len(), 1, "awake: retried");
    }

    fn scaling_review_tests_relays() -> (Vec<Multiaddr>, Vec<PeerId>) {
        let relays = crate::relay::relay_addrs(&[], crate::relay::PublicRelays::Auto);
        let mut ids: Vec<PeerId> = Vec::new();
        for id in crate::relay::relay_peer_ids(&relays) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        (relays, ids)
    }

    /// #11: while idle, a provider lost before going idle and not heard from within the grace goes;
    /// records otherwise stay whatever their age.
    #[test]
    fn an_idle_node_still_drops_providers_lost_past_their_grace() {
        let now = 10_000_000u64;
        let old = now - KNOWN_PEER_TTL_MS - 1;
        assert!(keep_known_peer_when(true, false, Some(old), None, now), "idle: plain age doesn't count");
        assert!(!keep_known_peer_when(false, false, Some(old), None, now), "awake it does");
        let lost = now - LOST_PEER_GRACE_MS;
        assert!(!keep_known_peer_when(true, false, Some(lost - 1), Some(lost), now), "lost past the grace: gone, idle or not");
        assert!(keep_known_peer_when(true, false, Some(lost - 1), Some(now - 1_000), now), "within the grace");
        assert!(keep_known_peer_when(true, false, Some(lost + 1), Some(lost), now), "heard from since");
        assert!(keep_known_peer_when(true, true, None, Some(lost), now), "connected");
    }

    /// #11: while idle with a current catalogue, a model only stale records name is left out of the
    /// list, unless its provider is still connected.
    #[test]
    fn an_idle_node_lists_record_models_only_the_catalogue_confirms() {
        let mut state = LoopState::new();
        let now = std::time::Instant::now();
        state.catalogue.replace(vec![crate::registry_proto::CatalogueEntry { model_id: "listed".into(), providers: 1 }], Some("t".into()), now);
        let (gone, kept) = (PeerId::random(), PeerId::random());
        for (key, peer, model) in [("a", gone, "stale"), ("b", kept, "local"), ("c", gone, "listed")] {
            state.known_peers.insert(key.into(), PeerRecord { model_id: model.into(), libp2p_peer_id: peer.to_string(), ..Default::default() });
        }
        state.conn_remote_addrs.insert(libp2p::swarm::ConnectionId::new_unchecked(71), (kept, "/ip4/192.168.1.5/tcp/4001".parse().unwrap(), now));
        assert_eq!(known_model_ids(&state), vec!["listed", "local", "stale"], "awake: gossip keeps records current");
        state.idle_gate.set_idle(true);
        assert_eq!(known_model_ids(&state), vec!["listed", "local"], "idle: the catalogue says what is served");
        state.catalogue = Default::default();
        assert_eq!(known_model_ids(&state).len(), 3, "no current catalogue: the records as they are");
    }

    /// #13: on a private deployment (no OpenHydra relays) the bootstraps aren't "own" ones reserved
    /// on all: the nearest two, as policy B says.
    #[test]
    fn a_private_deployment_reserves_on_its_nearest_two_bootstraps() {
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = true;
        let ids: Vec<PeerId> = (0..3).map(|_| PeerId::random()).collect();
        state.bootstrap_peers = ids.iter().enumerate().map(|(i, p)| (*p, format!("/ip4/10.0.0.{}/tcp/4001", i + 1).parse().unwrap())).collect();
        state.relays = crate::relay::relay_addrs(&state.bootstrap_peers, crate::relay::PublicRelays::Off);
        let now = std::time::Instant::now();
        for (i, p) in ids.iter().enumerate() {
            state.relay_connected_at.insert(*p, now + std::time::Duration::from_secs(i as u64));
        }
        assert!(own_bootstrap_relays(&state).is_empty());
        assert_eq!(reserve_target(&state), RESERVE_ON);
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![ids[0], ids[1]], "the nearest two");
    }

    /// #14: an own bootstrap refusing us isn't counted as pending, so two OpenHydra relays are held
    /// meanwhile.
    #[test]
    fn an_own_bootstrap_refusing_us_leaves_room_for_two_others() {
        let own = PeerId::random();
        let mut state = LoopState::new();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = true;
        state.bootstrap_peers = vec![(own, "/ip4/192.0.2.10/tcp/4001".parse().unwrap())];
        state.relays = crate::relay::relay_addrs(&state.bootstrap_peers, crate::relay::PublicRelays::On);
        let (_, prod) = scaling_review_tests_relays();
        let now = std::time::Instant::now();
        for (i, p) in [own, prod[0], prod[1]].iter().enumerate() {
            state.relay_connected_at.insert(*p, now + std::time::Duration::from_secs(i as u64));
        }
        state.relay_avoid.insert(own, now);
        let picks: Vec<PeerId> = relays_to_reserve(&state).into_iter().map(|(r, _)| r).collect();
        assert_eq!(picks, vec![prod[0], prod[1]], "two others while the own one refuses");
    }

    /// #15: a relay connection clears only that relay's failure for the peer; a direct one none.
    #[test]
    fn only_the_relay_that_reached_a_peer_is_cleared() {
        let mut state = LoopState::new();
        let (peer, dead, alive) = (PeerId::random(), PeerId::random(), PeerId::random());
        let now = std::time::Instant::now();
        note_named_relays_failed(&mut state, peer, &[dead, alive], now);
        clear_named_relay_failed(&mut state, peer, &"/ip4/192.0.2.9/tcp/4001".parse().unwrap());
        assert_eq!(state.named_relay_failed.len(), 2, "a direct connection clears nothing");
        clear_named_relay_failed(&mut state, peer, &format!("/ip4/192.0.2.9/tcp/4001/p2p/{alive}/p2p-circuit/p2p/{peer}").parse().unwrap());
        assert!(state.named_relay_failed.contains_key(&(peer, dead)), "the dead named relay is still passed over");
        assert!(!state.named_relay_failed.contains_key(&(peer, alive)));
    }

    /// #15: losing the reservation on the relay our record names schedules a re-announce.
    #[test]
    fn losing_the_named_relays_reservation_re_announces() {
        let mut state = LoopState::new();
        let (dead, alive) = (PeerId::random(), PeerId::random());
        let now = std::time::Instant::now();
        state.announced = true;
        state.record_named_relay = Some(dead);
        named_relay_lost(&mut state, alive, now, 0.0);
        assert!(state.reannounce_for_reservation_due_at.is_none(), "not the relay the record names");
        named_relay_lost(&mut state, dead, now, 0.5);
        let at = state.reannounce_for_reservation_due_at.expect("re-announce scheduled");
        assert!(at > now && at <= now + REANNOUNCE_FOR_RESERVATION_JITTER, "soon, jittered");
    }

    /// #17: no copy of a fire-and-forget request (it can never be resent).
    #[test]
    fn a_fire_and_forget_request_keeps_no_copy() {
        assert_eq!(resend_copy(b"req", true, false), None, "fire-and-forget: never resent");
        assert!(resend_copy(b"req", true, true).is_some());
    }

    /// #17: the resend window starts when the request went out on a connection.
    #[test]
    fn the_resend_window_starts_when_the_request_went_out() {
        use libp2p::swarm::ConnectionId;
        let t = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        assert!(resend_copy_kept(t, None, t + s(10)), "still waiting for its connection");
        assert!(!resend_copy_kept(t, Some(ConnectionId::new_unchecked(1)), t + RESENDABLE_FOR));
        assert!(!resend_copy_kept(t, None, t + RESEND_COPY_WAITS_FOR), "bounded");
    }

    /// #17: a young direct connection's failure waits for its close (TCP has no close code).
    #[test]
    fn a_failure_with_a_young_direct_connection_waits_for_its_close() {
        use libp2p::swarm::ConnectionId;
        let t = std::time::Instant::now();
        let mut state = LoopState::new();
        let peer = PeerId::random();
        let young = ConnectionId::new_unchecked(81);
        state.conn_remote_addrs.insert(young, (peer, "/ip4/192.0.2.5/tcp/4001".parse().unwrap(), t));
        state.dialled_direct_since.insert(young, t);
        let closed = request_response::OutboundFailure::ConnectionClosed;
        assert!(hold_failure_for_close(&state, young, &closed, t + std::time::Duration::from_millis(5)), "TCP: the close will tell");
        assert!(!hold_failure_for_close(&state, young, &closed, t + REFUSED_WITHIN), "too old to be a refusal");
        assert!(!hold_failure_for_close(&state, young, &request_response::OutboundFailure::Timeout, t), "not lost with it");
    }

    /// #17: a resend goes only on relayed or proven connections.
    #[test]
    fn a_resend_goes_only_on_a_relayed_or_proven_connection() {
        use libp2p::swarm::ConnectionId;
        let t = std::time::Instant::now();
        let mut state = LoopState::new();
        let peer = PeerId::random();
        let young = ConnectionId::new_unchecked(81);
        state.conn_remote_addrs.insert(young, (peer, "/ip4/192.0.2.5/tcp/4001".parse().unwrap(), t));
        state.dialled_direct_since.insert(young, t);
        assert!(!resend_path_ready(&state, &peer, t + std::time::Duration::from_millis(5)), "a young direct connection may be refused too");
        assert!(resend_path_ready(&state, &peer, t + REFUSED_WITHIN), "it outlived the window");
        state.dialled_direct_since.clear();
        state.conn_remote_addrs.clear();
        assert!(!resend_path_ready(&state, &peer, t), "no connection");
        state.relayed_conns.insert(ConnectionId::new_unchecked(82), peer);
        assert!(resend_path_ready(&state, &peer, t), "relayed");
    }

    /// #18: a refused peer is dialled through the relays its record names, not every relay, and
    /// over IPv6 too when only IPv4 refused us.
    #[test]
    fn a_refused_peer_is_dialled_through_its_records_relays_and_its_other_family() {
        let mut state = LoopState::new();
        let (relays, prod) = scaling_review_tests_relays();
        state.relays = relays;
        state.ipv6_capable = true;
        let provider = PeerId::random();
        let relay = prod[1];
        state.known_peers.insert("k".into(), PeerRecord {
            model_id: "m".into(),
            libp2p_peer_id: provider.to_string(),
            relay_address: format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit"),
            ..Default::default()
        });
        let v6: Multiaddr = "/ip6/2001:db8::7/udp/4001/quic-v1".parse().unwrap();
        state.peer_quic_addrs.insert(provider, vec![v6.clone()]);
        let now = std::time::Instant::now();
        state.direct_refused.note(provider, false, now);
        let (addrs, named) = refused_dial_addrs(&state, &provider, now).unwrap();
        assert_eq!(named, vec![relay]);
        for a in addrs.iter().filter(|a| circuit_relay(a).is_some()) {
            assert_eq!(circuit_relay(a), Some(relay), "only the record's relay: {a}");
        }
        assert!(addrs.contains(&v6.clone().with(libp2p::multiaddr::Protocol::P2p(provider))), "IPv6 wasn't refused: {addrs:?}");
        state.direct_refused.note(provider, true, now);
        let (addrs, _) = refused_dial_addrs(&state, &provider, now).unwrap();
        assert!(addrs.iter().all(|a| circuit_relay(a).is_some()), "both refused: relays only");
    }

    /// #19: a busy relay puts P1's close off only up to the cap.
    #[test]
    fn a_busy_relay_puts_p1_off_only_up_to_the_cap() {
        let t = std::time::Instant::now();
        assert!(p1_close_put_off(true, t, t + RELAY_V6_QUIC_MAX_HOLD));
        assert!(!p1_close_put_off(true, t, t + RELAY_V6_QUIC_BUSY_CAP), "the cap");
        assert!(!p1_close_put_off(false, t, t));
    }
}

#[cfg(test)]
mod reannounce_for_bootstrap_tests {
    use super::*;

    /// Review 1 Dec (restored with the registry lookups): only a lookup started after a model's
    /// invalidate clears its wait flag; one already running when every candidate failed doesn't.
    #[test]
    fn only_a_lookup_started_after_the_invalidate_clears_it() {
        assert!(lookup_clears_wait(None, 0));
        assert!(lookup_clears_wait(Some(5), 5), "started after the invalidate numbered 5");
        assert!(lookup_clears_wait(Some(5), 6));
        assert!(!lookup_clears_wait(Some(5), 4), "running already when every candidate failed");
    }

    /// Review 1 Dec: a node that announces re-announces when one of its bootstraps joins the topic
    /// (a new home, a new relay), at most once per 10 s; never for another peer, never if it doesn't
    /// announce.
    #[test]
    fn a_bootstrap_joining_the_topic_brings_a_re_announce() {
        let mut state = LoopState::new();
        let (b, other) = (PeerId::random(), PeerId::random());
        state.bootstrap_peers = vec![(b, "/ip4/192.0.2.1/tcp/4001".parse().unwrap())];
        let t0 = std::time::Instant::now();
        assert!(!reannounce_for_bootstrap(&mut state, &b, t0), "nothing announced yet");
        state.announced = true;
        assert!(reannounce_for_bootstrap(&mut state, &b, t0));
        assert!(!reannounce_for_bootstrap(&mut state, &b, t0 + std::time::Duration::from_secs(5)), "within 10 s");
        assert!(reannounce_for_bootstrap(&mut state, &b, t0 + REANNOUNCE_FOR_BOOTSTRAP_EVERY));
        assert!(!reannounce_for_bootstrap(&mut state, &other, t0 + REANNOUNCE_FOR_BOOTSTRAP_EVERY * 3), "not a bootstrap");
        // With the hold rule on, only a held one (this node shares: its two nearest): a short-lived
        // extra, the third, isn't reason to announce.
        assert!(state.reserving);
        let (second, extra) = (PeerId::random(), PeerId::random());
        state.bootstrap_peers.push((second, "/ip4/192.0.2.2/tcp/4001".parse().unwrap()));
        state.bootstrap_peers.push((extra, "/ip4/192.0.2.3/tcp/4001".parse().unwrap()));
        state.hold = crate::bootstrap_hold::BootstrapHold::new(true, None);
        state.hold.start_epoch(t0, &[]);
        state.hold.connected(b, t0);
        state.hold.connected(second, t0);
        state.hold.connected(extra, t0);
        let later = t0 + REANNOUNCE_FOR_BOOTSTRAP_EVERY * 10;
        assert!(!reannounce_for_bootstrap(&mut state, &extra, later), "not held");
        assert!(reannounce_for_bootstrap(&mut state, &b, later), "the home");
    }
}

/// Fix plan A: an owner of an active private swarm stays reachable while the node runs.
#[cfg(test)]
mod swarm_reach_tests {
    use super::*;

    fn test_swarm() -> libp2p::Swarm<OpenHydraBehaviour> {
        let dir = tempfile::tempdir().unwrap();
        let id = crate::identity::Identity::generate(&dir.path().join("id.key")).unwrap();
        let opts = crate::swarm::SwarmOptions { listen_addrs: Vec::new(), enable_mdns: false, ..Default::default() };
        crate::swarm::build_swarm(&id, opts).unwrap().0
    }

    /// Turned on, a consumer-only node (a gateway that owns a swarm) counts as sharing (never idles,
    /// woken if idle), reserves, and holds one reservation, or the usual two once it shares; turned
    /// off, it lets its reservations go and may idle again. A provider keeps reserving either way.
    #[tokio::test]
    async fn a_swarm_owner_is_kept_reachable_while_it_runs() {
        let mut swarm = test_swarm();
        let mut state = LoopState::new();
        state.idle_gate = swarm.behaviour().ip_limits.idle_gate();
        state.reserve_policy = crate::relay::ReservePolicy::WhenSharing;
        state.reserving = false;
        state.consumer_mode = crate::on_demand::ConsumerConnection::OnDemand;
        assert!(!sharing(&state));
        state.idle_gate.set_idle(true);

        set_swarm_reach(&mut swarm, &mut state, 1);
        assert!(sharing(&state), "never idles while it owns an active swarm");
        assert!(!state.idle_gate.is_idle(), "woken");
        assert!(state.reserving);
        assert_eq!((reserve_on_count(&state), reserve_target(&state)), (1, 1), "one reservation when not sharing");
        state.announced = true;
        assert_eq!(reserve_on_count(&state), RESERVE_ON, "the usual two once it shares");
        state.announced = false;

        // A reservation held, then turned off: let go, and it may idle again.
        let held = libp2p::core::transport::ListenerId::next();
        state.relay_listeners.insert(held, PeerId::random());
        set_swarm_reach(&mut swarm, &mut state, 0);
        assert!(!sharing(&state) && !state.reserving);
        assert!(state.relay_listeners.is_empty() && state.released_listeners.contains(&held), "released as ours, not lost");

        // A provider (or a node that announced) keeps reserving when its swarms go quiet.
        state.provides = true;
        state.reserving = true;
        set_swarm_reach(&mut swarm, &mut state, 1);
        assert_eq!(reserve_on_count(&state), RESERVE_ON);
        set_swarm_reach(&mut swarm, &mut state, 0);
        assert!(state.reserving && sharing(&state));
    }
}

/// Phase 3 re-measure (7 Dec 2026): the wiring on the event loop's tick.
#[cfg(test)]
mod remeasure_tests {
    use super::*;

    fn test_swarm() -> libp2p::Swarm<OpenHydraBehaviour> {
        let dir = tempfile::tempdir().unwrap();
        let id = crate::identity::Identity::generate(&dir.path().join("id.key")).unwrap();
        let opts = crate::swarm::SwarmOptions { listen_addrs: Vec::new(), enable_mdns: false, ..Default::default() };
        crate::swarm::build_swarm(&id, opts).unwrap().0
    }

    /// Not before its time; then it dials every bootstrap not connected, and once they've had
    /// REMEASURE_SETTLE it reads what it can (nothing here: none answers), stays, and sets the next
    /// one some hours on. A network change makes the next one a first one again.
    #[tokio::test]
    async fn a_remeasure_dials_the_others_then_decides_and_reschedules() {
        let mut swarm = test_swarm();
        let mut state = LoopState::new();
        let b: Vec<PeerId> = (0..3).map(|_| PeerId::random()).collect();
        // Closed ports on loopback: each dial fails at once, none connects.
        state.bootstrap_peers = b.iter().enumerate().map(|(i, p)| (*p, format!("/ip4/127.0.0.1/tcp/{}", 9 + i).parse().unwrap())).collect();
        let t0 = std::time::Instant::now();
        state.hold = crate::bootstrap_hold::BootstrapHold::new(true, None);
        state.hold.start_epoch(t0, &[]);
        state.hold.connected(b[0], t0);
        let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);

        drive_remeasure(&mut swarm, &mut state, t0, &configured);
        let at = state.hold_remeasure_at.expect("scheduled");
        assert!(at >= t0 + crate::bootstrap_hold::REMEASURE_FIRST / 2 && at <= t0 + crate::bootstrap_hold::REMEASURE_FIRST);
        assert!(state.hold_remeasure_probe.is_none() && state.dials_in_flight.is_empty(), "not yet");

        drive_remeasure(&mut swarm, &mut state, at, &configured);
        assert_eq!(state.hold_remeasure_probe, Some(at));
        for p in &b {
            assert!(state.dials_in_flight.contains_key(p), "dialled {p}");
        }

        let read = at + crate::bootstrap_hold::REMEASURE_SETTLE;
        drive_remeasure(&mut swarm, &mut state, read, &configured);
        assert!(state.hold_remeasure_probe.is_none());
        assert_eq!(state.hold.home(), Some(b[0]), "nothing measured: stays");
        let next = state.hold_remeasure_at.unwrap();
        assert!(next >= read + crate::bootstrap_hold::REMEASURE_EVERY.mul_f64(0.8));

        // No home (a move under way): nothing.
        let mut idle = LoopState::new();
        drive_remeasure(&mut swarm, &mut idle, t0, &configured);
        assert!(idle.hold_remeasure_at.is_none());
    }

    /// Review 7 Dec (A1): the race is a probe already. REMEASURE_SETTLE after it the first pings
    /// are read (no dials), and the first scheduled re-measure stays 15-30 minutes on.
    #[tokio::test]
    async fn the_race_is_read_once_its_first_pings_are_in() {
        let mut swarm = test_swarm();
        let mut state = LoopState::new();
        let b: Vec<PeerId> = (0..3).map(|_| PeerId::random()).collect();
        state.bootstrap_peers = b.iter().enumerate().map(|(i, p)| (*p, format!("/ip4/127.0.0.1/tcp/{}", 9 + i).parse().unwrap())).collect();
        let t0 = std::time::Instant::now();
        state.hold = crate::bootstrap_hold::BootstrapHold::new(true, None);
        new_hold_race(&mut state, t0, &[]);
        state.hold.connected(b[0], t0);
        let configured = crate::on_demand::distinct_bootstraps(&state.bootstrap_peers);

        drive_remeasure(&mut swarm, &mut state, t0, &configured);
        assert_eq!(state.hold_remeasure_probe, Some(t0), "not read yet");
        let read = t0 + crate::bootstrap_hold::REMEASURE_SETTLE;
        drive_remeasure(&mut swarm, &mut state, read, &configured);
        assert!(state.hold_remeasure_probe.is_none(), "read");
        assert!(state.dials_in_flight.is_empty(), "the race dialled them already");
        let at = state.hold_remeasure_at.unwrap();
        assert!(at >= t0 + crate::bootstrap_hold::REMEASURE_FIRST / 2 && at <= t0 + crate::bootstrap_hold::REMEASURE_FIRST, "the first re-measure stays");
    }
}

#[cfg(test)]
mod observe_dial_tests {
    use super::*;
    use crate::observe_dial::{ObserveDials, Progress, Trigger};
    use libp2p::swarm::ConnectionId;

    fn cid(n: usize) -> ConnectionId {
        ConnectionId::new_unchecked(n)
    }

    /// Work item B (owner, 20 Dec 2026): a refused, shed or dropped observation dial never counts
    /// towards treating a home bootstrap as full, nor as its loss; a real loss still counts with an
    /// observation dial open.
    #[test]
    fn an_observation_dials_close_or_failure_never_changes_how_the_home_is_judged() {
        let mut state = LoopState::new();
        let b: Vec<PeerId> = (0..2).map(|_| PeerId::random()).collect();
        state.bootstrap_peers = b.iter().enumerate().map(|(i, p)| (*p, format!("/ip4/192.0.2.{}/tcp/4001", i + 1).parse().unwrap())).collect();
        let t0 = std::time::Instant::now();
        state.hold = crate::bootstrap_hold::BootstrapHold::new(true, None);
        new_hold_race(&mut state, t0, &[]);
        assert!(state.hold.connected(b[0], t0));
        let (tcp, quic) = (cid(901), cid(902));
        state.conn_remote_addrs.insert(tcp, (b[0], "/ip4/192.0.2.1/tcp/4001".parse().unwrap(), t0));
        state.conn_remote_addrs.insert(quic, (b[0], "/ip4/192.0.2.1/udp/4001/quic-v1".parse().unwrap(), t0));
        let mut o = ObserveDials::new();
        o.started(quic, Trigger::RelayedDial, None, b[0], 0);
        o.established(quic, 10);
        state.observe = Some(o);

        // The bootstrap closes the observation dial 5 s after it came up, before identify (a refusal),
        // with the TCP connection still up, and as the last connection (TCP gone before): no loss.
        assert!(only_observation_dials_left(&state, b[0], tcp), "beside the TCP one, only the dial");
        let p = state.observe.as_mut().unwrap().closed(quic, 5_010);
        assert_eq!(p, Some(Progress::Refused));
        assert!(!bootstrap_connection_lost(&state, b[0], quic, p.is_some(), true));
        assert!(!bootstrap_connection_lost(&state, b[0], quic, p.is_some(), false), "even as its last connection");
        let later = t0 + std::time::Duration::from_secs(5);
        assert_eq!(state.hold.home(), Some(b[0]), "the home stays home");
        assert!(!state.hold.avoided(&b[0], later), "and is not passed over");
        // What that close would have meant for a real connection: the home taken as full.
        let mut real = crate::bootstrap_hold::BootstrapHold::new(true, None);
        real.start_epoch(t0, &[]);
        real.connected(b[0], t0);
        assert_eq!(real.lost(b[0], later, Some(std::time::Duration::from_secs(5)), true, false), crate::bootstrap_hold::Lost::HomeFull);

        // A real loss while an observation dial is still open: the TCP connection closes, and only
        // the dial is left: that is the home's loss, as without it.
        let quic2 = cid(903);
        state.conn_remote_addrs.remove(&quic);
        state.conn_remote_addrs.insert(quic2, (b[0], "/ip4/192.0.2.1/udp/4001/quic-v1".parse().unwrap(), t0));
        state.observe.as_mut().unwrap().started(quic2, Trigger::RelayedInbound, None, b[0], 6_000);
        assert!(bootstrap_connection_lost(&state, b[0], tcp, false, true), "the swarm still holds the dial; the loss counts");
        // Another real connection left: no loss.
        state.conn_remote_addrs.insert(cid(904), (b[0], "/ip4/192.0.2.1/tcp/4001".parse().unwrap(), t0));
        assert!(!bootstrap_connection_lost(&state, b[0], tcp, false, true));

        // A failed dial (no handshake: UDP dropped, a firewall's limit) is the observation dial's own
        // business: the dial-error path returns on it before anything judges the bootstrap.
        assert!(state.observe.as_mut().unwrap().failed(quic2));
        assert_eq!(state.hold.home(), Some(b[0]));

        // With the switch off nothing is an observation dial.
        state.observe = None;
        assert!(!only_observation_dials_left(&state, b[0], tcp));
    }
}
