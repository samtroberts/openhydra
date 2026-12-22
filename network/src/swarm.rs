//! Swarm creation and configuration.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use libp2p::core::muxing::StreamMuxerBox;
use libp2p::swarm::behaviour::toggle::Toggle;
use libp2p::swarm::Config as SwarmConfig;
use libp2p::{
    autonat, dcutr, gossipsub, identify, kad, mdns, ping, relay, Multiaddr, PeerId, Swarm,
    Transport,
};

use crate::behaviour::OpenHydraBehaviour;
use crate::relay::{LeechRateLimiter, LeechTable, PER_CIRCUIT_BUDGET_BYTES};

/// PR-3: the single topic that carries all swarm-wide events. Keeping one
/// topic for v1 intentionally bounds the blast radius — future versions can
/// add per-model topics once the coordinator has logic to subscribe /
/// unsubscribe as models come and go.
pub const GOSSIPSUB_TOPIC: &str = "openhydra/swarm/v1/events";

/// Gossipsub as OpenHydra runs it: only [`GOSSIPSUB_TOPIC`] can be subscribed to.
pub type GossipBehaviour = gossipsub::Behaviour<gossipsub::IdentityTransform, gossipsub::WhitelistSubscriptionFilter>;

/// The only topic a peer's subscriptions are kept for. Upstream keeps every topic a peer names, so
/// one connection could subscribe to 100,000 topics (305 MB on a bootstrap, review 2026-10-29).
pub fn gossip_topic_filter() -> gossipsub::WhitelistSubscriptionFilter {
    gossipsub::WhitelistSubscriptionFilter(
        [gossipsub::IdentTopic::new(GOSSIPSUB_TOPIC).hash()].into_iter().collect(),
    )
}

/// The largest gossip message sent or accepted: upstream's 64 KB, the size every deployed node
/// uses. Lowering it isn't safe while other nodes don't: one message between the two limits, which
/// older nodes accept and forward, breaks the stream it reaches a lower-limit node on, and gossip
/// from that peer stops without an error (review 2026-10-29, reproduced at 32 KB).
pub const GOSSIP_MAX_TRANSMIT: usize = 64 * 1024;

/// OpenHydra's Kademlia protocol. A peer lists it in identify only while it answers DHT requests
/// (server mode); a client-mode peer (behind NAT, not yet confirmed reachable) does not.
pub const KAD_PROTOCOL: libp2p::StreamProtocol = libp2p::StreamProtocol::new("/openhydra/kad/1.0.0");

/// The longest a node may go between announcements of its records (#13): Kad no longer republishes
/// them itself, so after one announcement fails the next must still land inside the 300 s record
/// TTL, with room for the provider loop's half-second ticks and a slow put (review 19 Nov: at 150 s
/// a lost one met the TTL exactly).
pub const ANNOUNCE_REFRESH_MAX: std::time::Duration = std::time::Duration::from_secs(140);

/// How long a gossip message id is remembered to drop duplicates (#6). Every honest copy of a
/// message arrives within a few heartbeats, but a node that pauses (a laptop asleep, a stalled
/// process) for longer than this forgets what it saw and floods the backlog it gets on waking
/// back into the network, which with 15 s kept 1,000 providers in a self-sustaining storm (load
/// simulation, 31 Oct: 120 s cleared it within 4 minutes; 300 s cut a wake's re-flood to 3–9 extra
/// announcements). A flood of distinct messages can't make it costly: the patched gossipsub keeps
/// at most `MAX_DUPLICATE_IDS` (see its CHANGELOG), and nothing older than
/// [`crate::event_loop::GOSSIP_FORWARD_MAX_AGE_MS`] is forwarded (#7).
pub const GOSSIP_DUPLICATE_CACHE: std::time::Duration = std::time::Duration::from_secs(300);

/// Heartbeats (1 s each) a received gossip message is kept for peers' IWANT requests. Every message
/// is kept, so a flood costs about this many seconds of its bytes in memory; upstream's 5 made a
/// 36 MB/s flood hold ~180 MB (review 2026-10-29). Flood-publishing makes IWANT a fallback here.
pub const GOSSIP_HISTORY: usize = 2;
use crate::identity::Identity;

/// Configuration for creating a new OpenHydra swarm.
pub struct SwarmOptions {
    /// Addresses to listen on (e.g. "/ip4/0.0.0.0/tcp/4001").
    pub listen_addrs: Vec<Multiaddr>,
    /// Bootstrap peer multiaddrs for Kademlia.
    pub bootstrap_peers: Vec<(PeerId, Multiaddr)>,
    /// Protocol version string for Identify.
    pub protocol_version: String,
    /// WS-F F-4: opt into being a temporary peer-relay (Circuit Relay v2 SERVER)
    /// for NATted peers. Off by default — only publicly-reachable nodes that
    /// explicitly opt in should enable it.
    pub enable_peer_relay: bool,
    /// A private deployment (`--public-relays off`): never connect to OpenHydra's own bootstraps and
    /// relays, however the node hears of them ([`crate::fence`]).
    pub fence_openhydra: bool,
    /// `--no-openhydra-relays`: never reserve on or dial through OpenHydra's relays
    /// ([`crate::fence::NoOpenHydraHopTransport`]); the node stays on the public network.
    pub no_openhydra_relay_hops: bool,
    /// The node is on OpenHydra's public network ([`crate::relay::uses_public_network`]): the routing
    /// table then takes no private address ([`routable_on_public_network`]), so none goes into a DHT
    /// answer. Off (a private deployment, a local test) takes every address.
    pub public_network: bool,
    /// LAN discovery (mDNS); off with `--no-mdns` ([`crate::node::disable_mdns`]), and on a private
    /// network whatever this says ([`build_swarm`]).
    pub enable_mdns: bool,
    /// Which network this node is on, told to peers in identify ([`crate::relay::network_id`]).
    pub network_id: String,
    /// The addresses this node dials its own provider on ([`crate::pinned`]): shared with the event
    /// loop, and kept out of the routing table.
    pub pinned: crate::pinned::PinnedPeers,
    /// The code each QUIC connection will be closed with, shared with the event loop's idle sweep
    /// ([`crate::kad_idle::QuicCloseCodes`]).
    pub quic_close: crate::kad_idle::QuicCloseCodes,
}

impl Default for SwarmOptions {
    fn default() -> Self {
        Self {
            // F-N5: these are compile-time-constant multiaddrs, so `expect` documents
            // the invariant (and points at the offending literal) instead of a bare unwrap.
            listen_addrs: vec![
                "/ip4/0.0.0.0/tcp/4001".parse().expect("const listen multiaddr: ip4 tcp"),
                "/ip4/0.0.0.0/udp/4001/quic-v1".parse().expect("const listen multiaddr: ip4 quic"),
                "/ip6/::/tcp/4001".parse().expect("const listen multiaddr: ip6 tcp"),
                "/ip6/::/udp/4001/quic-v1".parse().expect("const listen multiaddr: ip6 quic"),
            ],
            bootstrap_peers: Vec::new(),
            protocol_version: "openhydra/0.1.0".to_string(),
            enable_peer_relay: false,
            fence_openhydra: false,
            no_openhydra_relay_hops: false,
            public_network: false,
            enable_mdns: true,
            network_id: "public".into(),
            pinned: Default::default(),
            quic_close: Default::default(),
        }
    }
}

/// Whether `addr` may enter the routing table of a node on the public network: not a private,
/// loopback, link-local or CGNAT/Tailscale (100.64/10) address, which a querier elsewhere can't
/// reach, or which names a different machine in the querier's own network. A relay circuit
/// (`/p2p-circuit`) is judged by its relay hop elsewhere, and a DNS name or a non-IP transport
/// (tests) passes.
pub fn routable_on_public_network(addr: &Multiaddr) -> bool {
    use libp2p::multiaddr::Protocol;
    // The first component decides, for a circuit too: its relay hop's address must be one a querier
    // elsewhere can reach (which relay it names is checked where circuits come in: relay.rs).
    match addr.iter().next() {
        Some(Protocol::Ip4(ip)) => !crate::event_loop::is_non_global_ip(ip.into()),
        Some(Protocol::Ip6(ip)) => !crate::event_loop::is_non_global_ip(ip.into()),
        Some(Protocol::Dns(n) | Protocol::Dns4(n) | Protocol::Dns6(n) | Protocol::Dnsaddr(n)) => {
            let n = n.trim_end_matches('.').to_ascii_lowercase();
            n != "localhost" && !n.ends_with(".localhost") && !n.ends_with(".local")
        }
        // A zone-scoped (link-local) IPv6 address only means something on one machine's link.
        Some(Protocol::Ip6zone(_)) => false,
        // A relay circuit with no address in front is dialled through the relay's own addresses.
        Some(Protocol::P2p(_)) => addr.iter().any(|p| matches!(p, Protocol::P2pCircuit)),
        _ => true,
    }
}

/// The Kademlia address filter of a node: on the public network no private address
/// ([`routable_on_public_network`]); on every network no loopback address of a pinned peer
/// ([`crate::pinned::kad_allows`]), except for a configured bootstrap (the user gave that address: a
/// one-machine network whose gateway bootstraps from its own provider, where without it the DHT
/// would have nobody to ask). Public so the leak-guard test runs the node's own filter.
///
/// And never a relay circuit (21 Nov 2026). Only DHT servers belong in the table, and a DHT server
/// is directly reachable: its circuits only made Kademlia's dials go through the bootstraps' relays
/// (each a circuit request at every relay) and, put in DHT answers, made other nodes dial it by relay
/// alone (23.6% of Kademlia's dials in a 1,500-node simulation). The filter also applies to the
/// addresses other nodes' answers carry, so older nodes still handing circuits out don't reach our
/// dials. The cost: a DHT server we can reach only through a relay (an IPv6-only one, seen from an
/// IPv4-only host) is skipped by our lookups; a lookup asks several servers and keeps twenty per key.
pub fn kad_address_filter(
    public_network: bool,
    bootstraps: std::collections::HashSet<PeerId>,
    pinned: crate::pinned::PinnedPeers,
) -> kad::AddressFilter {
    kad::AddressFilter::new(move |peer, addr| {
        !is_circuit(addr)
            && (!public_network || routable_on_public_network(addr))
            && (bootstraps.contains(peer) || crate::pinned::kad_allows(&pinned, peer, addr))
    })
}

/// Simulator only (`oh_sim --kad-refresh off|SECS`): Kademlia's periodic routing-table refresh
/// (0 = the normal 300 s, `u64::MAX` = off: Kademlia then refreshes only when its table runs low).
static SIM_KAD_REFRESH_SECS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Simulator only: see [`SIM_KAD_REFRESH_SECS`]. `None` turns the periodic refresh off.
pub fn sim_set_kad_refresh(secs: Option<u64>) {
    SIM_KAD_REFRESH_SECS.store(secs.map_or(u64::MAX, |s| s.max(1)), std::sync::atomic::Ordering::Relaxed);
}

/// Whether `addr` goes through a relay (`/p2p-circuit`).
pub fn is_circuit(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::P2pCircuit))
}

/// Build and configure a libp2p Swarm with the OpenHydra behaviour.
pub fn build_swarm(
    identity: &Identity,
    opts: SwarmOptions,
) -> Result<
    (
        Swarm<OpenHydraBehaviour>,
        // WS-F F-4: the peer-relay's leech table (None unless opted in), so the
        // event loop can record byte-cap cap-outs into it.
        Option<Arc<Mutex<LeechTable>>>,
    ),
    Box<dyn std::error::Error>,
> {
    let peer_id = identity.libp2p_peer_id;
    let keypair = identity.keypair.clone();

    // The key, the allowlist and the QUIC switch are read below, once; from here on they can't change
    // (a later change would apply to some of this swarm's parts and not others).
    crate::transport::freeze_network_settings();

    // Hole-punch plan work item A: this node's own addresses, verified (unless switched off, when
    // DCUtR keeps its own list as before). Its TCP transport notes each dial's real local socket in it.
    let own_addrs = crate::punch::PunchSwitches::from_config(&crate::punch::config())
        .address_book
        .then(|| crate::own_addrs::register(peer_id));

    // Hole-punch plan work item D: the TCP guard under libp2p-tcp (unless switched off, when the TCP
    // transport is as before). The event loop finds it again by this node's id.
    let tcp_guard = crate::tcp_guard::enabled(&crate::punch::config()).then(|| crate::tcp_guard::register(peer_id, crate::punch_retry::Os::this()));

    // Transport: TCP + Noise + Yamux
    let tcp_transport = crate::transport::build_tcp_transport_noting(&keypair, own_addrs.clone(), tcp_guard.clone())?;

    // Transport: QUIC (built-in TLS 1.3 + multiplexing, UDP-based)
    let quic_transport = crate::transport::build_quic_transport(&keypair, Some(opts.quic_close.clone()))?;

    // Relay client — returns a (Transport, Behaviour) pair.
    // The Transport MUST be combined with the base transport and kept alive;
    // dropping it panics the relay client behaviour.
    let (relay_transport, relay_client) = relay::client::new(peer_id);

    // The relay transport outputs `relay::client::Connection` which is an
    // AsyncRead+AsyncWrite stream. Upgrade it with Noise+Yamux to get the
    // same `(PeerId, StreamMuxerBox)` output type as the TCP transport.
    let relay_upgraded = relay_transport
        // On a private network a circuit is keyed end to end too, so a relay can't be a way in.
        .and_then(|conn, _| crate::transport::private_network_stream(conn))
        .map_err(|e| e.either(std::io::Error::other, |e| e))
        .upgrade(libp2p::core::upgrade::Version::V1Lazy)
        .authenticate(
            libp2p::noise::Config::new(&keypair).expect("noise config for relay"),
        )
        .multiplex(libp2p::yamux::Config::default())
        .boxed();

    // 3-way transport composition: relay → QUIC → TCP (fallback order).
    // Relay first: handles /p2p-circuit multiaddrs.
    // QUIC second: handles /udp/.../quic-v1 addresses (faster, UDP hole punch).
    // TCP last: fallback for /tcp/ addresses.
    // Errors unwrapped, so a dial error is the transport's own (`transport::addr_failure`).
    // A private network has no QUIC, which can't carry the pre-shared key, unless a peer allowlist
    // guards it (`transport::allow_quic_on_private_network`).
    let no_quic = !crate::transport::quic_enabled();
    let quic_tcp = if no_quic {
        tcp_transport
    } else {
        crate::transport::either_transport(quic_transport, tcp_transport)
    };

    let relay_upgraded = relay_upgraded.map(|(peer_id, muxer), _| (peer_id, StreamMuxerBox::new(muxer))).boxed();
    let combined_transport = crate::transport::either_transport(relay_upgraded, quic_tcp);

    // Kademlia configuration.
    //
    // R-DHT-10: the discovery layer is libp2p Kad (not KRPC), so robustness is
    // ultimately *its* tuning. These knobs were previously on defaults; each is
    // now set explicitly so the behaviour is intentional and survives upstream
    // default changes.
    let mut kad_config = kad::Config::new(
        KAD_PROTOCOL,
    );

    // Query timeout. The iterative-lookup ceiling. Left at 10 s: long enough for a
    // multi-hop cross-continent lookup to converge, short enough that a dead-DHT
    // lookup fails fast. The old "10 s tail dominates latency" problem is mitigated
    // upstream by the early-reply path (maybe_reply_discover) + R-DHT-1 PEX seeding,
    // which return the instant providers are in hand rather than awaiting convergence.
    kad_config.set_query_timeout(Duration::from_secs(10));

    // Replication & query breadth.
    // * replication_factor (K) — replicate each record to the K closest nodes so a
    //   handful of dead/lying nodes can't sink it. Explicit K=20 (libp2p K_VALUE);
    //   on a small network it simply caps at the nodes available.
    // * parallelism (α) + disjoint_query_paths — run α=3 *disjoint* lookup paths
    //   (S/Kademlia). An attacker must capture the key's neighbourhood on ALL three
    //   independent paths to eclipse a lookup, not just one — eclipse/sybil
    //   resistance on top of the cryptographic ed25519 node-ids.
    let k = std::num::NonZeroUsize::new(20).expect("20 > 0");
    let alpha = std::num::NonZeroUsize::new(3).expect("3 > 0");
    kad_config.set_replication_factor(k);
    kad_config.set_parallelism(alpha);
    kad_config.disjoint_query_paths(true);

    // Phase 4 (1 Dec 2026): Kademlia holds no model records (announcements go by gossip, lookups to
    // the bootstraps' registries), so nothing is published, replicated or cached; it is kept for
    // finding peers. (The record settings tuned for the 300 s records went with them.)
    kad_config.set_publication_interval(None);
    kad_config.set_provider_publication_interval(None);
    kad_config.set_replication_interval(None);
    kad_config.set_caching(kad::Caching::Disabled);

    // Active maintenance — periodically re-run bootstrap() to refresh buckets and
    // evict dead nodes (pairs with R-DHT-6's persistent routing table). Explicit
    // 5 min interval.
    kad_config.set_periodic_bootstrap_interval(match SIM_KAD_REFRESH_SECS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => Some(Duration::from_secs(300)),
        u64::MAX => None,
        secs => Some(Duration::from_secs(secs)),
    });

    // D-S3 (write-side record verification): reject poisoned records on the
    // *inbound-PUT* side, not just at read time. Read-side verification
    // (`dht::verify_peer_record` on every discover path) protects THIS node's
    // routing/credit logic, but with Kad's default (unfiltered) inserts we still
    // *store and re-replicate* whatever peers PUT to us — silently amplifying
    // poison across the network. `FilterBoth` stops the auto-store: every inbound
    // PutRecord / AddProvider now surfaces as a `kad::Event::InboundRequest` that
    // the event loop must explicitly accept (see `handle_inbound_kad_request`),
    // which verifies the signed record before calling `store_mut().put(...)`.
    // A forged record is dropped instead of replicated.
    kad_config.set_record_filtering(kad::StoreInserts::FilterBoth);

    // On the public network, no private address enters the routing table by any path (an mDNS dial
    // to a LAN peer included), so none is handed out in a DHT answer. The filter lives in the
    // vendored libp2p-kad, the one place every address passes (review 2026-10-29).
    let bootstraps = opts.bootstrap_peers.iter().map(|(p, _)| *p).collect();
    kad_config.set_address_filter(kad_address_filter(opts.public_network, bootstraps, opts.pinned.clone()));

    let store = kad::store::MemoryStore::new(peer_id);
    let mut kademlia = kad::Behaviour::with_config(peer_id, store, kad_config);

    // Add bootstrap peers to Kademlia routing table: each over the address family it is dialled
    // over (#4, `bootstrap_dial_plan`; the IPv6 one is added if that dial fails). With both, Kademlia's
    // own dials reached a bootstrap over IPv6 as well (27 Nov: 935 of 1,100 nodes held two TCP
    // connections to it, one per family).
    let (seeded, _held) = crate::event_loop::bootstrap_dial_plan(&opts.bootstrap_peers, &Default::default(), crate::event_loop::BOOTSTRAP_PREFER_V6);
    for (peer, addr) in &seeded {
        kademlia.add_address(peer, addr.clone());
    }

    // R-DHT-2 (revised after the 2026-06-15 live test): take EXPLICIT control of
    // Kademlia's mode instead of relying on its automatic mode. Auto-mode promotes
    // to server on *any* confirmed external address — and libp2p confirms the
    // relay `/p2p-circuit` reservation address as external, so a relay-only node
    // would auto-promote into a server reachable only via a relay (a black hole).
    // We instead start as a client and flip to server ONLY when AutoNAT positively
    // confirms a direct, globally-routable address (or a UPnP mapping does) — see
    // the AutoNAT/UPnP handlers in `event_loop`. This decouples "act as a DHT
    // server" (reachability-gated) from "advertise this address" (still done via
    // add_external_address, including the circuit addr, so peers can reach us for
    // *data* over the relay even while we remain a DHT client).
    kademlia.set_mode(Some(kad::Mode::Client));

    // DCUtR (hole punching). With the address book, each hole-punch message's addresses are read from
    // it when the message is built.
    let mut dcutr = match &own_addrs {
        Some(book) => dcutr::Behaviour::with_candidate_source(peer_id, book.clone() as Arc<dyn dcutr::CandidateSource>),
        None => dcutr::Behaviour::new(peer_id),
    };
    // Work item C: with the retried procedure on, the node starts each exchange
    // (`crate::punch_retry`); off, DCUtR starts one at once on each inbound relayed connection.
    dcutr.oh_set_external_start(crate::punch_retry::enabled(&crate::punch::config()));
    // TCP punch order (owner, 21 Dec 2026): the answering side's punch dials are named to the TCP guard,
    // which decides there whether their TCP dial goes at once or after a short wait (`crate::tcp_guard`).
    if let Some(g) = &tcp_guard {
        let g = g.clone();
        dcutr.oh_set_answer_dial_hook(Some(Arc::new(move |_peer, addrs: &[libp2p::Multiaddr]| g.with(|l, now| l.punch_targets(addrs, now)))));
    }

    // AutoNAT (NAT type detection).
    //
    // A3 DCUtR fix: tune the client config so probes fire eagerly enough
    // that the peer reaches a confident Private/Public verdict *before*
    // the first DCUtR hole-punch attempt. Previously ``refresh_interval``
    // Identify (peer metadata exchange).
    let identify = identify::Behaviour::new(identify_config(opts.protocol_version.clone(), keypair.public(), &opts.network_id));

    // mDNS (LAN discovery), unless turned off (`--no-mdns`). Always off on a private network: mDNS
    // announces our peer id and addresses to anyone on the LAN, and a private deployment's members
    // are told where each other are (its bootstraps), so the announcement helps only outsiders.
    let keyed = crate::transport::private_network_key().is_some();
    if keyed && opts.enable_mdns {
        tracing::info!("private network: mDNS (LAN discovery) is off, so the LAN doesn't learn this node's peer id and addresses");
    }
    let mdns = if opts.enable_mdns && !keyed {
        Toggle::from(Some(mdns::tokio::Behaviour::new(mdns::Config::default(), peer_id)?))
    } else {
        Toggle::from(None)
    };

    // R-DHT-11: AutoNAT v2 client (per-address reachability verification) — the
    // only AutoNAT now that v1 is retired. Default config (OsRng, default probe
    // interval). Tests the swarm's external-address candidates against v2 servers
    // and reports per-address verdicts that drive R-DHT-2 promotion, `nat_info`,
    // and UPnP-re-assert suppression. No-op until a v2 server (a bootstrap) is
    // reachable.
    // Probing: at most 3 untested address candidates a minute (the default is 10 every 5 s). Each
    // test makes an AutoNAT server dial us back, and behind NATs that give every connection a new
    // port, new candidates never run out: in a 1,500-node simulation each bootstrap made 32,942
    // dial-backs in ten minutes (22 Nov). A public node is confirmed (and promoted to DHT server)
    // within about a minute instead of seconds.
    let autonat_v2_client = autonat::v2::client::Behaviour::new(
        rand::rngs::OsRng,
        autonat::v2::client::Config::default()
            .with_probe_interval(Duration::from_secs(60))
            .with_max_candidates(3),
    );

    // gRPC proxy (cross-ISP tunneling through relay).
    let grpc_proxy = crate::proxy::proxy_behaviour();
    // C7: registry query — this node asks a bootstrap "who serves model X?"; since phase 4 (1 Dec
    // 2026) it also answers a peer's snapshot query with the provider records it knows
    // (`peer_snapshot`), so it runs both sides.
    let registry_query = crate::registry_proto::registry_behaviour(
        libp2p::request_response::ProtocolSupport::Full,
    );
    // Private swarms: every node asks, and answers members' lookups and (a swarm owner's node)
    // enrollment.
    let swarm_req = crate::swarm_proto::swarm_behaviour(libp2p::request_response::ProtocolSupport::Full);

    // PR-3 (B1) — Gossipsub over a single topic, signed with our Ed25519
    // identity so recipients can verify the message came from a real swarm
    // member rather than a spoofed peer.
    // Small-swarm reliability tuning (B1 follow-up). With only a handful
    // of peers + 3 bootstraps, the default gossipsub mesh targets
    // (D_lo=4, D_hi=12) aren't reachable, so messages get dropped before
    // they cross the mesh. ``flood_publish(true)`` instructs libp2p to
    // send a published message to *every* known peer of the topic, not
    // just the D-sized mesh slice — trading bandwidth for reliability.
    // At v1 message volumes (control-plane events, not activations) this
    // is cheap.
    let gossipsub_config = gossipsub::ConfigBuilder::default()
        .heartbeat_interval(Duration::from_secs(1))
        .validation_mode(gossipsub::ValidationMode::Strict)
        .max_transmit_size(GOSSIP_MAX_TRANSMIT)
        .history_length(GOSSIP_HISTORY)
        .history_gossip(1)
        .duplicate_cache_time(GOSSIP_DUPLICATE_CACHE)
        .flood_publish(true)
        // #7: a message is forwarded once the event loop has looked at it (it reports every one),
        // and only while fresh (`event_loop::gossip_forwardable`).
        .validate_messages()
        // Ensure small meshes still exist; libp2p defaults assume large
        // swarms. The invariant the validator enforces is
        // ``mesh_outbound_min <= mesh_n_low <= mesh_n <= mesh_n_high``
        // — so we must lower ``mesh_outbound_min`` too (default is 2)
        // otherwise a 2-peer topology fails config validation.
        .mesh_outbound_min(1)
        .mesh_n_low(1)
        .mesh_n(3)
        .mesh_n_high(6)
        .build()
        .map_err(|e| format!("gossipsub config: {e}"))?;
    let mut gossipsub = GossipBehaviour::new_with_subscription_filter(
        gossipsub::MessageAuthenticity::Signed(keypair.clone()),
        gossipsub_config,
        None,
        gossip_topic_filter(),
    )
    .map_err(|e| format!("gossipsub behaviour: {e}"))?;

    // Subscribe immediately so we start participating in the mesh as soon
    // as we have connected peers. Subscription is idempotent; publishing
    // works whether or not we're subscribed to the topic.
    let topic = gossipsub::IdentTopic::new(GOSSIPSUB_TOPIC);
    gossipsub
        .subscribe(&topic)
        .map_err(|e| format!("gossipsub subscribe: {e:?}"))?;

    // Ping keepalive — 15 s interval keeps relay circuit TCP mappings
    // alive through aggressive mobile-hotspot NAT. Without this, the
    // 1-3 s inference silence between tokens causes the hotspot to
    // evict the NAT mapping, killing the relay circuit. Each re-dial
    // costs 2-4 s → the dominant factor in the 0.047 TPS cross-ISP
    // benchmark.
    let ping = ping::Behaviour::new(
        ping::Config::new()
            .with_interval(Duration::from_secs(15)),
    );

    // R-DHT-4: UPnP/NAT-PMP. Default behaviour searches for an IGD gateway on
    // first poll and maps each listen port; on success it confirms the mapped
    // external address with the swarm (→ Kad server promotion via R-DHT-2). A
    // peer with no IGD gateway just gets a GatewayNotFound event and is otherwise
    // unaffected.
    let upnp = libp2p::upnp::tokio::Behaviour::default();

    // WS-F F-4: optional peer-relay SERVER. Off unless opted in. When enabled,
    // it enforces the SAME caps + F-6 leech lockout as the Linode bootstraps via
    // the shared LeechTable (returned so the event loop can record cap-outs).
    let (relay_server, peer_relay_leech): (Toggle<relay::Behaviour>, Option<Arc<Mutex<LeechTable>>>) =
        if opts.enable_peer_relay {
            let leech_table = Arc::new(Mutex::new(LeechTable::new()));
            let server = relay::Behaviour::new(peer_id, {
                let mut cfg = relay::Config {
                    // Smaller caps than a bootstrap — a peer-relay is a helpful
                    // bonus, not core infra; keep its resource exposure modest.
                    max_reservations: 64,
                    max_circuits: 128,
                    max_circuits_per_peer: 4,
                    reservation_duration: Duration::from_secs(3600),
                    max_circuit_bytes: PER_CIRCUIT_BUDGET_BYTES,
                    max_circuit_duration: Duration::from_secs(3600),
                    ..Default::default()
                };
                // The bootstrap's limits, not libp2p's defaults (see `relay::PrefixRateLimiter`).
                cfg.reservation_rate_limiters.clear();
                cfg.circuit_src_rate_limiters.clear();
                cfg.reservation_rate_limiters
                    .push(Box::new(LeechRateLimiter::new(leech_table.clone())));
                cfg.circuit_src_rate_limiters
                    .push(Box::new(LeechRateLimiter::new(leech_table.clone())));
                use crate::relay::PrefixRateLimiter as L;
                // Narrowest first (see the bootstrap's config). No holdings caps here: this relay's
                // own small totals (64 reservations, 128 circuits) and its owner's choice to run it bound it.
                for l in [L::reservations_per_peer(), L::reservations_per_v4(), L::reservations_per_64(), L::reservations_per_48()] {
                    cfg.reservation_rate_limiters.push(Box::new(l));
                }
                for l in [L::circuits_per_peer(), L::circuits_per_v4(), L::circuits_per_64(), L::circuits_per_48()] {
                    cfg.circuit_src_rate_limiters.push(Box::new(l));
                }
                cfg
            });
            (Toggle::from(Some(server)), Some(leech_table))
        } else {
            (Toggle::from(None), None)
        };

    let behaviour = OpenHydraBehaviour {
        ip_limits: crate::ip_limits::Behaviour::new(crate::ip_limits::IpLimitsConfig::PEER)
            .with_close_codes(opts.quic_close.clone()),
        fence: crate::fence::Behaviour::new(opts.fence_openhydra.then(crate::fence::Fenced::openhydra)),
        connection_limits: libp2p::connection_limits::Behaviour::new(crate::behaviour::peer_connection_limits()),
        address_book: crate::address_book::Behaviour::new(),
        kademlia,
        relay_client,
        relay_server,
        dcutr: crate::ipv6_announce::V6Announce::new(dcutr),
        autonat_v2_client,
        // Work item F: of this device's IPv6 addresses, identify, mDNS and DCUtR's own list learn only
        // those that may be announced (preferred global ones; temporary ones only with
        // `--ipv6-temporary-only`; all with `--punch-ipv6 off`).
        identify: crate::ipv6_announce::V6Announce::new(identify),
        mdns: crate::ipv6_announce::V6Announce::new(mdns),
        grpc_proxy,
        registry_query,
        swarm_req,
        gossipsub,
        ping,
        upnp,
        push: libp2p_stream::Behaviour::new(),
    };

    // F-N8 (note): a 300 s idle-connection timeout keeps an otherwise-silent
    // connection open for up to 5 min. That is intentional for long inference
    // sessions (a slow completion can idle the proxy stream between chunks), but
    // it sits in tension with prompt dead-peer reaping — ping-failure eviction and
    // the known_peers reaper are what actually detect a dead peer here, not this
    // timeout. Kept at 300 s deliberately; revisit only if idle-conn count grows.
    let swarm_config = SwarmConfig::with_tokio_executor()
        .with_idle_connection_timeout(idle_connection_timeout());

    let combined_transport = if opts.fence_openhydra {
        crate::fence::FenceTransport::new(combined_transport, crate::fence::Fenced::openhydra()).boxed()
    } else {
        combined_transport
    };
    let combined_transport = if opts.no_openhydra_relay_hops {
        crate::fence::NoOpenHydraHopTransport::new(combined_transport).boxed()
    } else {
        combined_transport
    };
    // Work item C's tests only (feature `test-hooks`, never in a release build): the dial-fault hook.
    #[cfg(feature = "test-hooks")]
    let combined_transport = crate::punch_fault::FaultTransport::new(combined_transport, crate::punch_fault::register(peer_id)).boxed();
    let combined_transport = crate::transport::with_setup_timeouts(
        combined_transport,
        crate::transport::OUTBOUND_SETUP_TIMEOUT,
        crate::transport::INBOUND_SETUP_TIMEOUT,
    );
    let mut swarm = Swarm::new(combined_transport, behaviour, peer_id, swarm_config);

    // Listen on configured addresses. F-9 cross-peer half: on a host with no
    // working IPv6, do NOT listen on /ip6/ addresses — otherwise we'd advertise
    // (via identify listen_addrs) v6 addresses we can't actually serve, leading
    // remote peers to waste dial timeouts on our unreachable v6. "Don't
    // advertise what you can't serve" — mirrors the F-9 dial-side gating.
    let ipv6_capable = crate::event_loop::probe_ipv6_capable();
    let ipv6_on = crate::ipv6_announce::switched_on();
    for addr in &opts.listen_addrs {
        // Work item F: an IPv6 loopback listen address is never announced to anyone, so the gate
        // does not need to hold it back (and a test on `::1` runs on a host without IPv6 routes).
        if !ipv6_capable && crate::event_loop::is_ipv6_multiaddr(addr) && !(ipv6_on && is_v6_loopback(addr)) {
            tracing::info!(%addr, "F-9: skipping IPv6 listen addr (no working outbound IPv6)");
            continue;
        }
        if no_quic && addr.iter().any(|p| matches!(p, libp2p::multiaddr::Protocol::QuicV1 | libp2p::multiaddr::Protocol::Quic)) {
            tracing::info!(%addr, "private network: not listening on QUIC (it can't carry the network key; see --private-network-quic)");
            continue;
        }
        if let Err(e) = swarm.listen_on(addr.clone()) {
            // Work item F (P2 F.2.1): an IPv6 listen that fails while the same port is listened on
            // over IPv4 (another program on `[::]:<port>`, IPv6 turned off by policy, a kernel
            // without it) does not stop the node: IPv4 is the floor.
            if ipv6_on && v4_twin_listened(addr, &opts.listen_addrs) {
                let port = listen_port_of(addr).unwrap_or(0);
                tracing::warn!(%addr, error = %e, "IPv6 listen on :{port} failed: {e}; this device is reachable over IPv4 only");
                continue;
            }
            crate::transport::note_taken(addr, &e);
            return Err(e.into());
        }
    }

    Ok((swarm, peer_relay_leech))
}

/// Whether `addr` is an IPv6 loopback address (`/ip6/::1/…`).
fn is_v6_loopback(addr: &Multiaddr) -> bool {
    matches!(addr.iter().next(), Some(libp2p::multiaddr::Protocol::Ip6(ip)) if ip.is_loopback())
}

/// The port of a TCP or QUIC listen address.
fn listen_port_of(addr: &Multiaddr) -> Option<u16> {
    addr.iter().find_map(|p| match p {
        libp2p::multiaddr::Protocol::Tcp(p) | libp2p::multiaddr::Protocol::Udp(p) => Some(p),
        _ => None,
    })
}

/// Whether `addr` is an IPv6 listen address and `all` holds an IPv4 one of the same transport and
/// port (work item F: then a failure to listen on IPv6 is not fatal).
fn v4_twin_listened(addr: &Multiaddr, all: &[Multiaddr]) -> bool {
    use libp2p::multiaddr::Protocol;
    let kind = |a: &Multiaddr| a.iter().skip(1).map(|p| match p {
        Protocol::Tcp(p) => format!("tcp/{p}"),
        Protocol::Udp(p) => format!("udp/{p}"),
        Protocol::QuicV1 => "quic-v1".into(),
        Protocol::Quic => "quic".into(),
        other => other.tag().to_string(),
    }).collect::<Vec<_>>();
    matches!(addr.iter().next(), Some(Protocol::Ip6(_)))
        && all.iter().any(|a| matches!(a.iter().next(), Some(Protocol::Ip4(_))) && kind(a) == kind(addr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ipv6_listen_failure_is_not_fatal_beside_the_same_ipv4_port() {
        let all: Vec<Multiaddr> = ["/ip4/0.0.0.0/tcp/4111", "/ip4/0.0.0.0/udp/4111/quic-v1", "/ip6/::/tcp/4111", "/ip6/::/udp/4111/quic-v1", "/ip6/::/tcp/4200"]
            .iter()
            .map(|a| a.parse().unwrap())
            .collect();
        assert!(v4_twin_listened(&all[2], &all));
        assert!(v4_twin_listened(&all[3], &all));
        assert!(!v4_twin_listened(&all[4], &all), "no IPv4 listen on 4200: fatal as before");
        assert!(!v4_twin_listened(&all[0], &all), "an IPv4 failure stays fatal");
        assert!(!v4_twin_listened(&"/ip6/::/udp/4111/quic-v1".parse().unwrap(), &all[..1]), "TCP only on IPv4: QUIC v6 is fatal as before");
        assert_eq!(listen_port_of(&all[3]), Some(4111));
        assert!(is_v6_loopback(&"/ip6/::1/tcp/1".parse().unwrap()) && !is_v6_loopback(&all[2]));
    }

    /// Work item F (P2 F.2.1): a node whose IPv6 port is taken by another program keeps running over
    /// IPv4, and says so; its IPv4 port taken is still fatal.
    #[tokio::test]
    async fn a_taken_ipv6_port_leaves_the_node_up_on_ipv4() {
        let Ok(holder) = std::net::TcpListener::bind("[::1]:0") else {
            eprintln!("no IPv6 loopback on this host: skipped");
            return;
        };
        let port = holder.local_addr().unwrap().port();
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_err() {
            eprintln!("port {port} is taken on IPv4 too: skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let id = crate::identity::Identity::load_or_create(&dir.path().join("k")).unwrap();
        let opts = SwarmOptions {
            listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{port}").parse().unwrap(), format!("/ip6/::1/tcp/{port}").parse().unwrap()],
            enable_mdns: false,
            ..Default::default()
        };
        let r = build_swarm(&id, opts);
        if crate::ipv6_announce::switched_on() {
            assert!(r.is_ok(), "{:?}", r.err().map(|e| e.to_string()));
        }
        drop(holder);
    }

    #[test]
    fn only_our_gossip_topic_can_be_subscribed_to() {
        use libp2p::gossipsub::TopicSubscriptionFilter;
        let mut f = gossip_topic_filter();
        assert!(f.can_subscribe(&gossipsub::IdentTopic::new(GOSSIPSUB_TOPIC).hash()));
        assert!(!f.can_subscribe(&gossipsub::IdentTopic::new("junk-1").hash()));
        assert!(!f.can_subscribe(&gossipsub::IdentTopic::new("openhydra/swarm/v1/other").hash()));
    }

    #[test]
    fn kademlia_never_takes_a_relay_circuit() {
        let peer: PeerId = "12D3KooWHWC996zfy6r8dDoCzN6ZJkszgzaoRUnvBhCAB4nDn84g".parse().unwrap();
        let relay = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb";
        let circuit: Multiaddr = format!("/ip4/45.79.190.172/udp/4001/quic-v1/p2p/{relay}/p2p-circuit").parse().unwrap();
        let direct: Multiaddr = "/ip4/45.79.190.173/udp/4001/quic-v1".parse().unwrap();
        for public_network in [false, true] {
            let f = kad_address_filter(public_network, Default::default(), Default::default());
            assert!(!f.allows(&peer, &circuit), "public_network={public_network}");
            assert!(f.allows(&peer, &direct), "public_network={public_network}");
            // Not even for a bootstrap.
            let f = kad_address_filter(public_network, [peer].into_iter().collect(), Default::default());
            assert!(!f.allows(&peer, &circuit));
        }
        assert!(is_circuit(&circuit) && !is_circuit(&direct));
    }
}

/// How often identify re-runs on each connection: 10 min, longer than the idle-connection timeout
/// (30 Nov 2026). Identify's default, 5 min, equalled the 300 s timeout, and its stream restarts the
/// idle timer: it came 12 ms before the timer ran out (test, 30 Nov), every 5 min from the
/// connection's start whatever the traffic, so no connection ever stayed idle for 300 s and none
/// closed for being idle (relayed ones included, which held their relay's circuits). Changes to
/// our listen addresses still go to connected peers at once (`with_push_listen_addr_updates`);
/// other changes (external addresses confirmed by AutoNAT or a port mapping, our address as
/// peers observe it) reach existing connections at the next identify, now up to 10 min apart
/// instead of 5 (adversarial review 30 Nov).
pub const IDENTIFY_INTERVAL: Duration = Duration::from_secs(600);

/// The agent's identify configuration (one place, so the test below checks what the swarm uses).
pub fn identify_config(protocol_version: String, public: libp2p::identity::PublicKey, network_id: &str) -> identify::Config {
    identify::Config::new(protocol_version, public)
        // Which network we're on (`net=…`), so a node of another one on the same LAN isn't
        // joined to ours (review 2026-10-29).
        .with_agent_version(format!(
            "openhydra-agent/{} net={} {} {}",
            env!("CARGO_PKG_VERSION"),
            network_id,
            crate::kad_idle::AGENT_TOKEN,
            crate::kad_idle::CODE_TOKEN
        ))
        .with_push_listen_addr_updates(true)
        .with_interval(IDENTIFY_INTERVAL)
        // No address cache: identify would offer every address a peer claims (its loopback, its
        // LAN) to our dials. The admissible ones reach Kademlia, which offers those (L10).
        .with_cache_size(0)
}

/// The swarm's idle-connection timeout: 300 s (see the note where the swarm is built), unless a test
/// set another ([`override_idle_connection_timeout_for_tests`]).
pub fn idle_connection_timeout() -> Duration {
    match IDLE_CONNECTION_TIMEOUT_OVERRIDE_MS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => Duration::from_secs(300),
        ms => Duration::from_millis(ms),
    }
}

static IDLE_CONNECTION_TIMEOUT_OVERRIDE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tests: the idle-connection timeout of every swarm this process builds from now on (30 Nov 2026,
/// network/tests/gossip_relayed_idle.rs: an idle relayed connection closes after it).
#[doc(hidden)]
pub fn override_idle_connection_timeout_for_tests(after: Duration) {
    IDLE_CONNECTION_TIMEOUT_OVERRIDE_MS.store(after.as_millis().max(1) as u64, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
mod identify_interval_tests {
    use super::*;

    #[test]
    fn identify_reruns_less_often_than_a_connection_may_stay_idle() {
        // Otherwise every idle window holds an identify stream, and no connection closes as idle.
        assert!(IDENTIFY_INTERVAL > Duration::from_secs(300) && IDENTIFY_INTERVAL > idle_connection_timeout());
        // And the swarm's identify really uses it (review 30 Nov: the constant alone proved nothing).
        let cfg = identify_config("p".into(), libp2p::identity::Keypair::generate_ed25519().public(), "test");
        assert_eq!(cfg.interval, IDENTIFY_INTERVAL);
        assert!(cfg.push_listen_addr_updates);
    }
}
