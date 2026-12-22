//! Shared data types for the OpenHydra P2P networking layer.
//!
//! The peer-record types (`Announcement`/`PeerEndpoint`-shaped, 40+ fields),
//! serializable to CBOR for Kademlia records and JSON for the introspection API.

use openhydra_protocol::crypto_agility::SigAlg;
use serde::{Deserialize, Serialize};

/// A peer's full announcement record — stored in Kademlia DHT.
///
/// Mirrors `peer/dht_announce.py::Announcement` dataclass.
/// All fields optional except peer_id, model_id, host, port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeerRecord {
    // Required
    pub peer_id: String,
    pub model_id: String,
    pub host: String,
    pub port: u16,

    // Identity
    #[serde(default)]
    pub operator_id: Option<String>,
    #[serde(default)]
    pub region: Option<String>,

    // Load & daemon
    #[serde(default)]
    pub load_pct: f64,
    #[serde(default = "default_daemon_mode")]
    pub daemon_mode: String,

    // Runtime profile
    #[serde(default = "default_runtime_backend")]
    pub runtime_backend: String,
    #[serde(default)]
    pub runtime_target: String,
    /// Signed but unread by older nodes. Since the source-link design (9 Dec 2026, S4) it carries
    /// the model's source link as `source:<link>` ([`crate::source_link`]); a value without that
    /// prefix is never read as a link. Empty when the provider states no source.
    #[serde(default)]
    pub runtime_model_id: String,
    #[serde(default)]
    pub quantization_mode: String,
    #[serde(default)]
    pub quantization_bits: u32,
    #[serde(default)]
    pub runtime_gpu_available: bool,
    #[serde(default)]
    pub runtime_estimated_tokens_per_sec: f64,
    #[serde(default)]
    pub runtime_estimated_memory_mb: u64,

    // protocol.md §4 — canonical model id + capability record (M1.2). All
    // #[serde(default)] so pre-M1.2 records (lacking these keys) still decode.
    // (region / requires_relay / reputation_score / runtime_backend already exist
    // above and cover the spec's region/requires_relay/reputation/backend.)
    #[serde(default)]
    pub canonical_model_id: String,
    #[serde(default)]
    pub context_length: u32,
    #[serde(default)]
    pub max_output_tokens: u32,
    /// Live measured decode throughput (tokens/s), distinct from the static
    /// `runtime_estimated_tokens_per_sec` estimate above.
    #[serde(default)]
    pub throughput_tok_s: f64,
    #[serde(default)]
    pub queue_depth: u32,
    #[serde(default)]
    pub hardware_class: String,

    // Privacy
    #[serde(default)]
    pub privacy_noise_variance: f64,

    // Reputation
    #[serde(default)]
    pub reputation_score: f64,

    // Layer sharding (legacy: signed + carried, but no longer routed on — kept
    // for record signature compatibility with the existing fleet).
    #[serde(default)]
    pub layer_start: u32,
    #[serde(default)]
    pub layer_end: u32,
    #[serde(default)]
    pub total_layers: u32,

    // NAT traversal
    #[serde(default = "default_nat_type")]
    pub nat_type: String,
    #[serde(default)]
    pub requires_relay: bool,
    #[serde(default)]
    pub relay_address: String,

    /// IPv6 address for dual-stack peers (serde default empty).
    #[serde(default)]
    pub host_ipv6: String,

    // Identity keys
    #[serde(default)]
    pub peer_public_key: String,
    /// libp2p PeerId (base58 multihash) — new field for Rust networking.
    #[serde(default)]
    pub libp2p_peer_id: String,
    /// Ed25519 public key hex (from Rust P2PNode identity, Task 6.2).
    #[serde(default)]
    pub public_key: String,
    /// Ed25519 signature hex over canonical record bytes (Task 6.2).
    #[serde(default)]
    pub signature: String,
    /// Signature-algorithm discriminant (PQC0.1 crypto-agility). Bound into the
    /// signed preimage ([`crate::dht::canonical_bytes`]) so it can't be downgraded.
    /// Defaults to Ed25519 (=1) for records lacking the field.
    #[serde(default = "default_sig_alg")]
    pub sig_alg: u8,

    // Timestamp
    #[serde(default)]
    pub updated_unix_ms: u64,
}

fn default_sig_alg() -> u8 {
    SigAlg::Ed25519.to_u8()
}
fn default_daemon_mode() -> String {
    "polite".to_string()
}
fn default_runtime_backend() -> String {
    "toy_cpu".to_string()
}
fn default_nat_type() -> String {
    "unknown".to_string()
}

/// NAT detection result — returned by `P2PNode.nat_status()`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NatInfo {
    pub nat_type: String,
    /// First confirmed external address (backward compat).
    pub external_ip: String,
    /// Confirmed external IPv4 address (empty until classified).
    pub external_ipv4: String,
    /// Confirmed external IPv6 address (empty until classified).
    pub external_ipv6: String,
    pub external_port: u16,
    pub is_public: bool,
}

/// A discovered peer — returned by `P2PNode.discover()`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DiscoveredPeer {
    pub peer_id: String,
    pub libp2p_peer_id: String,
    pub host: String,
    pub host_ipv6: String,
    pub port: u16,
    pub model_id: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub total_layers: u32,
    pub nat_type: String,
    pub requires_relay: bool,
    pub relay_address: String,
    pub runtime_backend: String,
    pub runtime_model_id: String,
    // protocol.md §4 capability fields (M1.2) — surfaced from PeerRecord so the
    // libp2p discover() path is not blind to canonical id / live capacity.
    pub canonical_model_id: String,
    pub context_length: u32,
    pub max_output_tokens: u32,
    pub throughput_tok_s: f64,
    pub queue_depth: u32,
    pub hardware_class: String,
    // Ranking signals (M1.3) — also surfaced from PeerRecord so the router's
    // resolve_and_route can score on load + reputation (RTT via ping is deferred).
    pub load_pct: f64,
    pub reputation_score: f64,
    /// The provider's ed25519 public key (hex), surfaced from `PeerRecord.public_key`
    /// (M2.1). The consumer needs this to address a co-signed receipt at the provider's
    /// identity after a whole-model route; `""` for a legacy peer that announced none.
    pub public_key: String,
    /// The resolved reachable address (direct or via relay).
    pub reachable_address: String,
    /// R-DHT-8 (liveness hint): true when the local node currently has a live
    /// libp2p connection to this provider at discover time. The consumer's
    /// `rank_providers` prefers connected providers so a live peer is tried
    /// before a stale-but-still-advertised one — turning the failover path from
    /// the common case into the exception. `#[serde(default)]` so older records
    /// decode to `false`.
    #[serde(default)]
    pub connected: bool,
    /// M4: when this candidate came from a **private** `.openhydra` card, the swarm (hex group public
    /// key) the provider gates the model on. The consumer presents the credential for THIS swarm and
    /// attaches it only on such private routes. `""` for a public discovery/registry/card candidate.
    #[serde(default)]
    pub swarm_public_key: String,
    /// When this candidate came from a **holder** card (cards-access §2.9), the card's `holder_key`:
    /// the consumer signs a proof for this provider with the card's key, and only on this route.
    /// `""` for every other candidate.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub holder_key: String,
    /// The source link its provider states for the model (model-source-link §4), read from the
    /// record's `runtime_model_id` (`source:` prefix), a group advert's `sources`, or a card. `""`
    /// when none is stated or the kind isn't one this build reads. A statement, never trust.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    /// When the provider made the announcement (or group advert) this candidate comes from, by its
    /// own clock (unix ms); 0 when unknown (a card). A consumer told "closed" by a provider skips it
    /// for that model until a newer announcement arrives (sharing scheduler, stage 1).
    #[serde(default)]
    pub announced_ms: u64,
}

impl PeerRecord {
    /// Serialize to CBOR bytes for Kademlia storage.
    pub fn to_cbor(&self) -> Result<Vec<u8>, ciborium::ser::Error<std::io::Error>> {
        let mut buf = Vec::new();
        ciborium::ser::into_writer(self, &mut buf)?;
        Ok(buf)
    }

    /// Deserialize from CBOR bytes.
    pub fn from_cbor(data: &[u8]) -> Result<Self, ciborium::de::Error<std::io::Error>> {
        ciborium::de::from_reader(data)
    }

    /// Kademlia key for this record: `/openhydra/model/{model_id}/{peer_id}`
    pub fn dht_key(&self) -> Vec<u8> {
        format!("/openhydra/model/{}/{}", self.model_id, self.peer_id)
            .into_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cbor_roundtrip() {
        let record = PeerRecord {
            peer_id: "test-peer".into(),
            model_id: "openhydra-qwen3.5-2b".into(),
            host: "192.168.1.10".into(),
            port: 50051,
            layer_start: 0,
            layer_end: 12,
            total_layers: 24,
            ..Default::default()
        };

        let bytes = record.to_cbor().unwrap();
        let decoded = PeerRecord::from_cbor(&bytes).unwrap();
        assert_eq!(decoded.peer_id, "test-peer");
        assert_eq!(decoded.layer_start, 0);
        assert_eq!(decoded.layer_end, 12);
        assert_eq!(decoded.total_layers, 24);
    }

    #[test]
    fn test_cbor_roundtrip_capability_fields() {
        // protocol.md §4 (M1.2): the new capability fields survive a CBOR round-trip.
        let record = PeerRecord {
            peer_id: "cap-peer".into(),
            model_id: "openhydra-qwen3.5-2b".into(),
            canonical_model_id: "qwen3.5/2b/fp16/5632a1b48425a5ae".into(),
            context_length: 32768,
            max_output_tokens: 4096,
            throughput_tok_s: 13.4,
            queue_depth: 2,
            hardware_class: "nvidia-t4".into(),
            ..Default::default()
        };
        let decoded = PeerRecord::from_cbor(&record.to_cbor().unwrap()).unwrap();
        assert_eq!(decoded.canonical_model_id, "qwen3.5/2b/fp16/5632a1b48425a5ae");
        assert_eq!(decoded.context_length, 32768);
        assert_eq!(decoded.max_output_tokens, 4096);
        assert_eq!(decoded.throughput_tok_s, 13.4);
        assert_eq!(decoded.queue_depth, 2);
        assert_eq!(decoded.hardware_class, "nvidia-t4");
    }

    #[test]
    fn test_cbor_backward_compat_missing_new_fields() {
        // An "old" record (pre-M1.2) lacks the §4 capability keys entirely. With
        // #[serde(default)] it must still decode, defaulting the new fields — so a
        // freshly-upgraded node can still read records announced by older peers.
        use ciborium::value::Value;
        let old = Value::Map(vec![
            (Value::Text("peer_id".into()), Value::Text("old-peer".into())),
            (Value::Text("model_id".into()), Value::Text("m".into())),
            (Value::Text("host".into()), Value::Text("10.0.0.9".into())),
            (Value::Text("port".into()), Value::Integer(50051u16.into())),
        ]);
        let mut buf = Vec::new();
        ciborium::ser::into_writer(&old, &mut buf).unwrap();

        let decoded = PeerRecord::from_cbor(&buf).unwrap();
        assert_eq!(decoded.peer_id, "old-peer");
        assert_eq!(decoded.canonical_model_id, ""); // all §4 fields defaulted
        assert_eq!(decoded.context_length, 0);
        assert_eq!(decoded.max_output_tokens, 0);
        assert_eq!(decoded.throughput_tok_s, 0.0);
        assert_eq!(decoded.queue_depth, 0);
        assert_eq!(decoded.hardware_class, "");
    }

    #[test]
    fn test_json_roundtrip() {
        let json = r#"{
            "peer_id": "mac-a",
            "model_id": "openhydra-qwen3.5-2b",
            "host": "10.0.0.1",
            "port": 50051,
            "layer_start": 0,
            "layer_end": 12,
            "total_layers": 24
        }"#;
        let record: PeerRecord = serde_json::from_str(json).unwrap();
        assert_eq!(record.peer_id, "mac-a");
        assert_eq!(record.nat_type, "unknown"); // default
        // §4 capability fields default to empty/zero when absent from the record.
        assert_eq!(record.canonical_model_id, "");
        assert_eq!(record.context_length, 0);
        assert_eq!(record.hardware_class, "");
    }
}

impl Default for PeerRecord {
    fn default() -> Self {
        Self {
            peer_id: String::new(),
            model_id: String::new(),
            host: String::new(),
            port: 0,
            operator_id: None,
            region: None,
            load_pct: 0.0,
            daemon_mode: "polite".into(),
            runtime_backend: "toy_cpu".into(),
            runtime_target: String::new(),
            runtime_model_id: String::new(),
            quantization_mode: String::new(),
            quantization_bits: 0,
            runtime_gpu_available: false,
            runtime_estimated_tokens_per_sec: 0.0,
            runtime_estimated_memory_mb: 0,
            canonical_model_id: String::new(),
            context_length: 0,
            max_output_tokens: 0,
            throughput_tok_s: 0.0,
            queue_depth: 0,
            hardware_class: String::new(),
            privacy_noise_variance: 0.0,
            reputation_score: 0.0,
            layer_start: 0,
            layer_end: 0,
            total_layers: 0,
            nat_type: "unknown".into(),
            requires_relay: false,
            relay_address: String::new(),
            host_ipv6: String::new(),
            peer_public_key: String::new(),
            libp2p_peer_id: String::new(),
            public_key: String::new(),
            signature: String::new(),
            sig_alg: SigAlg::Ed25519.to_u8(),
            updated_unix_ms: 0,
        }
    }
}

// ── P0 introspection: the status snapshot (desktop app / status endpoint) ──

/// One connected peer's live connection profile — from the event loop's
/// transport-aware `peer_connections` tracking plus the zombie-gating failure streak.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PeerStatus {
    pub peer_id: String,
    /// Remote IPs of our direct connections to it, as observed (empty when only relayed through a
    /// circuit). A connection to one of OpenHydra's relays at its own address is counted as relayed
    /// (`tcp_relay`, `path`) but its address is listed here too.
    #[serde(default)]
    pub direct_ips: Vec<String>,
    pub quic_direct_v4: u32,
    pub quic_direct_v6: u32,
    pub tcp_direct: u32,
    pub tcp_relay: u32,
    /// Consecutive proxy path-failures (#43 zombie gating); 0 = healthy.
    pub failure_streak: u32,
    /// Derived label: `direct` / `relay` / `mixed` (both kinds live).
    pub path: String,
    /// The last ping's round trip to it, in milliseconds (None until one has answered).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<u32>,
    /// Addresses it can be dialled at directly, as this node learned them (none through a relay).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub addrs: Vec<String>,
    /// The relays (peer ids) its relayed connections run through, as this node dialled or accepted
    /// them (the circuit's relay hop): where a computer reached only through a relay sits on the app's
    /// map is its relay's place, never one of its own. Local status only (never sent to a peer).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relayed_via: Vec<String>,
}

/// The public address other computers say they see this node at (libp2p identify's observed
/// address), for the app's map only: what places "you" when no address is confirmed. It is **not**
/// a confirmed or reachable address and is never used as one (AutoNAT alone confirms those); a peer
/// can claim anything, so it is given only when a server (a bootstrap this node uses, or one of
/// OpenHydra's own) reports it, or at least [`OBSERVED_MIN_PEERS`] peers agree on it
/// ([`crate::observed::pick`]). Local status only (never sent to a peer).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservedAddr {
    /// The IP address (no port), global only.
    pub ip: String,
    /// How many of the servers this node is connected to report it.
    pub servers: u32,
    /// How many other connected computers report it.
    pub peers: u32,
}

/// How many peers (no server among them) must agree on an observed address before it is given.
pub const OBSERVED_MIN_PEERS: u32 = 2;

/// One provider record this node knows (PEX-learned / discovered) — the `/status/swarm`
/// row: which peer claims to serve which model.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KnownProvider {
    pub model_id: String,
    pub openhydra_peer_id: String,
    pub libp2p_peer_id: String,
    /// The provider's Ed25519 public key (hex): what this node's standing for it is keyed by.
    #[serde(default)]
    pub public_key: String,
    /// When the provider made the record this node holds (its own clock, unix ms; 0 = not said).
    #[serde(default)]
    pub updated_unix_ms: u64,
    /// The source link the provider's record states for the model (`runtime_model_id` with the
    /// `source:` prefix), when it is one this build reads; `""` otherwise.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
}

/// Cumulative connectivity counters (NAT-traversal outcomes since start).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NetCounters {
    pub dcutr_successes: u64,
    pub dcutr_failures: u64,
    pub reversal_dials: u64,
    pub reversal_successes: u64,
    /// Per-ladder-rung connection successes (F-3), keyed by rung name.
    pub tier_connect_success: std::collections::HashMap<String, u64>,
    /// Gossip load since start (load tests): bytes received, message copies signature-checked,
    /// messages delivered once, duplicates dropped.
    #[serde(default)]
    pub gossip_bytes_in: u64,
    #[serde(default)]
    pub gossip_copies_checked: u64,
    #[serde(default)]
    pub gossip_unique: u64,
    #[serde(default)]
    pub gossip_duplicates: u64,
}

/// Read-only introspection snapshot of the running node — the network half of the
/// agent's `--status-bind` endpoint (P0 of the network-suite plan). Everything here
/// already existed in the event loop's state; this only exposes it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StatusSnapshot {
    pub nat: NatInfo,
    /// AutoNAT currently holds a confidence-latched Private verdict.
    pub autonat_private: bool,
    /// Outbound IPv6 confirmed working at startup (F-9).
    pub ipv6_capable: bool,
    /// Kademlia mode: true = server (reachable, in others' routing tables).
    pub kad_server_mode: bool,
    /// Total entries across our Kademlia k-buckets.
    pub kad_routing_peers: usize,
    /// #42 network generation (bumped on each connectivity rebuild).
    pub network_generation: u64,
    pub listen_addrs: Vec<String>,
    pub external_addrs: Vec<String>,
    /// Active relay-circuit listen addrs (our reservations).
    pub relay_reservations: Vec<String>,
    pub peers: Vec<PeerStatus>,
    /// Distinct model ids seen on the network (PEX/discovery cache).
    pub known_models: Vec<String>,
    pub known_providers: Vec<KnownProvider>,
    pub counters: NetCounters,
    /// Peers subscribed to our gossip topic, and those of them in our gossip mesh (we forward
    /// to and receive forwards from mesh peers only), as libp2p ids.
    #[serde(default)]
    pub gossip_topic_peers: Vec<String>,
    #[serde(default)]
    pub gossip_mesh_peers: Vec<String>,
    /// Models that just left the network — their last provider withdrew them, or the bootstraps
    /// report it gone — and that no known provider serves: a browse list drops these at once
    /// instead of keeping them on its sticky timer.
    #[serde(default)]
    pub recently_withdrawn: Vec<String>,
    /// Phase 2b: whether this consumer is idle (connections closed) and the model list it pulled.
    #[serde(default)]
    pub on_demand: OnDemandStatus,
    /// Fix plan I: every bootstrap this node is configured with (peer ids), so a restore can ask each
    /// on its own.
    #[serde(default)]
    pub bootstrap_ids: Vec<String>,
    /// Phase 3: the bootstrap this node holds (the nearest), when it has two or more.
    #[serde(default)]
    pub home_bootstrap: Option<String>,
    /// Phase 3: bootstraps passed over for now (full, or not dialled).
    #[serde(default)]
    pub avoided_bootstraps: Vec<String>,
    /// This machine's clock minus its bootstrap's, at the last registry reply (none: not compared).
    #[serde(default)]
    pub clock_skew_ms: Option<i64>,
    /// `unknown`, `ok`, `warn` (over 2 min off) or `error` (over 5 min off: provider records this
    /// node and others exchange are refused). For the app's banner.
    #[serde(default)]
    pub clock_skew_state: String,
    /// Phase 4: models only unconfirmed provider records name (learnt from a peer's snapshot when
    /// no bootstrap answered; confirmed once this node reaches the provider).
    #[serde(default)]
    pub unconfirmed_models: Vec<String>,
    /// OpenHydra's own servers (peer ids: the built-in bootstraps and relays, and the signed list's)
    /// while this node is on the public network; empty in a private deployment, which never uses
    /// them. The app counts them as infrastructure, never as peers.
    #[serde(default)]
    pub openhydra_servers: Vec<String>,
    /// The address others see this node at, for the app's map only (see [`ObservedAddr`]); none
    /// when no server reports one and too few peers agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_addr: Option<ObservedAddr>,
    /// Hole punches (hole-punch plan, work item G, 20 Dec 2026): the addresses this node would offer
    /// in one now, each peer's last punch as this side saw it, counters by transport and reason, and
    /// the work items' switches. Bounded; peer ids and addresses only. Local status only (never sent
    /// to a peer): the app keeps peers' addresses out of its screens (exported log file only).
    #[serde(default)]
    pub punch: crate::punch::PunchStatus,
}

/// Phase 2b's part of the status snapshot (`on_demand`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OnDemandStatus {
    /// `ondemand` or `held`.
    pub mode: String,
    /// Connections closed until the node is used again.
    pub idle: bool,
    /// Models in the pulled catalogue (0 when none is current).
    pub catalogue_models: usize,
    /// Seconds since the catalogue was last pulled, if ever.
    pub catalogue_age_s: Option<u64>,
    /// A bootstrap has served the catalogue (so the node may go idle).
    pub catalogue_supported: bool,
}
