// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! A tidy, synchronous Rust handle over the swarm — the API the `agent` crate drives.
//!
//! Wraps `start_node` + a `SwarmCommand` channel + the inbound `SharedProxyQueue`
//! so a Rust caller gets
//! `announce` / `discover` / `poll_inbound` / `respond` / `push` without touching tokio
//! channels. All methods are blocking and must be called from outside a tokio runtime
//! (a plain thread), like the agent's provider loop.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;

use crate::event_loop::{SharedProxyQueue, SwarmCommand};
use crate::identity::Identity;
use crate::node::{send_and_wait, start_node, NodeConfig};
use crate::types::{DiscoveredPeer, PeerRecord, StatusSnapshot};

/// A lightweight, cloneable handle that can ONLY read the node's status snapshot —
/// safe to hand to a background thread (the agent's `--status-bind` HTTP server)
/// without moving the full [`NetworkHandle`] out of its owning role.
#[derive(Clone)]
pub struct StatusClient {
    cmd_tx: mpsc::Sender<SwarmCommand>,
}

/// How long a status read waits at most ([`StatusClient::status`], [`NetworkHandle::status`]): the
/// loop answers at once when it runs; past this the node is taken for stopped or stuck.
pub const STATUS_TIMEOUT: Duration = Duration::from_secs(5);

impl StatusClient {
    /// One read-only snapshot of the node's live network state, within [`STATUS_TIMEOUT`].
    pub fn status(&self) -> Result<StatusSnapshot, String> {
        self.status_with_timeout(STATUS_TIMEOUT)
    }

    /// The same, waiting `within` at most.
    pub fn status_with_timeout(&self, within: Duration) -> Result<StatusSnapshot, String> {
        crate::node::send_and_wait_within(&self.cmd_tx, |reply| SwarmCommand::Status { reply }, within)
    }
}

/// A cloneable handle for private swarms' blobs (2 Dec 2026): the agent's swarm loop puts and gets
/// them from its own thread.
#[derive(Clone)]
pub struct SwarmClient {
    cmd_tx: mpsc::Sender<SwarmCommand>,
}

impl SwarmClient {
    /// Leave a sealed blob on a bootstrap (the first in hold order that keeps it). Returns the
    /// verdict ("ok", or why it wasn't kept); an error when no bootstrap could take it.
    pub fn put(&self, blob: crate::swarm_blob::SealedBlob) -> Result<String, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmPut { blob, reply })?
    }

    /// Send an enrollment message to a swarm owner's node (its peer id and addresses, from an invite).
    pub fn enroll(&self, owner_peer_id: &str, addrs: &[String], wire: crate::swarm_enroll::EnrollWire) -> Result<crate::swarm_enroll::EnrollReply, String> {
        let peer: libp2p::PeerId = owner_peer_id.parse().map_err(|e| format!("owner peer id: {e}"))?;
        let addrs = addrs.iter().filter_map(|a| a.parse().ok()).collect();
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::EnrollSend { peer, addrs, wire, reply })?
    }

    /// Fix plan A: where this node can be reached now ([`crate::swarm_enroll::reach_addrs`]), for its
    /// owner locator.
    pub fn reach_addrs(&self, include_lan: bool) -> Result<Vec<String>, String> {
        let s: crate::types::StatusSnapshot = send_and_wait(&self.cmd_tx, |reply| SwarmCommand::Status { reply })?;
        Ok(crate::swarm_enroll::reach_addrs(&s.external_addrs, &s.relay_reservations, &s.listen_addrs, include_lan))
    }

    /// Phase 3 (7 Dec 2026): where a swarm provider says it is now (its signed locator, already
    /// checked: see `verify_provider_locator`), kept for this node's own dials to it by peer id and
    /// never handed out. Addresses that don't parse, or that aren't through a relay this node trusts
    /// or on a global IP, are dropped. Returns how many were kept.
    ///
    /// Kept for the longest a provider locator lives (an hour); [`Self::provider_addrs_until`] gives
    /// the locator's own end. Either replaces the addresses the provider's previous locator gave.
    pub fn provider_addrs(&self, provider_peer_id: &str, addrs: &[String]) -> Result<usize, String> {
        self.provider_addrs_inner(provider_peer_id, addrs, None)
    }

    /// As [`Self::provider_addrs`], kept until the locator's `expires_at_ms` (unix ms; an hour on at
    /// most) and dropped then (review 7 Dec, C2).
    pub fn provider_addrs_until(&self, provider_peer_id: &str, addrs: &[String], expires_at_ms: u64) -> Result<usize, String> {
        self.provider_addrs_inner(provider_peer_id, addrs, Some(expires_at_ms))
    }

    fn provider_addrs_inner(&self, provider_peer_id: &str, addrs: &[String], expires_at_ms: Option<u64>) -> Result<usize, String> {
        let peer: libp2p::PeerId = provider_peer_id.parse().map_err(|e| format!("provider peer id: {e}"))?;
        let addrs = addrs.iter().filter_map(|a| a.parse().ok()).collect();
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmProviderAddrs { peer, addrs, expires_at_ms, reply })
    }

    /// Review 7 Dec (C2): `provider_peer_id` is no longer a provider of any swarm this node is in:
    /// the addresses its locators gave are dropped (those learned another way stay).
    pub fn provider_gone(&self, provider_peer_id: &str) -> Result<(), String> {
        let peer: libp2p::PeerId = provider_peer_id.parse().map_err(|e| format!("provider peer id: {e}"))?;
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmProviderGone { peer, reply })
    }

    /// Fix plan I: the swarm blobs under `tags` from each bootstrap on its own, and from each of
    /// `peers`: one answer per source that answered (its peer id and blobs), so a caller can tell how
    /// many independent sources agree.
    pub fn get_from_each(&self, tags: Vec<String>, peers: Vec<String>) -> Result<Vec<(String, Vec<crate::swarm_blob::SealedBlob>)>, String> {
        let s: crate::types::StatusSnapshot = send_and_wait(&self.cmd_tx, |reply| SwarmCommand::Status { reply })?;
        let mut sources: Vec<String> = s.bootstrap_ids;
        for p in peers {
            if !sources.contains(&p) {
                sources.push(p);
            }
        }
        let mut out = Vec::new();
        for src in sources {
            if let Ok(b) = self.get_from_peers(tags.clone(), Vec::new(), vec![src.clone()]) {
                out.push((src, b));
            }
        }
        Ok(out)
    }

    /// Fix plan I (D5): the sealed blobs filed under `tags` on `peer`, waiting `within` at most (a
    /// member asked during a restore: one offline must not hold it up). Not connected to it, it is
    /// also tried through each connected bootstrap's relay. An error when it didn't answer in time.
    pub fn get_from_peer_within(&self, tags: Vec<String>, peer: &str, within: std::time::Duration) -> Result<Vec<crate::swarm_blob::SealedBlob>, String> {
        let p = peer.parse().map_err(|_| format!("not a peer id: {peer}"))?;
        let lookup = crate::event_loop::SwarmLookup { tags, uploaders: Vec::new(), from: crate::event_loop::SwarmSource::PeerViaRelays(p), wake: false };
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.cmd_tx.blocking_send(SwarmCommand::SwarmGet { lookup, reply: tx }).map_err(|_| "swarm event loop not running".to_string())?;
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done_tx.send(rx.blocking_recv());
        });
        match done_rx.recv_timeout(within) {
            Ok(Ok(r)) => r,
            Ok(Err(_)) => Err("swarm dropped reply channel".into()),
            Err(_) => Err("no answer in time".into()),
        }
    }

    /// Whether the node is idle (on-demand, asleep) now.
    pub fn idle(&self) -> Result<bool, String> {
        let s: crate::types::StatusSnapshot = send_and_wait(&self.cmd_tx, |reply| SwarmCommand::Status { reply })?;
        Ok(s.on_demand.idle)
    }

    /// Fix plan A: hold `relays` reservations (0: none) so this node's private swarms can reach it,
    /// staying connected while it does. Set while the node runs, as its swarms change.
    pub fn set_swarm_reach(&self, relays: usize) -> Result<(), String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SetSwarmReach { relays, reply })
    }

    /// The sealed blobs filed under `tags` (from `uploaders` only, when not empty) on the first
    /// bootstrap that answers. An error when none did: never "no blobs".
    pub fn get_from_bootstraps(&self, tags: Vec<String>, uploaders: Vec<String>) -> Result<Vec<crate::swarm_blob::SealedBlob>, String> {
        let lookup = crate::event_loop::SwarmLookup { tags, uploaders, from: crate::event_loop::SwarmSource::Bootstraps, wake: false };
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmGet { lookup, reply })?
    }

    /// Fix plan G: the same, waking an idle node for it, and waiting `within` at most (a swarm model
    /// asked for now, its list stale). An error when nobody answered in time.
    pub fn get_now(&self, tags: Vec<String>, within: std::time::Duration) -> Result<Vec<crate::swarm_blob::SealedBlob>, String> {
        let lookup = crate::event_loop::SwarmLookup { tags, uploaders: Vec::new(), from: crate::event_loop::SwarmSource::Bootstraps, wake: true };
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.cmd_tx.blocking_send(SwarmCommand::SwarmGet { lookup, reply: tx }).map_err(|_| "swarm event loop not running".to_string())?;
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = done_tx.send(rx.blocking_recv());
        });
        match done_rx.recv_timeout(within) {
            Ok(Ok(r)) => r,
            Ok(Err(_)) => Err("swarm dropped reply channel".into()),
            Err(_) => Err("no answer in time".into()),
        }
    }

    /// Fix plan G: read these swarm tags at each catalogue pull (an idle gateway's light touch: no
    /// waking); [`Self::watched`] takes the newest answer.
    pub fn watch(&self, tags: Vec<String>) -> Result<(), String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmWatch { tags, reply })
    }

    /// The newest answer for the watched tags since last taken (when, unix ms, and the blobs).
    pub fn watched(&self) -> Result<Option<(u64, Vec<crate::swarm_blob::SealedBlob>)>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmWatched { reply })
    }

    /// The same from members (peer ids; ones that don't parse are skipped; at most
    /// [`crate::event_loop::SWARM_FALLBACK_PEERS`], asked at once). An error when none answered.
    pub fn get_from_peers(&self, tags: Vec<String>, uploaders: Vec<String>, peers: Vec<String>) -> Result<Vec<crate::swarm_blob::SealedBlob>, String> {
        let peers = peers.iter().filter_map(|p| p.parse().ok()).collect();
        let lookup = crate::event_loop::SwarmLookup { tags, uploaders, from: crate::event_loop::SwarmSource::Peers(peers), wake: false };
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmGet { lookup, reply })?
    }
}

/// Inbound enrollment messages for the agent to answer (online enrollment, 2 Dec 2026): taken
/// from the node once ([`NetworkHandle::enable_enroll`]).
#[derive(Clone)]
pub struct EnrollInbox {
    shared: Arc<crate::event_loop::EnrollInboxShared>,
    cmd_tx: mpsc::Sender<SwarmCommand>,
}

impl EnrollInbox {
    /// The next message, waiting up to `timeout`.
    pub fn poll(&self, timeout: Duration) -> Option<crate::swarm_enroll::InboundEnroll> {
        let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() {
            q = self.shared.ready.wait_timeout(q, timeout).unwrap_or_else(|e| e.into_inner()).0;
        }
        q.pop_front()
    }

    /// Answer `token` (waits for room on the command channel: a dropped answer would leave the
    /// asker without one, review 2 Dec).
    pub fn respond(&self, token: u64, reply: crate::swarm_enroll::EnrollReply) {
        let _ = self.cmd_tx.blocking_send(SwarmCommand::EnrollRespond { token, reply });
    }
}

/// A cloneable handle for the two actions a local operator may trigger through the agent's status
/// endpoint (phase 2b): re-announce now, and read the model list now. Separate from the read-only
/// [`StatusClient`].
#[derive(Clone)]
pub struct ControlClient {
    cmd_tx: mpsc::Sender<SwarmCommand>,
    net_generation: Arc<std::sync::atomic::AtomicU64>,
}

impl ControlClient {
    /// Re-announce this node's models now: the provider's run loop re-announces when the network
    /// generation moves.
    pub fn announce_now(&self) {
        self.net_generation.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Read the model list from a bootstrap now; how many models it has.
    pub fn refresh_models(&self) -> Result<usize, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::RefreshModels { reply })?
    }

    /// Close every connection with `peer` (a base58 peer id) now; whether there was one. Either
    /// side may connect again: to keep a peer out, block it ([`crate::fence::block_peer`]).
    pub fn disconnect(&self, peer: &str) -> Result<bool, String> {
        let peer: libp2p::PeerId = peer.parse().map_err(|_| "not a peer id".to_string())?;
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::DisconnectPeer { peer, reply })
    }
}

/// A cloneable handle that can only stop the node: it tells the network it is leaving (#19).
#[derive(Clone)]
pub struct DepartureHandle {
    cmd_tx: mpsc::Sender<SwarmCommand>,
}

impl DepartureHandle {
    /// Publish this node's departure (`PEER_DEPARTED`), so peers drop it at once instead of when
    /// its records time out, and stop the swarm. Blocks until it has gone out (under a second), or
    /// `timeout`. Call it from outside a tokio runtime, as the handle's other methods.
    pub fn depart(&self, timeout: Duration) -> Result<(), String> {
        let cmd_tx = self.cmd_tx.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        // Queued even behind a full command channel (a busy node), within the timeout (review
        // 19 Nov: `try_send` skipped the departure exactly when the node was busiest).
        std::thread::spawn(move || {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let done = cmd_tx.blocking_send(SwarmCommand::Shutdown { reply: tx }).is_ok() && rx.blocking_recv().is_ok();
            let _ = done_tx.send(done);
        });
        match done_rx.recv_timeout(timeout) {
            Ok(true) => Ok(()),
            Ok(false) => Err("swarm not running".into()),
            Err(_) => Err("departure not confirmed in time".into()),
        }
    }
}

/// A running swarm node, driven synchronously.
pub struct NetworkHandle {
    cmd_tx: mpsc::Sender<SwarmCommand>,
    proxy_queue: Arc<SharedProxyQueue>,
    _thread: std::thread::JoinHandle<()>,
    libp2p_peer_id: String,
    openhydra_peer_id: String,
    public_key_hex: String,
    /// The node's ed25519 identity keypair — used to sign receipts. **Never exported**
    /// (the agent signs via [`sign`](NetworkHandle::sign); only signatures cross out).
    keypair: libp2p::identity::Keypair,
    /// #42: bumped by the event loop on every `rebootstrap()` (network change).
    /// The provider run-loop reads it each poll iteration and re-announces its
    /// DHT record the moment it changes, so a roam/wake refreshes the record's
    /// relay addresses under the *same* pinned PeerId without waiting out the
    /// periodic re-announce interval.
    net_generation: Arc<std::sync::atomic::AtomicU64>,
    /// The latest ping round trip to each peer, recorded by the event loop.
    peer_rtts: Arc<crate::rtt::PeerRtts>,
    /// Peers dialled on pinned addresses ([`crate::pinned`]).
    pinned: crate::pinned::PinnedPeers,
    /// The node is on OpenHydra's public network, not a private deployment.
    public_network: bool,
    /// Push streams (#4, [`crate::push`]).
    push: Arc<crate::push::PushStreams>,
}

impl NetworkHandle {
    /// Load (or create) the identity, start the swarm, and cache the node's ids.
    pub fn start(config: NodeConfig) -> Result<Self, String> {
        let identity =
            Identity::load_or_create(&config.identity_path).map_err(|e| format!("identity: {e}"))?;
        let libp2p_peer_id = identity.libp2p_peer_id.to_string();
        let openhydra_peer_id = identity.openhydra_peer_id.clone();
        let public_key_hex = {
            let pk = identity
                .keypair
                .public()
                .try_into_ed25519()
                .map_err(|e| format!("identity not ed25519: {e}"))?;
            hex::encode(pk.to_bytes())
        };
        let keypair = identity.keypair.clone();
        let (cmd_tx, proxy_queue, thread, net_generation, peer_rtts, pinned, public_network, push) = start_node(&config)?;
        Ok(Self {
            cmd_tx,
            proxy_queue,
            _thread: thread,
            libp2p_peer_id,
            openhydra_peer_id,
            public_key_hex,
            keypair,
            net_generation,
            peer_rtts,
            pinned,
            public_network,
            push,
        })
    }

    /// The latest ping round trip to `libp2p_peer_id` (base58), if this node pinged it in the last
    /// five minutes and is still connected to it (only connected peers are pinged, and a peer's
    /// round trip is dropped when its last connection closes).
    pub fn peer_rtt(&self, libp2p_peer_id: &str) -> Option<std::time::Duration> {
        self.peer_rtts.get(libp2p_peer_id)
    }

    /// How requests to `libp2p_peer_id` travel now: `direct`, `relayed`, or `None` when not connected
    /// (or the event loop didn't say within `within`).
    pub fn peer_path(&self, libp2p_peer_id: &str, within: Duration) -> Option<&'static str> {
        let peer = libp2p_peer_id.to_string();
        crate::node::send_and_wait_within(&self.cmd_tx, |reply| SwarmCommand::PeerPath { peer, reply }, within).ok().flatten()
    }

    /// #42: the current network generation. The event loop bumps this each time
    /// it rebuilds connectivity after a network change (roam / wake / interface
    /// up-down). A provider polls it and re-announces its models whenever the
    /// value advances — refreshing the DHT record's relay addresses under the
    /// same PeerId. A consumer can ignore it. Cheap (a relaxed atomic load).
    pub fn network_generation(&self) -> u64 {
        self.net_generation.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Sign `data` with the node's identity key (RFC-8032 ed25519, 64 bytes). The key
    /// never leaves the handle — used for co-signing receipts.
    pub fn sign(&self, data: &[u8]) -> Result<Vec<u8>, String> {
        self.keypair.sign(data).map_err(|e| format!("sign: {e}"))
    }

    /// The node's raw 32-byte ed25519 public key (for receipt payloads).
    pub fn public_key_bytes(&self) -> Result<Vec<u8>, String> {
        let pk = self
            .keypair
            .public()
            .try_into_ed25519()
            .map_err(|e| format!("identity not ed25519: {e}"))?;
        Ok(pk.to_bytes().to_vec())
    }

    /// Derive the libp2p PeerId string for a raw 32-byte ed25519 public key. Lets the
    /// provider key per-peer state (M2.3 credit) by the same libp2p id a consumer
    /// announces (its `reply_to`), given only the ed25519 pubkey carried in a co-signed
    /// receipt. (Stateless — takes `&self` only to sit alongside the other identity helpers.)
    pub fn peer_id_from_ed25519_pubkey(&self, pubkey: &[u8]) -> Result<String, String> {
        let ed = libp2p::identity::ed25519::PublicKey::try_from_bytes(pubkey)
            .map_err(|e| format!("bad ed25519 pubkey: {e}"))?;
        let pk = libp2p::identity::PublicKey::from(ed);
        Ok(libp2p::PeerId::from_public_key(&pk).to_string())
    }

    /// The raw 32-byte ed25519 public key a libp2p PeerId string embeds (the inverse of
    /// [`Self::peer_id_from_ed25519_pubkey`]). Ed25519 peer ids inline their key, so the
    /// authenticated sender of a request names the key its receipts are signed with.
    pub fn ed25519_pubkey_from_peer_id(&self, peer_id: &str) -> Result<[u8; 32], String> {
        ed25519_pubkey_of_peer(peer_id)
    }

    /// libp2p PeerId (the `proxy_forward` dial target / `reply_to` for serve requests).
    pub fn libp2p_peer_id(&self) -> &str {
        &self.libp2p_peer_id
    }
    /// OpenHydra peer id (the reputation / record key).
    pub fn openhydra_peer_id(&self) -> &str {
        &self.openhydra_peer_id
    }
    /// Hex-encoded 32-byte ed25519 public key (for `PeerRecord.public_key` / receipts).
    pub fn public_key_hex(&self) -> &str {
        &self.public_key_hex
    }

    /// P0 introspection: one read-only snapshot of the node's live network state.
    pub fn status(&self) -> Result<StatusSnapshot, String> {
        self.status_with_timeout(STATUS_TIMEOUT)
    }

    /// [`Self::status`], waiting `within` at most.
    pub fn status_with_timeout(&self, within: Duration) -> Result<StatusSnapshot, String> {
        crate::node::send_and_wait_within(&self.cmd_tx, |reply| SwarmCommand::Status { reply }, within)
    }

    /// A cloneable read-only status handle for a background thread (the agent's
    /// `--status-bind` server) — see [`StatusClient`].
    pub fn status_client(&self) -> StatusClient {
        StatusClient { cmd_tx: self.cmd_tx.clone() }
    }

    /// The handle the status endpoint's control actions use ([`ControlClient`]).
    /// Take swarm enrollment messages from now on (an owner's node; others refuse them).
    pub fn enable_enroll(&self) -> Result<EnrollInbox, String> {
        let shared: Arc<crate::event_loop::EnrollInboxShared> = Arc::default();
        let s = Arc::clone(&shared);
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::EnableEnroll { inbox: s, reply })?;
        Ok(EnrollInbox { shared, cmd_tx: self.cmd_tx.clone() })
    }

    pub fn swarm_client(&self) -> SwarmClient {
        SwarmClient { cmd_tx: self.cmd_tx.clone() }
    }

    pub fn control_client(&self) -> ControlClient {
        ControlClient { cmd_tx: self.cmd_tx.clone(), net_generation: Arc::clone(&self.net_generation) }
    }

    /// Publish a peer record to the Kademlia DHT.
    pub fn announce(&self, record: PeerRecord) -> Result<(), String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::Announce { record, reply })?
    }

    /// Publish raw bytes on the gossip topic, as they are (load and abuse tests: the bytes needn't
    /// be a valid OpenHydra message).
    pub fn publish_raw(&self, payload: Vec<u8>) -> Result<(), String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::PublishEvent { payload, reply })?
    }

    /// M6: publish a `MODEL_WITHDRAWN` tombstone so consumers evict this node's `model_id`
    /// entry immediately (the operator un-shared it) instead of waiting out the discover-record
    /// TTL. Best-effort — a no-mesh publish is reported as `Ok` (the model still expires on the
    /// old TTL), so a benign early call never trips the provider's re-announce error path.
    pub fn withdraw_model(&self, model_id: impl Into<String>) -> Result<(), String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::WithdrawModel {
            model_id: model_id.into(),
            reply,
        })?
    }

    /// Discover providers serving `model_id` (empty on an empty DHT).
    pub fn discover(&self, model_id: impl Into<String>) -> Result<Vec<DiscoveredPeer>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::Discover {
            model_id: model_id.into(),
            reply,
        })?
    }

    /// C11: drop `model_id` from the discover cache so the next [`discover`](Self::discover)
    /// asks the bootstrap's registry afresh. The consumer calls this after every candidate from
    /// a (possibly cached) discovery failed, then retries discover once. Best-effort: an error
    /// here (event loop gone) just means the retry falls back to whatever discover returns.
    pub fn invalidate_discover(&self, model_id: impl Into<String>) -> Result<(), String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::InvalidateDiscover {
            model_id: model_id.into(),
            reply,
        })
    }

    /// C7: ask a connected bootstrap's provider registry (the home first) "who serves `model_id`?".
    /// Since phase 4 the lookup [`discover`](Self::discover) makes too. Returned records are already re-verified + made dialable; an empty
    /// `Vec` means "no connected bootstrap / registry had nothing" (not an error to escalate).
    pub fn query_registry(&self, model_id: impl Into<String>) -> Result<Vec<DiscoveredPeer>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::QueryRegistry {
            model_id: model_id.into(),
            reply,
        })?
    }

    /// Private swarms (2 Dec 2026): leave a sealed blob on a bootstrap. Returns the verdict ("ok",
    /// or why it wasn't kept); an error when no bootstrap could take it.
    pub fn swarm_put(&self, blob: crate::swarm_blob::SealedBlob) -> Result<String, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmPut { blob, reply })?
    }

    /// The sealed blobs of `lookup` ([`crate::event_loop::SwarmLookup`]).
    pub fn swarm_get(&self, lookup: crate::event_loop::SwarmLookup) -> Result<Vec<crate::swarm_blob::SealedBlob>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::SwarmGet { lookup, reply })?
    }

    /// Phase 2b: read the model list from a bootstrap now (`openhydra-agent refresh`, the app's
    /// Refresh button). Returns how many models it has.
    pub fn refresh_models(&self) -> Result<usize, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::RefreshModels { reply })?
    }

    /// Tests only: make the node act as on a network change (an interface address came or went),
    /// which a test on loopback can't cause. Not for production use.
    #[doc(hidden)]
    pub fn simulate_network_change_for_tests(&self) -> Result<(), String> {
        self.cmd_tx.try_send(SwarmCommand::SimulateNetworkChange).map_err(|e| e.to_string())
    }

    /// Tests only: ask the peer `peer_id` at `addr` for a snapshot of the provider records it knows,
    /// as a node does when no bootstrap gives it the model list (phase 4). Not for production use.
    #[doc(hidden)]
    pub fn snapshot_from_for_tests(&self, peer_id: &str, addr: &str) -> Result<(), String> {
        let peer = peer_id.parse().map_err(|e| format!("{e}"))?;
        let addr = addr.parse().map_err(|e| format!("{e}"))?;
        self.cmd_tx.try_send(SwarmCommand::SnapshotFrom { peer, addr }).map_err(|e| e.to_string())
    }

    /// Tests only: connect to the peer `peer_id` at `addr`. Not for production use.
    #[doc(hidden)]
    pub fn dial_for_tests(&self, peer_id: &str, addr: &str) -> Result<(), String> {
        let peer = peer_id.parse().map_err(|e| format!("{e}"))?;
        let addr = addr.parse().map_err(|e| format!("{e}"))?;
        self.cmd_tx.try_send(SwarmCommand::DialForTests { peer, addr }).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`: this crate's own tests only, never a release
    /// build): offer `addr` in hole punches from now on, as if a peer had reported seeing this node
    /// there: into DCUtR's own candidate list (used with the address book off) and into the address
    /// book as a bootstrap's report from the listening socket, on a test connection that stays open.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inject_punch_candidate_for_tests(&self, addr: &str) -> Result<(), String> {
        let addr = addr.parse().map_err(|e| format!("{e}"))?;
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::Candidate(addr))).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`): `addr` reported to the verified address book (work
    /// item A) by an observer of `kind` from `socket`, on a test connection of its own that stays open
    /// until [`NetworkHandle::close_punch_candidate_for_tests`]. (`inject_punch_candidate_for_tests`
    /// is this with a bootstrap's report from the listening socket on `addr`'s port.)
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn inject_punch_candidate_from_for_tests(&self, addr: &str, kind: crate::own_addrs::ObserverKind, socket: crate::own_addrs::Socket) -> Result<(), String> {
        let addr = addr.parse().map_err(|e| format!("{e}"))?;
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::CandidateFrom { addr, kind, socket })).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`): close the test connections that reported `addr`
    /// (its lifetime in the address book runs from now).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn close_punch_candidate_for_tests(&self, addr: &str) -> Result<(), String> {
        let addr = addr.parse().map_err(|e| format!("{e}"))?;
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::CloseCandidate(addr))).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`): ask for a fresh QUIC address now (work item B's
    /// observation dial, under its rules and limits), as work item C's procedure does before a round.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn want_fresh_quic_for_tests(&self) -> Result<(), String> {
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::FreshQuic)).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`): close this node's direct QUIC v4 connections other
    /// than observation dials (work item B's tests: another open one can hold a confirmed address).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn close_quic_v4_connections_for_tests(&self) -> Result<(), String> {
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::CloseQuicV4)).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`, work item E's tests): from now on, `bootstrap`'s
    /// identify reports of this node's address carry `port` instead, before the address book and the
    /// router kind see them (a router that gives that destination its own outside port, on loopback).
    #[cfg(feature = "test-hooks")]
    pub fn rewrite_bootstrap_observation_for_tests(&self, bootstrap: libp2p::PeerId, port: u16) -> Result<(), String> {
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::RouterRewrite { bootstrap, port })).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`, work item C's tests; P3's dial-fault hook): every
    /// direct dial to `peer` (with `None`: to every peer a relayed connection comes with from now on)
    /// fails at once with `kind`, until `punches` punch outcomes with it were recorded.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn fail_punch_dials_for_tests(&self, peer: Option<libp2p::PeerId>, punches: u32, kind: crate::punch_fault::FaultKind) -> Result<(), String> {
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::DialFault { peer, punches, kind })).map_err(|e| e.to_string())
    }

    /// Hole-punch test hook (feature `test-hooks`): the clock the punch records are stamped with, and
    /// (work item A) the clock that drives the address book's ages and lifetimes (and work items B and
    /// C: the observation dials' close and limits, the retried punch's waits).
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_punch_clock_for_tests(&self, clock: std::sync::Arc<dyn crate::punch::Clock>) -> Result<(), String> {
        self.cmd_tx.try_send(SwarmCommand::PunchTestHook(crate::punch::TestHook::Clock(clock))).map_err(|e| e.to_string())
    }

    /// The distinct model ids this node currently knows about (PEX-learned / discovered
    /// providers). Empty until gossip/discovery has populated the cache. Powers the
    /// gateway's `GET /v1/models`.
    pub fn known_models(&self) -> Result<Vec<String>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::KnownModels { reply })
    }

    /// Models whose last known provider withdrew them in the last few minutes and that nobody serves
    /// now: the gateway drops these from its sticky model list at once.
    pub fn recently_withdrawn(&self) -> Result<Vec<String>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::RecentlyWithdrawn { reply })
    }

    /// The model ids the provider `libp2p_peer_id` is known to serve, from its own signed records
    /// (nobody else can publish one for it).
    pub fn models_of(&self, libp2p_peer_id: impl Into<String>) -> Result<Vec<String>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::ModelsOf { libp2p_peer_id: libp2p_peer_id.into(), reply })
    }

    /// Every (model, provider) pair this node currently knows about, for the gateway's
    /// `openhydra/auto` choice (which models its own provider serves, how many providers serve each).
    pub fn known_providers(&self) -> Result<Vec<crate::types::KnownProvider>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::KnownProviders { reply })
    }

    /// Dial `peer` on `addrs` (and only there: no relay circuit) whenever it isn't connected, without back-off
    /// ([`crate::pinned`]): the gateway's own provider on this machine. Each address must pass
    /// [`crate::pinned::self_provider_addr`] (loopback, TCP or QUIC); none is ever handed out. An empty
    /// list unpins the peer.
    pub fn pin_peer_addrs(&self, peer: &str, addrs: &[String]) -> Result<(), String> {
        let peer_id: libp2p::PeerId = peer.parse().map_err(|e| format!("invalid peer id {peer}: {e}"))?;
        let addrs = addrs
            .iter()
            .map(|a| {
                let ma: libp2p::Multiaddr = a.parse().map_err(|e| format!("{a}: not a multiaddr ({e})"))?;
                crate::pinned::self_provider_addr(&ma, &peer_id)
            })
            .collect::<Result<Vec<_>, String>>()?;
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::PinPeerAddrs { peer_id, addrs, reply })?
    }

    /// Whether this node is on OpenHydra's public network (its own bootstraps and relays), rather than
    /// a private deployment (its own bootstraps only, keyed or not).
    pub fn is_public_network(&self) -> bool {
        self.public_network
    }

    /// Whether `peer` is pinned ([`pin_peer_addrs`](Self::pin_peer_addrs)): dialled on loopback, so a
    /// failed dial means it isn't running, not that it isn't reachable yet.
    pub fn is_pinned(&self, peer: &str) -> bool {
        peer.parse::<libp2p::PeerId>()
            .is_ok_and(|p| self.pinned.read().unwrap_or_else(|e| e.into_inner()).contains_key(&p))
    }

    /// Forward `data` to `peer_id` and block for the one-shot response (the consumer's
    /// serve round-trip: `SERVE_REQUEST` → buffered framed completion).
    pub fn proxy_forward(&self, peer_id: String, data: Vec<u8>) -> Result<Vec<u8>, String> {
        send_and_wait(&self.cmd_tx, |reply| SwarmCommand::ProxyForward {
            peer_id,
            data,
            reply,
        })?
    }

    /// Like [`proxy_forward`](Self::proxy_forward) but bounded by `timeout`. A dead or
    /// unreachable provider otherwise blocks until libp2p's own request-response timeout
    /// (≈15s) — or, worst case, indefinitely — with no way for the caller to give up and
    /// try another provider. Runs the blocking round-trip on a worker thread and bounds
    /// the wait; on timeout the worker is abandoned (its late reply, if any, is dropped).
    pub fn proxy_forward_timeout(
        &self,
        peer_id: String,
        data: Vec<u8>,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let cmd_tx = self.cmd_tx.clone();
        std::thread::spawn(move || {
            let res = send_and_wait(&cmd_tx, |reply| SwarmCommand::ProxyForward {
                peer_id,
                data,
                reply,
            });
            let _ = tx.send(res); // receiver may be gone (we timed out) — that's fine
        });
        match rx.recv_timeout(timeout) {
            Ok(Ok(inner)) => inner, // worker ran send_and_wait → the proxy result
            Ok(Err(e)) => Err(e),   // event loop / channel failure
            Err(_) => Err(format!("proxy_forward timed out after {timeout:?}")),
        }
    }

    /// Block up to `timeout` for the next inbound proxy request
    /// `(request_id, source_peer, data)`. E-S8: `source_peer` is the
    /// libp2p-authenticated sender (or our own id for loopback), suitable as a
    /// per-peer rate-limit key.
    pub fn poll_inbound(&self, timeout: Duration) -> Option<crate::event_loop::InboundProxyItem> {
        self.proxy_queue.pop(timeout)
    }

    /// Tell the network a serve request from `source_peer` passed every gate (shared model, scope,
    /// nonce, payment) and is being served: it then dials the peer's IPv6 addresses back, which
    /// opens this node's own router's firewall to it (A4). Never blocks; a malformed peer id or a
    /// full command queue just skips the dial. Call it only for an accepted serve: it's the trigger
    /// for packets to addresses the peer chose.
    pub fn serve_accepted(&self, source_peer: &str) {
        if source_peer == self.libp2p_peer_id() {
            return;
        }
        if let Ok(peer_id) = source_peer.parse() {
            let _ = self.cmd_tx.try_send(SwarmCommand::ServeAccepted { peer_id });
        }
    }

    /// Send the one-shot response for an inbound request (used as an ACK; the streamed
    /// body is delivered separately via [`push`](Self::push)).
    ///
    /// For a push stream's open ([`crate::push::is_push_id`]), each respond is written to the stream
    /// as one message, and the stream stays open for more: an error once it has ended. A message a
    /// consumer wrote on its push stream ([`crate::push::is_push_message_id`]) takes no answer.
    pub fn respond(&self, request_id: String, data: Vec<u8>) -> Result<(), String> {
        if crate::push::is_push_id(&request_id) {
            return self.push.send(&request_id, data);
        }
        if crate::push::is_push_message_id(&request_id) {
            return Ok(());
        }
        self.cmd_tx
            .blocking_send(SwarmCommand::RespondProxy { request_id, data, on_sent: None })
            .map_err(|_| "swarm not running".to_string())
    }

    /// [`respond`](Self::respond), then call `on_sent` once with whether the response reached the
    /// peer (libp2p reported it sent) or not. It runs on the swarm's event loop: keep it short, and
    /// never call back into this handle from it.
    pub fn respond_then(
        &self,
        request_id: String,
        data: Vec<u8>,
        on_sent: crate::event_loop::OnSent,
    ) -> Result<(), String> {
        self.cmd_tx
            .blocking_send(SwarmCommand::RespondProxy { request_id, data, on_sent: Some(on_sent) })
            .map_err(|_| "swarm not running".to_string())
    }

    /// End the push stream `request_id` once what was responded on it is written (#4).
    pub fn end_push(&self, request_id: &str) {
        self.push.end(request_id);
    }

    /// Open a push stream to `peer_id` (#4) on a connection this node already has to it, writing
    /// `open` (a stream open, as it would be sent as a request) on it, within `timeout`. Each reply
    /// the peer's agent gives that open is then read from the stream.
    pub fn open_push(
        &self,
        peer_id: &str,
        open: Vec<u8>,
        timeout: Duration,
    ) -> Result<crate::push::PushStream, crate::push::PushOpenError> {
        self.push.open(peer_id, open, timeout)
    }

    /// A handle that can only stop the node, announcing its departure ([`DepartureHandle::depart`]).
    pub fn departure_handle(&self) -> DepartureHandle {
        DepartureHandle { cmd_tx: self.cmd_tx.clone() }
    }

    /// Push stream opens this node has served, as a provider.
    pub fn push_streams_served(&self) -> u64 {
        self.push.served_count()
    }

    /// Push streams this node is serving now, as a provider.
    pub fn push_streams_open(&self) -> usize {
        self.push.open_count()
    }

    /// Fire-and-forget push of raw bytes to a peer (used to stream serve chunks back to
    /// the consumer's `reply_to`, since the inbound response is one-shot).
    pub fn push(&self, peer_id: String, data: Vec<u8>) -> Result<(), String> {
        self.cmd_tx
            .blocking_send(SwarmCommand::ProxyForwardNoWait { peer_id, data })
            .map_err(|_| "swarm not running".to_string())
    }
}

/// See [`NetworkHandle::ed25519_pubkey_from_peer_id`].
pub fn ed25519_pubkey_of_peer(peer_id: &str) -> Result<[u8; 32], String> {
    let peer: libp2p::PeerId = peer_id.parse().map_err(|e| format!("bad peer id: {e}"))?;
    let mh: &libp2p::multihash::Multihash<64> = peer.as_ref();
    if mh.code() != 0x00 {
        return Err("peer id doesn't inline its key".into());
    }
    let pk = libp2p::identity::PublicKey::try_decode_protobuf(mh.digest())
        .map_err(|e| format!("bad public key in peer id: {e}"))?;
    let ed = pk.try_into_ed25519().map_err(|e| format!("peer key not ed25519: {e}"))?;
    Ok(ed.to_bytes())
}

#[cfg(test)]
mod status_bound_tests {
    use super::*;

    /// 3 Dec 2026: status() is bounded by default: a node that takes the request and never answers
    /// gives an error after [`STATUS_TIMEOUT`], not never.
    #[test]
    fn status_is_bounded_by_default() {
        let (tx, _rx) = mpsc::channel::<SwarmCommand>(4);
        let client = StatusClient { cmd_tx: tx };
        let t = std::time::Instant::now();
        assert!(client.status_with_timeout(Duration::from_millis(100)).is_err());
        assert!(t.elapsed() < Duration::from_secs(1));
        let t = std::time::Instant::now();
        assert!(client.status().unwrap_err().contains("didn't answer"));
        assert!(t.elapsed() >= STATUS_TIMEOUT && t.elapsed() < STATUS_TIMEOUT + Duration::from_secs(2), "{:?}", t.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loopback_config(dir: &std::path::Path) -> NodeConfig {
        // No LAN discovery either: mDNS runs on the real interfaces and now dials what it finds, so
        // an "isolated" test node would connect to any OpenHydra node on the developer's LAN.
        crate::node::disable_mdns();
        NodeConfig {
            identity_path: dir.join("id.key"),
            // Ephemeral loopback ports: no fixed ports, no LAN exposure.
            listen_addrs: vec![
                "/ip4/127.0.0.1/tcp/0".into(),
                "/ip4/127.0.0.1/udp/0/quic-v1".into(),
            ],
            bootstrap_peers: vec![],
            enable_peer_relay: false,
            enable_connection_reversal: false,
            pcp_gateway: None,
            public_relays: crate::relay::PublicRelays::Off,
            reserve_relays: crate::relay::ReservePolicy::AllRelays,
            consumer_connection: crate::on_demand::ConsumerConnection::Held,
            provides: false,
        }
    }

    #[test]
    fn starts_exposes_identity_and_discovers_empty() {
        let dir = tempfile::tempdir().unwrap();
        let net = NetworkHandle::start(loopback_config(dir.path())).unwrap();
        assert!(!net.libp2p_peer_id().is_empty());
        assert!(!net.openhydra_peer_id().is_empty());
        assert_eq!(net.public_key_hex().len(), 64); // 32-byte ed25519 key, hex
        // Empty DHT → no providers; returns promptly (must not hang).
        let peers = net.discover("openhydra-smoke-nonexistent").unwrap();
        assert!(peers.is_empty());
    }

    #[test]
    fn status_snapshot_is_sane_on_a_fresh_node() {
        let dir = tempfile::tempdir().unwrap();
        let net = NetworkHandle::start(loopback_config(dir.path())).unwrap();
        // Give the swarm a beat to bind its loopback listeners.
        std::thread::sleep(Duration::from_millis(400));
        let snap = net.status().unwrap();
        assert!(!snap.listen_addrs.is_empty(), "loopback listeners should be up");
        assert!(!snap.kad_server_mode, "fresh nodes start as Kad clients (R-DHT-2)");
        assert_eq!(snap.network_generation, 0);
        assert!(snap.peers.is_empty(), "no peers on an isolated node");
        assert!(snap.known_models.is_empty());
        // The cloneable read-only client returns the same shape from another thread.
        let client = net.status_client();
        let handle = std::thread::spawn(move || client.status().unwrap());
        let snap2 = handle.join().unwrap();
        assert_eq!(snap2.listen_addrs.len(), snap.listen_addrs.len());
    }

    #[test]
    fn an_ed25519_peer_id_gives_back_its_key() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let peer = key.public().to_peer_id().to_string();
        let ed = key.public().try_into_ed25519().unwrap().to_bytes();
        assert_eq!(super::ed25519_pubkey_of_peer(&peer), Ok(ed));
        assert!(super::ed25519_pubkey_of_peer("not a peer id").is_err());
    }
}
