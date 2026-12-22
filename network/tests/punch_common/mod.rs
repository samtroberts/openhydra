// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Shared by the hole-punch tests (`punch_outcome.rs`, `punch_address_book_off.rs`,
//! `punch_fresh_quic.rs`): a relay (the
//! real bootstrap binary) and two nodes on loopback, the process's log as the desktop app keeps it
//! (quiet filter: warnings plus the punch outcome lines), and the request/answer plumbing. Moved
//! here from `punch_outcome.rs` (phase 0) when phase 1 added a second test binary, which must be a
//! process of its own because the hole-punch switches are process-wide.

#![allow(dead_code)]

use openhydra_network::handle::NetworkHandle;
use openhydra_network::node::NodeConfig;
use openhydra_network::punch::PeerPunch;
use openhydra_network::types::PeerRecord;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub fn free_port() -> u16 {
    loop {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        if std::net::UdpSocket::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

/// Everything the process logs under the app's quiet filter (warnings, plus the punch outcome
/// lines), as the desktop app keeps it.
pub fn log() -> &'static Arc<Mutex<Vec<u8>>> {
    static LOG: OnceLock<Arc<Mutex<Vec<u8>>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let buf = Arc::new(Mutex::new(Vec::new()));
        #[derive(Clone)]
        struct W(Arc<Mutex<Vec<u8>>>);
        impl Write for W {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(b);
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let w = W(buf.clone());
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(openhydra_network::punch::QUIET_FILTER))
            .with_ansi(false)
            .with_writer(move || w.clone())
            .try_init();
        buf
    })
}

pub fn log_text() -> String {
    String::from_utf8_lossy(&log().lock().unwrap()).into_owned()
}

/// The outcome lines one node wrote about `peer` (each names the peer it is about).
pub fn outcome_lines(peer: &str) -> Vec<String> {
    log_text().lines().filter(|l| l.contains("openhydra_network::punch: hole punch outcome") && l.contains(&format!(" peer={peer} "))).map(str::to_string).collect()
}

pub struct Relay {
    child: Child,
    log: PathBuf,
}

impl Drop for Relay {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Relay {
    pub fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

pub fn start_relay(dir: &Path) -> (Relay, String) {
    let key = dir.join("relay.key");
    let relay_id = openhydra_network::identity::Identity::load_or_create(&key).unwrap().libp2p_peer_id.to_string();
    let port = free_port();
    let log = dir.join("relay.log");
    let out = std::fs::File::create(&log).unwrap();
    let tcp = format!("/ip4/127.0.0.1/tcp/{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
        .args(["--identity", key.to_str().unwrap(), "--listen", &tcp, "--external", &tcp, "--catalogue-warm-up-secs", "0"])
        .env("RUST_LOG", "openhydra_bootstrap=info,warn")
        .env("NO_COLOR", "1")
        .stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out))
        .spawn()
        .expect("start openhydra-bootstrap");
    (Relay { child, log }, format!("{tcp}/p2p/{relay_id}"))
}

/// A relay listening on loopback TCP and QUIC (IPv4), its QUIC address listed too (work item B
/// dials a bootstrap's QUIC v4 address, which it learns from the bootstrap's identify). Returns the
/// relay, its TCP address (what nodes are given, as the app's list) and its QUIC port.
pub fn start_relay_quic(dir: &Path) -> (Relay, String, u16) {
    let key = dir.join("relay.key");
    let relay_id = openhydra_network::identity::Identity::load_or_create(&key).unwrap().libp2p_peer_id.to_string();
    let (port, qport) = (free_port(), free_port());
    let log = dir.join("relay.log");
    let out = std::fs::File::create(&log).unwrap();
    let tcp = format!("/ip4/127.0.0.1/tcp/{port}");
    let quic = format!("/ip4/127.0.0.1/udp/{qport}/quic-v1");
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
        .args(["--identity", key.to_str().unwrap(), "--listen", &tcp, "--listen", &quic, "--external", &tcp, "--external", &quic, "--catalogue-warm-up-secs", "0"])
        .env("RUST_LOG", "openhydra_bootstrap=info,warn")
        .env("NO_COLOR", "1")
        .stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out))
        .spawn()
        .expect("start openhydra-bootstrap");
    (Relay { child, log }, format!("{tcp}/p2p/{relay_id}"), qport)
}

/// A node listening on a loopback TCP port and a loopback QUIC port (IPv4); returns it and its QUIC port.
pub fn node_quic(dir: &Path, name: &str, relay: &str, provides: bool) -> (NetworkHandle, u16) {
    let q = free_port();
    let h = NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{}", free_port()), format!("/ip4/127.0.0.1/udp/{q}/quic-v1")],
        bootstrap_peers: vec![relay.to_string()],
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        ..NodeConfig::default()
    })
    .unwrap();
    (h, q)
}

pub fn wait_for(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + limit;
    while Instant::now() < end {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    done()
}

/// `listen`: listen on a loopback TCP port (a punch to it can succeed), or on nothing.
pub fn node(dir: &Path, name: &str, relay: &str, provides: bool, listen: bool) -> NetworkHandle {
    NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: if listen { vec![format!("/ip4/127.0.0.1/tcp/{}", free_port())] } else { Vec::new() },
        bootstrap_peers: vec![relay.to_string()],
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        ..NodeConfig::default()
    })
    .unwrap()
}

pub fn announce(provider: &NetworkHandle) {
    provider
        .announce(PeerRecord {
            peer_id: provider.openhydra_peer_id().to_string(),
            model_id: "qwen3:8b".into(),
            host: "0.0.0.0".into(),
            port: 18001,
            libp2p_peer_id: provider.libp2p_peer_id().to_string(),
            public_key: provider.public_key_hex().to_string(),
            ..Default::default()
        })
        .unwrap();
}

/// `node`'s latest punch with `peer`, from its status.
pub fn punch_with(node: &NetworkHandle, peer: &str) -> Option<PeerPunch> {
    node.status().ok()?.punch.peers.into_iter().find(|p| p.peer_id == peer)
}

/// Answer the provider's requests until dropped.
pub struct Responder {
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Responder {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub fn respond_on(provider: Arc<NetworkHandle>) -> Responder {
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let s = stop.clone();
    let thread = std::thread::spawn(move || {
        while !s.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(item) = provider.poll_inbound(Duration::from_millis(100)) {
                let _ = provider.respond(item.0, b"ok".to_vec());
            }
        }
    });
    Responder { stop, thread: Some(thread) }
}

/// A request from `consumer` to `provider_id`, retried for up to 30 s (the record and the
/// reservation take a moment to be there).
pub fn request(consumer: &NetworkHandle, provider_id: &str) -> Result<Vec<u8>, String> {
    let end = Instant::now() + Duration::from_secs(30);
    let mut reply = Err(String::new());
    while Instant::now() < end {
        reply = consumer.proxy_forward_timeout(provider_id.to_string(), b"q".to_vec(), Duration::from_secs(5));
        if reply.is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    reply
}

pub fn setup() {
    log();
    openhydra_network::node::disable_mdns();
    openhydra_network::swarm::override_idle_connection_timeout_for_tests(Duration::from_secs(3600));
}

// ── Work item D (the TCP repairs) ──

/// The relay's TCP port, from its address (`/ip4/127.0.0.1/tcp/<port>/p2p/…`).
pub fn relay_port(relay: &str) -> u16 {
    relay.split('/').nth(4).and_then(|p| p.parse().ok()).expect("relay address")
}

/// Wait until something listens on loopback `port`.
pub fn wait_listening(port: u16) {
    assert!(wait_for(Duration::from_secs(30), || std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()), "nothing listens on {port}");
}

/// A TCP connection from loopback port `local_port` to `remote`, made with libp2p-tcp 0.42's socket
/// options (so a node listening on that port can share it), held open: the node's own dial of that
/// address pair is then busy (macOS and Windows refuse it, Linux moves it to a new port).
pub struct HeldPair {
    stream: Option<std::net::TcpStream>,
}

pub fn hold_pair(local_port: u16, remote: std::net::SocketAddr) -> HeldPair {
    use socket2::{Domain, Protocol, Socket, Type};
    let s = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP)).unwrap();
    s.set_reuse_address(true).unwrap();
    #[cfg(unix)]
    s.set_reuse_port(true).unwrap();
    s.set_nodelay(true).unwrap();
    s.bind(&std::net::SocketAddr::from(([127, 0, 0, 1], local_port)).into()).unwrap();
    s.connect_timeout(&remote.into(), Duration::from_secs(5)).unwrap();
    HeldPair { stream: Some(s.into()) }
}

impl HeldPair {
    /// Let go with the far side closing first (no lock left on this side): send it bytes it cannot
    /// read (a bootstrap ends such a connection at once), wait for its end, then close.
    pub fn release_by_far_side(&mut self) -> bool {
        use std::io::Read;
        let Some(mut s) = self.stream.take() else { return true };
        let _ = s.write_all(b"not a libp2p handshake\r\n\r\n");
        let _ = s.set_read_timeout(Some(Duration::from_secs(25)));
        let mut buf = [0u8; 256];
        let end = Instant::now() + Duration::from_secs(25);
        loop {
            match s.read(&mut buf) {
                Ok(0) => return true,
                Ok(_) => {}
                Err(_) if Instant::now() < end => {}
                Err(_) => return false,
            }
        }
    }
}

/// A node listening on loopback TCP port `port` only, with `relay` as its one bootstrap.
pub fn node_on_port(dir: &Path, name: &str, relay: &str, port: u16) -> NetworkHandle {
    NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{port}")],
        bootstrap_peers: vec![relay.to_string()],
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides: false,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        ..NodeConfig::default()
    })
    .unwrap()
}

// ── Work item E (the router kind) ──

/// A node with several bootstraps (`relays`), listening on loopback TCP (if `tcp`) and QUIC (IPv4);
/// returns it and its QUIC port.
pub fn node_relays(dir: &Path, name: &str, relays: &[&str], provides: bool, tcp: bool) -> (NetworkHandle, u16) {
    let q = free_port();
    let mut listen = vec![format!("/ip4/127.0.0.1/udp/{q}/quic-v1")];
    if tcp {
        listen.push(format!("/ip4/127.0.0.1/tcp/{}", free_port()));
    }
    let h = NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: listen,
        bootstrap_peers: relays.iter().map(|r| r.to_string()).collect(),
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        ..NodeConfig::default()
    })
    .unwrap();
    (h, q)
}

/// The peer id at the end of a relay's address.
pub fn relay_id(relay: &str) -> libp2p::PeerId {
    relay.rsplit('/').next().and_then(|p| p.parse().ok()).expect("relay address ends with its peer id")
}
