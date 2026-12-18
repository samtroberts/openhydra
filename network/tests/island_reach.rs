//! An island (a private deployment, or a test one) whose nodes reach each other only through its one
//! bootstrap, on non-global addresses (loopback here, a 10.x / 172.16-31.x / 192.168.x LAN in real
//! use), 12 Dec 2026, after the Linux runs (L5, L6 finding 5: a gateway reached the provider only
//! once given the gateway as a second bootstrap of the provider).
//!
//! The real `openhydra-bootstrap` is the island's bootstrap and relay. A provider and a consumer
//! each know only it. Neither becomes a DHT server (that needs a confirmed global address), so the
//! consumer learns no direct address of the provider, and its only way there is a relay circuit
//! through the bootstrap. Such a bootstrap's listen address isn't global, so it is not confirmed as
//! external by itself: run without `--external`, its relay grants a reservation with no addresses
//! (`NoAddressesInReservation`), and no circuit to the provider exists. Run with `--external`, the
//! circuit works.
//!
//! Run:  cargo test -p openhydra-network --test island_reach

mod phase3_common;

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use phase3_common::{addr, free_port, node, unix_s, wait_for};

struct Bootstrap {
    child: std::process::Child,
    log: std::path::PathBuf,
}

impl Drop for Bootstrap {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Bootstrap {
    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

/// The island's bootstrap on loopback, with `--external` set to its own address or not.
fn bootstrap(dir: &std::path::Path, port: u16, external: bool) -> (Bootstrap, libp2p::PeerId) {
    let d = dir.join("b");
    std::fs::create_dir_all(&d).unwrap();
    let id = openhydra_network::identity::Identity::load_or_create(&d.join("bootstrap.key")).unwrap().keypair.public().to_peer_id();
    let log = d.join(format!("bootstrap-{}.log", unix_s()));
    let file = std::fs::File::create(&log).unwrap();
    let mut args: Vec<String> = vec![
        "--identity".into(),
        d.join("bootstrap.key").to_str().unwrap().into(),
        "--listen".into(),
        format!("/ip4/127.0.0.1/tcp/{port}"),
        "--state-dir".into(),
        d.join("state").to_str().unwrap().into(),
        "--catalogue-warm-up-secs".into(),
        "0".into(),
    ];
    if external {
        args.extend(["--external".into(), format!("/ip4/127.0.0.1/tcp/{port}")]);
    }
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
        .args(&args)
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .env_remove("STATE_DIRECTORY")
        .stdout(Stdio::from(file.try_clone().unwrap()))
        .stderr(Stdio::from(file))
        .spawn()
        .expect("start openhydra-bootstrap");
    let b = Bootstrap { child, log };
    wait_for(30, "the bootstrap is running", || b.log().contains("bootstrap node running"), |up| *up);
    (b, id)
}

/// What the island showed.
#[derive(Debug)]
struct Seen {
    /// The provider's relay reservations (its status), at the end.
    reservations: Vec<String>,
    /// The provider became a DHT server.
    provider_kad_server: bool,
    /// The consumer heard of the provider's model.
    heard: bool,
    /// A request from the consumer to the provider came back.
    reached: Result<Vec<u8>, String>,
    /// How the consumer was connected to the provider afterwards.
    path: Option<&'static str>,
}

fn run(external: bool) -> Seen {
    let dir = tempfile::tempdir().unwrap();
    let port = free_port();
    let (_b, bid) = bootstrap(dir.path(), port, external);
    let boot = addr(port, bid);
    let provider = node(dir.path(), "provider", vec![boot.clone()], true);
    let consumer = node(dir.path(), "consumer", vec![boot], false);
    // The agent's provider puts no address of its own in its record (`build_peer_record`: host "",
    // port 0); the event loop names a relay circuit, when it holds a reservation.
    let announce = || {
        provider
            .announce(openhydra_network::types::PeerRecord {
                peer_id: provider.openhydra_peer_id().to_string(),
                model_id: "island-model".into(),
                libp2p_peer_id: provider.libp2p_peer_id().to_string(),
                public_key: provider.public_key_hex().to_string(),
                ..Default::default()
            })
            .expect("announce")
    };
    let pid = provider.libp2p_peer_id().to_string();
    let until = Instant::now() + Duration::from_secs(40);
    let mut heard = false;
    while Instant::now() < until && !heard {
        announce();
        heard = consumer.models_of(pid.clone()).unwrap_or_default().iter().any(|m| m == "island-model");
        std::thread::sleep(Duration::from_millis(500));
    }
    // Let the provider's reservation settle (or fail, and its retry with it).
    std::thread::sleep(Duration::from_secs(3));
    announce();
    std::thread::sleep(Duration::from_secs(1));
    // The provider answers whatever comes.
    let answering = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let (p, a) = (std::sync::Arc::new(provider), answering.clone());
    let responder = {
        let p = p.clone();
        std::thread::spawn(move || {
            while a.load(std::sync::atomic::Ordering::SeqCst) {
                if let Some((id, _from, data)) = p.poll_inbound(Duration::from_millis(200)) {
                    let _ = p.respond(id, data);
                }
            }
        })
    };
    let reached = consumer.proxy_forward_timeout(pid.clone(), b"ping".to_vec(), Duration::from_secs(20));
    let path = consumer.peer_path(&pid, Duration::from_secs(2));
    answering.store(false, std::sync::atomic::Ordering::SeqCst);
    let _ = responder.join();
    let s = p.status().unwrap();
    Seen { reservations: s.relay_reservations, provider_kad_server: s.kad_server_mode, heard, reached, path }
}

/// Without `--external`: the consumer hears of the provider, but can't reach it (no reservation,
/// so no circuit; no direct address known). This is the island set-up of the Linux runs.
#[test]
fn an_island_bootstrap_without_external_relays_nothing() {
    let s = run(false);
    eprintln!("without --external: {s:?}");
    assert!(s.heard, "the consumer never heard of the provider: {s:?}");
    assert!(!s.provider_kad_server, "on non-global addresses no node becomes a DHT server: {s:?}");
    assert!(s.reservations.is_empty(), "a reservation was held: {s:?}");
    assert!(s.reached.is_err(), "the provider was reached: {s:?}");
    assert_eq!(s.path, None, "connected to the provider: {s:?}");
}

/// With `--external` (as `openhydra-bootstrap`'s own docs say a private deployment's bootstrap must
/// be run): the provider holds a reservation, and the consumer reaches it.
#[test]
fn an_island_bootstrap_with_external_relays_to_the_provider() {
    let s = run(true);
    eprintln!("with --external: {s:?}");
    assert!(s.heard, "the consumer never heard of the provider: {s:?}");
    assert!(!s.reservations.is_empty(), "no reservation: {s:?}");
    assert_eq!(s.reached.as_deref().ok(), Some(&b"ping"[..]), "{s:?}");
    assert!(s.path.is_some(), "not connected to the provider: {s:?}");
}
