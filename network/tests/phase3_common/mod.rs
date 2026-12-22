//! Helpers shared by the Phase 3 end-to-end tests: real `openhydra-bootstrap` processes, each
//! listing the others as `--peer`, and agent nodes.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use libp2p::PeerId;
use openhydra_network::handle::NetworkHandle;

pub struct Bootstrap {
    child: Child,
    log: PathBuf,
}

impl Drop for Bootstrap {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Bootstrap {
    pub fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Stop it as systemd does (SIGTERM, so it saves on the way out), and wait for it to exit.
    #[cfg(unix)]
    pub fn stop(&mut self) {
        let _ = std::process::Command::new("kill").args(["-TERM", &self.child.id().to_string()]).status();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while self.child.try_wait().ok().flatten().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// `n` bootstraps on loopback, each listing every other as `--peer`, with `extra(i)` added to the
/// i-th's arguments. Returns them with their peer ids and ports.
pub fn bootstraps(dir: &Path, n: usize, extra: impl Fn(usize) -> Vec<String>) -> (Vec<Option<Bootstrap>>, Vec<PeerId>, Vec<u16>) {
    let ports: Vec<u16> = (0..n).map(|_| free_port()).collect();
    let ids: Vec<PeerId> = (0..n)
        .map(|i| {
            let d = dir.join(format!("b{i}"));
            std::fs::create_dir_all(&d).unwrap();
            openhydra_network::identity::Identity::load_or_create(&d.join("bootstrap.key")).unwrap().keypair.public().to_peer_id()
        })
        .collect();
    let mut out = Vec::new();
    for i in 0..n {
        out.push(Some(spawn_bootstrap(dir, i, &ports, &ids, extra(i))));
    }
    // Up before any node dials them (a failed first dial is retried only every 15 s), and still up a
    // moment later: a port another test took meanwhile (free ports are picked, then bound by the
    // process) fails a later bind, the metrics endpoint's, and the process exits (review 1 Dec).
    for b in out.iter_mut().flatten() {
        wait_for(30, "the bootstrap is running", || b.log().contains("bootstrap node running"), |up| *up);
        std::thread::sleep(Duration::from_millis(300));
        assert!(b.child.try_wait().unwrap().is_none(), "the bootstrap exited (a port taken?):\n{}", b.log());
    }
    (out, ids, ports)
}

/// Start the `i`-th of the bootstraps at `ports`/`ids` (again, after a stop: same key and port).
pub fn spawn_bootstrap(dir: &Path, i: usize, ports: &[u16], ids: &[PeerId], extra: Vec<String>) -> Bootstrap {
    let n = ports.len();
    {
        let d = dir.join(format!("b{i}"));
        let log = d.join(format!("bootstrap-{}.log", unix_s()));
        let file = std::fs::File::create(&log).unwrap();
        let mut args: Vec<String> = vec![
            "--identity".into(),
            d.join("bootstrap.key").to_str().unwrap().into(),
            "--listen".into(),
            format!("/ip4/127.0.0.1/tcp/{}", ports[i]),
            // A relay with no external address grants reservations nodes can't use.
            "--external".into(),
            format!("/ip4/127.0.0.1/tcp/{}", ports[i]),
            "--state-dir".into(),
            d.join("state").to_str().unwrap().into(),
            "--catalogue-warm-up-secs".into(),
            "0".into(),
            "--registry-sync-secs".into(),
            "2".into(),
        ];
        for j in (0..n).filter(|j| *j != i) {
            args.push("--peer".into());
            args.push(addr(ports[j], ids[j]));
        }
        args.extend(extra);
        let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
            .args(&args)
            .env("RUST_LOG", "info,openhydra_bootstrap=debug,libp2p_gossipsub::behaviour=debug")
            .env("NO_COLOR", "1")
            .env_remove("STATE_DIRECTORY")
            .stdout(Stdio::from(file.try_clone().unwrap()))
            .stderr(Stdio::from(file))
            .spawn()
            .expect("start openhydra-bootstrap");
        Bootstrap { child, log }
    }
}

pub fn addr(port: u16, id: PeerId) -> String {
    format!("/ip4/127.0.0.1/tcp/{port}/p2p/{id}")
}

/// A loopback port free now, below every system's range for outgoing connections' ports (Linux
/// 32768-60999, macOS and Windows 49152-65535), so an outgoing connection of a test running meanwhile
/// can't take it before the process it is meant for binds it (20 Dec 2026, work item D's builder: a
/// bootstrap's `--metrics-bind` port taken that way made `phase4_gossip_only` fail once on Linux; plain
/// dials to peers now leave from new ports, so tests open more of those). Tried at random in
/// 20000-32000, checked free for TCP and UDP.
pub fn free_port() -> u16 {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    for _ in 0..1_000 {
        let port: u16 = rng.gen_range(20_000..32_000);
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() && std::net::UdpSocket::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// An agent node in its own directory (its home is remembered there), holding its connections.
pub fn node(dir: &Path, name: &str, bootstraps: Vec<String>, provides: bool) -> NetworkHandle {
    node_with(dir, name, bootstraps, provides, openhydra_network::on_demand::ConsumerConnection::Held)
}

/// [`node`], holding its connections or not (`mode`).
pub fn node_with(dir: &Path, name: &str, bootstraps: Vec<String>, provides: bool, mode: openhydra_network::on_demand::ConsumerConnection) -> NetworkHandle {
    openhydra_network::node::disable_mdns();
    let d = dir.join(name);
    std::fs::create_dir_all(&d).unwrap();
    NetworkHandle::start(openhydra_network::node::NodeConfig {
        identity_path: d.join("node.key"),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{}", free_port())],
        bootstrap_peers: bootstraps,
        enable_peer_relay: false,
        enable_connection_reversal: false,
        pcp_gateway: None,
        public_relays: openhydra_network::relay::PublicRelays::Off,
        reserve_relays: openhydra_network::relay::ReservePolicy::WhenSharing,
        consumer_connection: mode,
        provides,
    })
    .unwrap()
}

/// The bootstraps among `ids` the node has a direct connection to, and its home.
pub fn held(h: &NetworkHandle, ids: &[PeerId]) -> (Vec<PeerId>, Option<PeerId>) {
    let s = h.status().unwrap();
    let mut on: Vec<PeerId> = s
        .peers
        .iter()
        .filter(|p| p.path == "direct" || p.path == "mixed")
        .filter_map(|p| p.peer_id.parse().ok())
        .filter(|p| ids.contains(p))
        .collect();
    on.sort();
    (on, s.home_bootstrap.and_then(|h| h.parse().ok()))
}

/// Wait up to `secs` for `ok`, then say what was seen.
pub fn wait_for<T: std::fmt::Debug>(secs: u64, what: &str, mut probe: impl FnMut() -> T, ok: impl Fn(&T) -> bool) -> T {
    let end = Instant::now() + Duration::from_secs(secs);
    loop {
        let v = probe();
        if ok(&v) {
            return v;
        }
        assert!(Instant::now() < end, "{what}: last seen {v:?}");
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// The file a node in `dir` remembers its home in: beside its routing cache, whose name carries the
/// network's scope on a network that isn't OpenHydra's public one (as here).
pub fn home_file(dir: &Path) -> PathBuf {
    let found = wait_for(40, "a remembered home", || {
        std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "home"))
    }, |p| p.is_some());
    found.unwrap()
}

pub fn unix_s() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
}

/// The JSON a bootstrap's `--metrics-bind` endpoint at `port` serves (written once a second).
pub fn metrics(port: u16) -> serde_json::Value {
    use std::io::{Read, Write};
    let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) else { return serde_json::Value::Null };
    let _ = s.write_all(b"GET / HTTP/1.0\r\n\r\n");
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    serde_json::from_str(out.split("\r\n\r\n").nth(1).unwrap_or("null")).unwrap_or(serde_json::Value::Null)
}
