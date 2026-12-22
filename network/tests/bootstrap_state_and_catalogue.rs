//! The real `openhydra-bootstrap` binary (second adversarial review, 29 Nov): a stop by SIGTERM
//! saves the ingress caps' first-seen memory, with the grace hour's end, into `--state-dir`; a
//! restart within that hour resumes it; and the registry handler answers a catalogue query it won't
//! serve (the warm-up after a start, a peer over its rate) with `retry_after_s`, over the wire.
//! And (mutation check 30 Nov) a new provider is on probation at the bootstrap, and not at an agent.
//!
//! Run:  cargo test -p openhydra-network --test bootstrap_state_and_catalogue

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use futures::StreamExt;
use libp2p::request_response::{self, ProtocolSupport};
use libp2p::swarm::SwarmEvent;
use libp2p::{Multiaddr, PeerId, Swarm};
use openhydra_network::registry_proto::{registry_behaviour, CatalogueQuery, RegistryCodec, RegistryQuery, RegistryReply};

struct Bootstrap {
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
    fn start(dir: &Path, port: u16, extra: &[&str]) -> Self {
        let log = dir.join(format!("bootstrap-{port}-{}.log", extra.len()));
        let out = std::fs::File::create(&log).unwrap();
        let listen = format!("/ip4/127.0.0.1/tcp/{port}");
        let key = dir.join("bootstrap.key");
        let state = dir.join("state");
        let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
            .args(["--identity", key.to_str().unwrap(), "--listen", &listen, "--state-dir", state.to_str().unwrap()])
            .args(extra)
            .env("RUST_LOG", "info")
            .env("NO_COLOR", "1")
            .env_remove("STATE_DIRECTORY")
            .stdout(Stdio::from(out.try_clone().unwrap()))
            .stderr(Stdio::from(out))
            .spawn()
            .expect("start openhydra-bootstrap");
        Bootstrap { child, log }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn wait_log(&self, what: &str) -> String {
        let end = Instant::now() + Duration::from_secs(30);
        loop {
            let log = self.log();
            if log.contains(what) {
                return log;
            }
            assert!(Instant::now() < end, "no {what:?} in the log:\n{log}");
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn peer_id(&self) -> PeerId {
        let log = self.wait_log("bootstrap node starting");
        let at = log.find("peer_id=").expect("peer_id in the log") + "peer_id=".len();
        log[at..].split_whitespace().next().unwrap().parse().unwrap()
    }

    /// SIGTERM, as systemd stops it, and wait for it to exit.
    #[cfg(unix)]
    fn terminate(&mut self) {
        let ok = Command::new("kill").args(["-TERM", &self.child.id().to_string()]).status().unwrap().success();
        assert!(ok, "kill -TERM");
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "it exits cleanly on SIGTERM: {status}\n{}", self.log());
                return;
            }
            assert!(Instant::now() < end, "still running 20 s after SIGTERM");
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn client(key: libp2p::identity::Keypair) -> Swarm<request_response::Behaviour<RegistryCodec>> {
    libp2p::SwarmBuilder::with_existing_identity(key)
        .with_tokio()
        .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
        .unwrap()
        .with_behaviour(|_| registry_behaviour(ProtocolSupport::Outbound))
        .unwrap()
        .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(30)))
        .build()
}

/// Send `queries` to the bootstrap at `port` in turn, and return the replies.
async fn ask(port: u16, peer: PeerId, queries: Vec<RegistryQuery>) -> Vec<RegistryReply> {
    ask_as(libp2p::identity::Keypair::generate_ed25519(), port, peer, queries).await
}

/// [`ask`] as the node with `key`.
async fn ask_as(key: libp2p::identity::Keypair, port: u16, peer: PeerId, queries: Vec<RegistryQuery>) -> Vec<RegistryReply> {
    let mut swarm = client(key);
    let addr: Multiaddr = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{peer}").parse().unwrap();
    swarm.dial(addr).unwrap();
    let mut out = Vec::new();
    let mut pending = queries.into_iter();
    let mut connected = false;
    let deadline = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            _ = &mut deadline => panic!("no answer from the bootstrap in time ({} so far)", out.len()),
            ev = swarm.select_next_some() => match ev {
                SwarmEvent::ConnectionEstablished { .. } if !connected => {
                    connected = true;
                    match pending.next() {
                        Some(q) => { swarm.behaviour_mut().send_request(&peer, q); }
                        None => return out,
                    }
                }
                SwarmEvent::Behaviour(request_response::Event::Message {
                    message: request_response::Message::Response { response, .. }, ..
                }) => {
                    out.push(response);
                    match pending.next() {
                        Some(q) => { swarm.behaviour_mut().send_request(&peer, q); }
                        None => return out,
                    }
                }
                SwarmEvent::Behaviour(request_response::Event::OutboundFailure { error, .. }) => panic!("query failed: {error:?}"),
                SwarmEvent::OutgoingConnectionError { error, .. } => panic!("dial failed: {error:?}"),
                _ => {}
            },
        }
    }
}

fn catalogue() -> RegistryQuery {
    RegistryQuery { model_id: String::new(), catalogue: Some(CatalogueQuery::default()), ..Default::default() }
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

/// Unix only: Windows has no SIGTERM (the bootstrap watches for it only on Unix, and a test has no
/// `kill` there to send it), and the bootstrap runs as a systemd service.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn sigterm_saves_the_memory_a_restart_resumes_its_grace_and_refusals_say_when_to_come_back() {
    let dir = tempfile::tempdir().unwrap();
    let state_file = dir.path().join("state").join("ingress_first_seen.bin");

    // A first start, with no memory: a grace hour, and the catalogue warm-up.
    let port = free_port();
    let mut b = Bootstrap::start(dir.path(), port, &[]);
    let peer = b.peer_id();
    b.wait_log("ingress caps: no first-seen memory yet");
    let started_ms = now_ms();
    let replies = ask(port, peer, vec![catalogue(), RegistryQuery { model_id: "llama3".into(), catalogue: None, ..Default::default() }]).await;
    assert!(replies[0].catalogue.is_none() && replies[0].records.is_empty());
    let wait = replies[0].retry_after_s.expect("a catalogue query in the warm-up is told when to come back");
    assert!((100..=150).contains(&wait), "{wait} s");
    assert!(replies[1].retry_after_s.is_none(), "a model lookup is answered during the warm-up");

    // Stopped as systemd stops it: the memory, and when its grace hour ends, are saved.
    b.terminate();
    let log = b.log();
    assert!(log.contains("received SIGTERM"), "{log}");
    assert!(log.contains("ingress caps: first-seen memory saved"), "{log}");
    let bytes = std::fs::read(&state_file).expect("saved into --state-dir on SIGTERM");
    assert!(bytes.starts_with(b"OHFS2\n"), "format 2");
    let grace_until = u64::from_be_bytes(bytes[6..14].try_into().unwrap());
    assert!(grace_until > started_ms && grace_until <= now_ms() + 3_600_000, "the grace hour's end is saved");

    // Restarted within the hour: the grace hour goes on (the file has no authors, but this is about
    // the grace, which before was lost whenever the file had any). Warm-up off, to reach the rate.
    let port = free_port();
    let mut b = Bootstrap::start(dir.path(), port, &["--catalogue-warm-up-secs", "0"]);
    let peer = b.peer_id();
    b.wait_log("the grace hour a previous start began goes on");
    let replies = ask(port, peer, (0..21).map(|_| catalogue()).collect()).await;
    for r in &replies[..20] {
        assert!(r.catalogue.is_some() && r.retry_after_s.is_none(), "a page within the burst");
    }
    assert!(replies[20].catalogue.is_none(), "over its rate");
    // One token per 3 s: told when its next one comes (3 s, less what refilled while asking), not
    // "no catalogue here".
    assert!(matches!(replies[20].retry_after_s, Some(1..=3)), "{:?}", replies[20].retry_after_s);
    b.terminate();
}

/// Second adversarial review, 29 Nov: without a state directory the first-seen memory is lost on
/// every restart, and that was an info line. It is a warning now.
#[test]
fn no_state_directory_is_a_warning() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("nostate.log");
    let out = std::fs::File::create(&log).unwrap();
    let port = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
        .args(["--identity", dir.path().join("k.key").to_str().unwrap(), "--listen", &format!("/ip4/127.0.0.1/tcp/{port}")])
        .env("RUST_LOG", "info")
        .env("NO_COLOR", "1")
        .env_remove("STATE_DIRECTORY")
        .stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out))
        .spawn()
        .unwrap();
    let end = Instant::now() + Duration::from_secs(30);
    let line = loop {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        if let Some(l) = text.lines().find(|l| l.contains("ingress caps: no state directory")) {
            break l.to_owned();
        }
        assert!(Instant::now() < end, "no state-directory line:\n{text}");
        std::thread::sleep(Duration::from_millis(100));
    };
    let _ = child.kill();
    let _ = child.wait();
    assert!(line.contains("WARN"), "{line}");
}

/// A node on loopback at `port`, holding its connections, dialling `bootstraps`.
fn node(dir: &Path, name: &str, port: u16, bootstraps: Vec<String>, provides: bool) -> openhydra_network::handle::NetworkHandle {
    openhydra_network::node::disable_mdns();
    openhydra_network::handle::NetworkHandle::start(openhydra_network::node::NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{port}")],
        bootstrap_peers: bootstraps,
        enable_peer_relay: false,
        enable_connection_reversal: false,
        pcp_gateway: None,
        public_relays: openhydra_network::relay::PublicRelays::Off,
        reserve_relays: openhydra_network::relay::ReservePolicy::AllRelays,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        provides,
    })
    .unwrap()
}

/// Mutation check 30 Nov: probation is a bootstrap's, and only a bootstrap's. A new provider (one
/// the first-seen memory doesn't hold, after the grace hour) announcing 12 models is listed by the
/// real bootstrap with only `PROBATION_MODELS` of them; an agent node it is connected to directly
/// lists all 12 (what reaches an agent from a bootstrap was admitted there already). Both through
/// the real paths: the bootstrap binary's `main`, and the agent's event loop (`LoopState::new`).
#[test]
fn a_new_provider_is_on_probation_at_a_bootstrap_and_not_at_an_agent() {
    use openhydra_network::ingress_caps::PROBATION_MODELS;
    const MODELS: usize = 12;
    assert!(MODELS > PROBATION_MODELS);
    let dir = tempfile::tempdir().unwrap();

    // A first-seen memory with one established author and no grace hour (format 2: magic, grace
    // end 0, count, then length, peer id, first and last seen), so the new provider is new.
    let state = dir.path().join("state");
    std::fs::create_dir_all(&state).unwrap();
    let now = now_ms();
    let known = PeerId::random().to_bytes();
    let mut file = b"OHFS2\n".to_vec();
    file.extend_from_slice(&0u64.to_be_bytes());
    file.extend_from_slice(&1u32.to_be_bytes());
    file.push(known.len() as u8);
    file.extend_from_slice(&known);
    file.extend_from_slice(&(now - 2 * 3_600_000).to_be_bytes());
    file.extend_from_slice(&now.to_be_bytes());
    std::fs::write(state.join("ingress_first_seen.bin"), file).unwrap();

    let port = free_port();
    let b = Bootstrap::start(dir.path(), port, &["--catalogue-warm-up-secs", "0"]);
    let b_id = b.peer_id();
    let log = b.wait_log("ingress caps: first-seen memory loaded");
    assert!(!log.contains("grace hour"), "no grace hour: {log}");

    // An agent node, and a provider connected to it and to the bootstrap.
    let agent_port = free_port();
    let agent = node(dir.path(), "agent", agent_port, Vec::new(), false);
    let agent_id = agent.libp2p_peer_id().to_string();
    let provider = node(
        dir.path(),
        "provider",
        free_port(),
        vec![format!("/ip4/127.0.0.1/tcp/{port}/p2p/{b_id}"), format!("/ip4/127.0.0.1/tcp/{agent_port}/p2p/{agent_id}")],
        true,
    );
    let provider_id = provider.libp2p_peer_id().to_string();
    let end = Instant::now() + Duration::from_secs(60);
    while !provider.status().is_ok_and(|s| s.gossip_topic_peers.contains(&b_id.to_string()) && s.gossip_topic_peers.contains(&agent_id)) {
        assert!(Instant::now() < end, "the provider never shared the gossip topic with both: {:?}", provider.status().map(|s| s.gossip_topic_peers));
        std::thread::sleep(Duration::from_millis(200));
    }

    let models: Vec<String> = (0..MODELS).map(|i| format!("probation-{i}")).collect();
    let announce = || {
        for m in &models {
            provider
                .announce(openhydra_network::types::PeerRecord {
                    peer_id: provider.openhydra_peer_id().to_string(),
                    model_id: m.clone(),
                    host: "0.0.0.0".into(),
                    port: 18001,
                    libp2p_peer_id: provider_id.clone(),
                    public_key: provider.public_key_hex().to_string(),
                    ..Default::default()
                })
                .expect("announce");
        }
    };
    // The agent lists all of them (re-announced every few seconds, in case a first publish went
    // out before the mesh formed; a renewal costs nothing against the caps).
    let end = Instant::now() + Duration::from_secs(60);
    let at_agent = loop {
        announce();
        std::thread::sleep(Duration::from_secs(3));
        let listed = agent.models_of(provider_id.clone()).unwrap();
        if listed.len() >= MODELS || Instant::now() >= end {
            break listed;
        }
    };
    assert_eq!(at_agent.len(), MODELS, "an agent applies no probation: it listed {at_agent:?}");

    // The bootstrap's registry, asked for each: only the first PROBATION_MODELS.
    let rt = tokio::runtime::Runtime::new().unwrap();
    let lookups = || models.iter().map(|m| RegistryQuery { model_id: m.clone(), catalogue: None, ..Default::default() }).collect::<Vec<_>>();
    let listed = |replies: Vec<RegistryReply>| replies.iter().filter(|r| !r.records.is_empty()).count();
    let end = Instant::now() + Duration::from_secs(30);
    while listed(rt.block_on(ask(port, b_id, lookups()))) < PROBATION_MODELS {
        assert!(Instant::now() < end, "the bootstrap never listed the provider (log:\n{})", b.log());
        std::thread::sleep(Duration::from_millis(500));
    }
    // Everything the agent listed reached the bootstrap too, at the same time; once more to be sure.
    announce();
    std::thread::sleep(Duration::from_secs(2));
    let at_bootstrap = listed(rt.block_on(ask(port, b_id, lookups())));
    assert_eq!(at_bootstrap, PROBATION_MODELS, "a bootstrap holds a new provider to probation");
}

/// The JSON the bootstrap's `--metrics-bind` endpoint serves.
fn metrics(port: u16) -> serde_json::Value {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(b"GET / HTTP/1.0\r\n\r\n").unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    serde_json::from_str(out.split("\r\n\r\n").nth(1).unwrap_or("{}")).unwrap()
}

/// 1 Dec 2026, for Phase 3 (each node on one bootstrap): three real bootstraps, B1 configured with
/// B2 and B3, each of those with B1; registry sync on at B2, off at B3; a provider connected to B1
/// only. B2 lists the provider, as a copy, in its lookups and its catalogue; B3, where a registry
/// keeps only the providers connected to it directly (the behaviour before), doesn't. A peer that
/// isn't a configured bootstrap gets no page. When the provider leaves, B1 drops it after the gone
/// grace and B2's next complete pass drops the copy. B2 and B3 take connections only from B1 and
/// the test's own client (`--allow-peers-file`): on loopback the provider otherwise finds them
/// through the DHT and connects to them directly, and they would list it as their own.
#[test]
fn a_provider_on_one_bootstrap_is_listed_by_its_peers_and_leaves_them_all() {
    const MODEL: &str = "sync-model";
    let dir = tempfile::tempdir().unwrap();
    let ports = [free_port(), free_port(), free_port()];
    let metrics_ports = [free_port(), free_port(), free_port()];
    let ids: Vec<PeerId> = (0..3)
        .map(|i| {
            let d = dir.path().join(format!("b{i}"));
            std::fs::create_dir_all(&d).unwrap();
            openhydra_network::identity::Identity::load_or_create(&d.join("bootstrap.key")).unwrap().keypair.public().to_peer_id()
        })
        .collect();
    let addr = |i: usize| format!("/ip4/127.0.0.1/tcp/{}/p2p/{}", ports[i], ids[i]);
    let asker = libp2p::identity::Keypair::generate_ed25519();
    let allow = dir.path().join("allow.txt");
    std::fs::write(&allow, format!("{}\n{}\n", ids[0], asker.public().to_peer_id())).unwrap();
    let start = |i: usize, peers: &[usize], sync_secs: &str| {
        let metrics = format!("127.0.0.1:{}", metrics_ports[i]);
        let mut args: Vec<String> = ["--catalogue-warm-up-secs", "0", "--registry-sync-secs", sync_secs, "--metrics-bind", &metrics]
            .iter()
            .map(|s| s.to_string())
            .collect();
        if i > 0 {
            args.push("--allow-peers-file".into());
            args.push(allow.to_str().unwrap().into());
        }
        for p in peers {
            args.push("--peer".into());
            args.push(addr(*p));
        }
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let b = Bootstrap::start(&dir.path().join(format!("b{i}")), ports[i], &args);
        assert_eq!(b.peer_id(), ids[i]);
        b
    };
    let b1 = start(0, &[1, 2], "2");
    let b2 = start(1, &[0], "2");
    let b3 = start(2, &[0], "0");

    let provider = node(dir.path(), "provider", free_port(), vec![addr(0)], true);
    let provider_id = provider.libp2p_peer_id().to_string();
    let announce = || {
        provider
            .announce(openhydra_network::types::PeerRecord {
                peer_id: provider.openhydra_peer_id().to_string(),
                model_id: MODEL.into(),
                host: "0.0.0.0".into(),
                port: 18001,
                libp2p_peer_id: provider_id.clone(),
                public_key: provider.public_key_hex().to_string(),
                ..Default::default()
            })
            .expect("announce")
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    let lookup = |i: usize| {
        let r = rt.block_on(ask_as(asker.clone(), ports[i], ids[i], vec![RegistryQuery { model_id: MODEL.into(), ..Default::default() }]));
        r[0].records.iter().map(|p| p.libp2p_peer_id.clone()).collect::<Vec<_>>()
    };

    // B1 lists it (announced until it does: the first publish may go out before the mesh forms).
    let end = Instant::now() + Duration::from_secs(60);
    while lookup(0) != vec![provider_id.clone()] {
        assert!(Instant::now() < end, "B1 never listed the provider:\n{}", b1.log());
        announce();
        std::thread::sleep(Duration::from_secs(1));
    }
    // B2 lists it within a few sync periods, as a copy; its catalogue names the model.
    let end = Instant::now() + Duration::from_secs(30);
    while lookup(1) != vec![provider_id.clone()] {
        assert!(Instant::now() < end, "B2 never listed the provider:\n{}", b2.log());
        std::thread::sleep(Duration::from_millis(500));
    }
    // The metrics are written once a second.
    let settled = |port: u16, key: &str, want: u64| {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            let m = metrics(port);
            if m[key] == want || Instant::now() >= end {
                return m;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    };
    let m2 = settled(metrics_ports[1], "registry_synced", 1);
    assert_eq!(m2["registry_synced"], 1, "held as a copy, not as a direct entry: {m2}");
    assert_eq!(m2["registry_providers"], 1, "{m2}");
    assert!(m2["registry_sync_passes"].as_u64().unwrap() >= 1, "{m2}");
    let m1 = settled(metrics_ports[0], "registry_providers", 1);
    assert_eq!((m1["registry_providers"].as_u64(), m1["registry_synced"].as_u64()), (Some(1), Some(0)), "B1 holds it directly: {m1}");
    let cat = rt.block_on(ask_as(asker.clone(), ports[1], ids[1], vec![catalogue()]));
    let entries = &cat[0].catalogue.as_ref().expect("B2's catalogue").entries;
    assert!(entries.iter().any(|e| e.model_id == MODEL), "{entries:?}");

    // B3 (sync off) still doesn't, several periods later: the gap this closes.
    std::thread::sleep(Duration::from_secs(5));
    assert!(lookup(2).is_empty(), "B3 has no copy and no direct entry");
    assert_eq!(metrics(metrics_ports[2])["registry_synced"], 0);

    // A peer that isn't a configured bootstrap gets no page of B1's registry.
    let sync_q = RegistryQuery { sync: Some(openhydra_network::registry_proto::SyncQuery::default()), ..Default::default() };
    let r = rt.block_on(ask(ports[0], ids[0], vec![sync_q]));
    assert!(r[0].sync.is_none() && r[0].records.is_empty(), "{:?}", r[0]);

    // The provider leaves: B1 drops it after the gone grace (30 s), B2 at its next complete pass.
    drop(provider);
    let end = Instant::now() + Duration::from_secs(75);
    while !lookup(0).is_empty() || !lookup(1).is_empty() {
        assert!(Instant::now() < end, "still listed: B1 {:?}, B2 {:?}\n{}", lookup(0), lookup(1), b2.log());
        std::thread::sleep(Duration::from_secs(1));
    }
    assert_eq!(settled(metrics_ports[1], "registry_synced", 0)["registry_synced"], 0);
    // Review 1 Dec: B1 reported it gone. Its gone check asked B2, which held only a copy of B1's own
    // entry; that copy used to count as "listed elsewhere", and the report was never sent.
    let m1 = settled(metrics_ports[0], "gone_reported", 1);
    assert_eq!(m1["gone_reported"], 1, "B1 reported the provider gone: {m1}");
    assert_eq!(m1["gone_suppressed"], 0, "a copy of its own entry didn't stop it: {m1}");
    drop((b1, b2, b3));
}
