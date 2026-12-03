// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Phase 2b end to end on loopback: an on-demand consumer really goes idle and comes back
//! (second adversarial review 29 Nov 2026: no test reached the idle state; one only checked that a
//! node was "not idle yet" seconds after it started).
//!
//! With the idle time shortened for this process (`on_demand::override_idle_after_for_tests`), a
//! consumer that has read the catalogue once:
//!
//! - goes idle: its connections close, the models it knew stay;
//! - refreshes while idle: it dials the bootstrap for the pull, and closes it again;
//! - wakes on a request, which reaches the provider through the relay;
//! - after a network change while idle, waking runs the full rebuild (the network generation
//!   moves), where a plain wake doesn't.
//!
//! In its own file: the override applies to every node of the process.
//!
//! Run:  cargo test -p openhydra-network --test on_demand_idle

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use openhydra_network::handle::NetworkHandle;
use openhydra_network::node::NodeConfig;
use openhydra_network::types::PeerRecord;

const IDLE_AFTER: Duration = Duration::from_secs(3);

fn free_port() -> u16 {
    loop {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        if std::net::UdpSocket::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

struct Relay {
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
    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

fn start_relay(dir: &Path, key: &Path, port: u16) -> Relay {
    let log = dir.join("relay.log");
    let out = std::fs::File::create(&log).unwrap();
    let tcp = format!("/ip4/127.0.0.1/tcp/{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
        .args(["--identity", key.to_str().unwrap(), "--listen", &tcp, "--external", &tcp, "--catalogue-warm-up-secs", "0"])
        .env("RUST_LOG", "openhydra_bootstrap=debug,warn")
        .env("NO_COLOR", "1")
        .stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out))
        .spawn()
        .expect("start openhydra-bootstrap");
    Relay { child, log }
}

fn wait_for(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + limit;
    while Instant::now() < end {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    done()
}

fn node(dir: &Path, name: &str, relay: &str, provides: bool) -> NetworkHandle {
    NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: Vec::new(),
        bootstrap_peers: vec![relay.to_string()],
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides,
        consumer_connection: if provides {
            openhydra_network::on_demand::ConsumerConnection::Held
        } else {
            openhydra_network::on_demand::ConsumerConnection::OnDemand
        },
        ..NodeConfig::default()
    })
    .unwrap()
}

fn idle(n: &NetworkHandle) -> bool {
    n.status().is_ok_and(|s| s.on_demand.idle)
}

fn connected_peers(n: &NetworkHandle) -> usize {
    n.status().map(|s| s.peers.len()).unwrap_or(usize::MAX)
}

#[test]
fn an_idle_consumer_closes_its_connections_pulls_while_idle_and_wakes_on_use() {
    openhydra_network::node::disable_mdns();
    openhydra_network::on_demand::override_idle_after_for_tests(IDLE_AFTER);
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("relay.key");
    let relay_id = openhydra_network::identity::Identity::load_or_create(&key).unwrap().libp2p_peer_id;
    let port = free_port();
    let relay = start_relay(dir.path(), &key, port);
    let relay_addr = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{relay_id}");

    let provider = node(dir.path(), "provider", &relay_addr, true);
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(
        wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())),
        "the provider never reserved (relay log:\n{})",
        relay.log()
    );
    provider
        .announce(PeerRecord {
            peer_id: provider.openhydra_peer_id().to_string(),
            model_id: "qwen3:8b".into(),
            host: "0.0.0.0".into(),
            port: 18001,
            libp2p_peer_id: provider_id.clone(),
            public_key: provider.public_key_hex().to_string(),
            ..Default::default()
        })
        .expect("announce");

    let consumer = node(dir.path(), "consumer", &relay_addr, false);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(item) = provider.poll_inbound(Duration::from_millis(100)) {
                    let _ = provider.respond(item.0, b"pong".to_vec());
                }
            }
        });
        // Ends the provider's loop however this closure ends: a failed assertion included, which
        // would otherwise leave the scope waiting on that loop for good.
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _stop = Stop(&done);
        let ping = || {
            let end = Instant::now() + Duration::from_secs(30);
            let mut reply = Err(String::new());
            while Instant::now() < end {
                reply = consumer.proxy_forward_timeout(provider_id.clone(), b"ping".to_vec(), Duration::from_secs(5));
                if reply.is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            reply
        };

        // It reads the catalogue once: until then it can't go idle (the list must be readable).
        assert!(
            wait_for(Duration::from_secs(30), || consumer.refresh_models().is_ok_and(|n| n >= 1)
                && consumer.status().is_ok_and(|s| s.on_demand.catalogue_supported && s.on_demand.catalogue_models >= 1)),
            "no catalogue pulled: {:?}",
            consumer.status().map(|s| s.on_demand)
        );

        // 1. Unused, it goes idle: no connection left, the models it knew kept.
        assert!(wait_for(IDLE_AFTER + Duration::from_secs(15), || idle(&consumer)), "never went idle: {:?}", consumer.status().map(|s| s.on_demand));
        assert!(wait_for(Duration::from_secs(10), || connected_peers(&consumer) == 0), "connections left open while idle: {:?}", consumer.status().map(|s| s.peers));
        assert!(consumer.known_models().unwrap().contains(&"qwen3:8b".to_string()), "the models it knew are kept");

        // 2. A refresh while idle pulls from the bootstrap (dialled for it) and closes it again.
        std::thread::sleep(Duration::from_secs(2));
        let before = consumer.status().unwrap().on_demand.catalogue_age_s.unwrap();
        assert!(before >= 2, "{before}");
        assert!(consumer.refresh_models().is_ok_and(|n| n >= 1), "refresh while idle: {:?}", consumer.refresh_models());
        let od = consumer.status().unwrap().on_demand;
        assert!(od.idle, "a pull doesn't wake the node");
        assert!(od.catalogue_age_s.is_some_and(|a| a < before), "the pull went to the bootstrap: {od:?}");
        assert!(wait_for(Duration::from_secs(10), || connected_peers(&consumer) == 0), "the pull's connection stayed open");

        // 3. A request wakes it and reaches the provider through the relay; a plain wake doesn't
        // rebuild connectivity.
        let gen = consumer.network_generation();
        assert_eq!(ping().as_deref(), Ok(&b"pong"[..]), "the request after idling (relay log:\n{})", relay.log());
        assert!(!idle(&consumer), "woken by the request");
        assert_eq!(consumer.network_generation(), gen, "no network change: no rebuild");

        // 4. A network change while idle: waking runs the full rebuild for it.
        assert!(wait_for(IDLE_AFTER + Duration::from_secs(15), || idle(&consumer)), "never went idle again");
        consumer.simulate_network_change_for_tests().unwrap();
        // The heal tick (every 5 s) notes it while idle, rather than dropping it.
        std::thread::sleep(Duration::from_secs(7));
        assert!(idle(&consumer), "a network change doesn't wake an idle node");
        let gen = consumer.network_generation();
        assert_eq!(ping().as_deref(), Ok(&b"pong"[..]), "the request after a network change while idle");
        assert!(consumer.network_generation() > gen, "waking after a network change rebuilt connectivity");
    });
}
