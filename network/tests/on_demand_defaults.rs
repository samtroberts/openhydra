// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The bootstrap-scaling defaults end to end on loopback (adversarial review 29 Nov 2026): every
//! other integration test pins the old behaviour (every relay, connections held).
//!
//! - A provider (`NodeConfig::provides`, as the agent's `provide` role sets it) reserves its relay
//!   slot from start-up without announcing anything: one sharing only private or device-scoped
//!   models never announces globally, and used to stay unreachable.
//! - A consumer with the new defaults (reservations only while sharing, connections on demand)
//!   holds no reservation, reads the model list from the bootstrap, and reaches that provider
//!   through the relay.
//!
//! The relay is the real `openhydra-bootstrap`. Neither node listens on anything, so the only way
//! between them is a relay circuit.
//!
//! Run:  cargo test -p openhydra-network --test on_demand_defaults

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use openhydra_network::handle::NetworkHandle;
use openhydra_network::node::NodeConfig;
use openhydra_network::types::PeerRecord;

/// A loopback port free for both TCP and UDP (the relay listens on both).
fn free_port() -> u16 {
    loop {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        if std::net::UdpSocket::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

/// The relay server, killed when dropped.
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

    /// Reservations the relay granted `peer`.
    fn granted(&self, peer: &str) -> usize {
        self.log().lines().filter(|l| l.contains("relay reservation accepted") && l.contains(peer)).count()
    }
}

fn start_relay(dir: &Path, key: &Path, port: u16) -> Relay {
    let log = dir.join("relay.log");
    let out = std::fs::File::create(&log).unwrap();
    let tcp = format!("/ip4/127.0.0.1/tcp/{port}");
    let quic = format!("/ip4/127.0.0.1/udp/{port}/quic-v1");
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
        // No catalogue warm-up: a bootstrap answers "busy" for its first 150 s, and the test reads
        // the list at once.
        .args(["--identity", key.to_str().unwrap(), "--listen", &tcp, "--listen", &quic, "--external", &tcp, "--catalogue-warm-up-secs", "0"])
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

/// A node with no listen address whose only bootstrap and relay is `relay`, otherwise on the
/// defaults: reservations while sharing (policy B), connections on demand.
fn node(dir: &Path, name: &str, relay: &str, provides: bool) -> NetworkHandle {
    let defaults = NodeConfig::default();
    assert_eq!(defaults.reserve_relays, openhydra_network::relay::ReservePolicy::WhenSharing);
    assert_eq!(defaults.consumer_connection, openhydra_network::on_demand::ConsumerConnection::OnDemand);
    assert!(!defaults.provides);
    NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: Vec::new(),
        bootstrap_peers: vec![relay.to_string()],
        // Its own bootstrap is its only relay (no OpenHydra relays on loopback).
        public_relays: openhydra_network::relay::PublicRelays::Off,
        // As the agent's provide role sets it: a provider, holding its connections.
        provides,
        consumer_connection: if provides {
            openhydra_network::on_demand::ConsumerConnection::Held
        } else {
            defaults.consumer_connection
        },
        ..defaults
    })
    .unwrap()
}

#[test]
fn a_provider_reserves_without_announcing_and_a_default_consumer_reaches_it() {
    openhydra_network::node::disable_mdns();
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("relay.key");
    let relay_id = openhydra_network::identity::Identity::load_or_create(&key).unwrap().libp2p_peer_id;
    let port = free_port();
    let relay = start_relay(dir.path(), &key, port);
    let relay_addr = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{relay_id}");

    // The provider never announces before it has its reservation.
    let provider = node(dir.path(), "provider", &relay_addr, true);
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(
        wait_for(Duration::from_secs(60), || relay.granted(&provider_id) >= 1),
        "a provider that hasn't announced never reserved (relay log:\n{})",
        relay.log()
    );
    assert!(
        wait_for(Duration::from_secs(10), || provider.status().map(|s| !s.relay_reservations.is_empty()).unwrap_or(false)),
        "the provider knows it holds its reservation"
    );
    let ps = provider.status().unwrap();
    assert!(!ps.on_demand.idle, "a provider never goes idle");
    assert_eq!(ps.on_demand.mode, "held");

    // Now it shares a model (globally), so the bootstrap's registry lists it.
    let record = PeerRecord {
        peer_id: provider.openhydra_peer_id().to_string(),
        model_id: "qwen3:8b".into(),
        host: "0.0.0.0".into(),
        port: 18001,
        libp2p_peer_id: provider_id.clone(),
        public_key: provider.public_key_hex().to_string(),
        ..Default::default()
    };
    provider.announce(record).expect("announce");

    let consumer = node(dir.path(), "consumer", &relay_addr, false);
    let consumer_id = consumer.libp2p_peer_id().to_string();
    let cs = consumer.status().unwrap();
    assert_eq!(cs.on_demand.mode, "ondemand", "the consumer runs on the new defaults");

    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            let until = Instant::now() + Duration::from_secs(180);
            while Instant::now() < until && !done.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(item) = provider.poll_inbound(Duration::from_millis(100)) {
                    let _ = provider.respond(item.0, b"pong".to_vec());
                }
            }
        });
        // The consumer reaches the provider through the relay (retry while it connects).
        let end = Instant::now() + Duration::from_secs(60);
        let mut reply = Err(String::new());
        while Instant::now() < end {
            reply = consumer.proxy_forward_timeout(provider_id.clone(), b"ping".to_vec(), Duration::from_secs(5));
            if reply.is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(reply.as_deref(), Ok(&b"pong"[..]), "the default consumer reaches the provider (relay log:\n{})", relay.log());
    });

    // The model list, read from the bootstrap's catalogue: a pull, not gossip (adversarial review
    // 29 Nov: "at least one model from somewhere" passed with the catalogue never read).
    assert!(
        wait_for(Duration::from_secs(30), || consumer.refresh_models().is_ok_and(|n| n >= 1)
            && consumer.status().is_ok_and(|s| s.on_demand.catalogue_models >= 1)),
        "the consumer never pulled a catalogue with the provider's model: {:?} {:?}",
        consumer.refresh_models(),
        consumer.status().map(|s| s.on_demand)
    );
    let od = consumer.status().unwrap().on_demand;
    assert!(od.catalogue_supported, "the bootstrap served the catalogue: {od:?}");
    assert!(od.catalogue_age_s.is_some_and(|a| a < 30), "{od:?}");
    assert!(consumer.known_models().unwrap().contains(&"qwen3:8b".to_string()));

    // A consumer that doesn't share holds no reservation, and asked for none.
    let cs = consumer.status().unwrap();
    assert!(cs.relay_reservations.is_empty(), "a consumer holds no reservation: {:?}", cs.relay_reservations);
    assert_eq!(relay.granted(&consumer_id), 0, "the relay granted the consumer nothing (relay log:\n{})", relay.log());
}
