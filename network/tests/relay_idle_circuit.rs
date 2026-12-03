// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The patched libp2p-relay ends a circuit that carries next to nothing (`--circuit-idle-secs`,
//! `--circuit-idle-min-bytes`; 30 Nov 2026): agents from before the 30 Nov fixes never close an idle
//! relayed connection, and held a relay's circuit slots for up to an hour. Real nodes over the real
//! bootstrap binary, their own idle timeout pushed out of the way so only the relay can close
//! anything: an idle circuit is ended (and counted), one with steady traffic stays, and a request
//! after the cut goes through on a new circuit.
//!
//! Run:  cargo test -p openhydra-network --test relay_idle_circuit

use openhydra_network::handle::NetworkHandle;
use openhydra_network::node::NodeConfig;
use openhydra_network::types::PeerRecord;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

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
        .args(["--identity", key.to_str().unwrap(), "--listen", &tcp, "--external", &tcp, "--catalogue-warm-up-secs", "0", "--circuit-idle-secs", "3", "--circuit-idle-min-bytes", "2048"])
        .env("RUST_LOG", "openhydra_bootstrap=info,oh_relay_circuit=debug,warn")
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
    // No listen addresses: the two nodes can only reach each other through the relay (no direct
    // connection, no hole punch on one host), as behind two NATs.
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

/// The path `from` holds to `to` (`None`: not connected).
fn path(from: &NetworkHandle, to: &str) -> Option<String> {
    from.status().ok()?.peers.into_iter().find(|p| p.peer_id == to).map(|p| p.path)
}


#[test]
fn the_relay_ends_an_idle_circuit_keeps_a_busy_one_and_a_later_request_still_goes() {
    openhydra_network::node::disable_mdns();
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3600));
    openhydra_network::swarm::override_idle_connection_timeout_for_tests(Duration::from_secs(3600));
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("relay.key");
    let relay_id = openhydra_network::identity::Identity::load_or_create(&key).unwrap().libp2p_peer_id.to_string();
    let port = free_port();
    let relay = start_relay(dir.path(), &key, port);
    let relay_addr = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{relay_id}");
    let provider = node(dir.path(), "provider", &relay_addr, true);
    let provider_id = provider.libp2p_peer_id().to_string();
    assert!(wait_for(Duration::from_secs(60), || provider.status().is_ok_and(|s| !s.relay_reservations.is_empty())), "no reservation:\n{}", relay.log());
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
        .unwrap();
    let consumer = node(dir.path(), "consumer", &relay_addr, false);
    let done = std::sync::atomic::AtomicBool::new(false);
    let idle_closes = |r: &Relay| r.log().matches("Circuit idle").count();
    std::thread::scope(|s| {
        s.spawn(|| {
            while !done.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(item) = provider.poll_inbound(Duration::from_millis(100)) {
                    let _ = provider.respond(item.0, vec![b'r'; 4096]);
                }
            }
        });
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _stop = Stop(&done);
        let request = || {
            let end = Instant::now() + Duration::from_secs(30);
            let mut reply = Err(String::new());
            while Instant::now() < end {
                reply = consumer.proxy_forward_timeout(provider_id.clone(), vec![b'q'; 4096], Duration::from_secs(5));
                if reply.is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            reply
        };

        // Busy: a request every second for 12 s (4 windows of 3 s) keeps the circuit.
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(12) {
            assert!(request().is_ok(), "a request through the relay (log:\n{})", relay.log());
            assert_eq!(path(&consumer, &provider_id).as_deref(), Some("relay"));
            std::thread::sleep(Duration::from_secs(1));
        }
        assert_eq!(idle_closes(&relay), 0, "a busy circuit was ended as idle:\n{}", relay.log());

        // Then idle: the relay ends the circuit within a window or two.
        assert!(wait_for(Duration::from_secs(15), || idle_closes(&relay) >= 1), "the idle circuit was not ended by the relay:\n{}", relay.log());
        assert!(wait_for(Duration::from_secs(10), || path(&consumer, &provider_id).is_none()), "the relayed connection went with its circuit");

        // A later request still goes, on a new circuit.
        assert!(request().is_ok(), "a request after the cut (log:\n{})", relay.log());
        assert_eq!(path(&consumer, &provider_id).as_deref(), Some("relay"));
    });
}
