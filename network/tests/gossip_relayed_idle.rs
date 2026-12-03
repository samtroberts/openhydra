// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The patched libp2p-gossipsub doesn't keep a relayed connection open: on a connection through a
//! relay circuit its two long-lived streams don't count for the swarm's keep-alive, and mesh
//! membership doesn't either (load test 30 Nov: gossip's streams held every connection open, so
//! relayed connections never closed and a relay filled its 4,096 circuits at 3,000 users). Direct
//! connections are as before. Here: the handler's rule, then real nodes over a real relay (the
//! bootstrap binary): after a request through the relay, the idle relayed connection closes after
//! the swarm's idle timeout and the relay frees the circuit, while the direct connection to the
//! relay stays.
//!
//! Run:  cargo test -p openhydra-network --test gossip_relayed_idle

use openhydra_network::handle::NetworkHandle;
use openhydra_network::node::NodeConfig;
use openhydra_network::types::PeerRecord;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The swarm idle timeout the test sets: 4 s, or, with OPENHYDRA_TEST_RELAYED_IDLE=production, none
/// (the production 300 s: the one-off check that an idle relayed circuit really closes after 300 s).
fn idle() -> (Duration, bool) {
    match std::env::var("OPENHYDRA_TEST_RELAYED_IDLE").as_deref() {
        Ok("production") => (openhydra_network::swarm::idle_connection_timeout(), false),
        _ => (Duration::from_secs(4), true),
    }
}

#[test]
fn mesh_membership_keeps_a_direct_connection_but_not_a_relayed_one() {
    let (direct, relayed) = libp2p::gossipsub::openhydra_relayed_keep_alive_selftest();
    assert!(direct, "a mesh peer's direct connection is kept alive, as upstream");
    assert!(!relayed, "a mesh peer's relayed connection is not");
}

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
        .env("RUST_LOG", "openhydra_bootstrap=info,warn")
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
fn an_idle_relayed_connection_closes_and_frees_its_circuit_while_the_direct_one_stays() {
    openhydra_network::node::disable_mdns();
    // Only the swarm's idle timeout may close anything here: the consumer's own on-demand idle
    // (which closes everything) is pushed out of the way.
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3600));
    let (idle, set) = idle();
    if set {
        openhydra_network::swarm::override_idle_connection_timeout_for_tests(idle);
    }
    eprintln!("swarm idle timeout {idle:?}");
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("relay.key");
    let relay_id = openhydra_network::identity::Identity::load_or_create(&key).unwrap().libp2p_peer_id.to_string();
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
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _stop = Stop(&done);

        // The consumer knows the provider (its announcement, through the relay's gossip) before
        // anything else, so the end can show it is still known after the idle close.
        let known = |c: &NetworkHandle| c.status().map(|s| s.known_providers.iter().any(|k| k.libp2p_peer_id == provider_id)).unwrap_or(false);
        // (Gossip doesn't replay to a newcomer: the provider announces again until it is heard.)
        let record = PeerRecord {
            peer_id: provider.openhydra_peer_id().to_string(),
            model_id: "qwen3:8b".into(),
            host: "0.0.0.0".into(),
            port: 18001,
            libp2p_peer_id: provider_id.clone(),
            public_key: provider.public_key_hex().to_string(),
            ..Default::default()
        };
        let end = Instant::now() + Duration::from_secs(60);
        while !known(&consumer) && Instant::now() < end {
            let _ = provider.announce(record.clone());
            std::thread::sleep(Duration::from_secs(2));
        }
        assert!(known(&consumer), "the consumer never learned of the provider: {:?}", consumer.status().map(|s| (s.known_providers, s.on_demand)));

        // A request through the relay: the relayed connection (and its circuit) comes up.
        let end = Instant::now() + Duration::from_secs(30);
        let mut reply = Err(String::new());
        while Instant::now() < end {
            reply = consumer.proxy_forward_timeout(provider_id.clone(), b"ping".to_vec(), Duration::from_secs(5));
            if reply.is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
        assert_eq!(reply.as_deref(), Ok(&b"pong"[..]), "the request through the relay (relay log:\n{})", relay.log());
        let p = path(&consumer, &provider_id);
        assert_eq!(p.as_deref(), Some("relay"), "the request went through the relay, not direct");
        let accepted = relay.log().matches("relay circuit request accepted").count();
        assert!(accepted >= 1, "the relay carried a circuit");

        // Then nothing: the relayed connection closes once idle, and the relay frees the circuit.
        let t0 = Instant::now();
        assert!(
            wait_for(idle * 5, || path(&consumer, &provider_id).is_none()),
            "the idle relayed connection is still open {:?} after the last request (idle timeout {idle:?}): {:?}",
            t0.elapsed(),
            consumer.status().map(|s| s.peers.into_iter().map(|p| (p.peer_id, p.path)).collect::<Vec<_>>())
        );
        let closed_after = t0.elapsed();
        eprintln!("RELAYED-IDLE: the idle relayed connection closed {closed_after:?} after the last request (timeout {idle:?})");
        assert!(closed_after >= idle - Duration::from_millis(500), "it waited for the idle timeout ({closed_after:?})");
        assert!(
            wait_for(Duration::from_secs(10), || relay.log().matches("relay circuit closed").count() >= accepted),
            "the relay freed the circuit (relay log:\n{})",
            relay.log()
        );

        // The provider closed idle is not a lost provider (adversarial review 30 Nov: the close was
        // taken for a loss, the provider dropped from routing and, after the 30 s grace, from the
        // consumer's known providers until its next announcement, 2 min apart). Its announcement
        // was at the start; well past the grace it is still known.
        assert!(known(&consumer), "known right after the close");
        std::thread::sleep(Duration::from_secs(45));
        assert!(known(&consumer), "the provider is still a known provider 45 s after its idle relayed connection closed");

        // The direct connections to the relay are as before: still open, well past the idle timeout.
        std::thread::sleep(if set { idle * 2 } else { Duration::from_secs(30) });
        assert_eq!(path(&consumer, &relay_id).as_deref(), Some("direct"), "the consumer's direct connection to the relay stays");
        assert_eq!(path(&provider, &relay_id).as_deref(), Some("direct"), "the provider's direct connection to the relay stays");
    });
}
