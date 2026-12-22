// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Work item D, one home connection (owner's decision of 22 Dec 2026, after the M5d load re-run):
//! after a bootstrap restart a sharing node's home comes back over QUIC first (its reservation retry
//! dials QUIC before TCP), and its TCP connection from the listening port comes back beside it (D's
//! reconnect). The node must end with exactly ONE home connection, the TCP one from its listening
//! port, holding its reservation (moved onto it, and accepted there, before the QUIC one closed);
//! closing the QUIC one must make no redial of the home by any path; and a QUIC punch to a peer must
//! still work.
//!
//! On loopback, with the real bootstrap binary (TCP and QUIC, restarted on the same ports and
//! identity). The node reaches the bootstrap's TCP port through a small forwarder the test controls,
//! held shut while the bootstrap restarts so that the home comes back over QUIC first, as on the
//! real network. D's clock is the test's.
//!
//! Run:  cargo test -p openhydra-network --test single_home_after_restart

mod punch_common;

use openhydra_network::handle::NetworkHandle;
use openhydra_network::listen_port::TcpRepairStatus;
use openhydra_network::node::NodeConfig;
use openhydra_network::punch::ManualClock;
use punch_common::{announce, free_port, request, respond_on, wait_for};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// This process's log: the punch outcome lines, D's lines, and every dial the event loop starts.
fn log() -> &'static Arc<Mutex<Vec<u8>>> {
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
            .with_env_filter(tracing_subscriber::EnvFilter::new(
                "warn,openhydra_network::punch=info,openhydra_network::listen_port=info,openhydra_network::event_loop=debug",
            ))
            .with_ansi(false)
            .with_writer(move || w.clone())
            .try_init();
        buf
    })
}

fn log_since(at: usize) -> String {
    String::from_utf8_lossy(&log().lock().unwrap()[at..]).into_owned()
}

/// The log's lines about `peer` (the last 120).
fn about(peer: &str) -> String {
    let all = log_since(0);
    let lines: Vec<&str> = all.lines().filter(|l| l.contains(peer)).collect();
    lines[lines.len().saturating_sub(120)..].join("\n")
}

fn log_len() -> usize {
    log().lock().unwrap().len()
}

/// The bootstrap binary on fixed ports with a fixed identity (so a restart is the same bootstrap).
struct Boot {
    child: Child,
    log: PathBuf,
}

impl Drop for Boot {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Boot {
    fn start(dir: &Path, n: u32, tcp: u16, quic: u16, ext_tcp: u16) -> Boot {
        let key = dir.join("boot.key");
        let log = dir.join(format!("boot-{n}.log"));
        let out = std::fs::File::create(&log).unwrap();
        let (t, q, e) = (format!("/ip4/127.0.0.1/tcp/{tcp}"), format!("/ip4/127.0.0.1/udp/{quic}/quic-v1"), format!("/ip4/127.0.0.1/tcp/{ext_tcp}"));
        let child = Command::new(env!("CARGO_BIN_EXE_openhydra-bootstrap"))
            .args(["--identity", key.to_str().unwrap(), "--listen", &t, "--listen", &q, "--external", &e, "--external", &q, "--catalogue-warm-up-secs", "0"])
            .env("RUST_LOG", "openhydra_bootstrap=debug,warn")
            .env("NO_COLOR", "1")
            .stdout(Stdio::from(out.try_clone().unwrap()))
            .stderr(Stdio::from(out))
            .spawn()
            .expect("start openhydra-bootstrap");
        Boot { child, log }
    }

    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

/// A TCP forwarder from `listen` to the bootstrap's `upstream` port; while `shut` is set, a
/// connection it accepted waits (no byte goes either way), as a TCP path that is slow to come back.
fn forwarder(listen: u16, upstream: u16, shut: Arc<AtomicBool>) {
    let l = TcpListener::bind(("127.0.0.1", listen)).expect("forwarder port");
    std::thread::spawn(move || {
        for down in l.incoming().flatten() {
            let shut = shut.clone();
            std::thread::spawn(move || {
                while shut.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(50));
                }
                let Ok(up) = TcpStream::connect(("127.0.0.1", upstream)) else { return };
                let pipe = |mut from: TcpStream, mut to: TcpStream| {
                    std::thread::spawn(move || {
                        let mut buf = [0u8; 16 * 1024];
                        loop {
                            match from.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    if to.write_all(&buf[..n]).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        let _ = to.shutdown(std::net::Shutdown::Both);
                        let _ = from.shutdown(std::net::Shutdown::Both);
                    });
                };
                pipe(down.try_clone().unwrap(), up.try_clone().unwrap());
                pipe(up, down);
            });
        }
    });
}

fn node(dir: &Path, name: &str, boot: &str, provides: bool) -> NetworkHandle {
    NetworkHandle::start(NodeConfig {
        identity_path: dir.join(format!("{name}.key")),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{}", free_port()), format!("/ip4/127.0.0.1/udp/{}/quic-v1", free_port())],
        bootstrap_peers: vec![boot.to_string()],
        public_relays: openhydra_network::relay::PublicRelays::Off,
        provides,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        ..NodeConfig::default()
    })
    .unwrap()
}

fn repair(n: &NetworkHandle) -> Option<TcpRepairStatus> {
    n.status().ok()?.punch.tcp_repair
}

/// The node's TCP connections to the home, its OWN QUIC connections to it (D's count: on loopback the
/// bootstrap's address test dials the node back over QUIC, a connection of the bootstrap's that the
/// peer list counts too), and the reservations held.
fn home_conns(n: &NetworkHandle, home: &str) -> (u32, u32, usize) {
    let Ok(s) = n.status() else { return (0, 0, 0) };
    let p = s.peers.iter().find(|p| p.peer_id == home);
    let own_quic = s.punch.tcp_repair.as_ref().map_or(0, |r| r.quic_home as u32);
    (p.map_or(0, |p| p.tcp_direct), own_quic, s.relay_reservations.len())
}

#[test]
fn after_a_bootstrap_restart_the_node_ends_with_one_home_connection_on_tcp_and_still_punches_over_quic() {
    let _ = log();
    openhydra_network::node::disable_mdns();
    openhydra_network::swarm::override_idle_connection_timeout_for_tests(Duration::from_secs(3600));
    openhydra_network::punch::set_config(openhydra_network::punch::PunchConfig::default());
    let dir = tempfile::tempdir().unwrap();
    let (btcp, bquic, fwd) = (free_port(), free_port(), free_port());
    let boot_id = openhydra_network::identity::Identity::load_or_create(&dir.path().join("boot.key")).unwrap().libp2p_peer_id.to_string();
    let shut = Arc::new(AtomicBool::new(false));
    forwarder(fwd, btcp, shut.clone());
    let mut boot = Boot::start(dir.path(), 1, btcp, bquic, fwd);
    let boot_addr = format!("/ip4/127.0.0.1/tcp/{fwd}/p2p/{boot_id}");

    let provider = Arc::new(node(dir.path(), "provider", &boot_addr, true));
    let provider_id = provider.libp2p_peer_id().to_string();
    let clock = Arc::new(ManualClock::new(5_000_000));
    provider.set_punch_clock_for_tests(clock.clone()).unwrap();
    announce(&provider);
    let _responder = respond_on(provider.clone());
    let settled = |n: &NetworkHandle| repair(n).and_then(|r| r.home).is_some_and(|h| h.listening && h.state == "ok" && h.why.is_none());
    assert!(
        wait_for(Duration::from_secs(60), || settled(&provider) && home_conns(&provider, &boot_id).2 >= 1),
        "the provider's home on the listening port with a reservation: {:?} {:?}\n{}",
        repair(&provider),
        home_conns(&provider, &boot_id),
        boot.log()
    );
    let before = repair(&provider).unwrap();

    // The restart: TCP to the bootstrap held shut, so the home comes back over QUIC first.
    shut.store(true, Ordering::Relaxed);
    drop(boot);
    std::thread::sleep(Duration::from_millis(500));
    boot = Boot::start(dir.path(), 2, btcp, bquic, fwd);
    let quic_first = wait_for(Duration::from_secs(40), || {
        let (t, q, r) = home_conns(&provider, &boot_id);
        t == 0 && q >= 1 && r >= 1
    });
    assert!(quic_first, "the home back over QUIC first with the reservation on it: {:?} {:?}\n{}", home_conns(&provider, &boot_id), repair(&provider), boot.log());
    shut.store(false, Ordering::Relaxed);

    // D's reconnect (0-60 s of jitter on D's clock), then the move and the close.
    let at_close = Arc::new(Mutex::new(None::<usize>));
    let one = wait_for(Duration::from_secs(180), || {
        clock.advance_ms(1_000);
        let Some(r) = repair(&provider) else { return false };
        if r.counters.quic_closed > before.counters.quic_closed && at_close.lock().unwrap().is_none() {
            *at_close.lock().unwrap() = Some(log_len());
        }
        let (t, q, res) = home_conns(&provider, &boot_id);
        r.counters.quic_closed > before.counters.quic_closed && t == 1 && q == 0 && res >= 1 && r.home.as_ref().is_some_and(|h| h.listening)
    });
    let r = repair(&provider).unwrap();
    assert!(one, "one home connection, on TCP from the listening port, with the reservation: {:?} {r:?}\n{}", home_conns(&provider, &boot_id), about(&boot_id));
    assert!(r.counters.reservations_moved > before.counters.reservations_moved, "the reservation was moved onto TCP: {r:?}");
    assert_eq!(r.counters.quic_moves_refused, before.counters.quic_moves_refused, "{r:?}");
    let moved_log = log_since(0);
    let accepted = moved_log.find("the reservation is on the listening-port connection").expect("the move's acceptance logged");
    let closed = moved_log.find("closing the QUIC connection to the home").expect("the close logged");
    assert!(accepted < closed, "accepted on TCP before the QUIC connection closed");
    let s = provider.status().unwrap();
    assert!(!s.relay_reservations.is_empty(), "the reservation is held: {:?}", s.relay_reservations);

    // No ping-pong: no dial of the home by any path for 45 s (three 15 s retry passes, nine heal
    // ticks), and still one connection, on TCP, with the reservation.
    let from = at_close.lock().unwrap().unwrap_or_else(log_len);
    let until = Instant::now() + Duration::from_secs(45);
    while Instant::now() < until {
        let (t, q, res) = home_conns(&provider, &boot_id);
        assert!(t == 1 && q == 0 && res >= 1, "one home connection kept: tcp={t} quic={q} reservations={res}\n{}", about(&boot_id));
        std::thread::sleep(Duration::from_millis(500));
    }
    let after = log_since(from);
    let home_dials: Vec<&str> = after.lines().filter(|l| l.contains(" dialing") && l.contains(&boot_id)).collect();
    assert!(home_dials.is_empty(), "the home was dialled again after the QUIC close:\n{}", home_dials.join("\n"));

    // A QUIC punch still works: a consumer reaches the provider through the relay and goes direct.
    let consumer = node(dir.path(), "consumer", &boot_addr, false);
    assert!(request(&consumer, &provider_id).is_ok(), "a request through the relay\n{}", boot.log());
    let direct_quic = wait_for(Duration::from_secs(40), || {
        log_since(from).lines().any(|l| l.contains("hole punch outcome") && l.contains("result=direct transport=quic_v4"))
    });
    assert!(direct_quic, "a QUIC v4 punch: {}", log_since(from).lines().filter(|l| l.contains("hole punch outcome")).collect::<Vec<_>>().join("\n"));
    // The provider's home is still one connection, on TCP (a punch's observation dial, if any, closes
    // itself within seconds).
    assert!(wait_for(Duration::from_secs(20), || home_conns(&provider, &boot_id).0 == 1 && home_conns(&provider, &boot_id).1 == 0), "{:?}", home_conns(&provider, &boot_id));
}
