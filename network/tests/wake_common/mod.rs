//! Shared by `wake_home_dial.rs` and `wake_home_dial_off.rs` (Q3a, 22 Dec 2026): an on-demand consumer
//! with one bootstrap sleeps past the 15 s bootstrap retry's deadline, then is used again; what it
//! dialled to its home after the wake, from its own log and the bootstrap's.
#![allow(dead_code)]

use std::io::Write;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::phase3_common::*;

/// The node's log (this process's), at info for the event loop.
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
            .with_env_filter(tracing_subscriber::EnvFilter::new("warn,openhydra_network::event_loop=info"))
            .with_ansi(false)
            .with_writer(move || w.clone())
            .try_init();
        buf
    })
}

fn log_len() -> usize {
    log().lock().unwrap().len()
}

fn log_since(at: usize) -> String {
    String::from_utf8_lossy(&log().lock().unwrap()[at..]).into_owned()
}

pub struct Wake {
    /// The wake's own line was logged.
    pub woke: bool,
    /// The 15 s retry's dials to the home after the wake.
    pub retry_dials: usize,
    /// Connections from the node the bootstrap accepted after the wake ([`wake_connections`]).
    pub connections: usize,
    pub node_log: String,
    pub boot_log: String,
}

pub fn sleep_then_wake() -> Wake {
    let _ = log();
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3));
    let dir = tempfile::tempdir().unwrap();
    let (boots, ids, ports) = bootstraps(dir.path(), 1, |_| Vec::new());
    let boot = boots[0].as_ref().unwrap();
    let consumer = node_with(dir.path(), "consumer", vec![addr(ports[0], ids[0])], false, openhydra_network::on_demand::ConsumerConnection::OnDemand);
    let me = openhydra_network::identity::Identity::load_or_create(&dir.path().join("consumer").join("node.key")).unwrap().keypair.public().to_peer_id().to_string();
    // It must have read the model list once before it may go idle.
    wait_for(40, "a catalogue pulled", || {
        let _ = consumer.refresh_models();
        consumer.status().map(|s| s.on_demand.catalogue_supported).unwrap_or(false)
    }, |ok| *ok);
    wait_for(40, "idle", || consumer.status().unwrap().on_demand.idle, |i| *i);
    wait_for(15, "no connections while idle", || consumer.status().map(|s| s.peers.len()).unwrap_or(usize::MAX), |n| *n == 0);
    // Asleep past the retry's 15 s deadline (it ran out while idle: the condition of the race).
    let until = Instant::now() + Duration::from_secs(20);
    while Instant::now() < until {
        assert!(consumer.status().unwrap().on_demand.idle, "woke by itself");
        std::thread::sleep(Duration::from_millis(250));
    }
    let (node_at, boot_at) = (log_len(), boot.log().len());
    // Used again: the wake.
    let _ = consumer.discover("q3a-wake");
    std::thread::sleep(Duration::from_secs(6));
    let node_log = log_since(node_at);
    let boot_log = boot.log().get(boot_at..).unwrap_or_default().to_string();
    let home = ids[0].to_string();
    Wake {
        woke: node_log.contains("on-demand: used again"),
        retry_dials: node_log.lines().filter(|l| l.contains("bootstrap_retry: re-dialing") && l.contains(&home)).count(),
        connections: wake_connections(&boot_log, &me),
        node_log,
        boot_log,
    }
}

/// The connections the node opened to the bootstrap after the wake, as the bootstrap saw them: the
/// TCP connections its listener accepted, until it logs the node's first connection close (the node's
/// next idle close). Only the node dials this bootstrap (one bootstrap, no peers, one node), so every
/// connection accepted is the node's. Left out, because the bootstrap opens them itself (outbound:
/// no "incoming connection" line):
/// - its dial-back to a peer that isn't in its routing table, once an hour; whether that falls after
///   the wake depends on when the node first came (22 Dec, Linux, 1 run in 4);
/// - its AutoNAT v2 dial-back (23 Dec: CI on Linux and Windows; 3 runs in 72 on the Linux build
///   machine with extra logging). The node's address test ticks every 10 s and its heal tick, which
///   runs the idle close, every 5 s, both counted from its start, so in this test a probe goes out a
///   few milliseconds before the idle close, about 4.7 s after the wake. When the bootstrap's
///   dial-back connected before the node's close reached it, the count before 23 Dec ("connection
///   established" lines less "dial-back connected" ones) made it a second connection.
///
/// Anything after the idle close is left out too: a connection then is not the wake's (22 Dec, Linux,
/// 1 run in 5). The race this test guards (the wake's dial and the retry's, within milliseconds of the
/// wake) is two accepted connections well before it.
fn wake_connections(boot_log: &str, me: &str) -> usize {
    let mut n = 0usize;
    for l in boot_log.lines() {
        if l.contains(me) && l.contains("connection closed") {
            break;
        }
        if l.contains("openhydra_bootstrap: incoming connection local_addr=") {
            n += 1;
        }
    }
    n
}
