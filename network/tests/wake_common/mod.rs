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
    /// Connections from the node the bootstrap saw come up after the wake (its own dial-backs left out).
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

/// The connections from the node the bootstrap saw come up after the wake, until the node's next idle
/// close (22 Dec). Left out:
/// - the bootstrap's own dial-back: it dials a peer that isn't in its routing table, once an hour, and
///   whether that falls after the wake depends on when the node first came (Linux, 1 run in 4);
/// - anything after the node's idle close: with 3 s of idleness that close can fall inside the 6 s
///   watched, and a dial at the idle close is not the wake's (Linux, 1 run in 5).
fn wake_connections(boot_log: &str, me: &str) -> usize {
    let mut n = 0usize;
    for l in boot_log.lines().filter(|l| l.contains(me)) {
        if l.contains("connection closed") {
            break;
        }
        if l.contains("connection established") {
            n += 1;
        } else if l.contains("dial-back connected") {
            n = n.saturating_sub(1);
        }
    }
    n
}
