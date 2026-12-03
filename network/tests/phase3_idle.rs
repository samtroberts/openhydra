//! Phase 3 with Phase 2b and the idle-connection timeout (1 Dec 2026, review of the missing-home
//! check): real bootstraps and agent nodes.
//!
//! - An on-demand consumer with two bootstraps (the hold rule on) goes idle, drops to no
//!   connections and stays at none: nothing of Phase 3 (moving on from a home with no connection,
//!   dialling a next home or a relay) dials while it sleeps. Used again, it reconnects to its home
//!   only.
//! - A consumer that holds its connections keeps its home connection through many idle-connection
//!   timeouts (shortened to 4 s here, 300 s in production): what holds it open is the gossip
//!   streams on a direct connection, and Kademlia's idle close never closes a bootstrap. So the
//!   missing-home check never fires in normal running: no reconnect cycle.
//!
//! The idle-after override is process-wide: this test has a binary of its own (review 1 Dec: with
//! the keep-alive test beside it, its idle timeout could apply here too).
//!
//! Run:  cargo test -p openhydra-network --test phase3_idle

mod phase3_common;

use std::time::{Duration, Instant};

use phase3_common::*;

fn connected(n: &openhydra_network::handle::NetworkHandle) -> usize {
    n.status().map(|s| s.peers.len()).unwrap_or(usize::MAX)
}

#[test]
fn an_idle_consumer_with_two_bootstraps_stays_at_no_connections_and_wakes_to_its_home() {
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3));
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 2, |_| Vec::new());
    let consumer = node_with(
        dir.path(),
        "consumer",
        (0..2).map(|i| addr(ports[i], ids[i])).collect(),
        false,
        openhydra_network::on_demand::ConsumerConnection::OnDemand,
    );
    // It must have read the model list once before it may go idle.
    wait_for(40, "a catalogue pulled", || {
        let _ = consumer.refresh_models();
        consumer.status().map(|s| s.on_demand.catalogue_supported).unwrap_or(false)
    }, |ok| *ok);
    let home = wait_for(40, "a home", || consumer.status().unwrap().home_bootstrap, |h| h.is_some()).unwrap();

    // Idle: no connection, and none for well past every Phase 3 timer (missing home 3 s, failover
    // jitter 3 s, relay dial 10 s, extras 20 s).
    wait_for(40, "idle", || consumer.status().unwrap().on_demand.idle, |i| *i);
    wait_for(15, "no connections while idle", || connected(&consumer), |n| *n == 0);
    let until = Instant::now() + Duration::from_secs(30);
    while Instant::now() < until {
        let s = consumer.status().unwrap();
        assert!(s.on_demand.idle, "woke by itself");
        assert_eq!(s.peers.len(), 0, "a connection came up while idle: {:?}", s.peers);
        std::thread::sleep(Duration::from_millis(250));
    }
    assert_eq!(consumer.status().unwrap().home_bootstrap.as_deref(), Some(home.as_str()), "the home is kept while asleep");

    // Used again, now and then (it sleeps 3 s after its last use here): it wakes to its home, and
    // any other bootstrap a lookup reached (Kademlia's own dials) closes again: it ends on its home
    // only.
    let home_id: libp2p::PeerId = home.parse().unwrap();
    let used = || {
        let _ = consumer.discover("phase3-wake");
        std::thread::sleep(Duration::from_millis(2000));
        (held(&consumer, &ids), consumer.status().unwrap().on_demand.idle)
    };
    wait_for(60, "awake, on its home only", used, |((on, h), idle)| !idle && *h == Some(home_id) && on == &vec![home_id]);
}
