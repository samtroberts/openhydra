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
//! The idle-timeout override is process-wide: this test has a binary of its own (review 1 Dec).
//!
//! Run:  cargo test -p openhydra-network --test phase3_keepalive

mod phase3_common;

use std::time::{Duration, Instant};

use phase3_common::*;

#[test]
fn the_home_connection_outlives_many_idle_timeouts() {
    openhydra_network::swarm::override_idle_connection_timeout_for_tests(Duration::from_secs(4));
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 2, |_| Vec::new());
    let consumer = node(dir.path(), "consumer", (0..2).map(|i| addr(ports[i], ids[i])).collect(), false);
    let (_, home) = wait_for(60, "a home held alone", || held(&consumer, &ids), |(on, h)| on.len() == 1 && h.is_some() && on[0] == h.unwrap());
    let home = home.unwrap();
    let gen = consumer.network_generation();
    // Ten idle timeouts: the home is connected at every look, and the node never rebuilt.
    let until = Instant::now() + Duration::from_secs(40);
    while Instant::now() < until {
        let (on, h) = held(&consumer, &ids);
        assert_eq!((on, h), (vec![home], Some(home)), "the home connection dropped");
        std::thread::sleep(Duration::from_millis(250));
    }
    assert_eq!(consumer.network_generation(), gen, "no rebuild");
}
