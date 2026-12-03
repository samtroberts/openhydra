//! Private swarms' own protocol (fix plan workstream E, 2 Dec 2026), end to end over real
//! `openhydra-bootstrap` processes:
//!
//! - A bootstrap that doesn't speak `/openhydra/swarm/1.0.0` (one from before it) is passed over for
//!   the next; with no other, an upload and a lookup fail outright, never "no blobs" (F11).
//! - A bootstrap stopped and started again keeps its swarm blobs (D8).
//!
//! Run:  cargo test -p openhydra-network --test swarm_wire_e2e

mod phase3_common;

use openhydra_network::swarm_blob::{generate_swarm_secret, seal_blob, swarm_keys, KIND_ADVERT};
use phase3_common::*;

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

#[test]
fn an_old_bootstrap_is_passed_over_and_never_read_as_empty() {
    let dir = tempfile::tempdir().unwrap();
    // b0 stands in for a bootstrap from before the protocol.
    let (_boots, ids, ports) = bootstraps(dir.path(), 2, |i| if i == 0 { vec!["--test-no-swarm-protocol".into()] } else { Vec::new() });
    let keys = swarm_keys(&generate_swarm_secret(), 1, &"ab".repeat(32));

    // A node that knows only the old bootstrap: told so, not told "none".
    let d = node(dir.path(), "d", vec![addr(ports[0], ids[0])], false);
    wait_for(60, "D on its bootstrap", || held(&d, &ids).0, |on| on.contains(&ids[0]));
    let d_peer: libp2p::PeerId = d.libp2p_peer_id().parse().unwrap();
    let blob = seal_blob(&keys, KIND_ADVERT, &d_peer, now_ms(), b"D").unwrap();
    let put = d.swarm_client().put(blob);
    assert!(put.is_err(), "an upload nobody kept is an error: {put:?}");
    let got = d.swarm_client().get_from_bootstraps(vec![keys.tag.clone()], Vec::new());
    assert!(got.is_err(), "a lookup nobody answered is an error, not \"no blobs\": {got:?}");

    // A node that knows both: the old one is passed over for the new.
    let a = node(dir.path(), "a", vec![addr(ports[0], ids[0]), addr(ports[1], ids[1])], false);
    wait_for(60, "A on a bootstrap", || held(&a, &ids).0, |on| !on.is_empty());
    let a_peer: libp2p::PeerId = a.libp2p_peer_id().parse().unwrap();
    let blob = seal_blob(&keys, KIND_ADVERT, &a_peer, now_ms(), b"A").unwrap();
    assert_eq!(a.swarm_client().put(blob.clone()).unwrap(), "ok");
    let got = wait_for(30, "A reads it back", || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        a.swarm_client().get_from_bootstraps(vec![keys.tag.clone()], Vec::new()).unwrap_or_default()
    }, |g| !g.is_empty());
    assert_eq!(got, vec![blob]);
}

/// An owner sending more uploads than a bootstrap takes at once (its burst, then one every 5 s): the
/// ones it asks to come back later wait and go in, none fails.
#[test]
fn uploads_past_a_bootstraps_rate_wait_and_all_go_in() {
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 1, |_| Vec::new());
    let a = node(dir.path(), "a", vec![addr(ports[0], ids[0])], false);
    wait_for(60, "A on the bootstrap", || held(&a, &ids).0, |on| !on.is_empty());
    let a_peer: libp2p::PeerId = a.libp2p_peer_id().parse().unwrap();
    let started = std::time::Instant::now();
    let threads: Vec<_> = (0..20)
        .map(|_| {
            let client = a.swarm_client();
            let keys = swarm_keys(&generate_swarm_secret(), 1, &"ab".repeat(32));
            let blob = seal_blob(&keys, KIND_ADVERT, &a_peer, now_ms(), b"A").unwrap();
            std::thread::spawn(move || client.put(blob))
        })
        .collect();
    let results: Vec<Result<String, String>> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert!(results.iter().all(|r| r.as_deref() == Ok("ok")), "{results:?}");
    // 16 at once, then the rest at the bootstrap's pace (one every 5 s): some waited.
    assert!(started.elapsed() >= std::time::Duration::from_secs(5), "{:?}", started.elapsed());
}

// Stopped by SIGTERM, which Windows lacks; bootstraps run on Linux, and the periodic save the
// unit tests cover is what a Windows bootstrap would have.
#[cfg(unix)]
#[test]
fn a_restarted_bootstrap_keeps_its_swarm_blobs() {
    let dir = tempfile::tempdir().unwrap();
    let (mut boots, ids, ports) = bootstraps(dir.path(), 1, |_| Vec::new());
    let keys = swarm_keys(&generate_swarm_secret(), 1, &"ab".repeat(32));
    let a = node(dir.path(), "a", vec![addr(ports[0], ids[0])], false);
    wait_for(60, "A on the bootstrap", || held(&a, &ids).0, |on| !on.is_empty());
    let a_peer: libp2p::PeerId = a.libp2p_peer_id().parse().unwrap();
    let blob = seal_blob(&keys, KIND_ADVERT, &a_peer, now_ms(), b"A").unwrap();
    assert_eq!(a.swarm_client().put(blob.clone()).unwrap(), "ok");
    drop(a);

    // Stopped as systemd stops it: the store is saved on the way out, and read at the next start.
    let mut b0 = boots[0].take().unwrap();
    b0.stop();
    assert!(dir.path().join("b0/state/swarm_blobs.json").exists(), "saved on stop:\n{}", b0.log());
    drop(b0);
    let b0 = spawn_bootstrap(dir.path(), 0, &ports, &ids, Vec::new());
    wait_for(30, "the bootstrap is running again", || b0.log().contains("bootstrap node running"), |up| *up);
    assert!(b0.log().contains("swarm blobs loaded from the last stop"), "{}", b0.log());

    let b = node(dir.path(), "b", vec![addr(ports[0], ids[0])], false);
    wait_for(60, "B on the bootstrap", || held(&b, &ids).0, |on| !on.is_empty());
    let got = wait_for(30, "B reads what A left before the restart", || {
        std::thread::sleep(std::time::Duration::from_millis(300));
        b.swarm_client().get_from_bootstraps(vec![keys.tag.clone()], Vec::new()).unwrap_or_default()
    }, |g| !g.is_empty());
    assert_eq!(got, vec![blob]);
}
