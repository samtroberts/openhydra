//! Private swarms v2 (2 Dec 2026), end to end over the wire: real `openhydra-bootstrap` processes and
//! agent nodes (the real event loop).
//!
//! - A member's sealed blob put on its bootstrap reaches a member on another bootstrap: the two
//!   bootstraps share swarm blobs with each other (their sync pass).
//! - A member whose bootstrap has none gets it from a member that holds it (the fallback).
//! - The bootstrap keeps a blob only from its uploader, and a lookup by another swarm's tag finds
//!   nothing.
//!
//! Run:  cargo test -p openhydra-network --test swarm_blobs_e2e

mod phase3_common;

use openhydra_network::swarm_blob::{generate_swarm_secret, open_blob, seal_blob, swarm_keys, KIND_ADVERT};
use phase3_common::*;

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64
}

#[test]
fn a_swarm_blob_crosses_bootstraps_and_members() {
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 2, |_| Vec::new());
    // A on the first bootstrap only, B on the second only.
    let a = node(dir.path(), "a", vec![addr(ports[0], ids[0])], false);
    let b = node(dir.path(), "b", vec![addr(ports[1], ids[1])], false);
    wait_for(60, "A on its bootstrap", || held(&a, &ids).0, |on| on.contains(&ids[0]));
    wait_for(60, "B on its bootstrap", || held(&b, &ids).0, |on| on.contains(&ids[1]));

    let swarm = "ab".repeat(32);
    let keys = swarm_keys(&generate_swarm_secret(), 1, &swarm);
    let a_peer: libp2p::PeerId = a.libp2p_peer_id().parse().unwrap();
    let blob = seal_blob(&keys, KIND_ADVERT, &a_peer, now_ms(), b"A serves qwen3:8b").unwrap();
    assert_eq!(a.swarm_client().put(blob.clone()).unwrap(), "ok");
    // Someone else putting A's blob: the bootstrap doesn't keep it.
    assert_eq!(b.swarm_client().put(blob.clone()).unwrap(), "not the uploader");

    // B, on the other bootstrap, reads it once the bootstraps have synced (every 2 s here).
    let got = wait_for(30, "B reads A's blob through its own bootstrap", || {
        // Not every round is answered: the bootstrap limits lookups (30 at once, then one a second),
        // and an unanswered round is an error, not "none".
        std::thread::sleep(std::time::Duration::from_millis(500));
        b.swarm_client().get_from_bootstraps(vec![keys.tag.clone()], Vec::new()).unwrap_or_default()
    }, |g| !g.is_empty());
    assert_eq!(got, vec![blob.clone()]);
    assert_eq!(open_blob(&keys, &got[0]).unwrap(), b"A serves qwen3:8b");
    // Another swarm's tag finds nothing.
    let other = swarm_keys(&generate_swarm_secret(), 1, &swarm);
    assert!(b.swarm_client().get_from_bootstraps(vec![other.tag.clone()], Vec::new()).unwrap().is_empty());

    // C's bootstrap is on its own (no peer has the blob there): C gets it from A, a member it names.
    let lone = dir.path().join("lone");
    std::fs::create_dir_all(&lone).unwrap();
    let (_lone_boot, lone_ids, lone_ports) = bootstraps(&lone, 1, |_| Vec::new());
    let c = node(dir.path(), "c", vec![addr(lone_ports[0], lone_ids[0])], false);
    wait_for(60, "C on its bootstrap", || held(&c, &lone_ids).0, |on| !on.is_empty());
    assert!(c.swarm_client().get_from_bootstraps(vec![keys.tag.clone()], Vec::new()).unwrap().is_empty(), "its bootstrap has none");
    let a_addr = wait_for(10, "A's listen address", || a.status().unwrap().listen_addrs, |l| !l.is_empty())[0].clone();
    c.dial_for_tests(a.libp2p_peer_id(), &a_addr).unwrap();
    let got = wait_for(30, "C reads A's blob from A", || {
        std::thread::sleep(std::time::Duration::from_millis(500));
        c.swarm_client().get_from_peers(vec![keys.tag.clone()], Vec::new(), vec![a.libp2p_peer_id().to_string()]).unwrap_or_default()
    }, |g| !g.is_empty());
    assert_eq!(got, vec![blob]);
}
