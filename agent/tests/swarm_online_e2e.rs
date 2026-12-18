//! Private swarms v2 (2 Dec 2026): online enrollment end to end over real nodes on loopback. The
//! owner's node answers through its enrollment handler; the member's own running swarm loop sends its
//! join, waits while the owner hasn't approved, and collects the credentials once the owner has.
//!
//! Run:  cargo test -p openhydra-agent --test swarm_online_e2e

use std::time::{Duration, Instant};

use openhydra_agent::swarms::*;
use openhydra_network::handle::NetworkHandle;
use openhydra_network::identity::Identity;

fn start(dir: &std::path::Path, key: &std::path::Path) -> NetworkHandle {
    openhydra_network::node::disable_mdns();
    NetworkHandle::start(openhydra_network::node::NodeConfig {
        identity_path: key.to_path_buf(),
        listen_addrs: vec!["/ip4/127.0.0.1/tcp/0".into()],
        bootstrap_peers: Vec::new(),
        enable_peer_relay: false,
        enable_connection_reversal: false,
        pcp_gateway: None,
        public_relays: openhydra_network::relay::PublicRelays::Off,
        reserve_relays: openhydra_network::relay::ReservePolicy::WhenSharing,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        provides: false,
    })
    .unwrap_or_else(|e| panic!("start a node in {}: {e}", dir.display()))
}

fn wait<T>(secs: u64, what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let end = Instant::now() + Duration::from_secs(secs);
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(250));
    }
}

#[test]
fn a_member_joins_online_once_the_owner_approves() {
    let root = tempfile::tempdir().unwrap();
    let (owner_dir, member_dir) = (root.path().join("owner"), root.path().join("member"));
    std::fs::create_dir_all(&owner_dir).unwrap();
    std::fs::create_dir_all(&member_dir).unwrap();
    // The owner's node takes enrollments.
    let owner_net = start(&owner_dir, &root.path().join("owner.key"));
    openhydra_agent::swarm_sync::spawn_enroll_handler(owner_dir.clone(), owner_net.libp2p_peer_id().to_string(), owner_net.enable_enroll().unwrap());
    let swarm = create_swarm(&owner_dir, "Acme", 1_000).unwrap().swarm_public_key;
    let addrs = wait(10, "the owner's listen address", || owner_net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&owner_dir, &swarm, owner_net.libp2p_peer_id(), &addrs, 3_600_000, false, DEFAULT_MEMBER_CAPS, 0, 0, now_unix_ms()).unwrap();

    // The member saves its join; its running loop (as the gateway runs it) sends it.
    let member_key = root.path().join("member.key");
    let member_net = start(&member_dir, &member_key);
    let consumer = Identity::load_or_create(&member_key).unwrap();
    request_join(&member_dir, &invite, &consumer, None, None, "Sam's laptop", now_unix_ms()).unwrap();
    openhydra_agent::swarm_sync::spawn(
        member_dir.clone(),
        member_net.swarm_client(),
        openhydra_agent::swarm_sync::SwarmDirectory::new(),
        openhydra_agent::swarm_sync::SyncRole { consumer: Some(Identity::load_or_create(&member_key).unwrap()), provider: None, ..Default::default() },
    );
    // It reaches the owner: the request waits there, and the member is told so.
    let pk = wait(40, "the request to reach the owner", || {
        read_swarm(&owner_dir, &swarm).ok().flatten().and_then(|r| r.pending.first().map(|p| p.request.member_public_key.clone()))
    });
    wait(30, "the member to hear it is waiting", || {
        read_swarm(&member_dir, &swarm).ok().flatten().and_then(|r| r.join).filter(|j| j.last_message.contains("waiting")).map(|_| ())
    });
    // The owner approves; the member's next ask brings the credential home.
    approve_pending(&owner_dir, &swarm, &pk, None, 3600, now_unix_ms()).unwrap();
    let rec = wait(30, "the member to hold its credential", || {
        read_swarm(&member_dir, &swarm).ok().flatten().filter(|r| r.join.is_none() && r.credential.is_some())
    });
    let cred = rec.credential.unwrap();
    assert!(cred.has_capability(openhydra_network::membership::CAP_SERVE));
    assert!(cred.has_capability(openhydra_network::membership::CAP_PROVIDE), "one key, both roles: the default grant");
    assert!(rec.swarm_secret.is_some(), "the swarm secret opened with the member's key");
    assert_eq!(rec.owner_peer_id, owner_net.libp2p_peer_id(), "kept for renewals");
}
