//! Private swarms, the fix plan's phase-2 integration test (2 Dec 2026): a real `openhydra-bootstrap`
//! process and agent nodes on loopback, each running the swarm loop as the gateway and provider do.
//!
//! - Owner O; members A and B join with an invite that approves by itself; each serves a model.
//!   O, A and B each see the others' models; X, the owner of another swarm, sees none of them, and
//!   they none of X's.
//! - O revokes B: A refuses B's credential and drops B's model, within a bounded time.
//! - O rotates the swarm's root: A renews on its own, onto the new root; the revocation still holds.
//!
//! Run:  cargo test -p openhydra-agent --test swarm_integration_e2e

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use openhydra_agent::swarm_sync::{spawn_enroll_handler, spawn_every, SwarmDirectory, SyncRole};
use openhydra_agent::swarms::*;
use openhydra_network::handle::NetworkHandle;
use openhydra_network::identity::Identity;

/// Passes this fast here (60 s in use).
const TICK: Duration = Duration::from_secs(2);

struct Bootstrap(Child);

impl Drop for Bootstrap {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The bootstrap binary, built if need be (it is the network crate's, not this one's).
fn bootstrap_bin() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let status = Command::new(env!("CARGO"))
        .args(["build", "-p", "openhydra-network", "--bin", "openhydra-bootstrap"])
        .current_dir(&root)
        .status()
        .expect("run cargo build");
    assert!(status.success(), "build openhydra-bootstrap");
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| root.join("target"));
    target.join("debug").join(format!("openhydra-bootstrap{}", std::env::consts::EXE_SUFFIX))
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn start_bootstrap(dir: &Path, extra: &[&str]) -> (Bootstrap, String) {
    let key = dir.join("bootstrap.key");
    let id = Identity::load_or_create(&key).unwrap().libp2p_peer_id;
    let port = free_port();
    let log = dir.join("bootstrap.log");
    let file = std::fs::File::create(&log).unwrap();
    let child = Command::new(bootstrap_bin())
        .args(["--identity", key.to_str().unwrap(), "--listen", &format!("/ip4/127.0.0.1/tcp/{port}")])
        .args(["--external", &format!("/ip4/127.0.0.1/tcp/{port}"), "--state-dir", dir.join("state").to_str().unwrap()])
        .args(["--catalogue-warm-up-secs", "0"])
        .args(extra)
        .env("RUST_LOG", "info")
        .env_remove("STATE_DIRECTORY")
        .stdout(Stdio::from(file.try_clone().unwrap()))
        .stderr(Stdio::from(file))
        .spawn()
        .expect("start openhydra-bootstrap");
    wait(30, "the bootstrap to run", || std::fs::read_to_string(&log).ok().filter(|l| l.contains("bootstrap node running")).map(|_| ()));
    (Bootstrap(child), format!("/ip4/127.0.0.1/tcp/{port}/p2p/{id}"))
}

fn start_node(key: &Path, bootstrap: &str) -> NetworkHandle {
    openhydra_network::node::disable_mdns();
    NetworkHandle::start(openhydra_network::node::NodeConfig {
        identity_path: key.to_path_buf(),
        listen_addrs: vec!["/ip4/127.0.0.1/tcp/0".into()],
        bootstrap_peers: vec![bootstrap.to_string()],
        enable_peer_relay: false,
        enable_connection_reversal: false,
        pcp_gateway: None,
        public_relays: openhydra_network::relay::PublicRelays::Off,
        reserve_relays: openhydra_network::relay::ReservePolicy::WhenSharing,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        provides: true,
    })
    .expect("start a node")
}

fn wait<T>(secs: u64, what: &str, mut f: impl FnMut() -> Option<T>) -> T {
    let end = Instant::now() + Duration::from_secs(secs);
    loop {
        if let Some(v) = f() {
            return v;
        }
        assert!(Instant::now() < end, "timed out after {secs} s waiting for {what}");
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// The names these tests' members serve, in the owner's catalogue (fix plan D: only catalogue names
/// route; the owner's own bound models join it on their own).
fn catalogue(dir: &Path, swarm: &str) {
    let add = ["model-a", "model-b", "model-c", "model-d"].iter().map(|n| openhydra_network::swarm_blob::CatalogueEntry { name: n.to_string(), canonical_id: String::new(), digest: String::new() }).collect();
    catalogue_change(dir, swarm, add, &[], now_unix_ms()).unwrap();
}

/// A participant: its swarms folder, its node, and its loop's view of the swarm's models.
struct Peer {
    dir: PathBuf,
    key: PathBuf,
    id: Identity,
    net: NetworkHandle,
    directory: Arc<SwarmDirectory>,
}

impl Peer {
    fn new(root: &Path, name: &str, bootstrap: &str) -> Peer {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let key = root.join(format!("{name}.key"));
        let net = start_node(&key, bootstrap);
        Peer { dir, id: Identity::load_or_create(&key).unwrap(), key, net, directory: SwarmDirectory::new() }
    }

    /// Run the swarm loop as a gateway and a provider on one key do, serving `model` to every swarm.
    fn run(&self, model: &'static str) {
        let models: Arc<dyn Fn(&str, bool) -> Vec<String> + Send + Sync> = Arc::new(move |_, _| vec![model.to_string()]);
        let load = || Identity::load_or_create(&self.key).unwrap();
        let role = SyncRole { consumer: Some(load()), provider: Some((load(), models)), ..Default::default() };
        spawn_every(self.dir.clone(), self.net.swarm_client(), self.directory.clone(), role, TICK);
    }

    fn sees(&self, model: &str) -> bool {
        !self.directory.providers_for(model, now_unix_ms()).is_empty()
    }

    fn pk(&self) -> String {
        openhydra_network::membership::keypair_public_hex(&self.id.keypair).unwrap()
    }
}

#[test]
fn a_swarm_lives_revokes_and_rotates_its_root_over_a_real_bootstrap() {
    let root = tempfile::tempdir().unwrap();
    let bdir = root.path().join("boot");
    std::fs::create_dir_all(&bdir).unwrap();
    let (_boot, baddr) = start_bootstrap(&bdir, &[]);

    // O owns the swarm and takes enrollments; an invite that approves two devices by itself.
    let o = Peer::new(root.path(), "o", &baddr);
    spawn_enroll_handler(o.dir.clone(), o.net.libp2p_peer_id().to_string(), o.net.enable_enroll().unwrap());
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    catalogue(&o.dir, &swarm);
    let addrs = wait(10, "O's listen address", || o.net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&o.dir, &swarm, o.net.libp2p_peer_id(), &addrs, 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 2, now_unix_ms()).unwrap();
    o.run("model-o");

    // A and B join and serve.
    let (a, b) = (Peer::new(root.path(), "a", &baddr), Peer::new(root.path(), "b", &baddr));
    for (p, model) in [(&a, "model-a"), (&b, "model-b")] {
        request_join(&p.dir, &invite, &p.id, None, None, "a device", now_unix_ms()).unwrap();
        p.run(model);
    }
    for p in [&a, &b] {
        wait(60, "a member to join", || read_swarm(&p.dir, &swarm).ok().flatten().filter(|r| r.join.is_none() && r.credential.is_some()).map(|_| ()));
    }

    // X owns another swarm and serves model-x to it.
    let x = Peer::new(root.path(), "x", &baddr);
    create_swarm(&x.dir, "Other", now_unix_ms()).unwrap();
    x.run("model-x");

    // Each member sees the others' models; O sees both; nobody sees across swarms.
    wait(90, "O, A and B to see each other's models", || {
        (o.sees("model-a") && o.sees("model-b") && a.sees("model-b") && a.sees("model-o") && b.sees("model-a")).then_some(())
    });
    assert!(!o.sees("model-x") && !a.sees("model-x"), "another swarm's model never reaches us");
    assert!(!x.sees("model-a") && !x.sees("model-o"), "nor ours them");

    // O revokes B: within a bounded time A refuses B and drops its model.
    let b_cred = read_swarm(&b.dir, &swarm).unwrap().unwrap().credential.unwrap();
    let revoked_at = Instant::now();
    revoke_member(&o.dir, &swarm, &b.pk()).unwrap();
    let auth = SwarmAuthorizer::new(a.dir.clone());
    let b_peer = b.id.libp2p_peer_id.to_string();
    wait(60, "A to refuse B", || auth.authorize(Some(&b_cred), &b_peer, now_unix_ms()).is_err().then_some(()));
    wait(30, "A to drop B's model", || (!a.sees("model-b")).then_some(()));
    eprintln!("revocation reached A in {:?}", revoked_at.elapsed());

    // O rotates the root: A renews onto it by itself; B stays refused.
    let new_root = rotate_root(&o.dir, &swarm, now_unix_ms()).unwrap();
    wait(90, "A to renew onto the new root", || {
        read_swarm(&a.dir, &swarm).ok().flatten().and_then(|r| r.credential).filter(|c| c.issuer_key == new_root).map(|_| ())
    });
    assert!(auth.authorize(Some(&b_cred), &b_peer, now_unix_ms()).is_err(), "still refused after the rotation");
    let a_cred = read_swarm(&a.dir, &swarm).unwrap().unwrap().credential.unwrap();
    let a_peer = a.id.libp2p_peer_id.to_string();
    SwarmAuthorizer::new(o.dir.clone()).authorize(Some(&a_cred), &a_peer, now_unix_ms()).unwrap();
}

/// A hostile bootstrap (fix plan, phase-2 gate): it withholds every revocation list and every notice
/// that the secret moved (so a member isn't sent to renew, where the reply would bring the list), and
/// lies about the time by a day. A member still learns the revocation: it asks the owner's node
/// directly every few passes, whatever the bootstrap says. The wrong time changes no decision
/// (credentials are checked against the local clock).
#[test]
fn a_hostile_bootstrap_cant_hide_a_revocation_or_move_the_clock() {
    let root = tempfile::tempdir().unwrap();
    let bdir = root.path().join("boot");
    std::fs::create_dir_all(&bdir).unwrap();
    let day = (24 * 3600 * 1000).to_string();
    let (_boot, baddr) = start_bootstrap(&bdir, &["--test-swarm-withhold-kind", "2,4", "--test-clock-offset-ms", &day]);
    let o = Peer::new(root.path(), "o", &baddr);
    spawn_enroll_handler(o.dir.clone(), o.net.libp2p_peer_id().to_string(), o.net.enable_enroll().unwrap());
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    catalogue(&o.dir, &swarm);
    let addrs = wait(10, "O's listen address", || o.net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&o.dir, &swarm, o.net.libp2p_peer_id(), &addrs, 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 2, now_unix_ms()).unwrap();
    o.run("model-o");
    let (a, b) = (Peer::new(root.path(), "a", &baddr), Peer::new(root.path(), "b", &baddr));
    for (p, model) in [(&a, "model-a"), (&b, "model-b")] {
        request_join(&p.dir, &invite, &p.id, None, None, "a device", now_unix_ms()).unwrap();
        p.run(model);
    }
    wait(90, "A to see B's model", || a.sees("model-b").then_some(()));
    let b_cred = read_swarm(&b.dir, &swarm).unwrap().unwrap().credential.unwrap();
    let auth = SwarmAuthorizer::new(a.dir.clone());
    let b_peer = b.id.libp2p_peer_id.to_string();
    auth.authorize(Some(&b_cred), &b_peer, now_unix_ms()).unwrap();
    revoke_member(&o.dir, &swarm, &b.pk()).unwrap();
    wait(90, "A to refuse B though the bootstrap withholds the list", || auth.authorize(Some(&b_cred), &b_peer, now_unix_ms()).is_err().then_some(()));
    assert!(read_swarm(&a.dir, &swarm).unwrap().unwrap().revocations.revoked().contains(&b.pk()));
}

/// Fix plan B, the rest of its "proves it" list over a real bootstrap:
/// - a member offline across three revocations (each moving the secret) catches up within one pass
///   of its loop, reading under its old tag what the owner put there;
/// - junk a revoked member puts under that old tag (forged lists in many parts, adverts) doesn't
///   hide the owner's list;
/// - revoke, then take the owner offline: a provider refuses the revoked key from what the
///   bootstrap holds (the owner can't be asked any more).
#[test]
fn an_offline_member_catches_up_through_junk_and_a_revocation_outlives_the_owner() {
    use openhydra_network::swarm_blob::{seal_blob, seal_blob_part, KIND_ADVERT, KIND_REVOCATIONS};

    let root = tempfile::tempdir().unwrap();
    let bdir = root.path().join("boot");
    std::fs::create_dir_all(&bdir).unwrap();
    let (_boot, baddr) = start_bootstrap(&bdir, &[]);
    let o = Peer::new(root.path(), "o", &baddr);
    spawn_enroll_handler(o.dir.clone(), o.net.libp2p_peer_id().to_string(), o.net.enable_enroll().unwrap());
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    catalogue(&o.dir, &swarm);
    let addrs = wait(10, "O's listen address", || o.net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&o.dir, &swarm, o.net.libp2p_peer_id(), &addrs, 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 2, now_unix_ms()).unwrap();
    o.run("model-o");
    let (a, b) = (Peer::new(root.path(), "a", &baddr), Peer::new(root.path(), "b", &baddr));
    for (p, model) in [(&a, "model-a"), (&b, "model-b")] {
        request_join(&p.dir, &invite, &p.id, None, None, "a device", now_unix_ms()).unwrap();
        p.run(model);
    }
    // C joins by hand (copy-paste) and then stays offline: its loop doesn't run yet.
    let c = Peer::new(root.path(), "c", &baddr);
    let req = build_enrollment_request(&c.id, &swarm, "c", now_unix_ms()).unwrap();
    let ok = approve_member(&o.dir, &swarm, &req.magnet, "c", 3600 * 24 * 30, now_unix_ms()).unwrap();
    accept_credential(&c.dir, &c.id, &ok.magnet, "", now_unix_ms()).unwrap();
    let c_epoch = read_swarm(&c.dir, &swarm).unwrap().unwrap().secret_epoch;
    wait(90, "A to see B's model", || a.sees("model-b").then_some(()));

    // Three revocations while C is offline, each moving the secret (as the batch would a minute on).
    let outsider = || openhydra_network::membership::keypair_public_hex(&openhydra_network::identity::Identity::load_or_create(&tempfile::tempdir().unwrap().path().join("k")).unwrap().keypair).unwrap();
    let revoked = [outsider(), b.pk(), outsider()];
    for key in &revoked {
        let before = read_swarm(&o.dir, &swarm).unwrap().unwrap().secret_epoch;
        revoke_member(&o.dir, &swarm, key).unwrap();
        // The first of a burst moves it at once; the next are batched a minute on: run the batch.
        let due = read_swarm(&o.dir, &swarm).unwrap().unwrap().rotate_due_at;
        if due != 0 {
            assert!(rotate_if_due(&o.dir, &swarm, due).unwrap());
        }
        assert_eq!(read_swarm(&o.dir, &swarm).unwrap().unwrap().secret_epoch, before + 1, "the secret moves");
    }
    assert_eq!(read_swarm(&o.dir, &swarm).unwrap().unwrap().secret_epoch, c_epoch + 3);

    // B, revoked, still knows C's old secret: it fills that tag with junk (forged lists of a high
    // version in many parts, a later kind, an advert), as much as the bootstrap takes from it at once.
    let old_keys = read_swarm(&c.dir, &swarm).unwrap().unwrap().swarm_keys().unwrap();
    let b_client = b.net.swarm_client();
    let forged = serde_json::to_vec(&serde_json::json!({"swarm_public_key": swarm, "version": 999, "issued_at": now_unix_ms(), "part": 0, "parts": 1, "revoked_members": [], "signer_key": b.pk(), "signature": "AAAA"})).unwrap();
    let mut put = 0;
    for part in 0..7u16 {
        for blob in [
            seal_blob_part(&old_keys, KIND_REVOCATIONS, part, 7, &b.id.libp2p_peer_id, now_unix_ms(), &forged).unwrap(),
            seal_blob_part(&old_keys, 9, part, 7, &b.id.libp2p_peer_id, now_unix_ms(), b"junk").unwrap(),
        ] {
            put += usize::from(b_client.put(blob).is_ok_and(|r| r == "ok"));
        }
    }
    put += usize::from(b_client.put(seal_blob(&old_keys, KIND_ADVERT, &b.id.libp2p_peer_id, now_unix_ms(), b"junk").unwrap()).is_ok_and(|r| r == "ok"));
    assert_eq!(put, 15, "the junk went in");

    // C comes online: within one pass (its first is 5 s after start) it holds all three.
    let started = Instant::now();
    c.run("model-c");
    wait(20, "C to catch up on the three revocations", || {
        let r = read_swarm(&c.dir, &swarm).ok().flatten()?;
        revoked.iter().all(|k| r.revocations.revoked().contains(k)).then_some(())
    });
    eprintln!("C caught up in {:?}", started.elapsed());

    // Revoke once more, and once the owner's list is on the bootstrap, take the owner offline. D, a
    // provider that joined just before and whose loop starts only now, can't ask the owner: it
    // refuses the key from what the bootstrap holds.
    let d = Peer::new(root.path(), "d", &baddr);
    let req = build_enrollment_request(&d.id, &swarm, "d", now_unix_ms()).unwrap();
    let ok = approve_member(&o.dir, &swarm, &req.magnet, "d", 3600 * 24 * 30, now_unix_ms()).unwrap();
    accept_credential(&d.dir, &d.id, &ok.magnet, "", now_unix_ms()).unwrap();
    let last = outsider();
    let t = now_unix_ms();
    revoke_member(&o.dir, &swarm, &last).unwrap();
    let tag = read_swarm(&o.dir, &swarm).unwrap().unwrap().swarm_keys().unwrap().tag.clone();
    assert_eq!(read_swarm(&d.dir, &swarm).unwrap().unwrap().swarm_keys().unwrap().tag.clone(), tag, "D reads the current tag");
    let o_peer = o.net.libp2p_peer_id().to_string();
    wait(30, "the owner's new list on the bootstrap", || {
        let got = a.net.swarm_client().get_from_bootstraps(vec![tag.clone()], vec![o_peer.clone()]).ok()?;
        got.iter().any(|b| b.kind == KIND_REVOCATIONS && b.issued_at_ms >= t).then_some(())
    });
    o.net.departure_handle().depart(Duration::from_secs(5)).unwrap();
    let offline_at = Instant::now();
    d.run("model-d");
    wait(60, "D to refuse the key with the owner offline", || {
        read_swarm(&d.dir, &swarm).ok().flatten()?.revocations.revoked().contains(&last).then_some(())
    });
    eprintln!("D refused it {:?} after the owner went offline", offline_at.elapsed());
    wait(60, "A too", || read_swarm(&a.dir, &swarm).ok().flatten()?.revocations.revoked().contains(&last).then_some(()));
}

/// An agent process (`openhydra-agent`, this crate's binary) on `key`, then `role_args`; its output
/// to `log`. Stopped (SIGTERM where there is one, then killed) when dropped.
struct Agent(Child);

impl Drop for Agent {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_agent(key: &Path, bootstrap: &str, role_args: &[&str], log: &Path) -> Agent {
    let file = std::fs::File::create(log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(["--identity", key.to_str().unwrap(), "--listen", &format!("/ip4/127.0.0.1/tcp/{}", free_port())])
        .args(["--bootstrap", bootstrap, "--public-relays", "off", "--no-mdns"])
        .args(role_args)
        .env("RUST_LOG", "openhydra_agent=info,warn")
        .env_remove("OPENHYDRA_API_KEY")
        .stdout(Stdio::from(file.try_clone().unwrap()))
        .stderr(Stdio::from(file))
        .spawn()
        .expect("start openhydra-agent");
    Agent(child)
}

/// Fix plan G, K (phase 3): one device as the desktop runs it, in separate processes on one swarms
/// folder: the app saves the join (both keys bound into one device), the gateway and the provider
/// each run the swarm loop. One join reaches the owner (one device, one use of the invite), one
/// process leads at a time (the gateway, preferred), and the provider takes over at once when the
/// gateway stops.
#[test]
fn one_device_in_three_processes_joins_once_with_one_leader() {
    let root = tempfile::tempdir().unwrap();
    let bdir = root.path().join("boot");
    std::fs::create_dir_all(&bdir).unwrap();
    let (_boot, baddr) = start_bootstrap(&bdir, &[]);

    // O owns the swarm; an invite that lets one device in by itself.
    let o = Peer::new(root.path(), "o", &baddr);
    spawn_enroll_handler(o.dir.clone(), o.net.libp2p_peer_id().to_string(), o.net.enable_enroll().unwrap());
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    catalogue(&o.dir, &swarm);
    let addrs = wait(10, "O's listen address", || o.net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&o.dir, &swarm, o.net.libp2p_peer_id(), &addrs, 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 1, now_unix_ms()).unwrap();

    // The device: one swarms folder, a gateway key and a provider key. The app saves the join.
    let m = root.path().join("device");
    std::fs::create_dir_all(&m).unwrap();
    let (gkey, pkey) = (root.path().join("gateway.key"), root.path().join("provider.key"));
    let (g_id, p_id) = (Identity::load_or_create(&gkey).unwrap(), Identity::load_or_create(&pkey).unwrap());
    request_join(&m, &invite, &g_id, Some(&p_id), None, "laptop", now_unix_ms()).unwrap();

    // The provider starts first (it leads while no gateway runs), then the gateway. Its engine is
    // named, and answers nothing: with no `--engine-kind` the provider scans the standard ports
    // instead (`--engine` is ignored then), and on a machine with no engine there it exits at once
    // (20 Dec: this failed on every Linux and Windows run, and passed on a Mac running Ollama).
    // `llama-cpp`, not `ollama`: a stopped Ollama system service would stop the provider too.
    let mdir = m.to_str().unwrap();
    let provide_args = ["provide", "--swarms-dir", mdir, "--engine-kind", "llama-cpp", "--engine", "http://127.0.0.1:9"];
    let mut provider = Some(start_agent(&pkey, &baddr, &provide_args, &root.path().join("provider.log")));
    let probe = |dir: &Path| {
        // Whether some process holds the leader lock: a would-be provider can't take it (taken by
        // this probe, it is let go at once).
        !openhydra_agent::swarm_sync::Leadership::new(dir.to_path_buf(), false).tick(now_unix_ms())
    };
    wait(60, "the provider to lead", || probe(&m).then_some(()));
    let gateway = start_agent(&gkey, &baddr, &["serve", "--bind", &format!("127.0.0.1:{}", free_port()), "--swarms-dir", mdir], &root.path().join("gateway.log"));

    // One join: the device is in, both keys, once.
    wait(90, "the device to join", || {
        read_swarm(&m, &swarm).ok().flatten().filter(|r| r.join.is_none() && r.credential.is_some() && r.provide_credential.is_some()).map(|_| ())
    });
    let rec = read_swarm(&o.dir, &swarm).unwrap().unwrap();
    assert_eq!(rec.invites.last().unwrap().uses, 1, "one device, one use");
    let devices: std::collections::BTreeSet<&str> = rec.members.iter().map(|mm| mm.device.as_str()).collect();
    assert_eq!((rec.members.len(), devices.len()), (2, 1), "two keys, one device");

    // The gateway leads (it asked; the provider let go): its request done.
    wait(60, "the gateway to lead", || {
        (std::fs::read_to_string(m.join(".swarms-leader.want")).ok().as_deref() == Some("0") && probe(&m)).then_some(())
    });
    // The provider stops and starts again: the gateway keeps the lead.
    drop(provider.take());
    provider = Some(start_agent(&pkey, &baddr, &provide_args, &root.path().join("provider2.log")));
    std::thread::sleep(Duration::from_secs(8));
    assert!(probe(&m), "still led");
    assert_eq!(std::fs::read_to_string(m.join(".swarms-leader.want")).unwrap(), "0", "the gateway still leads");
    // The gateway stops: the provider takes over (its next pass, 10 s at most).
    drop(gateway);
    wait(30, "the provider to take over", || probe(&m).then_some(()));
    assert!(m.join(".swarms-leader.lock").exists(), "never deleted");
    drop(provider);
}
