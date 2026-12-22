// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Fix plan, phase 3 (Sam, 2 Dec 2026): owner reachability (A) and idle gateways (G) end to end,
//! over real bootstraps on loopback that also relay (so the circuits are real), with the real swarm
//! loop. An owner node with no listen address of its own can be reached only through a circuit.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use openhydra_agent::swarm_sync::{spawn_enroll_handler, spawn_every, SwarmDirectory, SyncRole};
use openhydra_agent::swarms::*;
use openhydra_network::handle::NetworkHandle;
use openhydra_network::identity::Identity;
use openhydra_network::on_demand::ConsumerConnection;

/// Passes this fast here (60 s in use).
const TICK: Duration = Duration::from_secs(2);

struct Bootstrap(Child);

impl Drop for Bootstrap {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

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

fn start_bootstrap(dir: &Path, name: &str, extra: &[&str]) -> (Bootstrap, String, String) {
    let b = prepare_bootstrap(dir, name);
    launch_bootstrap(&b, extra)
}

/// A bootstrap's folder, key, port and address, before it starts (so peers can name each other).
struct PreparedBootstrap {
    d: PathBuf,
    key: PathBuf,
    id: String,
    port: u16,
    addr: String,
}

fn prepare_bootstrap(dir: &Path, name: &str) -> PreparedBootstrap {
    let d = dir.join(name);
    std::fs::create_dir_all(&d).unwrap();
    let key = d.join("bootstrap.key");
    let id = Identity::load_or_create(&key).unwrap().libp2p_peer_id.to_string();
    let port = free_port();
    let addr = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{id}");
    PreparedBootstrap { d, key, id, port, addr }
}

fn launch_bootstrap(b: &PreparedBootstrap, extra: &[&str]) -> (Bootstrap, String, String) {
    let (d, key, id, port) = (&b.d, &b.key, b.id.clone(), b.port);
    let log = d.join("bootstrap.log");
    let file = std::fs::File::create(&log).unwrap();
    let child = Command::new(bootstrap_bin())
        .args(["--identity", key.to_str().unwrap(), "--listen", &format!("/ip4/127.0.0.1/tcp/{port}")])
        .args(["--external", &format!("/ip4/127.0.0.1/tcp/{port}"), "--state-dir", d.join("state").to_str().unwrap()])
        .args(["--catalogue-warm-up-secs", "0"])
        .args(extra)
        .env("RUST_LOG", "info")
        .env_remove("STATE_DIRECTORY")
        .stdout(Stdio::from(file.try_clone().unwrap()))
        .stderr(Stdio::from(file))
        .spawn()
        .expect("start openhydra-bootstrap");
    wait(30, "the bootstrap to run", || std::fs::read_to_string(&log).ok().filter(|l| l.contains("bootstrap node running")).map(|_| ()));
    (Bootstrap(child), format!("/ip4/127.0.0.1/tcp/{port}/p2p/{id}"), id)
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

/// Whether a departed node has stopped answering: its status is an error, or doesn't come within
/// 2 s (a status that never returned hung a whole suite run on 3 Dec; status is bounded now).
fn down(net: &NetworkHandle) -> bool {
    net.status_with_timeout(Duration::from_secs(2)).is_err()
}

/// A node, its key, its swarms folder, and its loop's directory.
struct Node {
    dir: PathBuf,
    key: PathBuf,
    net: NetworkHandle,
    directory: Arc<SwarmDirectory>,
}

impl Node {
    /// `listen`: whether it listens on loopback (without, only a relay circuit reaches it).
    fn new(root: &Path, name: &str, bootstraps: &[&str], listen: bool, mode: ConsumerConnection, provides: bool) -> Node {
        Node::in_dir(root, name, &root.join(name), bootstraps, listen, mode, provides)
    }

    /// The same on the swarms folder `dir` (two nodes of one owner share it).
    fn in_dir(root: &Path, name: &str, dir: &Path, bootstraps: &[&str], listen: bool, mode: ConsumerConnection, provides: bool) -> Node {
        Node::with_reserve(root, name, dir, bootstraps, listen, mode, provides, openhydra_network::relay::ReservePolicy::WhenSharing)
    }

    /// The same, with its relay reservations as `reserve` says.
    #[allow(clippy::too_many_arguments)]
    fn with_reserve(root: &Path, name: &str, dir: &Path, bootstraps: &[&str], listen: bool, mode: ConsumerConnection, provides: bool, reserve: openhydra_network::relay::ReservePolicy) -> Node {
        std::fs::create_dir_all(dir).unwrap();
        let key = root.join(format!("{name}.key"));
        openhydra_network::node::disable_mdns();
        let net = NetworkHandle::start(openhydra_network::node::NodeConfig {
            identity_path: key.clone(),
            listen_addrs: if listen { vec!["/ip4/127.0.0.1/tcp/0".into()] } else { Vec::new() },
            bootstrap_peers: bootstraps.iter().map(|b| b.to_string()).collect(),
            enable_peer_relay: false,
            enable_connection_reversal: false,
            pcp_gateway: None,
            public_relays: openhydra_network::relay::PublicRelays::Off,
            reserve_relays: reserve,
            consumer_connection: mode,
            provides,
        })
        .expect("start a node");
        Node { dir: dir.to_path_buf(), key, net, directory: SwarmDirectory::new() }
    }

    fn id(&self) -> Identity {
        Identity::load_or_create(&self.key).unwrap()
    }

    fn peer(&self) -> String {
        self.net.libp2p_peer_id().to_string()
    }

    /// Its swarm loop: as a gateway (no provider identity), or a provider serving `model`.
    fn run(&self, provider_model: Option<&'static str>) {
        let role = match provider_model {
            None => SyncRole { consumer: Some(self.id()), provider: None, ..Default::default() },
            Some(m) => {
                let models: Arc<dyn Fn(&str, bool) -> Vec<String> + Send + Sync> = Arc::new(move |_, _| vec![m.to_string()]);
                SyncRole { consumer: Some(self.id()), provider: Some((self.id(), models)), ..Default::default() }
            }
        };
        spawn_every(self.dir.clone(), self.net.swarm_client(), self.directory.clone(), role, TICK);
    }

    /// Take enrollments (an owner node).
    fn take_enrollments(&self) {
        spawn_enroll_handler(self.dir.clone(), self.peer(), self.net.enable_enroll().unwrap());
    }

    fn status_json(&self) -> serde_json::Value {
        serde_json::to_value(self.net.status().unwrap()).unwrap()
    }

    fn circuits(&self) -> Vec<String> {
        self.net.status().map(|s| s.relay_reservations).unwrap_or_default()
    }

    fn idle(&self) -> bool {
        self.net.status().map(|s| s.on_demand.idle).unwrap_or(false)
    }
}

/// A member's swarm record, once it holds a credential.
fn joined(dir: &Path, swarm: &str) -> Option<SwarmRecord> {
    read_swarm(dir, swarm).ok().flatten().filter(|r| r.join.is_none() && r.credential.is_some())
}

/// The invite's addresses, once the owner node is reachable from outside (a circuit held).
fn invite_when_reachable(o: &Node, swarm: &str, ttl_ms: u64, auto: bool, uses: u32, at: u64) -> String {
    // The node's status, as the app reads it from the gateway's `network`.
    let addrs = wait(60, "the owner to hold a relay circuit", || invite_addrs_checked(&o.status_json(), false).ok());
    assert!(addrs.iter().all(|a| a.contains("p2p-circuit")), "only circuits: {addrs:?}");
    create_invite(&o.dir, swarm, &o.peer(), &addrs, ttl_ms, auto, DEFAULT_MEMBER_CAPS, 0, uses, at).unwrap()
}

/// 1. An owner node reachable only through a relay circuit (it listens nowhere): a member joins.
#[test]
fn an_owner_reachable_only_through_a_relay_is_joined() {
    let root = tempfile::tempdir().unwrap();
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &[]);
    let o = Node::new(root.path(), "o", &[&baddr], false, ConsumerConnection::OnDemand, false);
    o.take_enrollments();
    o.run(None);
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    want_reach(&o.dir, &swarm, now_unix_ms()).unwrap();
    let invite = invite_when_reachable(&o, &swarm, 3_600_000, true, 1, now_unix_ms());
    assert!(o.net.status().unwrap().listen_addrs.iter().all(|a| a.contains("p2p-circuit")), "the owner listens only on its circuit");
    let m = Node::new(root.path(), "m", &[&baddr], true, ConsumerConnection::Held, true);
    request_join(&m.dir, &invite, &m.id(), None, None, "laptop", now_unix_ms()).unwrap();
    m.run(Some("model-m"));
    wait(60, "the member to join through the circuit", || joined(&m.dir, &swarm));
}

/// 2. A swarm made while the gateway runs: it becomes reachable (a relay circuit) without a
/// restart, and a member joins through it.
#[test]
fn a_swarm_made_while_the_gateway_runs_is_reachable_without_a_restart() {
    let root = tempfile::tempdir().unwrap();
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &[]);
    let o = Node::new(root.path(), "o", &[&baddr], false, ConsumerConnection::OnDemand, false);
    o.take_enrollments();
    o.run(None);
    // Running, no swarm: no reservation (it shares nothing).
    std::thread::sleep(Duration::from_secs(8));
    assert!(o.circuits().is_empty(), "nothing to be reachable for yet");
    // A swarm and an open invite, the node still running: reachable.
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    create_invite(&o.dir, &swarm, &o.peer(), &[], 3_600_000, false, DEFAULT_MEMBER_CAPS, 0, 0, now_unix_ms()).unwrap();
    wait(60, "a circuit, without a restart", || (!o.circuits().is_empty()).then_some(()));
    let invite = invite_when_reachable(&o, &swarm, 3_600_000, true, 1, now_unix_ms());
    let m = Node::new(root.path(), "m", &[&baddr], true, ConsumerConnection::Held, true);
    request_join(&m.dir, &invite, &m.id(), None, None, "laptop", now_unix_ms()).unwrap();
    m.run(Some("model-m"));
    wait(60, "the member to join", || joined(&m.dir, &swarm));
}

/// 3. The owner's relay goes away: it reserves on the other one, says so in its locator, and a
/// member whose renewal is due finds it there (its invite named the old circuit only).
#[test]
fn a_member_renews_after_the_owners_relay_changes() {
    let root = tempfile::tempdir().unwrap();
    let (b1, b1addr, b1id) = start_bootstrap(root.path(), "b1", &[]);
    let (b2, b2addr, b2id) = start_bootstrap(root.path(), "b2", &[]);
    let mut boots = vec![Some(b1), Some(b2)];
    let o = Node::new(root.path(), "o", &[&b1addr, &b2addr], false, ConsumerConnection::OnDemand, false);
    o.take_enrollments();
    o.run(None);
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    want_reach(&o.dir, &swarm, now_unix_ms()).unwrap();
    let invite = invite_when_reachable(&o, &swarm, 3_600_000, true, 1, now_unix_ms());
    let first = o.circuits()[0].clone();
    let m = Node::new(root.path(), "m", &[&b1addr, &b2addr], true, ConsumerConnection::Held, true);
    request_join(&m.dir, &invite, &m.id(), None, None, "laptop", now_unix_ms()).unwrap();
    m.run(Some("model-m"));
    let before = wait(60, "the member to join", || joined(&m.dir, &swarm)).credential.unwrap().secret_epoch;

    // The relay the owner used goes; it reserves on the other.
    let gone = if first.contains(&b1id) { 0 } else { 1 };
    let other = if gone == 0 { &b2id } else { &b1id };
    drop(boots[gone].take());
    wait(90, "the owner on its other relay", || o.circuits().iter().any(|c| c.contains(other.as_str())).then_some(()));
    // A renewal comes due (a revocation moves the secret; the member is told under its tag).
    revoke_member(&o.dir, &swarm, &openhydra_network::membership::keypair_public_hex(&Identity::load_or_create(&root.path().join("x.key")).unwrap().keypair).unwrap()).unwrap();
    wait(120, "the member renewed for the new secret", || {
        joined(&m.dir, &swarm).filter(|r| r.credential.as_ref().is_some_and(|c| c.secret_epoch > before)).map(|_| ())
    });
    let rec = read_swarm(&m.dir, &swarm).unwrap().unwrap();
    assert!(rec.owner_nodes.get(&o.peer()).is_some_and(|n| n.addrs.iter().any(|a| a.contains(other.as_str()))), "it found the owner through its locator");
    drop(boots);
}

/// 4. A joiner on a 6-day-old invite, whose addresses no longer work, reaches the owner through
/// its locator; then the owner changes its locator key: members get the new key, and the owner's
/// locator under it.
#[test]
fn a_joiner_on_a_six_day_old_invite_reaches_the_owner() {
    let root = tempfile::tempdir().unwrap();
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &[]);
    let o = Node::new(root.path(), "o", &[&baddr], false, ConsumerConnection::OnDemand, false);
    o.take_enrollments();
    o.run(None);
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    let six_days_ago = now_unix_ms() - 6 * 24 * 3_600_000;
    let dead = format!("/ip4/127.0.0.1/tcp/{}", free_port());
    let invite = create_invite(&o.dir, &swarm, &o.peer(), &[dead], 7 * 24 * 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 2, six_days_ago).unwrap();
    wait(60, "the owner reachable, its locator out", || read_swarm(&o.dir, &swarm).ok().flatten().filter(|r| r.owner_nodes.contains_key(&o.peer())).map(|_| ()));
    let j = Node::new(root.path(), "j", &[&baddr], true, ConsumerConnection::Held, true);
    request_join(&j.dir, &invite, &j.id(), None, None, "laptop", now_unix_ms()).unwrap();
    j.run(Some("model-j"));
    let rec = wait(90, "the joiner in, through the locator", || joined(&j.dir, &swarm));
    assert!(rec.owner_nodes.contains_key(&o.peer()));

    // A new locator key: the member gets it (the owner's notice), and the owner's locator under it.
    let old = rec.locator_key.clone().unwrap();
    rotate_locator_key(&o.dir, &swarm).unwrap();
    let new = read_swarm(&o.dir, &swarm).unwrap().unwrap().locator_key.unwrap();
    assert_ne!(old, new);
    let seq_before = rec.owner_nodes[&o.peer()].seq;
    wait(90, "the member on the new key, the owner's locator read under it", || {
        read_swarm(&j.dir, &swarm).ok().flatten().filter(|r| r.locator_key.as_deref() == Some(new.as_str()) && r.owner_nodes.get(&o.peer()).is_some_and(|n| n.seq > seq_before)).map(|_| ())
    });
}

/// 5. A gateway that owns a swarm with an open invite never idles (it only uses models); once
/// nothing is active (the invite expired, no members), it lets its reservation go and idles.
#[test]
fn an_owner_gateway_with_an_open_invite_never_idles_until_nothing_is_active() {
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3));
    let root = tempfile::tempdir().unwrap();
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &[]);
    let o = Node::new(root.path(), "o", &[&baddr], true, ConsumerConnection::OnDemand, false);
    wait(40, "a catalogue pulled", || {
        let _ = o.net.refresh_models();
        o.net.status().ok().filter(|s| s.on_demand.catalogue_supported).map(|_| ())
    });
    o.take_enrollments();
    o.run(None);
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    create_invite(&o.dir, &swarm, &o.peer(), &[], 25_000, false, DEFAULT_MEMBER_CAPS, 0, 0, now_unix_ms()).unwrap();
    wait(30, "a circuit", || (!o.circuits().is_empty()).then_some(()));
    let until = Instant::now() + Duration::from_secs(15);
    while Instant::now() < until {
        assert!(!o.idle(), "idled with an invite open");
        std::thread::sleep(Duration::from_millis(250));
    }
    // The invite expires: nothing active.
    wait(60, "the reservation let go", || o.circuits().is_empty().then_some(()));
    wait(60, "idle", || o.idle().then_some(()));
}

/// 6. An idle gateway is never woken by its swarm loop, while a provider of the same swarm gets a
/// revocation through the member ask (the bootstrap withholds every list).
#[test]
fn an_idle_gateway_stays_asleep_while_a_provider_learns_a_revocation_by_asking() {
    openhydra_network::on_demand::override_idle_after_for_tests(Duration::from_secs(3));
    let root = tempfile::tempdir().unwrap();
    // It withholds every list and every notice: only the owner's node has them.
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &["--test-swarm-withhold-kind", "2,4"]);
    let o = Node::new(root.path(), "o", &[&baddr], true, ConsumerConnection::Held, true);
    o.take_enrollments();
    o.run(Some("model-o"));
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    let addrs = wait(10, "O's listen address", || o.net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&o.dir, &swarm, &o.peer(), &addrs, 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 2, now_unix_ms()).unwrap();
    // The gateway (uses models only) and a provider join.
    let g = Node::new(root.path(), "g", &[&baddr], true, ConsumerConnection::OnDemand, false);
    let p = Node::new(root.path(), "p", &[&baddr], true, ConsumerConnection::Held, true);
    for (n, model) in [(&g, None), (&p, Some("model-p"))] {
        request_join(&n.dir, &invite, &n.id(), None, None, "device", now_unix_ms()).unwrap();
        n.run(model);
    }
    for n in [&g, &p] {
        wait(60, "a member to join", || joined(&n.dir, &swarm));
    }
    wait(40, "the gateway's catalogue", || {
        let _ = g.net.refresh_models();
        g.net.status().ok().filter(|s| s.on_demand.catalogue_supported).map(|_| ())
    });
    wait(60, "the gateway idle", || g.idle().then_some(()));
    // A member is revoked; the bootstrap keeps the list from everyone.
    let x = Identity::load_or_create(&root.path().join("x.key")).unwrap();
    approve_member(&o.dir, &swarm, &build_enrollment_request(&x, &swarm, "x", now_unix_ms()).unwrap().magnet, "x", 3600, now_unix_ms()).unwrap();
    let xk = openhydra_network::membership::keypair_public_hex(&x.keypair).unwrap();
    revoke_member(&o.dir, &swarm, &xk).unwrap();
    let end = Instant::now() + Duration::from_secs(90);
    loop {
        assert!(g.idle(), "the gateway woke");
        if read_swarm(&p.dir, &swarm).unwrap().unwrap().all_revoked().contains(&xk) {
            break;
        }
        assert!(Instant::now() < end, "the provider never learned of the revocation");
        std::thread::sleep(Duration::from_millis(250));
    }
    // And for a while after.
    let until = Instant::now() + Duration::from_secs(10);
    while Instant::now() < until {
        assert!(g.idle(), "the gateway woke");
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// 8. Two live owner nodes on one owner's swarms folder; the first goes down: a joiner fails over to
/// the second (named in the invite, located by its locator), with a proof made for it.
#[test]
fn a_joiner_fails_over_to_the_owners_other_node() {
    let root = tempfile::tempdir().unwrap();
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &[]);
    let owner_dir = root.path().join("owner");
    let o1 = Node::in_dir(root.path(), "o1", &owner_dir, &[&baddr], false, ConsumerConnection::OnDemand, false);
    let o2 = Node::in_dir(root.path(), "o2", &owner_dir, &[&baddr], false, ConsumerConnection::Held, true);
    for o in [&o1, &o2] {
        o.take_enrollments();
    }
    o1.run(None);
    o2.run(Some("model-o"));
    let swarm = create_swarm(&owner_dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    want_reach(&owner_dir, &swarm, now_unix_ms()).unwrap();
    // Both nodes say where they are; the invite names node 1 and node 2.
    wait(60, "both owner nodes located", || {
        read_swarm(&owner_dir, &swarm).ok().flatten().filter(|r| r.owner_nodes.contains_key(&o1.peer()) && r.owner_nodes.contains_key(&o2.peer())).map(|_| ())
    });
    let invite = invite_when_reachable(&o1, &swarm, 3_600_000, true, 1, now_unix_ms());
    let parsed = openhydra_network::swarm_enroll::Invite::from_magnet(&invite).unwrap();
    assert_eq!(parsed.owner_peer_id, o1.peer());
    assert!(parsed.nodes.iter().any(|n| n.peer_id == o2.peer()), "node 2 named");
    // Node 1 goes down; the joiner gets in through node 2.
    let departed = o1.net.departure_handle().depart(Duration::from_secs(5));
    eprintln!("node 1 departed: {departed:?}");
    wait(15, &format!("node 1 down (its departure: {departed:?})"), || down(&o1.net).then_some(()));
    let j = Node::new(root.path(), "j", &[&baddr], true, ConsumerConnection::Held, true);
    request_join(&j.dir, &invite, &j.id(), None, None, "laptop", now_unix_ms()).unwrap();
    j.run(Some("model-j"));
    wait(90, "the joiner in, through node 2", || joined(&j.dir, &swarm));
}

/// The root a record holds as current (the swarm key until a rotation).
fn current_root(rec: &SwarmRecord) -> String {
    rec.keychain.view().map(|v| v.current_root).unwrap_or_else(|| rec.swarm_public_key.clone())
}

/// 9. Fix plan I (D5, Sam 3 Dec): a lost owner machine, restored from a backup on a new one, over
/// real bootstraps. The restore signs nothing while only members answer, or one bootstrap and
/// members; once two distinct bootstraps answer it catches up, revokes the lost machine's keys and
/// rotates the root. A live member takes the new root and refuses the lost machine's keys.
#[test]
fn a_lost_owner_machine_is_restored_from_a_backup_and_cut_off() {
    lost_machine_restore(false);
}

/// 9b. The same after a revocation made since the backup, the member renewed past it (the secret
/// moved on the lost machine, so the restored owner never had it): it hears the restored owner under
/// the recovery tag (Sam, 3 Dec: option b), takes the new root, refuses the lost machine and renews
/// with the restored owner. A member that joined after the backup refuses the lost machine too.
#[test]
fn a_member_that_renewed_after_the_backup_hears_the_restored_owner() {
    lost_machine_restore(true);
}

/// `rotated_since`: a member revoked on the old machine after the backup, and the live member
/// renewed for the secret that moved with it, before the machine is lost.
fn lost_machine_restore(rotated_since: bool) {
    let root = tempfile::tempdir().unwrap();
    // Two bootstraps peered with each other, as the real ones are (each keeps a copy of what was
    // uploaded to the other; here every 3 s): an upload goes to one bootstrap, a read to whichever
    // answers first.
    let (p1, p2) = (prepare_bootstrap(root.path(), "b1"), prepare_bootstrap(root.path(), "b2"));
    let (_b1, b1addr, _) = launch_bootstrap(&p1, &["--peer", &p2.addr, "--registry-sync-secs", "3"]);
    let (_b2, b2addr, _) = launch_bootstrap(&p2, &["--peer", &p1.addr, "--registry-sync-secs", "3"]);
    // Connectivity only: it doesn't speak the swarm protocol, so it never answers a read.
    let (_b3, b3addr, _) = start_bootstrap(root.path(), "b3", &["--test-no-swarm-protocol"]);
    let all = [b1addr.as_str(), b2addr.as_str(), b3addr.as_str()];

    // The machine to be lost owns the swarm and provides; a member provides and holds a reservation
    // on every relay (as one that also shares publicly does): members publish no addresses, so a
    // restore reaches one only through a relay it holds a reservation on, or a direct connection.
    let o = Node::new(root.path(), "o", &all, true, ConsumerConnection::Held, true);
    o.take_enrollments();
    o.run(Some("model-o"));
    let swarm = create_swarm(&o.dir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    let addrs = wait(10, "O's listen address", || o.net.status().ok().map(|s| s.listen_addrs).filter(|a| !a.is_empty()));
    let invite = create_invite(&o.dir, &swarm, &o.peer(), &addrs, 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 2, now_unix_ms()).unwrap();
    let m = Node::with_reserve(root.path(), "m", &root.path().join("m"), &all, true, ConsumerConnection::Held, true, openhydra_network::relay::ReservePolicy::AllRelays);
    request_join(&m.dir, &invite, &m.id(), None, None, "laptop", now_unix_ms()).unwrap();
    m.run(Some("model-m"));
    wait(60, "the member to join", || joined(&m.dir, &swarm));
    wait(60, "the member's reservations on all three relays", || (m.circuits().len() >= 3).then_some(()));
    let recovery = |dir: &Path| read_swarm(dir, &swarm).ok().flatten().and_then(|r| r.recovery_secret);
    wait(60, "the member to learn the recovery secret", || recovery(&m.dir));
    // The owner machine's own credential (the key the lost machine keeps), which the member admits.
    let lost_cred = wait(30, "the owner node's own credential", || read_swarm(&o.dir, &swarm).ok().flatten().and_then(|r| r.credential));
    let lost_key = lost_cred.member_public_key.to_ascii_lowercase();
    let m_auth = SwarmAuthorizer::new(m.dir.clone());
    wait(30, "the member to admit the owner's machine", || m_auth.authorize(Some(&lost_cred), &o.peer(), now_unix_ms()).ok());

    // The backup.
    let pass = "copper lantern orbit meadow";
    let backup = export_backup(&o.dir, &swarm, pass, now_unix_ms()).unwrap();
    let backup_epoch = read_swarm(&o.dir, &swarm).unwrap().unwrap().secret_epoch;
    let x = Identity::load_or_create(&root.path().join("x.key")).unwrap();
    let xk = openhydra_network::membership::keypair_public_hex(&x.keypair).unwrap().to_ascii_lowercase();
    // With `rotated_since`, a member that joins after the backup (it learns the same recovery secret).
    let late = rotated_since.then(|| {
        let j = Node::new(root.path(), "j", &all, true, ConsumerConnection::Held, true);
        request_join(&j.dir, &invite, &j.id(), None, None, "desktop", now_unix_ms()).unwrap();
        j.run(Some("model-j"));
        wait(60, "the late member to join", || joined(&j.dir, &swarm));
        assert_eq!(wait(60, "the late member to learn the recovery secret", || recovery(&j.dir)), recovery(&m.dir).unwrap());
        j
    });
    if rotated_since {
        // On the old machine, a member revoked (the list and the secret move on); the live member
        // renews for the new secret.
        approve_member(&o.dir, &swarm, &build_enrollment_request(&x, &swarm, "x", now_unix_ms()).unwrap().magnet, "x", 3600, now_unix_ms()).unwrap();
        revoke_member(&o.dir, &swarm, &xk).unwrap();
        wait(90, "the member renewed past the backup's secret", || {
            joined(&m.dir, &swarm).filter(|r| r.all_revoked().contains(&xk) && r.credential.as_ref().is_some_and(|c| c.secret_epoch > backup_epoch)).map(|_| ())
        });
    }
    let old_root = current_root(&read_swarm(&o.dir, &swarm).unwrap().unwrap());
    // The member still on the secret the backup holds (or, with `rotated_since`, past it).
    assert_eq!(joined(&m.dir, &swarm).unwrap().credential.unwrap().secret_epoch > backup_epoch, rotated_since);
    // The machine is lost.
    let departed = o.net.departure_handle().depart(Duration::from_secs(5));
    eprintln!("the old machine departed: {departed:?}");
    wait(15, &format!("the old machine down (its departure: {departed:?})"), || down(&o.net).then_some(()));

    let heard = |dir: &Path| read_swarm(dir, &swarm).ok().flatten().filter(|r| r.restore_pending).and_then(|r| r.restore_heard);
    let restore_on = |name: &str, bootstraps: &[&str]| {
        let n = Node::new(root.path(), name, bootstraps, true, ConsumerConnection::Held, false);
        let v = import_backup(&n.dir, &backup, pass, true).unwrap();
        assert!(v.restoring);
        // An owner node takes enrollments (renewals) as the real one does; while restoring it
        // answers "busy".
        n.take_enrollments();
        n.run(None);
        n
    };
    // (a) Only members answer (its one bootstrap doesn't speak the protocol): it waits.
    let na = restore_on("na", &[&b3addr]);
    let h = wait(90, "a restore attempt that heard from the member", || heard(&na.dir).filter(|h| h.members >= 1));
    assert_eq!(h.bootstraps, 0, "{h:?}");
    // (b) One bootstrap and members: it still waits (members never stand in for a bootstrap).
    let nb = restore_on("nb", &[&b3addr, &b1addr]);
    let h = wait(90, "a restore attempt that heard from one bootstrap and the member", || heard(&nb.dir).filter(|h| h.bootstraps == 1 && h.members >= 1));
    assert_eq!(h.bootstraps, 1, "{h:?}");
    // Both are still restoring, and signed nothing: no credentials of their own, no rotation.
    for n in [&na, &nb] {
        let r = read_swarm(&n.dir, &swarm).unwrap().unwrap();
        assert!(r.restore_pending, "{}: finished without two bootstraps", n.peer());
        assert!(r.credential.is_none() && r.provide_credential.is_none());
        assert_eq!(current_root(&r), old_root);
    }

    // (c) Two distinct bootstraps answer: it catches up, cuts the lost machine off, rotates the root.
    let nc = restore_on("nc", &[&b1addr, &b2addr]);
    let r = wait(120, "the restore to finish", || read_swarm(&nc.dir, &swarm).ok().flatten().filter(|r| !r.restore_pending));
    assert!(r.restore_heard.is_none());
    if rotated_since {
        assert!(r.all_revoked().contains(&xk), "the revocation made after the backup, kept");
    }
    assert!(r.all_revoked().contains(&lost_key), "the lost machine's key revoked");
    let new_root = current_root(&r);
    assert_ne!(new_root, old_root, "the root rotated");
    // (a) and (b) are still waiting.
    for n in [&na, &nb] {
        assert!(read_swarm(&n.dir, &swarm).unwrap().unwrap().restore_pending);
    }

    // The live member takes the new root and refuses the lost machine's key.
    wait(120, "the member to take the new root and the lost machine's revocation", || {
        let rec = read_swarm(&m.dir, &swarm).ok().flatten()?;
        (current_root(&rec) == new_root && rec.all_revoked().contains(&lost_key)).then_some(())
    });
    wait(30, "the member to refuse the lost machine's credential", || m_auth.authorize(Some(&lost_cred), &o.peer(), now_unix_ms()).err().map(|_| ()));
    // And it renews with the restored owner: a credential for the restored owner's current secret
    // (only that machine has it), the restored owner found through its new locator key.
    wait(120, "the member to renew with the restored owner", || {
        let now_epoch = read_swarm(&nc.dir, &swarm).ok().flatten()?.secret_epoch;
        joined(&m.dir, &swarm).filter(|r| r.credential.as_ref().is_some_and(|c| c.secret_epoch == now_epoch)).map(|_| ())
    });
    let m_rec = read_swarm(&m.dir, &swarm).unwrap().unwrap();
    assert_eq!(m_rec.locator_key, read_swarm(&nc.dir, &swarm).unwrap().unwrap().locator_key, "the new locator key");
    // A member that joined after the backup refuses the lost machine and takes the new root (the
    // restored owner doesn't know it: it renews with nobody, and is invited again).
    if let Some(j) = late {
        wait(120, "the late member to take the new root and refuse the lost machine", || {
            let rec = read_swarm(&j.dir, &swarm).ok().flatten()?;
            (current_root(&rec) == new_root && rec.all_revoked().contains(&lost_key)).then_some(())
        });
        let j_auth = SwarmAuthorizer::new(j.dir.clone());
        wait(30, "the late member to refuse the lost machine's credential", || j_auth.authorize(Some(&lost_cred), &o.peer(), now_unix_ms()).err().map(|_| ()));
        let jr = read_swarm(&j.dir, &swarm).unwrap().unwrap();
        eprintln!("late member: epoch {} rekey_to {} stranded {} refused {:?}", jr.secret_epoch, jr.rekey_to, jr.is_stranded(), jr.renew_refused_reason);
    }
}

/// An agent process (`openhydra-agent`), stopped when dropped.
struct Agent(Child);

impl Drop for Agent {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn start_agent(key: &Path, port: u16, bootstrap: &str, role_args: &[&str], log: &Path) -> Agent {
    let file = std::fs::File::create(log).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(["--identity", key.to_str().unwrap(), "--listen", &format!("/ip4/127.0.0.1/tcp/{port}")])
        .args(["--bootstrap", bootstrap, "--public-relays", "off", "--no-mdns"])
        .args(role_args)
        .env("RUST_LOG", "openhydra_agent=info,warn")
        .env_remove("OPENHYDRA_API_KEY")
        .env_remove("OPENHYDRA_STATUS_TOKEN")
        .stdout(Stdio::from(file.try_clone().unwrap()))
        .stderr(Stdio::from(file))
        .spawn()
        .expect("start openhydra-agent");
    Agent(child)
}

/// The small model this test uses (pulled with `ollama pull qwen2.5:0.5b`).
const OLLAMA_MODEL: &str = "qwen2.5:0.5b";

/// The Ollama this test may use: named by `OPENHYDRA_TEST_OLLAMA` (for example a private test
/// Ollama, `http://127.0.0.1:11535`), never found by default (20 Dec: on a Mac the test used
/// whatever answered on 11434, the owner's own Ollama). Unset, the test is skipped, as in CI.
fn test_ollama() -> Option<String> {
    std::env::var("OPENHYDRA_TEST_OLLAMA").ok().map(|u| u.trim_end_matches('/').to_string()).filter(|u| !u.is_empty())
}

fn ollama_has_model() -> bool {
    let Some(base) = test_ollama() else { return false };
    reqwest::blocking::Client::new()
        .get(format!("{base}/api/tags"))
        .timeout(Duration::from_secs(3))
        .send()
        .ok()
        .and_then(|r| r.text().ok())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .is_some_and(|v| v["models"].as_array().is_some_and(|m| m.iter().any(|x| x["name"].as_str() == Some(OLLAMA_MODEL))))
}

/// 7. An idle gateway (its own process) serves a swarm model on the first HTTP request: the owner's
/// provider serves a real engine (Ollama) to its swarm only; the gateway, a member, has gone idle;
/// one chat request reads the swarm if need be (2 s at most), routes to the provider and answers.
/// Skipped where Ollama with the model isn't running (CI).
#[test]
fn an_idle_gateway_serves_a_swarm_model_on_the_first_http_request() {
    if !ollama_has_model() {
        eprintln!("skipped: OPENHYDRA_TEST_OLLAMA does not name an Ollama with {OLLAMA_MODEL}");
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let (_b, baddr, _) = start_bootstrap(root.path(), "b", &[]);
    // The owner's provider: every engine model shared, privately (its own swarms only).
    let (odir, okey) = (root.path().join("owner"), root.path().join("owner.key"));
    std::fs::create_dir_all(&odir).unwrap();
    let owner_peer = Identity::load_or_create(&okey).unwrap().libp2p_peer_id.to_string();
    let swarm = create_swarm(&odir, "Acme", now_unix_ms()).unwrap().swarm_public_key;
    let policy = root.path().join("share.json");
    std::fs::write(&policy, r#"{"version":1,"mode":"all","default_scope":"private"}"#).unwrap();
    let oport = free_port();
    let invite = create_invite(&odir, &swarm, &owner_peer, &[format!("/ip4/127.0.0.1/tcp/{oport}")], 3_600_000, true, DEFAULT_MEMBER_CAPS, 0, 1, now_unix_ms()).unwrap();
    let _provider = start_agent(
        &okey,
        oport,
        &baddr,
        &["provide", "--engine-kind", "ollama", "--engine", &test_ollama().unwrap(), "--share-policy-file", policy.to_str().unwrap(), "--swarms-dir", odir.to_str().unwrap()],
        &root.path().join("provider.log"),
    );
    // The model's name in the swarm, from the provider's advert (as any member reads it).
    let observer = Node::new(root.path(), "observer", &[&baddr], true, ConsumerConnection::Held, false);
    let keys = read_swarm(&odir, &swarm).unwrap().unwrap().swarm_keys().unwrap();
    let model = wait(120, "the provider's advert", || {
        let blobs = observer.net.swarm_client().get_from_bootstraps(vec![keys.tag.clone()], Vec::new()).ok()?;
        blobs.iter().filter(|b| b.kind == openhydra_network::swarm_blob::KIND_ADVERT).find_map(|b| {
            let ad: openhydra_network::swarm_blob::SwarmAdvert = serde_json::from_slice(&openhydra_network::swarm_blob::open_blob(&keys, b).ok()?).ok()?;
            ad.models.into_iter().find(|m| m.contains("qwen"))
        })
    });

    // The gateway: a member that only uses models, in its own process.
    let (gdir, gkey) = (root.path().join("gateway"), root.path().join("gateway.key"));
    std::fs::create_dir_all(&gdir).unwrap();
    request_join(&gdir, &invite, &Identity::load_or_create(&gkey).unwrap(), None, None, "laptop", now_unix_ms()).unwrap();
    let (http, status) = (free_port(), free_port());
    let _gateway = start_agent(
        &gkey,
        free_port(),
        &baddr,
        &["--status-bind", &format!("127.0.0.1:{status}"), "serve", "--bind", &format!("127.0.0.1:{http}"), "--swarms-dir", gdir.to_str().unwrap()],
        &root.path().join("gateway.log"),
    );
    wait(90, "the gateway to join", || joined(&gdir, &swarm));
    let client = reqwest::blocking::Client::new();
    let gstatus = || client.get(format!("http://127.0.0.1:{status}/status")).timeout(Duration::from_secs(3)).send().ok()?.text().ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    // Idle (an on-demand gateway sleeps 3 minutes after its last use).
    wait(400, "the gateway idle", || gstatus().filter(|s| s["network"]["on_demand"]["idle"].as_bool() == Some(true)).map(|_| ()));

    // The first request.
    let r = client
        .post(format!("http://127.0.0.1:{http}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(serde_json::json!({"model": model, "messages": [{"role": "user", "content": "Say hello in one word."}], "max_tokens": 8, "stream": false}).to_string())
        .timeout(Duration::from_secs(180))
        .send()
        .expect("the gateway answers");
    let code = r.status();
    let body: serde_json::Value = r.text().ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    assert!(code.is_success(), "first request: {code} {body}");
    let text = body["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    assert!(!text.trim().is_empty(), "an answer: {body}");
    eprintln!("answered: {text:?}; on-demand read: {}", gstatus().map(|s| s["swarms"].to_string()).unwrap_or_default());
}
