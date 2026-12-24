//! Phase 3 of the bootstrap scaling plan (1 Dec 2026), end to end: real `openhydra-bootstrap`
//! processes, each listing the others as `--peer`, and agent nodes (the real event loop).
//!
//! - A consumer given three bootstraps holds one (its home) once the start-up race settles, and
//!   moves to another when its home goes away; the home is remembered beside its identity.
//! - A provider holds two: its relay reservations go on the two nearest.
//! - A bootstrap over its soft limit closes a new consumer that doesn't reserve or open a circuit,
//!   and the consumer moves on and stays away from it; a provider that reserves stays.
//! - A provider on one bootstrap and a consumer on another (each let only onto its own) still meet:
//!   the consumer hears the provider's announcement through the bootstraps' gossip link, and its
//!   bootstrap's registry lists the provider (registry sharing).
//!
//! Run:  cargo test -p openhydra-network --test phase3_one_bootstrap

mod phase3_common;

use std::time::Duration;

use libp2p::PeerId;
use phase3_common::*;

#[test]
fn a_consumer_holds_one_bootstrap_and_moves_when_it_goes() {
    let dir = tempfile::tempdir().unwrap();
    let (mut boots, ids, ports) = bootstraps(dir.path(), 3, |_| Vec::new());
    let consumer = node(dir.path(), "consumer", (0..3).map(|i| addr(ports[i], ids[i])).collect(), false);

    // The race settles to one bootstrap: the home (the extras close EXTRA_HOLD after they came up).
    let (on, home) = wait_for(60, "the consumer holds exactly its home", || held(&consumer, &ids), |(on, home)| on.len() == 1 && home.is_some() && on[0] == home.unwrap());
    let home = home.unwrap();
    assert_eq!(on, vec![home]);
    let remembered = home_file(&dir.path().join("consumer"));
    assert!(std::fs::read_to_string(&remembered).unwrap().starts_with(&home.to_string()), "remembered beside its identity");
    // And stays so, sampled over 12 s (past the 10 s relay dial and two sweeps): nothing redials the
    // others and holds them.
    let until = std::time::Instant::now() + Duration::from_secs(12);
    while std::time::Instant::now() < until {
        let (on, h) = held(&consumer, &ids);
        assert_eq!(h, Some(home));
        assert!(on.len() <= 2 && on.contains(&home), "{on:?}");
        std::thread::sleep(Duration::from_millis(250));
    }
    assert_eq!(held(&consumer, &ids), (vec![home], Some(home)));

    // Its home goes: it moves to one of the others, and holds only that one.
    let i = ids.iter().position(|b| *b == home).unwrap();
    drop(boots[i].take());
    let (on, new_home) = wait_for(40, "the consumer moved to another bootstrap", || held(&consumer, &ids), |(on, h)| h.is_some_and(|h| h != home) && on.len() == 1 && Some(on[0]) == *h);
    assert_ne!(new_home, Some(home));
    assert!(!on.contains(&home));
    assert!(std::fs::read_to_string(&remembered).unwrap().starts_with(&new_home.unwrap().to_string()));
}

#[test]
fn a_provider_holds_two_bootstraps_for_its_relays() {
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 3, |_| Vec::new());
    let provider = node(dir.path(), "provider", (0..3).map(|i| addr(ports[i], ids[i])).collect(), true);
    let (on, home) = wait_for(60, "the provider holds two bootstraps, its home among them", || held(&provider, &ids), |(on, home)| on.len() == 2 && home.is_some_and(|h| on.contains(&h)));
    assert!(on.contains(&home.unwrap()));
    let until = std::time::Instant::now() + Duration::from_secs(12);
    while std::time::Instant::now() < until {
        assert!(on.iter().all(|b| held(&provider, &ids).0.contains(b)), "and keeps them");
        std::thread::sleep(Duration::from_millis(250));
    }
    assert_eq!(held(&provider, &ids).0, on);
    // Its reservations are on the two it holds (review 1 Dec: the test didn't look).
    let reserved = wait_for(30, "reservations on both", || provider.status().unwrap().relay_reservations, |r| on.iter().all(|b| r.iter().any(|a| a.contains(&b.to_string()))));
    assert!(on.iter().all(|b| reserved.iter().any(|a| a.contains(&b.to_string()))), "{reserved:?}");
}

#[test]
fn a_full_bootstrap_sheds_a_consumer_and_keeps_a_provider() {
    let dir = tempfile::tempdir().unwrap();
    // B0 is "full" (soft limit 0, 2 s to reserve or open a circuit); B1 isn't.
    let (boots, ids, ports) = bootstraps(dir.path(), 2, |i| {
        if i == 0 {
            vec!["--soft-max-incoming".into(), "0".into(), "--shed-grace-secs".into(), "2".into(), "--metrics-bind".into(), format!("127.0.0.1:{}", free_port())]
        } else {
            Vec::new()
        }
    });
    // Both nodes remember B0 as their home, so they start there: a first run writes the file (under
    // its network's scope name), which is then set to B0 for the second.
    let both: Vec<String> = (0..2).map(|i| addr(ports[i], ids[i])).collect();
    for name in ["consumer", "provider"] {
        let first = node(dir.path(), name, both.clone(), name == "provider");
        let path = home_file(&dir.path().join(name));
        drop(first);
        std::thread::sleep(Duration::from_secs(1));
        std::fs::write(&path, format!("{} {}\n", ids[0], unix_s())).unwrap();
    }
    let consumer = node(dir.path(), "consumer", both.clone(), false);
    let provider = node(dir.path(), "provider", both, true);

    // The consumer, shed by B0, moves to B1 and stays away from B0.
    wait_for(40, "the consumer moved to B1", || held(&consumer, &ids), |(on, h)| *h == Some(ids[1]) && on == &vec![ids[1]]);
    std::thread::sleep(Duration::from_secs(6));
    assert_eq!(held(&consumer, &ids), (vec![ids[1]], Some(ids[1])), "it doesn't go back to the full one");
    let avoided = consumer.status().unwrap().avoided_bootstraps;
    assert_eq!(avoided, vec![ids[0].to_string()], "B0's close was taken as \"full\" (an orderly close soon after connecting)");
    let log0 = boots[0].as_ref().unwrap().log();
    assert!(log0.contains("over the soft limit"), "B0 put new connections on probation:\n{log0}");

    // The provider reserved on B0 within its grace: it stays connected to B0, never shed (each of
    // its connections to B0 went on probation once, and none was closed for it).
    let (on, _) = wait_for(40, "the provider holds B0 (it reserved there) and B1", || held(&provider, &ids), |(on, _)| on.len() == 2);
    assert!(on.contains(&ids[0]), "{on:?}");
    let reserved = provider.status().unwrap().relay_reservations;
    assert!(reserved.iter().any(|r| r.contains(&ids[0].to_string())), "a reservation on B0: {reserved:?}");
    for _ in 0..20 {
        assert!(held(&provider, &ids).0.contains(&ids[0]), "the provider lost B0");
        std::thread::sleep(Duration::from_millis(500));
    }
    let probations = boots[0].as_ref().unwrap().log().lines().filter(|l| l.contains("over the soft limit") && l.contains(provider.libp2p_peer_id())).count();
    assert!((1..=2).contains(&probations), "the provider connected to B0 once a run, not again and again: {probations}");
}

#[test]
fn a_provider_and_a_consumer_on_different_bootstraps_meet() {
    let dir = tempfile::tempdir().unwrap();
    const MODEL: &str = "phase3-model";
    // Keys first, so each bootstrap can let in only the other bootstrap and its own node.
    let consumer_dir = dir.path().join("consumer");
    let provider_dir = dir.path().join("provider");
    std::fs::create_dir_all(&consumer_dir).unwrap();
    std::fs::create_dir_all(&provider_dir).unwrap();
    let consumer_id = openhydra_network::identity::Identity::load_or_create(&consumer_dir.join("node.key")).unwrap().keypair.public().to_peer_id();
    let provider_id = openhydra_network::identity::Identity::load_or_create(&provider_dir.join("node.key")).unwrap().keypair.public().to_peer_id();
    let b_ids: Vec<PeerId> = (0..2)
        .map(|i| {
            let d = dir.path().join(format!("b{i}"));
            std::fs::create_dir_all(&d).unwrap();
            openhydra_network::identity::Identity::load_or_create(&d.join("bootstrap.key")).unwrap().keypair.public().to_peer_id()
        })
        .collect();
    for (i, own) in [(0, provider_id), (1, consumer_id)] {
        std::fs::write(dir.path().join(format!("allow{i}.txt")), format!("{}\n{own}\n", b_ids[1 - i])).unwrap();
    }
    let allow = |i: usize| dir.path().join(format!("allow{i}.txt")).to_str().unwrap().to_string();
    let (boots, ids, ports) = bootstraps(dir.path(), 2, |i| vec!["--allow-peers-file".into(), allow(i)]);
    assert_eq!(ids, b_ids);
    // Each bootstrap makes the other an explicit gossip peer (on loopback two bootstraps also end up
    // in each other's mesh, so the delivery below can't tell the two apart).
    for (i, b) in boots.iter().flatten().enumerate() {
        let other = ids[1 - i].to_string();
        wait_for(10, "an explicit gossip peer", || b.log(), |l| l.lines().any(|x| x.contains("Adding explicit peer") && x.contains(&other)));
    }

    let provider = node(dir.path(), "provider", vec![addr(ports[0], ids[0])], true);
    let consumer = node(dir.path(), "consumer", vec![addr(ports[1], ids[1])], false);
    let announce = || {
        provider
            .announce(openhydra_network::types::PeerRecord {
                peer_id: provider.openhydra_peer_id().to_string(),
                model_id: MODEL.into(),
                host: "0.0.0.0".into(),
                port: 18001,
                libp2p_peer_id: provider.libp2p_peer_id().to_string(),
                public_key: provider.public_key_hex().to_string(),
                ..Default::default()
            })
            .expect("announce")
    };
    // Gossip: the provider's announcement reaches the consumer through B0 → B1.
    wait_for(60, "the consumer heard the provider's announcement", || {
        announce();
        consumer.models_of(provider.libp2p_peer_id().to_string()).unwrap()
    }, |m| m.iter().any(|x| x == MODEL));
    // Registry: the consumer's bootstrap lists the provider (a copy of B0's entry).
    let found = wait_for(30, "the consumer's bootstrap lists the provider", || consumer.query_registry(MODEL).unwrap(), |r| !r.is_empty());
    assert!(found.iter().any(|p| p.libp2p_peer_id == provider.libp2p_peer_id()), "{found:?}");
    // And neither node reached the other's bootstrap: each is on its own.
    let (on_c, _) = held(&consumer, &ids);
    assert_eq!(on_c, vec![ids[1]]);
}

/// Review 1 Dec: every bootstrap gone (or all passed over) doesn't leave a node offline for the
/// 10-minute pass: once one is back, the node reaches it within its growing retry waits (or the
/// no-peers watchdog's rebuild, whichever comes first).
#[test]
fn with_every_bootstrap_gone_a_node_comes_back_when_one_does() {
    let dir = tempfile::tempdir().unwrap();
    let (mut boots, ids, ports) = bootstraps(dir.path(), 2, |_| Vec::new());
    let consumer = node(dir.path(), "consumer", (0..2).map(|i| addr(ports[i], ids[i])).collect(), false);
    wait_for(60, "a home held alone", || held(&consumer, &ids), |(on, h)| on.len() == 1 && h.is_some());
    // Both go, and stay gone a while: its dials fail, every bootstrap is passed over.
    for b in boots.iter_mut() {
        drop(b.take());
    }
    wait_for(30, "no bootstrap connected", || held(&consumer, &ids), |(on, h)| on.is_empty() && h.is_none());
    // Its moves fail: the bootstraps are passed over (seen before the no-peers watchdog's rebuild,
    // 20 s in, which forgets those passes, as a network change does).
    wait_for(15, "passed over after failed dials", || consumer.status().unwrap().avoided_bootstraps, |a| !a.is_empty());
    std::thread::sleep(Duration::from_secs(30));
    // One comes back: the node is on it well within the 10-minute pass.
    let back = spawn_bootstrap(dir.path(), 1, &ports, &ids, Vec::new());
    wait_for(30, "the bootstrap is running", || back.log().contains("bootstrap node running"), |up| *up);
    wait_for(90, "home on the one that came back", || held(&consumer, &ids), |(on, h)| *h == Some(ids[1]) && on == &vec![ids[1]]);
}

/// Review 1 Dec, finding 1: a rebuild while the home is connected (a network change; on a real host
/// also the one every node makes some 30 s after starting, as its interface addresses come up)
/// keeps the home and what the node holds. It used to move a consumer to whichever other bootstrap
/// answered the redial first, and leave a provider holding both its bootstraps with no home at all.
#[test]
fn a_rebuild_keeps_the_home_and_what_is_held() {
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 3, |_| Vec::new());
    let all: Vec<String> = (0..3).map(|i| addr(ports[i], ids[i])).collect();
    let started = std::time::Instant::now();
    let consumer = node(dir.path(), "consumer", all.clone(), false);
    let provider = node(dir.path(), "provider", all, true);
    // What is checked here is the rebuild, so the home and the held set are taken once the start-up
    // race is over: its read of the first pings (12 s on) may move a consumer's home by design, and
    // the extras close 20 s after they came up. Taken earlier (23 Dec, under load: the moment the
    // first bootstrap alone was connected), a consumer's move at that read was blamed on the rebuild.
    std::thread::sleep((started + Duration::from_secs(25)).saturating_duration_since(std::time::Instant::now()));
    let (c_on, c_home) = wait_for(60, "the consumer holds its home alone", || held(&consumer, &ids), |(on, h)| on.len() == 1 && h.is_some());
    let (p_on, p_home) = wait_for(60, "the provider holds two", || held(&provider, &ids), |(on, h)| on.len() == 2 && h.is_some());
    for (n, on, home) in [(&consumer, c_on, c_home), (&provider, p_on, p_home)] {
        let gen = n.network_generation();
        n.simulate_network_change_for_tests().unwrap();
        // The rebuild runs once its 30 s cooldown from start is over.
        wait_for(60, "the rebuild ran", || n.network_generation(), |g| *g > gen);
        // Through the redials and two sweeps of extras, sampled throughout: the same home, the same held set.
        let until = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < until {
            let (now_on, now_home) = held(n, &ids);
            assert_eq!(now_home, home, "the home changed in a rebuild");
            assert!(on.iter().all(|b| now_on.contains(b)), "a held bootstrap was dropped: {now_on:?} (held {on:?})");
            std::thread::sleep(Duration::from_millis(250));
        }
        assert_eq!(held(n, &ids), (on, home), "and only those once the extras are closed");
    }
}

/// Review 2 Dec (accepted risk 4, fixed): a bootstrap at its cap on incoming connections still lets
/// its peer bootstraps in. B0 takes one incoming connection at most, and can't dial B1 itself (B1's
/// address in its list is wrong), so the only link between them is B1's dial in; an ordinary node
/// fills B0 first. Before, libp2p's cap refused B1 like anyone.
#[test]
fn a_full_bootstrap_still_lets_its_peer_bootstraps_in() {
    let dir = tempfile::tempdir().unwrap();
    let ids: Vec<PeerId> = (0..2)
        .map(|i| {
            let d = dir.path().join(format!("b{i}"));
            std::fs::create_dir_all(&d).unwrap();
            openhydra_network::identity::Identity::load_or_create(&d.join("bootstrap.key")).unwrap().keypair.public().to_peer_id()
        })
        .collect();
    let (p0, p1, wrong) = (free_port(), free_port(), free_port());
    let m0 = free_port();
    let b0 = spawn_bootstrap(dir.path(), 0, &[p0, wrong], &ids, vec!["--test-max-incoming".into(), "1".into(), "--metrics-bind".into(), format!("127.0.0.1:{m0}")]);
    wait_for(30, "B0 running", || b0.log().contains("bootstrap node running"), |up| *up);
    let user = node(dir.path(), "user", vec![addr(p0, ids[0])], false);
    wait_for(30, "the user is on B0", || held(&user, &ids).0, |on| on == &vec![ids[0]]);
    // B0 is full: another ordinary node is turned away.
    let late = node(dir.path(), "late", vec![addr(p0, ids[0])], false);
    std::thread::sleep(std::time::Duration::from_secs(5));
    assert!(held(&late, &ids).0.is_empty(), "a second ordinary node got in");
    // Its peer bootstrap dials in and is let in.
    let b1 = spawn_bootstrap(dir.path(), 1, &[p0, p1], &ids, Vec::new());
    let m = wait_for(30, "B1 linked to B0", || metrics(m0), |m| m["peer_bootstraps_connected"] == 1);
    assert_eq!(m["peer_bootstraps_connected"], 1);
    drop((b0, b1));
}
