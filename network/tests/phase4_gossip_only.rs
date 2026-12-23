//! Phase 4 of the bootstrap scaling plan, hard cutover (1 Dec 2026): providers announce by gossip
//! only, Kademlia holds no model records, and a lookup goes to the node's bootstrap's registry.
//! Real `openhydra-bootstrap` processes and agent nodes.
//!
//! - A provider on one bootstrap and a consumer on another (each let only onto its own): the
//!   consumer's `discover` finds the provider (through its bootstrap's registry, which holds a copy
//!   of the other's), and neither bootstrap received or holds a Kademlia record or provider record
//!   (the agents' own stores aren't looked at: they refuse records, `handle_inbound_kad_request`).
//! - A client of the old kind writing a record and a provider record to a bootstrap's Kademlia:
//!   both refused, the store stays empty.
//!
//! Run:  cargo test -p openhydra-network --test phase4_gossip_only

mod phase3_common;

use std::time::Duration;

use libp2p::PeerId;
use phase3_common::*;

#[test]
fn discovery_works_with_no_kademlia_records_anywhere() {
    const MODEL: &str = "phase4-model";
    let dir = tempfile::tempdir().unwrap();
    let key_of = |d: &std::path::Path, file: &str| {
        std::fs::create_dir_all(d).unwrap();
        openhydra_network::identity::Identity::load_or_create(&d.join(file)).unwrap().keypair.public().to_peer_id()
    };
    let provider_id = key_of(&dir.path().join("provider"), "node.key");
    let consumer_id = key_of(&dir.path().join("consumer"), "node.key");
    let b_ids: Vec<PeerId> = (0..2).map(|i| key_of(&dir.path().join(format!("b{i}")), "bootstrap.key")).collect();
    for (i, own) in [(0, provider_id), (1, consumer_id)] {
        std::fs::write(dir.path().join(format!("allow{i}.txt")), format!("{}\n{own}\n", b_ids[1 - i])).unwrap();
    }
    let mports = [free_port(), free_port()];
    let (_boots, ids, ports) = bootstraps(dir.path(), 2, |i| {
        vec![
            "--allow-peers-file".into(),
            dir.path().join(format!("allow{i}.txt")).to_str().unwrap().into(),
            "--metrics-bind".into(),
            format!("127.0.0.1:{}", mports[i]),
        ]
    });
    assert_eq!(ids, b_ids);
    let provider = node(dir.path(), "provider", vec![addr(ports[0], ids[0])], true);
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
    // B1's registry holds a copy of B0's entry (announced until then, as a provider re-announces).
    wait_for(60, "B1 holds a copy of the provider's entry", || {
        announce();
        metrics(mports[1])
    }, |m| m["registry_synced"].as_u64() >= Some(1));
    // The consumer joins only now, after the last announcement has settled (gossip isn't replayed to
    // a newcomer; under load the bootstraps can still be checking the last one a few seconds on,
    // review 1 Dec): its discover can only find the provider by asking its bootstrap's registry.
    std::thread::sleep(Duration::from_secs(5));
    let consumer = node(dir.path(), "consumer", vec![addr(ports[1], ids[1])], false);
    wait_for(30, "the consumer is on B1", || held(&consumer, &ids).0, |on| on == &vec![ids[1]]);
    assert!(consumer.models_of(provider.libp2p_peer_id().to_string()).unwrap().is_empty(), "nothing heard by gossip yet");
    let found = wait_for(20, "discover found the provider", || consumer.discover(MODEL).unwrap_or_default(), |f| f.iter().any(|p| p.libp2p_peer_id == provider.libp2p_peer_id()));
    assert!(found.iter().all(|p| p.model_id == MODEL));
    // No Kademlia record or provider record was sent to, or is held by, either bootstrap.
    for port in mports {
        let m = wait_for(10, "metrics", || metrics(port), |m| !m.is_null());
        for k in ["kad_records", "kad_provider_records", "put_record_in", "add_provider_in"] {
            assert_eq!(m[k], 0, "{k} at :{port}: {m}");
        }
    }
}

#[test]
fn a_bootstrap_refuses_kademlia_records_from_a_client_of_the_old_kind() {
    use futures::StreamExt;
    use libp2p::kad;
    let dir = tempfile::tempdir().unwrap();
    let mport = free_port();
    let (_boots, ids, ports) = bootstraps(dir.path(), 1, |_| vec!["--metrics-bind".into(), format!("127.0.0.1:{mport}")]);
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let mut swarm = libp2p::SwarmBuilder::with_new_identity()
            .with_tokio()
            .with_tcp(libp2p::tcp::Config::default(), libp2p::noise::Config::new, libp2p::yamux::Config::default)
            .unwrap()
            .with_behaviour(|k| {
                let me = k.public().to_peer_id();
                let mut cfg = kad::Config::new(libp2p::StreamProtocol::new("/openhydra/kad/1.0.0"));
                cfg.set_query_timeout(Duration::from_secs(10));
                kad::Behaviour::with_config(me, kad::store::MemoryStore::new(me), cfg)
            })
            .unwrap()
            .with_swarm_config(|c| c.with_idle_connection_timeout(Duration::from_secs(30)))
            .build();
        let b: libp2p::Multiaddr = format!("/ip4/127.0.0.1/tcp/{}", ports[0]).parse().unwrap();
        swarm.behaviour_mut().add_address(&ids[0], b);
        swarm.behaviour_mut().set_mode(Some(kad::Mode::Client));
        let record = kad::Record::new(kad::RecordKey::new(&"/openhydra/model/m/x"), b"old".to_vec());
        swarm.behaviour_mut().put_record(record, kad::Quorum::One).unwrap();
        swarm.behaviour_mut().start_providing(kad::RecordKey::new(&"/openhydra/model-providers/m")).unwrap();
        let mut done = 0;
        let deadline = tokio::time::sleep(Duration::from_secs(30));
        tokio::pin!(deadline);
        while done < 2 {
            tokio::select! {
                _ = &mut deadline => break,
                ev = swarm.select_next_some() => {
                    if let libp2p::swarm::SwarmEvent::Behaviour(kad::Event::OutboundQueryProgressed { result, step, .. }) = ev {
                        if step.last && matches!(result, kad::QueryResult::PutRecord(_) | kad::QueryResult::StartProviding(_)) {
                            done += 1;
                        }
                    }
                }
            }
        }
    });
    let m = wait_for(15, "the writes arrived", || metrics(mport), |m| m["put_record_in"].as_u64() >= Some(1) && m["add_provider_in"].as_u64() >= Some(1));
    assert_eq!((m["kad_records"].as_u64(), m["kad_provider_records"].as_u64()), (Some(0), Some(0)), "nothing stored: {m}");
}

/// 1 Dec 2026: a node compares its clock with its bootstrap's (in every registry reply) soon after
/// its home connects, and says how far off it is on its status: `error` when its announcements
/// would be refused (more than 5 min ahead), `ok` within 2 min. Each bootstrap here reports its time
/// shifted (`--test-clock-offset-ms`), as if its clock, or the node's, were off.
#[test]
fn a_node_sees_how_far_its_clock_is_from_its_bootstraps() {
    let dir = tempfile::tempdir().unwrap();
    // B0 reports a time 400 s behind ours: to a node of ours, its own clock is 400 s ahead.
    let (_b0, ids0, ports0) = bootstraps(&dir.path().join("skewed"), 1, |_| vec!["--test-clock-offset-ms".into(), "-400000".into()]);
    let (_b1, ids1, ports1) = bootstraps(&dir.path().join("right"), 1, |_| vec!["--test-clock-offset-ms".into(), "30000".into()]);
    let provider = node(dir.path(), "provider", vec![addr(ports0[0], ids0[0])], true);
    let consumer = node(dir.path(), "consumer", vec![addr(ports1[0], ids1[0])], false);
    let s = wait_for(30, "the provider compared its clock", || provider.status().unwrap(), |s| s.clock_skew_state == "error");
    let skew = s.clock_skew_ms.unwrap();
    assert!((399_000..=401_000).contains(&skew), "{skew}");
    let s = wait_for(30, "the consumer compared its clock", || consumer.status().unwrap(), |s| s.clock_skew_state == "ok");
    let skew = s.clock_skew_ms.unwrap();
    assert!((-31_000..=-29_000).contains(&skew), "{skew}");
}

/// Phase 4 design note 3 (1 Dec 2026): a directory-only bootstrap (`--no-relay`) carries no one's
/// traffic: a provider given it and an ordinary bootstrap reserves on the ordinary one only, and
/// the directory-only one still lists the provider in its registry.
#[test]
fn a_directory_only_bootstrap_relays_nothing_and_still_lists_providers() {
    const MODEL: &str = "phase4-dir-only";
    let dir = tempfile::tempdir().unwrap();
    let (boots, ids, ports) = bootstraps(dir.path(), 2, |i| if i == 0 { vec!["--no-relay".into()] } else { Vec::new() });
    assert!(boots[0].as_ref().unwrap().log().contains("--no-relay: directory only"));
    let provider = node(dir.path(), "provider", (0..2).map(|i| addr(ports[i], ids[i])).collect(), true);
    let consumer = node(dir.path(), "consumer", vec![addr(ports[0], ids[0])], false);
    let reserved = wait_for(40, "a reservation on the ordinary bootstrap", || provider.status().unwrap().relay_reservations, |r| r.iter().any(|a| a.contains(&ids[1].to_string())));
    std::thread::sleep(std::time::Duration::from_secs(10));
    let reserved_later = provider.status().unwrap().relay_reservations;
    assert!(!reserved.iter().chain(&reserved_later).any(|a| a.contains(&ids[0].to_string())), "none on the directory-only one: {reserved_later:?}");
    // It still lists the provider: a consumer that knows only it finds the model there.
    let found = wait_for(60, "the directory-only bootstrap lists the provider", || {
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
            .expect("announce");
        consumer.query_registry(MODEL).unwrap_or_default()
    }, |f| !f.is_empty());
    assert!(found.iter().any(|p| p.libp2p_peer_id == provider.libp2p_peer_id()));
}

/// Phase 4 design note 1 (1 Dec 2026): a node with no bootstrap to ask reads a snapshot of the
/// provider records a peer knows. What comes that way is unconfirmed: listed apart on its status,
/// not among its known providers, and offered by a lookup only when nothing else is known. Once the
/// node reaches the provider, its records are known like any other's.
#[test]
fn a_peers_snapshot_is_unconfirmed_until_the_provider_is_reached() {
    const MODEL: &str = "phase4-snapshot";
    let dir = tempfile::tempdir().unwrap();
    let (_boots, ids, ports) = bootstraps(dir.path(), 1, |_| Vec::new());
    let provider = node(dir.path(), "provider", vec![addr(ports[0], ids[0])], true);
    let peer = node(dir.path(), "peer", vec![addr(ports[0], ids[0])], false);
    // The peer knows the provider (by gossip through the bootstrap).
    wait_for(60, "the peer knows the provider", || {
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
            .expect("announce");
        peer.models_of(provider.libp2p_peer_id().to_string()).unwrap()
    }, |m| m.iter().any(|x| x == MODEL));
    // The loop above announced every 500 ms, and the peer keeps each gossip message for its peers'
    // IWANT requests for GOSSIP_HISTORY heartbeats: a node meshing with it within that window is
    // sent the provider's own announcement and knows it outright, never as unconfirmed. On GitHub's
    // Linux runner the loop ran ~30 s longer and the lonely node below received 5 of them (22 Dec
    // 2026, twice). Let the last ones age out first.
    std::thread::sleep(Duration::from_secs(openhydra_network::swarm::GOSSIP_HISTORY as u64 + 5));

    // A node with no bootstrap asks the peer for its snapshot.
    let lonely = node(dir.path(), "lonely", Vec::new(), false);
    let listen = |h: &openhydra_network::handle::NetworkHandle| wait_for(10, "a listen address", || h.status().unwrap().listen_addrs, |a| !a.is_empty())[0].clone();
    // Review 2 Dec (accepted risk 3): asked over a fresh connection, the peer doesn't answer; it
    // answers one that has been open a minute.
    let peer_addr = listen(&peer);
    let connected_at = std::time::Instant::now();
    lonely.snapshot_from_for_tests(peer.libp2p_peer_id(), &peer_addr).unwrap();
    std::thread::sleep(Duration::from_secs(5));
    assert!(lonely.status().unwrap().unconfirmed_models.is_empty(), "answered over a fresh connection");
    std::thread::sleep(openhydra_network::peer_snapshot::MIN_CONNECTED.saturating_sub(connected_at.elapsed()) + Duration::from_secs(2));
    lonely.snapshot_from_for_tests(peer.libp2p_peer_id(), &peer_addr).unwrap();
    // Known some other way already (gossip, or a connection to the provider), the snapshot can't
    // make it unconfirmed: say so, rather than wait 30 s for something that can't happen.
    let before = lonely.status().unwrap();
    assert!(!before.known_providers.iter().any(|p| p.model_id == MODEL), "known before the snapshot (gossip copies {}, peers {:?})", before.counters.gossip_unique, before.peers.iter().map(|p| &p.peer_id).collect::<Vec<_>>());
    let s = wait_for(30, "the model is unconfirmed", || lonely.status().unwrap(), |s| s.unconfirmed_models.iter().any(|m| m == MODEL));
    assert!(!s.known_providers.iter().any(|p| p.model_id == MODEL), "not among the known providers");
    // A lookup with nothing else to go on offers it.
    let found = lonely.discover(MODEL).unwrap();
    assert!(found.iter().any(|p| p.libp2p_peer_id == provider.libp2p_peer_id()), "{found:?}");

    // Reaching the provider confirms it.
    lonely.dial_for_tests(provider.libp2p_peer_id(), &listen(&provider)).unwrap();
    let s = wait_for(30, "the provider is confirmed", || lonely.status().unwrap(), |s| s.known_providers.iter().any(|p| p.model_id == MODEL));
    assert!(!s.unconfirmed_models.iter().any(|m| m == MODEL), "{:?}", s.unconfirmed_models);
}

/// Review 1 Dec: lookups for one model while one runs join it: twenty callers asking at once for a
/// model nobody serves cost the bootstrap one lookup, not twenty (each discover sent its own).
///
/// 20 Dec (Linux): counted from the bootstrap's log, for this model only. The metrics' `lookups`
/// also counts the node's clock check (a lookup of nothing, soon after its home connects), which the
/// once-a-second metrics could miss in "before"; and the callers start together (a barrier): spawned
/// one by one they reached the node over a few milliseconds, longer than a lookup on loopback takes.
#[test]
fn simultaneous_lookups_for_a_model_share_one_registry_query() {
    let dir = tempfile::tempdir().unwrap();
    let mport = free_port();
    let (boots, ids, ports) = bootstraps(dir.path(), 1, |_| vec!["--metrics-bind".into(), format!("127.0.0.1:{mport}")]);
    let consumer = std::sync::Arc::new(node(dir.path(), "consumer", vec![addr(ports[0], ids[0])], false));
    wait_for(30, "connected", || held(&consumer, &ids).0, |on| !on.is_empty());
    let asked = || boots[0].as_ref().unwrap().log().lines().filter(|l| l.contains("C7 registry: answering query") && l.contains("model=nobody-serves-this ")).count();
    assert_eq!(asked(), 0);
    let start = std::sync::Arc::new(std::sync::Barrier::new(20));
    let threads: Vec<_> = (0..20)
        .map(|_| {
            let (c, start) = (consumer.clone(), start.clone());
            std::thread::spawn(move || {
                start.wait();
                c.discover("nobody-serves-this").unwrap()
            })
        })
        .collect();
    for t in threads {
        assert!(t.join().unwrap().is_empty());
    }
    // Every discover has been answered, so each lookup was answered (and logged) before it.
    let n = asked();
    assert!((1..=2).contains(&n), "{n} lookups for 20 simultaneous discovers");
    // The metrics count them too.
    wait_for(10, "the metrics caught up", || metrics(mport)["lookups"].as_u64().unwrap_or(0), |m| *m >= n as u64);
}
