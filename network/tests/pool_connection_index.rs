// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The patched libp2p-swarm's connection pool keeps its established connections by peer AND by
//! connection id (network/patched-deps/libp2p-swarm/src/connection/pool/established.rs), so finding
//! a connection by id is one lookup instead of a scan of every peer (profile 30 Nov: the scan was
//! 46% of a bootstrap's CPU at 2,500 peers). These tests hold the two maps to agreeing through every
//! way a connection comes and goes: the table directly (cases, and a long random run against a
//! plain list), and real swarms whose connections close, drop and come back while requests go by
//! connection id. The vendored crate's own tests can't build from the vendored copy, so they're here.
//!
//! Run:  cargo test -p openhydra-network --test pool_connection_index

use async_trait::async_trait;
use futures::prelude::*;
use libp2p::core::{transport::Transport, upgrade::Version};
use libp2p::identity::Keypair;
use libp2p::request_response as rr;
use libp2p::swarm::{ConnectionId, OpenHydraEstablished as Established, SwarmEvent};
use libp2p::{Multiaddr, PeerId, StreamProtocol, Swarm};
use std::collections::HashMap;
use std::{io, time::Duration};

fn id(n: usize) -> ConnectionId {
    ConnectionId::new_unchecked(n)
}

#[test]
fn a_connection_is_found_by_id_and_goes_with_its_last_peer_entry() {
    let (a, b) = (PeerId::random(), PeerId::random());
    let mut t: Established<u32> = Established::default();
    assert!(t.insert(a, id(1), 10).is_none());
    assert!(t.insert(a, id(2), 20).is_none());
    assert!(t.insert(b, id(3), 30).is_none());
    t.check().unwrap();
    assert_eq!(t.get_mut(id(2)).copied(), Some(20));
    assert_eq!(t.get_mut(id(3)).copied(), Some(30));
    assert_eq!(t.peer_of(id(3)), Some(b));
    assert_eq!((t.num_peers(), t.num_connections()), (2, 3));

    // The wrong peer for an id removes nothing.
    assert!(t.remove(&b, id(1)).is_none());
    t.check().unwrap();
    assert_eq!(t.num_connections(), 3);

    // One of a's two: a stays, with the other.
    let (v, left) = t.remove(&a, id(1)).unwrap();
    assert_eq!((v, left), (10, vec![id(2)]));
    assert!(t.get_mut(id(1)).is_none() && t.peer_of(id(1)).is_none());
    assert!(t.contains_peer(&a));
    t.check().unwrap();

    // a's last: a goes too.
    let (_, left) = t.remove(&a, id(2)).unwrap();
    assert!(left.is_empty());
    assert!(!t.contains_peer(&a) && t.get_mut(id(2)).is_none());
    assert_eq!((t.num_peers(), t.num_connections()), (1, 1));
    t.check().unwrap();

    // Removing twice is a no-op.
    assert!(t.remove(&a, id(2)).is_none());
    t.check().unwrap();
}

#[test]
fn the_same_id_for_the_same_peer_is_a_plain_replace() {
    let b = PeerId::random();
    let mut t: Established<u32> = Established::default();
    t.insert(b, id(7), 2);
    assert_eq!(t.insert(b, id(7), 3), Some(2));
    assert_eq!(t.num_connections(), 1);
    t.check().unwrap();
}

/// Connection ids are never reused, so one listed under a second peer is a bug: a debug build
/// stops on it (adversarial review 30 Nov: the release-build move drops the first peer's entry
/// without its close event).
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "already listed under another peer")]
fn an_id_listed_under_a_second_peer_stops_a_debug_build() {
    let (a, b) = (PeerId::random(), PeerId::random());
    let mut t: Established<u32> = Established::default();
    t.insert(a, id(7), 1);
    t.insert(b, id(7), 2);
}

#[test]
fn the_index_agrees_with_a_plain_list_through_a_long_random_run() {
    // What upstream did: a list of (peer, id, value), searched by id.
    let peers: Vec<PeerId> = (0..40).map(|_| PeerId::random()).collect();
    let mut model: Vec<(PeerId, usize, u64)> = Vec::new();
    let mut t: Established<u64> = Established::default();
    let mut next_id = 0usize;
    let mut seed: u64 = 0x5eed_1234_abcd_0001;
    let mut rnd = move |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    for step in 0..30_000u64 {
        match rnd(10) {
            // New connection (ids never reused, as in the swarm).
            0..=4 => {
                let p = peers[rnd(peers.len() as u64) as usize];
                next_id += 1;
                assert!(t.insert(p, id(next_id), step).is_none());
                model.push((p, next_id, step));
            }
            // A connection closes: the one the event names (right peer, right id).
            5..=7 if !model.is_empty() => {
                let i = rnd(model.len() as u64) as usize;
                let (p, c, v) = model.swap_remove(i);
                let (got, left) = t.remove(&p, id(c)).expect("present");
                assert_eq!(got, v);
                let want: std::collections::HashSet<ConnectionId> = model.iter().filter(|m| m.0 == p).map(|m| id(m.1)).collect();
                let left: std::collections::HashSet<ConnectionId> = left.into_iter().collect();
                assert_eq!(left, want, "the ids left for that peer");
            }
            // A close for an id that isn't there, or under the wrong peer: nothing changes.
            8 => {
                let p = peers[rnd(peers.len() as u64) as usize];
                let c = rnd(next_id as u64 + 5) as usize;
                let present = model.iter().any(|m| m.0 == p && m.1 == c);
                if !present {
                    assert!(t.remove(&p, id(c)).is_none());
                }
            }
            // Act on a connection found by id (what the swarm does per event).
            _ => {
                let c = rnd(next_id as u64 + 5) as usize;
                let want = model.iter_mut().find(|m| m.1 == c).map(|m| {
                    m.2 += 1;
                    m.2
                });
                let got = t.get_mut(id(c)).map(|v| {
                    *v += 1;
                    *v
                });
                assert_eq!(got, want, "step {step}: lookup of {c}");
            }
        }
        if step % 97 == 0 {
            t.check().unwrap_or_else(|e| panic!("step {step}: {e}"));
            let mut want_peers: Vec<PeerId> = model.iter().map(|m| m.0).collect();
            want_peers.sort();
            want_peers.dedup();
            assert_eq!(t.num_peers(), want_peers.len());
            assert_eq!(t.num_connections(), model.len());
            for p in &want_peers {
                let got: std::collections::HashSet<ConnectionId> = t.ids_of_peer(p).collect();
                let want: std::collections::HashSet<ConnectionId> = model.iter().filter(|m| m.0 == *p).map(|m| id(m.1)).collect();
                assert_eq!(got, want, "step {step}: the ids of a peer");
            }
        }
    }
    t.check().unwrap();
}

// --- Real swarms -------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Codec;

#[async_trait]
impl rr::Codec for Codec {
    type Protocol = StreamProtocol;
    type Request = u8;
    type Response = u8;

    async fn read_request<T: AsyncRead + Unpin + Send>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<u8> {
        let mut b = [0u8; 1];
        io.read_exact(&mut b).await?;
        Ok(b[0])
    }

    async fn read_response<T: AsyncRead + Unpin + Send>(&mut self, _: &StreamProtocol, io: &mut T) -> io::Result<u8> {
        let mut b = [0u8; 1];
        io.read_exact(&mut b).await?;
        Ok(b[0])
    }

    async fn write_request<T: AsyncWrite + Unpin + Send>(&mut self, _: &StreamProtocol, io: &mut T, r: u8) -> io::Result<()> {
        io.write_all(&[r]).await?;
        io.close().await
    }

    async fn write_response<T: AsyncWrite + Unpin + Send>(&mut self, _: &StreamProtocol, io: &mut T, r: u8) -> io::Result<()> {
        io.write_all(&[r]).await?;
        io.close().await
    }
}

fn swarm() -> Swarm<rr::Behaviour<Codec>> {
    let key = Keypair::generate_ed25519();
    let peer = PeerId::from(key.public());
    let transport = libp2p::tcp::tokio::Transport::default()
        .upgrade(Version::V1)
        .authenticate(libp2p::noise::Config::new(&key).unwrap())
        .multiplex(libp2p::yamux::Config::default())
        .boxed();
    let behaviour = rr::Behaviour::with_codec(Codec, [(StreamProtocol::new("/oh-test-pool/1"), rr::ProtocolSupport::Full)], rr::Config::default());
    Swarm::new(transport, behaviour, peer, libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(60)))
}

/// What a client does when told.
enum Cmd {
    Dial(Multiaddr),
    /// Close the connection it opened first.
    CloseFirst,
    DisconnectAll(PeerId),
}

/// A client: answers each request with request + 100, follows commands, reports its connections.
fn spawn_client(mut s: Swarm<rr::Behaviour<Codec>>) -> (PeerId, tokio::sync::mpsc::UnboundedSender<Cmd>) {
    let me = *s.local_peer_id();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Cmd>();
    tokio::spawn(async move {
        let mut mine: Vec<ConnectionId> = Vec::new();
        loop {
            tokio::select! {
                cmd = rx.recv() => match cmd {
                    Some(Cmd::Dial(a)) => { s.dial(a).unwrap(); }
                    Some(Cmd::CloseFirst) => { if let Some(c) = mine.first() { s.close_connection(*c); } }
                    Some(Cmd::DisconnectAll(p)) => { let _ = s.disconnect_peer_id(p); }
                    None => return,
                },
                e = s.select_next_some() => match e {
                    SwarmEvent::ConnectionEstablished { connection_id, .. } => mine.push(connection_id),
                    SwarmEvent::ConnectionClosed { connection_id, .. } => mine.retain(|c| *c != connection_id),
                    SwarmEvent::Behaviour(rr::Event::Message { message: rr::Message::Request { request, channel, .. }, .. }) => {
                        let _ = s.behaviour_mut().send_response(channel, request.wrapping_add(100));
                    }
                    _ => {}
                },
            }
        }
    });
    (me, tx)
}

/// Runs the server until `done` says so, or panics after 20 s with what it was waiting for.
async fn run_until(server: &mut Swarm<rr::Behaviour<Codec>>, what: &str, mut done: impl FnMut(&SwarmEvent<rr::Event<u8, u8>>) -> bool) {
    let deadline = tokio::time::sleep(Duration::from_secs(20));
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            e = server.select_next_some() => {
                if done(&e) {
                    return;
                }
            }
            _ = &mut deadline => panic!("timed out waiting for: {what}"),
        }
    }
}

/// The server asks each of `to` once; returns who answered right and who failed.
async fn ask_all(server: &mut Swarm<rr::Behaviour<Codec>>, to: &[PeerId]) -> (Vec<PeerId>, Vec<PeerId>) {
    let mut want: HashMap<rr::OutboundRequestId, (PeerId, u8)> = HashMap::new();
    for (i, p) in to.iter().enumerate() {
        let q = i as u8;
        want.insert(server.behaviour_mut().send_request(p, q), (*p, q));
    }
    let (mut ok, mut failed) = (Vec::new(), Vec::new());
    let n = want.len();
    run_until(server, "every request to finish", |e| {
        match e {
            SwarmEvent::Behaviour(rr::Event::Message { peer, message: rr::Message::Response { request_id, response }, .. }) => {
                let (p, q) = want[request_id];
                assert_eq!(*peer, p, "the request reached the peer it was for, and its answer came from there");
                assert_eq!(*response, q.wrapping_add(100), "the answer of the peer asked");
                ok.push(p);
            }
            SwarmEvent::Behaviour(rr::Event::OutboundFailure { request_id, .. }) => failed.push(want[request_id].0),
            _ => {}
        }
        ok.len() + failed.len() == n
    })
    .await;
    (ok, failed)
}

#[tokio::test]
async fn requests_reach_the_right_connection_as_connections_close_drop_and_return() {
    let mut server = swarm();
    server.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
    let addr: Multiaddr = loop {
        if let SwarmEvent::NewListenAddr { address, .. } = server.select_next_some().await {
            break address;
        }
    };
    let sid = *server.local_peer_id();
    let clients: Vec<_> = (0..6).map(|_| spawn_client(swarm())).collect();
    let ids: Vec<PeerId> = clients.iter().map(|c| c.0).collect();

    // Everyone connects; client 0 twice (two connections to one peer).
    for (_, tx) in &clients {
        tx.send(Cmd::Dial(addr.clone())).unwrap();
    }
    clients[0].1.send(Cmd::Dial(addr.clone())).unwrap();
    let mut up = 0;
    run_until(&mut server, "7 connections", |e| {
        if matches!(e, SwarmEvent::ConnectionEstablished { .. }) {
            up += 1;
        }
        up == 7
    })
    .await;
    server.openhydra_check_pool_index().unwrap();
    assert_eq!(server.network_info().num_peers(), 6);
    assert_eq!(server.network_info().connection_counters().num_established(), 7);

    let (ok, failed) = ask_all(&mut server, &ids).await;
    assert_eq!((ok.len(), failed.len()), (6, 0), "round 1: everyone answers");
    server.openhydra_check_pool_index().unwrap();

    // Client 0 closes one of its two; client 1 drops the server; client 2 drops and comes back.
    clients[0].1.send(Cmd::CloseFirst).unwrap();
    clients[1].1.send(Cmd::DisconnectAll(sid)).unwrap();
    clients[2].1.send(Cmd::DisconnectAll(sid)).unwrap();
    let mut closed = 0;
    run_until(&mut server, "3 connections closed", |e| {
        if matches!(e, SwarmEvent::ConnectionClosed { .. }) {
            closed += 1;
        }
        closed == 3
    })
    .await;
    server.openhydra_check_pool_index().unwrap();
    assert_eq!(server.network_info().num_peers(), 4, "client 1 and 2 gone, client 0 kept by its other connection");
    clients[2].1.send(Cmd::Dial(addr.clone())).unwrap();
    run_until(&mut server, "client 2 back", |e| matches!(e, SwarmEvent::ConnectionEstablished { peer_id, .. } if *peer_id == ids[2])).await;
    server.openhydra_check_pool_index().unwrap();
    assert_eq!(server.network_info().num_peers(), 5);

    // Round 2: everyone connected answers (client 0 on its remaining connection, client 2 on its
    // new one); client 1, gone and with no address known, fails.
    let (mut ok, failed) = ask_all(&mut server, &ids).await;
    ok.sort();
    let mut want: Vec<PeerId> = ids.iter().copied().filter(|p| *p != ids[1]).collect();
    want.sort();
    assert_eq!(ok, want, "round 2: the connected five answer");
    assert_eq!(failed, vec![ids[1]], "round 2: the one that left fails");
    server.openhydra_check_pool_index().unwrap();

    // Everyone leaves: the server's table empties completely.
    for (_, tx) in &clients {
        tx.send(Cmd::DisconnectAll(sid)).unwrap();
    }
    let mut left = server.network_info().connection_counters().num_established();
    run_until(&mut server, "no connections left", |e| {
        if matches!(e, SwarmEvent::ConnectionClosed { .. }) {
            left -= 1;
        }
        left == 0
    })
    .await;
    server.openhydra_check_pool_index().unwrap();
    assert_eq!(server.network_info().num_peers(), 0);
}
