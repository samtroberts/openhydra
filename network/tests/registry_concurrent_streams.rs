// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Review F3 (fix plan workstream E, 2 Dec 2026): with private-swarm traffic on its own protocol, the
//! registry is back to libp2p's 100 streams a connection. At the 16 it had been given, a bootstrap
//! asking a peer bootstrap whether many providers were gone at once had all but 16 checks fail, and
//! reported live providers as gone. Here 64 queries are open on one connection at the same time
//! (the server holds every answer until all have arrived), and all are answered.

use libp2p::core::{transport::Transport, upgrade::Version};
use libp2p::identity::Keypair;
use libp2p::request_response as rr;
use libp2p::swarm::SwarmEvent;
use libp2p::{futures::StreamExt, Multiaddr, PeerId, Swarm};
use openhydra_network::registry_proto::{registry_behaviour, RegistryCodec, RegistryQuery, RegistryReply};
use std::time::Duration;

fn swarm() -> Swarm<rr::Behaviour<RegistryCodec>> {
    let key = Keypair::generate_ed25519();
    let peer = PeerId::from(key.public());
    let transport = libp2p::tcp::tokio::Transport::default()
        .upgrade(Version::V1)
        .authenticate(libp2p::noise::Config::new(&key).unwrap())
        .multiplex(libp2p::yamux::Config::default())
        .boxed();
    Swarm::new(
        transport,
        registry_behaviour(rr::ProtocolSupport::Full),
        peer,
        libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(60)),
    )
}

#[tokio::test]
async fn sixty_four_registry_queries_open_at_once_are_all_answered() {
    const N: usize = 64;
    let mut server = swarm();
    let mut client = swarm();
    server.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
    let addr: Multiaddr = loop {
        if let SwarmEvent::NewListenAddr { address, .. } = server.select_next_some().await {
            break address;
        }
    };
    let server_id = *server.local_peer_id();
    #[allow(deprecated)]
    client.behaviour_mut().add_address(&server_id, addr.clone());
    // Connected first: a request sent while the first dial is under way fails with that dial's
    // second attempt (refused as already dialling), which isn't what is tested here.
    client.dial(addr).unwrap();
    loop {
        tokio::select! {
            e = client.select_next_some() => if let SwarmEvent::ConnectionEstablished { .. } = e { break },
            _ = server.select_next_some() => {}
        }
    }
    for i in 0..N {
        client.behaviour_mut().send_request(&server_id, RegistryQuery { direct_of: Some(format!("provider-{i}")), ..Default::default() });
    }
    let mut held = Vec::new();
    let (mut answered, mut failed) = (0usize, 0usize);
    // The server answers once all N are open (or after 5 s, with what it has).
    let release = tokio::time::sleep(Duration::from_secs(5));
    tokio::pin!(release);
    let deadline = tokio::time::sleep(Duration::from_secs(30));
    tokio::pin!(deadline);
    let mut released = false;
    while answered + failed < N {
        tokio::select! {
            e = server.select_next_some() => {
                if let SwarmEvent::Behaviour(rr::Event::Message { message: rr::Message::Request { channel, .. }, .. }) = e {
                    held.push(channel);
                    if held.len() == N && !released {
                        released = true;
                        for ch in held.drain(..) {
                            let _ = server.behaviour_mut().send_response(ch, RegistryReply::default());
                        }
                    }
                }
            }
            e = client.select_next_some() => match e {
                SwarmEvent::Behaviour(rr::Event::Message { message: rr::Message::Response { .. }, .. }) => answered += 1,
                SwarmEvent::Behaviour(rr::Event::OutboundFailure { error, .. }) => {
                    if failed == 0 {
                        eprintln!("first failure: {error}");
                    }
                    failed += 1
                }
                _ => {}
            },
            _ = &mut release, if !released => {
                released = true;
                for ch in held.drain(..) {
                    let _ = server.behaviour_mut().send_response(ch, RegistryReply::default());
                }
            }
            _ = &mut deadline => panic!("answered {answered}, failed {failed}"),
        }
    }
    assert_eq!((answered, failed), (N, 0), "every query answered, none refused for want of a stream");
}
