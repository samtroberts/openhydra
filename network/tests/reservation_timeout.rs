//! Review 2 Dec 2026 (accepted risk 2, fixed): a relay reservation keeps a node off a busy bootstrap's
//! probation only while it lasts. End to end: a real `openhydra-bootstrap` (soft limit 1,
//! reservations of 10 s unrenewed: hidden `--test-reservation-secs`) and two bare libp2p relay
//! clients. One keeps renewing its reservation and stays; the other stops (it closes its relayed
//! listener: the client renews once more, then can't hand the renewal on and stops), its reservation
//! times out on the bootstrap, and the bootstrap, still over its soft limit, closes its connection
//! after the probation grace. Before the fix a reservation once made kept a node for good.
//!
//! Run:  cargo test -p openhydra-network --test reservation_timeout

mod phase3_common;

use std::sync::mpsc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use libp2p::{identity::Keypair, multiaddr::Protocol, noise, ping, relay, swarm::SwarmEvent, tcp, yamux, Multiaddr, PeerId, Transport};
use phase3_common::*;

#[derive(libp2p::swarm::NetworkBehaviour)]
#[behaviour(prelude = "libp2p::swarm::derive_prelude")]
struct Client {
    relay: relay::client::Behaviour,
    ping: ping::Behaviour,
}

#[derive(Debug, PartialEq)]
enum Seen {
    Reserved,
    Closed,
}

/// `t` with Noise and Yamux.
fn secure<T>(t: T, keypair: &Keypair) -> openhydra_network::transport::BoxedTransport
where
    T: Transport + Send + Unpin + 'static,
    T::Output: futures::AsyncRead + futures::AsyncWrite + Send + Unpin + 'static,
    T::Error: std::error::Error + Send + Sync + 'static,
    T::Dial: Send + 'static,
    T::ListenerUpgrade: Send + 'static,
{
    t.upgrade(libp2p::core::upgrade::Version::V1Lazy)
        .authenticate(noise::Config::new(keypair).unwrap())
        .multiplex(yamux::Config::default())
        .map(|(p, m), _| (p, libp2p::core::muxing::StreamMuxerBox::new(m)))
        .boxed()
}

/// A bare relay client: reserves on `bootstrap` (its listener on the circuit address), and, if
/// `lapse`, closes that listener once reserved. Reports what it sees until `run_for` is over.
fn client(bootstrap: Multiaddr, bootstrap_id: PeerId, lapse: bool, run_for: Duration, tx: mpsc::Sender<(Seen, Instant)>) {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async move {
        let keypair = Keypair::generate_ed25519();
        let peer_id = keypair.public().to_peer_id();
        let (relay_transport, relay_client) = relay::client::new(peer_id);
        let circuits = secure(relay_transport, &keypair);
        let direct = secure(tcp::tokio::Transport::new(tcp::Config::default()), &keypair);
        let transport = openhydra_network::transport::either_transport(circuits, direct);
        let mut swarm = libp2p::Swarm::new(
            transport,
            Client { relay: relay_client, ping: ping::Behaviour::default() },
            peer_id,
            libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(600)),
        );
        let listener = swarm.listen_on(bootstrap.with(Protocol::P2pCircuit)).unwrap();
        let end = tokio::time::sleep(run_for);
        tokio::pin!(end);
        let mut reserved = false;
        loop {
            tokio::select! {
                _ = &mut end => return,
                ev = swarm.select_next_some() => match ev {
                    SwarmEvent::Behaviour(ClientEvent::Relay(relay::client::Event::ReservationReqAccepted { renewal: false, .. })) if !reserved => {
                        reserved = true;
                        let _ = tx.send((Seen::Reserved, Instant::now()));
                        if lapse {
                            swarm.remove_listener(listener);
                        }
                    }
                    SwarmEvent::ConnectionClosed { peer_id, num_established: 0, .. } if peer_id == bootstrap_id => {
                        let _ = tx.send((Seen::Closed, Instant::now()));
                        return;
                    }
                    _ => {}
                },
            }
        }
    })
}

#[test]
fn a_lapsed_reservation_no_longer_keeps_a_node_on_a_busy_bootstrap() {
    const RESERVATION: u64 = 10;
    let dir = tempfile::tempdir().unwrap();
    let (boots, ids, ports) = bootstraps(dir.path(), 1, |_| {
        vec!["--soft-max-incoming".into(), "1".into(), "--test-reservation-secs".into(), RESERVATION.to_string()]
    });
    let at: Multiaddr = addr(ports[0], ids[0]).parse().unwrap();
    let run_for = Duration::from_secs(90);

    // First the one that keeps renewing (under the soft limit when it connects).
    let (tx_keep, rx_keep) = mpsc::channel();
    let (a, b) = (at.clone(), ids[0]);
    let keeper = std::thread::spawn(move || client(a, b, false, run_for, tx_keep));
    assert_eq!(rx_keep.recv_timeout(Duration::from_secs(20)).expect("the keeper reserved").0, Seen::Reserved);

    // Then the one that lets its reservation lapse: over the soft limit, kept by its reservation.
    let (tx_lapse, rx_lapse) = mpsc::channel();
    let (a, b) = (at.clone(), ids[0]);
    let lapser = std::thread::spawn(move || client(a, b, true, run_for, tx_lapse));
    let (seen, reserved_at) = rx_lapse.recv_timeout(Duration::from_secs(20)).expect("the lapser reserved");
    assert_eq!(seen, Seen::Reserved);

    // Its reservation times out (it renews once, at 3/4 of the time, then stops: about 1.75 × 10 s),
    // and the bootstrap closes it after the 5 s grace.
    let (seen, closed_at) = rx_lapse.recv_timeout(Duration::from_secs(60)).expect("the bootstrap closed the lapsed node");
    assert_eq!(seen, Seen::Closed);
    let after = closed_at - reserved_at;
    assert!(after >= Duration::from_secs(RESERVATION), "closed before its reservation could time out: {after:?}");
    let log = boots[0].as_ref().unwrap().log();
    assert!(log.contains("relay reservation timed out"), "no timeout in the bootstrap's log");

    // The one that renews is still there, well past several of its reservation periods.
    std::thread::sleep(Duration::from_secs(2 * RESERVATION));
    assert!(rx_keep.try_recv().is_err(), "the renewing node was closed");
    eprintln!("lapsed node closed {after:?} after reserving");
    drop(boots);
    let _ = (keeper.join(), lapser.join());
}
