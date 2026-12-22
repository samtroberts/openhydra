// Copyright 2021 Protocol Labs.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

//! [`ConnectionHandler`] handling relayed connection potentially upgraded to a direct connection.

use crate::behaviour::{CandidateSource, Role};
use crate::{protocol, PROTOCOL_NAME};
use either::Either;
use futures::future;
use libp2p_core::multiaddr::Multiaddr;
use libp2p_core::upgrade::{DeniedUpgrade, ReadyUpgrade};
use libp2p_core::ConnectedPoint;
use libp2p_swarm::handler::{
    ConnectionEvent, DialUpgradeError, FullyNegotiatedInbound, FullyNegotiatedOutbound,
    ListenUpgradeError,
};
use libp2p_swarm::{
    ConnectionHandler, ConnectionHandlerEvent, StreamProtocol, StreamUpgradeError,
    SubstreamProtocol,
};
use protocol::{inbound, outbound};
use libp2p_identity::PeerId;
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

#[derive(Debug)]
pub enum Command {
    Connect,
}

#[derive(Debug)]
pub enum Event {
    InboundConnectNegotiated { remote_addrs: Vec<Multiaddr> },
    /// OpenHydra patch: `rtt`, the round trip of the CONNECT exchange through the relay.
    OutboundConnectNegotiated { remote_addrs: Vec<Multiaddr>, rtt: std::time::Duration },
    InboundConnectFailed { error: inbound::Error },
    OutboundConnectFailed { error: outbound::Error },
    /// OpenHydra patch (20 Dec 2026, work item A): the addresses the message just built from the
    /// candidate source carried; sent right before the exchange's result.
    OhOffered { addrs: Vec<Multiaddr> },
}

/// OpenHydra patch (20 Dec 2026, work item A): where a message's addresses come from.
enum Candidates {
    /// Upstream: the behaviour's list, copied when the relayed connection was made.
    Fixed(Vec<Multiaddr>),
    /// Read from the source when each message is built.
    Source { source: Arc<dyn CandidateSource>, remote: PeerId, role: Role },
}

/// What reads a message's addresses when it is built.
type CandidateReader = Box<dyn FnOnce() -> Vec<Multiaddr> + Send>;

pub struct Handler {
    endpoint: ConnectedPoint,
    /// Queue of events to return when polled.
    queued_events: VecDeque<
        ConnectionHandlerEvent<
            <Self as ConnectionHandler>::OutboundProtocol,
            <Self as ConnectionHandler>::OutboundOpenInfo,
            <Self as ConnectionHandler>::ToBehaviour,
        >,
    >,

    // Inbound DCUtR handshakes
    inbound_stream: futures_bounded::FuturesSet<Result<Vec<Multiaddr>, inbound::Error>>,

    // Outbound DCUtR handshake.
    outbound_stream: futures_bounded::FuturesSet<Result<(Vec<Multiaddr>, Duration), outbound::Error>>,

    /// The addresses we will send to the other party for hole-punching attempts.
    holepunch_candidates: Candidates,

    /// OpenHydra patch (20 Dec 2026, work item A): the addresses the last message built from the
    /// source carried, until reported to the behaviour.
    oh_built: Arc<Mutex<Option<Vec<Multiaddr>>>>,
}

impl Handler {
    pub fn new(endpoint: ConnectedPoint, holepunch_candidates: Vec<Multiaddr>) -> Self {
        Self::with(endpoint, Candidates::Fixed(holepunch_candidates))
    }

    /// OpenHydra patch (20 Dec 2026, work item A): a handler that reads `source` for each message it
    /// builds, for the peer `remote` (the relayed connection's listening side starts exchanges).
    pub fn with_source(endpoint: ConnectedPoint, source: Arc<dyn CandidateSource>, remote: PeerId) -> Self {
        let role = if endpoint.is_listener() { Role::Initiator } else { Role::Answerer };
        Self::with(endpoint, Candidates::Source { source, remote, role })
    }

    fn with(endpoint: ConnectedPoint, holepunch_candidates: Candidates) -> Self {
        Self {
            endpoint,
            queued_events: Default::default(),
            inbound_stream: futures_bounded::FuturesSet::new(Duration::from_secs(10), 1),
            outbound_stream: futures_bounded::FuturesSet::new(Duration::from_secs(10), 1),
            holepunch_candidates,
            oh_built: Default::default(),
        }
    }

    /// Tests: what a message built now would carry (read as a message is built).
    #[cfg(test)]
    pub(crate) fn read_candidates_for_tests(&self) -> Vec<Multiaddr> {
        (self.candidates_reader())()
    }

    /// OpenHydra patch (20 Dec 2026, work item A): what reads a message's addresses at the moment it is
    /// called (the source's answer then, kept to be reported), or upstream's fixed list.
    fn candidates_reader(&self) -> CandidateReader {
        match &self.holepunch_candidates {
            Candidates::Fixed(list) => {
                let list = list.clone();
                Box::new(move || list)
            }
            Candidates::Source { source, remote, role } => {
                let (source, remote, role, built) = (source.clone(), *remote, *role, self.oh_built.clone());
                Box::new(move || {
                    let list = source.candidates(&remote, role);
                    *built.lock().unwrap_or_else(|e| e.into_inner()) = Some(list.clone());
                    list
                })
            }
        }
    }

    fn on_fully_negotiated_inbound(
        &mut self,
        FullyNegotiatedInbound {
            protocol: output, ..
        }: FullyNegotiatedInbound<
            <Self as ConnectionHandler>::InboundProtocol,
            <Self as ConnectionHandler>::InboundOpenInfo,
        >,
    ) {
        match output {
            future::Either::Left(stream) => {
                // OpenHydra patch (20 Dec 2026, work item A): read after the peer's CONNECT arrives.
                let candidates = self.candidates_reader();
                if self
                    .inbound_stream
                    .try_push(inbound::handshake(
                        stream,
                        candidates,
                    ))
                    .is_err()
                {
                    tracing::warn!(
                        "New inbound connect stream while still upgrading previous one. Replacing previous with new.",
                    );
                }
            }
            // A connection listener denies all incoming substreams, thus none can ever be fully negotiated.
            future::Either::Right(output) => void::unreachable(output),
        }
    }

    fn on_fully_negotiated_outbound(
        &mut self,
        FullyNegotiatedOutbound {
            protocol: stream, ..
        }: FullyNegotiatedOutbound<
            <Self as ConnectionHandler>::OutboundProtocol,
            <Self as ConnectionHandler>::OutboundOpenInfo,
        >,
    ) {
        assert!(
            self.endpoint.is_listener(),
            "A connection dialer never initiates a connection upgrade."
        );
        // OpenHydra patch (20 Dec 2026, work item A): read now, as the first message is built.
        let candidates = (self.candidates_reader())();
        if self
            .outbound_stream
            .try_push(outbound::handshake(
                stream,
                candidates,
            ))
            .is_err()
        {
            tracing::warn!(
                "New outbound connect stream while still upgrading previous one. Replacing previous with new.",
            );
        }
    }

    fn on_listen_upgrade_error(
        &mut self,
        ListenUpgradeError { error, .. }: ListenUpgradeError<
            <Self as ConnectionHandler>::InboundOpenInfo,
            <Self as ConnectionHandler>::InboundProtocol,
        >,
    ) {
        void::unreachable(error.into_inner());
    }

    fn on_dial_upgrade_error(
        &mut self,
        DialUpgradeError { error, .. }: DialUpgradeError<
            <Self as ConnectionHandler>::OutboundOpenInfo,
            <Self as ConnectionHandler>::OutboundProtocol,
        >,
    ) {
        let error = match error {
            StreamUpgradeError::Apply(v) => void::unreachable(v),
            StreamUpgradeError::NegotiationFailed => outbound::Error::Unsupported,
            StreamUpgradeError::Io(e) => outbound::Error::Io(e),
            StreamUpgradeError::Timeout => outbound::Error::Io(io::ErrorKind::TimedOut.into()),
        };

        self.queued_events
            .push_back(ConnectionHandlerEvent::NotifyBehaviour(
                Event::OutboundConnectFailed { error },
            ))
    }
}

impl ConnectionHandler for Handler {
    type FromBehaviour = Command;
    type ToBehaviour = Event;
    type InboundProtocol = Either<ReadyUpgrade<StreamProtocol>, DeniedUpgrade>;
    type OutboundProtocol = ReadyUpgrade<StreamProtocol>;
    type OutboundOpenInfo = ();
    type InboundOpenInfo = ();

    fn listen_protocol(&self) -> SubstreamProtocol<Self::InboundProtocol, Self::InboundOpenInfo> {
        match self.endpoint {
            ConnectedPoint::Dialer { .. } => {
                SubstreamProtocol::new(Either::Left(ReadyUpgrade::new(PROTOCOL_NAME)), ())
            }
            ConnectedPoint::Listener { .. } => {
                // By the protocol specification the listening side of a relayed connection
                // initiates the _direct connection upgrade_. In other words the listening side of
                // the relayed connection opens a substream to the dialing side. (Connection roles
                // and substream roles are reversed.) The listening side on a relayed connection
                // never expects incoming substreams, hence the denied upgrade below.
                SubstreamProtocol::new(Either::Right(DeniedUpgrade), ())
            }
        }
    }

    fn on_behaviour_event(&mut self, event: Self::FromBehaviour) {
        match event {
            Command::Connect => {
                self.queued_events
                    .push_back(ConnectionHandlerEvent::OutboundSubstreamRequest {
                        protocol: SubstreamProtocol::new(ReadyUpgrade::new(PROTOCOL_NAME), ()),
                    });
            }
        }
    }

    fn connection_keep_alive(&self) -> bool {
        // OpenHydra patch (30 Nov 2026): only while a hole-punch handshake is queued or under way.
        // Upstream kept the relayed connection alive until 3 attempts were made, but only a failed
        // direct dial starts another: after a handshake that failed (no candidate addresses, a
        // timeout, a peer without DCUtR) or a punch whose direct connection later dropped, the
        // count stayed below 3 and the relayed connection, and its relay circuit, were held open
        // for good (adversarial review 30 Nov). The direct dial that follows a handshake takes
        // seconds, well inside the swarm's idle timeout.
        !self.queued_events.is_empty() || !self.inbound_stream.is_empty() || !self.outbound_stream.is_empty()
    }

    #[tracing::instrument(level = "trace", name = "ConnectionHandler::poll", skip(self, cx))]
    fn poll(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<
        ConnectionHandlerEvent<Self::OutboundProtocol, Self::OutboundOpenInfo, Self::ToBehaviour>,
    > {
        // Return queued events.
        if let Some(event) = self.queued_events.pop_front() {
            return Poll::Ready(event);
        }

        let inbound = match self.inbound_stream.poll_unpin(cx) {
            Poll::Ready(Ok(Ok(addresses))) => Some(Event::InboundConnectNegotiated {
                remote_addrs: addresses,
            }),
            Poll::Ready(Ok(Err(error))) => Some(Event::InboundConnectFailed { error }),
            Poll::Ready(Err(futures_bounded::Timeout { .. })) => Some(Event::InboundConnectFailed {
                error: inbound::Error::Io(io::ErrorKind::TimedOut.into()),
            }),
            Poll::Pending => None,
        };
        let event = inbound.or_else(|| match self.outbound_stream.poll_unpin(cx) {
            Poll::Ready(Ok(Ok((addresses, rtt)))) => Some(Event::OutboundConnectNegotiated {
                remote_addrs: addresses,
                rtt,
            }),
            Poll::Ready(Ok(Err(error))) => Some(Event::OutboundConnectFailed { error }),
            Poll::Ready(Err(futures_bounded::Timeout { .. })) => Some(Event::OutboundConnectFailed {
                error: outbound::Error::Io(io::ErrorKind::TimedOut.into()),
            }),
            Poll::Pending => None,
        });
        if let Some(event) = event {
            // OpenHydra patch (20 Dec 2026, work item A): first what the message built from the
            // source carried, then the exchange's result.
            let built = self.oh_built.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(addrs) = built {
                self.queued_events.push_front(ConnectionHandlerEvent::NotifyBehaviour(event));
                return Poll::Ready(ConnectionHandlerEvent::NotifyBehaviour(Event::OhOffered { addrs }));
            }
            return Poll::Ready(ConnectionHandlerEvent::NotifyBehaviour(event));
        }

        Poll::Pending
    }

    fn on_connection_event(
        &mut self,
        event: ConnectionEvent<
            Self::InboundProtocol,
            Self::OutboundProtocol,
            Self::InboundOpenInfo,
            Self::OutboundOpenInfo,
        >,
    ) {
        match event {
            ConnectionEvent::FullyNegotiatedInbound(fully_negotiated_inbound) => {
                self.on_fully_negotiated_inbound(fully_negotiated_inbound)
            }
            ConnectionEvent::FullyNegotiatedOutbound(fully_negotiated_outbound) => {
                self.on_fully_negotiated_outbound(fully_negotiated_outbound)
            }
            ConnectionEvent::ListenUpgradeError(listen_upgrade_error) => {
                self.on_listen_upgrade_error(listen_upgrade_error)
            }
            ConnectionEvent::DialUpgradeError(dial_upgrade_error) => {
                self.on_dial_upgrade_error(dial_upgrade_error)
            }
            _ => {}
        }
    }
}


#[cfg(test)]
mod openhydra_keep_alive_tests {
    use super::*;
    use libp2p_core::Endpoint;
    use libp2p_core::transport::PortUse;
    use libp2p_swarm::handler::DialUpgradeError;

    fn poll_once(h: &mut Handler) -> bool {
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        h.poll(&mut cx).is_ready()
    }

    #[test]
    fn a_relayed_connection_is_kept_alive_only_while_a_handshake_is_pending() {
        let listener = ConnectedPoint::Listener {
            local_addr: "/ip4/127.0.0.1/tcp/1/p2p-circuit".parse().unwrap(),
            send_back_addr: "/ip4/127.0.0.1/tcp/2".parse().unwrap(),
        };
        let mut h = Handler::new(listener, Vec::new());
        assert!(!h.connection_keep_alive(), "nothing pending: not kept alive");

        h.on_behaviour_event(Command::Connect);
        assert!(h.connection_keep_alive(), "a handshake requested: kept alive");
        assert!(poll_once(&mut h), "the substream request goes out");

        // The handshake failed (here: the stream couldn't be negotiated). Upstream kept the
        // connection alive from here on, with 1 attempt of 3 made and no retry coming.
        h.on_connection_event(ConnectionEvent::DialUpgradeError(DialUpgradeError {
            info: (),
            error: StreamUpgradeError::NegotiationFailed,
        }));
        assert!(h.connection_keep_alive(), "the failure not yet reported: kept alive");
        assert!(poll_once(&mut h), "the failure is reported");
        assert!(!h.connection_keep_alive(), "a failed handshake with no retry coming: the connection may idle out");
    }

    #[test]
    fn the_dialing_side_is_not_held_while_waiting_for_the_other_side() {
        let dialer = ConnectedPoint::Dialer {
            address: "/ip4/127.0.0.1/tcp/1/p2p-circuit".parse().unwrap(),
            role_override: Endpoint::Dialer,
            port_use: PortUse::Reuse,
        };
        let h = Handler::new(dialer, Vec::new());
        assert!(!h.connection_keep_alive());
    }
}

/// OpenHydra patch (20 Dec 2026, work item A): a handler with a candidate source reads it when each
/// message is built, not when the relayed connection is made.
#[cfg(test)]
mod openhydra_candidate_source_tests {
    use super::*;
    use crate::proto;
    use crate::protocol::test_pipe;
    use futures::prelude::*;
    use libp2p_core::transport::PortUse;
    use libp2p_core::Endpoint;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct TestSource {
        list: std::sync::Mutex<Vec<Multiaddr>>,
        calls: AtomicUsize,
    }

    impl CandidateSource for TestSource {
        fn candidates(&self, _: &PeerId, _: Role) -> Vec<Multiaddr> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.list.lock().unwrap().clone()
        }
    }

    fn ma(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    fn peer() -> PeerId {
        "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr".parse().unwrap()
    }

    fn codec() -> quick_protobuf_codec::Codec<proto::HolePunch> {
        quick_protobuf_codec::Codec::new(4096)
    }

    fn dialer() -> ConnectedPoint {
        ConnectedPoint::Dialer { address: ma("/ip4/127.0.0.1/tcp/1/p2p-circuit"), role_override: Endpoint::Dialer, port_use: PortUse::Reuse }
    }

    fn listener() -> ConnectedPoint {
        ConnectedPoint::Listener { local_addr: ma("/ip4/127.0.0.1/tcp/1/p2p-circuit"), send_back_addr: ma("/ip4/127.0.0.1/tcp/2") }
    }

    #[test]
    fn the_answering_side_sends_an_address_learned_after_the_relayed_connection_and_its_stream_exist() {
        let source = Arc::new(TestSource::default());
        *source.list.lock().unwrap() = vec![ma("/ip4/49.36.1.2/tcp/4112")];
        let mut h = Handler::with_source(dialer(), source.clone(), peer());
        // The peer's stream arrives (the handshake starts and waits for its CONNECT).
        let (ours, theirs) = test_pipe::pair();
        let reader = h.candidates_reader();
        assert!(h.inbound_stream.try_push(inbound::handshake(ours, reader)).is_ok());
        let fresh = ma("/ip4/49.36.1.2/udp/38438/quic-v1");
        let src = source.clone();
        let peer = async move {
            let mut f = asynchronous_codec::Framed::new(theirs, codec());
            assert_eq!(src.calls.load(Ordering::SeqCst), 0, "nothing read before the peer's CONNECT");
            // Learned now: after the relayed connection, its handler and the stream were made.
            *src.list.lock().unwrap() = vec![fresh.clone()];
            f.send(proto::HolePunch { type_pb: proto::Type::CONNECT, ObsAddrs: vec![ma("/ip4/1.2.3.4/tcp/4111").to_vec()] }).await.unwrap();
            let reply = f.next().await.unwrap().unwrap();
            f.send(proto::HolePunch { type_pb: proto::Type::SYNC, ObsAddrs: vec![] }).await.unwrap();
            reply.ObsAddrs
        };
        let mut events = Vec::new();
        let ours = future::poll_fn(|cx| {
            while let Poll::Ready(e) = h.poll(cx) {
                if let ConnectionHandlerEvent::NotifyBehaviour(e) = e {
                    events.push(e);
                }
                if events.len() == 2 {
                    return Poll::Ready(());
                }
            }
            Poll::Pending
        });
        let ((), sent) = futures::executor::block_on(future::join(ours, peer));
        assert_eq!(sent, vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1").to_vec()], "the fresh address went out, the old one did not");
        assert_eq!(source.calls.load(Ordering::SeqCst), 1, "read once, when the answer was built");
        // The behaviour hears what was sent first, then the exchange's result.
        assert!(matches!(&events[0], Event::OhOffered { addrs } if *addrs == vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1")]), "{:?}", events[0]);
        assert!(matches!(&events[1], Event::InboundConnectNegotiated { remote_addrs } if *remote_addrs == vec![ma("/ip4/1.2.3.4/tcp/4111")]), "{:?}", events[1]);
    }

    #[test]
    fn the_starting_side_reads_the_source_when_it_builds_its_first_message() {
        let source = Arc::new(TestSource::default());
        *source.list.lock().unwrap() = vec![ma("/ip4/49.36.1.2/tcp/4112")];
        let h = Handler::with_source(listener(), source.clone(), peer());
        assert_eq!(source.calls.load(Ordering::SeqCst), 0, "nothing read when the relayed connection is made");
        *source.list.lock().unwrap() = vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1")];
        // What `on_fully_negotiated_outbound` does when the stream is up: read, then the handshake.
        let (ours, theirs) = test_pipe::pair();
        let handshake = outbound::handshake(ours, (h.candidates_reader())());
        let peer = async move {
            let mut f = asynchronous_codec::Framed::new(theirs, codec());
            let connect = f.next().await.unwrap().unwrap();
            f.send(proto::HolePunch { type_pb: proto::Type::CONNECT, ObsAddrs: vec![ma("/ip4/1.2.3.4/tcp/4111").to_vec()] }).await.unwrap();
            let _sync = f.next().await.unwrap().unwrap();
            connect.ObsAddrs
        };
        let (ours, sent) = futures::executor::block_on(future::join(handshake, peer));
        assert_eq!(ours.unwrap().0, vec![ma("/ip4/1.2.3.4/tcp/4111")]);
        assert_eq!(sent, vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1").to_vec()]);
        assert_eq!(*h.oh_built.lock().unwrap(), Some(vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1")]), "kept for the behaviour");
    }

    #[test]
    fn without_a_source_the_handler_sends_the_list_it_was_made_with() {
        let h = Handler::new(dialer(), vec![ma("/ip4/49.36.1.2/tcp/4112")]);
        assert_eq!((h.candidates_reader())(), vec![ma("/ip4/49.36.1.2/tcp/4112")]);
        assert!(h.oh_built.lock().unwrap().is_none(), "nothing to report: the behaviour knew the list already");
    }
}
