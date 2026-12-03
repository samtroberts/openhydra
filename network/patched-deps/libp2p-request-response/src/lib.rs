// Copyright 2020 Parity Technologies (UK) Ltd.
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

//! Generic request/response protocols.
//!
//! ## General Usage
//!
//! The [`Behaviour`] struct is a [`NetworkBehaviour`] that implements a generic
//! request/response protocol or protocol family, whereby each request is
//! sent over a new substream on a connection. `Behaviour` is generic
//! over the actual messages being sent, which are defined in terms of a
//! [`Codec`]. Creating a request/response protocol thus amounts
//! to providing an implementation of this trait which can then be
//! given to [`Behaviour::with_codec`]. Further configuration options are
//! available via the [`Config`].
//!
//! Requests are sent using [`Behaviour::send_request`] and the
//! responses received as [`Message::Response`] via
//! [`Event::Message`].
//!
//! Responses are sent using [`Behaviour::send_response`] upon
//! receiving a [`Message::Request`] via
//! [`Event::Message`].
//!
//! ## Predefined codecs
//!
//! In case your message types implement [`serde::Serialize`] and [`serde::Deserialize`],
//! you can use two predefined behaviours:
//!
//! - [`cbor::Behaviour`] for CBOR-encoded messages
//! - [`json::Behaviour`] for JSON-encoded messages
//!
//! ## Protocol Families
//!
//! A single [`Behaviour`] instance can be used with an entire
//! protocol family that share the same request and response types.
//! For that purpose, [`Codec::Protocol`] is typically
//! instantiated with a sum type.
//!
//! ## Limited Protocol Support
//!
//! It is possible to only support inbound or outbound requests for
//! a particular protocol. This is achieved by instantiating `Behaviour`
//! with protocols using [`ProtocolSupport::Inbound`] or
//! [`ProtocolSupport::Outbound`]. Any subset of protocols of a protocol
//! family can be configured in this way. Such protocols will not be
//! advertised during inbound respectively outbound protocol negotiation
//! on the substreams.

#![cfg_attr(docsrs, feature(doc_cfg, doc_auto_cfg))]

#[cfg(feature = "cbor")]
pub mod cbor;
mod codec;
mod handler;
#[cfg(feature = "json")]
pub mod json;

pub use codec::Codec;
pub use handler::ProtocolSupport;

use crate::handler::OutboundMessage;
use futures::channel::oneshot;
use handler::Handler;
use libp2p_core::{transport::PortUse, ConnectedPoint, Endpoint, Multiaddr};
use libp2p_identity::PeerId;
use libp2p_swarm::{
    behaviour::{AddressChange, ConnectionClosed, DialFailure, FromSwarm},
    dial_opts::DialOpts,
    ConnectionDenied, ConnectionHandler, ConnectionId, NetworkBehaviour, NotifyHandler,
    PeerAddresses, THandler, THandlerInEvent, THandlerOutEvent, ToSwarm,
};
use smallvec::SmallVec;
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt, io,
    sync::{atomic::AtomicU64, Arc},
    task::{Context, Poll},
    time::Duration,
};

/// An inbound request or response.
#[derive(Debug)]
pub enum Message<TRequest, TResponse, TChannelResponse = TResponse> {
    /// A request message.
    Request {
        /// The ID of this request.
        request_id: InboundRequestId,
        /// The request message.
        request: TRequest,
        /// The channel waiting for the response.
        ///
        /// If this channel is dropped instead of being used to send a response
        /// via [`Behaviour::send_response`], a [`Event::InboundFailure`]
        /// with [`InboundFailure::ResponseOmission`] is emitted.
        channel: ResponseChannel<TChannelResponse>,
    },
    /// A response message.
    Response {
        /// The ID of the request that produced this response.
        ///
        /// See [`Behaviour::send_request`].
        request_id: OutboundRequestId,
        /// The response message.
        response: TResponse,
    },
}

/// The events emitted by a request-response [`Behaviour`].
#[derive(Debug)]
pub enum Event<TRequest, TResponse, TChannelResponse = TResponse> {
    /// An incoming message (request or response).
    Message {
        /// The peer who sent the message.
        peer: PeerId,
        /// The incoming message.
        message: Message<TRequest, TResponse, TChannelResponse>,
    },
    /// An outbound request failed.
    OutboundFailure {
        /// The peer to whom the request was sent.
        peer: PeerId,
        /// The (local) ID of the failed request.
        request_id: OutboundRequestId,
        /// The error that occurred.
        error: OutboundFailure,
    },
    /// An inbound request failed.
    InboundFailure {
        /// The peer from whom the request was received.
        peer: PeerId,
        /// The ID of the failed inbound request.
        request_id: InboundRequestId,
        /// The error that occurred.
        error: InboundFailure,
    },
    /// A response to an inbound request has been sent.
    ///
    /// When this event is received, the response has been flushed on
    /// the underlying transport connection.
    ResponseSent {
        /// The peer to whom the response was sent.
        peer: PeerId,
        /// The ID of the inbound request whose response was sent.
        request_id: InboundRequestId,
    },
}

/// Possible failures occurring in the context of sending
/// an outbound request and receiving the response.
#[derive(Debug)]
pub enum OutboundFailure {
    /// The request could not be sent because a dialing attempt failed.
    DialFailure,
    /// The request timed out before a response was received.
    ///
    /// It is not known whether the request may have been
    /// received (and processed) by the remote peer.
    Timeout,
    /// The connection closed before a response was received.
    ///
    /// It is not known whether the request may have been
    /// received (and processed) by the remote peer.
    ConnectionClosed,
    /// The remote supports none of the requested protocols.
    UnsupportedProtocols,
    /// An IO failure happened on an outbound stream.
    Io(io::Error),
}

impl fmt::Display for OutboundFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OutboundFailure::DialFailure => write!(f, "Failed to dial the requested peer"),
            OutboundFailure::Timeout => write!(f, "Timeout while waiting for a response"),
            OutboundFailure::ConnectionClosed => {
                write!(f, "Connection was closed before a response was received")
            }
            OutboundFailure::UnsupportedProtocols => {
                write!(f, "The remote supports none of the requested protocols")
            }
            OutboundFailure::Io(e) => write!(f, "IO error on outbound stream: {e}"),
        }
    }
}

impl std::error::Error for OutboundFailure {}

/// Possible failures occurring in the context of receiving an
/// inbound request and sending a response.
#[derive(Debug)]
pub enum InboundFailure {
    /// The inbound request timed out, either while reading the
    /// incoming request or before a response is sent, e.g. if
    /// [`Behaviour::send_response`] is not called in a
    /// timely manner.
    Timeout,
    /// The connection closed before a response could be send.
    ConnectionClosed,
    /// The local peer supports none of the protocols requested
    /// by the remote.
    UnsupportedProtocols,
    /// The local peer failed to respond to an inbound request
    /// due to the [`ResponseChannel`] being dropped instead of
    /// being passed to [`Behaviour::send_response`].
    ResponseOmission,
    /// An IO failure happened on an inbound stream.
    Io(io::Error),
}

impl fmt::Display for InboundFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InboundFailure::Timeout => {
                write!(f, "Timeout while receiving request or sending response")
            }
            InboundFailure::ConnectionClosed => {
                write!(f, "Connection was closed before a response could be sent")
            }
            InboundFailure::UnsupportedProtocols => write!(
                f,
                "The local peer supports none of the protocols requested by the remote"
            ),
            InboundFailure::ResponseOmission => write!(
                f,
                "The response channel was dropped without sending a response to the remote"
            ),
            InboundFailure::Io(e) => write!(f, "IO error on inbound stream: {e}"),
        }
    }
}

impl std::error::Error for InboundFailure {}

/// A channel for sending a response to an inbound request.
///
/// See [`Behaviour::send_response`].
#[derive(Debug)]
pub struct ResponseChannel<TResponse> {
    sender: oneshot::Sender<TResponse>,
}

impl<TResponse> ResponseChannel<TResponse> {
    /// Checks whether the response channel is still open, i.e.
    /// the `Behaviour` is still waiting for a
    /// a response to be sent via [`Behaviour::send_response`]
    /// and this response channel.
    ///
    /// If the response channel is no longer open then the inbound
    /// request timed out waiting for the response.
    pub fn is_open(&self) -> bool {
        !self.sender.is_canceled()
    }
}

/// The ID of an inbound request.
///
/// Note: [`InboundRequestId`]'s uniqueness is only guaranteed between
/// inbound requests of the same originating [`Behaviour`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InboundRequestId(u64);

impl fmt::Display for InboundRequestId {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The ID of an outbound request.
///
/// Note: [`OutboundRequestId`]'s uniqueness is only guaranteed between
/// outbound requests of the same originating [`Behaviour`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OutboundRequestId(u64);

impl fmt::Display for OutboundRequestId {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The configuration for a `Behaviour` protocol.
#[derive(Debug, Clone)]
pub struct Config {
    request_timeout: Duration,
    max_concurrent_streams: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            request_timeout: Duration::from_secs(10),
            max_concurrent_streams: 100,
        }
    }
}

impl Config {
    /// Sets the timeout for inbound and outbound requests.
    #[deprecated(note = "Use `Config::with_request_timeout` for one-liner constructions.")]
    pub fn set_request_timeout(&mut self, v: Duration) -> &mut Self {
        self.request_timeout = v;
        self
    }

    /// Sets the timeout for inbound and outbound requests.
    pub fn with_request_timeout(mut self, v: Duration) -> Self {
        self.request_timeout = v;
        self
    }

    /// Sets the upper bound for the number of concurrent inbound + outbound streams.
    pub fn with_max_concurrent_streams(mut self, num_streams: usize) -> Self {
        self.max_concurrent_streams = num_streams;
        self
    }
}

/// A request/response protocol for some message codec.
pub struct Behaviour<TCodec>
where
    TCodec: Codec + Clone + Send + 'static,
{
    /// The supported inbound protocols.
    inbound_protocols: SmallVec<[TCodec::Protocol; 2]>,
    /// The supported outbound protocols.
    outbound_protocols: SmallVec<[TCodec::Protocol; 2]>,
    /// The next (local) request ID.
    next_outbound_request_id: OutboundRequestId,
    /// The next (inbound) request ID.
    next_inbound_request_id: Arc<AtomicU64>,
    /// The protocol configuration.
    config: Config,
    /// The protocol codec for reading and writing requests and responses.
    codec: TCodec,
    /// Pending events to return from `poll`.
    pending_events:
        VecDeque<ToSwarm<Event<TCodec::Request, TCodec::Response>, OutboundMessage<TCodec>>>,
    /// The currently connected peers, their pending outbound and inbound responses and their known,
    /// reachable addresses, if any.
    connected: HashMap<PeerId, SmallVec<[Connection; 2]>>,
    /// Externally managed addresses via `add_address` and `remove_address`.
    addresses: PeerAddresses,
    /// OpenHydra patch: requests whose stream is open but not yet read (peer, connection, id).
    oh_reading: HashSet<(PeerId, ConnectionId, InboundRequestId)>,
    /// Requests that have not yet been sent and are waiting for a connection
    /// to be established.
    pending_outbound_requests: HashMap<PeerId, SmallVec<[OutboundMessage<TCodec>; 10]>>,
}

impl<TCodec> Behaviour<TCodec>
where
    TCodec: Codec + Default + Clone + Send + 'static,
{
    /// Creates a new `Behaviour` for the given protocols and configuration, using [`Default`] to construct the codec.
    pub fn new<I>(protocols: I, cfg: Config) -> Self
    where
        I: IntoIterator<Item = (TCodec::Protocol, ProtocolSupport)>,
    {
        Self::with_codec(TCodec::default(), protocols, cfg)
    }
}

impl<TCodec> Behaviour<TCodec>
where
    TCodec: Codec + Clone + Send + 'static,
{
    /// Creates a new `Behaviour` for the given
    /// protocols, codec and configuration.
    pub fn with_codec<I>(codec: TCodec, protocols: I, cfg: Config) -> Self
    where
        I: IntoIterator<Item = (TCodec::Protocol, ProtocolSupport)>,
    {
        let mut inbound_protocols = SmallVec::new();
        let mut outbound_protocols = SmallVec::new();
        for (p, s) in protocols {
            if s.inbound() {
                inbound_protocols.push(p.clone());
            }
            if s.outbound() {
                outbound_protocols.push(p.clone());
            }
        }
        Behaviour {
            inbound_protocols,
            outbound_protocols,
            next_outbound_request_id: OutboundRequestId(1),
            next_inbound_request_id: Arc::new(AtomicU64::new(1)),
            config: cfg,
            codec,
            pending_events: VecDeque::new(),
            connected: HashMap::new(),
            pending_outbound_requests: HashMap::new(),
            addresses: PeerAddresses::default(),
            oh_reading: Default::default(),
        }
    }

    /// Initiates sending a request.
    ///
    /// If the targeted peer is currently not connected, a dialing
    /// attempt is initiated and the request is sent as soon as a
    /// connection is established.
    ///
    /// > **Note**: In order for such a dialing attempt to succeed,
    /// > the `RequestResonse` protocol must either be embedded
    /// > in another `NetworkBehaviour` that provides peer and
    /// > address discovery, or known addresses of peers must be
    /// > managed via [`Behaviour::add_address`] and
    /// > [`Behaviour::remove_address`].
    pub fn send_request(&mut self, peer: &PeerId, request: TCodec::Request) -> OutboundRequestId {
        let request_id = self.next_outbound_request_id();
        let request = OutboundMessage {
            request_id,
            request,
            protocols: self.outbound_protocols.clone(),
        };

        if let Some(request) = self.try_send_request(peer, request) {
            self.pending_events.push_back(ToSwarm::Dial {
                opts: DialOpts::peer_id(*peer).build(),
            });
            self.pending_outbound_requests
                .entry(*peer)
                .or_default()
                .push(request);
        }

        request_id
    }

    /// Initiates sending a response to an inbound request.
    ///
    /// If the [`ResponseChannel`] is already closed due to a timeout or the
    /// connection being closed, the response is returned as an `Err` for
    /// further handling. Once the response has been successfully sent on the
    /// corresponding connection, [`Event::ResponseSent`] is
    /// emitted. In all other cases [`Event::InboundFailure`]
    /// will be or has been emitted.
    ///
    /// The provided `ResponseChannel` is obtained from an inbound
    /// [`Message::Request`].
    pub fn send_response(
        &mut self,
        ch: ResponseChannel<TCodec::Response>,
        rs: TCodec::Response,
    ) -> Result<(), TCodec::Response> {
        ch.sender.send(rs)
    }

    /// Adds a known address for a peer that can be used for
    /// dialing attempts by the `Swarm`, i.e. is returned
    /// by [`NetworkBehaviour::handle_pending_outbound_connection`].
    ///
    /// Addresses added in this way are only removed by `remove_address`.
    ///
    /// Returns true if the address was added, false otherwise (i.e. if the
    /// address is already in the list).
    #[deprecated(note = "Use `Swarm::add_peer_address` instead.")]
    pub fn add_address(&mut self, peer: &PeerId, address: Multiaddr) -> bool {
        self.addresses.add(*peer, address)
    }

    /// Removes an address of a peer previously added via [`Behaviour::add_address`].
    #[deprecated(note = "Will be removed with the next breaking release and won't be replaced.")]
    pub fn remove_address(&mut self, peer: &PeerId, address: &Multiaddr) {
        self.addresses.remove(peer, address);
    }

    /// Checks whether a peer is currently connected.
    pub fn is_connected(&self, peer: &PeerId) -> bool {
        if let Some(connections) = self.connected.get(peer) {
            !connections.is_empty()
        } else {
            false
        }
    }

    /// Checks whether an outbound request to the peer with the provided
    /// [`PeerId`] initiated by [`Behaviour::send_request`] is still
    /// pending, i.e. waiting for a response.
    /// OpenHydra patch (25 Nov 2026): whether a request from `peer` is still arriving (its stream is
    /// open, the request not yet read), which nothing else shows until it is complete. OpenHydra's
    /// idle sweep must not close a connection while a request comes in on it (review 23 Nov).
    pub fn oh_receiving_from(&self, peer: &PeerId) -> bool {
        self.oh_reading.iter().any(|(p, _, _)| p == peer)
    }

    /// OpenHydra patch (29 Nov 2026): the connection an outbound request went out on, while it waits
    /// for its response there; `None` while it waits for a connection (a dial). OpenHydra resends a
    /// request a refused connection took down, and only one that went out on that connection.
    pub fn oh_connection_of(&self, peer: &PeerId, request_id: &OutboundRequestId) -> Option<ConnectionId> {
        self.connected
            .get(peer)?
            .iter()
            .find(|c| c.pending_outbound_responses.contains(request_id))
            .map(|c| c.id)
    }

    pub fn is_pending_outbound(&self, peer: &PeerId, request_id: &OutboundRequestId) -> bool {
        // Check if request is already sent on established connection.
        let est_conn = self
            .connected
            .get(peer)
            .map(|cs| {
                cs.iter()
                    .any(|c| c.pending_outbound_responses.contains(request_id))
            })
            .unwrap_or(false);
        // Check if request is still pending to be sent.
        let pen_conn = self
            .pending_outbound_requests
            .get(peer)
            .map(|rps| rps.iter().any(|rp| rp.request_id == *request_id))
            .unwrap_or(false);

        est_conn || pen_conn
    }

    /// Checks whether an inbound request from the peer with the provided
    /// [`PeerId`] is still pending, i.e. waiting for a response by the local
    /// node through [`Behaviour::send_response`].
    pub fn is_pending_inbound(&self, peer: &PeerId, request_id: &InboundRequestId) -> bool {
        self.connected
            .get(peer)
            .map(|cs| {
                cs.iter()
                    .any(|c| c.pending_inbound_responses.contains(request_id))
            })
            .unwrap_or(false)
    }

    /// Returns the next outbound request ID.
    fn next_outbound_request_id(&mut self) -> OutboundRequestId {
        let request_id = self.next_outbound_request_id;
        self.next_outbound_request_id.0 += 1;
        request_id
    }

    /// Tries to send a request by queueing an appropriate event to be
    /// emitted to the `Swarm`. If the peer is not currently connected,
    /// the given request is return unchanged.
    fn try_send_request(
        &mut self,
        peer: &PeerId,
        request: OutboundMessage<TCodec>,
    ) -> Option<OutboundMessage<TCodec>> {
        if let Some(connections) = self.connected.get_mut(peer) {
            if connections.is_empty() {
                return Some(request);
            }
            let ix = pick_connection(connections.iter().map(|c| (c.relayed, c.proven)), request.request_id.0);
            let conn = &mut connections[ix];
            conn.pending_outbound_responses.insert(request.request_id);
            self.pending_events.push_back(ToSwarm::NotifyHandler {
                peer_id: *peer,
                handler: NotifyHandler::One(conn.id),
                event: request,
            });
            None
        } else {
            Some(request)
        }
    }

    /// Remove pending outbound response for the given peer and connection.
    ///
    /// Returns `true` if the provided connection to the given peer is still
    /// alive and the [`OutboundRequestId`] was previously present and is now removed.
    /// Returns `false` otherwise.
    /// OpenHydra patch: a connection that just carried a reply has proven its path; one whose request
    /// timed out or failed hasn't (see [`pick_connection`]).
    fn set_proven(&mut self, peer: &PeerId, connection: ConnectionId, proven: bool) {
        if let Some(c) = self.get_connection_mut(peer, connection) {
            c.proven = proven;
        }
    }

    fn remove_pending_outbound_response(
        &mut self,
        peer: &PeerId,
        connection: ConnectionId,
        request: OutboundRequestId,
    ) -> bool {
        self.get_connection_mut(peer, connection)
            .map(|c| c.pending_outbound_responses.remove(&request))
            .unwrap_or(false)
    }

    /// Remove pending inbound response for the given peer and connection.
    ///
    /// Returns `true` if the provided connection to the given peer is still
    /// alive and the [`InboundRequestId`] was previously present and is now removed.
    /// Returns `false` otherwise.
    fn remove_pending_inbound_response(
        &mut self,
        peer: &PeerId,
        connection: ConnectionId,
        request: InboundRequestId,
    ) -> bool {
        self.get_connection_mut(peer, connection)
            .map(|c| c.pending_inbound_responses.remove(&request))
            .unwrap_or(false)
    }

    /// Returns a mutable reference to the connection in `self.connected`
    /// corresponding to the given [`PeerId`] and [`ConnectionId`].
    fn get_connection_mut(
        &mut self,
        peer: &PeerId,
        connection: ConnectionId,
    ) -> Option<&mut Connection> {
        self.connected
            .get_mut(peer)
            .and_then(|connections| connections.iter_mut().find(|c| c.id == connection))
    }

    fn on_address_change(
        &mut self,
        AddressChange {
            peer_id,
            connection_id,
            new,
            ..
        }: AddressChange,
    ) {
        let new_address = match new {
            ConnectedPoint::Dialer { address, .. } => Some(address.clone()),
            ConnectedPoint::Listener { .. } => None,
        };
        let relayed = match new {
            ConnectedPoint::Dialer { address, .. } => is_circuit(address),
            ConnectedPoint::Listener { local_addr, send_back_addr } => is_circuit(local_addr) || is_circuit(send_back_addr),
        };
        let connections = self
            .connected
            .get_mut(&peer_id)
            .expect("Address change can only happen on an established connection.");

        let connection = connections
            .iter_mut()
            .find(|c| c.id == connection_id)
            .expect("Address change can only happen on an established connection.");
        connection.remote_address = new_address;
        connection.relayed = relayed;
    }

    fn on_connection_closed(
        &mut self,
        ConnectionClosed {
            peer_id,
            connection_id,
            remaining_established,
            ..
        }: ConnectionClosed,
    ) {
        // OpenHydra patch: requests arriving on this connection won't arrive now.
        self.oh_reading.retain(|(_, c, _)| *c != connection_id);
        let connections = self
            .connected
            .get_mut(&peer_id)
            .expect("Expected some established connection to peer before closing.");

        let connection = connections
            .iter()
            .position(|c| c.id == connection_id)
            .map(|p: usize| connections.remove(p))
            .expect("Expected connection to be established before closing.");

        debug_assert_eq!(connections.is_empty(), remaining_established == 0);
        if connections.is_empty() {
            self.connected.remove(&peer_id);
        }

        for request_id in connection.pending_inbound_responses {
            self.pending_events
                .push_back(ToSwarm::GenerateEvent(Event::InboundFailure {
                    peer: peer_id,
                    request_id,
                    error: InboundFailure::ConnectionClosed,
                }));
        }

        for request_id in connection.pending_outbound_responses {
            self.pending_events
                .push_back(ToSwarm::GenerateEvent(Event::OutboundFailure {
                    peer: peer_id,
                    request_id,
                    error: OutboundFailure::ConnectionClosed,
                }));
        }
    }

    fn on_dial_failure(&mut self, DialFailure { peer_id, .. }: DialFailure) {
        if let Some(peer) = peer_id {
            // If there are pending outgoing requests when a dial failure occurs,
            // it is implied that we are not connected to the peer, since pending
            // outgoing requests are drained when a connection is established and
            // only created when a peer is not connected when a request is made.
            // Thus these requests must be considered failed, even if there is
            // another, concurrent dialing attempt ongoing.
            if let Some(pending) = self.pending_outbound_requests.remove(&peer) {
                for request in pending {
                    self.pending_events
                        .push_back(ToSwarm::GenerateEvent(Event::OutboundFailure {
                            peer,
                            request_id: request.request_id,
                            error: OutboundFailure::DialFailure,
                        }));
                }
            }
        }
    }

    /// Preloads a new [`Handler`] with requests that are waiting to be sent to the newly connected peer.
    fn preload_new_handler(
        &mut self,
        handler: &mut Handler<TCodec>,
        peer: PeerId,
        connection_id: ConnectionId,
        remote_address: Option<Multiaddr>,
        relayed: bool,
    ) {
        let mut connection = Connection::new(connection_id, remote_address, relayed);

        if let Some(pending_requests) = self.pending_outbound_requests.remove(&peer) {
            for request in pending_requests {
                connection
                    .pending_outbound_responses
                    .insert(request.request_id);
                handler.on_behaviour_event(request);
            }
        }

        self.connected.entry(peer).or_default().push(connection);
    }
}

impl<TCodec> NetworkBehaviour for Behaviour<TCodec>
where
    TCodec: Codec + Send + Clone + 'static,
{
    type ConnectionHandler = Handler<TCodec>;
    type ToSwarm = Event<TCodec::Request, TCodec::Response>;

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        let mut handler = Handler::new(
            self.inbound_protocols.clone(),
            self.codec.clone(),
            self.config.request_timeout,
            self.next_inbound_request_id.clone(),
            self.config.max_concurrent_streams,
        );

        // OpenHydra patch: a connection a peer opened to us through a relay has a `/p2p-circuit` local
        // address (libp2p-relay's listener); it is relayed even though its remote address is unknown.
        let relayed = is_circuit(local_addr) || is_circuit(remote_addr);
        self.preload_new_handler(&mut handler, peer, connection_id, None, relayed);

        Ok(handler)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        _connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        _addresses: &[Multiaddr],
        _effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        let peer = match maybe_peer {
            None => return Ok(vec![]),
            Some(peer) => peer,
        };

        let mut addresses = Vec::new();
        if let Some(connections) = self.connected.get(&peer) {
            addresses.extend(connections.iter().filter_map(|c| c.remote_address.clone()))
        }

        let cached_addrs = self.addresses.get(&peer);
        addresses.extend(cached_addrs);

        Ok(addresses)
    }

    fn handle_established_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        remote_address: &Multiaddr,
        _: Endpoint,
        _: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        let mut handler = Handler::new(
            self.inbound_protocols.clone(),
            self.codec.clone(),
            self.config.request_timeout,
            self.next_inbound_request_id.clone(),
            self.config.max_concurrent_streams,
        );

        self.preload_new_handler(
            &mut handler,
            peer,
            connection_id,
            Some(remote_address.clone()),
            is_circuit(remote_address),
        );

        Ok(handler)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        self.addresses.on_swarm_event(&event);
        match event {
            FromSwarm::ConnectionEstablished(_) => {}
            FromSwarm::ConnectionClosed(connection_closed) => {
                self.on_connection_closed(connection_closed)
            }
            FromSwarm::AddressChange(address_change) => self.on_address_change(address_change),
            FromSwarm::DialFailure(dial_failure) => self.on_dial_failure(dial_failure),
            _ => {}
        }
    }

    fn on_connection_handler_event(
        &mut self,
        peer: PeerId,
        connection: ConnectionId,
        event: THandlerOutEvent<Self>,
    ) {
        // OpenHydra patch: requests still arriving (`oh_receiving_from`).
        match &event {
            handler::Event::OhInboundReading(request_id) => {
                self.oh_reading.insert((peer, connection, *request_id));
                return;
            }
            handler::Event::Request { request_id, .. }
            | handler::Event::InboundTimeout(request_id)
            | handler::Event::InboundStreamFailed { request_id, .. } => {
                self.oh_reading.remove(&(peer, connection, *request_id));
            }
            _ => {}
        }
        match event {
            handler::Event::OhInboundReading(_) => {}
            handler::Event::Response {
                request_id,
                response,
            } => {
                let removed = self.remove_pending_outbound_response(&peer, connection, request_id);
                self.set_proven(&peer, connection, true);
                debug_assert!(
                    removed,
                    "Expect request_id to be pending before receiving response.",
                );

                let message = Message::Response {
                    request_id,
                    response,
                };
                self.pending_events
                    .push_back(ToSwarm::GenerateEvent(Event::Message { peer, message }));
            }
            handler::Event::Request {
                request_id,
                request,
                sender,
            } => match self.get_connection_mut(&peer, connection) {
                Some(connection) => {
                    let inserted = connection.pending_inbound_responses.insert(request_id);
                    debug_assert!(inserted, "Expect id of new request to be unknown.");

                    let channel = ResponseChannel { sender };
                    let message = Message::Request {
                        request_id,
                        request,
                        channel,
                    };
                    self.pending_events
                        .push_back(ToSwarm::GenerateEvent(Event::Message { peer, message }));
                }
                None => {
                    tracing::debug!("Connection ({connection}) closed after `Event::Request` ({request_id}) has been emitted.");
                }
            },
            handler::Event::ResponseSent(request_id) => {
                let removed = self.remove_pending_inbound_response(&peer, connection, request_id);
                debug_assert!(
                    removed,
                    "Expect request_id to be pending before response is sent."
                );

                self.pending_events
                    .push_back(ToSwarm::GenerateEvent(Event::ResponseSent {
                        peer,
                        request_id,
                    }));
            }
            handler::Event::ResponseOmission(request_id) => {
                let removed = self.remove_pending_inbound_response(&peer, connection, request_id);
                debug_assert!(
                    removed,
                    "Expect request_id to be pending before response is omitted.",
                );

                self.pending_events
                    .push_back(ToSwarm::GenerateEvent(Event::InboundFailure {
                        peer,
                        request_id,
                        error: InboundFailure::ResponseOmission,
                    }));
            }
            handler::Event::OutboundTimeout(request_id) => {
                let removed = self.remove_pending_outbound_response(&peer, connection, request_id);
                self.set_proven(&peer, connection, false);
                debug_assert!(
                    removed,
                    "Expect request_id to be pending before request times out."
                );

                self.pending_events
                    .push_back(ToSwarm::GenerateEvent(Event::OutboundFailure {
                        peer,
                        request_id,
                        error: OutboundFailure::Timeout,
                    }));
            }
            handler::Event::OutboundUnsupportedProtocols(request_id) => {
                let removed = self.remove_pending_outbound_response(&peer, connection, request_id);
                self.set_proven(&peer, connection, false);
                debug_assert!(
                    removed,
                    "Expect request_id to be pending before failing to connect.",
                );

                self.pending_events
                    .push_back(ToSwarm::GenerateEvent(Event::OutboundFailure {
                        peer,
                        request_id,
                        error: OutboundFailure::UnsupportedProtocols,
                    }));
            }
            handler::Event::OutboundStreamFailed { request_id, error } => {
                let removed = self.remove_pending_outbound_response(&peer, connection, request_id);
                self.set_proven(&peer, connection, false);
                debug_assert!(removed, "Expect request_id to be pending upon failure");

                self.pending_events
                    .push_back(ToSwarm::GenerateEvent(Event::OutboundFailure {
                        peer,
                        request_id,
                        error: OutboundFailure::Io(error),
                    }))
            }
            handler::Event::InboundTimeout(request_id) => {
                let removed = self.remove_pending_inbound_response(&peer, connection, request_id);

                if removed {
                    self.pending_events
                        .push_back(ToSwarm::GenerateEvent(Event::InboundFailure {
                            peer,
                            request_id,
                            error: InboundFailure::Timeout,
                        }));
                } else {
                    // This happens when timeout is emitted before `read_request` finishes.
                    tracing::debug!(
                        "Inbound request timeout for an unknown request_id ({request_id})"
                    );
                }
            }
            handler::Event::InboundStreamFailed { request_id, error } => {
                let removed = self.remove_pending_inbound_response(&peer, connection, request_id);

                if removed {
                    self.pending_events
                        .push_back(ToSwarm::GenerateEvent(Event::InboundFailure {
                            peer,
                            request_id,
                            error: InboundFailure::Io(error),
                        }));
                } else {
                    // This happens when `read_request` fails.
                    tracing::debug!("Inbound failure is reported for an unknown request_id ({request_id}): {error}");
                }
            }
        }
    }

    #[tracing::instrument(level = "trace", name = "NetworkBehaviour::poll", skip(self))]
    fn poll(&mut self, _: &mut Context<'_>) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        if let Some(ev) = self.pending_events.pop_front() {
            return Poll::Ready(ev);
        } else if self.pending_events.capacity() > EMPTY_QUEUE_SHRINK_THRESHOLD {
            self.pending_events.shrink_to_fit();
        }

        Poll::Pending
    }
}

/// Internal threshold for when to shrink the capacity
/// of empty queues. If the capacity of an empty queue
/// exceeds this threshold, the associated memory is
/// released.
const EMPTY_QUEUE_SHRINK_THRESHOLD: usize = 100;

/// Internal information tracked for an established connection.
/// OpenHydra patch: which of a peer's connections a request goes on, from each connection's
/// `(relayed, proven)` in order. When the peer has a *direct* connection that has carried a reply
/// (and not failed a request since), round-robin over those alone; otherwise round-robin over every
/// connection, as upstream.
///
/// Upstream's round-robin sent every other request through a relay circuit while a peer had both a
/// relayed and a direct connection (live, 11 Nov: 885 ms, 8 ms, 885 ms on consecutive requests
/// between two machines on one LAN). Preferring a direct connection as soon as it opens would be
/// worse than upstream for one that is silently dead: right after a hole punch, every request would
/// wait on it while the relay sat idle (review 11 Nov). A new direct connection therefore gets its
/// share of requests as upstream gives it, takes them all once one has come back on it, and loses
/// them again when one fails.
fn pick_connection(conns: impl Iterator<Item = (bool, bool)>, request_id: u64) -> usize {
    let conns: Vec<(bool, bool)> = conns.collect();
    let proven_direct: Vec<usize> = (0..conns.len()).filter(|&i| !conns[i].0 && conns[i].1).collect();
    if proven_direct.is_empty() {
        (request_id as usize) % conns.len()
    } else {
        proven_direct[(request_id as usize) % proven_direct.len()]
    }
}

/// OpenHydra patch: whether `addr` runs through a relay circuit (`/p2p-circuit`).
fn is_circuit(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| matches!(p, libp2p_core::multiaddr::Protocol::P2pCircuit))
}

#[cfg(test)]
mod pick_connection_tests {
    use super::*;

    #[test]
    fn a_proven_direct_connection_is_preferred_over_a_relay_circuit() {
        // (relayed, proven). A direct connection that has carried a reply takes every request.
        for id in 0..6 {
            assert_eq!(pick_connection([(true, true), (false, true)].into_iter(), id), 1);
        }
        // Two proven directs: round-robin between them, never the relay.
        let picks: Vec<usize> = (0..4).map(|id| pick_connection([(false, true), (true, true), (false, true)].into_iter(), id)).collect();
        assert_eq!(picks, vec![0, 2, 0, 2]);
        // A direct connection not yet proven (just hole-punched, or its last request failed): upstream's
        // round-robin, so the relay keeps half the requests while it may still be dead.
        let picks: Vec<usize> = (0..4).map(|id| pick_connection([(true, true), (false, false)].into_iter(), id)).collect();
        assert_eq!(picks, vec![0, 1, 0, 1]);
        // Only relays: round-robin as upstream.
        let picks: Vec<usize> = (0..4).map(|id| pick_connection([(true, false), (true, true)].into_iter(), id)).collect();
        assert_eq!(picks, vec![0, 1, 0, 1]);
    }

    /// The bookkeeping end to end on the real behaviour: a relayed and a fresh direct connection
    /// share requests as upstream does; once a reply comes back on the direct one it takes them all;
    /// when a request on it times out, they are shared again.
    #[test]
    fn a_direct_connection_takes_over_once_it_has_answered_and_gives_way_when_it_fails() {
        use futures::{AsyncRead, AsyncWrite};
        #[derive(Clone, Default)]
        struct Nop;
        #[async_trait::async_trait]
        impl crate::Codec for Nop {
            type Protocol = &'static str;
            type Request = ();
            type Response = ();
            async fn read_request<T: AsyncRead + Unpin + Send>(&mut self, _: &&'static str, _: &mut T) -> std::io::Result<()> { Ok(()) }
            async fn read_response<T: AsyncRead + Unpin + Send>(&mut self, _: &&'static str, _: &mut T) -> std::io::Result<()> { Ok(()) }
            async fn write_request<T: AsyncWrite + Unpin + Send>(&mut self, _: &&'static str, _: &mut T, _: ()) -> std::io::Result<()> { Ok(()) }
            async fn write_response<T: AsyncWrite + Unpin + Send>(&mut self, _: &&'static str, _: &mut T, _: ()) -> std::io::Result<()> { Ok(()) }
        }
        let mut b: Behaviour<Nop> = Behaviour::with_codec(Nop, [("/t/1", ProtocolSupport::Full)], Config::default());
        let peer: PeerId = "12D3KooWDs9HYT9nUGR3RNH1asiyc9uc98i2gXTvRktk316B2v79".parse().unwrap();
        let relay: Multiaddr = "/ip4/3.0.0.1/tcp/4001/p2p/12D3KooWDs9HYT9nUGR3RNH1asiyc9uc98i2gXTvRktk316B2v79/p2p-circuit".parse().unwrap();
        let direct: Multiaddr = "/ip4/192.168.0.5/tcp/4301".parse().unwrap();
        let (r, d) = (ConnectionId::new_unchecked(1), ConnectionId::new_unchecked(2));
        let _ = b.handle_established_outbound_connection(r, peer, &relay, Endpoint::Dialer, PortUse::Reuse);
        let _ = b.handle_established_outbound_connection(d, peer, &direct, Endpoint::Dialer, PortUse::Reuse);
        let mut send = |b: &mut Behaviour<Nop>| -> (OutboundRequestId, ConnectionId) {
            let id = b.send_request(&peer, ());
            loop {
                match b.pending_events.pop_front() {
                    Some(ToSwarm::NotifyHandler { handler: NotifyHandler::One(c), .. }) => return (id, c),
                    Some(_) => continue,
                    None => panic!("no request sent"),
                }
            }
        };
        let fresh: Vec<ConnectionId> = (0..4).map(|_| send(&mut b).1).collect();
        assert!(fresh.contains(&r) && fresh.contains(&d), "a fresh direct connection shares with the relay, as upstream: {fresh:?}");
        let (id, _) = loop {
            let (id, c) = send(&mut b);
            if c == d {
                break (id, c);
            }
        };
        b.on_connection_handler_event(peer, d, handler::Event::Response { request_id: id, response: () });
        let proven: Vec<(OutboundRequestId, ConnectionId)> = (0..6).map(|_| send(&mut b)).collect();
        assert!(proven.iter().all(|(_, c)| *c == d), "once it answered, every request goes direct: {proven:?}");
        b.on_connection_handler_event(peer, d, handler::Event::OutboundTimeout(proven[0].0));
        let after: Vec<ConnectionId> = (0..4).map(|_| send(&mut b).1).collect();
        assert!(after.contains(&r), "after a failure on it, the relay shares again: {after:?}");
    }

    /// OpenHydra patch (25 Nov): a request whose stream is open but not yet read shows as arriving
    /// from its peer until it is read, fails or times out.
    #[test]
    fn a_request_still_arriving_shows_until_it_is_read_or_fails() {
        use futures::{AsyncRead, AsyncWrite};
        #[derive(Clone, Default)]
        struct Nop;
        #[async_trait::async_trait]
        impl crate::Codec for Nop {
            type Protocol = &'static str;
            type Request = ();
            type Response = ();
            async fn read_request<T: AsyncRead + Unpin + Send>(&mut self, _: &&'static str, _: &mut T) -> std::io::Result<()> { Ok(()) }
            async fn read_response<T: AsyncRead + Unpin + Send>(&mut self, _: &&'static str, _: &mut T) -> std::io::Result<()> { Ok(()) }
            async fn write_request<T: AsyncWrite + Unpin + Send>(&mut self, _: &&'static str, _: &mut T, _: ()) -> std::io::Result<()> { Ok(()) }
            async fn write_response<T: AsyncWrite + Unpin + Send>(&mut self, _: &&'static str, _: &mut T, _: ()) -> std::io::Result<()> { Ok(()) }
        }
        let mut b: Behaviour<Nop> = Behaviour::with_codec(Nop, [("/t/1", ProtocolSupport::Full)], Config::default());
        let peer: PeerId = "12D3KooWDs9HYT9nUGR3RNH1asiyc9uc98i2gXTvRktk316B2v79".parse().unwrap();
        let other: PeerId = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap();
        let direct: Multiaddr = "/ip4/192.168.0.5/tcp/4301".parse().unwrap();
        let c = ConnectionId::new_unchecked(1);
        let _ = b.handle_established_inbound_connection(c, peer, &direct, &direct);
        assert!(!b.oh_receiving_from(&peer));
        b.on_connection_handler_event(peer, c, handler::Event::OhInboundReading(InboundRequestId(7)));
        assert!(b.oh_receiving_from(&peer) && !b.oh_receiving_from(&other));
        b.on_connection_handler_event(peer, c, handler::Event::InboundTimeout(InboundRequestId(7)));
        assert!(!b.oh_receiving_from(&peer), "timed out");
        b.on_connection_handler_event(peer, c, handler::Event::OhInboundReading(InboundRequestId(8)));
        let err = std::io::Error::other("reset");
        b.on_connection_handler_event(peer, c, handler::Event::InboundStreamFailed { request_id: InboundRequestId(8), error: err });
        assert!(!b.oh_receiving_from(&peer), "failed");
    }

    /// Review 11 Nov: a connection a peer opened to us through a relay must count as relayed (its
    /// remote address is unknown; its local address is the relay circuit).
    #[test]
    fn circuits_are_told_apart_on_both_sides() {
        let dialled: Multiaddr = "/ip4/3.0.0.1/tcp/4001/p2p/12D3KooWDs9HYT9nUGR3RNH1asiyc9uc98i2gXTvRktk316B2v79/p2p-circuit".parse().unwrap();
        let listened: Multiaddr = "/ip4/3.0.0.1/tcp/4001/p2p/12D3KooWDs9HYT9nUGR3RNH1asiyc9uc98i2gXTvRktk316B2v79/p2p-circuit".parse().unwrap();
        let direct: Multiaddr = "/ip4/192.168.0.5/tcp/4301".parse().unwrap();
        assert!(is_circuit(&dialled) && is_circuit(&listened) && !is_circuit(&direct));
        let mut conns = [Connection::new(ConnectionId::new_unchecked(1), None, is_circuit(&listened)), Connection::new(ConnectionId::new_unchecked(2), None, false)];
        conns[0].proven = true;
        conns[1].proven = true;
        for id in 0..4 {
            assert_eq!(pick_connection(conns.iter().map(|c| (c.relayed, c.proven)), id), 1, "the inbound relayed one is not picked");
        }
    }
}

struct Connection {
    id: ConnectionId,
    remote_address: Option<Multiaddr>,
    /// OpenHydra patch: whether this connection runs through a relay circuit, on either side
    /// (see [`pick_connection`]).
    relayed: bool,
    /// OpenHydra patch: a reply has come back on this connection since it opened or last failed a
    /// request (see [`pick_connection`]).
    proven: bool,
    /// Pending outbound responses where corresponding inbound requests have
    /// been received on this connection and emitted via `poll` but have not yet
    /// been answered.
    pending_outbound_responses: HashSet<OutboundRequestId>,
    /// Pending inbound responses for previously sent requests on this
    /// connection.
    pending_inbound_responses: HashSet<InboundRequestId>,
}

impl Connection {
    fn new(id: ConnectionId, remote_address: Option<Multiaddr>, relayed: bool) -> Self {
        Self {
            id,
            remote_address,
            relayed,
            proven: false,
            pending_outbound_responses: Default::default(),
            pending_inbound_responses: Default::default(),
        }
    }
}
