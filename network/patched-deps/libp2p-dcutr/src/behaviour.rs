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

//! [`NetworkBehaviour`] to act as a direct connection upgrade through relay node.

use crate::{handler, protocol};
use either::Either;
use libp2p_core::connection::ConnectedPoint;
use libp2p_core::multiaddr::Protocol;
use libp2p_core::transport::PortUse;
use libp2p_core::{Endpoint, Multiaddr};
use libp2p_identity::PeerId;
use libp2p_swarm::behaviour::{ConnectionClosed, DialFailure, ExpiredListenAddr, FromSwarm, NewListenAddr};
use libp2p_swarm::dial_opts::{self, DialOpts};
use libp2p_swarm::{
    dummy, ConnectionDenied, ConnectionHandler, ConnectionId, NewExternalAddrCandidate, THandler,
    THandlerOutEvent,
};
use libp2p_swarm::{NetworkBehaviour, NotifyHandler, THandlerInEvent, ToSwarm};
use lru::LruCache;
use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use thiserror::Error;
use void::Void;

pub(crate) const MAX_NUMBER_OF_UPGRADE_ATTEMPTS: u8 = 3;

/// OpenHydra patch (23 Nov 2026): how long each address of a hole-punch dial may take on the side
/// that retries, from the round trip `rtt` of the CONNECT exchange through the relay: 5 RTTs, at
/// least 3 s, at most 8 s. DCUtR retries only once the whole dial has failed, and a punch that
/// missed is not saved by waiting out the transports' own limits (QUIC 5 s, TCP 8 s): in real-NAT
/// tests a missed first attempt held the retry back 6-9 s, then it connected in ~0.3 s. The floor
/// covers every successful punch seen there (at most 2.7 s, on ~0.4-0.5 s relayed round trips);
/// 5 RTTs leave a slow link time for a couple of resends (QUIC resends its first packet at ~1 s and
/// ~3 s, Linux a SYN about every second).
pub(crate) fn punch_attempt_timeout(rtt: std::time::Duration) -> std::time::Duration {
    (rtt * 5).clamp(std::time::Duration::from_secs(3), std::time::Duration::from_secs(8))
}

/// The events produced by the [`Behaviour`].
#[derive(Debug)]
pub struct Event {
    pub remote_peer_id: PeerId,
    pub result: Result<ConnectionId, Error>,
    /// OpenHydra patch (20 Dec 2026): what this side saw of the punch (see [`Detail`]).
    pub detail: Detail,
}

/// OpenHydra patch (20 Dec 2026, work item A): where the addresses of a hole-punch message come from,
/// when not from this crate's own list. Asked each time a CONNECT is built, on both sides: the
/// starting side when it builds its first message of an exchange, the answering side after the other
/// side's CONNECT arrived (and once more, without sending, to report an exchange that failed before
/// anything was built). Nothing on the wire changes: the answer goes in `ObsAddrs` as before.
pub trait CandidateSource: Send + Sync + 'static {
    /// The addresses to send `remote` now, in order; `role`: which side of the exchange this node is.
    fn candidates(&self, remote: &PeerId, role: Role) -> Vec<Multiaddr>;
}

/// OpenHydra patch (20 Dec 2026): which side of the exchange this node was.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// It sent the first CONNECT: the listening side of the relayed connection.
    Initiator,
    /// It answered the peer's CONNECT: the dialling side of the relayed connection.
    Answerer,
}

/// OpenHydra patch (20 Dec 2026): how the punch ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    /// A direct connection to the peer was made (by our dial or by the peer's).
    Direct,
    /// Every dial of the punch failed (see [`Detail::failed`]).
    Dials,
    /// The CONNECT/SYNC exchange itself failed; `peer_sent_nothing`: the peer's CONNECT carried no
    /// address.
    Exchange { peer_sent_nothing: bool },
    /// The relayed connection closed while a dial of the punch was still under way.
    RelayClosed,
}

/// OpenHydra patch (20 Dec 2026): one failed address of a punch dial, as the transport reported it.
#[derive(Debug, Clone)]
pub struct FailedAttempt {
    pub addr: Multiaddr,
    /// The I/O error kinds found along the error's chain, outermost first.
    pub io_kinds: Vec<std::io::ErrorKind>,
    /// The chain's text, `: `-joined (at most 200 characters).
    pub text: String,
    /// The transport doesn't support the address.
    pub unsupported: bool,
}

/// OpenHydra patch (20 Dec 2026): what this side saw of a punch, given with every [`Event`], on the
/// side that started the exchange and on the side that answered it. Read-only facts: nothing about
/// what is sent or dialled changes.
#[derive(Debug, Clone)]
pub struct Detail {
    pub role: Role,
    pub ended: Ended,
    /// The relayed connection the exchange ran on.
    pub relayed_connection: ConnectionId,
    /// CONNECT exchanges in this punch.
    pub rounds: u8,
    /// From the first exchange to the outcome.
    pub took: Option<std::time::Duration>,
    /// The addresses this node sent in its CONNECTs on that relayed connection.
    pub offered: Vec<Multiaddr>,
    /// The addresses the peer sent in its last CONNECT.
    pub remote_offered: Vec<Multiaddr>,
    /// The failed addresses of the punch's dials, oldest first (at most [`OH_MAX_FAILED`]).
    pub failed: Vec<FailedAttempt>,
    /// The direct connection's remote address, when it went direct and the address is known.
    pub direct_addr: Option<Multiaddr>,
}

/// OpenHydra patch: at most this many failed addresses are kept per punch (the latest).
pub const OH_MAX_FAILED: usize = 16;

#[derive(Debug, Error)]
#[error("Failed to hole-punch connection: {inner}")]
pub struct Error {
    inner: InnerError,
}

#[derive(Debug, Error)]
enum InnerError {
    #[error("Giving up after {0} dial attempts")]
    AttemptsExceeded(u8),
    #[error("Inbound stream error: {0}")]
    InboundError(protocol::inbound::Error),
    #[error("Outbound stream error: {0}")]
    OutboundError(protocol::outbound::Error),
    /// OpenHydra patch (20 Dec 2026).
    #[error("The relayed connection closed during the hole punch")]
    RelayClosed,
}

/// OpenHydra patch (20 Dec 2026): one punch on one relayed connection, as this side follows it, so
/// both sides can report its outcome once. Upstream counted attempts on the side that started the
/// exchange only, so the answering side never reported a failed punch (`on_dial_failure` returned
/// before anything when the failed dial was not in `outgoing_direct_connection_attempts`).
#[derive(Debug)]
struct OhPunch {
    role: Role,
    rounds: u8,
    started: Option<web_time::Instant>,
    remote_offered: Vec<Multiaddr>,
    failed: Vec<FailedAttempt>,
    failed_dials: u8,
    pending_dials: u8,
    done: bool,
}

impl OhPunch {
    fn new(role: Role) -> Self {
        OhPunch { role, rounds: 0, started: None, remote_offered: Vec::new(), failed: Vec::new(), failed_dials: 0, pending_dials: 0, done: false }
    }

    /// A CONNECT exchange completed and its dial is about to go out. `went_direct`: a direct
    /// connection to the peer newer than the relayed one is up.
    fn round(&mut self, remote_addrs: &[Multiaddr], went_direct: bool) {
        if self.done {
            if went_direct {
                // The same punch: the other side's dial lost the address pair to ours (or the reverse)
                // and it tried again before it saw the connection that already works. Its result
                // stays the one reported (rig run, 20 Dec 2026: the answering side reported twice).
                return;
            }
            // A new exchange after an outcome, with no direct connection: a new punch.
            *self = OhPunch::new(self.role);
        }
        self.rounds = self.rounds.saturating_add(1);
        self.started.get_or_insert_with(web_time::Instant::now);
        self.remote_offered = remote_addrs.to_vec();
        self.pending_dials = self.pending_dials.saturating_add(1);
    }

    fn dial_failed(&mut self, error: &libp2p_swarm::DialError) {
        self.pending_dials = self.pending_dials.saturating_sub(1);
        self.failed_dials = self.failed_dials.saturating_add(1);
        self.failed.extend(oh_failed_attempts(error));
        if self.failed.len() > OH_MAX_FAILED {
            let extra = self.failed.len() - OH_MAX_FAILED;
            self.failed.drain(..extra);
        }
    }
}

/// OpenHydra patch: the failed addresses of a dial, with the I/O error kinds and text along each
/// error's chain (an `io::Error`'s inner error, then `source()`), as `walk_errors` reads them in
/// OpenHydra's network crate.
fn oh_failed_attempts(error: &libp2p_swarm::DialError) -> Vec<FailedAttempt> {
    use libp2p_core::transport::TransportError;
    // OpenHydra patch (20 Dec 2026, router test): an address that answered as another peer (or as
    // this node itself) is an address tried, not "nothing tried": upstream's swarm ends a one-address
    // dial with these errors, and the outcome said `tried=[]`.
    let wrong = |endpoint: &libp2p_core::ConnectedPoint, text: String| {
        vec![FailedAttempt { addr: endpoint.get_remote_address().clone(), io_kinds: Vec::new(), text, unsupported: false }]
    };
    let errors = match error {
        libp2p_swarm::DialError::Transport(errors) => errors,
        libp2p_swarm::DialError::WrongPeerId { obtained, endpoint } => return wrong(endpoint, format!("Unexpected peer ID {obtained}")),
        libp2p_swarm::DialError::LocalPeerId { endpoint } => {
            return wrong(endpoint, "Unexpected peer ID: the address reached this node itself".into())
        }
        _ => return Vec::new(),
    };
    errors
        .iter()
        .map(|(addr, e)| match e {
            TransportError::MultiaddrNotSupported(a) => FailedAttempt {
                addr: a.clone(),
                io_kinds: Vec::new(),
                text: "address not supported".into(),
                unsupported: true,
            },
            TransportError::Other(io) => {
                let mut io_kinds = vec![io.kind()];
                let mut parts = vec![io.to_string()];
                let mut next: Option<&(dyn std::error::Error + 'static)> = match io.get_ref() {
                    Some(inner) => Some(inner),
                    None => std::error::Error::source(io),
                };
                let mut depth = 0;
                while let Some(err) = next {
                    depth += 1;
                    if depth > 8 {
                        break;
                    }
                    let text = err.to_string();
                    if parts.last() != Some(&text) {
                        parts.push(text);
                    }
                    next = match err.downcast_ref::<std::io::Error>() {
                        Some(io) => {
                            io_kinds.push(io.kind());
                            match io.get_ref() {
                                Some(inner) => Some(inner),
                                None => err.source(),
                            }
                        }
                        None => err.source(),
                    };
                }
                let mut text = parts.join(": ");
                if text.len() > 200 {
                    let mut cut = 200;
                    while !text.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    text.truncate(cut);
                }
                FailedAttempt { addr: addr.clone(), io_kinds, text, unsupported: false }
            }
        })
        .collect()
}

pub struct Behaviour {
    /// Queue of actions to return when polled.
    queued_events: VecDeque<ToSwarm<Event, Either<handler::relayed::Command, Void>>>,

    /// All direct (non-relayed) connections.
    direct_connections: HashMap<PeerId, HashSet<ConnectionId>>,

    address_candidates: Candidates,

    direct_to_relayed_connections: HashMap<ConnectionId, ConnectionId>,

    /// Indexed by the [`ConnectionId`] of the relayed connection and
    /// the [`PeerId`] we are trying to establish a direct connection to.
    outgoing_direct_connection_attempts: HashMap<(ConnectionId, PeerId), u8>,

    /// OpenHydra patch (20 Dec 2026): each punch, by relayed connection and peer, on both sides.
    oh_punches: HashMap<(ConnectionId, PeerId), OhPunch>,
    /// OpenHydra patch (20 Dec 2026): the addresses each relayed connection's handler sends.
    oh_offered: HashMap<ConnectionId, Vec<Multiaddr>>,
    /// OpenHydra patch (20 Dec 2026): each direct connection's remote address.
    oh_direct_addrs: HashMap<ConnectionId, Multiaddr>,
    /// OpenHydra patch (20 Dec 2026, work item A): the source of every message's addresses, read
    /// when the message is built ([`Behaviour::with_candidate_source`]); `None`: this crate's own list,
    /// copied into each relayed connection's handler when the connection is made (upstream).
    oh_source: Option<Arc<dyn CandidateSource>>,
    /// OpenHydra patch (20 Dec 2026, work item C): when on, an inbound relayed connection's handler is
    /// not told to start an exchange; the node starts each one with [`Behaviour::start_exchange`].
    oh_external_start: bool,
    /// OpenHydra patch (20 Dec 2026, work item C): the open inbound relayed connections (this side
    /// starts exchanges on them) and their peers.
    oh_relayed_in: HashMap<ConnectionId, PeerId>,
    /// OpenHydra patch (20 Dec 2026, work item C): the exchange under way per peer (its relayed
    /// connection), from `start_exchange` to the punch's outcome or the relayed connection's close.
    oh_in_exchange: HashMap<PeerId, ConnectionId>,
    /// OpenHydra patch (20 Dec 2026, work item C): woken when `start_exchange` queues something.
    oh_waker: Option<Waker>,
    /// OpenHydra patch (21 Dec 2026, TCP punch order): told the peer and the addresses of each punch
    /// dial of the answering side just before that dial is handed to the swarm.
    oh_answer_dial_hook: Option<AnswerDialHook>,
}

/// OpenHydra patch (21 Dec 2026, TCP punch order): see [`Behaviour::oh_set_answer_dial_hook`].
pub type AnswerDialHook = Arc<dyn Fn(PeerId, &[Multiaddr]) + Send + Sync>;

impl Behaviour {
    pub fn new(local_peer_id: PeerId) -> Self {
        Behaviour {
            queued_events: Default::default(),
            direct_connections: Default::default(),
            address_candidates: Candidates::new(local_peer_id),
            direct_to_relayed_connections: Default::default(),
            outgoing_direct_connection_attempts: Default::default(),
            oh_punches: Default::default(),
            oh_offered: Default::default(),
            oh_direct_addrs: Default::default(),
            oh_source: None,
            oh_external_start: false,
            oh_relayed_in: Default::default(),
            oh_in_exchange: Default::default(),
            oh_waker: None,
            oh_answer_dial_hook: None,
        }
    }

    /// OpenHydra patch (21 Dec 2026, TCP punch order): `hook` is called with the peer and the
    /// addresses of each punch dial this node makes as the side that ANSWERED an exchange (the
    /// "as dialer" arm), just before the dial is handed to the swarm. Upstream's dial on that side is
    /// an ordinary dial that the transport cannot tell from any other; the hook lets the node's TCP
    /// layer know which dials are punch dials. Nothing dialled or sent changes.
    pub fn oh_set_answer_dial_hook(&mut self, hook: Option<AnswerDialHook>) {
        self.oh_answer_dial_hook = hook;
    }

    /// OpenHydra patch (20 Dec 2026, work item C): with `on`, exchanges are started by the node
    /// ([`Behaviour::start_exchange`]) instead of at once on each inbound relayed connection
    /// (upstream, and the default). Nothing on the wire changes.
    pub fn oh_set_external_start(&mut self, on: bool) {
        self.oh_external_start = on;
    }

    /// OpenHydra patch (20 Dec 2026, work item C): start an exchange (a punch) with `peer` on its
    /// inbound relayed connection `relayed`, as upstream did by itself when the connection came.
    /// Refused (`false`) when `relayed` is not an open inbound relayed connection of `peer`, when an
    /// exchange with `peer` is under way (one at a time per peer, on any of its relayed connections),
    /// or when a direct connection to `peer` newer than `relayed` is up. Each exchange gets the full
    /// number of attempts again (upstream counted them per relayed connection, so a later exchange on
    /// the same one would have stopped after a single dial).
    pub fn start_exchange(&mut self, peer: PeerId, relayed: ConnectionId) -> bool {
        if self.oh_relayed_in.get(&relayed) != Some(&peer)
            || self.oh_in_exchange.contains_key(&peer)
            || self.oh_direct_since(peer, relayed).is_some()
        {
            return false;
        }
        self.outgoing_direct_connection_attempts.remove(&(relayed, peer));
        let punch = self.oh_punches.entry((relayed, peer)).or_insert_with(|| OhPunch::new(Role::Initiator));
        if punch.done {
            *punch = OhPunch::new(Role::Initiator);
        }
        self.oh_in_exchange.insert(peer, relayed);
        self.queued_events.push_back(ToSwarm::NotifyHandler {
            handler: NotifyHandler::One(relayed),
            peer_id: peer,
            event: Either::Left(handler::relayed::Command::Connect),
        });
        if let Some(w) = self.oh_waker.take() {
            w.wake();
        }
        true
    }

    /// OpenHydra patch (20 Dec 2026, work item C): whether an exchange with `peer` is under way.
    pub fn oh_exchange_running(&self, peer: &PeerId) -> bool {
        self.oh_in_exchange.contains_key(peer)
    }

    /// OpenHydra patch (20 Dec 2026, work item A): as [`Behaviour::new`], with the addresses of every
    /// hole-punch message taken from `source` when the message is built. This crate's own list is then
    /// not fed (`FromSwarm::NewExternalAddrCandidate` is ignored here; other behaviours, AutoNAT among
    /// them, still get it from the swarm).
    pub fn with_candidate_source(local_peer_id: PeerId, source: Arc<dyn CandidateSource>) -> Self {
        let mut b = Behaviour::new(local_peer_id);
        b.oh_source = Some(source);
        b
    }

    /// OpenHydra patch (20 Dec 2026, work item A): an exchange on `relayed` failed before this side
    /// built a message: report what the source would have sent (as upstream reported its list).
    fn oh_offer_if_unbuilt(&mut self, relayed: ConnectionId, peer: PeerId, role: Role) {
        if let Some(source) = &self.oh_source {
            if !self.oh_offered.contains_key(&relayed) {
                let list = source.candidates(&peer, role);
                self.oh_offered.insert(relayed, list);
            }
        }
    }

    /// The relayed connection's handler: with a source, one that reads it per message.
    fn oh_relayed_handler(&mut self, connection_id: ConnectionId, endpoint: ConnectedPoint, peer: PeerId) -> handler::relayed::Handler {
        match &self.oh_source {
            Some(source) => handler::relayed::Handler::with_source(endpoint, source.clone(), peer),
            None => {
                let candidates = self.observed_addresses();
                // OpenHydra patch (20 Dec 2026): remember what this relayed connection's handler sends.
                self.oh_offered.insert(connection_id, candidates.clone());
                handler::relayed::Handler::new(endpoint, candidates)
            }
        }
    }

    fn observed_addresses(&self) -> Vec<Multiaddr> {
        self.address_candidates.iter().cloned().collect()
    }

    /// OpenHydra patch (20 Dec 2026): the addresses this node would offer in a hole punch now (what a
    /// relayed connection made now would send), most recently reported first. Read-only. With a
    /// candidate source this crate's list is not fed, so this is empty: ask the source.
    pub fn oh_candidates(&self) -> Vec<Multiaddr> {
        self.observed_addresses()
    }

    /// OpenHydra patch (20 Dec 2026): report a punch's outcome once. Later results of the same punch
    /// (a second dial that also connected, a dial that failed after the punch already went direct)
    /// report nothing more.
    fn oh_finish(&mut self, relayed: ConnectionId, peer: PeerId, role: Role, result: Result<ConnectionId, Error>, ended: Ended) {
        // A punch whose relayed connection is gone (its record went with it) is still reported, with
        // what is left.
        let (role, rounds, took, remote_offered, failed) = match self.oh_punches.get_mut(&(relayed, peer)) {
            Some(punch) if punch.done => return,
            Some(punch) => {
                punch.done = true;
                (punch.role, punch.rounds, punch.started.map(|t| t.elapsed()), punch.remote_offered.clone(), punch.failed.clone())
            }
            None => (role, 0, None, Vec::new(), Vec::new()),
        };
        // OpenHydra patch (20 Dec 2026, work item C): the exchange on this connection is over.
        if self.oh_in_exchange.get(&peer) == Some(&relayed) {
            self.oh_in_exchange.remove(&peer);
        }
        let direct_addr = result.as_ref().ok().and_then(|c| self.oh_direct_addrs.get(c).cloned());
        let detail = Detail {
            role,
            ended,
            relayed_connection: relayed,
            rounds,
            took,
            offered: self.oh_offered.get(&relayed).cloned().unwrap_or_default(),
            remote_offered,
            failed,
            direct_addr,
        };
        self.queued_events.push_back(ToSwarm::GenerateEvent(Event { remote_peer_id: peer, result, detail }));
    }

    /// OpenHydra patch (20 Dec 2026): a punch dial on the side that answered the exchange failed.
    /// Upstream did nothing here (only the side that started counts attempts), so a punch that failed
    /// on the answering side was never reported. Now, as on the other side: a direct connection that
    /// the peer's dial made meanwhile counts as the punch's success; otherwise the failure is reported
    /// once as many dials as the other side makes attempts have failed. Nothing is dialled or sent.
    fn oh_answering_dial_failed(&mut self, peer: PeerId, relayed: ConnectionId, error: &libp2p_swarm::DialError) {
        // Only while the relayed connection is open: its close already ended the punch.
        let Some(punch) = self.oh_punches.get_mut(&(relayed, peer)) else {
            return;
        };
        if punch.done {
            return;
        }
        punch.dial_failed(error);
        let failed_dials = punch.failed_dials;
        if let Some(direct) = self.oh_direct_since(peer, relayed) {
            self.oh_finish(relayed, peer, Role::Answerer, Ok(direct), Ended::Direct);
        } else if failed_dials >= MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
            self.oh_finish(
                relayed,
                peer,
                Role::Answerer,
                Err(Error { inner: InnerError::AttemptsExceeded(failed_dials) }),
                Ended::Dials,
            );
        }
    }

    /// OpenHydra patch (20 Dec 2026): a direct connection to `peer` came up (`connection`): a punch the
    /// answering side follows on an older relayed connection has gone direct, whichever side's dial
    /// made it.
    fn oh_direct_established(&mut self, peer: PeerId, connection: ConnectionId) {
        let open: Vec<ConnectionId> = self
            .oh_punches
            .iter()
            .filter(|((relayed, p), punch)| *p == peer && *relayed < connection && punch.role == Role::Answerer && !punch.done && punch.rounds > 0)
            .map(|((relayed, _), _)| *relayed)
            .collect();
        for relayed in open {
            self.oh_finish(relayed, peer, Role::Answerer, Ok(connection), Ended::Direct);
        }
    }

    /// OpenHydra patch (20 Dec 2026): an exchange failed. One that comes after the punch already had
    /// its outcome (a later exchange on the same relayed connection) is a new punch.
    fn oh_exchange_failed(&mut self, relayed: ConnectionId, peer: PeerId, role: Role) {
        let punch = self.oh_punches.entry((relayed, peer)).or_insert_with(|| OhPunch::new(role));
        if punch.done {
            *punch = OhPunch::new(role);
        }
    }

    /// OpenHydra patch (20 Dec 2026): a relayed connection closed. A punch on it without an outcome
    /// yet ends here: "relay closed" while a dial was under way, else with the dials that failed.
    fn oh_relayed_closed(&mut self, relayed: ConnectionId) {
        self.oh_offered.remove(&relayed);
        let open: Vec<(PeerId, Role, u8, u8)> = self
            .oh_punches
            .iter()
            .filter(|((r, _), punch)| *r == relayed && !punch.done && punch.rounds > 0)
            .map(|((_, p), punch)| (*p, punch.role, punch.pending_dials, punch.failed_dials))
            .collect();
        for (peer, role, pending, failed) in open {
            if pending > 0 {
                self.oh_finish(relayed, peer, role, Err(Error { inner: InnerError::RelayClosed }), Ended::RelayClosed);
            } else if failed > 0 {
                self.oh_finish(relayed, peer, role, Err(Error { inner: InnerError::AttemptsExceeded(failed) }), Ended::Dials);
            }
        }
        self.oh_punches.retain(|(r, _), _| *r != relayed);
    }

    fn on_dial_failure(
        &mut self,
        DialFailure {
            peer_id,
            connection_id: failed_direct_connection,
            error,
        }: DialFailure,
    ) {
        let Some(peer_id) = peer_id else {
            return;
        };

        let Some(relayed_connection_id) = self
            .direct_to_relayed_connections
            .get(&failed_direct_connection)
        else {
            return;
        };

        let Some(attempt) = self
            .outgoing_direct_connection_attempts
            .get(&(*relayed_connection_id, peer_id))
        else {
            // OpenHydra patch (20 Dec 2026): the side that answered the exchange (see
            // `oh_answering_dial_failed`); upstream returned here with nothing reported.
            let relayed = *relayed_connection_id;
            self.oh_answering_dial_failed(peer_id, relayed, error);
            return;
        };
        let attempt = *attempt;
        // OpenHydra patch (20 Dec 2026): note the failed addresses for the punch's outcome.
        let relayed = *relayed_connection_id;
        if let Some(punch) = self.oh_punches.get_mut(&(relayed, peer_id)) {
            punch.dial_failed(error);
        }
        let relayed_connection_id = &relayed;

        // OpenHydra patch (25 Nov 2026): our punch dial can give up while the other side's dial,
        // with its longer limits, is still connecting; when that one lands we already hold a direct
        // connection. Retrying then only duplicated dials, and running out of attempts reported a
        // failed punch beside a working direct connection. Count it as the punch's success instead.
        // Only a connection newer than the relayed one (review 25 Nov): an older direct one is the
        // stale link the peer came back by relay to replace, and taking it for the punch's result
        // skipped the retries, leaving only the relay once it timed out.
        if let Some(direct) = self.oh_direct_since(peer_id, *relayed_connection_id) {
            let relayed = *relayed_connection_id;
            self.outgoing_direct_connection_attempts.remove(&(relayed, peer_id));
            self.oh_finish(relayed, peer_id, Role::Initiator, Ok(direct), Ended::Direct);
            return;
        }

        if attempt < MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
            self.queued_events.push_back(ToSwarm::NotifyHandler {
                handler: NotifyHandler::One(*relayed_connection_id),
                peer_id,
                event: Either::Left(handler::relayed::Command::Connect),
            })
        } else {
            self.oh_finish(
                relayed,
                peer_id,
                Role::Initiator,
                Err(Error {
                    inner: InnerError::AttemptsExceeded(MAX_NUMBER_OF_UPGRADE_ATTEMPTS),
                }),
                Ended::Dials,
            );
        }
    }

    /// OpenHydra patch: the newest direct connection to `peer` opened after `relayed`
    /// (`ConnectionId`s come from one rising counter).
    fn oh_direct_since(&self, peer: PeerId, relayed: ConnectionId) -> Option<ConnectionId> {
        self.direct_connections.get(&peer)?.iter().copied().filter(|c| *c > relayed).max()
    }

    fn on_connection_closed(
        &mut self,
        ConnectionClosed {
            peer_id,
            connection_id,
            endpoint: connected_point,
            ..
        }: ConnectionClosed,
    ) {
        if !connected_point.is_relayed() {
            let connections = self
                .direct_connections
                .get_mut(&peer_id)
                .expect("Peer of direct connection to be tracked.");
            connections
                .remove(&connection_id)
                .then_some(())
                .expect("Direct connection to be tracked.");
            if connections.is_empty() {
                self.direct_connections.remove(&peer_id);
            }
            self.oh_direct_addrs.remove(&connection_id);
        } else {
            // OpenHydra patch (20 Dec 2026).
            self.oh_relayed_closed(connection_id);
            // OpenHydra patch (20 Dec 2026, work item C): an exchange whose stream never opened
            // reports nothing; its relayed connection's close ends it.
            self.oh_relayed_in.remove(&connection_id);
            self.oh_in_exchange.retain(|_, r| *r != connection_id);
        }
    }
}

impl NetworkBehaviour for Behaviour {
    type ConnectionHandler = Either<handler::relayed::Handler, dummy::ConnectionHandler>;
    type ToSwarm = Event;

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        if is_relayed(local_addr) {
            let connected_point = ConnectedPoint::Listener {
                local_addr: local_addr.clone(),
                send_back_addr: remote_addr.clone(),
            };
            // OpenHydra patch (20 Dec 2026): follow the punch this handler starts, for its outcome.
            self.oh_punches.insert((connection_id, peer), OhPunch::new(Role::Initiator));
            let mut handler = self.oh_relayed_handler(connection_id, connected_point, peer);
            // OpenHydra patch (20 Dec 2026, work item C): with external start, the node starts it.
            self.oh_relayed_in.insert(connection_id, peer);
            if !self.oh_external_start {
                handler.on_behaviour_event(handler::relayed::Command::Connect);
            }

            return Ok(Either::Left(handler)); // TODO: We could make two `handler::relayed::Handler` here, one inbound one outbound.
        }
        self.direct_connections
            .entry(peer)
            .or_default()
            .insert(connection_id);

        assert!(
            !self
                .direct_to_relayed_connections
                .contains_key(&connection_id),
            "state mismatch"
        );
        // OpenHydra patch (20 Dec 2026).
        self.oh_direct_addrs.insert(connection_id, remote_addr.clone());
        self.oh_direct_established(peer, connection_id);

        Ok(Either::Right(dummy::ConnectionHandler))
    }

    fn handle_established_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        role_override: Endpoint,
        port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        if is_relayed(addr) {
            let endpoint = ConnectedPoint::Dialer {
                address: addr.clone(),
                role_override,
                port_use,
            };
            return Ok(Either::Left(self.oh_relayed_handler(connection_id, endpoint, peer))); // TODO: We could make two `handler::relayed::Handler` here, one inbound one outbound.
        }

        self.direct_connections
            .entry(peer)
            .or_default()
            .insert(connection_id);
        // OpenHydra patch (20 Dec 2026).
        self.oh_direct_addrs.insert(connection_id, addr.clone());

        // Whether this is a connection requested by this behaviour.
        if let Some(&relayed_connection_id) = self.direct_to_relayed_connections.get(&connection_id)
        {
            if role_override == Endpoint::Listener {
                assert!(
                    self.outgoing_direct_connection_attempts
                        .remove(&(relayed_connection_id, peer))
                        .is_some(),
                    "state mismatch"
                );
            }

            // OpenHydra patch (20 Dec 2026): reported once per punch, with what this side saw.
            let role = if role_override == Endpoint::Listener { Role::Initiator } else { Role::Answerer };
            self.oh_finish(relayed_connection_id, peer, role, Ok(connection_id), Ended::Direct);
        }
        // OpenHydra patch (20 Dec 2026).
        self.oh_direct_established(peer, connection_id);
        Ok(Either::Right(dummy::ConnectionHandler))
    }

    fn on_connection_handler_event(
        &mut self,
        event_source: PeerId,
        connection_id: ConnectionId,
        handler_event: THandlerOutEvent<Self>,
    ) {
        let relayed_connection_id = match handler_event.as_ref() {
            Either::Left(_) => connection_id,
            Either::Right(_) => match self.direct_to_relayed_connections.get(&connection_id) {
                None => {
                    // If the connection ID is unknown to us, it means we didn't create it so ignore any event coming from it.
                    return;
                }
                Some(relayed_connection_id) => *relayed_connection_id,
            },
        };

        match handler_event {
            // OpenHydra patch (20 Dec 2026, work item A): the addresses a message built from the
            // candidate source carried (the handler says so before the exchange's result).
            Either::Left(handler::relayed::Event::OhOffered { addrs }) => {
                self.oh_offered.insert(relayed_connection_id, addrs);
            }
            Either::Left(handler::relayed::Event::InboundConnectNegotiated { remote_addrs }) => {
                tracing::debug!(target=%event_source, addresses=?remote_addrs, "Attempting to hole-punch as dialer");

                // OpenHydra patch (20 Dec 2026): follow the punch on this side too.
                let went_direct = self.oh_direct_since(event_source, relayed_connection_id).is_some();
                self.oh_punches
                    .entry((relayed_connection_id, event_source))
                    .or_insert_with(|| OhPunch::new(Role::Answerer))
                    .round(&remote_addrs, went_direct);

                // OpenHydra patch (21 Dec 2026, TCP punch order): tell the node which dial this is.
                if let Some(hook) = &self.oh_answer_dial_hook {
                    hook(event_source, &remote_addrs);
                }

                let opts = DialOpts::peer_id(event_source)
                    .addresses(remote_addrs)
                    .condition(dial_opts::PeerCondition::Always)
                    .build();

                let maybe_direct_connection_id = opts.connection_id();

                self.direct_to_relayed_connections
                    .insert(maybe_direct_connection_id, relayed_connection_id);
                self.queued_events.push_back(ToSwarm::Dial { opts });
            }
            Either::Left(handler::relayed::Event::InboundConnectFailed { error }) => {
                // OpenHydra patch (20 Dec 2026): reported once per punch, with what this side saw
                // (an exchange that failed after an earlier round on the same punch starts a new one).
                let peer_sent_nothing = matches!(error, protocol::inbound::Error::Protocol(protocol::inbound::ProtocolViolation::NoAddresses));
                self.oh_offer_if_unbuilt(relayed_connection_id, event_source, Role::Answerer);
                self.oh_exchange_failed(relayed_connection_id, event_source, Role::Answerer);
                self.oh_finish(
                    relayed_connection_id,
                    event_source,
                    Role::Answerer,
                    Err(Error {
                        inner: InnerError::InboundError(error),
                    }),
                    Ended::Exchange { peer_sent_nothing },
                );
            }
            Either::Left(handler::relayed::Event::OutboundConnectFailed { error }) => {
                // OpenHydra patch (20 Dec 2026): as above.
                let peer_sent_nothing = matches!(error, protocol::outbound::Error::Protocol(protocol::outbound::ProtocolViolation::NoAddresses));
                self.oh_offer_if_unbuilt(relayed_connection_id, event_source, Role::Initiator);
                self.oh_exchange_failed(relayed_connection_id, event_source, Role::Initiator);
                self.oh_finish(
                    relayed_connection_id,
                    event_source,
                    Role::Initiator,
                    Err(Error {
                        inner: InnerError::OutboundError(error),
                    }),
                    Ended::Exchange { peer_sent_nothing },
                );

                // Maybe treat these as transient and retry?
            }
            Either::Left(handler::relayed::Event::OutboundConnectNegotiated { remote_addrs, rtt }) => {
                let attempt_timeout = punch_attempt_timeout(rtt);
                tracing::debug!(target=%event_source, addresses=?remote_addrs, ?rtt, ?attempt_timeout, "Attempting to hole-punch as listener");

                let remote_addrs_seen = remote_addrs.clone();
                let opts = DialOpts::peer_id(event_source)
                    .condition(dial_opts::PeerCondition::Always)
                    .addresses(remote_addrs)
                    .override_role()
                    .build();
                // Needs our patched libp2p-swarm (the `openhydra-swarm` feature, on by default).
                #[cfg(feature = "openhydra-swarm")]
                let opts = opts.with_attempt_timeout(attempt_timeout);

                let maybe_direct_connection_id = opts.connection_id();

                // OpenHydra patch (20 Dec 2026): follow the punch for its outcome.
                let went_direct = self.oh_direct_since(event_source, relayed_connection_id).is_some();
                self.oh_punches
                    .entry((relayed_connection_id, event_source))
                    .or_insert_with(|| OhPunch::new(Role::Initiator))
                    .round(&remote_addrs_seen, went_direct);

                self.direct_to_relayed_connections
                    .insert(maybe_direct_connection_id, relayed_connection_id);
                *self
                    .outgoing_direct_connection_attempts
                    .entry((relayed_connection_id, event_source))
                    .or_default() += 1;
                self.queued_events.push_back(ToSwarm::Dial { opts });
            }
            Either::Right(never) => void::unreachable(never),
        };
    }

    #[tracing::instrument(level = "trace", name = "NetworkBehaviour::poll", skip(self))]
    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        if let Some(event) = self.queued_events.pop_front() {
            return Poll::Ready(event);
        }
        // OpenHydra patch (20 Dec 2026, work item C): `start_exchange` is called from outside a poll.
        self.oh_waker = Some(cx.waker().clone());

        Poll::Pending
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        match event {
            FromSwarm::ConnectionClosed(connection_closed) => {
                self.on_connection_closed(connection_closed)
            }
            FromSwarm::DialFailure(dial_failure) => self.on_dial_failure(dial_failure),
            // OpenHydra patch (20 Dec 2026, work item A): not fed when a candidate source is set.
            FromSwarm::NewExternalAddrCandidate(NewExternalAddrCandidate { addr }) if self.oh_source.is_none() => {
                self.address_candidates.add(addr.clone());
            }
            // OpenHydra patch: a listen address of ours went away (we left the network it was on):
            // forget the candidates observed on that network, so we stop offering peers addresses
            // nothing listens on any more. Our listen addresses are counted to tell.
            FromSwarm::NewListenAddr(NewListenAddr { addr, .. }) => {
                self.address_candidates.listening_on(addr);
            }
            FromSwarm::ExpiredListenAddr(ExpiredListenAddr { addr, .. }) => {
                self.address_candidates.forget_network_of(addr);
            }
            _ => {}
        }
    }
}

/// Stores our address candidates.
///
/// We use an [`LruCache`] to favor addresses that are reported more often.
/// When attempting a hole-punch, we will try more frequent addresses first.
/// Most of these addresses will come from observations by other nodes (via e.g. the identify protocol).
/// More common observations mean a more likely stable port-mapping and thus a higher chance of a successful hole-punch.
struct Candidates {
    inner: LruCache<Multiaddr, ()>,
    me: PeerId,
    /// OpenHydra patch: our listen addresses per IP (see `forget_network_of`).
    ours: HashMap<std::net::IpAddr, usize>,
}

impl Candidates {
    fn new(me: PeerId) -> Self {
        Self {
            inner: LruCache::new(NonZeroUsize::new(20).expect("20 > 0")),
            me,
            ours: HashMap::new(),
        }
    }

    fn add(&mut self, mut address: Multiaddr) {
        if is_relayed(&address) {
            return;
        }

        if address.iter().last() != Some(Protocol::P2p(self.me)) {
            address.push(Protocol::P2p(self.me));
        }

        self.inner.push(address, ());
    }

    fn iter(&self) -> impl Iterator<Item = &Multiaddr> {
        self.inner.iter().map(|(a, _)| a)
    }

    /// OpenHydra patch: we listen on `addr` (one of our interface addresses).
    fn listening_on(&mut self, addr: &Multiaddr) {
        if let Some(ip) = first_ip(addr) {
            if !is_relayed(addr) {
                *self.ours.entry(ip).or_default() += 1;
            }
        }
    }

    /// OpenHydra patch: our listen address `expired` went away. Loopback and relayed addresses
    /// aside, the candidates on its IP go (without NAT, peers saw us at that very IP). Once the last
    /// listen address on an IPv4 interface address goes and no other real IPv4 address of ours is
    /// left, every IPv4 candidate goes too: behind NAT peers saw us at the NAT's public address,
    /// which can't be told apart from another interface's, and the interface's IPv4 address going
    /// away is how leaving a network shows. Virtual interfaces (container bridges, VPNs, VMs; see
    /// `is_virtual_v4`) neither trigger that nor count as left. Connections on the new network
    /// refill the cache.
    fn forget_network_of(&mut self, expired: &Multiaddr) {
        let Some(gone) = first_ip(expired) else {
            return;
        };
        if gone.is_loopback() || is_relayed(expired) {
            return;
        }
        let still = match self.ours.get_mut(&gone) {
            Some(n) if *n > 1 => {
                *n -= 1;
                true
            }
            _ => {
                self.ours.remove(&gone);
                false
            }
        };
        let real_v4 = |ip: &std::net::IpAddr| matches!(ip, std::net::IpAddr::V4(v4) if !v4.is_loopback() && !is_virtual_v4(*v4));
        let wipe_v4 = !still && real_v4(&gone) && !self.ours.keys().any(real_v4);
        let stale: Vec<Multiaddr> = self
            .inner
            .iter()
            .filter(|(a, _)| match first_ip(a) {
                Some(ip) => (ip == gone && !still) || (wipe_v4 && ip.is_ipv4()),
                None => false,
            })
            .map(|(a, _)| a.clone())
            .collect();
        for a in stale {
            self.inner.pop(&a);
        }
    }
}

/// OpenHydra patch: IPv4 ranges virtual interfaces use — container bridges (172.16.0.0/12),
/// Tailscale and carrier NAT (100.64.0.0/10), libvirt (192.168.122.0/24), macOS virtualization
/// (192.168.64.0/24) — and link-local.
fn is_virtual_v4(ip: std::net::Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_link_local()
        || (o[0] == 172 && (16..32).contains(&o[1]))
        || (o[0] == 100 && (64..128).contains(&o[1]))
        || (o[0] == 192 && o[1] == 168 && (o[2] == 122 || o[2] == 64))
}

/// OpenHydra patch: the IP an address starts with, if it does.
fn first_ip(addr: &Multiaddr) -> Option<std::net::IpAddr> {
    match addr.iter().next()? {
        Protocol::Ip4(ip) => Some(ip.into()),
        Protocol::Ip6(ip) => Some(ip.into()),
        _ => None,
    }
}

fn is_relayed(addr: &Multiaddr) -> bool {
    addr.iter().any(|p| p == Protocol::P2pCircuit)
}

#[cfg(test)]
mod openhydra_patch_tests {
    use super::*;

    #[test]
    fn an_address_that_answered_as_another_peer_is_listed_as_a_failed_attempt() {
        let other: PeerId = "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr".parse().unwrap();
        let addr: Multiaddr = "/ip4/127.0.0.1/udp/4100/quic-v1".parse().unwrap();
        let endpoint = libp2p_core::ConnectedPoint::Dialer {
            address: addr.clone(),
            role_override: libp2p_core::Endpoint::Listener,
            port_use: libp2p_core::transport::PortUse::Reuse,
        };
        let f = oh_failed_attempts(&libp2p_swarm::DialError::WrongPeerId { obtained: other, endpoint: endpoint.clone() });
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].addr, addr);
        assert!(f[0].text.starts_with("Unexpected peer ID") && f[0].text.contains(&other.to_string()), "{}", f[0].text);
        let f = oh_failed_attempts(&libp2p_swarm::DialError::LocalPeerId { endpoint });
        assert!(f.len() == 1 && f[0].text.contains("this node itself"), "{:?}", f[0].text);
        assert!(oh_failed_attempts(&libp2p_swarm::DialError::Aborted).is_empty());
    }

    #[test]
    fn only_a_direct_connection_newer_than_the_relayed_one_counts_as_the_punch() {
        let peer: PeerId = "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr".parse().unwrap();
        let me: PeerId = "12D3KooWEL5wuLYgmM2yWhDFTb6UyrQvjXaSNZ9MRLEXuCfAiw2a".parse().unwrap();
        let mut b = Behaviour::new(me);
        let id = ConnectionId::new_unchecked;
        assert_eq!(b.oh_direct_since(peer, id(10)), None);
        // The stale link the peer came back by relay to replace.
        b.direct_connections.entry(peer).or_default().insert(id(5));
        assert_eq!(b.oh_direct_since(peer, id(10)), None);
        // The other side's dial got through after the relayed connection: the newest one counts.
        b.direct_connections.entry(peer).or_default().extend([id(12), id(14)]);
        assert_eq!(b.oh_direct_since(peer, id(10)), Some(id(14)));
    }

    fn addrs(c: &Candidates) -> Vec<String> {
        let mut v: Vec<String> = c.iter().map(|a| a.to_string()).collect();
        v.sort();
        v
    }

    #[test]
    fn leaving_a_network_forgets_the_candidates_seen_on_it() {
        let me: PeerId = "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr".parse().unwrap();
        let ma = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let mut c = Candidates::new(me);
        // Our listen addresses: Wi-Fi v4 (TCP + QUIC), two v6, a Docker bridge, loopback.
        for a in [
            "/ip4/192.168.0.3/tcp/4987",
            "/ip4/192.168.0.3/udp/4987/quic-v1",
            "/ip6/2406:7400:56:9e97::4/udp/4987/quic-v1",
            "/ip6/2406:7400:56:9e97::5/tcp/4987",
            "/ip4/172.17.0.1/tcp/4987",
            "/ip4/127.0.0.1/tcp/4987",
        ] {
            c.listening_on(&ma(a));
        }
        for a in [
            "/ip4/49.207.231.148/tcp/18889",
            "/ip4/49.207.231.148/udp/4987/quic-v1",
            "/ip6/2406:7400:56:9e97::4/udp/4987/quic-v1",
            "/ip6/2406:7400:56:9e97::5/tcp/4987",
        ] {
            c.add(ma(a));
        }
        // Loopback, circuit and container-bridge addresses going away change nothing.
        c.forget_network_of(&ma("/ip4/127.0.0.1/tcp/4987"));
        c.forget_network_of(&ma("/ip6/2406:7400:56:9e97::4/udp/4001/quic-v1/p2p-circuit"));
        c.forget_network_of(&ma("/ip4/172.17.0.1/tcp/4987"));
        assert_eq!(c.iter().count(), 4);
        // An IPv6 address going away takes the candidates on that IP only.
        c.forget_network_of(&ma("/ip6/2406:7400:56:9e97::4/udp/4987/quic-v1"));
        assert_eq!(
            addrs(&c),
            vec![
                format!("/ip4/49.207.231.148/tcp/18889/p2p/{me}"),
                format!("/ip4/49.207.231.148/udp/4987/quic-v1/p2p/{me}"),
                format!("/ip6/2406:7400:56:9e97::5/tcp/4987/p2p/{me}"),
            ]
        );
        // The Wi-Fi's TCP listen address goes but its QUIC one is still up: nothing yet.
        c.forget_network_of(&ma("/ip4/192.168.0.3/tcp/4987"));
        assert_eq!(c.iter().count(), 3);
        // Its last one goes, and only virtual IPv4 is left: every IPv4 candidate goes.
        c.forget_network_of(&ma("/ip4/192.168.0.3/udp/4987/quic-v1"));
        assert_eq!(addrs(&c), vec![format!("/ip6/2406:7400:56:9e97::5/tcp/4987/p2p/{me}")]);
        // New observations come back in as before.
        c.add(ma("/ip4/106.192.224.140/tcp/4995"));
        assert_eq!(c.iter().count(), 2);
    }

    #[test]
    fn another_real_ipv4_interface_still_up_keeps_the_ipv4_candidates() {
        let me: PeerId = "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr".parse().unwrap();
        let ma = |s: &str| -> Multiaddr { s.parse().unwrap() };
        let mut c = Candidates::new(me);
        c.listening_on(&ma("/ip4/192.168.0.3/tcp/4987"));
        c.listening_on(&ma("/ip4/10.0.0.7/tcp/4987"));
        c.add(ma("/ip4/49.207.231.148/tcp/18889"));
        // Wi-Fi down, Ethernet up: kept.
        c.forget_network_of(&ma("/ip4/192.168.0.3/tcp/4987"));
        assert_eq!(c.iter().count(), 1);
        // Ethernet down too: gone.
        c.forget_network_of(&ma("/ip4/10.0.0.7/tcp/4987"));
        assert_eq!(c.iter().count(), 0);
    }

    // ── OpenHydra patch (20 Dec 2026): both sides report a punch's outcome, once ──

    const ME: &str = "12D3KooWEL5wuLYgmM2yWhDFTb6UyrQvjXaSNZ9MRLEXuCfAiw2a";
    const PEER: &str = "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr";
    const RELAY: &str = "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua";

    fn ma(s: &str) -> Multiaddr {
        s.parse().unwrap()
    }

    fn circuit() -> Multiaddr {
        ma(&format!("/ip4/127.0.0.1/tcp/4001/p2p/{RELAY}/p2p-circuit"))
    }

    /// A connection id no other test or dial has (from the counter dials take theirs from, so ids
    /// made later are larger, as in a swarm). Fixed ids collided with dials of tests running at once.
    fn fresh_id() -> ConnectionId {
        DialOpts::peer_id(PEER.parse().unwrap()).build().connection_id()
    }

    /// A behaviour with one address candidate of its own.
    fn behaviour() -> Behaviour {
        let mut b = Behaviour::new(ME.parse().unwrap());
        let seen = ma("/ip4/49.36.1.2/tcp/4112");
        b.on_swarm_event(FromSwarm::NewExternalAddrCandidate(NewExternalAddrCandidate { addr: &seen }));
        b
    }

    /// Everything the behaviour has queued: the dials it asked for (their connection ids), whether it
    /// asked a handler for another exchange, and the events it reports.
    fn drain(b: &mut Behaviour) -> (Vec<ConnectionId>, usize, Vec<Event>) {
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        let (mut dials, mut connects, mut events) = (Vec::new(), 0, Vec::new());
        while let Poll::Ready(e) = b.poll(&mut cx) {
            match e {
                ToSwarm::Dial { opts } => dials.push(opts.connection_id()),
                ToSwarm::NotifyHandler { .. } => connects += 1,
                ToSwarm::GenerateEvent(e) => events.push(e),
                _ => {}
            }
        }
        (dials, connects, events)
    }

    fn refused(addr: &Multiaddr) -> libp2p_swarm::DialError {
        libp2p_swarm::DialError::Transport(vec![(
            addr.clone(),
            libp2p_core::transport::TransportError::Other(std::io::Error::new(
                std::io::ErrorKind::Other,
                std::io::Error::from(std::io::ErrorKind::ConnectionRefused),
            )),
        )])
    }

    fn answering_round(b: &mut Behaviour, relayed: ConnectionId, peer_addr: &Multiaddr) -> ConnectionId {
        let peer: PeerId = PEER.parse().unwrap();
        b.on_connection_handler_event(
            peer,
            relayed,
            Either::Left(handler::relayed::Event::InboundConnectNegotiated { remote_addrs: vec![peer_addr.clone()] }),
        );
        let (dials, _, events) = drain(b);
        assert_eq!(dials.len(), 1, "the punch dial goes out as before");
        assert!(events.is_empty());
        dials[0]
    }

    #[test]
    fn the_answer_dial_hook_hears_each_answering_dial_before_it_goes_out() {
        // OpenHydra patch (21 Dec 2026, TCP punch order).
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let heard: Arc<std::sync::Mutex<Vec<(PeerId, Vec<Multiaddr>)>>> = Default::default();
        let h = heard.clone();
        b.oh_set_answer_dial_hook(Some(Arc::new(move |p, a: &[Multiaddr]| h.lock().unwrap().push((p, a.to_vec())))));
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let peer_addr = ma("/ip4/1.2.3.4/tcp/4111");
        b.on_connection_handler_event(peer, relayed, Either::Left(handler::relayed::Event::InboundConnectNegotiated { remote_addrs: vec![peer_addr.clone()] }));
        // Heard before the swarm got the dial (nothing drained yet).
        assert_eq!(heard.lock().unwrap().clone(), vec![(peer, vec![peer_addr.clone()])]);
        let (dials, _, _) = drain(&mut b);
        assert_eq!(dials.len(), 1, "the dial itself is unchanged");
        // Without a hook, exactly as before.
        b.oh_set_answer_dial_hook(None);
        let _ = answering_round(&mut b, relayed, &peer_addr);
        assert_eq!(heard.lock().unwrap().len(), 1);
    }

    #[test]
    fn answering_side_failure_emits_outcome() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let peer_addr = ma("/ip4/1.2.3.4/tcp/4111");
        for round in 1..=MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
            let dial = answering_round(&mut b, relayed, &peer_addr);
            let err = refused(&peer_addr);
            b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: dial }));
            let (dials, connects, events) = drain(&mut b);
            assert!(dials.is_empty() && connects == 0, "the answering side never dials or asks anything more");
            if round < MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
                assert!(events.is_empty(), "round {round}: the other side may still try again");
                continue;
            }
            // Upstream reported nothing on this side; now one failure, with what this side saw.
            assert_eq!(events.len(), 1);
            let e = &events[0];
            assert_eq!(e.remote_peer_id, peer);
            assert!(e.result.is_err());
            assert_eq!(e.detail.role, Role::Answerer);
            assert_eq!(e.detail.ended, Ended::Dials);
            assert_eq!(e.detail.rounds, 3);
            assert_eq!(e.detail.relayed_connection, relayed);
            assert_eq!(e.detail.remote_offered, vec![peer_addr.clone()]);
            assert_eq!(e.detail.offered, vec![ma(&format!("/ip4/49.36.1.2/tcp/4112/p2p/{ME}"))]);
            assert_eq!(e.detail.failed.len(), 3);
            assert_eq!(e.detail.failed[0].addr, peer_addr);
            assert!(e.detail.failed[0].io_kinds.contains(&std::io::ErrorKind::ConnectionRefused), "{:?}", e.detail.failed[0]);
            assert!(e.detail.failed[0].text.contains("refused"), "{}", e.detail.failed[0].text);
        }
        // A fourth failure of the same punch reports nothing more.
        let err = refused(&peer_addr);
        b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: fresh_id() }));
        assert!(drain(&mut b).2.is_empty());
    }

    #[test]
    fn answering_side_counts_the_peers_dial_as_the_punch_success() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let dial = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        // The peer's punch dial reaches our listener first.
        let direct = fresh_id();
        assert!(b.handle_established_inbound_connection(direct, peer, &ma("/ip4/127.0.0.1/tcp/4112"), &ma("/ip4/1.2.3.4/tcp/4111")).is_ok());
        let (_, _, events) = drain(&mut b);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].result.as_ref().ok(), Some(&direct));
        assert_eq!(events[0].detail.role, Role::Answerer);
        assert_eq!(events[0].detail.ended, Ended::Direct);
        assert_eq!(events[0].detail.direct_addr, Some(ma("/ip4/1.2.3.4/tcp/4111")));
        // Our own dial then fails on the taken pair: nothing more is reported.
        let err = refused(&ma("/ip4/1.2.3.4/tcp/4111"));
        b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: dial }));
        assert!(drain(&mut b).2.is_empty(), "one outcome per punch");
    }

    #[test]
    fn a_punch_reports_one_outcome_even_when_two_dials_connect() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let first = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        let second = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        for (dial, want) in [(second, 1), (first, 0)] {
            assert!(b.handle_established_outbound_connection(dial, peer, &ma("/ip4/1.2.3.4/tcp/4111"), Endpoint::Dialer, PortUse::Reuse).is_ok());
            assert_eq!(drain(&mut b).2.len(), want);
        }
    }

    #[test]
    fn another_round_after_the_punch_went_direct_is_the_same_punch() {
        // The rig's shape (20 Dec 2026): our dial wins the address pair, the other side's dial fails
        // on it ("address in use"), and it sends a second CONNECT before it sees our connection.
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let first = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        assert!(b.handle_established_outbound_connection(first, peer, &ma("/ip4/1.2.3.4/tcp/4111"), Endpoint::Dialer, PortUse::Reuse).is_ok());
        assert_eq!(drain(&mut b).2.len(), 1, "the punch went direct");
        let second = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        let err = refused(&ma("/ip4/1.2.3.4/tcp/4111"));
        b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: second }));
        assert!(drain(&mut b).2.is_empty(), "no second outcome for the same punch");
        // With the direct connection gone, a new exchange is a new punch (a later retry).
        let endpoint = ConnectedPoint::Dialer { address: ma("/ip4/1.2.3.4/tcp/4111"), role_override: Endpoint::Dialer, port_use: PortUse::Reuse };
        b.on_swarm_event(FromSwarm::ConnectionClosed(ConnectionClosed { peer_id: peer, connection_id: first, endpoint: &endpoint, cause: None, remaining_established: 0 }));
        let third = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        assert!(b.handle_established_outbound_connection(third, peer, &ma("/ip4/1.2.3.4/tcp/4111"), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let events = drain(&mut b).2;
        assert_eq!(events.len(), 1, "a new punch, its own outcome");
        assert_eq!(events[0].detail.rounds, 1);
    }

    #[test]
    fn the_relay_closing_during_the_attempt_ends_the_punch() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let _dial = answering_round(&mut b, relayed, &ma("/ip4/1.2.3.4/tcp/4111"));
        let endpoint = ConnectedPoint::Dialer { address: circuit(), role_override: Endpoint::Dialer, port_use: PortUse::Reuse };
        b.on_swarm_event(FromSwarm::ConnectionClosed(ConnectionClosed {
            peer_id: peer,
            connection_id: relayed,
            endpoint: &endpoint,
            cause: None,
            remaining_established: 0,
        }));
        let (_, _, events) = drain(&mut b);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].detail.ended, Ended::RelayClosed);
        assert!(events[0].result.is_err());
        assert!(b.oh_punches.is_empty() && b.oh_offered.is_empty(), "nothing kept for a closed relayed connection");
    }

    #[test]
    fn a_relayed_connection_closed_before_any_exchange_reports_nothing() {
        // A consumer races two circuits and one closes at once: no punch, no outcome (as upstream).
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_inbound_connection(relayed, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")).is_ok());
        let endpoint = ConnectedPoint::Listener { local_addr: circuit(), send_back_addr: ma("/ip4/127.0.0.1/tcp/9") };
        b.on_swarm_event(FromSwarm::ConnectionClosed(ConnectionClosed {
            peer_id: peer,
            connection_id: relayed,
            endpoint: &endpoint,
            cause: None,
            remaining_established: 0,
        }));
        assert!(drain(&mut b).2.is_empty());
    }

    #[test]
    fn the_starting_side_reports_its_rounds_and_what_both_sides_offered() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_inbound_connection(relayed, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")).is_ok());
        let peer_addr = ma("/ip4/1.2.3.4/udp/43853/quic-v1");
        for round in 1..=MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
            b.on_connection_handler_event(
                peer,
                relayed,
                Either::Left(handler::relayed::Event::OutboundConnectNegotiated {
                    remote_addrs: vec![peer_addr.clone()],
                    rtt: std::time::Duration::from_millis(40),
                }),
            );
            let (dials, _, _) = drain(&mut b);
            assert_eq!(dials.len(), 1);
            let err = libp2p_swarm::DialError::Transport(vec![(
                peer_addr.clone(),
                libp2p_core::transport::TransportError::Other(std::io::Error::new(std::io::ErrorKind::TimedOut, "dial attempt timed out (hole punch)")),
            )]);
            b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: dials[0] }));
            let (_, connects, events) = drain(&mut b);
            if round < MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
                assert_eq!(connects, 1, "the retry goes out as before");
                assert!(events.is_empty());
            } else {
                assert_eq!(connects, 0);
                assert_eq!(events.len(), 1);
                let d = &events[0].detail;
                assert_eq!((d.role, d.ended, d.rounds), (Role::Initiator, Ended::Dials, 3));
                assert_eq!(d.remote_offered, vec![peer_addr.clone()]);
                assert_eq!(d.offered.len(), 1);
                assert_eq!(d.failed.len(), 3);
                assert_eq!(d.failed[2].io_kinds, vec![std::io::ErrorKind::TimedOut]);
                assert!(d.took.is_some());
            }
        }
    }

    #[test]
    fn a_failed_exchange_says_whether_the_peer_offered_nothing() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        b.on_connection_handler_event(
            peer,
            relayed,
            Either::Left(handler::relayed::Event::InboundConnectFailed {
                error: protocol::inbound::Error::Protocol(protocol::inbound::ProtocolViolation::NoAddresses),
            }),
        );
        let (_, _, events) = drain(&mut b);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].detail.ended, Ended::Exchange { peer_sent_nothing: true });
        assert_eq!(events[0].detail.role, Role::Answerer);
    }

    #[test]
    fn the_candidate_list_can_be_read() {
        let b = behaviour();
        assert_eq!(b.oh_candidates(), vec![ma(&format!("/ip4/49.36.1.2/tcp/4112/p2p/{ME}"))]);
    }

    #[test]
    fn the_behaviour_forgets_them_when_the_swarm_reports_the_address_expired() {
        let me: PeerId = "12D3KooWAbLYyX4tHc1TZSBj5hT8nXMYZ1oZMJ5htJGkfBqn2mmr".parse().unwrap();
        let mut b = Behaviour::new(me);
        let seen: Multiaddr = "/ip4/49.207.231.148/tcp/18889".parse().unwrap();
        b.on_swarm_event(FromSwarm::NewExternalAddrCandidate(NewExternalAddrCandidate { addr: &seen }));
        assert_eq!(b.observed_addresses().len(), 1);
        let gone: Multiaddr = "/ip4/192.168.0.3/tcp/4987".parse().unwrap();
        b.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr {
            listener_id: libp2p_core::transport::ListenerId::next(),
            addr: &gone,
        }));
        b.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr {
            listener_id: libp2p_core::transport::ListenerId::next(),
            addr: &gone,
        }));
        assert!(b.observed_addresses().is_empty());
    }

    // ── OpenHydra patch (20 Dec 2026, work item A): a candidate source read per message ──

    #[derive(Default)]
    struct TestSource {
        list: std::sync::Mutex<Vec<Multiaddr>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl CandidateSource for TestSource {
        fn candidates(&self, _: &PeerId, _: Role) -> Vec<Multiaddr> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.list.lock().unwrap().clone()
        }
    }

    fn sourced() -> (Behaviour, Arc<TestSource>) {
        let source = Arc::new(TestSource::default());
        *source.list.lock().unwrap() = vec![ma("/ip4/49.36.1.2/tcp/4112")];
        (Behaviour::with_candidate_source(ME.parse().unwrap(), source.clone()), source)
    }

    #[test]
    fn with_a_source_the_crates_own_list_is_not_fed() {
        let (mut b, _) = sourced();
        let seen = ma("/ip4/49.207.231.148/tcp/18889");
        b.on_swarm_event(FromSwarm::NewExternalAddrCandidate(NewExternalAddrCandidate { addr: &seen }));
        assert!(b.oh_candidates().is_empty());
        // Without one, as before.
        assert_eq!(behaviour().oh_candidates().len(), 1);
    }

    #[test]
    fn with_a_source_nothing_is_copied_when_the_relayed_connection_is_made() {
        let peer: PeerId = PEER.parse().unwrap();
        let (mut b, source) = sourced();
        let relayed = fresh_id();
        let Ok(Either::Left(handler)) = b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse) else {
            panic!("a relayed connection gets the relayed handler");
        };
        assert_eq!(source.calls.load(std::sync::atomic::Ordering::SeqCst), 0, "not read at creation");
        assert!(!b.oh_offered.contains_key(&relayed), "no snapshot taken");
        // An address learned after the relayed connection exists is what its next message carries.
        *source.list.lock().unwrap() = vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1")];
        assert_eq!(handler.read_candidates_for_tests(), vec![ma("/ip4/49.36.1.2/udp/38438/quic-v1")]);
        // Same on the listening side (the one that starts the exchange at once).
        let relayed2 = fresh_id();
        assert!(b.handle_established_inbound_connection(relayed2, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")).is_ok());
        assert!(!b.oh_offered.contains_key(&relayed2));
    }

    #[test]
    fn the_outcome_reports_what_the_message_built_from_the_source_carried() {
        let peer: PeerId = PEER.parse().unwrap();
        let (mut b, _) = sourced();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let sent = vec![ma(&format!("/ip4/49.36.1.2/udp/38438/quic-v1/p2p/{ME}"))];
        let peer_addr = ma("/ip4/1.2.3.4/tcp/4111");
        for _ in 0..MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
            b.on_connection_handler_event(peer, relayed, Either::Left(handler::relayed::Event::OhOffered { addrs: sent.clone() }));
            let dial = answering_round(&mut b, relayed, &peer_addr);
            let err = refused(&peer_addr);
            b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: dial }));
        }
        let events = drain(&mut b).2;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].detail.offered, sent, "what went out, not a list copied at creation");
    }

    #[test]
    fn an_exchange_that_failed_before_anything_was_built_reports_what_the_source_gives() {
        let peer: PeerId = PEER.parse().unwrap();
        let (mut b, source) = sourced();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        b.on_connection_handler_event(
            peer,
            relayed,
            Either::Left(handler::relayed::Event::InboundConnectFailed {
                error: protocol::inbound::Error::Protocol(protocol::inbound::ProtocolViolation::NoAddresses),
            }),
        );
        let events = drain(&mut b).2;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].detail.offered, vec![ma("/ip4/49.36.1.2/tcp/4112")]);
        assert_eq!(events[0].detail.ended, Ended::Exchange { peer_sent_nothing: true });
        assert_eq!(source.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn without_a_source_the_list_is_copied_when_the_relayed_connection_is_made_as_before() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        let relayed = fresh_id();
        assert!(b.handle_established_outbound_connection(relayed, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        let later = ma("/ip4/49.207.231.148/tcp/18889");
        b.on_swarm_event(FromSwarm::NewExternalAddrCandidate(NewExternalAddrCandidate { addr: &later }));
        assert_eq!(b.oh_offered.get(&relayed), Some(&vec![ma(&format!("/ip4/49.36.1.2/tcp/4112/p2p/{ME}"))]), "the snapshot, without the later address");
        assert_eq!(b.oh_candidates().len(), 2, "the crate's own list is fed as before");
    }

    // ── OpenHydra patch (20 Dec 2026, work item C): exchanges started by the node ──

    /// A starting-side (relayed listener) behaviour with external start, and one inbound relayed
    /// connection from the peer.
    fn external() -> (Behaviour, ConnectionId) {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        b.oh_set_external_start(true);
        let relayed = fresh_id();
        assert!(b.handle_established_inbound_connection(relayed, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")).is_ok());
        (b, relayed)
    }

    /// One CONNECT exchange's answer arrives on the starting side, and its dial fails.
    fn starting_round_fails(b: &mut Behaviour, relayed: ConnectionId) -> (usize, Vec<Event>) {
        let peer: PeerId = PEER.parse().unwrap();
        let peer_addr = ma("/ip4/1.2.3.4/udp/43853/quic-v1");
        b.on_connection_handler_event(
            peer,
            relayed,
            Either::Left(handler::relayed::Event::OutboundConnectNegotiated { remote_addrs: vec![peer_addr.clone()], rtt: std::time::Duration::from_millis(40) }),
        );
        let (dials, _, _) = drain(b);
        assert_eq!(dials.len(), 1, "the punch dial goes out");
        let err = refused(&peer_addr);
        b.on_swarm_event(FromSwarm::DialFailure(DialFailure { peer_id: Some(peer), error: &err, connection_id: dials[0] }));
        let (_, connects, events) = drain(b);
        (connects, events)
    }

    #[test]
    fn with_external_start_no_exchange_begins_until_the_node_starts_one() {
        let peer: PeerId = PEER.parse().unwrap();
        let mut b = behaviour();
        b.oh_set_external_start(true);
        let relayed = fresh_id();
        let Ok(Either::Left(mut handler)) = b.handle_established_inbound_connection(relayed, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")) else {
            panic!("a relayed connection gets the relayed handler");
        };
        assert!(!handler.connection_keep_alive(), "the handler was not told to start an exchange");
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(handler.poll(&mut cx).is_pending(), "no stream requested");
        assert_eq!(drain(&mut b).1, 0, "nothing queued for it either");
        assert!(b.start_exchange(peer, relayed));
        assert!(b.oh_exchange_running(&peer));
        assert_eq!(drain(&mut b).1, 1, "now the handler is told to start one");
        // Without external start, exactly as upstream: the handler starts one at once.
        let mut b = behaviour();
        let relayed = fresh_id();
        let Ok(Either::Left(handler)) = b.handle_established_inbound_connection(relayed, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")) else {
            panic!("a relayed connection gets the relayed handler");
        };
        assert!(handler.connection_keep_alive(), "an exchange requested at once");
    }

    #[test]
    fn one_exchange_per_peer_at_a_time() {
        let peer: PeerId = PEER.parse().unwrap();
        let (mut b, relayed) = external();
        let second = fresh_id();
        assert!(b.handle_established_inbound_connection(second, peer, &circuit(), &ma("/ip4/127.0.0.1/tcp/9")).is_ok());
        assert!(b.start_exchange(peer, relayed));
        assert!(!b.start_exchange(peer, relayed), "the same connection: refused while it runs");
        assert!(!b.start_exchange(peer, second), "another relayed connection to the same peer: refused too");
        drain(&mut b);
        // Three failed attempts: the outcome, and the peer is free for another exchange.
        for round in 1..=MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
            let (connects, events) = starting_round_fails(&mut b, relayed);
            if round < MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
                assert_eq!((connects, events.len()), (1, 0), "the internal retry, as before");
                assert!(b.oh_exchange_running(&peer));
            } else {
                assert_eq!((connects, events.len()), (0, 1));
            }
        }
        assert!(!b.oh_exchange_running(&peer));
        assert!(b.start_exchange(peer, second), "allowed after the outcome");
    }

    #[test]
    fn a_later_exchange_on_the_same_connection_gets_all_its_attempts_and_its_own_outcome() {
        let (mut b, relayed) = external();
        let peer: PeerId = PEER.parse().unwrap();
        for exchange in 1..=2 {
            assert!(b.start_exchange(peer, relayed), "exchange {exchange}");
            drain(&mut b);
            for round in 1..=MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
                let (connects, events) = starting_round_fails(&mut b, relayed);
                if round < MAX_NUMBER_OF_UPGRADE_ATTEMPTS {
                    assert_eq!(connects, 1, "exchange {exchange}, attempt {round}: retried");
                    assert!(events.is_empty());
                } else {
                    assert_eq!(events.len(), 1, "exchange {exchange}: one outcome");
                    assert_eq!(events[0].detail.rounds, 3, "exchange {exchange}: its own attempts");
                    assert_eq!(events[0].detail.role, Role::Initiator);
                }
            }
        }
    }

    #[test]
    fn the_relayed_connections_close_ends_an_exchange_that_never_began() {
        let (mut b, relayed) = external();
        let peer: PeerId = PEER.parse().unwrap();
        assert!(b.start_exchange(peer, relayed));
        let endpoint = ConnectedPoint::Listener { local_addr: circuit(), send_back_addr: ma("/ip4/127.0.0.1/tcp/9") };
        b.on_swarm_event(FromSwarm::ConnectionClosed(ConnectionClosed { peer_id: peer, connection_id: relayed, endpoint: &endpoint, cause: None, remaining_established: 0 }));
        assert!(!b.oh_exchange_running(&peer));
        assert!(!b.start_exchange(peer, relayed), "a closed connection: refused");
        assert!(drain(&mut b).2.is_empty(), "no outcome for a punch that never began");
    }

    #[test]
    fn start_is_refused_for_an_unknown_connection_an_outbound_one_or_when_already_direct() {
        let (mut b, relayed) = external();
        let peer: PeerId = PEER.parse().unwrap();
        let other: PeerId = RELAY.parse().unwrap();
        assert!(!b.start_exchange(peer, fresh_id()), "not a relayed connection of ours");
        assert!(!b.start_exchange(other, relayed), "not that peer's");
        let outbound = fresh_id();
        assert!(b.handle_established_outbound_connection(outbound, peer, &circuit(), Endpoint::Dialer, PortUse::Reuse).is_ok());
        assert!(!b.start_exchange(peer, outbound), "the dialling side never starts an exchange");
        let direct = fresh_id();
        assert!(b.handle_established_inbound_connection(direct, peer, &ma("/ip4/127.0.0.1/tcp/4112"), &ma("/ip4/1.2.3.4/tcp/4111")).is_ok());
        assert!(!b.start_exchange(peer, relayed), "a direct connection newer than the relayed one is up");
    }
}
