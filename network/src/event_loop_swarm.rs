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

//! The node's side of `/openhydra/swarm/1.0.0` ([`crate::swarm_proto`]; fix plan workstream E,
//! 2 Dec 2026): a child module of the event loop.
//!
//! - **Uploads** go to the first bootstrap, in hold order (connected ones first), that speaks the
//!   protocol and isn't backing off, with at most [`MAX_PUTS_PER_BOOTSTRAP`] at a time to one; one
//!   that doesn't speak it, refuses for a while, is full or fails is passed over for the next (F11,
//!   N11). Each upload is kept here too, to hand to members who ask.
//! - **Lookups** go to the bootstraps the same way, the first that answers paged through; or, when
//!   the agent asks for it, to given members at once. A lookup nobody answered is an error, never
//!   "no blobs" (F11, F19).
//! - **Answers**: any node answers `Get` from what it holds (within a rate), and takes `Enroll` when
//!   the agent has asked for it; nodes don't keep others' uploads or sync.

use super::*;
use crate::swarm_blob::SealedBlob;
use crate::swarm_proto::{SwarmReply, SwarmRequest, SwarmStatus};
use crate::swarm_store::GetCursor;

/// Uploads in flight to one bootstrap at most (pacing, under its 8-stream cap).
pub const MAX_PUTS_PER_BOOTSTRAP: usize = 4;
/// Uploads waiting for room at most (more are refused at once).
const MAX_PUTS_WAITING: usize = 256;
/// An upload every bootstrap has asked to come back later for waits and tries again, for this long
/// at most (an owner re-sending its lists under every old tag can pass a bootstrap's upload rate); the
/// agent's swarm thread waits on it meanwhile, so not long.
const PUT_RETRY_FOR: std::time::Duration = std::time::Duration::from_secs(120);
/// Pages read from one source per lookup at most.
const MAX_PAGES: u32 = 32;
/// Members asked at once at most.
pub const SWARM_FALLBACK_PEERS: usize = 3;
/// A bootstrap that doesn't speak the protocol isn't asked again for this long.
const UNSUPPORTED_FOR: std::time::Duration = std::time::Duration::from_secs(600);
/// Back-off after a failure: 30 s, doubling, at most 10 minutes (F53).
const BACKOFF_FIRST: std::time::Duration = std::time::Duration::from_secs(30);
const BACKOFF_MAX: std::time::Duration = std::time::Duration::from_secs(600);
/// An enrollment message the agent hasn't answered within this is dropped (F52: it was 30 s against
/// the asker's 10 s timeout).
const ENROLL_ANSWER_WITHIN: std::time::Duration = std::time::Duration::from_secs(10);
/// Enrollment messages waiting for the agent at most (F52: bounded).
const MAX_ENROLL_WAITING: usize = 64;

/// Where a lookup asks.
#[derive(Debug, Clone)]
pub enum SwarmSource {
    /// The bootstraps, in hold order; the first that answers.
    Bootstraps,
    /// These peers (members), all at once ([`SWARM_FALLBACK_PEERS`] at most).
    Peers(Vec<PeerId>),
    /// Fix plan I (D5): one member a restore asks. Members publish no addresses, so when it isn't
    /// connected it is also tried through each bootstrap this node is connected to (a relay
    /// circuit, which works where the member holds a reservation and fails fast where it doesn't).
    PeerViaRelays(PeerId),
}

/// A lookup: the blobs filed under `tags`, from `uploaders` only when not empty.
#[derive(Debug, Clone)]
pub struct SwarmLookup {
    pub tags: Vec<String>,
    pub uploaders: Vec<String>,
    pub from: SwarmSource,
    /// Fix plan G: wake an idle node for it (a swarm model asked for now, its list stale); a lookup
    /// otherwise never wakes one.
    pub wake: bool,
}

struct PutOp {
    blob: SealedBlob,
    tried: Vec<PeerId>,
    created: std::time::Instant,
    reply: oneshot::Sender<Result<String, String>>,
}

struct GetOp {
    tags: Vec<String>,
    uploaders: Vec<String>,
    /// Bootstraps still to try in turn (one at a time); empty for a members' lookup.
    next: VecDeque<PeerId>,
    outstanding: usize,
    answered: bool,
    got: Vec<SealedBlob>,
    reply: Option<oneshot::Sender<Result<Vec<SealedBlob>, String>>>,
}

enum Req {
    Put { op: u64, peer: PeerId },
    Get { op: u64, peer: PeerId, pages: u32 },
    Enroll(oneshot::Sender<Result<crate::swarm_enroll::EnrollReply, String>>),
}

#[derive(Default)]
struct Backoff {
    until: Option<std::time::Instant>,
    failures: u32,
}

/// The node's swarm-protocol state.
#[derive(Default)]
pub struct SwarmNet {
    /// What this node holds to answer members' lookups (its own uploads, what it has read).
    pub(super) cache: crate::swarm_store::SwarmStore,
    answer_rate: crate::peer_snapshot::AnswerRate,
    puts: HashMap<u64, PutOp>,
    waiting_puts: VecDeque<u64>,
    /// Uploads waiting out a bootstrap's "come back later": when to try again.
    delayed: Vec<(std::time::Instant, u64)>,
    gets: HashMap<u64, GetOp>,
    requests: HashMap<request_response::OutboundRequestId, Req>,
    seq: u64,
    unsupported: HashMap<PeerId, std::time::Instant>,
    backoff: HashMap<PeerId, Backoff>,
    inflight_puts: HashMap<PeerId, usize>,
    /// Online enrollment: where inbound messages go for the agent (none: this node takes none), and
    /// the requests waiting for its answer.
    pub(super) enroll_inbox: Option<Arc<EnrollInboxShared>>,
    enroll_channels: HashMap<u64, (request_response::ResponseChannel<SwarmReply>, std::time::Instant)>,
    enroll_seq: u64,
    enroll_rate: crate::peer_snapshot::AnswerRate,
    /// Fix plan G: the tags an idle gateway watches, read at each catalogue pull from the bootstrap
    /// it pulled from (the light-touch pull: it never wakes the node), and the newest answer (when,
    /// unix ms, and the blobs) for the agent to take.
    pub(super) watch_tags: Vec<String>,
    pub(super) watched: Option<(u64, Vec<SealedBlob>)>,
    /// The watch lookup under way (its op and the bootstrap), and a bootstrap to close once it has
    /// answered (the pull's connection, kept open for it).
    watch_op: Option<(u64, PeerId)>,
    watch_close: Option<PeerId>,
}

impl SwarmNet {
    fn next_id(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    /// Whether `peer` may be asked now (it speaks the protocol, as far as we know, and isn't backing off).
    fn usable(&self, peer: &PeerId, now: std::time::Instant) -> bool {
        !self.unsupported.get(peer).is_some_and(|until| *until > now) && !self.backoff.get(peer).and_then(|b| b.until).is_some_and(|until| until > now)
    }

    fn failed(&mut self, peer: PeerId, now: std::time::Instant) {
        let b = self.backoff.entry(peer).or_default();
        b.failures = b.failures.saturating_add(1);
        let wait = BACKOFF_FIRST.saturating_mul(1u32 << (b.failures - 1).min(5)).min(BACKOFF_MAX);
        b.until = Some(now + wait);
    }

    fn later(&mut self, peer: PeerId, secs: u32, now: std::time::Instant) {
        self.backoff.entry(peer).or_default().until = Some(now + std::time::Duration::from_secs(secs.clamp(1, 600) as u64));
    }

    fn succeeded(&mut self, peer: &PeerId) {
        self.backoff.remove(peer);
    }

    /// Whether a request of ours is still pending to `peer` (the connection is in use).
    pub(super) fn pending_to(&self, behaviour: &OpenHydraBehaviour, peer: &PeerId) -> bool {
        self.requests.keys().any(|id| behaviour.swarm_req.is_pending_outbound(peer, id))
    }

    pub(super) fn busy(&self) -> bool {
        !self.requests.is_empty() || !self.waiting_puts.is_empty() || !self.delayed.is_empty()
    }
}

/// The bootstraps to try, in hold order: connected ones first.
fn bootstrap_order(swarm: &libp2p::Swarm<OpenHydraBehaviour>, state: &LoopState) -> Vec<PeerId> {
    let order = hold_order(state);
    let (mut on, off): (Vec<PeerId>, Vec<PeerId>) = order.into_iter().partition(|p| live_connected(swarm, state, p));
    on.extend(off);
    on
}

pub(super) fn put(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, blob: SealedBlob, reply: oneshot::Sender<Result<String, String>>) {
    // Kept here too: members who can't reach a bootstrap ask each other.
    let own = swarm.local_peer_id().to_string();
    let now = now_unix_ms();
    state.swarm_net.cache.expire(now);
    let _ = state.swarm_net.cache.put(blob.clone(), &own, "self", true, now);
    let op = state.swarm_net.next_id();
    state.swarm_net.puts.insert(op, PutOp { blob, tried: Vec::new(), created: std::time::Instant::now(), reply });
    try_put(swarm, state, op);
}

/// Send upload `op` to the next bootstrap that may take it, or wait for room, or give up.
fn try_put(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, op: u64) {
    let now = std::time::Instant::now();
    let order = bootstrap_order(swarm, state);
    let Some(p) = state.swarm_net.puts.get(&op) else { return };
    let candidates: Vec<PeerId> = order.into_iter().filter(|b| !p.tried.contains(b) && state.swarm_net.usable(b, now)).collect();
    let Some(&target) = candidates.iter().find(|b| state.swarm_net.inflight_puts.get(b).copied().unwrap_or(0) < MAX_PUTS_PER_BOOTSTRAP) else {
        if !candidates.is_empty() && state.swarm_net.waiting_puts.len() < MAX_PUTS_WAITING {
            // Every usable bootstrap has its uploads in flight: wait for one to finish.
            if !state.swarm_net.waiting_puts.contains(&op) {
                state.swarm_net.waiting_puts.push_back(op);
            }
            return;
        }
        // Bootstraps that asked us to come back later: wait for the first of them, a while at most.
        let retry_at = bootstrap_order(swarm, state)
            .iter()
            .filter(|b| !state.swarm_net.unsupported.get(b).is_some_and(|u| *u > now))
            .filter_map(|b| state.swarm_net.backoff.get(b).and_then(|x| x.until))
            .filter(|u| *u > now)
            .min();
        let p = state.swarm_net.puts.get_mut(&op).expect("checked");
        if let Some(at) = retry_at.filter(|_| p.created.elapsed() < PUT_RETRY_FOR) {
            p.tried.clear();
            state.swarm_net.delayed.push((at.max(now + std::time::Duration::from_secs(1)), op));
            return;
        }
        if let Some(p) = state.swarm_net.puts.remove(&op) {
            let why = if p.tried.is_empty() { "no bootstrap that keeps swarm blobs can be reached now" } else { "no bootstrap kept it" };
            let _ = p.reply.send(Err(why.into()));
        }
        return;
    };
    let p = state.swarm_net.puts.get_mut(&op).expect("checked");
    p.tried.push(target);
    let id = swarm.behaviour_mut().swarm_req.send_request(&target, SwarmRequest::Put { blob: p.blob.clone() });
    *state.swarm_net.inflight_puts.entry(target).or_insert(0) += 1;
    state.swarm_net.requests.insert(id, Req::Put { op, peer: target });
}

fn put_done(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, peer: PeerId) {
    if let Some(n) = state.swarm_net.inflight_puts.get_mut(&peer) {
        *n = n.saturating_sub(1);
        if *n == 0 {
            state.swarm_net.inflight_puts.remove(&peer);
        }
    }
    // Room freed: the waiting uploads try again (each stays waiting if there's still none).
    let waiting: Vec<u64> = state.swarm_net.waiting_puts.drain(..).collect();
    for op in waiting {
        try_put(swarm, state, op);
    }
}

/// Uploads whose wait is over try again (called every few seconds).
pub(super) fn tick(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    let now = std::time::Instant::now();
    if let Some(b) = state.swarm_net.watch_close.take() {
        super::close_after_pull(swarm, state, b);
    }
    if state.swarm_net.delayed.is_empty() {
        return;
    }
    let (due, later): (Vec<_>, Vec<_>) = std::mem::take(&mut state.swarm_net.delayed).into_iter().partition(|(at, _)| *at <= now);
    state.swarm_net.delayed = later;
    for (_, op) in due {
        try_put(swarm, state, op);
    }
}

pub(super) fn get(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, mut lookup: SwarmLookup, reply: oneshot::Sender<Result<Vec<SealedBlob>, String>>) {
    lookup.tags.truncate(crate::swarm_store::MAX_TAGS_PER_QUERY);
    lookup.uploaders.truncate(crate::swarm_store::MAX_UPLOADERS_PER_QUERY);
    let op = state.swarm_net.next_id();
    let mut g = GetOp { tags: lookup.tags, uploaders: lookup.uploaders, next: VecDeque::new(), outstanding: 0, answered: false, got: Vec::new(), reply: Some(reply) };
    match lookup.from {
        SwarmSource::Bootstraps => {
            let now = std::time::Instant::now();
            g.next = bootstrap_order(swarm, state).into_iter().filter(|b| state.swarm_net.usable(b, now)).collect();
            state.swarm_net.gets.insert(op, g);
            next_bootstrap(swarm, state, op);
        }
        SwarmSource::Peers(mut peers) => {
            let me = *swarm.local_peer_id();
            peers.retain(|p| *p != me);
            peers.dedup();
            peers.truncate(SWARM_FALLBACK_PEERS);
            state.swarm_net.gets.insert(op, g);
            for p in peers {
                ask(swarm, state, op, p, None, 1);
            }
            maybe_finish(state, op);
        }
        SwarmSource::PeerViaRelays(peer) => {
            if peer == *swarm.local_peer_id() {
                state.swarm_net.gets.insert(op, g);
                maybe_finish(state, op);
                return;
            }
            if !swarm.is_connected(&peer) {
                let relays: Vec<(PeerId, Multiaddr)> = state.bootstrap_peers.iter().filter(|(b, _)| swarm.is_connected(b)).cloned().collect();
                for (b, addr) in relays {
                    let base: Multiaddr = addr.iter().filter(|p| !matches!(p, libp2p::multiaddr::Protocol::P2p(_))).collect();
                    swarm.add_peer_address(peer, crate::relay::relay_circuit_addr(&base, &b, &peer));
                }
            }
            state.swarm_net.gets.insert(op, g);
            ask(swarm, state, op, peer, None, 1);
        }
    }
}

/// Fix plan G: a catalogue pull has just read the list from `bootstrap`: read the watched tags there
/// too, over the same connection (kept open until it answers). Whether a lookup went.
pub(super) fn watch_from(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, bootstrap: PeerId) -> bool {
    if state.swarm_net.watch_tags.is_empty() || state.swarm_net.watch_op.is_some() || !swarm.is_connected(&bootstrap) {
        return false;
    }
    let op = state.swarm_net.next_id();
    let g = GetOp { tags: state.swarm_net.watch_tags.clone(), uploaders: Vec::new(), next: VecDeque::new(), outstanding: 0, answered: false, got: Vec::new(), reply: None };
    state.swarm_net.gets.insert(op, g);
    state.swarm_net.watch_op = Some((op, bootstrap));
    ask(swarm, state, op, bootstrap, None, 1);
    true
}

fn ask(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, op: u64, peer: PeerId, after: Option<GetCursor>, pages: u32) {
    let Some(g) = state.swarm_net.gets.get_mut(&op) else { return };
    let id = swarm.behaviour_mut().swarm_req.send_request(&peer, SwarmRequest::Get { tags: g.tags.clone(), uploaders: g.uploaders.clone(), after });
    g.outstanding += 1;
    state.swarm_net.requests.insert(id, Req::Get { op, peer, pages });
}

/// A bootstrap lookup moves to the next bootstrap (or ends).
fn next_bootstrap(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, op: u64) {
    let Some(g) = state.swarm_net.gets.get_mut(&op) else { return };
    match g.next.pop_front() {
        Some(b) => ask(swarm, state, op, b, None, 1),
        None => maybe_finish(state, op),
    }
}

fn maybe_finish(state: &mut LoopState, op: u64) {
    if state.swarm_net.gets.get(&op).is_some_and(|g| g.outstanding == 0) {
        if let Some(mut g) = state.swarm_net.gets.remove(&op) {
            let mut seen = std::collections::HashSet::new();
            g.got.retain(|b| seen.insert((b.tag.clone(), b.uploader.clone(), b.kind, b.part, b.issued_at_ms, b.nonce.clone())));
            // The watched tags' lookup (fix plan G): kept for the agent; the pull's connection
            // closes on the next tick.
            if let Some((_, b)) = state.swarm_net.watch_op.filter(|(w, _)| *w == op) {
                state.swarm_net.watch_op = None;
                state.swarm_net.watch_close = Some(b);
                if g.answered {
                    state.swarm_net.watched = Some((now_unix_ms(), std::mem::take(&mut g.got)));
                }
            }
            if let Some(r) = g.reply.take() {
                // Nobody answered (no bootstrap that speaks the protocol, refusals, failures): an
                // error, not "no blobs" (review 2 Dec: the agent took it for an empty swarm).
                let _ = r.send(if g.answered { Ok(g.got) } else { Err("no source answered".into()) });
            }
        }
    }
}

/// A page (or a refusal or failure: `reply` none) for lookup `op` from `peer`.
fn get_answered(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    op: u64,
    peer: PeerId,
    pages: u32,
    reply: Option<SwarmReply>,
) {
    let now = now_unix_ms();
    state.swarm_net.cache.expire(now);
    let Some(g) = state.swarm_net.gets.get_mut(&op) else { return };
    g.outstanding = g.outstanding.saturating_sub(1);
    let mut more: Option<GetCursor> = None;
    if let Some(r) = reply.filter(|r| r.status == SwarmStatus::Ok) {
        g.answered = true;
        for b in r.blobs {
            // Only blobs of the tags (and uploaders) asked for, of a sane shape; kept, per the peer
            // they came from, to hand on to members who ask (review 2 Dec, F20: each answering peer
            // has a share of its own here).
            if b.check_shape().is_ok() && g.tags.contains(&b.tag) && (g.uploaders.is_empty() || g.uploaders.contains(&b.uploader)) {
                let _ = state.swarm_net.cache.put(b.clone(), &peer.to_string(), &b.uploader.clone(), false, now);
                g.got.push(b);
            }
        }
        more = r.next.filter(|_| pages < MAX_PAGES);
        g.next.clear(); // a bootstrap answered: no need to ask the others
    }
    match more {
        Some(after) => ask(swarm, state, op, peer, Some(after), pages + 1),
        None => {
            let ask_next = state.swarm_net.gets.get(&op).is_some_and(|g| !g.answered && !g.next.is_empty());
            if ask_next {
                next_bootstrap(swarm, state, op);
            } else {
                maybe_finish(state, op);
            }
        }
    }
}

/// Phase 3, design note 3 (7 Dec 2026): a swarm provider's own signed "where I am now" (checked by
/// the agent: its signature, Provide credential and freshness, and that it is a current provider
/// of the swarm). Its addresses go into the address book: kept for our own dials to it by peer id
/// (a request's relay dial adds what the behaviours know), never handed out. Returns how many were
/// kept. They are the locator's until `until` (its end), and replace those its previous locator gave
/// (review 7 Dec, C2: they stayed for good, a newer locator only adding).
pub(super) fn provider_addrs(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &LoopState,
    peer: PeerId,
    addrs: Vec<Multiaddr>,
    until: std::time::Instant,
) -> usize {
    if peer == *swarm.local_peer_id() {
        return 0;
    }
    let keep = locator_dial_addrs(&peer, &addrs, &state.relays, &trusted_relay_pids(state), state.ipv6_capable);
    let n = keep.len();
    let book = &mut swarm.behaviour_mut().address_book;
    book.expire_locators(std::time::Instant::now());
    book.insert_from_locator(peer, keep, until);
    if n > 0 {
        debug!(%peer, n, "swarm provider's locator addresses kept for dials");
    }
    n
}

/// When a provider locator's addresses stop being dialled: its `expires_at_ms` (unix ms), never
/// more than [`crate::swarm_blob::PROVIDER_LOCATOR_MAX_LIFE_MS`] on; that long when the caller gave
/// none (the older `SwarmClient::provider_addrs`). An expired one ends now.
pub(super) fn locator_until(expires_at_ms: Option<u64>, now_ms: u64, now: std::time::Instant) -> std::time::Instant {
    let max = crate::swarm_blob::PROVIDER_LOCATOR_MAX_LIFE_MS;
    let left = expires_at_ms.map_or(max, |e| e.saturating_sub(now_ms).min(max));
    now + std::time::Duration::from_millis(left)
}

/// Which of a provider locator's addresses this node dials, in the locator's order (circuits first),
/// [`crate::address_book::MAX_ADDRS_PER_PEER`] at most (what the address book keeps per peer). A member signed them, but a member is no relay
/// authority, so they are held to what a peer record's are (`record_circuits`): a circuit only
/// through a relay this node trusts, rebuilt on the addresses we know that relay at (or, when we know
/// none, as given if [`crate::relay::safe_injectable_circuit_addr`] passes it), and never naming
/// another target; a direct address only on a global IP (no LAN, loopback or DNS name: nobody steers
/// our dials into a network), and IPv6 only when this host has it.
pub(super) fn locator_dial_addrs(
    peer: &PeerId,
    addrs: &[Multiaddr],
    relays: &[Multiaddr],
    trusted: &crate::relay::TrustedRelays,
    ipv6_capable: bool,
) -> Vec<Multiaddr> {
    use libp2p::multiaddr::Protocol;
    let mut out: Vec<Multiaddr> = Vec::new();
    let push = |a: Multiaddr, out: &mut Vec<Multiaddr>| {
        if !out.contains(&a) {
            out.push(a);
        }
    };
    for a in addrs.iter().take(crate::swarm_blob::MAX_LOCATOR_ADDRS) {
        // Whatever names a peer after the circuit (or at the end of a direct address) must be it.
        let mut after_circuit = false;
        let mut wrong_target = false;
        for p in a.iter() {
            match p {
                Protocol::P2pCircuit => after_circuit = true,
                Protocol::P2p(id) if after_circuit && id != *peer => wrong_target = true,
                _ => {}
            }
        }
        if wrong_target {
            continue;
        }
        if let Some(relay) = circuit_relay(a) {
            if !trusted.contains_peer(&relay) {
                continue;
            }
            let id = Protocol::P2p(relay);
            let known: Vec<Multiaddr> = relays.iter().filter(|r| r.iter().any(|p| p == id)).cloned().collect();
            if known.is_empty() {
                if let Some(ma) = crate::relay::safe_injectable_circuit_addr(&a.to_string(), peer, trusted) {
                    push(ma, &mut out);
                }
            } else {
                for c in relay_circuit_addrs(&known, *peer, ipv6_capable) {
                    push(c, &mut out);
                }
            }
            continue;
        }
        let global = match a.iter().next() {
            Some(Protocol::Ip4(ip)) => !is_non_global_ip(ip.into()),
            Some(Protocol::Ip6(ip)) => ipv6_capable && !is_non_global_ip(ip.into()),
            _ => false,
        };
        let names_other = a.iter().any(|p| matches!(p, Protocol::P2p(id) if id != *peer));
        if global && !names_other {
            push(a.clone(), &mut out);
        }
    }
    out.truncate(crate::address_book::MAX_ADDRS_PER_PEER);
    out
}

pub(super) fn enroll_send(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    addrs: Vec<Multiaddr>,
    wire: crate::swarm_enroll::EnrollWire,
    reply: oneshot::Sender<Result<crate::swarm_enroll::EnrollReply, String>>,
) {
    for a in addrs {
        swarm.add_peer_address(peer, a);
    }
    let id = swarm.behaviour_mut().swarm_req.send_request(&peer, SwarmRequest::Enroll { wire });
    state.swarm_net.requests.insert(id, Req::Enroll(reply));
}

pub(super) fn enroll_respond(swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState, token: u64, reply: crate::swarm_enroll::EnrollReply) {
    if let Some((ch, _)) = state.swarm_net.enroll_channels.remove(&token) {
        let _ = swarm.behaviour_mut().swarm_req.send_response(ch, SwarmReply { enroll: Some(reply), ..SwarmReply::ok() });
    }
}

/// An inbound enrollment message: queued for the agent, or refused here.
fn enroll_arrived(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    wire: crate::swarm_enroll::EnrollWire,
    channel: request_response::ResponseChannel<SwarmReply>,
) {
    use crate::swarm_enroll::InboundEnroll;
    let Some(inbox) = state.swarm_net.enroll_inbox.clone() else {
        let _ = swarm.behaviour_mut().swarm_req.send_response(channel, SwarmReply::not_here("this node takes no swarm enrollments"));
        return;
    };
    // Answers the agent never gave (its reply lost) don't hold a place for good.
    state.swarm_net.enroll_channels.retain(|_, (_, at)| at.elapsed() < ENROLL_ANSWER_WITHIN);
    if !state.swarm_net.enroll_rate.take(peer, std::time::Instant::now()) || state.swarm_net.enroll_channels.len() >= MAX_ENROLL_WAITING {
        let _ = swarm.behaviour_mut().swarm_req.send_response(channel, SwarmReply::later("busy", 5));
        return;
    }
    let mut q = inbox.queue.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() >= MAX_ENROLL_WAITING {
        // The agent isn't taking them (its handler gone): refuse rather than queue without end.
        drop(q);
        let _ = swarm.behaviour_mut().swarm_req.send_response(channel, SwarmReply::later("busy", 30));
        return;
    }
    state.swarm_net.enroll_seq += 1;
    let token = state.swarm_net.enroll_seq;
    state.swarm_net.enroll_channels.insert(token, (channel, std::time::Instant::now()));
    q.push_back(InboundEnroll { token, peer: peer.to_string(), wire });
    inbox.ready.notify_one();
}

/// The protocol's events.
pub(super) fn event(event: request_response::Event<SwarmRequest, SwarmReply>, swarm: &mut libp2p::Swarm<OpenHydraBehaviour>, state: &mut LoopState) {
    match event {
        request_response::Event::Message { peer, message } => match message {
            request_response::Message::Request { request, channel, .. } => match request {
                SwarmRequest::Get { tags, uploaders, after } => {
                    // A member asking for its swarm's blobs (no bootstrap had them). Sealed, so only
                    // the swarm can read them; within a rate. Relayed askers too: members behind NAT
                    // are the case this exists for.
                    let reply = if state.swarm_net.answer_rate.take(peer, std::time::Instant::now()) {
                        let now = now_unix_ms();
                        state.swarm_net.cache.expire(now);
                        let (blobs, next) = state.swarm_net.cache.get(&tags, &uploaders, after.as_ref(), now);
                        SwarmReply { blobs, next, ..SwarmReply::ok() }
                    } else {
                        SwarmReply::later("rate", 2)
                    };
                    let _ = swarm.behaviour_mut().swarm_req.send_response(channel, reply);
                }
                SwarmRequest::Enroll { wire } => enroll_arrived(swarm, state, peer, wire, channel),
                SwarmRequest::Put { .. } | SwarmRequest::Sync { .. } => {
                    let _ = swarm.behaviour_mut().swarm_req.send_response(channel, SwarmReply::not_here("only bootstraps keep swarm blobs"));
                }
            },
            request_response::Message::Response { request_id, response } => response_arrived(swarm, state, peer, request_id, Some(response), None),
        },
        request_response::Event::OutboundFailure { peer, request_id, error, .. } => {
            debug!(%peer, %error, "swarm: request failed");
            response_arrived(swarm, state, peer, request_id, None, Some(error));
        }
        request_response::Event::InboundFailure { .. } | request_response::Event::ResponseSent { .. } => {}
    }
}

fn response_arrived(
    swarm: &mut libp2p::Swarm<OpenHydraBehaviour>,
    state: &mut LoopState,
    peer: PeerId,
    request_id: request_response::OutboundRequestId,
    response: Option<SwarmReply>,
    error: Option<request_response::OutboundFailure>,
) {
    let now = std::time::Instant::now();
    let Some(req) = state.swarm_net.requests.remove(&request_id) else { return };
    match &error {
        Some(request_response::OutboundFailure::UnsupportedProtocols) => {
            state.swarm_net.unsupported.insert(peer, now + UNSUPPORTED_FOR);
        }
        Some(_) => state.swarm_net.failed(peer, now),
        None => {}
    }
    match req {
        Req::Put { op, peer: to } => {
            put_done(swarm, state, to);
            let verdict = match response {
                Some(r) if r.status == SwarmStatus::Ok => {
                    state.swarm_net.succeeded(&to);
                    Some("ok".to_string())
                }
                Some(r) if r.status == SwarmStatus::Refused => {
                    if let Some(s) = r.retry_after_s {
                        state.swarm_net.later(to, s, now);
                        None // try the next bootstrap
                    } else if r.message.starts_with("full") {
                        None // this one is full: the next may not be
                    } else {
                        Some(r.message) // stale, malformed: the same anywhere
                    }
                }
                _ => None,
            };
            match verdict {
                Some(v) => {
                    if let Some(p) = state.swarm_net.puts.remove(&op) {
                        let _ = p.reply.send(Ok(v));
                    }
                }
                None => try_put(swarm, state, op),
            }
        }
        Req::Get { op, peer: from, pages } => {
            if let Some(r) = &response {
                if r.status == SwarmStatus::Ok {
                    state.swarm_net.succeeded(&from);
                } else if let Some(s) = r.retry_after_s {
                    state.swarm_net.later(from, s, now);
                }
            }
            get_answered(swarm, state, op, from, pages, response);
        }
        Req::Enroll(reply) => {
            let r = match (response, error) {
                // The owner's node asks us to come back later (busy, a rate): not a refusal.
                (Some(r), _) if r.enroll.is_none() && r.retry_after_s.is_some() => {
                    Ok(crate::swarm_enroll::EnrollReply::busy(r.message, r.retry_after_s.unwrap_or(5)))
                }
                (Some(r), _) => r.enroll.ok_or_else(|| if r.message.is_empty() { format!("{peer} doesn't take swarm enrollments") } else { r.message }),
                (None, Some(request_response::OutboundFailure::UnsupportedProtocols)) => {
                    Err(format!("the swarm owner's node {peer} runs an OpenHydra that can't take online enrollment; ask the owner to update"))
                }
                (None, e) => Err(format!("couldn't reach the swarm owner's node {peer}: {}", e.map(|e| e.to_string()).unwrap_or_default())),
            };
            let _ = reply.send(r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review 7 Dec (C2): a locator's addresses are kept until its end, an hour at most, an hour
    /// when the caller gave none.
    #[test]
    fn a_locators_addresses_are_kept_until_it_ends() {
        let t0 = std::time::Instant::now();
        let now_ms = 1_800_000_000_000;
        let max = std::time::Duration::from_millis(crate::swarm_blob::PROVIDER_LOCATOR_MAX_LIFE_MS);
        assert_eq!(locator_until(None, now_ms, t0), t0 + max);
        assert_eq!(locator_until(Some(now_ms + 600_000), now_ms, t0), t0 + std::time::Duration::from_secs(600));
        assert_eq!(locator_until(Some(now_ms + 24 * 3600 * 1000), now_ms, t0), t0 + max, "never past the longest life");
        assert_eq!(locator_until(Some(now_ms - 1), now_ms, t0), t0, "ended already");
    }

    /// Phase 3 (7 Dec 2026): a provider locator's addresses are dialled only through relays this
    /// node trusts (rebuilt on the addresses it knows them at), on global IPs, never naming another
    /// peer.
    #[test]
    fn a_provider_locators_addresses_are_held_to_trusted_relays_and_global_ips() {
        let relay: PeerId = "12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb".parse().unwrap();
        let stranger = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id();
        let provider = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id();
        let other = libp2p::identity::Keypair::generate_ed25519().public().to_peer_id();
        let relays: Vec<Multiaddr> = vec![format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}").parse().unwrap()];
        let mut trusted = crate::relay::TrustedRelays::default();
        for r in &relays {
            trusted.add(r);
        }
        let m = |s: String| -> Multiaddr { s.parse().unwrap() };
        let given = vec![
            // Through the trusted relay at an address we don't know it at: rebuilt on ours.
            m(format!("/ip4/198.51.100.9/tcp/4001/p2p/{relay}/p2p-circuit")),
            // Through a relay we don't trust: dropped.
            m(format!("/ip4/203.0.113.5/tcp/4001/p2p/{stranger}/p2p-circuit")),
            // A circuit to someone else: dropped.
            m(format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{other}")),
            // Direct: global kept, LAN, loopback and DNS dropped, IPv6 only with IPv6.
            m("/ip4/1.2.3.7/udp/4001/quic-v1".into()),
            m("/ip4/192.168.1.20/tcp/4001".into()),
            m("/ip4/127.0.0.1/tcp/4001".into()),
            m("/dns4/example.com/tcp/4001".into()),
            m("/ip6/2a01:4f8::7/udp/4001/quic-v1".into()),
            m(format!("/ip4/1.2.3.8/tcp/4001/p2p/{other}")),
            // Review 7 Dec (C1): multicast, reserved, benchmark and documentation addresses dropped.
            m("/ip4/224.0.0.251/udp/5353/quic-v1".into()),
            m("/ip4/239.255.255.250/udp/1900/quic-v1".into()),
            m("/ip4/255.255.255.255/udp/4001/quic-v1".into()),
            m("/ip4/240.0.0.1/udp/4001/quic-v1".into()),
            m("/ip4/0.0.0.1/tcp/4001".into()),
            m("/ip4/198.18.0.1/tcp/4001".into()),
            m("/ip4/192.0.0.9/tcp/4001".into()),
            m("/ip4/203.0.113.7/udp/4001/quic-v1".into()),
            m("/ip6/ff02::fb/udp/5353/quic-v1".into()),
            m("/ip6/2001:db8::7/udp/4001/quic-v1".into()),
            m("/ip6/64:ff9b::e000:fb/udp/5353/quic-v1".into()),
            m("/ip6/2002:e000:fb::1/udp/5353/quic-v1".into()),
        ];
        let got = locator_dial_addrs(&provider, &given, &relays, &trusted, false);
        assert_eq!(
            got,
            vec![m(format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit/p2p/{provider}")), m("/ip4/1.2.3.7/udp/4001/quic-v1".into())]
        );
        let with_v6 = locator_dial_addrs(&provider, &given, &relays, &trusted, true);
        assert!(with_v6.contains(&m("/ip6/2a01:4f8::7/udp/4001/quic-v1".into())));
        assert_eq!(with_v6.len(), 3, "only the global IPv6 one added: {with_v6:?}");
        // A trusted relay we know no address for: the given circuit only if it is one that relay is
        // known at.
        let mut by_id = crate::relay::TrustedRelays::default();
        by_id.add_for(relay, m("/ip4/45.79.190.172/tcp/4001".into()));
        let only = locator_dial_addrs(&provider, &[m(format!("/ip4/45.79.190.172/tcp/4001/p2p/{relay}/p2p-circuit"))], &[], &by_id, false);
        assert_eq!(only.len(), 1);
        assert!(locator_dial_addrs(&provider, &[m(format!("/ip4/198.51.100.9/tcp/4001/p2p/{relay}/p2p-circuit"))], &[], &by_id, false).is_empty());
        // Never more than the address book keeps.
        let many: Vec<Multiaddr> = (1..=16).map(|i| m(format!("/ip4/1.2.3.{i}/tcp/4001"))).collect();
        assert_eq!(locator_dial_addrs(&provider, &many, &relays, &trusted, false).len(), crate::address_book::MAX_ADDRS_PER_PEER);
    }
}
