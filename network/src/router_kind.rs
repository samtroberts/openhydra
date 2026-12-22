// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The kind of router this device is behind, measured from what bootstraps see (hole-punch plan,
//! work item E, phase 3, 20 Dec 2026; design in `docs/plans-2026-12-20/hole-punch/PHASE3-E-BUILD-LOG.md`).
//!
//! A **measurement**: two or more bootstrap servers, at different IPs, report at the same moment the
//! outside address of this device's LISTENING socket, per transport on IPv4 (TCP; UDP = QUIC), on
//! connections that are open together. Same port everywhere: "one port for every destination"
//! (`same_port`). Every server a different port: "one port per destination" (`per_destination`).
//! Some agree and some differ, or every server a different port but one of them the inside port
//! itself (a port-preserving router with another device's clash at one destination): `mixed`;
//! different outside IPs: `multiple_ips` (neither confirms anything). With [`TCP_CLASH_OBSERVERS`] or more bootstraps configured, a TCP `per_destination`
//! needs that many servers: a port-preserving router gives a second device behind it that uses the
//! same inside port another outside port towards the one bootstrap the first device holds only.
//!
//! Every measurement compares reports MADE within [`REPORT_SPREAD_MS`] of one another (one per server,
//! after the last network change; the owner's freshness rule).
//!
//! A **verdict** is confirmed by two agreeing measurements (the owner's formal criterion): the same
//! result, at least [`MIN_GAP_MS`] apart, the second resting on reports from ALL its servers made
//! after the first. Only a
//! confirmed verdict acts (work item C's stop, the release of its pauses, the outcome line's reasons).
//! Reopened at once by a measurement that disagrees; dropped on a network change, when the last real
//! IPv4 listen address goes, and after [`EXPIRE_MS`] without a fresh agreeing measurement.
//!
//! Reports come from the verified address book ([`crate::own_addrs::OwnAddrBook::bootstrap_reports`]),
//! which knows each connection's socket exactly. Pure: time (ms on the punch clock) passed in.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::net::IpAddr;

use libp2p::swarm::ConnectionId;
use libp2p::{Multiaddr, PeerId};
use serde::{Deserialize, Serialize};

use crate::own_addrs::{Family, Transport};

/// The least time between two measurements that confirm each other (the lead's provisional figure
/// for the owner, 20 Dec 2026: 60 s; one constant so it can change).
pub const MIN_GAP_MS: u64 = 60_000;
/// The owner's freshness rule (20 Dec 2026): the reports a measurement compares, one per server, were
/// each MADE (identify answered, on B's dial, a companion or any connection) within this long of one
/// another, and after this device's last network change. Connections merely open at the same moment
/// are not enough: a report can be 600 s old on an open connection, and a mapping can rebind meanwhile.
pub const REPORT_SPREAD_MS: u64 = 10_000;
/// A verdict with no fresh agreeing measurement for this long is dropped.
pub const EXPIRE_MS: u64 = 24 * 3_600_000;
/// With this many bootstraps (or more) configured, a TCP per-destination measurement needs this many
/// servers.
pub const TCP_CLASH_OBSERVERS: usize = 3;
/// Companion dials (a second observation dial beside work item B's, to another bootstrap) per epoch
/// while the UDP verdict is not confirmed, and once it is.
pub const COMPANIONS_UNCONFIRMED: u32 = 2;
pub const COMPANIONS_CONFIRMED: u32 = 1;
/// Measurements kept per transport (the last two decide).
const KEEP: usize = 4;

/// A confirmed verdict (or none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mapping {
    SamePort,
    PerDestination,
    #[default]
    Unknown,
}

impl Mapping {
    pub fn as_str(self) -> &'static str {
        match self {
            Mapping::SamePort => "same_port",
            Mapping::PerDestination => "per_destination",
            Mapping::Unknown => "unknown",
        }
    }
}

/// What one measurement found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Found {
    SamePort,
    PerDestination,
    Mixed,
    MultipleIps,
}

impl Found {
    fn mapping(self) -> Mapping {
        match self {
            Found::SamePort => Mapping::SamePort,
            Found::PerDestination => Mapping::PerDestination,
            _ => Mapping::Unknown,
        }
    }
}

/// Who reported: a server's IP; on loopback (several test servers on one host, no NAT there, no
/// third party) its peer id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ObserverKey {
    Ip(IpAddr),
    Peer(PeerId),
}

impl ObserverKey {
    pub fn of(server: PeerId, ip: Option<IpAddr>) -> Option<ObserverKey> {
        match ip {
            Some(ip) if ip.is_loopback() => Some(ObserverKey::Peer(server)),
            Some(ip) => Some(ObserverKey::Ip(ip)),
            None => None,
        }
    }
}

/// One bootstrap's report of this device's listening socket, on a connection that is open now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    pub conn: ConnectionId,
    pub observer: ObserverKey,
    pub transport: Transport,
    pub family: Family,
    pub local_port: u16,
    pub ip: IpAddr,
    pub port: u16,
    /// When it was last refreshed (an identify answer).
    pub at_ms: u64,
    /// The address is one of this device's own listen addresses (no NAT between).
    pub ours: bool,
}

#[derive(Debug, Clone)]
struct Measurement {
    found: Found,
    servers: usize,
    port_kept: bool,
    conns: BTreeSet<ConnectionId>,
    newest_report_ms: u64,
    oldest_report_ms: u64,
    at_ms: u64,
}

#[derive(Debug, Clone, Default)]
struct Side {
    measurements: VecDeque<Measurement>,
    verdict: Mapping,
    /// The fewest servers of the two measurements behind the verdict.
    verdict_servers: usize,
    /// Agreeing measurements behind the verdict.
    agreeing: u32,
    fresh_ms: Option<u64>,
}

impl Side {
    fn last(&self) -> Option<&Measurement> {
        self.measurements.back()
    }
}

/// A change of the confirmed verdicts, for the line and work item C's release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Change {
    pub udp: Mapping,
    pub tcp: Mapping,
    pub why: &'static str,
}

/// The confirmed verdicts at a moment (what acts on them reads these).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Facts {
    pub udp: Mapping,
    pub tcp: Mapping,
}

/// One transport's part of the status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SideStatus {
    /// Agreeing measurements behind the verdict (2 or more when confirmed).
    pub measurements: u32,
    /// One measurement so far, not acted on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<Mapping>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<LastStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub port_kept: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked_s_ago: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastStatus {
    pub result: Found,
    pub servers: u32,
    pub port_kept: bool,
    pub age_s: u32,
}

/// Whether work item E runs: its switch, the kill switch, and the address book (it reads the book).
pub fn enabled(c: &crate::punch::PunchConfig) -> bool {
    c.router_probe && c.address_book && !c.legacy
}

/// The router kind of one node.
#[derive(Debug, Default)]
pub struct RouterKind {
    udp: Side,
    tcp: Side,
    ipv6: Option<&'static str>,
    companions_epoch: u32,
    /// The last network change (reports made before it never count).
    since_ms: u64,
    /// An epoch after the first (a re-measure): a confirmed UDP verdict gets its refresh.
    epochs: u32,
    verdict_changes: u32,
}

fn secs(ms: u64) -> u32 {
    u32::try_from(ms / 1000).unwrap_or(u32::MAX)
}

impl RouterKind {
    pub fn new() -> RouterKind {
        RouterKind::default()
    }

    fn side(&mut self, t: Transport) -> &mut Side {
        match t {
            Transport::Quic => &mut self.udp,
            Transport::Tcp => &mut self.tcp,
        }
    }

    pub fn facts(&self) -> Facts {
        Facts { udp: self.udp.verdict, tcp: self.tcp.verdict }
    }

    /// New reports (a bootstrap's identify answer was filed): measure each IPv4 transport, and the
    /// IPv6 check. `configured`: how many bootstraps this node is configured with (the TCP clash rule).
    pub fn feed(&mut self, reports: &[Report], configured: usize, now: u64) -> Option<Change> {
        let before = self.facts();
        if let Some(v6) = reports.iter().filter(|r| r.family == Family::V6).max_by_key(|r| r.at_ms) {
            self.ipv6 = Some(if v6.ours { "no_nat" } else { "nat66" });
        }
        for t in [Transport::Tcp, Transport::Quic] {
            if let Some(m) = measure(reports, t, configured, self.since_ms, now) {
                self.take(t, m, now);
            }
        }
        self.changed(before, "measured")
    }

    fn take(&mut self, t: Transport, m: Measurement, now: u64) {
        let s = self.side(t);
        let Some(last) = s.last().cloned() else {
            s.measurements.push_back(m);
            return;
        };
        if m.newest_report_ms <= last.at_ms && m.conns == last.conns {
            // The same records read again: nothing new.
            return;
        }
        if m.found != last.found {
            // (Its reports are fresh and close together, as every measurement's are.)
            // A disagreeing measurement: it is the latest; a confirmed verdict it contradicts reopens.
            s.measurements.push_back(m.clone());
            if s.verdict != Mapping::Unknown && m.found.mapping() != s.verdict {
                s.verdict = Mapping::Unknown;
                s.agreeing = 0;
                s.verdict_servers = 0;
            }
        } else if m.oldest_report_ms > last.at_ms && now.saturating_sub(last.at_ms) >= MIN_GAP_MS {
            // A second measurement that agrees, on reports from all its servers made after the first.
            s.measurements.push_back(m.clone());
            let v = m.found.mapping();
            if v != Mapping::Unknown {
                if s.verdict == v {
                    s.agreeing += 1;
                    s.verdict_servers = s.verdict_servers.min(m.servers);
                } else {
                    s.verdict = v;
                    s.agreeing = 2;
                    s.verdict_servers = last.servers.min(m.servers);
                }
                s.fresh_ms = Some(now);
            }
        } else if let Some(l) = s.measurements.back_mut() {
            // The same result again, too soon to count twice: the first keeps its time; it may have
            // more servers now.
            l.servers = l.servers.max(m.servers);
            if s.verdict == m.found.mapping() && s.verdict != Mapping::Unknown {
                s.fresh_ms = Some(now);
            }
        }
        while s.measurements.len() > KEEP {
            s.measurements.pop_front();
        }
    }

    fn changed(&mut self, before: Facts, why: &'static str) -> Option<Change> {
        let after = self.facts();
        (after != before).then(|| {
            self.verdict_changes += 1;
            Change { udp: after.udp, tcp: after.tcp, why: if after.udp == Mapping::Unknown && after.tcp == Mapping::Unknown { why } else if why == "measured" { "confirmed" } else { why } }
        })
        .map(|mut c| {
            if why == "measured" && (before.udp != Mapping::Unknown && after.udp == Mapping::Unknown || before.tcp != Mapping::Unknown && after.tcp == Mapping::Unknown) {
                c.why = "reopened";
            }
            c
        })
    }

    /// A network change: everything measured again from scratch, from reports made from now on.
    pub fn network_change(&mut self, now: u64) -> Option<Change> {
        let before = self.facts();
        let changes = self.verdict_changes;
        *self = RouterKind { verdict_changes: changes, since_ms: now, ..RouterKind::default() };
        self.changed(before, "network_change")
    }

    /// The last real IPv4 listen address went: the verdicts go.
    pub fn listen_lost_v4(&mut self, now: u64) -> Option<Change> {
        let before = self.facts();
        self.since_ms = now;
        self.udp = Side::default();
        self.tcp = Side::default();
        self.changed(before, "listen_lost")
    }

    /// Move every time held by `delta` ms (a test replaced the punch clock; the address book's
    /// times moved the same way).
    pub fn shift_time(&mut self, delta: i64) {
        let sh = |t: &mut u64| *t = (*t as i128 + delta as i128).max(0) as u64;
        for s in [&mut self.udp, &mut self.tcp] {
            for m in s.measurements.iter_mut() {
                sh(&mut m.at_ms);
                sh(&mut m.newest_report_ms);
                sh(&mut m.oldest_report_ms);
            }
            if let Some(f) = s.fresh_ms.as_mut() {
                sh(f);
            }
        }
        sh(&mut self.since_ms);
    }

    /// A new epoch (Phase 3's re-measure): one companion is allowed again.
    pub fn new_epoch(&mut self) {
        self.epochs += 1;
        self.companions_epoch = 0;
    }

    /// The 24 h expiry.
    pub fn tick(&mut self, now: u64) -> Option<Change> {
        let before = self.facts();
        for s in [&mut self.udp, &mut self.tcp] {
            if s.verdict != Mapping::Unknown && s.fresh_ms.is_some_and(|f| now.saturating_sub(f) > EXPIRE_MS) {
                s.verdict = Mapping::Unknown;
                s.agreeing = 0;
                s.verdict_servers = 0;
            }
        }
        self.changed(before, "expired")
    }

    /// Whether work item B's observation dial should get a companion now (a second server's view of
    /// the listening UDP socket): until the UDP verdict is confirmed at most [`COMPANIONS_UNCONFIRMED`]
    /// per epoch, then [`COMPANIONS_CONFIRMED`] per later epoch; never within [`MIN_GAP_MS`] of the
    /// last UDP measurement.
    pub fn wants_udp_pair(&self, now: u64) -> bool {
        let confirmed = self.udp.verdict != Mapping::Unknown;
        let budget = if confirmed {
            if self.epochs == 0 {
                0
            } else {
                COMPANIONS_CONFIRMED
            }
        } else {
            COMPANIONS_UNCONFIRMED
        };
        self.companions_epoch < budget && self.udp.last().is_none_or(|m| now.saturating_sub(m.at_ms) >= MIN_GAP_MS)
    }

    pub fn companion_started(&mut self) {
        self.companions_epoch += 1;
    }

    pub fn companions_this_epoch(&self) -> u32 {
        self.companions_epoch
    }

    /// The `router` part of the status.
    pub fn status(&self, now: u64) -> crate::punch::RouterKind {
        let side = |s: &Side| SideStatus {
            measurements: s.agreeing,
            pending: match (s.verdict, s.last()) {
                (Mapping::Unknown, Some(m)) if m.found.mapping() != Mapping::Unknown => Some(m.found.mapping()),
                _ => None,
            },
            last: s.last().map(|m| LastStatus { result: m.found, servers: m.servers as u32, port_kept: m.port_kept, age_s: secs(now.saturating_sub(m.at_ms)) }),
            port_kept: s.last().map(|m| m.port_kept),
            checked_s_ago: s.last().map(|m| secs(now.saturating_sub(m.at_ms))),
        };
        let servers = [&self.udp, &self.tcp].iter().filter(|s| s.verdict != Mapping::Unknown).map(|s| s.verdict_servers).min().unwrap_or(0);
        crate::punch::RouterKind {
            udp_mapping: self.udp.verdict.as_str().into(),
            tcp_mapping: self.tcp.verdict.as_str().into(),
            servers: servers as u32,
            udp: Some(side(&self.udp)),
            tcp: Some(side(&self.tcp)),
            ipv6: Some(self.ipv6.unwrap_or("unknown").into()),
            companions: Some(self.companions_epoch),
            verdict_changes: Some(self.verdict_changes),
        }
    }
}

/// One measurement of transport `t` from the reports, if two or more servers' views can be compared.
fn measure(reports: &[Report], t: Transport, configured: usize, since_ms: u64, now: u64) -> Option<Measurement> {
    // The newest report per server, made after the last network change.
    let mut per: HashMap<ObserverKey, &Report> = HashMap::new();
    for r in reports.iter().filter(|r| r.transport == t && r.family == Family::V4 && r.at_ms >= since_ms) {
        match per.get(&r.observer) {
            Some(o) if o.at_ms >= r.at_ms => {}
            _ => {
                per.insert(r.observer, r);
            }
        }
    }
    // Only reports made within REPORT_SPREAD_MS of the newest one (the owner's freshness rule).
    let newest = per.values().map(|r| r.at_ms).max()?;
    let rs: Vec<&Report> = per.into_values().filter(|r| newest.saturating_sub(r.at_ms) <= REPORT_SPREAD_MS).collect();
    if rs.len() < 2 {
        return None;
    }
    let ips: HashSet<IpAddr> = rs.iter().map(|r| r.ip).collect();
    let ports: HashSet<u16> = rs.iter().map(|r| r.port).collect();
    let found = if ips.len() > 1 {
        Found::MultipleIps
    } else if ports.len() == 1 {
        Found::SamePort
    } else if ports.len() == rs.len() && rs.iter().any(|r| r.port == r.local_port) {
        // One server saw the inside port itself: a port-preserving router whose mapping for one
        // destination was taken by another device on the same inside port (a "clash"), not a router
        // that picks a port per destination (those pick at random, K2/K3).
        Found::Mixed
    } else if ports.len() == rs.len() {
        if t == Transport::Tcp && configured >= TCP_CLASH_OBSERVERS && rs.len() < TCP_CLASH_OBSERVERS {
            // Two servers disagreeing could be another device's clash at one of them: wait for more.
            return None;
        }
        Found::PerDestination
    } else {
        Found::Mixed
    };
    Some(Measurement {
        found,
        servers: rs.len(),
        port_kept: rs.iter().all(|r| r.port == r.local_port),
        conns: rs.iter().map(|r| r.conn).collect(),
        newest_report_ms: newest,
        oldest_report_ms: rs.iter().map(|r| r.at_ms).min().unwrap_or(0),
        at_ms: now,
    })
}

// ── What acts on a verdict ──────────────────────────────────────────────────────────────────────

/// The IPv4 transports and whether IPv6 is in a list of offered addresses.
fn kinds(addrs: &[Multiaddr]) -> (HashSet<Transport>, bool) {
    let mut v4 = HashSet::new();
    let mut v6 = false;
    for a in addrs {
        if let Some(p) = crate::own_addrs::parse(a) {
            match p.family {
                Family::V4 => {
                    v4.insert(p.transport);
                }
                Family::V6 => v6 = true,
            }
        }
    }
    (v4, v6)
}

/// "This device's router gives each destination its own port, so a direct path can't form" for a
/// punch with these offers: neither side offered IPv6, and every IPv4 transport both sides offered
/// (at least one) is confirmed per destination here.
pub fn own_router_blocks(f: Facts, offered_here: &[Multiaddr], offered_by_peer: &[Multiaddr]) -> bool {
    let (here, v6_here) = kinds(offered_here);
    let (there, v6_there) = kinds(offered_by_peer);
    if v6_here || v6_there {
        return false;
    }
    let both: Vec<Transport> = here.intersection(&there).copied().collect();
    let of = |t: Transport| match t {
        Transport::Quic => f.udp,
        Transport::Tcp => f.tcp,
    };
    !both.is_empty() && both.iter().all(|t| of(*t) == Mapping::PerDestination)
}

/// Work item C stops trying a peer for 30 min after a failed round when no direct path can form from
/// this router: [`own_router_blocks`] for the round's offers, or both UDP and TCP confirmed per
/// destination (with no IPv6 offered by either side).
pub fn cannot_form(f: Facts, offered_here: &[Multiaddr], offered_by_peer: &[Multiaddr]) -> bool {
    let v6 = kinds(offered_here).1 || kinds(offered_by_peer).1;
    own_router_blocks(f, offered_here, offered_by_peer) || (!v6 && f.udp == Mapping::PerDestination && f.tcp == Mapping::PerDestination)
}

/// "The peer's router seems to give each destination its own port" (an inference, nothing acts on
/// it): for every IPv4 transport the peer offered, at least two of its addresses share an IP with
/// different ports, and it offered no IPv6.
pub fn peer_router_seems_strict(offered_by_peer: &[Multiaddr]) -> bool {
    let mut by: HashMap<(Transport, IpAddr), HashSet<u16>> = HashMap::new();
    let mut transports: HashSet<Transport> = HashSet::new();
    for a in offered_by_peer {
        let Some(p) = crate::own_addrs::parse(a) else { continue };
        if p.family == Family::V6 {
            return false;
        }
        transports.insert(p.transport);
        by.entry((p.transport, p.ip)).or_default().insert(p.port);
    }
    !transports.is_empty() && transports.iter().all(|t| by.iter().any(|((tt, _), ports)| tt == t && ports.len() >= 2))
}

/// The verdict line (INFO under `openhydra_network::punch`, kept by the app's quiet filter).
pub fn verdict_line(c: &Change, rk: &RouterKind) -> String {
    format!(
        "router kind udp={} tcp={} servers={} measurements={}/{} why={}",
        c.udp.as_str(),
        c.tcp.as_str(),
        [&rk.udp, &rk.tcp].iter().filter(|s| s.verdict != Mapping::Unknown).map(|s| s.verdict_servers).min().unwrap_or(0),
        rk.udp.agreeing,
        rk.tcp.agreeing,
        c.why
    )
}

#[cfg(test)]
mod tests;
