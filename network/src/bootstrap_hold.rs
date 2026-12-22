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

//! Phase 3 of the bootstrap scaling plan: each node holds one bootstrap, the nearest.
//!
//! Until now every node held a connection to every bootstrap, so each bootstrap carried the whole
//! network and adding bootstraps added no capacity. Now:
//!
//! - At start (and after a network change) the node dials every bootstrap at once, as before; the
//!   first to connect is the nearest, and becomes its **home**. The order they connected in is the
//!   ranking its fallbacks follow.
//! - The home it used last time is remembered beside its identity ([`load_home`]). If that one is
//!   still about as near as the winner of the race, it stays home, so nodes don't flap between
//!   bootstraps that are about as near.
//! - [`EXTRA_HOLD`] after a connection to another bootstrap came up, the node closes it unless it is
//!   needed: a relay reservation on it (a sharing node keeps [`crate::relay`]'s two nearest), a
//!   relayed connection through it (a consumer reaching a provider behind that bootstrap's relay), a
//!   registry query or catalogue pull to it. Brief connections to other bootstraps (Kademlia,
//!   relaying) are allowed; held ones aren't.
//! - When the home is lost, the node moves to the next in the ranking after a short random delay
//!   ([`FAILOVER_JITTER`]), so a dead bootstrap's users don't all arrive at the next at once. A home
//!   that closed the connection soon after it came up ([`REFUSED_WITHIN`]) is taken to be full and
//!   passed over for [`FULL_AVOID`]; one that couldn't be dialled, for [`DIAL_FAIL_AVOID`].
//!
//! - **Spreading** (7 Dec 2026): with the signed bootstrap list's regions
//!   ([`crate::bootstrap_list`]), the race decides the node's region, and within it the node takes
//!   the bootstrap its own peer id hashes to ([`crate::bootstrap_list::rendezvous_pick`]); whether a
//!   region-mate is clearly nearer is judged from ping round trips once the first pings are in
//!   ([`BootstrapHold::remeasured`], read [`REMEASURE_SETTLE`] after the race), as the re-measure
//!   judges it. Without it a region's users all took whichever of its bootstraps was a few
//!   milliseconds nearer.
//! - **Re-measure** (7 Dec 2026): the race used to run only at start-up and on a network change, so
//!   a node that failed over stayed on the stand-in until its next restart, and one that never moved
//!   networks never noticed a nearer bootstrap. Now, every [`REMEASURE_EVERY`] or so, it briefly
//!   dials the others, compares ping round trips ([`BootstrapHold::remeasured`]) and moves only for
//!   a clear gain, or back to its own pick in the region (so the users of a bootstrap that was down
//!   return to it): never between two about as near.
//!
//! Only with two or more bootstraps: with one there is nothing to choose.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use libp2p::PeerId;

/// How long after a connection to a bootstrap other than the home came up it is closed, unless
/// needed: long enough for the start-up race to settle and for a Kademlia query step through it.
pub const EXTRA_HOLD: Duration = Duration::from_secs(20);
/// A home that closed our connection within this long of it coming up refused us: the bootstrap
/// sheds new users when it is over its soft limit, after a short grace (bootstrap `--shed-grace-secs`).
pub const REFUSED_WITHIN: Duration = Duration::from_secs(15);
/// How long a bootstrap that refused us (full) is passed over.
pub const FULL_AVOID: Duration = Duration::from_secs(600);
/// How long a bootstrap we couldn't dial is passed over.
pub const DIAL_FAIL_AVOID: Duration = Duration::from_secs(60);
/// How long a home that went away is passed over, so the move goes to another one first (review
/// 1 Dec: it went back to the lost home, first in the ranking, and a host that died without a reset
/// held the move up for the dial's timeout). Shorter than [`DIAL_FAIL_AVOID`]: it may come back.
pub const LOST_AVOID: Duration = Duration::from_secs(30);
/// The most a move to the next bootstrap waits after the home is lost (spread over 0..this).
pub const FAILOVER_JITTER: Duration = Duration::from_secs(3);
/// A remembered home older than this is not preferred: the race alone decides.
pub const REMEMBER_FOR: Duration = Duration::from_secs(7 * 24 * 3600);
/// The remembered home stays home unless the race's winner connected at least this much faster
/// ([`clear_gain`]).
pub const GAIN_FACTOR: f64 = 1.3;
pub const GAIN_MIN: Duration = Duration::from_millis(20);

/// How long the home may have no connection, outside idle and with no dial to it under way, before
/// the node moves on ([`BootstrapHold::home_missing`]).
pub const HOME_MISSING_FOR: Duration = Duration::from_secs(3);

/// When every bootstrap is passed over and none is connected, the next try waits this long, doubling
/// to [`ALL_AVOIDED_WAIT_MAX`] (with jitter), and starts over once a home holds [`REFUSED_WITHIN`].
/// Without it a node whose network was down redialled every 250 ms (review 1 Dec).
pub const ALL_AVOIDED_WAIT_MIN: Duration = Duration::from_secs(2);
pub const ALL_AVOIDED_WAIT_MAX: Duration = Duration::from_secs(300);

/// The file beside the identity the home is remembered in.
pub const HOME_FILE: &str = "bootstrap_home";

/// The first re-measure comes this long after start-up or a network change (half of it to all of
/// it), the next ones every [`REMEASURE_EVERY`] (±20%): spread, so nodes started together don't all
/// dial every bootstrap at once.
pub const REMEASURE_FIRST: Duration = Duration::from_secs(30 * 60);
pub const REMEASURE_EVERY: Duration = Duration::from_secs(6 * 3600);
/// How long after a re-measure's dials the round trips are read: the first ping goes out as a
/// connection comes up. Shorter than [`EXTRA_HOLD`], so the connections are still open.
pub const REMEASURE_SETTLE: Duration = Duration::from_secs(12);

/// The node's choice of bootstrap.
#[derive(Debug, Default)]
pub struct BootstrapHold {
    /// Whether the rule applies (two or more bootstraps).
    pub enabled: bool,
    /// When the current race started (start-up, a network change), for each bootstrap's time to
    /// connect.
    epoch: Option<Instant>,
    /// The bootstraps in the order they first connected this epoch, with how long each took.
    rank: Vec<(PeerId, Duration)>,
    /// The home, and since when it is connected.
    home: Option<PeerId>,
    home_since: Option<Instant>,
    /// The home remembered from the last run (preferred while it is about as near).
    remembered: Option<PeerId>,
    /// Bootstraps passed over until then (full, or not dialled).
    avoid: HashMap<PeerId, Instant>,
    /// The home was lost: move to the next one at this time.
    pub failover_at: Option<Instant>,
    /// The bootstrap a failover dialled, while that dial is under way.
    pub moving_to: Option<PeerId>,
    /// The wait before the next try while every bootstrap is passed over (0: none yet).
    all_avoided_wait: Duration,
    /// The bootstraps passed over for being full (the rest of `avoid` couldn't be dialled).
    full: std::collections::HashSet<PeerId>,
    /// Bootstraps this rule dialled (a move, a sharing node's next relay), until the dial ends: a
    /// failed one is passed over (review 1 Dec: a provider redialled a dead one every 10 s).
    dialing: std::collections::HashSet<PeerId>,
    /// This node's peer id and each bootstrap's region (the signed list's), for spreading a region's
    /// nodes over its bootstraps ([`Self::set_spread`]). Empty: no spreading.
    me: Option<PeerId>,
    regions: HashMap<PeerId, String>,
}

/// What losing a bootstrap's last connection meant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lost {
    /// Not the home, or a close of our own: nothing to do.
    Nothing,
    /// The home went: move to the next one.
    Home,
    /// The home closed us soon after we connected: it is full; passed over, and move on.
    HomeFull,
}

impl BootstrapHold {
    pub fn new(enabled: bool, remembered: Option<PeerId>) -> Self {
        Self { enabled, remembered, ..Default::default() }
    }

    /// Spread a region's nodes over its bootstraps: `me` is this node, `regions` each configured
    /// bootstrap's region (from the signed list; one missing there belongs to no region).
    pub fn set_spread(&mut self, me: PeerId, regions: HashMap<PeerId, String>) {
        self.me = Some(me);
        self.regions = regions;
    }

    /// The bootstrap this node takes in `near`'s region: of the region's bootstraps not passed over
    /// now, the one its peer id hashes to. `None` without spreading, when `near` has no region, or
    /// when its region has no other bootstrap open (nothing to spread over).
    pub fn region_pick(&self, near: PeerId, now: Instant) -> Option<PeerId> {
        let me = self.me?;
        let region = self.regions.get(&near)?;
        let mut open: Vec<PeerId> = self.regions.iter().filter(|(b, r)| *r == region && !self.avoided(b, now)).map(|(b, _)| *b).collect();
        open.sort();
        if open.len() < 2 {
            return None;
        }
        crate::bootstrap_list::rendezvous_pick(&me, &open)
    }

    /// Whether `a` and `b` are in the same region.
    fn same_region(&self, a: PeerId, b: PeerId) -> bool {
        matches!((self.regions.get(&a), self.regions.get(&b)), (Some(x), Some(y)) if x == y)
    }

    /// A new race (start-up, a network change): the ranking is measured again, and the passes for
    /// bootstraps that couldn't be dialled, and the wait while every one was passed over, are
    /// dropped: on a new network they may answer (review 1 Dec). One that refused us as full stays
    /// passed over: it is still full.
    ///
    /// The bootstraps `still_connected` (a connection made on the network we're on now) keep their
    /// place in the ranking, and the home stays home if it is one of them: the redial goes only to
    /// the others, so a home already connected never joined the new race, and the node moved to
    /// whichever other one answered first, or held none at all (review 1 Dec; every node rebuilt
    /// once some 30 s after starting, as its interface addresses came up).
    pub fn start_epoch(&mut self, now: Instant, still_connected: &[PeerId]) {
        let full = &self.full;
        self.avoid.retain(|b, until| full.contains(b) && now < *until);
        self.full.retain(|b| self.avoid.contains_key(b));
        self.all_avoided_wait = Duration::ZERO;
        self.epoch = Some(now);
        self.rank.retain(|(b, _)| still_connected.contains(b));
        if !self.home.is_some_and(|h| still_connected.contains(&h)) {
            self.home = None;
            self.home_since = None;
        }
        // Still connected, never ranked (a race cut short): ranked now, after those that were.
        for b in still_connected {
            if !self.rank.iter().any(|(p, _)| p == b) {
                self.rank.push((*b, Duration::ZERO));
            }
        }
        if self.home.is_none() {
            self.home = self.rank.first().map(|(b, _)| *b);
            self.home_since = self.home.map(|_| now);
        }
        self.failover_at = None;
        self.moving_to = None;
        self.dialing.clear();
    }

    /// This rule dialled `b` (a move or a next relay): its failure passes it over.
    pub fn dialing(&mut self, b: PeerId) {
        if self.enabled {
            self.dialing.insert(b);
        }
    }

    pub fn home(&self) -> Option<PeerId> {
        self.home
    }

    /// The bootstraps in the order they connected this epoch.
    pub fn ranked(&self) -> Vec<PeerId> {
        self.rank.iter().map(|(p, _)| *p).collect()
    }

    /// Whether `b` is passed over now.
    pub fn avoided(&self, b: &PeerId, now: Instant) -> bool {
        self.avoid.get(b).is_some_and(|until| now < *until)
    }

    /// Bootstrap `b` connected at `now`. Returns true when it became the home.
    pub fn connected(&mut self, b: PeerId, now: Instant) -> bool {
        if !self.enabled {
            return false;
        }
        if !self.rank.iter().any(|(p, _)| *p == b) {
            let took = self.epoch.map_or(Duration::ZERO, |e| now.saturating_duration_since(e));
            self.rank.push((b, took));
        }
        self.dialing.remove(&b);
        // A bootstrap passed over (full, lost, not dialled) becomes home only when we chose it (the
        // move dialled it, every one being passed over): a chance connection to a full one (a
        // Kademlia dial, a pull) no longer makes it home again (review 1 Dec).
        let chosen = self.moving_to == Some(b);
        if chosen {
            self.moving_to = None;
        }
        let open = chosen || !self.avoided(&b, now);
        let becomes_home = open
            && match self.home {
                None => true,
                Some(h) if h == b => false,
                // Spreading: the home's region has bootstraps to spread over, so the one this node
                // hashes to takes over. Whether a region-mate is clearly nearer is decided from ping
                // round trips, as the re-measure decides it: the first read of the pings after the
                // race (the event loop's, [`REMEASURE_SETTLE`] after it) moves back to one that is
                // (review 7 Dec: connect times, several round trips each, found a region-mate
                // "clearly nearer" that the re-measure then left for the pick, a move after every
                // start, and a region's nearer bootstrap took all its users after a mass restart).
                // The remembered home has a say only as the race's winner: the home this node held
                // last run keeps its place against the pick when it connected clearly faster (it
                // was chosen over the pick by those round trips, or the read will move it). A
                // remembered home that is the pick takes over like any pick.
                Some(h) if self.region_pick(h, now).is_some() => {
                    self.region_pick(h, now) == Some(b) && !(Some(h) == self.remembered && self.clear_gain(h, b))
                }
                // The remembered home, connecting after the race's winner, takes over unless the
                // winner was clearly nearer.
                Some(h) => Some(b) == self.remembered && !self.clear_gain(h, b),
            };
        if becomes_home {
            self.home = Some(b);
            self.home_since = Some(now);
            self.failover_at = None;
        }
        becomes_home
    }

    /// Whether `winner` connected clearly faster than `other` this epoch (at least [`GAIN_FACTOR`]
    /// times and [`GAIN_MIN`] faster).
    pub fn clear_gain(&self, winner: PeerId, other: PeerId) -> bool {
        let took = |p: PeerId| self.rank.iter().find(|(q, _)| *q == p).map(|(_, d)| *d);
        match (took(winner), took(other)) {
            (Some(w), Some(o)) => o.as_secs_f64() >= w.as_secs_f64() * GAIN_FACTOR && o >= w + GAIN_MIN,
            _ => false,
        }
    }

    /// Bootstrap `b`'s last connection closed at `now`, after `connected_for`, closed by the
    /// bootstrap (`by_remote`) or not, on purpose by us (`ours`: going idle, an extra connection).
    pub fn lost(&mut self, b: PeerId, now: Instant, connected_for: Option<Duration>, by_remote: bool, ours: bool) -> Lost {
        if !self.enabled || self.home != Some(b) || ours {
            return Lost::Nothing;
        }
        self.home = None;
        self.home_since = None;
        let full = by_remote && connected_for.is_some_and(|d| d < REFUSED_WITHIN);
        if full {
            self.avoid.insert(b, now + FULL_AVOID);
            self.full.insert(b);
            // Full: not the one to prefer next time either.
            if self.remembered == Some(b) {
                self.remembered = None;
            }
        } else {
            self.avoid.insert(b, now + LOST_AVOID);
        }
        self.failover_at = Some(now + jitter(FAILOVER_JITTER));
        if full {
            Lost::HomeFull
        } else {
            Lost::Home
        }
    }

    /// The home has had no connection for [`HOME_MISSING_FOR`] while the node isn't idle (its
    /// connection ended in a way [`Self::lost`] didn't count, an idle timeout say): move on now,
    /// to it again if it is still the nearest that answers.
    pub fn home_missing(&mut self, now: Instant) {
        if !self.enabled || self.home.is_none() {
            return;
        }
        self.home = None;
        self.home_since = None;
        self.failover_at = Some(now);
    }

    /// A dial to `b` failed with no connection to it left and no other dial to it under way (the
    /// caller checks). A bootstrap this rule dialled is passed over; a failed move goes on to the
    /// next at once.
    pub fn dial_failed(&mut self, b: PeerId, now: Instant) {
        if !self.enabled {
            return;
        }
        let ours = self.dialing.remove(&b);
        if self.moving_to == Some(b) {
            self.moving_to = None;
            self.avoid.insert(b, now + DIAL_FAIL_AVOID);
            // At once, unless a wait for "every one passed over" is set already (`plan_move`).
            if self.failover_at.is_none_or(|at| at <= now) {
                self.failover_at = Some(now);
            }
        } else if ours {
            self.avoid.insert(b, now + DIAL_FAIL_AVOID);
        }
    }

    /// The bootstrap to move to: one connected already, in ranking order, else the first in ranking
    /// order then configured order that isn't passed over; when every one is, one still connected,
    /// else the one passed over for the shortest time.
    pub fn next_home(&self, configured: &[PeerId], now: Instant, connected: impl Fn(&PeerId) -> bool) -> Option<PeerId> {
        let mut order: Vec<PeerId> = self.ranked();
        for b in configured {
            if !order.contains(b) {
                order.push(*b);
            }
        }
        let open: Vec<PeerId> = order.iter().copied().filter(|b| !self.avoided(b, now)).collect();
        open.iter()
            .find(|b| connected(b))
            .or_else(|| open.first())
            .copied()
            // Every one passed over: one still connected, else the one whose pass ends first.
            .or_else(|| order.iter().find(|b| connected(b)).copied())
            .or_else(|| order.iter().min_by_key(|b| self.avoid.get(b).copied()).copied())
    }

    /// The bootstraps passed over now (for the status endpoint).
    pub fn avoided_now(&self, now: Instant) -> Vec<PeerId> {
        let mut out: Vec<PeerId> = self.avoid.iter().filter(|(_, until)| now < **until).map(|(b, _)| *b).collect();
        out.sort();
        out
    }

    /// The bootstrap to move to now, or `None` to wait: as [`Self::next_home`], except that when
    /// every bootstrap is passed over and none is connected, a try goes out only every
    /// [`ALL_AVOIDED_WAIT_MIN`]…[`ALL_AVOIDED_WAIT_MAX`] (then `failover_at` is set to the next).
    pub fn plan_move(&mut self, configured: &[PeerId], now: Instant, connected: impl Fn(&PeerId) -> bool) -> Option<PeerId> {
        let all_avoided = configured.iter().all(|b| self.avoided(b, now) && !connected(b));
        if !all_avoided {
            return self.next_home(configured, now, connected);
        }
        let wait = if self.all_avoided_wait.is_zero() {
            ALL_AVOIDED_WAIT_MIN
        } else {
            (self.all_avoided_wait * 2).min(ALL_AVOIDED_WAIT_MAX)
        };
        self.all_avoided_wait = wait;
        // The try now; the one after, no sooner than the wait (half of it to all of it).
        self.failover_at = Some(now + wait / 2 + jitter(wait / 2));
        self.next_home(configured, now, connected)
    }

    /// The home has held [`REFUSED_WITHIN`]: a later run of "every one passed over" starts its
    /// waits from the start.
    pub fn note_holding(&mut self, now: Instant) {
        if self.home_since.is_some_and(|t| now.saturating_duration_since(t) >= REFUSED_WITHIN) {
            self.all_avoided_wait = Duration::ZERO;
        }
    }

    /// A re-measure's result: the ping round trip to each bootstrap connected now (the home among
    /// them). The ranking becomes their order (those not measured keep their places after them), and
    /// the bootstrap to move home to, if any, is returned (and made home): the one a race would pick
    /// now (the nearest, or this node's pick in the nearest one's region unless the nearest is
    /// clearly nearer), when it is clearly nearer than the home, or when it is this node's pick in the
    /// home's own region and the home isn't clearly nearer (back from a failover). Never between two
    /// about as near otherwise, so nodes don't flap.
    pub fn remeasured(&mut self, rtts: &[(PeerId, Duration)], now: Instant) -> Option<PeerId> {
        let home = self.home?;
        if !self.enabled || self.moving_to.is_some() {
            return None;
        }
        let mut measured: Vec<(PeerId, Duration)> = rtts.iter().copied().filter(|(b, _)| *b == home || !self.avoided(b, now)).collect();
        measured.sort_by_key(|(b, d)| (*d, *b));
        measured.dedup_by_key(|(b, _)| *b);
        if !measured.iter().any(|(b, _)| *b == home) {
            // No round trip to the home: nothing to compare with.
            return None;
        }
        let mut rank = measured.clone();
        for (b, d) in &self.rank {
            if !rank.iter().any(|(p, _)| p == b) {
                rank.push((*b, *d));
            }
        }
        self.rank = rank;
        let nearest = measured[0].0;
        let target = match self.region_pick(nearest, now) {
            Some(p) if measured.iter().any(|(b, _)| *b == p) && !self.clear_gain(nearest, p) => p,
            _ => nearest,
        };
        if target == home {
            return None;
        }
        let back_to_pick = self.same_region(home, target) && self.region_pick(home, now) == Some(target) && !self.clear_gain(home, target);
        if !(self.clear_gain(target, home) || back_to_pick) {
            return None;
        }
        self.home = Some(target);
        self.home_since = Some(now);
        self.remembered = Some(target);
        self.failover_at = None;
        Some(target)
    }

    /// The bootstraps a node holds: its home, and for a sharing node `reserve_on` in all: first those
    /// it has a relay reservation on (`reserved`, held or requested), then the nearest in ranking
    /// order, passing over those passed over now (a dead one mustn't keep its place: the next
    /// nearest takes it).
    ///
    /// The reservations come first (20 Dec): they go on the first bootstraps to connect, and a
    /// re-measure reorders the ranking by ping round trip. Before, a bootstrap without a reservation
    /// that pinged a little faster took the second place, the reserved one was kept anyway (needed),
    /// and a provider held three of three.
    pub fn held(&self, reserve_on: usize, reserved: &[PeerId], now: Instant) -> Vec<PeerId> {
        let mut out: Vec<PeerId> = self.home.into_iter().collect();
        for pass_reserved in [true, false] {
            for (b, _) in &self.rank {
                if out.len() >= reserve_on {
                    return out;
                }
                if (!pass_reserved || reserved.contains(b)) && !out.contains(b) && !self.avoided(b, now) {
                    out.push(*b);
                }
            }
        }
        out
    }

    /// The bootstrap connections to close now: each (bootstrap, when its connection came up) that
    /// isn't held, isn't `needed`, and has been up [`EXTRA_HOLD`], once the home is connected. None
    /// while the rule is off or there is no home.
    pub fn extras_to_close(
        &self,
        connected: &[(PeerId, Instant)],
        held: &[PeerId],
        needed: impl Fn(&PeerId) -> bool,
        now: Instant,
    ) -> Vec<PeerId> {
        if !self.enabled || self.home.is_none() {
            return Vec::new();
        }
        let mut out: Vec<PeerId> = connected
            .iter()
            .filter(|(b, since)| !held.contains(b) && !needed(b) && now.saturating_duration_since(*since) >= EXTRA_HOLD)
            .map(|(b, _)| *b)
            .collect();
        out.sort();
        out.dedup();
        out
    }
}

/// A random delay in `0..max`.
fn jitter(max: Duration) -> Duration {
    use rand::Rng;
    max.mul_f64(rand::thread_rng().gen::<f64>())
}

/// How long until the next re-measure: the first (after start-up or a network change) in
/// [`REMEASURE_FIRST`]/2..[`REMEASURE_FIRST`], the others in 0.8..1.2 × [`REMEASURE_EVERY`].
pub fn remeasure_delay(first: bool) -> Duration {
    if first {
        REMEASURE_FIRST / 2 + jitter(REMEASURE_FIRST / 2)
    } else {
        REMEASURE_EVERY.mul_f64(0.8) + jitter(REMEASURE_EVERY.mul_f64(0.4))
    }
}

/// The home remembered at `path`, if it is younger than [`REMEMBER_FOR`]: `<peer id> <unix seconds>`.
pub fn load_home(path: &Path, now_unix_s: u64) -> Option<PeerId> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut parts = text.split_whitespace();
    let peer: PeerId = parts.next()?.parse().ok()?;
    let at: u64 = parts.next()?.parse().ok()?;
    (now_unix_s.saturating_sub(at) < REMEMBER_FOR.as_secs()).then_some(peer)
}

/// Remember `home` at `path` (best effort: a failed write only means the next start races afresh).
pub fn save_home(path: &Path, home: &PeerId, now_unix_s: u64) {
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, format!("{home} {now_unix_s}\n")).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<PeerId> {
        (0..n).map(|_| PeerId::random()).collect()
    }

    #[test]
    fn the_first_to_connect_is_home_and_the_order_is_the_ranking() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        assert!(h.connected(b[2], t0 + Duration::from_millis(40)));
        assert!(!h.connected(b[0], t0 + Duration::from_millis(90)));
        assert!(!h.connected(b[1], t0 + Duration::from_millis(200)));
        assert_eq!(h.home(), Some(b[2]));
        assert_eq!(h.ranked(), vec![b[2], b[0], b[1]]);
        assert_eq!(h.held(1, &[], t0), vec![b[2]]);
        assert_eq!(h.held(2, &[], t0), vec![b[2], b[0]], "a sharing node keeps the two nearest");
    }

    #[test]
    fn off_with_one_bootstrap_it_chooses_nothing() {
        let b = ids(1);
        let mut h = BootstrapHold::new(false, None);
        h.start_epoch(Instant::now(), &[]);
        assert!(!h.connected(b[0], Instant::now()));
        assert_eq!(h.home(), None);
        assert!(h.extras_to_close(&[(b[0], Instant::now() - EXTRA_HOLD)], &[], |_| false, Instant::now()).is_empty());
    }

    #[test]
    fn the_remembered_home_stays_unless_the_winner_was_clearly_nearer() {
        let b = ids(2);
        let t0 = Instant::now();
        // About as near: the remembered one takes over from the winner.
        let mut h = BootstrapHold::new(true, Some(b[1]));
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0 + Duration::from_millis(100));
        assert!(h.connected(b[1], t0 + Duration::from_millis(115)));
        assert_eq!(h.home(), Some(b[1]));
        // Clearly nearer (100 ms against 200 ms): the winner stays.
        let mut h = BootstrapHold::new(true, Some(b[1]));
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0 + Duration::from_millis(100));
        assert!(!h.connected(b[1], t0 + Duration::from_millis(200)));
        assert_eq!(h.home(), Some(b[0]));
        // 30 % slower but only 6 ms (both on a LAN): not a clear gain.
        let mut h = BootstrapHold::new(true, Some(b[1]));
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0 + Duration::from_millis(10));
        assert!(h.connected(b[1], t0 + Duration::from_millis(16)));
        assert_eq!(h.home(), Some(b[1]));
    }

    #[test]
    fn extras_close_after_their_hold_unless_held_or_needed() {
        let b = ids(4);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        for (i, p) in b.iter().enumerate() {
            h.connected(*p, t0 + Duration::from_millis(10 * i as u64));
        }
        let now = t0 + EXTRA_HOLD + Duration::from_secs(1);
        let up: Vec<(PeerId, Instant)> = b.iter().map(|p| (*p, t0)).collect();
        let held = h.held(1, &[], t0);
        let mut want = vec![b[1], b[2]];
        want.sort();
        assert_eq!(h.extras_to_close(&up, &held, |p| *p == b[3], now), want, "not the home, not the needed one");
        // A connection that came up just now (a Kademlia dial) gets its hold first.
        let fresh = vec![(b[1], now - Duration::from_secs(2))];
        assert!(h.extras_to_close(&fresh, &held, |_| false, now).is_empty());
        // No home yet: nothing closes.
        let mut h2 = BootstrapHold::new(true, None);
        h2.start_epoch(t0, &[]);
        assert!(h2.extras_to_close(&up, &[], |_| false, now).is_empty());
    }

    #[test]
    fn losing_the_home_moves_on_and_a_quick_refusal_passes_it_over() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0);
        h.connected(b[1], t0 + Duration::from_millis(50));
        // Another bootstrap closing is nothing; our own close of the home is nothing.
        assert_eq!(h.lost(b[1], t0, Some(Duration::from_secs(1)), true, false), Lost::Nothing);
        assert_eq!(h.lost(b[0], t0, Some(Duration::from_secs(1)), true, true), Lost::Nothing);
        assert_eq!(h.home(), Some(b[0]));
        // The home closed us 3 s after we connected: full.
        let now = t0 + Duration::from_secs(3);
        assert_eq!(h.lost(b[0], now, Some(Duration::from_secs(3)), true, false), Lost::HomeFull);
        assert!(h.avoided(&b[0], now) && h.avoided(&b[0], now + FULL_AVOID - Duration::from_secs(1)));
        assert!(!h.avoided(&b[0], now + FULL_AVOID));
        let at = h.failover_at.unwrap();
        assert!(at >= now && at <= now + FAILOVER_JITTER);
        // The next: the one connected, else the ranking.
        assert_eq!(h.next_home(&b, now, |p| *p == b[2]), Some(b[2]));
        assert_eq!(h.next_home(&b, now, |_| false), Some(b[1]));
        // A home lost after a long while, or by our side's failure, isn't full: passed over only
        // briefly, so the move goes elsewhere first.
        h.connected(b[1], now);
        let later = now + Duration::from_secs(600);
        assert_eq!(h.lost(b[1], later, Some(Duration::from_secs(600)), true, false), Lost::Home);
        assert!(h.avoided(&b[1], later));
        assert!(!h.avoided(&b[1], later + LOST_AVOID));
        assert!(!h.full.contains(&b[1]));
    }

    #[test]
    fn a_failed_move_passes_that_one_over_and_tries_the_next_at_once() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.moving_to = Some(b[1]);
        h.dial_failed(b[1], t0);
        assert!(h.avoided(&b[1], t0));
        assert_eq!(h.failover_at, Some(t0));
        assert_eq!(h.next_home(&b, t0, |_| false), Some(b[0]));
        // Every one passed over: the one whose pass ends first.
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.avoid.insert(b[0], t0 + Duration::from_secs(50));
        h.avoid.insert(b[1], t0 + Duration::from_secs(10));
        h.avoid.insert(b[2], t0 + Duration::from_secs(30));
        assert_eq!(h.next_home(&b, t0, |_| false), Some(b[1]));
    }

    #[test]
    fn a_missing_home_is_moved_on_from_at_once() {
        let b = ids(2);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0);
        h.connected(b[1], t0);
        h.home_missing(t0 + HOME_MISSING_FOR);
        assert_eq!(h.home(), None);
        assert_eq!(h.failover_at, Some(t0 + HOME_MISSING_FOR));
        assert!(!h.avoided(&b[0], t0 + HOME_MISSING_FOR), "not passed over: it may be the nearest still");
        assert_eq!(h.next_home(&b, t0 + HOME_MISSING_FOR, |_| false), Some(b[0]));
    }

    /// Review 1 Dec: with every bootstrap passed over (the network down, or all full), a node tries
    /// one at a time with growing waits instead of every 250 ms; once a home holds, the waits start
    /// over.
    #[test]
    fn with_every_bootstrap_passed_over_tries_back_off() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        for p in &b {
            h.avoid.insert(*p, t0 + FULL_AVOID);
        }
        let mut now = t0;
        let mut waits = Vec::new();
        for _ in 0..10 {
            let next = h.plan_move(&b, now, |_| false);
            assert!(next.is_some(), "it still tries one (the one whose pass ends first)");
            h.moving_to = next;
            // The dial fails at once (no network), and every bootstrap stays passed over (all full).
            h.dial_failed(next.unwrap(), now);
            for p in &b {
                h.avoid.insert(*p, now + FULL_AVOID);
            }
            let at = h.failover_at.unwrap();
            assert!(at > now, "never at once while every one is passed over");
            waits.push(at - now);
            now = at;
        }
        // Each wait is half to all of a doubling base, so below the cap a wait is never shorter than
        // the one before (at the cap the base stops doubling and the jitter alone varies them).
        for w in waits.windows(2).filter(|w| w[1] < ALL_AVOIDED_WAIT_MAX / 2) {
            assert!(w[1] >= w[0], "the waits never shrink below the cap: {waits:?}");
        }
        assert!(waits[0] >= ALL_AVOIDED_WAIT_MIN / 2 && waits[0] <= ALL_AVOIDED_WAIT_MIN, "{waits:?}");
        assert!(*waits.last().unwrap() >= ALL_AVOIDED_WAIT_MAX / 2, "up to the max: {waits:?}");
        assert!(waits.iter().all(|w| *w <= ALL_AVOIDED_WAIT_MAX));
        // A dial that fails once one bootstrap's pass is over is tried again at once only while
        // another is open; when that one is passed over too, the wait applies again.
        let mut h3 = BootstrapHold::new(true, None);
        h3.start_epoch(t0, &[]);
        h3.avoid.insert(b[0], t0 + FULL_AVOID);
        h3.avoid.insert(b[1], t0 + FULL_AVOID);
        let next = h3.plan_move(&b, t0, |_| false);
        assert_eq!(next, Some(b[2]));
        h3.moving_to = next;
        h3.dial_failed(b[2], t0);
        assert_eq!(h3.failover_at, Some(t0), "at once: the next tick decides");
        assert!(h3.plan_move(&b, t0, |_| false).is_some());
        assert!(h3.failover_at.unwrap() > t0, "now all are passed over: a wait");
        // A bootstrap connected meanwhile: taken at once.
        assert_eq!(h.plan_move(&b, now, |p| *p == b[2]), Some(b[2]));
        // One no longer passed over: tried at once, no wait.
        let mut h2 = BootstrapHold::new(true, None);
        h2.start_epoch(t0, &[]);
        h2.avoid.insert(b[0], t0 + FULL_AVOID);
        h2.failover_at = None;
        assert_eq!(h2.plan_move(&b, t0, |_| false), Some(b[1]));
        assert_eq!(h2.failover_at, None);
        // A home that holds resets the waits (the move chose it, every one being passed over).
        h.moving_to = Some(b[1]);
        assert!(h.connected(b[1], now));
        h.note_holding(now + REFUSED_WITHIN);
        assert!(h.all_avoided_wait.is_zero());
    }

    /// Review 1 Dec: a network change gives bootstraps that couldn't be dialled a fresh chance at
    /// once (and drops the wait while all were passed over); one that refused us as full stays out.
    #[test]
    fn a_network_change_forgets_dial_failures_but_not_a_full_bootstrap() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0);
        assert_eq!(h.lost(b[0], t0 + Duration::from_secs(2), Some(Duration::from_secs(2)), true, false), Lost::HomeFull);
        for p in &b[1..] {
            h.moving_to = Some(*p);
            h.dial_failed(*p, t0 + Duration::from_secs(3));
        }
        h.all_avoided_wait = ALL_AVOIDED_WAIT_MAX;
        let now = t0 + Duration::from_secs(10);
        assert_eq!(h.avoided_now(now).len(), 3);
        h.start_epoch(now, &[]);
        assert_eq!(h.avoided_now(now), vec![b[0]], "only the full one stays passed over");
        assert!(h.all_avoided_wait.is_zero());
        assert_eq!(h.next_home(&b, now, |_| false), Some(b[1]));
    }

    /// 20 Dec (Linux runs of `a_provider_holds_two_bootstraps_for_its_relays`): the re-measure ranks
    /// by ping round trip, so the bootstrap without a reservation may come second; the held set is
    /// still the home and the one reserved on, and the third is an extra.
    #[test]
    fn the_held_set_keeps_the_reserved_relays_after_a_re_measure() {
        let b = ids(3);
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        for (i, p) in b.iter().enumerate() {
            h.connected(*p, t0 + Duration::from_millis(10 * i as u64));
        }
        // Reserved on the first two to connect; then the third pings fastest.
        let reserved = [b[0], b[1]];
        assert_eq!(h.remeasured(&[(b[0], ms(3)), (b[2], ms(1)), (b[1], ms(2))], t0 + REMEASURE_SETTLE), None, "about as near: stays");
        assert_eq!(h.ranked(), vec![b[2], b[1], b[0]]);
        assert_eq!(h.held(2, &[], t0), vec![b[0], b[2]], "without the reservations: ranking order");
        assert_eq!(h.held(2, &reserved, t0), vec![b[0], b[1]]);
        let now = t0 + EXTRA_HOLD + Duration::from_secs(1);
        let up: Vec<(PeerId, Instant)> = b.iter().map(|p| (*p, t0)).collect();
        assert_eq!(h.extras_to_close(&up, &h.held(2, &reserved, now), |p| reserved.contains(p), now), vec![b[2]]);
        // A reservation lost (its relay went): the ranking fills the place.
        assert_eq!(h.held(2, &[b[0]], t0), vec![b[0], b[2]]);
        // A consumer holds its home alone, reservations or not.
        assert_eq!(h.held(1, &reserved, t0), vec![b[0]]);
    }

    /// Review 1 Dec, finding 1: a rebuild (a network change, and the one every node makes some 30 s
    /// after starting) keeps a home that is still connected; it moved to whichever other bootstrap
    /// answered first, or held none.
    #[test]
    fn a_rebuild_keeps_a_home_still_connected() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0 + Duration::from_millis(10));
        h.connected(b[1], t0 + Duration::from_millis(50));
        let now = t0 + Duration::from_secs(30);
        // Both still up: the home and its ranking stay; the third, redialled, comes after them.
        h.start_epoch(now, &[b[0], b[1]]);
        assert_eq!(h.home(), Some(b[0]));
        assert!(!h.connected(b[2], now + Duration::from_millis(5)), "a redialled one doesn't take over");
        assert_eq!(h.ranked(), vec![b[0], b[1], b[2]]);
        assert_eq!(h.held(2, &[], now), vec![b[0], b[1]], "a provider keeps both");
        // Only the second still up: it is home at once (no race needed, no gap with no home).
        h.start_epoch(now + Duration::from_secs(60), &[b[1]]);
        assert_eq!(h.home(), Some(b[1]));
        // None up: a race, as at start.
        h.start_epoch(now + Duration::from_secs(120), &[]);
        assert_eq!(h.home(), None);
        assert!(h.ranked().is_empty());
    }

    /// Review 1 Dec, finding 3: the move after losing the home goes to another bootstrap first, not
    /// back to the lost one (first in the ranking).
    #[test]
    fn the_move_skips_the_home_just_lost() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0);
        h.connected(b[1], t0 + Duration::from_millis(30));
        let now = t0 + Duration::from_secs(300);
        assert_eq!(h.lost(b[0], now, Some(Duration::from_secs(300)), false, false), Lost::Home);
        assert_eq!(h.next_home(&b, now, |_| false), Some(b[1]));
        assert_eq!(h.plan_move(&b, now, |_| false), Some(b[1]));
    }

    /// Review 1 Dec, finding 6: a full bootstrap becomes home again only when the node chooses it
    /// (every one passed over), not through a chance connection; it stops being the remembered one.
    #[test]
    fn a_full_bootstrap_is_not_home_again_by_chance() {
        let b = ids(2);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, Some(b[0]));
        h.start_epoch(t0, &[]);
        h.connected(b[0], t0);
        assert_eq!(h.lost(b[0], t0 + Duration::from_secs(3), Some(Duration::from_secs(3)), true, false), Lost::HomeFull);
        assert_eq!(h.remembered, None, "no longer preferred");
        let now = t0 + Duration::from_secs(4);
        assert!(!h.connected(b[0], now), "a Kademlia dial to it doesn't make it home");
        assert!(h.connected(b[1], now));
        assert_eq!(h.home(), Some(b[1]));
        // Chosen deliberately (the move dialled it): home.
        h.lost(b[1], now + Duration::from_secs(1), Some(Duration::from_secs(1)), true, false);
        h.moving_to = Some(b[0]);
        assert!(h.connected(b[0], now + Duration::from_secs(2)));
    }

    /// Review 1 Dec, finding 7: a bootstrap this rule dialled that couldn't be reached is passed over,
    /// and the held set takes the next nearest instead of keeping a dead one.
    #[test]
    fn a_dead_ranked_bootstrap_gives_way_to_the_next() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        for (i, p) in b.iter().enumerate() {
            h.connected(*p, t0 + Duration::from_millis(10 * i as u64));
        }
        assert_eq!(h.held(2, &[], t0), vec![b[0], b[1]]);
        let now = t0 + Duration::from_secs(60);
        h.dialing(b[1]);
        h.dial_failed(b[1], now);
        assert!(h.avoided(&b[1], now));
        assert_eq!(h.held(2, &[], now), vec![b[0], b[2]]);
        // A dial not of the rule's (Kademlia's) failing passes nothing over.
        h.dial_failed(b[2], now);
        assert!(!h.avoided(&b[2], now));
    }

    #[test]
    fn the_home_is_remembered_for_a_week() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(HOME_FILE);
        let b = PeerId::random();
        assert_eq!(load_home(&path, 1_000), None);
        save_home(&path, &b, 1_000);
        assert_eq!(load_home(&path, 1_000 + 3600), Some(b));
        assert_eq!(load_home(&path, 1_000 + REMEMBER_FOR.as_secs()), None);
        std::fs::write(&path, "junk").unwrap();
        assert_eq!(load_home(&path, 1_000), None);
    }

    /// Two EU bootstraps and a US one, and a node id whose pick in the EU is `eu[1]`.
    fn spread_setup() -> (Vec<PeerId>, PeerId, PeerId, BootstrapHold) {
        let eu = ids(2);
        let us = PeerId::random();
        let mut sorted = eu.clone();
        sorted.sort();
        // A node that hashes to eu[1].
        let me = std::iter::repeat_with(PeerId::random)
            .find(|m| crate::bootstrap_list::rendezvous_pick(m, &sorted) == Some(eu[1]))
            .unwrap();
        let regions: HashMap<PeerId, String> = [(eu[0], "eu".to_string()), (eu[1], "eu".to_string()), (us, "us".to_string())].into_iter().collect();
        let mut h = BootstrapHold::new(true, None);
        h.set_spread(me, regions);
        (eu, us, me, h)
    }

    #[test]
    fn spreading_takes_the_nodes_own_pick_in_the_winners_region_unless_the_winner_was_clearly_nearer() {
        let (eu, us, _, mut h) = spread_setup();
        let t0 = Instant::now();
        h.start_epoch(t0, &[]);
        assert!(h.connected(eu[0], t0 + Duration::from_millis(20)), "the winner is home first");
        assert!(!h.connected(us, t0 + Duration::from_millis(30)), "another region's never takes over");
        assert!(h.connected(eu[1], t0 + Duration::from_millis(32)), "the node's pick, about as near, takes over");
        assert_eq!(h.home(), Some(eu[1]));
        assert!(!h.connected(eu[0], t0 + Duration::from_millis(40)), "and keeps it");

        // The pick clearly farther than the winner: the pick takes over at connect (connect times
        // don't judge a region-mate), and the first read of the pings moves back to the winner.
        let (eu, us, _, mut h) = spread_setup();
        h.start_epoch(t0, &[]);
        h.connected(eu[0], t0 + Duration::from_millis(20));
        assert!(h.connected(eu[1], t0 + Duration::from_millis(90)));
        let ms = Duration::from_millis;
        assert_eq!(h.remeasured(&[(eu[0], ms(7)), (eu[1], ms(30)), (us, ms(120))], t0 + Duration::from_secs(12)), Some(eu[0]));
        // The winner that was this node's home last run (chosen over the pick then) keeps its place.
        let (eu, _, me, _) = spread_setup();
        let regions = [(eu[0], "eu".to_string()), (eu[1], "eu".to_string())].into_iter().collect();
        let mut h = BootstrapHold::new(true, Some(eu[0]));
        h.set_spread(me, regions);
        h.start_epoch(t0, &[]);
        h.connected(eu[0], t0 + Duration::from_millis(20));
        assert!(!h.connected(eu[1], t0 + Duration::from_millis(90)));
        assert_eq!(h.home(), Some(eu[0]));

        // The pick passed over (full): the region's other one is all there is; no spreading.
        let (eu, _, _, mut h) = spread_setup();
        h.start_epoch(t0, &[]);
        h.avoid.insert(eu[1], t0 + FULL_AVOID);
        h.connected(eu[0], t0 + Duration::from_millis(20));
        assert!(!h.connected(eu[1], t0 + Duration::from_millis(21)));
        assert_eq!(h.home(), Some(eu[0]));
    }

    #[test]
    fn spreading_overrides_a_remembered_home_from_a_failover() {
        let (eu, _, me, _) = spread_setup();
        let regions = [(eu[0], "eu".to_string()), (eu[1], "eu".to_string())].into_iter().collect();
        let mut h = BootstrapHold::new(true, Some(eu[0]));
        h.set_spread(me, regions);
        let t0 = Instant::now();
        h.start_epoch(t0, &[]);
        h.connected(eu[1], t0 + Duration::from_millis(20));
        assert!(!h.connected(eu[0], t0 + Duration::from_millis(22)), "the remembered one doesn't take the pick's place");
        assert_eq!(h.home(), Some(eu[1]));
    }

    /// Review 7 Dec (A1): London and DE in one region, this node's pick DE. Connect times 30 / 75 ms
    /// (several round trips each) made London "clearly nearer" at start, and the re-measure's single
    /// round trips 10 / 25 ms (a gap under GAIN_MIN) then moved the node to DE: a move after every
    /// start. Start-up and re-measure now agree: no move, on a first start, a repeat start (DE
    /// remembered), or one that remembered London from before.
    #[test]
    fn start_up_and_remeasure_agree_inside_a_region() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        for remembered in [None, Some(1usize), Some(0usize)] {
            let (eu, us, me, _) = spread_setup();
            let (london, de) = (eu[0], eu[1]);
            let regions = [(london, "eu".to_string()), (de, "eu".to_string()), (us, "us".to_string())].into_iter().collect();
            let mut h = BootstrapHold::new(true, remembered.map(|i| eu[i]));
            h.set_spread(me, regions);
            h.start_epoch(t0, &[]);
            h.connected(london, t0 + ms(30));
            h.connected(de, t0 + ms(75));
            h.connected(us, t0 + ms(200));
            // The first read of the pings, and the re-measure 15-30 minutes on.
            let first = h.remeasured(&[(london, ms(10)), (de, ms(25)), (us, ms(120))], t0 + Duration::from_secs(12));
            let later = h.remeasured(&[(london, ms(10)), (de, ms(25)), (us, ms(120))], t0 + REMEASURE_FIRST);
            assert_eq!(later, None, "remembered {remembered:?}: the re-measure doesn't move it");
            assert_eq!(h.home(), Some(de), "remembered {remembered:?}: on its pick");
            if remembered != Some(0) {
                assert_eq!(first, None, "remembered {remembered:?}: start-up already chose the pick");
            }
        }
        // A clearly nearer bootstrap in another region still wins the race and keeps it.
        let (eu, us, _, mut h) = spread_setup();
        h.start_epoch(t0, &[]);
        assert!(h.connected(us, t0 + ms(30)));
        assert!(!h.connected(eu[1], t0 + ms(150)));
        assert_eq!(h.remeasured(&[(us, ms(10)), (eu[0], ms(48)), (eu[1], ms(50))], t0 + Duration::from_secs(12)), None);
        assert_eq!(h.home(), Some(us));
    }

    #[test]
    fn a_remeasure_moves_only_for_a_clear_gain_without_regions() {
        let b = ids(3);
        let t0 = Instant::now();
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(b[2], t0 + Duration::from_millis(50));
        let ms = Duration::from_millis;
        assert_eq!(h.remeasured(&[(b[0], ms(90)), (b[1], ms(95)), (b[2], ms(100))], t0), None, "about as near: stays");
        assert_eq!(h.ranked(), vec![b[0], b[1], b[2]], "the ranking follows the round trips");
        assert_eq!(h.remeasured(&[(b[0], ms(150)), (b[1], ms(40))], t0), None, "no round trip to the home: nothing to compare");
        assert_eq!(h.remeasured(&[(b[0], ms(50)), (b[1], ms(95)), (b[2], ms(100))], t0), Some(b[0]), "clearly nearer: moves");
        assert_eq!(h.home(), Some(b[0]));
        // A bootstrap passed over isn't moved to, however near.
        h.avoid.insert(b[1], t0 + FULL_AVOID);
        assert_eq!(h.remeasured(&[(b[0], ms(50)), (b[1], ms(5))], t0), None);
    }

    #[test]
    fn a_remeasure_returns_to_the_nodes_pick_after_a_failover_and_never_flaps_inside_a_region() {
        let (eu, us, _, mut h) = spread_setup();
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        h.start_epoch(t0, &[]);
        // Failed over to the region's other bootstrap (the pick was down).
        h.connected(eu[0], t0 + ms(20));
        assert_eq!(h.home(), Some(eu[0]));
        // The pick is back, about as near: home goes back to it.
        assert_eq!(h.remeasured(&[(eu[0], ms(20)), (eu[1], ms(24)), (us, ms(120))], t0), Some(eu[1]));
        // On its pick, a slightly nearer region-mate doesn't move it.
        assert_eq!(h.remeasured(&[(eu[0], ms(18)), (eu[1], ms(24)), (us, ms(120))], t0), None);
        // Stood in for by the US one (both EU down), the EU pick being back and clearly nearer moves it.
        let (eu, us, _, mut h) = spread_setup();
        h.start_epoch(t0, &[]);
        h.connected(us, t0 + ms(20));
        assert_eq!(h.remeasured(&[(us, ms(120)), (eu[0], ms(20)), (eu[1], ms(24))], t0), Some(eu[1]));
        // But not to a far region's pick that isn't clearly nearer.
        let (eu, us, _, mut h) = spread_setup();
        h.start_epoch(t0, &[]);
        h.connected(us, t0 + ms(20));
        assert_eq!(h.remeasured(&[(us, ms(100)), (eu[0], ms(90)), (eu[1], ms(95))], t0), None);
    }

    #[test]
    fn remeasures_are_spread_out() {
        for _ in 0..200 {
            let f = remeasure_delay(true);
            assert!(f >= REMEASURE_FIRST / 2 && f <= REMEASURE_FIRST);
            let n = remeasure_delay(false);
            assert!(n >= REMEASURE_EVERY.mul_f64(0.8) && n <= REMEASURE_EVERY.mul_f64(1.2));
        }
        assert!(REMEASURE_SETTLE < EXTRA_HOLD, "the connections a re-measure opened are still up when it reads them");
    }
}
