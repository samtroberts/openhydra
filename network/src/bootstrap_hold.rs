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
//! - **A sharing node's home stays on its reservations** (option B, owner's decision 23 Dec 2026):
//!   while the home holds a relay reservation ([`BootstrapHold::set_reserved`]), a re-measure never
//!   moves it to a bootstrap without one, nor does a bootstrap connecting once every reservation is
//!   placed. Before, the start-up read moved a provider's home to a third bootstrap after one
//!   loopback ping under load came out slower; the old home kept its reservation (so it stayed
//!   needed) and the node held three bootstraps until its next re-measure, hours later
//!   (`CI-FLAKES-1223.md` §2). Now the home moves
//!   only when it fails (lost, or missing: the failover, which then prefers a bootstrap reserved on)
//!   or when it is clearly worse than another bootstrap reserved on, judged on several round trips
//!   ([`RESERVED_MOVE_FACTOR`], [`RESERVED_MOVE_MIN`], [`RTT_SAMPLES_MIN`]). The held set is then
//!   the same bootstraps in another order: never more than designed.
//!
//! Only with two or more bootstraps: with one there is nothing to choose.

use std::collections::{HashMap, VecDeque};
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

/// Option B (23 Dec 2026): when a sharing node's home, which holds a relay reservation, counts as
/// "clearly worse" than another bootstrap it holds a reservation on. Both must be met, on the median
/// of each one's recent ping round trips ([`BootstrapHold::record_rtt`]):
///
/// - **At least [`RTT_SAMPLES_MIN`] samples on each side**, of the last [`RTT_SAMPLES_KEEP`] no older
///   than [`RTT_SAMPLE_FRESH`]. The ping runs every 15 s on each connection, so the start-up read
///   ([`REMEASURE_SETTLE`], 12 s) has one sample at most and never moves such a home; a scheduled
///   re-measure hours later has five for the bootstraps held all along, which are exactly the ones
///   reserved on. A median of three or more is not moved by one stalled ping (the 23 Dec failures:
///   one loopback ping under load ≥ 20 ms beside others of 1–3 ms); of five, not by two.
/// - **At least [`RESERVED_MOVE_FACTOR`] (2×) slower, and at least [`RESERVED_MOVE_MIN`] (50 ms)
///   slower.** The 1.3× / 20 ms of [`GAIN_FACTOR`] / [`GAIN_MIN`] are about connect times and single
///   pings; here the cost of staying is small, since both bootstraps are held anyway and only the
///   home's own requests (registry, catalogue) take the longer path. Loopback (0.05–3 ms, tens of ms
///   when the machine stalls), a LAN (1–10 ms) and two bootstraps in one region (a few to ~30 ms
///   apart: London 10 ms against Frankfurt 25 ms in the 7 Dec review) stay under 50 ms; a home
///   router's queueing under load slows every bootstrap alike, which the 2× ratio absorbs. What is
///   left is a home in another region from the node (a failover's stand-in, or a node that moved):
///   tens to hundreds of ms and several times slower, the case worth a move.
pub const RESERVED_MOVE_FACTOR: f64 = 2.0;
pub const RESERVED_MOVE_MIN: Duration = Duration::from_millis(50);
/// How many ping round trips to each bootstrap are kept, how many a median needs, and how old one
/// may be (see [`RESERVED_MOVE_FACTOR`]). 120 s holds the last eight pings at 15 s apart, so five is
/// the limit in practice; a connection that closed has none (its path is gone).
pub const RTT_SAMPLES_KEEP: usize = 5;
pub const RTT_SAMPLES_MIN: usize = 3;
pub const RTT_SAMPLE_FRESH: Duration = Duration::from_secs(120);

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
    /// The bootstraps a sharing node holds or asks for a relay reservation on, as the event loop
    /// last told ([`Self::set_reserved`]); empty for a node that doesn't share. Option B (23 Dec).
    reserved: Vec<PeerId>,
    /// How many relays it reserves on (its target: [`Self::held`]'s `reserve_on`).
    reserve_on: usize,
    /// Recent ping round trips to each bootstrap, newest last ([`Self::record_rtt`]).
    samples: HashMap<PeerId, VecDeque<(Duration, Instant)>>,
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
        self.samples.retain(|b, _| still_connected.contains(b));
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

    /// Option B (23 Dec 2026): the bootstraps this node holds or asks for a relay reservation on, for
    /// a sharing node (empty for one that doesn't share), and how many it reserves on (its target).
    /// The event loop sets them before each decision (the hold's tick, a bootstrap connecting).
    pub fn set_reserved(&mut self, reserved: &[PeerId], reserve_on: usize) {
        self.reserve_on = reserve_on;
        self.reserved.clear();
        for b in reserved {
            if !self.reserved.contains(b) {
                self.reserved.push(*b);
            }
        }
    }

    /// Whether the home holds (or asked for) a relay reservation: then it moves only to another
    /// bootstrap reserved on, and only when it fails or is clearly worse (option B).
    pub fn home_reserved(&self) -> bool {
        self.home.is_some_and(|h| self.reserved.contains(&h))
    }

    /// A ping round trip to bootstrap `b` (the event loop passes only bootstraps'). The last
    /// [`RTT_SAMPLES_KEEP`] are kept.
    pub fn record_rtt(&mut self, b: PeerId, rtt: Duration, now: Instant) {
        if !self.enabled {
            return;
        }
        let q = self.samples.entry(b).or_default();
        q.push_back((rtt, now));
        while q.len() > RTT_SAMPLES_KEEP {
            q.pop_front();
        }
    }

    /// Bootstrap `b`'s last connection closed: its round trips stand for a path that is gone.
    pub fn forget_rtt(&mut self, b: &PeerId) {
        self.samples.remove(b);
    }

    /// The median of `b`'s round trips no older than [`RTT_SAMPLE_FRESH`], when there are at least
    /// [`RTT_SAMPLES_MIN`] (an even count takes the lower middle: the less eager to move).
    pub fn median_rtt(&self, b: &PeerId, now: Instant) -> Option<Duration> {
        let mut fresh: Vec<Duration> = self
            .samples
            .get(b)?
            .iter()
            .filter(|(_, at)| now.saturating_duration_since(*at) <= RTT_SAMPLE_FRESH)
            .map(|(d, _)| *d)
            .collect();
        if fresh.len() < RTT_SAMPLES_MIN {
            return None;
        }
        fresh.sort();
        Some(fresh[(fresh.len() - 1) / 2])
    }

    /// Whether `home` is clearly worse than `other` (option B): both medians known
    /// ([`Self::median_rtt`]), and the home's at least [`RESERVED_MOVE_FACTOR`] times and
    /// [`RESERVED_MOVE_MIN`] slower.
    pub fn clearly_worse(&self, home: PeerId, other: PeerId, now: Instant) -> bool {
        match (self.median_rtt(&home, now), self.median_rtt(&other, now)) {
            (Some(h), Some(o)) => h.as_secs_f64() >= o.as_secs_f64() * RESERVED_MOVE_FACTOR && h >= o + RESERVED_MOVE_MIN,
            _ => false,
        }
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
                // Option B (23 Dec): once a sharing node's reservations are all asked for, the home
                // among them, a bootstrap connecting without one (a remembered home, the region's
                // pick, connecting late) doesn't take over: the old home would keep its reservation,
                // and the node would hold one bootstrap more than designed. While reservations are
                // still to be placed, the one connecting may get one: as before.
                Some(_) if self.home_reserved() && self.reserved.len() >= self.reserve_on && !self.reserved.contains(&b) => false,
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

    /// The bootstrap to move to: one connected already, in ranking order (for a sharing node one it
    /// holds a reservation on first, [`Self::set_reserved`]), else the first in ranking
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
        // Option B (23 Dec): a sharing node goes to a bootstrap it holds a reservation on first.
        open.iter()
            .find(|b| connected(b) && self.reserved.contains(b))
            .or_else(|| open.iter().find(|b| connected(b)))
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
    ///
    /// Option B (23 Dec 2026): when the home holds a relay reservation ([`Self::home_reserved`]),
    /// the ranking is re-ordered as above but the home moves only to another bootstrap reserved on,
    /// measured now, that it is clearly worse than ([`Self::clearly_worse`]: medians of several
    /// round trips, 2× and 50 ms); the nearest such by median. No spreading or return to the pick for
    /// such a home: those would move it off its reservations, or between two about as near.
    ///
    /// For every node, a bootstrap with [`RTT_SAMPLES_MIN`] or more recent round trips is measured
    /// by their median instead of the latest one (23 Dec); the 1.3× / 20 ms rule is otherwise as it was.
    pub fn remeasured(&mut self, rtts: &[(PeerId, Duration)], now: Instant) -> Option<PeerId> {
        let home = self.home?;
        if !self.enabled || self.moving_to.is_some() {
            return None;
        }
        // A bootstrap with several recent round trips (one held all along: the home, a sharing node's
        // relays) is measured by their median, not by the latest ping alone (23 Dec): one stalled ping
        // to the home made it look slower and moved it. One just dialled has a single ping, as before;
        // a stall only makes it look slower, which never moves the home to it.
        let mut measured: Vec<(PeerId, Duration)> = rtts
            .iter()
            .copied()
            .filter(|(b, _)| *b == home || !self.avoided(b, now))
            .map(|(b, d)| (b, self.median_rtt(&b, now).unwrap_or(d)))
            .collect();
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
        if self.home_reserved() {
            let target = measured
                .iter()
                .map(|(b, _)| *b)
                .filter(|b| *b != home && self.reserved.contains(b) && self.clearly_worse(home, *b, now))
                .min_by_key(|b| (self.median_rtt(b, now), *b))?;
            self.home = Some(target);
            self.home_since = Some(now);
            self.remembered = Some(target);
            self.failover_at = None;
            return Some(target);
        }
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

    /// A provider's start: E, H, M connect in that order, reservations go on E and H, E is home.
    fn option_b_setup(t0: Instant) -> (PeerId, PeerId, PeerId, BootstrapHold) {
        let b = ids(3);
        let (e, h_, m) = (b[0], b[1], b[2]);
        let mut h = BootstrapHold::new(true, None);
        h.start_epoch(t0, &[]);
        h.connected(e, t0 + Duration::from_millis(1));
        h.connected(h_, t0 + Duration::from_millis(2));
        h.connected(m, t0 + Duration::from_millis(3));
        h.set_reserved(&[e, h_], 2);
        assert_eq!(h.home(), Some(e));
        assert!(h.home_reserved());
        (e, h_, m, h)
    }

    fn samples(h: &mut BootstrapHold, b: PeerId, ms: &[u64], at: Instant) {
        for (i, d) in ms.iter().enumerate() {
            h.record_rtt(b, Duration::from_millis(*d), at + Duration::from_secs(15 * i as u64));
        }
    }

    /// CI-FLAKES-1223 §2 (option B, 23 Dec): the start-up read under load found the home E one ping
    /// slower than M, which holds no reservation, and moved the home there; E's reservation kept it
    /// needed, and the provider held three. A home reserved on never moves to a bootstrap without a
    /// reservation, however much nearer, and the held set stays the two reserved on.
    #[test]
    fn option_b_a_reserved_home_never_moves_to_a_bootstrap_without_a_reservation() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        let (e, h_, m, mut h) = option_b_setup(t0);
        let reserved = [e, h_];
        // The failing case: one ping each, E 25 ms (a stall), M 1 ms, H 2 ms.
        assert_eq!(h.remeasured(&[(e, ms(25)), (h_, ms(2)), (m, ms(1))], t0 + REMEASURE_SETTLE), None);
        assert_eq!(h.home(), Some(e));
        assert_eq!(h.ranked(), vec![m, h_, e], "the ranking is still re-ordered");
        assert_eq!(h.held(2, &reserved, t0 + REMEASURE_SETTLE), vec![e, h_]);
        let now = t0 + EXTRA_HOLD + Duration::from_secs(1);
        let up: Vec<(PeerId, Instant)> = [e, h_, m].iter().map(|p| (*p, t0)).collect();
        assert_eq!(h.extras_to_close(&up, &h.held(2, &reserved, now), |p| reserved.contains(p), now), vec![m], "the third closes");
        // Even with M clearly nearer on many round trips (a far home, M next door): not to M.
        let later = t0 + Duration::from_secs(3600);
        samples(&mut h, e, &[200, 210, 190, 205, 200], later);
        samples(&mut h, m, &[5, 6, 5, 5, 6], later);
        samples(&mut h, h_, &[180, 190, 185, 200, 190], later);
        let read = later + Duration::from_secs(61);
        assert_eq!(h.remeasured(&[(e, ms(200)), (h_, ms(190)), (m, ms(5))], read), None, "H is not clearly nearer, M holds no reservation");
        assert_eq!(h.home(), Some(e));
        // A bootstrap connecting (the remembered home, say) doesn't take over a reserved home either.
        let mut r = BootstrapHold::new(true, Some(m));
        r.start_epoch(t0, &[]);
        r.connected(e, t0 + ms(1));
        r.connected(h_, t0 + ms(2));
        r.set_reserved(&reserved, 2);
        assert!(!r.connected(m, t0 + ms(3)), "remembered, about as near, but both reservations are placed, the home's among them");
        assert_eq!(r.home(), Some(e));
        // With a reservation still to place (the one connecting may get it): as before.
        let mut r = BootstrapHold::new(true, Some(m));
        r.start_epoch(t0, &[]);
        r.connected(e, t0 + ms(1));
        r.set_reserved(&[e], 2);
        assert!(r.connected(m, t0 + ms(3)));
        // Before the reservations (the start-up race itself) the remembered home takes over as before.
        let mut r = BootstrapHold::new(true, Some(m));
        r.start_epoch(t0, &[]);
        r.connected(e, t0 + ms(1));
        assert!(r.connected(m, t0 + ms(3)));
    }

    /// Option B: a home that fails (lost, or missing) still moves, and a sharing node's move goes to
    /// a bootstrap it holds a reservation on first, even one ranked after a nearer one connected.
    #[test]
    fn option_b_a_failed_home_still_moves_to_a_bootstrap_reserved_on() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        let (e, h_, m, mut h) = option_b_setup(t0);
        let all = [e, h_, m];
        assert_eq!(h.remeasured(&[(e, ms(3)), (h_, ms(2)), (m, ms(1))], t0 + REMEASURE_SETTLE), None);
        assert_eq!(h.ranked(), vec![m, h_, e]);
        let now = t0 + Duration::from_secs(300);
        assert_eq!(h.lost(e, now, Some(Duration::from_secs(300)), true, false), Lost::Home);
        // E's reservation goes with its connection.
        h.set_reserved(&[h_], 2);
        assert_eq!(h.plan_move(&all, now, |p| *p == h_ || *p == m), Some(h_), "M is nearer and connected, H holds the reservation");
        assert!(h.connected(h_, now));
        // Without a reservation among the connected: the nearest connected, as before.
        h.set_reserved(&[], 1);
        assert_eq!(h.next_home(&all, now, |p| *p == h_ || *p == m), Some(m));
        // A home missing (closed in a way not counted as lost) moves on too.
        let (e, h_, _, mut h) = option_b_setup(t0);
        h.home_missing(t0 + HOME_MISSING_FOR);
        assert_eq!(h.home(), None);
        assert_eq!(h.failover_at, Some(t0 + HOME_MISSING_FOR));
        assert_eq!(h.next_home(&[e, h_], t0 + HOME_MISSING_FOR, |p| *p == h_), Some(h_));
    }

    /// Option B: a home clearly worse than another bootstrap reserved on (medians of several round
    /// trips, 2× and 50 ms) moves there; the nearest such, never one without a reservation. The held
    /// set is the same two in another order.
    #[test]
    fn option_b_a_clearly_worse_home_moves_only_to_a_bootstrap_reserved_on() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        let (e, h_, m, mut h) = option_b_setup(t0);
        let reserved = [e, h_];
        let later = t0 + Duration::from_secs(3600);
        samples(&mut h, e, &[150, 160, 140, 155, 150], later);
        samples(&mut h, h_, &[20, 22, 21, 19, 20], later);
        samples(&mut h, m, &[3, 3, 3, 3, 3], later);
        let read = later + Duration::from_secs(61);
        assert_eq!(h.median_rtt(&e, read), Some(ms(150)));
        assert_eq!(h.remeasured(&[(e, ms(150)), (h_, ms(20)), (m, ms(3))], read), Some(h_), "to H, not to M (nearer, no reservation)");
        assert_eq!(h.home(), Some(h_));
        let mut held = h.held(2, &reserved, read);
        held.sort();
        let mut want = reserved.to_vec();
        want.sort();
        assert_eq!(held, want, "still the two reserved on");
        // Now home on H, nothing reserved is clearly nearer: stays.
        assert_eq!(h.remeasured(&[(e, ms(150)), (h_, ms(20)), (m, ms(3))], read), None);
        // Not measured now (H not connected): nothing to move to.
        let (e, h_, m, mut h) = option_b_setup(t0);
        samples(&mut h, e, &[150, 160, 140], later);
        samples(&mut h, h_, &[20, 22, 21], later);
        assert_eq!(h.remeasured(&[(e, ms(150)), (m, ms(3))], later + Duration::from_secs(31)), None);
        // At the margin: 2× but 40 ms (100 against 50 would pass; 80 against 40 doesn't).
        let (e, h_, _, mut h) = option_b_setup(t0);
        samples(&mut h, e, &[80, 80, 80], later);
        samples(&mut h, h_, &[40, 40, 40], later);
        assert!(!h.clearly_worse(e, h_, later + Duration::from_secs(31)), "2× but only 40 ms");
        samples(&mut h, e, &[100, 100, 100], later + Duration::from_secs(45));
        samples(&mut h, h_, &[50, 50, 50], later + Duration::from_secs(45));
        assert!(h.clearly_worse(e, h_, later + Duration::from_secs(76)), "2× and 50 ms");
        // 60 ms slower but only 1.6×: not clearly worse.
        let (e, h_, _, mut h) = option_b_setup(t0);
        samples(&mut h, e, &[160, 160, 160], later);
        samples(&mut h, h_, &[100, 100, 100], later);
        assert!(!h.clearly_worse(e, h_, later + Duration::from_secs(31)));
    }

    /// Option B: noise never moves a reserved home: one slow ping among several, the start-up read's
    /// single ping, old round trips, or a connection that closed.
    #[test]
    fn option_b_one_slow_sample_never_moves_a_reserved_home() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        // Loopback under load: E 2 ms with one 80 ms stall (twice, of five), H 2 ms.
        let (e, h_, m, mut h) = option_b_setup(t0);
        samples(&mut h, e, &[2, 80, 2, 2, 90], t0);
        samples(&mut h, h_, &[2, 2, 2, 2, 2], t0);
        samples(&mut h, m, &[1, 1, 1, 1, 1], t0);
        let read = t0 + Duration::from_secs(61);
        assert_eq!(h.median_rtt(&e, read), Some(ms(2)));
        assert_eq!(h.remeasured(&[(e, ms(90)), (h_, ms(2)), (m, ms(1))], read), None);
        assert_eq!(h.home(), Some(e));
        // The start-up read: one ping each, E far slower: too few to judge.
        let (e, h_, m, mut h) = option_b_setup(t0);
        h.record_rtt(e, ms(400), t0 + ms(5));
        h.record_rtt(h_, ms(2), t0 + ms(5));
        h.record_rtt(m, ms(1), t0 + ms(5));
        assert_eq!(h.median_rtt(&e, t0 + REMEASURE_SETTLE), None);
        assert_eq!(h.remeasured(&[(e, ms(400)), (h_, ms(2)), (m, ms(1))], t0 + REMEASURE_SETTLE), None);
        // Two slow pings and a third: three samples, median slow, but H has two only: no.
        h.record_rtt(e, ms(400), t0 + Duration::from_secs(15));
        h.record_rtt(e, ms(400), t0 + Duration::from_secs(30));
        h.record_rtt(h_, ms(2), t0 + Duration::from_secs(15));
        assert_eq!(h.remeasured(&[(e, ms(400)), (h_, ms(2))], t0 + Duration::from_secs(31)), None);
        // Old round trips don't count.
        let (e, h_, _, mut h) = option_b_setup(t0);
        samples(&mut h, e, &[300, 300, 300], t0);
        samples(&mut h, h_, &[2, 2, 2], t0);
        assert!(h.clearly_worse(e, h_, t0 + Duration::from_secs(31)));
        assert!(!h.clearly_worse(e, h_, t0 + RTT_SAMPLE_FRESH + Duration::from_secs(31)), "stale");
        // A closed connection's, or a new race's for one not still connected, neither.
        h.forget_rtt(&h_);
        assert!(!h.clearly_worse(e, h_, t0 + Duration::from_secs(31)));
        samples(&mut h, h_, &[2, 2, 2], t0);
        h.start_epoch(t0 + Duration::from_secs(40), &[e]);
        assert_eq!(h.median_rtt(&h_, t0 + Duration::from_secs(41)), None);
        assert!(h.median_rtt(&e, t0 + Duration::from_secs(41)).is_some());
        // Only the last RTT_SAMPLES_KEEP are kept.
        samples(&mut h, e, &[1, 1, 1, 1, 1, 1, 1], t0);
        assert_eq!(h.samples[&e].len(), RTT_SAMPLES_KEEP);
    }

    /// Option B leaves a node without reservations (a consumer) as it was: one ping each, 1.3× and
    /// 20 ms, moves its home.
    #[test]
    fn option_b_leaves_a_node_without_reservations_as_it_was() {
        let ms = Duration::from_millis;
        let t0 = Instant::now();
        let (e, h_, m, mut h) = option_b_setup(t0);
        h.set_reserved(&[], 1);
        assert_eq!(h.remeasured(&[(e, ms(25)), (h_, ms(2)), (m, ms(1))], t0 + REMEASURE_SETTLE), Some(m));
        // A consumer's home held all along has several round trips: one stalled ping doesn't move it
        // (the median is used); a bootstrap dialled for the re-measure has its single ping, as before.
        let (e, h_, m, mut h) = option_b_setup(t0);
        h.set_reserved(&[], 1);
        samples(&mut h, e, &[2, 2, 2, 25], t0);
        let read = t0 + Duration::from_secs(46);
        assert_eq!(h.remeasured(&[(e, ms(25)), (h_, ms(2)), (m, ms(1))], read), None, "the home's median is 2 ms");
        samples(&mut h, e, &[60, 60, 60, 60, 60], read);
        assert_eq!(h.remeasured(&[(e, ms(60)), (h_, ms(2)), (m, ms(1))], read + Duration::from_secs(61)), Some(m), "slower on every ping: moves, as before");
        // A sharing node whose home holds no reservation (its reservations elsewhere): as before too;
        // the old home has no reservation keeping it, so it closes as an extra.
        let (e, h_, m, mut h) = option_b_setup(t0);
        h.set_reserved(&[h_, m], 2);
        assert!(!h.home_reserved());
        assert_eq!(h.remeasured(&[(e, ms(25)), (h_, ms(2)), (m, ms(1))], t0 + REMEASURE_SETTLE), Some(m));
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
