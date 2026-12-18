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

//! The provider's serve gate (sharing scheduler): whether this provider takes new requests now, for
//! whom, and how many at a time. One place decides it, from four things, strongest first:
//!
//!   1. **stop**: the provider is finishing what it runs, then exits;
//!   2. **a rule holds sharing** (on battery, the computer is in use, it runs hot, it is in a call):
//!      rules cap everything below, a manual Resume included;
//!   3. **a manual pause** (until a time, or until resumed);
//!   4. **the timetable's mode** for this hour: Full, Limited (fewer requests at a time), Private
//!      only (this user's devices and groups), or Off. A model marked "always share" ignores the
//!      timetable, never the rules or a pause.
//!
//! The gate refuses at admission only: a request that was taken on always finishes. A refused
//! request is told "closed" (when it said it understands that) and costs the provider nothing.
//! Closing withdraws the provider's models; opening again waits for the engine to be warmed, so
//! nothing is announced that can't answer at once. The share policy is never edited: the gate
//! filters it while the agent runs.
//!
//! A gateway uses only the stop: it counts its requests ([`Gate::begin_request`]) so a stop asked
//! over its status API can finish them before it leaves (11 Dec 2026, second change).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;

use serde::Serialize;

/// The timetable's mode for an hour.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Share as the share policy says.
    Full,
    /// As Full, with fewer requests at a time.
    Limited,
    /// Only this user's own devices and private groups are served; nothing is announced publicly.
    PrivateOnly,
    /// Finish what is running, withdraw every model, take nothing new.
    Off,
}

/// A rule that holds sharing while it applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Hold {
    Battery,
    InUse,
    Hot,
    InCall,
}

/// Why a request is refused at the gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    Stopping,
    Rule(Hold),
    Paused,
    /// The timetable says Off now.
    Schedule,
    /// The timetable says Private only now, and the request isn't from this user's devices or groups.
    PrivateOnly,
    /// Opening again: the engine is being warmed.
    Warming,
}

impl Why {
    /// The reason sent after `closed: ` (short, plain, and the same for everyone).
    pub fn reason(self) -> &'static str {
        match self {
            Why::Stopping => "stopping",
            Why::Rule(Hold::Battery) => "paused on battery",
            Why::Rule(Hold::InUse) => "paused while its computer is in use",
            Why::Rule(Hold::Hot) => "paused while its computer runs hot",
            Why::Rule(Hold::InCall) => "paused during a call",
            Why::Paused => "paused",
            Why::Schedule => "off by schedule",
            Why::PrivateOnly => "private only at this hour",
            Why::Warming => "starting up",
        }
    }
}

/// "Paused until resumed" (no time).
pub const UNTIL_RESUMED: u64 = u64::MAX;

/// A stopping agent exits once nothing has been in flight for this long: counted from the first
/// report of nothing in flight after an answer (so a finished answer's receipt has come back), not
/// from the stop (11 Dec 2026: an idle provider waited these 2 s on every stop, which with the
/// departure's flush outlasted the desktop app's grace and got it killed).
pub const DRAIN_QUIET_MS: u64 = 2_000;
/// A serve loop that hasn't reported for this long isn't waited for.
pub const DRAIN_STALE_MS: u64 = 5_000;

#[derive(Debug)]
struct State {
    stopping: bool,
    hold: Option<Hold>,
    /// Manual pause: until this time (unix ms), or [`UNTIL_RESUMED`].
    paused_until_ms: Option<u64>,
    mode: Mode,
    /// Requests at a time in Limited mode.
    limited_slots: u32,
    /// Models (engine names) that ignore the timetable.
    always: BTreeSet<String>,
    /// The engine has been warmed since the gate last opened.
    warm: bool,
    warming: bool,
    /// For the status line only.
    note: Note,
}

/// What the status shows beside the gate's state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Note {
    /// A timetable is in force.
    pub schedule_on: bool,
    /// When the timetable's mode next changes (unix ms), if it does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_change_ms: Option<u64>,
    /// The mode it changes to then.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_mode: Option<Mode>,
    /// The schedule file couldn't be used (the previous one is kept).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule_error: Option<String>,
    /// "Not while I'm using this computer" is on, but input activity can't be read here: the
    /// computer counts as in use.
    pub in_use_unknown: bool,
    /// The time zone the timetable runs in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

/// The gate as the status reports it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GateView {
    /// open | warming | paused | held | off_by_schedule | private_only | limited | stopping
    pub state: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paused_until_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hold: Option<Hold>,
    pub mode: Mode,
    pub limited_slots: u32,
    /// Requests being answered now (running, waiting for a worker, or not yet fully read by their
    /// consumer): what a pause or a stop lets finish.
    pub in_flight: u32,
    #[serde(flatten)]
    pub note: Note,
}

/// The serve gate. Shared by the provider (which asks it), the status API and the scheduler (which
/// set it).
#[derive(Debug)]
pub struct Gate {
    inner: Mutex<State>,
    /// Rises on every change, so the serve loop announces or withdraws at once.
    epoch: AtomicU64,
    /// What the provider's serve loop last reported as in flight, and when (unix ms; 0 = never).
    in_flight: AtomicU32,
    in_flight_at_ms: AtomicU64,
    /// When the serve loop first reported nothing in flight after reporting something (unix ms; 0 =
    /// it never reported anything in flight).
    quiet_from_ms: AtomicU64,
    /// The serve loop has reported since the stop began: what it admitted before the stop is counted.
    reported_since_stop: std::sync::atomic::AtomicBool,
    /// A stop that doesn't wait for the answers in flight ([`Self::stop_now`]).
    leave_now: std::sync::atomic::AtomicBool,
    /// The provider's withdrawal pass has run since the stop began ([`Self::note_withdrawn`]).
    withdrawn_since_stop: std::sync::atomic::AtomicBool,
    /// The agent is telling the network it is leaving ([`Self::depart_begins`]): its node takes no
    /// more commands, so nothing more is sent.
    departing: std::sync::atomic::AtomicBool,
}

impl Default for Gate {
    fn default() -> Self {
        Gate {
            inner: Mutex::new(State {
                stopping: false,
                hold: None,
                paused_until_ms: None,
                mode: Mode::Full,
                limited_slots: 1,
                always: BTreeSet::new(),
                warm: true,
                warming: false,
                note: Note::default(),
            }),
            epoch: AtomicU64::new(0),
            in_flight: AtomicU32::new(0),
            in_flight_at_ms: AtomicU64::new(0),
            quiet_from_ms: AtomicU64::new(0),
            reported_since_stop: std::sync::atomic::AtomicBool::new(true),
            leave_now: std::sync::atomic::AtomicBool::new(false),
            withdrawn_since_stop: std::sync::atomic::AtomicBool::new(false),
            departing: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl State {
    fn paused(&self, now_ms: u64) -> bool {
        self.paused_until_ms.is_some_and(|u| now_ms < u)
    }
    /// Why nothing at all is served now (warm-up aside), if so.
    fn shut(&self, now_ms: u64) -> Option<Why> {
        if self.stopping {
            Some(Why::Stopping)
        } else if let Some(h) = self.hold {
            Some(Why::Rule(h))
        } else if self.paused(now_ms) {
            Some(Why::Paused)
        } else if self.mode == Mode::Off && self.always.is_empty() {
            Some(Why::Schedule)
        } else {
            None
        }
    }
}

impl Gate {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn changed(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }
    /// Rises on every change.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Why a new request for `model` (its engine name) is refused now, if it is. `private_request`:
    /// it comes from this user's own device or a member of a private group it serves.
    pub fn closed_for(&self, model: &str, private_request: bool, now_ms: u64) -> Option<Why> {
        let s = self.lock();
        if let Some(why) = s.shut(now_ms) {
            return Some(why);
        }
        if !s.warm {
            return Some(Why::Warming);
        }
        if s.always.contains(model) {
            return None;
        }
        match s.mode {
            Mode::Off => Some(Why::Schedule),
            Mode::PrivateOnly if !private_request => Some(Why::PrivateOnly),
            _ => None,
        }
    }
    /// May `model` be announced to everyone now?
    pub fn announces(&self, model: &str, now_ms: u64) -> bool {
        self.closed_for(model, false, now_ms).is_none()
    }
    /// May `model` be advertised to this user's private groups now?
    pub fn adverts(&self, model: &str, now_ms: u64) -> bool {
        self.closed_for(model, true, now_ms).is_none()
    }
    /// Nothing is served to anyone now (so there is nothing to ask the engine about).
    pub fn shut(&self, now_ms: u64) -> bool {
        let s = self.lock();
        s.shut(now_ms).is_some() || !s.warm
    }
    /// Every request is served now, whoever asks and whatever the model (the usual state: the
    /// provider then skips asking the gate about each request before it has a worker).
    pub fn open_to_all(&self, now_ms: u64) -> bool {
        let s = self.lock();
        s.shut(now_ms).is_none() && s.warm && matches!(s.mode, Mode::Full | Mode::Limited)
    }
    /// How many requests run at a time now, of `slots` workers.
    pub fn slots(&self, slots: u32) -> u32 {
        let s = self.lock();
        if s.mode == Mode::Limited { s.limited_slots.clamp(1, slots.max(1)) } else { slots.max(1) }
    }
    pub fn stopping(&self) -> bool {
        self.lock().stopping
    }

    /// Stop without waiting for the answers in flight (the user chose "now"): the agent still tells
    /// the network it is leaving.
    pub fn stop_now(&self) {
        self.leave_now.store(true, Ordering::SeqCst);
        self.stop();
    }

    /// The provider's serve loop says how many requests are in flight, on every pass.
    pub fn report_in_flight(&self, n: u32, now_ms: u64) {
        let was = self.in_flight.swap(n, Ordering::SeqCst);
        if n == 0 && was > 0 {
            self.quiet_from_ms.store(now_ms.max(1), Ordering::SeqCst);
        }
        self.in_flight_at_ms.store(now_ms.max(1), Ordering::SeqCst);
        self.reported_since_stop.store(true, Ordering::SeqCst);
    }
    /// A serve request was admitted now: a stop's quiet moment counts from no earlier than this, so
    /// an answer short enough to start and end between two reports still gets its receipt back.
    pub fn note_admitted(&self, now_ms: u64) {
        self.quiet_from_ms.fetch_max(now_ms.max(1), Ordering::SeqCst);
    }
    /// The last report: how many, and when (0 = the serve loop has never reported).
    pub fn in_flight(&self) -> (u32, u64) {
        (self.in_flight.load(Ordering::SeqCst), self.in_flight_at_ms.load(Ordering::SeqCst))
    }
    /// One look of a stopping agent's wait for its answers to finish. True once the serve loop has
    /// reported since the stop began (so a request it admitted just before the stop is counted),
    /// with nothing in flight, and nothing has been in flight for [`DRAIN_QUIET_MS`] (a finished
    /// answer's receipt has come back): an agent that has been idle that long goes at its next
    /// report, within a serve-loop pass. True at once when the serve loop isn't reporting (not
    /// started yet, or stalled for [`DRAIN_STALE_MS`]): nothing can be waited for.
    pub fn drained(&self, now_ms: u64) -> bool {
        let (n, at) = self.in_flight();
        if self.leave_now.load(Ordering::SeqCst) || at == 0 || now_ms.saturating_sub(at) > DRAIN_STALE_MS {
            return true;
        }
        if n > 0 || !self.reported_since_stop.load(Ordering::SeqCst) {
            return false;
        }
        let quiet_from = self.quiet_from_ms.load(Ordering::SeqCst);
        quiet_from == 0 || now_ms.saturating_sub(quiet_from) >= DRAIN_QUIET_MS
    }

    /// The provider's serve loop has withdrawn what it had announced (a pass while the gate is shut).
    /// Counts for a stop only once the stop has begun.
    pub fn note_withdrawn(&self) {
        if self.stopping() {
            self.withdrawn_since_stop.store(true, Ordering::SeqCst);
        }
    }
    /// One look of a stopping provider's wait for its withdrawal pass, before it tells the network
    /// it is leaving (12 Dec 2026, Linux run L6 finding 6: the departure closed the node's commands
    /// first, and the withdrawal failed with "swarm event loop not running"; the bootstrap's
    /// registry acts on a withdrawal at once, on a departure only 30 s after the connection goes).
    /// True once that pass has run since the stop began, and at once when the serve loop isn't
    /// reporting (not started yet, or stalled for [`DRAIN_STALE_MS`]): nothing can be waited for.
    pub fn withdrawn(&self, now_ms: u64) -> bool {
        let (_, at) = self.in_flight();
        at == 0 || now_ms.saturating_sub(at) > DRAIN_STALE_MS || self.withdrawn_since_stop.load(Ordering::SeqCst)
    }
    /// The agent begins telling the network it is leaving: from now on nothing more is sent.
    pub fn depart_begins(&self) {
        self.departing.store(true, Ordering::SeqCst);
    }
    /// See [`Self::depart_begins`].
    pub fn departing(&self) -> bool {
        self.departing.load(Ordering::SeqCst)
    }

    /// A gateway's request starts. A gateway counts its requests as each starts and ends (there is
    /// no serve loop to report them): false once it is stopping, and the request isn't counted (the
    /// caller refuses it). Counted before the check, so a stop that begins meanwhile sees it.
    pub fn begin_request(&self) -> bool {
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        if self.stopping() {
            self.uncount();
            return false;
        }
        true
    }
    /// A request [`Self::begin_request`] took has ended (its answer sent whole, or its caller gone):
    /// a stop's quiet moment counts from the last such end, so the receipt that follows it goes out.
    pub fn end_request(&self, now_ms: u64) {
        self.quiet_from_ms.fetch_max(now_ms.max(1), Ordering::SeqCst);
        self.uncount();
    }
    fn uncount(&self) {
        let _ = self.in_flight.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
    }
    /// [`Self::drained`] for a gateway (requests counted by [`Self::begin_request`]): nothing in
    /// flight and nothing has ended for [`DRAIN_QUIET_MS`]; at once for "leave now".
    pub fn requests_drained(&self, now_ms: u64) -> bool {
        if self.leave_now.load(Ordering::SeqCst) {
            return true;
        }
        let quiet_from = self.quiet_from_ms.load(Ordering::SeqCst);
        self.in_flight.load(Ordering::SeqCst) == 0 && (quiet_from == 0 || now_ms.saturating_sub(quiet_from) >= DRAIN_QUIET_MS)
    }

    /// Pause until `until_ms` (unix ms), or until resumed with `None`.
    pub fn pause(&self, until_ms: Option<u64>) {
        let mut s = self.lock();
        s.paused_until_ms = Some(until_ms.unwrap_or(UNTIL_RESUMED));
        s.warm = false;
        s.warming = false;
        drop(s);
        self.changed();
    }
    /// End a manual pause. The rules and the timetable still apply.
    pub fn resume(&self) {
        self.lock().paused_until_ms = None;
        self.changed();
    }
    /// Take nothing new from now on; the caller exits once what runs has finished.
    pub fn stop(&self) {
        let mut s = self.lock();
        if !s.stopping {
            self.reported_since_stop.store(false, Ordering::SeqCst);
            self.withdrawn_since_stop.store(false, Ordering::SeqCst);
        }
        s.stopping = true;
        drop(s);
        self.changed();
    }
    /// A rule starts or stops holding sharing.
    pub fn set_hold(&self, hold: Option<Hold>) {
        let mut s = self.lock();
        if s.hold == hold {
            return;
        }
        s.hold = hold;
        if hold.is_some() {
            s.warm = false;
            s.warming = false;
        }
        drop(s);
        self.changed();
    }
    /// The timetable's mode now, how many requests Limited allows, and the models that ignore it.
    pub fn set_timetable(&self, mode: Mode, limited_slots: u32, always: BTreeSet<String>) {
        let mut s = self.lock();
        if s.mode == mode && s.limited_slots == limited_slots.max(1) && s.always == always {
            return;
        }
        s.mode = mode;
        s.limited_slots = limited_slots.max(1);
        s.always = always;
        if s.mode == Mode::Off && s.always.is_empty() {
            s.warm = false;
            s.warming = false;
        }
        drop(s);
        self.changed();
    }
    /// What the status line says beside the state.
    pub fn set_note(&self, note: Note) {
        let mut s = self.lock();
        if s.note != note {
            s.note = note;
            drop(s);
            self.changed();
        }
    }

    /// Called on every pass of the serve loop: a pause that has run out ends, and the gate says
    /// whether the engine must be warmed now (true once per opening: the caller warms it, then
    /// calls [`Self::warmed`]).
    pub fn tick(&self, now_ms: u64) -> bool {
        let mut s = self.lock();
        let mut changed = false;
        if s.paused_until_ms.is_some_and(|u| now_ms >= u) {
            s.paused_until_ms = None;
            changed = true;
        }
        let warm_now = s.shut(now_ms).is_none() && !s.warm && !s.warming;
        if warm_now {
            s.warming = true;
        }
        drop(s);
        if changed {
            self.changed();
        }
        warm_now
    }
    /// The timetable opens soon: warm the engine now, so the models are listed on the hour. True
    /// when the caller must warm it (then call [`Self::warmed`]); only while nothing but the
    /// timetable keeps sharing shut.
    pub fn prewarm(&self, now_ms: u64) -> bool {
        let mut s = self.lock();
        if matches!(s.shut(now_ms), Some(Why::Schedule)) && !s.warm && !s.warming {
            s.warming = true;
            true
        } else {
            false
        }
    }
    /// The engine has answered a warm-up request (or the wait for it ran out): open.
    pub fn warmed(&self) {
        let mut s = self.lock();
        if s.warming {
            s.warming = false;
            s.warm = true;
            drop(s);
            self.changed();
        }
    }

    pub fn view(&self, now_ms: u64) -> GateView {
        let s = self.lock();
        let state = match s.shut(now_ms) {
            Some(Why::Stopping) => "stopping",
            Some(Why::Rule(_)) => "held",
            Some(Why::Paused) => "paused",
            Some(_) => "off_by_schedule",
            None if !s.warm => "warming",
            None => match s.mode {
                Mode::PrivateOnly => "private_only",
                Mode::Limited => "limited",
                Mode::Off => "off_by_schedule", // only "always share" models are served
                Mode::Full => "open",
            },
        };
        GateView {
            state,
            paused_until_ms: s.paused_until_ms.filter(|u| now_ms < *u && *u != UNTIL_RESUMED),
            hold: s.hold,
            mode: s.mode,
            limited_slots: s.limited_slots,
            in_flight: self.in_flight.load(Ordering::SeqCst),
            note: s.note.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stop waits for what is in flight, then for a quiet moment; it doesn't wait for a serve loop
    /// that isn't running.
    #[test]
    fn a_stop_waits_for_what_is_in_flight_and_then_a_quiet_moment() {
        let g = Gate::default();
        assert!(g.drained(1_000), "no serve loop yet: nothing to wait for");
        g.report_in_flight(2, 1_000);
        assert!(!g.drained(1_100));
        g.report_in_flight(0, 1_200);
        assert!(!g.drained(1_200), "just went quiet");
        g.report_in_flight(1, 1_500);
        assert!(!g.drained(1_500), "one more was already admitted");
        g.report_in_flight(0, 1_700);
        assert!(!g.drained(1_700));
        g.report_in_flight(0, 1_700 + DRAIN_QUIET_MS - 1);
        assert!(!g.drained(1_700 + DRAIN_QUIET_MS - 1));
        g.report_in_flight(0, 1_700 + DRAIN_QUIET_MS);
        assert!(g.drained(1_700 + DRAIN_QUIET_MS));
        assert_eq!(g.view(1).in_flight, 0);
        // A serve loop that stopped reporting is not waited for.
        let g = Gate::default();
        g.report_in_flight(3, 1_000);
        assert!(!g.drained(1_000 + DRAIN_STALE_MS));
        assert!(g.drained(1_001 + DRAIN_STALE_MS));
        // "Stop now" doesn't wait.
        let g = Gate::default();
        g.report_in_flight(3, 1_000);
        g.stop();
        assert!(!g.drained(1_001));
        g.stop_now();
        assert!(g.drained(1_001) && g.stopping());
    }

    /// 12 Dec 2026 (Linux run L6, finding 6): a stopping provider tells the network it is leaving only
    /// once its serve loop's withdrawal pass has run since the stop, not before; a pass before the
    /// stop doesn't count; a serve loop that isn't reporting isn't waited for.
    #[test]
    fn a_stop_departs_after_the_withdrawal_pass() {
        let g = Gate::default();
        assert!(g.withdrawn(1_000), "no serve loop yet: nothing to wait for");
        g.report_in_flight(0, 1_000);
        g.note_withdrawn();
        g.stop();
        assert!(!g.withdrawn(1_100), "a pass before the stop doesn't count");
        g.report_in_flight(0, 1_200);
        assert!(!g.withdrawn(1_200), "reported, but hasn't withdrawn yet");
        g.note_withdrawn();
        assert!(g.withdrawn(1_200));
        // "Now" doesn't skip it: it is one serve-loop pass.
        let g = Gate::default();
        g.report_in_flight(0, 1_000);
        g.stop_now();
        assert!(g.drained(1_001) && !g.withdrawn(1_001));
        g.note_withdrawn();
        assert!(g.withdrawn(1_001));
        // A serve loop that stopped reporting is not waited for.
        let g = Gate::default();
        g.report_in_flight(0, 1_000);
        g.stop();
        assert!(!g.withdrawn(1_000 + DRAIN_STALE_MS));
        assert!(g.withdrawn(1_001 + DRAIN_STALE_MS));
        // Leaving.
        assert!(!g.departing());
        g.depart_begins();
        assert!(g.departing());
    }

    /// 11 Dec 2026: a stop of an agent that has been idle goes at the serve loop's next report, not
    /// [`DRAIN_QUIET_MS`] after the stop (that wait, with the departure's flush, outlasted the
    /// desktop app's 2.5 s grace, so an ordinary stop was killed).
    #[test]
    fn an_idle_agent_stops_at_its_next_report_not_a_quiet_wait_later() {
        let g = Gate::default();
        g.report_in_flight(0, 1_000);
        g.report_in_flight(0, 1_500);
        g.stop();
        assert!(!g.drained(1_600), "the serve loop hasn't reported since the stop: something may have been admitted");
        g.report_in_flight(0, 1_900);
        assert!(g.drained(1_900), "idle all along: nothing to wait for");
    }

    /// The quiet moment still follows an answer: counted from when it finished, so its receipt is
    /// back, whether the stop came before or after.
    #[test]
    fn the_quiet_moment_counts_from_the_last_answer() {
        let g = Gate::default();
        g.report_in_flight(1, 10_000);
        g.report_in_flight(0, 10_500);
        g.stop();
        g.report_in_flight(0, 11_000);
        assert!(!g.drained(11_000), "an answer finished 0.5 s ago");
        g.report_in_flight(0, 10_500 + DRAIN_QUIET_MS);
        assert!(g.drained(10_500 + DRAIN_QUIET_MS));
        // Long finished when the stop came: the next report is enough.
        let g = Gate::default();
        g.report_in_flight(2, 1_000);
        g.report_in_flight(0, 2_000);
        g.report_in_flight(0, 9_000);
        g.stop();
        assert!(!g.drained(9_100));
        g.report_in_flight(0, 9_400);
        assert!(g.drained(9_400));
        // A second stop doesn't make it wait for another report.
        g.stop();
        assert!(g.drained(9_450));
        // An answer that started and ended between two reports (never seen in flight): the quiet
        // moment counts from its admission.
        let g = Gate::default();
        g.report_in_flight(0, 1_000);
        g.note_admitted(1_100);
        g.report_in_flight(0, 1_500);
        g.stop();
        g.report_in_flight(0, 1_600);
        assert!(!g.drained(1_600), "admitted 0.5 s ago");
        g.report_in_flight(0, 1_100 + DRAIN_QUIET_MS);
        assert!(g.drained(1_100 + DRAIN_QUIET_MS));
    }

    /// 11 Dec 2026 (second change): a gateway counts its requests as they start and end. A stop
    /// refuses new ones, waits for those in flight and a quiet moment after the last (its receipt),
    /// and doesn't wait at all for "leave now"; refused requests never delay it.
    #[test]
    fn a_gateways_stop_waits_for_its_requests_and_refuses_new_ones() {
        let g = Gate::default();
        assert!(g.requests_drained(1_000), "never used: nothing to wait for");
        assert!(g.begin_request() && g.begin_request());
        g.stop();
        assert!(!g.begin_request(), "stopping: a new request is refused");
        assert_eq!(g.view(1).in_flight, 2, "a refused request isn't counted");
        assert!(!g.requests_drained(5_000), "two in flight");
        g.end_request(5_000);
        assert!(!g.requests_drained(5_000 + DRAIN_QUIET_MS), "one still in flight");
        g.end_request(6_000);
        assert!(!g.requests_drained(6_000 + DRAIN_QUIET_MS - 1), "the last ended just now: its receipt goes out first");
        // Refused requests keep coming (a client polling): they don't hold the stop up.
        assert!(!g.begin_request());
        assert!(g.requests_drained(6_000 + DRAIN_QUIET_MS));
        // Idle long before the stop: it goes at once.
        let g = Gate::default();
        assert!(g.begin_request());
        g.end_request(1_000);
        g.stop();
        assert!(g.requests_drained(1_000 + DRAIN_QUIET_MS));
        // "Leave now" doesn't wait for what is in flight.
        let g = Gate::default();
        assert!(g.begin_request());
        g.stop();
        assert!(!g.requests_drained(1));
        g.stop_now();
        assert!(g.requests_drained(1));
    }

    fn always(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    /// The order of the four: stop, then a rule, then a manual pause, then the timetable. A manual
    /// Resume never beats a rule; a pause that has run out ends by itself.
    #[test]
    fn stop_beats_rules_beat_a_pause_beats_the_timetable() {
        let g = Gate::default();
        assert_eq!(g.closed_for("m", false, 1), None, "open by default");
        g.set_timetable(Mode::Off, 1, BTreeSet::new());
        assert_eq!(g.closed_for("m", false, 1), Some(Why::Schedule));
        g.pause(Some(1_000));
        assert_eq!(g.closed_for("m", false, 1), Some(Why::Paused));
        g.set_hold(Some(Hold::Battery));
        assert_eq!(g.closed_for("m", false, 1), Some(Why::Rule(Hold::Battery)));
        g.resume();
        assert_eq!(g.closed_for("m", false, 1), Some(Why::Rule(Hold::Battery)), "Resume doesn't beat a rule");
        g.stop();
        assert_eq!(g.closed_for("m", false, 1), Some(Why::Stopping));
        assert!(g.stopping());

        let g = Gate::default();
        g.pause(Some(1_000));
        assert!(g.shut(999));
        assert!(!g.tick(999), "still paused: nothing to warm");
        assert!(g.tick(1_000), "the pause ran out: warm the engine, once");
        assert!(!g.tick(1_001), "already warming");
        assert_eq!(g.closed_for("m", false, 1_001), Some(Why::Warming), "not open until it has answered");
        g.warmed();
        assert_eq!(g.closed_for("m", false, 1_001), None);
        assert_eq!(g.view(1_001).state, "open");
    }

    /// Opening again always waits for the warm-up: after a pause, after a rule lets go, after an Off
    /// hour. Closing in the middle of a warm-up cancels it.
    #[test]
    fn every_reopening_waits_for_the_engine() {
        let g = Gate::default();
        for close in 0..3 {
            match close {
                0 => g.pause(None),
                1 => g.set_hold(Some(Hold::InUse)),
                _ => g.set_timetable(Mode::Off, 1, BTreeSet::new()),
            }
            assert!(g.shut(5), "closed ({close})");
            assert!(!g.tick(5), "nothing to warm while closed");
            match close {
                0 => g.resume(),
                1 => g.set_hold(None),
                _ => g.set_timetable(Mode::Full, 1, BTreeSet::new()),
            }
            assert!(g.shut(5), "not open before the warm-up ({close})");
            assert!(g.tick(5), "warm it ({close})");
            g.warmed();
            assert!(!g.shut(5), "open ({close})");
        }
        // A pause during a warm-up: the late "warmed" opens nothing.
        g.pause(None);
        g.resume();
        assert!(g.tick(5));
        g.pause(None);
        g.warmed();
        assert_eq!(g.closed_for("m", false, 5), Some(Why::Paused));
        g.resume();
        assert_eq!(g.closed_for("m", false, 5), Some(Why::Warming), "and the next opening warms again");
        assert!(g.tick(5));
    }

    /// The timetable's modes: Off serves nothing but "always share" models; Private only serves this
    /// user's devices and groups and announces nothing; Limited runs fewer at a time. "Always share"
    /// ignores the timetable, never a rule or a pause.
    #[test]
    fn the_timetables_modes_and_always_share() {
        let g = Gate::default();
        g.set_timetable(Mode::PrivateOnly, 2, BTreeSet::new());
        assert_eq!(g.closed_for("m", false, 1), Some(Why::PrivateOnly));
        assert_eq!(g.closed_for("m", true, 1), None, "a group member is served");
        assert!(!g.announces("m", 1) && g.adverts("m", 1));
        assert_eq!(g.view(1).state, "private_only");
        assert_eq!(g.slots(8), 8);

        g.set_timetable(Mode::Limited, 2, BTreeSet::new());
        assert_eq!(g.closed_for("m", false, 1), None);
        assert_eq!((g.slots(8), g.slots(1)), (2, 1), "never more than there are workers");
        assert_eq!(g.view(1).state, "limited");

        g.set_timetable(Mode::Off, 2, always(&["keep"]));
        assert!(!g.shut(1), "one model is still served");
        assert_eq!(g.closed_for("keep", false, 1), None);
        assert_eq!(g.closed_for("m", false, 1), Some(Why::Schedule));
        assert!(g.announces("keep", 1) && !g.announces("m", 1) && !g.adverts("m", 1));
        g.set_hold(Some(Hold::Hot));
        assert_eq!(g.closed_for("keep", false, 1), Some(Why::Rule(Hold::Hot)), "a rule holds it too");
        g.set_hold(None);
        g.pause(None);
        assert_eq!(g.closed_for("keep", false, 1), Some(Why::Paused), "and so does a pause");
    }

    /// Every change raises the epoch (the serve loop then announces or withdraws at once); setting
    /// the same thing again doesn't.
    #[test]
    fn changes_raise_the_epoch_once() {
        let g = Gate::default();
        let mut last = g.epoch();
        let mut rose = |g: &Gate| { let e = g.epoch(); let r = e > last; last = e; r };
        g.set_hold(Some(Hold::Battery));
        assert!(rose(&g));
        g.set_hold(Some(Hold::Battery));
        assert!(!rose(&g));
        g.set_timetable(Mode::Limited, 3, BTreeSet::new());
        assert!(rose(&g));
        g.set_timetable(Mode::Limited, 3, BTreeSet::new());
        assert!(!rose(&g));
        g.set_note(Note { schedule_on: true, ..Default::default() });
        assert!(rose(&g));
        g.set_note(Note { schedule_on: true, ..Default::default() });
        assert!(!rose(&g));
        g.pause(Some(10));
        assert!(rose(&g));
        assert_eq!(g.view(5).paused_until_ms, Some(10));
        g.tick(10);
        assert!(rose(&g), "the pause running out is a change");
        g.pause(None);
        assert_eq!(g.view(5).paused_until_ms, None, "until resumed: no time to show");
        assert_eq!(g.view(5).state, "held", "the battery rule still holds it, and says so first");
        g.set_hold(None);
        assert_eq!(g.view(5).state, "paused");
    }
}
