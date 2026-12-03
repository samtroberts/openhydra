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

//! How far this machine's clock is from its bootstrap's (1 Dec 2026).
//!
//! A provider record carries the time it was signed, and every node refuses one dated more than
//! [`crate::dht::MAX_RECORD_FUTURE_MS`] ahead of its own clock or older than
//! [`crate::dht::MAX_RECORD_AGE_MS`]. So a provider whose clock is off far enough has its
//! announcements refused everywhere, and nothing told it. Each registry reply from a bootstrap now
//! carries the bootstrap's time (`RegistryReply::server_time_ms`); the node compares it with its own
//! and says so: a warning past [`WARN_MS`], an error once its records would be refused. It never
//! corrects its own clock: a wrong or hostile bootstrap can only cause a false warning.
//!
//! The comparison ignores the reply's travel time: the thresholds are minutes, a round trip is
//! well under a second.

use std::time::{Duration, Instant};

/// Past this, a warning: no record is refused yet, but the clock is drifting.
pub const WARN_MS: u64 = 120_000;
/// A clock this far ahead signs records others take as dated in the future, and refuse.
pub const ERROR_AHEAD_MS: u64 = crate::dht::MAX_RECORD_FUTURE_MS;
/// A clock this far behind sees every record others sign as dated in the future, and refuses them:
/// a consumer finds no provider (review 1 Dec: the limit here was 7.5 min, which only fit what a
/// provider's own records go through; refusing what comes in starts sooner). A provider behind by
/// as much also has its own records look up to 5 min old to others, still inside their 10 min limit.
pub const ERROR_BEHIND_MS: u64 = crate::dht::MAX_RECORD_FUTURE_MS;
/// How often a node that holds its connections checks (a sleeping consumer's model-list pulls
/// check it for free).
pub const CHECK_EVERY: Duration = Duration::from_secs(3600);

/// Where the clock stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SkewState {
    /// Not compared yet.
    #[default]
    Unknown,
    Ok,
    /// Off by more than [`WARN_MS`].
    Warn,
    /// Off far enough that this node's announcements are refused.
    Error,
}

impl SkewState {
    pub fn as_str(self) -> &'static str {
        match self {
            SkewState::Unknown => "unknown",
            SkewState::Ok => "ok",
            SkewState::Warn => "warn",
            SkewState::Error => "error",
        }
    }
}

/// The state for a skew of `skew_ms` (this machine's time minus the bootstrap's: positive when
/// this clock is ahead).
pub fn classify(skew_ms: i64) -> SkewState {
    if skew_ms > ERROR_AHEAD_MS as i64 || skew_ms < -(ERROR_BEHIND_MS as i64) {
        SkewState::Error
    } else if skew_ms.unsigned_abs() > WARN_MS {
        SkewState::Warn
    } else {
        SkewState::Ok
    }
}

/// The last comparison, and when the next check is due.
#[derive(Debug, Default)]
pub struct ClockSkew {
    /// This machine's time minus the bootstrap's, at the last reply that carried one.
    pub skew_ms: Option<i64>,
    pub state: SkewState,
    /// When the next check goes to the home bootstrap (none: not due).
    pub next_check: Option<Instant>,
}

impl ClockSkew {
    /// A bootstrap's reply said its time was `server_ms` when ours was `local_ms`. Returns the
    /// previous state when it changed (for one log line per change).
    pub fn observe(&mut self, local_ms: u64, server_ms: u64) -> Option<SkewState> {
        // In i128: a bogus time (2^63 and up) overflowed the i64 subtraction (review 1 Dec).
        let skew = (local_ms as i128 - server_ms as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        self.skew_ms = Some(skew);
        let state = classify(skew);
        let before = std::mem::replace(&mut self.state, state);
        (before != state).then_some(before)
    }

    /// A check is due now (a home bootstrap just connected).
    pub fn check_soon(&mut self, now: Instant) {
        self.next_check = Some(now);
    }

    /// Whether a check is due at `now`; if so, the next is set [`CHECK_EVERY`] later.
    pub fn take_due(&mut self, now: Instant) -> bool {
        if self.next_check.is_some_and(|at| now >= at) {
            self.next_check = Some(now + CHECK_EVERY);
            return true;
        }
        false
    }
}

/// How far off, in words, for the log.
pub fn describe(skew_ms: i64) -> String {
    let secs = skew_ms.unsigned_abs() / 1000;
    let way = if skew_ms >= 0 { "ahead of" } else { "behind" };
    format!("this machine's clock is {secs} s {way} the bootstrap's")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_thresholds_follow_the_record_limits() {
        assert_eq!(classify(0), SkewState::Ok);
        assert_eq!(classify(WARN_MS as i64), SkewState::Ok);
        assert_eq!(classify(WARN_MS as i64 + 1), SkewState::Warn);
        assert_eq!(classify(-(WARN_MS as i64) - 1), SkewState::Warn);
        // Ahead: refused past the future limit (5 min).
        assert_eq!(classify(ERROR_AHEAD_MS as i64), SkewState::Warn);
        assert_eq!(classify(ERROR_AHEAD_MS as i64 + 1), SkewState::Error);
        // Behind: past 5 min every record from others looks dated in the future, and is refused.
        assert_eq!(ERROR_BEHIND_MS, 300_000);
        assert_eq!(classify(-(ERROR_BEHIND_MS as i64)), SkewState::Warn);
        assert_eq!(classify(-(ERROR_BEHIND_MS as i64) - 1), SkewState::Error);
    }

    #[test]
    fn a_change_of_state_is_reported_once() {
        let mut c = ClockSkew::default();
        assert_eq!(c.state, SkewState::Unknown);
        assert_eq!(c.observe(1_000_000, 1_000_500), Some(SkewState::Unknown), "first comparison");
        assert_eq!(c.state, SkewState::Ok);
        assert_eq!(c.skew_ms, Some(-500));
        assert_eq!(c.observe(1_000_000, 1_000_600), None, "still ok: nothing to say");
        assert_eq!(c.observe(1_000_000 + 400_000, 1_000_000), Some(SkewState::Ok), "now 400 s ahead");
        assert_eq!(c.state, SkewState::Error);
        assert_eq!(c.observe(1_000_000, 1_000_000), Some(SkewState::Error), "fixed");
        assert_eq!(c.state, SkewState::Ok);
    }

    /// Review 1 Dec: a bogus bootstrap time doesn't overflow (it panicked a debug build).
    #[test]
    fn a_bogus_time_is_an_error_not_a_crash() {
        let mut c = ClockSkew::default();
        c.observe(1_000, u64::MAX);
        assert_eq!(c.state, SkewState::Error);
        assert!(c.skew_ms.unwrap() < 0);
        c.observe(u64::MAX, 0);
        assert_eq!(c.state, SkewState::Error);
    }

    #[test]
    fn checks_come_when_asked_and_then_hourly() {
        let t0 = Instant::now();
        let mut c = ClockSkew::default();
        assert!(!c.take_due(t0), "nothing due until a home connects");
        c.check_soon(t0);
        assert!(c.take_due(t0));
        assert!(!c.take_due(t0 + Duration::from_secs(60)));
        assert!(c.take_due(t0 + CHECK_EVERY));
        // A new home: checked at once, whatever the hour says.
        c.check_soon(t0 + CHECK_EVERY + Duration::from_secs(5));
        assert!(c.take_due(t0 + CHECK_EVERY + Duration::from_secs(5)));
    }

    #[test]
    fn the_message_says_which_way() {
        assert_eq!(describe(400_000), "this machine's clock is 400 s ahead of the bootstrap's");
        assert_eq!(describe(-90_000), "this machine's clock is 90 s behind the bootstrap's");
    }
}
