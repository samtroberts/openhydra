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

//! The sharing timetable (sharing scheduler, stages 2 and 3): a week of hours, each one Full, Off,
//! Light or Private only, kept in a named time zone, with the rules that cap it (not on battery,
//! not while the computer is in use, …).
//!
//! The file is `schedule.json`. The desktop app writes `~/.openhydra/schedule.json` and passes it to
//! its provider; a headless provider names one with `--schedule-file`, and a bare `provide` never
//! picks one up. Nothing here is ever sent to the network.
//!
//! ```json
//! {
//!   "version": 1,
//!   "enabled": true,
//!   "timezone": "Europe/Berlin",
//!   "week": {
//!     "mon": "FFFFFFFFOOOOOOOOOOFFFFFF", "tue": "FFFFFFFFOOOOOOOOOOFFFFFF",
//!     "wed": "FFFFFFFFOOOOOOOOOOFFFFFF", "thu": "FFFFFFFFOOOOOOOOOOFFFFFF",
//!     "fri": "FFFFFFFFOOOOOOOOOOFFFFFF", "sat": "FFFFFFFFFFFFFFFFFFFFFFFF",
//!     "sun": "FFFFFFFFFFFFFFFFFFFFFFFF"
//!   },
//!   "rules": { "not_on_battery": true, "not_while_in_use": true, "quiet_minutes": 10 }
//! }
//! ```
//!
//! Each day is 24 letters, one per hour from midnight: `F` share, `O` off, `L` light sharing (fewer
//! requests at a time), `P` private only (this user's devices and groups). The hour is the wall
//! clock's in `timezone`: when clocks go forward the skipped hour's letter never applies, and when
//! they go back the repeated hour uses its letter twice. `enabled: false` keeps the week but puts
//! none of it in force; the rules apply either way.
//!
//! The mode is worked out from the clock every time it is asked for (the provider's loop asks twice
//! a second), so there is no timer to drift and sleep, wake and clock changes need no special case.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::gate::{Gate, Hold, Mode, Note};

/// The file format this build reads and writes.
pub const FILE_VERSION: u32 = 1;
/// Sharing closes this long before an Off hour, so answers are finished by the hour.
pub const EARLY_CLOSE_MS: u64 = 5 * 60_000;
/// The engine is warmed this long before an hour that opens, so the models are listed on the hour.
pub const PREWARM_MS: u64 = 2 * 60_000;
/// "Not while I'm using this computer": sharing resumes after this many quiet minutes, by default.
pub const DEFAULT_QUIET_MINUTES: u32 = 10;
/// The largest schedule file read (a week and a few settings: well under this).
const MAX_FILE_BYTES: u64 = 64 * 1024;

const DAYS: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

/// `schedule.json` as written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleFile {
    pub version: u32,
    /// The week is in force. Off: sharing follows the Share switch alone (the rules still apply).
    #[serde(default)]
    pub enabled: bool,
    /// The IANA name of the zone the week's hours are in, e.g. `Asia/Kolkata`.
    pub timezone: String,
    pub week: Week,
    #[serde(default)]
    pub rules: Rules,
    /// In a Light (`L`) hour, how many requests are answered at a time.
    #[serde(default = "one")]
    pub light_requests: u32,
    /// Models (engine names) shared whatever the week says. The rules and a pause still apply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub always_share: Vec<String>,
    /// Models larger than this many GB aren't offered (unset: no cap).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_cap_gb: Option<f64>,
}

fn one() -> u32 {
    1
}

/// The seven days, Monday first; each is 24 letters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Week {
    pub mon: String,
    pub tue: String,
    pub wed: String,
    pub thu: String,
    pub fri: String,
    pub sat: String,
    pub sun: String,
}

impl Week {
    /// Every hour of every day the same letter.
    pub fn all(letter: char) -> Week {
        let day = letter.to_string().repeat(24);
        Week { mon: day.clone(), tue: day.clone(), wed: day.clone(), thu: day.clone(), fri: day.clone(), sat: day.clone(), sun: day }
    }
    fn days(&self) -> [&str; 7] {
        [&self.mon, &self.tue, &self.wed, &self.thu, &self.fri, &self.sat, &self.sun]
    }
}

/// The rules. They cap the week, a manual Resume and "always share" models. All off unless the file
/// turns them on (the app turns the first two on for a new sharer; a file written by hand for a
/// server must not hold sharing because nobody said otherwise).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Rules {
    /// Hold while this computer runs on its battery.
    pub not_on_battery: bool,
    /// Hold while this computer is in use (keyboard, mouse, touch), and for `quiet_minutes` after.
    /// Where input activity can't be read, the computer counts as in use, and the status says so.
    pub not_while_in_use: bool,
    pub quiet_minutes: u32,
    /// Hold while the processor is slowed down because of heat.
    pub not_when_hot: bool,
    /// Hold while the camera or microphone is in use.
    pub not_in_a_call: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Rules { not_on_battery: false, not_while_in_use: false, quiet_minutes: DEFAULT_QUIET_MINUTES, not_when_hot: false, not_in_a_call: false }
    }
}

impl ScheduleFile {
    /// What the app starts a new sharer with: the week not in force and painted "always on", in
    /// `timezone`, with "not on battery" on and "not while in use" on where `can_read_input`.
    pub fn starting(timezone: &str, can_read_input: bool) -> ScheduleFile {
        ScheduleFile {
            version: FILE_VERSION,
            enabled: false,
            timezone: timezone.to_string(),
            week: Week::all('F'),
            rules: Rules { not_on_battery: true, not_while_in_use: can_read_input, ..Rules::default() },
            light_requests: 1,
            always_share: Vec::new(),
            memory_cap_gb: None,
        }
    }
}

/// A checked schedule, ready to be asked the mode at a time.
#[derive(Debug, Clone)]
pub struct Schedule {
    pub file: ScheduleFile,
    tz: jiff::tz::TimeZone,
    grid: [[Mode; 24]; 7],
}

/// The letter of a mode, and back.
pub fn mode_letter(mode: Mode) -> char {
    match mode {
        Mode::Full => 'F',
        Mode::Off => 'O',
        Mode::Limited => 'L',
        Mode::PrivateOnly => 'P',
    }
}
fn letter_mode(c: char) -> Option<Mode> {
    Some(match c {
        'F' => Mode::Full,
        'O' => Mode::Off,
        'L' => Mode::Limited,
        'P' => Mode::PrivateOnly,
        _ => return None,
    })
}

/// The time zone named `name`, or why not.
pub fn time_zone(name: &str) -> Result<jiff::tz::TimeZone, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("the schedule has no time zone (\"timezone\": an IANA name such as Europe/Berlin)".into());
    }
    jiff::tz::TimeZone::get(name).map_err(|_| format!("unknown time zone '{}' (use an IANA name such as Europe/Berlin or Asia/Kolkata)", name.chars().take(64).collect::<String>()))
}

/// This computer's own time zone, by its IANA name (None when the system doesn't say).
pub fn system_time_zone() -> Option<String> {
    jiff::tz::TimeZone::try_system().ok().and_then(|tz| tz.iana_name().map(str::to_string))
}

impl Schedule {
    /// Check `file` and compile it. The error says what to fix.
    pub fn from_file(file: ScheduleFile) -> Result<Schedule, String> {
        if file.version != FILE_VERSION {
            return Err(if file.version > FILE_VERSION {
                format!("the schedule is version {}, newer than this agent understands ({FILE_VERSION}); update the agent", file.version)
            } else {
                format!("the schedule is version {}; this agent reads version {FILE_VERSION}", file.version)
            });
        }
        let tz = time_zone(&file.timezone)?;
        let mut grid = [[Mode::Full; 24]; 7];
        for (d, (name, day)) in DAYS.iter().zip(file.week.days()).enumerate() {
            let letters: Vec<char> = day.chars().collect();
            if letters.len() != 24 {
                return Err(format!("\"{name}\" has {} letters; a day is 24, one for each hour from midnight", letters.len()));
            }
            for (h, c) in letters.into_iter().enumerate() {
                grid[d][h] = letter_mode(c).ok_or_else(|| {
                    format!("\"{name}\": '{}' at hour {h} isn't one of F (share), O (off), L (light sharing), P (private only)", c.escape_default())
                })?;
            }
        }
        if !(1..=240).contains(&file.rules.quiet_minutes) {
            return Err(format!("\"quiet_minutes\" is {}; it must be from 1 to 240", file.rules.quiet_minutes));
        }
        if !(1..=64).contains(&file.light_requests) {
            return Err(format!("\"light_requests\" is {}; it must be from 1 to 64", file.light_requests));
        }
        if file.always_share.len() > 256 || file.always_share.iter().any(|m| m.trim().is_empty() || m.len() > 512) {
            return Err("\"always_share\" lists up to 256 model names, none empty".into());
        }
        if file.memory_cap_gb.is_some_and(|gb| !(gb.is_finite() && (0.5..=4096.0).contains(&gb))) {
            return Err("\"memory_cap_gb\" must be from 0.5 to 4096 (leave it out for no cap)".into());
        }
        Ok(Schedule { file, tz, grid })
    }

    /// Read schedule JSON. A JSON mistake is reported with its line and column.
    pub fn parse(text: &str) -> Result<Schedule, String> {
        let file: ScheduleFile = serde_json::from_str(crate::bom::strip(text)).map_err(|e| format!("the schedule isn't valid: {e}"))?;
        Schedule::from_file(file)
    }

    /// Read and check the file at `path`.
    pub fn load(path: &Path) -> Result<Schedule, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("can't read the schedule {}: {e}", path.display()))?;
        if meta.len() > MAX_FILE_BYTES {
            return Err(format!("the schedule {} is {} bytes; a schedule is a few hundred", path.display(), meta.len()));
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("can't read the schedule {}: {e}", path.display()))?;
        Schedule::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The week's letter for the wall-clock hour of `ms` (unix ms) in the schedule's zone.
    pub fn cell_at(&self, ms: u64) -> Mode {
        let Ok(ts) = jiff::Timestamp::from_millisecond(i64::try_from(ms).unwrap_or(i64::MAX)) else { return Mode::Full };
        let at = ts.to_zoned_datetime(self.tz.clone());
        let day = usize::try_from(at.weekday().to_monday_zero_offset()).unwrap_or(0).min(6);
        let hour = usize::try_from(at.hour()).unwrap_or(0).min(23);
        self.grid[day][hour]
    }

    /// The mode in force at `ms`: Full while the week isn't enabled; otherwise the hour's letter,
    /// except that sharing closes [`EARLY_CLOSE_MS`] before an Off hour.
    pub fn mode_at(&self, ms: u64) -> Mode {
        if !self.file.enabled {
            return Mode::Full;
        }
        let now = self.cell_at(ms);
        if now != Mode::Off && self.cell_at(ms.saturating_add(EARLY_CLOSE_MS)) == Mode::Off {
            Mode::Off
        } else {
            now
        }
    }

    /// When the mode next changes after `ms`, and to what; None when it never does (the week isn't
    /// enabled, or every hour is the same). Changes fall on 5-minute marks (hours, and 5 minutes
    /// before an Off hour, in zones whose offsets are whole quarters of an hour).
    pub fn next_change(&self, ms: u64) -> Option<(u64, Mode)> {
        if !self.file.enabled {
            return None;
        }
        const STEP: u64 = 5 * 60_000;
        let now = self.mode_at(ms);
        let mut t = ms - ms % STEP;
        // A week and a day: past any week-long pattern, and a daylight-saving change.
        for _ in 0..(8 * 24 * 12) {
            t += STEP;
            let then = self.mode_at(t);
            if then != now {
                return Some((t, then));
            }
        }
        None
    }

    /// Off now, and open within `lead_ms`: time to warm the engine.
    pub fn opens_within(&self, ms: u64, lead_ms: u64) -> bool {
        self.mode_at(ms) == Mode::Off && self.mode_at(ms.saturating_add(lead_ms)) != Mode::Off
    }

    /// The "always share" models, as the gate takes them.
    pub fn always(&self) -> BTreeSet<String> {
        if self.file.enabled { self.file.always_share.iter().cloned().collect() } else { BTreeSet::new() }
    }
}

/// The longest a timed pause lasts (as the status API has it).
pub const MAX_PAUSE_MS: u64 = 31 * 24 * 3600 * 1000;

/// When a pause asked for with `pause --until <text>` ends, as unix ms. `text` is a time of day
/// (`17:30`: the next time the clock says so, in `tz`), a length of time from now (`45m`, `2h`,
/// `1h30m`, `2d`), a date and time in `tz` (`2026-12-06 08:00`), or one with its own offset
/// (`2026-12-06T08:00:00+05:30`). It must be in the future, and at most 31 days away.
pub fn pause_until(text: &str, now_ms: u64, tz: &jiff::tz::TimeZone) -> Result<u64, String> {
    let text = text.trim();
    let how = "give a time of day (17:30), a length of time (45m, 2h, 1h30m), or a date and time (2026-12-06 08:00)";
    let now = jiff::Timestamp::from_millisecond(i64::try_from(now_ms).unwrap_or(i64::MAX)).map_err(|e| e.to_string())?;
    let at_ms = |z: jiff::ZonedDateTime| z.timestamp().as_millisecond().max(0) as u64;
    // A date and time before a bare time of day: the time-of-day reader would take the time out of
    // a full date and drop the date.
    let until = if let Some(len) = length_ms(text) {
        now_ms.saturating_add(len)
    } else if let Ok(at) = text.parse::<jiff::Timestamp>() {
        at.as_millisecond().max(0) as u64
    } else if let Ok(at) = text.replacen(' ', "T", 1).parse::<jiff::civil::DateTime>() {
        at_ms(at.to_zoned_datetime(tz.clone()).map_err(|e| e.to_string())?)
    } else if let Ok(time) = text.parse::<jiff::civil::Time>() {
        let today = now.to_zoned_datetime(tz.clone());
        let same_day = today.date().to_datetime(time).to_zoned_datetime(tz.clone()).map_err(|e| e.to_string())?;
        if at_ms(same_day.clone()) > now_ms {
            at_ms(same_day)
        } else {
            let next = today.date().tomorrow().map_err(|e| e.to_string())?;
            at_ms(next.to_datetime(time).to_zoned_datetime(tz.clone()).map_err(|e| e.to_string())?)
        }
    } else {
        return Err(format!("'{}' isn't a time: {how}", text.chars().take(40).collect::<String>()));
    };
    if until <= now_ms {
        return Err(format!("'{text}' is already past: {how}"));
    }
    if until - now_ms > MAX_PAUSE_MS {
        return Err(format!("'{text}' is more than 31 days away; pause without --until, or use a schedule"));
    }
    Ok(until)
}

/// `45m`, `2h`, `1h30m`, `2d`, `90s` in milliseconds; None for anything else.
fn length_ms(text: &str) -> Option<u64> {
    let mut total: u64 = 0;
    let mut digits = String::new();
    let mut parts = 0;
    for c in text.chars() {
        if c.is_ascii_digit() {
            digits.push(c);
            continue;
        }
        let unit: u64 = match c {
            'd' => 86_400_000,
            'h' => 3_600_000,
            'm' => 60_000,
            's' => 1_000,
            _ => return None,
        };
        let n: u64 = digits.parse().ok()?;
        digits.clear();
        total = total.checked_add(n.checked_mul(unit)?)?;
        parts += 1;
    }
    (digits.is_empty() && parts > 0 && total > 0).then_some(total)
}

/// When `ms` is on the clock in `tz`, for a person: "Wed 2 Dec 2026 17:30 IST".
pub fn clock_words(ms: u64, tz: &jiff::tz::TimeZone) -> String {
    match jiff::Timestamp::from_millisecond(i64::try_from(ms).unwrap_or(i64::MAX)) {
        Ok(t) => t.to_zoned_datetime(tz.clone()).strftime("%a %-d %b %Y %H:%M %Z").to_string(),
        Err(_) => format!("{ms} ms"),
    }
}

/// What the rules need to know about this computer. `None` = it can't be told here.
pub trait Probe: Send + Sync {
    /// Running on its battery.
    fn on_battery(&self) -> Option<bool>;
    /// Seconds since the last keyboard, mouse or touch input.
    fn idle_secs(&self) -> Option<u64>;
    /// The processor is being slowed down because of heat.
    fn hot(&self) -> Option<bool>;
    /// The camera or microphone is in use.
    fn in_call(&self) -> Option<bool>;
}

/// Which rule holds sharing now (the first that applies, in the order the status names them), and
/// whether "not while in use" is on but input activity can't be read (the computer then counts as
/// in use).
pub fn rule_hold(rules: &Rules, probe: &dyn Probe) -> (Option<Hold>, bool) {
    if rules.not_on_battery && probe.on_battery() == Some(true) {
        return (Some(Hold::Battery), false);
    }
    let mut unknown = false;
    if rules.not_while_in_use {
        match probe.idle_secs() {
            Some(idle) if idle >= u64::from(rules.quiet_minutes) * 60 => {}
            Some(_) => return (Some(Hold::InUse), false),
            None => unknown = true,
        }
    }
    if unknown {
        return (Some(Hold::InUse), true);
    }
    if rules.not_when_hot && probe.hot() == Some(true) {
        return (Some(Hold::Hot), false);
    }
    if rules.not_in_a_call && probe.in_call() == Some(true) {
        return (Some(Hold::InCall), false);
    }
    (None, false)
}

/// The running schedule of a provider: the file, re-read when it changes, applied to the serve gate
/// on every pass of the provider's loop.
pub struct Scheduler {
    path: PathBuf,
    probe: Box<dyn Probe>,
    inner: Mutex<Running>,
}

struct Running {
    schedule: Schedule,
    /// The file as it was when `schedule` (or `error`) was read: its modification time and size.
    seen: Option<(std::time::SystemTime, u64)>,
    /// The last read failed: the previous schedule is kept, and the status says why.
    error: Option<String>,
    /// The next change, and the 5-minute mark it was worked out in.
    next: (u64, Option<(u64, Mode)>),
    /// When the rules were last looked at, and what they said (they ask the system: not every pass).
    rules_at_ms: u64,
    hold: (Option<Hold>, bool),
}

/// The rules are looked at this often: quick enough that unplugging stops sharing "within seconds",
/// without asking the system on every pass.
const RULES_EVERY_MS: u64 = 3_000;

fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

impl Scheduler {
    /// Start from the file at `path`. A file that can't be used is an error here (the agent stops
    /// at start, saying why); later, a bad edit keeps the schedule that was running.
    pub fn start(path: PathBuf, probe: Box<dyn Probe>) -> Result<Scheduler, String> {
        let schedule = Schedule::load(&path)?;
        let seen = stamp(&path);
        Ok(Scheduler { path, probe, inner: Mutex::new(Running { schedule, seen, error: None, next: (u64::MAX, None), rules_at_ms: 0, hold: (None, false) }) })
    }

    /// One pass: re-read the file if it changed, work out the mode and the rules for `now_ms`, and
    /// set them on `gate`. True when the engine should be warmed now because the week opens soon
    /// (the caller warms it, then calls [`Gate::warmed`]).
    pub fn pass(&self, gate: &Gate, now_ms: u64) -> bool {
        let mut r = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let now_seen = stamp(&self.path);
        if now_seen != r.seen {
            r.seen = now_seen;
            match Schedule::load(&self.path) {
                Ok(s) => {
                    eprintln!("openhydra-agent: schedule re-read from {}", self.path.display());
                    r.schedule = s;
                    r.error = None;
                    r.next = (u64::MAX, None);
                    r.rules_at_ms = 0;
                }
                Err(e) => {
                    eprintln!("openhydra-agent: WARNING: {e}; keeping the schedule that was running");
                    r.error = Some(e);
                }
            }
        }
        if now_ms.saturating_sub(r.rules_at_ms) >= RULES_EVERY_MS || now_ms < r.rules_at_ms {
            r.rules_at_ms = now_ms;
            r.hold = rule_hold(&r.schedule.file.rules, self.probe.as_ref());
        }
        let mark = now_ms / (5 * 60_000);
        if r.next.0 != mark {
            r.next = (mark, r.schedule.next_change(now_ms));
        }
        let mode = r.schedule.mode_at(now_ms);
        gate.set_timetable(mode, r.schedule.file.light_requests, r.schedule.always());
        gate.set_hold(r.hold.0);
        gate.set_note(Note {
            schedule_on: r.schedule.file.enabled,
            next_change_ms: r.next.1.map(|(at, _)| at),
            next_mode: r.next.1.map(|(_, m)| m),
            schedule_error: r.error.clone(),
            in_use_unknown: r.hold.1,
            timezone: Some(r.schedule.file.timezone.clone()),
        });
        r.schedule.opens_within(now_ms, PREWARM_MS) && gate.prewarm(now_ms)
    }

    /// The memory cap in bytes, if the schedule sets one.
    pub fn memory_cap_bytes(&self) -> Option<u64> {
        let r = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        r.schedule.file.memory_cap_gb.map(|gb| (gb * 1_073_741_824.0) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(text: &str) -> u64 {
        let t: jiff::Timestamp = text.parse().unwrap_or_else(|e| panic!("{text}: {e}"));
        t.as_millisecond() as u64
    }

    fn week(days: [&str; 7]) -> Week {
        Week { mon: days[0].into(), tue: days[1].into(), wed: days[2].into(), thu: days[3].into(), fri: days[4].into(), sat: days[5].into(), sun: days[6].into() }
    }

    fn schedule(tz: &str, days: [&str; 7]) -> Schedule {
        Schedule::from_file(ScheduleFile { enabled: true, week: week(days), ..ScheduleFile::starting(tz, true) }).unwrap()
    }

    const NIGHTS: &str = "FFFFFFFFOOOOOOOOOOFFFFFF"; // off 08:00–18:00
    const ALL_F: &str = "FFFFFFFFFFFFFFFFFFFFFFFF";

    /// The acceptance test of stage 2: a fake clock over a full week, minute by minute, in two time
    /// zones, across both daylight-saving changes of each. At every minute the mode is the letter
    /// of that minute's wall-clock day and hour, except in the five minutes before an Off hour.
    #[test]
    fn the_mode_matches_the_grid_at_every_minute_of_a_week_in_two_zones_across_both_clock_changes() {
        // Every day different, so a wrong day shows; letters vary by hour, so a wrong hour shows.
        let days = [
            "FOFOFOFOFOFOFOFOFOFOFOFO", "OFOFOFOFOFOFOFOFOFOFOFOF", "FFOOFFOOFFOOFFOOFFOOFFOO", "OOFFOOFFOOFFOOFFOOFFOOFF",
            "FFFOOOFFFOOOFFFOOOFFFOOO", "LLLLPPPPFFFFOOOOLLLLPPPP", "OOOOOOOOOOOOFFFFFFFFFFFF",
        ];
        // New York: clocks go forward on 8 Mar 2026 and back on 1 Nov 2026. Berlin: 29 Mar and 25 Oct.
        // Lord Howe moves by half an hour (4 Oct 2026), and Kolkata sits at +5:30 with no changes.
        for (zone, starts) in [
            ("America/New_York", ["2026-03-04T05:00:00Z", "2026-10-28T04:00:00Z"]),
            ("Europe/Berlin", ["2026-03-25T23:00:00Z", "2026-10-21T22:00:00Z"]),
            ("Australia/Lord_Howe", ["2026-09-30T13:30:00Z", "2026-04-01T13:00:00Z"]),
            ("Asia/Kolkata", ["2026-06-01T18:30:00Z", "2026-12-01T18:30:00Z"]),
        ] {
            let s = schedule(zone, days);
            let tz = jiff::tz::TimeZone::get(zone).unwrap();
            for start in starts {
                let t0 = ms(start);
                let mut hours_seen = BTreeSet::new();
                for minute in 0..(7 * 24 * 60 + 120) {
                    let t = t0 + minute * 60_000;
                    let at = jiff::Timestamp::from_millisecond(t as i64).unwrap().to_zoned_datetime(tz.clone());
                    let (d, h) = (at.weekday().to_monday_zero_offset() as usize, at.hour() as usize);
                    hours_seen.insert((at.date().to_string(), h));
                    let letter = days[d].as_bytes()[h] as char;
                    assert_eq!(mode_letter(s.cell_at(t)), letter, "{zone} at {at}: the cell");
                    // Five minutes ahead on the clock, as the early close looks.
                    let ahead = jiff::Timestamp::from_millisecond((t + EARLY_CLOSE_MS) as i64).unwrap().to_zoned_datetime(tz.clone());
                    let next_letter = days[ahead.weekday().to_monday_zero_offset() as usize].as_bytes()[ahead.hour() as usize] as char;
                    let want = if letter != 'O' && next_letter == 'O' { 'O' } else { letter };
                    assert_eq!(mode_letter(s.mode_at(t)), want, "{zone} at {at}: the mode");
                }
                // Each start covers a clock change or a plain week: 168 wall-clock hours, give or take one.
                assert!((167..=171).contains(&hours_seen.len()), "{zone} from {start}: {} wall-clock hours", hours_seen.len());
            }
        }
    }

    /// Spring forward: the skipped hour's letter never applies. Fall back: the repeated hour's
    /// applies twice.
    #[test]
    fn a_skipped_hour_never_applies_and_a_repeated_hour_applies_twice() {
        // Off only from 02:00 to 03:00 on Sunday.
        let s = schedule("America/New_York", [ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, "FFOFFFFFFFFFFFFFFFFFFFFF"]);
        // 8 Mar 2026: 01:59 EST is followed by 03:00 EDT. No minute of that night is Off.
        let night = ms("2026-03-08T05:00:00Z"); // 00:00 EST
        assert!((0..300).all(|m| s.cell_at(night + m * 60_000) == Mode::Full), "the skipped 02:00 hour never applies");
        // 1 Nov 2026: 01:00–02:00 happens twice (EDT then EST); 02:00–03:00 EST once.
        let night = ms("2026-11-01T04:00:00Z"); // 00:00 EDT
        let off: Vec<u64> = (0..360).filter(|m| s.cell_at(night + m * 60_000) == Mode::Off).collect();
        assert_eq!(off.len(), 60, "02:00–03:00 happens once that night");
        // Worked out by hand, not with the library: Berlin on Sunday 29 Mar 2026 goes from 01:59
        // CET (00:59 UTC) to 03:00 CEST (01:00 UTC), and on Sunday 25 Oct 2026 02:00–03:00 happens
        // at 00:00 UTC (CEST) and again at 01:00 UTC (CET).
        let by_hour = |letters: &str| schedule("Europe/Berlin", [ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, letters]);
        let hour1 = by_hour("FOFFFFFFFFFFFFFFFFFFFFFF");
        let hour2 = by_hour("FFOFFFFFFFFFFFFFFFFFFFFF");
        let hour3 = by_hour("FFFOFFFFFFFFFFFFFFFFFFFF");
        assert_eq!(hour1.cell_at(ms("2026-03-29T00:59:59Z")), Mode::Off, "01:59:59 CET");
        assert_eq!(hour3.cell_at(ms("2026-03-29T01:00:00Z")), Mode::Off, "03:00 CEST follows at once");
        assert_eq!(hour2.cell_at(ms("2026-03-29T00:59:59Z")), Mode::Full);
        assert_eq!(hour2.cell_at(ms("2026-03-29T01:00:00Z")), Mode::Full, "02:00 never comes that night");
        assert_eq!(hour2.cell_at(ms("2026-10-25T00:30:00Z")), Mode::Off, "02:30 CEST");
        assert_eq!(hour2.cell_at(ms("2026-10-25T01:30:00Z")), Mode::Off, "02:30 CET, the same letter again");
        assert_eq!(hour3.cell_at(ms("2026-10-25T02:00:00Z")), Mode::Off, "03:00 CET");
        assert_eq!(hour2.cell_at(ms("2026-10-24T23:59:59Z")), Mode::Full, "01:59:59 CEST on the Sunday is hour 1");
        // The day is the zone's, not UTC's: Monday 00:30 in Kolkata is still Sunday 19:00 UTC.
        let monday_only = schedule("Asia/Kolkata", ["OOOOOOOOOOOOOOOOOOOOOOOO", ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, ALL_F]);
        assert_eq!(monday_only.cell_at(ms("2026-11-29T19:00:00Z")), Mode::Off, "Mon 30 Nov 00:30 IST");
        assert_eq!(monday_only.cell_at(ms("2026-11-29T18:29:59Z")), Mode::Full, "Sun 29 Nov 23:59:59 IST");
        // And with the Off hour at 01:00: twice.
        let s = schedule("America/New_York", [ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, ALL_F, "FOFFFFFFFFFFFFFFFFFFFFFF"]);
        assert_eq!((0..360).filter(|m| s.cell_at(night + m * 60_000) == Mode::Off).count(), 120, "the repeated 01:00 hour uses its letter twice");
    }

    #[test]
    fn sharing_closes_five_minutes_before_an_off_hour_and_the_next_change_is_told() {
        let s = schedule("Asia/Kolkata", [NIGHTS; 7]);
        // 07:54 IST on a Wednesday = 02:24 UTC.
        let t = ms("2026-12-02T02:24:00Z");
        assert_eq!(s.mode_at(t), Mode::Full);
        assert_eq!(s.next_change(t), Some((ms("2026-12-02T02:25:00Z"), Mode::Off)), "closes at 07:55, five minutes early");
        assert_eq!(s.mode_at(ms("2026-12-02T02:25:00Z")), Mode::Off);
        assert_eq!(s.mode_at(ms("2026-12-02T02:30:00Z")), Mode::Off, "08:00");
        assert_eq!(s.next_change(ms("2026-12-02T02:30:00Z")), Some((ms("2026-12-02T12:30:00Z"), Mode::Full)), "opens at 18:00 sharp");
        assert!(!s.opens_within(ms("2026-12-02T12:27:00Z"), PREWARM_MS), "three minutes to go: not yet");
        assert!(s.opens_within(ms("2026-12-02T12:28:00Z"), PREWARM_MS), "two minutes to go: warm the engine");
        assert!(!s.opens_within(ms("2026-12-02T12:30:00Z"), PREWARM_MS), "open: nothing to warm for");
        // Every hour the same, or the week not in force: no next change, and Full when not in force.
        assert_eq!(schedule("Asia/Kolkata", [ALL_F; 7]).next_change(t), None);
        let off = Schedule::from_file(ScheduleFile { enabled: false, week: Week::all('O'), ..ScheduleFile::starting("Asia/Kolkata", true) }).unwrap();
        assert_eq!(off.mode_at(t), Mode::Full, "not in force: sharing follows the switch");
        assert_eq!(off.next_change(t), None);
        assert_eq!(off.cell_at(t), Mode::Off, "the painted hours are kept");
    }

    #[test]
    fn a_bad_schedule_says_what_to_fix() {
        let good = serde_json::to_value(ScheduleFile::starting("Europe/Berlin", true)).unwrap();
        let with = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut v = good.clone();
            edit(&mut v);
            Schedule::parse(&v.to_string()).map(|_| ()).unwrap_err()
        };
        assert!(Schedule::parse(&good.to_string()).is_ok());
        assert!(with(&|v| v["version"] = 2.into()).contains("newer than this agent"));
        assert!(with(&|v| v["version"] = 0.into()).contains("reads version 1"));
        assert!(with(&|v| v["timezone"] = "Mars/Olympus".into()).contains("unknown time zone 'Mars/Olympus'"));
        assert!(with(&|v| v["timezone"] = "".into()).contains("no time zone"));
        assert!(with(&|v| v["week"]["tue"] = "FFF".into()).contains("\"tue\" has 3 letters"));
        let e = with(&|v| v["week"]["wed"] = "FFFFFFFXFFFFFFFFFFFFFFFF".into());
        assert!(e.contains("\"wed\": 'X' at hour 7"), "{e}");
        assert!(with(&|v| v["week"]["wed"] = "ffffffffffffffffffffffff".into()).contains("'f' at hour 0"), "letters are capitals");
        assert!(with(&|v| { v["week"].as_object_mut().unwrap().remove("sun"); }).contains("missing field `sun`"));
        assert!(with(&|v| v["weeek"] = 1.into()).contains("unknown field `weeek`"), "a misspelt key isn't silently ignored");
        assert!(with(&|v| v["rules"]["quiet_minutes"] = 0.into()).contains("quiet_minutes"));
        assert!(with(&|v| v["rules"]["not_on_batery"] = true.into()).contains("unknown field"));
        assert!(with(&|v| v["light_requests"] = 0.into()).contains("light_requests"));
        assert!(with(&|v| v["memory_cap_gb"] = 0.1.into()).contains("memory_cap_gb"));
        assert!(with(&|v| v["always_share"] = serde_json::json!([""])).contains("always_share"));
        assert!(Schedule::parse("{ not json").unwrap_err().contains("isn't valid"));
        // A file written by hand needs only these; its rules are then all off.
        let min = r#"{"version":1,"timezone":"UTC","week":{"mon":"FFFFFFFFFFFFFFFFFFFFFFFF","tue":"FFFFFFFFFFFFFFFFFFFFFFFF","wed":"FFFFFFFFFFFFFFFFFFFFFFFF","thu":"FFFFFFFFFFFFFFFFFFFFFFFF","fri":"FFFFFFFFFFFFFFFFFFFFFFFF","sat":"FFFFFFFFFFFFFFFFFFFFFFFF","sun":"FFFFFFFFFFFFFFFFFFFFFFFF"}}"#;
        let s = Schedule::parse(min).unwrap();
        assert!(!s.file.enabled && s.file.rules == Rules::default() && !s.file.rules.not_on_battery && !s.file.rules.not_while_in_use);
        // What the app starts a new sharer with.
        let start = ScheduleFile::starting("Asia/Kolkata", true);
        assert!(!start.enabled && start.week == Week::all('F') && start.rules.not_on_battery && start.rules.not_while_in_use && start.rules.quiet_minutes == 10);
        assert!(!ScheduleFile::starting("Asia/Kolkata", false).rules.not_while_in_use, "where input can't be read, the rule starts off");
    }

    #[test]
    fn a_pause_until_is_a_time_of_day_a_length_or_a_date() {
        let tz = jiff::tz::TimeZone::get("Asia/Kolkata").unwrap();
        let now = ms("2026-12-02T10:00:00Z"); // 15:30 IST, a Wednesday
        assert_eq!(pause_until("17:30", now, &tz), Ok(ms("2026-12-02T12:00:00Z")), "later today");
        assert_eq!(pause_until("08:00", now, &tz), Ok(ms("2026-12-03T02:30:00Z")), "already past today: tomorrow");
        assert_eq!(pause_until("15:30", now, &tz), Ok(ms("2026-12-03T10:00:00Z")), "now exactly: tomorrow");
        assert_eq!(pause_until(" 45m ", now, &tz), Ok(now + 45 * 60_000));
        assert_eq!(pause_until("1h30m", now, &tz), Ok(now + 90 * 60_000));
        assert_eq!(pause_until("2d", now, &tz), Ok(now + 2 * 86_400_000));
        assert_eq!(pause_until("2026-12-06 08:00", now, &tz), Ok(ms("2026-12-06T02:30:00Z")), "a date and time, in the zone");
        assert_eq!(pause_until("2026-12-06T08:00:00+01:00", now, &tz), Ok(ms("2026-12-06T07:00:00Z")), "with its own offset");
        assert!(pause_until("2026-12-01 08:00", now, &tz).unwrap_err().contains("already past"));
        assert!(pause_until("40d", now, &tz).unwrap_err().contains("more than 31 days"));
        assert!(pause_until("soon", now, &tz).unwrap_err().contains("isn't a time"));
        assert!(pause_until("0m", now, &tz).is_err());
        assert!(pause_until("", now, &tz).is_err());
        assert_eq!(length_ms("90s"), Some(90_000));
        assert_eq!(length_ms("h"), None);
        assert_eq!(length_ms("12"), None, "a bare number has no unit");
        assert_eq!(clock_words(ms("2026-12-02T12:00:00Z"), &tz), "Wed 2 Dec 2026 17:30 IST");
    }

    struct Fake {
        battery: Option<bool>,
        idle: Option<u64>,
        hot: Option<bool>,
        call: Option<bool>,
    }
    impl Probe for Fake {
        fn on_battery(&self) -> Option<bool> {
            self.battery
        }
        fn idle_secs(&self) -> Option<u64> {
            self.idle
        }
        fn hot(&self) -> Option<bool> {
            self.hot
        }
        fn in_call(&self) -> Option<bool> {
            self.call
        }
    }

    #[test]
    fn the_rules_hold_on_battery_and_while_in_use_until_ten_quiet_minutes() {
        let all = Rules { not_on_battery: true, not_while_in_use: true, quiet_minutes: 10, not_when_hot: true, not_in_a_call: true };
        let calm = || Fake { battery: Some(false), idle: Some(3_600), hot: Some(false), call: Some(false) };
        assert_eq!(rule_hold(&all, &calm()), (None, false));
        assert_eq!(rule_hold(&all, &Fake { battery: Some(true), ..calm() }), (Some(Hold::Battery), false));
        assert_eq!(rule_hold(&all, &Fake { battery: None, ..calm() }), (None, false), "power unknown (a desktop): not held");
        assert_eq!(rule_hold(&all, &Fake { idle: Some(0), ..calm() }), (Some(Hold::InUse), false), "a keystroke");
        assert_eq!(rule_hold(&all, &Fake { idle: Some(599), ..calm() }), (Some(Hold::InUse), false), "9 min 59 s quiet: still held");
        assert_eq!(rule_hold(&all, &Fake { idle: Some(600), ..calm() }), (None, false), "ten quiet minutes: resumes");
        assert_eq!(rule_hold(&all, &Fake { idle: None, ..calm() }), (Some(Hold::InUse), true), "can't read input: counts as in use, and says so");
        assert_eq!(rule_hold(&all, &Fake { hot: Some(true), ..calm() }), (Some(Hold::Hot), false));
        assert_eq!(rule_hold(&all, &Fake { call: Some(true), ..calm() }), (Some(Hold::InCall), false));
        assert_eq!(rule_hold(&all, &Fake { hot: None, call: None, ..calm() }), (None, false), "can't tell: not held");
        assert_eq!(rule_hold(&all, &Fake { battery: Some(true), idle: Some(0), ..calm() }).0, Some(Hold::Battery), "battery is named first");
        // Off: nothing holds, whatever the computer is doing.
        let busy = Fake { battery: Some(true), idle: None, hot: Some(true), call: Some(true) };
        assert_eq!(rule_hold(&Rules::default(), &busy), (None, false));
        let some = Rules { not_while_in_use: true, quiet_minutes: 1, ..Rules::default() };
        assert_eq!(rule_hold(&some, &Fake { idle: Some(59), ..calm() }).0, Some(Hold::InUse));
        assert_eq!(rule_hold(&some, &Fake { idle: Some(60), battery: Some(true), ..calm() }).0, None, "only the rules that are on");
    }

    /// The running schedule sets the gate, keeps the last good file through a bad edit (saying so),
    /// and takes a good edit up at once.
    #[test]
    fn a_bad_edit_keeps_the_schedule_that_was_running() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("schedule.json");
        // Missing or bad at start: an error, with the path.
        assert!(Scheduler::start(path.clone(), Box::new(Fake { battery: None, idle: None, hot: None, call: None })).err().unwrap().contains("schedule.json"));
        std::fs::write(&path, "{").unwrap();
        assert!(Scheduler::start(path.clone(), Box::new(Fake { battery: None, idle: None, hot: None, call: None })).err().unwrap().contains("isn't valid"));

        let write = |f: &ScheduleFile| {
            // A different size each time, so the change is seen whatever the clock's resolution.
            std::fs::write(&path, serde_json::to_string_pretty(f).unwrap()).unwrap();
        };
        let mut file = ScheduleFile { enabled: true, week: Week::all('O'), rules: Rules::default(), ..ScheduleFile::starting("UTC", true) };
        write(&file);
        let s = Scheduler::start(path.clone(), Box::new(Fake { battery: Some(false), idle: Some(9_999), hot: None, call: None })).unwrap();
        let gate = Gate::default();
        let now = ms("2026-12-02T10:00:00Z");
        assert!(!s.pass(&gate, now));
        assert_eq!(gate.view(now).state, "off_by_schedule");
        assert!(gate.view(now).note.schedule_on);
        // A bad edit: still off by schedule, and the status carries the error.
        std::fs::write(&path, "{ \"version\": 1, oops").unwrap();
        s.pass(&gate, now + 1_000);
        let v = gate.view(now + 1_000);
        assert_eq!(v.state, "off_by_schedule", "the schedule that was running is kept");
        assert!(v.note.schedule_error.as_deref().is_some_and(|e| e.contains("isn't valid")), "{:?}", v.note.schedule_error);
        // A good edit is taken up, and the error clears.
        file.week = Week::all('F');
        file.light_requests = 3;
        write(&file);
        s.pass(&gate, now + 2_000);
        let v = gate.view(now + 2_000);
        assert_eq!(v.note.schedule_error, None);
        assert_eq!(v.mode, Mode::Full);
        assert_eq!(v.note.next_change_ms, None, "every hour the same: no next change");
        // Not in force: Full, whatever is painted.
        file.week = Week::all('O');
        file.enabled = false;
        write(&file);
        s.pass(&gate, now + 3_000);
        assert_eq!(gate.view(now + 3_000).mode, Mode::Full);
        assert!(!gate.view(now + 3_000).note.schedule_on);
    }

    /// The rules cap the week, are looked at every few seconds, and the engine is warmed two
    /// minutes before an hour that opens.
    #[test]
    fn the_scheduler_holds_by_rule_and_prewarms_before_an_opening() {
        struct Power(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Probe for Power {
            fn on_battery(&self) -> Option<bool> {
                Some(self.0.load(std::sync::atomic::Ordering::SeqCst))
            }
            fn idle_secs(&self) -> Option<u64> {
                None
            }
            fn hot(&self) -> Option<bool> {
                None
            }
            fn in_call(&self) -> Option<bool> {
                None
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("schedule.json");
        // Off until 12:00 UTC, then on; not on battery.
        let day = "OOOOOOOOOOOOFFFFFFFFFFFF";
        let file = ScheduleFile { enabled: true, week: week([day; 7]), rules: Rules { not_on_battery: true, ..Rules::default() }, ..ScheduleFile::starting("UTC", false) };
        std::fs::write(&path, serde_json::to_string(&file).unwrap()).unwrap();
        let battery = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s = Scheduler::start(path, Box::new(Power(battery.clone()))).unwrap();
        let gate = Gate::default();
        let t = ms("2026-12-02T11:57:00Z");
        assert!(!s.pass(&gate, t), "three minutes before: nothing yet");
        assert_eq!(gate.view(t).state, "off_by_schedule");
        assert_eq!(gate.view(t).note.next_change_ms, Some(ms("2026-12-02T12:00:00Z")));
        assert_eq!(gate.view(t).note.next_mode, Some(Mode::Full));
        let t = ms("2026-12-02T11:58:00Z");
        assert!(s.pass(&gate, t), "two minutes before it opens: warm the engine");
        assert!(!s.pass(&gate, t + 500), "once");
        gate.warmed();
        let t = ms("2026-12-02T12:00:00Z");
        assert!(!s.pass(&gate, t));
        assert_eq!(gate.view(t).state, "open", "warm already: open on the hour");
        assert!(!gate.tick(t), "nothing more to warm");
        // Unplugged: held within one look at the rules; plugged in again: warmed, then open.
        battery.store(true, std::sync::atomic::Ordering::SeqCst);
        s.pass(&gate, t + RULES_EVERY_MS);
        assert_eq!(gate.view(t + RULES_EVERY_MS).state, "held");
        assert_eq!(gate.view(t + RULES_EVERY_MS).hold, Some(Hold::Battery));
        battery.store(false, std::sync::atomic::Ordering::SeqCst);
        s.pass(&gate, t + 2 * RULES_EVERY_MS);
        assert_eq!(gate.view(t + 2 * RULES_EVERY_MS).state, "warming");
        assert!(gate.tick(t + 2 * RULES_EVERY_MS));
        gate.warmed();
        assert_eq!(gate.view(t + 2 * RULES_EVERY_MS).state, "open");
    }
}
