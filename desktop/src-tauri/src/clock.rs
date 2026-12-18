//! Dates for the app's log lines and log exports, without a date crate: an RFC 3339 UTC time for
//! each captured line (contract 3), and this computer's local date and time for the exported file's
//! name and header (live test 7 Dec, report D defect 7).

/// The civil date (year, month, day) of `days` since 1970-01-01 (Howard Hinnant's algorithm).
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// `2026-12-07T09:41:05.123Z`: an RFC 3339 time in UTC, to the millisecond.
pub fn rfc3339_utc(unix_ms: u64) -> String {
    let secs = (unix_ms / 1000) as i64;
    let (y, mo, d) = civil_from_days(secs.div_euclid(86_400));
    let t = secs.rem_euclid(86_400);
    format!("{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z", t / 3600, t % 3600 / 60, t % 60, unix_ms % 1000)
}

/// Whether a log line already starts with a date and time (`2026-12-07T09:41:05…`), as the
/// helper's tracing lines do.
pub fn has_time(line: &str) -> bool {
    let b = line.as_bytes();
    let digits = |r: std::ops::Range<usize>| r.clone().all(|i| b.get(i).is_some_and(u8::is_ascii_digit));
    b.len() >= 19
        && digits(0..4)
        && b[4] == b'-'
        && digits(5..7)
        && b[7] == b'-'
        && digits(8..10)
        && matches!(b[10], b'T' | b't')
        && digits(11..13)
        && b[13] == b':'
        && digits(14..16)
        && b[16] == b':'
        && digits(17..19)
}

/// `line` as the app keeps it: unchanged when it starts with a time, else with `now` (RFC 3339, UTC)
/// in front. The helper's plain status lines (`openhydra-agent: …`) carry none.
pub fn stamp(line: String, unix_ms: u64) -> String {
    if has_time(&line) {
        line
    } else {
        format!("{} {line}", rfc3339_utc(unix_ms))
    }
}

/// A local date and time, and how far it is from UTC (minutes; `None`: not known, the time is UTC).
#[derive(Debug, Clone, PartialEq)]
pub struct Local {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
    pub offset_min: Option<i32>,
}

impl Local {
    /// The time `unix_ms` in UTC (what is used where the local time zone can't be read).
    pub fn utc(unix_ms: u64) -> Local {
        let secs = (unix_ms / 1000) as i64;
        let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
        let t = secs.rem_euclid(86_400) as u32;
        Local { year, month, day, hour: t / 3600, minute: t % 3600 / 60, second: t % 60, offset_min: None }
    }

    /// For a file name: `2026-12-07 at 09.41.05` (no characters a file system refuses).
    pub fn file_part(&self) -> String {
        format!("{:04}-{:02}-{:02} at {:02}.{:02}.{:02}", self.year, self.month, self.day, self.hour, self.minute, self.second)
    }

    /// For people: `7 December 2026, 09:41:05 (UTC+05:30)`.
    pub fn readable(&self) -> String {
        const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
        let zone = match self.offset_min {
            None => "UTC".to_string(),
            Some(0) => "UTC".to_string(),
            Some(o) => format!("UTC{}{:02}:{:02}", if o < 0 { '-' } else { '+' }, o.abs() / 60, o.abs() % 60),
        };
        let month = MONTHS.get(self.month.saturating_sub(1) as usize).copied().unwrap_or("?");
        format!("{} {month} {}, {:02}:{:02}:{:02} ({zone})", self.day, self.year, self.hour, self.minute, self.second)
    }
}

/// This computer's local date and time now (UTC when its time zone can't be read).
pub fn local_now() -> Local {
    let now_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
    local_at(now_ms).unwrap_or_else(|| Local::utc(now_ms))
}

#[cfg(unix)]
fn local_at(unix_ms: u64) -> Option<Local> {
    let t = (unix_ms / 1000) as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
        return None;
    }
    Some(Local {
        year: i64::from(tm.tm_year) + 1900,
        month: (tm.tm_mon + 1) as u32,
        day: tm.tm_mday as u32,
        hour: tm.tm_hour as u32,
        minute: tm.tm_min as u32,
        second: tm.tm_sec.min(59) as u32,
        offset_min: Some((tm.tm_gmtoff / 60) as i32),
    })
}

#[cfg(windows)]
fn local_at(unix_ms: u64) -> Option<Local> {
    #[repr(C)]
    #[derive(Default)]
    struct SystemTime {
        year: u16,
        month: u16,
        day_of_week: u16,
        day: u16,
        hour: u16,
        minute: u16,
        second: u16,
        milliseconds: u16,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(t: *mut SystemTime);
    }
    let mut st = SystemTime::default();
    unsafe { GetLocalTime(&mut st) };
    let local = Local {
        year: i64::from(st.year),
        month: u32::from(st.month),
        day: u32::from(st.day),
        hour: u32::from(st.hour),
        minute: u32::from(st.minute),
        second: u32::from(st.second),
        offset_min: None,
    };
    // The offset: the local clock's reading less UTC's, to the nearest quarter hour.
    let utc = Local::utc(unix_ms);
    let mins = |l: &Local| days_from_civil(l.year, l.month, l.day) * 1440 + i64::from(l.hour) * 60 + i64::from(l.minute);
    let off = mins(&local) - mins(&utc);
    Some(Local { offset_min: Some(((off as f64 / 15.0).round() * 15.0) as i32), ..local })
}

#[cfg(not(any(unix, windows)))]
fn local_at(_unix_ms: u64) -> Option<Local> {
    None
}

/// Days since 1970-01-01 of a civil date (the inverse of [`civil_from_days`]).
#[allow(dead_code)]
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(m);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_times_are_rfc3339() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00.000Z");
        // 2026-12-07 09:41:05.123 UTC
        assert_eq!(rfc3339_utc(1_796_636_465_123), "2026-12-07T09:41:05.123Z");
        assert_eq!(rfc3339_utc(951_782_400_000), "2000-02-29T00:00:00.000Z", "a leap day");
        for days in [-1000i64, 0, 59, 11_016, 20_794, 50_000] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
    }

    /// Contract 3: a captured line without a time gets one; a tracing line keeps its own.
    #[test]
    fn lines_without_a_time_are_stamped() {
        let at = 1_796_636_465_123;
        assert_eq!(stamp("openhydra-agent: node up — libp2p=12D3".into(), at), "2026-12-07T09:41:05.123Z openhydra-agent: node up — libp2p=12D3");
        let traced = "2026-12-07T09:40:00.123456Z  WARN openhydra_agent::http: engine request failed".to_string();
        assert_eq!(stamp(traced.clone(), at), traced);
        assert!(!has_time("2026-12-07 hello") && !has_time("") && !has_time("12:00:00 x"));
    }

    #[test]
    fn local_times_read_well_and_name_files_safely() {
        let l = Local { year: 2026, month: 12, day: 7, hour: 9, minute: 41, second: 5, offset_min: Some(330) };
        assert_eq!(l.readable(), "7 December 2026, 09:41:05 (UTC+05:30)");
        assert_eq!(l.file_part(), "2026-12-07 at 09.41.05");
        assert!(!l.file_part().contains([':', '/', '\\']));
        assert_eq!(Local { offset_min: Some(-300), ..l.clone() }.readable(), "7 December 2026, 09:41:05 (UTC-05:00)");
        assert_eq!(Local::utc(1_796_636_465_123).readable(), "7 December 2026, 09:41:05 (UTC)");
        let now = local_now();
        assert!((1..=12).contains(&now.month) && now.year >= 2024);
    }
}
