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

//! What the sharing rules ask this computer (sharing scheduler): is it on its battery, how long
//! since anyone touched it, is it running hot, is the camera or microphone in use. Each answer is
//! `None` where this system can't say; the rules treat that as documented in
//! [`crate::schedule::rule_hold`] ("in use" counts as in use, the others as not held).
//!
//! | | battery | idle time | heat | camera / microphone |
//! |---|---|---|---|---|
//! | macOS | `pmset -g ps` | the HID system's last-event time | `pmset -g therm` | CoreAudio, CoreMediaIO |
//! | Windows | `GetSystemPowerStatus` | `GetLastInputInfo` | — | — |
//! | Linux | `/sys/class/power_supply` | GNOME's idle monitor, `xprintidle`, logind | thermal zones' cooling state | — |
//!
//! Nothing here keeps state or runs in the background: the scheduler asks every few seconds, and
//! only for the rules that are switched on.

use crate::schedule::Probe;

/// This system's answers.
pub struct System;

impl Probe for System {
    fn on_battery(&self) -> Option<bool> {
        sys::on_battery()
    }
    fn idle_secs(&self) -> Option<u64> {
        sys::idle_secs()
    }
    fn hot(&self) -> Option<bool> {
        sys::hot()
    }
    fn in_call(&self) -> Option<bool> {
        sys::in_call()
    }
}

/// Can this system tell how long since it was last used? (The app starts "not while I'm using this
/// computer" ticked only where it can.)
pub fn can_read_input() -> bool {
    sys::idle_secs().is_some()
}

/// `pmset -g ps` begins "Now drawing from 'AC Power'" (or 'Battery Power', 'UPS Power').
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn pmset_on_battery(text: &str) -> Option<bool> {
    let first = text.lines().next()?;
    if first.contains("'AC Power'") {
        Some(false)
    } else if first.contains("'Battery Power'") || first.contains("'UPS Power'") {
        Some(true)
    } else {
        None
    }
}

/// `pmset -g therm`: "CPU_Speed_Limit = 80" when the processor is slowed down for heat; no such
/// line (or 100) when it isn't.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn pmset_hot(text: &str) -> Option<bool> {
    if text.trim().is_empty() {
        return None;
    }
    let limit = text.lines().find_map(|l| {
        let (k, v) = l.split_once('=')?;
        (k.trim() == "CPU_Speed_Limit").then(|| v.trim().parse::<u32>().ok()).flatten()
    });
    Some(limit.is_some_and(|l| l < 100))
}

/// From `/sys/class/power_supply`: each supply's (type, online, status). On battery when no mains
/// supply is online and a battery is discharging; unknown with no supply at all.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn supplies_on_battery(supplies: &[(String, Option<bool>, String)]) -> Option<bool> {
    if supplies.is_empty() {
        return None;
    }
    let mains_online = supplies.iter().any(|(kind, online, _)| kind != "Battery" && *online == Some(true));
    if mains_online {
        return Some(false);
    }
    let batteries: Vec<&String> = supplies.iter().filter(|(kind, _, _)| kind == "Battery").map(|(_, _, s)| s).collect();
    if batteries.is_empty() {
        // Mains supplies only, none online (a desktop whose supply doesn't report): can't say.
        return None;
    }
    Some(batteries.iter().any(|s| s.as_str() == "Discharging"))
}

/// GNOME's `GetIdletime` answer through `gdbus`: "(uint64 12345,)" in milliseconds.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn gdbus_idle_ms(text: &str) -> Option<u64> {
    let rest = text.trim().strip_prefix("(uint64 ")?;
    rest.trim_end_matches(')').trim_end_matches(',').trim().parse().ok()
}

/// logind's session: `IdleHint=yes` with `IdleSinceHint=<µs since the epoch>`. Not idle is "in use
/// now" (0); idle without a time can't be turned into a number.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn logind_idle_secs(text: &str, now_unix_micros: u64) -> Option<u64> {
    let get = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')).map(str::trim);
    match get("IdleHint")? {
        "no" => Some(0),
        "yes" => {
            let since: u64 = get("IdleSinceHint")?.parse().ok()?;
            (since > 0).then(|| now_unix_micros.saturating_sub(since) / 1_000_000)
        }
        _ => None,
    }
}

#[cfg(target_os = "macos")]
mod sys {
    use std::process::Command;

    fn run(program: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(program).args(args).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    }

    pub fn on_battery() -> Option<bool> {
        super::pmset_on_battery(&run("/usr/bin/pmset", &["-g", "ps"])?)
    }

    pub fn hot() -> Option<bool> {
        super::pmset_hot(&run("/usr/bin/pmset", &["-g", "therm"])?)
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventSourceSecondsSinceLastEventType(state_id: i32, event_type: u32) -> f64;
    }

    /// Seconds since the last hardware input event on this Mac (keyboard, mouse, trackpad): the HID
    /// system's own clock (`kCGEventSourceStateHIDSystemState`, any event type), which a background
    /// process of the logged-in user can read.
    pub fn idle_secs() -> Option<u64> {
        const HID_SYSTEM_STATE: i32 = 1;
        const ANY_INPUT_EVENT: u32 = u32::MAX;
        // SAFETY: a plain C call taking two integers and returning a double; no pointers.
        let secs = unsafe { CGEventSourceSecondsSinceLastEventType(HID_SYSTEM_STATE, ANY_INPUT_EVENT) };
        (secs.is_finite() && secs >= 0.0).then_some(secs as u64)
    }

    #[repr(C)]
    struct PropertyAddress {
        selector: u32,
        scope: u32,
        element: u32,
    }
    const fn fourcc(s: &[u8; 4]) -> u32 {
        ((s[0] as u32) << 24) | ((s[1] as u32) << 16) | ((s[2] as u32) << 8) | s[3] as u32
    }
    const SYSTEM_OBJECT: u32 = 1;
    const SCOPE_GLOBAL: u32 = fourcc(b"glob");
    const DEFAULT_INPUT_DEVICE: u32 = fourcc(b"dIn ");
    const DEVICES: u32 = fourcc(b"dev#");
    const RUNNING_SOMEWHERE: u32 = fourcc(b"gone");

    #[link(name = "CoreAudio", kind = "framework")]
    extern "C" {
        fn AudioObjectGetPropertyData(object: u32, address: *const PropertyAddress, qualifier_size: u32, qualifier: *const std::ffi::c_void, size: *mut u32, data: *mut std::ffi::c_void) -> i32;
    }
    #[link(name = "CoreMediaIO", kind = "framework")]
    extern "C" {
        fn CMIOObjectGetPropertyDataSize(object: u32, address: *const PropertyAddress, qualifier_size: u32, qualifier: *const std::ffi::c_void, size: *mut u32) -> i32;
        fn CMIOObjectGetPropertyData(object: u32, address: *const PropertyAddress, qualifier_size: u32, qualifier: *const std::ffi::c_void, size: u32, used: *mut u32, data: *mut std::ffi::c_void) -> i32;
    }

    /// Is some program capturing from the default microphone?
    fn microphone_in_use() -> Option<bool> {
        let mut device: u32 = 0;
        let mut size = std::mem::size_of::<u32>() as u32;
        let addr = PropertyAddress { selector: DEFAULT_INPUT_DEVICE, scope: SCOPE_GLOBAL, element: 0 };
        // SAFETY: `addr`, `size` and `device` are valid for the call; `size` is `device`'s size.
        if unsafe { AudioObjectGetPropertyData(SYSTEM_OBJECT, &addr, 0, std::ptr::null(), &mut size, (&mut device as *mut u32).cast()) } != 0 {
            return None;
        }
        if device == 0 {
            return Some(false); // no microphone
        }
        let mut running: u32 = 0;
        let mut size = std::mem::size_of::<u32>() as u32;
        let addr = PropertyAddress { selector: RUNNING_SOMEWHERE, scope: SCOPE_GLOBAL, element: 0 };
        // SAFETY: as above.
        if unsafe { AudioObjectGetPropertyData(device, &addr, 0, std::ptr::null(), &mut size, (&mut running as *mut u32).cast()) } != 0 {
            return None;
        }
        Some(running != 0)
    }

    /// Is some program capturing from a camera?
    fn camera_in_use() -> Option<bool> {
        let addr = PropertyAddress { selector: DEVICES, scope: SCOPE_GLOBAL, element: 0 };
        let mut bytes: u32 = 0;
        // SAFETY: `addr` and `bytes` are valid for the call.
        if unsafe { CMIOObjectGetPropertyDataSize(SYSTEM_OBJECT, &addr, 0, std::ptr::null(), &mut bytes) } != 0 {
            return None;
        }
        let count = (bytes as usize / std::mem::size_of::<u32>()).min(64);
        if count == 0 {
            return Some(false); // no camera
        }
        let mut devices = vec![0u32; count];
        let mut used: u32 = 0;
        // SAFETY: `devices` holds `count` u32s, and the size passed is exactly that.
        if unsafe { CMIOObjectGetPropertyData(SYSTEM_OBJECT, &addr, 0, std::ptr::null(), (count * std::mem::size_of::<u32>()) as u32, &mut used, devices.as_mut_ptr().cast()) } != 0 {
            return None;
        }
        let addr = PropertyAddress { selector: RUNNING_SOMEWHERE, scope: SCOPE_GLOBAL, element: 0 };
        for device in devices.into_iter().take(used as usize / std::mem::size_of::<u32>()) {
            let (mut running, mut used) = (0u32, 0u32);
            // SAFETY: `running` is a u32 and the size passed is its size.
            let ok = unsafe { CMIOObjectGetPropertyData(device, &addr, 0, std::ptr::null(), std::mem::size_of::<u32>() as u32, &mut used, (&mut running as *mut u32).cast()) } == 0;
            if ok && running != 0 {
                return Some(true);
            }
        }
        Some(false)
    }

    pub fn in_call() -> Option<bool> {
        match (microphone_in_use(), camera_in_use()) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (None, None) => None,
            _ => Some(false),
        }
    }
}

/// This computer's physical memory in bytes, from the system's own call (Windows: no command started,
/// Windows confirm run 11 Dec). `None` elsewhere (the desktop reads it there another way).
pub fn total_memory_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: a zeroed MEMORYSTATUSEX is a valid out-parameter (plain integers), with its length set.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: `m` is valid for writes for the call.
        if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
            return None;
        }
        Some(m.ullTotalPhys).filter(|&b| b > 0)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
mod sys {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    use windows_sys::Win32::System::SystemInformation::GetTickCount;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};

    pub fn on_battery() -> Option<bool> {
        // SAFETY: a zeroed SYSTEM_POWER_STATUS is a valid out-parameter (plain bytes and integers).
        let mut status: SYSTEM_POWER_STATUS = unsafe { std::mem::zeroed() };
        // SAFETY: `status` is valid for writes for the call.
        if unsafe { GetSystemPowerStatus(&mut status) } == 0 {
            return None;
        }
        match status.ACLineStatus {
            0 => Some(true),
            1 => Some(false),
            _ => None,
        }
    }

    /// Since the last input in this session. A service's session never gets input, and the call
    /// reports no time there: unknown.
    pub fn idle_secs() -> Option<u64> {
        let mut info = LASTINPUTINFO { cbSize: std::mem::size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
        // SAFETY: `info` is valid for writes and its `cbSize` is set, as the call requires.
        if unsafe { GetLastInputInfo(&mut info) } == 0 || info.dwTime == 0 {
            return None;
        }
        // Both are milliseconds since start-up in 32 bits; the difference survives the wrap.
        // SAFETY: no arguments.
        let now = unsafe { GetTickCount() };
        Some(u64::from(now.wrapping_sub(info.dwTime)) / 1000)
    }

    pub fn hot() -> Option<bool> {
        None
    }
    pub fn in_call() -> Option<bool> {
        None
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use std::process::{Command, Stdio};

    pub fn on_battery() -> Option<bool> {
        let mut supplies = Vec::new();
        for entry in std::fs::read_dir("/sys/class/power_supply").ok()?.flatten() {
            let read = |name: &str| std::fs::read_to_string(entry.path().join(name)).ok().map(|s| s.trim().to_string());
            let Some(kind) = read("type") else { continue };
            // A battery inside a mouse or keyboard isn't this computer's.
            if read("scope").as_deref() == Some("Device") {
                continue;
            }
            supplies.push((kind, read("online").map(|o| o == "1"), read("status").unwrap_or_default()));
        }
        super::supplies_on_battery(&supplies)
    }

    fn run(program: &str, args: &[&str]) -> Option<String> {
        let out = Command::new(program).args(args).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
    }

    /// Whichever of these this desktop answers: GNOME's idle monitor (X11 and Wayland), `xprintidle`
    /// (X11, when installed), then logind's idle hint (set by most desktops once the screen blanks).
    /// A machine with no desktop session answers none: unknown.
    pub fn idle_secs() -> Option<u64> {
        if let Some(ms) = run(
            "gdbus",
            &["call", "--session", "--dest", "org.gnome.Mutter.IdleMonitor", "--object-path", "/org/gnome/Mutter/IdleMonitor/Core", "--method", "org.gnome.Mutter.IdleMonitor.GetIdletime"],
        )
        .and_then(|t| super::gdbus_idle_ms(&t))
        {
            return Some(ms / 1000);
        }
        if std::env::var_os("DISPLAY").is_some() {
            if let Some(ms) = run("xprintidle", &[]).and_then(|t| t.trim().parse::<u64>().ok()) {
                return Some(ms / 1000);
            }
        }
        let session = std::env::var("XDG_SESSION_ID").ok()?;
        let text = run("loginctl", &["show-session", &session, "-p", "IdleHint", "-p", "IdleSinceHint"])?;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).ok()?.as_micros() as u64;
        super::logind_idle_secs(&text, now)
    }

    /// A cooling device of type "Processor" that is throttling (its state above 0) means the
    /// processor is being slowed down for heat. None with no such device.
    pub fn hot() -> Option<bool> {
        let mut seen = false;
        for entry in std::fs::read_dir("/sys/class/thermal").ok()?.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("cooling_device") {
                continue;
            }
            let read = |f: &str| std::fs::read_to_string(entry.path().join(f)).ok().map(|s| s.trim().to_string());
            if read("type").as_deref() != Some("Processor") {
                continue;
            }
            if let Some(state) = read("cur_state").and_then(|s| s.parse::<u64>().ok()) {
                seen = true;
                if state > 0 {
                    return Some(true);
                }
            }
        }
        seen.then_some(false)
    }

    pub fn in_call() -> Option<bool> {
        None
    }
}

#[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
mod sys {
    pub fn on_battery() -> Option<bool> {
        None
    }
    pub fn idle_secs() -> Option<u64> {
        None
    }
    pub fn hot() -> Option<bool> {
        None
    }
    pub fn in_call() -> Option<bool> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_systems_answers_are_read_as_documented() {
        assert_eq!(pmset_on_battery("Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining present: true"), Some(false));
        assert_eq!(pmset_on_battery("Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t24%; discharging; 0:45 remaining present: true"), Some(true));
        assert_eq!(pmset_on_battery("Now drawing from 'UPS Power'"), Some(true));
        assert_eq!(pmset_on_battery(""), None);
        // Heat.
        assert_eq!(pmset_hot("Note: No thermal warning level has been recorded\nNote: No performance warning level has been recorded\nNote: No CPU power status has been recorded\n"), Some(false));
        assert_eq!(pmset_hot("CPU Power notify\n\tCPU_Scheduler_Limit \t= 100\n\tCPU_Available_CPUs \t= 8\n\tCPU_Speed_Limit \t= 100\n"), Some(false));
        assert_eq!(pmset_hot("CPU Power notify\n\tCPU_Scheduler_Limit \t= 100\n\tCPU_Available_CPUs \t= 8\n\tCPU_Speed_Limit \t= 72\n"), Some(true));
        assert_eq!(pmset_hot(""), None);
        // Linux power supplies: (type, online, status).
        let s = |kind: &str, online: Option<bool>, status: &str| (kind.to_string(), online, status.to_string());
        assert_eq!(supplies_on_battery(&[]), None, "no supply listed (a server, a container)");
        assert_eq!(supplies_on_battery(&[s("Mains", Some(true), ""), s("Battery", None, "Charging")]), Some(false));
        assert_eq!(supplies_on_battery(&[s("Mains", Some(false), ""), s("Battery", None, "Discharging")]), Some(true));
        assert_eq!(supplies_on_battery(&[s("Battery", None, "Discharging")]), Some(true));
        assert_eq!(supplies_on_battery(&[s("Battery", None, "Full")]), Some(false));
        assert_eq!(supplies_on_battery(&[s("USB", Some(true), ""), s("Battery", None, "Discharging")]), Some(false), "charging over USB-C");
        assert_eq!(supplies_on_battery(&[s("Mains", Some(false), "")]), None, "a desktop whose supply reports nothing useful");
        // Linux idle time.
        assert_eq!(gdbus_idle_ms("(uint64 61234,)\n"), Some(61_234));
        assert_eq!(gdbus_idle_ms("Error: GDBus.Error:org.freedesktop.DBus.Error.ServiceUnknown"), None);
        assert_eq!(logind_idle_secs("IdleHint=no\nIdleSinceHint=0\n", 9_000_000), Some(0));
        assert_eq!(logind_idle_secs("IdleHint=yes\nIdleSinceHint=4000000\n", 9_000_000), Some(5));
        assert_eq!(logind_idle_secs("IdleHint=yes\nIdleSinceHint=0\n", 9_000_000), None);
        assert_eq!(logind_idle_secs("", 9_000_000), None);
    }

    /// On the machine the tests run on, the probes answer without crashing, and what they say is
    /// plausible (this is the only check the system calls themselves get here).
    #[test]
    fn this_systems_probes_answer() {
        let sys = System;
        let (battery, idle, hot, call) = (sys.on_battery(), sys.idle_secs(), sys.hot(), sys.in_call());
        eprintln!("on_battery={battery:?} idle_secs={idle:?} hot={hot:?} in_call={call:?}");
        if cfg!(target_os = "macos") {
            assert!(idle.is_some_and(|s| s < 366 * 24 * 3600), "the idle time is read on a Mac: {idle:?}");
            assert!(hot.is_some(), "pmset answers about heat");
            assert!(call.is_some(), "CoreAudio or CoreMediaIO answers");
            assert!(can_read_input());
        }
    }
}
