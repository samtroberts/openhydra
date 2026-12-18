// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Whether an engine is installed on this computer as a **system service** (Linux, systemd), and
//! whether that service runs (12 Dec 2026).
//!
//! Ollama's own Linux installer sets it up as the `ollama.service` systemd unit, run by its own
//! `ollama` user with its own model folder. A second `ollama serve` started as the desktop user
//! takes the service's address (127.0.0.1:11434) with the user's own, usually empty, model folder,
//! and the service then can't start ("address already in use"; Linux confirmation run, 11 Dec).
//! So where such a unit exists, OpenHydra never starts Ollama itself (neither the sharing helper's
//! autostart nor the Engines screen's Run button): it says the service is stopped and how to start
//! it. Elsewhere (macOS, Windows, a Linux without systemd or without the unit) nothing changes.
//!
//! This only reads files and asks `systemctl is-active`; it starts and stops nothing.

use std::path::{Path, PathBuf};

/// The systemd unit Ollama's Linux installer creates (`/etc/systemd/system/ollama.service`).
pub const OLLAMA_UNIT: &str = "ollama";

/// An engine's system service, as far as starting the engine is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SystemService {
    /// No such service here: not Linux, systemd not running, or no unit installed. OpenHydra may
    /// start the engine itself, as before.
    Absent,
    /// The unit is installed but not running (inactive, failed, …). OpenHydra must not start a
    /// second copy beside it: the person starts the service.
    Stopped,
    /// The unit is running (or starting): wait for it to answer, start nothing.
    Running,
}

/// The unit-file folders systemd reads for system units, under `root` (`/` in real use).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // read off Linux by the tests only
fn unit_dirs(root: &Path) -> Vec<PathBuf> {
    ["etc/systemd/system", "run/systemd/system", "usr/local/lib/systemd/system", "usr/lib/systemd/system", "lib/systemd/system"]
        .iter()
        .map(|d| root.join(d))
        .collect()
}

/// Whether systemd is this computer's service manager (`sd_booted()`: `/run/systemd/system` is a
/// folder) and `<unit>.service` is installed in one of its unit folders, all under `root`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // read off Linux by the tests only
fn unit_installed(root: &Path, unit: &str) -> bool {
    root.join("run/systemd/system").is_dir() && unit_dirs(root).iter().any(|d| d.join(format!("{unit}.service")).is_file())
}

/// What `systemctl is-active <unit>` printed, as a [`SystemService`] of an installed unit. Running
/// or starting counts as running; anything else (inactive, failed, deactivating, nothing printed
/// because systemctl couldn't run) as stopped, so OpenHydra never starts a second copy on a doubt.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // read off Linux by the tests only
fn state_from_is_active(stdout: Option<&str>) -> SystemService {
    match stdout.map(str::trim) {
        Some("active" | "activating" | "reloading" | "refreshing") => SystemService::Running,
        _ => SystemService::Stopped,
    }
}

/// The state of `unit` under `root`, with `is_active` standing in for `systemctl is-active` (asked
/// only when the unit is installed).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))] // read off Linux by the tests only
fn probe_at(root: &Path, unit: &str, is_active: impl FnOnce() -> Option<String>) -> SystemService {
    if !unit_installed(root, unit) {
        return SystemService::Absent;
    }
    state_from_is_active(is_active().as_deref())
}

/// The state of the system service `unit` on this computer. Always [`SystemService::Absent`] off
/// Linux, so macOS and Windows behave as before.
pub fn probe(unit: &str) -> SystemService {
    #[cfg(target_os = "linux")]
    {
        probe_at(Path::new("/"), unit, || {
            let out = std::process::Command::new("systemctl")
                .args(["is-active", &format!("{unit}.service")])
                .stdin(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
                .ok()?;
            Some(String::from_utf8_lossy(&out.stdout).into_owned())
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = unit;
        SystemService::Absent
    }
}

/// What to tell the person when `label`'s system service `unit` is installed and stopped, so
/// OpenHydra won't start the engine itself. Plain words; the one command that fixes it.
pub fn stopped_message(label: &str, unit: &str) -> String {
    format!("{} Start the service with: {}", stopped_reason(label), start_command(unit))
}

/// The first part of [`stopped_message`]: what is the matter, without the command (the app shows
/// the command apart, to copy; 12 Dec 2026, after the Linux run).
pub fn stopped_reason(label: &str) -> String {
    format!(
        "{label} is installed on this computer as a system service, and that service is stopped. \
         OpenHydra doesn't start a second copy of {label} beside it."
    )
}

/// What the Engines screen says for `label` whose system service runs but doesn't answer yet.
pub fn starting_reason(label: &str) -> String {
    format!("{label} runs on this computer as a system service, which is starting. It shows as running once it answers.")
}

/// The command that starts the system service `unit`.
pub fn start_command(unit: &str) -> String {
    format!("sudo systemctl start {unit}")
}

/// The engine's name, as people know it, for the system service `unit` OpenHydra knows (the unit
/// itself for any other).
pub fn label_of(unit: &str) -> &str {
    match unit {
        OLLAMA_UNIT => "Ollama",
        other => other,
    }
}

/// The system service an engine may be installed as, by the adapter's engine name (`ollama` →
/// [`OLLAMA_UNIT`]); `None` for an engine OpenHydra knows no service of.
pub fn unit_of_engine(engine_name: &str) -> Option<&'static str> {
    match engine_name {
        "ollama" => Some(OLLAMA_UNIT),
        _ => None,
    }
}

/// Why an engine that doesn't answer can't be shared until the person acts: it is installed as the
/// system service `unit`, and that service is stopped. Asked whether or not "Start engines
/// automatically" is on (12 Dec 2026, after the Linux runs: with it off, a stopped service made
/// the helper fail with no reason the app could show). `answers` is asked first, and `service` only
/// when the engine doesn't answer; a running (or starting) service, or none, is no such reason.
pub fn stopped_service_blocks(unit: &str, answers: impl FnOnce() -> bool, service: impl FnOnce(&str) -> SystemService) -> Option<NotStarted> {
    if answers() {
        return None;
    }
    (service(unit) == SystemService::Stopped).then(|| NotStarted::ServiceStopped { unit: unit.to_string() })
}

// ── Telling the app why sharing didn't start (12 Dec 2026, after the Linux run) ──
//
// A helper that found no engine because the engine needs the person (a stopped system service)
// says so the way the app reads without its wording, as `crate::addr_in_use` does for a taken
// address: it exits with [`EXIT_CODE`], after a line [`MARKER`]`<what>`. The app shows the reason on
// the Share screen (before, it said only "You're not sharing"; the sentence was in the log).

/// The exit status of a helper that didn't start sharing because its engine can't be started by
/// OpenHydra and needs the person (`EX_CONFIG`). No other path of the agent exits with it.
pub const EXIT_CODE: i32 = 78;

/// The line a helper writes, followed by [`NotStarted::tag`], before it exits with [`EXIT_CODE`].
pub const MARKER: &str = "openhydra-agent: engine not started: ";

/// Why the engine wasn't started, in a form the app reads back ([`NotStarted::in_lines`]). One
/// reason today; another "the person must do something first" reason would be another variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotStarted {
    /// The engine is installed as the system service `unit`, and that service is stopped.
    ServiceStopped { unit: String },
}

/// A unit name of letters, digits and `-_.@`, short: anything else in a marker
/// line is not read, so the app never shows a command it didn't expect.
fn unit_name_ok(unit: &str) -> bool {
    !unit.is_empty() && unit.len() <= 64 && unit.chars().all(|c| c.is_ascii_alphanumeric() || "-_.@".contains(c))
}

impl NotStarted {
    /// What follows [`MARKER`]: `service-stopped <unit>`.
    pub fn tag(&self) -> String {
        match self {
            NotStarted::ServiceStopped { unit } => format!("service-stopped {unit}"),
        }
    }

    /// The marker line the helper writes.
    pub fn line(&self) -> String {
        format!("{MARKER}{}", self.tag())
    }

    /// A [`NotStarted::tag`] read back; `None` for anything else.
    pub fn parse(tag: &str) -> Option<Self> {
        let (kind, rest) = tag.trim().split_once(' ')?;
        match kind {
            "service-stopped" if unit_name_ok(rest) => Some(NotStarted::ServiceStopped { unit: rest.to_string() }),
            _ => None,
        }
    }

    /// The reason in a helper's [`MARKER`] line among `lines` (the app's kept lines may start with
    /// a time), the last one if several.
    pub fn in_lines<'a>(lines: impl IntoIterator<Item = &'a str>) -> Option<Self> {
        lines.into_iter().filter_map(|l| l.find(MARKER).and_then(|i| Self::parse(&l[i + MARKER.len()..]))).last()
    }

    /// A short name of the reason, for the page (`service_stopped`).
    pub fn reason(&self) -> &'static str {
        match self {
            NotStarted::ServiceStopped { .. } => "service_stopped",
        }
    }

    /// The engine's name, as people know it.
    pub fn engine(&self) -> &str {
        match self {
            NotStarted::ServiceStopped { unit } => label_of(unit),
        }
    }

    /// What is the matter, in plain words, without the command.
    pub fn text(&self) -> String {
        match self {
            NotStarted::ServiceStopped { unit } => stopped_reason(label_of(unit)),
        }
    }

    /// The one command that fixes it, when there is one.
    pub fn command(&self) -> Option<String> {
        match self {
            NotStarted::ServiceStopped { unit } => Some(start_command(unit)),
        }
    }

    /// The whole sentence, for the helper's log: [`NotStarted::text`] and the command.
    pub fn message(&self) -> String {
        match self {
            NotStarted::ServiceStopped { unit } => stopped_message(label_of(unit), unit),
        }
    }
}

static NOTED: std::sync::OnceLock<NotStarted> = std::sync::OnceLock::new();

/// Where the helper decides it can't serve because of its engine: remember why (the first counts).
/// `main` reports it as it exits.
pub fn note(why: NotStarted) {
    let _ = NOTED.set(why);
}

/// The reason noted in this process, if one was.
pub fn noted() -> Option<&'static NotStarted> {
    NOTED.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_with(unit_in: Option<&str>, booted: bool) -> tempfile::TempDir {
        let t = tempfile::tempdir().unwrap();
        if booted {
            std::fs::create_dir_all(t.path().join("run/systemd/system")).unwrap();
        }
        if let Some(dir) = unit_in {
            std::fs::create_dir_all(t.path().join(dir)).unwrap();
            std::fs::write(t.path().join(dir).join("ollama.service"), "[Service]\n").unwrap();
        }
        t
    }

    /// The installer's unit, stopped: "stopped", so nothing is started beside it.
    #[test]
    fn an_installed_stopped_unit_is_stopped() {
        let t = root_with(Some("etc/systemd/system"), true);
        assert_eq!(probe_at(t.path(), OLLAMA_UNIT, || Some("inactive\n".into())), SystemService::Stopped);
        assert_eq!(probe_at(t.path(), OLLAMA_UNIT, || Some("failed\n".into())), SystemService::Stopped);
        // systemctl couldn't run or printed nothing: still never a second copy.
        assert_eq!(probe_at(t.path(), OLLAMA_UNIT, || None), SystemService::Stopped);
    }

    #[test]
    fn an_installed_running_or_starting_unit_is_running() {
        let t = root_with(Some("usr/lib/systemd/system"), true);
        assert_eq!(probe_at(t.path(), OLLAMA_UNIT, || Some("active\n".into())), SystemService::Running);
        assert_eq!(probe_at(t.path(), OLLAMA_UNIT, || Some("activating".into())), SystemService::Running);
    }

    /// No unit, or systemd not this computer's service manager (WSL without systemd, a container):
    /// absent, so the engine is started as before, and systemctl isn't even asked.
    #[test]
    fn no_unit_or_no_systemd_is_absent_and_systemctl_is_not_asked() {
        let asked = std::cell::Cell::new(false);
        let ask = || {
            asked.set(true);
            Some("active".to_string())
        };
        let none = root_with(None, true);
        assert_eq!(probe_at(none.path(), OLLAMA_UNIT, ask), SystemService::Absent);
        let not_booted = root_with(Some("etc/systemd/system"), false);
        assert_eq!(probe_at(not_booted.path(), OLLAMA_UNIT, ask), SystemService::Absent);
        assert!(!asked.get());
        // Another unit's file doesn't count.
        let t = root_with(None, true);
        std::fs::create_dir_all(t.path().join("etc/systemd/system")).unwrap();
        std::fs::write(t.path().join("etc/systemd/system/other.service"), "").unwrap();
        assert_eq!(probe_at(t.path(), OLLAMA_UNIT, || Some("active".into())), SystemService::Absent);
    }

    #[test]
    fn every_system_unit_folder_counts() {
        for dir in ["etc/systemd/system", "run/systemd/system", "usr/local/lib/systemd/system", "usr/lib/systemd/system", "lib/systemd/system"] {
            let t = root_with(Some(dir), true);
            assert!(unit_installed(t.path(), OLLAMA_UNIT), "{dir}");
        }
    }

    /// Off Linux there is never a service to defer to: macOS and Windows start Ollama as before.
    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_the_service_is_always_absent() {
        assert_eq!(probe(OLLAMA_UNIT), SystemService::Absent);
    }

    /// The marker line is read back, with or without a time in front; other lines, other reasons
    /// and odd unit names are not (the app never shows a command it didn't expect).
    #[test]
    fn the_not_started_line_is_read_back_and_nothing_else_is() {
        let why = NotStarted::ServiceStopped { unit: "ollama".into() };
        assert_eq!(why.line(), "openhydra-agent: engine not started: service-stopped ollama");
        assert_eq!(NotStarted::in_lines([why.line().as_str()]), Some(why.clone()));
        let timed = format!("2026-12-12T12:51:38.868Z {}\r", why.line());
        assert_eq!(NotStarted::in_lines(["x", timed.as_str(), "y"]), Some(why.clone()));
        // The sentence alone (an older helper) is not the marker.
        let sentence = format!("openhydra-agent: {}", stopped_message("Ollama", OLLAMA_UNIT));
        assert_eq!(NotStarted::in_lines([sentence.as_str()]), None);
        for bad in ["service-stopped", "service-stopped ", "service-stopped a;rm -rf /", "service-stopped a b", "other ollama", &format!("service-stopped {}", "a".repeat(65))] {
            assert_eq!(NotStarted::parse(bad), None, "{bad}");
        }
        assert_eq!(NotStarted::parse("service-stopped my-engine@1.service"), Some(NotStarted::ServiceStopped { unit: "my-engine@1.service".into() }));
    }

    /// What the app shows comes from the same words as the helper's log line.
    #[test]
    fn a_stopped_service_reason_says_what_and_the_command_apart() {
        let why = NotStarted::ServiceStopped { unit: OLLAMA_UNIT.into() };
        assert_eq!(why.reason(), "service_stopped");
        assert_eq!(why.engine(), "Ollama");
        assert_eq!(why.command().as_deref(), Some("sudo systemctl start ollama"));
        assert_eq!(
            why.text(),
            "Ollama is installed on this computer as a system service, and that service is stopped. OpenHydra doesn't start a second copy of Ollama beside it."
        );
        assert_eq!(stopped_message("Ollama", OLLAMA_UNIT), format!("{} Start the service with: sudo systemctl start ollama", why.text()));
        assert_eq!(why.message(), stopped_message("Ollama", OLLAMA_UNIT));
        assert_eq!(label_of("other"), "other");
        assert!(starting_reason("Ollama").starts_with("Ollama runs on this computer as a system service"));
    }

    /// 12 Dec 2026: an engine that doesn't answer, whose service is installed and stopped, is a
    /// reason the person must act (whatever the autostart setting); an engine that answers is never
    /// asked about its service; a running service or none is no such reason.
    #[test]
    fn a_stopped_service_blocks_an_engine_that_does_not_answer() {
        let ollama = NotStarted::ServiceStopped { unit: OLLAMA_UNIT.into() };
        assert_eq!(stopped_service_blocks(OLLAMA_UNIT, || false, |_| SystemService::Stopped), Some(ollama));
        for s in [SystemService::Running, SystemService::Absent] {
            assert_eq!(stopped_service_blocks(OLLAMA_UNIT, || false, |_| s), None, "{s:?}");
        }
        let asked = std::cell::Cell::new(false);
        let service = |_: &str| {
            asked.set(true);
            SystemService::Stopped
        };
        assert_eq!(stopped_service_blocks(OLLAMA_UNIT, || true, service), None);
        assert!(!asked.get(), "an engine that answers isn't asked about its service");
        // The unit asked about is the one given.
        let seen = std::cell::RefCell::new(String::new());
        let _ = stopped_service_blocks("my-engine", || false, |u| {
            *seen.borrow_mut() = u.to_string();
            SystemService::Absent
        });
        assert_eq!(*seen.borrow(), "my-engine");
        assert_eq!(unit_of_engine("ollama"), Some(OLLAMA_UNIT));
        for other in ["lm-studio", "llama.cpp", "vllm", "exo", "openai"] {
            assert_eq!(unit_of_engine(other), None, "{other}");
        }
    }

    #[test]
    fn the_exit_code_is_its_own() {
        assert_eq!(EXIT_CODE, 78);
        assert_ne!(EXIT_CODE, crate::addr_in_use::EXIT_CODE);
    }

    #[test]
    fn the_stopped_message_names_the_one_command_in_plain_words() {
        let m = stopped_message("Ollama", OLLAMA_UNIT);
        assert!(m.contains("system service") && m.contains("stopped"), "{m}");
        assert!(m.contains("sudo systemctl start ollama"), "{m}");
        assert!(!m.contains("unit") && !m.contains("systemd"), "no jargon: {m}");
    }
}
