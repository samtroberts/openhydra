// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Connectors for coding tools installed inside WSL (Windows only).
//!
//! A tool installed in a WSL distro reads its config from the distro's Linux home, not the
//! Windows one, so Connect on Windows also writes the config of each distro where the tool is
//! installed (through `\\wsl.localhost\<distro>\…`), with the same writers, backups and record of
//! replaced values as the native config. The configs written are remembered in
//! `~/.openhydra/connect-wsl.json`, so Disconnect undoes them even if the tool has since gone.
//!
//! Reaching the gateway: the configs point at the same `127.0.0.1:<port>` as on Windows, which a
//! process inside WSL 2 reaches only with mirrored networking. In the default NAT mode,
//! `127.0.0.1` inside WSL is the distro itself; reaching Windows would mean the gateway listening
//! beyond loopback, which it doesn't. So without mirrored networking a distro's tool is left alone
//! and the report says why. The mode is asked of WSL itself (`wslinfo --networking-mode`, the mode
//! in effect: a `.wslconfig` setting is ignored on Windows 10 and until `wsl --shutdown`), and read
//! from `.wslconfig` only when `wslinfo` is too old to have it.
//!
//! Every `wsl.exe` call has a time limit (a stopped distro boots first), WSL isn't run at all on a
//! PC without it (its stub would offer to install WSL), and distros only start when the user asks
//! to connect: the key refresh at the app's start re-wires only distros already running.
//!
//! Only the parsing below is exercised by the tests on every platform; the `wsl.exe` calls run on
//! Windows only. (Review 26 Nov: checked against the WSL source, never run on Windows.)

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::connect::ToolSpec;

/// Distros that are another program's plumbing (Docker Desktop's, Rancher Desktop's, Podman's),
/// never a user's tools: starting one outside its manager does no good.
#[cfg_attr(not(windows), allow(dead_code))]
const SKIPPED_DISTROS: &[&str] =
    &["docker-desktop", "docker-desktop-data", "rancher-desktop", "rancher-desktop-data", "podman-machine-default"];

/// Text that may be UTF-16LE (with or without a BOM; `wsl.exe` output, a `.wslconfig` PowerShell
/// wrote) or UTF-8 (with or without a BOM).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn decode_text(raw: &[u8]) -> String {
    let bom16 = raw.starts_with(&[0xff, 0xfe]);
    let utf16 = bom16 || (raw.len() >= 2 && raw.len() % 2 == 0 && raw.iter().skip(1).step_by(2).filter(|b| **b == 0).count() * 2 >= raw.len() / 2);
    let text = if utf16 {
        let units: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(raw).into_owned()
    };
    text.trim_start_matches('\u{feff}').to_string()
}

/// Distro names from `wsl.exe --list --quiet` (UTF-16LE, or UTF-8 when `WSL_UTF8=1` is set).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn parse_distro_list(raw: &[u8]) -> Vec<String> {
    decode_text(raw)
        .lines()
        .map(|l| l.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}' || c == '\0').to_string())
        .filter(|l| !l.is_empty() && !SKIPPED_DISTROS.iter().any(|s| l.eq_ignore_ascii_case(s)))
        .collect()
}

/// Whether a `.wslconfig` turns on mirrored networking: `networkingMode=mirrored` under `[wsl2]`,
/// or under `[experimental]`, where WSL still honours it from its 2.0 days (`WslCoreConfig.cpp`).
/// Read only when `wslinfo` can't say what is in effect.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn mirrored_networking(wslconfig: &str) -> bool {
    let mut in_section = false;
    for line in wslconfig.trim_start_matches('\u{feff}').lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        if let Some(section) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            let section = section.trim();
            in_section = section.eq_ignore_ascii_case("wsl2") || section.eq_ignore_ascii_case("experimental");
            continue;
        }
        if !in_section {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            if k.trim().eq_ignore_ascii_case("networkingMode") {
                return v.trim().trim_matches(['"', '\'']).eq_ignore_ascii_case("mirrored");
            }
        }
    }
    false
}

/// Why a distro's tool was left alone: WSL's networking in effect (`wslinfo --networking-mode`, or
/// `None` when it couldn't say) and whether `.wslconfig` asks for mirrored. When it asks and WSL
/// still isn't mirrored, the user did their part and WSL couldn't (Windows Server 2025 on AWS, 26
/// Nov: "Failed to configure network (networkingMode Mirrored), falling back to networkingMode
/// None"); telling them to set it again would mislead.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn left_alone_note(distro: &str, label: &str, effective: Option<&str>, requested_mirrored: bool) -> String {
    let mode = effective.unwrap_or("unknown");
    if requested_mirrored {
        format!(
            "{distro}: {label} is installed in WSL but was left alone — .wslconfig asks for mirrored networking, but WSL is \
             running with '{mode}' (WSL couldn't set mirrored up on this Windows: it needs Windows 11 22H2 or later), so \
             {label} in WSL can't reach the gateway at 127.0.0.1"
        )
    } else {
        format!(
            "{distro}: {label} is installed in WSL but was left alone — WSL ('{mode}' networking) reaches the gateway at \
             127.0.0.1 only with mirrored networking (networkingMode=mirrored under [wsl2] in %USERPROFILE%\\.wslconfig, \
             then `wsl --shutdown`; Windows 11 22H2 or later)"
        )
    }
}

/// The last non-empty line of a command's output: what the script printed, after anything a login
/// profile printed first ("Agent pid …").
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn last_line(out: &str) -> &str {
    out.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("")
}

/// Where the tool's config is inside a distro, from the probe's three lines (`$HOME`,
/// `$XDG_CONFIG_HOME`, `$CODEX_HOME`): those variables are honoured as the tools themselves do.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn config_in_distro(kind: crate::connect::Kind, home: &str, xdg: &str, codex_home: &str) -> String {
    use crate::connect::Kind;
    let home = home.trim_end_matches('/');
    match kind {
        Kind::CodexToml if codex_home.starts_with('/') => format!("{}/config.toml", codex_home.trim_end_matches('/')),
        Kind::OpencodeJson if xdg.starts_with('/') => format!("{}/opencode/opencode.json", xdg.trim_end_matches('/')),
        _ => format!("{home}/{}", crate::connect::home_relative(kind)),
    }
}

/// The Windows path of `linux_path` (absolute) inside `distro`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn unc_path(distro: &str, linux_path: &str) -> PathBuf {
    PathBuf::from(format!(r"\\wsl.localhost\{distro}{}", linux_path.replace('/', "\\")))
}

/// The distro a remembered `\\wsl.localhost\<distro>\…` path is in.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn distro_of(path: &str) -> Option<&str> {
    path.strip_prefix(r"\\wsl.localhost\").and_then(|r| r.split('\\').next()).filter(|d| !d.is_empty())
}

/// The environment the checks run with, as a login shell would have it: the login profiles'
/// PATH, `XDG_CONFIG_HOME` and `CODEX_HOME` (read in a subshell, so a missing or failing profile
/// can't end the script: `.` of a missing file aborts `dash`; round 2), then what an interactive
/// `bash` adds (`.bashrc` is where nvm and most `export`s live), then where npm, nvm and Volta put
/// tools.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const ENV_SETUP: &str = r#"__oh_env() { printf '%s\n%s\n%s\n' "$PATH" "${XDG_CONFIG_HOME:-}" "${CODEX_HOME:-}"; }; __oh_take() { [ -n "$(printf '%s\n' "$1" | sed -n 1p)" ] || return 0; PATH=$(printf '%s\n' "$1" | sed -n 1p); __x=$(printf '%s\n' "$1" | sed -n 2p); [ -n "$__x" ] && XDG_CONFIG_HOME=$__x; __x=$(printf '%s\n' "$1" | sed -n 3p); [ -n "$__x" ] && CODEX_HOME=$__x; return 0; }; __oh_take "$( { [ -r /etc/profile ] && . /etc/profile; [ -r "$HOME/.profile" ] && . "$HOME/.profile"; } </dev/null >/dev/null 2>&1; __oh_env )"; if command -v bash >/dev/null 2>&1; then __oh_take "$(PATH="$PATH" XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-}" CODEX_HOME="${CODEX_HOME:-}" bash -ic 'printf "%s\n%s\n%s\n" "$PATH" "${XDG_CONFIG_HOME:-}" "${CODEX_HOME:-}"' </dev/null 2>/dev/null | tail -n 3)"; fi; PATH="$HOME/.local/bin:$HOME/.npm-global/bin:$HOME/.volta/bin:$PATH"; for d in "$HOME"/.nvm/versions/node/*/bin; do [ -d "$d" ] && PATH="$d:$PATH"; done"#;

/// The check that `bin` is on the PATH as a Linux program, not a Windows one on a Windows drive
/// (`wslpath -w` names a drive whatever the automount root is; round 2: only `/mnt/…` was caught).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn linux_bin_check(bin: &str) -> String {
    let q = format!("'{}'", bin.replace('\'', r"'\''"));
    format!(
        r#"{{ p=$(command -v {q} 2>/dev/null) && w=$(wslpath -w "$p" 2>/dev/null || printf '%s' "$p") && case "$w" in [A-Za-z]:*|/mnt/[a-z]/*) false;; *) true;; esac; }}"#
    )
}

/// What `wslinfo` says of WSL's networking: the mode; "unknown" when there is no `wslinfo` or it
/// predates the question; "failed" when it knows the question and fails.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const NETWORKING_MODE: &str = "if command -v wslinfo >/dev/null 2>&1 && wslinfo --help 2>&1 | grep -q networking-mode; then wslinfo --networking-mode 2>/dev/null || echo failed; else echo unknown; fi";

/// The Linux path of a remembered `\\wsl.localhost\<distro>\…` path.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn linux_path_of(path: &str) -> Option<String> {
    let rest = path.strip_prefix(r"\\wsl.localhost\")?;
    let (_, linux) = rest.split_once('\\')?;
    Some(format!("/{}", linux.replace('\\', "/")))
}

/// Where the WSL configs we wrote are remembered: `{ "<tool>": ["<path>", …] }`.
#[cfg_attr(not(windows), allow(dead_code))]
fn targets_file() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(|h| PathBuf::from(h).join(".openhydra").join("connect-wsl.json"))
}

#[cfg_attr(not(windows), allow(dead_code))]
fn read_targets() -> BTreeMap<String, Vec<String>> {
    targets_file()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// Written whole or not at all (a temporary file renamed over it): a torn write would read as
/// empty, and every remembered config would be forgotten.
#[cfg_attr(not(windows), allow(dead_code))]
fn write_targets(targets: &BTreeMap<String, Vec<String>>) {
    let Some(file) = targets_file() else { return };
    if targets.is_empty() {
        let _ = std::fs::remove_file(&file);
        return;
    }
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(body) = serde_json::to_string_pretty(targets) {
        let tmp = file.with_extension("json.tmp");
        if std::fs::write(&tmp, body).is_ok() && std::fs::rename(&tmp, &file).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

/// Whether WSL is installed here (always false off Windows). Asked without running `wsl.exe`.
pub fn installed() -> bool {
    #[cfg(windows)]
    {
        windows::wsl_installed()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether WSL's networking mode in effect (`wslinfo --networking-mode`) lets a distro's tool reach
/// the gateway at Windows' `127.0.0.1`: mirrored networking, or WSL 1, which shares Windows'
/// network outright (round 2: it was left alone).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn reaches_windows_loopback(mode: &str) -> bool {
    mode == "mirrored" || mode == "wsl1"
}

/// Serialises changes to the remembered targets between the app and the CLI (and threads of
/// either): the in-process lock, then a lock file (`create_new`; one older than a few minutes is a
/// crashed run's and is taken over).
#[cfg_attr(not(windows), allow(dead_code))]
fn with_targets_lock<T>(f: impl FnOnce() -> T) -> T {
    static IN_PROCESS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = IN_PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    let lock = targets_file().map(|f| f.with_extension("lock"));
    let mut held = false;
    if let Some(lock) = &lock {
        if let Some(dir) = lock.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let give_up = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            if std::fs::OpenOptions::new().write(true).create_new(true).open(lock).is_ok() {
                held = true;
                break;
            }
            let stale = std::fs::metadata(lock)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > std::time::Duration::from_secs(300));
            if stale {
                let _ = std::fs::remove_file(lock);
                continue;
            }
            if std::time::Instant::now() >= give_up {
                break; // go ahead unlocked rather than lose the user's Connect
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    let out = f();
    if held {
        if let Some(lock) = &lock {
            let _ = std::fs::remove_file(lock);
        }
    }
    out
}

/// Change the remembered targets as they are on disk now, under the lock: what another Connect or
/// Disconnect recorded meanwhile is kept (round 2: each wrote back the copy it had read at its
/// start, and one's changes were lost).
#[cfg_attr(not(windows), allow(dead_code))]
fn update_targets(change: impl FnOnce(&mut BTreeMap<String, Vec<String>>)) {
    with_targets_lock(|| {
        let mut targets = read_targets();
        change(&mut targets);
        write_targets(&targets);
    })
}

/// Wire `spec`'s installs inside WSL distros to the gateway at `origin`. One line per distro where
/// the tool is installed: the config written, or why it was left alone. Empty off Windows, or with
/// no WSL.
pub fn apply(spec: &ToolSpec, origin: &str, models: &[String]) -> Vec<String> {
    #[cfg(windows)]
    {
        windows::apply(spec, origin, models)
    }
    #[cfg(not(windows))]
    {
        let _ = (spec, origin, models);
        Vec::new()
    }
}

/// Undo [`apply`] for every WSL config remembered for `spec`. One line per config. A config that
/// couldn't be undone (its distro unreachable, say) stays remembered, for the next Disconnect.
pub fn disconnect(spec: &ToolSpec) -> Vec<String> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let Some(paths) = read_targets().remove(spec.key) else { return Vec::new() };
    let mut done = Vec::new();
    let notes = paths
        .iter()
        .map(|p| match crate::connect::disconnect_at(spec, std::path::Path::new(p)) {
            Ok(r) => {
                done.push(p.clone());
                format!("{p}: {}", r.action)
            }
            Err(e) => format!("{p}: {e} (kept, to undo next time)"),
        })
        .collect();
    // Only the configs undone are forgotten; one a Connect added meanwhile stays.
    update_targets(|t| {
        if let Some(list) = t.get_mut(spec.key) {
            list.retain(|p| !done.contains(p));
            if list.is_empty() {
                t.remove(spec.key);
            }
        }
    });
    notes
}

/// The gateway key changed: re-wire the remembered WSL configs that lack it, in distros that are
/// running (a stopped one would be started; it gets the key at its next Connect). `(label, outcome)`
/// per config re-wired.
pub fn refresh_running(origin: &str, api_key: &str) -> Vec<(String, Result<crate::connect::ConnectReport, String>)> {
    #[cfg(windows)]
    {
        windows::refresh_running(origin, api_key)
    }
    #[cfg(not(windows))]
    {
        let _ = (origin, api_key);
        Vec::new()
    }
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// No console window flashes up when the desktop app (a GUI process) runs these.
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    /// One `wsl.exe` call, a distro's boot included.
    const CALL_LIMIT: Duration = Duration::from_secs(45);
    /// All of one Connect's WSL work.
    const TOTAL_LIMIT: Duration = Duration::from_secs(120);

    /// `exe args…`, its stdout when it succeeds within `limit`; killed (with its children) past it.
    pub(super) fn run(exe: &str, args: &[&str], limit: Duration) -> Option<Vec<u8>> {
        let mut child = Command::new(exe)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .ok()?;
        let mut stdout = child.stdout.take()?;
        // Over a channel, so a process the command left behind holding the pipe open can't keep
        // us waiting for the output past the limit (round 2).
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = std::io::Read::read_to_end(&mut stdout, &mut buf);
            let _ = tx.send(buf);
        });
        let deadline = Instant::now() + limit;
        let status = loop {
            match child.try_wait().ok()? {
                Some(s) => break s,
                None if Instant::now() >= deadline => {
                    let _ = Command::new("taskkill")
                        .args(["/T", "/F", "/PID", &child.id().to_string()])
                        .creation_flags(CREATE_NO_WINDOW)
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        };
        let left = deadline.saturating_duration_since(Instant::now()).max(Duration::from_secs(1));
        let out = rx.recv_timeout(left).ok()?;
        status.success().then_some(out)
    }

    /// Whether WSL is installed at all, without running `wsl.exe` (on a PC without it, the inbox
    /// stub offers to install WSL and waits): its per-user registry key exists.
    pub(super) fn wsl_installed() -> bool {
        run("reg", &["query", r"HKCU\Software\Microsoft\Windows\CurrentVersion\Lxss"], Duration::from_secs(10)).is_some()
    }

    /// The time one Connect's WSL work may still take: each call gets at most this, so the total
    /// holds however many calls there are (round 2: each got its full limit, and ten distros took
    /// many minutes).
    #[derive(Clone, Copy)]
    struct Budget(Instant);

    impl Budget {
        fn new() -> Self {
            Budget(Instant::now() + TOTAL_LIMIT)
        }
        fn left(self) -> Option<Duration> {
            let left = self.0.saturating_duration_since(Instant::now());
            (left > Duration::from_secs(1)).then_some(left.min(CALL_LIMIT))
        }
    }

    fn wsl(budget: Budget, args: &[&str]) -> Option<Vec<u8>> {
        run("wsl.exe", args, budget.left()?)
    }

    /// `script` run by `sh` in `distro`, the arguments passed exactly (`-e`, not through the user's
    /// own login shell); the last line it printed.
    fn in_distro(budget: Budget, distro: &str, script: &str) -> Option<String> {
        let out = wsl(budget, &["-d", distro, "-e", "sh", "-c", script])?;
        Some(last_line(&decode_text(&out)).to_string())
    }

    /// Single-quoted for `sh`.
    fn sh_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', r"'\''"))
    }

    use super::ENV_SETUP;

    /// The tool is installed in `distro`: one of its binaries is on the PATH (a Linux one: WSL puts
    /// the Windows PATH in too, and a Windows install's npm shim on a Windows drive would otherwise
    /// count), or the config directory it creates exists.
    fn installed(budget: Budget, distro: &str, spec: &ToolSpec, rel: &str) -> bool {
        let dir = rel.rsplit_once('/').map_or(rel, |(d, _)| d);
        let mut checks: Vec<String> = spec.bins.iter().map(|b| super::linux_bin_check(b)).collect();
        checks.push(format!("[ -d \"$HOME\"/{} ]", sh_quote(dir)));
        in_distro(budget, distro, &format!("{ENV_SETUP}; if {}; then echo yes; else echo no; fi", checks.join(" || "))).is_some_and(|o| o == "yes")
    }

    /// Make the files we wrote in `distro` (the config and the record, backup and mark beside it)
    /// its user's alone: written through `\\wsl.localhost`, they take the distro's default mode,
    /// readable by all, and they hold the gateway key (round 2). Best effort.
    fn make_private(budget: Budget, distro: &str, linux_path: &str) {
        let _ = wsl(budget, &["-d", distro, "-e", "sh", "-c", r#"chmod 600 -- "$1" "$1".openhydra.* 2>/dev/null; true"#, "sh", linux_path]);
    }

    /// Whether `.wslconfig` asks for mirrored networking.
    fn requested_mirrored() -> bool {
        std::env::var_os("USERPROFILE")
            .map(|h| PathBuf::from(h).join(".wslconfig"))
            .and_then(|f| std::fs::read(f).ok())
            .is_some_and(|raw| mirrored_networking(&decode_text(&raw)))
    }

    /// WSL's networking mode in effect, asked of WSL in `distro` (`None` when its `wslinfo` is too
    /// old to say, or it didn't answer). A `wslinfo` that knows the question and fails answers
    /// "failed": not mirrored, whatever `.wslconfig` asks (round 2).
    fn networking_mode(budget: Budget, distro: &str) -> Option<String> {
        in_distro(budget, distro, super::NETWORKING_MODE).filter(|m| !m.is_empty() && m != "unknown")
    }

    pub(super) fn apply(spec: &ToolSpec, origin: &str, models: &[String]) -> Vec<String> {
        if !wsl_installed() {
            return Vec::new();
        }
        let budget = Budget::new();
        let Some(list) = wsl(budget, &["--list", "--quiet"]) else { return Vec::new() };
        let rel = crate::connect::home_relative(spec.kind);
        let slow = |d: &str| format!("{d}: not checked (WSL is slow to answer; Connect again to retry)");
        let mut notes = Vec::new();
        let mut distros = Vec::new();
        for d in parse_distro_list(&list) {
            if budget.left().is_none() {
                notes.push(slow(&d));
                continue;
            }
            if installed(budget, &d, spec, rel) {
                distros.push(d);
            }
        }
        let earlier = read_targets().remove(spec.key).unwrap_or_default();
        let requested = requested_mirrored();
        let mut added = Vec::new();
        for d in distros {
            if budget.left().is_none() {
                notes.push(slow(&d));
                continue;
            }
            // The mode in effect when WSL can say; the file's setting only when it can't.
            let mode = networking_mode(budget, &d);
            let reachable = match mode.as_deref() {
                Some(m) => reaches_windows_loopback(m),
                None => requested,
            };
            if !reachable {
                let mut note = left_alone_note(&d, spec.label, mode.as_deref(), requested);
                // Wired by an earlier Connect, when WSL could reach the gateway: still pointing at it.
                if let Some(p) = earlier.iter().find(|p| distro_of(p).is_some_and(|x| x.eq_ignore_ascii_case(&d))) {
                    note.push_str(&format!(". Its config from an earlier Connect ({p}) is still wired; Disconnect removes it"));
                }
                notes.push(note);
                continue;
            }
            let probe = in_distro_lines(budget, &d, &format!(r#"{ENV_SETUP}; printf '%s\n%s\n%s\n' "$HOME" "${{XDG_CONFIG_HOME:-}}" "${{CODEX_HOME:-}}""#));
            let Some([home, xdg, codex_home]) = probe else {
                notes.push(format!("{d}: couldn't find the home directory"));
                continue;
            };
            let linux_path = config_in_distro(spec.kind, &home, &xdg, &codex_home);
            let path = unc_path(&d, &linux_path);
            match crate::connect::apply_at(spec, &path, origin, models) {
                Ok(r) => {
                    make_private(budget, &d, &linux_path);
                    notes.push(format!("{d}: {} {}", r.action, r.path));
                    added.push(r.path);
                }
                Err(e) => notes.push(format!("{d}: {e}")),
            }
        }
        if !added.is_empty() {
            update_targets(|t| {
                let list = t.entry(spec.key.to_string()).or_default();
                for p in added {
                    if !list.contains(&p) {
                        list.push(p);
                    }
                }
            });
        }
        notes
    }

    /// The probe's three lines (the last three printed, after any profile noise).
    fn in_distro_lines(budget: Budget, distro: &str, script: &str) -> Option<[String; 3]> {
        let out = wsl(budget, &["-d", distro, "-e", "sh", "-c", script])?;
        let text = decode_text(&out);
        let lines: Vec<&str> = text.lines().collect();
        if lines.len() < 3 {
            return None;
        }
        let [h, x, c] = [lines[lines.len() - 3], lines[lines.len() - 2], lines[lines.len() - 1]].map(|l| l.trim().to_string());
        h.starts_with('/').then_some([h, x, c])
    }

    pub(super) fn refresh_running(origin: &str, api_key: &str) -> Vec<(String, Result<crate::connect::ConnectReport, String>)> {
        let targets = read_targets();
        if targets.is_empty() || !wsl_installed() {
            return Vec::new();
        }
        let budget = Budget::new();
        let running = wsl(budget, &["--list", "--running", "--quiet"]).map(|l| parse_distro_list(&l)).unwrap_or_default();
        let mut out = Vec::new();
        for (key, paths) in &targets {
            let Some(spec) = crate::connect::spec(key) else { continue };
            for p in paths {
                let in_running = distro_of(p).is_some_and(|d| running.iter().any(|r| r.eq_ignore_ascii_case(d)));
                let path = std::path::Path::new(p);
                if in_running && crate::connect::needs_key_refresh_at(spec.kind, path, api_key) {
                    let r = crate::connect::refresh_at(spec, path, origin);
                    if let (Ok(_), Some(d), Some(linux)) = (&r, distro_of(p), linux_path_of(p)) {
                        make_private(budget, d, &linux);
                    }
                    out.push((format!("{key} (WSL {})", distro_of(p).unwrap_or("?")), r));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utf16le(s: &str, bom: bool) -> Vec<u8> {
        let mut out = Vec::new();
        if bom {
            out.extend_from_slice(&[0xff, 0xfe]);
        }
        for u in s.encode_utf16() {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    }

    #[test]
    fn distro_lists_are_read_in_either_encoding() {
        let text = "Ubuntu-24.04\r\ndocker-desktop\r\nDebian\r\n\r\n";
        let want = vec!["Ubuntu-24.04".to_string(), "Debian".to_string()];
        assert_eq!(parse_distro_list(&utf16le(text, false)), want);
        assert_eq!(parse_distro_list(&utf16le(text, true)), want);
        assert_eq!(parse_distro_list(text.as_bytes()), want, "WSL_UTF8=1");
        assert!(parse_distro_list(b"").is_empty());
    }

    #[test]
    fn mirrored_networking_is_read_from_the_wsl2_section() {
        assert!(mirrored_networking("[wsl2]\nmemory=8GB\nnetworkingMode=mirrored\n"));
        assert!(mirrored_networking("[WSL2]\r\n  NetworkingMode = \"Mirrored\" # yes\r\n"));
        assert!(!mirrored_networking("[wsl2]\nnetworkingMode=NAT\n"));
        assert!(mirrored_networking("[experimental]\nnetworkingMode=mirrored\n"), "WSL still honours the 2.0-era section");
        assert!(!mirrored_networking("[other]\nnetworkingMode=mirrored\n"));
        // WSL's own Settings app writes a BOM; PowerShell 5.1 writes UTF-16LE (review 26 Nov).
        assert!(mirrored_networking("\u{feff}[wsl2]\nnetworkingMode=mirrored\n"));
        assert!(mirrored_networking(&decode_text(&utf16le("[wsl2]\r\nnetworkingMode=mirrored\r\n", true))));
        assert!(!mirrored_networking("[wsl2]\n# networkingMode=mirrored\n"), "a comment");
        assert!(!mirrored_networking(""));
    }

    #[test]
    fn a_linux_path_maps_into_the_distro() {
        assert_eq!(
            unc_path("Ubuntu", "/home/sam/.claude/settings.json"),
            PathBuf::from(r"\\wsl.localhost\Ubuntu\home\sam\.claude\settings.json")
        );
    }

    #[test]
    fn noisy_profiles_paths_and_overrides_are_read_right() {
        assert_eq!(last_line("Agent pid 1234\nyes\n\n"), "yes", "a profile's output comes first");
        assert_eq!(distro_of(r"\\wsl.localhost\Ubuntu-24.04\home\sam\.claude\settings.json"), Some("Ubuntu-24.04"));
        assert_eq!(distro_of(r"C:\Users\sam\.claude\settings.json"), None);
        use crate::connect::Kind;
        assert_eq!(config_in_distro(Kind::CodexToml, "/home/sam", "", "/home/sam/.config/codex"), "/home/sam/.config/codex/config.toml");
        assert_eq!(config_in_distro(Kind::CodexToml, "/home/sam/", "", ""), "/home/sam/.codex/config.toml");
        assert_eq!(config_in_distro(Kind::OpencodeJson, "/home/sam", "/home/sam/.cfg", ""), "/home/sam/.cfg/opencode/opencode.json");
        assert_eq!(config_in_distro(Kind::ClaudeSettings, "/root", "/x", "/y"), "/root/.claude/settings.json");
        assert!(parse_distro_list(&utf16le("Ubuntu\r\nrancher-desktop\r\npodman-machine-default\r\n", true)) == vec!["Ubuntu".to_string()]);
    }

    /// Round 2: WSL 1 shares Windows' network, so it reaches the gateway; paths map back.
    #[test]
    fn wsl1_reaches_the_gateway_and_paths_map_back() {
        assert!(reaches_windows_loopback("mirrored") && reaches_windows_loopback("wsl1"));
        assert!(!reaches_windows_loopback("nat") && !reaches_windows_loopback("none") && !reaches_windows_loopback("failed"));
        assert_eq!(linux_path_of(r"\\wsl.localhost\Ubuntu\home\sam\.codex\config.toml").as_deref(), Some("/home/sam/.codex/config.toml"));
        assert_eq!(linux_path_of(r"C:\Users\sam\x"), None);
    }

    #[cfg(unix)]
    fn sh(home: &std::path::Path, path: &str, script: &str) -> String {
        sh_with("sh", home, path, script)
    }

    #[cfg(unix)]
    fn sh_with(shell: &str, home: &std::path::Path, path: &str, script: &str) -> String {
        let out = std::process::Command::new(shell)
            .args(["-c", script])
            .env_clear()
            .env("HOME", home)
            .env("PATH", path)
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    /// Round 2: the checks' environment setup survives a missing or failing profile (`.` of a
    /// missing file ends `dash`), and takes `CODEX_HOME` and PATH from the profile and `.bashrc`.
    #[cfg(unix)]
    #[test]
    fn the_environment_setup_survives_any_profile() {
        // Ubuntu's `sh` is dash, which a `.` of a missing file ends; run it there too where it's here.
        for shell in ["sh", "/bin/dash", "/usr/bin/dash"] {
            if shell == "sh" || std::path::Path::new(shell).exists() {
                env_setup_survives(shell);
            }
        }
    }

    #[cfg(unix)]
    fn env_setup_survives(shell: &str) {
        let sh = |home: &std::path::Path, path: &str, script: &str| sh_with(shell, home, path, script);
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let base = "/usr/bin:/bin";
        let probe = format!(r#"{ENV_SETUP}; printf '%s|%s\n' "${{CODEX_HOME:-}}" "$PATH""#);
        // No profile at all.
        let out = sh(home, base, &probe);
        assert!(out.starts_with('|') && out.contains("/usr/bin"), "{out}");
        // A profile that exports, and one that fails part-way.
        std::fs::write(home.join(".profile"), "export CODEX_HOME=/opt/codex-home\nPATH=/opt/tools/bin:$PATH\n").unwrap();
        let out = sh(home, base, &probe);
        assert!(out.starts_with("/opt/codex-home|") && out.contains("/opt/tools/bin"), "{out}");
        std::fs::write(home.join(".profile"), "export CODEX_HOME=/half\nexit 3\n").unwrap();
        let out = sh(home, base, &format!("{ENV_SETUP}; echo reached"));
        assert_eq!(out.lines().last(), Some("reached"), "a profile that exits ends nothing");
        // What `.bashrc` exports (the interactive shell's), when there is a bash.
        if std::path::Path::new("/bin/bash").exists() {
            std::fs::remove_file(home.join(".profile")).unwrap();
            std::fs::write(home.join(".bashrc"), "echo noise\nexport CODEX_HOME=/from/bashrc\n").unwrap();
            let out = sh(home, base, &probe);
            assert!(out.starts_with("/from/bashrc|"), "{out}");
        }
    }

    /// Round 2: a program on a Windows drive isn't a Linux install, whatever the automount root.
    #[cfg(unix)]
    #[test]
    fn a_windows_program_on_the_path_is_not_a_linux_install() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let exe = |name: &str, body: &str| {
            let f = bin.join(name);
            std::fs::write(&f, body).unwrap();
            std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        exe("codex", "#!/bin/sh\n");
        let path = format!("{}:/usr/bin:/bin", bin.display());
        let check = format!("if {}; then echo yes; else echo no; fi", linux_bin_check("codex"));
        assert_eq!(sh(dir.path(), &path, &check), "yes", "no wslpath: judged by the path");
        exe("wslpath", "#!/bin/sh\necho 'C:\\Users\\sam\\AppData\\Roaming\\npm\\codex'\n");
        assert_eq!(sh(dir.path(), &path, &check), "no", "on a Windows drive");
        exe("wslpath", "#!/bin/sh\necho '\\\\wsl.localhost\\Ubuntu\\usr\\bin\\codex'\n");
        assert_eq!(sh(dir.path(), &path, &check), "yes");
        assert_eq!(sh(dir.path(), &path, &format!("if {}; then echo yes; else echo no; fi", linux_bin_check("nope"))), "no");
    }

    #[test]
    fn a_tool_left_alone_is_told_why() {
        let asked = left_alone_note("Ubuntu", "Codex", Some("none"), true);
        assert!(asked.contains("asks for mirrored") && asked.contains("'none'") && asked.contains("Windows 11"), "{asked}");
        assert!(!asked.contains("networkingMode=mirrored under"), "no telling them to set what they set: {asked}");
        let nat = left_alone_note("Ubuntu", "Codex", Some("nat"), false);
        assert!(nat.contains("'nat'") && nat.contains("networkingMode=mirrored under [wsl2]"), "{nat}");
    }
}
