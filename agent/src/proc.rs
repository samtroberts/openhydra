// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Helper programs open no console window on Windows. The desktop app calls this crate from its own
//! windowed process, which has no console: a console program started plainly from it gets a window of
//! its own (`lms ls --json` flashed one at most once a minute, Windows run 17 Dec 2026). So every
//! program this crate starts goes through [`command`]. The one exception is `launch.rs`: the tool it
//! starts is meant for the person's own terminal.

use std::ffi::OsStr;
use std::process::Command;

/// A `Command` for `program` that opens no console window on Windows (a plain `Command` elsewhere).
pub fn command<S: AsRef<OsStr>>(program: S) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW (winbase.h)
    }
    c
}

/// Windows: take over the folders that were added to `PATH` since this process started, as an
/// installer does (it changes the registry; a running program keeps the list it was started with, so
/// Ollama was "Not installed" until the app's restart, Windows run 17 Dec 2026). Whether there were any.
/// Programs started after this get them too. Nothing to do elsewhere.
pub fn refresh_path() -> bool {
    #[cfg(windows)]
    {
        let now = std::env::var_os("PATH").unwrap_or_default();
        let user = registry_path(0x8000_0001, "Environment");
        let system = registry_path(0x8000_0002, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment");
        // Ollama's installer puts it here.
        let ollama = std::env::var_os("LOCALAPPDATA").map(|d| std::path::PathBuf::from(d).join(r"Programs\Ollama"));
        let found = [user, system].into_iter().flatten().flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).chain(ollama);
        if let Some(joined) = with_new_folders(&now, found.filter(|d| d.is_dir())) {
            // SAFETY: on Windows the environment may be changed while other threads read it.
            #[allow(unused_unsafe)]
            unsafe {
                std::env::set_var("PATH", joined)
            };
            return true;
        }
    }
    false
}

/// `path` with the folders of `found` it doesn't have yet at its end; `None` when it has them all.
#[cfg_attr(not(windows), allow(dead_code))]
fn with_new_folders(path: &OsStr, found: impl Iterator<Item = std::path::PathBuf>) -> Option<std::ffi::OsString> {
    let key = |p: &std::path::Path| p.to_string_lossy().trim_end_matches(['/', '\\']).to_lowercase();
    let mut all: Vec<_> = std::env::split_paths(path).collect();
    let had = all.len();
    for d in found.filter(|d| d.is_absolute()) {
        if !all.iter().any(|h| key(h) == key(&d)) {
            all.push(d);
        }
    }
    (all.len() > had).then(|| std::env::join_paths(all).ok()).flatten()
}

/// The `Path` value under `key` of a registry root, its variables filled in.
#[cfg(windows)]
fn registry_path(root: u32, key: &str) -> Option<std::ffi::OsString> {
    use std::os::windows::ffi::OsStringExt;
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(root: isize, key: *const u16, value: *const u16, flags: u32, kind: *mut u32, data: *mut u16, bytes: *mut u32) -> i32;
    }
    const RRF_RT_REG_SZ: u32 = 2;
    let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (key, value) = (wide(key), wide("Path"));
    let mut buf = vec![0u16; 32 * 1024];
    let mut bytes = (buf.len() * 2) as u32;
    // SAFETY: NUL-terminated names, and a buffer of the length given.
    let ok = unsafe { RegGetValueW(root as i32 as isize, key.as_ptr(), value.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr(), &mut bytes) } == 0;
    let end = buf.iter().position(|c| *c == 0).unwrap_or(0);
    (ok && end > 0).then(|| std::ffi::OsString::from_wide(&buf[..end]))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    #[test]
    fn folders_added_to_path_are_taken_over_once() {
        let root = if cfg!(windows) { r"C:\" } else { "/" };
        let at = |n: &str| Path::new(root).join(n);
        let path = std::env::join_paths([at("a"), at("b")]).unwrap();
        let more = super::with_new_folders(&path, [at("B"), at("c"), at("c"), "relative".into()].into_iter()).unwrap();
        assert_eq!(std::env::split_paths(&more).collect::<Vec<_>>(), [at("a"), at("b"), at("c")]);
        assert_eq!(super::with_new_folders(&more, [at("c")].into_iter()), None);
        // On Windows: the registry's own list is read, and a second look finds nothing new.
        #[cfg(windows)]
        {
            assert!(super::registry_path(0x8000_0002, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment").unwrap().to_string_lossy().to_lowercase().contains("system32"));
            super::refresh_path();
        }
        assert!(!super::refresh_path());
    }

    /// The `.rs` files under `dir`, with their text.
    fn sources(dir: &Path, out: &mut Vec<(String, String)>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                sources(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push((p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(&p).unwrap()));
            }
        }
    }

    /// A source check, as what it prevents can only be seen on Windows.
    #[test]
    fn every_helper_program_is_started_without_a_window() {
        // launch.rs starts the person's tool in their terminal; the others aren't built on Windows
        // where they start something (checked below), or are tests only.
        let allowed = ["proc.rs", "launch.rs", "power.rs", "leftovers.rs", "engine_service.rs", "chain_test.rs"];
        let mut files = Vec::new();
        sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
        assert!(files.len() > 50);
        let plain: Vec<String> = files
            .iter()
            .filter(|(name, _)| !allowed.contains(&name.as_str()))
            .flat_map(|(name, text)| {
                let code = &text[..text.find("\nmod tests {").unwrap_or(text.len())];
                code.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains("Command::new(")).map(move |l| format!("{name}: {}", l.trim())).collect::<Vec<_>>()
            })
            .collect();
        assert!(plain.is_empty(), "started without `proc::command`:\n{}", plain.join("\n"));
        let of = |n: &str| files.iter().find(|f| f.0 == n).unwrap().1.clone();
        assert!(of("power.rs").split("Command::new(").count() == 3 && of("power.rs").split("#[cfg(target_os = \"windows\")]").skip(1).all(|w| !w[..w.len().min(400)].contains("Command::new(")));
        assert!(of("leftovers.rs").contains("#[cfg(unix)]\npub fn ps_procs()"));
        assert!(of("engine_service.rs").contains("#[cfg(target_os = \"linux\")]\n    {\n        probe_at("));
    }

    #[test]
    fn a_command_still_runs_and_returns_its_output() {
        let out = if cfg!(windows) { super::command("cmd").args(["/C", "echo", "ok"]).output() } else { super::command("echo").arg("ok").output() }.unwrap();
        assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("ok"));
    }
}
