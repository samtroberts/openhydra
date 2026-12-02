// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The model catalog the Codex connector installs beside Codex's `config.toml`.
//!
//! Codex knows only the models in its catalog. For any other model (every OpenHydra model) it
//! warns "Model metadata … not found. Defaulting to fallback metadata", offers no `apply_patch`
//! tool (the model edits files through shell commands instead), assumes a 272,000-token context
//! window and leaves the model out of its `/model` list. `model_catalog_json` in `config.toml`
//! points Codex at a catalog of our own, which lists OpenHydra's models with:
//!
//! * the prompt Codex itself gives a model it has no metadata for (`vendor/codex/model-prompt.md`,
//!   Apache-2.0, see `vendor/codex/NOTICE.txt`): Codex's bundled entries carry prompts that tell the
//!   model it is GPT-5, and a catalog entry must carry one;
//! * `apply_patch` as Codex's freeform tool (the only kind Codex 0.172 accepts), which
//!   `/v1/responses` hands the model as a function taking the patch text;
//! * a context window of [`CONTEXT_WINDOW`] tokens, where Codex compacts the conversation.
//!
//! A catalog Codex can't parse stops Codex from starting, so the connector has the installed Codex
//! load its models with the new config ([`check`]) and takes the catalog back out when it can't.
//! While connected, the catalog replaces Codex's own model list: Codex is pointed at OpenHydra then.
//!
//! Fields as Codex 0.172 requires them (found by trying `codex debug models`, 26 Nov): `slug`,
//! `display_name`, `supported_reasoning_levels`, `shell_type`, `visibility`, `supported_in_api`,
//! `priority`, `support_verbosity`, `truncation_policy`, `experimental_supported_tools` and one of
//! `base_instructions` / `model_messages.instructions_template`. The values otherwise follow Codex's
//! own fallback for an unknown model (`model_info_from_slug`).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// The catalog's file name, beside `config.toml`; `model_catalog_json` names it relative to there.
pub const CATALOG_FILE: &str = "openhydra-models.json";

/// The prompt each entry carries: Codex 0.172's own for a model it has no metadata for.
const PROMPT: &str = include_str!("../vendor/codex/model-prompt.md");

/// The context window each entry declares. No engine adapter reports a model's context length
/// yet, and Codex's fallback of 272,000 tokens means it never compacts before a model's real
/// window overflows; 32,768 fits the models the network serves today, and a model with more just
/// compacts sooner than it needs to.
pub const CONTEXT_WINDOW: u64 = 32_768;

/// How long the installed Codex gets to load its models ([`check`]).
const CHECK_TIMEOUT: Duration = Duration::from_secs(15);

/// The catalog file for the Codex config at `config`.
pub fn catalog_path(config: &Path) -> PathBuf {
    config.with_file_name(CATALOG_FILE)
}

/// Beside the catalog: the SHA-256 of the catalog as we last wrote it (one per line; two while a
/// new catalog replaces the old), so a file of the user's under the same name is never replaced or
/// deleted.
fn mark_path(config: &Path) -> PathBuf {
    config.with_file_name(format!("{CATALOG_FILE}.openhydra.sum"))
}

fn digest(content: &str) -> String {
    use sha2::Digest;
    hex::encode(sha2::Sha256::digest(content.as_bytes()))
}

/// The catalog listing `models` (the ids Codex will send), first one first in Codex's list.
pub fn catalog_json(models: &[(String, String)]) -> String {
    let entries: Vec<Value> = models
        .iter()
        .enumerate()
        .map(|(i, (slug, name))| {
            json!({
                "slug": slug,
                "display_name": name,
                "description": "Served by the OpenHydra network",
                "supported_reasoning_levels": [],
                "shell_type": "unified_exec",
                "visibility": "list",
                "supported_in_api": true,
                "priority": i,
                "base_instructions": PROMPT,
                "apply_patch_tool_type": "freeform",
                "context_window": CONTEXT_WINDOW,
                "support_verbosity": false,
                "truncation_policy": { "mode": "bytes", "limit": 10_000 },
                "experimental_supported_tools": [],
            })
        })
        .collect();
    let mut out = serde_json::to_string_pretty(&json!({ "models": entries })).unwrap_or_default();
    out.push('\n');
    out
}

/// Whether the catalog file there is one we wrote (or there is none).
fn ours_or_absent(config: &Path) -> bool {
    match std::fs::read_to_string(catalog_path(config)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
        Ok(content) => {
            let d = digest(&content);
            std::fs::read_to_string(mark_path(config)).is_ok_and(|m| m.lines().any(|l| l.trim() == d))
        }
    }
}

/// Write the catalog for `models` beside `config`. `Ok(false)`, writing nothing, when a file of
/// the user's already has the name.
pub fn write(config: &Path, models: &[(String, String)]) -> Result<bool, String> {
    if !ours_or_absent(config) {
        return Ok(false);
    }
    let body = catalog_json(models);
    let (file, mark) = (catalog_path(config), mark_path(config));
    // Written whole or not at all (a temporary file renamed over it): a catalog cut short by a
    // failed write would match no mark, read as the user's, and block every later Connect.
    let tmp = config.with_file_name(format!("{CATALOG_FILE}.openhydra.tmp"));
    if let Err(e) = std::fs::write(&tmp, &body) {
        let _ = std::fs::remove_file(&tmp); // a part-written one
        return Err(format!("write {}: {e}", tmp.display()));
    }
    // Until the rename lands, the mark vouches for the old catalog and the new one alike: a stop
    // in between (a crash, a full disk) leaves whichever is there still known as ours (round 2:
    // the old one then matched no mark, read as the user's, and blocked every later Connect).
    let old = std::fs::read_to_string(&file).ok().map(|c| digest(&c));
    let both = old.iter().map(String::as_str).chain([digest(&body).as_str()]).collect::<Vec<_>>().join("\n");
    if let Err(e) = std::fs::write(&mark, both) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", mark.display()));
    }
    if let Err(e) = std::fs::rename(&tmp, &file) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", file.display()));
    }
    let _ = std::fs::write(&mark, digest(&body)); // best effort: the pair above still holds
    Ok(true)
}

/// Delete our catalog and its mark; a file of the user's under the name stays.
pub fn remove(config: &Path) {
    if ours_or_absent(config) {
        let _ = std::fs::remove_file(catalog_path(config));
    }
    let _ = std::fs::remove_file(mark_path(config));
}

/// Have the installed Codex (`codex`) load its models with the config at `config` as it now
/// stands, and confirm it lists `slug`. An error says why not (Codex's own message when it
/// refused the catalog).
pub fn check(codex: &Path, config: &Path, slug: &str) -> Result<(), String> {
    let out = debug_models(codex, config).map_err(|e| match e {
        Failure::Refused(msg) => format!("Codex couldn't load its config with OpenHydra's model catalog: {msg}"),
        Failure::NotRun(msg) => format!("couldn't run Codex here to check its model catalog: {msg}"),
    })?;
    let listed: Value = serde_json::from_str(&out).map_err(|e| format!("read Codex's model list: {e}"))?;
    let found = listed["models"].as_array().is_some_and(|ms| ms.iter().any(|m| m["slug"] == slug));
    if found {
        Ok(())
    } else {
        Err(format!("Codex loaded the catalog but doesn't list `{slug}`"))
    }
}

/// Whether the installed Codex loads its config at `config` as it now stands (without our
/// catalog, after [`check`] failed): tells a catalog Codex refused from a Codex that can't start
/// here at all, so the note says which (round 2).
pub fn loads(codex: &Path, config: &Path) -> bool {
    debug_models(codex, config).is_ok()
}

/// Why `codex debug models` gave no list.
enum Failure {
    /// Codex ran and refused the config: its message.
    Refused(String),
    /// Codex didn't run (not found, its `node` missing, too slow).
    NotRun(String),
}

/// `codex debug models` with the config at `config`: its output.
fn debug_models(codex: &Path, config: &Path) -> Result<String, Failure> {
    let home = config.parent().ok_or_else(|| Failure::NotRun("the Codex config has no folder".into()))?;
    let mut cmd = Command::new(codex);
    cmd.args(["debug", "models"])
        .env("CODEX_HOME", home)
        .env("PATH", child_path(codex))
        // Not wherever the app happens to run: a project's own `.codex/config.toml` there could
        // override what is being checked.
        .current_dir(home)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up from the app
    }
    // Its own process group, so a timeout ends `node` as well as the script that started it.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = cmd.spawn().map_err(|e| Failure::NotRun(format!("{}: {e}", codex.display())))?;
    // Read both pipes while waiting, so a long catalog listing can't fill a pipe and stall Codex.
    let mut stdout = child.stdout.take().ok_or_else(|| Failure::NotRun("no stdout".into()))?;
    let mut stderr = child.stderr.take().ok_or_else(|| Failure::NotRun("no stderr".into()))?;
    let out_reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stdout.read_to_string(&mut s);
        s
    });
    let err_reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    let deadline = Instant::now() + CHECK_TIMEOUT;
    let status = loop {
        match child.try_wait().map_err(|e| Failure::NotRun(e.to_string()))? {
            Some(s) => break s,
            None if Instant::now() >= deadline => {
                // On Windows `codex` is a `.cmd` shim: kill its whole tree, not just the shell.
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    let _ = Command::new("taskkill")
                        .args(["/T", "/F", "/PID", &child.id().to_string()])
                        .creation_flags(0x0800_0000)
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                }
                #[cfg(unix)]
                let _ = Command::new("kill")
                    .args(["-KILL", &format!("-{}", child.id())])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                let _ = child.kill();
                let _ = child.wait();
                return Err(Failure::NotRun(format!("Codex didn't load its models within {} s", CHECK_TIMEOUT.as_secs())));
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    };
    let (out, err) = (out_reader.join().unwrap_or_default(), err_reader.join().unwrap_or_default());
    if !status.success() {
        let msg = err.lines().find(|l| !l.trim().is_empty()).unwrap_or("no message").trim().trim_end_matches('.').to_string();
        // 127, or the shim's own complaint: Codex never ran (its `node` not found, say).
        if status.code() == Some(127) || msg.contains("No such file or directory") && msg.contains("node") {
            return Err(Failure::NotRun(msg));
        }
        return Err(Failure::Refused(msg));
    }
    Ok(out)
}

/// The PATH `codex` runs with. An npm-installed Codex is a `#!/usr/bin/env node` script, and an app
/// opened from the Finder or the Dock has only `/usr/bin:/bin:/usr/sbin:/sbin`, without `node`
/// (review 26 Nov: from the app the check always failed, so no catalog, and an existing one was
/// removed). So: the folder `codex` was found in and the one it links to (nvm, fnm and a `~/.local`
/// prefix keep `node` there), then the PATH as is (the user's own `node` before any other; round 2),
/// then the usual places Homebrew and Volta put `node`.
fn child_path(codex: &Path) -> std::ffi::OsString {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(d) = codex.parent() {
        dirs.push(d.to_path_buf());
    }
    if let Some(d) = std::fs::canonicalize(codex).ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        dirs.push(d);
    }
    if let Some(p) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&p));
    }
    if cfg!(not(windows)) {
        dirs.extend(["/opt/homebrew/bin", "/usr/local/bin"].map(PathBuf::from));
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(PathBuf::from(&home).join(".volta/bin"));
            dirs.push(PathBuf::from(&home).join(".local/bin"));
        }
    }
    std::env::join_paths(dirs).unwrap_or_else(|_| std::env::var_os("PATH").unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round 2: a replacement stopped between the mark and the rename leaves either catalog ours.
    #[test]
    fn a_catalog_mid_replacement_is_still_ours() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config.toml");
        let one = [("openhydra/auto".to_string(), "OpenHydra Auto".to_string())];
        assert!(write(&config, &one).unwrap());
        let old = std::fs::read_to_string(catalog_path(&config)).unwrap();
        let new = catalog_json(&[("qwen".to_string(), "qwen".to_string())]);
        // The state just before the rename: the mark holds both digests, the old file stands.
        std::fs::write(mark_path(&config), format!("{}\n{}", digest(&old), digest(&new))).unwrap();
        assert!(ours_or_absent(&config));
        std::fs::write(catalog_path(&config), &new).unwrap();
        assert!(ours_or_absent(&config), "and just after it");
        assert!(write(&config, &one).unwrap());
        assert_eq!(std::fs::read_to_string(mark_path(&config)).unwrap().trim(), digest(&old), "one digest once settled");
        std::fs::write(catalog_path(&config), "{\"mine\":true}").unwrap();
        assert!(!write(&config, &one).unwrap(), "a file of the user's is never replaced");
    }

    #[test]
    fn the_catalog_lists_each_model_with_codexs_own_fallback_prompt() {
        let cat: Value = serde_json::from_str(&catalog_json(&[
            ("openhydra/auto".into(), "OpenHydra Auto".into()),
            ("qwen3-coder:30b".into(), "qwen3-coder:30b".into()),
        ]))
        .unwrap();
        let ms = cat["models"].as_array().unwrap();
        assert_eq!(ms.len(), 2);
        assert_eq!((ms[0]["slug"].as_str(), ms[0]["priority"].as_u64()), (Some("openhydra/auto"), Some(0)));
        assert_eq!(ms[1]["display_name"], "qwen3-coder:30b");
        for m in ms {
            assert_eq!(m["apply_patch_tool_type"], "freeform");
            assert_eq!(m["context_window"], CONTEXT_WINDOW);
            let prompt = m["base_instructions"].as_str().unwrap();
            assert!(prompt.starts_with("You are a coding agent running in the Codex CLI"));
            assert!(!prompt.contains("GPT-5"), "not one of the GPT prompts");
            assert!(!prompt.contains("update_plan"), "no guide for a tool that isn't offered");
        }
    }

    #[test]
    fn a_users_own_catalog_under_our_name_is_never_replaced_or_deleted() {
        let dir = std::env::temp_dir().join(format!("oh-codex-cat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let config = dir.join("config.toml");
        let models = [("openhydra/auto".to_string(), "OpenHydra Auto".to_string())];

        assert!(write(&config, &models).unwrap());
        assert!(catalog_path(&config).exists());
        assert!(write(&config, &models).unwrap(), "ours is rewritten");
        remove(&config);
        assert!(!catalog_path(&config).exists() && !mark_path(&config).exists());

        std::fs::write(catalog_path(&config), "{\"models\":[]}").unwrap();
        assert!(!write(&config, &models).unwrap(), "a file of the user's is left alone");
        remove(&config);
        assert_eq!(std::fs::read_to_string(catalog_path(&config)).unwrap(), "{\"models\":[]}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
