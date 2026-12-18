// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Keeps printing panic-free (`openhydra_protocol::quiet_out`): every crate root of the agent, network
//! and protocol crates declares the four print macros above its first module, and nothing calls `std`'s
//! by path. The behaviour itself is tested end to end in `agent/tests/helper_exit_e2e.rs`.

use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

/// The crate roots that run in a helper's (or a bootstrap's) process.
const ROOTS: &[&str] = &["agent/src/lib.rs", "agent/src/main.rs", "network/src/lib.rs", "network/src/bootstrap_bin.rs", "protocol/src/lib.rs"];

#[test]
fn every_crate_root_declares_the_quiet_print_macros_above_its_first_module() {
    for root in ROOTS {
        let src = std::fs::read_to_string(repo().join(root)).unwrap();
        let first_mod = src
            .lines()
            .position(|l| {
                let t = l.trim_start();
                (t.starts_with("mod ") || t.starts_with("pub mod ")) && !t.starts_with("pub mod quiet_out;")
            })
            .unwrap_or(usize::MAX);
        for name in ["print", "println", "eprint", "eprintln"] {
            let decl = format!("macro_rules! {name} {{");
            let at = src.lines().position(|l| l.trim_start() == decl);
            let Some(at) = at else { panic!("{root}: no `{decl}`") };
            assert!(at < first_mod, "{root}: `{decl}` must come before the first module (line {})", first_mod + 1);
            let prev = src.lines().nth(at - 1).unwrap_or("").trim();
            assert_eq!(prev, "#[cfg(not(test))]", "{root}: `{decl}` is for non-test builds");
        }
    }
}

#[test]
fn no_other_binaries_and_no_std_print_macros_by_path() {
    // A new binary needs the macros too: add it to ROOTS (and declare them in it).
    assert!(!repo().join("agent/src/bin").exists(), "agent/src/bin: add its roots to ROOTS");
    assert!(!repo().join("network/src/bin").exists(), "network/src/bin: add its roots to ROOTS");
    assert!(!repo().join("protocol/src/bin").exists(), "protocol/src/bin: add its roots to ROOTS");
    assert!(!std::fs::read_to_string(repo().join("protocol/Cargo.toml")).unwrap().contains("[[bin]]"), "protocol: a new [[bin]] needs the macros (ROOTS)");
    let agent_toml = std::fs::read_to_string(repo().join("agent/Cargo.toml")).unwrap();
    assert!(!agent_toml.contains("[[bin]]"), "agent/Cargo.toml: a new [[bin]] needs the macros (ROOTS)");
    let net_toml = std::fs::read_to_string(repo().join("network/Cargo.toml")).unwrap();
    assert_eq!(net_toml.matches("[[bin]]").count(), 1, "network/Cargo.toml: a new [[bin]] needs the macros (ROOTS)");
    assert!(net_toml.contains("path = \"src/bootstrap_bin.rs\""));
    // `std::eprintln!(…)` by path skips the crate's own macro.
    let mut found = Vec::new();
    for dir in ["agent/src", "network/src", "protocol/src"] {
        let mut stack = vec![repo().join(dir)];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("quiet_out_guard.rs") {
                    let src = std::fs::read_to_string(&p).unwrap();
                    for (i, l) in src.lines().enumerate() {
                        for bad in ["std::print!", "std::println!", "std::eprint!", "std::eprintln!"] {
                            if l.contains(bad) && !l.trim_start().starts_with("//") {
                                found.push(format!("{}:{}", p.display(), i + 1));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(found.is_empty(), "std's print macros called by path (they panic on a broken pipe): {found:?}");
}
