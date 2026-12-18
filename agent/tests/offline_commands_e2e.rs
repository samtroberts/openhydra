// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Live run 10 Dec (Runner A defect 4, Runner B defect 1): the agent's commands that start no node
//! make no network request at all, on the public network and in a private deployment. This runs the
//! real binary, as the desktop does, with every HTTP(S) request sent through a local listener (the
//! proxy variables the agent's HTTP client follows): any request from any thread of the process is
//! seen and counted. (The unit test before it guarded one thread only.)

use std::io::Read;
use std::net::TcpListener;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// A listener that counts connections (each request through the proxy opens one).
fn counting_proxy() -> (String, Arc<AtomicUsize>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}", l.local_addr().unwrap());
    let n = Arc::new(AtomicUsize::new(0));
    let seen = n.clone();
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            seen.fetch_add(1, Ordering::SeqCst);
            let mut s = s;
            let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
            let mut b = [0u8; 512];
            let _ = s.read(&mut b);
        }
    });
    (addr, n)
}

fn run(home: &std::path::Path, proxy: &str, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(args)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("HTTPS_PROXY", proxy)
        .env("HTTP_PROXY", proxy)
        .env("ALL_PROXY", proxy)
        .env("https_proxy", proxy)
        .env("http_proxy", proxy)
        .env("all_proxy", proxy)
        .env_remove("NO_PROXY")
        .env_remove("no_proxy")
        .output()
        .unwrap()
}

#[test]
fn offline_commands_make_no_request_on_the_public_network_or_in_a_private_deployment() {
    let (proxy, requests) = counting_proxy();
    let home = tempfile::tempdir().unwrap();
    let h = home.path();
    let p = |n: &str| h.join(n).to_str().unwrap().to_string();
    let (id, swarms, cards) = (p("id.key"), p("swarms"), p("cards.json"));
    for private in [false, true] {
        let mut base: Vec<&str> = vec!["--identity", &id];
        if private {
            base.extend(["--public-relays", "off"]);
        }
        fn with<'a>(base: &[&'a str], rest: &[&'a str]) -> Vec<&'a str> {
            base.iter().chain(rest.iter()).copied().collect()
        }
        let commands: Vec<Vec<&str>> = vec![
            with(&base, &["peer-id"]),
            with(&base, &["card", "verify", "--magnet", "openhydra:card:AAAA"]),
            with(&base, &["card", "summary", "--magnet", "openhydra:card:AAAA"]),
            with(&base, &["card", "import", "--magnet", "openhydra:card:AAAA", "--cards-file", &cards]),
            with(&base, &["swarm", "create", "--label", "team", "--swarms-dir", &swarms]),
            with(&base, &["swarm", "list", "--swarms-dir", &swarms]),
            with(&base, &["swarm", "request", "--label", "me", "--swarms-dir", &swarms]),
            with(&base, &["swarm", "request-bundle", "--label", "me", "--consume-key", &id]),
            with(&base, &["check-bootstraps", "not-an-address"]),
        ];
        for c in &commands {
            let out = run(h, &proxy, c);
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(!err.contains("panicked"), "{c:?}: {err}");
        }
        // Anything still running in the background (a refresher started by mistake) is given time.
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(requests.load(Ordering::SeqCst), 0, "a command that starts no node made a request (private deployment: {private})");
    }
    // Nothing was written outside the scratch home either: the bootstrap list was never fetched.
    assert!(!h.join(".openhydra").join("bootstrap-list.json").exists());
}
