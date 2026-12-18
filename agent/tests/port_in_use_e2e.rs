// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Confirmation run 11 Dec (Windows W4, defect 1): with the gateway's port held by another program
//! the app never said so on Windows. It recognised the case only by reading the helper's last log
//! lines, once, at the moment it saw the exit, by their English wording. A helper that can't listen
//! because the address is taken now says so in a way that needs no wording and no timing: a reserved
//! exit status, and a marker line naming the address, written before it exits.

use std::process::{Command, Stdio};

#[test]
fn a_gateway_whose_port_is_taken_exits_with_the_reserved_status_and_names_the_address() {
    let dir = tempfile::tempdir().unwrap();
    // Another program holds the port.
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = held.local_addr().unwrap().to_string();
    let out = Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(["--identity", &dir.path().join("gw.key").to_string_lossy()])
        .args(["--listen", "/ip4/127.0.0.1/tcp/0", "--public-relays", "off", "--no-mdns"])
        .args(["serve", "--bind", &addr, "--db", &dir.path().join("ledger.redb").to_string_lossy()])
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env("RUST_LOG", "warn")
        .env_remove("OPENHYDRA_API_KEY")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(openhydra_agent::addr_in_use::EXIT_CODE), "{:?}\n{said}", out.status);
    let marker = format!("{}{addr}", openhydra_agent::addr_in_use::MARKER);
    assert!(said.lines().any(|l| l.trim_end() == marker), "no `{marker}` line:\n{said}");
    assert_eq!(openhydra_agent::addr_in_use::address_in(said.lines()), Some(addr.clone()));
    drop(held);
}

#[test]
fn a_status_port_that_is_taken_is_reported_the_same_way() {
    let dir = tempfile::tempdir().unwrap();
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = held.local_addr().unwrap().to_string();
    let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let out = Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(["--identity", &dir.path().join("gw.key").to_string_lossy()])
        .args(["--listen", "/ip4/127.0.0.1/tcp/0", "--public-relays", "off", "--no-mdns", "--status-bind", &addr])
        .args(["serve", "--bind", &free, "--db", &dir.path().join("ledger.redb").to_string_lossy()])
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .env("RUST_LOG", "warn")
        .env_remove("OPENHYDRA_API_KEY")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(openhydra_agent::addr_in_use::EXIT_CODE), "{:?}\n{said}", out.status);
    assert_eq!(openhydra_agent::addr_in_use::address_in(said.lines()), Some(addr.clone()), "{said}");
    drop(held);
}
