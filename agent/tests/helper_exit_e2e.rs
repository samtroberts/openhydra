// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Live run 11 Dec (run 3, Linux, defect 1): a desktop gateway whose app had been killed lived on
//! for 35 minutes with no parent, ignored SIGTERM (only `kill -9` ended it) and held the next app's
//! ports. Reproduced on macOS: the app starts its helpers with their output piped to itself; once
//! the app is gone the pipe has no reader, the helper's SIGTERM path wrote "telling the network this
//! node is leaving" to it, the write failed (`eprintln!` panics on a broken pipe), the signal thread
//! died before it could exit, and every later SIGTERM was caught by a handler nobody served.
//!
//! These run the real binary the way the desktop starts it: output piped, no engine, no network
//! (`--public-relays off`, no bootstrap, no mDNS), on ports the OS picks.
#![cfg(unix)]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn gateway_args(dir: &std::path::Path) -> Vec<String> {
    vec![
        "--identity".into(),
        dir.join("desktop-consumer.key").to_string_lossy().into_owned(),
        "--listen".into(),
        "/ip4/127.0.0.1/tcp/0".into(),
        "--public-relays".into(),
        "off".into(),
        "--no-mdns".into(),
        "serve".into(),
        "--bind".into(),
        "127.0.0.1:0".into(),
        "--db".into(),
        dir.join("gateway-ledger.redb").to_string_lossy().into_owned(),
    ]
}

fn alive(pid: i32) -> bool {
    unsafe { libc::kill(pid, 0) == 0 }
}

/// Wait up to `limit` for the process to be gone (reaped by whoever is its parent).
fn gone_within(pid: i32, limit: Duration) -> bool {
    let until = Instant::now() + limit;
    while Instant::now() < until {
        if !alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

#[test]
fn sigterm_ends_a_helper_whose_output_pipe_has_no_reader() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(gateway_args(dir.path()))
        .env("HOME", dir.path())
        .env("RUST_LOG", "warn")
        .env_remove("OPENHYDRA_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Up and done saying so: its last start-up line (about billed tokens) is out, so what is written
    // after the pipe goes is the SIGTERM path's own line.
    let mut err = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let until = Instant::now() + Duration::from_secs(60);
    while Instant::now() < until {
        line.clear();
        if err.read_line(&mut line).unwrap_or(0) == 0 || line.contains("billed tokens") {
            break;
        }
    }
    assert!(line.contains("billed tokens"), "the helper didn't start: last line {line:?}");
    // The app is gone: nobody reads its output any more.
    drop(err);
    drop(child.stdout.take());
    std::thread::sleep(Duration::from_millis(300));
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let until = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if Instant::now() >= until {
            break None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let Some(status) = status else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("SIGTERM didn't end a helper whose output pipe has no reader (it had to be killed)");
    };
    // By its SIGTERM path (128 + 15), not by a panic somewhere else (101).
    assert_eq!(status.code(), Some(128 + libc::SIGTERM), "{status:?}");
}

#[test]
fn a_helper_stops_by_itself_when_the_app_that_started_it_is_gone() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("helper.log");
    // A stand-in for the app: a shell that starts the helper (naming itself as the parent to watch in
    // the helper's environment, as the app does), says its pid, and dies three seconds later without stopping it.
    let mut script = String::from("OPENHYDRA_EXIT_WITH_PARENT=$$ \"$0\"");
    for a in gateway_args(dir.path()) {
        script.push_str(&format!(" '{a}'"));
    }
    script.push_str(&format!(" >/dev/null 2>'{}' </dev/null & echo $!; sleep 3", log.display()));
    let mut app = Command::new("/bin/sh")
        .args(["-c", &script, env!("CARGO_BIN_EXE_openhydra-agent")])
        .env("HOME", dir.path())
        .env("RUST_LOG", "warn")
        .env_remove("OPENHYDRA_API_KEY")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pid_line = String::new();
    BufReader::new(app.stdout.take().unwrap()).read_line(&mut pid_line).unwrap();
    let pid: i32 = pid_line.trim().parse().unwrap();
    std::thread::sleep(Duration::from_secs(2));
    // Still running while its app is: nothing stops it early.
    let up = alive(pid);
    if !up {
        let _ = app.wait();
        panic!("the helper ended while its app ran: {}", std::fs::read_to_string(&log).unwrap_or_default());
    }
    app.wait().unwrap();
    if !gone_within(pid, Duration::from_secs(10)) {
        unsafe { libc::kill(pid, libc::SIGKILL) };
        panic!("the helper lived on after the app that started it was gone");
    }
    let said = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(said.contains("the app that started this helper is gone"), "{said}");
}

// ---- Live run 11 Dec (confirmation run, Linux L4, defect 1) ------------------------------------
//
// The sharing helper still died by a panic (exit 101) once its app was killed: not on its exit path
// (already fixed) but on an ordinary line its main loop prints ("network change … re-announcing"),
// written to an output pipe nobody read any more. These start a real provider on a stand-in engine,
// make it print from that same loop (an "Announce now" through its status API: the loop says
// "announce requested … re-announcing") once its output has no reader, and check that it keeps
// running, then stops the orderly way: with a SIGTERM's status, having told the network it is
// leaving (a peer that knew its model drops it at once, instead of when the record runs out).

use openhydra_network::handle::NetworkHandle;

const TOKEN: &str = "helper-exit-e2e";
const MODEL: &str = "tiny:latest";

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// A stand-in Ollama with one model: `/api/tags` lists it, every other request gets `{}`.
fn fake_engine() -> u16 {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            std::thread::spawn(move || {
                let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                // The head, then the body its Content-Length says.
                loop {
                    let Ok(n) = s.read(&mut chunk) else { return };
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    let text = String::from_utf8_lossy(&buf).to_string();
                    if let Some(end) = text.find("\r\n\r\n") {
                        let len = text[..end]
                            .lines()
                            .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0)))
                            .unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            break;
                        }
                    }
                }
                let head = String::from_utf8_lossy(&buf).to_string();
                let body = if head.starts_with("GET /api/tags") {
                    format!(r#"{{"models":[{{"name":"{MODEL}","model":"{MODEL}","size":1000,"digest":"0000000000000000000000000000000000000000000000000000000000000000","details":{{"family":"llama","parameter_size":"1B","quantization_level":"Q4_0"}}}}]}}"#)
                } else {
                    "{}".to_string()
                };
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            });
        }
    });
    port
}

/// A peer the provider joins through (its only bootstrap), which learns the provider's model.
fn observer(dir: &std::path::Path) -> (NetworkHandle, String) {
    let port = free_port();
    openhydra_network::node::disable_mdns();
    let net = NetworkHandle::start(openhydra_network::node::NodeConfig {
        identity_path: dir.join("observer.key"),
        listen_addrs: vec![format!("/ip4/127.0.0.1/tcp/{port}")],
        bootstrap_peers: Vec::new(),
        enable_peer_relay: false,
        enable_connection_reversal: false,
        pcp_gateway: None,
        public_relays: openhydra_network::relay::PublicRelays::Off,
        reserve_relays: openhydra_network::relay::ReservePolicy::WhenSharing,
        consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
        provides: false,
    })
    .expect("start the observer");
    let addr = format!("/ip4/127.0.0.1/tcp/{port}/p2p/{}", net.libp2p_peer_id());
    (net, addr)
}

fn observer_knows(net: &NetworkHandle, provider: &str) -> bool {
    net.known_providers().is_ok_and(|ps| ps.iter().any(|p| p.libp2p_peer_id == provider))
}

fn provider_args(dir: &std::path::Path, bootstrap: &str, status: u16, engine: u16) -> Vec<String> {
    vec![
        "--identity".into(),
        dir.join("provider.key").to_string_lossy().into_owned(),
        "--listen".into(),
        "/ip4/127.0.0.1/tcp/0".into(),
        "--bootstrap".into(),
        bootstrap.into(),
        "--public-relays".into(),
        "off".into(),
        "--no-mdns".into(),
        "--status-bind".into(),
        format!("127.0.0.1:{status}"),
        "provide".into(),
        "--engine-kind".into(),
        "ollama".into(),
        "--engine".into(),
        format!("http://127.0.0.1:{engine}"),
        "--warm-up-secs".into(),
        "0".into(),
    ]
}

/// "Announce now" through the provider's status API: its answer ("queued", or "recent" when the
/// serve loop announced within the last 15 s), or `None` when the API doesn't answer.
fn announce_now(status: u16) -> Option<String> {
    let r = reqwest::blocking::Client::new()
        .post(format!("http://127.0.0.1:{status}/control/announce"))
        .bearer_auth(TOKEN)
        .timeout(Duration::from_secs(5))
        .send()
        .ok()?;
    r.status().is_success().then(|| r.text().unwrap_or_default())
}

/// Make the provider's serve loop print (it says "announce requested (Announce now) — re-announcing"
/// for a queued request) and check that the loop lived through it: it then announces, and records
/// that, so a request soon after is answered "recent". A request is queued first (one right after its
/// first announce is "recent" without the loop doing anything).
fn serve_loop_prints_and_lives(status: u16) -> Result<(), String> {
    let queued = wait_for(Duration::from_secs(20), || announce_now(status).is_some_and(|b| b.contains("queued")));
    if !queued {
        return Err("no announce request was queued".into());
    }
    if wait_for(Duration::from_secs(15), || announce_now(status).is_some_and(|b| b.contains("recent"))) {
        Ok(())
    } else {
        Err("the serve loop didn't take the announce request after printing for it".into())
    }
}

/// Read `from` on a thread until a line containing `want`, for at most `limit`: whether it came, every
/// line read (for a failure's message), and the reader back (so the caller decides when the pipe loses
/// its reader). A helper that never says it may still hold the pipe open: the thread is then left.
fn read_until<R: BufRead + Send + 'static>(from: R, want: &'static str, limit: Duration) -> (Option<R>, String) {
    let (tx, rx) = std::sync::mpsc::channel::<(String, Option<R>)>();
    std::thread::spawn(move || {
        let mut from = from;
        let mut line = String::new();
        loop {
            line.clear();
            if from.read_line(&mut line).unwrap_or(0) == 0 {
                let _ = tx.send((String::new(), None));
                return;
            }
            if line.contains(want) {
                let _ = tx.send((line.clone(), Some(from)));
                return;
            }
            if tx.send((line.clone(), None)).is_err() {
                return;
            }
        }
    });
    let until = Instant::now() + limit;
    let mut all = String::new();
    loop {
        let left = until.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok((line, back)) => {
                all.push_str(&line);
                if back.is_some() {
                    return (back, all);
                }
                if line.is_empty() {
                    return (None, all);
                }
            }
            Err(_) => return (None, all),
        }
    }
}

fn wait_for(limit: Duration, mut ok: impl FnMut() -> bool) -> bool {
    let until = Instant::now() + limit;
    while Instant::now() < until {
        if ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    false
}

/// The provider's libp2p peer id, from its "node up — libp2p=<id> …" line.
fn peer_id_in(said: &str) -> String {
    said.split("libp2p=").nth(1).and_then(|r| r.split_whitespace().next()).expect("the node-up line").to_string()
}

/// Whether the provider told the network it was leaving. Its departure is the swarm's last command:
/// the swarm publishes the notice, stops taking commands at once and keeps running 0.8 s so the notice
/// goes out, then stops. So the provider's own status API (still up) answers `/status` with an error
/// before the process exits only when the departure ran; a provider that exits without it never does.
/// The observer must have dropped its model by then too (the withdrawal or the departure).
fn left_before_exit(obs: &NetworkHandle, provider: &str, status: u16, mut running: impl FnMut() -> bool, limit: Duration) -> Result<(), String> {
    let client = reqwest::blocking::Client::new();
    let until = Instant::now() + limit;
    while Instant::now() < until {
        let answer = client.get(format!("http://127.0.0.1:{status}/status")).bearer_auth(TOKEN).timeout(Duration::from_secs(2)).send();
        match answer {
            // From the live process: its swarm has stopped, which only the departure does.
            Ok(r) if r.status().as_u16() == 500 => {
                return if wait_for(Duration::from_secs(5), || !observer_knows(obs, provider)) {
                    Ok(())
                } else {
                    Err("the swarm stopped but the observer still lists the provider".into())
                };
            }
            Ok(_) => {}
            Err(_) if !running() => return Err("the provider exited without stopping its swarm first: no departure".into()),
            Err(_) => {}
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Err("the provider's swarm never stopped: it didn't leave the network".into())
}

/// A process that is still running: not gone, and not a zombie waiting to be reaped.
fn running_pid(pid: i32) -> bool {
    alive(pid)
        && Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .is_ok_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim_start().starts_with('Z'))
}

/// Its output pipe has no reader; a line from its serve loop doesn't kill it; SIGTERM then stops it
/// the orderly way.
#[test]
fn a_provider_whose_output_pipe_has_no_reader_keeps_running_and_leaves_on_sigterm() {
    let dir = tempfile::tempdir().unwrap();
    let engine = fake_engine();
    let (obs, bootstrap) = observer(dir.path());
    let status = free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_openhydra-agent"))
        .args(provider_args(dir.path(), &bootstrap, status, engine))
        .env("HOME", dir.path())
        .env("RUST_LOG", "warn")
        .env("OPENHYDRA_STATUS_TOKEN", TOKEN)
        .env_remove("OPENHYDRA_API_KEY")
        .env_remove(EXIT_WITH_PARENT)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id() as i32;
    let (err, said) = read_until(BufReader::new(child.stderr.take().unwrap()), "announced 1 model(s)", Duration::from_secs(60));
    let Some(err) = err else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("the provider didn't start:\n{said}");
    };
    let provider = peer_id_in(&said);
    if !wait_for(Duration::from_secs(60), || observer_knows(&obs, &provider)) {
        let _ = child.kill();
        let _ = child.wait();
        panic!("the observer never learnt the provider's model");
    }
    // The app is gone: nobody reads its output any more.
    drop(err);
    drop(child.stdout.take());
    std::thread::sleep(Duration::from_millis(300));
    // Its serve loop prints (before the fix that line panicked the loop's thread).
    let lived = serve_loop_prints_and_lives(status);
    if let Some(s) = child.try_wait().unwrap() {
        panic!("the provider died after printing to an output pipe with no reader: {s:?}");
    }
    if let Err(e) = lived {
        let _ = child.kill();
        let _ = child.wait();
        panic!("{e}");
    }
    unsafe { libc::kill(pid, libc::SIGTERM) };
    // It tells the network while it still runs, then exits with a SIGTERM's status.
    let mut exited = None;
    let told = left_before_exit(&obs, &provider, status, || {
        if exited.is_none() {
            exited = child.try_wait().unwrap();
        }
        exited.is_none()
    }, Duration::from_secs(15));
    let until = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(s) = exited.or_else(|| child.try_wait().unwrap()) {
            break Some(s);
        }
        if Instant::now() >= until {
            break None;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let Some(status) = status else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("SIGTERM didn't end the provider (it had to be killed)");
    };
    assert_eq!(status.code(), Some(128 + libc::SIGTERM), "stopped by its SIGTERM path, not a panic: {status:?}");
    told.unwrap();
}

const EXIT_WITH_PARENT: &str = "OPENHYDRA_EXIT_WITH_PARENT";

/// The same, when the app that started it is gone: a stand-in app (a shell) starts it with its
/// output piped to the test, which stops reading; the helper prints from its serve loop and keeps
/// running; then the app is killed and the helper leaves the network and exits by itself.
#[test]
fn a_provider_whose_app_is_gone_and_whose_output_has_no_reader_leaves_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let engine = fake_engine();
    let (obs, bootstrap) = observer(dir.path());
    let status = free_port();
    let pid_file = dir.path().join("helper.pid");
    let (reader, writer) = std::io::pipe().unwrap();
    let mut script = format!("{EXIT_WITH_PARENT}=$$ \"$0\"");
    for a in provider_args(dir.path(), &bootstrap, status, engine) {
        script.push_str(&format!(" '{a}'"));
    }
    // The helper's output goes to the pipe (the app lets go of its own copy); the app waits on its input until killed.
    script.push_str(&format!(" </dev/null & echo $! > '{}'; exec >/dev/null 2>&1; read _", pid_file.display()));
    let mut app = {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", &script, env!("CARGO_BIN_EXE_openhydra-agent")])
            .env("HOME", dir.path())
            .env("RUST_LOG", "warn")
            .env("OPENHYDRA_STATUS_TOKEN", TOKEN)
            .env_remove("OPENHYDRA_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::from(writer.try_clone().unwrap()))
            .stderr(Stdio::from(writer));
        cmd.spawn().unwrap()
        // `cmd` dropped here: the test holds no write end, so the pipe ends with its writers.
    };
    let (out, said) = read_until(BufReader::new(reader), "announced 1 model(s)", Duration::from_secs(60));
    let up = out.is_some();
    let pid: i32 = std::fs::read_to_string(&pid_file).unwrap_or_default().trim().parse().unwrap_or(0);
    let stop = |pid: i32| {
        if pid > 0 {
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
    };
    if !up || pid <= 0 {
        stop(pid);
        let _ = app.kill();
        let _ = app.wait();
        panic!("the provider didn't start (pid {pid}):\n{said}");
    }
    let provider = peer_id_in(&said);
    if !wait_for(Duration::from_secs(60), || observer_knows(&obs, &provider)) {
        stop(pid);
        let _ = app.kill();
        let _ = app.wait();
        panic!("the observer never learnt the provider's model");
    }
    // Nobody reads the output any more; the helper prints from its serve loop.
    drop(out);
    std::thread::sleep(Duration::from_millis(300));
    let lived = serve_loop_prints_and_lives(status);
    if !alive(pid) || lived.is_err() {
        stop(pid);
        let _ = app.kill();
        let _ = app.wait();
        panic!("the provider died, or its serve loop did, after printing to an output pipe with no reader: {lived:?}");
    }
    // The app is killed.
    app.kill().unwrap();
    app.wait().unwrap();
    // It leaves the network, then exits: well inside the 10 s after which it would exit anyway.
    let told = left_before_exit(&obs, &provider, status, || running_pid(pid), Duration::from_secs(8));
    let gone = gone_within(pid, Duration::from_secs(8));
    if !gone {
        stop(pid);
    }
    told.unwrap();
    assert!(gone, "the provider lived on after its app was gone");
}
