// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! How long a helper takes to stop the orderly way, and whether its departure is out before the
//! desktop app's grace runs out (11 Dec 2026). Real processes, started as the desktop starts them:
//! an island of loopback nodes (no bootstrap of OpenHydra's, no relays, no mDNS, no bootstrap list),
//! a stand-in engine, and a second node (a gateway) that logs the departures it receives.
//!
//! The stops asked over the status API alone (as on Windows, where no signal can be sent) run on
//! every platform; the signals, the stand-in app and the start-up sweep of leftovers are Unix only.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TOKEN: &str = "stop-grace-e2e";
const MODEL: &str = "tiny:latest";
/// The desktop app's grace before it kills a helper it asked to stop (`STOP_GRACE`).
const APP_GRACE: Duration = Duration::from_millis(2500);

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// A stand-in Ollama with one model. `/api/chat` answers after `chat_delay` (an answer in flight
/// for that long), streamed as Ollama streams it.
fn fake_engine(chat_delay: Duration) -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            std::thread::spawn(move || {
                let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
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
                if head.starts_with("POST /api/chat") {
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n");
                    let _ = writeln!(s, r#"{{"model":"{MODEL}","message":{{"role":"assistant","content":"hel"}},"done":false}}"#);
                    let _ = s.flush();
                    std::thread::sleep(chat_delay);
                    let _ = writeln!(s, r#"{{"model":"{MODEL}","message":{{"role":"assistant","content":"lo"}},"done":false}}"#);
                    let _ = writeln!(
                        s,
                        r#"{{"model":"{MODEL}","message":{{"role":"assistant","content":""}},"done":true,"done_reason":"stop","prompt_eval_count":3,"eval_count":2}}"#
                    );
                    return;
                }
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

/// How a helper is started.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Launch {
    /// By the test itself.
    Direct,
    /// By a stand-in app: a shell that starts it and waits (Unix). `watch`: with
    /// `OPENHYDRA_EXIT_WITH_PARENT` naming the shell, as the desktop app starts its helpers, so it
    /// stops by itself once its app is gone; without, a helper that can't notice (an older build).
    #[cfg_attr(not(unix), allow(dead_code))]
    UnderApp { watch: bool },
}

/// A helper process and every line it wrote to standard error, with when it was read.
struct Helper {
    /// The helper, or the stand-in app that started it.
    child: Child,
    pid: i32,
    under_app: bool,
    lines: Arc<Mutex<Vec<(Instant, String)>>>,
}

#[cfg(unix)]
fn alive(pid: i32) -> bool {
    (unsafe { libc::kill(pid, 0) == 0 })
        && Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .is_ok_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).trim_start().starts_with('Z'))
}


/// A time before anything these tests log, for "said at any time". Windows counts `Instant` from
/// start-up and panics on a time before that, so "an hour ago" fails on a machine started under an
/// hour ago: step back as far as this machine's clock allows.
fn any_time() -> Instant {
    let now = Instant::now();
    [3600u64, 600, 60, 10, 1].iter().find_map(|s| now.checked_sub(Duration::from_secs(*s))).unwrap_or(now)
}

impl Helper {
    fn start_as(home: &std::path::Path, args: &[String], launch: Launch) -> Helper {
        // `STOP_GRACE_AGENT`: measure another build (the measurement only).
        let agent = std::env::var("STOP_GRACE_AGENT").unwrap_or_else(|_| env!("CARGO_BIN_EXE_openhydra-agent").to_string());
        let agent = agent.as_str();
        let mut cmd = match launch {
            #[cfg(unix)]
            Launch::UnderApp { watch } => {
                let script = if watch {
                    "OPENHYDRA_EXIT_WITH_PARENT=$$ \"$0\" \"$@\" >/dev/null </dev/null & echo $!; read _"
                } else {
                    "\"$0\" \"$@\" >/dev/null </dev/null & echo $!; read _"
                };
                let mut c = Command::new("/bin/sh");
                c.args(["-c", script, agent]).args(args).env_remove("OPENHYDRA_EXIT_WITH_PARENT");
                c.stdin(Stdio::piped()).stdout(Stdio::piped());
                c
            }
            #[cfg(not(unix))]
            Launch::UnderApp { .. } => unreachable!("a stand-in app is Unix only"),
            Launch::Direct => {
                let mut c = Command::new(agent);
                c.args(args).env_remove("OPENHYDRA_EXIT_WITH_PARENT").stdin(Stdio::null()).stdout(Stdio::null());
                c
            }
        };
        let under_app = launch != Launch::Direct;
        let mut child = cmd
            .env("HOME", home)
            .env("USERPROFILE", home)
            .env("RUST_LOG", "warn,openhydra_network::event_loop=info")
            .env("NO_COLOR", "1")
            .env("OPENHYDRA_STATUS_TOKEN", TOKEN)
            .env_remove("OPENHYDRA_API_KEY")
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = if under_app {
            let mut line = String::new();
            BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
            line.trim().parse().unwrap()
        } else {
            child.id() as i32
        };
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&lines);
        let err = child.stderr.take().unwrap();
        std::thread::spawn(move || {
            let mut r = BufReader::new(err);
            let mut line = String::new();
            loop {
                line.clear();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    return;
                }
                sink.lock().unwrap().push((Instant::now(), line.clone()));
            }
        });
        Helper { child, pid, under_app, lines }
    }
    fn pid(&self) -> i32 {
        self.pid
    }
    /// The helper has exited.
    fn exited(&mut self) -> bool {
        #[cfg(unix)]
        if self.under_app {
            return !alive(self.pid);
        }
        matches!(self.child.try_wait(), Ok(Some(_)))
    }
    /// The stand-in app dies (as the desktop app does once it has signalled its helpers, or when it
    /// crashes).
    #[cfg(unix)]
    fn app_dies(&mut self) {
        assert!(self.under_app);
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
    /// When it first wrote a line containing every one of `want` (after `since`).
    fn said(&self, want: &[&str], since: Instant) -> Option<Instant> {
        self.lines.lock().unwrap().iter().find(|(t, l)| *t >= since && want.iter().all(|w| l.contains(w))).map(|(t, _)| *t)
    }
    fn wait_said(&self, want: &[&str], since: Instant, limit: Duration) -> Option<Instant> {
        let until = Instant::now() + limit;
        loop {
            if let Some(t) = self.said(want, since) {
                return Some(t);
            }
            if Instant::now() >= until {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    fn all(&self) -> String {
        self.lines.lock().unwrap().iter().map(|(_, l)| l.as_str()).collect()
    }
    fn peer_id(&self) -> String {
        self.wait_said(&["libp2p="], any_time(), Duration::from_secs(60)).expect("node up");
        let all = self.all();
        all.split("libp2p=").nth(1).and_then(|r| r.split_whitespace().next()).expect("node-up line").to_string()
    }
    fn kill(&mut self) {
        #[cfg(unix)]
        if self.under_app && alive(self.pid) {
            unsafe { libc::kill(self.pid, libc::SIGKILL) };
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        if !self.exited() || matches!(self.child.try_wait(), Ok(None)) {
            self.kill();
        }
    }
}

/// The global flags of an island node: `key` (a file in `dir`) its identity, first, as the desktop
/// app passes it (the start-up sweep recognises its helpers by it).
fn island_args(dir: &std::path::Path, key: &str, listen: u16, bootstrap: &[&str]) -> Vec<String> {
    let mut a = vec![
        "--identity".into(),
        dir.join(key).to_string_lossy().into_owned(),
        "--listen".into(),
        format!("/ip4/127.0.0.1/tcp/{listen}"),
        "--public-relays".into(),
        "off".into(),
        "--bootstrap-list-url".into(),
        "off".into(),
        "--no-mdns".into(),
    ];
    for b in bootstrap {
        a.extend(["--bootstrap".into(), b.to_string()]);
    }
    a
}

/// A gateway: it, its listen port, its HTTP port and its status port. Its key is `<name>.key`.
fn gateway(dir: &std::path::Path, name: &str, bootstrap: &[&str], launch: Launch) -> (Helper, u16, u16, u16) {
    let (p2p, http, status) = (free_port(), free_port(), free_port());
    let mut args = island_args(dir, &format!("{name}.key"), p2p, bootstrap);
    args.extend([
        "--status-bind".into(),
        format!("127.0.0.1:{status}"),
        "serve".into(),
        "--bind".into(),
        format!("127.0.0.1:{http}"),
        "--db".into(),
        dir.join(format!("{name}.redb")).to_string_lossy().into_owned(),
    ]);
    (Helper::start_as(dir, &args, launch), p2p, http, status)
}

/// A provider joining through `bootstrap`, with key `key`: it, its status port and its listen port.
fn provider(dir: &std::path::Path, key: &str, bootstrap: &str, engine: u16, reannounce_secs: u64, launch: Launch) -> (Helper, u16, u16) {
    let (status, p2p) = (free_port(), free_port());
    let mut args = island_args(dir, key, p2p, &[bootstrap]);
    args.extend([
        "--status-bind".into(),
        format!("127.0.0.1:{status}"),
        "provide".into(),
        "--engine-kind".into(),
        "ollama".into(),
        "--engine".into(),
        format!("http://127.0.0.1:{engine}"),
        "--warm-up-secs".into(),
        "0".into(),
        "--reannounce-secs".into(),
        reannounce_secs.to_string(),
    ]);
    (Helper::start_as(dir, &args, launch), status, p2p)
}

fn wait_for(limit: Duration, mut ok: impl FnMut() -> bool) -> bool {
    let until = Instant::now() + limit;
    while Instant::now() < until {
        if ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    false
}

fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder().timeout(Duration::from_secs(30)).build().unwrap()
}

/// The model ids a gateway lists.
fn models(http: u16) -> Vec<String> {
    let Ok(r) = client().get(format!("http://127.0.0.1:{http}/v1/models")).timeout(Duration::from_secs(3)).send() else { return vec![] };
    let Ok(v) = r.text().map(|t| serde_json::from_str::<serde_json::Value>(&t).unwrap_or_default()) else { return vec![] };
    v["data"].as_array().map(|a| a.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// Answers the provider is giving now.
fn in_flight(status: u16) -> u64 {
    client()
        .get(format!("http://127.0.0.1:{status}/status/gate"))
        .bearer_auth(TOKEN)
        .timeout(Duration::from_secs(2))
        .send()
        .ok()
        .and_then(|r| r.text().ok())
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|g| g["in_flight"].as_u64())
        .unwrap_or(0)
}

/// A chat through gateway `http`, on a thread: whether it came back whole.
fn chat(http: u16, model: String) -> std::thread::JoinHandle<Result<String, String>> {
    std::thread::spawn(move || {
        let r = client()
            .post(format!("http://127.0.0.1:{http}/v1/chat/completions"))
            .header("content-type", "application/json")
            .body(serde_json::json!({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).to_string())
            .send()
            .map_err(|e| e.to_string())?;
        let code = r.status();
        let body = r.text().map_err(|e: reqwest::Error| e.to_string())?;
        if code.is_success() && body.contains("hello") { Ok(body) } else { Err(format!("{code}: {body}")) }
    })
}

/// `POST /control/stop[?now=1]` to a helper's status API, within a second, as the desktop app asks.
fn control_stop(status: u16, now: bool) -> bool {
    client()
        .post(format!("http://127.0.0.1:{status}/control/stop{}", if now { "?now=1" } else { "" }))
        .bearer_auth(TOKEN)
        .timeout(Duration::from_secs(1))
        .send()
        .is_ok_and(|r| r.status().is_success())
}

/// How the helper is asked to stop.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum Ask {
    /// SIGTERM only (Unix): the app being signalled; before 11 Dec (second change) also the start-up
    /// sweep of leftovers and every stop of the gateway.
    Term,
    /// `POST /control/stop?now=1`, then SIGTERM (Unix): "Stop sharing", a settings restart, Quit;
    /// since 11 Dec (second change) every stop of the gateway too.
    NowThenTerm,
    /// `POST /control/stop?now=1` alone: the same stops on Windows, where no signal can be sent (the
    /// app then waits its grace and terminates what is still there).
    Now,
    /// `POST /control/stop` alone: finish what runs, then leave. Nobody kills it.
    Finish,
    /// The app is signalled: it sends its helpers SIGTERM and dies at once, without waiting
    /// (`on_signal`); each helper then also finds its app gone.
    AppSignalled,
    /// The start-up sweep (`openhydra_agent::leftovers::stop_leftovers`, the app's own) finds it left
    /// behind: its app died (a crash) before it noticed (a helper notices within a second, an older
    /// build never). `token`: the sweep knows the status token the dead app gave its helpers.
    Sweep { token: bool },
    /// The same, but it had noticed its app was gone and was already stopping when the sweep found it
    /// (the app started again at once after a crash).
    SweepWhileStopping { token: bool },
    /// The app dies (a crash, `kill -9`) and nothing asks the helper anything: no signal, no sweep
    /// (the app isn't started again). The helper finds its app gone by itself and stops; an answer
    /// longer than `ORPHAN_GRACE` runs into that limit (Linux run L5, k8, 11 Dec).
    AppDies,
    /// `POST /control/stop` (finish what runs, then leave: "Stop sharing" with an answer in flight),
    /// then the app dies before it has finished. A stop is already under way when the helper finds
    /// its app gone, so only `ORPHAN_GRACE` ends it if what runs is longer.
    StopThenAppDies,
}

impl Ask {
    /// Runs where no signal can be sent (Windows) too.
    fn portable(self) -> bool {
        matches!(self, Ask::Now | Ask::Finish)
    }
    fn sweep(self) -> bool {
        matches!(self, Ask::Sweep { .. } | Ask::SweepWhileStopping { .. })
    }
    /// How the helper being stopped is started.
    fn launch(self) -> Launch {
        match self {
            Ask::AppSignalled | Ask::SweepWhileStopping { .. } | Ask::AppDies | Ask::StopThenAppDies => Launch::UnderApp { watch: true },
            Ask::Sweep { .. } => Launch::UnderApp { watch: false },
            _ => Launch::Direct,
        }
    }
}

/// One stop, measured.
#[derive(Debug)]
struct Stopped {
    /// From the stop to the process's exit (`None`: killed at `kill_at` or by the sweep, or not gone
    /// in 15 s).
    exit: Option<Duration>,
    /// From the stop (a sweep: from its app dying) to the observer logging the departure (`None`: it
    /// never came).
    departure_seen: Option<Duration>,
    /// From the stop (a sweep: from its app dying) to the helper publishing its departure.
    published: Option<Duration>,
    /// The answer in flight came back whole.
    answer: Option<bool>,
    killed: bool,
    /// A sweep: how long it took (what it holds up the app's start for).
    held: Option<Duration>,
    /// A sweep: the pids it found.
    found: Vec<u32>,
    /// `Ask::Finish` on a gateway: a request made after the stop was refused (503).
    refused_after_stop: Option<bool>,
    /// From the stop to the helper publishing its first model withdrawal (`MODEL_WITHDRAWN`).
    withdrawn: Option<Duration>,
    /// The lines the helper wrote about a withdrawal that failed (12 Dec 2026, Linux run L6 finding 6).
    withdraw_failed: Vec<String>,
}

struct Subject<'a> {
    h: &'a mut Helper,
    /// Its status port.
    status: u16,
    /// A gateway's HTTP port.
    http: Option<u16>,
    /// The folder its key is in (a sweep's profile).
    profile: &'a std::path::Path,
    /// Its peer id, as the observer logs it.
    id: &'a str,
}

fn stop_and_measure(sub: Subject<'_>, ask: Ask, kill_at: Option<Duration>, observer: &Helper) -> Stopped {
    let h = sub.h;
    #[cfg(unix)]
    let mut since = Instant::now();
    #[cfg(not(unix))]
    let since = Instant::now();
    #[cfg(unix)]
    let mut sweeper = None;
    #[cfg(unix)]
    if let Ask::Sweep { token } | Ask::SweepWhileStopping { token } = ask {
        h.app_dies();
        since = Instant::now();
        if matches!(ask, Ask::SweepWhileStopping { .. }) {
            h.wait_said(&["the app that started this helper is gone"], since, Duration::from_secs(5)).expect("it noticed its app was gone");
            std::thread::sleep(Duration::from_millis(50));
        }
        let profile = sub.profile.to_path_buf();
        let me = std::process::id();
        sweeper = Some(std::thread::spawn(move || {
            let t = Instant::now();
            let s = openhydra_agent::leftovers::stop_leftovers(&profile, me, token.then_some(TOKEN), APP_GRACE);
            (s, t.elapsed())
        }));
    }
    let t0 = Instant::now();
    let mut refused_after_stop = None;
    match ask {
        #[cfg(unix)]
        Ask::Term => unsafe {
            libc::kill(h.pid(), libc::SIGTERM);
        },
        #[cfg(unix)]
        Ask::NowThenTerm => {
            control_stop(sub.status, true);
            unsafe { libc::kill(h.pid(), libc::SIGTERM) };
        }
        #[cfg(unix)]
        Ask::AppSignalled => {
            unsafe { libc::kill(h.pid(), libc::SIGTERM) };
            h.app_dies();
        }
        #[cfg(unix)]
        Ask::AppDies => h.app_dies(),
        #[cfg(unix)]
        Ask::StopThenAppDies => {
            assert!(control_stop(sub.status, false), "the stop was refused");
            h.app_dies();
        }
        Ask::Now => {
            control_stop(sub.status, true);
        }
        Ask::Finish => {
            // A refused stop (an agent from before 11 Dec's second change: 404 on a gateway) leaves
            // `refused_after_stop` unset, and the helper runs on until the 15 s limit.
            if control_stop(sub.status, false) {
                refused_after_stop = sub.http.map(|http| {
                    client().get(format!("http://127.0.0.1:{http}/v1/models")).timeout(Duration::from_secs(3)).send().is_ok_and(|r| r.status().as_u16() == 503)
                });
            }
        }
        _ => {}
    }
    let mut killed = false;
    let exit = loop {
        if h.exited() {
            break Some(t0.elapsed());
        }
        if kill_at.is_some_and(|k| t0.elapsed() >= k) {
            h.kill();
            killed = true;
            break None;
        }
        // A helper whose app is gone may take up to ~14.5 s (see `ORPHAN_BOUND`).
        if t0.elapsed() > Duration::from_secs(20) {
            h.kill();
            break None;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let (mut held, mut found) = (None, Vec::new());
    #[cfg(unix)]
    let exit = match sweeper.map(|s| s.join().unwrap()) {
        Some((sweep, took)) => {
            held = Some(took);
            found = sweep.found;
            if sweep.killed.contains(&(h.pid() as u32)) {
                killed = true;
                None
            } else {
                exit
            }
        }
        None => exit,
    };
    // The departure travels on loopback: anything sent has arrived well within 2 s.
    std::thread::sleep(Duration::from_secs(2));
    let departure_seen = observer.said(&["evicted departed peer", sub.id], since).map(|t| t - since);
    let published = h.said(&["published PEER_DEPARTED"], since).map(|t| t - since);
    let withdrawn = h.said(&["published MODEL_WITHDRAWN"], since).map(|t| t - since);
    let withdraw_failed = h.lines.lock().unwrap().iter().filter(|(t, l)| *t >= since && l.contains("MODEL_WITHDRAWN") && l.contains("failed")).map(|(_, l)| l.trim().to_string()).collect();
    Stopped { exit, departure_seen, published, answer: None, killed, held, found, refused_after_stop, withdrawn, withdraw_failed }
}

#[derive(Clone, Copy, Debug)]
enum Who {
    ProviderIdle,
    ProviderBusy,
    GatewayIdle,
    GatewayBusy,
}

/// One run of a scenario: a fresh island (observer gateway, provider, and for the gateway cases a
/// second gateway), then the stop. The helper being stopped is started as `ask` needs (under a
/// stand-in app, with the desktop app's key names for a sweep).
fn run(who: Who, ask: Ask, kill_at: Option<Duration>, answer_secs: u64) -> Result<Stopped, String> {
    let _slot = Slot::take();
    let dir = tempfile::tempdir_in(scratch()).unwrap();
    let engine = fake_engine(Duration::from_secs(answer_secs));
    let (obs, obs_p2p, obs_http, _) = gateway(dir.path(), "observer", &[], Launch::Direct);
    let boot = format!("/ip4/127.0.0.1/tcp/{obs_p2p}/p2p/{}", obs.peer_id());
    let pdir = dir.path().join("p");
    std::fs::create_dir_all(&pdir).unwrap();
    // The gateway cases' subject joins after the provider: it hears the provider's next announcement.
    let gw_case = matches!(who, Who::GatewayIdle | Who::GatewayBusy);
    let (prov_launch, prov_key) = if gw_case || !ask.sweep() { (Launch::Direct, "provider.key") } else { (ask.launch(), "desktop-provider.key") };
    let prov_launch = if gw_case { prov_launch } else { ask.launch() };
    let (mut prov, status, prov_p2p) = provider(&pdir, prov_key, &boot, engine, if gw_case { 3 } else { 60 }, prov_launch);
    if prov.wait_said(&["announced 1 model(s)"], any_time(), Duration::from_secs(60)).is_none() {
        return Err(format!("provider didn't announce:\n{}", prov.all()));
    }
    let prov_id = prov.peer_id();
    let mut model = None;
    if !wait_for(Duration::from_secs(60), || {
        model = models(obs_http).into_iter().find(|m| m.contains("tiny"));
        model.is_some()
    }) {
        return Err("observer never listed the model".into());
    }
    let model = model.unwrap();
    // Let the gossip mesh settle (the departure is gossip).
    std::thread::sleep(Duration::from_secs(2));
    match who {
        Who::ProviderIdle => {
            let sub = Subject { h: &mut prov, status, http: None, profile: &pdir, id: &prov_id };
            Ok(stop_and_measure(sub, ask, kill_at, &obs))
        }
        Who::ProviderBusy => {
            let answer = chat(obs_http, model);
            if !wait_for(Duration::from_secs(20), || in_flight(status) > 0) {
                return Err("the answer never got in flight".into());
            }
            std::thread::sleep(Duration::from_millis(300));
            let sub = Subject { h: &mut prov, status, http: None, profile: &pdir, id: &prov_id };
            let mut s = stop_and_measure(sub, ask, kill_at, &obs);
            s.answer = Some(answer.join().unwrap().is_ok());
            Ok(s)
        }
        Who::GatewayIdle | Who::GatewayBusy => {
            let gdir = dir.path().join("g");
            std::fs::create_dir_all(&gdir).unwrap();
            let prov_addr = format!("/ip4/127.0.0.1/tcp/{prov_p2p}/p2p/{prov_id}");
            let name = if ask.sweep() { "desktop-consumer" } else { "gateway" };
            let (mut gw, _, gw_http, gw_status) = gateway(&gdir, name, &[&boot, &prov_addr], ask.launch());
            let gw_id = gw.peer_id();
            if !wait_for(Duration::from_secs(60), || models(gw_http).iter().any(|m| *m == model)) {
                let all = gw.all();
                let tail: String = all.lines().rev().take(15).collect::<Vec<_>>().join("\n");
                return Err(format!("the second gateway never listed the model (it lists {:?}):\n{tail}", models(gw_http)));
            }
            std::thread::sleep(Duration::from_secs(2));
            let answer = matches!(who, Who::GatewayBusy).then(|| chat(gw_http, model));
            if let Some(a) = answer.as_ref() {
                if !wait_for(Duration::from_secs(20), || in_flight(status) > 0 || a.is_finished()) || a.is_finished() {
                    let said = answer.unwrap().join().unwrap();
                    return Err(format!("the answer never got in flight: {said:?}"));
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            let sub = Subject { h: &mut gw, status: gw_status, http: Some(gw_http), profile: &gdir, id: &gw_id };
            let mut s = stop_and_measure(sub, ask, kill_at, &obs);
            s.answer = answer.map(|a| a.join().unwrap().is_ok());
            Ok(s)
        }
    }
}

/// At most three islands at once: more on one machine and the timings measure the machine.
struct Slot;
static SLOTS: (Mutex<u32>, std::sync::Condvar) = (Mutex::new(0), std::sync::Condvar::new());
impl Slot {
    fn take() -> Slot {
        let mut n = SLOTS.0.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= 3 {
            n = SLOTS.1.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
        Slot
    }
}
impl Drop for Slot {
    fn drop(&mut self) {
        *SLOTS.0.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        SLOTS.1.notify_one();
    }
}

fn scratch() -> std::path::PathBuf {
    let d = std::env::var_os("STOP_GRACE_SCRATCH").map(Into::into).unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ms(d: Option<Duration>) -> String {
    d.map(|d| format!("{}", d.as_millis())).unwrap_or_else(|| "-".into())
}

fn min_med_max(mut v: Vec<u128>) -> String {
    v.sort();
    if v.is_empty() { "-".into() } else { format!("{}/{}/{}", v[0], v[v.len() / 2], v[v.len() - 1]) }
}

/// An answer longer than a helper's `ORPHAN_GRACE` (10 s, `agent/src/main.rs`).
const LONG_ANSWER_SECS: u64 = 20;
/// The most a helper whose app is gone takes to exit, counted from the app's death: it notices
/// within 1 s (`PARENT_CHECK`), its stop runs for at most `ORPHAN_GRACE` (10 s), then it leaves now:
/// a provider's withdrawal pass (`WITHDRAW_WAIT`, 1 s at most; 12 Dec 2026), its departure
/// (`DEPARTURE_WAIT`, 2 s at most) and a 0.5 s margin (11 Dec 2026, third change).
const ORPHAN_BOUND: Duration = Duration::from_millis(14_500);

const NO_KILL: &[Option<Duration>] = &[None];
const KILL_AT_GRACE: &[Option<Duration>] = &[Some(APP_GRACE)];
const BOTH: &[Option<Duration>] = &[None, Some(APP_GRACE)];

/// The measurement (not a check): `STOP_GRACE_RUNS` runs (10) of each scenario in
/// `STOP_GRACE_SCENARIOS` (comma-separated names; all when unset), each with no kill and/or a kill at
/// the app's grace as listed. Prints one line per run and a summary. Where no signal can be sent
/// (Windows) only the status-API scenarios run. `sweep-none` times the start-up sweep with nothing
/// to find (what every app start pays).
///
/// `cargo test -p openhydra-agent --test stop_grace_e2e -- --ignored --nocapture --test-threads=1 measure`
#[test]
#[ignore]
fn measure_stop_timings() {
    let runs: usize = std::env::var("STOP_GRACE_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    let only = std::env::var("STOP_GRACE_SCENARIOS").unwrap_or_default();
    let wanted = |name: &str| only.is_empty() || only.split(',').any(|s| s == name);
    let (t, f) = (true, false);
    let scenarios: &[(&str, Who, Ask, &[Option<Duration>])] = &[
        ("provider-idle-term", Who::ProviderIdle, Ask::Term, BOTH),
        ("provider-idle-now+term", Who::ProviderIdle, Ask::NowThenTerm, BOTH),
        ("provider-busy-term", Who::ProviderBusy, Ask::Term, BOTH),
        ("provider-busy-now+term", Who::ProviderBusy, Ask::NowThenTerm, BOTH),
        ("gateway-idle-term", Who::GatewayIdle, Ask::Term, BOTH),
        ("gateway-busy-term", Who::GatewayBusy, Ask::Term, BOTH),
        ("provider-idle-appsignalled", Who::ProviderIdle, Ask::AppSignalled, NO_KILL),
        ("provider-busy-appsignalled", Who::ProviderBusy, Ask::AppSignalled, NO_KILL),
        ("gateway-idle-appsignalled", Who::GatewayIdle, Ask::AppSignalled, NO_KILL),
        // 11 Dec, second change: the gateway asked over its status API (Windows: alone; Unix: then
        // SIGTERM), and the provider asked alone (Windows).
        ("gateway-idle-now", Who::GatewayIdle, Ask::Now, KILL_AT_GRACE),
        ("gateway-busy-now", Who::GatewayBusy, Ask::Now, KILL_AT_GRACE),
        ("gateway-idle-now+term", Who::GatewayIdle, Ask::NowThenTerm, KILL_AT_GRACE),
        ("gateway-busy-now+term", Who::GatewayBusy, Ask::NowThenTerm, KILL_AT_GRACE),
        ("gateway-busy-finish", Who::GatewayBusy, Ask::Finish, NO_KILL),
        ("provider-idle-now", Who::ProviderIdle, Ask::Now, KILL_AT_GRACE),
        ("provider-busy-now", Who::ProviderBusy, Ask::Now, KILL_AT_GRACE),
        // The start-up sweep (it kills at the grace itself).
        ("leftover-provider-idle-sweep", Who::ProviderIdle, Ask::Sweep { token: t }, NO_KILL),
        ("leftover-provider-busy-sweep", Who::ProviderBusy, Ask::Sweep { token: t }, NO_KILL),
        ("leftover-gateway-idle-sweep", Who::GatewayIdle, Ask::Sweep { token: t }, NO_KILL),
        ("leftover-provider-idle-sweep-notoken", Who::ProviderIdle, Ask::Sweep { token: f }, NO_KILL),
        ("leftover-provider-busy-sweep-notoken", Who::ProviderBusy, Ask::Sweep { token: f }, NO_KILL),
        ("leftover-provider-idle-stopping-sweep", Who::ProviderIdle, Ask::SweepWhileStopping { token: t }, NO_KILL),
        ("leftover-provider-busy-stopping-sweep", Who::ProviderBusy, Ask::SweepWhileStopping { token: t }, NO_KILL),
        ("leftover-provider-idle-stopping-sweep-notoken", Who::ProviderIdle, Ask::SweepWhileStopping { token: f }, NO_KILL),
        ("leftover-provider-busy-stopping-sweep-notoken", Who::ProviderBusy, Ask::SweepWhileStopping { token: f }, NO_KILL),
        // 11 Dec, third change: the app dies and is not started again; the helper leaves by itself.
        // `-long`: an answer (or request) of 20 s, longer than `ORPHAN_GRACE` (10 s).
        ("orphan-provider-idle", Who::ProviderIdle, Ask::AppDies, NO_KILL),
        ("orphan-provider-busy", Who::ProviderBusy, Ask::AppDies, NO_KILL),
        ("orphan-provider-busy-long", Who::ProviderBusy, Ask::AppDies, NO_KILL),
        ("orphan-provider-busy-stop-long", Who::ProviderBusy, Ask::StopThenAppDies, NO_KILL),
        ("orphan-gateway-idle", Who::GatewayIdle, Ask::AppDies, NO_KILL),
        ("orphan-gateway-busy-stop-long", Who::GatewayBusy, Ask::StopThenAppDies, NO_KILL),
    ];
    #[cfg(unix)]
    if wanted("sweep-none") {
        let dir = tempfile::tempdir_in(scratch()).unwrap();
        let took: Vec<u128> = (0..runs.max(20))
            .map(|_| {
                let t = Instant::now();
                let s = openhydra_agent::leftovers::stop_leftovers(dir.path(), std::process::id(), Some(TOKEN), APP_GRACE);
                assert!(s.found.is_empty());
                t.elapsed().as_micros()
            })
            .collect();
        println!("SUMMARY sweep-none: runs={} took_us min/med/max={}", took.len(), min_med_max(took));
    }
    for &(name, who, ask, kills) in scenarios {
        if !wanted(name) || (cfg!(not(unix)) && !ask.portable()) {
            continue;
        }
        for &kill_at in kills {
            let label = format!("{name}{}", if kill_at.is_some() { " kill@2500" } else { "" });
            let (mut exits, mut helds) = (Vec::new(), Vec::new());
            let (mut seen, mut published, mut killed, mut answered, mut total) = (0, 0, 0, 0, 0);
            for i in 0..runs {
                match run(who, ask, kill_at, if name.ends_with("-long") { LONG_ANSWER_SECS } else { 4 }) {
                    Ok(s) => {
                        println!(
                            "MEASURE {label} run {i}: exit_ms={} published_ms={} departure_seen_ms={} killed={} answer={:?} held_ms={} refused_after_stop={:?}",
                            ms(s.exit),
                            ms(s.published),
                            ms(s.departure_seen),
                            s.killed,
                            s.answer,
                            ms(s.held),
                            s.refused_after_stop,
                        );
                        total += 1;
                        if let Some(e) = s.exit {
                            exits.push(e.as_millis());
                        }
                        if let Some(h) = s.held {
                            helds.push(h.as_millis());
                        }
                        seen += s.departure_seen.is_some() as u32;
                        published += s.published.is_some() as u32;
                        killed += s.killed as u32;
                        answered += (s.answer == Some(true)) as u32;
                    }
                    Err(e) => println!("MEASURE {label} run {i}: SETUP FAILED: {e}"),
                }
            }
            println!(
                "SUMMARY {label}: runs={total} exited={} exit_ms min/med/max={} published={published} departure_seen={seen} killed={killed} answer_ok={answered} held_ms min/med/max={}",
                exits.len(),
                min_med_max(exits),
                min_med_max(helds),
            );
        }
    }
}

// ---- Checks (11 Dec 2026) ----------------------------------------------------------------------
//
// Measured before the fix (`measure_stop_timings`, 10 runs each): an idle provider asked to stop by
// SIGTERM alone (the start-up sweep of leftovers, the app being signalled) waited 2 s for a quiet
// moment that had in fact lasted all along, then 0.8 s for its departure to go out: it exited after
// 2.9–3.05 s, past the app's 2.5 s grace, so the app killed it. And a helper whose app was signalled
// and died also found its app gone, signalled itself a second time ("exit at once") and left without
// telling the network.

/// [`run`] for a check: a set-up that fails (the island didn't form in time; seen once in 60 runs
/// on a busy machine) is tried once more, as it says nothing about how a helper stops.
fn run_checked(who: Who, ask: Ask, kill_at: Option<Duration>, answer_secs: u64) -> Stopped {
    match run(who, ask, kill_at, answer_secs) {
        Ok(s) => s,
        Err(first) => run(who, ask, kill_at, answer_secs).unwrap_or_else(|e| panic!("set-up failed twice: {first} / {e}")),
    }
}

/// An idle provider asked to stop by SIGTERM alone tells the network it is leaving and exits by
/// itself within the app's grace, so it is never killed.
#[cfg(unix)]
#[test]
fn an_idle_provider_stopped_by_sigterm_leaves_and_exits_within_the_apps_grace() {
    let s = run_checked(Who::ProviderIdle, Ask::Term, Some(APP_GRACE), 4);
    assert!(!s.killed && s.exit.is_some(), "it outlasted the app's grace and was killed: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// The app is signalled: it signals its helpers and dies at once. Each still tells the network it
/// is leaving: finding its app gone doesn't make it signal itself again ("exit at once").
#[cfg(unix)]
#[test]
fn an_idle_provider_whose_app_was_signalled_still_leaves() {
    let s = run_checked(Who::ProviderIdle, Ask::AppSignalled, None, 4);
    assert!(s.exit.is_some(), "it didn't exit: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// The same for an answer in flight: it is finished (within the 10 s a helper whose app is gone
/// gives its stop), then the network is told.
#[cfg(unix)]
#[test]
fn a_busy_provider_whose_app_was_signalled_finishes_its_answer_and_leaves() {
    let s = run_checked(Who::ProviderBusy, Ask::AppSignalled, None, 3);
    assert!(s.exit.is_some(), "it didn't exit: {s:?}");
    assert_eq!(s.answer, Some(true), "the answer in flight was cut short: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

// ---- Checks (11 Dec 2026, second change) --------------------------------------------------------
//
// Measured before it: a gateway asked over its status API refused (404, "a provider action"), so on
// Windows, where the app can't signal, it was terminated at the end of the app's grace without a
// departure, and Quit waited that whole grace for it. A leftover provider giving an answer when the
// start-up sweep found it was killed at the grace without a departure, and one that had already
// noticed its app was gone and was stopping took the sweep's SIGTERM as a second signal: "exit at
// once", no departure.

/// Windows' stop of the gateway (no signal): asked over its status API to leave now, an idle gateway
/// tells the network and exits by itself well within the app's grace.
#[test]
fn an_idle_gateway_asked_over_its_status_api_leaves_and_exits_by_itself() {
    let s = run_checked(Who::GatewayIdle, Ask::Now, Some(APP_GRACE), 4);
    assert!(!s.killed && s.exit.is_some_and(|e| e < Duration::from_millis(2000)), "it didn't exit by itself in time: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// The same with a request in flight: "now" cuts it (as the app's stops of the gateway always
/// have), and the gateway still tells the network and exits by itself.
#[test]
fn a_busy_gateway_asked_over_its_status_api_to_leave_now_leaves_and_exits_by_itself() {
    let s = run_checked(Who::GatewayBusy, Ask::Now, Some(APP_GRACE), 4);
    assert!(!s.killed && s.exit.is_some_and(|e| e < Duration::from_millis(2000)), "it didn't exit by itself in time: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// Asked to stop without "now", a gateway refuses new requests, finishes the one in flight, then
/// tells the network and exits by itself.
#[test]
fn a_gateway_asked_to_stop_finishes_its_request_then_leaves() {
    let s = run_checked(Who::GatewayBusy, Ask::Finish, None, 3);
    assert_eq!(s.answer, Some(true), "the request in flight was cut short: {s:?}");
    assert_eq!(s.refused_after_stop, Some(true), "a new request was taken: {s:?}");
    assert!(s.exit.is_some(), "it didn't exit: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// A leftover provider giving an answer when the start-up sweep finds it is asked to leave now: it
/// tells the network and exits by itself, so the sweep holds the app's start less than its grace.
#[cfg(unix)]
#[test]
fn a_busy_leftover_provider_found_by_the_sweep_gets_its_departure_out() {
    let s = run_checked(Who::ProviderBusy, Ask::Sweep { token: true }, None, 4);
    assert_eq!(s.found.len(), 1, "the sweep found only it: {s:?}");
    assert!(!s.killed && s.exit.is_some(), "it was killed: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
    assert!(s.held.is_some_and(|h| h < APP_GRACE), "the sweep held the start for its whole grace: {s:?}");
}

/// An idle leftover provider still stops quickly, departure out.
#[cfg(unix)]
#[test]
fn an_idle_leftover_provider_found_by_the_sweep_stops_quickly() {
    let s = run_checked(Who::ProviderIdle, Ask::Sweep { token: true }, None, 4);
    assert!(!s.killed && s.exit.is_some_and(|e| e < Duration::from_millis(2000)), "{s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// A leftover that had already noticed its app was gone and was finishing its answer: the sweep's
/// ask to leave now isn't a second signal, so it still tells the network.
#[cfg(unix)]
#[test]
fn a_leftover_already_stopping_when_swept_still_gets_its_departure_out() {
    let s = run_checked(Who::ProviderBusy, Ask::SweepWhileStopping { token: true }, None, 4);
    assert!(!s.killed && s.exit.is_some(), "it was killed: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// Without the token (a leftover of an older run) the sweep falls back to SIGTERM; for a helper
/// already stopping on its own that is now its first signal, not "exit at once".
#[cfg(unix)]
#[test]
fn a_sweeps_sigterm_does_not_cut_a_stop_already_under_way() {
    let s = run_checked(Who::ProviderIdle, Ask::SweepWhileStopping { token: false }, None, 4);
    assert!(!s.killed && s.exit.is_some(), "it was killed: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// What every app start pays: the sweep with nothing to find returns at once.
#[cfg(unix)]
#[test]
fn a_sweep_with_nothing_to_find_returns_at_once() {
    let dir = tempfile::tempdir_in(scratch()).unwrap();
    let t = Instant::now();
    let s = openhydra_agent::leftovers::stop_leftovers(dir.path(), std::process::id(), Some(TOKEN), APP_GRACE);
    assert!(s.found.is_empty());
    assert!(t.elapsed() < Duration::from_millis(1000), "took {:?}", t.elapsed());
}

// ---- Checks (11 Dec 2026, third change) ---------------------------------------------------------
//
// Seen on Linux (run L5, k8): the app was killed while its provider gave a long answer, and not
// started again. The provider found its app gone, kept answering, ran into its 10 s limit
// (`ORPHAN_GRACE`) and exited without telling the network it was leaving: its peers kept it listed.

/// A provider whose app died while it gave an answer longer than its limit: at the limit it leaves
/// now (the answer is cut), and the network is told, all within [`ORPHAN_BOUND`].
#[cfg(unix)]
#[test]
fn a_busy_orphan_provider_past_its_limit_still_gets_its_departure_out() {
    let s = run_checked(Who::ProviderBusy, Ask::AppDies, None, LONG_ANSWER_SECS);
    assert!(!s.killed, "it was killed: {s:?}");
    let exit = s.exit.unwrap_or_else(|| panic!("it didn't exit: {s:?}"));
    assert!(exit <= ORPHAN_BOUND, "it exited after {exit:?}, past {ORPHAN_BOUND:?}: {s:?}");
    // It finished nothing early: it is the limit that ended the stop (an answer of 20 s).
    assert!(exit >= Duration::from_secs(9), "it exited before its limit: {s:?}");
    assert_eq!(s.answer, Some(false), "the answer can't have come back whole: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

/// The same for a gateway asked to stop (finish, then leave) whose app died while its request ran
/// longer than the limit: at the limit it leaves now, and the network is told.
#[cfg(unix)]
#[test]
fn an_orphan_gateway_finishing_a_request_past_its_limit_still_gets_its_departure_out() {
    let s = run_checked(Who::GatewayBusy, Ask::StopThenAppDies, None, LONG_ANSWER_SECS);
    assert!(!s.killed, "it was killed: {s:?}");
    let exit = s.exit.unwrap_or_else(|| panic!("it didn't exit: {s:?}"));
    assert!(exit <= ORPHAN_BOUND, "it exited after {exit:?}, past {ORPHAN_BOUND:?}: {s:?}");
    assert!(exit >= Duration::from_secs(9), "it exited before its limit: {s:?}");
    assert!(s.departure_seen.is_some(), "the network was never told: {s:?}");
}

// ---- Checks (12 Dec 2026, Linux runs) -----------------------------------------------------------
//
// Seen on Linux (run L6, finding 6), on every orderly stop: `MODEL_WITHDRAWN for <model> failed: swarm
// event loop not running`, logged after "telling the network this node is leaving". The serve loop's
// withdrawal pass for the stop ran after the departure had closed the node's command channel, so the
// withdrawal never went out (the bootstrap's registry acts on a withdrawal at once, on a departure
// only when the connection has been gone for 30 s).

/// A provider asked to stop withdraws its models before it tells the network it is leaving, and no
/// withdrawal fails: asked to leave now over its status API (the app's stop; Windows too), and by
/// SIGTERM alone (Unix).
#[test]
fn a_stopping_provider_withdraws_its_models_before_it_departs() {
    let mut asks = vec![Ask::Now];
    if cfg!(unix) {
        asks.extend([Ask::NowThenTerm, Ask::Term]);
    }
    for ask in asks {
        let s = run_checked(Who::ProviderIdle, ask, Some(APP_GRACE), 4);
        assert!(!s.killed && s.exit.is_some(), "{ask:?}: it outlasted the app's grace: {s:?}");
        assert!(s.withdraw_failed.is_empty(), "{ask:?}: a withdrawal failed: {s:?}");
        let (Some(w), Some(d)) = (s.withdrawn, s.published) else { panic!("{ask:?}: no withdrawal or no departure: {s:?}") };
        assert!(w <= d, "{ask:?}: the withdrawal ({w:?}) came after the departure ({d:?}): {s:?}");
        assert!(s.departure_seen.is_some(), "{ask:?}: the network was never told: {s:?}");
    }
}
