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

//! Helpers an earlier run of the desktop app left behind (live run 11 Dec, Linux: a gateway whose
//! app had been killed lived on for 35 minutes and held the next app's ports; the start-up clean-up
//! only knew the pid last written to its pidfile, which had been cleared before that helper was
//! gone). Unix only: on Windows the app's job object ends its helpers with it.
//!
//! A leftover is found by what is truly this profile's, never by process name alone: it runs the
//! agent (`openhydra-agent`) with this profile's own helper key as its `--identity`, exactly as the
//! app passes it (`<profile>/desktop-provider.key` or `<profile>/desktop-consumer.key`), and its
//! parent is not a running OpenHydra app (its app is gone: the parent is init, launchd or a
//! subreaper). A helper of another profile (another HOME) has another key path; a helper of another
//! install that is running has that app as its parent; neither is touched.
//!
//! Here, not in the desktop crate, so the end-to-end tests of how a helper stops
//! (`tests/stop_grace_e2e.rs`) run the same sweep the app runs.

use std::path::Path;
use std::time::{Duration, Instant};

/// One row of the process list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proc {
    pub pid: u32,
    pub ppid: u32,
    /// The program, as `ps -o comm=` gives it: a full path on macOS, a short name on Linux.
    pub comm: String,
    /// The whole command line, as `ps -o command=` gives it (arguments joined by spaces).
    pub command: String,
}

/// The app's two helper keys, as the desktop app's `Helper::identity_file` names them.
const HELPER_KEYS: [&str; 2] = ["desktop-provider.key", "desktop-consumer.key"];
const AGENT: &str = "openhydra-agent";

/// The last part of a path (`/` or `\` separated).
fn base(s: &str) -> &str {
    let s = s.trim();
    s.rsplit(['/', '\\']).next().unwrap_or(s)
}

/// Rows from `ps -A -ww -o pid= -o ppid= -o comm=` and `ps -A -ww -o pid= -o command=`. Programs
/// and arguments can hold spaces, so each is the rest of its line.
pub fn parse_ps(comm_out: &str, command_out: &str) -> Vec<Proc> {
    let commands: std::collections::HashMap<u32, String> = command_out
        .lines()
        .filter_map(|l| {
            let l = l.trim_start();
            let (pid, rest) = l.split_once(char::is_whitespace)?;
            Some((pid.parse().ok()?, rest.trim().to_string()))
        })
        .collect();
    comm_out
        .lines()
        .filter_map(|l| {
            let l = l.trim_start();
            let (pid, rest) = l.split_once(char::is_whitespace)?;
            let rest = rest.trim_start();
            let (ppid, comm) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
            let pid: u32 = pid.parse().ok()?;
            Some(Proc { pid, ppid: ppid.parse().ok()?, comm: comm.trim().to_string(), command: commands.get(&pid).cloned().unwrap_or_default() })
        })
        .collect()
}

/// Whether `command` is this profile's helper: the agent, started with one of the profile's helper
/// keys as its first argument pair, as the app starts it.
fn is_profile_helper(command: &str, profile: &Path) -> bool {
    HELPER_KEYS.iter().any(|key| {
        let marker = format!(" --identity {}", profile.join(key).display());
        command.find(&marker).is_some_and(|i| {
            let after = &command[i + marker.len()..];
            (after.is_empty() || after.starts_with(' ')) && base(&command[..i]) == AGENT
        })
    })
}

/// This profile's helpers whose app is gone. `me` is this app's pid: its own name (as `ps` gives
/// it) is what a running app looks like. Nothing is returned if this app isn't in the list (the list
/// couldn't be read properly).
pub fn leftover_procs<'a>(procs: &'a [Proc], profile: &Path, me: u32) -> Vec<&'a Proc> {
    let Some(app_name) = procs.iter().find(|p| p.pid == me).map(|p| base(&p.comm).to_string()) else {
        return Vec::new();
    };
    procs
        .iter()
        .filter(|p| p.pid != me && is_profile_helper(&p.command, profile))
        .filter(|p| !procs.iter().any(|q| q.pid == p.ppid && q.pid > 1 && base(&q.comm) == app_name))
        .collect()
}

/// The pids of [`leftover_procs`].
pub fn leftovers(procs: &[Proc], profile: &Path, me: u32) -> Vec<u32> {
    leftover_procs(procs, profile, me).into_iter().map(|p| p.pid).collect()
}

/// The process list, read with `ps` (the program last on its line, as it can hold spaces; the
/// command line in a call of its own).
#[cfg(unix)]
pub fn ps_procs() -> Vec<Proc> {
    let ps = |fields: &[&str]| {
        let mut c = std::process::Command::new("ps");
        c.args(["-A", "-ww", "-o", "pid="]);
        for f in fields {
            c.args(["-o", f]);
        }
        c.output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
    };
    parse_ps(&ps(&["ppid=", "comm="]), &ps(&["command="]))
}

/// The loopback status port a helper was started with (`--status-bind 127.0.0.1:<port>`, as the app
/// starts its helpers), from its command line. `None` for any other address: a token is never sent
/// off this computer.
pub fn status_port(command: &str) -> Option<u16> {
    let rest = &command[command.find(" --status-bind ")? + " --status-bind ".len()..];
    let addr = rest.split(' ').next()?.trim_start_matches("http://");
    let (host, port) = addr.rsplit_once(':')?;
    let loopback = host.parse::<std::net::Ipv4Addr>().is_ok_and(|ip| ip.is_loopback()) || host == "[::1]" || host.eq_ignore_ascii_case("localhost");
    loopback.then(|| port.parse().ok()).flatten().filter(|p| *p != 0)
}

/// How long the sweep waits for a leftover to answer its ask (an idle one answers in milliseconds).
pub const ASK_WAIT: Duration = Duration::from_millis(1000);

/// Ask the helper whose status API is at `127.0.0.1:port` to leave now (`POST /control/stop?now=1`,
/// with `token`): it tells the network it is leaving and exits by itself. True when it agreed.
pub fn ask_leave_now(port: u16, token: &str, wait: Duration) -> bool {
    use std::io::{Read, Write};
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut s) = std::net::TcpStream::connect_timeout(&addr, wait) else { return false };
    let _ = s.set_read_timeout(Some(wait));
    let _ = s.set_write_timeout(Some(wait));
    let request = format!("POST /control/stop?now=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    if s.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut head = [0u8; 12];
    s.read_exact(&mut head).is_ok() && head.starts_with(b"HTTP/1.1 200")
}

/// What a sweep did, pid by pid.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sweep {
    /// Every leftover found.
    pub found: Vec<u32>,
    /// Asked over its status API to leave now, and agreed.
    pub asked: Vec<u32>,
    /// Sent SIGTERM (it couldn't be asked).
    pub signalled: Vec<u32>,
    /// Still there when the grace ran out: killed.
    pub killed: Vec<u32>,
}

/// Stop this profile's leftover helpers, within `grace`, and say what was done.
///
/// Each is first asked over its own status API to leave now, with `token`, the status token the
/// app's previous run gave its helpers (11 Dec 2026, second change): it tells the network it is
/// leaving and exits by itself in about a second, an answer it was giving included (cut: its app is
/// gone, and a stop that waited for it would hold this app's start, or be killed at the grace with
/// no departure, leaving its models listed elsewhere for up to 300 s). Not a signal, so a helper
/// already stopping on its own isn't made to "exit at once". One that can't be asked (an older run's,
/// whose token is gone, or an older build) gets SIGTERM, as before. Whatever is still there when
/// `grace` runs out is killed.
#[cfg(unix)]
pub fn stop_leftovers(profile: &Path, me: u32, token: Option<&str>, grace: Duration) -> Sweep {
    let until = Instant::now() + grace;
    let procs = ps_procs();
    let left_behind: Vec<Proc> = leftover_procs(&procs, profile, me).into_iter().cloned().collect();
    let found: Vec<u32> = left_behind.iter().map(|p| p.pid).collect();
    let mut sweep = Sweep { found: found.clone(), ..Default::default() };
    if found.is_empty() {
        return sweep;
    }
    // All at once: one slow to answer doesn't hold up the others.
    let wait = ASK_WAIT.min(grace);
    let asked: Vec<bool> = std::thread::scope(|s| {
        let asks: Vec<_> = left_behind
            .iter()
            .map(|p| s.spawn(move || token.zip(status_port(&p.command)).is_some_and(|(t, port)| ask_leave_now(port, t, wait))))
            .collect();
        asks.into_iter().map(|a| a.join().unwrap_or(false)).collect()
    });
    for (pid, asked) in found.iter().zip(asked) {
        if asked {
            eprintln!("openhydra: helper pid {pid}, left running by an earlier run of this app, was asked to leave");
            sweep.asked.push(*pid);
        } else {
            eprintln!("openhydra: stopping helper pid {pid}, left running by an earlier run of this app");
            unsafe { libc::kill(*pid as i32, libc::SIGTERM) };
            sweep.signalled.push(*pid);
        }
    }
    let find = || leftovers(&ps_procs(), profile, me);
    let mut left = found;
    while !left.is_empty() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(50));
        // Looked up again, never by pid alone: a pid that is gone may already be someone else's.
        let now = find();
        left.retain(|p| now.contains(p));
    }
    for pid in left {
        eprintln!("openhydra: helper pid {pid} didn't stop when asked: killed");
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
        sweep.killed.push(pid);
    }
    sweep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(pid: u32, ppid: u32, comm: &str, command: &str) -> Proc {
        Proc { pid, ppid, comm: comm.into(), command: command.into() }
    }

    const APP: &str = "/Applications/OpenHydra LiveTest.app/Contents/MacOS/openhydra-desktop";
    const AGENT_BIN: &str = "/Applications/OpenHydra LiveTest.app/Contents/MacOS/openhydra-agent";

    fn helper(key_dir: &str, key: &str, rest: &str) -> String {
        format!("{AGENT_BIN} --identity {key_dir}/{key} --listen /ip4/0.0.0.0/tcp/4112 {rest}")
    }

    #[test]
    fn every_orphaned_helper_of_this_profile_is_found_not_only_the_last_one() {
        let home = "/Users/x y/.openhydra";
        let procs = vec![
            p(1, 0, "/sbin/launchd", "/sbin/launchd"),
            p(500, 1, APP, APP),
            // This app's own running helper: its parent is this app.
            p(501, 500, AGENT_BIN, &helper(home, "desktop-consumer.key", "serve --bind 127.0.0.1:16527")),
            // Two gateways and a provider left by earlier runs (parent init, or a subreaper).
            p(300, 1, AGENT_BIN, &helper(home, "desktop-consumer.key", "serve --bind 127.0.0.1:16527")),
            p(310, 1, AGENT_BIN, &helper(home, "desktop-consumer.key", "serve --bind 127.0.0.1:16527")),
            p(320, 77, AGENT_BIN, &helper(home, "desktop-provider.key", "provide")),
            p(77, 1, "systemd", "/lib/systemd/systemd --user"),
        ];
        assert_eq!(leftovers(&procs, Path::new(home), 500), vec![300, 310, 320]);
    }

    #[test]
    fn helpers_of_another_profile_another_running_install_or_by_hand_are_left_alone() {
        let home = "/home/u/.openhydra";
        let procs = vec![
            p(1, 0, "init", "/sbin/init"),
            p(500, 1, "openhydra-deskt", "/usr/bin/openhydra-desktop"),
            // Another profile (another HOME): another key path, even orphaned.
            p(600, 1, "openhydra-agent", &format!("/usr/bin/openhydra-agent --identity /tmp/p2/.openhydra/desktop-consumer.key serve")),
            // Another install's app is running and is its parent.
            p(700, 1, "openhydra-deskt", "/opt/OpenHydra/openhydra-desktop"),
            p(701, 700, "openhydra-agent", &format!("/opt/OpenHydra/openhydra-agent --identity {home}/desktop-consumer.key serve")),
            // Same name, but not the app's helper key (a provider the user runs with its own key).
            p(800, 1, "openhydra-agent", &format!("/usr/bin/openhydra-agent --identity {home}/my-node.key provide")),
            // Same key path, but not the agent.
            p(900, 1, "cat", &format!("cat --identity {home}/desktop-consumer.key x")),
            // A key whose name only starts like the app's.
            p(910, 1, "openhydra-agent", &format!("/usr/bin/openhydra-agent --identity {home}/desktop-consumer.key.bak serve")),
        ];
        assert!(leftovers(&procs, Path::new(home), 500).is_empty());
    }

    #[test]
    fn nothing_is_found_when_the_list_does_not_hold_this_app() {
        let home = "/home/u/.openhydra";
        let procs = vec![p(300, 1, "openhydra-agent", &format!("/usr/bin/openhydra-agent --identity {home}/desktop-consumer.key serve"))];
        assert!(leftovers(&procs, Path::new(home), 500).is_empty());
    }

    /// The sweep asks a leftover on the status port it was started with, and only on loopback: the
    /// token is never sent off this computer.
    #[test]
    fn a_leftovers_status_port_is_read_from_its_command_line_loopback_only() {
        let at = |bind: &str| status_port(&format!("{AGENT_BIN} --identity /h/.openhydra/desktop-provider.key --status-bind {bind} provide"));
        assert_eq!(at("127.0.0.1:9464"), Some(9464));
        assert_eq!(at("localhost:9465"), Some(9465));
        assert_eq!(at("[::1]:9466"), Some(9466));
        assert_eq!(at("http://127.0.0.1:9467"), Some(9467));
        for not in ["0.0.0.0:9464", "192.168.1.5:9464", "[::]:9464", "example.com:9464", "127.0.0.1:0", "127.0.0.1:x", "127.0.0.1"] {
            assert_eq!(at(not), None, "{not}");
        }
        assert_eq!(status_port(&format!("{AGENT_BIN} --identity /h/.openhydra/desktop-provider.key provide")), None, "none given");
    }

    /// Asking a leftover to leave: the request the status API takes (POST, the bearer token, a
    /// loopback Host), and only a 200 counts as agreed.
    #[test]
    fn asking_a_leftover_to_leave_sends_the_stop_with_the_token() {
        use std::io::{Read, Write};
        let serve = |reply: &'static str| {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let seen = std::thread::spawn(move || {
                let (mut s, _) = l.accept().unwrap();
                let mut got = Vec::new();
                let mut buf = [0u8; 1024];
                while !got.ends_with(b"\r\n\r\n") {
                    let n = s.read(&mut buf).unwrap();
                    assert!(n > 0, "the request ended early");
                    got.extend_from_slice(&buf[..n]);
                }
                s.write_all(reply.as_bytes()).unwrap();
                String::from_utf8_lossy(&got).into_owned()
            });
            (port, seen)
        };
        let (port, seen) = serve("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        assert!(ask_leave_now(port, "t0k", Duration::from_secs(2)));
        let req = seen.join().unwrap();
        assert!(req.starts_with("POST /control/stop?now=1 HTTP/1.1\r\n"), "{req}");
        assert!(req.contains("\r\nAuthorization: Bearer t0k\r\n") && req.contains("\r\nHost: 127.0.0.1\r\n"), "{req}");
        let (port, _) = serve("HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\n\r\n{}");
        assert!(!ask_leave_now(port, "wrong", Duration::from_secs(2)), "a refusal is not agreement");
        let free = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        assert!(!ask_leave_now(free, "t0k", Duration::from_millis(300)), "nobody there");
    }

    #[test]
    fn ps_output_with_spaces_in_programs_and_arguments_is_read() {
        let comm = "  1     0 /sbin/launchd\n  500     1 /Applications/OpenHydra LiveTest.app/Contents/MacOS/openhydra-desktop\n  300 1 /Applications/OpenHydra LiveTest.app/Contents/MacOS/openhydra-agent\n";
        let command = "  1 /sbin/launchd\n  500 /Applications/OpenHydra LiveTest.app/Contents/MacOS/openhydra-desktop\n  300 /Applications/OpenHydra LiveTest.app/Contents/MacOS/openhydra-agent --identity /Users/x y/.openhydra/desktop-consumer.key serve\n";
        let procs = parse_ps(comm, command);
        assert_eq!(procs.len(), 3);
        assert_eq!(procs[1].comm, APP);
        assert_eq!(procs[2].ppid, 1);
        assert_eq!(leftovers(&procs, Path::new("/Users/x y/.openhydra"), 500), vec![300]);
    }
}
