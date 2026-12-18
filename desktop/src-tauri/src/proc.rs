//! Every process the app starts goes through [`command`]: on Windows it gets `CREATE_NO_WINDOW`, so
//! no console window opens for it. The agents are console programs and the app is a windowed one, so
//! without the flag each agent got a console window of its own on top of the app (closing it stopped
//! sharing), and the engine probes flashed one on every poll (11 Nov Windows test, D-M1). A GUI
//! program it starts (an installer, an editor) still shows its own windows.

use std::ffi::OsStr;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

/// `CREATE_NO_WINDOW` (winbase.h).
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// A `Command` for `program` that opens no console window on Windows (a plain `Command` elsewhere).
pub fn command<S: AsRef<OsStr>>(program: S) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

/// The groups of the [`Tree`]s running now (a group's id is its first program's; 0 is a free place),
/// for [`end_trees_from_signal`], but for those of [`Tree::spawn_watched`]. Plain atomics: a signal handler may read them.
#[cfg(unix)]
static GROUPS: [std::sync::atomic::AtomicI32; 4] = [const { std::sync::atomic::AtomicI32::new(0) }; 4];

/// End every running [`Tree`]. Only async-signal-safe calls.
#[cfg(unix)]
pub fn end_trees_from_signal() {
    for g in &GROUPS {
        let id = g.load(std::sync::atomic::Ordering::SeqCst);
        if id > 0 {
            unsafe { libc::kill(-id, libc::SIGTERM) };
        }
    }
}

/// A program the app started together with everything it starts itself: a process group on macOS and
/// Linux, a job on Windows. It is stopped as a whole, by [`Tree::stop`] or when this is dropped.
pub struct Tree {
    child: Child,
    ended: Option<ExitStatus>,
    #[cfg(windows)]
    group: Option<crate::winjob::Group>,
}

impl Tree {
    pub fn spawn(cmd: &mut Command) -> std::io::Result<Tree> {
        let tree = Self::spawn_watched(cmd)?;
        #[cfg(unix)]
        for g in &GROUPS {
            if g.compare_exchange(0, tree.child.id() as i32, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst).is_ok() {
                break;
            }
        }
        Ok(tree)
    }

    /// One that isn't ended when a signal ends the app: the caller has something else that ends it
    /// once the app is gone (`llama_run::watch`).
    pub fn spawn_watched(cmd: &mut Command) -> std::io::Result<Tree> {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
            // Ctrl-C as the program would get it from a terminal, whatever the app was given: a
            // program started from a script in the background ignores it, and so would everything it
            // starts (the shell's rule for `&`), so asking it to stop did nothing and it was ended only
            // after the grace (18 Dec 2026: the Linux run's test of a tool that tidies up).
            // SAFETY: only signal(2), which is async-signal-safe, between fork and exec.
            unsafe {
                cmd.pre_exec(|| {
                    libc::signal(libc::SIGINT, libc::SIG_DFL);
                    Ok(())
                });
            }
        }
        let child = cmd.spawn()?;
        Ok(Tree {
            #[cfg(windows)]
            group: crate::winjob::Group::of(&child),
            child,
            ended: None,
        })
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn child(&mut self) -> &mut Child {
        &mut self.child
    }

    /// How the program ended, once it has. What it left running is ended too.
    pub fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        if self.ended.is_none() {
            self.ended = self.child.try_wait()?;
            if self.ended.is_some() {
                self.end_rest();
            }
        }
        Ok(self.ended)
    }

    /// Ask the program to stop, as Ctrl-C does, so it can tidy up (Windows has no such request for
    /// it: there it is ended at once); after `grace`, end it and everything it started.
    pub fn stop(&mut self, grace: Duration) {
        #[cfg(unix)]
        if matches!(self.try_wait(), Ok(None)) {
            unsafe { libc::kill(-(self.child.id() as i32), libc::SIGINT) };
            let until = Instant::now() + grace;
            while Instant::now() < until && matches!(self.try_wait(), Ok(None)) {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        #[cfg(not(unix))]
        let _ = (grace, Instant::now());
        if self.ended.is_none() {
            self.end_rest();
            let _ = self.child.kill();
            self.ended = self.child.wait().ok();
        }
    }

    /// End whatever is still in the group.
    fn end_rest(&mut self) {
        #[cfg(unix)]
        {
            let id = self.child.id() as i32;
            unsafe { libc::kill(-id, libc::SIGKILL) };
            for g in &GROUPS {
                let _ = g.compare_exchange(id, 0, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst);
            }
        }
        #[cfg(windows)]
        match &self.group {
            Some(g) => g.end(),
            // No job: Windows' own tool ends a program with its children.
            None => {
                let _ = command("taskkill").args(["/T", "/F", "/PID", &self.child.id().to_string()]).output();
            }
        }
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        self.stop(Duration::ZERO);
    }
}

/// Ends the program group `group` once this app is gone, however it went: a small shell waits on a pipe
/// from the app, which closes when the app ends, also when it is killed and no signal handler runs
/// (the idea of `llama_run::watch`, 18 Dec 2026: a download went on sending after a Force Quit). In a
/// group of its own, so nothing that ends the app's ends it. Dropped while the app runs, it goes
/// without touching the group.
#[cfg(unix)]
pub struct Watcher(Child);

#[cfg(unix)]
impl Watcher {
    pub fn of(group: u32) -> std::io::Result<Watcher> {
        use std::os::unix::process::CommandExt;
        const WAIT: &str = r#"while read -r x; do :; done
kill -s TERM -- "-$1" 2>/dev/null && sleep 2 && kill -s KILL -- "-$1" 2>/dev/null"#;
        let mut c = command("/bin/sh");
        c.args(["-c", WAIT, "openhydra-watch", &group.to_string()]);
        let child = c.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).process_group(0).spawn()?;
        Ok(Watcher(child))
    }

    /// As when the app is gone (tests).
    #[cfg(test)]
    fn app_gone(&mut self) {
        drop(self.0.stdin.take());
    }
}

#[cfg(unix)]
impl Drop for Watcher {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    fn alive(pid: i32) -> bool {
        unsafe { libc::kill(pid, 0) == 0 }
    }

    /// A shell that starts another program and tells its pid, then waits.
    #[cfg(unix)]
    fn parent_and_child(trap: &str) -> (super::Tree, i32) {
        use std::io::BufRead;
        let mut t = super::Tree::spawn(super::command("sh").args(["-c", &format!("{trap} sh -c 'trap \"\" INT TERM; sleep 60 & wait; sleep 60' & echo $!; wait; sleep 60")]).stdout(std::process::Stdio::piped())).unwrap();
        let mut line = String::new();
        std::io::BufReader::new(t.child().stdout.take().unwrap()).read_line(&mut line).unwrap();
        (t, line.trim().parse().unwrap())
    }

    #[cfg(unix)]
    fn gone(pid: i32) -> bool {
        // An orphan is reaped by the system a moment later.
        (0..100).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            !alive(pid)
        })
    }

    #[cfg(unix)]
    #[test]
    fn stopping_a_program_stops_what_it_started() {
        // One that ends on Ctrl-C and one that ignores it; the program each started ignores both.
        for trap in ["", "trap '' INT TERM;"] {
            let (mut t, grandchild) = parent_and_child(trap);
            let me = t.id() as i32;
            assert!(alive(me) && alive(grandchild));
            t.stop(std::time::Duration::from_millis(300));
            assert!(gone(grandchild) && !alive(me), "{trap:?}");
        }
        let (t, grandchild) = parent_and_child("trap '' INT TERM;");
        drop(t);
        assert!(gone(grandchild), "dropped");
    }

    #[cfg(unix)]
    #[test]
    fn what_a_finished_program_left_running_is_ended() {
        use std::io::BufRead;
        let mut t = super::Tree::spawn(super::command("sh").args(["-c", "sleep 60 >/dev/null & echo $!"]).stdout(std::process::Stdio::piped())).unwrap();
        let mut line = String::new();
        std::io::BufReader::new(t.child().stdout.take().unwrap()).read_line(&mut line).unwrap();
        let left: i32 = line.trim().parse().unwrap();
        while t.try_wait().unwrap().is_none() {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(t.try_wait().unwrap().unwrap().success() && gone(left));
    }

    /// A source check, as what it prevents can only be seen on Windows: every program the app starts
    /// goes through [`super::command`], except the app itself on a restart (it has no console).
    #[test]
    fn every_program_is_started_without_a_window() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut plain = Vec::new();
        for f in std::fs::read_dir(src).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "rs") && !p.ends_with("proc.rs")) {
            let text = std::fs::read_to_string(&f).unwrap();
            let code = &text[..text.find("\n#[cfg(test)]\nmod ").unwrap_or(text.len())];
            plain.extend(code.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains("Command::new(")).map(|l| l.trim().to_string()));
        }
        assert_eq!(plain, ["let mut child = match std::process::Command::new(bin)"]);
    }

    /// When the app is gone, its watcher ends the group; while it runs, dropping the watcher doesn't.
    #[cfg(unix)]
    #[test]
    fn a_watched_group_ends_with_the_app() {
        let (mut t, grandchild) = parent_and_child("trap '' INT TERM;");
        drop(super::Watcher::of(t.id()).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(alive(t.id() as i32) && alive(grandchild), "dropped while the app runs: left alone");
        let mut w = super::Watcher::of(t.id()).unwrap();
        w.app_gone();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while t.try_wait().unwrap().is_none() {
            assert!(std::time::Instant::now() < until, "still running");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(gone(grandchild));
    }

    /// A program asked to stop (Ctrl-C) can tidy up even when the app itself was started ignoring
    /// Ctrl-C, as a program started in the background by a script is: the test runs again in such a
    /// process (L14, 18 Dec 2026: the tool's test failed only when the suite ran that way).
    #[cfg(unix)]
    #[test]
    fn a_program_asked_to_stop_reacts_when_the_app_ignores_ctrl_c() {
        const AS_CHILD: &str = "OPENHYDRA_TEST_CTRL_C_IGNORED";
        if std::env::var_os(AS_CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "proc::tests::a_program_asked_to_stop_reacts_when_the_app_ignores_ctrl_c", "--nocapture", "--test-threads=1"])
                .env(AS_CHILD, "1")
                .output()
                .unwrap();
            let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        unsafe { libc::signal(libc::SIGINT, libc::SIG_IGN) };
        let dir = tempfile::tempdir().unwrap();
        let (up, tidied) = (dir.path().join("up"), dir.path().join("tidied"));
        let script = format!("trap 'touch \"{}\"; exit 130' INT\nprintf x > \"{}\"\nwhile :; do sleep 0.05; done\n", tidied.display(), up.display());
        let mut t = super::Tree::spawn(super::command("sh").args(["-c", &script])).unwrap();
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !up.exists() {
            assert!(std::time::Instant::now() < until, "it never started");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        // A grace far longer than tidying up takes: it ends by itself, after tidying, well before.
        let t0 = std::time::Instant::now();
        t.stop(std::time::Duration::from_secs(30));
        assert!(tidied.exists(), "it was ended without tidying up, after {:?}", t0.elapsed());
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "{:?}", t0.elapsed());
    }

    #[test]
    fn a_command_still_runs_and_returns_its_output() {
        #[cfg(windows)]
        let out = super::command("cmd").args(["/C", "echo", "ok"]).output().unwrap();
        #[cfg(not(windows))]
        let out = super::command("echo").arg("ok").output().unwrap();
        assert!(out.status.success());
        assert!(String::from_utf8_lossy(&out.stdout).contains("ok"));
    }
}
