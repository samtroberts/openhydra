// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Opt-in engine autostart (`--engine-autostart`).
//!
//! OpenHydra is BYO-engine: it proxies to an engine the operator already runs and never
//! runs a model itself. The one gap that trips up non-devs is engines whose OpenAI
//! server is a *separate toggle from the app being open* — LM Studio (the app can be
//! running while its `:1234` server is off) — or a daemon that simply isn't up yet
//! (Ollama). For **those two**, and only when `--engine-autostart` is set, this module
//! starts the engine's server before we announce, then waits for it to answer.
//!
//! It deliberately does **not** cover vLLM / llama.cpp / Exo: those need a model or
//! cluster argument OpenHydra can't invent, so "autostart" there would just be running
//! the operator's own launch command — the operator's job.
//!
//! This is the only part of the agent that manages a child process. It's isolated here,
//! feature-gated (`engine-autostart`), and gated again at runtime behind the opt-in flag,
//! so the lean pure-protocol build carries no process-spawning code.

use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::engine_service::SystemService;

/// How long to wait for a just-launched engine to start answering before giving up.
const READY_TIMEOUT: Duration = Duration::from_secs(30);
/// How often to re-probe readiness while waiting.
const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// A recipe for launching one engine's local server.
pub struct LaunchSpec {
    /// Human-facing engine label for logs/errors (e.g. `"LM Studio"`).
    pub label: &'static str,
    /// Candidate executable paths to try, in order; the first that exists and is
    /// executable is launched.
    program_candidates: Vec<PathBuf>,
    /// Arguments passed to the launcher (e.g. `["server", "start"]`).
    args: Vec<&'static str>,
    /// The system service this engine may be installed as ([`crate::engine_service`]): where it is
    /// installed (Linux), OpenHydra never launches the engine itself.
    service: Option<&'static str>,
}

impl LaunchSpec {
    /// The launcher for this engine label, or `None` if OpenHydra has no safe way to start
    /// it unattended (needs a model/cluster arg we can't invent). Keyed by the adapter's
    /// [`engine_name`](crate::adapter::EngineAdapter::engine_name).
    pub fn for_engine(engine_name: &str) -> Option<LaunchSpec> {
        match engine_name {
            "ollama" => Some(Self::ollama()),
            "lm-studio" => Some(Self::lm_studio()),
            _ => None,
        }
    }

    /// `ollama serve` — the daemon is usually already up (macOS app / Linux systemd), in
    /// which case the readiness probe short-circuits and we never spawn it.
    fn ollama() -> Self {
        LaunchSpec {
            label: "Ollama",
            program_candidates: candidate_paths("ollama", &[]),
            args: vec!["serve"],
            // Ollama's Linux installer sets it up as the `ollama` systemd service.
            service: Some(crate::engine_service::OLLAMA_UNIT),
        }
    }

    /// `lms server start` — starts LM Studio's OpenAI server (which may be toggled off even
    /// while the desktop app is open). Returns once the background server is up.
    fn lm_studio() -> Self {
        LaunchSpec {
            label: "LM Studio",
            // The `lms` CLI installs under ~/.lmstudio/bin (also on PATH once bootstrapped).
            program_candidates: candidate_paths("lms", &[".lmstudio/bin", ".cache/lm-studio/bin"]),
            args: vec!["server", "start"],
            service: None,
        }
    }

    /// The system service this engine may be installed as (`ollama` for Ollama), if any.
    pub fn service(&self) -> Option<&'static str> {
        self.service
    }

    /// First candidate that exists and is executable.
    fn resolve_program(&self) -> Option<&Path> {
        self.program_candidates.iter().map(PathBuf::as_path).find(|p| is_executable(p))
    }

    /// Comma-joined candidate list, for the "cannot find launcher" error.
    fn candidates_display(&self) -> String {
        self.program_candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Why [`ensure_running`] couldn't make the engine reachable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartError {
    /// The engine is installed as a system service that is stopped (Linux), so OpenHydra started
    /// nothing: the message says how the person starts the service ([`crate::engine_service`]).
    ServiceStopped(String),
    /// Anything else: no launcher, the launch failed, or it never answered.
    Failed(String),
}

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StartError::ServiceStopped(m) | StartError::Failed(m) => f.write_str(m),
        }
    }
}

impl From<StartError> for String {
    fn from(e: StartError) -> String {
        e.to_string()
    }
}

/// What [`ensure_running`] does, from whether the engine answers and the state of its system
/// service. Only [`StartPlan::Launch`] starts a process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StartPlan {
    /// It answers: nothing to do (never double-start a running daemon).
    AlreadyUp,
    /// It doesn't, and there is no system service for it: launch it, as before.
    Launch,
    /// Its system service runs but doesn't answer yet (it is starting): wait for it, start nothing.
    WaitForService,
    /// Its system service is installed and stopped: start nothing, say how to start the service.
    ServiceStopped,
}

fn start_plan(ready: bool, service: SystemService) -> StartPlan {
    match (ready, service) {
        (true, _) => StartPlan::AlreadyUp,
        (false, SystemService::Absent) => StartPlan::Launch,
        (false, SystemService::Running) => StartPlan::WaitForService,
        (false, SystemService::Stopped) => StartPlan::ServiceStopped,
    }
}

/// Ensure the engine described by `spec` is reachable, launching its server if it isn't.
///
/// `is_ready` probes the engine (the caller backs it with the adapter's `detect_models`, so
/// "ready" == the exact check announce uses: the server answers, model or not). Flow:
///
/// 1. Already answering → no-op (never double-start a running daemon).
/// 2. Installed as a system service (Linux, [`crate::engine_service`]) → never launched by us:
///    a running service is waited for; a stopped one is a [`StartError::ServiceStopped`] that
///    says how to start it (12 Dec 2026: a user-level copy took the service's address).
/// 3. Down → locate the launcher, spawn it detached, poll `is_ready` up to [`READY_TIMEOUT`]. The
///    process is remembered as one this agent started ([`stop_engines_we_started`]).
/// 4. Launcher missing, spawn fails, or it never comes up → a clear, actionable error.
pub fn ensure_running(
    base_url: &str,
    spec: &LaunchSpec,
    is_ready: impl Fn() -> bool,
) -> Result<(), StartError> {
    let service = || spec.service.map_or(SystemService::Absent, crate::engine_service::probe);
    ensure_running_with(base_url, spec, service, is_ready)
}

/// [`ensure_running`] with the system-service check given (asked only when the engine is down).
fn ensure_running_with(
    base_url: &str,
    spec: &LaunchSpec,
    service: impl FnOnce() -> SystemService,
    is_ready: impl Fn() -> bool,
) -> Result<(), StartError> {
    // A check that finds the engine not (yet) listening is expected here: logged at debug level,
    // not as a warning on every poll ([`crate::http::probing`]).
    let is_ready = || crate::http::probing(&is_ready);
    let ready = is_ready();
    let plan = start_plan(ready, if ready { SystemService::Absent } else { service() });
    match plan {
        StartPlan::AlreadyUp => {
            eprintln!("openhydra-agent: {} already reachable at {base_url}", spec.label);
            return Ok(());
        }
        StartPlan::ServiceStopped => {
            let unit = spec.service.unwrap_or_default();
            let m = crate::engine_service::stopped_message(spec.label, unit);
            eprintln!("openhydra-agent: {m}");
            return Err(StartError::ServiceStopped(m));
        }
        StartPlan::WaitForService => {
            eprintln!(
                "openhydra-agent: {} runs as a system service that doesn't answer at {base_url} yet — waiting for it (OpenHydra starts no copy of its own)",
                spec.label,
            );
            return wait_ready(base_url, spec, &is_ready, "its service started");
        }
        StartPlan::Launch => {}
    }

    let program = spec.resolve_program().ok_or_else(|| {
        StartError::Failed(format!(
            "--engine-autostart: cannot find the {} launcher (looked for: {}) — install {0} \
             or start its server yourself",
            spec.label,
            spec.candidates_display(),
        ))
    })?;

    eprintln!(
        "openhydra-agent: {} not reachable at {base_url} — launching `{} {}`",
        spec.label,
        program.display(),
        spec.args.join(" "),
    );
    let child = spawn_detached(program, &spec.args, ends_with_agent(STOP_STARTED_ON_EXIT, on_main_thread()))
        .map_err(|e| StartError::Failed(format!("--engine-autostart: failed to launch {}: {e}", spec.label)))?;
    remember_started(child);
    wait_ready(base_url, spec, &is_ready, "launch")
}

/// Poll `is_ready` every [`POLL_INTERVAL`] for up to [`READY_TIMEOUT`].
fn wait_ready(base_url: &str, spec: &LaunchSpec, is_ready: &impl Fn() -> bool, since: &str) -> Result<(), StartError> {
    let deadline = Instant::now() + READY_TIMEOUT;
    loop {
        std::thread::sleep(POLL_INTERVAL);
        if is_ready() {
            eprintln!("openhydra-agent: {} is up", spec.label);
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(StartError::Failed(format!(
                "--engine-autostart: {} did not become reachable at {base_url} within {}s of \
                 {since} — check its logs, or start it yourself",
                spec.label,
                READY_TIMEOUT.as_secs(),
            )));
        }
    }
}

/// Whether a launched engine is tied to this agent, so that it ends with it however the agent
/// ends, SIGKILL included (12 Dec 2026, Linux runs L6 finding 4: a helper killed with SIGKILL left
/// the `ollama serve` it had started running, holding 127.0.0.1:11434). Only where the agent stops
/// what it started anyway (`stop_on_exit`, Linux), and only for a launch made on the agent's main
/// thread: the kernel sends the parent-death signal when the *thread* that forked ends, and only
/// the main thread lives as long as the process (`provide` runs there).
fn ends_with_agent(stop_on_exit: bool, on_main_thread: bool) -> bool {
    stop_on_exit && on_main_thread
}

/// Whether this is the process's main thread (Linux: its thread id is the process id). Elsewhere
/// false: nothing is tied there.
fn on_main_thread() -> bool {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: gettid takes no arguments and can't fail.
        (unsafe { libc::syscall(libc::SYS_gettid) }) as i64 == i64::from(std::process::id())
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Spawn `program` with `args` detached: no inherited stdio, and (on unix) in its own session so
/// it survives the agent's controlling terminal (SIGHUP) and signals sent to the agent's process
/// group (a Ctrl-C in the agent's terminal).
///
/// `tie` ([`ends_with_agent`], Linux): the engine also gets SIGTERM from the kernel when the agent
/// ends, however it ends (`PR_SET_PDEATHSIG`). The new session doesn't loosen that: the
/// parent-death signal follows the parent, not the session or the terminal, so `setsid` still
/// keeps the engine out of the terminal's and the process group's signals, and the tie still ends
/// it with the agent. A launcher that is a set-user-ID program or has file capabilities loses the
/// tie at exec (the kernel clears it); `ollama` and `lms` are neither. Off Linux `tie` does
/// nothing: macOS and Windows leave the engine running when the agent exits, as before.
fn spawn_detached(program: &Path, args: &[&'static str], tie: bool) -> std::io::Result<Child> {
    let mut cmd = crate::proc::command(program);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        #[cfg(target_os = "linux")]
        let agent = std::process::id();
        #[cfg(not(target_os = "linux"))]
        let _ = tie;
        // SAFETY: setsid(), prctl() and getppid() are async-signal-safe and touch no shared state.
        // A setsid failure is non-fatal (the child still runs, just not fully detached).
        unsafe {
            cmd.pre_exec(move || {
                libc::setsid();
                #[cfg(target_os = "linux")]
                if tie {
                    if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    // The agent ended between the fork and the line above: no signal will come, so
                    // the engine isn't started at all (nobody is left to use or stop it).
                    if libc::getppid() as u32 != agent {
                        return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
                    }
                }
                Ok(())
            });
        }
    }

    cmd.spawn()
}

// ── Engines this agent started (12 Dec 2026) ──
//
// Every process [`ensure_running`] launched, while it runs. Only these are ever stopped: an engine
// that was already running, or that a system service runs, never enters this list.

/// The processes this agent launched that may still run. A reaper takes each out once it has
/// exited (so a quick-exiting launcher, `lms server start`, doesn't linger as a zombie); until then
/// its pid can't be reused, so stopping one never signals another program.
static STARTED: Mutex<Vec<Child>> = Mutex::new(Vec::new());

/// How often the reaper looks at the launched processes.
const REAP_INTERVAL: Duration = Duration::from_millis(500);

/// Whether the agent stops the engines it started when it exits. Linux only (12 Dec 2026): there
/// such a copy took the address of the person's system service and lived on after sharing stopped.
/// macOS and Windows keep the earlier behaviour (it is left running).
pub const STOP_STARTED_ON_EXIT: bool = cfg!(target_os = "linux");

/// How long [`stop_engines_we_started`] waits for what it stopped to exit.
const STOP_WAIT: Duration = Duration::from_millis(1500);

fn started() -> std::sync::MutexGuard<'static, Vec<Child>> {
    STARTED.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn remember_started(child: Child) {
    started().push(child);
    std::thread::spawn(|| loop {
        std::thread::sleep(REAP_INTERVAL);
        let mut list = started();
        list.retain_mut(|c| matches!(c.try_wait(), Ok(None)));
        if list.is_empty() {
            break;
        }
    });
}

/// How many processes this agent launched still run.
pub fn started_still_running() -> usize {
    started().iter_mut().filter_map(|c| c.try_wait().ok()).filter(Option::is_none).count()
}

/// When sharing stops (the agent exits, however it was asked), stop every engine this agent
/// launched itself and that still runs — never one it didn't start. Linux only
/// ([`STOP_STARTED_ON_EXIT`]); elsewhere a no-op. Returns how many were stopped.
pub fn stop_engines_we_started() -> usize {
    if !STOP_STARTED_ON_EXIT {
        return 0;
    }
    stop_started()
}

/// Ask each launched process that still runs to stop (SIGTERM; terminated on Windows), wait up to
/// [`STOP_WAIT`] for them to exit, and forget them. Platform-independent, so it is tested
/// everywhere.
fn stop_started() -> usize {
    let mut list = started();
    let mut stopped = 0;
    for c in list.iter_mut() {
        if matches!(c.try_wait(), Ok(None)) {
            #[cfg(unix)]
            unsafe {
                libc::kill(c.id() as i32, libc::SIGTERM);
            }
            #[cfg(not(unix))]
            let _ = c.kill();
            stopped += 1;
        }
    }
    let until = Instant::now() + STOP_WAIT;
    while Instant::now() < until && list.iter_mut().any(|c| matches!(c.try_wait(), Ok(None))) {
        std::thread::sleep(Duration::from_millis(25));
    }
    list.clear();
    if stopped > 0 {
        let _ = writeln_stderr(&format!("openhydra-agent: stopped {stopped} engine process(es) it had started"));
    }
    stopped
}

/// One line to standard error without the panic `eprintln!` has on a closed pipe (the exit paths
/// run after the app may be gone).
fn writeln_stderr(line: &str) -> std::io::Result<()> {
    use std::io::Write;
    writeln!(std::io::stderr().lock(), "{line}")
}

/// Build the ordered executable-candidate list for `bin`: every directory on `PATH`, then
/// the given `home_subdirs` (relative to `$HOME`/`%USERPROFILE%`) plus `~/.local/bin`, then
/// a few common install dirs (present even under the minimal PATH of a systemd/tmux launch).
fn candidate_paths(bin: &str, home_subdirs: &[&str]) -> Vec<PathBuf> {
    crate::proc::refresh_path();
    let exe = exe_name(bin);
    let mut dirs: Vec<PathBuf> = Vec::new();

    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    if let Some(home) = home_dir() {
        for sub in home_subdirs {
            dirs.push(home.join(sub));
        }
        dirs.push(home.join(".local/bin"));
    }
    dirs.extend(COMMON_BIN_DIRS.iter().map(PathBuf::from));

    join_exe(&dirs, &exe)
}

/// Pure helper (testable without touching the environment): `dir.join(exe)` for each dir,
/// de-duplicated in first-seen order.
fn join_exe(dirs: &[PathBuf], exe: &str) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    dirs.iter()
        .map(|d| d.join(exe))
        .filter(|p| seen.insert(p.clone()))
        .collect()
}

/// `$HOME` (unix) / `%USERPROFILE%` (windows), if set.
fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from)
}

/// Executable file name for `bin` on this OS (`.exe` suffix on Windows).
fn exe_name(bin: &str) -> String {
    #[cfg(windows)]
    {
        format!("{bin}.exe")
    }
    #[cfg(not(windows))]
    {
        bin.to_string()
    }
}

/// Common install dirs to check beyond `PATH` (a systemd/tmux launch often has a minimal one).
#[cfg(unix)]
const COMMON_BIN_DIRS: &[&str] = &["/usr/local/bin", "/usr/bin", "/bin", "/opt/homebrew/bin"];
#[cfg(not(unix))]
const COMMON_BIN_DIRS: &[&str] = &[];

/// Whether `p` is a regular file with an execute bit (unix) / a regular file (elsewhere).
fn is_executable(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(p)
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        p.is_file()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launcher_only_for_startable_engines() {
        assert!(LaunchSpec::for_engine("ollama").is_some());
        assert!(LaunchSpec::for_engine("lm-studio").is_some());
        // Engines needing a model/cluster arg we can't invent have no launcher.
        assert!(LaunchSpec::for_engine("vllm").is_none());
        assert!(LaunchSpec::for_engine("llama.cpp").is_none());
        assert!(LaunchSpec::for_engine("openai").is_none());
        assert!(LaunchSpec::for_engine("something-else").is_none());
    }

    #[test]
    fn launch_commands_are_the_expected_server_subcommands() {
        assert_eq!(LaunchSpec::ollama().args, vec!["serve"]);
        assert_eq!(LaunchSpec::lm_studio().args, vec!["server", "start"]);
    }

    #[test]
    fn lm_studio_candidates_include_the_home_cli_dir() {
        let dirs = vec![PathBuf::from("/home/u/.lmstudio/bin")];
        let joined = join_exe(&dirs, "lms");
        assert_eq!(joined, vec![PathBuf::from("/home/u/.lmstudio/bin/lms")]);
    }

    #[test]
    fn join_exe_dedupes_first_seen() {
        let dirs = vec![
            PathBuf::from("/usr/bin"),
            PathBuf::from("/usr/local/bin"),
            PathBuf::from("/usr/bin"), // duplicate PATH entry
        ];
        let joined = join_exe(&dirs, "ollama");
        assert_eq!(
            joined,
            vec![
                PathBuf::from("/usr/bin/ollama"),
                PathBuf::from("/usr/local/bin/ollama"),
            ]
        );
    }

    #[test]
    fn ready_engine_is_a_noop_even_with_no_launcher() {
        // An already-reachable engine must never trigger a spawn or a launcher lookup, so a
        // spec with no valid program still succeeds when is_ready() is true.
        let spec = LaunchSpec {
            label: "Test",
            program_candidates: vec![PathBuf::from("/nonexistent/nope")],
            args: vec![],
            service: None,
        };
        assert!(ensure_running("http://127.0.0.1:1", &spec, || true).is_ok());
    }

    /// The readiness checks run as probes: an engine not listening yet isn't warned about on each
    /// poll (live test 7 Dec, report D defect 8).
    #[test]
    fn readiness_checks_run_as_probes() {
        let spec = LaunchSpec { label: "Test", program_candidates: vec![], args: vec![], service: None };
        assert!(ensure_running("http://127.0.0.1:1", &spec, crate::http::is_probing).is_ok());
        assert!(!crate::http::is_probing());
    }

    #[test]
    fn missing_launcher_errors_without_spawning() {
        // Down engine + no resolvable launcher → an actionable error, no spawn, no wait.
        let spec = LaunchSpec {
            label: "Test",
            program_candidates: vec![PathBuf::from("/nonexistent/definitely/not/here")],
            args: vec!["serve"],
            service: None,
        };
        let err = ensure_running("http://127.0.0.1:1", &spec, || false).unwrap_err().to_string();
        assert!(err.contains("cannot find the Test launcher"), "got: {err}");
    }

    // ── system service + engines this agent started (12 Dec 2026) ──

    /// The tests that launch a real process or read [`STARTED`] run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A program every system has that runs for about 30 seconds, and its arguments.
    fn long_program() -> (PathBuf, Vec<&'static str>) {
        if cfg!(windows) {
            let windows = std::env::var_os("SystemRoot").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
            (windows.join("System32").join("ping.exe"), vec!["-n", "31", "127.0.0.1"])
        } else {
            (PathBuf::from("/bin/sleep"), vec!["30"])
        }
    }

    /// A launcher that really starts a long-lived process standing in for `ollama serve`.
    fn sleeper(service: Option<&'static str>) -> LaunchSpec {
        let (program, args) = long_program();
        LaunchSpec { label: "Ollama", program_candidates: vec![program], args, service }
    }

    /// Ready on the `n`th check (1 = at once), never before.
    fn ready_on(n: usize) -> impl Fn() -> bool {
        let checks = std::cell::Cell::new(0);
        move || {
            checks.set(checks.get() + 1);
            checks.get() >= n
        }
    }

    #[test]
    fn the_plan_follows_the_engine_and_its_service() {
        use SystemService::*;
        // Answering: nothing to do, whatever the service.
        for s in [Absent, Stopped, Running] {
            assert_eq!(start_plan(true, s), StartPlan::AlreadyUp, "{s:?}");
        }
        assert_eq!(start_plan(false, Absent), StartPlan::Launch);
        assert_eq!(start_plan(false, Running), StartPlan::WaitForService);
        assert_eq!(start_plan(false, Stopped), StartPlan::ServiceStopped);
    }

    /// The Linux confirmation run's case: the service is installed and stopped. Nothing is started
    /// (no second copy on the service's address); the error says how to start the service.
    #[test]
    fn a_stopped_system_service_starts_nothing_and_says_how_to_start_it() {
        let _g = serial();
        let before = started_still_running();
        let spec = sleeper(Some("ollama"));
        let err = ensure_running_with("http://127.0.0.1:1", &spec, || SystemService::Stopped, || false).unwrap_err();
        assert!(matches!(&err, StartError::ServiceStopped(m) if m.contains("sudo systemctl start ollama")), "{err:?}");
        assert_eq!(started_still_running(), before, "nothing may be launched beside a stopped service");
    }

    /// A service that runs but doesn't answer yet is waited for; no copy of our own is launched.
    #[test]
    fn a_running_system_service_is_waited_for_not_launched() {
        let _g = serial();
        let before = started_still_running();
        let spec = sleeper(Some("ollama"));
        assert_eq!(ensure_running_with("http://127.0.0.1:1", &spec, || SystemService::Running, ready_on(2)), Ok(()));
        assert_eq!(started_still_running(), before);
    }

    /// An engine already answering is never asked about its service, never launched, and never
    /// becomes one "we started".
    #[test]
    fn an_engine_already_running_is_not_ours_to_stop() {
        let _g = serial();
        let before = started_still_running();
        let spec = sleeper(Some("ollama"));
        let asked = std::cell::Cell::new(false);
        let service = || {
            asked.set(true);
            SystemService::Stopped
        };
        assert_eq!(ensure_running_with("http://127.0.0.1:1", &spec, service, || true), Ok(()));
        assert!(!asked.get(), "the service isn't checked for an engine that answers");
        assert_eq!(started_still_running(), before);
    }

    /// No service: launched as before, remembered as ours, and stopped when sharing stops.
    #[test]
    fn an_engine_we_launched_is_remembered_and_stopped() {
        let _g = serial();
        let _ = stop_started();
        let spec = sleeper(Some("ollama"));
        assert_eq!(ensure_running_with("http://127.0.0.1:1", &spec, || SystemService::Absent, ready_on(2)), Ok(()));
        assert_eq!(started_still_running(), 1, "the launched process is remembered while it runs");
        let pid = started()[0].id();
        assert_eq!(stop_started(), 1);
        assert_eq!(started_still_running(), 0);
        // The process is really gone (it was reaped by the wait above, so its pid answers no signal).
        #[cfg(unix)]
        assert_ne!(unsafe { libc::kill(pid as i32, 0) }, 0, "pid {pid} still runs");
        // Nothing left: a second stop stops nothing.
        assert_eq!(stop_started(), 0);
    }

    /// Stopping on exit is Linux only: macOS and Windows keep leaving it running.
    #[test]
    fn stopping_on_exit_is_linux_only() {
        let _g = serial();
        assert_eq!(STOP_STARTED_ON_EXIT, cfg!(target_os = "linux"));
        let _ = stop_started();
        let spec = sleeper(None);
        assert_eq!(ensure_running_with("http://127.0.0.1:1", &spec, || SystemService::Absent, ready_on(2)), Ok(()));
        let stopped = stop_engines_we_started();
        if cfg!(target_os = "linux") {
            assert_eq!(stopped, 1);
        } else {
            assert_eq!(stopped, 0);
            assert_eq!(started_still_running(), 1, "left running off Linux");
            assert_eq!(stop_started(), 1);
        }
    }

    /// 12 Dec 2026 (Linux runs L6, finding 4): an engine the agent launched is tied to the agent, so
    /// it ends with it even when the agent is killed (SIGKILL), wherever the agent stops what it
    /// started (Linux), and only when the launch is made on the agent's main thread (the kernel's
    /// parent-death signal follows the thread that forked, not the process).
    #[test]
    fn a_launched_engine_ends_with_the_agent_where_the_agent_stops_it() {
        assert!(ends_with_agent(true, true), "Linux, launched on the main thread");
        assert!(!ends_with_agent(true, false), "launched on another thread: that thread's end would stop it");
        assert!(!ends_with_agent(false, true), "macOS and Windows leave it running, as before");
        assert!(!ends_with_agent(false, false));
    }

    /// On the main thread (the agent's `provide` runs there), the tie is made exactly where the agent
    /// stops what it started.
    #[test]
    fn the_tie_is_made_on_linux_only() {
        // The tests run on threads of their own: never the main one.
        assert!(!on_main_thread());
        assert_eq!(ends_with_agent(STOP_STARTED_ON_EXIT, true), cfg!(target_os = "linux"));
    }

    /// The launch in [`ensure_running`] is tied as [`ends_with_agent`] decides (a source check: what
    /// the tie does can only be seen on Linux).
    #[test]
    fn the_launch_is_tied_as_decided() {
        let src = include_str!("autostart.rs");
        let launch = src.split("let child = spawn_detached(").nth(1).and_then(|r| r.split(')').next()).unwrap_or_default();
        assert_eq!(launch, "program, &spec.args, ends_with_agent(STOP_STARTED_ON_EXIT, on_main_thread(");
    }

    /// A launch tied to the agent still starts the engine (off Linux the tie is no-op).
    #[test]
    fn a_tied_launch_still_runs() {
        let (program, args) = long_program();
        let mut child = spawn_detached(&program, &args, true).expect("spawned");
        std::thread::sleep(Duration::from_millis(200));
        assert!(matches!(child.try_wait(), Ok(None)), "it runs");
        let _ = child.kill();
        let _ = child.wait();
    }

    /// Linux only (can't run on the Mac): the engine gets SIGTERM when what launched it ends, here
    /// the thread that spawned it (the kernel ties the parent-death signal to the forking thread;
    /// in the agent that is the main thread, whose end is the process's).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_tied_engine_is_sent_sigterm_when_its_launcher_ends() {
        use std::os::unix::process::ExitStatusExt;
        let mut child = std::thread::spawn(|| spawn_detached(Path::new("/bin/sleep"), &["30"], true).expect("spawned"))
            .join()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        let status = loop {
            if let Ok(Some(s)) = child.try_wait() {
                break Some(s);
            }
            if Instant::now() >= until {
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(status.and_then(|s| s.signal()), Some(libc::SIGTERM), "{status:?}");
        // Untied (as before): it outlives the thread that launched it.
        let mut child = std::thread::spawn(|| spawn_detached(Path::new("/bin/sleep"), &["30"], false).expect("spawned"))
            .join()
            .unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(matches!(child.try_wait(), Ok(None)), "an untied engine runs on");
        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn ollama_defers_to_its_service_and_lm_studio_has_none() {
        assert_eq!(LaunchSpec::ollama().service, Some("ollama"));
        assert_eq!(LaunchSpec::lm_studio().service, None);
    }
}
