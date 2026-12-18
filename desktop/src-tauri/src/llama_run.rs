//! **Run in llama.cpp** (Models › Discover, contract `discover-contract.md` stage 3b): one
//! `llama-server` the app starts with a checked GGUF file, on the port where OpenHydra looks for
//! llama.cpp.
//!
//! **The app owns it, and it ends with the app.** Ollama and LM Studio, which Engines › Start leaves
//! running, are programs of their own: they have a menu or a command that stops them and other
//! programs use them. This one has no window, holds one model in memory and the port, and nobody but
//! this app knows it runs. So it ends on Stop, on Quit (after sharing has ended), and when the app is
//! killed: on Windows its job ends with the app, elsewhere a small watcher ends it ([`watch`]). A
//! `llama-server` somebody else started is never stopped.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::{Duration, Instant};

use openhydra_agent::adapter::HttpClient;
use serde::Serialize;

use crate::proc::Tree;

/// What to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub program: PathBuf,
    pub file: PathBuf,
    /// The model's name in llama.cpp, so it is known before the model appears.
    pub name: String,
    pub port: u16,
    pub repo: String,
    pub version: String,
}

/// How it is: the page's `engine-run-changed` event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Default)]
pub struct View {
    /// `off` | `starting` | `running` | `finishing` (answers are being given; it stops after them) |
    /// `stopping` | `failed` (it didn't start) | `ended` (it stopped by itself).
    pub state: &'static str,
    pub model: String,
    pub repo: String,
    pub version: String,
    /// `finishing`: the answers it is giving.
    pub answers: u64,
    /// `failed` and `ended`: why.
    pub why: String,
}

impl View {
    fn of(state: &'static str, job: &Job) -> View {
        View { state, model: job.name.clone(), repo: job.repo.clone(), version: job.version.clone(), ..Default::default() }
    }
}

/// A model may take this long to load.
const LOAD_LIMIT: Duration = Duration::from_secs(10 * 60);
const TICK: Duration = Duration::from_millis(200);
/// What it gets to end by itself after Stop; it needs well under a second.
const STOP_GRACE: Duration = Duration::from_secs(3);
const QUIT_GRACE: Duration = Duration::from_secs(1);
/// Its last lines, for saying why it failed. Kept in memory only.
const LINES: usize = 80;

type Said = Arc<Mutex<VecDeque<String>>>;

struct Run {
    id: u64,
    job: Job,
    tree: Tree,
    said: Said,
    ready: bool,
    /// Ends it when the app is gone ([`watch`]).
    #[cfg(unix)]
    watcher: std::process::Child,
    /// The sharing process the watcher was told of last.
    #[cfg(unix)]
    told: u32,
}

impl Run {
    fn end(mut self, grace: Duration) {
        self.tree.stop(grace);
        self.unwatch();
    }
    /// Tell the watcher which sharing process to wait for, when that changed.
    #[cfg(unix)]
    fn tell(&mut self, sharing: u32) {
        if sharing == self.told {
            return;
        }
        use std::io::Write;
        if let Some(to) = self.watcher.stdin.as_mut() {
            let _ = writeln!(to, "{sharing}").and_then(|()| to.flush());
        }
        self.told = sharing;
    }
    fn unwatch(&mut self) {
        #[cfg(unix)]
        {
            let _ = self.watcher.kill();
            let _ = self.watcher.wait();
        }
    }
}

/// A shell that waits until this app is gone, however it went (its end of the pipe then closes), and
/// ends the program group `group`. In a group of its own, so nothing that ends the app's ends it.
/// The lines it is sent are the sharing process's id now (0: none): that one finishes the answers it
/// is giving and then leaves, within 10 seconds, so it is waited for first, at most 12 (Linux run
/// 17 Dec 2026: both were ended at once, and a card holder's answer was cut).
#[cfg(unix)]
fn watch(group: u32) -> std::io::Result<std::process::Child> {
    use std::os::unix::process::CommandExt;
    const WAIT: &str = r#"p=0; while read -r x; do p=$x; done
n=0; while [ "$p" -gt 0 ] && [ $n -lt 120 ] && kill -0 "$p" 2>/dev/null; do sleep 0.1; n=$((n+1)); done
kill -s TERM -- "-$1" && sleep 3 && kill -s KILL -- "-$1""#;
    let mut c = crate::proc::command("/bin/sh");
    c.args(["-c", WAIT, "sh", &group.to_string()]);
    c.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::null()).process_group(0).spawn()
}

#[derive(Default)]
struct Inner {
    run: Option<Run>,
    /// Being stopped, or how the last one went.
    shown: Option<View>,
    ids: u64,
    /// The person doesn't want to wait for answers.
    now: bool,
    quitting: bool,
}

pub struct Keeper {
    inner: Mutex<Inner>,
    /// Held while one is started or takes another's place.
    turn: Mutex<()>,
    emit: Box<dyn Fn(&View) + Send + Sync>,
    /// The sharing process's id now; 0 when none runs.
    #[cfg_attr(not(unix), allow(dead_code))]
    sharing: fn() -> u32,
}

/// What else the app does when a shared model's engine stops.
pub struct Sharing<'a> {
    /// Stop offering this model to others, and wait until that is so. Whether it was offered.
    pub end: &'a dyn Fn(&str) -> bool,
    /// The answers this computer is giving, when the engine can't be asked.
    pub answers: &'a dyn Fn() -> u64,
}

fn client() -> Option<openhydra_agent::ReqwestClient> {
    openhydra_agent::ReqwestClient::with_connect_timeout(Duration::from_secs(1)).ok()
}
fn get(port: u16, path: &str) -> Option<String> {
    openhydra_agent::http::probing(|| client()?.get(&format!("http://127.0.0.1:{port}{path}")).ok())
}
fn json(port: u16, path: &str) -> Option<serde_json::Value> {
    serde_json::from_str(&get(port, path)?).ok()
}

/// Who answers on this computer's `port`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Who {
    Nobody,
    /// A `llama-server`, and the model it serves ("" while it isn't known).
    Llama(String),
    Other,
}

pub fn who(port: u16) -> Who {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    if std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(1)).is_err() {
        return Who::Nobody;
    }
    let Some(props) = json(port, "/props").filter(|p| p.get("model_path").is_some() || p.get("default_generation_settings").is_some()) else {
        return Who::Other;
    };
    let listed = json(port, "/v1/models").and_then(|m| m["data"][0]["id"].as_str().map(str::to_string));
    let name = listed.or_else(|| props["model_path"].as_str().map(str::to_string)).unwrap_or_default();
    Who::Llama(openhydra_agent::adapter::normalize_engine_ref(&name))
}

/// The answers it is giving now; `None` when this version doesn't say.
fn answers(port: u16) -> Option<u64> {
    let slots = json(port, "/slots")?;
    Some(slots.as_array()?.iter().filter(|s| s["is_processing"].as_bool() == Some(true)).count() as u64)
}

/// Its arguments, each by itself.
fn args(job: &Job) -> Vec<std::ffi::OsString> {
    let port = job.port.to_string();
    vec!["-m".into(), job.file.clone().into(), "--host".into(), "127.0.0.1".into(), "--port".into(), port.into(), "--alias".into(), job.name.clone().into()]
}

/// Keep reading what it says (else it would wait for a full pipe), and remember the last lines.
fn listen(from: impl Read + Send + 'static, said: &Said) {
    let said = Arc::clone(said);
    std::thread::spawn(move || {
        let mut r = BufReader::new(from);
        let mut line = Vec::new();
        while r.by_ref().take(64 * 1024).read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
            let mut s = said.lock().unwrap_or_else(|e| e.into_inner());
            if s.len() == LINES {
                s.pop_front();
            }
            s.push_back(String::from_utf8_lossy(&line).trim().chars().take(500).collect());
            line.clear();
        }
    });
}

/// Why it stopped, in plain words, from its last lines and how it ended.
fn why(job: &Job, said: &[String], ended: Option<ExitStatus>, ready: bool) -> String {
    let all = said.join("\n").to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| all.contains(w));
    if has(&["couldn't bind", "address already in use"]) {
        return format!("Port {}, where OpenHydra looks for llama.cpp, is taken by another program.", job.port);
    }
    if has(&["out of memory", "failed to allocate", "unable to allocate", "cannot allocate", "insufficient memory", "outofmemory", "out of device memory"]) {
        return "This computer doesn't have enough free memory for this model. Close other apps, or use a smaller version.".into();
    }
    if has(&["unknown model architecture", "unknown pre-tokenizer"]) {
        return "This version of llama.cpp doesn't know this kind of model. Update llama.cpp, then try again.".into();
    }
    // STATUS_DLL_NOT_FOUND.
    if ended.and_then(|e| e.code()) == Some(0xC000_0135_u32 as i32) {
        return "llama.cpp couldn't start: a file it needs is missing. Install llama.cpp again.".into();
    }
    // Ended from outside (Unix: by a signal; Windows: an exception's code), with nothing said.
    if ended.is_some_and(|e| e.code().is_none_or(|c| c < 0)) {
        return format!("llama.cpp was ended {}, and didn't say why. It may not have had enough memory.", if ready { "while it ran" } else { "while it loaded the model" });
    }
    if has(&["invalid magic", "failed to load model", "error loading model"]) {
        return "llama.cpp couldn't load this model file.".into();
    }
    if ready { "llama.cpp stopped by itself.".into() } else { "llama.cpp stopped before the model was loaded.".into() }
}

impl Keeper {
    pub fn new(emit: Box<dyn Fn(&View) + Send + Sync>, sharing: fn() -> u32) -> Self {
        Keeper { inner: Mutex::default(), turn: Mutex::default(), emit, sharing }
    }

    fn inner(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn show(&self, v: View) {
        self.inner().shown = Some(v.clone());
        (self.emit)(&v);
    }

    pub fn view(&self) -> View {
        let i = self.inner();
        match (&i.shown, &i.run) {
            (Some(v), _) => v.clone(),
            (None, Some(r)) => View::of(if r.ready { "running" } else { "starting" }, &r.job),
            (None, None) => View { state: "off", ..Default::default() },
        }
    }

    /// What the app runs now, if anything.
    pub fn job(&self) -> Option<Job> {
        self.inner().run.as_ref().map(|r| r.job.clone())
    }

    /// The right to start one; `None` while another start is under way.
    pub fn turn(&self) -> Option<MutexGuard<'_, ()>> {
        match self.turn.try_lock() {
            Ok(g) => Some(g),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// Start `job` and wait until it answers with the model loaded. Only when none runs. The error is
    /// what to tell the person; "" when it was stopped meanwhile.
    pub fn start(self: &Arc<Self>, job: Job) -> Result<(), String> {
        let id = match self.spawn(&job) {
            Ok(id) => id,
            Err(e) => {
                // Not over the one that runs.
                if !e.is_empty() && self.job().is_none() {
                    self.show(View { why: e.clone(), ..View::of("failed", &job) });
                }
                return Err(e);
            }
        };
        (self.emit)(&self.view());
        let until = Instant::now() + LOAD_LIMIT;
        loop {
            std::thread::sleep(TICK);
            if let Some(why) = self.ended(id) {
                return Err(why);
            }
            // The model it has is the one it was given: not another server that took the port.
            let loaded = get(job.port, "/health").is_some() && json(job.port, "/props").is_some_and(|p| same_file(p["model_path"].as_str(), &job.file));
            if loaded {
                let mut i = self.inner();
                let Some(r) = i.run.as_mut().filter(|r| r.id == id) else { return Err(String::new()) };
                r.ready = true;
                drop(i);
                (self.emit)(&View::of("running", &job));
                let me = Arc::clone(self);
                std::thread::spawn(move || while me.ended(id).is_none() { std::thread::sleep(TICK) });
                return Ok(());
            }
            if Instant::now() >= until {
                let run = self.inner().run.take_if(|r| r.id == id);
                if let Some(r) = run {
                    r.end(STOP_GRACE);
                }
                let why = format!("llama.cpp didn't load the model within {} minutes, so it was stopped.", LOAD_LIMIT.as_secs() / 60);
                self.show(View { why: why.clone(), ..View::of("failed", &job) });
                return Err(why);
            }
        }
    }

    fn spawn(&self, job: &Job) -> Result<u64, String> {
        let mut cmd = crate::proc::command(&job.program);
        cmd.args(args(job)).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        // Only what the app asks for: the person's own settings could open it to the network or give
        // it a key the app doesn't know.
        for (k, _) in std::env::vars_os().filter(|(k, _)| k.to_string_lossy().to_ascii_uppercase().starts_with("LLAMA_")) {
            cmd.env_remove(k);
        }
        // By itself it lets any web page open in a browser here use it and read its answers. A
        // setting, not an argument: a version that doesn't know it goes on as before.
        cmd.env("LLAMA_ARG_CORS_ORIGINS", "localhost");
        // Under the lock, so a Quit can't fall between its look and the start.
        let mut i = self.inner();
        if i.quitting {
            return Err(String::new());
        }
        if i.run.is_some() {
            return Err("llama.cpp is running already.".into());
        }
        let cannot = |e: std::io::Error| format!("llama.cpp couldn't be started: {e}.");
        let mut tree = Tree::spawn_watched(&mut cmd).map_err(cannot)?;
        let said = Said::default();
        if let Some(o) = tree.child().stdout.take() {
            listen(o, &said);
        }
        if let Some(e) = tree.child().stderr.take() {
            listen(e, &said);
        }
        // Without its watcher it isn't run (the group ends with `tree`).
        #[cfg(unix)]
        let watcher = watch(tree.id()).map_err(cannot)?;
        i.ids += 1;
        i.now = false;
        i.shown = None;
        let id = i.ids;
        i.run = Some(Run {
            id,
            job: job.clone(),
            tree,
            said,
            ready: false,
            #[cfg(unix)]
            watcher,
            #[cfg(unix)]
            told: 0,
        });
        Ok(id)
    }

    /// Whether the run `id` is over: `Some("")` when it was stopped, `Some(why)` when it ended by
    /// itself, which is then shown.
    fn ended(&self, id: u64) -> Option<String> {
        let mut i = self.inner();
        let Some(r) = i.run.as_mut().filter(|r| r.id == id) else { return Some(String::new()) };
        #[cfg(unix)]
        r.tell((self.sharing)());
        let status = r.tree.try_wait().ok().flatten()?;
        let mut r = i.run.take()?;
        drop(i);
        r.unwatch();
        // Its last words may still be on their way.
        std::thread::sleep(Duration::from_millis(100));
        let said: Vec<String> = r.said.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
        let why = why(&r.job, &said, Some(status), r.ready);
        self.show(View { why: why.clone(), ..View::of(if r.ready { "ended" } else { "failed" }, &r.job) });
        Some(why)
    }

    /// Stop the one the app started, in order: it is no longer offered to others, the answers it is
    /// giving are finished (`now`, or another call with it, doesn't wait), then the program ends.
    /// Nothing when none runs.
    pub fn stop(&self, sharing: &Sharing, now: bool) {
        let (id, job, ready) = {
            let mut i = self.inner();
            i.now |= now;
            let Some(r) = &i.run else {
                // How the last one went has been seen.
                i.shown = None;
                return;
            };
            let what = (r.id, r.job.clone(), r.ready);
            if i.shown.is_some() {
                // Another call is stopping it, and sees `now`.
                return;
            }
            i.shown = Some(View::of("stopping", &what.1));
            what
        };
        (self.emit)(&self.view());
        if ready && (sharing.end)(&job.name) {
            loop {
                let n = answers(job.port).unwrap_or_else(|| (sharing.answers)());
                let i = self.inner();
                if n == 0 || i.now || i.run.as_ref().is_none_or(|r| r.id != id) {
                    break;
                }
                drop(i);
                if self.view().answers != n {
                    self.show(View { answers: n, ..View::of("finishing", &job) });
                }
                std::thread::sleep(TICK);
            }
        }
        let run = self.inner().run.take_if(|r| r.id == id);
        if let Some(r) = run {
            if self.view().state != "stopping" {
                self.show(View::of("stopping", &job));
            }
            r.end(STOP_GRACE);
        }
        self.inner().shown = None;
        (self.emit)(&self.view());
    }

    /// The app quits (its sharing has ended): end it, and start nothing after this.
    pub fn quit(&self) {
        let run = {
            let mut i = self.inner();
            i.quitting = true;
            i.now = true;
            i.run.take()
        };
        if let Some(r) = run {
            r.end(QUIT_GRACE);
        }
    }
}

fn same_file(said: Option<&str>, file: &Path) -> bool {
    said.map(Path::new).is_some_and(|p| p == file || std::fs::canonicalize(p).is_ok_and(|a| std::fs::canonicalize(file).is_ok_and(|b| a == b)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn its_arguments_are_a_list_and_names_stay_names() {
        let job = Job { program: "llama-server".into(), file: "/x y/--port 1.gguf".into(), name: "m-Q4_K_M".into(), port: 18000, repo: "a/b".into(), version: "Q4_K_M".into() };
        assert_eq!(args(&job), ["-m", "/x y/--port 1.gguf", "--host", "127.0.0.1", "--port", "18000", "--alias", "m-Q4_K_M"]);
    }

    /// The lines are llama.cpp's own (b10210, 17 Dec 2026), and the ways its backends say "no memory".
    #[test]
    fn why_it_failed_in_plain_words() {
        let job = Job { program: "".into(), file: "/Users/me/m.gguf".into(), name: "m".into(), port: 8080, repo: "a/b".into(), version: "v".into() };
        let said = |l: &str, ready| why(&job, &[l.to_string()], None, ready);
        for (line, words) in [
            ("0.00.104.802 E srv         start: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080", "Port 8080, where OpenHydra looks for llama.cpp, is taken by another program."),
            ("ggml_metal_buffer: error: failed to allocate buffer, size = 9000 MiB", "This computer doesn't have enough free memory for this model. Close other apps, or use a smaller version."),
            ("error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", "This computer doesn't have enough free memory for this model. Close other apps, or use a smaller version."),
            ("E llama_model_load: error loading model: error loading model architecture: unknown model architecture: 'new'", "This version of llama.cpp doesn't know this kind of model. Update llama.cpp, then try again."),
            ("E gguf_init_from_reader: invalid magic characters: 'hell', expected 'GGUF'", "llama.cpp couldn't load this model file."),
            // Said with any failure to load: not a word about memory is taken from it.
            ("E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model", "llama.cpp couldn't load this model file."),
            ("error: invalid argument: --nope", "llama.cpp stopped before the model was loaded."),
        ] {
            assert_eq!(said(line, false), words);
            assert!(!said(line, false).contains("/Users"));
        }
        assert_eq!(said("all is well", true), "llama.cpp stopped by itself.");
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            let killed = Some(ExitStatus::from_raw(9));
            assert_eq!(why(&job, &[], killed, false), "llama.cpp was ended while it loaded the model, and didn't say why. It may not have had enough memory.");
            assert!(why(&job, &[], killed, true).starts_with("llama.cpp was ended while it ran"));
            assert_eq!(why(&job, &[], Some(ExitStatus::from_raw(0)), true), "llama.cpp stopped by itself.");
        }
    }

    #[cfg(unix)]
    mod with_a_stand_in {
        use super::super::*;
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// The stand-in for `llama-server`: this test program again, started by a script as the app
        /// starts the real one. Binds first and loads (0.3 s) after, like the real one; `slots` in its
        /// folder holds how many answers it is giving. Not a test: without its variable it does nothing.
        #[test]
        #[ignore = "the stand-in the other tests start"]
        fn stand_in_server() {
            let Ok(given) = std::env::var("OH_STAND_IN") else { return };
            let given: Vec<&str> = given.split('|').collect();
            let after = |k: &str| given[given.iter().position(|a| *a == k).unwrap() + 1].to_string();
            let Ok(l) = TcpListener::bind(format!("{}:{}", after("--host"), after("--port"))) else {
                eprintln!("0.00.104.802 E srv         start: couldn't bind HTTP server socket, hostname: 127.0.0.1");
                std::process::exit(1);
            };
            // However the test that started it ended.
            std::thread::spawn(|| {
                std::thread::sleep(Duration::from_secs(60));
                std::process::exit(0);
            });
            let began = Instant::now();
            let slots = std::env::var("OH_DIR").unwrap() + "/slots";
            for c in l.incoming().flatten() {
                let mut c = c;
                let mut head = [0u8; 1024];
                let n = c.read(&mut head).unwrap_or(0);
                let path = String::from_utf8_lossy(&head[..n]).split(' ').nth(1).unwrap_or("").to_string();
                let loaded = began.elapsed() > Duration::from_millis(300);
                let busy: usize = std::fs::read_to_string(&slots).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
                let (status, body) = match path.as_str() {
                    "/health" if loaded => (200, serde_json::json!({ "status": "ok" })),
                    _ if !loaded => (503, serde_json::json!({ "error": { "message": "Loading model" } })),
                    "/props" => (200, serde_json::json!({ "model_path": after("-m"), "default_generation_settings": {} })),
                    "/v1/models" => (200, serde_json::json!({ "data": [{ "id": after("--alias") }] })),
                    "/slots" => (200, (0..2).map(|i| serde_json::json!({ "id": i, "is_processing": i < busy })).collect()),
                    _ => (404, serde_json::json!({})),
                };
                let body = body.to_string();
                let _ = write!(c, "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        }

        struct Rig {
            dir: tempfile::TempDir,
            k: Arc<Keeper>,
            seen: Arc<Mutex<Vec<View>>>,
            port: u16,
        }
        /// A failing test leaves nothing running.
        impl Drop for Rig {
            fn drop(&mut self) {
                self.k.quit();
            }
        }

        /// A check that fails while another thread waits for a stop: ends the wait, so the test fails
        /// instead of hanging.
        struct Unhang<'a>(&'a Keeper);
        impl Drop for Unhang<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.quit();
                }
            }
        }

        fn free_port() -> u16 {
            TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
        }

        /// The script that stands for the program: `does` first, then the server.
        fn program(dir: &Path, does: &str) -> PathBuf {
            let me = std::env::current_exe().unwrap();
            let p = dir.join("llama-server");
            let text = format!(
                "#!/bin/sh\nenv > '{d}/env'\necho $$ > '{d}/pid'\n{does}\nIFS='|'\nOH_DIR='{d}' OH_STAND_IN=\"$*\" exec '{}' --ignored --exact llama_run::tests::with_a_stand_in::stand_in_server --nocapture\n",
                me.display(),
                d = dir.display()
            );
            std::fs::write(&p, text).unwrap();
            std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            p
        }

        fn rig(does: &str) -> Rig {
            let dir = tempfile::tempdir().unwrap();
            program(dir.path(), does);
            for m in ["a.gguf", "b.gguf"] {
                std::fs::write(dir.path().join(m), m).unwrap();
            }
            let seen: Arc<Mutex<Vec<View>>> = Arc::default();
            let s = Arc::clone(&seen);
            Rig { dir, k: Arc::new(Keeper::new(Box::new(move |v| s.lock().unwrap().push(v.clone())), || 0)), seen, port: free_port() }
        }

        impl Rig {
            fn job(&self, m: &str) -> Job {
                Job { program: self.dir.path().join("llama-server"), file: self.dir.path().join(format!("{m}.gguf")), name: m.into(), port: self.port, repo: "o/r".into(), version: m.into() }
            }
            fn pid(&self) -> i32 {
                std::fs::read_to_string(self.dir.path().join("pid")).unwrap().trim().parse().unwrap()
            }
            fn states(&self) -> Vec<&'static str> {
                self.seen.lock().unwrap().iter().map(|v| v.state).collect()
            }
            fn busy(&self, n: usize) {
                std::fs::write(self.dir.path().join("slots"), n.to_string()).unwrap();
            }
        }
        fn gone(pid: i32) -> bool {
            within(30, || unsafe { libc::kill(pid, 0) } != 0)
        }
        fn within(secs: u64, f: impl Fn() -> bool) -> bool {
            let until = Instant::now() + Duration::from_secs(secs);
            while Instant::now() < until {
                if f() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            false
        }
        const NOT_SHARED: Sharing = Sharing { end: &|_| false, answers: &|| 0 };

        #[test]
        fn it_is_running_once_the_model_is_loaded_and_stop_frees_the_port() {
            let r = rig("");
            assert_eq!((r.k.view().state, who(r.port)), ("off", Who::Nobody));
            r.k.start(r.job("a")).unwrap();
            assert_eq!(r.k.view(), View { state: "running", model: "a".into(), repo: "o/r".into(), version: "a".into(), ..Default::default() });
            assert_eq!(who(r.port), Who::Llama("a".into()));
            assert!(r.k.start(r.job("b")).unwrap_err().contains("running already"), "never two");
            let pid = r.pid();
            r.k.stop(&NOT_SHARED, false);
            assert!(gone(pid) && who(r.port) == Who::Nobody);
            assert_eq!(r.states(), ["starting", "running", "stopping", "off"]);
            // And again.
            r.k.start(r.job("b")).unwrap();
            assert_eq!(who(r.port), Who::Llama("b".into()));
        }

        /// Started with the app's own choices only: closed to web pages, none of the person's settings.
        #[test]
        fn web_pages_and_the_persons_settings_are_kept_out() {
            // Only this test looks at this variable.
            unsafe { std::env::set_var("LLAMA_ARG_TEST_ONLY", "1") };
            let r = rig("");
            r.k.start(r.job("a")).unwrap();
            let env = std::fs::read_to_string(r.dir.path().join("env")).unwrap();
            let ours: Vec<&str> = env.lines().filter(|l| l.starts_with("LLAMA_")).collect();
            assert_eq!(ours, ["LLAMA_ARG_CORS_ORIGINS=localhost"]);
        }

        #[test]
        fn one_that_dies_at_the_start_says_why_and_can_be_tried_again() {
            let r = rig("echo \"error: failed to allocate buffer for '/Users/me/x'\" >&2; exit 1");
            let t = Instant::now();
            let why = r.k.start(r.job("a")).unwrap_err();
            assert_eq!(why, "This computer doesn't have enough free memory for this model. Close other apps, or use a smaller version.");
            assert!(t.elapsed() < Duration::from_secs(5));
            assert_eq!((r.k.view().state, r.k.view().why), ("failed", why));
            assert!(r.k.job().is_none());
            program(r.dir.path(), "");
            r.k.start(r.job("a")).unwrap();
            assert_eq!(r.k.view().state, "running");
            // Not there at all.
            let r = rig("");
            let why = r.k.start(Job { program: "/nowhere/llama-server".into(), ..r.job("a") }).unwrap_err();
            assert!(why.starts_with("llama.cpp couldn't be started:"), "{why}");
        }

        #[test]
        fn a_port_taken_by_something_else_is_told_apart() {
            let r = rig("");
            let l = TcpListener::bind(("127.0.0.1", r.port)).unwrap();
            std::thread::spawn(move || {
                for c in l.incoming().flatten() {
                    let mut c = c;
                    let _ = c.read(&mut [0u8; 512]);
                    let _ = c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi");
                }
            });
            assert_eq!(who(r.port), Who::Other);
            // Taken between the look and the start: its own words say so, and it isn't taken for ours.
            let why = r.k.start(r.job("a")).unwrap_err();
            assert_eq!(why, format!("Port {}, where OpenHydra looks for llama.cpp, is taken by another program.", r.port));
        }

        #[test]
        fn one_that_stops_by_itself_is_said_and_forgotten() {
            let r = rig("");
            r.k.start(r.job("a")).unwrap();
            unsafe { libc::kill(r.pid(), libc::SIGKILL) };
            assert!(within(30, || r.k.view().state == "ended"), "{:?}", r.k.view());
            assert!(r.k.view().why.starts_with("llama.cpp was ended while it ran"));
            assert!(r.k.job().is_none());
            r.k.stop(&NOT_SHARED, false);
            assert_eq!(r.k.view().state, "off", "seen");
        }

        #[test]
        fn stopping_while_it_loads_ends_the_start() {
            let r = rig("sleep 30");
            let got = std::thread::scope(|s| {
                let _unhang = Unhang(&r.k);
                let start = s.spawn(|| r.k.start(r.job("a")));
                assert!(within(30, || r.k.view().state == "starting" && r.dir.path().join("pid").exists()));
                r.k.stop(&Sharing { end: &|_| panic!("not offered before it runs"), answers: &|| 9 }, false);
                start.join().unwrap()
            });
            assert_eq!(got, Err(String::new()));
            assert!(gone(r.pid()) && r.k.view().state == "off");
        }

        /// The model stops being offered first, then the answers under way are finished, then the
        /// program ends.
        #[test]
        fn a_shared_model_is_stopped_in_order() {
            let r = rig("");
            r.k.start(r.job("a")).unwrap();
            r.busy(1);
            let (pid, ended) = (r.pid(), AtomicUsize::new(0));
            let end = |m: &str| {
                assert_eq!((m, who(r.port)), ("a", Who::Llama("a".into())), "its engine still answers");
                ended.fetch_add(1, Ordering::SeqCst);
                true
            };
            std::thread::scope(|s| {
                let _unhang = Unhang(&r.k);
                let stop = s.spawn(|| r.k.stop(&Sharing { end: &end, answers: &|| 0 }, false));
                assert!(within(30, || r.k.view().state == "finishing"));
                assert_eq!((r.k.view().answers, ended.load(Ordering::SeqCst)), (1, 1));
                std::thread::sleep(Duration::from_millis(600));
                assert!(!stop.is_finished() && unsafe { libc::kill(pid, 0) } == 0, "the answer is being given");
                // A second press of Stop waits as the first does.
                r.k.stop(&Sharing { end: &|_| panic!("ended already"), answers: &|| 0 }, false);
                assert!(!stop.is_finished());
                r.busy(0);
                stop.join().unwrap();
            });
            assert!(gone(pid) && r.k.view().state == "off");

            // "Stop now" doesn't wait for the answer.
            r.k.start(r.job("a")).unwrap();
            r.busy(1);
            std::thread::scope(|s| {
                let _unhang = Unhang(&r.k);
                let stop = s.spawn(|| r.k.stop(&Sharing { end: &|_| true, answers: &|| 0 }, false));
                assert!(within(30, || r.k.view().state == "finishing"));
                r.k.stop(&NOT_SHARED, true);
                assert!(within(30, || stop.is_finished()));
            });
            assert!(gone(r.pid()));
            // Nobody else's: the person's own chat doesn't keep it.
            r.k.start(r.job("a")).unwrap();
            let t = Instant::now();
            r.k.stop(&NOT_SHARED, false);
            assert!(t.elapsed() < Duration::from_secs(15) && gone(r.pid()));
        }

        #[test]
        fn quitting_ends_it_and_starts_nothing_more() {
            // One that doesn't react to being asked.
            let r = rig("trap '' INT TERM");
            r.k.start(r.job("a")).unwrap();
            let t = Instant::now();
            r.k.quit();
            assert!(t.elapsed() < Duration::from_secs(2));
            assert!(gone(r.pid()) && who(r.port) == Who::Nobody);
            assert_eq!(r.k.start(r.job("a")), Err(String::new()));
            assert_eq!(who(r.port), Who::Nobody);
        }

        /// The app, for the next test: runs one and stays.
        #[test]
        #[ignore = "the stand-in the other tests start"]
        fn stand_in_app() {
            let Ok(dir) = std::env::var("OH_APP") else { return };
            let dir = PathBuf::from(dir);
            let port = std::env::var("OH_PORT").unwrap().parse().unwrap();
            let k = Arc::new(Keeper::new(Box::new(|_| {}), || std::env::var("OH_SHARING").ok().and_then(|p| p.parse().ok()).unwrap_or(0)));
            k.start(Job { program: dir.join("llama-server"), file: dir.join("a.gguf"), name: "a".into(), port, repo: "o/r".into(), version: "a".into() }).unwrap();
            std::fs::write(dir.join("ready"), "").unwrap();
            std::thread::sleep(Duration::from_secs(60));
        }

        /// The app as a program of its own, running one; `sharing` is the sharing process's id.
        fn app(r: &Rig, sharing: u32) -> std::process::Child {
            let mut app = crate::proc::command(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "llama_run::tests::with_a_stand_in::stand_in_app"])
                .env("OH_APP", r.dir.path())
                .env("OH_PORT", r.port.to_string())
                .env("OH_SHARING", sharing.to_string())
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            let ready = within(60, || r.dir.path().join("ready").exists());
            let answered = who(r.port);
            if !ready || answered != Who::Llama("a".into()) {
                let _ = app.kill();
                let _ = app.wait();
                panic!("{ready} {answered:?}");
            }
            app
        }

        /// Killed with SIGKILL, the app can do nothing: what it started ends all the same, and the port
        /// is free.
        #[test]
        fn when_the_app_is_killed_nothing_is_left_holding_the_port() {
            let r = rig("");
            let mut app = app(&r, 0);
            let _ = app.kill();
            let _ = app.wait();
            assert!(gone(r.pid()), "left running");
            assert_eq!(who(r.port), Who::Nobody);
        }

        /// The sharing process finishes its answers after the app is gone (killed, or ended by the
        /// system): the engine that writes them waits for it, and then ends.
        #[test]
        fn when_the_app_goes_answers_being_given_are_finished_first() {
            let r = rig("");
            // Somebody else's child, so it is really gone once it ends.
            let out = crate::proc::command("sh").args(["-c", "sh -c 'while [ ! -e \"$0/done\" ]; do sleep 0.05; done' \"$0\" >/dev/null 2>&1 & echo $!"]).arg(r.dir.path()).output().unwrap();
            let sharing: u32 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
            let mut app = app(&r, sharing);
            std::thread::sleep(Duration::from_millis(500));
            let _ = app.kill();
            let _ = app.wait();
            std::thread::sleep(Duration::from_secs(1));
            let still = who(r.port);
            std::fs::write(r.dir.path().join("done"), "").unwrap();
            assert_eq!(still, Who::Llama("a".into()), "an answer was cut");
            assert!(gone(r.pid()), "left running");
        }
    }

    /// The real one, by hand: `OH_LIVE_HUB` (a Hugging Face cache folder holding
    /// `Qwen/Qwen2.5-0.5B-Instruct-GGUF` Q4_K_M), `OH_LIVE_PORT`, `OH_LIVE_LLAMA`. Asks Hugging Face for
    /// that repository's file list and fingerprints. Set `HOME` to a scratch folder.
    #[cfg(unix)]
    #[test]
    #[ignore = "needs a real llama-server and a model"]
    fn live_llama_server() {
        let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k}"));
        let port: u16 = var("OH_LIVE_PORT").parse().unwrap();
        assert!(![8080, 11434, 1234].contains(&port) && who(port) == Who::Nobody);
        let t0 = Instant::now();
        let say = move |w: &str| eprintln!("{:6.2}s {w}", t0.elapsed().as_secs_f64());
        let k = Arc::new(Keeper::new(Box::new(move |v| say(&format!("{} {} {}", v.state, v.answers, v.why))), || 0));
        struct End(Arc<Keeper>);
        impl Drop for End {
            fn drop(&mut self) {
                self.0.quit();
            }
        }
        let _end = End(Arc::clone(&k));
        let job = |file: &str, name: &str| Job { program: var("OH_LIVE_LLAMA").into(), file: file.into(), name: name.into(), port, repo: "o/r".into(), version: "v".into() };
        // From Discover to the file and its name, as the command does it.
        const REPO: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
        use openhydra_agent::{discover, pirateface, weights_check};
        let hub = PathBuf::from(var("OH_LIVE_HUB"));
        let finder = || discover::Discover::new(Arc::new(weights_check::https_transport), Arc::new(pirateface::https_transport), Box::new(|| true)).with_cache(hub.clone());
        let d = finder();
        let v = d.model(REPO, true, false).versions.into_iter().find(|v| v.id == "Q4_K_M").unwrap();
        let snap = std::fs::read_dir(hub.join("models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots")).unwrap().flatten().next().unwrap().path();
        let checked = d.check_files(REPO, "Q4_K_M", &[snap.join("qwen2.5-0.5b-instruct-q4_k_m.gguf")], &mut |_, _| {}, &Default::default());
        say(&format!("here before: {}; checked: {:?}", v.here, checked.state));
        // The next run of the app knows it without reading it.
        let next = finder();
        let v = next.model(REPO, true, false).versions.into_iter().find(|v| v.id == "Q4_K_M").unwrap();
        let file = v.llama_file(&next.verified(REPO, "Q4_K_M").unwrap()).unwrap();
        let (gguf, name) = (file.to_str().unwrap().to_string(), v.llama_name(REPO).unwrap());
        say(&format!("here in the next run: {}; name {name}; source {:?}", v.here, weights_check::locate_path(&file, None).source));
        k.start(job(&gguf, &name)).unwrap();
        say(&format!("who: {:?}", who(port)));
        // As the app sees it.
        use openhydra_agent::EngineAdapter;
        let a = openhydra_agent::LlamaCppAdapter::new(format!("http://127.0.0.1:{port}"), client().unwrap());
        say(&format!("{:?}", a.detect_models().unwrap().iter().map(|m| (&m.engine_ref, &m.canonical_id)).collect::<Vec<_>>()));
        let ask = |max: u32| serde_json::json!({ "model": name, "max_tokens": max, "messages": [{ "role": "user", "content": "What is the capital of France? One word." }] }).to_string();
        let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
        let answer: serde_json::Value = serde_json::from_str(&client().unwrap().post_json(&url, &ask(16)).unwrap()).unwrap();
        say(&format!("answer: {}", answer["choices"][0]["message"]["content"]));
        // A web page of another site isn't let in.
        let cors = crate::proc::command("curl").args(["-si", "-H", "Origin: https://evil.example", &format!("http://127.0.0.1:{port}/v1/models")]).output().unwrap();
        say(&format!("allow-origin: {:?}", String::from_utf8_lossy(&cors.stdout).lines().filter(|l| l.to_lowercase().starts_with("access-control-allow-origin")).collect::<Vec<_>>()));
        // Another while it runs.
        say(&format!("another: {:?}", k.start(job(&gguf, "x"))));
        // Stopped in the middle of a long answer to somebody.
        let long = serde_json::json!({ "model": name, "max_tokens": 400, "ignore_eos": true, "messages": [{ "role": "user", "content": "Count up from one." }] }).to_string();
        let u = url.clone();
        let reader = std::thread::spawn(move || client().unwrap().post_json(&u, &long).map(|b| serde_json::from_str::<serde_json::Value>(&b).unwrap()["usage"]["completion_tokens"].clone()));
        std::thread::sleep(Duration::from_millis(500));
        say(&format!("giving {:?}", answers(port)));
        k.stop(&Sharing { end: &|_| true, answers: &|| 0 }, false);
        say(&format!("the long answer: {:?}; who: {:?}", reader.join().unwrap(), who(port)));
        // Not a model.
        let bad = std::env::temp_dir().join(format!("oh-bad-{}.gguf", std::process::id()));
        std::fs::write(&bad, "hello").unwrap();
        say(&format!("not a model: {:?}", k.start(job(bad.to_str().unwrap(), "bad"))));
        let _ = std::fs::remove_file(bad);
        k.start(job(&gguf, &name)).unwrap();
        let t = Instant::now();
        k.quit();
        say(&format!("quit in {:?}; who: {:?}", t.elapsed(), who(port)));
    }
}
