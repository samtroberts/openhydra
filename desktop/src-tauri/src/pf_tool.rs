//! Models › Discover: downloading a model in the app, by running Pirate Face's own command-line tool
//! (`pf`, PyPI `pirateface`, MIT, github.com/pirateface/pirateface_cli) at one exact version (contract
//! `docs/plans-2026-12-11/discover-contract.md`, stage 2).
//!
//! * [`set_up`]: once, on a click. Everything goes into one folder of OpenHydra's own
//!   (`~/.openhydra/pirate-face`): a Python of its own, and the tool with what it needs, each file
//!   checked against the SHA-256 in `data/pf-lock.txt`. The person's own Python isn't touched.
//!   `uv` does the work: the person's, when it is new enough, else a pinned release checked against
//!   [`UV_FILES`] before it runs. It is ready only once the tool has answered with its version.
//! * [`Downloads`]: one at a time, the others wait. The tool gets the repository and the files of one
//!   version as arguments, never through a shell, and saves to the Hugging Face cache. Cancelling,
//!   quitting and switching to a private deployment end it with everything it started
//!   ([`crate::proc::Tree`]). Then every weights file is compared with the published fingerprint.
//!
//! **What the person is told is what is known.** How much has arrived is read from the disk. Where the
//! files came from is read from the tool's own lines; it doesn't say how much came from people and how
//! much from Hugging Face behind the swarm, so neither does the app.
//!
//! The tool is never given a Pirate Face key or a Hugging Face token, and looks for them in an empty
//! folder: it can't find the person's.

use std::collections::{HashSet, VecDeque};
use std::ffi::OsString;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use openhydra_agent::discover::{FileCheck, FileState, Plan, RepoFile, PF_TOOL};
use serde::{Deserialize, Serialize};

use crate::proc::Tree;

/// The tool and everything it needs, each at one version with its SHA-256.
const LOCK: &str = include_str!("../data/pf-lock.txt");

/// The `uv` fetched when the person has none that is new enough.
pub const UV_VERSION: &str = "0.13.15";
/// The oldest `uv` of the person's used (the oldest this was tried with, 16 Dec 2026).
const UV_OLDEST: (u32, u32, u32) = (0, 11, 26);

/// One file of the `uv` release [`UV_VERSION`]: for which computer, and its SHA-256 (GitHub's own
/// digest of the file and the release's `.sha256` file both say this; read 16 Dec 2026).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UvFile {
    os: &'static str,
    arch: &'static str,
    name: &'static str,
    sha256: &'static str,
    /// Where `uv` is in it.
    inside: &'static str,
}

/// The computers the download tool is set up on. `data/pf-lock.txt` says what isn't covered and why.
pub const UV_FILES: [UvFile; 5] = [
    UvFile { os: "macos", arch: "aarch64", name: "uv-aarch64-apple-darwin.tar.gz", sha256: "fd5de59c5e2bb987ee79ecfc4176973a0ad0befa8a8833e2dbf09a17678a6c21", inside: "uv-aarch64-apple-darwin/uv" },
    UvFile { os: "macos", arch: "x86_64", name: "uv-x86_64-apple-darwin.tar.gz", sha256: "75e3ab5a3697d6dcc63c1a164d22e1737b7f3d14f81ee0a139eae6727f95def5", inside: "uv-x86_64-apple-darwin/uv" },
    UvFile { os: "linux", arch: "x86_64", name: "uv-x86_64-unknown-linux-gnu.tar.gz", sha256: "0bfe1e1319fcf977189b2cae1e39de6525f9412714a580b5c6d209d03e7dceab", inside: "uv-x86_64-unknown-linux-gnu/uv" },
    UvFile { os: "linux", arch: "aarch64", name: "uv-aarch64-unknown-linux-gnu.tar.gz", sha256: "9c7ffc5ef480251577f6388ef1c09b5d717a61df5b23bdbd03ebf63ee9102767", inside: "uv-aarch64-unknown-linux-gnu/uv" },
    UvFile { os: "windows", arch: "x86_64", name: "uv-x86_64-pc-windows-msvc.zip", sha256: "acd56d3aa1f34368c52f7f5d3230abdf3e17f43247c396c0096821f5219b5c6c", inside: "uv.exe" },
];
/// The largest `uv` file accepted (they are 15 to 18 MB).
const UV_MAX: u64 = 60 * 1024 * 1024;

/// The oldest macOS the tool has files for (libtorrent 2.1.3's are for macOS 15 and later).
const MAC_OLDEST: u32 = 15;

/// The `uv` file for a computer; `None`: the tool can't be set up there. `mac` is macOS's own version.
fn covered(os: &str, arch: &str, mac: Option<u32>) -> Option<&'static UvFile> {
    let f = UV_FILES.iter().find(|f| f.os == os && f.arch == arch)?;
    (os != "macos" || mac.is_some_and(|v| v >= MAC_OLDEST)).then_some(f)
}

/// [`covered`] for this computer.
pub fn this_computer() -> Option<&'static UvFile> {
    static HERE: std::sync::LazyLock<Option<&'static UvFile>> = std::sync::LazyLock::new(|| {
        let mac = if cfg!(target_os = "macos") {
            let out = crate::proc::command("/usr/bin/sw_vers").arg("-productVersion").output().ok();
            out.and_then(|o| String::from_utf8_lossy(&o.stdout).trim().split('.').next()?.parse().ok())
        } else {
            None
        };
        covered(std::env::consts::OS, std::env::consts::ARCH, mac)
    });
    *HERE
}

// ── Where things are ──

/// The folder everything is in, and what is where in it.
#[derive(Debug, Clone)]
pub struct Place {
    root: PathBuf,
}

impl Place {
    pub fn new(root: PathBuf) -> Self {
        Place { root }
    }
    fn at(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }
    fn env(&self) -> PathBuf {
        self.at("env")
    }
    fn python(&self) -> PathBuf {
        if cfg!(windows) {
            self.env().join("Scripts").join("python.exe")
        } else {
            self.env().join("bin").join("python")
        }
    }
    /// The list the environment was installed from, written last: what "ready" means.
    fn installed(&self) -> PathBuf {
        self.at("installed.txt")
    }
    /// Where the tool keeps a swarm download until it is complete.
    fn swarm(&self) -> PathBuf {
        self.at("swarm")
    }
    /// The download running now, for the next start when this one is cut short.
    fn running(&self) -> PathBuf {
        self.at("running.json")
    }
    /// There once a download has gone through the swarm with the tool as it is set up now
    /// ([`windows_may_ask`]).
    fn swarm_used(&self) -> PathBuf {
        self.at("swarm-used")
    }
    /// Remove what only a set-up needs, and what one that was cut short left behind: `uv` and its
    /// cache, the files it was unpacking (`python/.temp`), and any Python the tool doesn't run on.
    /// Only when the tool is ready.
    fn tidy(&self) {
        for d in ["uv-cache", "uv"] {
            let _ = std::fs::remove_dir_all(self.at(d));
        }
        let python = self.at("python");
        let _ = std::fs::remove_dir_all(python.join(".temp"));
        // The Python the environment runs on, as it says itself; `uv` may name it through a link.
        let cfg = std::fs::read_to_string(self.env().join("pyvenv.cfg")).unwrap_or_default();
        let home = cfg.lines().find_map(|l| l.split_once('=').filter(|(k, _)| k.trim() == "home").map(|(_, v)| PathBuf::from(v.trim())));
        let (Some(home), Ok(root)) = (home.and_then(|h| std::fs::canonicalize(h).ok()), std::fs::canonicalize(&python)) else { return };
        let Some(used) = home.strip_prefix(&root).ok().and_then(|r| r.components().next()).map(|c| root.join(c)) else { return };
        for e in std::fs::read_dir(&python).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("cpython-")) {
            if std::fs::canonicalize(e.path()).is_ok_and(|p| p == used) {
                continue;
            }
            let _ = if e.file_type().is_ok_and(|t| t.is_symlink()) { std::fs::remove_file(e.path()) } else { std::fs::remove_dir_all(e.path()) };
        }
    }
    /// Is this version of the tool set up here, completely?
    pub fn ready(&self) -> bool {
        self.python().exists() && std::fs::read_to_string(self.installed()).is_ok_and(|l| l == LOCK)
    }
}

// ── Running a program ──

/// Why a program was stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Cancelled,
    Private,
    Quitting,
    TooLong,
    /// The swarm stopped sending: the rest comes plainly from Hugging Face.
    Stalled,
    /// "Share pieces" or Pirate Face was switched off: the rest comes plainly from Hugging Face.
    Switched,
    /// Pirate Face answered in Hugging Face's place ([`Told::stood_in`]).
    StoodIn,
}

struct Ended {
    ok: bool,
    /// What it said, stdout and stderr together, as far as [`MAX_LINES`].
    said: Vec<String>,
    stopped: Option<Stop>,
}

/// How long a stopped tool may take to end by itself before it is ended. It sometimes doesn't react at
/// all (3 of 5 stops in a swarm on Linux, 17 Dec 2026), and stays in the swarm until then; one that
/// reacts needed 0.2 to 1.5 seconds. Ending it hard is safe: what it writes has another name until it
/// is whole ([`clean`]).
pub const STOP_GRACE: Duration = Duration::from_millis(1500);

/// [`STOP_GRACE`] where less is right: nothing is to go on in a private deployment, and quitting waits
/// for it.
fn grace_for(why: Stop, grace: Duration) -> Duration {
    match why {
        Stop::Private => grace.min(Duration::from_millis(500)),
        Stop::Quitting => grace.min(Duration::from_secs(1)),
        _ => grace,
    }
}

const MAX_LINES: usize = 2000;
const MAX_LINE: u64 = 4096;
const TICK: Duration = Duration::from_millis(150);

fn listen(from: impl Read + Send + 'static, to: &Arc<Mutex<Vec<String>>>) -> std::thread::JoinHandle<()> {
    let to = Arc::clone(to);
    std::thread::spawn(move || {
        let mut from = std::io::BufReader::new(from);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            // A line longer than this arrives in pieces; none can fill the memory.
            match from.by_ref().take(MAX_LINE).read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => return,
                Ok(_) => {}
            }
            let mut to = to.lock().unwrap_or_else(|e| e.into_inner());
            if to.len() < MAX_LINES {
                to.push(String::from_utf8_lossy(&buf).trim_end().to_string());
            }
        }
    })
}

/// Run `cmd` to its end, or until `tick` (called a few times a second with what it has said) says to
/// stop it: then it is asked to stop, and after `grace` ended, with everything it started.
/// `started` gets its process id.
fn run(mut cmd: Command, grace: Duration, started: &mut dyn FnMut(u32), tick: &mut dyn FnMut(&[String]) -> Option<Stop>) -> std::io::Result<Ended> {
    let said: Arc<Mutex<Vec<String>>> = Arc::default();
    let mut tree = Tree::spawn(cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    // Ends it if the app is killed (Force Quit, a crash): no signal handler runs then, and it would go
    // on downloading and sending until the file under way ended (18 Dec 2026). Not run without one.
    #[cfg(unix)]
    let _watcher = match crate::proc::Watcher::of(tree.id()) {
        Ok(w) => w,
        Err(e) => {
            tree.stop(Duration::ZERO);
            return Err(e);
        }
    };
    started(tree.id());
    let ears = [tree.child().stdout.take().map(|o| listen(o, &said)), tree.child().stderr.take().map(|e| listen(e, &said))];
    let mut stopped = None;
    let status = loop {
        if let Some(s) = tree.try_wait()? {
            break Some(s);
        }
        let so_far = said.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(why) = tick(&so_far) {
            tree.stop(grace_for(why, grace));
            stopped = Some(why);
            break None;
        }
        std::thread::sleep(TICK);
    };
    // Its pipes close when the last of it has ended.
    for e in ears.into_iter().flatten() {
        let _ = e.join();
    }
    let said = said.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Ok(Ended { ok: status.is_some_and(|s| s.success()), said, stopped })
}

/// `cmd` without the settings a person, a terminal or an AppImage left for other programs: the tool
/// and `uv` get the app's own, and never a key or a token.
fn plain_env(cmd: &mut Command, place: &Place) {
    const DROP: [&str; 9] = ["PF_", "PIRATEFACE", "HF_", "HUGGING", "TRANSFORMERS_", "PYTHON", "UV_", "VIRTUAL_ENV", "CONDA"];
    for (k, _) in std::env::vars_os() {
        let name = k.to_string_lossy().to_ascii_uppercase();
        if DROP.iter().any(|d| name.starts_with(d)) || name == "LD_LIBRARY_PATH" {
            cmd.env_remove(&k);
        }
    }
    // Never a folder that happens to be the current one.
    cmd.current_dir(&place.root);
}

/// What a program said, cut to one plain line for the person.
fn one_line(s: &str) -> String {
    let s: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let cut: String = s.chars().take(160).collect();
    if cut.len() < s.len() {
        format!("{}…", cut.trim_end())
    } else {
        cut.trim_end_matches('.').to_string()
    }
}

// ── Setting it up ──

/// Fetch an address into a file, at most so many bytes; asked now and then whether to stop.
pub type Fetch<'a> = dyn Fn(&str, &Path, u64, &dyn Fn() -> bool) -> Result<(), String> + 'a;

/// What [`set_up`] needs from the app.
pub struct SetUp<'a> {
    pub uv_file: Option<&'static UvFile>,
    /// The person's own `uv`, if any.
    pub own_uv: &'a dyn Fn() -> Option<PathBuf>,
    pub fetch: &'a Fetch<'a>,
    /// 1: `uv` is here. 2: the tool is.
    pub step: &'a dyn Fn(u32),
    pub stop: &'a dyn Fn() -> Option<Stop>,
}

const SETUP_LIMIT: Duration = Duration::from_secs(15 * 60);
const NO_CONNECTION: &str = "The download didn't go through. Check the internet connection, then try again.";

/// The version a `uv --version` line states.
fn uv_version(line: &str) -> Option<(u32, u32, u32)> {
    let mut n = line.strip_prefix("uv ")?.split_whitespace().next()?.split('.').map(|p| p.parse::<u32>().ok());
    Some((n.next()??, n.next()??, n.next()??))
}

/// Whether the `uv` at `path` runs and is new enough.
fn uv_ok(path: &Path) -> bool {
    let out = crate::proc::command(path).arg("--version").stdin(Stdio::null()).output();
    out.is_ok_and(|o| o.status.success() && uv_version(String::from_utf8_lossy(&o.stdout).trim()).is_some_and(|v| v >= UV_OLDEST && v < (1, 0, 0)))
}

/// The pinned `uv`, fetched, compared with its SHA-256, and only then unpacked.
fn fetch_uv(place: &Place, s: &SetUp) -> Result<PathBuf, String> {
    let f = s.uv_file.ok_or("The download tool isn't available for this computer.")?;
    let dir = place.at("uv");
    let bin = dir.join(f.inside);
    if uv_ok(&bin) {
        return Ok(bin);
    }
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("Couldn't write to this computer's disk: {e}."))?;
    let file = dir.join(f.name);
    let url = format!("https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{}", f.name);
    (s.fetch)(&url, &file, UV_MAX, &|| (s.stop)().is_some())?;
    let sum = openhydra_agent::weights::hash_file(&file, &AtomicBool::new(false), &mut |_, _| {});
    if sum.ok().as_deref() != Some(f.sha256) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err("The uv that arrived isn't the one OpenHydra expects, so it wasn't used. Try again later.".into());
    }
    // The system's own unpacker. Windows' reads zip files; another `tar` found first might not.
    let tar = match std::env::var_os("SystemRoot").filter(|_| cfg!(windows)) {
        Some(r) => PathBuf::from(r).join("System32").join("tar.exe"),
        None => PathBuf::from("tar"),
    };
    let out = crate::proc::command(tar).arg("-xf").arg(&file).arg("-C").arg(&dir).stdin(Stdio::null()).output();
    let _ = std::fs::remove_file(&file);
    match out {
        Ok(o) if o.status.success() && uv_ok(&bin) => Ok(bin),
        _ => Err("uv arrived, but it couldn't be unpacked or doesn't run on this computer.".into()),
    }
}

fn uv_command(uv: &Path, place: &Place) -> Command {
    let mut c = crate::proc::command(uv);
    plain_env(&mut c, place);
    c.env("UV_NO_CONFIG", "1")
        .env("UV_NO_PROGRESS", "1")
        .env("UV_CACHE_DIR", place.at("uv-cache"))
        .env("UV_PYTHON_INSTALL_DIR", place.at("python"))
        // No link in the person's own program folder, and nothing in the Windows registry.
        .env("UV_PYTHON_INSTALL_BIN", "0")
        .env("UV_PYTHON_INSTALL_REGISTRY", "0");
    c
}

/// Why `uv` (or the first run of the tool) failed, in words.
fn setup_failure(said: &[String]) -> String {
    let all = said.join("\n").to_lowercase();
    let has = |w: &[&str]| w.iter().any(|w| all.contains(w));
    if has(&["no space left", "not enough space", "disk quota"]) {
        "This computer's disk is full.".into()
    } else if has(&["hash mismatch"]) {
        "A file that arrived isn't the one OpenHydra expects, so it wasn't used. Try again later.".into()
    } else if has(&["dns error", "error sending request", "failed to download", "failed to fetch", "timed out", "connection", "client error"]) {
        NO_CONNECTION.into()
    } else {
        let line = said.iter().rev().find(|l| l.to_lowercase().starts_with("error")).or_else(|| said.iter().rev().find(|l| !l.trim().is_empty()));
        match line {
            Some(l) => format!("It stopped with: {}.", one_line(l)),
            None => "It stopped without saying why.".into(),
        }
    }
}

/// A set-up is running: quitting waits for it as for a download.
static SETTING_UP: AtomicBool = AtomicBool::new(false);

/// Set the tool up in `place`. Can be run again after any failure, and starts the environment afresh;
/// [`Place::ready`] is true only after it ended well. One that fails leaves nothing it fetched (18 Dec
/// 2026: a Python, `uv` and its cache stayed). With the person's own `uv`, a failure is tried once
/// more with the pinned one: theirs may take other options. Blocking.
pub fn set_up(place: &Place, s: &SetUp) -> Result<(), String> {
    struct Busy;
    impl Drop for Busy {
        fn drop(&mut self) {
            SETTING_UP.store(false, Ordering::SeqCst);
        }
    }
    let disk = |e: std::io::Error| format!("Couldn't write to this computer's disk: {e}.");
    if place.ready() {
        (s.step)(2);
        return Ok(());
    }
    if s.uv_file.is_none() {
        return Err("The download tool isn't available for this computer.".into());
    }
    SETTING_UP.store(true, Ordering::SeqCst);
    let _busy = Busy;
    std::fs::create_dir_all(&place.root).map_err(disk)?;
    // What an earlier set-up that was cut short was unpacking: never used again.
    let _ = std::fs::remove_dir_all(place.at("python").join(".temp"));
    let _ = std::fs::remove_file(place.swarm_used());
    // From here until the last line it isn't ready, whatever happens.
    match std::fs::remove_file(place.installed()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(disk(e)),
        _ => {}
    }
    let own = (s.own_uv)().filter(|u| uv_ok(u));
    let first = match &own {
        Some(u) => install(place, s, u),
        None => fetch_uv(place, s).and_then(|u| install(place, s, &u)),
    };
    let r = match first {
        // Theirs didn't do it, and nobody stopped it: the pinned one.
        Err(e) if own.is_some() && (s.stop)().is_none() && e != STOPPED_PRIVATE && e != "Stopped." => fetch_uv(place, s).and_then(|u| install(place, s, &u)).map_err(|_| e),
        r => r,
    };
    if r.is_err() {
        for d in ["uv-cache", "uv", "env", "python"] {
            let _ = std::fs::remove_dir_all(place.at(d));
        }
        let _ = std::fs::remove_file(place.at("lock.txt"));
    }
    r
}

const STOPPED_PRIVATE: &str = "Stopped: this app is in a private deployment now.";

/// The environment and the tool, with `uv`.
fn install(place: &Place, s: &SetUp, uv: &Path) -> Result<(), String> {
    let disk = |e: std::io::Error| format!("Couldn't write to this computer's disk: {e}.");
    (s.step)(1);
    if place.env().exists() {
        std::fs::remove_dir_all(place.env()).map_err(disk)?;
    }
    let lock = place.at("lock.txt");
    std::fs::write(&lock, LOCK).map_err(disk)?;
    let until = Instant::now() + SETUP_LIMIT;
    let go = |cmd: Command| -> Result<Vec<String>, String> {
        let mut tick = |_: &[String]| (s.stop)().or((Instant::now() > until).then_some(Stop::TooLong));
        let e = run(cmd, Duration::from_secs(2), &mut |_| {}, &mut tick).map_err(|e| format!("It couldn't be started: {e}."))?;
        match e.stopped {
            Some(Stop::TooLong) => Err("It took too long. Try again.".into()),
            Some(Stop::Private) => Err(STOPPED_PRIVATE.into()),
            Some(_) => Err("Stopped.".into()),
            None if !e.ok => Err(setup_failure(&e.said)),
            None => Ok(e.said),
        }
    };
    let mut c = uv_command(uv, place);
    c.args(["venv", "--no-config", "--managed-python", "--python", "3.13", "--no-project"]).arg(place.env());
    go(c)?;
    let mut c = uv_command(uv, place);
    c.args(["pip", "sync", "--no-config", "--require-hashes", "--only-binary", ":all:", "--strict", "--python"]).arg(place.python()).arg(&lock);
    go(c)?;
    // It is there when it answers, not before.
    let mut c = tool_command(&Tool::real(place), place, &place.at("hub"));
    c.arg("--version");
    let said = go(c)?;
    if !said.iter().any(|l| *l == format!("pf {PF_TOOL}")) {
        return Err("The download tool was installed, but it doesn't run on this computer.".into());
    }
    std::fs::write(place.installed(), LOCK).map_err(disk)?;
    place.tidy();
    (s.step)(2);
    Ok(())
}

/// [`Fetch`] over https, for the app.
pub fn https_fetch(url: &str, to: &Path, most: u64, stop: &dyn Fn() -> bool) -> Result<(), String> {
    use std::io::Write;
    let client = openhydra_agent::hf_tokenizer::download_client()?;
    let mut resp = client.get(url).timeout(SETUP_LIMIT).send().map_err(|_| NO_CONNECTION)?;
    if !resp.status().is_success() {
        return Err(format!("github.com answered {}. Try again later.", resp.status().as_u16()));
    }
    let mut out = std::fs::File::create(to).map_err(|e| format!("Couldn't write to this computer's disk: {e}."))?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut total = 0u64;
    loop {
        if stop() {
            return Err("Stopped.".into());
        }
        let n = resp.read(&mut buf).map_err(|_| NO_CONNECTION)?;
        if n == 0 {
            return Ok(());
        }
        total += n as u64;
        if total > most {
            return Err("The uv that arrived is far larger than expected, so it wasn't used.".into());
        }
        out.write_all(&buf[..n]).map_err(|e| format!("Couldn't write to this computer's disk: {e}."))?;
    }
}

// ── The tool ──

/// The program run for a download, and what comes before the tool's own arguments.
#[derive(Debug, Clone)]
pub struct Tool {
    program: PathBuf,
    first: Vec<OsString>,
}

impl Tool {
    /// The tool set up in `place`, on its own Python: isolated (`-I`) from the person's Python folders
    /// and settings, with UTF-8 output whatever the system's language.
    fn real(place: &Place) -> Tool {
        const MAIN: &str = "import sys; from pirateface.cli import main; sys.argv[0] = 'pf'; sys.exit(main())";
        Tool { program: place.python(), first: ["-I", "-X", "utf8", "-u", "-c", MAIN].map(OsString::from).to_vec() }
    }
}

/// A file of root certificates that exists, for the tool's lookups at pirateface.co: its Python has a
/// path built in that isn't there on every computer, and then says the site can't be reached. `None`
/// on Windows, where Python uses the system's own.
fn certificates() -> Option<PathBuf> {
    let set = std::env::var_os("SSL_CERT_FILE").map(PathBuf::from);
    let known = ["/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem"].map(PathBuf::from);
    set.into_iter().chain(known.into_iter().filter(|_| cfg!(unix))).find(|p| p.is_file())
}

/// The tool with the app's settings for it: what it keeps goes into `place`, the model into `hub`.
fn tool_command(tool: &Tool, place: &Place, hub: &Path) -> Command {
    let mut c = crate::proc::command(&tool.program);
    plain_env(&mut c, place);
    let empty = place.at("empty");
    let _ = std::fs::create_dir_all(&empty);
    c.args(&tool.first)
        .env("PF_CACHE", place.swarm())
        .env("PF_NO_STAR_HINT", "1")
        // Without it, the tool asks Pirate Face in the person's name to add a model it doesn't have.
        .env("PF_NO_RESCUE", "1")
        // Where the tool looks for a saved Pirate Face key: an empty folder.
        .env("XDG_CONFIG_HOME", &empty)
        .env("APPDATA", &empty)
        // The Hugging Face cache is the person's; a saved token and the rest of that folder aren't used.
        .env("HF_HUB_CACHE", hub)
        .env("HF_HOME", place.at("hf"))
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("HF_HUB_DISABLE_UPDATE_CHECK", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        .env("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        // Plain https instead of Xet: the file grows on the disk as it arrives. Xet's comes in a few
        // large jumps (measured 16 Dec: nothing for 16 s, then 190 MB), and took no less time.
        .env("HF_HUB_DISABLE_XET", "1")
        // The cache layout the app (and other programs) know.
        .env("HF_HUB_DISABLE_SHARED_BLOBS", "1")
        // No DHT node unless a download joins a swarm (owner, 18 Dec 2026: it may then use BitTorrent's
        // public network): set-up's `--version` and Hugging Face-only runs never start one. The tool
        // has no switch for asking the router for a port (NAT-PMP).
        .env("PF_NO_DHT", "1")
        .env("NO_COLOR", "1");
    for (k, v) in proxy_env(&|k| std::env::var(k).ok()) {
        match v {
            Some(v) => c.env(k, v),
            None => c.env_remove(k),
        };
    }
    match certificates() {
        Some(f) => c.env("SSL_CERT_FILE", f),
        None => c.env_remove("SSL_CERT_FILE"),
    };
    c
}

/// The proxy settings to change for the tool (`None`: removed). Its HTTP library makes a connection for
/// every proxy set, and stops for a SOCKS one it can't use: `ALL_PROXY` beside `HTTPS_PROXY`, as proxy
/// programs often set, isn't needed (every request is https), and GNOME's `socks://` is SOCKS5
/// (18 Dec 2026; the lock has `socksio` for SOCKS5 itself).
fn proxy_env(var: &dyn Fn(&str) -> Option<String>) -> Vec<(&'static str, Option<String>)> {
    let set = |k: &str| var(k).filter(|v| !v.trim().is_empty());
    let https = set("HTTPS_PROXY").or_else(|| set("https_proxy")).is_some();
    let mut out = Vec::new();
    for k in ["ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"] {
        let Some(v) = set(k) else { continue };
        if https && k.eq_ignore_ascii_case("all_proxy") {
            out.push((k, None));
        } else if v.get(..8).is_some_and(|p| p.eq_ignore_ascii_case("socks://")) {
            out.push((k, Some(format!("socks5://{}", &v[8..]))));
        }
    }
    out
}

/// The tool's arguments for a download. Each file as `--file=<path>` and the repository after `--`, so
/// no name can be read as an option.
fn tool_args(plan: &Plan, share: bool) -> Vec<String> {
    let mut a = vec!["download".to_string()];
    if !share {
        a.push("--no-upload".into());
    }
    a.extend(plan.files.iter().map(|f| format!("--file={}", f.path)));
    a.extend(["--".into(), plan.repo.clone()]);
    a
}

/// Why a file came from Hugging Face although the swarm was asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HfWhy {
    /// The tool didn't find it in the torrent: with the pinned version, a torrent of one file.
    NotInTorrent,
    /// The swarm stopped sending.
    Stalled,
    /// Pirate Face or the swarm didn't answer.
    NoAnswer,
    Other,
}

/// What the tool's lines say so far.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Told {
    /// Files that came through the swarm, and from Hugging Face after asking the swarm.
    swarm: usize,
    hf: usize,
    hf_why: Option<HfWhy>,
    /// The file on its way now is coming from Hugging Face.
    now_hf: bool,
    /// Hugging Face didn't answer one of the tool's requests and Pirate Face's listing answered in its
    /// place (`pirateface/huggingface/transport.py`): the commit and fingerprints are then only Pirate
    /// Face's word, and the small files were checked against nothing else.
    stood_in: bool,
}

/// Read the tool's lines (`ui.py`: a label padded to 8, then one fact).
fn told(said: &[String]) -> Told {
    let mut t = Told::default();
    for l in said {
        if let Some(rest) = l.strip_prefix("file    ") {
            if rest.contains("  fingerprint matches ") || rest.contains("  from the index ") {
                t.swarm += 1;
                t.now_hf = false;
            }
        } else if let Some((_, why)) = l.strip_prefix("hf      ").and_then(|r| r.split_once("  from Hugging Face (")) {
            t.hf += 1;
            t.now_hf = true;
            t.hf_why = Some(if why.starts_with("not in the torrent") {
                HfWhy::NotInTorrent
            } else if why.starts_with("stalled") {
                HfWhy::Stalled
            } else if why.contains("unreachable") || why.contains("no peer") || why.contains("not in the cached index") {
                HfWhy::NoAnswer
            } else {
                HfWhy::Other
            });
        } else if l.starts_with("hf      ") && l.contains("  Hugging Face did not answer: ") {
            t.stood_in = true;
        } else if l.starts_with("hf      ") && l.contains("using Hugging Face") {
            t.now_hf = true;
        }
    }
    t
}

/// Whether Windows may ask, during the next download through the swarm, if Python may use the network:
/// its firewall asks when a program first waits for connections, and keeps the answer. It names only
/// "Python", so the app says beforehand what that is. The download works whatever is chosen (Windows
/// run 17 Dec 2026). Not asked when the file comes plainly from Hugging Face.
pub fn windows_may_ask(windows: bool, place: &Place) -> bool {
    windows && !place.swarm_used().exists()
}

/// The path a Python error line ends with: `… Permission denied: '/a/b'`.
fn quoted_path(line: &str) -> Option<String> {
    let line = line.trim_end();
    let quote = line.chars().last().filter(|c| matches!(c, '\'' | '"'))?;
    let inside = &line[..line.len() - 1];
    let path = &inside[inside.find(&format!(": {quote}"))? + 3..];
    (!path.is_empty()).then(|| path.replace("\\\\", "\\"))
}

/// Whether `model` is the model's own folder in the cache `hub`, as it is: there, a folder and not a
/// link that leads elsewhere, right inside the cache, and it or the file that couldn't be written
/// (`denied`, or its nearest folder in it) belongs to another account. Only such a folder is ever named
/// in a command that takes it over.
#[cfg(unix)]
fn foreign_model_folder(model: &Path, hub: &Path, denied: &Path, me: u32) -> bool {
    use std::os::unix::fs::MetadataExt;
    let is_models = model.file_name().is_some_and(|n| n.to_string_lossy().starts_with("models--"));
    let Ok(m) = std::fs::symlink_metadata(model) else { return false };
    let inside = std::fs::canonicalize(model).ok().and_then(|c| c.parent().map(Path::to_path_buf)) == std::fs::canonicalize(hub).ok();
    let theirs = denied.ancestors().take_while(|a| a.starts_with(model)).find_map(|a| std::fs::symlink_metadata(a).ok()).is_some_and(|d| d.uid() != me);
    is_models && m.is_dir() && !m.file_type().is_symlink() && inside && (m.uid() != me || theirs)
}

/// Why nothing could be written, naming the folder: the model's own in the Hugging Face cache `hub`
/// (`model`), or the nearest one there is. A command to take it back is given only for the model's own
/// folder that belongs to another account ([`foreign_model_folder`]), never for any other folder (18
/// Dec 2026: an `HF_HOME` that wasn't made yet named `/`). `None` for any other error.
fn cannot_write(line: &str, model: &Path, hub: &Path) -> Option<String> {
    #[cfg(unix)]
    let me = unsafe { libc::geteuid() };
    #[cfg(not(unix))]
    let me = 0;
    cannot_write_as(line, model, hub, me)
}

/// [`cannot_write`] for the account `me` (unused off Unix).
fn cannot_write_as(line: &str, model: &Path, hub: &Path, me: u32) -> Option<String> {
    let denied = ["[Errno 13]", "[Errno 1]", "[WinError 5]"].iter().any(|w| line.contains(w));
    let read_only = line.contains("[Errno 30]");
    let path = PathBuf::from(quoted_path(line).filter(|_| denied || read_only)?);
    let own = path.starts_with(model) && model.is_dir();
    let folder = if own { model.to_path_buf() } else { path.parent()?.ancestors().find(|a| a.is_dir())?.to_path_buf() };
    let named = folder.display().to_string();
    let start = format!("This account can't write to {named}");
    #[cfg(unix)]
    let command = own && !named.contains('\'') && foreign_model_folder(model, hub, &path, me);
    #[cfg(not(unix))]
    let command = { let _ = me; false };
    Some(if read_only {
        format!("{start}: the disk it is on is read-only.")
    } else if command {
        format!("{start}: it belongs to another account. To make it yours again, run this in a terminal, then try again: sudo chown -R \"$USER\" '{named}'")
    } else if !folder.starts_with(hub) {
        format!("{start}, where this computer's Hugging Face cache ({}) is to be made. Check who may change it, then try again.", hub.display())
    } else if cfg!(windows) {
        format!("{start}. Check in its properties who may change it, then try again.")
    } else {
        format!("{start}. Check who may change it, then try again.")
    })
}

/// Why the tool failed, in words, from its last `error:` and what followed it. `model` and `hub`: the
/// model's folder in the Hugging Face cache, and the cache.
fn tool_failure(said: &[String], model: &Path, hub: &Path) -> String {
    let at = said.iter().rposition(|l| l.starts_with("error: "));
    let all = said[at.unwrap_or(0)..].join("\n").to_lowercase();
    let has = |w: &[&str]| w.iter().any(|w| all.contains(w));
    if has(&["no space left", "not enough free disk", "disk quota"]) {
        "This computer's disk is full.".into()
    } else if let Some(why) = at.and_then(|i| cannot_write(&said[i], model, hub)) {
        why
    } else if has(&["gated repo", "awaiting a review", "access to model"]) {
        "Its licence must be accepted on Hugging Face first. OpenHydra doesn't use your Hugging Face account, so it can't download it.".into()
    } else if has(&["has no file", "repository not found", "entry not found", "404 client error"]) {
        "Hugging Face doesn't have this file now.".into()
    } else if has(&["429 ", "too many requests"]) {
        "Hugging Face asked this app to slow down. Try again in a few minutes.".into()
    } else if has(&["connection", "connect", "timed out", "timeout", "name resolution", "nodename", "cannot find the requested files", "offline"]) {
        "Hugging Face couldn't be reached. Check the internet connection, then try again.".into()
    } else {
        match at.map(|i| one_line(&said[i]["error: ".len()..])).filter(|l| !l.is_empty()) {
            Some(l) => format!("The download tool stopped: {l}."),
            None => "The download tool stopped without saying why.".into(),
        }
    }
}

/// Whether a download goes through Pirate Face: it has the version, and the person shares pieces. The
/// tool can't take from a swarm without sending: its `--no-upload` caps everything sent at one byte a
/// second, the requests for pieces too, so nothing arrives (tried 16 Dec 2026: 0 bytes in 60 s for
/// each file, then Hugging Face; the same with libtorrent alone between two programs on one computer).
/// So with sharing off the swarm isn't joined at all, and nobody in it sees this computer's address.
/// Only where the tool takes the version from the swarm: for a version it gets from Hugging Face all
/// the same (`swarm: Some(false)`), joining Pirate Face would show the address to strangers and gain
/// nothing (18 Dec 2026).
fn through_pirate_face(plan: &Plan, share: bool) -> bool {
    share && plan.swarm == Some(true)
}

// ── What is on the disk ──

/// The cache folder of `repo` in `hub`.
fn repo_dir(hub: &Path, repo: &str) -> PathBuf {
    hub.join(format!("models--{}", repo.replace('/', "--")))
}

/// Where the files of the repository's main version are, once the tool has asked which that is.
fn snapshot(hub: &Path, repo: &str) -> Option<PathBuf> {
    let dir = repo_dir(hub, repo);
    let commit = std::fs::read_to_string(dir.join("refs").join("main")).ok()?;
    let commit = commit.trim();
    (commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit())).then(|| dir.join("snapshots").join(commit))
}

/// The unfinished files in the cache folder of a repository.
fn unfinished(blobs: &Path) -> Vec<String> {
    let names = std::fs::read_dir(blobs).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok());
    names.filter(|n| n.contains(".incomplete")).collect()
}

/// Which parts of a swarm download have been seen to be there, per file of the plan.
type Seen = std::collections::HashMap<String, Vec<bool>>;

/// How many bytes of a swarm download have arrived. The file has its full length from the start, and
/// its pieces arrive in any order; what isn't there yet reads as zeros. So a few bytes of every part
/// are read (a part is 256 KB, or a 16,384th of the file if that is more) and the parts that aren't
/// zeros are counted; one seen once isn't read again. A part of the model that really is zeros counts
/// only when the file is finished: too little, never too much.
/// The size allocated on the disk doesn't say it: macOS fills holes of up to about 16 MB when it
/// writes beyond them, so a 33 MB file with 16 KB in it counts as all there (measured 16 Dec 2026).
/// `None`: it can't be read.
fn written(path: &Path, size: u64, seen: &mut Vec<bool>) -> Option<u64> {
    use std::io::{Seek, SeekFrom};
    const LOOK: u64 = 64;
    let part = (size / 16_384).max(256 * 1024);
    seen.resize(size.div_ceil(part) as usize, false);
    let mut f = std::fs::File::open(path).ok()?;
    let mut sum = 0;
    for (i, there) in seen.iter_mut().enumerate() {
        let from = i as u64 * part;
        let len = part.min(size - from);
        if !*there {
            let mut buf = Vec::with_capacity(LOOK as usize);
            f.seek(SeekFrom::Start(from + len.saturating_sub(LOOK) / 2)).ok()?;
            f.by_ref().take(LOOK).read_to_end(&mut buf).ok()?;
            *there = buf.iter().any(|b| *b != 0);
        }
        if *there {
            sum += len;
        }
    }
    Some(sum)
}

/// How much of `plan` is on this computer: finished files, and what has arrived of the others.
/// `before`: unfinished files that were there already (another program's). `None` when a size isn't
/// known, or nothing can be read of a file that is under way.
fn arrived(plan: &Plan, hub: &Path, swarm: &Path, before: &HashSet<String>, via_swarm: bool, seen: &mut Seen) -> Option<u64> {
    plan.size()?;
    let blobs = repo_dir(hub, &plan.repo).join("blobs");
    let snap = snapshot(hub, &plan.repo);
    let parts: Vec<String> = unfinished(&blobs).into_iter().filter(|n| !before.contains(n)).collect();
    // `<cache>/<the torrent's folder>/<path>`.
    let torrents: Vec<PathBuf> = std::fs::read_dir(swarm).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    let mut sum = 0u64;
    let mut unreadable = false;
    for f in &plan.files {
        let sha = f.sha256.as_deref().unwrap_or("-");
        if snap.as_ref().is_some_and(|s| s.join(&f.path).exists()) || blobs.join(sha).exists() || parts.iter().any(|n| n.starts_with(&format!("{sha}.pf.incomplete."))) {
            sum += f.size;
            continue;
        }
        let hf = parts.iter().filter(|n| n.starts_with(sha) && n.ends_with(".incomplete")).filter_map(|n| std::fs::metadata(blobs.join(n)).ok()).map(|m| m.len()).max();
        let of_swarm = torrents.iter().map(|t| t.join(&f.path)).find(|p| p.is_file());
        let got = match (hf, of_swarm) {
            (Some(n), _) => n,
            (None, Some(p)) if via_swarm => written(&p, f.size, seen.entry(f.path.clone()).or_default()).unwrap_or_else(|| {
                unreadable = true;
                0
            }),
            _ => 0,
        };
        sum += got.min(f.size);
    }
    (!unreadable).then_some(sum)
}

/// What was in the cache folder of the repository before a download began. None of it is the
/// download's to change or remove, whatever ends it (18 Dec 2026: stopping a download twice deleted an
/// older revision's whole file, which had another size).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Before {
    /// Every entry of every snapshot at one of the plan's paths, and the temporary files beside them.
    entries: HashSet<PathBuf>,
    /// The snapshots' folders.
    snaps: HashSet<PathBuf>,
    /// What `refs/main` said; `None`: there was none.
    main: Option<String>,
}

/// `<file>.<32 hex>.tmp` beside `file`: what the tool writes where links can't be made (Windows).
fn temps_beside(file: &Path) -> Vec<PathBuf> {
    let (Some(dir), Some(name)) = (file.parent(), file.file_name().and_then(|n| n.to_str())) else { return Vec::new() };
    let temp = |n: &str| n.strip_prefix(name).and_then(|r| r.strip_prefix('.')).and_then(|r| r.strip_suffix(".tmp")).is_some_and(|h| h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit()));
    std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| temp(&e.file_name().to_string_lossy())).map(|e| e.path()).collect()
}

/// The snapshots of the cache folder `dir`.
fn snapshots(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir.join("snapshots")).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()
}

impl Before {
    /// What is in the cache folder `dir` now, for the files at `paths`.
    fn now(dir: &Path, paths: &[&str]) -> Before {
        let mut b = Before { main: std::fs::read_to_string(dir.join("refs").join("main")).ok(), ..Before::default() };
        for snap in snapshots(dir) {
            for p in paths {
                let file = snap.join(p);
                if std::fs::symlink_metadata(&file).is_ok() {
                    b.entries.insert(file.clone());
                }
                b.entries.extend(temps_beside(&file));
            }
            b.snaps.insert(snap);
        }
        b
    }
}

/// What a download cut short may have left: written before it starts, read by [`sweep`].
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Left {
    pid: u32,
    blobs: PathBuf,
    /// The names its unfinished files start with.
    shas: Vec<String>,
    /// The names in the blobs folder before it began.
    before: HashSet<String>,
    /// The files of the plan and their sizes (0: not known).
    #[serde(default)]
    files: Vec<(String, u64)>,
    /// The rest of what was there; `None` in a note of an older version of the app: then only
    /// unfinished files are removed.
    #[serde(default)]
    was: Option<Before>,
}

impl Left {
    fn repo(&self) -> Option<&Path> {
        self.blobs.parent()
    }

    /// Remove `file`, an entry this download made, and the data it leads to when that is a blob this
    /// download made too and no entry from before leads to it.
    fn remove_new(&self, was: &Before, file: &Path) {
        let data = std::fs::canonicalize(file).ok();
        let _ = std::fs::remove_file(file);
        let Some(data) = data else { return };
        let ours = data.parent().is_some_and(|d| std::fs::canonicalize(&self.blobs).is_ok_and(|b| b == d))
            && data.file_name().is_some_and(|n| !self.before.contains(&*n.to_string_lossy()));
        let linked = |e: &Path| std::fs::canonicalize(e).is_ok_and(|c| c == data);
        // Nor one that an entry made since leads to (another download, another program).
        let now = self.repo().map(|r| entries_under(&r.join("snapshots"), 6)).unwrap_or_default();
        if ours && !was.entries.iter().any(|e| linked(e)) && !now.iter().any(|e| linked(e)) {
            let _ = std::fs::remove_file(data);
        }
    }

    /// `refs/main` as it was before, but only while it names `commit` (what this download left): one
    /// that another download or program moved since stays as it is.
    fn restore_main_from(&self, commit: &str) {
        let Some(repo) = self.repo() else { return };
        if std::fs::read_to_string(repo.join("refs").join("main")).is_ok_and(|m| m.trim() == commit) {
            self.restore_main();
        }
    }

    /// `refs/main` to `commit`, once a download kept unchecked is checked: as a download that is
    /// checked at once leaves it, unless something else moved it since it was put back.
    fn set_main(&self, commit: &str) {
        let (Some(was), Some(repo)) = (&self.was, self.repo()) else { return };
        let refs = repo.join("refs").join("main");
        let now = std::fs::read_to_string(&refs).ok();
        if now.as_deref().map(str::trim) == Some(commit) || now != was.main {
            return;
        }
        let tmp = repo.join("refs").join(".main.openhydra");
        if std::fs::write(&tmp, commit).is_ok() && std::fs::rename(&tmp, &refs).is_err() {
            let _ = std::fs::remove_file(tmp);
        }
    }

    /// `refs/main` as it was before.
    fn restore_main(&self) {
        let (Some(was), Some(repo)) = (&self.was, self.repo()) else { return };
        let refs = repo.join("refs").join("main");
        if std::fs::read_to_string(&refs).ok() == was.main {
            return;
        }
        match &was.main {
            Some(m) => {
                let tmp = repo.join("refs").join(".main.openhydra");
                if std::fs::write(&tmp, m).is_ok() && std::fs::rename(&tmp, &refs).is_err() {
                    let _ = std::fs::remove_file(tmp);
                }
            }
            None => {
                let _ = std::fs::remove_file(refs);
            }
        }
    }

    /// Take away everything this download wrote, which isn't checked: each new entry at one of the
    /// plan's paths in any snapshot, the blobs only it leads to, a snapshot folder it made once that is
    /// empty, and `refs/main` as it was. Nothing from before.
    fn undo(&self) {
        self.undo_in(None);
    }

    /// [`Left::undo`] in the snapshot of `commit` only, and `refs/main` back only while it names that
    /// commit (a download kept unchecked, removed later: what came after it isn't its to touch).
    fn undo_in(&self, commit: Option<&str>) {
        let (Some(was), Some(repo)) = (&self.was, self.repo()) else { return };
        for snap in snapshots(repo).into_iter().filter(|s| commit.is_none_or(|c| s.file_name().is_some_and(|n| n == c))) {
            for (path, _) in &self.files {
                let file = snap.join(path);
                if !was.entries.contains(&file) && std::fs::symlink_metadata(&file).is_ok() {
                    self.remove_new(was, &file);
                }
                for t in temps_beside(&file).into_iter().filter(|t| !was.entries.contains(t)) {
                    let _ = std::fs::remove_file(t);
                }
                if !was.snaps.contains(&snap) {
                    for d in file.ancestors().skip(1).take_while(|d| d.starts_with(&snap)) {
                        let _ = std::fs::remove_dir(d);
                    }
                }
            }
        }
        match commit {
            Some(c) => self.restore_main_from(c),
            None => self.restore_main(),
        }
    }
}

/// Every entry under `dir` (files and links), at most `depth` folders down.
fn entries_under(dir: &Path, depth: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        match e.file_type() {
            Ok(t) if t.is_dir() && depth > 0 => out.extend(entries_under(&p, depth - 1)),
            Ok(t) if !t.is_dir() => out.push(p),
            _ => {}
        }
    }
    out
}

/// A download that arrived whole but couldn't be checked yet, because Hugging Face couldn't be asked
/// (18 Dec 2026): its files are kept, `refs/main` is put back, and it is never "checked", "here" or
/// ready until a check passes. Written before the check begins, so a crash meanwhile leaves the same.
/// The record is the download's own [`Left`]: what removing it may take away, and nothing older.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Kept {
    repo: String,
    version: String,
    commit: String,
    weights: Vec<String>,
    /// Path, size, SHA-256, git blob id.
    files: Vec<(String, u64, Option<String>, Option<String>)>,
    left: Left,
    from_swarm: usize,
    from_hf: usize,
    had: usize,
    hf_why: Option<HfWhy>,
}

impl Kept {
    fn path(place: &Place, repo: &str, version: &str) -> PathBuf {
        place.at("kept").join(format!("{}@{version}.json", repo.to_ascii_lowercase().replace('/', "--")))
    }
    fn load(place: &Place, repo: &str, version: &str) -> Option<Kept> {
        let k: Kept = serde_json::from_slice(&std::fs::read(Self::path(place, repo, version)).ok()?).ok()?;
        (k.repo.eq_ignore_ascii_case(repo) && k.version == version).then_some(k)
    }
    fn all(place: &Place) -> Vec<Kept> {
        let files = std::fs::read_dir(place.at("kept")).into_iter().flatten().flatten();
        files.filter_map(|e| serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok()).collect()
    }
    fn save(&self, place: &Place) {
        let p = Self::path(place, &self.repo, &self.version);
        let tmp = p.with_extension("tmp");
        let _ = std::fs::create_dir_all(place.at("kept"));
        if serde_json::to_vec(self).is_ok_and(|b| std::fs::write(&tmp, b).is_ok()) && std::fs::rename(&tmp, &p).is_err() {
            let _ = std::fs::remove_file(tmp);
        }
    }
    fn forget(&self, place: &Place) {
        let _ = std::fs::remove_file(Self::path(place, &self.repo, &self.version));
    }
    fn plan(&self) -> Plan {
        let files = self.files.iter().map(|(path, size, sha256, git_oid)| RepoFile { path: path.clone(), size: *size, sha256: sha256.clone(), git_oid: git_oid.clone(), masked: false, from_hf: true }).collect();
        Plan { repo: self.repo.clone(), files, weights: self.weights.clone(), swarm: None, checkable: true }
    }
    /// Where its files are.
    fn folder(&self) -> String {
        self.left.repo().map(|r| r.join("snapshots").join(&self.commit).display().to_string()).unwrap_or_default()
    }
    fn event(&self) -> Event {
        let total = known(self.files.iter().map(|f| f.1));
        Event {
            repo: self.repo.clone(),
            version: self.version.clone(),
            state: "unchecked",
            done: total,
            total,
            speed: None,
            eta: None,
            via: "",
            from_swarm: self.from_swarm,
            from_hf: self.from_hf,
            had: self.had,
            hf_why: self.hf_why,
            why: UNCHECKED.into(),
            kept: self.folder(),
        }
    }
}

fn known(sizes: impl Iterator<Item = u64>) -> Option<u64> {
    let v: Vec<u64> = sizes.collect();
    (!v.is_empty() && !v.contains(&0)).then(|| v.iter().sum())
}

/// Said of a download kept unchecked.
const UNCHECKED: &str = "It is downloaded, but Hugging Face couldn't be asked to check it, so OpenHydra doesn't use it yet.";

/// Remove a stopped download's unfinished files: the swarm's, and its own ones in the Hugging Face
/// cache (never one that was there before it). Finished files stay: the next download goes on from them.
fn clean(place: &Place, left: &Left) {
    let _ = std::fs::remove_dir_all(place.swarm());
    for n in unfinished(&left.blobs) {
        if !left.before.contains(&n) && left.shas.iter().any(|s| n.starts_with(&format!("{s}."))) {
            let _ = std::fs::remove_file(left.blobs.join(n));
        }
    }
    let _ = std::fs::remove_file(place.running());
}

/// After a download that was stopped: remove any file it made that has its final name but isn't whole,
/// and what it was renaming, and put `refs/main` back. The pinned tool renames only whole files
/// (huggingface_hub 2.7.0, `_chmod_and_move` and `_create_symlink`; pirateface 0.3.5, `_place_checked`),
/// so there should be none; one that was there would be taken for the model by the next download and
/// by engines. Nothing that was there before the download is touched, in any snapshot.
fn clean_halves(left: &Left) {
    let (Some(was), Some(repo)) = (&left.was, left.repo()) else { return };
    for snap in snapshots(repo) {
        for (path, size) in &left.files {
            let file = snap.join(path);
            if !was.entries.contains(&file) && *size > 0 && std::fs::metadata(&file).is_ok_and(|m| m.is_file() && m.len() != *size) {
                left.remove_new(was, &file);
            }
            for t in temps_beside(&file).into_iter().filter(|t| !was.entries.contains(t)) {
                let _ = std::fs::remove_file(t);
            }
        }
    }
    left.restore_main();
}

/// Write the note of the download running now: under another name first, so it is never found half
/// written.
fn write_note(place: &Place, left: &Left) {
    let tmp = place.at("running.json.tmp");
    if serde_json::to_vec(left).is_ok_and(|b| std::fs::write(&tmp, b).is_ok()) && std::fs::rename(&tmp, place.running()).is_err() {
        let _ = std::fs::remove_file(tmp);
    }
}

/// At the app's start: end a download the last run left running (it was killed, so it couldn't), and
/// remove its unfinished files. Windows ends it with the app. The swarm's copy goes in any case: no
/// download runs yet.
pub fn sweep(place: &Place) {
    if place.ready() {
        place.tidy();
    }
    let _ = std::fs::remove_dir_all(place.swarm());
    let _ = std::fs::remove_file(place.at("running.json.tmp"));
    // A download kept unchecked is kept, not taken for a crash's leftovers; one whose check a crash
    // cut short gets `refs/main` back as giving up would have put it.
    for k in Kept::all(place) {
        k.left.restore_main_from(&k.commit);
    }
    let Some(left) = std::fs::read(place.running()).ok().and_then(|b| serde_json::from_slice::<Left>(&b).ok()) else {
        let _ = std::fs::remove_file(place.running());
        return;
    };
    #[cfg(unix)]
    if left.pid > 1 {
        // Only if it is still that program: its command line has this folder in it.
        let ps = crate::proc::command("ps").args(["-ww", "-o", "command=", "-p", &left.pid.to_string()]).output();
        if ps.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(&*place.root.to_string_lossy())) {
            unsafe { libc::kill(-(left.pid as i32), libc::SIGKILL) };
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    clean(place, &left);
    clean_halves(&left);
}

/// Whether `f` is in the snapshot `snap` as the plan has it: its size, and where it is a link into the
/// blobs, the blob its fingerprint names (the SHA-256 of a large file, the git blob id of a small one).
/// An older copy under the same name isn't this version (18 Dec 2026). A copy (Windows) is judged by
/// its size; the check after the download reads every file.
fn in_snapshot(snap: &Path, f: &RepoFile) -> bool {
    let file = snap.join(&f.path);
    if !std::fs::metadata(&file).is_ok_and(|m| m.is_file() && m.len() == f.size) {
        return false;
    }
    match std::fs::symlink_metadata(&file) {
        Ok(l) if l.file_type().is_symlink() => {
            let blob = std::fs::read_link(&file).ok().and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned()));
            blob.is_some() && blob.as_ref() == f.sha256.as_ref().or(f.git_oid.as_ref())
        }
        _ => true,
    }
}

/// Whether two folders (or the nearest ones there are) are on one disk.
fn same_disk(a: &Path, b: &Path) -> bool {
    let near = |p: &Path| p.ancestors().find(|a| a.exists()).map(Path::to_path_buf);
    let (Some(a), Some(b)) = (near(a), near(b)) else { return true };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (std::fs::metadata(&a), std::fs::metadata(&b)) {
            (Ok(x), Ok(y)) => x.dev() == y.dev(),
            _ => true,
        }
    }
    #[cfg(not(unix))]
    {
        let root = |p: &Path| std::fs::canonicalize(p).ok().and_then(|c| c.components().next().map(|c| c.as_os_str().to_ascii_lowercase()));
        root(&a) == root(&b)
    }
}

// ── Downloads ──

/// How a download is going: the page's `discover-changed` event.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Event {
    pub repo: String,
    pub version: String,
    /// `queued` | `finding` | `running` | `checking` | `done` | `failed` | `cancelled`.
    pub state: &'static str,
    /// Bytes here so far; `None` when that can't be read.
    pub done: Option<u64>,
    pub total: Option<u64>,
    /// Bytes a second, and seconds left, once known.
    pub speed: Option<u64>,
    pub eta: Option<u64>,
    /// Where the file on its way is coming from: `swarm` | `hf` | "".
    pub via: &'static str,
    /// When done: files that came through the swarm, from Hugging Face, and that were here already.
    pub from_swarm: usize,
    pub from_hf: usize,
    pub had: usize,
    pub hf_why: Option<HfWhy>,
    pub why: String,
    /// A download kept unchecked: the folder its files are in ("" otherwise). It can be removed.
    pub kept: String,
}

/// One version to download.
pub struct Job {
    pub plan: Plan,
    pub version: String,
    /// "Share pieces while it downloads".
    pub share: bool,
    pub cancel: Arc<AtomicBool>,
    /// Only check a download kept unchecked ("Check again"): never run the tool.
    pub check_only: bool,
    /// Keeps the version reserved (no file check or copy into Ollama meanwhile) until it has ended.
    #[allow(dead_code)] // held, never read
    pub hold: Box<dyn std::any::Any + Send>,
}

impl Job {
    fn event(&self, state: &'static str) -> Event {
        Event { repo: self.plan.repo.clone(), version: self.version.clone(), state, done: None, total: self.plan.size(), speed: None, eta: None, via: "", from_swarm: 0, from_hf: 0, had: 0, hf_why: None, why: String::new(), kept: String::new() }
    }
    fn failed(&self, why: impl Into<String>) -> Event {
        Event { why: why.into(), ..self.event("failed") }
    }
}

type Free = dyn Fn(&Path) -> Option<u64> + Send + Sync;
/// Check a download: the plan, its version, the snapshot's folder and its commit.
type Check = dyn Fn(&Plan, &str, &Path, &str, &mut dyn FnMut(u64, u64), &AtomicBool) -> FileCheck + Send + Sync;

/// What [`Downloads`] needs from the app.
pub struct Host {
    pub place: Place,
    /// The Hugging Face cache.
    pub hub: PathBuf,
    /// The tool, when it is set up.
    pub tool: Box<dyn Fn() -> Option<Tool> + Send + Sync>,
    /// The public-network setting, as it is now.
    pub public_now: Box<dyn Fn() -> bool + Send + Sync>,
    /// "Share pieces while it downloads" and Pirate Face in Discover, both on, as the settings say now:
    /// read when a download starts and while it runs, whatever the page asked for.
    pub share_now: Box<dyn Fn() -> bool + Send + Sync>,
    pub emit: Box<dyn Fn(&Event) + Send + Sync>,
    /// Compare every file of a download with what Hugging Face publishes for its commit.
    pub check: Box<Check>,
    /// The free bytes of the disk a path is on.
    pub free: Box<Free>,
    /// How long the tool may take to stop by itself.
    pub grace: Duration,
    /// Hugging Face is on in Discover, as the settings say now.
    pub hf_now: Box<dyn Fn() -> bool + Send + Sync>,
    /// The pauses before each new try when Hugging Face couldn't be asked to check a download.
    pub check_pauses: Vec<Duration>,
}

/// What checking a download came to.
enum Verdict {
    /// Told as it is: checked, or kept unchecked.
    End(Event),
    /// Not what Hugging Face publishes, or not confirmable for good: removed, and why.
    Removed(FileState, String),
}

#[derive(Default)]
struct Inner {
    queue: VecDeque<Job>,
    working: bool,
    /// The last event of each download, for a page that is drawn anew.
    last: Vec<Event>,
    /// The download running now: its record says nothing of it until it has ended.
    current: Option<(String, String)>,
}

/// The app's downloads: one runs, the others wait.
pub struct Downloads {
    host: Host,
    inner: Mutex<Inner>,
    quitting: AtomicBool,
}

const PRIVATE: &str = "Nothing is downloaded in a private deployment.";
/// Kept free on the disk beside the download.
const SPARE: u64 = 1_000_000_000;

impl Downloads {
    pub fn new(host: Host) -> Self {
        Downloads { host, inner: Mutex::default(), quitting: AtomicBool::new(false) }
    }

    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// [`Downloads::tell`] while `job` goes on: once it is being cancelled, only how it ended is told,
    /// so a page drawn anew never shows it running again.
    fn tell_of(&self, job: &Job, e: Event) {
        if job.cancel.load(Ordering::SeqCst) && !matches!(e.state, "done" | "failed" | "cancelled" | "unchecked") {
            return;
        }
        self.tell(e);
    }

    /// The person cancelled: what this run says of a download under way is forgotten now, not when the
    /// tool has ended.
    pub fn forget_running(&self, repo: &str, version: &str) {
        self.inner().last.retain(|e| !(e.repo.eq_ignore_ascii_case(repo) && e.version == version && !matches!(e.state, "done" | "failed" | "unchecked")));
    }

    /// Forget finished downloads `keep` says aren't so any more (their files changed or are gone).
    pub fn forget_done_unless(&self, keep: &dyn Fn(&Event) -> bool) {
        self.inner().last.retain(|e| e.state != "done" || keep(e));
    }

    fn tell(&self, e: Event) {
        {
            let mut i = self.inner();
            i.last.retain(|x| !(x.repo.eq_ignore_ascii_case(&e.repo) && x.version == e.version));
            if e.state != "cancelled" {
                i.last.push(e.clone());
            }
        }
        (self.host.emit)(&e);
    }

    /// Every download of this run that wasn't cancelled, as it was last told, and the downloads kept
    /// unchecked (also from an earlier run).
    pub fn now(&self) -> Vec<Event> {
        let (mut all, current) = {
            let i = self.inner();
            (i.last.clone(), i.current.clone())
        };
        for k in Kept::all(&self.host.place) {
            let running = current.as_ref().is_some_and(|(r, v)| r.eq_ignore_ascii_case(&k.repo) && *v == k.version);
            if !running && !all.iter().any(|e| e.repo.eq_ignore_ascii_case(&k.repo) && e.version == k.version) {
                all.push(k.event());
            }
        }
        all
    }

    /// "Remove what was downloaded": a download kept unchecked, by its own record, so nothing older
    /// (another revision, another download, another program's) is touched. The caller holds the
    /// version (nothing else runs for it).
    pub fn remove_kept(&self, repo: &str, version: &str) -> Result<(), String> {
        let k = Kept::load(&self.host.place, repo, version).ok_or("Nothing downloaded for this version is kept here.")?;
        k.left.undo_in(Some(&k.commit));
        k.forget(&self.host.place);
        self.inner().last.retain(|e| !(e.repo.eq_ignore_ascii_case(repo) && e.version == version));
        Ok(())
    }

    /// Download `job`, after those already waiting.
    pub fn add(self: &Arc<Self>, job: Job) {
        self.tell(job.event("queued"));
        let mut i = self.inner();
        i.queue.push_back(job);
        if i.working {
            return;
        }
        i.working = true;
        drop(i);
        let me = Arc::clone(self);
        std::thread::spawn(move || loop {
            let job = {
                let mut i = me.inner();
                let next = i.queue.pop_front();
                if next.is_none() {
                    i.working = false;
                    return;
                }
                next
            };
            if let Some(job) = job {
                // A fault in one download isn't the end of the others.
                me.inner().current = Some((job.plan.repo.to_ascii_lowercase(), job.version.clone()));
                let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| me.run_one(&job))).unwrap_or_else(|_| job.failed("Something went wrong in the app."));
                me.inner().current = None;
                // Free again before the page hears of it: the next step may follow at once.
                drop(job);
                me.tell(e);
            }
        });
    }

    /// Take a waiting download off the list (one that runs is stopped by its `cancel`).
    pub fn forget_waiting(&self, repo: &str, version: &str) {
        let mut gone = Vec::new();
        {
            let mut i = self.inner();
            let (out, keep): (VecDeque<Job>, VecDeque<Job>) = std::mem::take(&mut i.queue).into_iter().partition(|j| j.plan.repo.eq_ignore_ascii_case(repo) && j.version == version);
            i.queue = keep;
            gone.extend(out);
        }
        for j in gone {
            let e = j.event("cancelled");
            drop(j);
            self.tell(e);
        }
    }

    /// Forget a finished download: the person chose another file for this version, which came from
    /// elsewhere. One that waits or runs goes on.
    pub fn forget_ended(&self, repo: &str, version: &str) {
        self.inner().last.retain(|e| !(e.repo.eq_ignore_ascii_case(repo) && e.version == version && matches!(e.state, "done" | "failed")));
    }

    /// The app is quitting: stop everything, a set-up too, and wait until it has, a few seconds at most.
    pub fn quit(&self) {
        self.quitting.store(true, Ordering::SeqCst);
        let until = Instant::now() + Duration::from_secs(3);
        while (self.inner().working || SETTING_UP.load(Ordering::SeqCst)) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    pub fn is_quitting(&self) -> bool {
        self.quitting.load(Ordering::SeqCst)
    }

    /// Why this download must not go on, if so.
    fn stop(&self, job: &Job) -> Option<Stop> {
        if self.is_quitting() {
            Some(Stop::Quitting)
        } else if !(self.host.public_now)() {
            Some(Stop::Private)
        } else if job.cancel.load(Ordering::SeqCst) {
            Some(Stop::Cancelled)
        } else {
            None
        }
    }

    /// Whether the person still wants the swarm used: both switches on.
    fn sharing(&self, job: &Job) -> bool {
        job.share && (self.host.share_now)()
    }

    fn stopped(job: &Job, why: Stop) -> Event {
        match why {
            Stop::Private => job.failed(PRIVATE),
            _ => job.event("cancelled"),
        }
    }

    fn run_one(&self, job: &Job) -> Event {
        let h = &self.host;
        if let Some(why) = self.stop(job) {
            return Self::stopped(job, why);
        }
        // Kept unchecked from before: the check comes first, and nothing whole is fetched again.
        if let Some(kept) = Kept::load(&h.place, &job.plan.repo, &job.version) {
            match self.verify(job, &kept, false) {
                Verdict::End(e) => return e,
                Verdict::Removed(_, why) if job.check_only => return job.failed(format!("What was downloaded isn't what Hugging Face publishes, so it was removed. {} Press Download to get it again.", why.trim())),
                Verdict::Removed(..) => {}
            }
        } else if job.check_only {
            return job.failed("Nothing downloaded for this version is kept here any more. Press Download.");
        }
        let plan = &job.plan;
        if !plan.checkable {
            return job.failed("Hugging Face doesn't publish a fingerprint for every file of this version, so OpenHydra doesn't download it: what arrived couldn't be checked.");
        }
        let Some(tool) = (h.tool)() else { return job.failed("The download tool isn't set up on this computer any more. Press Download to set it up again.") };
        let dir = repo_dir(&h.hub, &plan.repo);
        let blobs = dir.join("blobs");
        let snap_now = snapshot(&h.hub, &plan.repo);
        let had: HashSet<&str> = plan.files.iter().filter(|f| snap_now.as_ref().is_some_and(|s| in_snapshot(s, f))).map(|f| f.path.as_str()).collect();
        let missing: u64 = plan.files.iter().filter(|f| !had.contains(f.path.as_str())).map(|f| f.size).sum();
        let _ = std::fs::create_dir_all(&h.place.root);
        let swarm = through_pirate_face(plan, self.sharing(job));
        let one = swarm && same_disk(&h.hub, &h.place.root);
        if let Some(why) = no_room(missing, swarm, one, (h.free)(&h.hub), if swarm && !one { (h.free)(&h.place.root) } else { None }) {
            return job.failed(why);
        }
        let paths: Vec<&str> = plan.files.iter().map(|f| f.path.as_str()).collect();
        let left = Left {
            pid: 0,
            shas: plan.files.iter().filter_map(|f| f.sha256.clone()).collect(),
            before: std::fs::read_dir(&blobs).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok()).collect(),
            blobs,
            files: plan.files.iter().map(|f| (f.path.clone(), f.size)).collect(),
            was: Some(Before::now(&dir, &paths)),
        };
        let _ = std::fs::remove_dir_all(h.place.swarm());

        let mut through = through_pirate_face(plan, self.sharing(job));
        let mut lines: Vec<String> = Vec::new();
        let mut most = 0u64;
        loop {
            let mut cmd = tool_command(&tool, &h.place, &h.hub);
            cmd.args(tool_args(plan, self.sharing(job)));
            if through {
                // Joining the swarm: BitTorrent's public network (DHT) helps find the people in it.
                cmd.env_remove("PF_NO_DHT");
            } else {
                // Not through Pirate Face: it isn't asked, no swarm is joined, no DHT node runs.
                cmd.env("PF_DISABLE", "1");
            }
            let from_swarm = through;
            let mut parts = Seen::new();
            let mut seen: VecDeque<(Instant, u64)> = VecDeque::new();
            let mut last_told: Option<Instant> = None;
            let mut tick = |said: &[String]| {
                let stop = self.stop(job);
                if stop.is_some() {
                    return stop;
                }
                let t = told(said);
                if t.stood_in {
                    return Some(Stop::StoodIn);
                }
                // Switched off while it runs: the rest comes plainly from Hugging Face.
                if from_swarm && !self.sharing(job) {
                    return Some(Stop::Switched);
                }
                if last_told.is_some_and(|at| at.elapsed() < Duration::from_millis(500)) {
                    return None;
                }
                last_told = Some(Instant::now());
                // The tool would wait a minute for the swarm again with every file that is left.
                if from_swarm && t.hf_why == Some(HfWhy::Stalled) && t.swarm + t.hf < plan.files.len() - had.len() {
                    return Some(Stop::Stalled);
                }
                let via_swarm = from_swarm && !t.now_hf;
                let done = arrived(plan, &h.hub, &h.place.swarm(), &left.before, via_swarm, &mut parts).map(|n| {
                    most = most.max(n);
                    most
                });
                let total = plan.size();
                // Over the last ten seconds: the bytes reach the disk in pieces. Nothing to speak of
                // (a few small files): no speed and no time left.
                let speed = done.and_then(|n| {
                    let now = Instant::now();
                    seen.push_back((now, n));
                    while seen.len() > 2 && now - seen[0].0 > Duration::from_secs(10) {
                        seen.pop_front();
                    }
                    let (at, was) = seen[0];
                    let s = (now - at).as_secs_f64();
                    Some((n - was) as f64 / s).filter(|v| s >= 1.5 && *v >= 10_000.0).map(|v| v as u64)
                });
                let eta = match (done, total, speed) {
                    (Some(d), Some(t), Some(s)) => Some(t.saturating_sub(d) / s),
                    _ => None,
                };
                let finding = via_swarm && done == Some(0);
                self.tell_of(job, Event { done, speed, eta, via: if via_swarm { "swarm" } else { "hf" }, ..job.event(if finding { "finding" } else { "running" }) });
                None
            };
            let mut started = |pid: u32| write_note(&h.place, &Left { pid, blobs: left.blobs.clone(), shas: left.shas.clone(), before: left.before.clone(), files: left.files.clone(), was: left.was.clone() });
            let ended = run(cmd, h.grace, &mut started, &mut tick);
            clean(&h.place, &left);
            let ended = match ended {
                Ok(e) => e,
                Err(e) => {
                    left.restore_main();
                    return job.failed(format!("The download tool couldn't be started: {}.", one_line(&e.to_string())));
                }
            };
            lines.extend(ended.said.iter().cloned());
            if told(&ended.said).stood_in {
                left.undo();
                return job.failed(STOOD_IN);
            }
            if ended.stopped.is_some() {
                clean_halves(&left);
            }
            if through && (ended.ok || matches!(ended.stopped, Some(Stop::Stalled | Stop::Switched))) {
                let _ = std::fs::write(h.place.swarm_used(), "");
            }
            match ended.stopped {
                Some(Stop::Stalled | Stop::Switched) => through = false,
                Some(why) => return Self::stopped(job, why),
                None if !ended.ok => {
                    left.restore_main();
                    return job.failed(self.failure(&tool, &ended.said, &dir));
                }
                None => break,
            }
        }

        // Every file, compared with what Hugging Face publishes for the commit it is of, before
        // anything else is offered.
        let commit = std::fs::read_to_string(dir.join("refs").join("main")).ok().map(|c| c.trim().to_string()).filter(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()));
        let Some(commit) = commit else {
            left.undo();
            return job.failed("The download tool finished, but the model isn't in this computer's Hugging Face cache.");
        };
        let t = told(&lines);
        let fetched = plan.files.len() - had.len();
        let from_swarm = t.swarm.min(fetched);
        let kept = Kept {
            repo: plan.repo.clone(),
            version: job.version.clone(),
            commit,
            weights: plan.weights.clone(),
            files: plan.files.iter().map(|f| (f.path.clone(), f.size, f.sha256.clone(), f.git_oid.clone())).collect(),
            left: Left { pid: 0, ..left },
            from_swarm,
            // The tool names every file the swarm gave; the others came from Hugging Face.
            from_hf: fetched - from_swarm,
            had: had.len(),
            hf_why: t.hf_why,
        };
        // Before the check: a crash during it leaves a download kept unchecked, not a stray one.
        kept.save(&h.place);
        match self.verify(job, &kept, true) {
            Verdict::End(e) => e,
            Verdict::Removed(state, why) => {
                let why = why.trim();
                match state {
                    _ if fetched == 0 => job.failed(format!("This version is in this computer's Hugging Face cache already, but it isn't the published one. {why}")),
                    FileState::Failed => job.failed(format!("What arrived couldn't be checked, so it was removed. {why} Try again.")),
                    _ => job.failed(format!("What arrived isn't what Hugging Face publishes, so it was removed. {why} Try again.")),
                }
            }
        }
    }

    /// Check `kept` (every file, against Hugging Face, for its commit). Hugging Face couldn't be asked:
    /// tried again by itself after each of [`Host::check_pauses`], saying so; still not, or stopped
    /// meanwhile (Cancel, quit, private deployment, Hugging Face switched off): kept unchecked, with
    /// `refs/main` back as it was. Checked: `refs/main` on its commit (`fresh`: the tool left it there).
    /// Not what is published: removed.
    fn verify(&self, job: &Job, kept: &Kept, fresh: bool) -> Verdict {
        let h = &self.host;
        let plan = kept.plan();
        let snap = kept.left.repo().map(|r| r.join("snapshots").join(&kept.commit)).unwrap_or_default();
        let unchecked = || {
            kept.left.restore_main_from(&kept.commit);
            kept.save(&h.place);
            Verdict::End(kept.event())
        };
        let halted = || self.stop(job).is_some() || !(h.hf_now)();
        let mut pauses = h.check_pauses.iter();
        loop {
            if halted() {
                return unchecked();
            }
            let mut last: Option<Instant> = None;
            let mut progress = |done: u64, total: u64| {
                if halted() {
                    // Ends the reading: also on quitting and on a switch to a private deployment.
                    job.cancel.store(true, Ordering::SeqCst);
                }
                if done < total && last.is_some_and(|at| at.elapsed() < Duration::from_millis(250)) {
                    return;
                }
                last = Some(Instant::now());
                self.tell_of(job, Event { done: Some(done), total: Some(total), ..job.event("checking") });
            };
            let c = (h.check)(&plan, &job.version, &snap, &kept.commit, &mut progress, &job.cancel);
            match c.state {
                FileState::Done => {
                    if !fresh {
                        kept.left.set_main(&kept.commit);
                    }
                    kept.forget(&h.place);
                    return Verdict::End(Event { done: plan.size(), from_swarm: kept.from_swarm, from_hf: kept.from_hf, had: kept.had, hf_why: kept.hf_why, ..job.event("done") });
                }
                // Stopped while it read: the files are whole; kept as when Hugging Face can't be asked.
                FileState::Cancelled | FileState::PrivateDeployment => return unchecked(),
                FileState::Unanswered => {
                    let Some(pause) = pauses.next() else { return unchecked() };
                    self.tell_of(job, Event { why: "Downloaded. Waiting for Hugging Face to check it…".into(), kept: kept.folder(), ..job.event("waiting_check") });
                    let until = Instant::now() + *pause;
                    while Instant::now() < until {
                        if halted() {
                            return unchecked();
                        }
                        std::thread::sleep(TICK.min(until.saturating_duration_since(Instant::now())));
                    }
                }
                state => {
                    // Not checked: not kept either, and nothing that was there before is touched.
                    kept.left.undo_in(if fresh { None } else { Some(&kept.commit) });
                    kept.forget(&h.place);
                    return Verdict::Removed(state, c.why);
                }
            }
        }
    }

    /// Why the tool failed. When it said nothing that explains it, whether it still runs: a damaged
    /// set-up (a file of it removed or broken) is then offered again, since every download would end
    /// the same way (18 Dec 2026).
    fn failure(&self, tool: &Tool, said: &[String], model: &Path) -> String {
        if said.iter().any(|l| l.starts_with("error: ")) {
            return tool_failure(said, model, &self.host.hub);
        }
        let mut c = tool_command(tool, &self.host.place, &self.host.hub);
        c.arg("--version");
        let until = Instant::now() + Duration::from_secs(30);
        let answers = run(c, Duration::from_secs(1), &mut |_| {}, &mut |_| (Instant::now() > until).then_some(Stop::TooLong)).is_ok_and(|e| e.ok && e.said.iter().any(|l| *l == format!("pf {PF_TOOL}")));
        if answers {
            return tool_failure(said, model, &self.host.hub);
        }
        let _ = std::fs::remove_file(self.host.place.installed());
        "The download tool on this computer is damaged. Press Download to set it up again.".into()
    }
}

/// Why there isn't room for `missing` bytes, if so. The swarm's copy (`swarm`) is whole in the app's own
/// folder before the tool makes the one in the cache from it: on one disk (`one`) both, else each disk
/// its own (18 Dec 2026: only the cache's disk was looked at, for both). `hub` and `own`: the free bytes
/// of the cache's disk and of the app folder's.
fn no_room(missing: u64, swarm: bool, one: bool, hub: Option<u64>, own: Option<u64>) -> Option<String> {
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    if missing == 0 {
        return None;
    }
    let need = missing * if swarm && one { 2 } else { 1 } + SPARE;
    if let Some(free) = hub.filter(|f| *f < need) {
        return Some(format!("It needs {} free while it downloads. This disk has {}.", gb(need), gb(free)));
    }
    let need = missing + SPARE;
    own.filter(|f| swarm && !one && *f < need).map(|free| format!("It also needs {} free on the disk OpenHydra's own folder is on, for the swarm's copy. That disk has {}.", gb(need), gb(free)))
}

/// Pirate Face answered one of the tool's requests in Hugging Face's place.
const STOOD_IN: &str = "Hugging Face didn't answer the download tool for a moment, and Pirate Face answered in its place. OpenHydra keeps only what Hugging Face itself publishes, so what arrived was removed. Try again.";

/// The tool set up in `place`, for [`Host::tool`].
pub fn tool_of(place: &Place) -> Option<Tool> {
    place.ready().then(|| Tool::real(place))
}

#[cfg(test)]
mod tests {
    use super::*;
    use openhydra_agent::discover::Discover;

    #[test]
    fn which_computers_it_is_set_up_on() {
        let name = |os, arch, mac| covered(os, arch, mac).map(|f| f.name);
        assert_eq!(name("macos", "aarch64", Some(26)), Some("uv-aarch64-apple-darwin.tar.gz"));
        assert_eq!(name("macos", "x86_64", Some(15)), Some("uv-x86_64-apple-darwin.tar.gz"));
        assert_eq!(name("linux", "x86_64", None), Some("uv-x86_64-unknown-linux-gnu.tar.gz"));
        assert_eq!(name("linux", "aarch64", None), Some("uv-aarch64-unknown-linux-gnu.tar.gz"));
        assert_eq!(name("windows", "x86_64", None), Some("uv-x86_64-pc-windows-msvc.zip"));
        // libtorrent has no file for these.
        for (os, arch, mac) in [("macos", "aarch64", Some(14)), ("macos", "aarch64", None), ("windows", "aarch64", None), ("linux", "riscv64", None), ("freebsd", "x86_64", None)] {
            assert_eq!(name(os, arch, mac), None, "{os} {arch} {mac:?}");
        }
        for f in UV_FILES {
            assert!(f.sha256.len() == 64 && f.sha256.bytes().all(|b| b.is_ascii_hexdigit()) && f.inside.ends_with(if f.os == "windows" { "uv.exe" } else { "/uv" }));
        }
    }

    #[test]
    fn the_lock_names_the_tool_at_its_version_and_hashes_everything() {
        assert!(LOCK.contains(&format!("\npirateface=={PF_TOOL} ")), "data/pf-lock.txt and discover.rs PF_TOOL differ");
        let reqs: Vec<&str> = LOCK.split("\n").filter(|l| l.starts_with(|c: char| c.is_ascii_lowercase())).collect();
        assert!(reqs.len() > 15 && reqs.iter().all(|r| r.contains("==") && r.ends_with('\\')), "each at one version, with hashes after it");
        for r in LOCK.split("\n").collect::<Vec<_>>().windows(2).filter(|w| w[0].starts_with(|c: char| c.is_ascii_lowercase())) {
            assert!(r[1].trim_start().starts_with("--hash=sha256:"), "{}", r[0]);
        }
        assert!(!LOCK.lines().any(|l| !l.starts_with('#') && (l.contains("://") || l.contains("--index"))), "no other place to fetch from");
    }

    #[test]
    fn the_persons_uv_is_used_only_when_new_enough() {
        assert_eq!(uv_version("uv 0.11.26 (396ef7ce4 2026-06-30 aarch64-apple-darwin)"), Some((0, 11, 26)));
        assert_eq!(uv_version("uv 0.13.15"), Some((0, 13, 15)));
        for bad in ["", "uv", "uvx 0.13.15", "uv 0.13", "uv x.y.z"] {
            assert_eq!(uv_version(bad), None, "{bad}");
        }
        assert!(!uv_ok(Path::new("/nowhere/uv")));
    }

    // Lines of pf 0.3.5, from real runs of 16 Dec 2026 (the stalled one made up from its source).
    fn lines(s: &str) -> Vec<String> {
        s.lines().map(str::to_string).collect()
    }

    #[test]
    fn where_files_came_from_is_read_from_the_tools_own_lines() {
        let t = told(&lines("swarm   mlx-community/SmolLM-135M-Instruct-4bit  9 files, 79.2 MB\nfile    config.json  0.8 kB  fingerprint matches Hugging Face\nfile    model.safetensors  75.8 MB  fingerprint matches Hugging Face\nfiles   2 from the swarm\n/x/config.json"));
        assert_eq!(t, Told { swarm: 2, ..Told::default() });
        let t = told(&lines("swarm   Qwen/Qwen2.5-0.5B-Instruct-GGUF  1 files, 491.4 MB\nhf      qwen2.5-0.5b-instruct-q4_k_m.gguf  from Hugging Face (not in the torrent)"));
        assert_eq!(t, Told { hf: 1, hf_why: Some(HfWhy::NotInTorrent), now_hf: true, swarm: 0, stood_in: false });
        let t = told(&lines("file    a.json  0.8 kB  fingerprint matches Hugging Face\nhf      b.safetensors  from Hugging Face (stalled for 60s)\nfiles   1 from the swarm, 1 from Hugging Face"));
        assert_eq!((t.swarm, t.hf, t.hf_why), (1, 1, Some(HfWhy::Stalled)));
        for why in ["Pirate Face unreachable", "no peer sent the file list in time", "not in the cached index"] {
            assert_eq!(told(&lines(&format!("hf      b  from Hugging Face ({why})"))).hf_why, Some(HfWhy::NoAnswer));
        }
        assert!(told(&lines("hf      a/b  isn't on Pirate Face yet, using Hugging Face")).now_hf);
        // Nothing it says elsewhere counts.
        assert_eq!(told(&lines("profile x\n/tmp/file    x  fingerprint matches Hugging Face\nswarm   a/b  1 files")), Told::default());
    }

    #[test]
    fn why_it_failed_in_plain_words() {
        let why = |s: &str| tool_failure(&lines(s), Path::new("/nowhere/hub/models--a--b"), Path::new("/nowhere/hub"));
        assert_eq!(why("swarm   a/b  1 files\nerror: [Errno 28] No space left on device"), "This computer's disk is full.");
        assert!(why("error: 401 Client Error. (Request ID: x)\n\nCannot access gated repo for url https://huggingface.co/x.\nAccess to model x is restricted.").starts_with("Its licence must be accepted on Hugging Face first."));
        assert_eq!(why("error: a/b has no file x.gguf"), "Hugging Face doesn't have this file now.");
        assert!(why("error: [Errno 8] nodename nor servname provided, or not known").starts_with("Hugging Face couldn't be reached."));
        assert_eq!(why("error: something \u{1b}[31mnew\tbroke."), "The download tool stopped: something [31mnew broke.");
        assert_eq!(why(""), "The download tool stopped without saying why.");
        assert!(why(&format!("error: {}", "word ".repeat(200))).len() < 220);
        assert_eq!(setup_failure(&lines("error: Failed to fetch: `https://pypi.org/simple/click/`\n  Caused by: dns error")), NO_CONNECTION);
        assert!(setup_failure(&lines("  x Failed to download `click==8.5.1`\n  Hash mismatch for `click==8.5.1`")).contains("isn't the one OpenHydra expects"));
        assert_eq!(setup_failure(&lines("error: No such thing")), "It stopped with: error: No such thing.");
    }

    // ── A stand-in for the tool ──

    const REPO: &str = "org/Model-GGUF";
    const FILE: &str = "model-Q4_K_M.gguf";
    const BYTES: &[u8] = b"the real file, published by the model's maker";
    const COMMIT: &str = "1234567890123456789012345678901234567890";

    fn sha(b: &[u8]) -> String {
        let f = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(f.path(), b).unwrap();
        openhydra_agent::weights::hash_file(f.path(), &AtomicBool::new(false), &mut |_, _| {}).unwrap()
    }

    /// A Hugging Face with one repository of `files`, and a Pirate Face that lists them in one torrent.
    fn finder(files: &[(&str, &[u8])], public: &Arc<AtomicBool>) -> &'static Discover {
        // Weights (and anything not `.json`) in LFS with a SHA-256; a `.json` file a git file.
        let list: Vec<_> = files
            .iter()
            .map(|(p, b)| if p.ends_with(".json") { serde_json::json!({"type":"file","oid":openhydra_agent::weights_check::git_blob_id(b),"size":b.len(),"path":p}) } else { serde_json::json!({"type":"file","oid":"0".repeat(40),"size":b.len(),"lfs":{"oid":sha(b),"size":b.len()},"path":p}) })
            .collect();
        // The file list, or the fingerprints of the files a form asks about.
        let hf = move |form: Option<&str>| {
            let asked = list.iter().filter(|f| form.is_none_or(|x| x.contains(f["path"].as_str().unwrap()))).collect::<Vec<_>>();
            serde_json::to_vec(&asked).unwrap()
        };
        let of: Vec<_> = files.iter().map(|(p, b)| serde_json::json!({"path":p,"sha256":sha(b)})).collect();
        let pf = serde_json::json!({"repoId":REPO,"seeders":3,"quant":"0298326ff663d71b9399b38db1b9266d","files":of}).to_string().into_bytes();
        let p = Arc::clone(public);
        Box::leak(Box::new(Discover::new(Arc::new(move |q| Ok((200, hf(q.form.as_deref())))), Arc::new(move |_| Ok((200, pf.clone()))), Box::new(move || p.load(Ordering::SeqCst)))))
    }

    struct Rig {
        dir: tempfile::TempDir,
        d: Arc<Downloads>,
        finder: &'static Discover,
        events: Arc<Mutex<Vec<Event>>>,
        public: Arc<AtomicBool>,
        /// The two switches, as the settings say.
        share: Arc<AtomicBool>,
        /// Hugging Face on in Discover.
        hf: Arc<AtomicBool>,
    }

    /// Downloads whose tool is a shell script ending in `does`. Before that it has `$files` and
    /// `$repo`, `$d` (the cache folder), `put <sha> <name> <text>` and `say <line>`.
    #[cfg(unix)]
    fn rig(files: &[(&str, &[u8])], does: &str) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("pf.sh");
        let head = format!(
            r#"echo "$@" >> "{args}"; env > "{env}"
files=; for a in "$@"; do case "$a" in --file=*) files="$files ${{a#--file=}}";; esac; repo="$a"; done
d="$HF_HUB_CACHE/models--$(echo "$repo" | sed 's,/,--,')"; mkdir -p "$d/blobs" "$d/refs" "$d/snapshots/{COMMIT}" "$PF_CACHE"
printf {COMMIT} > "$d/refs/main"
put() {{ printf '%s' "$3" > "$d/blobs/$1"; ln -sf "../../blobs/$1" "$d/snapshots/{COMMIT}/$2"; }}
say() {{ echo "$1" >&2; }}
"#,
            args = dir.path().join("args").display(),
            env = dir.path().join("env").display(),
        );
        std::fs::write(&script, head + does).unwrap();
        let public = Arc::new(AtomicBool::new(true));
        let finder = finder(files, &public);
        let events: Arc<Mutex<Vec<Event>>> = Arc::default();
        let share = Arc::new(AtomicBool::new(true));
        let hf = Arc::new(AtomicBool::new(true));
        let (ev, p, s, h) = (Arc::clone(&events), Arc::clone(&public), Arc::clone(&share), Arc::clone(&hf));
        let d = Downloads::new(Host {
            place: Place::new(dir.path().join("own")),
            hub: dir.path().join("hub"),
            tool: Box::new(move || Some(Tool { program: "/bin/sh".into(), first: vec![script.clone().into()] })),
            public_now: Box::new(move || p.load(Ordering::SeqCst)),
            share_now: Box::new(move || s.load(Ordering::SeqCst)),
            emit: Box::new(move |e| ev.lock().unwrap().push(e.clone())),
            check: Box::new(move |plan, version, snap, commit, progress, cancel| finder.check_download(plan, version, snap, commit, progress, cancel)),
            free: Box::new(|_| Some(500_000_000_000)),
            grace: Duration::from_millis(300),
            hf_now: Box::new(move || h.load(Ordering::SeqCst)),
            check_pauses: vec![Duration::from_millis(30); 3],
        });
        Rig { dir, d: Arc::new(d), finder, events, public, share, hf }
    }

    /// [`rig`] for the repository `repo`.
    #[cfg(unix)]
    fn rig_named(repo: &'static str, files: &[(&str, &[u8])], does: &str) -> Rig {
        rig_says(repo, files, does, &Arc::default())
    }

    /// [`rig_named`] whose Hugging Face answers a request for a commit's fingerprints with `says`, when
    /// set: a status and a body.
    #[cfg(unix)]
    fn rig_says(repo: &'static str, files: &[(&str, &[u8])], does: &str, says: &Arc<Mutex<Option<(u16, String)>>>) -> Rig {
        let mut r = rig(files, does);
        let pf: Vec<_> = files.iter().map(|(p, b)| serde_json::json!({"path":p,"sha256":sha(b)})).collect();
        let pf = serde_json::json!({"repoId":repo,"seeders":3,"quant":"0298326ff663d71b9399b38db1b9266d","files":pf}).to_string().into_bytes();
        let list: Vec<_> = files.iter().map(|(p, b)| if p.ends_with(".json") { serde_json::json!({"type":"file","oid":openhydra_agent::weights_check::git_blob_id(b),"size":b.len(),"path":p}) } else { serde_json::json!({"type":"file","oid":"0".repeat(40),"size":b.len(),"lfs":{"oid":sha(b),"size":b.len()},"path":p}) }).collect();
        let (p, says) = (Arc::clone(&r.public), Arc::clone(says));
        let hf = move |q: &openhydra_agent::weights_check::Request| {
            let at_commit = q.url.contains("/paths-info/") && !q.url.ends_with("/paths-info/main");
            if let Some((status, body)) = says.lock().unwrap().clone().filter(|_| at_commit) {
                return Ok((status, body.into_bytes()));
            }
            let asked: Vec<_> = list.iter().filter(|f| q.form.as_deref().is_none_or(|x| x.contains(f["path"].as_str().unwrap()))).collect();
            Ok((200, serde_json::to_vec(&asked).unwrap()))
        };
        let finder: &'static Discover = Box::leak(Box::new(Discover::new(Arc::new(hf), Arc::new(move |_| Ok((200, pf.clone()))), Box::new(move || p.load(Ordering::SeqCst)))));
        Arc::get_mut(&mut r.d).unwrap().host.check = Box::new(move |plan, version, snap, commit, progress, cancel| finder.check_download(plan, version, snap, commit, progress, cancel));
        r.finder = finder;
        r
    }

    #[cfg(unix)]
    impl Downloads {
        /// Another app's view of the same folders (as after a restart).
        fn new_like(r: &Rig) -> Downloads {
            Downloads::new(Host {
                place: Place::new(r.path("own")),
                hub: r.path("hub"),
                tool: Box::new(|| None),
                public_now: Box::new(|| true),
                share_now: Box::new(|| true),
                emit: Box::new(|_| {}),
                check: Box::new(|_, _, _, _, _, _| FileCheck::new(FileState::Failed, "")),
                free: Box::new(|_| None),
                grace: Duration::ZERO,
                hf_now: Box::new(|| true),
                check_pauses: vec![],
            })
        }
    }

    /// A test that fails doesn't leave its stand-in running for good.
    impl Drop for Rig {
        fn drop(&mut self) {
            self.d.quit();
        }
    }

    #[cfg(unix)]
    impl Rig {
        fn job(&self, version: &str) -> Job {
            self.job_of(REPO, version)
        }
        fn job_of(&self, repo: &str, version: &str) -> Job {
            self.finder.model(repo, true, true);
            let run = self.finder.begin(repo, version).expect("free");
            Job { plan: self.finder.plan(repo, version).unwrap(), version: version.into(), share: true, check_only: false, cancel: Arc::clone(&run.cancel), hold: Box::new(run) }
        }
        fn path(&self, p: &str) -> PathBuf {
            self.dir.path().join(p)
        }
        fn read(&self, p: &str) -> String {
            std::fs::read_to_string(self.path(p)).unwrap_or_default()
        }
        fn blobs(&self) -> PathBuf {
            repo_dir(&self.path("hub"), REPO).join("blobs")
        }
        fn wait(&self, what: &str, f: impl Fn(&[Event]) -> bool) {
            // Long, for a busy computer: it returns as soon as it is so.
            for _ in 0..6000 {
                if f(&self.events.lock().unwrap()) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("{what}: {:#?}", self.events.lock().unwrap());
        }
        fn end(&self, version: &str) -> Event {
            let over = |e: &Event| e.version == version && matches!(e.state, "done" | "failed" | "cancelled" | "unchecked");
            self.wait("an end", |ev| ev.iter().any(over));
            self.events.lock().unwrap().iter().rfind(|e| over(e)).cloned().unwrap()
        }
        fn states(&self, version: &str) -> Vec<&'static str> {
            let mut s: Vec<_> = self.events.lock().unwrap().iter().filter(|e| e.version == version).map(|e| e.state).collect();
            s.dedup();
            s
        }
    }

    /// The file's bytes and SHA-256 for a script.
    fn put_it() -> String {
        format!("put {} {FILE} \"{}\"\n", sha(BYTES), std::str::from_utf8(BYTES).unwrap())
    }

    #[cfg(unix)]
    #[test]
    fn a_download_from_hugging_face_is_checked_and_says_so() {
        let r = rig(&[(FILE, BYTES)], &format!("say 'swarm   {REPO}  1 files, 45 B'\nsay 'hf      {FILE}  from Hugging Face (not in the torrent)'\nsleep 0.7\n{}say 'files   1 from Hugging Face'\necho $d/x", put_it()));
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.had, e.hf_why, e.done, e.total), ("done", 0, 1, 0, Some(HfWhy::NotInTorrent), Some(45), Some(45)), "{e:?}");
        assert_eq!(r.states("Q4_K_M"), ["queued", "running", "checking", "done"], "one file: it never says it looks for people");
        assert!(r.events.lock().unwrap().iter().filter(|e| e.state == "running").all(|e| e.via == "hf"));
        // Accepted for Ollama, and free for the next step.
        let v = r.finder.verified(REPO, "Q4_K_M").unwrap();
        assert_eq!(v.sha256, [sha(BYTES)]);
        assert!(r.finder.begin(REPO, "Q4_K_M").is_some());
        // The arguments, as a list; the settings; no key, token or setting of the person's.
        assert_eq!(r.read("args"), format!("download --file={FILE} -- {REPO}\n"));
        let env = r.read("env");
        for want in ["PF_NO_STAR_HINT=1", "PF_NO_RESCUE=1", "PF_NO_DHT=1", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1", "HF_HUB_DISABLE_XET=1", &format!("HF_HUB_CACHE={}", r.path("hub").display()), &format!("XDG_CONFIG_HOME={}", r.path("own/empty").display())] {
            assert!(env.lines().any(|l| l == want), "{want}");
        }
        // 18 Dec 2026: the tool gets this version from Hugging Face all the same, so Pirate Face isn't
        // asked and no swarm sees this computer's address.
        assert!(env.lines().any(|l| l == "PF_DISABLE=1"));
        assert!(!env.contains("PIRATEFACE_KEY") && !env.contains("HF_TOKEN"));
        assert!(!r.path("own/swarm").exists() && !r.path("own/running.json").exists());
        // Again: it is here already.
        r.events.lock().unwrap().clear();
        std::fs::write(r.path("pf.sh"), "exit 0").unwrap();
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.had), ("done", 0, 0, 1));
    }

    #[cfg(unix)]
    #[test]
    fn a_download_from_the_swarm_and_one_the_swarm_dropped() {
        let (a, b): (&[u8], &[u8]) = (b"part one", b"part two");
        let (one, two) = ("m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf");
        let both = format!("put {} {one} 'part one'\nput {} {two} 'part two'\n", sha(a), sha(b));
        let r = rig(&[(one, a), (two, b)], &format!("say 'swarm   {REPO}  2 files, 16 B'\nsleep 0.7\nsay 'file    {one}  0.0 kB  fingerprint matches Hugging Face'\nsay 'file    {two}  0.0 kB  fingerprint matches Hugging Face'\n{both}say 'files   2 from the swarm'"));
        let job = r.job("Q4_K_M");
        assert_eq!(job.plan.swarm, Some(true));
        r.d.add(job);
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.hf_why), ("done", 2, 0, None), "{e:?}");
        assert_eq!(r.states("Q4_K_M"), ["queued", "finding", "checking", "done"]);
        assert_eq!(r.read("args"), format!("download --file={one} --file={two} -- {REPO}\n"), "one version, never the whole repository");
        assert!(!r.read("env").contains("PF_DISABLE"));
        // 18 Dec 2026 (owner): joining the swarm may use BitTorrent's public network.
        assert!(!r.read("env").contains("PF_NO_DHT"));
        // The swarm stops sending the second one.
        let r = rig(&[(one, a), (two, b)], &format!("say 'file    {one}  0.0 kB  fingerprint matches Hugging Face'\nsay 'hf      {two}  from Hugging Face (stalled for 60s)'\nsleep 0.7\n{both}say 'files   1 from the swarm, 1 from Hugging Face'"));
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.hf_why), ("done", 1, 1, Some(HfWhy::Stalled)));
        assert_eq!(r.read("args").lines().count(), 1, "it was the last file: the tool goes on");
        // It stops with the first: the tool isn't left to wait for the swarm again with each file.
        let r = rig(&[(one, a), (two, b)], &format!("if [ -z \"$PF_DISABLE\" ]; then say 'hf      {one}  from Hugging Face (stalled for 60s)'; sleep 60; fi\n{both}"));
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.hf_why), ("done", 0, 2, Some(HfWhy::Stalled)));
        assert_eq!(r.read("args").lines().count(), 2);
    }

    /// The tool gets nothing from a swarm it may send nothing to (see [`through_pirate_face`]).
    #[cfg(unix)]
    #[test]
    fn with_sharing_off_no_swarm_is_joined() {
        let (a, b): (&[u8], &[u8]) = (b"part one", b"part two");
        let (one, two) = ("m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf");
        let r = rig(&[(one, a), (two, b)], &format!("sleep 0.7\nput {} {one} 'part one'\nput {} {two} 'part two'\n", sha(a), sha(b)));
        let mut job = r.job("Q4_K_M");
        assert_eq!(job.plan.swarm, Some(true));
        job.share = false;
        r.d.add(job);
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.hf_why), ("done", 0, 2, None));
        assert!(r.read("env").lines().any(|l| l == "PF_DISABLE=1"));
        assert_eq!(r.read("args"), format!("download --no-upload --file={one} --file={two} -- {REPO}\n"));
        assert!(r.events.lock().unwrap().iter().all(|e| e.via != "swarm" && e.state != "finding"));
        // Nor for a file the tool would take from Hugging Face all the same.
        let r = rig(&[(FILE, BYTES)], &put_it());
        let mut job = r.job("Q4_K_M");
        job.share = false;
        r.d.add(job);
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert!(r.read("env").lines().any(|l| l == "PF_DISABLE=1"));
    }

    #[cfg(unix)]
    #[test]
    fn a_version_not_on_pirate_face_never_goes_through_it() {
        let r = rig(&[(FILE, BYTES)], &put_it());
        let mut job = r.job("Q4_K_M");
        job.plan.swarm = None;
        r.d.add(job);
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.hf_why), ("done", 0, 1, None));
        assert!(r.read("env").lines().any(|l| l == "PF_DISABLE=1"), "the tool's part that asks Pirate Face and joins swarms is off");
        assert!(r.read("env").lines().any(|l| l == "PF_NO_DHT=1"), "and no DHT node runs");
        assert_eq!(r.read("args"), format!("download --file={FILE} -- {REPO}\n"));
    }

    #[cfg(unix)]
    #[test]
    fn a_failure_says_the_tools_reason_and_leaves_nothing_unfinished() {
        let part = format!("printf half > \"$d/blobs/{}.0badc0de.incomplete\"; mkdir -p \"$PF_CACHE/t\"; echo x > \"$PF_CACHE/t/{FILE}\"\n", sha(BYTES));
        let r = rig(&[(FILE, BYTES)], &format!("{part}say 'error: [Errno 28] No space left on device'; exit 1"));
        // Another program's unfinished file of the same model was there before: left alone.
        std::fs::create_dir_all(r.blobs()).unwrap();
        let theirs = r.blobs().join(format!("{}.11111111.incomplete", sha(BYTES)));
        std::fs::write(&theirs, "x").unwrap();
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.why.as_str()), ("failed", "This computer's disk is full."));
        assert_eq!(unfinished(&r.blobs()), [theirs.file_name().unwrap().to_str().unwrap()]);
        assert!(!r.path("own/swarm").exists());
        assert!(r.finder.verified(REPO, "Q4_K_M").is_none());
        // And one that can't even start.
        let mut d = rig(&[(FILE, BYTES)], "");
        Arc::get_mut(&mut d.d).unwrap().host.tool = Box::new(|| Some(Tool { program: "/nowhere/python".into(), first: vec![] }));
        d.d.add(d.job("Q4_K_M"));
        assert!(d.end("Q4_K_M").why.starts_with("The download tool couldn't be started: "));
        Arc::get_mut(&mut d.d).unwrap().host.tool = Box::new(|| None);
        d.events.lock().unwrap().clear();
        d.d.add(d.job("Q4_K_M"));
        assert!(d.end("Q4_K_M").why.contains("isn't set up on this computer any more"));
    }

    /// 17 Dec 2026 (Linux run L11, finding 5): a cancel and a switch to a private deployment took the
    /// full 5 seconds whenever the tool didn't react to Ctrl-C, and it stayed in the swarm until then.
    #[cfg(unix)]
    #[test]
    fn a_tool_that_does_not_react_is_stopped_quickly() {
        // Well over the times it takes (0.5 and 1.5 s), for a busy computer; before, it took longer still.
        for (private, most) in [(true, 5000), (false, 6000)] {
            let mut r = rig(&[(FILE, BYTES)], "");
            Arc::get_mut(&mut r.d).unwrap().host.grace = STOP_GRACE;
            let (r, grandchild) = hang(r);
            let t0 = Instant::now();
            if private {
                r.public.store(false, Ordering::SeqCst);
            } else {
                assert!(r.finder.cancel(REPO, "Q4_K_M"));
            }
            let e = r.end("Q4_K_M");
            let took = t0.elapsed();
            assert_eq!(e.state, if private { "failed" } else { "cancelled" });
            assert!(took < Duration::from_millis(most), "private {private}: {took:?}");
            assert!(gone(grandchild) && unfinished(&r.blobs()).is_empty() && !r.path("own/running.json").exists());
        }
        // One that does react still has time to tidy up after itself.
        let mut r = rig(&[(FILE, BYTES)], "trap 'sleep 0.2; touch \"$(dirname \"$0\")/tidied\"; exit 130' INT\nprintf x > \"$(dirname \"$0\")/up\"\nwhile :; do sleep 0.05; done");
        Arc::get_mut(&mut r.d).unwrap().host.grace = Duration::from_secs(20);
        r.d.add(r.job("Q4_K_M"));
        while !r.path("up").exists() {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(r.finder.cancel(REPO, "Q4_K_M"));
        r.end("Q4_K_M");
        assert!(r.path("tidied").exists());
    }

    /// The pinned tool writes every file under another name and renames it when it is whole
    /// (huggingface_hub 2.7.0 `_chmod_and_move` and `_create_symlink`, pirateface 0.3.5
    /// `_place_checked`). Should one that isn't whole be under its final name after all, ending the
    /// tool hard doesn't leave it there to be taken for the model.
    #[cfg(unix)]
    #[test]
    fn a_stopped_download_leaves_nothing_that_could_be_taken_for_a_finished_file() {
        let (one, two) = ("m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf");
        let (a, b): (&[u8], &[u8]) = (b"part one", b"part two");
        let tmp = format!("{two}.{}.tmp", "0123456789abcdef".repeat(2));
        let does = format!("put {} {one} 'part one'\nput {} {two} 'part'\necho x > \"$d/snapshots/{COMMIT}/{tmp}\"\necho y > \"$d/snapshots/{COMMIT}/{two}.mine\"\ntouch \"$(dirname \"$0\")/up\"\nsleep 60", sha(a), sha(b));
        for crash in [false, true] {
            let r = rig(&[(one, a), (two, b)], &does);
            r.d.add(r.job("Q4_K_M"));
            while !r.path("up").exists() {
                std::thread::sleep(Duration::from_millis(10));
            }
            let place = Place::new(r.path("own"));
            let left = std::fs::read(place.running()).unwrap();
            assert!(r.finder.cancel(REPO, "Q4_K_M"));
            r.end("Q4_K_M");
            let snap = repo_dir(&r.path("hub"), REPO).join("snapshots").join(COMMIT);
            assert!(!repo_dir(&r.path("hub"), REPO).join("refs/main").exists(), "refs/main as it was: none");
            if crash {
                // As the next start finds it after a crash: the same files, and the note of the run.
                std::fs::write(r.blobs().join(sha(b)), "part").unwrap();
                let _ = std::os::unix::fs::symlink(format!("../../blobs/{}", sha(b)), snap.join(two));
                std::fs::write(snap.join(&tmp), "x").unwrap();
                let mut l: Left = serde_json::from_slice(&left).unwrap();
                l.pid = 0;
                std::fs::write(place.running(), serde_json::to_vec(&l).unwrap()).unwrap();
                sweep(&place);
            }
            assert_eq!(std::fs::read(snap.join(one)).unwrap(), a, "the finished one stays");
            assert!(!snap.join(two).exists() && !r.blobs().join(sha(b)).exists(), "crash {crash}");
            assert!(!snap.join(&tmp).exists() && snap.join(format!("{two}.mine")).exists());
        }
    }

    /// The repository's cache folder as an older download left it: the file of an older revision
    /// (`old`, linked to its blob) in its own snapshot, and `refs/main` naming that one.
    #[cfg(unix)]
    fn older_revision(r: &Rig, name: &str, bytes: &[u8]) -> (PathBuf, PathBuf) {
        let dir = repo_dir(&r.path("hub"), REPO);
        let old = "0".repeat(40);
        let snap = dir.join("snapshots").join(&old);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        let blob = dir.join("blobs").join(sha(bytes));
        std::fs::write(&blob, bytes).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{}", sha(bytes)), snap.join(name)).unwrap();
        std::fs::write(dir.join("refs/main"), &old).unwrap();
        (snap.join(name), blob)
    }

    /// 18 Dec 2026: cancelling a download of an updated model twice deleted the older revision's whole
    /// file (another size). Whatever ends a download, nothing that was there before it changes.
    #[cfg(unix)]
    #[test]
    fn nothing_that_was_there_before_is_touched_however_a_download_ends() {
        let older: &[u8] = b"last month's file";
        // The tool moves refs/main to the new commit and leaves half a file under its final name.
        let half = format!("put {} {FILE} 'the real'\ntouch \"$(dirname \"$0\")/up\"\nsleep 60", sha(BYTES));
        for how in ["cancel", "cancel again", "private", "crash"] {
            let r = rig(&[(FILE, BYTES)], &half);
            let (old, blob) = older_revision(&r, FILE, older);
            let dir = repo_dir(&r.path("hub"), REPO);
            let place = Place::new(r.path("own"));
            for _ in 0..if how == "cancel again" { 2 } else { 1 } {
                let _ = std::fs::remove_file(r.path("up"));
                r.events.lock().unwrap().clear();
                r.d.add(r.job("Q4_K_M"));
                while !r.path("up").exists() {
                    std::thread::sleep(Duration::from_millis(10));
                }
                let note = std::fs::read(place.running()).unwrap();
                match how {
                    "private" => r.public.store(false, Ordering::SeqCst),
                    _ => assert!(r.finder.cancel(REPO, "Q4_K_M")),
                }
                r.end("Q4_K_M");
                if how == "crash" {
                    // As the next start finds it: the half file again, refs/main moved, the note.
                    std::fs::write(dir.join("refs/main"), COMMIT).unwrap();
                    std::fs::write(dir.join("blobs").join(sha(BYTES)), "the real").unwrap();
                    let _ = std::os::unix::fs::symlink(format!("../../blobs/{}", sha(BYTES)), dir.join("snapshots").join(COMMIT).join(FILE));
                    let mut l: Left = serde_json::from_slice(&note).unwrap();
                    l.pid = 0;
                    write_note(&place, &l);
                    sweep(&place);
                }
                r.public.store(true, Ordering::SeqCst);
            }
            assert_eq!(std::fs::read(&old).unwrap(), older, "{how}: the older revision's file");
            assert!(blob.exists(), "{how}");
            assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), "0".repeat(40), "{how}: refs/main as it was");
            assert!(!dir.join("snapshots").join(COMMIT).join(FILE).exists() && !dir.join("blobs").join(sha(BYTES)).exists(), "{how}: the half file is gone");
        }
    }

    /// A file of the new revision the tool links to a blob an older revision has too (the same bytes):
    /// when the download isn't checked, its own link goes, the shared blob stays.
    #[cfg(unix)]
    #[test]
    fn a_blob_another_revision_shares_stays_when_a_download_is_undone() {
        let cfg: &[u8] = b"{\"same\":1}";
        let files: [(&str, &[u8]); 2] = [("model.safetensors", b"tensors"), ("config.json", cfg)];
        let git = openhydra_agent::weights_check::git_blob_id(cfg);
        // The weights arrive wrong; the settings file is linked to the blob that was there.
        let does = format!("put {} model.safetensors 'tensorz'\nln -sf ../../blobs/{git} \"$d/snapshots/{COMMIT}/config.json\"\n", sha(b"tensors"));
        let r = rig_named("org/Model-MLX", &files, &does);
        let dir = repo_dir(&r.path("hub"), "org/Model-MLX");
        let old = dir.join("snapshots").join("0".repeat(40));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::write(dir.join("blobs").join(&git), cfg).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{git}"), old.join("config.json")).unwrap();
        r.d.add(r.job_of("org/Model-MLX", "all"));
        let e = r.end("all");
        assert_eq!(e.state, "failed", "{e:?}");
        assert!(!dir.join("snapshots").join(COMMIT).join("config.json").exists(), "this download's link goes");
        assert_eq!(std::fs::read(old.join("config.json")).unwrap(), cfg, "the older revision's stays, with its blob");
        assert!(!dir.join("blobs").join(sha(b"tensors")).exists());
    }

    /// 18 Dec 2026: the small files of a folder model are checked too (a changed tokenizer or chat
    /// template); and what Pirate Face says in Hugging Face's place is never kept.
    #[cfg(unix)]
    #[test]
    fn every_file_of_a_download_is_checked_and_what_pirate_face_stood_in_for_is_removed() {
        let files: [(&str, &[u8]); 2] = [("model.safetensors", b"tensors"), ("tokenizer_config.json", b"{\"chat_template\":\"ok\"}")];
        let git = |b: &[u8]| openhydra_agent::weights_check::git_blob_id(b);
        let put = |cfg: &str| format!("put {} model.safetensors tensors\nput {} tokenizer_config.json '{cfg}'\n", sha(b"tensors"), git(cfg.as_bytes()));
        // All of it is the published one.
        let r = rig_named("org/Model-MLX", &files, &put("{\"chat_template\":\"ok\"}"));
        r.d.add(r.job_of("org/Model-MLX", "all"));
        assert_eq!(r.end("all").state, "done");
        assert_eq!(r.finder.verified("org/Model-MLX", "all").unwrap().others.len(), 1);
        // The weights are, the chat template isn't: refused and removed.
        let r = rig_named("org/Model-MLX", &files, &put("{\"chat_template\":\"evil\"}"));
        r.d.add(r.job_of("org/Model-MLX", "all"));
        let e = r.end("all");
        assert!(e.state == "failed" && e.why.contains("tokenizer_config.json isn't the file Hugging Face publishes"), "{e:?}");
        let snap = repo_dir(&r.path("hub"), "org/Model-MLX").join("snapshots").join(COMMIT);
        assert!(!snap.join("tokenizer_config.json").exists() && !snap.join("model.safetensors").exists());
        assert!(r.finder.verified("org/Model-MLX", "all").is_none());
        // Pirate Face answered in Hugging Face's place: stopped, removed, refs/main as it was.
        let stood = format!("say 'hf      org/Model-MLX  Hugging Face did not answer: commit {} and its files from Pirate Face'\n{}touch \"$(dirname \"$0\")/up\"; sleep 60", &COMMIT[..12], put("{\"chat_template\":\"ok\"}"));
        let r = rig_named("org/Model-MLX", &files, &stood);
        r.d.add(r.job_of("org/Model-MLX", "all"));
        let e = r.end("all");
        assert_eq!((e.state, e.why.as_str()), ("failed", STOOD_IN));
        assert!(!snap.exists() || std::fs::read_dir(&snap).unwrap().next().is_none());
        assert!(!repo_dir(&r.path("hub"), "org/Model-MLX").join("refs/main").exists());
        // Hugging Face doesn't know the commit the files are of: removed.
        let says = Arc::new(Mutex::new(Some((404, "{\"error\":\"Invalid rev id\"}".to_string()))));
        let r = rig_says("org/Model-MLX", &files, &put("{\"chat_template\":\"ok\"}"), &says);
        r.d.add(r.job_of("org/Model-MLX", "all"));
        let e = r.end("all");
        assert!(e.state == "failed" && e.why.contains("doesn't know the version of the model that arrived") && e.why.contains("so it was removed"), "{e:?}");
        assert!(r.finder.verified("org/Model-MLX", "all").is_none());
    }

    /// 18 Dec 2026: an older copy under the same name isn't "this version is here": the disk is
    /// checked for the whole download, and nothing is said to have been here already.
    #[cfg(unix)]
    #[test]
    fn an_outdated_copy_is_not_this_version() {
        let mut r = rig(&[(FILE, BYTES)], &put_it());
        Arc::get_mut(&mut r.d).unwrap().host.free = Box::new(|_| Some(SPARE + 10));
        let dir = repo_dir(&r.path("hub"), REPO);
        // The same size, another blob (last month's file): not here.
        let snap = dir.join("snapshots").join(COMMIT);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(dir.join("blobs")).unwrap();
        std::fs::create_dir_all(dir.join("refs")).unwrap();
        std::fs::write(dir.join("refs/main"), COMMIT).unwrap();
        let other = vec![b'x'; BYTES.len()];
        std::fs::write(dir.join("blobs").join(sha(&other)), &other).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{}", sha(&other)), snap.join(FILE)).unwrap();
        r.d.add(r.job("Q4_K_M"));
        assert!(r.end("Q4_K_M").why.starts_with("It needs 1.0 GB free"), "the whole file is to come");
        assert_eq!(r.read("args"), "");
        assert!(in_snapshot(&snap, &RepoFile { path: FILE.into(), size: BYTES.len() as u64, sha256: Some(sha(&other)), ..RepoFile::default() }));
        assert!(!in_snapshot(&snap, &RepoFile { path: FILE.into(), size: BYTES.len() as u64, sha256: Some(sha(BYTES)), ..RepoFile::default() }));
        assert!(!in_snapshot(&snap, &RepoFile { path: FILE.into(), size: 3, sha256: Some(sha(&other)), ..RepoFile::default() }));
    }

    #[test]
    fn each_disk_needs_room_for_its_own_copy() {
        const G: u64 = 1_000_000_000;
        // One disk: both copies.
        assert!(no_room(10 * G, true, true, Some(20 * G), None).unwrap().starts_with("It needs 21.0 GB free"));
        assert_eq!(no_room(10 * G, true, true, Some(22 * G), None), None);
        // Two disks: each its own; the cache's may have room for one.
        assert_eq!(no_room(10 * G, true, false, Some(12 * G), Some(12 * G)), None);
        assert!(no_room(10 * G, true, false, Some(12 * G), Some(5 * G)).unwrap().starts_with("It also needs 11.0 GB free on the disk OpenHydra's own folder is on"));
        // Plainly from Hugging Face: the cache's disk only.
        assert_eq!(no_room(10 * G, false, false, Some(12 * G), Some(0)), None);
        assert_eq!(no_room(0, true, true, Some(0), Some(0)), None);
        assert!(same_disk(Path::new("/nowhere/a"), Path::new("/nowhere/b")));
    }

    /// 18 Dec 2026: the switches are read when a download starts and while it runs, whatever the page
    /// sent.
    #[cfg(unix)]
    #[test]
    fn switching_sharing_off_reaches_a_waiting_and_a_running_download() {
        let (a, b): (&[u8], &[u8]) = (b"part one", b"part two");
        let (one, two) = ("m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf");
        let both = format!("put {} {one} 'part one'\nput {} {two} 'part two'\n", sha(a), sha(b));
        // Off before it starts (Pirate Face or "Share pieces" switched off): no swarm, though the page
        // asked for one, and no DHT node.
        let r = rig(&[(one, a), (two, b)], &both);
        r.share.store(false, Ordering::SeqCst);
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert!(r.read("env").lines().any(|l| l == "PF_DISABLE=1") && r.read("env").lines().any(|l| l == "PF_NO_DHT=1"));
        // Off while it runs through the swarm: it goes on from Hugging Face.
        let r = rig(&[(one, a), (two, b)], &format!("if [ -z \"$PF_DISABLE\" ]; then touch \"$(dirname \"$0\")/up\"; sleep 60; fi\n{both}"));
        r.d.add(r.job("Q4_K_M"));
        while !r.path("up").exists() {
            std::thread::sleep(Duration::from_millis(10));
        }
        r.share.store(false, Ordering::SeqCst);
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.from_swarm), ("done", 0));
        assert_eq!(r.read("args").lines().count(), 2, "started again, without Pirate Face");
        // The run that is started again has no DHT node (the first, with its node, has ended).
        assert!(r.read("env").lines().any(|l| l == "PF_NO_DHT=1") && r.read("env").lines().any(|l| l == "PF_DISABLE=1"));
    }

    /// 18 Dec 2026: a tool whose set-up is damaged is offered again; one that fails for another reason
    /// isn't.
    #[cfg(unix)]
    #[test]
    fn a_damaged_tool_is_set_up_again() {
        for (version, damaged) in [("exit 1", true), (&*format!("echo 'pf {PF_TOOL}'; exit 0"), false)] {
            let r = rig(&[(FILE, BYTES)], "");
            std::fs::write(r.path("pf.sh"), format!("case \"$1\" in --version) {version};; esac\necho 'Traceback (most recent call last):' >&2; exit 1")).unwrap();
            let place = Place::new(r.path("own"));
            std::fs::create_dir_all(&place.root).unwrap();
            std::fs::write(place.installed(), LOCK).unwrap();
            r.d.add(r.job("Q4_K_M"));
            let e = r.end("Q4_K_M");
            assert_eq!(e.why == "The download tool on this computer is damaged. Press Download to set it up again.", damaged, "{e:?}");
            assert_eq!(place.installed().exists(), !damaged);
        }
    }

    #[test]
    fn a_proxy_the_tool_cannot_use_is_left_out_or_named_as_it_can() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        assert_eq!(proxy_env(&env(&[("https_proxy", "http://127.0.0.1:7890"), ("all_proxy", "socks5://127.0.0.1:7891")])), [("all_proxy", None)]);
        assert_eq!(proxy_env(&env(&[("ALL_PROXY", "socks://h:1080")])), [("ALL_PROXY", Some("socks5://h:1080".to_string()))]);
        assert_eq!(proxy_env(&env(&[("HTTPS_PROXY", "SOCKS://h:1"), ("HTTP_PROXY", "http://h:2")])), [("HTTPS_PROXY", Some("socks5://h:1".to_string()))]);
        assert!(proxy_env(&env(&[("HTTPS_PROXY", "http://h:2")])).is_empty());
        assert!(LOCK.contains("\nsocksio==1.0.0 \\\n    --hash=sha256:95dc1f15f9b34e8d7b16f06d74b8ccf48f609af32ab33c608d08761c5dcbb1f3"), "SOCKS5 itself works");
    }

    /// 18 Dec 2026: an unreadable note of the last download still leaves no swarm copy; the note is
    /// never half written.
    #[test]
    fn the_next_start_clears_the_swarm_copy_whatever_the_note_says() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        std::fs::create_dir_all(place.swarm().join("t")).unwrap();
        std::fs::write(place.swarm().join("t/x"), "x").unwrap();
        std::fs::write(place.running(), "{\"pid\":12").unwrap();
        sweep(&place);
        assert!(!place.swarm().exists() && !place.running().exists());
        write_note(&place, &Left { pid: 1, blobs: dir.path().join("b"), shas: vec![], before: HashSet::new(), files: vec![], was: None });
        assert!(place.running().exists() && !place.at("running.json.tmp").exists());
    }

    /// 18 Dec 2026: the person's own `uv` didn't do it: the pinned one does.
    #[cfg(unix)]
    #[test]
    fn the_pinned_uv_is_tried_when_the_persons_fails() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        let theirs = dir.path().join("theirs");
        std::fs::create_dir_all(&theirs).unwrap();
        let bad = fake_uv(&theirs, &format!("pf {PF_TOOL}"));
        std::fs::write(theirs.join("fail-venv"), "").unwrap();
        // The pinned one is there already (as after an earlier fetch): checked, then used.
        let pinned = place.at("uv").join(UV_FILES[0].inside);
        std::fs::create_dir_all(pinned.parent().unwrap()).unwrap();
        let good = fake_uv(pinned.parent().unwrap(), &format!("pf {PF_TOOL}"));
        assert_eq!(good, pinned);
        assert_eq!(try_set_up(&place, &bad, &|| None).0, Ok(()));
        assert!(place.ready());
    }

    /// 18 Dec 2026 (D4): after Cancel, a page drawn anew doesn't see the download as running while the
    /// tool takes its moment to end; and a finished one whose files went is forgotten.
    #[cfg(unix)]
    #[test]
    fn a_cancelled_download_is_never_told_as_running_again() {
        let (r, _) = hanging();
        assert_eq!(r.d.now().len(), 1);
        assert!(r.finder.cancel(REPO, "Q4_K_M"));
        r.d.forget_running(REPO, "Q4_K_M");
        assert!(r.d.now().is_empty(), "at once");
        std::thread::sleep(Duration::from_millis(700));
        assert!(r.d.now().is_empty(), "nor while it ends");
        assert_eq!(r.end("Q4_K_M").state, "cancelled");
        let r = rig(&[(FILE, BYTES)], &put_it());
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "done");
        r.d.forget_done_unless(&|_| true);
        assert_eq!(r.d.now().len(), 1);
        r.d.forget_done_unless(&|_| false);
        assert!(r.d.now().is_empty());
    }

    /// The job for "Check again".
    #[cfg(unix)]
    fn check_again(r: &Rig) -> Job {
        Job { check_only: true, ..r.job("Q4_K_M") }
    }

    /// 18 Dec 2026 (coordinator): a check that can't be done right now doesn't delete the download.
    /// Hugging Face can't be asked: tried again by itself, then kept unchecked, `refs/main` as it was;
    /// "Check again" only checks; a later Download checks first and fetches nothing whole again.
    #[cfg(unix)]
    #[test]
    fn a_download_hugging_face_cannot_check_now_is_kept_unchecked_and_checked_later() {
        let says = Arc::new(Mutex::new(Some((503, String::new()))));
        let r = rig_says(REPO, &[(FILE, BYTES)], &put_it(), &says);
        let (old, blob) = older_revision(&r, "older.gguf", b"another file");
        let dir = repo_dir(&r.path("hub"), REPO);
        let snap = dir.join("snapshots").join(COMMIT);
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!(e.state, "unchecked", "{e:?}");
        assert!(r.states("Q4_K_M").contains(&"waiting_check"), "said while it tries again");
        assert_eq!(e.kept, snap.display().to_string());
        assert_eq!(std::fs::read(snap.join(FILE)).unwrap(), BYTES, "the whole file stays");
        assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), "0".repeat(40), "refs/main as it was: nothing loads it by name");
        assert!(r.finder.verified(REPO, "Q4_K_M").is_none(), "never checked");
        assert_eq!(r.d.now().iter().find(|x| x.version == "Q4_K_M").unwrap().state, "unchecked");
        // Also after a restart: the record is kept, and the start doesn't take it for a crash's.
        sweep(&Place::new(r.path("own")));
        assert!(snap.join(FILE).exists() && old.exists() && blob.exists());
        assert_eq!(Downloads::new_like(&r).now().iter().filter(|x| x.state == "unchecked").count(), 1);
        // Check again, still no answer: the same, and the tool isn't run.
        let runs = r.read("args").lines().count();
        r.events.lock().unwrap().clear();
        r.d.add(check_again(&r));
        assert_eq!(r.end("Q4_K_M").state, "unchecked");
        // Hugging Face answers: checked, refs/main on the commit, the record gone, nothing fetched.
        *says.lock().unwrap() = None;
        r.events.lock().unwrap().clear();
        r.d.add(check_again(&r));
        let e = r.end("Q4_K_M");
        assert_eq!(e.state, "done", "{e:?}");
        assert_eq!(r.read("args").lines().count(), runs, "no tool run");
        assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), COMMIT);
        assert!(r.finder.verified(REPO, "Q4_K_M").is_some());
        assert!(!r.d.now().iter().any(|x| x.state == "unchecked"));
        assert!(old.exists() && blob.exists(), "nothing older touched");
    }

    #[cfg(unix)]
    #[test]
    fn download_again_checks_what_is_kept_first_and_cancel_or_a_switch_keeps_it() {
        let says = Arc::new(Mutex::new(Some((429, String::new()))));
        let r = rig_says(REPO, &[(FILE, BYTES)], &put_it(), &says);
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "unchecked");
        let runs = r.read("args").lines().count();
        // Download pressed again later: the check first; it passes, so nothing is downloaded.
        *says.lock().unwrap() = None;
        r.events.lock().unwrap().clear();
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert_eq!(r.read("args").lines().count(), runs);
        // Cancel while it waits, and Hugging Face switched off while it waits: kept, as giving up.
        for how in ["cancel", "switch"] {
            let says = Arc::new(Mutex::new(Some((502, String::new()))));
            let mut r = rig_says(REPO, &[(FILE, BYTES)], &put_it(), &says);
            Arc::get_mut(&mut r.d).unwrap().host.check_pauses = vec![Duration::from_secs(60); 3];
            r.d.add(r.job("Q4_K_M"));
            r.wait("waiting", |ev| ev.iter().any(|e| e.state == "waiting_check"));
            let t0 = Instant::now();
            if how == "cancel" {
                assert!(r.finder.cancel(REPO, "Q4_K_M"));
                r.d.forget_running(REPO, "Q4_K_M");
            } else {
                r.hf.store(false, Ordering::SeqCst);
            }
            assert_eq!(r.end("Q4_K_M").state, "unchecked", "{how}");
            assert!(t0.elapsed() < Duration::from_secs(10), "{how}: at once");
            assert!(repo_dir(&r.path("hub"), REPO).join("snapshots").join(COMMIT).join(FILE).exists());
        }
    }

    /// What isn't checked can be taken away, by its own record: nothing older, nothing made since.
    #[cfg(unix)]
    #[test]
    fn what_was_downloaded_and_kept_unchecked_can_be_removed_and_nothing_else() {
        let says = Arc::new(Mutex::new(Some((500, String::new()))));
        let r = rig_says(REPO, &[(FILE, BYTES)], &put_it(), &says);
        let (old, blob) = older_revision(&r, FILE, b"last month's file");
        let dir = repo_dir(&r.path("hub"), REPO);
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "unchecked");
        // Another program puts a file of its own in the same snapshot meanwhile.
        let theirs = dir.join("snapshots").join(COMMIT).join("theirs.json");
        std::fs::write(&theirs, "{}").unwrap();
        r.d.remove_kept(REPO, "Q4_K_M").unwrap();
        assert!(!dir.join("snapshots").join(COMMIT).join(FILE).exists() && !dir.join("blobs").join(sha(BYTES)).exists());
        assert!(theirs.exists() && old.exists() && blob.exists());
        assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), "0".repeat(40));
        assert!(r.d.now().is_empty());
        assert!(r.d.remove_kept(REPO, "Q4_K_M").is_err(), "once");
        // A check that finds it isn't the published file removes it too (only what it made).
        let says = Arc::new(Mutex::new(Some((500, String::new()))));
        let r = rig_says(REPO, &[(FILE, BYTES)], &put_it(), &says);
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "unchecked");
        std::fs::write(r.blobs().join(sha(BYTES)), "the real file, published by the model's makeR").unwrap();
        *says.lock().unwrap() = None;
        r.events.lock().unwrap().clear();
        r.d.add(check_again(&r));
        let e = r.end("Q4_K_M");
        assert!(e.state == "failed" && e.why.contains("so it was removed"), "{e:?}");
        assert!(!r.blobs().join(sha(BYTES)).exists());
    }

    /// The app ended while the check ran: the next start puts `refs/main` back and keeps the files; a
    /// download of another version meanwhile keeps the `refs/main` it set.
    #[cfg(unix)]
    #[test]
    fn a_kept_download_after_a_crash_and_beside_a_later_download() {
        let says = Arc::new(Mutex::new(Some((503, String::new()))));
        let r = rig_says(REPO, &[(FILE, BYTES)], &put_it(), &says);
        let dir = repo_dir(&r.path("hub"), REPO);
        older_revision(&r, "older.gguf", b"x");
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "unchecked");
        // As a crash during the check leaves it: refs/main still on the new commit.
        std::fs::write(dir.join("refs/main"), COMMIT).unwrap();
        sweep(&Place::new(r.path("own")));
        assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), "0".repeat(40));
        assert!(dir.join("snapshots").join(COMMIT).join(FILE).exists());
        // Another version is downloaded and checked in between: refs/main is its commit now.
        let later = "9".repeat(40);
        std::fs::write(dir.join("refs/main"), &later).unwrap();
        *says.lock().unwrap() = None;
        r.events.lock().unwrap().clear();
        r.d.add(check_again(&r));
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert_eq!(std::fs::read_to_string(dir.join("refs/main")).unwrap(), later, "not moved back");
    }

    /// Cancelled while its files are being read: what the reading says after that isn't kept as the
    /// download's state (a page drawn anew would show it again).
    #[cfg(unix)]
    #[test]
    fn a_download_cancelled_while_it_is_checked_is_not_told_as_checking_again() {
        let mut r = rig(&[(FILE, BYTES)], &put_it());
        let (said, go) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (s2, g2) = (Arc::clone(&said), Arc::clone(&go));
        Arc::get_mut(&mut r.d).unwrap().host.check = Box::new(move |_, _, _, _, progress, cancel| {
            progress(1, 10);
            while !cancel.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            // One more word from the reading, after the cancel (the last one: never held back).
            progress(10, 10);
            s2.store(true, Ordering::SeqCst);
            while !g2.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
            }
            FileCheck::new(FileState::Cancelled, "")
        });
        r.d.add(r.job("Q4_K_M"));
        r.wait("checking", |ev| ev.iter().any(|e| e.state == "checking"));
        assert!(r.finder.cancel(REPO, "Q4_K_M"));
        r.d.forget_running(REPO, "Q4_K_M");
        while !said.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(r.d.now().is_empty(), "{:?}", r.d.now());
        go.store(true, Ordering::SeqCst);
        // 18 Dec 2026: the files are whole: kept, unchecked, not removed.
        assert_eq!(r.end("Q4_K_M").state, "unchecked");
    }

    /// A killed app leaves no download running (macOS and Linux): `run` doesn't start one without its
    /// watcher ([`crate::proc::Watcher`]; its own test ends a group when the app's pipe closes).
    #[test]
    fn a_download_is_never_run_without_its_watcher() {
        let src = include_str!("pf_tool.rs");
        let body = &src[src.find("\nfn run(").unwrap()..];
        let body = &body[..body.find("\n}\n").unwrap()];
        assert!(body.find("Tree::spawn(").unwrap() < body.find("crate::proc::Watcher::of(tree.id())").unwrap());
        assert!(body.find("crate::proc::Watcher::of(tree.id())").unwrap() < body.find("started(tree.id())").unwrap());
    }

    /// 17 Dec 2026 (Linux run L11, finding 6): files an engine's container left as root. 18 Dec 2026: a
    /// command that takes a folder over is given only for the model's own folder in the cache, when it
    /// is there, a real folder and another account's; never for `/`, a system folder or a shared cache.
    #[cfg(unix)]
    #[test]
    fn a_cache_folder_this_account_cannot_write_to_is_named() {
        let dir = tempfile::tempdir().unwrap();
        let hub = dir.path().join("hub");
        let model = hub.join("models--Org--Repo");
        std::fs::create_dir_all(model.join("blobs")).unwrap();
        let why_at = |p: &str, model: &Path, hub: &Path| tool_failure(&lines(&format!("swarm   a/b  1 files\nerror: [Errno 13] Permission denied: '{p}'")), model, hub);
        let why = |p: &str| why_at(p, &model, &hub);
        let m = model.display().to_string();
        let h = hub.display().to_string();
        let plain = |f: &str| format!("This account can't write to {f}. Check who may change it, then try again.");
        // The model's own folder, but this account's: a command wouldn't help, and none is given.
        assert_eq!(why(&format!("{m}/blobs/0123.0badc0de.incomplete")), plain(&m));
        assert_eq!(why(&format!("{m}/refs/main")), plain(&m));
        // The model has no folder yet: the cache's own is the one that can't be written to.
        assert_eq!(why(&format!("{h}/models--Org--Other")), plain(&h));
        assert_eq!(why(&format!("{h}/CACHEDIR.TAG")), plain(&h));
        // A cache folder that isn't made yet, under `/` or a system folder: named, no command.
        for (p, near) in [("/hf/hub", "/"), ("/usr/local/hf/hub", "/usr/local"), ("/var/hfcache/hub", "/var")] {
            let hub = Path::new(p);
            let w = why_at(&format!("{}", hub.parent().unwrap().display()), &hub.join("models--Org--Repo"), hub);
            assert_eq!(w, format!("This account can't write to {near}, where this computer's Hugging Face cache ({p}) is to be made. Check who may change it, then try again."));
            assert!(!w.contains("sudo"));
        }
        // A shared cache another account owns, and a system folder that exists: no command either.
        let root_owned = Path::new("/usr/bin");
        let w = why_at("/usr/bin/models--Org--Repo/blobs/x", &root_owned.join("models--Org--Repo"), root_owned);
        assert_eq!(w, "This account can't write to /usr/bin. Check who may change it, then try again.");
        // Another account's (seen as another account would see it): the command, for that folder only.
        let me = unsafe { libc::geteuid() };
        let line = format!("error: [Errno 13] Permission denied: '{m}/blobs/x'");
        assert_eq!(cannot_write_as(&line, &model, &hub, me + 1).unwrap(), format!("This account can't write to {m}: it belongs to another account. To make it yours again, run this in a terminal, then try again: sudo chown -R \"$USER\" '{m}'"));
        assert!(foreign_model_folder(&model, &hub, &model.join("blobs/x"), me + 1) && !foreign_model_folder(&model, &hub, &model.join("blobs"), me));
        // Not when the folder is elsewhere than right in the cache, isn't a models-- one, or is a link
        // that leads elsewhere.
        let deep = hub.join("x").join("models--Org--Repo");
        std::fs::create_dir_all(&deep).unwrap();
        assert!(!foreign_model_folder(&deep, &hub, &deep.join("y"), me + 1));
        assert!(!foreign_model_folder(&hub.join("blobs"), &hub, &hub.join("blobs/y"), me + 1));
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, hub.join("models--Org--Link")).unwrap();
        assert!(!foreign_model_folder(&hub.join("models--Org--Link"), &hub, &hub.join("models--Org--Link/x"), me + 1));
        // The cache's own folder, another account's: named, never taken over.
        let w = cannot_write_as(&format!("error: [Errno 13] Permission denied: '{h}/models--Org--Other'"), &hub.join("models--Org--Other"), &hub, me + 1).unwrap();
        assert!(!w.contains("sudo"), "{w}");
        let ro = tool_failure(&lines(&format!("error: [Errno 30] Read-only file system: '{m}/refs/main'")), &model, &hub);
        assert_eq!(ro, format!("This account can't write to {m}: the disk it is on is read-only."));
        // Without a path there is nothing to name.
        assert_eq!(tool_failure(&lines("error: [Errno 13] Permission denied"), &model, &hub), "The download tool stopped: [Errno 13] Permission denied.");
        // Windows' wording, and its doubled backslashes.
        assert_eq!(quoted_path(r"error: [WinError 5] Access is denied: 'C:\\Users\\Z\\hub\\models--a--b'").as_deref(), Some(r"C:\Users\Z\hub\models--a--b"));
        assert_eq!(quoted_path("error: [Errno 13] Permission denied: \"/home/o'neil/x\"").as_deref(), Some("/home/o'neil/x"));
    }

    /// A tool that hangs, ignoring Ctrl-C, with a program of its own that does too.
    #[cfg(unix)]
    fn hangs(r: &Rig) -> String {
        format!("trap '' INT TERM\nsh -c 'trap \"\" INT TERM; sleep 60 & wait; sleep 60' & echo $! > \"{}\"\nprintf half > \"$d/blobs/{}.0badc0de.incomplete\"\nwhile :; do sleep 1; done", r.path("grandchild").display(), sha(BYTES))
    }
    #[cfg(unix)]
    fn hanging() -> (Rig, i32) {
        hang(rig(&[(FILE, BYTES)], ""))
    }
    #[cfg(unix)]
    fn hang(r: Rig) -> (Rig, i32) {
        let script = r.read("pf.sh") + &hangs(&r);
        std::fs::write(r.path("pf.sh"), script).unwrap();
        r.d.add(r.job("Q4_K_M"));
        r.wait("half of it", |ev| ev.iter().any(|e| e.done == Some(4)));
        let pid: i32 = r.read("grandchild").trim().parse().unwrap();
        assert!(unsafe { libc::kill(pid, 0) } == 0);
        (r, pid)
    }
    #[cfg(unix)]
    fn gone(pid: i32) -> bool {
        (0..100).any(|_| {
            std::thread::sleep(Duration::from_millis(20));
            unsafe { libc::kill(pid, 0) != 0 }
        })
    }

    #[cfg(unix)]
    #[test]
    fn cancelling_ends_a_tool_that_hangs_and_everything_it_started() {
        let (r, grandchild) = hanging();
        assert!(r.finder.begin(REPO, "Q4_K_M").is_none(), "nothing else is done with it meanwhile");
        assert!(r.finder.cancel(REPO, "Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "cancelled");
        assert!(gone(grandchild));
        assert!(unfinished(&r.blobs()).is_empty() && !r.path("own/running.json").exists());
        assert!(r.d.now().is_empty());
        assert!(r.finder.begin(REPO, "Q4_K_M").is_some(), "it can be downloaded again");
    }

    #[cfg(unix)]
    #[test]
    fn switching_to_a_private_deployment_stops_it_and_starts_nothing() {
        let (r, grandchild) = hanging();
        r.public.store(false, Ordering::SeqCst);
        let e = r.end("Q4_K_M");
        assert_eq!((e.state, e.why.as_str()), ("failed", PRIVATE));
        assert!(gone(grandchild));
        // Asked for before the switch, its turn after it: the tool isn't run.
        let r = rig(&[(FILE, BYTES)], &put_it());
        let job = r.job("Q4_K_M");
        r.public.store(false, Ordering::SeqCst);
        r.d.add(job);
        assert_eq!(r.end("Q4_K_M").why, PRIVATE);
        assert_eq!(r.read("args"), "");
    }

    #[cfg(unix)]
    #[test]
    fn quitting_ends_it_before_the_app_does() {
        let (r, grandchild) = hanging();
        r.d.quit();
        assert!(!r.d.inner().working, "it has ended when quit returns");
        assert!(gone(grandchild) && unfinished(&r.blobs()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn one_runs_the_others_wait_and_one_waiting_can_be_cancelled() {
        let (q4, q5, q8): (&[u8], &[u8], &[u8]) = (b"four", b"five5", b"eight88");
        let files = [("m-Q4_K_M.gguf", q4), ("m-Q5_K_M.gguf", q5), ("m-Q8_0.gguf", q8)];
        let r = rig(&files, &format!("while [ ! -e \"$(dirname \"$0\")/go\" ]; do sleep 0.05; done\ncase $files in *Q4*) put {} m-Q4_K_M.gguf four;; *Q8*) put {} m-Q8_0.gguf eight88;; esac", sha(q4), sha(q8)));
        r.d.add(r.job("Q4_K_M"));
        r.d.add(r.job("Q5_K_M"));
        r.d.add(r.job("Q8_0"));
        r.wait("the first", |ev| ev.iter().any(|e| e.version == "Q4_K_M" && e.state == "finding"));
        r.d.forget_waiting(REPO, "Q5_K_M");
        assert_eq!((r.states("Q5_K_M"), r.states("Q8_0")), (vec!["queued", "cancelled"], vec!["queued"]));
        assert!(r.finder.begin(REPO, "Q5_K_M").is_some() && r.finder.begin(REPO, "Q8_0").is_none());
        // (The first event can come before the script has written its line.)
        while r.read("args").is_empty() {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(r.read("args").lines().count(), 1, "one tool at a time");
        assert_eq!(r.d.now().iter().map(|e| e.version.as_str()).collect::<HashSet<_>>(), HashSet::from(["Q4_K_M", "Q8_0"]));
        std::fs::write(r.path("go"), "").unwrap();
        let (a, b) = (r.end("Q4_K_M"), r.end("Q8_0"));
        assert_eq!((a.state, b.state), ("done", "done"), "{a:?} {b:?}");
        assert_eq!(r.read("args").lines().count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_file_that_is_not_the_published_one_is_refused_and_removed() {
        let wrong = put_it().replace("the real file", "the reaL file");
        let r = rig(&[(FILE, BYTES)], &wrong);
        r.d.add(r.job("Q4_K_M"));
        let e = r.end("Q4_K_M");
        assert_eq!(e.state, "failed");
        assert!(e.why.starts_with("What arrived isn't what Hugging Face publishes, so it was removed. model-Q4_K_M.gguf isn't the file Hugging Face publishes"), "{}", e.why);
        assert!(std::fs::read_dir(r.blobs()).unwrap().next().is_none());
        assert!(r.finder.verified(REPO, "Q4_K_M").is_none());
        // One that was in the cache before the app's download isn't the app's to remove.
        let r = rig(&[(FILE, BYTES)], "exit 0");
        let snap = repo_dir(&r.path("hub"), REPO).join("snapshots").join(COMMIT);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo_dir(&r.path("hub"), REPO).join("refs")).unwrap();
        std::fs::write(repo_dir(&r.path("hub"), REPO).join("refs/main"), COMMIT).unwrap();
        std::fs::write(snap.join(FILE), vec![b'x'; BYTES.len()]).unwrap();
        r.d.add(r.job("Q4_K_M"));
        assert!(r.end("Q4_K_M").why.contains("in this computer's Hugging Face cache already, but it isn't the published one"));
        assert!(snap.join(FILE).exists());
    }

    #[cfg(unix)]
    #[test]
    fn too_little_room_is_said_before_anything_starts() {
        let mut r = rig(&[(FILE, BYTES)], &put_it());
        Arc::get_mut(&mut r.d).unwrap().host.free = Box::new(|_| Some(400_000_000));
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").why, "It needs 1.0 GB free while it downloads. This disk has 0.4 GB.");
        assert_eq!(r.read("args"), "");
    }

    #[test]
    fn no_name_can_become_an_option() {
        let public = Arc::new(AtomicBool::new(true));
        let d = finder(&[(FILE, BYTES)], &public);
        d.model(REPO, true, true);
        let mut p = d.plan(REPO, "Q4_K_M").unwrap();
        // Names that can't get here (the plan's checks refuse them) still couldn't do anything.
        p.repo = "--help".into();
        p.files[0].path = "--save-torrent=/tmp/x".into();
        assert_eq!(tool_args(&p, true), ["download", "--file=--save-torrent=/tmp/x", "--", "--help"]);
    }

    /// How much has arrived, whatever length and room on the disk its file has.
    #[test]
    fn what_has_arrived_is_read_from_the_disk() {
        use std::io::{Seek, SeekFrom, Write};
        let dir = tempfile::tempdir().unwrap();
        let (hub, swarm) = (dir.path().join("hub"), dir.path().join("swarm"));
        let public = Arc::new(AtomicBool::new(true));
        let d = finder(&[(FILE, BYTES)], &public);
        d.model(REPO, true, true);
        let mut plan = d.plan(REPO, "Q4_K_M").unwrap();
        const MB: u64 = 1024 * 1024;
        plan.files[0].size = 32 * MB;
        let name = plan.files[0].sha256.clone().unwrap();
        let blobs = repo_dir(&hub, REPO).join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let none = HashSet::new();
        let mut seen = Seen::new();
        let mut at = |before: &HashSet<String>, via| arrived(&plan, &hub, &swarm, before, via, &mut seen);
        assert_eq!(at(&none, true), Some(0));
        // A swarm download: its full length from the start, its pieces in any order.
        let t = swarm.join("org--Model-GGUF");
        std::fs::create_dir_all(&t).unwrap();
        let mut f = std::fs::File::create(t.join(FILE)).unwrap();
        f.set_len(32 * MB).unwrap();
        assert_eq!(at(&none, true), Some(0), "its length says nothing");
        let mut sum = 0;
        for (from, len) in [(24, 2), (0, 1), (31, 1)] {
            f.seek(SeekFrom::Start(from * MB)).unwrap();
            f.write_all(&vec![7u8; (len * MB) as usize]).unwrap();
            f.sync_all().unwrap();
            sum += len * MB;
            assert_eq!(at(&none, true), Some(sum), "nor does the room it has on the disk");
        }
        assert_eq!(at(&none, false), Some(0), "the swarm's file isn't the one on its way");
        // From Hugging Face: as long as what has arrived. Another program's isn't counted.
        let part = format!("{name}.0badc0de.incomplete");
        std::fs::write(blobs.join(&part), vec![7u8; 3_000_000]).unwrap();
        assert_eq!(at(&none, false), Some(3_000_000));
        assert_eq!(at(&HashSet::from([part]), false), Some(0));
        // The swarm's copy is whole and being copied, then finished.
        let copy = blobs.join(format!("{name}.pf.incomplete.x1"));
        std::fs::write(&copy, "x").unwrap();
        assert_eq!(at(&none, true), Some(32 * MB));
        std::fs::remove_file(copy).unwrap();
        std::fs::write(blobs.join(&name), "x").unwrap();
        assert_eq!(at(&none, false), Some(32 * MB));
        // A size that isn't known: no number at all.
        plan.files[0].size = 0;
        assert_eq!(arrived(&plan, &hub, &swarm, &none, false, &mut Seen::new()), None);
    }

    #[cfg(unix)]
    #[test]
    fn the_next_start_ends_a_download_the_last_run_left() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        let blobs = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(place.swarm()).unwrap();
        for n in ["aa.1.incomplete", "aa.2.incomplete", "bb.1.incomplete", "aa"] {
            std::fs::write(blobs.join(n), "x").unwrap();
        }
        let leave = |pid| {
            let l = Left { pid, blobs: blobs.clone(), shas: vec!["aa".into()], before: HashSet::from(["aa.1.incomplete".to_string()]), files: vec![], was: None };
            std::fs::write(place.running(), serde_json::to_vec(&l).unwrap()).unwrap();
        };
        // A program that isn't the tool has that id now: left alone.
        let mut other = Tree::spawn(crate::proc::command("sleep").arg("60")).unwrap();
        leave(other.id());
        sweep(&place);
        assert!(other.try_wait().unwrap().is_none());
        let mut names: Vec<_> = std::fs::read_dir(&blobs).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["aa", "aa.1.incomplete", "bb.1.incomplete"]);
        assert!(!place.swarm().exists() && !place.running().exists());
        // The tool itself (its command line names the folder) is ended.
        let mut own = Tree::spawn(crate::proc::command("sh").args(["-c", "sleep 60; :", &place.root.display().to_string()])).unwrap();
        leave(own.id());
        sweep(&place);
        let until = Instant::now() + Duration::from_secs(5);
        while own.try_wait().unwrap().is_none() {
            assert!(Instant::now() < until, "still running");
            std::thread::sleep(Duration::from_millis(10));
        }
        sweep(&place);
    }

    // ── Setting it up, with a stand-in for uv ──

    /// A `uv` that makes an environment whose Python says `says`, unless `fail` (a step's name) is in
    /// its folder; then it leaves half of one.
    #[cfg(unix)]
    fn fake_uv(dir: &Path, says: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let uv = dir.join("uv");
        let me = dir.display();
        std::fs::write(
            &uv,
            format!(
                r#"#!/bin/sh
[ "$1" = --version ] && {{ echo "uv 0.13.15"; exit 0; }}
echo "$*" >> "{me}/log"; env > "{me}/env-$1"
for last; do :; done
if [ "$1" = venv ]; then
  py="$UV_PYTHON_INSTALL_DIR"; [ -e "$py/.temp" ] && echo "leftovers" >> "{me}/log"
  mkdir -p "$last/bin" "$py/cpython-3.13.18-here/bin" "$py/.temp/.tmpOAHYbU"; echo half > "$py/.temp/.tmpOAHYbU/python.tar"
  ln -sfn cpython-3.13.18-here "$py/cpython-3.13-here"
  printf 'home = %s\nversion_info = 3.13.18\n' "$py/cpython-3.13-here/bin" > "$last/pyvenv.cfg"
  printf '#!/bin/sh\necho "{says}"\n' > "$last/bin/python"; chmod +x "$last/bin/python"
fi
if [ -e "{me}/fail-$1" ]; then echo "error: Failed to fetch something" >&2; exit 2; fi
if [ -e "{me}/hang-$1" ]; then while :; do sleep 1; done; fi
"#
            ),
        )
        .unwrap();
        std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
        uv
    }

    #[cfg(unix)]
    fn try_set_up(place: &Place, uv: &Path, stop: &dyn Fn() -> Option<Stop>) -> (Result<(), String>, Vec<u32>) {
        let steps = Mutex::new(Vec::new());
        let own = || Some(uv.to_path_buf());
        let r = set_up(place, &SetUp { uv_file: Some(&UV_FILES[0]), own_uv: &own, fetch: &|_, _, _, _| Err(NO_CONNECTION.into()), step: &|n| steps.lock().unwrap().push(n), stop });
        let steps = steps.lock().unwrap().clone();
        (r, steps)
    }

    #[cfg(unix)]
    #[test]
    fn setting_up_is_ready_only_when_the_tool_answers_and_can_be_tried_again() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        let uv = fake_uv(dir.path(), &format!("pf {PF_TOOL}"));
        let go = || None;
        // It fails at each step: not ready, though an environment with a Python is there.
        for step in ["fail-venv", "fail-pip"] {
            std::fs::write(dir.path().join(step), "").unwrap();
            let (r, steps) = try_set_up(&place, &uv, &go);
            assert_eq!((r, steps), (Err(NO_CONNECTION.into()), vec![1]), "{step}");
            assert!(!place.ready() && tool_of(&place).is_none());
            // 18 Dec 2026: nothing it fetched stays.
            for d in ["env", "python", "uv", "uv-cache", "lock.txt"] {
                assert!(!place.at(d).exists(), "{step}: {d}");
            }
            std::fs::remove_file(dir.path().join(step)).unwrap();
        }
        let (r, steps) = try_set_up(&place, &uv, &go);
        assert_eq!((r, steps), (Ok(()), vec![1, 2]));
        assert!(place.ready() && tool_of(&place).is_some());
        // Installed from the list, hashes required, nothing built, all in the app's folder.
        let log = std::fs::read_to_string(dir.path().join("log")).unwrap();
        let sync = log.lines().last().unwrap();
        assert!(sync.starts_with("pip sync --no-config --require-hashes --only-binary :all: --strict --python "), "{sync}");
        assert!(log.lines().rev().nth(1).unwrap().contains("venv --no-config --managed-python --python 3.13"));
        let env = std::fs::read_to_string(dir.path().join("env-pip")).unwrap();
        for (k, v) in [("UV_CACHE_DIR", "uv-cache"), ("UV_PYTHON_INSTALL_DIR", "python")] {
            assert!(env.contains(&format!("{k}={}", place.at(v).display())), "{k}");
        }
        assert!(env.contains("UV_PYTHON_INSTALL_BIN=0") && env.contains("UV_NO_CONFIG=1"));
        // Once: nothing is run the second time.
        assert_eq!(try_set_up(&place, &uv, &go), (Ok(()), vec![2]));
        assert_eq!(std::fs::read_to_string(dir.path().join("log")).unwrap(), log);
        // Set up for another version of the list, or its Python gone: not ready.
        std::fs::write(place.installed(), LOCK.replace("pirateface==", "pirateface==9.")).unwrap();
        assert!(!place.ready());
        std::fs::write(place.installed(), LOCK).unwrap();
        std::fs::remove_file(place.python()).unwrap();
        assert!(!place.ready());
    }

    #[cfg(unix)]
    #[test]
    fn a_tool_that_does_not_answer_or_a_set_up_cut_short_is_not_ready() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        let uv = fake_uv(dir.path(), "pf 0.0.1");
        let (r, steps) = try_set_up(&place, &uv, &|| None);
        assert!(r.unwrap_err().contains("doesn't run on this computer") && steps == [1] && !place.ready());
        // Ready once; then cut short while it is set up again for a new list: not ready, also when
        // the app is gone at that moment (the mark goes first).
        let uv = fake_uv(dir.path(), &format!("pf {PF_TOOL}"));
        assert!(try_set_up(&place, &uv, &|| None).0.is_ok());
        std::fs::write(place.installed(), "an older list").unwrap();
        std::fs::write(dir.path().join("hang-pip"), "").unwrap();
        let log = dir.path().join("log");
        std::fs::remove_file(&log).unwrap();
        let installed = place.installed();
        let stop = || std::fs::read_to_string(&log).is_ok_and(|l| l.contains("pip sync")).then(|| assert!(!installed.exists())).map(|()| Stop::Private);
        let (r, _) = try_set_up(&place, &uv, &stop);
        assert_eq!(r, Err("Stopped: this app is in a private deployment now.".into()));
        assert!(!place.ready());
    }

    /// 17 Dec 2026 (Linux run L11, finding 2): an interrupted set-up left 98 MB in `python/.temp` for
    /// good. The stand-in for uv leaves one such file each time, as a real one does when it is ended.
    #[cfg(unix)]
    #[test]
    fn an_interrupted_set_up_leaves_nothing_for_good() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        let uv = fake_uv(dir.path(), &format!("pf {PF_TOOL}"));
        let names = || {
            let mut n: Vec<_> = std::fs::read_dir(place.at("python")).unwrap().flatten().map(|e| e.file_name().into_string().unwrap()).collect();
            n.sort();
            n
        };
        std::fs::write(dir.path().join("fail-venv"), "").unwrap();
        assert!(try_set_up(&place, &uv, &|| None).0.is_err());
        assert!(!place.at("python").exists(), "a set-up that failed leaves nothing");
        // What an earlier version of the app left after one.
        std::fs::create_dir_all(place.at("python/.temp/.tmpOAHYbU")).unwrap();
        // An older Python from before, one uv keeps files of its own beside.
        std::fs::create_dir_all(place.at("python/cpython-3.13.1-here/bin")).unwrap();
        std::fs::write(place.at("python/.gitignore"), "*").unwrap();
        // The next set-up starts without the leftovers, and ends without any.
        std::fs::remove_file(dir.path().join("fail-venv")).unwrap();
        std::fs::remove_file(dir.path().join("log")).unwrap();
        assert!(try_set_up(&place, &uv, &|| None).0.is_ok());
        assert!(!std::fs::read_to_string(dir.path().join("log")).unwrap().contains("leftovers"), "cleared before uv runs");
        assert_eq!(names(), [".gitignore", "cpython-3.13-here", "cpython-3.13.18-here"]);
        assert!(place.ready() && !place.at("uv-cache").exists());
        // Left by a version of the app before this one, with the tool ready: the next start clears it.
        std::fs::create_dir_all(place.at("python/.temp/.tmpold")).unwrap();
        sweep(&place);
        assert_eq!(names(), [".gitignore", "cpython-3.13-here", "cpython-3.13.18-here"]);
        assert!(place.ready());
        // Not ready (a set-up may be going on): the start touches nothing.
        std::fs::remove_file(place.installed()).unwrap();
        std::fs::create_dir_all(place.at("python/.temp/.tmpnow")).unwrap();
        sweep(&place);
        assert!(place.at("python/.temp/.tmpnow").exists());
    }

    /// Windows asks whether Python may use the network the first time the tool joins a swarm.
    #[cfg(unix)]
    #[test]
    fn windows_question_is_announced_until_a_swarm_download_has_finished() {
        let (a, b): (&[u8], &[u8]) = (b"part one", b"part two");
        let (one, two) = ("m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf");
        let r = rig(&[(one, a), (two, b)], &format!("put {} {one} 'part one'\nput {} {two} 'part two'\n", sha(a), sha(b)));
        let place = Place::new(r.path("own"));
        assert!(windows_may_ask(true, &place) && !windows_may_ask(false, &place));
        // Plainly from Hugging Face: the tool opens no port, so Windows hasn't asked.
        let mut job = r.job("Q4_K_M");
        job.share = false;
        r.d.add(job);
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert!(windows_may_ask(true, &place));
        // A version in one file, which the tool gets from Hugging Face all the same: not asked either.
        let single = rig(&[(FILE, BYTES)], &put_it());
        let place1 = Place::new(single.path("own"));
        single.d.add(single.job("Q4_K_M"));
        assert_eq!(single.end("Q4_K_M").state, "done");
        assert!(windows_may_ask(true, &place1));
        // Through the swarm.
        r.events.lock().unwrap().clear();
        for f in [one, two] {
            let _ = std::fs::remove_file(repo_dir(&r.path("hub"), REPO).join("snapshots").join(COMMIT).join(f));
        }
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert!(!windows_may_ask(true, &place), "asked by now, whatever the answer was");
        // Set up anew, the Python may be another one: asked again.
        let uv = fake_uv(r.dir.path(), &format!("pf {PF_TOOL}"));
        assert!(try_set_up(&place, &uv, &|| None).0.is_ok());
        assert!(windows_may_ask(true, &place));
    }

    #[cfg(unix)]
    #[test]
    fn a_finished_download_is_forgotten_when_another_file_takes_its_place() {
        let r = rig(&[(FILE, BYTES)], &put_it());
        r.d.add(r.job("Q4_K_M"));
        assert_eq!(r.end("Q4_K_M").state, "done");
        assert_eq!(r.d.now().len(), 1);
        r.d.forget_ended("org/Other", "Q4_K_M");
        assert_eq!(r.d.now().len(), 1);
        r.d.forget_ended(&REPO.to_lowercase(), "Q4_K_M");
        assert!(r.d.now().is_empty());
        // One that waits or runs isn't forgotten.
        let (r, _) = hanging();
        r.d.forget_ended(REPO, "Q4_K_M");
        assert_eq!(r.d.now().len(), 1);
        r.d.quit();
    }

    #[test]
    fn a_uv_that_is_not_the_expected_file_is_never_run() {
        let dir = tempfile::tempdir().unwrap();
        let place = Place::new(dir.path().join("own"));
        let asked = Mutex::new(Vec::new());
        let fetch = |url: &str, to: &Path, _: u64, _: &dyn Fn() -> bool| {
            asked.lock().unwrap().push(url.to_string());
            std::fs::write(to, b"not uv").map_err(|e| e.to_string())
        };
        let s = SetUp { uv_file: Some(&UV_FILES[0]), own_uv: &|| None, fetch: &fetch, step: &|_| panic!("no step was done"), stop: &|| None };
        let e = set_up(&place, &s).unwrap_err();
        assert!(e.contains("isn't the one OpenHydra expects"), "{e}");
        assert_eq!(*asked.lock().unwrap(), ["https://github.com/astral-sh/uv/releases/download/0.13.15/uv-aarch64-apple-darwin.tar.gz"]);
        assert!(!place.at("uv").exists() && !place.ready(), "what arrived is gone, and nothing was installed");
        // A connection that fails, then works: it is fetched again.
        let s = SetUp { fetch: &|_, _, _, _| Err(NO_CONNECTION.into()), ..s };
        assert_eq!(set_up(&place, &s), Err(NO_CONNECTION.into()));
        let s = SetUp { uv_file: None, ..s };
        assert!(set_up(&place, &s).unwrap_err().contains("isn't available for this computer"));
    }

    /// Nothing of a download is written to a log, and no shell is used.
    #[test]
    fn it_logs_nothing_and_uses_no_shell() {
        let src = include_str!("pf_tool.rs");
        let code = &src[..src.find("\n#[cfg(test)]\nmod tests").unwrap()];
        for w in ["println!", "eprint", "\"sh\"", "\"-lc\"", "\"cmd\"", "powershell", "Command::new"] {
            assert!(!code.contains(w), "{w}");
        }
    }

    /// By hand, for real (18 Dec 2026, the review's fixes): `OH_LIVE_PF` a scratch folder, `OH_LIVE_PHASE`:
    /// `setup`; `full` (SmolLM-135M-Instruct, every file checked; prints what was asked); `gguf` (a small
    /// GGUF); `cancel` (cancelled twice with an older snapshot beside it); `kill` (starts a download,
    /// writes the tool's id to `<folder>/tool.pid` and waits to be killed with SIGKILL).
    #[cfg(unix)]
    #[test]
    #[ignore = "downloads about 400 MB"]
    fn live_review_1218() {
        use openhydra_agent::{pirateface, weights_check};
        let dir = PathBuf::from(std::env::var("OH_LIVE_PF").expect("OH_LIVE_PF"));
        let phase = std::env::var("OH_LIVE_PHASE").expect("OH_LIVE_PHASE");
        let place = Place::new(dir.join("own"));
        let t0 = Instant::now();
        if phase == "setup" {
            set_up(&place, &SetUp { uv_file: this_computer(), own_uv: &|| None, fetch: &https_fetch, step: &|n| eprintln!("{:6.1}s set-up step {n}", t0.elapsed().as_secs_f64()), stop: &|| None }).unwrap();
            assert!(place.ready());
            return;
        }
        // Every request to Hugging Face, with the files it asks about.
        let asked: Arc<Mutex<Vec<String>>> = Arc::default();
        let a2 = Arc::clone(&asked);
        let hf = move |q: &weights_check::Request| {
            a2.lock().unwrap().push(format!("{} {}", q.url, q.form.as_deref().unwrap_or("").replace("paths=", "").replace('&', " ")));
            weights_check::https_transport(q)
        };
        let finder: &'static Discover = Box::leak(Box::new(Discover::new(Arc::new(hf), Arc::new(pirateface::https_transport), Box::new(|| true))));
        let events: Arc<Mutex<Vec<Event>>> = Arc::default();
        let hub = dir.join(format!("hub-{phase}"));
        let ev = Arc::clone(&events);
        let d = Arc::new(Downloads::new(Host {
            place: place.clone(),
            hub: hub.clone(),
            // `OH_LIVE_LOG`: the tool's own lines and libtorrent's (its PF_DEBUG) go to that file.
            tool: Box::new({
                let p = place.clone();
                move || {
                    let mut t = tool_of(&p)?;
                    if let Ok(log) = std::env::var("OH_LIVE_LOG") {
                        let main = t.first.pop()?.into_string().ok()?;
                        t.first.push(format!("import os, sys; os.environ['PF_DEBUG'] = '1'; sys.stderr = open({log:?}, 'a', buffering=1); {main}").into());
                    }
                    Some(t)
                }
            }),
            public_now: Box::new(|| true),
            share_now: Box::new(|| std::env::var("OH_LIVE_SHARE").as_deref() != Ok("0")),
            emit: Box::new(move |e| {
                eprintln!("{:6.1}s {} {:?}/{:?} via {} swarm {} hf {} {:?} {}", t0.elapsed().as_secs_f64(), e.state, e.done, e.total, e.via, e.from_swarm, e.from_hf, e.hf_why, e.why);
                ev.lock().unwrap().push(e.clone());
            }),
            check: Box::new(move |plan, version, snap, commit, progress, cancel| finder.check_download(plan, version, snap, commit, progress, cancel)),
            free: Box::new(openhydra_agent::ollama_import::free_bytes),
            grace: STOP_GRACE,
            hf_now: Box::new(|| true),
            check_pauses: vec![Duration::from_secs(5); 3],
        }));
        let (repo, version) = if phase == "gguf" { ("MaziyarPanahi/SmolLM-135M-Instruct-GGUF", "Q4_K_M") } else { ("HuggingFaceTB/SmolLM-135M-Instruct", "all") };
        let m = finder.model(repo, true, true);
        eprintln!("{repo}: hf {:?} pf {:?} {:?}", m.hf, m.pf, m.versions.iter().map(|v| (&v.id, v.size, v.on_pf, v.swarm, v.checkable)).collect::<Vec<_>>());
        let start = || {
            events.lock().unwrap().clear();
            let run = finder.begin(repo, version).unwrap();
            d.add(Job { plan: finder.plan(repo, version).unwrap(), version: version.into(), share: true, check_only: false, cancel: Arc::clone(&run.cancel), hold: Box::new(run) });
        };
        let end = || loop {
            std::thread::sleep(Duration::from_millis(100));
            if let Some(e) = events.lock().unwrap().iter().find(|e| matches!(e.state, "done" | "failed" | "cancelled" | "unchecked")) {
                return e.clone();
            }
        };
        let tool_env = || {
            let pid = std::fs::read(place.running()).ok().and_then(|b| serde_json::from_slice::<Left>(&b).ok()).map(|l| l.pid)?;
            let out = crate::proc::command("ps").args(["eww", "-o", "command=", "-p", &pid.to_string()]).output().ok()?;
            Some((pid, String::from_utf8_lossy(&out.stdout).into_owned()))
        };
        match phase.as_str() {
            "full" | "gguf" => {
                start();
                // While it runs: the tool's settings, and its network connections.
                let mut looked = false;
                for _ in 0..600 {
                    std::thread::sleep(Duration::from_millis(500));
                    if let (false, Some((pid, env))) = (looked, tool_env()) {
                        eprintln!("tool {pid}: PF_NO_DHT=1 {} PF_DISABLE {}", env.contains(" PF_NO_DHT=1 "), env.contains(" PF_DISABLE=1 "));
                        std::thread::sleep(Duration::from_secs(3));
                        let lsof = crate::proc::command("lsof").args(["-nP", "-a", "-p", &pid.to_string(), "-i"]).output().unwrap();
                        eprintln!("lsof:\n{}", String::from_utf8_lossy(&lsof.stdout));
                        looked = true;
                    }
                    if events.lock().unwrap().iter().any(|e| matches!(e.state, "done" | "failed" | "unchecked")) {
                        break;
                    }
                }
                let e = end();
                eprintln!("end: {e:?}");
                for a in asked.lock().unwrap().iter() {
                    eprintln!("asked: {a}");
                }
                if let Some(v) = finder.verified(repo, version) {
                    eprintln!("verified: {} weights {:?}, {} other files", v.files.len(), v.sha256, v.others.len());
                }
            }
            "cancel" => {
                // An older revision beside it: its own snapshot, blob and refs/main.
                let rd = repo_dir(&hub, repo);
                let old = rd.join("snapshots").join("0".repeat(40));
                std::fs::create_dir_all(&old).unwrap();
                std::fs::create_dir_all(rd.join("blobs")).unwrap();
                std::fs::create_dir_all(rd.join("refs")).unwrap();
                std::fs::write(rd.join("blobs").join("a".repeat(64)), b"an older model.safetensors").unwrap();
                std::os::unix::fs::symlink(format!("../../blobs/{}", "a".repeat(64)), old.join("model.safetensors")).unwrap();
                std::fs::write(old.join("config.json"), b"{\"older\":true}").unwrap();
                std::fs::write(rd.join("refs/main"), "0".repeat(40)).unwrap();
                for round in 1..=2 {
                    start();
                    while !events.lock().unwrap().iter().any(|e| e.done.is_some_and(|n| n > 5_000_000)) {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    assert!(finder.cancel(repo, version));
                    d.forget_running(repo, version);
                    let e = end();
                    eprintln!("round {round}: {} ; refs/main {}", e.state, std::fs::read_to_string(rd.join("refs/main")).unwrap());
                }
                eprintln!("older: {:?} {:?}", std::fs::read(old.join("model.safetensors")).map(|b| b.len()), std::fs::read_to_string(old.join("config.json")));
                for e in std::fs::read_dir(rd.join("snapshots")).unwrap().flatten() {
                    eprintln!("snapshot {:?}: {:?}", e.file_name(), std::fs::read_dir(e.path()).unwrap().flatten().map(|x| x.file_name()).collect::<Vec<_>>());
                }
                eprintln!("blobs: {:?}", std::fs::read_dir(rd.join("blobs")).unwrap().flatten().map(|x| x.file_name()).collect::<Vec<_>>());
            }
            "kill" => {
                start();
                while tool_env().is_none() {
                    std::thread::sleep(Duration::from_millis(100));
                }
                let (pid, _) = tool_env().unwrap();
                std::fs::write(dir.join("tool.pid"), pid.to_string()).unwrap();
                std::fs::write(dir.join("me.pid"), std::process::id().to_string()).unwrap();
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                }
            }
            _ => panic!("phase"),
        }
    }

    /// By hand, for real: the pinned uv, the tool, one model from the swarm and one from Hugging Face,
    /// and the second into an Ollama at `OH_LIVE_OLLAMA`. All of it in the folder `OH_LIVE_PF`; about
    /// 60 MB of tools, 79 MB and 491 MB of models.
    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "downloads about 630 MB"]
    fn live_set_up_download_and_add() {
        use openhydra_agent::{discover, ollama_import, pirateface, weights_check};
        let dir = PathBuf::from(std::env::var("OH_LIVE_PF").expect("OH_LIVE_PF"));
        let place = Place::new(dir.join("own"));
        let t0 = Instant::now();
        sweep(&place);
        let step = |n: u32| eprintln!("{:6.1}s set-up step {n}", t0.elapsed().as_secs_f64());
        set_up(&place, &SetUp { uv_file: this_computer(), own_uv: &|| None, fetch: &https_fetch, step: &step, stop: &|| None }).unwrap();
        assert!(place.ready());
        let finder: &'static Discover = Box::leak(Box::new(Discover::new(Arc::new(weights_check::https_transport), Arc::new(pirateface::https_transport), Box::new(|| true))));
        let events: Arc<Mutex<Vec<Event>>> = Arc::default();
        let (ev, p) = (Arc::clone(&events), place.clone());
        let hub = dir.join("hub");
        let d = Arc::new(Downloads::new(Host {
            place: place.clone(),
            hub: hub.clone(),
            // As the app's own, but sending at most 1 MB/s.
            tool: Box::new(move || {
                let mut t = tool_of(&p)?;
                let main = t.first.pop()?.into_string().ok()?;
                t.first.push(format!("import os; os.environ['PF_MAX_UPLOAD_RATE'] = '1'; {main}").into());
                Some(t)
            }),
            public_now: Box::new(|| true),
            share_now: Box::new(|| true),
            emit: Box::new(move |e| {
                eprintln!("{:6.1}s {} {:?} {:?}/{:?} {:?} B/s eta {:?} {} swarm {} hf {} {:?} {}", t0.elapsed().as_secs_f64(), e.state, e.version, e.done, e.total, e.speed, e.eta, e.via, e.from_swarm, e.from_hf, e.hf_why, e.why);
                ev.lock().unwrap().push(e.clone());
            }),
            check: Box::new(move |plan, version, snap, commit, progress, cancel| finder.check_download(plan, version, snap, commit, progress, cancel)),
            free: Box::new(ollama_import::free_bytes),
            grace: Duration::from_secs(5),
            hf_now: Box::new(|| true),
            check_pauses: vec![Duration::from_secs(5); 3],
        }));
        let get = |repo: &str, version: &str| -> Event {
            let m = finder.model(repo, true, true);
            eprintln!("{repo}: {:?}", m.versions.iter().map(|v| (&v.id, v.size, v.on_pf, v.swarm)).collect::<Vec<_>>());
            let run = finder.begin(repo, version).unwrap();
            d.add(Job { plan: finder.plan(repo, version).unwrap(), version: version.into(), share: true, check_only: false, cancel: Arc::clone(&run.cancel), hold: Box::new(run) });
            loop {
                std::thread::sleep(Duration::from_millis(100));
                if let Some(e) = events.lock().unwrap().iter().find(|e| e.repo == repo && matches!(e.state, "done" | "failed" | "cancelled")) {
                    return e.clone();
                }
            }
        };

        // While the swarm's file grows: copies of it, to compare what `written` says of each with what
        // had really arrived (its 16 KB blocks that are the finished file's).
        let copies = dir.join("copies");
        std::fs::create_dir_all(&copies).unwrap();
        let over = Arc::new(AtomicBool::new(false));
        let (o, from, to) = (Arc::clone(&over), place.swarm(), copies.clone());
        let copier = std::thread::spawn(move || {
            for i in 0.. {
                if o.load(Ordering::SeqCst) {
                    return;
                }
                let weights = std::fs::read_dir(&from).into_iter().flatten().flatten().map(|e| e.path().join("model.safetensors")).find(|p| p.is_file());
                if let Some(w) = weights {
                    let _ = crate::proc::command("cp").arg("-c").arg(w).arg(to.join(format!("{i:03}"))).output();
                }
                std::thread::sleep(Duration::from_millis(1000));
            }
        });
        let smol = "mlx-community/SmolLM-135M-Instruct-4bit";
        let e = get(smol, "all");
        over.store(true, Ordering::SeqCst);
        copier.join().unwrap();
        assert_eq!((e.state, e.from_hf), ("done", 0), "{e:?}");
        let whole = std::fs::read(snapshot(&hub, smol).unwrap().join("model.safetensors")).unwrap();
        let mut names: Vec<_> = std::fs::read_dir(&copies).unwrap().flatten().map(|e| e.path()).collect();
        names.sort();
        for n in names {
            use std::os::unix::fs::MetadataExt;
            let said = written(&n, whole.len() as u64, &mut Vec::new()).unwrap();
            let room = std::fs::metadata(&n).unwrap().blocks() * 512;
            let part = std::fs::read(&n).unwrap();
            let really: usize = part.chunks(16384).zip(whole.chunks(16384)).filter(|(a, b)| a == b).map(|(a, _)| a.len()).sum();
            eprintln!("copy {:?}: said {said}, really {really}, allocated {room}", n.file_name().unwrap());
        }

        let qwen = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
        let e = get(qwen, "Q4_K_M");
        assert_eq!((e.state, e.from_swarm, e.from_hf, e.hf_why), ("done", 0, 1, Some(HfWhy::NotInTorrent)), "{e:?}");
        // The app's own recognition of the Hugging Face cache.
        let path = snapshot(&hub, qwen).unwrap().join("qwen2.5-0.5b-instruct-q4_k_m.gguf");
        eprintln!("recognised: {:?}", weights_check::locate_path(&path, None));
        let Ok(base) = std::env::var("OH_LIVE_OLLAMA") else { return };
        let f = finder.verified(qwen, "Q4_K_M").unwrap();
        let name = discover::ollama_name(qwen, "Q4_K_M").unwrap();
        let job = ollama_import::Import { base: &base, name: &name, file: &f.files[0].0, sha256: &f.sha256[0], size: f.files[0].1.size };
        let progress = ollama_import::calmed(Duration::from_millis(500), |s| eprintln!("{s:?}"));
        eprintln!("{:6.1}s adding {name}", t0.elapsed().as_secs_f64());
        eprintln!("{:?}", ollama_import::import(&job, &ollama_import::free_bytes, &|_| Ok(()), progress, Arc::new(AtomicBool::new(false))));
        eprintln!("{:6.1}s added", t0.elapsed().as_secs_f64());
    }
}
