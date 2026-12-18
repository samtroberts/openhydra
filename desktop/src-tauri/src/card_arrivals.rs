//! Cards handed to the app from outside: a browser's "Open in OpenHydra" (`openhydra:card:…`), a
//! double-clicked `.openhydra` file, a link on the command line (card open flow design, contract B).
//!
//! Nothing here adds a card. An arrival is only kept, in memory, for the page to show its check;
//! the page adds it with `import_pending_card(id)` when the person presses the button, and confirms
//! it has dealt with it with `clear_pending_card(id)`. Until then a page reload, or a first-run
//! screen, finds it again with `peek_pending_card`.
//!
//! Limits come before any parsing of ours (F5): an `openhydra:` text over 16 KB is refused, only the
//! first 8 arguments are looked at, at most 10 arrivals a minute are kept and the window is brought
//! forward at most once a second, and at most 5 wait (a sixth is refused, not an older one dropped).
//!
//! A card that works as a key carries its secret in the text. It is never logged (only "a card
//! arrived (N bytes)"), never written to disk here, and never returned to the page: the page gets
//! the check (`ArrivalView`) and a handle (`id`).

use std::collections::{HashSet, VecDeque};
use std::time::{Duration, Instant};

/// An arriving `openhydra:` text longer than this is refused before it is parsed.
pub const MAX_CARD_LINK_BYTES: usize = 16 * 1024;
/// Only the first arguments are looked at for a card.
pub const MAX_ARGS_LOOKED_AT: usize = 8;
/// At most this many arrivals wait for the page.
pub const MAX_WAITING: usize = 5;
/// At most this many arrivals are kept a minute.
pub const MAX_PER_MINUTE: usize = 10;
/// The window is brought forward at most this many times a minute.
pub const MAX_FOCUS_PER_MINUTE: usize = 5;
/// A `.openhydra` file's contents (as `read_card_file` caps them), also when handed over.
pub const MAX_CARD_FILE_BYTES: usize = 256 * 1024;
const MINUTE: Duration = Duration::from_secs(60);
/// The window is brought forward at most this often, and a refusal is told at most this often.
const QUIET: Duration = Duration::from_secs(1);
/// The website page that shows a card the browser kept before the app was installed. A constant:
/// the page can't choose what is opened.
pub const CARD_WAITING_PAGE: &str = "https://openhydra.co/card#waiting";
/// A relaunch that clears a card's key from the process's arguments reads the waiting arrivals
/// from its standard input when started with this argument (never from the arguments themselves).
pub const CARD_HANDOVER_ARG: &str = "--card-handover";
/// The most a handover is read (5 waiting file cards of 256 KB, and the framing).
pub const MAX_HANDOVER_BYTES: u64 = 2 * 1024 * 1024;

thread_local! {
    /// How many times arriving text was parsed (a URL parse of an argument, a card parse for the
    /// check), so tests can prove a refusal happened before any.
    static PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Lines written by [`card_log`] in this thread, for tests.
    #[cfg(test)]
    static LOG: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn count_parse() {
    PARSES.with(|p| p.set(p.get() + 1));
}

#[cfg(test)]
pub fn parses() -> usize {
    PARSES.with(|p| p.get())
}

#[cfg(test)]
pub fn logged() -> Vec<String> {
    LOG.with(|l| l.borrow().clone())
}

/// The only way the arrival path writes a log line: callers pass sizes and codes, never text.
pub fn card_log(line: String) {
    #[cfg(test)]
    LOG.with(|l| l.borrow_mut().push(line.clone()));
    eprintln!("{line}");
}

/// How a card arrived.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// An `openhydra:` link (browser, command line).
    Link,
    /// A `.openhydra` file (its contents; capped at 256 KB when read).
    File,
}

/// One waiting arrival. Its text may hold a card's key, so `Debug` shows its size only.
#[derive(Clone)]
pub struct Arrival {
    pub id: u64,
    text: String,
    pub source: Source,
}

impl std::fmt::Debug for Arrival {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<card {}, {} bytes>", self.id, self.text.len())
    }
}

impl Arrival {
    pub fn bytes(&self) -> usize {
        self.text.len()
    }
    /// The card's text, for the check and the import only (never for a reply or a log).
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// Why an arrival wasn't kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    TooLong,
    TooMany,
    QueueFull,
}

impl Refusal {
    pub fn code(self) -> &'static str {
        match self {
            Refusal::TooLong => "too_long",
            Refusal::TooMany => "too_many",
            Refusal::QueueFull => "queue_full",
        }
    }
    pub fn text(self) -> &'static str {
        match self {
            Refusal::TooLong => "Could not read this card. The link is longer than a card can be. Ask for it again, or use the file instead.",
            Refusal::TooMany => "Too many cards arrived at once, so some were ignored. Open the link again if you meant to.",
            Refusal::QueueFull => "5 cards are already waiting, so this one was ignored. Deal with the waiting cards, then open the link again.",
        }
    }
    fn index(self) -> usize {
        self as usize
    }
}

/// What [`Arrivals::offer`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offered {
    /// Kept, under this id. `focus`: bring the window forward now.
    Queued { id: u64, bytes: usize, focus: bool },
    /// The very same text is already waiting: nothing new is kept (a link can reach the app twice,
    /// through the deep-link plugin and through the arguments).
    AlreadyWaiting { id: u64, focus: bool },
    /// Refused. `count`: refusals of this kind since the app started; `tell`: tell the page now
    /// (at most once a second per kind).
    Refused { why: Refusal, count: u64, tell: bool },
}

/// The waiting arrivals, in memory only.
#[derive(Default)]
pub struct Arrivals {
    items: VecDeque<Arrival>,
    /// When each arrival in the last minute came (new ones and repeats of a waiting one).
    kept: VecDeque<Instant>,
    /// When the window was brought forward in the last minute.
    focused: VecDeque<Instant>,
    refused: [u64; 3],
    last_told: [Option<Instant>; 3],
}

impl std::fmt::Debug for Arrivals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arrivals").field("waiting", &self.items).field("refused", &self.refused).finish()
    }
}

/// An id for an arrival: random, below 2^53 (a JavaScript number), never 0. Not a counter, so a
/// page can't name an arrival it wasn't given; a cleared id is never waiting again.
fn new_id(taken: &VecDeque<Arrival>) -> u64 {
    loop {
        let id = random_u64() & ((1u64 << 53) - 1);
        if id != 0 && !taken.iter().any(|a| a.id == id) {
            return id;
        }
    }
}

/// 64 random bits from the standard library's per-process random hash keys (seeded from the
/// operating system), mixed with a counter and the time. No new dependency.
pub fn random_u64() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(N.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    h.finish()
}

impl Arrivals {
    /// Keep an arriving card's text for the page, or refuse it. No parsing happens here. Every
    /// arrival counts toward the per-minute cap, a repeat of a waiting card too (review C2).
    pub fn offer(&mut self, text: String, source: Source, now: Instant) -> Offered {
        let cap = match source {
            Source::Link => MAX_CARD_LINK_BYTES,
            Source::File => MAX_CARD_FILE_BYTES,
        };
        if text.len() > cap {
            return self.refuse(Refusal::TooLong, now);
        }
        while self.kept.front().is_some_and(|t| now.duration_since(*t) >= MINUTE) {
            self.kept.pop_front();
        }
        if self.kept.len() >= MAX_PER_MINUTE {
            return self.refuse(Refusal::TooMany, now);
        }
        self.kept.push_back(now);
        if let Some(a) = self.items.iter().find(|a| a.text == text) {
            // Already waiting (a link reaches the app twice on Windows/Linux, or a page repeats
            // it): nothing new, and the window isn't brought forward again.
            return Offered::AlreadyWaiting { id: a.id, focus: false };
        }
        if self.items.len() >= MAX_WAITING {
            return self.refuse(Refusal::QueueFull, now);
        }
        let id = new_id(&self.items);
        let bytes = text.len();
        self.items.push_back(Arrival { id, text, source });
        Offered::Queued { id, bytes, focus: self.focus(now) }
    }

    /// Count a refusal (also one found before [`Self::offer`], such as an over-long argument).
    pub fn refuse(&mut self, why: Refusal, now: Instant) -> Offered {
        let i = why.index();
        self.refused[i] += 1;
        let tell = self.last_told[i].is_none_or(|t| now.duration_since(t) >= QUIET);
        if tell {
            self.last_told[i] = Some(now);
        }
        Offered::Refused { why, count: self.refused[i], tell }
    }

    /// At most once a second and [`MAX_FOCUS_PER_MINUTE`] times a minute.
    fn focus(&mut self, now: Instant) -> bool {
        while self.focused.front().is_some_and(|t| now.duration_since(*t) >= MINUTE) {
            self.focused.pop_front();
        }
        let ok = self.focused.len() < MAX_FOCUS_PER_MINUTE && self.focused.back().is_none_or(|t| now.duration_since(*t) >= QUIET);
        if ok {
            self.focused.push_back(now);
        }
        ok
    }

    /// The first waiting arrival; it stays until [`Self::clear`].
    #[cfg(test)]
    pub fn peek(&self) -> Option<&Arrival> {
        self.items.front()
    }

    /// The arrival waiting after `after` (the page's "Next"), without clearing `after`. `after`
    /// not waiting (already cleared, or never given): the first.
    pub fn peek_after(&self, after: Option<u64>) -> Option<&Arrival> {
        match after.and_then(|id| self.items.iter().position(|a| a.id == id)) {
            Some(i) => self.items.get(i + 1),
            None => self.items.front(),
        }
    }

    pub fn get(&self, id: u64) -> Option<&Arrival> {
        self.items.iter().find(|a| a.id == id)
    }

    /// The page has dealt with this arrival. `false`: it wasn't waiting.
    pub fn clear(&mut self, id: u64) -> bool {
        let before = self.items.len();
        self.items.retain(|a| a.id != id);
        self.items.len() != before
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Everything waiting, copied (a restart hands these over; they stay here until it is
    /// confirmed).
    pub fn all(&self) -> Vec<Arrival> {
        self.items.iter().cloned().collect()
    }
}

/// What the app does about an [`Offered`]: the log line (sizes and codes only), the event for the
/// page (`card-opened` `{ id, bytes }`, `card-refused` `{ code, text, count }`), and whether to bring
/// the window forward.
pub struct Told {
    pub log: Option<String>,
    pub event: Option<(&'static str, serde_json::Value)>,
    pub focus: bool,
}

pub fn told(o: &Offered) -> Told {
    match *o {
        Offered::Queued { id, bytes, focus } => Told {
            log: Some(format!("openhydra: a card arrived ({bytes} bytes)")),
            event: Some(("card-opened", serde_json::json!({ "id": id, "bytes": bytes }))),
            focus,
        },
        Offered::AlreadyWaiting { focus, .. } => Told { log: Some("openhydra: a card arrived that is already waiting".into()), event: None, focus },
        Offered::Refused { why, count, tell } => Told {
            log: tell.then(|| format!("openhydra: a card was refused ({}, {count} so far)", why.code())),
            event: tell.then(|| ("card-refused", serde_json::json!({ "code": why.code(), "text": why.text(), "count": count }))),
            focus: false,
        },
    }
}

/// The app's waiting arrivals.
#[derive(Debug, Default)]
pub struct PendingCards(pub std::sync::Mutex<Arrivals>);

// ── the command line ──

/// A card named on the command line.
#[derive(Debug)]
pub enum ArgCard {
    /// `openhydra:…` or `file://…`.
    Url(url::Url),
    /// A path ending in `.openhydra`.
    Path(String),
}

fn ends_with_card_ext(arg: &str) -> bool {
    let b = arg.as_bytes();
    b.len() >= 10 && b[b.len() - 10..].eq_ignore_ascii_case(b".openhydra")
}

/// Whether `arg` starts with `prefix`, letters in any case (a URL scheme is case-insensitive, and
/// the URL parser the OS hand-over and the deep-link plugin use lowercases it).
fn starts_with_ci(arg: &str, prefix: &str) -> bool {
    arg.len() >= prefix.len() && arg.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// An `openhydra:` link, in any case.
pub fn is_link_arg(arg: &str) -> bool {
    starts_with_ci(arg, "openhydra:")
}

/// Whether an argument names a card (link, file URL or `.openhydra` path). No parsing.
pub fn is_card_arg(arg: &str) -> bool {
    is_link_arg(arg) || starts_with_ci(arg, "file://") || ends_with_card_ext(arg)
}

/// An option: an argument that starts with `-`.
fn is_option(arg: &str) -> bool {
    arg.starts_with('-')
}

/// The app's own options: those before the first argument that isn't one (review H4). A link that
/// became several arguments (a `"` inside it, on Windows) comes after its own first part, so it
/// can't supply an option.
pub fn leading_options<S: AsRef<str>, I: IntoIterator<Item = S>>(args: I) -> Vec<String> {
    args.into_iter().map(|a| a.as_ref().to_string()).take_while(|a| is_option(a)).take(MAX_ARGS_LOOKED_AT).collect()
}

/// The card named on the command line (the program's own name already left out): only the first
/// argument that isn't an option, and only when it is a card (review H4); every other argument is
/// ignored. An over-long one is refused before it is parsed.
pub fn card_in_args<I: IntoIterator<Item = String>>(args: I) -> Option<Result<ArgCard, Refusal>> {
    let arg = args.into_iter().take(MAX_ARGS_LOOKED_AT + 1).find(|a| !is_option(a))?;
    if !is_card_arg(&arg) {
        return None;
    }
    if arg.len() > MAX_CARD_LINK_BYTES {
        return Some(Err(Refusal::TooLong));
    }
    if is_link_arg(&arg) || starts_with_ci(&arg, "file://") {
        count_parse();
        return arg.parse::<url::Url>().ok().map(|u| Ok(ArgCard::Url(u)));
    }
    Some(Ok(ArgCard::Path(arg)))
}

/// Whether these arguments (the program's name left out) carry a card's secret: any `openhydra:`
/// argument, in any case and of any length, whose card has a key beside it, whatever happened to
/// the card since (refused, failed its check, never shown, cancelled). On macOS a link never
/// arrives in the arguments.
pub fn args_hold_a_key<I: IntoIterator<Item = String>>(args: I) -> bool {
    args.into_iter().filter(|a| is_link_arg(a)).any(|a| {
        count_parse();
        let lower = format!("openhydra:{}", &a["openhydra:".len()..]);
        // A link the app can't read (broken by a `"` on the command line, cut short) may still
        // carry a key's bytes: it counts, for offering the restart only (Linux run 10 Dec).
        openhydra_agent::CardLink::parse(&lower).map_or(true, |l| l.holder_secret.is_some())
    })
}

/// The arguments for any relaunch: only the app's own options (those before the first argument
/// that isn't one), without the sign-in "start hidden" flag (the person asked for the restart and
/// expects the window) and without an earlier hand-over flag; every card and anything after it is
/// left out. Plus the hand-over flag when the relaunch takes over the waiting cards.
pub fn relaunch_args(args_os: &[std::ffi::OsString], hidden_arg: &str, handover: bool) -> Vec<std::ffi::OsString> {
    let mut out: Vec<std::ffi::OsString> = leading_options(args_os.iter().skip(1).map(|a| a.to_string_lossy().into_owned()))
        .into_iter()
        .filter(|s| s != CARD_HANDOVER_ARG && s != hidden_arg)
        .map(Into::into)
        .collect();
    if handover {
        out.push(CARD_HANDOVER_ARG.into());
    }
    out
}

// ── handing the waiting cards to a restarted app (review C7, H5, H6) ──
//
// 1. The old app writes `card-handover.json` (0600, beside the app's other files): a one-time random
//    token and `"state": "offered"`. No card is in it.
// 2. It starts the new app with `--card-handover` (an option, before any other argument) and writes
//    the token, a newline and the waiting cards to the new app's standard input (a pipe).
// 3. The new app, before anything else, reads that file. Without it (or not "offered") the flag
//    does nothing and standard input isn't read. Else it reads standard input (at most 2 MB, 5 s);
//    the token must match. It then writes `"state": "taken"` and waits (at most 30 s) until the old
//    app has removed the file, which the old app does as its very last step after releasing the
//    single-instance lock. Its cards then arrive as any arrival does (size, count and rate limits).
// 4. The old app waits at most 10 s for "taken". Taken: it clears the cards it handed over and
//    quits. Not taken: it stops the new app, removes the file, keeps every card and stays up.

#[derive(serde::Serialize, serde::Deserialize)]
struct HandoverItem {
    text: String,
    source: Source,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct HandoverFile {
    token: String,
    state: String,
}

/// A one-time token (128 random bits, hex).
pub fn new_token() -> String {
    format!("{:016x}{:016x}", random_u64(), random_u64())
}

fn write_handover_file(path: &std::path::Path, token: &str, state: &str) -> std::io::Result<()> {
    use std::io::Write;
    let tmp = path.with_extension(format!("{}.tmp", random_u64()));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    let mut f = o.open(&tmp)?;
    f.write_all(&serde_json::to_vec(&HandoverFile { token: token.into(), state: state.into() }).unwrap_or_default())?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

fn read_handover_file(path: &std::path::Path) -> Option<HandoverFile> {
    std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

/// Step 1 (old app).
pub fn offer_handover(path: &std::path::Path, token: &str) -> std::io::Result<()> {
    write_handover_file(path, token, "offered")
}

/// Step 2 (old app): what goes to the new app's standard input.
pub fn handover_bytes(token: &str, items: &[Arrival]) -> Vec<u8> {
    let v: Vec<HandoverItem> = items.iter().map(|a| HandoverItem { text: a.text.clone(), source: a.source }).collect();
    let mut out = format!("{token}\n").into_bytes();
    out.extend(serde_json::to_vec(&v).unwrap_or_default());
    out
}

/// Step 3 (new app): the cards handed over, or `None` when this app wasn't started by a restart
/// (no offer file, or not "offered": standard input isn't touched), or the token doesn't match,
/// or nothing arrived in time. `stdin` is called only when an offer is waiting.
pub fn take_handover<R: std::io::Read + Send + 'static>(path: &std::path::Path, stdin: impl FnOnce() -> R, wait: Duration) -> Option<Vec<(String, Source)>> {
    use std::io::Read;
    let offer = read_handover_file(path).filter(|f| f.state == "offered")?;
    let r = stdin();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let ok = r.take(MAX_HANDOVER_BYTES).read_to_end(&mut buf).is_ok();
        let _ = tx.send(ok.then_some(buf));
    });
    let buf = rx.recv_timeout(wait).ok().flatten()?;
    let nl = buf.iter().position(|&b| b == b'\n')?;
    if buf[..nl] != *offer.token.as_bytes() {
        return None;
    }
    let items: Vec<HandoverItem> = serde_json::from_slice(&buf[nl + 1..]).ok()?;
    write_handover_file(path, &offer.token, "taken").ok()?;
    Some(items.into_iter().take(MAX_WAITING).map(|i| (i.text, i.source)).collect())
}

/// Step 3 (new app): wait until the old app removed the file (it has released the lock), at most
/// `wait`.
pub fn wait_handover_gone(path: &std::path::Path, wait: Duration) {
    let until = Instant::now() + wait;
    while path.exists() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Step 4 (old app): whether the new app took the cards with this token within `wait`.
pub fn handover_taken(path: &std::path::Path, token: &str, wait: Duration) -> bool {
    let until = Instant::now() + wait;
    loop {
        if read_handover_file(path).is_some_and(|f| f.token == token && f.state == "taken") {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// One restart at a time (review C7): a second `restart_app` while one runs is refused.
#[derive(Debug, Default)]
pub struct RestartGate(std::sync::atomic::AtomicBool);

impl RestartGate {
    pub const fn new() -> Self {
        RestartGate(std::sync::atomic::AtomicBool::new(false))
    }
    /// `true`: this call may restart; `false`: one is already under way.
    pub fn begin(&self) -> bool {
        self.0.compare_exchange(false, true, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst).is_ok()
    }
    /// The restart failed and the app stays up: another may be tried.
    pub fn end(&self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

// ── what the page is shown for an arrival ──

/// What this computer knows that changes what an arrival means.
#[derive(Debug, Default, Clone)]
pub struct ArrivalContext {
    /// The cards already added (`cards.json`, expired ones too).
    pub cards: Vec<openhydra_agent::Card>,
    /// This computer's sharing peer id, when known.
    pub own_peer: Option<String>,
    /// The models this computer's engines run.
    pub local_models: HashSet<String>,
    /// `false` in a private deployment.
    pub public_network: bool,
    /// The groups this computer is in (owner, or a member whose credential hasn't expired); `None`:
    /// couldn't be read.
    pub groups: Option<HashSet<String>>,
    /// The `holder_key`s of the held cards that work as a key whose key this computer keeps.
    pub held_keys: HashSet<String>,
    /// The models this computer's own provider shares now (it answers them first).
    pub own_shared: HashSet<String>,
    /// The models the gateway's groups list, each with the groups listing it (pinned to them).
    pub group_listed: std::collections::BTreeMap<String, Vec<String>>,
}

/// One thing the page must say about an arrival, beyond its verdict.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Note {
    pub code: &'static str,
    pub text: String,
    /// For `replaces` and `older`: when the card already held was signed (unix ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<u64>,
}

/// `peek_pending_card`'s answer: the check, never the text.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ArrivalView {
    /// The handle for `import_pending_card` and `clear_pending_card`.
    pub id: u64,
    pub bytes: usize,
    /// How many arrivals wait, this one included.
    pub waiting: usize,
    pub source: Source,
    /// `ok`, or why the card can't be added: `expired`, `newer`, `tampered`, `path`, `malformed`.
    pub check: &'static str,
    /// The sentence for a failed check (`null` when `ok`).
    pub message: Option<String>,
    /// For `expired`: when it expired (unix ms).
    pub expired_at: Option<u64>,
    /// When `ok`: exactly `preview_card`'s answer (verdict `public`, `group`, `holder`, `nokey`).
    pub card: Option<crate::PreviewedCard>,
    /// In the order to show them.
    pub notes: Vec<Note>,
}

/// A failed check's code and sentence.
fn failed(e: &openhydra_agent::CardError) -> (&'static str, String, Option<u64>) {
    use openhydra_agent::CardError as E;
    match e {
        E::UnsupportedSchema(_) => ("newer", "This card was made by a newer version of OpenHydra. Update the app to add it.".into(), None),
        E::Crypto(s) if s.starts_with("unsupported signature algorithm") => {
            ("newer", "This card was made by a newer version of OpenHydra. Update the app to add it.".into(), None)
        }
        E::Expired { expires_at, .. } => ("expired", "Genuine, but this card has expired. Ask the person who sent it for a new card.".into(), Some(*expires_at)),
        E::BadSignature => ("tampered", "Not a genuine card. Do not use it. The signature does not match the provider key inside it, so it was changed after it was made.".into(), None),
        E::PeerIdMismatch { .. } => ("tampered", "Not a genuine card. Do not use it. The key inside it does not belong to the computer it names.".into(), None),
        E::MissingSignature => ("tampered", "Not a genuine card. Do not use it. It carries no signature.".into(), None),
        E::PathLeak(_) => ("path", "This card was refused. It names a file path or a username, which a card must never carry. Ask for one made again from the app.".into(), None),
        E::Malformed(_) | E::Crypto(_) => ("malformed", "Could not read this card. The link is damaged or cut short. Ask for it again, or use the file instead.".into(), None),
    }
}

/// "9 Dec 2026" (UTC) for unix ms.
pub fn day_words(ms: u64) -> String {
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = (ms / 86_400_000) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!("{d} {} {y}", MONTHS[(m - 1) as usize])
}

/// The check the page shows for an arrival (parses and verifies the card; adds nothing).
pub fn view(a: &Arrival, waiting: usize, now_ms: u64, ctx: &ArrivalContext) -> ArrivalView {
    let base = |check: &'static str, message: Option<String>, expired_at: Option<u64>| ArrivalView {
        id: a.id,
        bytes: a.bytes(),
        waiting,
        source: a.source,
        check,
        message,
        expired_at,
        card: None,
        notes: Vec::new(),
    };
    count_parse();
    let link = match openhydra_agent::CardLink::parse(a.text()) {
        Ok(l) => l,
        Err(e) => {
            let (c, m, x) = failed(&e);
            return base(c, Some(m), x);
        }
    };
    if let Err(e) = openhydra_agent::verify_card(&link.card, now_ms) {
        let (c, m, x) = failed(&e);
        return base(c, Some(m), x);
    }
    let shown = crate::previewed_from(link.card.clone(), link.key_state());
    let mut out = base("ok", None, None);
    out.notes = notes(&link.card, link.key_state(), now_ms, ctx);
    out.card = Some(shown);
    out
}

fn note(code: &'static str, text: String) -> Note {
    Note { code, text, at: None }
}

/// What the page must say about a verified card (`key`: what its link holds of its key), in order.
pub fn notes(c: &openhydra_agent::Card, key: openhydra_agent::HolderKeyState, now_ms: u64, ctx: &ArrivalContext) -> Vec<Note> {
    let model = &c.model_id;
    if ctx.own_peer.as_deref().is_some_and(|p| !p.is_empty() && p == c.libp2p_peer_id) {
        return vec![note("own", "This is your own model's card. You don't need to add it: your computer already uses its own models first.".into())];
    }
    let mut out = Vec::new();
    let group = !c.swarm_public_key.is_empty();
    if !ctx.public_network && !group {
        out.push(note("private_deployment", "This app is set to your organisation's private network, so it can't reach this card's computer.".into()));
    }
    if group {
        match &ctx.groups {
            Some(g) if !g.contains(&c.swarm_public_key) => out.push(note(
                "not_member",
                "Private to a group you are not in. You are not a member, so this card gives you nothing yet. Ask its owner to invite you.".into(),
            )),
            None => out.push(note(
                "group_unknown",
                "Private to a group. Only its members can use it. Your groups couldn't be read just now, so the app can't tell whether you are one.".into(),
            )),
            _ => {}
        }
    }
    let same: Vec<&openhydra_agent::Card> = ctx.cards.iter().filter(|x| x.libp2p_peer_id == c.libp2p_peer_id && x.model_id == c.model_id).collect();
    let key_kept = |x: &openhydra_agent::Card| ctx.held_keys.contains(&x.holder_key);
    let with_key = key == openhydra_agent::HolderKeyState::Present;
    if let Some(x) = same.iter().find(|x| !x.signature.is_empty() && x.signature == c.signature) {
        if c.is_holder() && with_key && !key_kept(x) {
            // Review C11: the key was lost here; the import puts it back.
            out.push(note("repair_key", format!("You have this card, but its key isn't on this computer any more, so {model} can't be used with it. Add it again to put the key back.")));
        } else {
            out.push(note("held", "You already have this card.".into()));
        }
    } else if let Some(old) = same.iter().find(|x| x.signed_at < c.signed_at) {
        out.push(Note { code: "replaces", text: format!("This replaces the card you added on {}.", day_words(old.signed_at)), at: Some(old.signed_at) });
    } else if let Some(tie) = same.iter().find(|x| x.signed_at == c.signed_at) {
        // Review C10: neither is newer.
        out.push(Note {
            code: "same_time",
            text: format!("You already have a different card from this computer for {model}, made at the same moment. Adding this one replaces it."),
            at: Some(tie.signed_at),
        });
    } else if let Some(newer) = same.first() {
        out.push(Note {
            code: "older",
            text: format!("You already have a newer card from this computer for {model}. Adding this one replaces it with this older one."),
            at: Some(newer.signed_at),
        });
    }
    out.extend(route_note(c, with_key, now_ms, ctx));
    if ctx.own_shared.contains(model) {
        // Review H2: this computer's own provider joins any card's pinned set and goes first
        // (agent consumer: `card_peer_ids`, own provider moved to the front).
        out.push(note("serves", format!("This computer shares {model} itself, so it answers requests for {model} first. Other computers are used only when it can't.")));
    } else if ctx.local_models.contains(model) {
        out.push(note("runs_here", format!("This computer runs {model} but doesn't share it, so OpenHydra doesn't send requests for {model} to this computer.")));
    }
    out
}

/// Where requests for the card's model go once it is added (review C1): the router's own rule
/// (`openhydra_agent::cards::pin_of`, then a group listing the name) on the cards adding it would
/// leave. `None` when nothing else is held or listed for the name (the card alone serves it).
fn route_note(c: &openhydra_agent::Card, with_key: bool, now_ms: u64, ctx: &ArrivalContext) -> Option<Note> {
    use openhydra_agent::cards::CardPin;
    let model = &c.model_id;
    let listed = ctx.group_listed.get(model).cloned().unwrap_or_default();
    // What adding does: a card for the same computer and model is replaced.
    let mut after: Vec<openhydra_agent::Card> = ctx.cards.iter().filter(|x| !(x.libp2p_peer_id == c.libp2p_peer_id && x.model_id == c.model_id)).cloned().collect();
    let others = after.iter().any(|x| x.model_id == *model);
    if !others && listed.is_empty() {
        return None;
    }
    after.push(c.clone());
    let holds = |x: &openhydra_agent::Card| if x.signature == c.signature { with_key } else { ctx.held_keys.contains(&x.holder_key) };
    let pin = openhydra_agent::cards::pin_with_groups(openhydra_agent::cards::pin_of(&after, &holds, model, now_ms), listed.clone(), Vec::new());
    let (peers, class) = match &pin {
        CardPin::Private { peers, .. } => (peers, "group"),
        CardPin::Holder { peers, .. } => (peers, "key"),
        CardPin::Public { peers, .. } => (peers, "public"),
        CardPin::None => return None,
    };
    let used = peers.iter().any(|p| p.libp2p_peer_id == c.libp2p_peer_id);
    let computers: HashSet<&str> = peers.iter().map(|p| p.libp2p_peer_id.as_str()).collect();
    let others_unused = after.iter().any(|x| x.model_id == *model && x.signature != c.signature && !peers.iter().any(|p| p.libp2p_peer_id == x.libp2p_peer_id));
    let stop = if others_unused { format!(" Your other card for {model} stops being used.") } else { String::new() };
    Some(match (class, used) {
        ("group", false) => note(
            "route_unused",
            if after.iter().any(|x| x.model_id == *model && !x.swarm_public_key.is_empty()) {
                format!("This card won't be used: requests for {model} go only to your group's computers while you have a group card for {model}.")
            } else {
                format!("This card won't be used: requests for {model} go only to your group's computers, because a group you're in lists {model}.")
            },
        ),
        ("key", false) => note("route_unused", format!("This card won't be used: requests for {model} go only to the computer of your card that works as a key for {model}, while you keep it.")),
        ("public", false) => note("route_unused", format!("This card won't be used for {model} now.")),
        ("group", true) => note("route_group", format!("After adding, requests for {model} go only to the computers of your group cards for {model}, this one included.{stop}")),
        ("key", true) if computers.len() > 1 => {
            note("route_key", format!("After adding, requests for {model} go only to the computers of your cards that work as a key for {model}, this one included.{stop}"))
        }
        ("key", true) => note("route_key", format!("After adding, requests for {model} go only to this card's computer.{stop}")),
        _ if computers.len() > 1 => note("route_either", format!("After adding, requests for {model} can go to either this card's computer or your other card's computer.")),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(n: usize) -> String {
        format!("openhydra:card:{n:04}")
    }

    /// An `openhydra:` text over 16 KB is refused by the queue and on the command line, and nothing
    /// parses it first; exactly 16 KB is kept. A file's contents aren't held to it (256 KB when read).
    #[test]
    fn a_link_over_16_kb_is_refused_before_any_parse() {
        let mut q = Arrivals::default();
        let now = Instant::now();
        let long = format!("openhydra:card:{}", "A".repeat(MAX_CARD_LINK_BYTES));
        let before = parses();
        assert!(matches!(q.offer(long.clone(), Source::Link, now), Offered::Refused { why: Refusal::TooLong, count: 1, tell: true }));
        assert!(matches!(card_in_args(vec!["--x".to_string(), long.clone()]), Some(Err(Refusal::TooLong))));
        let long_path = format!("/tmp/{}.openhydra", "a".repeat(MAX_CARD_LINK_BYTES));
        assert!(matches!(card_in_args(vec![long_path]), Some(Err(Refusal::TooLong))));
        assert_eq!(parses(), before, "refused before any parse");
        assert_eq!(q.len(), 0);
        let exact = format!("openhydra:card:{}", "A".repeat(MAX_CARD_LINK_BYTES - "openhydra:card:".len()));
        assert_eq!(exact.len(), MAX_CARD_LINK_BYTES);
        assert!(matches!(q.offer(exact.clone(), Source::Link, now), Offered::Queued { .. }));
        assert!(matches!(card_in_args(vec![exact]), Some(Ok(ArgCard::Url(_)))));
        assert_eq!(parses(), before + 1, "an accepted argument is parsed once");
        assert!(matches!(q.offer("{".repeat(20_000), Source::File, now), Offered::Queued { .. }));
        // Review H6: a file's contents are capped too (as when read), also when handed over.
        assert!(matches!(q.offer("{".repeat(MAX_CARD_FILE_BYTES + 1), Source::File, now), Offered::Refused { why: Refusal::TooLong, .. }));
        // The page is told, with a plain code and sentence, at most once a second per kind.
        let t = told(&q.offer(long.clone(), Source::Link, now));
        assert!(t.log.is_none() && t.event.is_none() && !t.focus, "the second within a second is counted, not told");
        let t = told(&q.offer(long, Source::Link, now + Duration::from_secs(1)));
        let (name, payload) = t.event.unwrap();
        assert_eq!(name, "card-refused");
        assert_eq!(payload, serde_json::json!({ "code": "too_long", "text": Refusal::TooLong.text(), "count": 4 }));
    }

    /// Only the first argument that isn't an option is looked at, after at most 8 options.
    #[test]
    fn only_the_first_8_arguments_are_looked_at() {
        let junk = |n: usize| (0..n).map(|i| format!("--flag{i}")).collect::<Vec<_>>();
        let mut eight = junk(8);
        eight.push(link(1));
        assert!(matches!(card_in_args(eight), Some(Ok(ArgCard::Url(u))) if u.as_str() == link(1)));
        let mut nine = junk(9);
        nine.push(link(1));
        assert!(card_in_args(nine).is_none());
        assert!(matches!(card_in_args(vec!["C:\\Users\\me\\Downloads\\Qwen.OPENHYDRA".to_string()]), Some(Ok(ArgCard::Path(_)))));
        assert!(card_in_args(vec!["--hidden".to_string(), "https://openhydra.co".to_string()]).is_none());
    }

    /// 11 arrivals in a minute: 10 kept (each dealt with at once, so the queue isn't what stops
    /// them), the 11th refused as too many; a minute after the first, one more is kept.
    #[test]
    fn at_most_10_arrivals_a_minute_are_kept() {
        let mut q = Arrivals::default();
        let t0 = Instant::now();
        let mut kept = 0;
        for i in 0..11 {
            match q.offer(link(i), Source::Link, t0 + Duration::from_secs(i as u64)) {
                Offered::Queued { id, .. } => {
                    kept += 1;
                    assert!(q.clear(id));
                }
                Offered::Refused { why, .. } => assert_eq!((i, why), (10, Refusal::TooMany)),
                o => panic!("{o:?}"),
            }
        }
        assert_eq!(kept, 10);
        assert!(matches!(q.offer(link(99), Source::Link, t0 + Duration::from_secs(60)), Offered::Queued { .. }));
    }

    /// At most 5 wait; a sixth is refused (the five already waiting stay, in order) and the page is
    /// told `queue_full`.
    #[test]
    fn the_queue_holds_5_and_refuses_the_sixth() {
        let mut q = Arrivals::default();
        let t0 = Instant::now();
        let ids: Vec<u64> = (0..5)
            .map(|i| match q.offer(link(i), Source::Link, t0) {
                Offered::Queued { id, .. } => id,
                o => panic!("{o:?}"),
            })
            .collect();
        assert!(matches!(q.offer(link(5), Source::Link, t0), Offered::Refused { why: Refusal::QueueFull, count: 1, tell: true }));
        assert_eq!(q.len(), 5);
        assert_eq!(q.peek().unwrap().id, ids[0]);
        assert_eq!(q.peek().unwrap().text(), link(0));
        assert!(q.clear(ids[0]));
        assert_eq!(q.peek().unwrap().text(), link(1));
        assert!(matches!(q.offer(link(5), Source::Link, t0), Offered::Queued { .. }), "room again");
    }

    /// The page reads the first arrival as often as it likes (a reload, a first-run screen); only
    /// its acknowledgement removes it.
    #[test]
    fn the_waiting_card_survives_a_second_read_until_acknowledged() {
        let mut q = Arrivals::default();
        let Offered::Queued { id, .. } = q.offer(link(1), Source::Link, Instant::now()) else { panic!() };
        assert_eq!(q.peek().map(|a| a.id), Some(id));
        assert_eq!(q.peek().map(|a| a.id), Some(id), "a second read finds it again");
        assert_eq!(q.len(), 1);
        assert!(!q.clear(id + 1), "another id clears nothing");
        assert!(q.clear(id));
        assert!(q.peek().is_none());
        assert!(!q.clear(id), "twice is harmless");
    }

    /// An arrival before the page is ready (first launch: identity being made, page not loaded) is
    /// kept, not dropped, and is the page's first read whenever that comes; also across a restart's
    /// hand-over.
    #[test]
    fn an_arrival_before_the_app_is_ready_is_delivered_afterwards() {
        let pending = PendingCards::default();
        let t0 = Instant::now();
        // Cold launch: the arrival comes before anyone reads (no page yet).
        let Offered::Queued { id, focus: true, .. } = pending.0.lock().unwrap().offer(link(7), Source::Link, t0) else { panic!() };
        // ...much later the page is ready and reads.
        let first = pending.0.lock().unwrap().peek().cloned().unwrap();
        assert_eq!((first.id, first.text(), first.source), (id, link(7).as_str(), Source::Link));
        // A restart hands everything waiting to the new process, which keeps it the same way.
        pending.0.lock().unwrap().offer(link(8), Source::File, t0);
        let dir = tempfile::tempdir().unwrap();
        let offer = dir.path().join("card-handover.json");
        let token = new_token();
        offer_handover(&offer, &token).unwrap();
        let bytes = handover_bytes(&token, &pending.0.lock().unwrap().all());
        assert_eq!(pending.0.lock().unwrap().len(), 2, "kept until the new app confirms");
        let items = take_handover(&offer, move || std::io::Cursor::new(bytes), Duration::from_secs(5)).unwrap();
        let after = PendingCards::default();
        for (text, source) in items {
            after.0.lock().unwrap().offer(text, source, t0);
        }
        let q = after.0.lock().unwrap();
        assert_eq!(q.len(), 2);
        assert_eq!((q.peek().unwrap().text(), q.peek().unwrap().source), (link(7).as_str(), Source::Link));
        assert_eq!(q.peek_after(Some(q.peek().unwrap().id)).unwrap().source, Source::File);
    }

    #[test]
    fn the_window_comes_forward_at_most_once_a_second_and_a_repeat_is_kept_once() {
        let mut q = Arrivals::default();
        let t0 = Instant::now();
        let Offered::Queued { id, focus: true, .. } = q.offer(link(1), Source::Link, t0) else { panic!() };
        assert!(matches!(q.offer(link(2), Source::Link, t0 + Duration::from_millis(500)), Offered::Queued { focus: false, .. }));
        // The same link through two ways in (arguments and single-instance): kept once, and the
        // window isn't brought forward again for it.
        assert_eq!(q.offer(link(1), Source::Link, t0 + Duration::from_millis(1_000)), Offered::AlreadyWaiting { id, focus: false });
        assert_eq!(q.len(), 2);
        assert!(matches!(q.offer(link(3), Source::Link, t0 + Duration::from_millis(1_000)), Offered::Queued { focus: true, .. }));
        let t = told(&Offered::Queued { id: 3, bytes: 900, focus: true });
        assert_eq!(t.event.unwrap(), ("card-opened", serde_json::json!({ "id": 3, "bytes": 900 })));
        assert_eq!(t.log.as_deref(), Some("openhydra: a card arrived (900 bytes)"));
    }

    /// Review C2: the reviewer's sequence, one link repeated once a second for 10 minutes. The
    /// window comes forward once; the repeats count toward the per-minute cap and are refused.
    #[test]
    fn review_c2_a_repeated_link_is_capped_and_never_brings_the_window_back() {
        let mut q = Arrivals::default();
        let t0 = Instant::now();
        let (mut focus, mut refused) = (0, 0);
        for i in 0..600u64 {
            match q.offer(link(1), Source::Link, t0 + Duration::from_secs(i)) {
                Offered::Queued { focus: f, .. } | Offered::AlreadyWaiting { focus: f, .. } => focus += usize::from(f),
                Offered::Refused { why: Refusal::TooMany, .. } => refused += 1,
                o => panic!("{o:?}"),
            }
        }
        assert_eq!(focus, 1, "only the first arrival brings the window forward");
        assert!(refused >= 500, "repeats beyond 10 a minute are refused: {refused}");
        // A full queue: a repeat of a waiting card doesn't bring it forward either.
        let mut q = Arrivals::default();
        for i in 0..5 {
            q.offer(link(i), Source::Link, t0);
        }
        assert!(!matches!(q.offer(link(0), Source::Link, t0 + Duration::from_secs(5)), Offered::AlreadyWaiting { focus: true, .. }));
        // Different links, each dealt with at once, one every 2 s: the window comes forward at most
        // 5 times a minute.
        let mut q = Arrivals::default();
        let mut focus = 0;
        for i in 0..30u64 {
            if let Offered::Queued { id, focus: f, .. } = q.offer(link(100 + i as usize), Source::Link, t0 + Duration::from_secs(2 * i)) {
                focus += usize::from(f);
                q.clear(id);
            }
        }
        assert!(focus <= 5, "{focus} focuses in a minute");
    }

    /// Review "a real Next": ids aren't a counter a page could guess.
    #[test]
    fn review_next_ids_are_not_a_counter() {
        let mut q = Arrivals::default();
        let t0 = Instant::now();
        let ids: Vec<u64> = (0..3).filter_map(|i| match q.offer(link(i), Source::Link, t0) { Offered::Queued { id, .. } => Some(id), _ => None }).collect();
        assert_ne!(ids, vec![1, 2, 3]);
        assert!(ids.iter().all(|&i| i > 0 && i < (1u64 << 53)), "safe as a JavaScript number: {ids:?}");
    }

    #[test]
    fn debug_shows_sizes_only() {
        let mut q = Arrivals::default();
        q.offer("openhydra:card:SECRETSECRET".into(), Source::Link, Instant::now());
        let d = format!("{q:?} {:?} {:?}", q.peek().unwrap(), PendingCards::default());
        assert!(!d.contains("SECRET") && d.contains(", 27 bytes>"), "{d}");
    }

    /// A relaunch keeps the app's own arguments but drops every card (link, file URL, path), the
    /// sign-in "hidden" flag and an earlier hand-over flag.
    #[test]
    fn a_relaunch_drops_the_card_from_the_arguments() {
        let os = |v: &[&str]| v.iter().map(std::ffi::OsString::from).collect::<Vec<_>>();
        let args = os(&["/opt/OpenHydra", "--keep", "--hidden-x", CARD_HANDOVER_ARG, "openhydra:card:KEY", "--after", "file:///tmp/a.openhydra", "/tmp/b.OpenHydra"]);
        assert_eq!(relaunch_args(&args, "--hidden-x", true), os(&["--keep", CARD_HANDOVER_ARG]));
        assert_eq!(relaunch_args(&args, "--hidden-x", false), os(&["--keep"]));
        // A link split by a `"` leaves pieces that don't look like a card: none survives.
        let split = os(&["/opt/OpenHydra", "OPENHYDRA:card:AAA", "BBBkeypiece", "--x"]);
        assert!(relaunch_args(&split, "--hidden-x", false).is_empty());
    }

    /// Review "a real Next": the page can show the next waiting card without clearing the current
    /// one; a cleared id is never waiting again.
    #[test]
    fn review_next_peek_after_shows_the_next_without_clearing() {
        let mut q = Arrivals::default();
        let t0 = Instant::now();
        let ids: Vec<u64> = (0..3).filter_map(|i| match q.offer(link(i), Source::Link, t0) { Offered::Queued { id, .. } => Some(id), _ => None }).collect();
        assert_eq!(q.peek_after(None).unwrap().id, ids[0]);
        assert_eq!(q.peek_after(Some(ids[0])).unwrap().id, ids[1]);
        assert_eq!(q.peek_after(Some(ids[1])).unwrap().id, ids[2]);
        assert!(q.peek_after(Some(ids[2])).is_none(), "nothing after the last");
        assert_eq!(q.len(), 3, "nothing cleared");
        q.clear(ids[0]);
        assert!(q.get(ids[0]).is_none() && !q.clear(ids[0]));
        assert_eq!(q.peek_after(Some(ids[0])).unwrap().id, ids[1], "a cleared id: from the first");
    }

    /// Review C7: a second restart while one runs is refused (so it can't empty what the first is
    /// handing over); once the first failed, another may be tried.
    #[test]
    fn review_c7_restart_is_single_shot() {
        let g = RestartGate::new();
        assert!(g.begin());
        assert!(!g.begin(), "the second press is refused");
        g.end();
        assert!(g.begin());
    }

    /// Review H5/H6: the hand-over is all or nothing, and the flag does nothing unless this process
    /// was started by a restart that offered it (the offer file with its one-time token).
    #[test]
    fn review_h5_h6_the_handover_is_all_or_nothing_and_needs_the_offer() {
        let dir = tempfile::tempdir().unwrap();
        let offer = dir.path().join("card-handover.json");
        let items = vec![Arrival { id: 9, text: link(1), source: Source::Link }];
        // No offer (a local program passed the flag): standard input isn't even read.
        let read = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r2 = read.clone();
        assert!(take_handover(&offer, move || {
            r2.store(true, std::sync::atomic::Ordering::SeqCst);
            std::io::Cursor::new(Vec::new())
        }, Duration::from_secs(1))
        .is_none());
        assert!(!read.load(std::sync::atomic::Ordering::SeqCst));
        // An offer, but another token on standard input: nothing taken, and the old app isn't told
        // "taken" (it keeps the cards and stays up).
        let token = new_token();
        offer_handover(&offer, &token).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&offer).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert!(!std::fs::read_to_string(&offer).unwrap().contains("openhydra:card:"), "no card in the file");
        let wrong = handover_bytes(&new_token(), &items);
        assert!(take_handover(&offer, move || std::io::Cursor::new(wrong), Duration::from_secs(1)).is_none());
        assert!(!handover_taken(&offer, &token, Duration::from_millis(200)));
        // Standard input that never ends (the old app hung): nothing, not taken.
        struct Never;
        impl std::io::Read for Never {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                std::thread::sleep(Duration::from_secs(3600));
                Ok(0)
            }
        }
        assert!(take_handover(&offer, || Never, Duration::from_millis(300)).is_none());
        assert!(!handover_taken(&offer, &token, Duration::from_millis(100)));
        // Cut short (truncated JSON): nothing taken.
        let mut cut = handover_bytes(&token, &items);
        cut.truncate(cut.len() - 3);
        assert!(take_handover(&offer, move || std::io::Cursor::new(cut), Duration::from_secs(1)).is_none());
        assert!(!handover_taken(&offer, &token, Duration::from_millis(100)));
        // The right token, whole: taken, and the old app sees it.
        let good = handover_bytes(&token, &items);
        assert_eq!(take_handover(&offer, move || std::io::Cursor::new(good), Duration::from_secs(1)).unwrap(), vec![(link(1), Source::Link)]);
        assert!(handover_taken(&offer, &token, Duration::from_millis(100)));
        assert!(!handover_taken(&offer, &new_token(), Duration::from_millis(100)), "another restart's token");
        // Taken once: a second read of the same offer gets nothing.
        let again = handover_bytes(&token, &items);
        assert!(take_handover(&offer, move || std::io::Cursor::new(again), Duration::from_secs(1)).is_none());
        // The new app goes on once the old one removed the file.
        std::fs::remove_file(&offer).unwrap();
        let t = Instant::now();
        wait_handover_gone(&offer, Duration::from_secs(5));
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn days_are_said_as_day_month_year() {
        assert_eq!(day_words(0), "1 Jan 1970");
        assert_eq!(day_words(951_782_400_000), "29 Feb 2000");
        assert_eq!(day_words(1_796_774_400_000 + 3_600_000), "9 Dec 2026");
    }
}
