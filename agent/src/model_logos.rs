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

//! The company logo shown beside a model's name in the app.
//!
//! A model's name says which family it is (`qwen2.5:7b`, `Meta-Llama-3.1-8B`), and each family has
//! one company behind it with an organisation page on Hugging Face ([`company_of`]). The picture is
//! that organisation's avatar: asked for once (`/api/organizations/<org>/overview`, then the image it
//! names), kept in a folder on this computer, and read from there afterwards. A company with no
//! avatar, or one that couldn't be fetched, is remembered as "none" for a while, so nothing is asked
//! twice in a row. Nothing about the user, their models or their chats is sent: only the company's
//! name, and only when the app's "model logos" setting allows it.
//!
//! Only a PNG, JPEG, WebP or GIF of a sane size is kept; anything else (an SVG, an HTML page) is
//! treated as no logo. The image only ever reaches the page as a `data:` URL of that checked kind.
//!
//! The coding tools' logos on the Connect screen are not fetched: they ship inside the desktop app
//! (`desktop/src-tauri/logos/`). Hugging Face (huggingface.co and its avatar host) is the only place
//! this module asks.
//!
//! The folder is kept small: an avatar is at most [`MAX_LOGO_BYTES`], and the folder holds at most
//! [`MAX_LOGO_FILES`] files and [`MAX_LOGO_DIR_BYTES`] in all ([`prune`]: the logo read longest ago
//! goes first). The avatars are already small WebP files as Hugging Face serves them (200 × 200,
//! measured 9 Dec 2026: 0.6 to 18 KB), so they are kept as served, with no conversion.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Fetches an https address: its status and at most [`MAX_LOGO_BYTES`] of its body.
pub type HttpsGet<'a> = dyn Fn(&str) -> Result<(u16, Vec<u8>), String> + 'a;

/// The largest avatar kept. Measured 9 Dec 2026: every organisation in [`company_of`]'s table has a
/// 200 × 200 WebP avatar of 626 bytes to 18.4 KB (`dphn`). 64 KB is 3.5 times the largest, and
/// still room for a detailed photo at that size; a larger answer is no logo.
pub const MAX_LOGO_BYTES: usize = 64 * 1024;
/// The most files the logo folder holds (a logo and a "none" mark per company; the table names 29).
pub const MAX_LOGO_FILES: usize = 64;
/// The most bytes the logo folder holds in all (29 companies at [`MAX_LOGO_BYTES`] each fit).
pub const MAX_LOGO_DIR_BYTES: u64 = 2 * 1024 * 1024;
/// A kept logo is fetched again after this long (companies do change them).
pub const REFRESH_AFTER: Duration = Duration::from_secs(30 * 24 * 3600);
/// A company with no logo, or one that couldn't be fetched, is asked about again after this long.
pub const RETRY_AFTER: Duration = Duration::from_secs(3 * 24 * 3600);
/// The only host an avatar is taken from.
const AVATAR_HOST: &str = "cdn-avatars.huggingface.co";
const API: &str = "https://huggingface.co/api/organizations";

/// Family words in a model's name, and the Hugging Face organisation of the company behind each.
/// The first that matches wins, so the longer or more particular words come first.
const COMPANIES: &[(&[&str], &str)] = &[
    (&["tinyllama"], "TinyLlama"),
    (&["llava"], "llava-hf"),
    (&["qwen", "qwq", "qvq"], "Qwen"),
    (&["llama"], "meta-llama"),
    (&["gemma"], "google"),
    (&["mistral", "mixtral", "codestral", "devstral", "ministral", "pixtral", "magistral"], "mistralai"),
    (&["deepseek"], "deepseek-ai"),
    (&["flux"], "black-forest-labs"),
    (&["sdxl", "stable-diffusion", "stable_diffusion", "stablelm"], "stabilityai"),
    (&["whisper", "gpt-oss"], "openai"),
    (&["granite"], "ibm-granite"),
    (&["command-r", "aya-"], "CohereLabs"),
    (&["nomic"], "nomic-ai"),
    (&["smollm"], "HuggingFaceTB"),
    (&["kimi"], "moonshotai"),
    (&["minimax"], "MiniMaxAI"),
    (&["hermes"], "NousResearch"),
    (&["nemotron"], "nvidia"),
    (&["olmo"], "allenai"),
    (&["falcon"], "tiiuae"),
    (&["starcoder"], "bigcode"),
    (&["dolphin"], "dphn"),
    (&["internlm"], "internlm"),
];
/// Short family words that must stand as a word of their own (`phi3`, `phi-4`, `wan2.1`, `glm-4`,
/// `yi-34b`, `bge-m3`, `solar-10.7b`), so `graphics` isn't Phi and `swan` isn't Wan.
const COMPANY_WORDS: &[(&str, &str)] = &[("phi", "microsoft"), ("wan", "Wan-AI"), ("glm", "zai-org"), ("yi", "01-ai"), ("bge", "BAAI"), ("solar", "upstage")];

/// The Hugging Face organisation of the company behind `model` (its name as an engine or the
/// network gives it), if the name says. A name that carries an organisation of its own
/// (`unsloth/gemma-3-4b-GGUF`) is still its family's company: the logo people know the model by.
pub fn company_of(model: &str) -> Option<&'static str> {
    let name = model.rsplit('/').next().unwrap_or(model).to_ascii_lowercase();
    let whole = model.to_ascii_lowercase();
    for (words, org) in COMPANIES {
        if words.iter().any(|w| name.contains(w) || whole.contains(w)) {
            return Some(org);
        }
    }
    // A short word counts where it starts the name or follows a separator, and is followed by a
    // digit, a separator or the end.
    for (word, org) in COMPANY_WORDS {
        let mut from = 0;
        while let Some(at) = name[from..].find(word) {
            let (start, end) = (from + at, from + at + word.len());
            let before = name[..start].chars().next_back().is_none_or(|c| !c.is_ascii_alphanumeric());
            let after = name[end..].chars().next().is_none_or(|c| !c.is_ascii_alphabetic());
            if before && after {
                return Some(org);
            }
            from = end;
        }
    }
    None
}

/// The organisation whose logo `model` shows, and whether it came from its link: `link_org` (the
/// Hugging Face organisation this computer's copy of the model was downloaded from, as
/// `weights_check::Located::link_org` finds it) when there is one and it is an organisation name;
/// else the family table ([`company_of`]). Only pass a `link_org` for a model this computer's own
/// engines have: a name from the network never chooses an organisation.
pub fn logo_org(model: &str, link_org: Option<&str>) -> Option<(String, bool)> {
    match link_org.filter(|o| org_ok(o)) {
        Some(org) => Some((org.to_string(), true)),
        None => company_of(model).map(|c| (c.to_string(), false)),
    }
}

/// The kind of image `bytes` is, as a MIME type, if it is one this app shows.
pub fn image_kind(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() < 12 || bytes.len() > MAX_LOGO_BYTES {
        return None;
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else {
        None
    }
}

/// `bytes` as a `data:` URL, if it is an image this app shows.
pub fn data_url(bytes: &[u8]) -> Option<String> {
    use base64::Engine;
    let kind = image_kind(bytes)?;
    Some(format!("data:{kind};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

/// An organisation name as Hugging Face writes them: letters, digits, `-`, `_`, `.`; never a path.
fn org_ok(org: &str) -> bool {
    !org.is_empty() && org.len() <= 96 && org.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) && !org.starts_with('.')
}

/// A file's name for `org`: lowercased (Hugging Face ignores case, so one organisation can't take
/// several slots, and a case-insensitive folder can't mix two up).
fn key(org: &str) -> String {
    org.to_ascii_lowercase()
}
fn logo_file(dir: &Path, org: &str) -> PathBuf {
    dir.join(format!("{}.img", key(org)))
}
fn none_file(dir: &Path, org: &str) -> PathBuf {
    dir.join(format!("{}.none", key(org)))
}
fn age(path: &Path, now: SystemTime) -> Option<Duration> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    Some(now.duration_since(modified).unwrap_or_default())
}

/// What the folder holds for a company.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kept {
    /// A logo, as a `data:` URL; `stale` when it is due to be fetched again.
    Logo { data_url: String, stale: bool },
    /// Asked recently, and there was none (or it couldn't be fetched).
    None,
    /// Nothing is known: ask.
    Unknown,
}

/// What `dir` holds for `org` at `now`, without asking anyone.
/// A logo read now counts as read now for [`prune`] (its access time; the modification time still
/// says when it was fetched).
pub fn kept(dir: &Path, org: &str, now: SystemTime) -> Kept {
    if !org_ok(org) {
        return Kept::None;
    }
    let file = logo_file(dir, org);
    if let Some(url) = std::fs::read(&file).ok().and_then(|b| data_url(&b)) {
        mark_read(&file, now);
        return Kept::Logo { data_url: url, stale: age(&file, now).is_none_or(|a| a > REFRESH_AFTER) };
    }
    match age(&none_file(dir, org), now) {
        Some(a) if a <= RETRY_AFTER => Kept::None,
        _ => Kept::Unknown,
    }
}

/// The image address (`avatarUrl`) in Hugging Face's answer about an organisation, if it is on the
/// avatar host over https (some organisations point elsewhere: those have no logo here).
pub fn avatar_url(api_answer: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(api_answer).ok()?;
    let url = v.get("avatarUrl")?.as_str()?;
    let rest = url.strip_prefix("https://")?;
    let (host, path) = rest.split_once('/')?;
    (host == AVATAR_HOST && !path.is_empty() && !url.contains(['\\', ' ', '"', '\''])).then(|| url.to_string())
}

/// Ask Hugging Face for `org`'s avatar and keep it in `dir`. `get` fetches an https address and
/// returns its status and at most [`MAX_LOGO_BYTES`] of its body. Whatever happens is recorded, so
/// the next [`kept`] has an answer: a logo, or "none" for [`RETRY_AFTER`].
pub fn fetch(dir: &Path, org: &str, get: &HttpsGet<'_>) -> Kept {
    fetch_within(dir, org, get, MAX_LOGO_FILES, MAX_LOGO_DIR_BYTES, 0)
}

/// [`fetch`] into a folder kept within `max_files` and `max_bytes` (the smaller folder for
/// organisations named by other computers, [`ELSEWHERE_MAX_FILES`]), for an organisation with at
/// least `min_followers` followers (0: any; with more, the answer is also remembered as its
/// popularity, [`popular_kept`]).
///
/// Two requests for a new organisation (review 1, H1): its overview
/// (`/api/organizations/<org>/overview`), which must positively identify an organisation
/// ([`org_overview`]: 200, the same `name`, the organisation shape), and then the image it names on
/// [`AVATAR_HOST`]. A person's account answers 404 there (verified for bartowski, 9 Dec 2026), so no
/// picture is ever taken for a person, and the "none" is remembered for [`RETRY_AFTER`].
pub fn fetch_within(dir: &Path, org: &str, get: &HttpsGet<'_>, max_files: usize, max_bytes: u64, min_followers: u64) -> Kept {
    if !org_ok(org) {
        return Kept::None;
    }
    let _ = std::fs::create_dir_all(dir);
    let found = (|| -> Option<Vec<u8>> {
        let (status, body) = get(&format!("{API}/{org}/overview")).ok()?;
        let ov = (status == 200).then(|| org_overview(org, &body)).flatten();
        let popular = ov.as_ref().is_some_and(|o| o.followers >= min_followers);
        if min_followers > 0 {
            remember_popular(dir, org, popular, SystemTime::now());
        }
        let url = ov.filter(|_| popular)?.avatar?;
        let (status, image) = get(&url).ok()?;
        (status == 200 && image_kind(&image).is_some()).then_some(image)
    })();
    keep(dir, org, found, max_files, max_bytes)
}

/// What an organisation overview says, when it positively identifies the organisation asked about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrgOverview {
    pub followers: u64,
    /// Its picture's address, when it is on [`AVATAR_HOST`] over https.
    pub avatar: Option<String>,
}

/// Hugging Face's answer to `GET /api/organizations/<org>/overview` read strictly (an endpoint the
/// docs don't list; shape verified 9 Dec 2026, fixture `model_logos_fixtures/hf_org_overview_unsloth.json`):
/// at most [`OVERVIEW_MAX_BYTES`], a JSON object whose `name` is `org` (any case) and with the
/// organisation shape: whole-number `numFollowers` and `numUsers` (an organisation's member count).
/// Anything else is `None`: not an organisation (fail closed).
pub fn org_overview(org: &str, answer: &[u8]) -> Option<OrgOverview> {
    if answer.len() > OVERVIEW_MAX_BYTES {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(answer).ok()?;
    let o = v.as_object()?;
    if !o.get("name")?.as_str()?.eq_ignore_ascii_case(org) {
        return None;
    }
    o.get("numUsers")?.as_u64()?;
    let followers = o.get("numFollowers")?.as_u64()?;
    Some(OrgOverview { followers, avatar: avatar_url(std::str::from_utf8(answer).ok()?) })
}

/// Records what a fetch found for `org` in `dir`: the image, or "none" for [`RETRY_AFTER`] (an
/// older logo stays shown when a refresh fails). A new logo is then kept within the folder's
/// limits ([`prune`]).
fn keep(dir: &Path, org: &str, found: Option<Vec<u8>>, max_files: usize, max_bytes: u64) -> Kept {
    let to_url = data_url;
    match found {
        Some(image) => {
            let tmp = dir.join(format!("{}.tmp", key(org)));
            if std::fs::write(&tmp, &image).and_then(|()| std::fs::rename(&tmp, logo_file(dir, org))).is_ok() {
                let _ = std::fs::remove_file(none_file(dir, org));
                prune(dir, max_files, max_bytes);
                return Kept::Logo { data_url: to_url(&image).unwrap_or_default(), stale: false };
            }
            Kept::None
        }
        None => {
            // Keep an older logo if there is one (a failed refresh mustn't blank it); else "none".
            let file = logo_file(dir, org);
            if let Some(url) = std::fs::read(&file).ok().and_then(|b| to_url(&b)) {
                // Touch nothing: it stays stale and is tried again later, not on every paint.
                let _ = std::fs::write(none_file(dir, org), b"");
                return Kept::Logo { data_url: url, stale: false };
            }
            let _ = std::fs::write(none_file(dir, org), b"");
            Kept::None
        }
    }
}

/// Mark `file` as read at `now` (its access time only), for [`prune`]. Best effort.
fn mark_read(file: &Path, now: SystemTime) {
    if let Ok(f) = std::fs::File::options().write(true).open(file) {
        let _ = f.set_times(std::fs::FileTimes::new().set_accessed(now));
    }
}

/// Keep the logo folder `dir` within `max_files` files and `max_bytes` bytes: the files read longest
/// ago go first (their access time, set by [`kept`] and when written; else their modification time).
/// Only plain files directly in `dir` count (a folder an earlier version left there is left alone).
pub fn prune(dir: &Path, max_files: usize, max_bytes: u64) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            m.is_file().then(|| (m.accessed().or_else(|_| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH), m.len(), e.path()))
        })
        .collect();
    files.sort_by_key(|(at, _, _)| *at);
    let mut total: u64 = files.iter().map(|(_, n, _)| n).sum();
    let mut count = files.len();
    for (_, len, path) in files {
        if count <= max_files && total <= max_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            count -= 1;
            total = total.saturating_sub(len);
        }
    }
}

// ── Organisations named by other computers (model-source-link design §5, §6: L5b) ──

/// The folder for logos of organisations named only by other computers' links: its own, smaller
/// budget ([`ELSEWHERE_MAX_FILES`], [`ELSEWHERE_MAX_BYTES`]), so they can never push out the logos of
/// this computer's own models or of the built-in table (T6).
pub const ELSEWHERE_DIR: &str = "elsewhere";
pub const ELSEWHERE_MAX_FILES: usize = 32;
pub const ELSEWHERE_MAX_BYTES: u64 = 1024 * 1024;
/// An organisation named by another computer gets a logo only with at least this many followers on
/// Hugging Face (or when it is in the built-in table) (S7, T2).
pub const POPULAR_FOLLOWERS: u64 = 1000;
/// A "popular" answer is kept this long; a "not popular" (or unreadable) one for [`RETRY_AFTER`].
pub const POPULAR_KEEP: Duration = Duration::from_secs(30 * 24 * 3600);
/// The largest organisation overview read (a real one is under 1 KB; verified 9 Dec 2026).
pub const OVERVIEW_MAX_BYTES: usize = 16 * 1024;
/// At most this many organisations named by other computers are looked up in one call (within the
/// 8 of all fetches), and this many in an hour (T4).
pub const ELSEWHERE_PER_CALL: usize = 4;
pub const ELSEWHERE_PER_HOUR: usize = 20;

/// Whether `org` is one of the built-in table's organisations (any case).
pub fn in_table(org: &str) -> bool {
    COMPANIES.iter().map(|(_, o)| *o).chain(COMPANY_WORDS.iter().map(|(_, o)| *o)).any(|o| o.eq_ignore_ascii_case(org))
}

/// Where a model's organisation came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Basis {
    /// A source link (this computer's own, or one another computer states).
    Source,
    /// The built-in family table, from the model's name.
    Family,
    /// An organisation a link names, shown as two letters only (no picture will be fetched: not
    /// popular enough, a personal account, an Ollama namespace, hidden by the user).
    Initials,
}

/// How a chosen organisation's logo may be got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// This computer's own link, or a built-in table organisation: the main folder, no popularity
    /// rule.
    Own,
    /// Named only by another computer: the popularity rule, the smaller folder, the budgets.
    Elsewhere,
    /// Never fetched (an Ollama namespace): two letters.
    Never,
}

/// The organisation a model's logo is for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    pub org: String,
    pub basis: Basis,
    /// Named by another computer (a card or a listing): its statement.
    pub stated: bool,
    /// From this computer's own link.
    pub from_link: bool,
    pub class: Class,
}

/// What another computer states about a model's source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stated {
    /// A link (a card's `source`, a provider's record or advert).
    Link(crate::source_link::SourceLink),
    /// Only an organisation (several links that all name it).
    Org(String),
}

/// Whether a stated repository fits the model's name (T1): when the name names a family, the
/// repository's name must name the same one; a name the table doesn't know lets any repository fit
/// (brand-new families).
fn fits(model: &str, repo: Option<&str>) -> bool {
    match company_of(model) {
        None => true,
        Some(family) => repo.is_some_and(|r| company_of(r) == Some(family)),
    }
}

/// Which organisation's logo `model` shows, in the order of decision S5: this computer's own link
/// (`own_org`, as [`logo_org`] takes it) → a link another computer states (`stated`), under T1 and
/// the Ollama rule (S8b) → the family table → nothing (the page's two letters). Never fetches.
pub fn choose(model: &str, own_org: Option<&str>, stated: Option<&Stated>) -> Option<Choice> {
    if let Some(org) = own_org.filter(|o| org_ok(o)) {
        return Some(Choice { org: org.to_string(), basis: Basis::Source, stated: false, from_link: true, class: Class::Own });
    }
    use crate::source_link::SourceKind;
    let stated_choice = match stated {
        Some(Stated::Link(l)) if fits(model, Some(l.repo())) => match (l.kind, l.org()) {
            (SourceKind::Ollama, None) => None, // the library: a registry, not a maker (S8b)
            (SourceKind::Ollama, Some(ns)) => org_ok(ns).then(|| Choice { org: ns.to_string(), basis: Basis::Initials, stated: true, from_link: false, class: Class::Never }),
            (_, Some(org)) if org_ok(org) => Some(Choice {
                org: org.to_string(),
                basis: Basis::Source,
                stated: true,
                from_link: false,
                class: if in_table(org) { Class::Own } else { Class::Elsewhere },
            }),
            _ => None,
        },
        // An organisation without a repository can't be checked against the name: only for names
        // the table doesn't know.
        Some(Stated::Org(org)) if company_of(model).is_none() && org_ok(org) => Some(Choice {
            org: org.clone(),
            basis: Basis::Source,
            stated: true,
            from_link: false,
            class: if in_table(org) { Class::Own } else { Class::Elsewhere },
        }),
        _ => None,
    };
    stated_choice.or_else(|| company_of(model).map(|c| Choice { org: c.to_string(), basis: Basis::Family, stated: false, from_link: false, class: Class::Own }))
}

/// The follower count in Hugging Face's answer to `GET /api/organizations/<org>/overview` (an
/// endpoint the docs don't list; shape verified 9 Dec 2026, fixture
/// `model_logos_fixtures/hf_org_overview_unsloth.json`): a JSON object whose `name` is `org` (any
/// case) and whose `numFollowers` is a whole number. Anything else, or more than
/// [`OVERVIEW_MAX_BYTES`], is `None`: treated as not popular (fail closed).
pub fn followers(org: &str, answer: &[u8]) -> Option<u64> {
    org_overview(org, answer).map(|o| o.followers)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Popularity {
    followers_ok: bool,
    checked_at: u64,
}

fn popular_file(dir: &Path, org: &str) -> PathBuf {
    dir.join(format!("{}.pop.json", key(org)))
}

fn ms(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// What `dir` remembers of `org`'s popularity at `now`: `Some(true)` for [`POPULAR_KEEP`],
/// `Some(false)` for [`RETRY_AFTER`], else `None` (ask).
pub fn popular_kept(dir: &Path, org: &str, now: SystemTime) -> Option<bool> {
    if !org_ok(org) {
        return Some(false);
    }
    let raw = std::fs::read(popular_file(dir, org)).ok()?;
    let p: Popularity = serde_json::from_slice(&raw).ok()?;
    let age = Duration::from_millis(ms(now).saturating_sub(p.checked_at));
    let keep = if p.followers_ok { POPULAR_KEEP } else { RETRY_AFTER };
    (age <= keep).then_some(p.followers_ok)
}

/// Ask Hugging Face whether `org` has at least [`POPULAR_FOLLOWERS`] followers, and remember the
/// answer in `dir`. Any answer but a readable overview is "no" (fail closed). Only the organisation
/// endpoint is ever asked, never a user's.
pub fn check_popular(dir: &Path, org: &str, now: SystemTime, get: &HttpsGet<'_>) -> bool {
    if !org_ok(org) {
        return false;
    }
    let ok = match get(&format!("{API}/{org}/overview")) {
        Ok((200, body)) => followers(org, &body).is_some_and(|n| n >= POPULAR_FOLLOWERS),
        _ => false,
    };
    remember_popular(dir, org, ok, now);
    ok
}

fn remember_popular(dir: &Path, org: &str, ok: bool, now: SystemTime) {
    let _ = std::fs::create_dir_all(dir);
    if let Ok(json) = serde_json::to_vec(&Popularity { followers_ok: ok, checked_at: ms(now) }) {
        let _ = std::fs::write(popular_file(dir, org), json);
    }
}

/// The organisations the user hid ("Hide this logo", T3), lowercased, from `path`.
pub fn blocked(path: &Path) -> std::collections::BTreeSet<String> {
    std::fs::read(path).ok().and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok()).unwrap_or_default().into_iter().filter(|o| org_ok(o)).map(|o| key(&o)).collect()
}

/// Hide (`hide == true`) or show again `org`'s logo, in the list at `path`. At most 1,000 entries.
pub fn set_blocked(path: &Path, org: &str, hide: bool) -> Result<(), String> {
    if !org_ok(org) {
        return Err("That isn't an organisation name.".into());
    }
    let mut list = blocked(path);
    if hide {
        if list.len() >= 1000 {
            return Err("Too many hidden logos. Show some again first.".into());
        }
        list.insert(key(org));
    } else {
        list.remove(&key(org));
    }
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let tmp = path.with_extension("tmp");
    let json = serde_json::to_vec(&list.into_iter().collect::<Vec<_>>()).map_err(|_| "Couldn't save the list.".to_string())?;
    std::fs::write(&tmp, json).and_then(|()| std::fs::rename(&tmp, path)).map_err(|_| "Couldn't save the list.".to_string())
}

/// How many redirects a logo request follows, each on its own host only.
pub const LOGO_MAX_REDIRECTS: usize = 3;
/// The whole of one logo request, redirects included.
pub const LOGO_TIMEOUT: Duration = Duration::from_secs(10);

/// The client a logo request to `url` uses (review 1, M4): at most [`LOGO_MAX_REDIRECTS`]
/// redirects, each to the same host and scheme (the weights check's rule,
/// `web_search::same_host_redirects`), https only (`https_only` off only in tests against a local
/// server), the app's user agent, [`LOGO_TIMEOUT`] in all, no cookies.
pub fn logo_client(url: &reqwest::Url, https_only: bool) -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .redirect(crate::web_search::same_host_redirects(url.clone(), LOGO_MAX_REDIRECTS))
        .https_only(https_only)
        .user_agent(concat!("openhydra-agent/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(5))
        .timeout(LOGO_TIMEOUT)
        .build()
        .map_err(|_| "no client".to_string())
}

/// [`fetch`]'s `get` for the app: https to `huggingface.co` or [`AVATAR_HOST`] only (anything else
/// is refused before a connection), through [`logo_client`], at most [`MAX_LOGO_BYTES`] read.
pub fn https_get(url: &str) -> Result<(u16, Vec<u8>), String> {
    let u = reqwest::Url::parse(url).map_err(|_| "not an address".to_string())?;
    if u.scheme() != "https" || u.port().is_some() || !u.username().is_empty() || !matches!(u.host_str(), Some("huggingface.co") | Some(AVATAR_HOST)) {
        return Err("not a Hugging Face address".into());
    }
    http_get(&logo_client(&u, true)?, url)
}

/// [`fetch`]'s `get` over the app's download client (https only, a few redirects, a size cap).
pub fn http_get(client: &reqwest::blocking::Client, url: &str) -> Result<(u16, Vec<u8>), String> {
    use std::io::Read;
    if !url.starts_with("https://") {
        return Err("not https".into());
    }
    let resp = client.get(url).timeout(Duration::from_secs(10)).send().map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let mut body = Vec::new();
    resp.take(MAX_LOGO_BYTES as u64 + 1).read_to_end(&mut body).map_err(|e| e.to_string())?;
    if body.len() > MAX_LOGO_BYTES {
        return Err("too large".into());
    }
    Ok((status, body))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_models_name_says_which_company_made_it() {
        for (model, org) in [
            ("qwen2.5:0.5b", "Qwen"),
            ("Qwen3.5-9B-UD-Q4_K_XL.gguf", "Qwen"),
            ("/home/user/models/Qwen3.5-9B-UD-Q4_K_XL.gguf", "Qwen"),
            ("unsloth/gemma-3-4b-it-GGUF", "google"),
            ("llama3.2:1b", "meta-llama"),
            ("Meta-Llama-3.1-8B-Instruct", "meta-llama"),
            ("tinyllama:latest", "TinyLlama"),
            ("llava:13b", "llava-hf"),
            ("mistral-nemo", "mistralai"),
            ("devstral:24b", "mistralai"),
            ("deepseek-r1:8b", "deepseek-ai"),
            ("phi3:mini", "microsoft"),
            ("phi-4", "microsoft"),
            ("Phi-3.5-mini-instruct", "microsoft"),
            ("flux.1-schnell", "black-forest-labs"),
            ("sdxl-turbo", "stabilityai"),
            ("wan2.1-t2v", "Wan-AI"),
            ("whisper-large-v3", "openai"),
            ("gpt-oss:20b", "openai"),
            ("granite3.3:8b", "ibm-granite"),
            ("glm-4.6", "zai-org"),
            ("yi-34b", "01-ai"),
            ("bge-m3", "BAAI"),
            ("smollm2:135m", "HuggingFaceTB"),
            ("dolphin-mistral:7b", "mistralai"),
        ] {
            assert_eq!(company_of(model), Some(org), "{model}");
        }
        // A short family word is only itself, not part of another word.
        for model in ["graphics-model", "swan-7b", "delphi", "wanda", "openhydra/auto", "my-finetune", "", "ace-step-v1"] {
            assert_eq!(company_of(model), None, "{model}");
        }
    }

    fn link(s: &str) -> Stated {
        Stated::Link(crate::source_link::parse(s).unwrap())
    }

    #[test]
    fn the_logo_order_is_own_link_then_a_stated_link_under_the_rules_then_the_family() {
        let c = |m: &str, own: Option<&str>, st: Option<Stated>| choose(m, own, st.as_ref()).map(|c| (c.org, c.basis, c.stated, c.from_link, c.class));
        // Own link first, no popularity rule.
        assert_eq!(c("unsloth/gemma-3-4b-it-GGUF", Some("unsloth"), Some(link("hf:evilco/gemma-x@main"))), Some(("unsloth".into(), Basis::Source, false, true, Class::Own)));
        // A stated link that fits the name (T1).
        assert_eq!(c("gemma-3-4b", None, Some(link("hf:unsloth/gemma-3-4b-it-GGUF@main"))), Some(("unsloth".into(), Basis::Source, true, false, Class::Elsewhere)));
        // One that doesn't: the family.
        assert_eq!(c("qwen2.5:0.5b", None, Some(link("hf:evilco/anything@main"))), Some(("Qwen".into(), Basis::Family, false, false, Class::Own)));
        assert_eq!(c("qwen2.5:0.5b", None, Some(link("hf:evilco/llama-3-8b@main"))), Some(("Qwen".into(), Basis::Family, false, false, Class::Own)), "another family's repository");
        // A brand-new family: the link's organisation.
        assert_eq!(c("zeta-9b-instruct", None, Some(link("hf:ZetaLabs/Zeta-9B@main"))), Some(("ZetaLabs".into(), Basis::Source, true, false, Class::Elsewhere)));
        // A table organisation needs no popularity check.
        assert_eq!(c("qwen2.5-7b", None, Some(link("hf:Qwen/Qwen2.5-7B-Instruct-GGUF@main"))).unwrap().4, Class::Own);
        // Ollama: the library is the family; another namespace is two letters, never fetched (S8b).
        assert_eq!(c("qwen2.5:0.5b", None, Some(link("ollama:library/qwen2.5@0.5b"))).unwrap().1, Basis::Family);
        assert_eq!(c("mistral-x", None, Some(link("ollama:someone/mistral-x@latest"))), Some(("someone".into(), Basis::Initials, true, false, Class::Never)));
        // hf-ollama: a Hugging Face organisation.
        assert_eq!(c("gemma-3-4b", None, Some(link("hf-ollama:bartowski/gemma-3-4b-GGUF@Q4_K_M"))).unwrap().0, "bartowski");
        // An organisation alone: only for a name the table doesn't know.
        assert_eq!(c("zeta-9b", None, Some(Stated::Org("ZetaLabs".into()))).unwrap().0, "ZetaLabs");
        assert_eq!(c("qwen2.5:0.5b", None, Some(Stated::Org("evilco".into()))).unwrap().0, "Qwen");
        // Nothing at all: no answer (the page's own two letters).
        assert_eq!(c("my-finetune", None, None), None);
    }

    #[test]
    fn the_follower_count_is_read_from_the_verified_answer_only() {
        let real = include_bytes!("model_logos_fixtures/hf_org_overview_unsloth.json");
        assert_eq!(followers("unsloth", real), Some(42_773));
        assert_eq!(followers("Unsloth", real), Some(42_773), "names ignore case");
        assert_eq!(followers("evilco", real), None, "an answer about another organisation");
        let s = std::str::from_utf8(real).unwrap();
        assert_eq!(followers("unsloth", s.replace("\"numFollowers\":42773", "\"numFollowers\":\"42773\"").as_bytes()), None);
        assert_eq!(followers("unsloth", s.replace("\"numFollowers\":42773", "\"numFollowers\":-1").as_bytes()), None);
        assert_eq!(followers("unsloth", s.replace("\"numFollowers\":42773", "\"numFollowers\":4.5").as_bytes()), None);
        assert_eq!(followers("unsloth", s.replace(",\"numFollowers\":42773", "").as_bytes()), None, "a changed shape: not popular");
        assert_eq!(followers("unsloth", b"[]"), None);
        assert_eq!(followers("unsloth", b"<html>"), None);
        let big = s.replacen("{", &format!("{{\"pad\":\"{}\",", "a".repeat(OVERVIEW_MAX_BYTES)), 1);
        assert_eq!(followers("unsloth", big.as_bytes()), None);
    }

    #[test]
    fn popularity_is_asked_once_and_fails_closed() {
        let dir = tempfile::tempdir().unwrap();
        let now = SystemTime::now();
        let real = include_bytes!("model_logos_fixtures/hf_org_overview_unsloth.json").to_vec();
        let asked = std::cell::RefCell::new(Vec::<String>::new());
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            asked.borrow_mut().push(url.to_string());
            match url {
                "https://huggingface.co/api/organizations/unsloth/overview" => Ok((200, real.clone())),
                "https://huggingface.co/api/organizations/tiny/overview" => Ok((200, br#"{"name":"tiny","numFollowers":3}"#.to_vec())),
                "https://huggingface.co/api/organizations/bartowski/overview" => Ok((404, b"{}".to_vec())),
                _ => Err("no network".into()),
            }
        };
        assert_eq!(popular_kept(dir.path(), "unsloth", now), None);
        assert!(check_popular(dir.path(), "unsloth", now, &get));
        assert!(!check_popular(dir.path(), "tiny", now, &get));
        assert!(!check_popular(dir.path(), "bartowski", now, &get), "a personal account (404): no");
        assert!(!check_popular(dir.path(), "offline", now, &get), "no answer: no");
        assert!(asked.borrow().iter().all(|u| u.contains("/api/organizations/")), "never a user's page");
        assert_eq!(popular_kept(dir.path(), "UNSLOTH", now), Some(true), "kept, any case");
        assert_eq!(popular_kept(dir.path(), "unsloth", now + POPULAR_KEEP + Duration::from_secs(60)), None, "asked again after 30 days");
        assert_eq!(popular_kept(dir.path(), "tiny", now), Some(false));
        assert_eq!(popular_kept(dir.path(), "tiny", now + RETRY_AFTER + Duration::from_secs(60)), None, "a no is asked again after 3 days");
        assert_eq!(popular_kept(dir.path(), "../x", now), Some(false));
    }

    #[test]
    fn a_hidden_logo_stays_hidden_until_shown_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logos-blocked.json");
        set_blocked(&path, "EvilCo", true).unwrap();
        assert!(blocked(&path).contains("evilco"));
        assert!(set_blocked(&path, "../x", true).is_err());
        set_blocked(&path, "evilco", false).unwrap();
        assert!(blocked(&path).is_empty());
        std::fs::write(&path, b"not json").unwrap();
        assert!(blocked(&path).is_empty());
    }

    /// S14: source links, the per-name pick and logos never affect trust, routing, credits, audits or
    /// scoring. The files that decide those never name them; in `consumer.rs` (which also builds the
    /// display pick) the routing, trust, audit and credit functions never read a source or a logo.
    #[test]
    fn nothing_that_decides_trust_routing_credit_or_scoring_reads_a_source_or_a_logo() {
        let words = ["model_logos", "logo_org", "source_pick", "SourcePick", "source_link", "model_source", "source_links", "model_sources", "from_link", "Basis::"];
        let files: [(&str, &str); 19] = [
            ("protocol/src/trust.rs", include_str!("../../protocol/src/trust.rs")),
            ("protocol/src/router.rs", include_str!("../../protocol/src/router.rs")),
            ("protocol/src/award.rs", include_str!("../../protocol/src/award.rs")),
            ("protocol/src/credit.rs", include_str!("../../protocol/src/credit.rs")),
            ("protocol/src/payout.rs", include_str!("../../protocol/src/payout.rs")),
            ("protocol/src/receipts.rs", include_str!("../../protocol/src/receipts.rs")),
            ("protocol/src/verify.rs", include_str!("../../protocol/src/verify.rs")),
            ("protocol/src/logprob.rs", include_str!("../../protocol/src/logprob.rs")),
            ("protocol/src/refpool.rs", include_str!("../../protocol/src/refpool.rs")),
            ("protocol/src/attest.rs", include_str!("../../protocol/src/attest.rs")),
            ("protocol/src/settlement.rs", include_str!("../../protocol/src/settlement.rs")),
            ("agent/src/prompt_score.rs", include_str!("prompt_score.rs")),
            ("agent/src/side_scorer.rs", include_str!("side_scorer.rs")),
            ("agent/src/attest.rs", include_str!("attest.rs")),
            ("agent/src/receipt.rs", include_str!("receipt.rs")),
            ("agent/src/audit_prompts.rs", include_str!("audit_prompts.rs")),
            ("agent/src/refbuild.rs", include_str!("refbuild.rs")),
            ("agent/src/gate.rs", include_str!("gate.rs")),
            ("agent/src/ratelimit.rs", include_str!("ratelimit.rs")),
        ];
        for (path, src) in files {
            for w in words {
                assert!(!src.contains(w), "{path} mentions {w}: a source or a logo must not reach trust, routing, credit or scoring");
            }
        }
        let consumer = include_str!("consumer.rs");
        for name in [
            "lowered_credit_tier", "refused_for_credit_tier", "select_provider", "rank_providers", "spread_eligible", "prefer_sticky", "spread_load",
            "rank_providers_with_reputation", "rank_providers_with_assurance", "rank_providers_measured", "request_policy", "failed_audit_recently",
            "authenticity_of", "record_audit", "claimed_tier", "settle_paid", "auto_candidates_from", "note_writer_candidate",
        ] {
            let at = [format!("\n    pub fn {name}"), format!("\n    fn {name}"), format!("\npub fn {name}"), format!("\nfn {name}")]
                .iter()
                .filter_map(|p| consumer.find(&format!("{p}(")).or_else(|| consumer.find(&format!("{p}<"))))
                .min()
                .unwrap_or_else(|| panic!("consumer.rs has no fn {name} any more: update this list"));
            let indent = consumer[at + 1..].chars().take_while(|c| *c == ' ').count();
            let end = consumer[at..].find(&format!("\n{}}}\n", " ".repeat(indent))).unwrap() + at;
            let body = &consumer[at..end];
            for w in ["source", "Source", "logo"] {
                assert!(!body.contains(w), "consumer.rs fn {name} reads {w}: a source must not reach routing, trust, audits or credit");
            }
        }
    }

    /// A local server answering each connection with the next reply; counts connections.
    fn serve(replies: Vec<String>) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::io::Write;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let h = hits.clone();
        std::thread::spawn(move || {
            for reply in replies {
                let Ok((mut c, _)) = l.accept() else { return };
                h.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = std::io::Read::read(&mut c, &mut buf);
                let _ = c.write_all(reply.as_bytes());
            }
        });
        (format!("http://127.0.0.1:{port}"), hits)
    }
    fn http(status: &str, headers: &str, body: &str) -> String {
        format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{body}", body.len())
    }

    /// Review 1, M4: a logo request follows no redirect off its host: not to another site, not to a
    /// plain-http local service. A redirect on the same host is followed (Hugging Face uses those
    /// for renamed organisations).
    #[test]
    fn a_logo_request_never_follows_a_redirect_off_its_host() {
        // The local service a hostile answer points at.
        let (target, target_hits) = serve(vec![http("200 OK", "", "{}"); 3]);
        let port = target.rsplit(':').next().unwrap().to_string();
        // Another host name for this computer (localhost is not 127.0.0.1).
        let (from, _) = serve(vec![http("307 Temporary Redirect", &format!("Location: http://localhost:{port}/api/v1/models\r\n"), "")]);
        let url = reqwest::Url::parse(&format!("{from}/api/organizations/x/overview")).unwrap();
        let got = logo_client(&url, false).unwrap().get(url.clone()).send();
        assert!(got.is_err(), "the redirect was followed");
        assert_eq!(target_hits.load(std::sync::atomic::Ordering::SeqCst), 0, "the local service was asked");
        // The same host: followed.
        let (same, _) = serve(vec![http("302 Found", "Location: /next\r\n", ""), http("200 OK", "", "ok")]);
        let url = reqwest::Url::parse(&same).unwrap();
        let got = logo_client(&url, false).unwrap().get(url.clone()).send().unwrap();
        assert_eq!(got.status().as_u16(), 200);
        // The app's requests go to the two Hugging Face hosts over https only (refused before any
        // connection).
        for bad in ["http://huggingface.co/api/organizations/x/overview", "https://evil.example/x.png", "https://huggingface.co:8443/x", "https://127.0.0.1/x"] {
            assert!(https_get(bad).is_err(), "{bad}");
        }
    }

    /// Review 1, H1: a picture is taken only for a name Hugging Face positively identifies as an
    /// organisation (its organisation overview answers with that name), whatever the organisation
    /// endpoint for avatars might say about a person, and a "not an organisation" answer is
    /// remembered. Real answers for a personal account (bartowski, 9 Dec 2026): 404 on both.
    #[test]
    fn a_persons_photo_is_never_fetched() {
        let dir = tempfile::tempdir().unwrap();
        let png = [&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a][..], &[3u8; 40]].concat();
        let avatar_404 = include_bytes!("model_logos_fixtures/hf_org_avatar_user_bartowski_404.json").to_vec();
        let overview_404 = include_bytes!("model_logos_fixtures/hf_org_overview_user_bartowski_404.json").to_vec();
        let asked = std::cell::RefCell::new(Vec::<String>::new());
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            asked.borrow_mut().push(url.to_string());
            match url {
                // A person: should the avatar endpoint ever answer with a photo, the overview still says no.
                "https://huggingface.co/api/organizations/someperson/avatar" => Ok((200, br#"{"avatarUrl":"https://cdn-avatars.huggingface.co/person.png"}"#.to_vec())),
                "https://huggingface.co/api/organizations/someperson/overview" => Ok((404, overview_404.clone())),
                "https://huggingface.co/api/organizations/bartowski/avatar" => Ok((404, avatar_404.clone())),
                "https://huggingface.co/api/organizations/bartowski/overview" => Ok((404, overview_404.clone())),
                // An answer about someone else, or without the organisation shape: not an organisation.
                "https://huggingface.co/api/organizations/shifty/overview" => Ok((200, br#"{"name":"other","numFollowers":5,"numUsers":1,"avatarUrl":"https://cdn-avatars.huggingface.co/s.png"}"#.to_vec())),
                "https://huggingface.co/api/organizations/shifty/avatar" => Ok((200, br#"{"avatarUrl":"https://cdn-avatars.huggingface.co/s.png"}"#.to_vec())),
                "https://huggingface.co/api/organizations/plainuser/overview" => Ok((200, br#"{"name":"plainuser","numFollowers":5,"avatarUrl":"https://cdn-avatars.huggingface.co/p.png"}"#.to_vec())),
                u if u.starts_with("https://cdn-avatars.huggingface.co/") => Ok((200, png.clone())),
                other => Err(format!("no network: {other}")),
            }
        };
        for who in ["someperson", "bartowski", "shifty", "plainuser"] {
            assert_eq!(fetch(dir.path(), who, &get), Kept::None, "{who}");
            assert_eq!(kept(dir.path(), who, SystemTime::now()), Kept::None, "{who}: remembered");
        }
        assert!(!asked.borrow().iter().any(|u| u.starts_with("https://cdn-avatars.huggingface.co/")), "no picture was fetched: {:?}", asked.borrow());
        assert!(!asked.borrow().iter().any(|u| u.contains("/api/users/")));
        // A real organisation (the verified overview): its picture, in two requests.
        let real = include_bytes!("model_logos_fixtures/hf_org_overview_unsloth.json").to_vec();
        let n = std::cell::Cell::new(0);
        let org = |url: &str| -> Result<(u16, Vec<u8>), String> {
            n.set(n.get() + 1);
            match url {
                "https://huggingface.co/api/organizations/unsloth/overview" => Ok((200, real.clone())),
                u if u.starts_with("https://cdn-avatars.huggingface.co/v1/production/uploads/") => Ok((200, png.clone())),
                other => Err(format!("unexpected {other}")),
            }
        };
        assert!(matches!(fetch(dir.path(), "unsloth", &org), Kept::Logo { .. }));
        assert_eq!(n.get(), 2, "the overview, then the image");
    }

    #[test]
    fn a_link_chooses_the_organisation_ahead_of_the_family() {
        assert_eq!(logo_org("unsloth/gemma-3-4b-GGUF", Some("unsloth")), Some(("unsloth".into(), true)));
        assert_eq!(logo_org("unsloth/gemma-3-4b-GGUF", None), Some(("google".into(), false)));
        assert_eq!(logo_org("zeta-9b", Some("ZetaLabs")), Some(("ZetaLabs".into(), true)), "a new family");
        assert_eq!(logo_org("zeta-9b", None), None);
        assert_eq!(logo_org("qwen2.5:0.5b", Some("../x")), Some(("Qwen".into(), false)), "not an organisation name: the family");
    }

    #[test]
    fn only_a_real_image_of_a_sane_size_is_kept() {
        let png = [&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a][..], &[0u8; 20]].concat();
        assert_eq!(image_kind(&png), Some("image/png"));
        assert!(data_url(&png).unwrap().starts_with("data:image/png;base64,iVBORw0KGgo"));
        assert_eq!(image_kind(&[&[0xff, 0xd8, 0xff, 0xe0][..], &[0u8; 20]].concat()), Some("image/jpeg"));
        assert_eq!(image_kind(b"RIFF\x10\x00\x00\x00WEBPVP8 ....."), Some("image/webp"));
        assert_eq!(image_kind(b"GIF89a.........."), Some("image/gif"));
        assert_eq!(image_kind(b"<svg xmlns='http://www.w3.org/2000/svg'><script>"), None, "never an SVG");
        assert_eq!(image_kind(b"<!doctype html><html>"), None);
        assert_eq!(image_kind(&png[..8]), None, "too short to be one");
        assert_eq!(image_kind(&[&png[..], &vec![0u8; MAX_LOGO_BYTES][..]].concat()), None, "too large");
        // The avatar address must be on Hugging Face's avatar host, over https.
        assert_eq!(avatar_url(r#"{"avatarUrl":"https://cdn-avatars.huggingface.co/v1/production/uploads/abc/x.png"}"#).as_deref(), Some("https://cdn-avatars.huggingface.co/v1/production/uploads/abc/x.png"));
        assert_eq!(avatar_url(r#"{"avatarUrl":"https://www.gravatar.com/avatar/506b?d=retro"}"#), None, "another host");
        assert_eq!(avatar_url(r#"{"avatarUrl":"http://cdn-avatars.huggingface.co/x.png"}"#), None, "not https");
        assert_eq!(avatar_url(r#"{"avatarUrl":"https://cdn-avatars.huggingface.co.evil.example/x.png"}"#), None);
        assert_eq!(avatar_url(r#"{"error":"Sorry"}"#), None);
        assert_eq!(avatar_url("not json"), None);
    }

    /// Against the real Hugging Face (run by hand: `cargo test -p openhydra-agent --lib model_logos -- --ignored`).
    #[test]
    #[ignore = "asks huggingface.co"]
    fn real_companies_have_logos_this_app_can_show() {
        let dir = tempfile::tempdir().unwrap();
        // The app's own client: Hugging Face's two hosts, https, same-host redirects only.
        let get = |url: &str| {
            let r = https_get(url);
            eprintln!("  {url} -> {:?}", r.as_ref().map(|(s, b)| (*s, b.len())));
            r
        };
        for org in ["Qwen", "meta-llama", "google", "mistralai", "microsoft", "deepseek-ai", "unsloth"] {
            match fetch(dir.path(), org, &get) {
                Kept::Logo { data_url, .. } => eprintln!("{org}: {} ({} bytes as a data URL)", &data_url[..data_url.find(';').unwrap_or(20)], data_url.len()),
                other => panic!("{org}: {other:?}"),
            }
        }
        assert_eq!(fetch(dir.path(), "ACE-Step", &get), Kept::None, "no such organisation: remembered as none");
        assert_eq!(fetch(dir.path(), "bartowski", &get), Kept::None, "a person's account: no picture");
        // Popularity, as for a link from another computer.
        let elsewhere = dir.path().join("elsewhere");
        assert!(matches!(fetch_within(&elsewhere, "unsloth", &get, ELSEWHERE_MAX_FILES, ELSEWHERE_MAX_BYTES, POPULAR_FOLLOWERS), Kept::Logo { .. }));
        assert_eq!(popular_kept(&elsewhere, "unsloth", SystemTime::now()), Some(true));
    }

    #[test]
    fn a_logo_is_fetched_once_kept_and_a_miss_is_remembered() {
        let dir = tempfile::tempdir().unwrap();
        let png = [&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a][..], &[7u8; 40]].concat();
        let asked = std::cell::RefCell::new(Vec::<String>::new());
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            asked.borrow_mut().push(url.to_string());
            match url {
                "https://huggingface.co/api/organizations/Qwen/overview" => Ok((200, br#"{"name":"Qwen","numFollowers":10,"numUsers":2,"avatarUrl":"https://cdn-avatars.huggingface.co/q.png"}"#.to_vec())),
                "https://cdn-avatars.huggingface.co/q.png" => Ok((200, png.clone())),
                "https://huggingface.co/api/organizations/ACE-Step/overview" => Ok((404, br#"{"error":"Sorry"}"#.to_vec())),
                "https://huggingface.co/api/organizations/Evil/overview" => Ok((200, br#"{"name":"Evil","numFollowers":10,"numUsers":2,"avatarUrl":"https://cdn-avatars.huggingface.co/e.png"}"#.to_vec())),
                "https://cdn-avatars.huggingface.co/e.png" => Ok((200, b"<svg onload=alert(1)>................".to_vec())),
                _ => Err("no network".into()),
            }
        };
        let now = SystemTime::now();
        assert_eq!(kept(dir.path(), "Qwen", now), Kept::Unknown);
        let got = fetch(dir.path(), "Qwen", &get);
        assert!(matches!(&got, Kept::Logo { data_url, stale: false } if data_url.starts_with("data:image/png;base64,")), "{got:?}");
        assert_eq!(asked.borrow().len(), 2, "the address, then the image");
        // From the folder afterwards: nobody is asked.
        assert_eq!(kept(dir.path(), "Qwen", now), got);
        assert!(matches!(kept(dir.path(), "Qwen", now + REFRESH_AFTER + Duration::from_secs(60)), Kept::Logo { stale: true, .. }), "due again after a month");
        // No such organisation, an image that isn't one, no network: remembered as none for a while.
        for org in ["ACE-Step", "Evil", "Offline"] {
            assert_eq!(fetch(dir.path(), org, &get), Kept::None, "{org}");
            assert_eq!(kept(dir.path(), org, now), Kept::None, "{org}");
            assert_eq!(kept(dir.path(), org, now + RETRY_AFTER + Duration::from_secs(60)), Kept::Unknown, "{org}: asked again later");
        }
        // A refresh that fails keeps the logo there was.
        let offline = |_: &str| -> Result<(u16, Vec<u8>), String> { Err("no network".into()) };
        assert!(matches!(fetch(dir.path(), "Qwen", &offline), Kept::Logo { .. }));
        // A name that isn't an organisation's is never looked up, or used as a path.
        let before = asked.borrow().len();
        for bad in ["../../etc/passwd", "a/b", "", ".hidden", "x y"] {
            assert_eq!(fetch(dir.path(), bad, &get), Kept::None);
            assert_eq!(kept(dir.path(), bad, now), Kept::None);
        }
        assert_eq!(asked.borrow().len(), before);
    }

    fn png() -> Vec<u8> {
        [&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a][..], &[9u8; 40]].concat()
    }

    #[test]
    fn an_avatar_larger_than_the_cap_is_refused_but_a_real_size_is_kept() {
        let webp = |n: usize| [&b"RIFF\x10\x00\x00\x00WEBPVP8 "[..], &vec![1u8; n][..]].concat();
        // The largest avatar measured (9 Dec 2026) is 18,384 bytes.
        assert_eq!(image_kind(&webp(18_384)), Some("image/webp"));
        assert_eq!(image_kind(&webp(MAX_LOGO_BYTES - 16)), Some("image/webp"));
        assert_eq!(image_kind(&webp(MAX_LOGO_BYTES)), None, "over the cap");
        assert_eq!(image_kind(&webp(64 * 1024)), None, "64 KB is the cap");
        let dir = tempfile::tempdir().unwrap();
        let big = webp(MAX_LOGO_BYTES);
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            if url.ends_with("/overview") { Ok((200, br#"{"name":"Big","numFollowers":10,"numUsers":2,"avatarUrl":"https://cdn-avatars.huggingface.co/b.png"}"#.to_vec())) } else { Ok((200, big.clone())) }
        };
        assert_eq!(fetch(dir.path(), "Big", &get), Kept::None);
        assert!(!dir.path().join("big.img").exists());
    }

    #[test]
    fn the_folder_keeps_within_its_limits_dropping_the_logo_read_longest_ago() {
        let dir = tempfile::tempdir().unwrap();
        let t0 = SystemTime::now() - Duration::from_secs(3600);
        for (i, org) in ["a", "b", "c", "d"].iter().enumerate() {
            let f = dir.path().join(format!("{org}.img"));
            std::fs::write(&f, [&png()[..], &[0u8; 52][..]].concat()).unwrap(); // 100 bytes
            mark_read(&f, t0 + Duration::from_secs(60 * i as u64));
        }
        // "a" is shown again (read from the folder): "b" is now the one read longest ago. The read
        // sets the access time itself (a filesystem mounted noatime wouldn't): a time no real read
        // gives shows it.
        let later = SystemTime::now() + Duration::from_secs(86_400);
        assert!(matches!(kept(dir.path(), "a", later), Kept::Logo { .. }));
        let at = std::fs::metadata(dir.path().join("a.img")).unwrap().accessed().unwrap();
        assert!(at >= later - Duration::from_secs(1), "{at:?}");
        std::fs::create_dir(dir.path().join("site")).unwrap();
        prune(dir.path(), 3, u64::MAX);
        let left = |d: &Path| { let mut v: Vec<String> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect(); v.sort(); v };
        assert_eq!(left(dir.path()), ["a.img", "c.img", "d.img", "site"], "by count; a folder is left alone");
        prune(dir.path(), 10, 200);
        assert_eq!(left(dir.path()), ["a.img", "d.img", "site"], "by bytes");
        prune(dir.path(), 10, 10_000);
        assert_eq!(left(dir.path()).len(), 3, "within both: nothing goes");
        // A fetch keeps the folder within the limits, and the new logo stays.
        let png = png();
        let get = |url: &str| -> Result<(u16, Vec<u8>), String> {
            if url.ends_with("/overview") { Ok((200, br#"{"name":"Qwen","numFollowers":10,"numUsers":2,"avatarUrl":"https://cdn-avatars.huggingface.co/q.png"}"#.to_vec())) } else { Ok((200, png.clone())) }
        };
        for i in 0..(MAX_LOGO_FILES + 5) {
            std::fs::write(dir.path().join(format!("old{i}.none")), b"").unwrap();
            mark_read(&dir.path().join(format!("old{i}.none")), t0);
        }
        assert!(matches!(fetch(dir.path(), "Qwen", &get), Kept::Logo { .. }));
        let files = std::fs::read_dir(dir.path()).unwrap().filter(|e| e.as_ref().unwrap().metadata().unwrap().is_file()).count();
        assert!(files <= MAX_LOGO_FILES, "{files}");
        assert!(dir.path().join("a.img").exists());
        assert!(left(dir.path()).contains(&"qwen.img".to_string()), "files are kept under lowercased names (also on a case-insensitive disk)");
    }
}
