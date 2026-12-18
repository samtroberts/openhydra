// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! **Add it to LM Studio** (Models › Discover, contract `discover-contract.md` stage 3b): a GGUF file
//! that passed the fingerprint check, put into LM Studio's models folder by LM Studio's own command,
//! `lms import -y <how> --user-repo <org>/<repo> <file>` (GGUF is all its documentation gives a way
//! for; an MLX model is a folder, which that command refuses).
//!
//! What the command says isn't believed: it answers "created" for a link that leads nowhere (Linux
//! run 17 Dec 2026). The model counts as added when the link leads to the file and LM Studio lists it.
//! Nothing is replaced, and nothing is left behind when it didn't work.
//!
//! LM Studio names the model itself, so the caller holds every new name back before the import
//! ([`Keep::hold`]) and gets the new names after it ([`Keep::release`]).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::lmstudio::{list_now, Listing};
use crate::ollama_import::ROOM_LEFT;
use crate::weights;

/// How the file gets into LM Studio's folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    /// A link to the file (macOS, Linux). On a file of the Hugging Face cache, itself a link, a hard
    /// link would be one of the link, leading nowhere.
    Link,
    /// A second name for the file (Windows, where a link needs developer mode): the same drive only.
    HardLink,
    Copy,
}

impl How {
    fn flag(self) -> &'static str {
        match self {
            How::Link => "--symbolic-link",
            How::HardLink => "--hard-link",
            How::Copy => "--copy",
        }
    }
}

/// How `file` would be added to the models folder `root` on this system.
pub fn how_for(file: &Path, root: &Path) -> How {
    if cfg!(not(windows)) {
        How::Link
    } else if volume_of(file).is_some_and(|v| volume_of(root) == Some(v)) {
        How::HardLink
    } else {
        How::Copy
    }
}

/// The drive (or the folder a drive is mounted on) holding `path` or its nearest folder that exists.
#[cfg(windows)]
fn volume_of(path: &Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetVolumePathNameW(file: *const u16, volume: *mut u16, len: u32) -> i32;
    }
    let real = path.ancestors().find_map(|p| std::fs::canonicalize(p).ok())?;
    let wide: Vec<u16> = real.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut out = vec![0u16; wide.len().max(260) + 1];
    // SAFETY: a NUL-terminated wide path and a buffer of the length given.
    let ok = unsafe { GetVolumePathNameW(wide.as_ptr(), out.as_mut_ptr(), out.len() as u32) } != 0;
    ok.then(|| String::from_utf16_lossy(&out[..out.iter().position(|c| *c == 0).unwrap_or(out.len())]).to_lowercase())
}
#[cfg(not(windows))]
fn volume_of(_: &Path) -> Option<String> {
    None
}

/// What to add.
#[derive(Debug, Clone)]
pub struct Import<'a> {
    /// The `lms` command ([`crate::lmstudio::lms_binary`]).
    pub lms: &'a Path,
    /// LM Studio's models folder ([`crate::lmstudio::models_root`]).
    pub root: &'a Path,
    /// `<org>/<repo>` on Hugging Face.
    pub repo: &'a str,
    pub file: &'a Path,
    /// The file's SHA-256 (64 hex), from the check.
    pub sha256: &'a str,
    pub size: u64,
    pub how: How,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Added {
    /// Now listed by LM Studio under this name.
    Done(String),
    /// LM Studio had this very file already: nothing was done.
    AlreadyThere(String),
    /// Added, but LM Studio didn't list its models again afterwards, so which names are new isn't
    /// known: the hold stays on (nothing new is shared) until the app can ask it again.
    Held(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddError {
    /// `lms` didn't answer.
    NotAnswering,
    /// The file's name can't be one of LM Studio's (it must end in `.gguf`).
    Name,
    /// LM Studio has another file under this repository and name.
    NameTaken,
    NoRoom { need: u64, free: u64 },
    /// A hard link couldn't be made here (some drives have none): it would have to be a copy.
    OnlyCopy,
    /// The command ran, but the link doesn't lead to the file.
    NoLink,
    /// The file is there, but LM Studio doesn't list it.
    NotListed,
    Cancelled,
    /// The new model couldn't be kept to this computer: it was taken out again.
    NotKeptPrivate(String),
    /// `lms`'s own words, shortened.
    Refused(String),
}

/// Keeps a new model from being shared while its name isn't known.
pub struct Keep<'a> {
    /// Before the import: these are LM Studio's models now, and these the names of the repository's
    /// other versions, which LM Studio may answer with any version while it renames them: shared with
    /// nobody for that moment either. Share no model that isn't known from here on; the known ones are
    /// the answer.
    pub hold: &'a dyn Fn(&BTreeSet<String>, &BTreeSet<String>) -> Result<BTreeSet<String>, String>,
    /// After it: keep these, the ones that weren't known, to this computer; LM Studio calls each of
    /// the second, its name until now, by another one, and what was chosen for it stays; end the hold.
    pub release: &'a dyn Fn(&[String], &[(String, String)]) -> Result<(), String>,
}

/// Making a link; copying, which can be many gigabytes.
const LINK_LIMIT: Duration = Duration::from_secs(60);
const COPY_LIMIT: Duration = Duration::from_secs(3 * 60 * 60);
/// How long LM Studio may take to list a new file.
const LIST_WAIT: Duration = Duration::from_secs(20);

/// The names LM Studio gives the models it has now; `None` when it isn't here or doesn't answer.
pub fn names_now() -> Option<BTreeSet<String>> {
    Some(list_now(&crate::lmstudio::lms_binary()?, &crate::lmstudio::models_root()?, None)?.names)
}

/// Whether LM Studio's folder `root` has `file` of `repo`, by its place and size. Looks at the disk only.
pub fn has(file: &Path, root: &Path, repo: &str) -> bool {
    let Some(at) = target_in(file, root, repo) else { return false };
    matches!((std::fs::metadata(file), std::fs::metadata(at)), (Ok(a), Ok(b)) if b.is_file() && a.len() == b.len())
}

/// Where LM Studio keeps `file` of `repo`.
fn target_of(i: &Import) -> Option<PathBuf> {
    target_in(i.file, i.root, i.repo)
}
fn target_in(file: &Path, root: &Path, at_repo: &str) -> Option<PathBuf> {
    let name = file.file_name()?.to_str()?;
    let plain = name.to_ascii_lowercase().ends_with(".gguf") && !name.starts_with('.') && !name.chars().any(char::is_control);
    let (org, repo) = at_repo.split_once('/')?;
    (plain && file.is_absolute() && crate::pirateface::repo_ok(at_repo)).then(|| root.join(org).join(repo).join(name))
}

/// The same path, as LM Studio may spell it (its own separators; names as the disk has them).
fn same_path(a: &Path, b: &Path) -> bool {
    let key = |p: &Path| p.components().map(|c| c.as_os_str().to_string_lossy().to_lowercase()).collect::<Vec<_>>();
    key(a) == key(b)
}

/// The name LM Studio lists the file `target` under.
fn listed(i: &Import, l: &Listing, target: &Path) -> Option<String> {
    let of = |l: &Listing| l.models.iter().find(|m| same_path(&m.path, target) && !l.several.contains(&m.key)).map(|m| m.key.clone());
    of(l).or_else(|| {
        // Another version of a model it has: one entry for both, with the other one's file.
        let other = l.models.iter().find(|m| m.path.parent().is_some_and(|d| same_path(d, target.parent().unwrap_or(target))))?;
        of(&list_now(i.lms, i.root, Some(other.key.as_str()))?)
    })
}

/// Whether `target` holds the file's very contents: by the fingerprint kept for it, else by reading it.
fn same_file(i: &Import, target: &Path, cancel: &AtomicBool) -> Result<bool, AddError> {
    let Ok(key) = weights::file_key(target) else { return Ok(false) };
    if key.size != i.size {
        return Ok(false);
    }
    if weights::file_key(i.file).is_ok_and(|k| k.path == key.path) {
        return Ok(true);
    }
    let cache = weights::default_cache();
    if let Some(h) = cache.as_ref().and_then(|c| c.get(&key)) {
        return Ok(h == i.sha256);
    }
    match weights::hash_file(target, cancel, &mut |_, _| {}) {
        Ok(h) => {
            cache.inspect(|c| c.put(&key, &h));
            Ok(h == i.sha256)
        }
        Err(weights::HashError::Cancelled) => Err(AddError::Cancelled),
        Err(_) => Ok(false),
    }
}

/// Whether what the command made at `target` is the file: the link leads to it, the second name has
/// its size and time, the copy its size.
fn arrived(i: &Import, target: &Path) -> bool {
    let (Ok(a), Ok(b)) = (std::fs::metadata(i.file), std::fs::metadata(target)) else { return false };
    let same = a.len() == b.len() && b.is_file();
    match i.how {
        How::Link => same && std::fs::canonicalize(i.file).ok() == std::fs::canonicalize(target).ok(),
        How::HardLink => same && a.modified().ok() == b.modified().ok(),
        How::Copy => same,
    }
}

/// Run `lms` with `args`, no terminal and no questions. Its last words when it failed.
fn run(lms: &Path, args: &[&std::ffi::OsStr], limit: Duration, cancel: &AtomicBool) -> Result<(), AddError> {
    let refused = |w: &str| AddError::Refused(crate::web_search::clean(w, 200));
    let mut child = crate::proc::command(lms).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|_| AddError::NotAnswering)?;
    // Read on their own threads, so it never waits for a full pipe; what it left running may hold one open.
    let (tx, said) = std::sync::mpsc::channel::<String>();
    let pipes: [Option<Box<dyn std::io::Read + Send>>; 2] = [child.stdout.take().map(|p| Box::new(p) as _), child.stderr.take().map(|p| Box::new(p) as _)];
    for mut p in pipes.into_iter().flatten() {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = p.read_to_end(&mut b);
            let _ = tx.send(String::from_utf8_lossy(&b).into_owned());
        });
    }
    let until = Instant::now() + limit;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() < until && !cancel.load(Ordering::SeqCst) => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(if cancel.load(Ordering::SeqCst) { AddError::Cancelled } else { refused("it didn't finish") });
            }
        }
    };
    if status.success() {
        return Ok(());
    }
    let text: String = (0..2).filter_map(|_| said.recv_timeout(Duration::from_millis(500)).ok()).collect();
    let line = text.lines().map(str::trim).rfind(|l| l.chars().any(char::is_alphabetic) && !l.starts_with("at ") && !l.starts_with("Node.js"));
    Err(refused(line.unwrap_or("it stopped with an error")))
}

/// Put `i.file` into LM Studio and wait until it lists it. `free`: bytes free where a path is.
pub fn add(i: &Import, free: &dyn Fn(&Path) -> Option<u64>, keep: &Keep, cancel: &AtomicBool) -> Result<Added, AddError> {
    let target = target_of(i).ok_or(AddError::Name)?;
    let before = list_now(i.lms, i.root, None).ok_or(AddError::NotAnswering)?;
    if target.exists() {
        return if !same_file(i, &target, cancel)? {
            Err(AddError::NameTaken)
        } else {
            listed(i, &before, &target).map(Added::AlreadyThere).ok_or(AddError::NotListed)
        };
    }
    // A link there that leads nowhere (its download was removed) is in the command's way.
    if std::fs::symlink_metadata(&target).is_ok_and(|m| m.file_type().is_symlink()) {
        let _ = std::fs::remove_file(&target);
    }
    if i.how == How::Copy {
        let need = i.size.saturating_add(ROOM_LEFT);
        if let Some(free) = free(i.root).filter(|f| *f < need) {
            return Err(AddError::NoRoom { need, free });
        }
    }
    let new_folders: Vec<PathBuf> = target.ancestors().skip(1).take(2).filter(|d| !d.exists()).map(Path::to_path_buf).collect();
    // The repository's versions LM Studio has: one entry with versions, or each by itself.
    let folder = target.parent();
    let keys: Vec<&str> = before.models.iter().filter(|m| m.path.parent() == folder).map(|m| m.key.as_str()).collect();
    let same_repo: BTreeSet<String> = before.names.iter().filter(|n| keys.iter().any(|k| n.as_str() == *k || n.strip_prefix(k).is_some_and(|v| v.starts_with('@')))).cloned().collect();
    let known = (keep.hold)(&before.names, &same_repo).map_err(AddError::NotKeptPrivate)?;

    let import = || {
        let repo = i.repo.as_ref();
        let args: [&std::ffi::OsStr; 6] = ["import".as_ref(), "-y".as_ref(), i.how.flag().as_ref(), "--user-repo".as_ref(), repo, i.file.as_os_str()];
        let ran = run(i.lms, &args, if i.how == How::Copy { COPY_LIMIT } else { LINK_LIMIT }, cancel);
        if i.how == How::HardLink && matches!(ran, Ok(()) | Err(AddError::Refused(_))) && !arrived(i, &target) {
            return Err(AddError::OnlyCopy);
        }
        ran?;
        if !arrived(i, &target) {
            return Err(AddError::NoLink);
        }
        let until = Instant::now() + LIST_WAIT;
        loop {
            if let Some(name) = list_now(i.lms, i.root, None).and_then(|l| listed(i, &l, &target)) {
                return Ok(name);
            }
            if cancel.load(Ordering::SeqCst) {
                return Err(AddError::Cancelled);
            }
            if Instant::now() >= until {
                return Err(AddError::NotListed);
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    };
    // Takes away what the command made, and the folders it made for it.
    let undo = || {
        let _ = std::fs::remove_file(&target);
        new_folders.iter().for_each(|d| {
            let _ = std::fs::remove_dir(d);
        });
    };
    let done = import();
    if done.is_err() {
        undo();
    }
    // Without LM Studio's answer, which names are new isn't known: asked again, and if it still
    // doesn't answer, the hold stays on, as after a crash (17 Dec 2026).
    let Some(now) = (0..3).find_map(|n| {
        if n > 0 {
            std::thread::sleep(Duration::from_secs(1));
        }
        list_now(i.lms, i.root, None)
    }) else {
        crate::lmstudio::forget_listing();
        return done.map(Added::Held);
    };
    // A model of the same repository has another name now that there are two versions of it. One
    // listed with its versions already had its name for them (a third version; one added again).
    let renamed: Vec<(String, String)> = before
        .models
        .iter()
        .filter(|m| m.path.parent() == folder && !before.several.contains(&m.key))
        .filter_map(|m| listed(i, &now, &m.path).filter(|n| *n != m.key).map(|n| (m.key.clone(), n)))
        .collect();
    // Every name that wasn't known: the new model's (also when the sharing process still knew the
    // name from a model deleted since: LM Studio didn't list it before), one of the same repository
    // that adding it renamed, and any that LM Studio had and this app never saw (its server was off).
    // The repository's names from before go on as they were, or as renamed.
    let mut new: Vec<String> = now.names.difference(&known).filter(|n| !same_repo.contains(*n)).cloned().collect();
    if let Ok(name) = &done {
        if !before.names.contains(name) && !new.contains(name) {
            new.push(name.clone());
        }
    }
    let kept = (keep.release)(&new, &renamed);
    crate::lmstudio::forget_listing();
    let name = done?;
    if let Err(why) = kept {
        undo();
        let _ = (keep.release)(&[], &[]);
        return Err(AddError::NotKeptPrivate(why));
    }
    if i.how == How::HardLink {
        // The same file under a second name, which nothing on Windows tells: its fingerprint is kept,
        // so where it came from is known ([`crate::weights_check`]).
        if let (Some(c), Ok(k)) = (weights::default_cache(), weights::file_key(&target)) {
            c.put(&k, i.sha256);
        }
    }
    Ok(Added::Done(name))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const REPO: &str = "Qwen/Qwen2.5-0.5B-Instruct-GGUF";
    const FILE: &str = "qwen2.5-0.5b-instruct-q4_k_m.gguf";
    const KEY: &str = "qwen2.5-0.5b-instruct";

    /// A stand-in for `lms`, as the Windows and Linux runs of 17 Dec 2026 and its own source describe
    /// it: it moves the file unless told otherwise, says "created" whatever came of it, refuses a name
    /// that is there, lists the files that can be opened, and one repository's files as one model with
    /// versions. `does` (a shell line) runs before an import and can change that.
    struct Rig {
        dir: tempfile::TempDir,
        lms: PathBuf,
        root: PathBuf,
        file: PathBuf,
        sha: String,
        log: Arc<Mutex<Vec<String>>>,
        /// Models LM Studio has that the app never saw.
        unseen: Vec<String>,
    }

    fn rig(does: &str) -> Rig {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let at = std::fs::canonicalize(dir.path()).unwrap();
        // The Hugging Face cache as the download leaves it: a link to the file.
        let commit = "9217f5db79a29953eb74d5343926648285ec7e67";
        let snap = at.join("hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF/snapshots").join(commit);
        std::fs::create_dir_all(&snap).unwrap();
        let blobs = snap.join("../../blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        let bytes = b"GGUF the model";
        let sha = {
            use sha2::Digest;
            hex::encode(sha2::Sha256::digest(bytes))
        };
        std::fs::write(blobs.join(&sha), bytes).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{sha}"), snap.join(FILE)).unwrap();
        let (lms, root) = (at.join("lms"), at.join("models"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            &lms,
            format!(
                r#"#!/bin/sh
root="{root}"; args="{args}"; more="{more}"
for a in "$@"; do printf '%s\n' "$a" >> "$args"; done; echo -- >> "$args"
entry() {{ printf '{{"type":"llm","modelKey":"%s","path":"%s","format":"gguf"%s}}' "$1" "$2" "$3"; }}
if [ "$1" = ls ]; then
  [ -e "$more/silent" ] && exit 1
  sep=; printf '['
  for d in "$root"/*/*; do
    r="${{d#$root/}}"; k="$(basename "$r" | tr A-Z a-z | sed 's/-gguf$//')"; n=0; first=; names=
    for f in "$d"/*.gguf; do [ -f "$f" ] || continue; [ -e "$more/nolist" ] && continue
      n=$((n+1)); q="$k@$(basename "$f" .gguf | sed 's/.*-//')"; [ -n "$first" ] || first="$f"
      names="$names${{names:+,}}\"$q\""
      if [ "$2" = "$k" ]; then printf '%s' "$sep"; entry "$q" "${{f#$root/}}"; sep=,; fi
    done
    if [ "$2" = --json ] && [ $n -gt 0 ]; then printf '%s' "$sep"; sep=,
      if [ $n -gt 1 ] && [ -e "$more/apart" ]; then s2=; for f in "$d"/*.gguf; do printf '%s' "$s2"; s2=,; entry "$k@$(basename "$f" .gguf | sed 's/.*-//')" "${{f#$root/}}"; done
      elif [ $n -gt 1 ]; then entry "$k" "${{first#$root/}}" ",\"variants\":[$names]"; else entry "$k" "${{first#$root/}}"; fi
    fi
  done
  printf ']\n'; exit 0
fi
[ "$1" = import ] || exit 1
how=move; repo=; file=; shift
while [ $# -gt 0 ]; do case "$1" in -y) ;; --user-repo) repo="$2"; shift ;; --symbolic-link|--hard-link|--copy) how="$1" ;; -*) echo "error: unknown option '$1'" >&2; exit 1 ;; *) file="$1" ;; esac; shift; done
to="$root/$repo/$(basename "$file")"
[ -e "$to" ] && {{ echo "Target file already exists: $to" >&2; exit 1; }}
mkdir -p "$(dirname "$to")"
{does}
case $how in move) mv "$file" "$to" ;; --copy) cp "$file" "$to" ;; --symbolic-link) ln -s "$file" "$to" ;;
  --hard-link) ln -P "$file" "$to" 2>/dev/null ;; esac
echo "link created at $to"
"#,
                root = root.display(),
                args = at.join("args").display(),
                more = at.display(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&lms, std::fs::Permissions::from_mode(0o755)).unwrap();
        Rig { file: snap.join(FILE), dir, lms, root, sha, log: Arc::default(), unseen: Vec::new() }
    }

    impl Rig {
        fn target(&self) -> PathBuf {
            self.root.join(REPO).join(FILE)
        }
        fn args(&self) -> Vec<Vec<String>> {
            let text = std::fs::read_to_string(self.dir.path().join("args")).unwrap_or_default();
            text.split("--\n").filter(|c| !c.is_empty()).map(|c| c.lines().map(str::to_string).collect()).collect()
        }
        fn imports(&self) -> Vec<Vec<String>> {
            self.args().into_iter().filter(|a| a[0] == "import").collect()
        }
        fn add_as(&self, how: How, free: Option<u64>, cancel: &AtomicBool) -> Result<Added, AddError> {
            let hold = |names: &BTreeSet<String>, back: &BTreeSet<String>| {
                assert!(self.imports().is_empty(), "held before the model can appear");
                self.log.lock().unwrap().push(format!("hold {names:?}"));
                if !back.is_empty() {
                    self.log.lock().unwrap().push(format!("held back {back:?}"));
                }
                Ok(names.iter().filter(|n| !self.unseen.contains(n) && !back.contains(*n)).cloned().collect())
            };
            let release = |new: &[String], renamed: &[(String, String)]| {
                self.log.lock().unwrap().push(format!("release {new:?}"));
                if !renamed.is_empty() {
                    self.log.lock().unwrap().push(format!("renamed {renamed:?}"));
                }
                Ok(())
            };
            let i = Import { lms: &self.lms, root: &self.root, repo: REPO, file: &self.file, sha256: &self.sha, size: 14, how };
            add(&i, &|_| free, &Keep { hold: &hold, release: &release }, cancel)
        }
        fn add(&self) -> Result<Added, AddError> {
            self.add_as(How::Link, None, &AtomicBool::new(false))
        }
        fn log(&self) -> Vec<String> {
            self.log.lock().unwrap().clone()
        }
    }

    #[test]
    fn a_file_is_linked_under_its_repository_and_counts_once_it_is_listed() {
        let r = rig("");
        assert_eq!(r.add(), Ok(Added::Done(KEY.into())));
        // Each argument by itself, none of them made of two.
        assert_eq!(r.imports(), [["import", "-y", "--symbolic-link", "--user-repo", REPO, r.file.to_str().unwrap()]]);
        assert_eq!(std::fs::canonicalize(r.target()).unwrap(), std::fs::canonicalize(&r.file).unwrap());
        assert!(r.file.exists(), "nothing was moved");
        assert!(has(&r.file, &r.root, REPO) && !has(&r.file, &r.root, "Qwen/Other"));
        assert_eq!(r.log(), ["hold {}".to_string(), format!("release [{KEY:?}]")]);
        // Again: said, and nothing is done.
        assert_eq!(r.add_as(How::Link, None, &AtomicBool::new(false)), Ok(Added::AlreadyThere(KEY.into())));
        assert_eq!((r.imports().len(), r.log().len()), (1, 2));
    }

    /// `--hard-link` on a file of the cache makes a second name for the link, which then leads nowhere,
    /// and says "created" (Linux run).
    #[test]
    fn a_link_that_is_only_claimed_is_not_believed_and_is_taken_away() {
        // It says so and makes nothing; it links the link; something else of that size is there.
        for does in ["printf 'GGUF THE model' > \"$to\"; how=none", "echo \"Symbolic link created at $to\"; exit 0", "ln -P \"$file\" \"$to\"; how=none"] {
            let r = rig(does);
            assert_eq!(r.add(), Err(AddError::NoLink), "{does}");
            assert!(std::fs::symlink_metadata(r.target()).is_err() && !r.root.join("Qwen").exists(), "nothing is left");
            assert_eq!(r.log(), ["hold {}", "release []"], "and the hold is over");
            assert!(r.file.exists());
        }
    }

    #[test]
    fn a_file_lm_studio_does_not_list_is_not_added() {
        let r = rig("touch \"$more/nolist\"");
        let t = Instant::now();
        let cancel = AtomicBool::new(false);
        // Not the whole wait in a test: cancelled after a moment, it is told apart and tidied too.
        let got = std::thread::scope(|s| {
            s.spawn(|| {
                while r.imports().is_empty() && t.elapsed() < Duration::from_secs(10) {
                    std::thread::sleep(Duration::from_millis(20));
                }
                std::thread::sleep(Duration::from_millis(300));
                cancel.store(true, Ordering::SeqCst);
            });
            r.add_as(How::Link, None, &cancel)
        });
        assert_eq!(got, Err(AddError::Cancelled));
        assert!(!r.root.join("Qwen").exists());
        // There already, and still not listed.
        let r = rig("");
        r.add().unwrap();
        std::fs::write(r.dir.path().join("nolist"), "").unwrap();
        assert_eq!(r.add(), Err(AddError::NotListed));
        assert!(r.target().exists(), "what was there stays");
    }

    #[test]
    fn another_file_under_the_same_name_is_refused_and_the_same_file_is_there_already() {
        let r = rig("");
        std::fs::create_dir_all(r.target().parent().unwrap()).unwrap();
        for other in ["GGUF THE model", "shorter"] {
            std::fs::write(r.target(), other).unwrap();
            assert_eq!(r.add(), Err(AddError::NameTaken), "{other}");
            assert_eq!(std::fs::read_to_string(r.target()).unwrap(), other);
        }
        // A copy of it, as LM Studio's own download leaves it.
        std::fs::write(r.target(), "GGUF the model").unwrap();
        assert_eq!(r.add(), Ok(Added::AlreadyThere(KEY.into())));
        assert!(r.imports().is_empty() && r.log().is_empty());
        // A link whose download was removed is replaced.
        std::fs::remove_file(r.target()).unwrap();
        std::os::unix::fs::symlink("/nowhere/x.gguf", r.target()).unwrap();
        assert_eq!(r.add(), Ok(Added::Done(KEY.into())));
    }

    /// LM Studio then has one model with two versions, and renames it: both new names are kept here.
    #[test]
    fn a_second_version_of_a_model_is_found_and_every_new_name_is_told() {
        let r = rig("");
        let other = r.root.join(REPO).join("qwen2.5-0.5b-instruct-q2_k.gguf");
        std::fs::create_dir_all(other.parent().unwrap()).unwrap();
        std::fs::write(&other, "another").unwrap();
        assert_eq!(r.add(), Ok(Added::Done(format!("{KEY}@q4_k_m"))));
        // The first version's name is held back for the moment LM Studio renames it (it may answer
        // that name with any version), then goes on as renamed.
        assert_eq!(
            r.log(),
            [format!("hold {{{KEY:?}}}"), format!("held back {{{KEY:?}}}"), format!("release [\"{KEY}@q2_k\", \"{KEY}@q4_k_m\"]"), format!("renamed [(\"{KEY}\", \"{KEY}@q2_k\")]")]
        );
        assert!(other.exists());
        // The other way LM Studio lists them: each version by itself (headless 0.1.5, Linux run).
        let r = rig("touch \"$more/apart\"");
        std::fs::create_dir_all(other_of(&r).parent().unwrap()).unwrap();
        std::fs::write(other_of(&r), "another").unwrap();
        assert_eq!(r.add(), Ok(Added::Done(format!("{KEY}@q4_k_m"))));
        assert_eq!(r.log()[3], format!("renamed [(\"{KEY}\", \"{KEY}@q2_k\")]"));
    }

    /// A third version (17 Dec 2026): the model LM Studio lists with its versions already had its new
    /// name; telling the rename again erased every choice made for the first version.
    #[test]
    fn a_third_version_renames_nothing() {
        let r = rig("");
        for v in ["q2_k", "q8_0"] {
            let f = r.root.join(REPO).join(format!("qwen2.5-0.5b-instruct-{v}.gguf"));
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(&f, v).unwrap();
        }
        assert_eq!(r.add(), Ok(Added::Done(format!("{KEY}@q4_k_m"))));
        let log = r.log();
        assert!(log.iter().all(|l| !l.starts_with("renamed")), "{log:?}");
        assert_eq!(log.iter().find(|l| l.starts_with("release")).unwrap(), &format!("release [\"{KEY}@q4_k_m\"]"), "only the new one is new");
        // Each version by itself: nothing renamed either.
        let r = rig("touch \"$more/apart\"");
        for v in ["q2_k", "q8_0"] {
            std::fs::create_dir_all(r.root.join(REPO)).unwrap();
            std::fs::write(r.root.join(REPO).join(format!("qwen2.5-0.5b-instruct-{v}.gguf")), v).unwrap();
        }
        r.add().unwrap();
        assert!(r.log().iter().all(|l| !l.starts_with("renamed")), "{:?}", r.log());
    }

    /// The sharing process still offers a name LM Studio gave a model deleted a moment ago (17 Dec
    /// 2026): the new file under that name is new all the same.
    #[test]
    fn a_name_left_over_from_a_deleted_model_is_still_new() {
        let r = rig("");
        let told = Mutex::new(Vec::new());
        let i = Import { lms: &r.lms, root: &r.root, repo: REPO, file: &r.file, sha256: &r.sha, size: 14, how: How::Link };
        let hold = |_: &BTreeSet<String>, _: &BTreeSet<String>| Ok(BTreeSet::from([KEY.to_string()]));
        let release = |new: &[String], _: &[(String, String)]| {
            told.lock().unwrap().extend(new.to_vec());
            Ok(())
        };
        add(&i, &|_| None, &Keep { hold: &hold, release: &release }, &AtomicBool::new(false)).unwrap();
        assert_eq!(*told.lock().unwrap(), [KEY]);
    }

    /// LM Studio doesn't list its models after the import (17 Dec 2026): which names are new isn't
    /// known, so the hold isn't ended as if nothing had changed.
    #[test]
    fn no_listing_after_the_import_leaves_the_hold_on() {
        let r = rig("touch \"$more/silent_after\"");
        // `ls` answers once more (the import's own look), then no more.
        let once = "if [ -e \"$more/silent_after\" ]; then [ -e \"$more/once\" ] && exit 1; touch \"$more/once\"; fi";
        let script = std::fs::read_to_string(&r.lms).unwrap().replacen("[ -e \"$more/silent\" ] && exit 1", &format!("[ -e \"$more/silent\" ] && exit 1; {once}"), 1);
        std::fs::write(&r.lms, script).unwrap();
        assert_eq!(r.add(), Ok(Added::Held(KEY.into())));
        assert_eq!(r.log(), ["hold {}"], "no release");
        assert!(r.target().exists(), "the model is there");
    }
    fn other_of(r: &Rig) -> PathBuf {
        r.root.join(REPO).join("qwen2.5-0.5b-instruct-q2_k.gguf")
    }

    /// LM Studio comes with a model of its own, which starting its server would share with everyone
    /// under "Share everything" (Linux run 17 Dec 2026).
    #[test]
    fn a_model_the_app_never_saw_is_kept_here_with_the_new_one() {
        let mut r = rig("");
        let own = r.root.join("nomic-ai/nomic-embed/n.gguf");
        std::fs::create_dir_all(own.parent().unwrap()).unwrap();
        std::fs::write(own, "x").unwrap();
        r.unseen = vec!["nomic-embed".into()];
        r.add().unwrap();
        assert_eq!(r.log(), [r#"hold {"nomic-embed"}"#.to_string(), format!(r#"release ["nomic-embed", "{KEY}"]"#)]);
    }

    #[test]
    fn room_is_checked_for_a_copy_only() {
        let r = rig("");
        assert_eq!(r.add_as(How::Copy, Some(ROOM_LEFT), &AtomicBool::new(false)), Err(AddError::NoRoom { need: ROOM_LEFT + 14, free: ROOM_LEFT }));
        assert!(r.imports().is_empty() && r.log().is_empty());
        assert_eq!(r.add_as(How::Copy, Some(ROOM_LEFT + 14), &AtomicBool::new(false)), Ok(Added::Done(KEY.into())));
        assert_eq!(r.imports()[0][2], "--copy");
        assert!(!std::fs::symlink_metadata(r.target()).unwrap().is_symlink());
        assert!(rig("").add_as(How::Link, Some(0), &AtomicBool::new(false)).is_ok());
    }

    #[test]
    fn a_drive_without_hard_links_is_told_apart() {
        // On a plain file a second name works, and its fingerprint is kept for it.
        let mut r = rig("");
        let plain = r.dir.path().join(FILE);
        std::fs::copy(&r.file, &plain).unwrap();
        r.file = std::fs::canonicalize(&plain).unwrap();
        assert_eq!(r.add_as(How::HardLink, None, &AtomicBool::new(false)), Ok(Added::Done(KEY.into())));
        assert_eq!(weights::default_cache().unwrap().get(&weights::file_key(&r.target()).unwrap()).as_deref(), Some(r.sha.as_str()));
        // Where none can be made, `lms` stops with an error: it would have to be a copy.
        let r = rig("echo 'Error: EXDEV: cross-device link not permitted' >&2; exit 1");
        assert_eq!(r.add_as(How::HardLink, None, &AtomicBool::new(false)), Err(AddError::OnlyCopy));
        assert!(!r.root.join("Qwen").exists());
    }

    #[test]
    fn failures_in_its_own_words_and_names_that_are_not_names() {
        let r = rig("echo 'at x.js:1' >&2; echo 'EPERM: operation not permitted, symlink' >&2; exit 1");
        assert_eq!(r.add(), Err(AddError::Refused("EPERM: operation not permitted, symlink".into())));
        assert_eq!(r.log(), ["hold {}", "release []"]);
        std::fs::write(r.dir.path().join("silent"), "").unwrap();
        assert_eq!(r.add(), Err(AddError::NotAnswering));
        let mut r = rig("");
        let good = r.file.clone();
        for bad in ["model.bin", ".gguf", "-y", "relative.gguf"] {
            r.file = if bad == "relative.gguf" { bad.into() } else { good.with_file_name(bad) };
            assert_eq!(r.add(), Err(AddError::Name), "{bad}");
        }
        for repo in ["--copy/x", "../x", "a/b/c", "a b/c", "x"] {
            let i = Import { lms: &r.lms, root: &r.root, repo, file: &good, sha256: &r.sha, size: 14, how: How::Link };
            assert_eq!(target_of(&i), None, "{repo}");
        }
        // A name that looks like an option is the end of a whole path, never an argument by itself.
        let odd = good.with_file_name("--copy.gguf");
        std::fs::copy(&good, &odd).unwrap();
        r.file = odd.clone();
        assert!(r.add().is_ok());
        assert_eq!(r.imports()[0].last().map(String::as_str), odd.to_str());
        assert!(odd.exists());
    }

    /// The name can't be kept to this computer: the model goes again, and the hold ends only then.
    #[test]
    fn a_model_that_cannot_be_kept_here_is_taken_out_again() {
        let r = rig("");
        let log = Mutex::new(Vec::new());
        let i = Import { lms: &r.lms, root: &r.root, repo: REPO, file: &r.file, sha256: &r.sha, size: 14, how: How::Link };
        let release = |new: &[String], _: &[(String, String)]| {
            log.lock().unwrap().push((new.to_vec(), r.target().exists()));
            if new.is_empty() { Ok(()) } else { Err("locked".to_string()) }
        };
        assert_eq!(add(&i, &|_| None, &Keep { hold: &|_, _| Ok(Default::default()), release: &release }, &AtomicBool::new(false)), Err(AddError::NotKeptPrivate("locked".into())));
        assert_eq!(*log.lock().unwrap(), [(vec![KEY.to_string()], true), (vec![], false)]);
        // The hold itself fails: nothing is imported.
        let r = rig("");
        let i = Import { lms: &r.lms, root: &r.root, ..i };
        assert!(matches!(add(&i, &|_| None, &Keep { hold: &|_, _| Err("read".into()), release: &|_, _| panic!() }, &AtomicBool::new(false)), Err(AddError::NotKeptPrivate(_))));
        assert!(r.imports().is_empty());
    }

    #[test]
    fn on_this_system_a_file_is_linked() {
        assert_eq!(how_for(Path::new("/a/b.gguf"), Path::new("/c")), How::Link);
    }
}
