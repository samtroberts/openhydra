// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! **Create keeps what you make** (18 Dec 2026): the pictures, sounds and clips made in Create, kept
//! on this computer only, in a folder of the app's own data folder (`~/.openhydra/created`): one file
//! for each, named by its id and its type, and `index.json` with what each one is (its prompt, its
//! model, when it was made). Nothing here is sent anywhere.
//!
//! * Only the types the app shows, checked by their bytes ([`media::decode_data_url`] with
//!   [`media::kept_types`]), at most [`MAX_ITEM_BYTES`] each, [`MAX_TOTAL_BYTES`] and [`MAX_ITEMS`]
//!   in all. A save past a limit is refused with words that say how to make room.
//! * Ids are made here and checked on every call; the page never names a path. A file's name is its
//!   id and its checked type's extension.
//! * A broken index or a missing file never fails the list: the index is written again without what
//!   is gone (an unreadable index is kept beside it as `index.json.broken`, and the files it named
//!   are taken back in without their prompts). Saves, deletes and lists take one lock, so two saves
//!   at once both land.
//! * Nothing is deleted except by [`Store::delete`] and [`Store::clear`].

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::media::{self, MediaError, MediaKind};

/// The most one result may be: what one reply can carry ([`media::MAX_MEDIA_BYTES`], 48 MiB), so
/// anything Create shows can be kept.
pub const MAX_ITEM_BYTES: usize = media::MAX_MEDIA_BYTES;
/// The most kept in all: 2 GB (about a thousand pictures, or forty of the largest clips), so a folder
/// nobody looks at can't fill a disk.
pub const MAX_TOTAL_BYTES: u64 = 2_000_000_000;
/// The most results kept, so the index stays small (at most about 12 MB).
pub const MAX_ITEMS: usize = 5_000;
/// The most characters of a prompt and of a model's name kept.
pub const MAX_PROMPT_CHARS: usize = 2_000;
pub const MAX_MODEL_CHARS: usize = 256;
/// The largest index read.
const MAX_INDEX_BYTES: u64 = 32 * 1024 * 1024;
const INDEX: &str = "index.json";
const BROKEN: &str = "index.json.broken";

/// One kept result, as the page gets it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Item {
    pub id: String,
    /// `image`, `audio` or `video`.
    pub kind: String,
    pub bytes: u64,
    /// When it was kept, in milliseconds since 1970.
    pub at_ms: u64,
    pub prompt: String,
    pub model: String,
    /// Its media type, one of [`media::kept_types`].
    pub mime: String,
}

/// What is kept (`created_list`): newest first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Listing {
    pub items: Vec<Item>,
    pub bytes_total: u64,
    /// The folder they are in.
    pub folder: String,
}

/// An id made here: 12 hex digits of the time it was kept, 8 random ones.
pub fn id_ok(id: &str) -> bool {
    id.len() == 20 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn kind_of(word: &str) -> Option<MediaKind> {
    match word {
        "image" => Some(MediaKind::Image),
        "audio" => Some(MediaKind::Audio),
        "video" => Some(MediaKind::Video),
        _ => None,
    }
}

fn thing(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Image => "picture",
        MediaKind::Audio => "sound",
        MediaKind::Video => "clip",
    }
}

/// Why a result wasn't kept, in words for the page.
fn refusal(kind: MediaKind, e: &MediaError) -> String {
    match e {
        MediaError::TooLarge => format!("This {} is larger than 48 MiB, the most a result can be, so it wasn't kept.", thing(kind)),
        _ => format!("This isn't a {} of a kind OpenHydra keeps, so it wasn't kept.", thing(kind)),
    }
}

const MAKE_ROOM: &str = "To keep new ones, delete some in Create, or all of them in Settings › Privacy and data.";
pub const GONE: &str = "This result is no longer kept.";
pub const NOT_ONE: &str = "That isn't a result OpenHydra kept.";

/// The kept results in `dir`.
pub struct Store {
    dir: PathBuf,
    lock: Mutex<()>,
}

impl Store {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir, lock: Mutex::new(()) }
    }

    pub fn folder(&self) -> &Path {
        &self.dir
    }

    /// The folder, made when it isn't there yet (this user's only).
    pub fn make_folder(&self) -> std::io::Result<()> {
        let mut b = std::fs::DirBuilder::new();
        b.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            b.mode(0o700);
        }
        b.create(&self.dir)
    }

    fn file(&self, it: &Item) -> Option<PathBuf> {
        Some(self.dir.join(format!("{}.{}", it.id, media::extension_of(&it.mime)?)))
    }

    /// A regular file's size (never a link's).
    fn size_of(p: &Path) -> Option<u64> {
        std::fs::symlink_metadata(p).ok().filter(|m| m.file_type().is_file()).map(|m| m.len())
    }

    /// Whether an entry of the index is one: a valid id, a kept type of its kind, and its file there
    /// with its size.
    fn entry_ok(&self, it: &Item) -> bool {
        id_ok(&it.id)
            && media::kept_kind(&it.mime).is_some_and(|k| k.word() == it.kind)
            && it.bytes <= MAX_ITEM_BYTES as u64
            && it.prompt.chars().count() <= MAX_PROMPT_CHARS
            && it.model.chars().count() <= MAX_MODEL_CHARS
            && self.file(it).and_then(|f| Self::size_of(&f)) == Some(it.bytes)
    }

    /// The index as it should be, and whether it had to be repaired. Call with the lock held.
    fn load(&self) -> (Vec<Item>, bool) {
        let path = self.dir.join(INDEX);
        let mut changed = false;
        let raw: Option<Vec<Value>> = match std::fs::metadata(&path) {
            Err(_) => Some(Vec::new()),
            Ok(m) if m.len() > MAX_INDEX_BYTES => None,
            Ok(_) => std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v.get("items")?.as_array().cloned()),
        };
        let raw = raw.unwrap_or_else(|| {
            // Unreadable: kept beside it as it was, and the files it named taken back in below.
            let _ = std::fs::copy(&path, self.dir.join(BROKEN));
            changed = true;
            Vec::new()
        });
        let mut items: Vec<Item> = Vec::new();
        for v in raw {
            match serde_json::from_value::<Item>(v) {
                Ok(it) if self.entry_ok(&it) && !items.iter().any(|x| x.id == it.id) => items.push(it),
                _ => changed = true,
            }
        }
        // Files of this folder no entry names (a save cut short, or an index that was lost).
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let Some((id, ext)) = name.split_once('.') else { continue };
                if !id_ok(id) || items.iter().any(|x| x.id == id) || items.len() >= MAX_ITEMS {
                    continue;
                }
                if let Some(it) = self.adopt(id, ext) {
                    items.push(it);
                    changed = true;
                }
            }
        }
        items.sort_by(|a, b| b.at_ms.cmp(&a.at_ms).then_with(|| b.id.cmp(&a.id)));
        (items, changed)
    }

    /// A file of this folder named `<id>.<ext>` that no entry names, when its bytes are its type:
    /// taken back in without a prompt or a model.
    fn adopt(&self, id: &str, ext: &str) -> Option<Item> {
        let mime = [MediaKind::Image, MediaKind::Audio, MediaKind::Video].iter().flat_map(|k| media::kept_types(*k)).find(|m| media::extension_of(m) == Some(ext))?;
        let path = self.dir.join(format!("{id}.{ext}"));
        let size = Self::size_of(&path).filter(|s| *s <= MAX_ITEM_BYTES as u64)?;
        let bytes = std::fs::read(&path).ok().filter(|b| b.len() as u64 == size)?;
        if !media::bytes_are(mime, &bytes) {
            return None;
        }
        Some(Item {
            id: id.to_string(),
            kind: media::kept_kind(mime)?.word().to_string(),
            bytes: size,
            at_ms: u64::from_str_radix(&id[..12], 16).unwrap_or(0),
            prompt: String::new(),
            model: String::new(),
            mime: mime.to_string(),
        })
    }

    fn store(&self, items: &[Item]) -> Result<(), String> {
        self.make_folder().map_err(|e| format!("It couldn't be saved on this computer: {e}."))?;
        let json = serde_json::to_vec_pretty(&serde_json::json!({ "version": 1, "items": items })).map_err(|e| e.to_string())?;
        crate::file_access::write_private(&self.dir.join(INDEX), &json).map_err(|e| format!("It couldn't be saved on this computer: {e}."))
    }

    fn guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What is kept, newest first. Repairs the index when it has to.
    pub fn list(&self) -> Listing {
        let _g = self.guard();
        let (items, changed) = self.load();
        if changed {
            let _ = self.store(&items);
        }
        let bytes_total = items.iter().map(|i| i.bytes).sum();
        Listing { items, bytes_total, folder: self.dir.display().to_string() }
    }

    /// Keep `data_url`, a `kind` result made from `prompt` with `model`, at `now_ms`.
    pub fn save(&self, kind: &str, data_url: &str, prompt: &str, model: &str, now_ms: u64) -> Result<Item, String> {
        let k = kind_of(kind).ok_or("Only pictures, sound and clips are kept.")?;
        let m = media::decode_data_url(data_url.trim(), k, media::kept_types(k)).map_err(|e| refusal(k, &e))?;
        let ext = media::extension_of(m.mime).ok_or_else(|| refusal(k, &MediaError::NotAllowed(m.mime.into())))?;
        let _g = self.guard();
        let (mut items, _) = self.load();
        if items.len() >= MAX_ITEMS {
            return Err(format!("You have 5,000 kept results, the most OpenHydra keeps, so this one wasn't kept. {MAKE_ROOM}"));
        }
        let total: u64 = items.iter().map(|i| i.bytes).sum();
        if total + m.bytes.len() as u64 > MAX_TOTAL_BYTES {
            return Err(format!("Your kept results have reached 2 GB, the most OpenHydra keeps, so this one wasn't kept. {MAKE_ROOM}"));
        }
        let id = loop {
            let id = format!("{:012x}{:08x}", now_ms & 0xffff_ffff_ffff, rand::random::<u32>());
            if !items.iter().any(|i| i.id == id) && !self.dir.join(format!("{id}.{ext}")).exists() {
                break id;
            }
        };
        let it = Item {
            id,
            kind: k.word().into(),
            bytes: m.bytes.len() as u64,
            at_ms: now_ms,
            prompt: crate::web_search::clean(prompt, MAX_PROMPT_CHARS),
            model: crate::web_search::clean(model, MAX_MODEL_CHARS),
            mime: m.mime.into(),
        };
        self.make_folder().map_err(|e| format!("It couldn't be saved on this computer: {e}."))?;
        let file = self.dir.join(format!("{}.{ext}", it.id));
        crate::file_access::write_private(&file, &m.bytes).map_err(|e| format!("It couldn't be saved on this computer: {e}."))?;
        items.insert(0, it.clone());
        if let Err(e) = self.store(&items) {
            let _ = std::fs::remove_file(&file);
            return Err(e);
        }
        Ok(it)
    }

    /// The bytes of the kept result `id`, and its media type.
    pub fn read(&self, id: &str) -> Result<(Vec<u8>, String), String> {
        if !id_ok(id) {
            return Err(NOT_ONE.into());
        }
        let _g = self.guard();
        let (items, _) = self.load();
        let it = items.iter().find(|i| i.id == id).ok_or(GONE)?;
        let b = std::fs::read(self.file(it).ok_or(GONE)?).map_err(|_| GONE.to_string())?;
        (b.len() as u64 == it.bytes).then(|| (b, it.mime.clone())).ok_or_else(|| GONE.to_string())
    }

    /// Delete the kept result `id`. Whether it was kept.
    pub fn delete(&self, id: &str) -> Result<bool, String> {
        if !id_ok(id) {
            return Err(NOT_ONE.into());
        }
        let _g = self.guard();
        let (mut items, changed) = self.load();
        let Some(at) = items.iter().position(|i| i.id == id) else {
            if changed {
                let _ = self.store(&items);
            }
            return Ok(false);
        };
        let it = items.remove(at);
        if let Some(f) = self.file(&it) {
            match std::fs::remove_file(&f) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("It couldn't be deleted: {e}.")),
            }
        }
        self.store(&items)?;
        Ok(true)
    }

    /// Delete every kept result. How many there were.
    pub fn clear(&self) -> Result<usize, String> {
        let _g = self.guard();
        let (items, _) = self.load();
        let mut left: Vec<Item> = Vec::new();
        for it in &items {
            if let Some(f) = self.file(it) {
                if std::fs::remove_file(&f).is_err() && f.exists() {
                    left.push(it.clone());
                }
            }
        }
        if !items.is_empty() || !left.is_empty() {
            self.store(&left)?;
        }
        if !left.is_empty() {
            return Err(format!("{} of them couldn't be deleted.", left.len()));
        }
        Ok(items.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn url(mime: &str, b: &[u8]) -> String {
        format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(b))
    }
    fn png() -> Vec<u8> {
        crate::media::tests::png(8, 8)
    }
    fn mp4() -> Vec<u8> {
        [&[0, 0, 0, 0x18][..], b"ftypisom", &[0; 12]].concat()
    }
    fn store() -> (tempfile::TempDir, Store) {
        let t = tempfile::tempdir().unwrap();
        let s = Store::new(t.path().join("created"));
        (t, s)
    }

    #[test]
    fn a_result_is_kept_listed_read_and_deleted() {
        let (_t, s) = store();
        assert_eq!(s.list(), Listing { items: vec![], bytes_total: 0, folder: s.folder().display().to_string() }, "nothing yet, no folder made");
        assert!(!s.folder().exists());
        let a = s.save("image", &url("image/png", &png()), "a\u{202E} kiln\n poster", "flux-dev", 1_700_000_000_000).unwrap();
        let b = s.save("video", &url("video/mp4", &mp4()), "clay", "wan-2.1", 1_700_000_000_500).unwrap();
        assert_eq!((a.kind.as_str(), a.mime.as_str(), a.prompt.as_str(), a.bytes), ("image", "image/png", "a kiln poster", png().len() as u64));
        assert!(id_ok(&a.id) && a.id.starts_with(&format!("{:012x}", 1_700_000_000_000u64)));
        assert!(s.folder().join(format!("{}.png", a.id)).is_file() && s.folder().join(format!("{}.mp4", b.id)).is_file());
        let l = s.list();
        assert_eq!(l.items, vec![b.clone(), a.clone()], "newest first");
        assert_eq!(l.bytes_total, a.bytes + b.bytes);
        assert_eq!(s.read(&a.id).unwrap(), (png(), "image/png".to_string()));
        assert_eq!(s.delete(&a.id), Ok(true));
        assert_eq!(s.delete(&a.id), Ok(false));
        assert_eq!(s.read(&a.id), Err(GONE.into()));
        assert!(!s.folder().join(format!("{}.png", a.id)).exists());
        assert_eq!(s.list().items, vec![b]);
        assert_eq!(s.clear(), Ok(1));
        assert_eq!(s.list().items, vec![]);
        assert_eq!(s.clear(), Ok(0));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(s.folder()).unwrap().permissions().mode() & 0o077, 0, "this user's only");
        }
    }

    /// Only the app's picture, sound and clip types, whose bytes are what the type says, within the size.
    #[test]
    fn only_media_of_its_kind_whose_bytes_are_the_type_is_kept() {
        let (_t, s) = store();
        let flac = [b"fLaC".as_slice(), &[0, 0, 0, 34]].concat();
        let webm = [&[0x1a, 0x45, 0xdf, 0xa3, 0x9f, 0x42, 0x82, 0x84][..], b"webm", &[0; 8]].concat();
        for (kind, mime, bytes) in [("audio", "audio/flac", flac.clone()), ("video", "video/webm", webm.clone()), ("image", "image/png", png())] {
            assert!(s.save(kind, &url(mime, &bytes), "p", "m", 1).is_ok(), "{mime}");
        }
        let refused = |kind: &str, u: &str| s.save(kind, u, "p", "m", 1).unwrap_err();
        let not = "This isn't a picture of a kind OpenHydra keeps, so it wasn't kept.";
        for u in [url("image/svg+xml", b"<svg onload=alert(1)>"), url("text/html", b"<b>"), url("image/png", b"GIF89a.."), url("audio/flac", &flac), "https://x/a.png".into(), "data:image/png,raw".into()] {
            assert_eq!(refused("image", &u), not, "{}", &u[..u.len().min(40)]);
        }
        assert_eq!(refused("video", &url("video/webm", &[&webm[..8], b"matroska"].concat())), "This isn't a clip of a kind OpenHydra keeps, so it wasn't kept.", "a Matroska file called WebM");
        assert_eq!(refused("video", &url("video/mp4", b"not a clip at all")), "This isn't a clip of a kind OpenHydra keeps, so it wasn't kept.");
        assert_eq!(refused("text", &url("image/png", &png())), "Only pictures, sound and clips are kept.");
        let big = format!("data:image/png;base64,{}", "A".repeat(MAX_ITEM_BYTES / 3 * 4 + 4));
        assert_eq!(refused("image", &big), "This picture is larger than 48 MiB, the most a result can be, so it wasn't kept.");
        assert_eq!(s.list().items.len(), 3, "nothing refused was kept");
    }

    /// The page never names a path: ids are this module's, checked on every call.
    #[test]
    fn an_id_is_checked_on_every_call() {
        let (_t, s) = store();
        // A time whose hex has letters, so the id in capitals is another id.
        let a = s.save("image", &url("image/png", &png()), "p", "m", 0xabc).unwrap();
        std::fs::write(s.folder().join("secret.txt"), b"x").unwrap();
        for bad in ["../secret", "secret.txt", "", "/etc/passwd", &a.id.to_uppercase(), &format!("{}.png", a.id), &a.id[..19]] {
            assert_eq!(s.read(bad), Err(NOT_ONE.into()), "{bad}");
            assert_eq!(s.delete(bad), Err(NOT_ONE.into()), "{bad}");
        }
        assert_eq!(s.read("00000000000000000000"), Err(GONE.into()));
        assert!(s.folder().join("secret.txt").exists() && s.list().items.len() == 1);
    }

    #[test]
    fn a_broken_index_or_a_missing_file_never_fails_the_list() {
        let (_t, s) = store();
        let a = s.save("image", &url("image/png", &png()), "one", "m", 1_000).unwrap();
        let b = s.save("image", &url("image/png", &png()), "two", "m", 2_000).unwrap();
        // A missing file: left out, the index written again without it.
        std::fs::remove_file(s.folder().join(format!("{}.png", a.id))).unwrap();
        assert_eq!(s.list().items, vec![b.clone()]);
        assert!(!std::fs::read_to_string(s.folder().join(INDEX)).unwrap().contains(&a.id));
        // An unreadable index: kept beside it; its files are taken back in, without their prompts.
        std::fs::write(s.folder().join(INDEX), b"{not json").unwrap();
        let l = s.list();
        assert_eq!(l.items.iter().map(|i| (i.id.as_str(), i.prompt.as_str(), i.at_ms)).collect::<Vec<_>>(), [(b.id.as_str(), "", 2_000)]);
        assert_eq!(std::fs::read(s.folder().join(BROKEN)).unwrap(), b"{not json");
        // Entries that aren't one are dropped: a path for an id, a type that isn't kept, a wrong kind.
        let bad = serde_json::json!({"version":1,"items":[
            {"id":"../../etc/passwd","kind":"image","bytes":1,"at_ms":1,"prompt":"","model":"","mime":"image/png"},
            {"id":b.id,"kind":"audio","bytes":b.bytes,"at_ms":1,"prompt":"x","model":"","mime":"image/png"},
            {"id":"0000000000000000000a","kind":"image","bytes":3,"at_ms":1,"prompt":"","model":"","mime":"image/svg+xml"},
            7
        ]});
        std::fs::write(s.folder().join(INDEX), bad.to_string()).unwrap();
        assert_eq!(s.list().items.iter().map(|i| (i.id.clone(), i.kind.clone())).collect::<Vec<_>>(), [(b.id.clone(), "image".to_string())], "taken back in as what its bytes are");
        // A file that isn't its type, or isn't named by an id, is never listed, and never deleted.
        std::fs::write(s.folder().join("0000000000000000000b.png"), b"not a png").unwrap();
        std::fs::write(s.folder().join("holiday.png"), png()).unwrap();
        assert_eq!(s.list().items.len(), 1);
        assert_eq!(s.clear(), Ok(1));
        assert!(s.folder().join("0000000000000000000b.png").exists() && s.folder().join("holiday.png").exists());
    }

    #[test]
    fn a_save_cut_short_is_taken_back_in() {
        let (_t, s) = store();
        s.make_folder().unwrap();
        std::fs::write(s.folder().join("0000018bcfe56800abcdef01.png"), png()).unwrap();
        std::fs::write(s.folder().join("018bcfe56800abcdef01.png"), png()).unwrap();
        let l = s.list();
        assert_eq!(l.items.iter().map(|i| (i.id.as_str(), i.at_ms, i.mime.as_str())).collect::<Vec<_>>(), [("018bcfe56800abcdef01", 0x018bcfe56800, "image/png")], "only a name that is an id");
    }

    #[test]
    fn two_saves_at_once_both_land() {
        let (_t, s) = store();
        let s = std::sync::Arc::new(s);
        let hs: Vec<_> = (0..8)
            .map(|i| {
                let s = std::sync::Arc::clone(&s);
                std::thread::spawn(move || s.save("image", &url("image/png", &png()), &format!("p{i}"), "m", 42).unwrap())
            })
            .collect();
        let saved: Vec<Item> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        let l = s.list();
        assert_eq!(l.items.len(), 8);
        // Each with its prompt: none was lost from the index (and only taken back in from its file).
        assert!(saved.iter().all(|it| l.items.contains(it)), "{:?}", l.items.iter().map(|i| &i.prompt).collect::<Vec<_>>());
    }

    #[test]
    fn the_most_results_kept_is_a_limit_too() {
        let (_t, s) = store();
        s.make_folder().unwrap();
        let b = png();
        let items: Vec<Item> = (0..MAX_ITEMS as u64 - 1)
            .map(|n| {
                let id = format!("{:012x}{:08x}", n, n);
                std::fs::write(s.folder().join(format!("{id}.png")), &b).unwrap();
                Item { id, kind: "image".into(), bytes: b.len() as u64, at_ms: n, prompt: String::new(), model: String::new(), mime: "image/png".into() }
            })
            .collect();
        s.store(&items).unwrap();
        assert!(s.save("image", &url("image/png", &b), "p", "m", 1 << 40).is_ok(), "the last one fits");
        let e = s.save("image", &url("image/png", &b), "p", "m", 1 << 40).unwrap_err();
        assert!(e.starts_with("You have 5,000 kept results") && e.ends_with("Settings › Privacy and data."), "{e}");
        assert_eq!(s.list().items.len(), MAX_ITEMS);
    }

    /// When the folder is full, a save is refused with words that say how to make room; nothing is
    /// deleted to make it.
    #[test]
    fn a_full_folder_refuses_a_save_and_deletes_nothing() {
        let (_t, s) = store();
        s.make_folder().unwrap();
        // 39 of the largest clips and one more that leaves 5 bytes free (sparse files: no disk used).
        let mut items = Vec::new();
        let last = MAX_TOTAL_BYTES - 39 * MAX_ITEM_BYTES as u64 - 5;
        for n in 0..40u64 {
            let id = format!("{:012x}{:08x}", n, n);
            let size = if n == 39 { last } else { MAX_ITEM_BYTES as u64 };
            std::fs::File::create(s.folder().join(format!("{id}.mp4"))).unwrap().set_len(size).unwrap();
            items.push(Item { id, kind: "video".into(), bytes: size, at_ms: n, prompt: String::new(), model: String::new(), mime: "video/mp4".into() });
        }
        assert!(last <= MAX_ITEM_BYTES as u64);
        s.store(&items).unwrap();
        assert_eq!((s.list().items.len(), s.list().bytes_total), (40, MAX_TOTAL_BYTES - 5));
        let e = s.save("image", &url("image/png", &png()), "p", "m", 99).unwrap_err();
        assert!(e.starts_with("Your kept results have reached 2 GB") && e.contains("delete some in Create, or all of them in Settings › Privacy and data"), "{e}");
        assert_eq!(s.list().items.len(), 40, "nothing deleted to make room");
        // Room made by deleting one: kept again.
        s.delete(&items[0].id).unwrap();
        assert!(s.save("image", &url("image/png", &png()), "p", "m", 99).is_ok());
    }
}
