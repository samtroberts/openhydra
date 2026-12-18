// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The pure parts of the gateway's media routes (`POST /v1/images/generations`,
//! `POST /v1/audio/speech`, 18 Dec 2026):
//!
//! * [`kind_of_model`]: what kind of media a model makes, read from its name. The network doesn't
//!   say (a provider's record carries no kind), so this is the app's own rule (`kindOf` in
//!   `desktop/ui/app/s-create.js`, with `modelCat` from `desktop/ui/format.js`), kept equal to it by
//!   one table both test suites read (`media_kind_cases.json`).
//! * [`extract`]: the one picture or sound in a provider's reply. A media provider answers a chat
//!   request with a markdown link to an inline `data:` URL (`adapters/comfyui.rs`); only that, of a
//!   kind the app already shows, bounded in size, whose bytes are what the URL says they are, is
//!   taken. Anything else is an error, and never passed on.

use base64::Engine as _;

/// What a media model makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaKind {
    Image,
    Audio,
    Video,
}

impl MediaKind {
    /// The kind's word, as the app's Create tab and the route header write it.
    pub fn word(self) -> &'static str {
        match self {
            MediaKind::Image => "image",
            MediaKind::Audio => "audio",
            MediaKind::Video => "video",
        }
    }

    /// What a model of this kind makes, in a sentence ("makes pictures").
    pub fn makes(self) -> &'static str {
        match self {
            MediaKind::Image => "makes pictures",
            MediaKind::Audio => "makes sound",
            MediaKind::Video => "makes video",
        }
    }
}

/// The name the app shows for a model id: a file path (a GGUF file, or an absolute, home or drive
/// path) by its last part; any other id as it is (`displayModelName` in `desktop/ui/models.js`).
fn display_name(id: &str) -> &str {
    let lower = id.to_ascii_lowercase();
    let b = id.as_bytes();
    let drive = b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'/' || b[2] == b'\\');
    if lower.ends_with(".gguf") || id.starts_with('/') || id.starts_with('~') || drive {
        let last = id.rsplit(['/', '\\']).next().unwrap_or("");
        if !last.is_empty() {
            return last;
        }
    }
    id
}

/// Whether `word` appears in `s` with no ASCII letter just before it (`(^|[^a-z])word` in the app's
/// case-insensitive patterns) and, when `end` is set, none just after it either (`(?![a-z])` /
/// `($|[^a-z])`). `s` and `word` are lower case.
fn bounded(s: &str, word: &str, end: bool) -> bool {
    let b = s.as_bytes();
    let mut from = 0;
    while let Some(i) = s[from..].find(word).map(|i| i + from) {
        let j = i + word.len();
        let before = i == 0 || !b[i - 1].is_ascii_alphabetic();
        let after = !end || j == b.len() || !b[j].is_ascii_alphabetic();
        if before && after {
            return true;
        }
        from = i + 1;
    }
    false
}

/// `ace[-_ ]?step` in a lower-case name.
fn ace_step(s: &str) -> bool {
    ["acestep", "ace-step", "ace_step", "ace step"].iter().any(|w| s.contains(w))
}

/// What kind of media the model `id` makes, by its name, or `None` for a chat (or embeddings) model.
/// The app's rule exactly (`kindOf` in `desktop/ui/app/s-create.js`): a GGUF file is a chat model;
/// a name saying video (or `wan`, `t2v`) makes video; audio, music or ACE-Step makes sound; Flux,
/// SDXL, `sd`, a checkpoint file (`.safetensors`, `.ckpt`) or what the app's model list counts as an
/// image model (`modelCat`: `flux`, `sdxl`, Stable Diffusion or Cascade, or `image`, unless the name says code) makes
/// pictures. A guess from a name a peer chose: it routes requests to the right kind of model, it
/// doesn't vouch for one.
pub fn kind_of_model(id: &str) -> Option<MediaKind> {
    let n = display_name(id).to_ascii_lowercase();
    if n.ends_with(".gguf") {
        return None;
    }
    if n.contains("video") || bounded(&n, "wan", true) || bounded(&n, "t2v", true) {
        return Some(MediaKind::Video);
    }
    if n.contains("audio") || n.contains("music") || ace_step(&n) {
        return Some(MediaKind::Audio);
    }
    let image_rx = n.contains("flux") || n.contains("sdxl") || bounded(&n, "sd", true);
    let ckpt = n.ends_with(".safetensors") || n.ends_with(".ckpt");
    // "Stable Diffusion" and "Stable Cascade" make pictures; StableLM and StableBeluga are chat models
    // (18 Dec 2026: `stable` alone took them for image models).
    let stable_image = ["stable-diffusion", "stable_diffusion", "stable diffusion", "stablediffusion", "stable-cascade", "stable_cascade", "stable cascade", "stablecascade"].iter().any(|w| n.contains(w));
    let model_cat_image = !n.contains("code") && (stable_image || ["flux", "sdxl", "image"].iter().any(|w| n.contains(w)));
    (image_rx || ckpt || model_cat_image).then_some(MediaKind::Image)
}

/// The most media bytes one reply may carry, decoded: 48 MiB. A provider keeps at most 64 MiB of
/// reply text for all its streams together (`MAX_STREAM_BYTES` and `MAX_RESULT_BYTES` in
/// `provider.rs`), and base64 makes 3 bytes into 4 characters, so 48 MiB is the most media a whole
/// reply can hold.
pub const MAX_MEDIA_BYTES: usize = 48 * 1024 * 1024;

/// The most reply text a media route reads: [`MAX_MEDIA_BYTES`] as base64 (64 MiB), plus room for
/// the markdown around it. Past it the request fails rather than the gateway holding more.
pub const MAX_MEDIA_REPLY_CHARS: usize = MAX_MEDIA_BYTES / 3 * 4 + 1024;

/// The media types a reply may carry, by kind: the bitmaps and sounds the app already shows, and of
/// those only the ones the ComfyUI adapter makes (`mime_for` in `adapters/comfyui.rs`). Never SVG
/// (a picture that is a program) or any other type.
pub fn allowed(kind: MediaKind) -> &'static [&'static str] {
    match kind {
        MediaKind::Image => &["image/png", "image/jpeg", "image/webp", "image/gif"],
        MediaKind::Audio => &["audio/flac", "audio/wav", "audio/mpeg", "audio/ogg"],
        MediaKind::Video => &[],
    }
}

/// The one picture or sound taken from a reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Media {
    /// Its media type, one of [`allowed`].
    pub mime: &'static str,
    pub bytes: Vec<u8>,
    /// A picture's width and height, read from its own header.
    pub size: Option<(u32, u32)>,
}

impl Media {
    /// The format's short name, as OpenAI's `output_format` / `response_format` write it.
    pub fn format(&self) -> &'static str {
        format_of(self.mime)
    }

    /// Whether a sound is Opus (in an Ogg file).
    pub fn is_opus(&self) -> bool {
        self.mime == "audio/ogg" && self.bytes.len() >= 36 && self.bytes[28..36] == *b"OpusHead"
    }
}

/// The short name of an allowed media type (`png`, `mp3`, …).
pub fn format_of(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" => "jpeg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "audio/flac" => "flac",
        "audio/wav" => "wav",
        "audio/mpeg" => "mp3",
        "audio/ogg" => "ogg",
        _ => "",
    }
}

/// Why a reply held no usable media.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    /// No markdown media link at all (a chat answer, or nothing).
    None,
    /// More than one link, or text beside the one link.
    NotOne,
    /// A link to somewhere else instead of an inline `data:` URL.
    NotInline,
    /// Media of another kind (a sound for a picture request).
    WrongKind(String),
    /// A media type that isn't allowed (an SVG, or anything unknown).
    NotAllowed(String),
    /// More than [`MAX_MEDIA_BYTES`].
    TooLarge,
    /// The `data:` URL isn't base64 or isn't well formed.
    Malformed,
    /// The bytes aren't what the URL says they are.
    Mismatch(String),
}

impl MediaError {
    /// Why, in a sentence that follows "the provider's reply …".
    pub fn message(&self) -> String {
        match self {
            MediaError::None => "held no picture or sound".into(),
            MediaError::NotOne => "held more than the one picture or sound it should".into(),
            MediaError::NotInline => "pointed to a file elsewhere instead of carrying it (never fetched)".into(),
            MediaError::WrongKind(m) => format!("carried the wrong kind of media ({m})"),
            MediaError::NotAllowed(m) => format!("carried a kind of file this gateway doesn't pass on ({m})"),
            MediaError::TooLarge => format!("carried more than {} MiB", MAX_MEDIA_BYTES / (1024 * 1024)),
            MediaError::Malformed => "carried a malformed data URL".into(),
            MediaError::Mismatch(m) => format!("carried bytes that aren't the {m} it said"),
        }
    }
}

/// The one media item in `reply`, of kind `want`. The whole reply must be one markdown link
/// (`![label](data:…)` or `[label](data:…)`, as the ComfyUI adapter writes it, whitespace around it
/// allowed) to an inline `data:<type>;base64,<data>` URL of a type in [`allowed`], at most
/// [`MAX_MEDIA_BYTES`] decoded, whose bytes begin as that type's files do.
pub fn extract(reply: &str, want: MediaKind) -> Result<Media, MediaError> {
    let t = reply.trim();
    let links = t.matches("](").count();
    if links == 0 {
        return Err(MediaError::None);
    }
    if links > 1 {
        return Err(MediaError::NotOne);
    }
    let rest = t.strip_prefix('!').unwrap_or(t);
    let rest = rest.strip_prefix('[').ok_or(MediaError::NotOne)?;
    let close = rest.find("](").ok_or(MediaError::NotOne)?;
    let label = &rest[..close];
    if label.len() > 500 || label.contains('\n') {
        return Err(MediaError::NotOne);
    }
    let src = rest[close + 2..].strip_suffix(')').ok_or(MediaError::NotOne)?;
    if src.is_empty() || src.contains(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']')) {
        return Err(MediaError::NotOne);
    }
    decode_data_url(src, want, allowed(want))
}

/// The media types the app keeps from Create (`created.rs`): the ones a reply may carry
/// ([`allowed`]) and, for clips, the ones the ComfyUI adapter makes (`mime_for` in
/// `adapters/comfyui.rs`: MP4, WebM, Matroska). Never SVG or any other type.
pub fn kept_types(kind: MediaKind) -> &'static [&'static str] {
    match kind {
        MediaKind::Video => &["video/mp4", "video/webm", "video/x-matroska"],
        k => allowed(k),
    }
}

/// The kind a media type is of, when it is one [`kept_types`] lists.
pub fn kept_kind(mime: &str) -> Option<MediaKind> {
    [MediaKind::Image, MediaKind::Audio, MediaKind::Video].into_iter().find(|k| kept_types(*k).contains(&mime))
}

/// One inline `data:<type>;base64,<data>` URL of kind `want`, of a type in `types`, at most
/// [`MAX_MEDIA_BYTES`] decoded, whose bytes begin as that type's files do ([`bytes_are`]).
pub fn decode_data_url(src: &str, want: MediaKind, types: &'static [&'static str]) -> Result<Media, MediaError> {
    let Some(data) = src.get(..5).filter(|p| p.eq_ignore_ascii_case("data:")).map(|_| &src[5..]) else {
        return Err(MediaError::NotInline);
    };
    let (mime, payload) = data.split_once(";base64,").ok_or(MediaError::Malformed)?;
    let mime = mime.to_ascii_lowercase();
    let kind_word = mime.split('/').next().unwrap_or("");
    if kind_word != want.word() {
        return Err(if matches!(kind_word, "image" | "audio" | "video") { MediaError::WrongKind(mime) } else { MediaError::NotAllowed(mime) });
    }
    let Some(&mime) = types.iter().find(|a| **a == mime) else {
        return Err(MediaError::NotAllowed(mime));
    };
    if payload.len() > MAX_MEDIA_BYTES.div_ceil(3) * 4 {
        return Err(MediaError::TooLarge);
    }
    let bytes = base64::engine::general_purpose::STANDARD.decode(payload).map_err(|_| MediaError::Malformed)?;
    if bytes.len() > MAX_MEDIA_BYTES {
        return Err(MediaError::TooLarge);
    }
    let size = match want {
        MediaKind::Image => Some(image_size(mime, &bytes).ok_or_else(|| MediaError::Mismatch(mime.to_string()))?),
        _ => {
            if !bytes_are(mime, &bytes) {
                return Err(MediaError::Mismatch(mime.to_string()));
            }
            None
        }
    };
    Ok(Media { mime, bytes, size })
}

/// Whether `b` is what a `mime` file of [`kept_types`] is: a picture whose own header gives its
/// size, a sound or a clip that begins as its type's files do.
pub fn bytes_are(mime: &str, b: &[u8]) -> bool {
    match mime.split('/').next() {
        Some("image") => image_size(mime, b).is_some(),
        Some("audio") => sound_is(mime, b),
        Some("video") => clip_is(mime, b),
        _ => false,
    }
}

/// Whether `b` begins as a `mime` clip does: an MP4's `ftyp` box first; a WebM or Matroska file's
/// EBML header, with its document type (`webm`, `matroska`) in it.
fn clip_is(mime: &str, b: &[u8]) -> bool {
    let ebml = |doc: &[u8]| b.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) && b[..b.len().min(64)].windows(doc.len()).any(|w| w == doc);
    match mime {
        "video/mp4" => b.len() >= 12 && &b[4..8] == b"ftyp" && u32::from_be_bytes([b[0], b[1], b[2], b[3]]) >= 8,
        "video/webm" => ebml(b"webm"),
        "video/x-matroska" => ebml(b"matroska"),
        _ => false,
    }
}

/// The file extension a kept media type is saved with.
pub fn extension_of(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "image/jpeg" => "jpg",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        "video/x-matroska" => "mkv",
        m => Some(format_of(m)).filter(|f| !f.is_empty())?,
    })
}

fn be16(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from(u16::from_be_bytes(b.get(i..i + 2)?.try_into().ok()?)))
}

fn le16(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?)))
}

fn le24(b: &[u8], i: usize) -> Option<u32> {
    let s = b.get(i..i + 3)?;
    Some(u32::from(s[0]) | u32::from(s[1]) << 8 | u32::from(s[2]) << 16)
}

/// A picture's width and height from its own header, when its bytes are a `mime` file at all.
fn image_size(mime: &str, b: &[u8]) -> Option<(u32, u32)> {
    let size = match mime {
        "image/png" => {
            if !b.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) || b.get(12..16)? != b"IHDR" {
                return None;
            }
            let w = u32::from_be_bytes(b.get(16..20)?.try_into().ok()?);
            let h = u32::from_be_bytes(b.get(20..24)?.try_into().ok()?);
            (w, h)
        }
        "image/gif" => {
            if !(b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a")) {
                return None;
            }
            (le16(b, 6)?, le16(b, 8)?)
        }
        "image/webp" => {
            if b.len() < 30 || &b[0..4] != b"RIFF" || &b[8..12] != b"WEBP" {
                return None;
            }
            match &b[12..16] {
                b"VP8X" => (le24(b, 24)? + 1, le24(b, 27)? + 1),
                b"VP8L" => {
                    if b[20] != 0x2f {
                        return None;
                    }
                    let v = u32::from_le_bytes(b.get(21..25)?.try_into().ok()?);
                    ((v & 0x3fff) + 1, ((v >> 14) & 0x3fff) + 1)
                }
                b"VP8 " => {
                    if b.get(23..26)? != [0x9d, 0x01, 0x2a] {
                        return None;
                    }
                    (le16(b, 26)? & 0x3fff, le16(b, 28)? & 0x3fff)
                }
                _ => return None,
            }
        }
        "image/jpeg" => {
            if !b.starts_with(&[0xff, 0xd8]) {
                return None;
            }
            // Walk the segments to the frame header (SOF0–SOF15, not DHT, JPG or DAC).
            let mut i = 2;
            loop {
                if *b.get(i)? != 0xff {
                    return None;
                }
                let mut m = *b.get(i + 1)?;
                while m == 0xff {
                    i += 1;
                    m = *b.get(i + 1)?;
                }
                if (0xd0..=0xd9).contains(&m) || m == 0x01 {
                    i += 2;
                    continue;
                }
                let len = be16(b, i + 2)? as usize;
                if len < 2 {
                    return None;
                }
                if (0xc0..=0xcf).contains(&m) && !matches!(m, 0xc4 | 0xc8 | 0xcc) {
                    break (be16(b, i + 7)?, be16(b, i + 5)?);
                }
                i += 2 + len;
            }
        }
        _ => return None,
    };
    (size.0 > 0 && size.1 > 0).then_some(size)
}

/// Whether `b` begins as a `mime` sound file does.
fn sound_is(mime: &str, b: &[u8]) -> bool {
    match mime {
        "audio/flac" => b.starts_with(b"fLaC"),
        "audio/wav" => b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE",
        "audio/mpeg" => b.starts_with(b"ID3") || (b.len() >= 2 && b[0] == 0xff && b[1] & 0xe0 == 0xe0),
        "audio/ogg" => b.starts_with(b"OggS"),
        _ => false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The cases the app's page tests check `kindOf` against too
    /// (`desktop/ui-tests/media-kind.test.mjs`): one table, so the two rules can't drift apart.
    const CASES: &str = include_str!("media_kind_cases.json");

    #[test]
    fn the_kind_of_a_model_is_the_apps_rule() {
        let cases: Vec<(String, String)> = serde_json::from_str(CASES).unwrap();
        assert!(cases.len() >= 30);
        for (name, kind) in cases {
            assert_eq!(kind_of_model(&name).map(MediaKind::word).unwrap_or(""), kind, "{name}");
        }
    }

    /// A small real PNG header (IHDR of `w`×`h`) and a few bytes after it.
    pub(crate) fn png(w: u32, h: u32) -> Vec<u8> {
        let mut b = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13];
        b.extend_from_slice(b"IHDR");
        b.extend_from_slice(&w.to_be_bytes());
        b.extend_from_slice(&h.to_be_bytes());
        b.extend_from_slice(&[8, 6, 0, 0, 0, 0, 0, 0, 0]);
        b
    }

    pub(crate) fn link(mime: &str, bytes: &[u8]) -> String {
        format!("![openhydra_00001_.png](data:{mime};base64,{})", base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    #[test]
    fn a_v0_3_25_providers_picture_is_taken() {
        let m = extract(&link("image/png", &png(512, 512)), MediaKind::Image).unwrap();
        assert_eq!((m.mime, m.size, m.format()), ("image/png", Some((512, 512)), "png"));
        // An audio link as the adapter writes it (no `!`).
        let flac = [b"fLaC".as_slice(), &[0, 0, 0, 34]].concat();
        let reply = format!("[song.flac](data:audio/flac;base64,{})", base64::engine::general_purpose::STANDARD.encode(&flac));
        let m = extract(&format!("  {reply}\n"), MediaKind::Audio).unwrap();
        assert_eq!((m.mime, m.bytes, m.size), ("audio/flac", flac, None));
    }

    #[test]
    fn each_picture_format_gives_its_size() {
        let gif = [b"GIF89a".as_slice(), &[0x20, 0x03, 0x58, 0x02, 0, 0]].concat();
        assert_eq!(image_size("image/gif", &gif), Some((800, 600)));
        let mut vp8x = b"RIFF\0\0\0\0WEBPVP8X".to_vec();
        vp8x.extend_from_slice(&[10, 0, 0, 0, 0, 0, 0, 0, 0xff, 0x03, 0, 0xff, 0x01, 0]);
        assert_eq!(image_size("image/webp", &vp8x), Some((1024, 512)));
        // A JPEG with an APP0 segment, then a baseline frame header of 640×480.
        let jpeg = [
            &[0xff, 0xd8, 0xff, 0xe0, 0, 4, 0, 0][..],
            &[0xff, 0xc0, 0, 11, 8, 0x01, 0xe0, 0x02, 0x80, 1, 1, 0x11, 0][..],
        ]
        .concat();
        assert_eq!(image_size("image/jpeg", &jpeg), Some((640, 480)));
        assert_eq!(image_size("image/jpeg", &[0xff, 0xd8, 0x00, 0x01]), None, "not a segment");
        assert_eq!(image_size("image/png", &png(0, 10)), None, "an empty picture");
    }

    #[test]
    fn a_hostile_reply_is_refused() {
        let pic = png(64, 64);
        let one = link("image/png", &pic);
        for (reply, want) in [
            ("".to_string(), MediaError::None),
            ("Here is a llama.".to_string(), MediaError::None),
            (format!("{one}\n{one}"), MediaError::NotOne),
            (format!("Look: {one}"), MediaError::NotOne),
            ("![x](https://example.com/a.png)".to_string(), MediaError::NotInline),
            ("![x](file:///etc/passwd)".to_string(), MediaError::NotInline),
            (link("image/svg+xml", b"<svg onload=alert(1)>"), MediaError::NotAllowed("image/svg+xml".into())),
            (link("text/html", b"<b>"), MediaError::NotAllowed("text/html".into())),
            (link("audio/flac", b"fLaC...."), MediaError::WrongKind("audio/flac".into())),
            ("![x](data:image/png;base64,***)".to_string(), MediaError::Malformed),
            ("![x](data:image/png,raw)".to_string(), MediaError::Malformed),
            (link("image/png", b"GIF89a not a png at all"), MediaError::Mismatch("image/png".into())),
        ] {
            assert_eq!(extract(&reply, MediaKind::Image), Err(want), "{}", &reply[..reply.len().min(60)]);
        }
        // Oversized: refused before decoding (the text alone says so).
        let big = format!("![x](data:image/png;base64,{})", "A".repeat(MAX_MEDIA_BYTES / 3 * 4 + 4));
        assert_eq!(extract(&big, MediaKind::Image), Err(MediaError::TooLarge));
        // A sound for a picture and the other way round.
        assert!(matches!(extract(&one, MediaKind::Audio), Err(MediaError::WrongKind(_))));
        assert_eq!(extract(&link("audio/mpeg", b"not an mp3"), MediaKind::Audio), Err(MediaError::Mismatch("audio/mpeg".into())));
        assert_eq!(extract(&link("audio/x-aiff", b"FORM"), MediaKind::Audio), Err(MediaError::NotAllowed("audio/x-aiff".into())));
    }

    /// Clips are kept from Create (`created.rs`) by their bytes; the gateway's media routes still pass
    /// no clip on.
    #[test]
    fn a_clip_is_its_bytes_and_the_gateway_still_passes_none() {
        let mp4 = [&[0, 0, 0, 0x18][..], b"ftypisom", &[0; 12]].concat();
        let mkv = [&[0x1a, 0x45, 0xdf, 0xa3, 0xa3, 0x42, 0x82, 0x88][..], b"matroska"].concat();
        assert!(bytes_are("video/mp4", &mp4) && bytes_are("video/x-matroska", &mkv));
        assert!(!bytes_are("video/webm", &mkv) && !bytes_are("video/mp4", b"\0\0\0\x18ftyp") && !bytes_are("video/mp4", &mkv));
        assert!(!bytes_are("video/quicktime", &mp4) && !bytes_are("image/svg+xml", b"<svg/>"));
        assert_eq!(kept_kind("video/webm"), Some(MediaKind::Video));
        assert_eq!(kept_kind("image/svg+xml"), None);
        assert_eq!((extension_of("image/jpeg"), extension_of("audio/mpeg"), extension_of("video/x-matroska"), extension_of("text/html")), (Some("jpg"), Some("mp3"), Some("mkv"), None));
        assert_eq!(extract(&link("video/mp4", &mp4), MediaKind::Video), Err(MediaError::NotAllowed("video/mp4".into())));
        assert_eq!(decode_data_url(link("video/mp4", &mp4).trim_start_matches("![openhydra_00001_.png](").trim_end_matches(')'), MediaKind::Video, kept_types(MediaKind::Video)).unwrap().bytes, mp4);
    }

    #[test]
    fn the_caps_are_what_a_provider_can_send() {
        assert_eq!(MAX_MEDIA_BYTES / 3 * 4, 64 * 1024 * 1024, "48 MiB of media is 64 MiB of base64");
        assert!(MAX_MEDIA_REPLY_CHARS < 128 * 1024 * 1024, "within what a buffered chat reply may hold");
    }
}
