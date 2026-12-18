//! A model's **source link**: where its files were published, as a short fixed form
//! (design: `docs/plans-2026-12-09/model-source-link-design.md` §2).
//!
//! `<kind>:<name>@<revision>` with three kinds this build reads:
//!
//! | kind        | meaning                                              | example                                   |
//! |-------------|------------------------------------------------------|-------------------------------------------|
//! | `hf`        | a Hugging Face model repository                      | `hf:unsloth/gemma-3-4b-it-GGUF@main`      |
//! | `ollama`    | the Ollama library (registry.ollama.ai)              | `ollama:library/qwen2.5@0.5b`             |
//! | `hf-ollama` | a Hugging Face repo pulled through Ollama (`hf.co/…`) | `hf-ollama:unsloth/gemma-3-4b-it-GGUF@Q4_K_M` |
//!
//! The host is implied by the kind and never written, so no free web address can travel.
//!
//! Two checks, on purpose:
//! * [`is_well_formed`] is the **generic** grammar a signed card or a network record must meet. It
//!   accepts any kind matching `[a-z][a-z0-9-]{0,15}`, so a card or record naming a future kind (a
//!   new hub) still verifies on this build (decision S2: no second format change).
//! * [`parse`] is the **reader**: it returns a link only for a kind this build knows and a strictly
//!   valid name and revision. Anything else reads as "no link" (it is ignored, never an error).
//!
//! A link is a statement by whoever signed it, never trust: nothing that decides trust, routing,
//! credit or scoring may read it (decision S14).

/// The longest link, all of it.
pub const MAX_LINK_BYTES: usize = 256;
/// The longest part after `<kind>:`.
pub const MAX_REST_BYTES: usize = 240;
/// The longest kind.
pub const MAX_KIND_BYTES: usize = 16;
/// The prefix a link carries inside a provider record's `runtime_model_id` (decision S4).
pub const RECORD_PREFIX: &str = "source:";

/// The kinds this build reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    /// A Hugging Face model repository (`huggingface.co`).
    Hf,
    /// The Ollama library (`registry.ollama.ai`).
    Ollama,
    /// A Hugging Face repository pulled through Ollama (`hf.co/<org>/<repo>:<tag>`).
    HfOllama,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::Hf => "hf",
            SourceKind::Ollama => "ollama",
            SourceKind::HfOllama => "hf-ollama",
        }
    }

    fn from_str(s: &str) -> Option<Self> {
        match s {
            "hf" => Some(SourceKind::Hf),
            "ollama" => Some(SourceKind::Ollama),
            "hf-ollama" => Some(SourceKind::HfOllama),
            _ => None,
        }
    }
}

/// A link this build understands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceLink {
    pub kind: SourceKind,
    /// `org/repo` (`hf`, `hf-ollama`) or `namespace/model` (`ollama`, `library` written out).
    pub name: String,
    /// A 40-hex commit or a branch (`hf`), or a tag (`ollama`, `hf-ollama`).
    pub revision: String,
}

/// One part of a Hugging Face repo id: starts alphanumeric, `[A-Za-z0-9._-]`, at most 96, no `..`,
/// no `--` (the same rule as the weights check's).
fn hf_part_ok(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 96
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        && !s.contains("..")
        && !s.contains("--")
}

/// One part of an Ollama name (namespace, model or tag): starts alphanumeric, `[A-Za-z0-9._-]`, at
/// most 128, no `..`.
fn ollama_part_ok(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 128
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        && !s.contains("..")
}

fn is_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A revision: a 40-hex commit, or a branch or tag name.
fn revision_ok(s: &str) -> bool {
    is_hex40(s) || ollama_part_ok(s)
}

fn kind_ok(k: &str) -> bool {
    let b = k.as_bytes();
    !b.is_empty()
        && b.len() <= MAX_KIND_BYTES
        && b[0].is_ascii_lowercase()
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// The generic grammar every signed link must meet (card `source`, a record's `source:` value):
/// `[a-z][a-z0-9-]{0,15}` `:` then 1 to [`MAX_REST_BYTES`] bytes of `[A-Za-z0-9._-/@:]`, and at most
/// [`MAX_LINK_BYTES`] in all. No space, newline, `%`, `\`, `?`, `#`, quote or markup can pass.
/// A well-formed link of a kind this build doesn't know still passes (it is then ignored by
/// [`parse`]).
pub fn is_well_formed(link: &str) -> bool {
    if link.len() > MAX_LINK_BYTES {
        return false;
    }
    let Some((kind, rest)) = link.split_once(':') else { return false };
    kind_ok(kind)
        && !rest.is_empty()
        && rest.len() <= MAX_REST_BYTES
        && rest.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-' | b'/' | b'@' | b':'))
}

/// Read a link: `Some` only for a kind this build knows with a strictly valid name and revision.
/// Anything else (an unknown kind, a bad form) is `None`: "no link".
pub fn parse(link: &str) -> Option<SourceLink> {
    if !is_well_formed(link) {
        return None;
    }
    let (kind, rest) = link.split_once(':')?;
    let kind = SourceKind::from_str(kind)?;
    let (name, revision) = rest.rsplit_once('@')?;
    if name.contains('@') || name.contains(':') || !revision_ok(revision) {
        return None;
    }
    let (a, b) = name.split_once('/')?;
    if b.contains('/') {
        return None;
    }
    let parts_ok = match kind {
        SourceKind::Hf | SourceKind::HfOllama => hf_part_ok(a) && hf_part_ok(b),
        SourceKind::Ollama => ollama_part_ok(a) && ollama_part_ok(b),
    };
    // A Hugging Face revision is a commit or a branch; an Ollama tag is never a bare 40-hex commit
    // in practice, but the rule is the same either way.
    parts_ok.then(|| SourceLink { kind, name: name.to_string(), revision: revision.to_string() })
}

impl SourceLink {
    /// The link as text, `<kind>:<name>@<revision>`.
    pub fn to_link(&self) -> String {
        format!("{}:{}@{}", self.kind.as_str(), self.name, self.revision)
    }

    /// The organisation the link names: the first name part for `hf` and `hf-ollama`; the
    /// namespace for `ollama` unless it is `library` (the library is a registry, not a maker).
    pub fn org(&self) -> Option<&str> {
        let (first, _) = self.name.split_once('/')?;
        match self.kind {
            SourceKind::Hf | SourceKind::HfOllama => Some(first),
            SourceKind::Ollama if first.eq_ignore_ascii_case("library") => None,
            SourceKind::Ollama => Some(first),
        }
    }

    /// The repository or model part (`gemma-3-4b-it-GGUF`, `qwen2.5`).
    pub fn repo(&self) -> &str {
        self.name.split_once('/').map(|(_, r)| r).unwrap_or(&self.name)
    }
}

/// The value a provider record's `runtime_model_id` carries for `link` (decision S4). Not written
/// by anything yet (step L4).
pub fn to_record_value(link: &SourceLink) -> String {
    format!("{RECORD_PREFIX}{}", link.to_link())
}

/// The link in a provider record's `runtime_model_id`, when it carries one this build reads. A
/// value without the `source:` prefix (an older node's, a simulator's model id) is never a link.
pub fn from_record_value(runtime_model_id: &str) -> Option<SourceLink> {
    parse(runtime_model_id.strip_prefix(RECORD_PREFIX)?)
}

/// The record-content rule (for [`crate::dht::check_record_content`]): a `runtime_model_id` that
/// starts with `source:` must carry a well-formed link; any other value is left as it always was.
pub fn record_value_ok(runtime_model_id: &str) -> bool {
    match runtime_model_id.strip_prefix(RECORD_PREFIX) {
        Some(link) => is_well_formed(link),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    #[test]
    fn the_three_kinds_parse_and_round_trip() {
        for (link, kind, org, repo) in [
            ("hf:unsloth/gemma-3-4b-it-GGUF@main", SourceKind::Hf, Some("unsloth"), "gemma-3-4b-it-GGUF"),
            (&*format!("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@{COMMIT}"), SourceKind::Hf, Some("Qwen"), "Qwen2.5-0.5B-Instruct-GGUF"),
            ("ollama:library/qwen2.5@0.5b", SourceKind::Ollama, None, "qwen2.5"),
            ("ollama:someone/model@latest", SourceKind::Ollama, Some("someone"), "model"),
            ("hf-ollama:unsloth/gemma-3-4b-it-GGUF@Q4_K_M", SourceKind::HfOllama, Some("unsloth"), "gemma-3-4b-it-GGUF"),
        ] {
            let l = parse(link).unwrap_or_else(|| panic!("{link}"));
            assert_eq!(l.kind, kind, "{link}");
            assert_eq!(l.org(), org, "{link}");
            assert_eq!(l.repo(), repo, "{link}");
            assert_eq!(l.to_link(), link);
            assert!(is_well_formed(link));
        }
    }

    #[test]
    fn bad_forms_are_rejected_and_unknown_kinds_are_ignored() {
        // Not well-formed: refused on a card or a record (T9, T11).
        for bad in [
            "", "hf", "hf:", "xx:", ":x/y@z", "HF:a/b@main", "h f:a/b@main", "hf:a/b@main ", "hf:a b/c@main",
            "hf:a/b@main\n", "hf:a/<b>@main", "hf:a/\"b\"@main", "hf:a/b%2e@main", "hf:a\\b@main", "hf:a/b@main?x",
            "hf:a/b@main#x", "averyveryverylongkind:a/b@c", "1hf:a/b@c",
        ] {
            assert!(!is_well_formed(bad), "{bad:?} must not be well-formed");
            assert!(parse(bad).is_none(), "{bad:?}");
        }
        assert!(!is_well_formed(&format!("hf:{}", "a".repeat(241))), "rest over 240");
        assert!(!is_well_formed(&format!("hf-ollama:{}", "a".repeat(247))), "over 256 in all");
        assert!(is_well_formed(&format!("hf:{}", "a".repeat(240))), "240 is the limit");
        // Well-formed, but no link this build reads: verifies, read as "no link".
        for ignored in [
            "https://evil/x", "hf:../x@main", "hf:a/b", "hf:a/b/c@main", "hf:a--b/c@main", "hf:.a/b@main", "hf:a/b@c@d",
            "hf:gpt2@main", "ollama:qwen2.5@0.5b", "civitai:123/456@1", "zz:a/b@c", "hf:a/b@:x",
        ] {
            assert!(is_well_formed(ignored), "{ignored:?} passes the generic grammar");
            assert!(parse(ignored).is_none(), "{ignored:?} reads as no link");
        }
    }

    #[test]
    fn record_values_need_the_prefix() {
        assert_eq!(from_record_value("source:ollama:library/qwen2.5@0.5b").unwrap().name, "library/qwen2.5");
        assert!(from_record_value("ollama:library/qwen2.5@0.5b").is_none(), "no prefix, no link");
        assert!(from_record_value("qwen2.5:0.5b").is_none(), "a simulator's model id is not a link");
        assert!(from_record_value("").is_none());
        assert!(record_value_ok(""));
        assert!(record_value_ok("qwen2.5:0.5b"), "old values are left alone");
        assert!(record_value_ok("source:future:a/b@c"), "an unknown kind passes");
        assert!(!record_value_ok("source:hf:a b@c"));
        assert!(!record_value_ok("source:"));
        let l = parse("hf:unsloth/x@main").unwrap();
        assert_eq!(to_record_value(&l), "source:hf:unsloth/x@main");
    }
}
