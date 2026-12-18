// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Finding a model's **source link** on this computer, from the weights check's [`locate`] (which
//! asks only the engine on this computer where the model's files came from), and the conversion
//! between a link and the weights check's [`Source`] (model-source-link design §2, §8).
//!
//! This is the only place a link meets the weights check. The sharing process and `card export`
//! never call it from `provider.rs` or `cards.rs` (a test keeps those files free of the weights
//! check): `main.rs` runs [`refresh_file`] and those files read the finished links through
//! [`crate::source_links`].
//!
//! A guessed source (an LM Studio folder) never becomes a link here (decision S10).

use std::path::Path;

use openhydra_network::source_link::{self, SourceKind, SourceLink};

use crate::weights_check::{locate, parse_ollama_manifest, request_for, Api, NetError, Request, Source, Transport, HF_HOST, OLLAMA_HOST};

/// The link for a source found on this computer; `None` for a guess or a form no link has.
pub fn link_of(src: &Source) -> Option<SourceLink> {
    if src.guessed || from_name(src) {
        return None;
    }
    link_form(src)
}

/// Whether `src` is read from the model's name only: an Ollama model's (`ollama:…`, `hf-ollama:…`).
/// Ollama keeps no record of where a model was pulled from, and a copy (`ollama cp`) takes any name,
/// so such a source is a guess (run 3, 11 Dec: `stale:latest` was said to be "in the Ollama
/// library", where no such model is) until this computer holds evidence the files are the ones
/// published under that name ([`link_with_evidence`]).
pub fn from_name(src: &Source) -> bool {
    src.api == Api::OllamaManifest
}

/// The link `loc`'s source gives, and whether it is a guess (run 3 follow-up, 11 Dec): an LM Studio
/// folder's always; an Ollama model's (read from its name, [`from_name`]) unless `evidence(loc)` says
/// this computer holds evidence its files are the ones published under that name
/// ([`published_evidence`]); any other found source never.
pub fn link_with_evidence(loc: &crate::weights_check::Located, evidence: &dyn Fn(&crate::weights_check::Located) -> bool) -> Option<(SourceLink, bool)> {
    let src = loc.source.as_ref()?;
    let link = link_form(src)?;
    let guess = src.guessed || (from_name(src) && !evidence(loc));
    Some((link, guess))
}

/// The found link of `loc` under [`link_with_evidence`]'s rule: `None` for a guess.
pub fn found_link_with(loc: &crate::weights_check::Located, evidence: &dyn Fn(&crate::weights_check::Located) -> bool) -> Option<SourceLink> {
    link_with_evidence(loc, evidence).filter(|(_, guess)| !guess).map(|(l, _)| l)
}

/// [`crate::weights_check::published_evidence`] from what this computer keeps: the check's answers
/// (`~/.openhydra/weights-published.json`) and the files' kept fingerprints
/// (`~/.openhydra/weights-hashes.json`). Asks nobody and reads no model file.
pub fn published_evidence(loc: &crate::weights_check::Located) -> bool {
    #[cfg(test)]
    let published = std::env::temp_dir().join(format!("oh-weights-published-{}.json", std::process::id()));
    #[cfg(not(test))]
    let published = crate::tokenizer_index::openhydra_dir().join("weights-published.json");
    let Some(hashes) = crate::weights::default_cache() else { return false };
    let look = crate::weights_check::kept_look(&hashes);
    crate::weights_check::published_evidence(&crate::weights_check::PublishedCache::new(published), &look, loc)
}

/// [`link_of`] without the guess rules.
fn link_form(src: &Source) -> Option<SourceLink> {
    let kind = match (src.api, src.host.as_str()) {
        (Api::HfPathsInfo, HF_HOST) => SourceKind::Hf,
        (Api::OllamaManifest, OLLAMA_HOST) => SourceKind::Ollama,
        (Api::OllamaManifest, HF_HOST) => SourceKind::HfOllama,
        _ => return None,
    };
    source_link::parse(&format!("{}:{}@{}", kind.as_str(), src.name, src.revision))
}

/// The link for a source found on this computer, and whether it is a guess (an LM Studio folder, an
/// Ollama model's name).
/// A guess goes on a card only when the sharer asks for it (S10).
pub fn link_of_any(src: &Source) -> Option<(SourceLink, bool)> {
    link_form(src).map(|l| (l, src.guessed || from_name(src)))
}

/// A source the sharer typed (link design §3.3): `org/repo` (Hugging Face), an Ollama name
/// (`name`, `name:tag`, `namespace/name:tag`, `hf.co/org/repo:tag`), or a link as it is written
/// (`hf:…`, `ollama:…`, `hf-ollama:…`). Nothing else: never a web address.
pub fn parse_typed(input: &str) -> Option<SourceLink> {
    let t = input.trim();
    if t.is_empty() || t.contains("://") || t.chars().any(char::is_whitespace) {
        return None;
    }
    if let Some(l) = source_link::parse(t) {
        return Some(l);
    }
    if t.contains('@') {
        return None;
    }
    if let Some(rest) = t.strip_prefix("hf.co/") {
        let (repo, tag) = rest.rsplit_once(':').unwrap_or((rest, "latest"));
        return source_link::parse(&format!("hf-ollama:{repo}@{tag}"));
    }
    match t.rsplit_once(':') {
        // An Ollama name with a tag.
        Some((name, tag)) => {
            let name = if name.contains('/') { name.to_string() } else { format!("library/{name}") };
            source_link::parse(&format!("ollama:{name}@{tag}"))
        }
        // `org/repo`: Hugging Face; a bare name: the Ollama library's latest.
        None if t.contains('/') => source_link::parse(&format!("hf:{t}@main")),
        None => source_link::parse(&format!("ollama:library/{t}@latest")),
    }
}

/// What the check of a typed source found (link design §3.3).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SourceCheck {
    /// The link as it will be kept (the publisher's own spelling of the name, when it gave one).
    pub link: String,
    /// The repository or model exists and is public. `None`: not checked (no network, or no
    /// answer).
    pub exists: Option<bool>,
    /// This computer's file is in it. `None`: not checked (no fingerprint here, or no answer).
    pub file_in_repo: Option<bool>,
}

/// The biggest Hugging Face model or tree answer read.
const HF_ANSWER_CAP: usize = 256 * 1024;

/// Check a typed source with at most two requests through `get` (the weights check's guarded
/// transport in the app: https to huggingface.co and registry.ollama.ai only, same-host redirects):
/// the repository (or manifest) exists and is public; and, when `local_digest` (`sha256:<hex>`, the
/// file's fingerprint on this computer) is known, whether that file is in it.
pub fn check_typed(link: &SourceLink, local_digest: Option<&str>, get: &Transport) -> SourceCheck {
    let digest = local_digest.map(|d| d.trim_start_matches("sha256:").to_ascii_lowercase()).filter(|d| d.len() == 64 && d.bytes().all(|b| b.is_ascii_hexdigit()));
    let mut out = SourceCheck { link: link.to_link(), exists: None, file_in_repo: None };
    match link.kind {
        SourceKind::Hf => {
            let req = Request { url: format!("https://{HF_HOST}/api/models/{}", link.name), accept: Some("application/json"), form: None, cap: HF_ANSWER_CAP };
            match get(&req) {
                Ok((200, body)) if body.len() <= HF_ANSWER_CAP => {
                    let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                    if v["private"].as_bool() == Some(true) {
                        out.exists = Some(false);
                        return out;
                    }
                    out.exists = Some(true);
                    // The repository's own spelling of its name (Hugging Face ignores case).
                    if let Some(l) = v["id"].as_str().and_then(|id| source_link::parse(&format!("hf:{id}@{}", link.revision))) {
                        out.link = l.to_link();
                    }
                }
                Ok((401 | 403 | 404, _)) => {
                    out.exists = Some(false);
                    return out;
                }
                _ => return out,
            }
            let Some(d) = digest else { return out };
            let name = source_link::parse(&out.link).map(|l| l.name).unwrap_or_else(|| link.name.clone());
            let req = Request { url: format!("https://{HF_HOST}/api/models/{name}/tree/{}", link.revision), accept: Some("application/json"), form: None, cap: HF_ANSWER_CAP };
            if let Ok((200, body)) = get(&req) {
                if let Ok(entries) = serde_json::from_slice::<Vec<serde_json::Value>>(&body) {
                    out.file_in_repo = Some(entries.iter().any(|e| e["lfs"]["oid"].as_str().is_some_and(|o| o.eq_ignore_ascii_case(&d))));
                }
            }
            out
        }
        SourceKind::Ollama | SourceKind::HfOllama => {
            let Some(req) = request_for(&to_source(link), &[]) else { return out };
            match get(&req) {
                Ok((200, body)) => {
                    out.exists = Some(true);
                    if let (Some(d), Ok(set)) = (digest, parse_ollama_manifest(&body)) {
                        let want = format!("sha256:{d}");
                        out.file_in_repo = Some(set.files.iter().any(|f| f.sha256.as_deref().is_some_and(|s| s.eq_ignore_ascii_case(&want))));
                    }
                }
                Ok((401 | 404, _)) => out.exists = Some(false),
                Err(NetError::OffHost) => out.exists = None,
                _ => {}
            }
            out
        }
    }
}

/// The weights check's source for a link (for a later lookup; design §8). Never a guess.
pub fn to_source(link: &SourceLink) -> Source {
    let (api, host) = match link.kind {
        SourceKind::Hf => (Api::HfPathsInfo, HF_HOST),
        SourceKind::Ollama => (Api::OllamaManifest, OLLAMA_HOST),
        SourceKind::HfOllama => (Api::OllamaManifest, HF_HOST),
    };
    Source { api, host: host.to_string(), name: link.name.clone(), revision: link.revision.clone(), guessed: false }
}

/// The links found for every model the engines on this computer serve now, by engine (label), then
/// by the engine's model id: never merged across engines (live run 10 Dec, defect 2).
pub fn scan(engines: &[crate::detect::DetectedEngine]) -> crate::source_links::Found {
    let Ok(client) = crate::http::ReqwestClient::with_connect_timeout(std::time::Duration::from_secs(1)) else { return Default::default() };
    let listed: Vec<(&str, Vec<String>)> = engines.iter().map(|e| (e.label, e.models.iter().map(|m| m.engine_ref.clone()).collect())).collect();
    let url = |label: &str| engines.iter().find(|e| e.label == label).map_or("", |e| e.url);
    scan_with(&listed, &|label, model| found_link_with(&locate(&client, label, url(label), model), &published_evidence).map(|l| l.to_link()))
}

/// [`scan`] over `engines` (label, its models), finding each link with `find(label, model)`.
pub fn scan_with(engines: &[(&str, Vec<String>)], find: &dyn Fn(&str, &str) -> Option<String>) -> crate::source_links::Found {
    let mut out = crate::source_links::Found::new();
    for (label, models) in engines {
        for m in models {
            if let Some(l) = find(label, m) {
                out.entry(label.to_string()).or_default().insert(m.clone(), l);
            }
        }
    }
    out
}

/// The detection label of an engine kind as `provide --engine-kind` and the app name it
/// (`llama-cpp` is detected as `llama.cpp`).
pub fn engine_label(kind: &str) -> &str {
    match kind {
        "llama-cpp" => "llama.cpp",
        k => k,
    }
}

/// Which engine serves `model` for a provider started with `--engine-kind kind`: that engine when it
/// lists the model; with `auto`, the first engine (in detection order) that lists it, as the
/// provider routes (`detect::build_routes`). `None` when unknown (no kind given) or nobody lists it.
pub fn serving_engine(engines: &[(&str, Vec<String>)], kind: Option<&str>, model: &str) -> Option<String> {
    let lists = |e: &&(&str, Vec<String>)| e.1.iter().any(|m| m == model);
    match kind? {
        "auto" => engines.iter().find(lists).map(|e| e.0.to_string()),
        k => engines.iter().filter(lists).find(|e| e.0 == engine_label(k)).map(|e| e.0.to_string()),
    }
}

/// [`refresh_file`] over `engines`, finding each link with `find` (tests).
pub fn refresh_file_with(path: &Path, engines: &[(&str, Vec<String>)], find: &dyn Fn(&str, &str) -> Option<String>) -> Result<usize, String> {
    let found = scan_with(engines, find);
    crate::source_links::write_file(path, &found)?;
    Ok(found.len())
}

/// The found link for one model as served by `--engine-kind kind` (see [`serving_engine`]), asking
/// the engines found running now. Without a kind, a link only when every engine listing the name
/// agrees on it.
pub fn found_link(model: &str, kind: Option<&str>) -> Option<String> {
    let engines = crate::detect::detect_engines();
    let listed: Vec<(&str, Vec<String>)> = engines.iter().map(|e| (e.label, e.models.iter().map(|m| m.engine_ref.clone()).collect())).collect();
    let found = scan(&engines);
    found_link_in(&found, &listed, model, kind)
}

/// [`found_link`] over what was found (`found`) on engines listing `listed`.
pub fn found_link_in(found: &crate::source_links::Found, listed: &[(&str, Vec<String>)], model: &str, kind: Option<&str>) -> Option<String> {
    let wanted = crate::adapter::normalize_engine_ref(model);
    let out = [wanted.as_str(), model].into_iter().find_map(|m| match kind {
        Some(_) => serving_engine(listed, kind, m).and_then(|e| crate::source_links::resolve(found, Some(&e), m)),
        None => crate::source_links::resolve(found, None, m),
    });
    out
}

/// Find the links for the models running now and keep them at `path` (for the sharing process and
/// `card export`). Returns how many were found.
pub fn refresh_file(path: &Path) -> Result<usize, String> {
    let found = scan(&crate::detect::detect_engines());
    crate::source_links::write_file(path, &found)?;
    Ok(found.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(api: Api, host: &str, name: &str, rev: &str, guessed: bool) -> Source {
        Source { api, host: host.into(), name: name.into(), revision: rev.into(), guessed }
    }

    #[test]
    fn each_kind_maps_to_the_weights_checks_source_and_back() {
        for (s, link) in [
            (src(Api::HfPathsInfo, HF_HOST, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "main", false), "hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main"),
            (src(Api::OllamaManifest, OLLAMA_HOST, "library/qwen2.5", "0.5b", false), "ollama:library/qwen2.5@0.5b"),
            (src(Api::OllamaManifest, HF_HOST, "unsloth/gemma-3-4b-it-GGUF", "Q4_K_M", false), "hf-ollama:unsloth/gemma-3-4b-it-GGUF@Q4_K_M"),
        ] {
            let (l, _) = link_of_any(&s).unwrap();
            assert_eq!(l.to_link(), link);
            assert_eq!(to_source(&l), s, "round trip for {link}");
        }
        // Run 3 (11 Dec): an Ollama model's source is read from its name, which a copy (`ollama cp`)
        // chooses freely and Ollama keeps no record behind: a guess, never a found link.
        assert!(link_of(&src(Api::HfPathsInfo, HF_HOST, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "main", false)).is_some());
        for s in [src(Api::OllamaManifest, OLLAMA_HOST, "library/stale", "latest", false), src(Api::OllamaManifest, HF_HOST, "unsloth/gemma-3-4b-it-GGUF", "Q4_K_M", false)] {
            assert!(link_of(&s).is_none(), "{s:?}");
            assert!(link_of_any(&s).unwrap().1, "shown as a guess: {s:?}");
        }
        // A guess is never a link (S10); a legacy one-part repo has none.
        assert!(link_of(&src(Api::HfPathsInfo, HF_HOST, "lmstudio-community/x", "main", true)).is_none());
        assert!(link_of(&src(Api::HfPathsInfo, HF_HOST, "gpt2", "main", false)).is_none());
    }

    /// Run 3 follow-up (11 Dec): an Ollama source read from the name is a guess until this computer
    /// holds evidence the files are the registry's under that name; then it is found (on cards and
    /// in the advert by default). Other guesses stay guesses; other found sources need no evidence.
    #[test]
    fn run3_an_ollama_source_is_found_only_with_evidence() {
        use crate::weights_check::Located;
        let at = |s: Source| Located { source: Some(s), ..Located::default() };
        let ollama = at(src(Api::OllamaManifest, OLLAMA_HOST, "library/qwen2.5", "0.5b", false));
        let hf_ollama = at(src(Api::OllamaManifest, HF_HOST, "unsloth/gemma-3-4b-it-GGUF", "Q4_K_M", false));
        let hf = at(src(Api::HfPathsInfo, HF_HOST, "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "main", false));
        let folder = at(src(Api::HfPathsInfo, HF_HOST, "lmstudio-community/x", "main", true));
        let yes = |_: &Located| true;
        let no = |_: &Located| false;
        let w = |l: &Located, e: &dyn Fn(&Located) -> bool| link_with_evidence(l, e).map(|(l, g)| (l.to_link(), g));
        assert_eq!(w(&ollama, &no), Some(("ollama:library/qwen2.5@0.5b".into(), true)), "a guess without evidence");
        assert_eq!(w(&ollama, &yes), Some(("ollama:library/qwen2.5@0.5b".into(), false)), "found with it");
        assert_eq!(w(&hf_ollama, &yes).unwrap().1, false);
        assert_eq!(w(&hf_ollama, &no).unwrap().1, true);
        assert_eq!(w(&hf, &no).unwrap().1, false, "a Hugging Face cache snapshot needs none");
        assert_eq!(w(&folder, &yes).unwrap().1, true, "a folder's guess stays one");
        assert_eq!(found_link_with(&ollama, &yes).map(|l| l.to_link()).as_deref(), Some("ollama:library/qwen2.5@0.5b"));
        assert!(found_link_with(&ollama, &no).is_none());
        assert!(found_link_with(&folder, &yes).is_none());
        assert!(found_link_with(&hf, &no).is_some());
        assert!(link_with_evidence(&Located::default(), &yes).is_none());
    }

    /// Every found link this computer states (the advert's file, `card export`, the maker's "now")
    /// comes from [`scan`], which follows the evidence rule with what this computer keeps.
    #[test]
    fn run3_scan_states_ollama_sources_only_with_evidence() {
        let src = include_str!("model_source.rs");
        let at = src.find("\npub fn scan(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("found_link_with(&locate(&client, label, url(label), model), &published_evidence)"), "{body}");
        for f in ["\npub fn refresh_file(", "\npub fn found_link("] {
            let at = src.find(f).unwrap();
            assert!(src[at..at + src[at..].find("\n}\n").unwrap()].contains("scan(&"), "{f}");
        }
        assert!(include_str!("card_drift.rs").contains("let found = crate::model_source::scan(&engines);"));
    }

    /// A source that flips between guess and found never makes a card look out of date by itself:
    /// the maker's "now" (and a provider's statement to a holder) then states the found link or
    /// nothing, and a fact missing on either side is never a difference.
    #[test]
    fn run3_a_source_flipping_between_guess_and_found_is_never_out_of_date() {
        use crate::card_drift::{differences, ModelStatement};
        use crate::weights_check::Located;
        let loc = Located { source: Some(src(Api::OllamaManifest, OLLAMA_HOST, "library/qwen2.5", "0.5b", false)), ..Located::default() };
        let now_with = |evidence: bool| {
            let link = found_link_with(&loc, &|_| evidence).map(|l| l.to_link());
            ModelStatement { source: link.unwrap_or_default(), ..Default::default() }
        };
        for card_source in ["ollama:library/qwen2.5@0.5b", ""] {
            let mut c = openhydra_network::card::Card::new_unsigned("x", "qwen2.5:0.5b", 1, 2);
            c.source = card_source.into();
            for evidence in [true, false] {
                assert!(!differences(&c, &now_with(evidence)).contains(&"source"), "card {card_source:?}, evidence {evidence}");
            }
        }
    }

    /// Live run 10 Dec, defect 2, the `card export` path: the source of the engine the sharing
    /// process serves with; `auto` is the first engine that lists the name (as the provider routes);
    /// no kind and two engines that disagree: none.
    #[test]
    fn card_export_states_the_serving_engines_source_or_none() {
        let listed = vec![("ollama", vec!["q".to_string()]), ("llama.cpp", vec!["q".to_string()]), ("vllm", vec!["v".to_string()])];
        let find = |label: &str, _m: &str| Some(if label == "ollama" { "ollama:library/qwen2.5@0.5b" } else { "hf:Qwen/Q-GGUF@main" }.to_string());
        let found = scan_with(&listed, &find);
        let f = |kind: Option<&str>| found_link_in(&found, &listed, "q", kind);
        assert_eq!(f(Some("ollama")).as_deref(), Some("ollama:library/qwen2.5@0.5b"));
        assert_eq!(f(Some("llama-cpp")).as_deref(), Some("hf:Qwen/Q-GGUF@main"), "the app's kind name");
        assert_eq!(f(Some("auto")).as_deref(), Some("ollama:library/qwen2.5@0.5b"), "auto: the first engine listing it");
        assert_eq!(f(Some("lm-studio")), None, "that engine doesn't serve it");
        assert_eq!(f(None), None, "can't tell which engine: none");
        assert_eq!(serving_engine(&listed, Some("auto"), "v").as_deref(), Some("vllm"));
        assert_eq!(serving_engine(&listed, None, "v"), None);
        // One engine only: its link even without a kind.
        let one = scan_with(&listed[..1], &find);
        assert_eq!(found_link_in(&one, &listed[..1], "q", None).as_deref(), Some("ollama:library/qwen2.5@0.5b"));
    }

    #[test]
    fn typed_sources_parse_to_links_and_nothing_else() {
        let p = |t: &str| parse_typed(t).map(|l| l.to_link());
        assert_eq!(p("unsloth/gemma-3-4b-it-GGUF").as_deref(), Some("hf:unsloth/gemma-3-4b-it-GGUF@main"));
        assert_eq!(p("qwen2.5:0.5b").as_deref(), Some("ollama:library/qwen2.5@0.5b"));
        assert_eq!(p("qwen2.5").as_deref(), Some("ollama:library/qwen2.5@latest"));
        assert_eq!(p("someone/model:latest").as_deref(), Some("ollama:someone/model@latest"));
        assert_eq!(p("hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M").as_deref(), Some("hf-ollama:unsloth/gemma-3-4b-it-GGUF@Q4_K_M"));
        assert_eq!(p(" hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main ").as_deref(), Some("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main"));
        for bad in ["", "https://huggingface.co/x/y", "a b/c", "a/b/c", "../x", "x@y", "civitai:1/2@3", "<b>/x"] {
            assert!(p(bad).is_none(), "{bad:?}");
        }
        let guess = Source { api: Api::HfPathsInfo, host: HF_HOST.into(), name: "lmstudio-community/x".into(), revision: "main".into(), guessed: true };
        let (l, guessed) = link_of_any(&guess).unwrap();
        assert!(guessed);
        assert_eq!(l.to_link(), "hf:lmstudio-community/x@main");
    }

    #[test]
    fn a_typed_source_is_checked_with_two_requests_at_most() {
        use std::sync::Mutex;
        let digest = format!("sha256:{}", "ab".repeat(32));
        let asked = std::sync::Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        let hf = move |req: &Request| -> Result<(u16, Vec<u8>), NetError> {
            log.lock().unwrap().push(req.url.clone());
            if req.url.ends_with("/tree/main") {
                Ok((200, format!(r#"[{{"path":"m.gguf","lfs":{{"oid":"{}"}}}}]"#, "ab".repeat(32)).into_bytes()))
            } else {
                Ok((200, br#"{"id":"Unsloth/Gemma-3-4b-it-GGUF","private":false}"#.to_vec()))
            }
        };
        let c = check_typed(&parse_typed("unsloth/gemma-3-4b-it-gguf").unwrap(), Some(&digest), &hf);
        assert_eq!(c, SourceCheck { link: "hf:Unsloth/Gemma-3-4b-it-GGUF@main".into(), exists: Some(true), file_in_repo: Some(true) });
        assert_eq!(asked.lock().unwrap().len(), 2);
        assert!(asked.lock().unwrap().iter().all(|u| u.starts_with("https://huggingface.co/api/models/")));
        // Not this file; no fingerprint here: one request only.
        let other = check_typed(&parse_typed("unsloth/x").unwrap(), Some(&format!("sha256:{}", "cd".repeat(32))), &hf);
        assert_eq!(other.file_in_repo, Some(false));
        asked.lock().unwrap().clear();
        assert_eq!(check_typed(&parse_typed("unsloth/x").unwrap(), None, &hf).file_in_repo, None);
        assert_eq!(asked.lock().unwrap().len(), 1);
        // Missing or private: no second request.
        let missing = |_: &Request| -> Result<(u16, Vec<u8>), NetError> { Ok((404, Vec::new())) };
        assert_eq!(check_typed(&parse_typed("a/b").unwrap(), Some(&digest), &missing).exists, Some(false));
        let private = |_: &Request| -> Result<(u16, Vec<u8>), NetError> { Ok((200, br#"{"id":"a/b","private":true}"#.to_vec())) };
        assert_eq!(check_typed(&parse_typed("a/b").unwrap(), None, &private).exists, Some(false));
        let down = |_: &Request| -> Result<(u16, Vec<u8>), NetError> { Err(NetError::Unreachable) };
        assert_eq!(check_typed(&parse_typed("a/b").unwrap(), None, &down).exists, None);
        // An Ollama name: its manifest on the registry.
        let reg = |req: &Request| -> Result<(u16, Vec<u8>), NetError> {
            assert!(req.url.starts_with("https://registry.ollama.ai/v2/library/qwen2.5/manifests/0.5b"), "{}", req.url);
            Ok((404, Vec::new()))
        };
        assert_eq!(check_typed(&parse_typed("qwen2.5:0.5b").unwrap(), None, &reg).exists, Some(false));
    }
}
