// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Whether a card still describes what its computer serves under the card's model name (cards
//! contract, "Changed 11 Dec 2026: stale cards and tool-calling").
//!
//! A card's description of its model (`canonical_id`, `weight_hash`, `source`,
//! `capability.tool_calling`) is signed once. The same comparison serves both sides:
//! * the **maker** compares each card it made with what this computer serves now
//!   ([`statements_now`]) and marks the card "out of date" (`made_cards`);
//! * the **holder** compares each card it holds with what the card's computer stated about the model
//!   on its last answer ([`ModelStatement`] on the `Done` frame) and warns.
//!
//! Missing information is never a difference: an empty fact on either side, or a tool-calling report
//! that couldn't be read, says nothing. Display only: nothing here routes, refuses, scores or cancels.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::adapter::{DetectedModel, ToolEvidence};
use openhydra_network::card::{Card, ToolCalling};

/// What a computer says, now, about a model it serves: the facts a card made now would carry.
/// Empty strings and [`ToolEvidence::Unknown`] are "not known now". Never names an engine.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatement {
    /// `family/params/quant/template_hash`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub canonical_id: String,
    /// The weights fingerprint (`sha256:<hex>`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub weight_hash: String,
    /// A source link (`hf:…`, `ollama:…`, `hf-ollama:…`).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(default, skip_serializing_if = "ToolEvidence::is_unknown")]
    pub tool_calling: ToolEvidence,
}

/// The longest fingerprint kept from another computer's statement.
const MAX_HASH_LEN: usize = 80;

impl ModelStatement {
    /// The statement for a detected model whose source (as a card would state it) is `source`.
    pub fn of(model: &DetectedModel, source: Option<&str>) -> Self {
        ModelStatement {
            canonical_id: model.canonical_id.clone(),
            weight_hash: model.weight_digest.clone(),
            source: source.unwrap_or_default().to_string(),
            tool_calling: model.tool_calling,
        }
        .checked()
    }

    /// Only facts in a form a card could carry; anything else is dropped as unknown (a statement
    /// read from another computer is shown on screen and compared, never trusted).
    pub fn checked(self) -> Self {
        let canonical_id = Some(self.canonical_id)
            .filter(|c| !c.is_empty() && c.len() <= 256 && openhydra_protocol::model_id::is_valid_canonical_field(c))
            .unwrap_or_default();
        let weight_hash = Some(self.weight_hash)
            .filter(|h| !h.is_empty() && h.len() <= MAX_HASH_LEN && h.bytes().all(|b| b.is_ascii_alphanumeric() || b == b':' || b == b'-' || b == b'_'))
            .unwrap_or_default();
        let source = openhydra_network::source_link::parse(&self.source).map(|l| l.to_link()).unwrap_or_default();
        ModelStatement { canonical_id, weight_hash, source, tool_calling: self.tool_calling }
    }

    /// As it may leave this computer, or be taken from another (review finding 2, 11 Dec 2026):
    /// tool-calling only as "supported", never "not supported" or "not reported" (which only some
    /// engines say, so they would tell which engine answered). Anything else reads as unknown.
    pub fn for_wire(self) -> Self {
        let tool_calling = if self.tool_calling == ToolEvidence::Supported { ToolEvidence::Supported } else { ToolEvidence::Unknown };
        ModelStatement { tool_calling, ..self }
    }

    /// Only the facts a provider already publishes about a public model to anyone (review finding
    /// 2): its announced record's description and source, and the weights fingerprint only when
    /// `fingerprint_public` (its model-info answer gives it to anyone: scoring is on). Never
    /// tool-calling, which nothing public carries.
    pub fn public_part(self, fingerprint_public: bool) -> Self {
        ModelStatement {
            canonical_id: self.canonical_id,
            weight_hash: if fingerprint_public { self.weight_hash } else { String::new() },
            source: self.source,
            tool_calling: ToolEvidence::Unknown,
        }
    }

    /// Nothing known.
    pub fn is_empty(&self) -> bool {
        self.canonical_id.is_empty() && self.weight_hash.is_empty() && self.source.is_empty() && self.tool_calling.is_unknown()
    }
}

/// A held card whose computer, on its last answer, described the model differently from the card
/// (`/status/card-drift`, the app's `card_drift`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CardDrift {
    pub libp2p_peer_id: String,
    pub model_id: String,
    /// The held card's `signed_at` (which card, when several are held from that computer).
    pub signed_at: u64,
    /// The facts that differ ([`differences`]).
    pub differs: Vec<&'static str>,
    /// What the computer said.
    pub now: ModelStatement,
    /// When it said it (unix ms).
    pub seen_at_ms: u64,
}

/// The most statements a gateway keeps (one per computer and model it holds a card for).
pub const MAX_STATEMENTS: usize = 1_024;

/// What a computer last said about a model, and when (unix ms): `said(peer, model)`.
pub type SaidOf<'a> = &'a dyn Fn(&str, &str) -> Option<(ModelStatement, u64)>;

/// The held `cards` whose computer's latest statement contradicts them.
pub fn drift_of(cards: &[Card], said: SaidOf<'_>) -> Vec<CardDrift> {
    cards
        .iter()
        .filter_map(|c| {
            let (now, at) = said(&c.libp2p_peer_id, &c.model_id)?;
            let differs = differences(c, &now);
            (!differs.is_empty()).then(|| CardDrift { libp2p_peer_id: c.libp2p_peer_id.clone(), model_id: c.model_id.clone(), signed_at: c.signed_at, differs, now, seen_at_ms: at })
        })
        .collect()
}

/// The fact codes, in the order they are shown.
pub const DESCRIPTION: &str = "description";
pub const FINGERPRINT: &str = "fingerprint";
pub const SOURCE: &str = "source";
pub const TOOL_CALLING: &str = "tool_calling";

/// Which of the card's statements `now` contradicts (codes above, in that order). Empty when it
/// agrees, or when nothing can be compared.
pub fn differences(card: &Card, now: &ModelStatement) -> Vec<&'static str> {
    let mut out = Vec::new();
    if description_differs(&card.canonical_id, &now.canonical_id) {
        out.push(DESCRIPTION);
    }
    if both(&card.weight_hash, &now.weight_hash) && norm_hash(&card.weight_hash) != norm_hash(&now.weight_hash) {
        out.push(FINGERPRINT);
    }
    if both(&card.source, &now.source) && norm_link(&card.source) != norm_link(&now.source) {
        out.push(SOURCE);
    }
    if tool_calling_differs(card.capability.tool_calling, now.tool_calling) {
        out.push(TOOL_CALLING);
    }
    out
}

fn both(a: &str, b: &str) -> bool {
    !a.trim().is_empty() && !b.trim().is_empty()
}

fn norm_hash(h: &str) -> String {
    openhydra_protocol::logprob::normalize_weights_digest(h).unwrap_or_else(|| h.trim().to_ascii_lowercase())
}

fn norm_link(l: &str) -> String {
    openhydra_network::source_link::parse(l).map(|s| s.to_link()).unwrap_or_else(|| l.trim().to_string())
}

/// `family/params/quant/template_hash`, compared part by part where both have the part; two ids of
/// another shape are compared whole.
fn description_differs(card: &str, now: &str) -> bool {
    if !both(card, now) {
        return false;
    }
    let (a, b): (Vec<&str>, Vec<&str>) = (card.split('/').collect(), now.split('/').collect());
    if a.len() != 4 || b.len() != 4 {
        return !card.trim().eq_ignore_ascii_case(now.trim());
    }
    a.iter().zip(&b).any(|(x, y)| both(x, y) && !x.trim().eq_ignore_ascii_case(y.trim()))
}

/// A card that says "supported" when the engine now positively says "not supported" (review
/// findings 2 and 4, 11 Dec 2026). "Reports nothing" ([`ToolEvidence::NotReported`]) is missing
/// information, as is a report that couldn't be read: never a difference. A card states nothing
/// else. Only the maker can be told "not supported" (it never leaves a computer:
/// [`ModelStatement::for_wire`]), so on the holder's side tool-calling is never flagged.
fn tool_calling_differs(card: Option<ToolCalling>, now: ToolEvidence) -> bool {
    matches!((card, now), (Some(ToolCalling::Supported), ToolEvidence::NotSupported))
}

/// What this computer serves now under each of `models` (cards' model names), found exactly as
/// `card export` finds a model ([`crate::cards::detected_for`]) with the source it would state (the
/// share policy's typed link, else the link found for the engine `kind` the sharing process uses).
/// Asks the engines on this computer only. A name not found now has no entry.
pub fn statements_now(models: &[String], policy: &crate::share_policy::SharePolicy, kind: Option<&str>) -> HashMap<String, ModelStatement> {
    engines_and_statements_now(models, policy, kind).1
}

/// [`statements_now`], with how many engines on this computer answered the same look (0: none is
/// running), for "Not working now" ([`crate::made_cards::serving_now`]).
pub fn engines_and_statements_now(models: &[String], policy: &crate::share_policy::SharePolicy, kind: Option<&str>) -> (usize, HashMap<String, ModelStatement>) {
    if models.is_empty() {
        return (0, HashMap::new());
    }
    let engines = crate::detect::detect_engines();
    let all: Vec<&DetectedModel> = engines.iter().flat_map(|e| &e.models).collect();
    let listed: Vec<(&str, Vec<String>)> = engines.iter().map(|e| (e.label, e.models.iter().map(|m| m.engine_ref.clone()).collect())).collect();
    let found = crate::model_source::scan(&engines);
    let found_of = |engine_ref: &str| crate::model_source::found_link_in(&found, &listed, engine_ref, kind);
    (engines.len(), statements_in(&all, models, policy, &|engine_ref| crate::source_links::pick(policy.source_of(engine_ref), found_of(engine_ref).as_deref())))
}

/// [`statements_now`] over `all` detected models, with `source_of(engine_ref)` the source a card
/// would state. A model renamed since (`policy`'s `renamed`) is found under its old name, as the
/// provider serves it (17 Dec 2026). Pure: the tests drive it.
pub fn statements_in(all: &[&DetectedModel], models: &[String], policy: &crate::share_policy::SharePolicy, source_of: &dyn Fn(&str) -> Option<String>) -> HashMap<String, ModelStatement> {
    let mut names = crate::provider::PublicNames::from_engine_refs(all.iter().map(|m| m.engine_ref.as_str()));
    let found: std::collections::BTreeSet<String> = all.iter().map(|m| m.engine_ref.clone()).collect();
    names.keep_old(policy.old_names(&found));
    let mut out = HashMap::new();
    for model in models {
        if let Some(m) = crate::cards::detected_for(all, &names, model) {
            out.insert(model.clone(), ModelStatement::of(m, source_of(&m.engine_ref).as_deref()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const H1: &str = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
    const H2: &str = "sha256:2222222222222222222222222222222222222222222222222222222222222222";

    fn card(canonical: &str, hash: &str, source: &str, tc: Option<ToolCalling>) -> Card {
        let mut c = Card::new_unsigned("x", "qwen2.5:0.5b", 1, 2);
        c.canonical_id = canonical.into();
        c.weight_hash = hash.into();
        c.source = source.into();
        c.capability.tool_calling = tc;
        c
    }

    fn now(canonical: &str, hash: &str, source: &str, tc: ToolEvidence) -> ModelStatement {
        ModelStatement { canonical_id: canonical.into(), weight_hash: hash.into(), source: source.into(), tool_calling: tc }
    }

    #[test]
    fn item7_the_same_model_is_not_flagged() {
        let c = card("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", Some(ToolCalling::Supported));
        assert!(differences(&c, &now("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", ToolEvidence::Supported)).is_empty());
        // Case and the `sha256-` spelling don't count.
        assert!(differences(&c, &now("QWEN2/0.5B/Q4_K_M/abc", &H1.replace("sha256:", "sha256-"), "ollama:library/qwen2.5@0.5b", ToolEvidence::Supported)).is_empty());
    }

    #[test]
    fn item7_each_fact_is_flagged_on_its_own() {
        let c = card("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", Some(ToolCalling::Supported));
        let same = || now("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", ToolEvidence::Supported);
        for (part, changed) in [("family", "llama/0.5b/q4_k_m/abc"), ("params", "qwen2/7b/q4_k_m/abc"), ("quant", "qwen2/0.5b/f16/abc"), ("template", "qwen2/0.5b/q4_k_m/def")] {
            assert_eq!(differences(&c, &ModelStatement { canonical_id: changed.into(), ..same() }), vec![DESCRIPTION], "{part}");
        }
        assert_eq!(differences(&c, &ModelStatement { weight_hash: H2.into(), ..same() }), vec![FINGERPRINT]);
        assert_eq!(differences(&c, &ModelStatement { source: "hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main".into(), ..same() }), vec![SOURCE]);
        assert_eq!(differences(&c, &ModelStatement { tool_calling: ToolEvidence::NotSupported, ..same() }), vec![TOOL_CALLING]);
        // All at once, in the shown order.
        assert_eq!(
            differences(&c, &now("llama/1b/f16/zzz", H2, "hf:a/b@main", ToolEvidence::NotSupported)),
            vec![DESCRIPTION, FINGERPRINT, SOURCE, TOOL_CALLING]
        );
    }

    #[test]
    fn item7_missing_information_is_never_flagged() {
        let c = card("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", Some(ToolCalling::Supported));
        // Nothing known now (model not detected, engine stopped, digest not worked out yet).
        assert!(differences(&c, &ModelStatement::default()).is_empty());
        assert!(differences(&c, &now("", "", "", ToolEvidence::Unknown)).is_empty());
        // The card states nothing.
        let bare = card("", "", "", None);
        assert!(differences(&bare, &now("llama/1b/f16/zzz", H2, "hf:a/b@main", ToolEvidence::NotSupported)).is_empty());
        // A part of the description unknown on either side is not compared.
        assert!(differences(&c, &now("qwen2/0.5b/q4_k_m/", H1, "", ToolEvidence::Unknown)).is_empty(), "template hash unknown now");
        assert!(differences(&card("qwen2//q4_k_m/abc", "", "", None), &now("qwen2/7b/q4_k_m/abc", "", "", ToolEvidence::Unknown)).is_empty(), "params unknown on the card");
        // A tool-calling report that couldn't be read.
        assert!(differences(&c, &now("", "", "", ToolEvidence::Unknown)).is_empty());
    }

    #[test]
    fn item8_tool_calling_rules() {
        let with = |tc| card("", "", "", tc);
        let s = |e| now("", "", "", e);
        use ToolEvidence::*;
        // Supported on the card: flagged only when the engine now positively says no (review
        // finding 4: "reports nothing", e.g. a llama-server serving two models, is no difference).
        assert_eq!(differences(&with(Some(ToolCalling::Supported)), &s(NotSupported)), vec![TOOL_CALLING]);
        assert!(differences(&with(Some(ToolCalling::Supported)), &s(NotReported)).is_empty(), "reports nothing: missing information");
        assert!(differences(&with(Some(ToolCalling::Supported)), &s(Supported)).is_empty());
        assert!(differences(&with(Some(ToolCalling::Supported)), &s(Unknown)).is_empty());
        // The holder's side: what another computer said, as it travels, never flags tool-calling.
        for e in [NotSupported, NotReported, Unknown, Supported] {
            let said = ModelStatement { tool_calling: e, ..Default::default() }.for_wire();
            assert!(differences(&with(Some(ToolCalling::Supported)), &said).is_empty(), "{e:?}");
        }
        // Not stated: never.
        for e in [Supported, NotSupported, NotReported, Unknown] {
            assert!(differences(&with(None), &s(e)).is_empty(), "{e:?}");
        }
    }

    #[test]
    fn item7_a_statement_from_elsewhere_keeps_only_what_a_card_could_carry() {
        let bad = ModelStatement {
            canonical_id: "x\" onmouseover=\"alert(1)".into(),
            weight_hash: "<b>sha256:aa</b>".into(),
            source: "https://evil.example/x".into(),
            tool_calling: ToolEvidence::Supported,
        }
        .checked();
        assert_eq!(bad, ModelStatement { tool_calling: ToolEvidence::Supported, ..Default::default() });
        let long = ModelStatement { weight_hash: "a".repeat(81), ..Default::default() }.checked();
        assert!(long.weight_hash.is_empty());
        let good = now("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", ToolEvidence::Unknown).checked();
        assert_eq!(good, now("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", ToolEvidence::Unknown));
        // The wire form leaves unknown facts out entirely.
        assert_eq!(serde_json::to_string(&ModelStatement::default()).unwrap(), "{}");
        // As it travels (review finding 2): tool-calling only as "supported".
        assert_eq!(serde_json::to_string(&now("", "", "", ToolEvidence::NotReported).for_wire()).unwrap(), "{}");
        assert_eq!(serde_json::to_string(&now("", "", "", ToolEvidence::NotSupported).for_wire()).unwrap(), "{}");
        assert_eq!(serde_json::to_string(&now("", "", "", ToolEvidence::Supported).for_wire()).unwrap(), r#"{"tool_calling":"supported"}"#);
        // A newer build's tool-calling value reads as unknown, not as an error.
        let newer: ModelStatement = serde_json::from_str(r#"{"tool_calling":"sometimes","canonical_id":"a/b/c/d"}"#).unwrap();
        assert_eq!(newer.tool_calling, ToolEvidence::Unknown);
    }

    #[test]
    fn item7_the_makers_now_is_found_as_card_export_finds_it() {
        let m = |r: &str, c: &str, h: &str, tc| DetectedModel {
            engine_ref: r.into(), canonical_id: c.into(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0,
            weight_digest: h.into(), tool_calling: tc,
            decision: Default::default(),
        };
        let a = m("qwen2.5:0.5b", "qwen2/0.5b/q4_k_m/abc", H1, ToolEvidence::Supported);
        // A second engine listing the same name: export takes the first, so does this.
        let b = m("qwen2.5:0.5b", "qwen2/0.5b/f16/abc", H2, ToolEvidence::NotReported);
        let all = vec![&a, &b];
        let p = crate::share_policy::SharePolicy::share_all();
        let got = statements_in(&all, &["qwen2.5:0.5b".to_string(), "gone:1b".to_string()], &p, &|r| (r == "qwen2.5:0.5b").then(|| "ollama:library/qwen2.5@0.5b".to_string()));
        assert_eq!(got.len(), 1, "a name not found now has no entry");
        assert_eq!(got["qwen2.5:0.5b"], now("qwen2/0.5b/q4_k_m/abc", H1, "ollama:library/qwen2.5@0.5b", ToolEvidence::Supported));
    }

    /// LM Studio renamed the model when a second version was added (17 Dec 2026): its card's model is
    /// served under the old name, so the card isn't "not working now".
    #[test]
    fn a_card_for_a_renamed_model_is_found_under_its_old_name() {
        let m = |r: &str| DetectedModel { engine_ref: r.into(), canonical_id: String::new(), family: String::new(), params: String::new(), quant: String::new(), size_bytes: 0, weight_digest: H1.into(), tool_calling: ToolEvidence::Unknown, decision: Default::default() };
        let (a, b) = (m("q@q2"), m("q@q4"));
        let all = vec![&a, &b];
        let mut p = crate::share_policy::SharePolicy::share_all();
        p.renamed.insert("q".into(), "q@q4".into());
        let got = statements_in(&all, &["q".to_string()], &p, &|_| None);
        assert_eq!(got.get("q").map(|s| s.weight_hash.as_str()), Some(H1));
    }
}
