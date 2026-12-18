// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! One source link per model name, for the app's lists and logos (model-source-link design §4, S6).
//!
//! Order: this computer's own link (it shares the model) → the link of an imported card's provider
//! for the name (the user chose that provider) → among links other computers state: when at most
//! [`MAX_DISTINCT`] distinct links are stated and they all name the same organisation, that
//! organisation (and the link, when there is just one) → otherwise none (the family logo).
//! Disagreement never falls back to a majority, so a flood of records with a hostile link can at
//! most push a name back to the family logo.
//!
//! A provider's link is sticky ([`Sticky`]): a changed link is taken only after it has been stated
//! for [`CHANGE_AFTER_MS`] (24 hours), so a provider can't flip its link often.
//!
//! **Display only.** Nothing that decides trust, routing, credit, audits or scoring reads this
//! (decision S14).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Mutex;

use openhydra_network::source_link;

/// More distinct links than this for one name: none is picked.
pub const MAX_DISTINCT: usize = 16;
/// A provider's changed link is taken after it has been stated this long.
pub const CHANGE_AFTER_MS: u64 = 24 * 3600 * 1000;

/// The link picked for one model name.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SourcePick {
    /// The link, when one is picked (`hf:…`, `ollama:…`, `hf-ollama:…`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
    /// The organisation the pick names (Hugging Face org or Ollama namespace), when it names one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub org: Option<String>,
    /// `own` (this computer's), `card` (an imported card's provider), `network` (other computers
    /// agree) or `none`.
    pub basis: &'static str,
    /// How many distinct links computers state for the name (other computers').
    pub stated: usize,
    /// They disagree (different organisations, or more than [`MAX_DISTINCT`]): none is picked.
    pub disagree: bool,
}

/// The pick for one name from its links: `own`, a card provider's (`card`), and other computers'
/// (`others`, one per provider, already sticky).
pub fn pick(own: Option<&str>, card: Option<&str>, others: &[String]) -> SourcePick {
    let readable = |l: &str| source_link::parse(l);
    let distinct: BTreeSet<&str> = others.iter().map(String::as_str).filter(|l| readable(l).is_some()).collect();
    let stated = distinct.len();
    for (l, basis) in [(own, "own"), (card, "card")] {
        if let Some(sl) = l.and_then(readable) {
            return SourcePick { link: Some(sl.to_link()), org: sl.org().map(str::to_string), basis, stated, disagree: false };
        }
    }
    if stated == 0 {
        return SourcePick { basis: "none", ..Default::default() };
    }
    let orgs: BTreeSet<Option<String>> = distinct.iter().filter_map(|l| readable(l)).map(|sl| sl.org().map(str::to_ascii_lowercase)).collect();
    if stated > MAX_DISTINCT || orgs.len() != 1 {
        return SourcePick { basis: "none", stated, disagree: true, ..Default::default() };
    }
    let first = readable(distinct.iter().next().expect("one at least")).expect("readable");
    SourcePick {
        link: (stated == 1).then(|| first.to_link()),
        org: first.org().map(str::to_string),
        basis: "network",
        stated,
        disagree: false,
    }
}

/// Each provider's link for each model, held for [`CHANGE_AFTER_MS`] before a change is taken.
///
/// Bounded (review 1, H2): at most [`MAX_PAIRS`] pairs, at most [`MAX_PER_PROVIDER`] per provider (a
/// pair beyond that is not remembered, so only that provider's own links lose their stickiness),
/// and when full the pairs seen **most recently for the first time** are dropped first, so a flood
/// of new records can't push out the links already held.
#[derive(Default)]
pub struct Sticky {
    seen: Mutex<StickyState>,
}

/// The link in use, a different link seen since and when, and when the pair was first seen.
type StickyPair = (String, Option<(String, u64)>, u64);

#[derive(Default)]
struct StickyState {
    /// `(provider, model)` → (the link in use, a different link seen since and when, first seen).
    pairs: HashMap<(String, String), StickyPair>,
    per_provider: HashMap<String, usize>,
}

/// The most `(provider, model)` pairs remembered.
pub const MAX_PAIRS: usize = 20_000;
/// The most pairs remembered for one provider.
pub const MAX_PER_PROVIDER: usize = 256;

impl Sticky {
    /// The link to use for `provider`'s `model` now that it states `link` (`""` for none).
    pub fn observe(&self, provider: &str, model: &str, link: &str, now_ms: u64) -> String {
        let mut st = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let key = (provider.to_string(), model.to_string());
        if !st.pairs.contains_key(&key) {
            if st.per_provider.get(provider).copied().unwrap_or(0) >= MAX_PER_PROVIDER {
                return link.to_string();
            }
            if st.pairs.len() >= MAX_PAIRS {
                // Drop the newest-first-seen tenth: the established links stay.
                let mut by_age: Vec<((String, String), u64)> = st.pairs.iter().map(|(k, v)| (k.clone(), v.2)).collect();
                by_age.sort_by(|a, b| b.1.cmp(&a.1));
                for (k, _) in by_age.into_iter().take((MAX_PAIRS / 10).max(1)) {
                    st.pairs.remove(&k);
                    if let Some(n) = st.per_provider.get_mut(&k.0) {
                        *n = n.saturating_sub(1);
                    }
                }
                st.per_provider.retain(|_, n| *n > 0);
            }
            *st.per_provider.entry(provider.to_string()).or_default() += 1;
            st.pairs.insert(key.clone(), (link.to_string(), None, now_ms));
        }
        let e = st.pairs.get_mut(&key).expect("just inserted");
        if e.0 == link {
            e.1 = None;
        } else {
            match &e.1 {
                Some((l, since)) if l == link => {
                    if now_ms.saturating_sub(*since) >= CHANGE_AFTER_MS {
                        e.0 = link.to_string();
                        e.1 = None;
                    }
                }
                _ => e.1 = Some((link.to_string(), now_ms)),
            }
        }
        e.0.clone()
    }
}

/// The picks for every name: `own` (this computer's links by name), `cards` (an imported card's
/// provider's link by name), `others` (`(provider, model, link)` from records and adverts).
pub fn pick_all(
    sticky: &Sticky,
    own: &BTreeMap<String, String>,
    cards: &BTreeMap<String, String>,
    others: &[(String, String, String)],
    now_ms: u64,
) -> BTreeMap<String, SourcePick> {
    let mut by_name: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (provider, model, link) in others {
        let l = sticky.observe(provider, model, link, now_ms);
        let v = by_name.entry(model.clone()).or_default();
        if !l.is_empty() {
            v.push(l);
        }
    }
    for m in own.keys().chain(cards.keys()) {
        by_name.entry(m.clone()).or_default();
    }
    by_name
        .into_iter()
        .map(|(m, links)| {
            let p = pick(own.get(&m).map(String::as_str), cards.get(&m).map(String::as_str), &links);
            (m, p)
        })
        .filter(|(_, p)| p.basis != "none" || p.disagree)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNSLOTH: &str = "hf:unsloth/gemma-3-4b-it-GGUF@main";
    const UNSLOTH_Q: &str = "hf:unsloth/gemma-3-4b-it-GGUF@0123456789abcdef0123456789abcdef01234567";
    const OTHER: &str = "hf:lmstudio-community/gemma-3-4b-it-GGUF@main";

    #[test]
    fn own_wins_then_the_card_then_agreement_else_none() {
        let others = vec![OTHER.to_string()];
        assert_eq!(pick(Some(UNSLOTH), Some(OTHER), &others).basis, "own");
        let c = pick(None, Some(UNSLOTH), &others);
        assert_eq!((c.basis, c.link.as_deref(), c.org.as_deref()), ("card", Some(UNSLOTH), Some("unsloth")));
        // Others agree on one link: it; on one organisation with two links: the organisation only.
        let one = pick(None, None, &[UNSLOTH.into(), UNSLOTH.into()]);
        assert_eq!((one.basis, one.link.as_deref(), one.stated), ("network", Some(UNSLOTH), 1));
        let org = pick(None, None, &[UNSLOTH.into(), UNSLOTH_Q.into()]);
        assert_eq!((org.basis, org.link, org.org.as_deref()), ("network", None, Some("unsloth")));
        // Disagreement: none, never a majority.
        let d = pick(None, None, &[UNSLOTH.into(), UNSLOTH.into(), UNSLOTH.into(), OTHER.into()]);
        assert_eq!((d.basis, d.link, d.disagree, d.stated), ("none", None, true, 2));
        // More than 16 distinct links, even of one organisation: none.
        let many: Vec<String> = (0..17).map(|i| format!("hf:unsloth/m{i}@main")).collect();
        assert!(pick(None, None, &many).disagree);
        let sixteen: Vec<String> = (0..16).map(|i| format!("hf:unsloth/m{i}@main")).collect();
        assert_eq!(pick(None, None, &sixteen).basis, "network");
        // Unreadable links count for nothing; an unreadable own link falls through.
        assert_eq!(pick(Some("civitai:1/2@3"), None, &["junk".into()]).basis, "none");
    }

    #[test]
    fn a_providers_changed_link_is_taken_only_after_a_day() {
        let s = Sticky::default();
        let t = 1_800_000_000_000;
        assert_eq!(s.observe("p", "m", UNSLOTH, t), UNSLOTH);
        assert_eq!(s.observe("p", "m", OTHER, t + 1), UNSLOTH, "a change waits");
        assert_eq!(s.observe("p", "m", OTHER, t + CHANGE_AFTER_MS), UNSLOTH, "a day from when it was first seen");
        assert_eq!(s.observe("p", "m", OTHER, t + 1 + CHANGE_AFTER_MS), OTHER);
        // Flip-flopping restarts the wait.
        assert_eq!(s.observe("p", "m", UNSLOTH, t + 2 + CHANGE_AFTER_MS), OTHER);
        assert_eq!(s.observe("p", "m", OTHER, t + 3 + CHANGE_AFTER_MS), OTHER);
        assert_eq!(s.observe("p", "m", UNSLOTH, t + 4 + 2 * CHANGE_AFTER_MS), OTHER, "the earlier candidate was cleared");
        // Ten changes in an hour: still the first link.
        let s = Sticky::default();
        s.observe("q", "m", UNSLOTH, t);
        for i in 0..10u64 {
            let l = if i % 2 == 0 { OTHER } else { UNSLOTH_Q };
            assert_eq!(s.observe("q", "m", l, t + i * 360_000), UNSLOTH);
        }
    }

    #[test]
    fn pick_all_reads_every_name_with_stickiness() {
        let s = Sticky::default();
        let t = 1_800_000_000_000;
        let own: BTreeMap<String, String> = [("mine".to_string(), UNSLOTH.to_string())].into();
        let cards: BTreeMap<String, String> = [("carded".to_string(), OTHER.to_string())].into();
        let others = vec![
            ("p1".to_string(), "mine".to_string(), OTHER.to_string()),
            ("p1".to_string(), "net".to_string(), UNSLOTH.to_string()),
            ("p2".to_string(), "net".to_string(), UNSLOTH.to_string()),
            ("p1".to_string(), "split".to_string(), UNSLOTH.to_string()),
            ("p2".to_string(), "split".to_string(), OTHER.to_string()),
            ("p3".to_string(), "silent".to_string(), String::new()),
        ];
        let all = pick_all(&s, &own, &cards, &others, t);
        assert_eq!(all["mine"].basis, "own");
        assert_eq!(all["carded"].basis, "card");
        assert_eq!(all["net"].link.as_deref(), Some(UNSLOTH));
        assert!(all["split"].disagree);
        assert!(!all.contains_key("silent"));
    }

    /// Review 1, H2: a flood of new records (many providers, or one with many models) neither
    /// clears the memory nor releases an established provider's link early.
    #[test]
    fn a_flood_does_not_release_another_providers_sticky_link() {
        let s = Sticky::default();
        let t = 1_800_000_000_000;
        assert_eq!(s.observe("honest", "m", UNSLOTH, t), UNSLOTH);
        for i in 0..(MAX_PAIRS + 5_000) {
            s.observe(&format!("sybil{i}"), "m", OTHER, t + 1 + i as u64);
        }
        for i in 0..1_000 {
            s.observe("one-sybil", &format!("m{i}"), OTHER, t + 1);
        }
        assert!(s.seen.lock().unwrap().pairs.len() <= MAX_PAIRS);
        assert!(s.seen.lock().unwrap().per_provider.get("one-sybil").copied().unwrap_or(0) <= MAX_PER_PROVIDER);
        assert_eq!(s.observe("honest", "m", OTHER, t + 50_000), UNSLOTH, "a change still waits a day");
    }
}

