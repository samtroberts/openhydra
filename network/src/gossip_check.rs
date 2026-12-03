// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Which gossip messages a node passes on (bootstraps since review 2026-10-30; every node since the
//! bootstrap scaling plan's #8, 27 Nov 2026: in load test L9 agents still passed junk on, so five
//! junk senders cost a bootstrap 75% of a CPU through the copies honest nodes forwarded).

/// What a node does with a gossip message: forward it (Accept), drop it as bad (Reject: a forgery,
/// a malformed or oversized one), or drop it quietly (Ignore: stale, unknown, over rate).
///
/// Reject and Ignore do the same to the message: gossipsub drops it from its cache and passes it on
/// to nobody. Gossipsub peer scoring is not enabled anywhere (no `with_peer_score`), so a Reject
/// costs its sender nothing more than an Ignore (adversarial review 29 Nov: comments said its
/// sender's score fell). The two are kept apart for the counters and logs, and so scoring can be
/// turned on later; not now: 0.3.25 nodes forward junk unchecked and would be penalised for it,
/// cutting honest nodes out of each other's meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GossipVerdict {
    Accept,
    /// Sound and used here, but too old to pass on (#7): its neighbours may have forgotten it.
    Keep(&'static str),
    Reject(&'static str),
    Ignore(&'static str),
}

/// Why a message of a type this check doesn't know is ignored: not passed on, but a node may still
/// have a use for it itself (see [`usable_after_structure`]).
pub const UNKNOWN_TYPE: &str = "unknown type";

/// Whether a node may go on to use a message (its handlers, and any signature check they make) after
/// [`check_gossip_structure`] said `structure`. Only what is sound is, and a type the check doesn't
/// know (it isn't passed on; its own handler, if any, decides). A message the structure check
/// ignored (an announce too old or dated ahead, a stale withdrawal) is dropped before any signature
/// is checked, as a bootstrap drops it (adversarial review 29 Nov: agents still checked the
/// signature of a stale announce before refusing it, the costly step the order exists to avoid).
pub fn usable_after_structure(structure: GossipVerdict) -> bool {
    matches!(structure, GossipVerdict::Accept | GossipVerdict::Keep(_) | GossipVerdict::Ignore(UNKNOWN_TYPE))
}

/// The most a provider announce may be (a signed record is under 8 KB), and any other message.
pub const MAX_ANNOUNCE_BYTES: usize = 16 * 1024;
pub const MAX_NOTICE_BYTES: usize = 1024;

/// Whether a bootstrap forwards this gossip message (it validates every one: `validate_messages`).
/// Before, it forwarded anything up to 64 KB to its whole mesh, unread (review 2026-10-30: a flood
/// amplifier). Only what OpenHydra nodes publish passes, each checked as consumers check it:
/// - `PROVIDER_ANNOUNCE`: a record signed by the message's author, with sane content, not over an
///   hour old or dated ahead;
/// - `MODEL_WITHDRAWN` / `PEER_DEPARTED`: about the author itself (`MODEL_WITHDRAWN` also fresh);
/// - `PROVIDER_GONE`: only from another bootstrap of ours, fresh.
/// Unknown types are ignored (not forwarded): a new type needs the bootstraps updated first. Pure.
pub fn check_gossip(
    data: &[u8],
    author: Option<libp2p::PeerId>,
    bootstraps: &std::collections::HashSet<libp2p::PeerId>,
    now_ms: u64,
    held: &dyn Fn(&crate::types::PeerRecord) -> bool,
) -> GossipVerdict {
    check(data, author, bootstraps, now_ms, Some(held))
}

/// [`check_gossip`] without the one costly step, an announce's signature: everything a message can
/// be refused for cheaply. Checked first, so junk is dropped before the rate and the caps, and those
/// come before any signature is checked (load tests L3 and L9, 27 Nov).
pub fn check_gossip_structure(
    data: &[u8],
    author: Option<libp2p::PeerId>,
    bootstraps: &std::collections::HashSet<libp2p::PeerId>,
    now_ms: u64,
) -> GossipVerdict {
    check(data, author, bootstraps, now_ms, None)
}

/// `held`: `None` skips announces' signatures (see [`check_gossip_structure`]).
fn check(
    data: &[u8],
    author: Option<libp2p::PeerId>,
    bootstraps: &std::collections::HashSet<libp2p::PeerId>,
    now_ms: u64,
    held: Option<&dyn Fn(&crate::types::PeerRecord) -> bool>,
) -> GossipVerdict {
    use crate::event_loop as el;
    let Some(author) = author else { return GossipVerdict::Reject("no author") };
    if data.len() > MAX_ANNOUNCE_BYTES {
        return GossipVerdict::Reject("too big");
    }
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(data) else { return GossipVerdict::Reject("not JSON") };
    let Some(kind) = v.get("type").and_then(|t| t.as_str()) else { return GossipVerdict::Reject("no type") };
    if kind != el::PROVIDER_ANNOUNCE_TYPE && data.len() > MAX_NOTICE_BYTES {
        return GossipVerdict::Reject("too big for its type");
    }
    let about_author = || v.get("libp2p_peer_id").and_then(|p| p.as_str()) == Some(author.to_base58().as_str());
    let fresh = |max_secs: u64| {
        v.get("timestamp").and_then(|t| t.as_u64()).is_some_and(|ts| (now_ms / 1000).abs_diff(ts) <= max_secs)
    };
    match kind {
        k if k == el::PROVIDER_ANNOUNCE_TYPE => {
            let Some(rec) = v.get("record").and_then(|r| serde_json::from_value::<crate::types::PeerRecord>(r.clone()).ok()) else {
                return GossipVerdict::Reject("announce without a record");
            };
            if let Err(_) = crate::dht::check_record_content(&rec) {
                return GossipVerdict::Reject("announce content");
            }
            if crate::dht::check_record_age(&rec, now_ms).is_err() {
                return GossipVerdict::Ignore("announce too old or dated ahead");
            }
            // (A record this node already holds, unchanged, was checked when it came: #9, a relay spent
            // 19% of its CPU re-checking signatures.)
            // Only its own record (a cheap check, before any signature).
            if rec.libp2p_peer_id != author.to_base58() {
                return GossipVerdict::Reject("announce not signed by its author");
            }
            if held.is_some_and(|held| !held(&rec)) && crate::dht::pex_record_is_authentic(&rec, &author.to_base58()).is_err() {
                return GossipVerdict::Reject("announce not signed by its author");
            }
            if !el::gossip_forwardable(&v, now_ms) {
                return GossipVerdict::Keep("announce too old to forward");
            }
            GossipVerdict::Accept
        }
        k if k == el::MODEL_WITHDRAWN_TYPE => {
            if !about_author() {
                return GossipVerdict::Reject("withdrawal for another peer");
            }
            if v.get("model_id").and_then(|m| m.as_str()).is_none_or(|m| m.is_empty() || m.len() > 256) {
                return GossipVerdict::Reject("withdrawal without a model");
            }
            if !fresh(el::MODEL_WITHDRAWN_MAX_AGE_SECS) {
                return GossipVerdict::Ignore("stale withdrawal");
            }
            GossipVerdict::Accept
        }
        "PEER_DEPARTED" => {
            if !about_author() {
                GossipVerdict::Reject("departure for another peer")
            } else if !el::gossip_forwardable(&v, now_ms) {
                GossipVerdict::Ignore("stale departure")
            } else {
                GossipVerdict::Accept
            }
        }
        k if k == el::PROVIDER_GONE_TYPE => {
            if !bootstraps.contains(&author) {
                return GossipVerdict::Reject("gone notice not from a bootstrap");
            }
            if !fresh(el::PROVIDER_GONE_MAX_AGE_SECS) {
                return GossipVerdict::Ignore("stale gone notice");
            }
            GossipVerdict::Accept
        }
        _ => GossipVerdict::Ignore(UNKNOWN_TYPE),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PeerRecord;

    /// A node skips re-checking the signature of a record it already holds, unchanged: only that
    /// one. A tampered copy of a held record, or one held by nobody, is still checked.
    #[test]
    fn only_a_record_already_held_skips_its_signature_check() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let author = libp2p::PeerId::from(kp.public());
        let boots = std::collections::HashSet::new();
        let now = 2_000_000_000_000u64;
        let rec = crate::dht::sign_peer_record(
            &PeerRecord { model_id: "qwen2.5:0.5b".into(), host: "1.2.3.4".into(), port: 1, updated_unix_ms: now - 1_000, ..Default::default() },
            &kp,
        )
        .unwrap();
        let announce = |r: &PeerRecord| serde_json::to_vec(&serde_json::json!({ "type": "PROVIDER_ANNOUNCE", "record": r })).unwrap();
        let held = rec.clone();
        let is_held = |r: &PeerRecord| *r == held;
        assert_eq!(check_gossip(&announce(&rec), Some(author), &boots, now, &is_held), GossipVerdict::Accept);
        let mut tampered = rec.clone();
        tampered.port = 2;
        assert!(matches!(check_gossip(&announce(&tampered), Some(author), &boots, now, &is_held), GossipVerdict::Reject(_)));
        assert!(matches!(check_gossip(&announce(&tampered), Some(author), &boots, now, &|_| false), GossipVerdict::Reject(_)));
        // The held record re-sent by someone else (a replay): checked, and refused.
        let other = libp2p::PeerId::random();
        assert!(matches!(check_gossip(&announce(&rec), Some(other), &boots, now, &is_held), GossipVerdict::Reject(_)));
        // Junk an honest node used to pass on: rejected, so not forwarded.
        assert!(matches!(check_gossip(b"\x00\x01junk", Some(author), &boots, now, &|_| false), GossipVerdict::Reject(_)));
    }

    /// Adversarial review 29 Nov: an agent went on to check the signature of an announce the
    /// structure check had ignored (too old). It is dropped first now, whatever its signature: a
    /// stale announce with a forged one is ignored on its structure alone, and not usable after.
    #[test]
    fn a_structure_ignored_message_never_reaches_a_signature_check() {
        let kp = libp2p::identity::Keypair::generate_ed25519();
        let author = libp2p::PeerId::from(kp.public());
        let boots = std::collections::HashSet::new();
        let now = 2_000_000_000_000u64;
        let stale = crate::dht::sign_peer_record(
            &PeerRecord { model_id: "qwen2.5:0.5b".into(), host: "1.2.3.4".into(), port: 1, updated_unix_ms: now - 2 * crate::dht::MAX_RECORD_AGE_MS, ..Default::default() },
            &kp,
        )
        .unwrap();
        let mut forged = stale.clone();
        forged.port = 2; // its signature no longer matches
        let announce = |r: &PeerRecord| serde_json::to_vec(&serde_json::json!({ "type": "PROVIDER_ANNOUNCE", "record": r })).unwrap();
        for r in [&stale, &forged] {
            let v = check_gossip_structure(&announce(r), Some(author), &boots, now);
            assert!(matches!(v, GossipVerdict::Ignore(_)), "{v:?}");
            assert!(!usable_after_structure(v), "dropped before any signature check");
        }
        // The full check would have spent a signature check on the forged one to say the same.
        let checked = std::cell::Cell::new(0);
        let _ = check_gossip(&announce(&forged), Some(author), &boots, now, &|_| { checked.set(checked.get() + 1); false });
        assert_eq!(checked.get(), 0, "and even the full check stops at the age, before the signature");
        // A sound one, and a type this check doesn't know, go on to their handlers.
        let fresh = crate::dht::sign_peer_record(&PeerRecord { updated_unix_ms: now - 1_000, ..stale.clone() }, &kp).unwrap();
        assert!(usable_after_structure(check_gossip_structure(&announce(&fresh), Some(author), &boots, now)));
        let other = serde_json::to_vec(&serde_json::json!({ "type": "SOMETHING_NEW" })).unwrap();
        assert_eq!(check_gossip_structure(&other, Some(author), &boots, now), GossipVerdict::Ignore(UNKNOWN_TYPE));
        assert!(usable_after_structure(GossipVerdict::Ignore(UNKNOWN_TYPE)));
        assert!(!usable_after_structure(GossipVerdict::Reject("x")));
    }
}
