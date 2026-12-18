//! The agent's words, as the app says them (Sam, 8 Dec 2026). The command line calls a private
//! group a "swarm" (it is the command's name); the app calls it a "group". Agent messages are
//! reworded here, where the desktop hands them to the page, not in the agent.
//!
//! The rule, in order:
//! 1. Messages that send the user to a command line get an app wording ([`MAPPED`]: by prefix).
//! 2. Any other command hint is dropped, never word-swapped into a command that doesn't exist: a
//!    parenthesised part with a backtick or a `--flag` goes, then any clause (between `;`, `:`, ` — `
//!    or `. `) that still has one.
//! 3. "swarm" becomes "group" as a whole word, case kept ("swarms" → "groups", "Swarm" → "Group"),
//!    but not inside an identifier, a file name or a path (`.swarm2`, `swarms/`, `swarm_public_key`,
//!    `--swarms-dir`): a letter, digit, `_`, `-`, `/` or `\` next to it, or a `.` or `:` joined to
//!    more text, keeps it as it is.

use openhydra_agent::SwarmView;

/// Agent messages that point at the command line, and what the app says instead (matched by prefix,
/// case-sensitive; the whole message is replaced).
pub const MAPPED: &[(&str, &str)] = &[
    (
        "rig control is granted with `swarm approve --grant control`",
        "rig control is granted from a request code, not to an online request",
    ),
    ("no member credential stored for swarm", "this computer holds no pass for this group yet"),
    (
        "no control credential stored for swarm",
        "this computer holds no rig-control pass for this group: ask the owner to approve this device for rig control",
    ),
    (
        "no local identity matches the control credential for swarm",
        "this computer's rig-control key isn't the one its pass is for: ask the owner to approve this device for rig control again",
    ),
    ("--grant both is two approvals", "use and control are two approvals: one for each key"),
];

/// Third review (L6): words from another computer (the owner's reason for a refusal, its note on a
/// grant): only the word swap and the dropping of command hints, none of the rewrites meant for this
/// computer's own messages.
pub fn for_app_remote(text: &str) -> String {
    swap_words(&drop_command_hints(text))
}

/// Agent prose as the app says it (see the module's rule): this computer's own agent's messages.
pub fn for_app(text: &str) -> String {
    for (prefix, app) in MAPPED {
        if text.starts_with(prefix) {
            return (*app).to_string();
        }
    }
    let text = no_swarm_key(text);
    let text = drop_command_hints(&text);
    swap_words(&text)
}

/// "no swarm <key> on this node" names a key the reader can't use: said plainly.
fn no_swarm_key(text: &str) -> String {
    match text.strip_prefix("no swarm ").and_then(|r| r.split_once(' ')) {
        Some((key, rest)) if key.len() == 64 && key.bytes().all(|b| b.is_ascii_hexdigit()) && rest == "on this node" => {
            "this group isn't on this computer".to_string()
        }
        _ => text.to_string(),
    }
}

fn is_hint(s: &str) -> bool {
    s.contains('`') || s.split(|c: char| c.is_whitespace() || c == '(').any(|w| w.starts_with("--") && w.len() > 2)
}

/// Step 2 of the rule: command hints out.
fn drop_command_hints(text: &str) -> String {
    if !is_hint(text) {
        return text.to_string();
    }
    // Parenthesised parts with a hint.
    let mut out = String::new();
    let mut rest = text;
    while let Some(open) = rest.find('(') {
        let Some(close) = rest[open..].find(')').map(|c| open + c) else { break };
        let (before, inner) = (&rest[..open], &rest[open..=close]);
        if is_hint(inner) {
            out.push_str(before.strip_suffix(' ').unwrap_or(before));
        } else {
            out.push_str(before);
            out.push_str(inner);
        }
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    // Clauses that still have one.
    if !is_hint(&out) {
        return out.trim().to_string();
    }
    let seps = ["; ", ": ", " — ", ". "];
    let mut parts: Vec<(String, String)> = Vec::new(); // (separator before, clause)
    let mut sep_before = String::new();
    let mut cur = out.as_str();
    loop {
        let next = seps.iter().filter_map(|s| cur.find(s).map(|i| (i, *s))).min_by_key(|(i, _)| *i);
        match next {
            Some((i, s)) => {
                parts.push((sep_before.clone(), cur[..i].to_string()));
                sep_before = s.to_string();
                cur = &cur[i + s.len()..];
            }
            None => {
                parts.push((sep_before.clone(), cur.to_string()));
                break;
            }
        }
    }
    let kept: Vec<(String, String)> = parts.into_iter().filter(|(_, c)| !is_hint(c)).collect();
    let mut s = String::new();
    for (i, (sep, c)) in kept.iter().enumerate() {
        if i > 0 {
            s.push_str(sep);
        }
        s.push_str(c);
    }
    let s = s.trim().trim_end_matches([';', ':', ',', '—']).trim().to_string();
    if s.is_empty() {
        "this can't be done from the app".to_string()
    } else {
        s
    }
}

/// Third review (L6): the parts of `chars` never reworded: a path (from a `/`, `\`, `~/` or `X:\`
/// that starts a word, to the next `: `, quote, `)` or the end: a path may hold spaces) and a quoted
/// part ("…" or “…”: an echo of what someone typed).
fn protected(chars: &[char]) -> Vec<bool> {
    let mut p = vec![false; chars.len()];
    let mut i = 0;
    while i < chars.len() {
        let starts_word = i == 0 || chars[i - 1].is_whitespace() || matches!(chars[i - 1], '(' | '"' | '“');
        let path_start = starts_word
            && (matches!(chars[i], '/' | '\\')
                || (chars[i] == '~' && chars.get(i + 1) == Some(&'/'))
                || (chars[i].is_ascii_alphabetic() && chars.get(i + 1) == Some(&':') && chars.get(i + 2) == Some(&'\\')));
        if path_start {
            let mut j = i;
            while j < chars.len() && !(chars[j] == ':' && chars.get(j + 1).is_some_and(|c| c.is_whitespace()) && j > i + 1) && !matches!(chars[j], '"' | '”' | ')') {
                j += 1;
            }
            p[i..j].iter_mut().for_each(|x| *x = true);
            i = j;
            continue;
        }
        if matches!(chars[i], '"' | '“') {
            let close = if chars[i] == '"' { '"' } else { '”' };
            if let Some(k) = chars[i + 1..].iter().position(|c| *c == close) {
                p[i..=i + 1 + k].iter_mut().for_each(|x| *x = true);
                i += k + 2;
                continue;
            }
        }
        i += 1;
    }
    p
}

/// Step 3 of the rule: "swarm" → "group", whole words only, case kept; never in a path or quote.
fn swap_words(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let guard = protected(&chars);
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let joins_before = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | '/' | '\\' | '.' | ':');
    while i < chars.len() {
        let word: String = chars[i..chars.len().min(i + 5)].iter().collect();
        let case = match word.as_str() {
            "swarm" => Some("group"),
            "Swarm" => Some("Group"),
            "SWARM" => Some("GROUP"),
            _ => None,
        };
        if let Some(repl) = case.filter(|_| !guard[i]) {
            let before_ok = i == 0 || !joins_before(chars[i - 1]);
            let mut end = i + 5;
            let plural = chars.get(end).is_some_and(|c| *c == 's' || *c == 'S');
            if plural {
                end += 1;
            }
            let after_ok = match chars.get(end) {
                None => true,
                Some(c) if c.is_alphanumeric() || matches!(c, '_' | '-' | '/' | '\\') => false,
                Some('.') | Some(':') => chars.get(end + 1).is_none_or(|n| n.is_whitespace() || *n == '"' || *n == ')'),
                Some(_) => true,
            };
            if before_ok && after_ok {
                out.push_str(repl);
                if plural {
                    out.push(if repl == "GROUP" { 'S' } else { 's' });
                }
                i = end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The prose fields of a group's view, as the app says them (machine values untouched).
pub fn view_for_app(mut v: SwarmView) -> SwarmView {
    let fix = |s: &mut Option<String>| {
        if let Some(t) = s.as_mut() {
            *t = for_app(t);
        }
    };
    let fix_remote = |s: &mut Option<String>| {
        if let Some(t) = s.as_mut() {
            *t = for_app_remote(t);
        }
    };
    // Third review (L6): a refusal's tail is the owner's words; the rest of `joining` is ours.
    if let Some(j) = v.joining.as_mut() {
        *j = match j.strip_prefix(openhydra_agent::swarms::JOIN_REFUSED_PREFIX) {
            Some(tail) => format!("{}{}", openhydra_agent::swarms::JOIN_REFUSED_PREFIX, for_app_remote(tail)),
            None => for_app(j),
        };
    }
    fix_remote(&mut v.renew_declined);
    fix_remote(&mut v.grant_note);
    fix(&mut v.publish_problem);
    v
}

/// [`view_for_app`] for a list.
pub fn views_for_app(v: Vec<SwarmView>) -> Vec<SwarmView> {
    v.into_iter().map(view_for_app).collect()
}

/// An error from the agent, as the app says it.
pub fn err_for_app(e: String) -> String {
    for_app(&e)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &str = "ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12ab12";

    /// No whole word "swarm"/"swarms" (any case) left in prose.
    fn has_swarm_word(s: &str) -> bool {
        s.split(|c: char| !c.is_alphanumeric()).any(|w| w.eq_ignore_ascii_case("swarm") || w.eq_ignore_ascii_case("swarms"))
    }

    /// Every agent and network message about a group that can reach the page (agent/src/swarms.rs,
    /// swarm_sync.rs, swarm_backup.rs, the CLI's remote-scope stderr, and membership errors), with
    /// placeholders filled: none keeps the word, none keeps a command hint, and the ones the UI
    /// matches on keep what it matches.
    #[test]
    fn every_agent_message_reads_group_and_keeps_no_command_hint() {
        let messages: Vec<String> = vec![
            openhydra_agent::swarms::RESTORING.to_string(),
            openhydra_agent::swarms::JOINED_AFTER_BACKUP.to_string(),
            openhydra_agent::swarms::AUTO_RENEW_OFF.to_string(),
            format!("invalid swarm public key: \"zz\""),
            "read swarm file: permission denied".into(),
            "parse swarm file: expected value".into(),
            format!("no swarm {KEY} on this node"),
            "create swarms dir: permission denied".into(),
            "encode swarm record: x".into(),
            "the swarms folder is busy (another OpenHydra process holds it); try again".into(),
            "read swarms dir: x".into(),
            "owner record's swarm secret is malformed".into(),
            "seal the swarm secret: x".into(),
            "only the swarm owner changes its key set".into(),
            format!("{KEY} isn't one of this swarm's issuing keys"),
            "only the swarm owner rotates its root".into(),
            "only the swarm owner changes its locator key".into(),
            "only the swarm owner can approve members".into(),
            "only the swarm owner can revoke members".into(),
            "the credential's swarm secret doesn't open with this node's key: x".into(),
            "only the swarm owner changes a member".into(),
            "only the swarm owner moves its secret".into(),
            "only the swarm owner can invite".into(),
            "rig control is granted with `swarm approve --grant control`, not to an online request".into(),
            "only the swarm owner grants claims".into(),
            "only the swarm owner limits a member".into(),
            "only the swarm owner changes its renewals".into(),
            "only the swarm owner renews a member".into(),
            "only the swarm owner changes its catalogue".into(),
            "only the swarm owner reviews proposed names".into(),
            "only the swarm owner backs a swarm up".into(),
            "that backup isn't of a swarm's owner".into(),
            "this swarm is already on this machine".into(),
            "this backup was made before the swarm's root was rotated: restore a newer backup".into(),
            "refused: update OpenHydra to join this swarm: the owner needs this device's keys bound together".into(),
            "this node owns the swarm".into(),
            "only the swarm owner invites".into(),
            "remove swarm file: x".into(),
            "the swarm's key set is too large to send; members can't learn of key changes from the bootstraps".into(),
            "the swarm's catalogue is too large to send (x)".into(),
            "that isn't an OpenHydra swarm backup (too large)".into(),
            "that isn't an OpenHydra swarm backup".into(),
            "that isn't an OpenHydra swarm backup (another format)".into(),
            format!("no member credential stored for swarm {KEY} (are you the owner, or have you not run `swarm accept` yet?)"),
            format!("no control credential stored for swarm {KEY} (enroll a control device: the owner runs `swarm approve --grant control`)"),
            format!("no local identity matches the control credential for swarm {KEY} (bound to {KEY}) — enroll a control device"),
            "--grant both is two approvals: run `swarm approve --grant serve` on the member's consume request and `--grant control` on their control request (each binds a different key)".into(),
            "malformed: key set is for another swarm".into(),
            "malformed: revocation list for another swarm".into(),
            "malformed: blob of another swarm".into(),
            "malformed: swarm catalogue".into(),
            format!("credential signed by an issuing key not trusted for this swarm: {KEY}"),
            "needs update: this swarm requires credential schema 3 or newer (this one is 2); update OpenHydra and join again with a new invite".into(),
            "invite not valid: credential signed by an issuing key not trusted for this swarm: x".into(),
            // A hint with no mapping: the hint goes, the rest stays.
            "this can be changed later; run `swarm rename --label x` to rename the swarm".into(),
            "Swarm owners only (try --swarm-only)".into(),
        ];
        for m in &messages {
            let a = for_app(m);
            assert!(!has_swarm_word(&a), "{m:?} -> {a:?}");
            assert!(!a.contains('`') && !a.split_whitespace().any(|w| w.trim_start_matches('(').starts_with("--")), "a command hint left: {m:?} -> {a:?}");
            assert!(!a.is_empty());
        }
        // The CLI-hint messages read as app instructions.
        assert_eq!(for_app(&messages[23]), "rig control is granted from a request code, not to an online request");
        assert_eq!(for_app(&format!("no swarm {KEY} on this node")), "this group isn't on this computer");
        assert_eq!(for_app("this can be changed later; run `swarm rename --label x` to rename the swarm"), "this can be changed later");
        // Grammar and case.
        assert_eq!(for_app("only the swarm owner backs a swarm up"), "only the group owner backs a group up");
        assert_eq!(for_app("that backup isn't of a swarm's owner"), "that backup isn't of a group's owner");
        assert_eq!(for_app("Swarms and SWARM"), "Groups and GROUP");
        assert_eq!(for_app("the swarm."), "the group.");
        // Not prose: identifiers, files, paths, flags kept as they are.
        for kept in ["read /home/a/.openhydra/swarms/x.json", "abc.swarm2", "swarm_public_key", "openhydra-swarm-backup-v1", "x:swarm:y"] {
            assert_eq!(for_app(kept), kept);
        }
        // A flag is a command hint: dropped whole, never reworded into "--groups-dir".
        assert!(!for_app("use --swarms-dir").contains("groups-dir"));
        // Third review (L6): a path with spaces, and a quoted echo, are never reworded.
        assert_eq!(for_app("read /Users/x/My swarm backup.json: no such file"), "read /Users/x/My swarm backup.json: no such file");
        assert_eq!(for_app("open C:\\Users\\x\\My swarm.json: denied"), "open C:\\Users\\x\\My swarm.json: denied");
        assert_eq!(for_app("no group named \"Our swarm\" in this swarm"), "no group named \"Our swarm\" in this group");
        assert_eq!(for_app("renamed to “Old swarm”"), "renamed to “Old swarm”");
        // The owner's words: the swap and hint dropping only, none of our own rewrites.
        let key = "ab".repeat(32);
        assert_eq!(for_app_remote(&format!("no swarm {key} on this node")), format!("no group {key} on this node"));
        assert_eq!(for_app(&format!("no swarm {key} on this node")), "this group isn't on this computer");
        // An older owner's hint: dropped (the whole sentence carries it), never reworded.
        assert_eq!(for_app_remote("rig control is granted with `swarm approve --grant control`, not to an online request"), "this can't be done from the app");
        assert_eq!(swap_words("read /home/a/.openhydra/swarms/x.json"), "read /home/a/.openhydra/swarms/x.json");
        assert_eq!(swap_words("abc.swarm2 swarm_public_key --swarms-dir"), "abc.swarm2 swarm_public_key --swarms-dir");
        // Joined only before (a name's end, a path's end): kept too.
        assert_eq!(swap_words("my-swarm a/swarm x_swarm openhydra:swarm"), "my-swarm a/swarm x_swarm openhydra:swarm");
    }

    /// What the UI matches on still matches after rewording (desktop/ui/app/s-groups.js, core.js).
    #[test]
    fn what_the_ui_matches_on_is_unchanged() {
        for same in [
            "Cancelled",
            openhydra_agent::swarms::JOIN_INVITE_EXPIRED,
            openhydra_agent::swarms::JOIN_TOO_OLD,
            "refused: not approved",
            "that isn't a group key: it is 64 letters and digits (0–9, a–f)",
            "owner not reachable",
            "waiting for the owner to approve",
        ] {
            assert_eq!(for_app(same), same);
        }
        let joining = for_app("refused: update OpenHydra to join this swarm: the owner needs this device's keys bound together");
        assert!(joining.starts_with("refused:"), "{joining}");
        // The invite-problem patterns (s-groups.js inviteProblem).
        for (msg, pattern) in [
            ("credential expired (expires_at=1 now=2)", "expired"),
            ("unsupported schema version 9", "schema"),
            ("needs update: this swarm requires credential schema 3 or newer (this one is 2); update OpenHydra and join again with a new invite", "needs update"),
            ("signature verification failed", "signature"),
            ("credential signed by an issuing key not trusted for this swarm: k", "not trusted"),
            ("crypto error: not an openhydra:invite: string", "not an openhydra:invite"),
            ("crypto error: cbor: x", "cbor"),
            ("crypto error: base64: x", "base64"),
            ("malformed: invite too large", "malformed"),
            ("malformed: invite too large", "too large"),
            ("crypto error: x", "crypto error"),
        ] {
            assert!(for_app(msg).contains(pattern), "{msg} -> {}", for_app(msg));
        }
    }

    /// Third review (L6): in a view, the owner's words (a refusal's tail, a renewal's reason, a note on
    /// the grant) get only the word swap; this computer's own `joining` text gets the full rule.
    #[test]
    fn a_views_owner_words_get_only_the_swap() {
        let dir = tempfile::tempdir().unwrap();
        let t = openhydra_agent::swarms::now_unix_ms();
        let swarm = openhydra_agent::swarms::create_swarm(dir.path(), "A", 1_000).unwrap().swarm_public_key;
        let inv = openhydra_agent::swarms::create_invite(dir.path(), &swarm, "12D3KooWEL5wQfB4e4Yy3XhQb1fJ1v8RKzMZ6pNnA7c6GmvAEqMq", &[], 3_600_000, false, openhydra_agent::swarms::DEFAULT_MEMBER_CAPS, 0, 0, t).unwrap();
        let m = tempfile::tempdir().unwrap();
        openhydra_agent::swarms::request_join_at(m.path(), &inv, &dir.path().join("j.key"), None, None, "x", t).unwrap();
        let key = "ab".repeat(32);
        let owner_words = format!("no swarm {key} on this node");
        openhydra_agent::swarms::note_join(m.path(), &swarm, &format!("refused: {owner_words}"));
        openhydra_agent::swarms::note_renew_refused(m.path(), &swarm, t, &owner_words);
        let v = view_for_app(openhydra_agent::swarms::list_swarms(m.path()).unwrap().remove(0));
        assert_eq!(v.joining.unwrap(), format!("refused: no group {key} on this node"), "the owner's words: swapped, not rewritten");
        assert_eq!(v.renew_declined.unwrap(), format!("no group {key} on this node"));
    }
}
