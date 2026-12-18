// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! A UTF-8 byte-order mark at the start of a JSON file in the data folder (Windows run 10 Dec, D6:
//! an editor saved `desktop.json` with one, it was read as damaged, and every setting went back to
//! its default). JSON parsers refuse it, so every reader of those files drops it first.

/// `s` without a leading UTF-8 byte-order mark.
pub fn strip(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

/// `b` without a leading UTF-8 byte-order mark (`EF BB BF`).
pub fn strip_bytes(b: &[u8]) -> &[u8] {
    b.strip_prefix(b"\xEF\xBB\xBF".as_slice()).unwrap_or(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOM: &str = "\u{feff}";

    /// Every JSON file the agent reads from the data folder is read with a leading BOM.
    #[test]
    fn data_folder_files_are_read_with_a_leading_bom() {
        assert_eq!(strip("\u{feff}{}"), "{}");
        assert_eq!(strip_bytes(b"\xEF\xBB\xBF{}"), b"{}");
        assert_eq!(strip("{}"), "{}");
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str, json: &str| {
            let p = dir.path().join(name);
            std::fs::write(&p, format!("{BOM}{json}")).unwrap();
            p
        };
        // Share policy.
        let p = at("share-policy.json", r#"{"version":3,"mode":"list","models":["m"]}"#);
        assert!(crate::SharePolicy::load(&p).unwrap().models.iter().any(|m| m == "m"));
        // Cards, and their fallback choices.
        let p = at("cards.json", "[]");
        assert!(crate::cards::read_cards_file(&p).is_ok());
        let p = at("card-prefs.json", r#"{"fallback":{"m":"never"}}"#);
        assert_eq!(crate::cards::read_card_prefs(&p).fallback.len(), 1);
        // Found sources.
        let p = at("model-sources.json", r#"{"version":2,"found":{"ollama":{"m":"ollama:library/m@1"}}}"#);
        assert_eq!(crate::source_links::read_file(&p).len(), 1);
        // Made cards: a list with a BOM isn't "damaged".
        let p = at("made-cards.json", r#"{"version":2,"cards":[]}"#);
        assert_ne!(crate::made_cards::read(&p, None, 0).state, "damaged");
    }
}
