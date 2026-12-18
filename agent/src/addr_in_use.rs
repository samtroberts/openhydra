// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! A helper that can't listen because another program holds the address says so in a way the app
//! reads without depending on the operating system's wording or on when its last line arrives:
//! it exits with [`EXIT_CODE`], after a line [`MARKER`]`<address>` (confirmation run 11 Dec,
//! Windows: the app read the helper's last lines once, as it saw the exit, looking for English error
//! text, and never said "Another program … is using …" there).
//!
//! The bind sites ([`note`]) record the address when the error is `ErrorKind::AddrInUse` (macOS
//! `EADDRINUSE` 48, Linux 98, Windows `WSAEADDRINUSE` 10048, in any language); `main` reports it.

use std::sync::OnceLock;

/// The exit status of a helper that couldn't listen because the address is taken (`EX_TEMPFAIL`:
/// try again later). No other path of the agent exits with it.
pub const EXIT_CODE: i32 = 75;

/// The line a helper writes, followed by the address, before it exits with [`EXIT_CODE`].
pub const MARKER: &str = "openhydra-agent: address in use: ";

static NOTED: OnceLock<String> = OnceLock::new();

/// At a bind site: if `e` says the address is taken, remember `addr` (the first one taken counts).
pub fn note(addr: &str, e: &std::io::Error) {
    if e.kind() == std::io::ErrorKind::AddrInUse {
        let _ = NOTED.set(addr.to_string());
    }
}

/// The address a bind found taken in this process, if one did.
pub fn noted() -> Option<&'static str> {
    NOTED.get().map(String::as_str)
}

/// The address in a helper's [`MARKER`] line among `lines` (the app's kept lines may start with a
/// time), the last one if several.
pub fn address_in<'a>(lines: impl IntoIterator<Item = &'a str>) -> Option<String> {
    lines
        .into_iter()
        .filter_map(|l| l.find(MARKER).map(|i| l[i + MARKER.len()..].trim().to_string()))
        .filter(|a| !a.is_empty())
        .last()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_marker_is_found_with_or_without_a_time_in_front() {
        assert_eq!(address_in(["x", "openhydra-agent: address in use: 127.0.0.1:16527"]), Some("127.0.0.1:16527".into()));
        assert_eq!(address_in(["2026-12-11T04:59:03Z openhydra-agent: address in use: 127.0.0.1:9465\r"]), Some("127.0.0.1:9465".into()));
        assert_eq!(address_in(["openhydra-agent: gateway on 127.0.0.1:1: Address already in use (os error 48)"]), None);
        assert_eq!(address_in(["openhydra-agent: address in use: "]), None);
    }

    #[test]
    fn only_an_address_in_use_error_is_noted() {
        // (One process-wide slot: this test only checks that other kinds are ignored.)
        note("127.0.0.1:1", &std::io::Error::from(std::io::ErrorKind::PermissionDenied));
        assert_ne!(noted(), Some("127.0.0.1:1"));
    }
}
