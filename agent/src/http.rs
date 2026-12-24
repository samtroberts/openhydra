// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The live HTTP transport: a [`reqwest`] blocking client implementing
//! [`HttpClient`](crate::adapter::HttpClient).
//!
//! Blocking (not async) so it drops straight into the sync adapter trait; the async
//! gateway (R1) will call it via `spawn_blocking`. Streaming is real — `post_stream`
//! hands back a `BufReader::lines()` iterator over the response body, so Ollama's
//! newline-delimited chunks are pulled as they arrive rather than buffered.

use std::io::BufRead;
use std::time::Duration;

use reqwest::blocking::Client;

use crate::adapter::{AdapterError, HttpClient};

thread_local! {
    /// Set while this thread runs [`probing`]: its requests only look for an engine.
    static PROBING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` as a probe: a request in it that finds nothing listening (refused, or timed out) is
/// logged at debug level instead of as a warning. Engine detection asks every standard port, and
/// most have no engine on them: a warning for each filled the log seven lines a scan (live test
/// 7 Dec, report D defect 8). Requests that serve answers are never wrapped, and keep warning.
/// Per thread, and restored afterwards (also on a panic), so it nests.
pub fn probing<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROBING.with(|p| p.set(self.0));
        }
    }
    let _restore = Restore(PROBING.with(|p| p.replace(true)));
    f()
}

/// Whether this thread is inside [`probing`].
pub fn is_probing() -> bool {
    PROBING.with(|p| p.get())
}

/// Whether a failed request is only a probe finding nothing there (logged at debug level).
fn quiet_failure(probing: bool, connect: bool, timeout: bool) -> bool {
    probing && (connect || timeout)
}

/// `url` as a log may show it: scheme, host and port, nothing that could carry a key.
pub(crate) fn url_for_log(url: &reqwest::Url) -> String {
    // `host_str` writes an IPv6 address in brackets, as a URL does.
    let host = url.host_str().unwrap_or("");
    match url.port() {
        Some(p) => format!("{}://{host}:{p}", url.scheme()),
        None => format!("{}://{host}", url.scheme()),
    }
}

/// Log a failed request: where it went (`url`, already [`url_for_log`]'s) and the error without its
/// URL. Tests see each line on the thread that logged it ([`testing::take_logged`]), whatever
/// `tracing`'s dispatch does under a parallel test run.
fn log_failed(quiet: bool, url: &str, error: &dyn std::fmt::Display) {
    #[cfg(test)]
    testing::LOGGED.with(|l| l.borrow_mut().push(format!("{} {} url={url} error={error}", if quiet { "DEBUG" } else { "WARN" }, if quiet { "engine probe: nothing answering" } else { "engine request failed" })));
    if quiet {
        tracing::debug!(%url, error = %error, "engine probe: nothing answering");
    } else {
        tracing::warn!(%url, error = %error, "engine request failed");
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::cell::RefCell;

    thread_local! {
        /// What [`super::log_failed`] logged on this thread, as one line each.
        pub static LOGGED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    /// Take what this thread has logged of failed requests so far.
    pub fn take_logged() -> Vec<String> {
        LOGGED.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
}

fn http_err(e: reqwest::Error) -> AdapterError {
    // Without the engine's URL: an error's text reaches the consumer that asked, and where this
    // provider's engine listens is its own business (review 11 Nov: replies named
    // `http://127.0.0.1:8080/...`). The operator's own log keeps it.
    // At warning level: the default log shows warnings, and without the address an operator
    // couldn't tell which engine failed (review 11 Nov). A probe that finds nothing listening is
    // not a failure worth a warning ([`probing`]).
    //
    // M3 (review 23 Dec): logged as scheme, host and port only. A URL's path, query and user part
    // can hold an API key (a Solana RPC provider's), and reqwest's own text names the whole URL.
    let shown = e.url().map(url_for_log);
    let quiet = quiet_failure(is_probing(), e.is_connect(), e.is_timeout());
    let e = e.without_url();
    if let Some(url) = shown {
        log_failed(quiet, &url, &e);
    }
    // reqwest's text for a timeout doesn't say so: callers tell timeouts by "timed out" (round 10).
    if e.is_timeout() {
        AdapterError::Http(format!("timed out: {e}"))
    } else if e.is_connect() {
        // Nothing listens there (a stopped engine): said so, as [`AdapterError::engine_gone`] reads it.
        AdapterError::Http(format!("{NOT_LISTENING}: {e}"))
    } else {
        AdapterError::Http(e.to_string())
    }
}

/// The start of the error for a request that found nothing listening at the address (connection
/// refused, or no route there): the engine isn't running there now (18 Dec 2026).
pub const NOT_LISTENING: &str = "nothing answers at that address";

/// The reply itself when it succeeded; else an error that says what the engine said. Replaces
/// `error_for_status`, which dropped the engine's explanation (live 11 Nov: vLLM's "auto tool
/// choice requires --enable-auto-tool-choice" became a bare "400 Bad Request").
fn ok_or_status(resp: reqwest::blocking::Response) -> Result<reqwest::blocking::Response, AdapterError> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    // At most 8 KB of it (review 11 Nov: reading the whole body could wait on a stream for minutes).
    let mut raw = Vec::new();
    let _ = std::io::Read::read_to_end(&mut std::io::Read::take(resp, 8192), &mut raw);
    Err(status_error(status.as_u16(), status.canonical_reason().unwrap_or(""), &String::from_utf8_lossy(&raw)))
}

/// `HTTP status client error (400 Bad Request): <what the engine said>` (the prefix as reqwest
/// words it, which callers match on).
pub(crate) fn status_error(code: u16, reason: &str, body: &str) -> AdapterError {
    let kind = if (400..500).contains(&code) { "client" } else { "server" };
    let said = engine_message(body);
    let head = format!("HTTP status {kind} error ({code} {reason})");
    AdapterError::Http(if said.is_empty() { head } else { format!("{head}: {said}") })
}

/// Whether a word of an engine's message names where something listens: a URL, `localhost`, an IP
/// address, or `host:port` (review 11 Nov: "Cannot connect to host 10.0.0.5:8001" got through).
fn names_a_place(word: &str) -> bool {
    let w = word.trim_matches(|c: char| matches!(c, '(' | ')' | ',' | ';' | '"' | '\'' | '.' | '<' | '>')).replace(['[', ']'], "");
    let w = w.as_str();
    if w.contains("://") || w.to_ascii_lowercase().contains("localhost") {
        return true;
    }
    if w.parse::<std::net::IpAddr>().is_ok() || w.parse::<std::net::SocketAddr>().is_ok() {
        return true;
    }
    // `host:port`, `10.0.0.5:8001`, `[::1]:8080` (the last also caught above once trimmed).
    if let Some((host, port)) = w.rsplit_once(':') {
        if !host.is_empty() && !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) && host.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':')) {
            return true;
        }
    }
    false
}

/// An engine's error body as one short line: its JSON `error` (text, or an object's `message`),
/// `message` or `detail`, else the text itself; at most 300 characters, URLs taken out.
pub(crate) fn engine_message(body: &str) -> String {
    let from_json = serde_json::from_str::<serde_json::Value>(body).ok().and_then(|v| {
        let field = |x: &serde_json::Value| x.as_str().map(str::to_string);
        v.get("error")
            .and_then(|e| field(e).or_else(|| e.get("message").and_then(field)))
            .or_else(|| v.get("message").and_then(field))
            .or_else(|| v.get("detail").and_then(|d| field(d).or_else(|| Some(d.to_string()))))
    });
    // An HTML error page (a proxy's 502) says nothing useful, and may name the server: left out.
    let text = match from_json {
        Some(t) => t,
        None if body.trim_start().starts_with('<') => String::new(),
        None => body.to_string(),
    };
    let words: Vec<&str> = text.split_whitespace().filter(|w| !names_a_place(w)).collect();
    let mut line = words.join(" ");
    if line.chars().count() > 300 {
        line = line.chars().take(299).collect::<String>() + "…";
    }
    line
}

// Per-request total timeouts (A1). reqwest's *blocking* client exposes no idle/read
// timeout, so each request bounds its **total** duration instead — a wedged engine can no
// longer pin a serve worker forever. Values are generous so legitimate work never trips
// them. See docs/CODEBASE_HARDENING_PLAN.md (A1).

/// Quick GETs: detection probes, ComfyUI history poll, image fetch.
const GET_TIMEOUT: Duration = Duration::from_secs(30);
/// Non-streaming POSTs — some engines return a whole completion in the body.
const POST_JSON_TIMEOUT: Duration = Duration::from_secs(120);
/// Streaming completions: a **total** cap (not idle). Local generations finish well inside
/// this; a stalled stream is reclaimed here instead of hanging a worker forever.
const STREAM_TIMEOUT: Duration = Duration::from_secs(600);

/// Production HTTP transport for engine adapters.
pub struct ReqwestClient {
    /// Made when first used: for addresses elsewhere (a proxy set in the environment applies), and
    /// for this computer (never through a proxy). Each starts a thread of its own, so only the ones
    /// used are made.
    remote: std::sync::OnceLock<Result<Client, String>>,
    local: std::sync::OnceLock<Result<Client, String>>,
    connect: Duration,
    headers: reqwest::header::HeaderMap,
    /// The total cap on one streamed request ([`STREAM_TIMEOUT`] unless set).
    stream_timeout: Duration,
}

/// Whether `url` is on this computer: a loopback address, `localhost` or a name under it. A request
/// to one never goes through a proxy (an engine, the app's own ports): reqwest applies `HTTP_PROXY`,
/// `HTTPS_PROXY` and `ALL_PROXY` to loopback too, so a SOCKS or HTTP proxy set for the internet
/// would have received this computer's requests, and failed them (18 Dec 2026).
pub fn on_this_computer(url: &str) -> bool {
    let Some(host) = reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_ascii_lowercase)) else { return false };
    match host.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback(),
        Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback()),
        Err(_) => {
            let d = host.trim_end_matches('.');
            d == "localhost" || d.ends_with(".localhost")
        }
    }
}

/// A blocking client builder for `url`: one for this computer ([`on_this_computer`]) uses no proxy.
pub fn builder_for(url: &str) -> reqwest::blocking::ClientBuilder {
    let b = Client::builder();
    if on_this_computer(url) {
        b.no_proxy()
    } else {
        b
    }
}

impl ReqwestClient {
    /// Build a client with a short connect timeout (the engine is local). Per-request total
    /// timeouts (the module `*_TIMEOUT` consts) bound each call so a wedged engine can't pin
    /// a serve worker forever.
    pub fn new() -> Result<Self, AdapterError> {
        Self::with_connect_timeout(Duration::from_secs(5))
    }

    /// Like [`new`](Self::new), presenting `key` as `Authorization: Bearer <key>` on every request:
    /// for calls to a local gateway that requires its key.
    pub fn with_bearer(key: &str) -> Result<Self, AdapterError> {
        let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|_| AdapterError::Http("gateway key is not a valid header value".into()))?;
        value.set_sensitive(true);
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(reqwest::header::AUTHORIZATION, value);
        Ok(Self::made(Duration::from_secs(5), headers))
    }

    fn made(connect: Duration, headers: reqwest::header::HeaderMap) -> Self {
        Self { remote: Default::default(), local: Default::default(), connect, headers, stream_timeout: STREAM_TIMEOUT }
    }

    /// The client for `url` ([`on_this_computer`]: without a proxy), made when first needed.
    fn client(&self, url: &str) -> Result<&Client, AdapterError> {
        let local = on_this_computer(url);
        let made = if local { &self.local } else { &self.remote };
        made.get_or_init(|| {
            let b = if local { Client::builder().no_proxy() } else { Client::builder() };
            b.connect_timeout(self.connect).default_headers(self.headers.clone()).build().map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| AdapterError::Http(e.clone()))
    }

    /// The total cap on a streamed request through this client. A local gateway bounds its own
    /// streams (30 min to 6 h, by `max_tokens`), so its clients wait as long as it does.
    pub fn with_stream_timeout(mut self, total: Duration) -> Self {
        self.stream_timeout = total;
        self
    }

    /// Like [`new`](Self::new) but with an explicit connect timeout — used by engine
    /// auto-detection, which probes several ports and wants to fail fast on a dead one.
    /// Per-request timeouts still apply, so an adapter built this way serves long streams
    /// fine while a stalled request stays bounded.
    pub fn with_connect_timeout(connect: Duration) -> Result<Self, AdapterError> {
        Ok(Self::made(connect, reqwest::header::HeaderMap::new()))
    }

    /// `POST {url}` with a JSON body, returning the status and body whatever the status: for a
    /// caller that reads an error response's body (a gateway's refusal says why).
    pub fn post_json_any_status(&self, url: &str, body: &str) -> Result<(u16, String), AdapterError> {
        let resp = self.client(url)?
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(POST_JSON_TIMEOUT)
            .send()
            .map_err(http_err)?;
        let status = resp.status().as_u16();
        Ok((status, resp.text().map_err(http_err)?))
    }

    /// Streaming `POST {url}` (an SSE response read line by line, like `post_stream`), except a
    /// non-2xx reply is returned as `Err((status, body))` with its body instead of a bare status
    /// error, so the caller can show why the server refused.
    #[allow(clippy::type_complexity)]
    pub fn post_stream_any_status(
        &self,
        url: &str,
        body: &str,
    ) -> Result<Result<Box<dyn Iterator<Item = Result<String, AdapterError>> + Send>, (u16, String)>, AdapterError> {
        let resp = self.client(url)?
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(self.stream_timeout)
            .send()
            .map_err(http_err)?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Ok(Err((status, resp.text().unwrap_or_default())));
        }
        let reader = std::io::BufReader::new(resp);
        Ok(Ok(Box::new(reader.lines().map(|line| line.map_err(|e| AdapterError::Http(e.to_string()))))))
    }
}

impl HttpClient for ReqwestClient {
    fn get(&self, url: &str) -> Result<String, AdapterError> {
        self.client(url)?
            .get(url)
            .timeout(GET_TIMEOUT)
            .send()
            .map_err(http_err)
            .and_then(ok_or_status)?
            .text()
            .map_err(http_err)
    }

    fn get_status(&self, url: &str) -> Result<u16, AdapterError> {
        Ok(self.client(url)?.get(url).timeout(GET_TIMEOUT).send().map_err(http_err)?.status().as_u16())
    }

    fn get_bytes(&self, url: &str) -> Result<Vec<u8>, AdapterError> {
        Ok(self.client(url)?
            .get(url)
            .timeout(GET_TIMEOUT)
            .send()
            .map_err(http_err)
            .and_then(ok_or_status)?
            .bytes()
            .map_err(http_err)?
            .to_vec())
    }

    fn post_json(&self, url: &str, body: &str) -> Result<String, AdapterError> {
        self.post_json_within(url, body, POST_JSON_TIMEOUT)
    }

    fn post_json_within(&self, url: &str, body: &str, total: Duration) -> Result<String, AdapterError> {
        self.client(url)?
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(total)
            .send()
            .map_err(http_err)
            .and_then(ok_or_status)?
            .text()
            .map_err(http_err)
    }

    fn post_stream(
        &self,
        url: &str,
        body: &str,
    ) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
        self.post_stream_with_headers(url, body, &[])
    }

    fn delete_json(&self, url: &str, body: &str) -> Result<String, AdapterError> {
        self.client(url)?
            .delete(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(POST_JSON_TIMEOUT)
            .send()
            .map_err(http_err)
            .and_then(ok_or_status)?
            .text()
            .map_err(http_err)
    }

    fn get_with_headers(&self, url: &str, headers: &[(&str, &str)]) -> Result<String, AdapterError> {
        let mut req = self.client(url)?.get(url).timeout(GET_TIMEOUT);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        req.send()
            .map_err(http_err)
            .and_then(ok_or_status)?
            .text()
            .map_err(http_err)
    }

    fn post_json_with_headers(
        &self,
        url: &str,
        body: &str,
        headers: &[(&str, &str)],
    ) -> Result<String, AdapterError> {
        let mut req = self.client(url)?
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(POST_JSON_TIMEOUT);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        req.send()
            .map_err(http_err)
            .and_then(ok_or_status)?
            .text()
            .map_err(http_err)
    }

    fn post_stream_with_headers(
        &self,
        url: &str,
        body: &str,
        headers: &[(&str, &str)],
    ) -> Result<Box<dyn Iterator<Item = Result<String, AdapterError>>>, AdapterError> {
        let mut req = self.client(url)?
            .post(url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body.to_string())
            .timeout(STREAM_TIMEOUT);
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let resp = req.send().map_err(http_err).and_then(ok_or_status)?;
        // The Lines iterator owns the BufReader which owns the Response → 'static, so it
        // can be boxed and pulled lazily as chunks arrive.
        let reader = std::io::BufReader::new(resp);
        Ok(Box::new(
            reader
                .lines()
                .map(|line| line.map_err(|e| AdapterError::Http(e.to_string()))),
        ))
    }
}

#[cfg(test)]
mod engine_error_tests {
    use super::*;

    /// Live test 7 Dec (report D defect 8): a probe finding no engine logs at debug level; the same
    /// failure while serving, or any other failure in a probe, still warns. The marker is per thread,
    /// nests, and is restored after a panic.
    #[test]
    fn a_probe_that_finds_nothing_is_quiet_and_the_marker_is_scoped() {
        assert!(quiet_failure(true, true, false) && quiet_failure(true, false, true));
        assert!(!quiet_failure(false, true, false), "serving requests keep warning");
        assert!(!quiet_failure(true, false, false), "a probe that got a bad answer still warns");
        assert!(!is_probing());
        let inner = probing(|| probing(is_probing) && is_probing());
        assert!(inner && !is_probing());
        assert!(!std::thread::spawn(is_probing).join().unwrap());
        let _ = std::panic::catch_unwind(|| probing(|| panic!("boom")));
        assert!(!is_probing(), "restored after a panic");
        // A real probe of a closed port fails as a connection failure, which a probe keeps quiet.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let client = ReqwestClient::with_connect_timeout(Duration::from_secs(1)).unwrap();
        let url = format!("http://127.0.0.1:{port}/");
        let err = client.client(&url).unwrap().get(&url).send().unwrap_err();
        assert!(quiet_failure(true, err.is_connect(), err.is_timeout()), "{err}");
    }

    /// Review 11 Nov: the engine's explanation is kept, its address never.
    #[test]
    fn an_engine_refusal_says_why_and_never_where() {
        let vllm = r#"{"object":"error","message":"\"auto\" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set","type":"BadRequestError","code":400}"#;
        let AdapterError::Http(m) = status_error(400, "Bad Request", vllm) else { panic!() };
        assert!(m.starts_with("HTTP status client error (400 Bad Request): "), "{m}");
        assert!(m.contains("--enable-auto-tool-choice"), "{m}");
        let AdapterError::Http(m) = status_error(503, "Service Unavailable", r#"{"error":{"message":"loading model, see http://127.0.0.1:8080/health"}}"#) else { panic!() };
        assert!(m.starts_with("HTTP status server error (503") && !m.contains("127.0.0.1") && m.contains("loading model"), "{m}");
        assert_eq!(engine_message(r#"{"detail":"Not Found"}"#), "Not Found");
        // Addresses in other forms, and HTML pages, are left out too (review 11 Nov).
        assert_eq!(engine_message("Cannot connect to host 10.0.0.5:8001 ssl:default"), "Cannot connect to host ssl:default");
        assert_eq!(engine_message("dial localhost:11434 failed ([::1]:8080)"), "dial failed");
        assert_eq!(engine_message("<html><body>502 Bad Gateway nginx/1.25</body></html>"), "");
        assert_eq!(engine_message("context length 4096 exceeded"), "context length 4096 exceeded");
        assert_eq!(engine_message("plain   text\n reply"), "plain text reply");
        assert_eq!(engine_message(&"x ".repeat(400)).chars().count(), 300);
        let AdapterError::Http(m) = status_error(400, "Bad Request", "") else { panic!() };
        assert_eq!(m, "HTTP status client error (400 Bad Request)");
    }

    /// M3 (review 23 Dec): a request that fails logs where it went as scheme, host and port only:
    /// an RPC endpoint's key (in its path, query or user part) never reaches the log, nor the error.
    ///
    /// The log is read from what `log_failed` hands `tracing`, captured on this thread, not from a
    /// `tracing` subscriber scoped to this thread: under a full parallel run on Windows that
    /// subscriber was handed nothing (rig run, 24 Dec), so the test said nothing about the scrub.
    #[test]
    fn a_failed_request_logs_no_key_from_its_url() {
        let client = ReqwestClient::new().unwrap();
        // A port nothing listens on: one just given back.
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let _ = testing::take_logged();
        let err = client.post_json(&format!("http://alice:pw-SECRET@127.0.0.1:{port}/v2/path-SECRET?api-key=query-SECRET"), "{}").unwrap_err();
        let logged = testing::take_logged();
        assert_eq!(logged.len(), 1, "one line for the failed request: {logged:?}; error: {err}");
        let text = &logged[0];
        assert!(text.starts_with(&format!("WARN engine request failed url=http://127.0.0.1:{port} error=")), "log: {text:?}; error: {err}");
        assert!(!text.contains("SECRET") && !text.contains("alice"), "{text}");
        assert!(!err.to_string().contains("SECRET") && !err.to_string().contains("alice"), "{err}");
        // The scrub itself, on every part of a URL that can carry a key.
        for (url, shown) in [
            ("https://alice:pw-SECRET@rpc.example.com/v2/key-SECRET?api-key=SECRET#SECRET", "https://rpc.example.com"),
            ("https://rpc.example.com:8899/SECRET", "https://rpc.example.com:8899"),
            ("http://[::1]:8899/?k=SECRET", "http://[::1]:8899"),
        ] {
            assert_eq!(url_for_log(&reqwest::Url::parse(url).unwrap()), shown);
        }
    }
}
