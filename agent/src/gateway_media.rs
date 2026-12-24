// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The OpenAI image and speech routes (18 Dec 2026): `POST /v1/images/generations` and
//! `POST /v1/audio/speech`, so a tool written for OpenAI's API makes pictures and sound on the
//! network by changing its address.
//!
//! A media provider is asked exactly as a chat asks it (and as the app's Create tab does): one user
//! message holding the prompt, through [`spawn_dispatch`], so everything that guards a chat guards
//! these too (the key and rate limits on the routes, the AUP floor on the prompt, the generation
//! backstop, cards, private swarms, "this computer only", avoid lists, authenticity floors, credits
//! and receipts) and nothing on the wire changes: a released v0.3.25 provider answers them as it
//! answers the app. Its reply carries the media as a markdown link to an inline `data:` URL; the
//! one picture or sound is taken out of it ([`crate::media::extract`]) and returned in OpenAI's
//! shape, or the request fails. The model must make that kind of media by its name
//! ([`crate::media::kind_of_model`]): any other is refused before anything is sent.
//!
//! What the request asks that no provider can honour today is either refused up front (more than
//! one picture, streaming, a negative prompt, a speed, formats nothing makes) or, where OpenAI's
//! own SDKs always send it, accepted, left out, and named in the [`IGNORED_HEADER`] response header
//! (a size, a voice). Never silently wrong: the reply says the picture's real size and format, and
//! a format asked for that the model didn't make is an error, not a mislabelled file.
//!
//! Shapes from OpenAI's OpenAPI document (`openai/openai-openapi` 2.3.0, commit 1c2902a, 18 Dec
//! 2026) and the request code of the official SDKs (openai-python v3.73.0, openai-node v7.78.0).

use super::*;
use crate::media::{self, Media, MediaKind};

/// The response header naming the request's fields this gateway accepted and didn't honour
/// (comma-separated), e.g. `size, quality` or `voice`.
pub const IGNORED_HEADER: &str = "x-openhydra-ignored";

/// The longest image prompt, in characters: OpenAI's limit for `prompt`.
pub const MAX_IMAGE_PROMPT_CHARS: usize = 32_000;
/// The longest speech input, in characters: OpenAI's limit for `input`.
pub const MAX_SPEECH_INPUT_CHARS: usize = 4_096;

/// What a request for more than one picture is told (the app's Create tab says the same).
pub const NO_MANY: &str = "n must be 1: providers currently make the same picture for the same words, so more than \
    one would be copies of the first. Ask once per picture.";

/// An OpenAI-shaped error with its `param` and `code`.
fn media_error(status: StatusCode, message: &str, etype: &str, param: Option<&str>, code: Option<&str>) -> Response {
    (status, Json(json!({ "error": { "message": message, "type": etype, "param": param, "code": code } }))).into_response()
}

fn bad(message: &str, param: &str) -> Response {
    media_error(StatusCode::BAD_REQUEST, message, "invalid_request_error", Some(param), None)
}

/// `POST /v1/images/generations` fields. Others (OpenAI's `svg`, `frame_count`, …) are ignored.
#[derive(Debug, Deserialize)]
pub(super) struct ImageRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    n: Option<i64>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    stream: Option<bool>,
    /// Not OpenAI's: refused (it can't reach a provider today).
    #[serde(default)]
    negative_prompt: Option<Value>,
    #[serde(default)]
    quality: Option<Value>,
    #[serde(default)]
    style: Option<Value>,
    #[serde(default)]
    background: Option<Value>,
    #[serde(default)]
    moderation: Option<Value>,
    #[serde(default)]
    output_compression: Option<Value>,
    #[serde(default)]
    partial_images: Option<Value>,
    #[serde(default)]
    user: Option<Value>,
    #[serde(default)]
    safety_identifier: Option<Value>,
    /// OpenHydra's own options, as on a chat (`fallback`, `avoid`, `here`).
    #[serde(default)]
    openhydra: Option<OpenHydraOptions>,
}

/// `POST /v1/audio/speech` fields.
#[derive(Debug, Deserialize)]
pub(super) struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<String>,
    #[serde(default)]
    voice: Option<Value>,
    #[serde(default)]
    instructions: Option<Value>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f64>,
    #[serde(default)]
    stream_format: Option<String>,
    #[serde(default)]
    openhydra: Option<OpenHydraOptions>,
}

/// Whether an optional field was given a value that asks for something (not null, not `auto`).
fn given(v: &Option<Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"),
        Some(_) => true,
    }
}

/// The model to dispatch for a request of kind `want`: the one named, when its name says it makes
/// that kind; `openhydra/auto` when none is named (or `auto`). A model of another kind, or whose
/// kind can't be told from its name, is refused here, before anything is sent.
fn media_model(state: &AppState, model: Option<&str>, want: MediaKind) -> Result<String, Response> {
    let Some(m) = model.map(str::trim).filter(|m| !m.is_empty()) else {
        return Ok(AUTO_MODEL_ID.to_string());
    };
    if is_auto_model(m) {
        return Ok(m.to_string());
    }
    let refuse = |why: String| Err(bad(&why, "model"));
    if state.byok.provider_for(m).is_some() {
        return refuse(format!("`{m}` is a hosted chat model, not one that {}. Name one that does, or leave model out.", want.makes()));
    }
    match media::kind_of_model(m) {
        Some(k) if k == want => Ok(m.to_string()),
        Some(MediaKind::Video) => refuse(format!(
            "`{m}` makes video, which this route doesn't return (a video route is planned). Name a model that {}, or leave model out.",
            want.makes()
        )),
        Some(k) => refuse(format!("`{m}` {}, not what this route returns. Name a model that {}, or leave model out.", k.makes(), want.makes())),
        None => refuse(format!(
            "`{m}` is a chat model by its name, so this request wasn't sent. Name a model that {} (OpenHydra reads the kind from \
             the name: {}), or leave model out to use the best one reachable.",
            want.makes(),
            match want {
                MediaKind::Image => "Flux, SDXL, a Stable Diffusion checkpoint, or a name with \"image\"",
                MediaKind::Audio => "a name with \"audio\", \"music\" or \"ace-step\"",
                MediaKind::Video => "a name with \"video\"",
            }
        )),
    }
}

/// The reply when `auto` found no model of `kind`: the models of that kind it could use instead, or
/// that there are none.
pub(super) fn no_media_model_message(kind: MediaKind, known: &[String]) -> String {
    let of_kind: Vec<&String> = known.iter().filter(|m| media::kind_of_model(m) == Some(kind)).collect();
    if of_kind.is_empty() {
        return format!(
            "no model that {} is reachable on the network now (OpenHydra reads the kind from a model's name). Try again once a provider shares one.",
            kind.makes()
        );
    }
    let mut list: Vec<String> = of_kind.iter().take(10).map(|m| format!("`{m}`")).collect();
    if of_kind.len() > list.len() {
        list.push("…".to_string());
    }
    format!(
        "openhydra/auto found no model that {} it can trust (none from your own device, an imported card, or a provider \
         you've used or verified before). Name one to choose it yourself: {}",
        kind.makes(),
        list.join(", ")
    )
}

/// A provider's whole reply to a media request.
struct Reply {
    content: String,
    summary: Box<ServeSummary>,
    /// The model that answered (`auto`'s next choice, when its first failed).
    model: String,
    rerouted: bool,
    wall: std::time::Duration,
    ttft: std::time::Duration,
}

/// Read a media request's reply whole, at most [`media::MAX_MEDIA_REPLY_CHARS`] of it (past that the
/// request fails and the worker is let go, which stops the serve), recording it as a chat's is.
async fn collect(mut rx: EventRx, mut model: String, started: std::time::Instant, metrics: &Metrics) -> Result<Reply, Response> {
    let mut rerouted = false;
    let mut content = String::new();
    let mut ttft: Option<std::time::Duration> = None;
    let mut outcome: Option<Result<Box<ServeSummary>, (String, ErrorClass, Option<Value>)>> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            GatewayEvent::Delta(t) => {
                ttft.get_or_insert_with(|| started.elapsed());
                if content.len() + t.len() > media::MAX_MEDIA_REPLY_CHARS {
                    let m = format!("the provider's reply is larger than the {} MiB a picture or sound may be", media::MAX_MEDIA_BYTES / (1024 * 1024));
                    outcome = Some(Err((m, (StatusCode::BAD_GATEWAY, "upstream_error"), None)));
                    break;
                }
                content.push_str(&t);
            }
            GatewayEvent::Done(s) => outcome = Some(Ok(s)),
            GatewayEvent::Error(m, class, details) => outcome = Some(Err((m, class, details))),
            GatewayEvent::Rerouted(m) => {
                model = m;
                rerouted = true;
            }
            // A whole reply carries its payment in its `openhydra` block.
            GatewayEvent::PaidAnswer(_) => {}
        }
    }
    match outcome {
        Some(Ok(summary)) => {
            let wall = started.elapsed();
            log_completion(&summary, wall);
            metrics.record_completion(summary.tokens, wall, summary.discover_ns, summary.proxy_roundtrip_ns, summary.streamed);
            let e = &summary.metrics.engine;
            metrics.record_model(served_label(&summary, &model), &summary.provider, ttft.or(Some(wall)), e.eval_count, e.eval_duration_ns);
            Ok(Reply { content, summary, model, rerouted, wall, ttft: ttft.unwrap_or(wall) })
        }
        Some(Err((m, (status, etype), details))) => {
            metrics.record_error();
            let mut body = error_body(&m, etype, details);
            body["param"] = Value::Null;
            Err((status, Json(json!({ "error": body }))).into_response())
        }
        None => Err(media_error(StatusCode::INTERNAL_SERVER_ERROR, "gateway worker produced no result", "internal_error", None, None)),
    }
}

/// The one media item of `kind` in a reply, or the error response that says why there is none.
fn media_of(reply: &Reply, kind: MediaKind, metrics: &Metrics) -> Result<Media, Response> {
    media::extract(&reply.content, kind).map_err(|e| {
        metrics.record_error();
        tracing::warn!(model = %reply.model, why = ?std::mem::discriminant(&e), "a media reply held no usable media");
        media_error(
            StatusCode::BAD_GATEWAY,
            &format!("`{}` answered, but its reply {}, so nothing is returned.", reply.model, e.message()),
            "upstream_error",
            None,
            Some("no_media"),
        )
    })
}

/// Add the route, model and ignored-fields headers to a media response.
fn finish(mut resp: Response, reply: &Reply, route: Route, ignored: &[&str]) -> Response {
    if !ignored.is_empty() {
        if let Ok(v) = axum::http::HeaderValue::from_str(&ignored.join(", ")) {
            resp.headers_mut().insert(IGNORED_HEADER, v);
        }
    }
    let resp = if reply.rerouted { mark_auto_fallback(resp, &reply.model) } else { resp };
    with_route(resp, &reply.model, route)
}

/// The request's own options as a chat's: "this computer only" becomes the header, the others are
/// passed to [`spawn_dispatch`].
fn options(headers: &mut axum::http::HeaderMap, o: Option<OpenHydraOptions>) -> (Option<String>, Vec<String>) {
    let o = o.unwrap_or_default();
    if o.here {
        headers.insert(HERE_HEADER, axum::http::HeaderValue::from_static("1"));
    }
    (o.fallback, o.avoid)
}

/// `POST /v1/images/generations`: one picture, as `b64_json` (or, asked for `url`, a `data:` URL).
pub(super) async fn images_generations(
    State(state): State<AppState>,
    mut headers: axum::http::HeaderMap,
    body: Result<Json<ImageRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(rej) => return media_error(StatusCode::BAD_REQUEST, &rej.body_text(), "invalid_request_error", None, None),
    };
    let prompt = req.prompt.clone().unwrap_or_default();
    if prompt.trim().is_empty() {
        return bad("missing required field: prompt", "prompt");
    }
    if prompt.chars().count() > MAX_IMAGE_PROMPT_CHARS {
        return bad(&format!("prompt is longer than {MAX_IMAGE_PROMPT_CHARS} characters"), "prompt");
    }
    match req.n {
        None | Some(1) => {}
        Some(n) if !(1..=10).contains(&n) => return bad("n must be between 1 and 10", "n"),
        Some(_) => return bad(NO_MANY, "n"),
    }
    if req.stream == Some(true) {
        return bad("stream isn't supported here: the picture is returned whole, in one response", "stream");
    }
    let want_url = match req.response_format.as_deref().map(str::trim) {
        None | Some("b64_json") => false,
        Some("url") => true,
        Some(_) => return bad("response_format must be b64_json or url", "response_format"),
    };
    let output_format = match req.output_format.as_deref().map(|f| f.trim().to_ascii_lowercase()) {
        None => None,
        Some(f) if matches!(f.as_str(), "png" | "jpeg" | "webp" | "gif") => Some(f),
        Some(f) if f == "svg" => return bad("output_format svg isn't made here: models on the network make bitmaps (png, jpeg, webp, gif)", "output_format"),
        Some(_) => return bad("output_format must be png, jpeg, webp or gif", "output_format"),
    };
    if given(&req.negative_prompt) {
        return bad(
            "negative_prompt isn't carried to providers (a request carries one prompt), so it was refused rather than \
             left out: say what you don't want in the prompt, or send the request without it",
            "negative_prompt",
        );
    }
    let model = match media_model(&state, req.model.as_deref(), MediaKind::Image) {
        Ok(m) => m,
        Err(r) => return r,
    };
    // Accepted for OpenAI's clients, which send them, and not honoured: named in the reply.
    let mut ignored: Vec<&str> = Vec::new();
    if req.size.as_deref().is_some_and(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto")) {
        ignored.push("size");
    }
    for (name, v) in [
        ("quality", &req.quality),
        ("style", &req.style),
        ("background", &req.background),
        ("moderation", &req.moderation),
        ("output_compression", &req.output_compression),
        ("partial_images", &req.partial_images),
        ("user", &req.user),
        ("safety_identifier", &req.safety_identifier),
    ] {
        if given(v) {
            ignored.push(name);
        }
    }
    let (fallback, avoid) = options(&mut headers, req.openhydra);
    let messages = vec![ChatMessage { role: "user".into(), content: prompt, ..Default::default() }];
    let (model, route, rx, started) =
        match spawn_dispatch(&state, &headers, &model, false, None, messages, None, None, Vec::new(), None, fallback, avoid, true, Some(MediaKind::Image)).await {
            Ok(v) => v,
            Err(e) => return dispatch_err_openai(e),
        };
    let reply = match collect(rx, model.clone(), started, &state.metrics).await {
        Ok(r) => r,
        Err(resp) => return with_route(resp, &model, route),
    };
    let pic = match media_of(&reply, MediaKind::Image, &state.metrics) {
        Ok(p) => p,
        Err(resp) => return finish(resp, &reply, route, &ignored),
    };
    if output_format.as_deref().is_some_and(|f| f != pic.format()) {
        let m = format!(
            "`{}` made a {} picture, and this gateway doesn't convert pictures: ask for output_format {} or leave it out.",
            reply.model,
            pic.format(),
            pic.format()
        );
        return finish(media_error(StatusCode::BAD_REQUEST, &m, "invalid_request_error", Some("output_format"), Some("format_unavailable")), &reply, route, &ignored);
    }
    use base64::Engine as _;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&pic.bytes);
    let item = if want_url { json!({ "url": format!("data:{};base64,{b64}", pic.mime) }) } else { json!({ "b64_json": b64 }) };
    let mut body = json!({
        "created": unix_now(),
        "data": [item],
        "model": reply.model,
        "output_format": pic.format(),
        "openhydra": openhydra_block(&reply.summary, reply.wall, reply.ttft),
    });
    if let Some((w, h)) = pic.size {
        body["size"] = json!(format!("{w}x{h}"));
    }
    finish(Json(body).into_response(), &reply, route, &ignored)
}

/// `POST /v1/audio/speech`: the sound itself, with its media type.
pub(super) async fn audio_speech(
    State(state): State<AppState>,
    mut headers: axum::http::HeaderMap,
    body: Result<Json<SpeechRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(rej) => return media_error(StatusCode::BAD_REQUEST, &rej.body_text(), "invalid_request_error", None, None),
    };
    let input = req.input.clone().unwrap_or_default();
    if input.trim().is_empty() {
        return bad("missing required field: input", "input");
    }
    if input.chars().count() > MAX_SPEECH_INPUT_CHARS {
        return bad(&format!("input is longer than {MAX_SPEECH_INPUT_CHARS} characters"), "input");
    }
    // The format asked for: the model's own when none is; never converted.
    let format = match req.response_format.as_deref().map(|f| f.trim().to_ascii_lowercase()) {
        None => None,
        Some(f) if matches!(f.as_str(), "mp3" | "opus" | "flac" | "wav") => Some(f),
        Some(f) if matches!(f.as_str(), "aac" | "pcm") => {
            return bad(
                &format!("no model on the network makes {f}, and this gateway doesn't convert sound: ask for mp3, opus, flac or wav, or leave response_format out to get the model's own format"),
                "response_format",
            )
        }
        Some(_) => return bad("response_format must be mp3, opus, aac, flac, wav or pcm", "response_format"),
    };
    if req.speed.is_some_and(|s| (s - 1.0).abs() > 1e-9) {
        return bad("speed can't be honoured: models on the network make sound at their own pace. Leave it out (or 1.0).", "speed");
    }
    match req.stream_format.as_deref().map(str::trim) {
        None | Some("audio") => {}
        Some("sse") => return bad("stream_format sse isn't supported here: the sound is returned whole, as audio", "stream_format"),
        Some(_) => return bad("stream_format must be audio or sse", "stream_format"),
    }
    let model = match media_model(&state, req.model.as_deref(), MediaKind::Audio) {
        Ok(m) => m,
        Err(r) => return r,
    };
    // `voice` is required by OpenAI's API and its SDKs, and no model here takes one: accepted, named.
    let mut ignored: Vec<&str> = Vec::new();
    if given(&req.voice) {
        ignored.push("voice");
    }
    if given(&req.instructions) {
        ignored.push("instructions");
    }
    let (fallback, avoid) = options(&mut headers, req.openhydra);
    let messages = vec![ChatMessage { role: "user".into(), content: input, ..Default::default() }];
    let (model, route, rx, started) =
        match spawn_dispatch(&state, &headers, &model, false, None, messages, None, None, Vec::new(), None, fallback, avoid, true, Some(MediaKind::Audio)).await {
            Ok(v) => v,
            Err(e) => return dispatch_err_openai(e),
        };
    let reply = match collect(rx, model.clone(), started, &state.metrics).await {
        Ok(r) => r,
        Err(resp) => return with_route(resp, &model, route),
    };
    let sound = match media_of(&reply, MediaKind::Audio, &state.metrics) {
        Ok(s) => s,
        Err(resp) => return finish(resp, &reply, route, &ignored),
    };
    let made = if sound.is_opus() { "opus" } else { sound.format() };
    if let Some(f) = format.filter(|f| f != made) {
        let m = format!(
            "`{}` made {made} sound, and this gateway doesn't convert sound: ask for response_format {made} or leave it out (you asked for {f}).",
            reply.model
        );
        return finish(media_error(StatusCode::BAD_REQUEST, &m, "invalid_request_error", Some("response_format"), Some("format_unavailable")), &reply, route, &ignored);
    }
    let resp = ([(axum::http::header::CONTENT_TYPE, sound.mime)], sound.bytes).into_response();
    finish(resp, &reply, route, &ignored)
}

/// `POST /v1/images/edits`, `/v1/images/variations`, `/v1/audio/transcriptions` and
/// `/v1/audio/translations`: not supported (a request carries no picture or sound to a provider
/// today), said in OpenAI's error shape. The body isn't read.
pub(super) async fn not_supported(uri: axum::http::Uri) -> Response {
    media_error(
        StatusCode::BAD_REQUEST,
        &format!(
            "POST {} isn't supported by this gateway: a request can't currently carry a picture or sound to a provider. \
             Supported: POST /v1/images/generations and POST /v1/audio/speech.",
            uri.path()
        ),
        "invalid_request_error",
        None,
        Some("unsupported_route"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{AdapterError, DetectedModel, ServeOutcome};
    use crate::media::tests::{link, png};
    use base64::Engine as _;
    use std::sync::Mutex;

    const IMAGE_MODEL: &str = "sdxl-test";
    const AUDIO_MODEL: &str = "ace-step-test";
    const CHAT_MODEL: &str = "qwen3:8b";

    fn flac() -> Vec<u8> {
        [b"fLaC".as_slice(), &[0, 0, 0, 34, 1, 2, 3]].concat()
    }

    /// A media provider's engine, answering as the ComfyUI adapter does (a released v0.3.25 one
    /// writes exactly this: one markdown link to a `data:` URL), or with a hostile reply when the
    /// prompt names one. Records each (model, prompt) it was asked.
    struct Fake {
        seen: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl EngineAdapter for Fake {
        fn engine_name(&self) -> &'static str {
            "comfyui"
        }
        fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
            Ok([IMAGE_MODEL, AUDIO_MODEL, CHAT_MODEL]
                .iter()
                .map(|m| DetectedModel {
                    engine_ref: m.to_string(),
                    canonical_id: m.to_string(),
                    family: "comfyui-workflow".into(),
                    params: String::new(),
                    quant: String::new(),
                    size_bytes: 0,
                    weight_digest: String::new(),
                    tool_calling: Default::default(),
                    decision: Default::default(),
                })
                .collect())
        }
        fn serve_stream(&self, r: &InferenceRequest, on: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
            let prompt = r.messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
            self.seen.lock().unwrap().push((r.model_ref.clone(), prompt.clone()));
            let pic = link("image/png", &png(512, 512));
            let reply = match prompt.as_str() {
                "remote" => "![x](https://example.com/a.png)".to_string(),
                "svg" => link("image/svg+xml", b"<svg onload=alert(1)>"),
                "two" => format!("{pic}\n{pic}"),
                "bad64" => "![x](data:image/png;base64,iVBOR***)".to_string(),
                "chat" => "Here is a llama.".to_string(),
                "sound" => format!("[song.flac](data:audio/flac;base64,{})", base64::engine::general_purpose::STANDARD.encode(flac())),
                "fail" => return Err(AdapterError::Http("comfyui generation failed: no detail".into())),
                _ if r.model_ref == AUDIO_MODEL => {
                    format!("[song.flac](data:audio/flac;base64,{})", base64::engine::general_purpose::STANDARD.encode(flac()))
                }
                _ => pic,
            };
            on(&reply);
            Ok(ServeOutcome { tokens: 20, done: true, ..Default::default() })
        }
    }

    fn start_net(dir: &std::path::Path) -> NetworkHandle {
        openhydra_network::node::disable_mdns();
        NetworkHandle::start(openhydra_network::node::NodeConfig {
            identity_path: dir.join("id.key"),
            listen_addrs: vec!["/ip4/127.0.0.1/tcp/0".into()],
            bootstrap_peers: vec![],
            enable_peer_relay: false,
            enable_connection_reversal: false,
            pcp_gateway: None,
            public_relays: openhydra_network::relay::PublicRelays::Off,
            reserve_relays: openhydra_network::relay::ReservePolicy::AllRelays,
            consumer_connection: openhydra_network::on_demand::ConsumerConnection::Held,
            provides: false,
        })
        .unwrap()
    }

    /// A consumer network whose own provider (on another node on this machine) runs [`Fake`]. Blocking.
    fn with_provider(dirs: &(tempfile::TempDir, tempfile::TempDir)) -> (NetworkHandle, String, Arc<Mutex<Vec<(String, String)>>>) {
        let cnet = start_net(dirs.0.path());
        let pnet = start_net(dirs.1.path());
        let me = pnet.libp2p_peer_id().to_string();
        let until = std::time::Instant::now() + Duration::from_secs(10);
        let addr = loop {
            match pnet.status().unwrap().listen_addrs.into_iter().find(|a| a.starts_with("/ip4/127.0.0.1/tcp/")) {
                Some(a) => break a,
                None => {
                    assert!(std::time::Instant::now() < until, "no listen address");
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(
            crate::provider::Provider::new(Fake { seen: Arc::clone(&seen) }, pnet)
                .with_shared_models([IMAGE_MODEL, AUDIO_MODEL, CHAT_MODEL])
                .with_self_consumer(Some(cnet.libp2p_peer_id().to_string())),
        );
        let _ = provider.announce_models();
        std::thread::spawn(move || provider.run_inbound(Duration::from_millis(20), Duration::from_secs(3600), 2));
        cnet.pin_peer_addrs(&me, &[addr]).unwrap();
        (cnet, me, seen)
    }

    /// Serve the gateway over `net` on a loopback port.
    async fn serve(net: NetworkHandle, self_provider: Option<String>, key: Option<&str>, aup: AupPolicy, limits: RateLimitConfig) -> u16 {
        let app = router(
            net,
            Arc::new(EconomyStats::default()),
            Arc::new(crate::status::TransferStats::default()),
            key.map(str::to_string),
            None,
            aup,
            limits,
            false,
            ByokConfig::empty(),
            EmbeddingConfig::empty(),
            self_provider,
            true,
            None,
            None,
            None,
            None,
            Vec::new(),
            None,
            None,
            false,
            openhydra_protocol::trust::AssurancePolicy::OPEN,
            None,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>()).await });
        port
    }

    /// A gateway with no provider behind it.
    async fn bare(key: Option<&str>, aup: AupPolicy, limits: RateLimitConfig) -> (u16, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let net = start_net(dir.path());
        (serve(net, None, key, aup, limits).await, dir)
    }

    struct Answer {
        status: u16,
        headers: reqwest::header::HeaderMap,
        bytes: Vec<u8>,
    }

    impl Answer {
        fn json(&self) -> Value {
            serde_json::from_slice(&self.bytes).unwrap_or(Value::Null)
        }
        fn header(&self, name: &str) -> String {
            self.headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("").to_string()
        }
        fn error(&self) -> (String, String, Value, Value) {
            let e = &self.json()["error"];
            (e["message"].as_str().unwrap_or("").into(), e["type"].as_str().unwrap_or("").into(), e["param"].clone(), e["code"].clone())
        }
    }

    async fn post(port: u16, path: &str, headers: &[(&str, &str)], body: &str) -> Answer {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut req = client.post(format!("http://127.0.0.1:{port}{path}")).header("content-type", "application/json").body(body.to_string());
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let resp = req.send().await.unwrap();
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        Answer { status, headers, bytes: resp.bytes().await.unwrap().to_vec() }
    }

    fn b64(s: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD.decode(s).unwrap()
    }

    /// The whole path, over a real network to a provider on this machine: the exact requests the
    /// official SDKs send, each parameter, a chat model named, replies with no media and hostile ones.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_media_routes_go_to_a_media_provider_and_return_only_its_media() {
        let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (cnet, me, seen) = tokio::task::block_in_place(|| with_provider(&dirs));
        let port = serve(cnet, Some(me), None, AupPolicy::default(), RateLimitConfig::disabled()).await;
        let here = [(HERE_HEADER, "1")];

        // openai-python `client.images.generate(model=…, prompt=…, n=1, size="1024x1024")` (the
        // reference's own example): b64_json, the picture's real size and format, `size` named as
        // not honoured.
        let a = post(port, "/v1/images/generations", &[], &format!(r#"{{"model":"{IMAGE_MODEL}","prompt":"a llama","n":1,"size":"1024x1024"}}"#)).await;
        assert_eq!(a.status, 200, "{}", String::from_utf8_lossy(&a.bytes));
        let v = a.json();
        assert_eq!(b64(v["data"][0]["b64_json"].as_str().unwrap()), png(512, 512));
        assert!(v["data"][0].get("url").is_none() && v["created"].as_u64().unwrap() > 0);
        assert_eq!((v["size"].as_str(), v["output_format"].as_str(), v["model"].as_str()), (Some("512x512"), Some("png"), Some(IMAGE_MODEL)));
        assert_eq!(v["openhydra"]["tokens"], 20);
        assert_eq!(a.header(IGNORED_HEADER), "size");
        assert_eq!((a.header(ROUTE_HEADER).as_str(), a.header(MODEL_HEADER).as_str()), ("requested", IMAGE_MODEL));
        assert_eq!(seen.lock().unwrap().last().cloned(), Some((IMAGE_MODEL.to_string(), "a llama".to_string())), "the prompt, as one user message");

        // openai-node `client.images.generate({ prompt, model })` with no model at all (the Python
        // SDK sends none unless given): the best reachable image model, never the chat model beside it.
        for body in [r#"{"prompt":"a llama"}"#.to_string(), r#"{"prompt":"a llama","model":"openhydra/auto"}"#.to_string()] {
            let a = post(port, "/v1/images/generations", &[], &body).await;
            assert_eq!(a.status, 200, "{body}: {}", String::from_utf8_lossy(&a.bytes));
            assert_eq!((a.header(ROUTE_HEADER).as_str(), a.json()["model"].as_str()), ("auto:own-machine; image", Some(IMAGE_MODEL)));
        }

        // url: a data: URL (the gateway hosts no files).
        let a = post(port, "/v1/images/generations", &here, &format!(r#"{{"model":"{IMAGE_MODEL}","prompt":"a llama","response_format":"url","quality":"high","style":"vivid"}}"#)).await;
        let url = a.json()["data"][0]["url"].as_str().unwrap().to_string();
        assert!(url.starts_with("data:image/png;base64,") && a.json()["data"][0].get("b64_json").is_none());
        assert_eq!(b64(url.trim_start_matches("data:image/png;base64,")), png(512, 512));
        assert_eq!(a.header(IGNORED_HEADER), "quality, style");
        // A format asked for that the model didn't make: an error, never a mislabelled picture.
        let a = post(port, "/v1/images/generations", &here, &format!(r#"{{"model":"{IMAGE_MODEL}","prompt":"a llama","output_format":"jpeg"}}"#)).await;
        assert_eq!((a.status, a.error().2, a.error().3), (400, json!("output_format"), json!("format_unavailable")), "{:?}", a.error());
        let a = post(port, "/v1/images/generations", &here, &format!(r#"{{"model":"{IMAGE_MODEL}","prompt":"a llama","output_format":"png"}}"#)).await;
        assert_eq!(a.status, 200);

        // openai-python `client.audio.speech.create(model=…, voice="alloy", input=…)` (Accept:
        // application/octet-stream): the sound itself, with its real type; `voice` named.
        let a = post(port, "/v1/audio/speech", &[("accept", "application/octet-stream")], &format!(r#"{{"input":"a calm song","model":"{AUDIO_MODEL}","voice":"alloy"}}"#)).await;
        assert_eq!(a.status, 200, "{}", String::from_utf8_lossy(&a.bytes));
        assert_eq!((a.header("content-type").as_str(), a.bytes.clone()), ("audio/flac", flac()));
        assert_eq!(a.header(IGNORED_HEADER), "voice");
        // No model: the audio model, by auto.
        let a = post(port, "/v1/audio/speech", &[], r#"{"input":"a calm song","voice":"alloy","response_format":"flac"}"#).await;
        assert_eq!((a.status, a.header(ROUTE_HEADER).as_str()), (200, "auto:own-machine; audio"));
        let a = post(port, "/v1/audio/speech", &here, &format!(r#"{{"input":"a calm song","model":"{AUDIO_MODEL}","voice":"alloy","response_format":"mp3"}}"#)).await;
        assert_eq!((a.status, a.error().2, a.error().3), (400, json!("response_format"), json!("format_unavailable")), "{:?}", a.error());
        assert!(a.error().0.contains("made flac sound"), "{:?}", a.error());

        // A model of the wrong kind is refused before anything is sent.
        let before = seen.lock().unwrap().len();
        for (path, model, words) in [
            ("/v1/images/generations", CHAT_MODEL, "is a chat model by its name"),
            ("/v1/images/generations", AUDIO_MODEL, "makes sound"),
            ("/v1/images/generations", "wan2.1-t2v-1.3b", "makes video"),
            ("/v1/audio/speech", CHAT_MODEL, "is a chat model by its name"),
            ("/v1/audio/speech", IMAGE_MODEL, "makes pictures"),
        ] {
            let field = if path.contains("images") { "prompt" } else { "input" };
            let a = post(port, path, &here, &format!(r#"{{"model":"{model}","{field}":"a llama","voice":"alloy"}}"#)).await;
            let (m, t, p, _) = a.error();
            assert!(a.status == 400 && m.contains(words) && t == "invalid_request_error" && p == json!("model"), "{model} on {path}: {m}");
        }
        assert_eq!(seen.lock().unwrap().len(), before, "nothing was sent");

        // Replies with no usable media: an error, and nothing of the reply passed on.
        for (prompt, words) in [
            ("remote", "pointed to a file elsewhere"),
            ("svg", "image/svg+xml"),
            ("two", "more than the one"),
            ("bad64", "malformed"),
            ("chat", "held no picture or sound"),
            ("sound", "wrong kind of media"),
            ("fail", "couldn't finish the answer"),
        ] {
            let a = post(port, "/v1/images/generations", &here, &format!(r#"{{"model":"{IMAGE_MODEL}","prompt":"{prompt}"}}"#)).await;
            let text = String::from_utf8_lossy(&a.bytes).to_string();
            assert!(a.status == 502 && text.contains(words), "{prompt}: {} {text}", a.status);
            assert!(!text.contains("example.com") && !text.contains("<svg") && !text.contains("onload") && !text.contains("iVBOR") && !text.contains("a llama"), "{prompt}: {text}");
        }
    }

    /// Each parameter that can't be honoured, refused before anything is sent (no provider needed).
    #[tokio::test]
    async fn what_cant_be_honoured_is_refused_up_front() {
        let (port, _dir) = bare(None, AupPolicy::default(), RateLimitConfig::disabled()).await;
        let long = "x".repeat(MAX_IMAGE_PROMPT_CHARS + 1);
        let long_input = "x".repeat(MAX_SPEECH_INPUT_CHARS + 1);
        let img = "/v1/images/generations";
        let tts = "/v1/audio/speech";
        for (path, body, param, words) in [
            (img, r#"{"model":"sdxl"}"#.to_string(), "prompt", "missing required field: prompt"),
            (img, r#"{"prompt":"   "}"#.to_string(), "prompt", "missing required field: prompt"),
            (img, format!(r#"{{"prompt":"{long}"}}"#), "prompt", "longer than 32000"),
            (img, r#"{"prompt":"a","n":2}"#.to_string(), "n", "n must be 1"),
            (img, r#"{"prompt":"a","n":10}"#.to_string(), "n", "n must be 1"),
            (img, r#"{"prompt":"a","n":0}"#.to_string(), "n", "between 1 and 10"),
            (img, r#"{"prompt":"a","n":11}"#.to_string(), "n", "between 1 and 10"),
            (img, r#"{"prompt":"a","stream":true}"#.to_string(), "stream", "stream isn't supported"),
            (img, r#"{"prompt":"a","response_format":"jpeg"}"#.to_string(), "response_format", "b64_json or url"),
            (img, r#"{"prompt":"a","output_format":"svg"}"#.to_string(), "output_format", "bitmaps"),
            (img, r#"{"prompt":"a","output_format":"tiff"}"#.to_string(), "output_format", "png, jpeg, webp or gif"),
            (img, r#"{"prompt":"a","negative_prompt":"blurry"}"#.to_string(), "negative_prompt", "isn't carried"),
            (img, r#"{"prompt":"a","model":"qwen3:8b"}"#.to_string(), "model", "chat model"),
            (img, r#"{"prompt":"a","model":"llama3.2:3b"}"#.to_string(), "model", "chat model"),
            (tts, r#"{"model":"ace-step","voice":"alloy"}"#.to_string(), "input", "missing required field: input"),
            (tts, format!(r#"{{"input":"{long_input}"}}"#), "input", "longer than 4096"),
            (tts, r#"{"input":"a","speed":1.5}"#.to_string(), "speed", "speed can't be honoured"),
            (tts, r#"{"input":"a","stream_format":"sse"}"#.to_string(), "stream_format", "isn't supported"),
            (tts, r#"{"input":"a","response_format":"aac"}"#.to_string(), "response_format", "makes aac"),
            (tts, r#"{"input":"a","response_format":"pcm"}"#.to_string(), "response_format", "makes pcm"),
            (tts, r#"{"input":"a","response_format":"ogg"}"#.to_string(), "response_format", "must be mp3"),
            (tts, r#"{"input":"a","model":"tts-1","voice":"alloy"}"#.to_string(), "model", "chat model"),
        ] {
            let a = post(port, path, &[], &body).await;
            let (m, t, p, _) = a.error();
            assert!(a.status == 400 && t == "invalid_request_error" && p == json!(param) && m.contains(words), "{path} {}: {} {m} {p}", &body[..body.len().min(60)], a.status);
        }
        // Not JSON: OpenAI's shape too.
        let a = post(port, img, &[], "not json").await;
        assert_eq!((a.status, a.error().1.as_str()), (400, "invalid_request_error"));
        // Passing validation with nothing on the network: a plain 503 that says so.
        let a = post(port, img, &[], r#"{"prompt":"a llama","speed":1}"#).await;
        assert_eq!(a.status, 503, "{:?}", a.error());
        assert!(a.error().0.contains("no model that makes pictures is reachable"), "{:?}", a.error());
        let a = post(port, tts, &[], r#"{"input":"a song","speed":1.0,"voice":{"id":"voice_1234"}}"#).await;
        assert!(a.status == 503 && a.error().0.contains("no model that makes sound"), "{:?}", a.error());
    }

    /// Edits, variations, transcriptions and translations: a plain "not supported" in OpenAI's shape.
    #[tokio::test]
    async fn the_routes_not_built_say_so() {
        let (port, _dir) = bare(None, AupPolicy::default(), RateLimitConfig::disabled()).await;
        for path in ["/v1/images/edits", "/v1/images/variations", "/v1/audio/transcriptions", "/v1/audio/translations"] {
            let a = post(port, path, &[], "{}").await;
            let (m, t, _, code) = a.error();
            assert!(a.status == 400 && t == "invalid_request_error" && code == json!("unsupported_route") && m.contains(path) && m.contains("isn't supported"), "{path}: {} {m}", a.status);
        }
    }

    /// The key, the rate limit and the AUP floor guard these routes as they guard a chat.
    #[tokio::test]
    async fn the_key_the_rate_limit_and_the_aup_floor_apply() {
        let key = format!("oh-{}", "ad".repeat(32));
        let (port, _dir) = bare(Some(&key), AupPolicy::default(), RateLimitConfig::disabled()).await;
        let bearer = format!("Bearer {key}");
        for path in ["/v1/images/generations", "/v1/audio/speech", "/v1/images/edits"] {
            assert_eq!(post(port, path, &[], r#"{"prompt":"a","input":"a"}"#).await.status, 401, "{path} without the key");
            assert_ne!(post(port, path, &[("authorization", &bearer)], r#"{"prompt":"a","input":"a"}"#).await.status, 401, "{path} with it");
            // A web page can't reach them through the open gateway either.
        }
        let (open, _d) = bare(None, AupPolicy::default(), RateLimitConfig::disabled()).await;
        assert_eq!(post(open, "/v1/images/generations", &[("origin", "https://evil.example")], r#"{"prompt":"a"}"#).await.status, 403);

        let limits = RateLimitConfig { rps: 0.001, burst: 1.0, max_inflight: 0, max_tracked: 100 };
        let (port, _dir2) = bare(None, AupPolicy::default(), limits).await;
        assert_ne!(post(port, "/v1/images/generations", &[], r#"{"prompt":"a"}"#).await.status, 429, "the one the bucket holds");
        let a = post(port, "/v1/audio/speech", &[], r#"{"input":"a"}"#).await;
        assert_eq!((a.status, a.error().1.as_str()), (429, "rate_limit_exceeded"));

        let aup = AupPolicy { denied_substrings: vec!["forbidden-thing".into()], ..AupPolicy::permissive() };
        let (port, _dir3) = bare(None, aup, RateLimitConfig::disabled()).await;
        for (path, body) in [("/v1/images/generations", r#"{"prompt":"a forbidden-thing"}"#), ("/v1/audio/speech", r#"{"input":"a forbidden-thing"}"#)] {
            let a = post(port, path, &[], body).await;
            assert!(a.status == 400 && a.error().1 == "invalid_request_error" && !a.error().0.contains("no model"), "{path}: {} {:?}", a.status, a.error());
        }
    }

    /// A reply past the cap ends the request (and lets the worker go) rather than being held.
    #[tokio::test]
    async fn a_reply_past_the_cap_fails_and_lets_the_worker_go() {
        // Room for one delta: the third waits until the reader takes the second, which crosses the cap.
        let (tx, rx) = tokio::sync::mpsc::channel::<GatewayEvent>(1);
        let half = "A".repeat(media::MAX_MEDIA_REPLY_CHARS / 2 + 1);
        let sender = tokio::spawn(async move {
            for _ in 0..3 {
                if tx.send(GatewayEvent::Delta(half.clone())).await.is_err() {
                    return true;
                }
            }
            false
        });
        let metrics = Metrics::new();
        let read = tokio::time::timeout(Duration::from_secs(20), collect(rx, "m".into(), std::time::Instant::now(), &metrics)).await.expect("the reader ends");
        let Err(resp) = read else { panic!("over the cap") };
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 16).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("larger than the 48 MiB"));
        assert!(tokio::time::timeout(Duration::from_secs(5), sender).await.unwrap().unwrap(), "the worker sees the reader gone");
    }

    #[test]
    fn auto_chooses_among_models_of_the_kind_asked_for() {
        let kp = |model: &str| openhydra_network::types::KnownProvider { model_id: model.into(), libp2p_peer_id: "me".into(), ..Default::default() };
        let c = crate::consumer::AutoCandidates {
            // Unsized names: by name alone, `ace-step-v1` would come first for every kind.
            providers: vec![kp("qwen-chat"), kp("flux1-dev"), kp("ace-step-v1")],
            self_provider: Some("me".into()),
            ..Default::default()
        };
        let pick = |media| pick_auto(&of_kind(&c, media), None, AutoNeeds { tools: false, media }).map(|(m, _)| m);
        assert_eq!(pick(Some(MediaKind::Image)), Ok("flux1-dev".into()));
        assert_eq!(pick(Some(MediaKind::Audio)), Ok("ace-step-v1".into()));
        assert_eq!(pick(None), Ok("qwen-chat".into()), "a chat never goes to a picture or sound model");
        assert_eq!(pick(Some(MediaKind::Video)), Err(AutoMiss::Nothing));
        assert!(no_media_model_message(MediaKind::Image, &["qwen3:8b".into(), "flux1-dev".into()]).contains("`flux1-dev`"));
        assert!(!no_media_model_message(MediaKind::Image, &["qwen3:8b".into(), "flux1-dev".into()]).contains("qwen3"));
    }
}
