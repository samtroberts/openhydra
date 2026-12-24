// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! OpenAI Responses API (`POST /v1/responses`), for clients that speak only it: Codex has used
//! nothing else since 0.95 (Feb 2026). Like `/v1/messages` it is a translation onto the same
//! route as `/v1/chat/completions`: the request becomes the internal chat message list and tool
//! definitions, goes through `spawn_dispatch`, and the reply is re-shaped into Responses events.
//!
//! What a request carries, as Codex 0.172 sends it (captured 26 Nov): no `instructions`, the
//! system prompt as `developer` messages in `input`, then `user` messages; earlier turns as
//! `message` / `function_call` / `function_call_output` items (`reasoning` items too, which we
//! drop: they are encrypted for OpenAI's own models); `function` tools, a `namespace` tool
//! holding more functions, and hosted tools (`web_search`) no engine of ours runs. `store` is
//! false and the whole conversation is sent every turn, so no response is kept here.
//!
//! What Codex reads back: `response.output_text.delta` for live text, `response.output_item.done`
//! for each finished item (the assistant message, each `function_call`), and
//! `response.completed` (or `response.incomplete` / `response.failed`), whose `response.id` it
//! requires. The other events of the sequence are sent too, for other Responses clients.

use super::*;

/// `POST /v1/responses` request fields we honour (others ignored).
#[derive(Debug, Deserialize)]
pub(super) struct ResponsesRequest {
    #[serde(default)]
    model: String,
    /// A system prompt given apart from `input`.
    #[serde(default)]
    instructions: Option<String>,
    /// A bare string (one user turn) or a list of items.
    #[serde(default)]
    input: ResponsesInput,
    #[serde(default)]
    tools: Vec<Value>,
    /// `"none"` means no tools for this turn; anything else lets the model choose.
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f64>,
    /// Continue a response the server stored. Nothing is stored here (`store` is ignored), so a
    /// request naming one is refused rather than answered without its conversation.
    #[serde(default)]
    previous_response_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ResponsesInput {
    Text(String),
    Items(Vec<Value>),
}

impl Default for ResponsesInput {
    fn default() -> Self {
        ResponsesInput::Items(Vec::new())
    }
}

/// A function inside a `namespace` tool goes to the engine as `<namespace>__<name>` (engines take
/// one flat list of function names), and comes back split into the item's `namespace` and `name`.
const NAMESPACE_SEP: &str = "__";

/// The text of a `content` value: a string, or the text of its parts (`input_text`,
/// `output_text`, `text`). Images and other parts are dropped: the engines are text engines.
fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        // Separate parts get a blank line between them rather than being run together.
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| match p.get("type").and_then(Value::as_str) {
                Some("input_text" | "output_text" | "text") | None => p.get("text").and_then(Value::as_str),
                _ => None,
            })
            .filter(|t| !t.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    }
}

/// A function call's output (`output`): a string, or content items whose text is joined.
fn output_text(output: Option<&Value>) -> String {
    match output {
        Some(Value::String(s)) => s.clone(),
        Some(v @ Value::Array(_)) => content_text(Some(v)),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// An assistant tool call for the item `name` (in `namespace`, if any).
fn tool_call(call_id: &str, name: &str, namespace: Option<&str>, arguments: String) -> ToolCall {
    let name = match namespace.filter(|n| !n.is_empty()) {
        Some(ns) => format!("{ns}{NAMESPACE_SEP}{name}"),
        None => name.to_string(),
    };
    ToolCall { id: call_id.to_string(), kind: "function".to_string(), function: ToolCallFunction { name, arguments } }
}

/// Add an assistant tool call: to the assistant turn just before (a model's parallel calls are one
/// turn), else as a new assistant turn.
fn push_tool_call(out: &mut Vec<ChatMessage>, call: ToolCall) {
    match out.last_mut() {
        Some(last) if last.role == "assistant" => last.tool_calls.get_or_insert_with(Vec::new).push(call),
        _ => out.push(ChatMessage { role: "assistant".to_string(), tool_calls: Some(vec![call]), ..Default::default() }),
    }
}

/// The request as the internal chat message list. `developer` and `system` messages before the
/// conversation are the system prompt (after `instructions`); one later on is attached to the user
/// turn it follows, as on `/v1/messages` ([`fold_system_turn`]).
fn to_chat_messages(req: &ResponsesRequest) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(i) = req.instructions.as_deref().filter(|i| !i.trim().is_empty()) {
        out.push(ChatMessage::new("system", i));
    }
    let items = match &req.input {
        ResponsesInput::Text(s) => {
            push_user_text(&mut out, s.clone());
            return out;
        }
        ResponsesInput::Items(items) => items,
    };
    let mut reminder_turn = None;
    for item in items {
        // A message item may leave out `type`.
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("message");
        let str_of = |k: &str| item.get(k).and_then(Value::as_str).unwrap_or_default();
        match kind {
            "message" => {
                let mut text = content_text(item.get("content"));
                // Engines here take text only: an image would vanish, and an image-only turn with it
                // (leaving two assistant turns back to back), so the turn says one was there.
                let has_image = item.get("content").and_then(Value::as_array).is_some_and(|parts| {
                    parts.iter().any(|p| matches!(p.get("type").and_then(Value::as_str), Some("input_image" | "image" | "input_file")))
                });
                if has_image && str_of("role") == "user" {
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str("[An image or file was attached here; OpenHydra passes only text to the model.]");
                }
                match str_of("role") {
                    "developer" | "system" => {
                        if fold_system_turn(&mut out, &text) {
                            reminder_turn = out.last().map(|t| (out.len() - 1, t.content.clone()));
                        }
                    }
                    "assistant" => {
                        if !text.is_empty() {
                            out.push(ChatMessage::new("assistant", text));
                        }
                    }
                    _ => {
                        if !text.is_empty() {
                            push_user_text(&mut out, text);
                        }
                    }
                }
            }
            "function_call" => {
                let namespace = item.get("namespace").and_then(Value::as_str);
                push_tool_call(&mut out, tool_call(str_of("call_id"), str_of("name"), namespace, str_of("arguments").to_string()));
            }
            // A freeform tool's call, as a function taking its text as `input`.
            "custom_tool_call" => {
                let args = json!({ "input": str_of("input") }).to_string();
                let namespace = item.get("namespace").and_then(Value::as_str);
                push_tool_call(&mut out, tool_call(str_of("call_id"), str_of("name"), namespace, args));
            }
            "function_call_output" | "custom_tool_call_output" => out.push(ChatMessage {
                role: "tool".to_string(),
                content: output_text(item.get("output")),
                tool_call_id: Some(str_of("call_id").to_string()),
                ..Default::default()
            }),
            // `reasoning` (encrypted for OpenAI's models), hosted tool calls and anything newer:
            // nothing an engine of ours can take.
            _ => {}
        }
    }
    settle_reminder_turn(&mut out, reminder_turn);
    out
}

/// The names a model's tool call is mapped back by: the namespaces flattened into
/// `<namespace>__<name>`, and the freeform (`custom`) tools.
#[derive(Default)]
struct ToolNames {
    namespaces: Vec<String>,
    custom: Vec<String>,
}

/// The request's tools as OpenAI chat `tools`, and the names to map a call back by. `function`
/// tools pass through; a `namespace` tool's functions are flattened under `<namespace>__<name>`;
/// a freeform (`custom`) tool, which takes raw text, becomes a function taking that text as
/// `input` (Codex's `apply_patch` is one, when a model catalog asks for it: see
/// `crate::codex_catalog`), with its grammar in the description; hosted tools (`web_search`, …)
/// are left out, since no engine runs them.
fn to_chat_tools(req: &ResponsesRequest) -> (Vec<Value>, ToolNames) {
    if req.tool_choice.as_ref().and_then(Value::as_str) == Some("none") {
        return (Vec::new(), ToolNames::default());
    }
    let function = |t: &Value, name: String| {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": t.get("description").and_then(Value::as_str).unwrap_or_default(),
                "parameters": t.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
            }
        })
    };
    let (mut tools, mut names) = (Vec::new(), ToolNames::default());
    for t in &req.tools {
        let name = t.get("name").and_then(Value::as_str).unwrap_or_default();
        match t.get("type").and_then(Value::as_str) {
            Some("function") if !name.is_empty() => tools.push(function(t, name.to_string())),
            Some("custom") if !name.is_empty() => {
                names.custom.push(name.to_string());
                tools.push(custom_as_function(t, name));
            }
            Some("namespace") if !name.is_empty() => {
                names.namespaces.push(name.to_string());
                for inner in t.get("tools").and_then(Value::as_array).into_iter().flatten() {
                    let inner_name = inner.get("name").and_then(Value::as_str).unwrap_or_default();
                    if inner.get("type").and_then(Value::as_str) == Some("function") && !inner_name.is_empty() {
                        tools.push(function(inner, format!("{name}{NAMESPACE_SEP}{inner_name}")));
                    }
                }
            }
            _ => {}
        }
    }
    (tools, names)
}

/// A freeform tool as a chat function taking its raw text as `input`. The format it expects (a
/// grammar, for `apply_patch`) goes into the description, which is all a chat model sees of it.
fn custom_as_function(t: &Value, name: &str) -> Value {
    let mut description = t.get("description").and_then(Value::as_str).unwrap_or_default().to_string();
    if let Some(format) = t.get("format").filter(|f| f.get("type").and_then(Value::as_str) == Some("grammar")) {
        let syntax = format.get("syntax").and_then(Value::as_str).unwrap_or("text");
        let definition = format.get("definition").and_then(Value::as_str).unwrap_or_default();
        if !definition.is_empty() {
            description.push_str(&format!("\n\nThe input must follow this {syntax} grammar:\n{definition}"));
        }
    }
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": { "input": { "type": "string", "description": "The tool's input, as raw text." } },
                "required": ["input"],
            },
        }
    })
}

static ITEM_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_item_id(prefix: &str) -> String {
    format!("{prefix}_{}", ITEM_COUNTER.fetch_add(1, Ordering::Relaxed))
}

/// A patch for Codex's `apply_patch` with two unified-diff habits of open models undone, only where
/// the result can't land anywhere but where the model meant (the gateway can't see the file):
///
/// * In an `*** Update File:` section, a unified-diff hunk header with text after it
///   (`@@ -6,2 +6,2 @@ def g():`, git's line above the hunk) becomes Codex's own anchor,
///   `@@ def g():` — but only when the hunk also has context or removed lines (non-blank), which
///   Codex then finds below that anchor. Codex reads whatever follows `@@ ` as a line to find, so
///   the line numbers always failed ("Failed to find context '-6,2 +6,2 @@'").
/// * In an `*** Add File:` section, `@@` lines are dropped: the section holds only `+` lines, and
///   Codex rejects a header there ("is not a valid hunk header").
///
/// Everything else is left as sent, for Codex to refuse loudly rather than apply in the wrong
/// place. Review 26 Nov (twice, with Codex's own applier): a bare `@@` in place of line numbers
/// put the hunk at the first matching context in the file, the wrong one when the code repeats;
/// a hunk of added lines alone went to the end of the file whatever its anchor; and a blank line
/// counted as context placed one at the file's first blank line. A patch that doesn't start with
/// `*** Begin Patch` is left exactly as it is.
fn normalize_apply_patch(input: &str) -> String {
    if !input.trim_start().starts_with("*** Begin Patch") {
        return input.to_string();
    }
    #[derive(PartialEq)]
    enum Section {
        Other,
        Add,
        Update,
    }
    let lines: Vec<&str> = input.split_inclusive('\n').collect();
    let text_of = |line: &str| line.trim_end_matches(['\n', '\r']).to_string();
    let mut section = Section::Other;
    let mut out = String::with_capacity(input.len());
    for (i, line) in lines.iter().enumerate() {
        let text = text_of(line);
        let ending = &line[text.len()..]; // the line's own ending
        if text.starts_with("*** Add File:") {
            section = Section::Add;
        } else if text.starts_with("*** Update File:") {
            section = Section::Update;
        } else if text.starts_with("*** ") && !text.starts_with("*** Move to:") && text != "*** End of File" {
            section = Section::Other;
        } else if text.starts_with("@@") {
            match section {
                Section::Add => continue,
                Section::Update => {
                    if let Some(anchor) = unified_hunk_anchor(&text).filter(|a| !a.is_empty()) {
                        // The hunk's own lines, up to the next header or section: does it have
                        // something Codex finds in the file (a context or removed line, not blank)?
                        let placed = lines[i + 1..]
                            .iter()
                            .map(|l| text_of(l))
                            .take_while(|t| !t.starts_with("@@") && !(t.starts_with("*** ") && t != "*** End of File"))
                            .any(|t| (t.starts_with(' ') || t.starts_with('-')) && !t[1..].trim().is_empty());
                        if placed {
                            out.push_str("@@ ");
                            out.push_str(anchor);
                            out.push_str(ending);
                            continue;
                        }
                    }
                }
                Section::Other => {}
            }
        }
        out.push_str(line);
    }
    out
}

/// For a unified-diff hunk header, `@@ -<n>[,<n>] [+<n>[,<n>]] @@[ <text>]` (the new range is
/// sometimes left out too, `@@ -1,3 @@ def add(a, b):`), the text after the second `@@`, trimmed
/// (empty when there is none). `None` for anything else, Codex's own `@@ <line>` anchors included.
fn unified_hunk_anchor(line: &str) -> Option<&str> {
    fn range(s: &str, sign: char) -> Option<&str> {
        let s = s.strip_prefix(sign)?;
        let digits = s.len() - s.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        if digits == 0 {
            return None;
        }
        let s = &s[digits..];
        match s.strip_prefix(',') {
            Some(rest) => {
                let more = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
                (more > 0).then(|| &rest[more..])
            }
            None => Some(s),
        }
    }
    let s = line.strip_prefix("@@ ")?;
    let s = range(s, '-')?;
    let s = match s.strip_prefix(" @@") {
        Some(rest) => return Some(rest.trim()),
        None => s.strip_prefix(' ')?,
    };
    let s = range(s, '+')?;
    s.strip_prefix(" @@").map(str::trim)
}

/// The output item for a tool call the model made: a `function_call`, with a name we flattened
/// from a namespace split back into `namespace` and `name`; or, for a freeform tool, a
/// `custom_tool_call` carrying the `input` text the model passed.
fn function_call_item(tc: &ToolCall, names: &ToolNames) -> Value {
    let full = tc.function.name.as_str();
    if names.custom.iter().any(|c| c == full) {
        let args = &tc.function.arguments;
        // The text the model passed as `input`; arguments that aren't that shape go as they are.
        let input = serde_json::from_str::<Value>(args)
            .ok()
            .and_then(|v| v.get("input").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_else(|| args.clone());
        let input = if full == "apply_patch" { normalize_apply_patch(&input) } else { input };
        return json!({
            "type": "custom_tool_call", "id": next_item_id("ctc"), "status": "completed",
            "call_id": tc.id, "name": full, "input": input,
        });
    }
    let split = names.namespaces.iter().find_map(|ns| {
        full.strip_prefix(ns.as_str()).and_then(|r| r.strip_prefix(NAMESPACE_SEP)).map(|name| (ns.as_str(), name))
    });
    let mut item = json!({
        "type": "function_call",
        "id": next_item_id("fc"),
        "status": "completed",
        "call_id": tc.id,
        "name": split.map(|(_, n)| n).unwrap_or(full),
        "arguments": tc.function.arguments,
    });
    if let Some((ns, _)) = split {
        item["namespace"] = json!(ns);
    }
    item
}

/// The `response` object as it stands: `status` and its `output` items, with `usage` once done.
fn response_object(id: &str, created: u64, model: &str, status: &str, output: &[Value], summary: Option<&ServeSummary>) -> Value {
    let mut r = json!({
        "id": id, "object": "response", "created_at": created, "status": status,
        "model": model, "output": output,
    });
    if let Some(s) = summary {
        let input = s.metrics.engine.prompt_eval_count;
        r["usage"] = json!({
            "input_tokens": input,
            "input_tokens_details": { "cached_tokens": 0 },
            "output_tokens": s.tokens,
            "output_tokens_details": { "reasoning_tokens": 0 },
            "total_tokens": input + s.tokens,
        });
        r["openhydra"] = anthropic_openhydra(s);
    }
    r
}

/// Translate the internal `GatewayEvent` stream into the Responses event sequence sent to `out`:
/// `response.created` → (`response.output_item.added` → `response.content_part.added` →
/// `response.output_text.delta`* → `…done`) for text → a `function_call` item per tool call →
/// `response.completed` (`response.incomplete` when the engine's token limit cut it; a failure
/// is `response.failed`). Each event carries its `sequence_number`. The client leaving (`out`
/// closed) ends the worker, which drops `rx` so the serve stops (as on the other surfaces).
// The terminal event's `sequence_number` increment is never read.
#[allow(unused_assignments)]
async fn responses_worker(
    model: String,
    names: ToolNames,
    mut rx: EventRx,
    started: std::time::Instant,
    metrics: Arc<Metrics>,
    out: tokio::sync::mpsc::Sender<Value>,
) {
    let (id, created) = (next_item_id("resp"), unix_now());
    let mut seq: u64 = 0;
    let mut model = model;
    macro_rules! send {
        ($v:expr) => {{
            let mut v: Value = $v;
            v["sequence_number"] = json!(seq);
            seq += 1;
            if out.send(v).await.is_err() {
                return;
            }
        }};
    }
    // `response.created` straight away, and a heartbeat while nothing else is sent: Codex gives up
    // on a stream with no event for 300 s ("idle timeout waiting for SSE", then retries the whole
    // inference up to 5 times), and it discards SSE comments, so the keep-alive comments don't
    // count. A tool-call-only reply sends nothing until it is done, which on a slow provider with a
    // long prompt can pass that mark (review 26 Nov, from Codex 0.172's source).
    send!(json!({ "type": "response.created", "response": response_object(&id, created, &model, "in_progress", &[], None) }));
    let mut heartbeat = tokio::time::interval(HEARTBEAT);
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    heartbeat.tick().await; // the first tick is immediate
    let msg_id = next_item_id("msg");
    let mut text = String::new();
    let mut message_open = false;
    let mut ttft: Option<std::time::Duration> = None;
    loop {
        let ev = tokio::select! {
            f = rx.recv() => match f {
                Some(e) => e,
                None => return, // closed without a terminal frame (defensive)
            },
            _ = heartbeat.tick() => {
                send!(json!({ "type": "response.in_progress", "response": response_object(&id, created, &model, "in_progress", &[], None) }));
                continue;
            }
            _ = out.closed() => return,
        };
        match ev {
            // `auto`'s next choice, when its first failed before answering (always before text).
            GatewayEvent::Rerouted(m) => model = m,
            // A paid answer's receipt number (fix round 12): the Responses stream has no place for it.
            GatewayEvent::PaidAnswer(_) => {}
            GatewayEvent::Delta(t) => {
                // The same bound as the other surfaces' buffered replies (round 8 G8-3): the whole
                // text is kept here for the closing events, streamed or not.
                if text.len() + t.len() > MAX_BUFFERED_COMPLETION_BYTES {
                    // A refusal, not an upstream fault: retrying (Codex would, 5 times) generates
                    // the same reply again (review 26 Nov: it said "use streaming" to a stream).
                    let m = format!("the reply passed {} MiB, the most this gateway holds for one response", MAX_BUFFERED_COMPLETION_BYTES >> 20);
                    metrics.record_error();
                    send!(failed_event(&id, created, &model, &m, (StatusCode::PAYLOAD_TOO_LARGE, "too_large"), None));
                    return;
                }
                ttft.get_or_insert_with(|| started.elapsed());
                heartbeat.reset(); // a heartbeat is for when nothing else is sent
                if !message_open {
                    message_open = true;
                    send!(json!({
                        "type": "response.output_item.added", "output_index": 0,
                        "item": { "type": "message", "id": msg_id, "status": "in_progress", "role": "assistant", "content": [] },
                    }));
                    send!(json!({
                        "type": "response.content_part.added", "item_id": msg_id, "output_index": 0, "content_index": 0,
                        "part": { "type": "output_text", "text": "", "annotations": [] },
                    }));
                }
                text.push_str(&t);
                send!(json!({ "type": "response.output_text.delta", "item_id": msg_id, "output_index": 0, "content_index": 0, "delta": t }));
            }
            GatewayEvent::Done(summary) => {
                let wall = started.elapsed();
                log_completion(&summary, wall);
                metrics.record_completion(summary.tokens, wall, summary.discover_ns, summary.proxy_roundtrip_ns, summary.streamed);
                let e = &summary.metrics.engine;
                metrics.record_model(served_label(&summary, &model), &summary.provider, ttft.or(Some(wall)), e.eval_count, e.eval_duration_ns);
                let mut output = Vec::new();
                if message_open {
                    let part = json!({ "type": "output_text", "text": text, "annotations": [] });
                    let item = json!({ "type": "message", "id": msg_id, "status": "completed", "role": "assistant", "content": [part] });
                    send!(json!({ "type": "response.output_text.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "text": text }));
                    send!(json!({ "type": "response.content_part.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "part": part }));
                    send!(json!({ "type": "response.output_item.done", "output_index": 0, "item": item }));
                    output.push(item);
                }
                for tc in &summary.tool_calls {
                    let item = function_call_item(tc, &names);
                    let index = output.len();
                    let mut added = item.clone();
                    added["status"] = json!("in_progress");
                    send!(json!({ "type": "response.output_item.added", "output_index": index, "item": added }));
                    if item["type"] == "custom_tool_call" {
                        send!(json!({
                            "type": "response.custom_tool_call_input.done", "item_id": item["id"], "output_index": index,
                            "input": item["input"],
                        }));
                    } else {
                        send!(json!({
                            "type": "response.function_call_arguments.done", "item_id": item["id"], "output_index": index,
                            "arguments": item["arguments"],
                        }));
                    }
                    send!(json!({ "type": "response.output_item.done", "output_index": index, "item": item }));
                    output.push(item);
                }
                if finish_reason(&summary) == "length" {
                    let mut r = response_object(&id, created, &model, "incomplete", &output, Some(&summary));
                    // The token limit is `max_output_tokens`; a reply the provider stopped short
                    // (it stalled, or the request's credit ran out) is said as such.
                    let reason = if summary.metrics.hit_token_limit { "max_output_tokens" } else { "provider_stopped" };
                    r["incomplete_details"] = json!({ "reason": reason });
                    send!(json!({ "type": "response.incomplete", "response": r }));
                } else {
                    send!(json!({ "type": "response.completed", "response": response_object(&id, created, &model, "completed", &output, Some(&summary)) }));
                }
                return;
            }
            GatewayEvent::Error(m, class, details) => {
                metrics.record_error();
                send!(failed_event(&id, created, &model, &m, class, details));
                return;
            }
        }
    }
}

/// Seconds a client is told to wait before retrying an overloaded or rate-limited request.
const RETRY_AFTER_SECS: u64 = 5;

/// How often the stream sends `response.in_progress` while nothing else happens: well inside
/// Codex's 300 s idle timeout.
const HEARTBEAT: std::time::Duration = std::time::Duration::from_secs(15);

/// The top-level field of a `response.failed` event carrying the HTTP status a non-streaming reply
/// answers with; removed before the event is sent on a stream.
const STATUS_FIELD: &str = "openhydra_status";

/// A `response.failed` event. Its `error.code` is one Codex acts on ([`codex_error_code`]); `type`
/// keeps the gateway's own error type, and `openhydra` its details.
fn failed_event(id: &str, created: u64, model: &str, message: &str, (status, etype): ErrorClass, details: Option<Value>) -> Value {
    let mut r = response_object(id, created, model, "failed", &[], None);
    let code = codex_error_code(status, etype, message);
    r["error"] = json!({ "code": code, "type": etype, "message": message });
    // Codex backs off on overload only when told how long to wait (`ServerDirected`: without a
    // `retry-after` it ends the turn at once; review 26 Nov, Codex 0.172 `responses_retry.rs`).
    if code == "server_is_overloaded" || code == "rate_limit_exceeded" {
        r["error"]["headers"] = json!({ "retry-after": RETRY_AFTER_SECS.to_string() });
    }
    if let Some(d) = details {
        r["error"]["openhydra"] = d;
    }
    json!({ "type": "response.failed", "response": r, STATUS_FIELD: status.as_u16() })
}

/// The `error.code` for a failure, as Codex 0.172 reads it (`codex-api` `responses_error.rs` and
/// `error.rs`): any code it doesn't know is retried, up to 5 times with backoff, each a whole new
/// inference. So: a context overflow is `context_length_exceeded` (Codex records the context as
/// full and ends the turn with that error, rather than retrying a request that can't fit);
/// overload is `server_is_overloaded` and a rate limit `rate_limit_exceeded`, both sent with a
/// `retry-after` so Codex backs off and retries ([`failed_event`]); a refusal that won't change
/// on retry (no provider, a bad request, a policy, a reply too large) is `invalid_prompt`, which
/// Codex shows and stops at; a network error or timeout keeps the gateway's own code and is
/// retried. The gateway has no class of its own for a context
/// overflow (an engine's "maximum context length" error comes back as a provider error), so that is
/// read from the message.
fn codex_error_code(status: StatusCode, etype: &'static str, message: &str) -> &'static str {
    let m = message.to_ascii_lowercase();
    // vLLM / OpenAI ("maximum context length"), llama.cpp ("exceeds the available context size"),
    // Ollama and others' wordings.
    let overflow = [
        "context length",
        "context window",
        "maximum context",
        "context_length_exceeded",
        "prompt is too long",
        "context size",
        "exceeds the context",
        "input is too long",
    ];
    if overflow.iter().any(|p| m.contains(p)) {
        return "context_length_exceeded";
    }
    if etype == "upstream_overloaded" {
        return "server_is_overloaded";
    }
    if status == StatusCode::TOO_MANY_REQUESTS {
        return "rate_limit_exceeded";
    }
    if status.is_client_error() || matches!(etype, "no_provider" | "card_provider_unavailable") {
        return "invalid_prompt";
    }
    etype
}


/// `POST /v1/responses`.
pub(super) async fn responses(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    body: Result<Json<ResponsesRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(rej) => return openai_error(StatusCode::BAD_REQUEST, &rej.body_text(), "invalid_request_error"),
    };
    state.metrics.incr_chat();
    if req.model.trim().is_empty() {
        return openai_error(StatusCode::BAD_REQUEST, "missing required field: model", "invalid_request_error");
    }
    if req.previous_response_id.as_deref().is_some_and(|p| !p.is_empty()) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "previous_response_id isn't supported: this gateway stores no responses, so send the whole conversation in `input`",
            "invalid_request_error",
        );
    }
    if req.max_output_tokens == Some(0) {
        return openai_error(StatusCode::BAD_REQUEST, "max_output_tokens must be at least 1", "invalid_request_error");
    }
    let messages = to_chat_messages(&req);
    if !messages.iter().any(|m| m.role != "system") {
        return openai_error(StatusCode::BAD_REQUEST, "input has no user turn", "invalid_request_error");
    }
    // Gateway commands (`/models`, `/model <id>`, …), as on the other two surfaces: answered here,
    // never sent to a model. Codex sends the words typed as the last user message (after one of its
    // own holding the environment).
    if let Some(cmd) = latest_user_text(&req).and_then(|t| slash::parse(&t)) {
        let reply = handle_slash(&state, &session_key(&headers, state.api_key.as_deref().map(String::as_str)), cmd).await;
        return command_response_responses(&req.model, reply, req.stream);
    }
    let (tools, names) = to_chat_tools(&req);
    let skey = session_key(&headers, state.api_key.as_deref().map(String::as_str));
    let session_pin = state.sessions.get(&skey);
    let (model, route, rx, started) = match spawn_dispatch(
        &state,
        &headers,
        &req.model,
        false,
        session_pin.as_deref(),
        messages,
        req.max_output_tokens,
        req.temperature,
        tools,
        None,
        None,
        Vec::new(),
        !req.stream,
        None,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => return dispatch_err_openai(e),
    };
    let served = model.clone();
    let (etx, mut erx) = tokio::sync::mpsc::channel::<Value>(STREAM_BACKLOG);
    tokio::spawn(responses_worker(model, names, rx, started, state.metrics.clone(), etx));
    let resp = if req.stream {
        let body = ReceiverStream::new(erx).map(|mut v| {
            if let Some(o) = v.as_object_mut() {
                o.remove(STATUS_FIELD);
            }
            let name = v.get("type").and_then(Value::as_str).unwrap_or("message").to_string();
            Ok::<Event, std::convert::Infallible>(Event::default().event(name).data(v.to_string()))
        });
        Sse::new(body).keep_alive(KeepAlive::new().interval(KEEPALIVE_INTERVAL)).into_response()
    } else {
        let mut last: Option<Value> = None;
        while let Some(v) = erx.recv().await {
            last = Some(v);
        }
        buffered_reply(last, &served)
    };
    with_route(resp, &served, route)
}

/// The words of the request's last item, when it is a user message of plain text: where a gateway
/// command would be.
fn latest_user_text(req: &ResponsesRequest) -> Option<String> {
    let text = match &req.input {
        ResponsesInput::Text(s) => s.clone(),
        ResponsesInput::Items(items) => {
            let last = items.last()?;
            let is_user_message = last.get("type").and_then(Value::as_str).unwrap_or("message") == "message"
                && last.get("role").and_then(Value::as_str) == Some("user");
            if !is_user_message {
                return None;
            }
            content_text(last.get("content"))
        }
    };
    (!text.trim().is_empty()).then_some(text)
}

/// A gateway command's reply as a Responses reply: one assistant message, streamed as the usual
/// event sequence or returned whole.
fn command_response_responses(model: &str, text: String, stream: bool) -> Response {
    let (id, created, msg_id) = (next_item_id("resp"), unix_now(), next_item_id("msg"));
    let part = json!({ "type": "output_text", "text": text, "annotations": [] });
    let item = json!({ "type": "message", "id": msg_id, "status": "completed", "role": "assistant", "content": [part] });
    let mut done = response_object(&id, created, model, "completed", std::slice::from_ref(&item), None);
    done["usage"] = json!({ "input_tokens": 0, "output_tokens": 0, "total_tokens": 0 });
    if !stream {
        return Json(done).into_response();
    }
    let mut added = item.clone();
    added["status"] = json!("in_progress");
    added["content"] = json!([]);
    let events = vec![
        json!({ "type": "response.created", "response": response_object(&id, created, model, "in_progress", &[], None) }),
        json!({ "type": "response.output_item.added", "output_index": 0, "item": added }),
        json!({ "type": "response.content_part.added", "item_id": msg_id, "output_index": 0, "content_index": 0, "part": { "type": "output_text", "text": "", "annotations": [] } }),
        json!({ "type": "response.output_text.delta", "item_id": msg_id, "output_index": 0, "content_index": 0, "delta": text }),
        json!({ "type": "response.output_text.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "text": text }),
        json!({ "type": "response.content_part.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "part": part }),
        json!({ "type": "response.output_item.done", "output_index": 0, "item": item }),
        json!({ "type": "response.completed", "response": done }),
    ];
    let body = tokio_stream::iter(events.into_iter().enumerate().map(|(n, mut v)| {
        v["sequence_number"] = json!(n);
        let name = v["type"].as_str().unwrap_or("message").to_string();
        Ok::<Event, std::convert::Infallible>(Event::default().event(name).data(v.to_string()))
    }));
    Sse::new(body).into_response()
}

/// A non-streaming reply: the response object the last event carries. A failure answers with its
/// own status and error, as `/v1/chat/completions` does (review 26 Nov: every failure was a bare
/// 502, its details and status lost); a reply `auto`'s next choice gave is marked as such.
fn buffered_reply(last: Option<Value>, served: &str) -> Response {
    match last {
        Some(v) if v["type"] == "response.failed" => {
            let err = &v["response"]["error"];
            let status = v[STATUS_FIELD].as_u64().and_then(|c| StatusCode::from_u16(c as u16).ok()).unwrap_or(StatusCode::BAD_GATEWAY);
            let msg = err["message"].as_str().unwrap_or("the request failed");
            let etype = err["type"].as_str().unwrap_or("upstream_error");
            (status, Json(json!({ "error": error_body(msg, etype, err.get("openhydra").cloned()) }))).into_response()
        }
        Some(mut v) if v["type"] == "response.completed" || v["type"] == "response.incomplete" => {
            let answered = v["response"]["model"].as_str().unwrap_or(served).to_string();
            let resp = Json(v["response"].take()).into_response();
            if answered != served { mark_auto_fallback(resp, &answered) } else { resp }
        }
        _ => openai_error(StatusCode::BAD_GATEWAY, "the request ended without a reply", "upstream_error"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(v: Value) -> ResponsesRequest {
        serde_json::from_value(v).unwrap()
    }

    /// The shape Codex 0.172 sends (captured 26 Nov), with a tool round trip.
    #[test]
    fn a_codex_request_becomes_chat_messages() {
        let r = req(json!({
            "model": "qwen3-coder:30b", "stream": true, "store": false,
            "reasoning": { "summary": "auto" }, "include": ["reasoning.encrypted_content"],
            "input": [
                { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "You are Codex." }] },
                { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "Sandbox: workspace-write." }] },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "<environment_context/>" }] },
                { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "list files" }] },
                { "type": "reasoning", "summary": [], "encrypted_content": "gAAA" },
                { "type": "function_call", "name": "exec_command", "arguments": "{\"cmd\":\"ls\"}", "call_id": "call_1" },
                { "type": "function_call", "name": "close_agent", "namespace": "multi_agent_v1", "arguments": "{}", "call_id": "call_2" },
                { "type": "function_call_output", "call_id": "call_1", "output": "a.txt\nb.txt" },
                { "type": "function_call_output", "call_id": "call_2", "output": [{ "type": "input_text", "text": "closed" }] },
                { "type": "message", "role": "assistant", "content": [{ "type": "output_text", "text": "Two files." }] },
                { "role": "user", "content": "thanks" }
            ]
        }));
        let m = to_chat_messages(&r);
        let shape: Vec<(&str, &str)> = m.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
        assert_eq!(shape, [
            ("system", "You are Codex.\n\nSandbox: workspace-write."),
            ("user", "<environment_context/>\n\nlist files"),
            ("assistant", ""),
            ("tool", "a.txt\nb.txt"),
            ("tool", "closed"),
            ("assistant", "Two files."),
            ("user", "thanks"),
        ]);
        let calls = m[2].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 2, "parallel calls are one assistant turn");
        assert_eq!((calls[0].id.as_str(), calls[0].function.name.as_str()), ("call_1", "exec_command"));
        assert_eq!(calls[1].function.name, "multi_agent_v1__close_agent");
        assert_eq!(m[3].tool_call_id.as_deref(), Some("call_1"));

        // `instructions` and a bare-string input.
        let m = to_chat_messages(&req(json!({ "model": "m", "instructions": "be brief", "input": "hi" })));
        let shape: Vec<(&str, &str)> = m.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
        assert_eq!(shape, [("system", "be brief"), ("user", "hi")]);
    }

    #[test]
    fn tools_are_flattened_and_hosted_ones_dropped() {
        let r = req(json!({
            "model": "m", "input": "hi", "tool_choice": "auto",
            "tools": [
                { "type": "function", "name": "exec_command", "description": "run", "strict": false,
                  "parameters": { "type": "object", "properties": { "cmd": { "type": "string" } } } },
                { "type": "namespace", "name": "multi_agent_v1", "description": "agents", "tools": [
                    { "type": "function", "name": "close_agent", "description": "close", "parameters": { "type": "object" } }
                ] },
                { "type": "web_search", "external_web_access": false }
            ]
        }));
        let (tools, tool_names) = to_chat_tools(&r);
        let names: Vec<&str> = tools.iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["exec_command", "multi_agent_v1__close_agent"]);
        assert_eq!(tools[0]["function"]["parameters"]["properties"]["cmd"]["type"], "string");
        assert_eq!(tool_names.namespaces, ["multi_agent_v1"]);
        // A called namespaced function comes back split.
        let tc = tool_call("call_9", "multi_agent_v1__close_agent", None, "{}".into());
        let item = function_call_item(&tc, &tool_names);
        assert_eq!((item["name"].as_str(), item["namespace"].as_str(), item["call_id"].as_str()), (Some("close_agent"), Some("multi_agent_v1"), Some("call_9")));
        let plain = function_call_item(&tool_call("c", "exec_command", None, "{}".into()), &tool_names);
        assert!(plain.get("namespace").is_none());
        // `tool_choice: "none"` sends no tools.
        let none = req(json!({ "model": "m", "input": "hi", "tool_choice": "none", "tools": r.tools }));
        assert!(to_chat_tools(&none).0.is_empty());
    }

    /// Codex's freeform `apply_patch` (offered when its model catalog asks for it), as Codex 0.172
    /// sends it: a function taking the patch as `input` for the model, and a `custom_tool_call`
    /// back to Codex, which then sends a `custom_tool_call_output` with the result.
    #[test]
    fn a_freeform_tool_goes_to_the_model_as_a_function_and_comes_back_as_its_own_call() {
        let r = req(json!({
            "model": "m", "input": "hi", "tool_choice": "auto",
            "tools": [{ "type": "custom", "name": "apply_patch",
                "description": "Use the `apply_patch` tool to edit files.",
                "format": { "type": "grammar", "syntax": "lark", "definition": "start: begin_patch hunk+ end_patch" } }]
        }));
        let (tools, names) = to_chat_tools(&r);
        assert_eq!(names.custom, ["apply_patch"]);
        let f = &tools[0]["function"];
        assert_eq!(f["name"], "apply_patch");
        assert_eq!(f["parameters"]["required"], json!(["input"]));
        let d = f["description"].as_str().unwrap();
        assert!(d.starts_with("Use the `apply_patch` tool") && d.contains("lark grammar:\nstart: begin_patch"), "{d}");

        let patch = "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch";
        let tc = tool_call("call_p", "apply_patch", None, json!({ "input": patch }).to_string());
        let item = function_call_item(&tc, &names);
        assert_eq!(item["type"], "custom_tool_call");
        assert_eq!((item["name"].as_str(), item["call_id"].as_str(), item["input"].as_str()), (Some("apply_patch"), Some("call_p"), Some(patch)));
        assert!(item.get("arguments").is_none());
        // Arguments the model didn't shape as `{"input": …}` are passed on as they are.
        let raw = function_call_item(&tool_call("c2", "apply_patch", None, "*** Begin Patch".into()), &names);
        assert_eq!(raw["input"], "*** Begin Patch");

        // The next turn: Codex's record of that call and its output become the chat tool round trip.
        let next = req(json!({ "model": "m", "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "add a.txt" }] },
            { "type": "custom_tool_call", "name": "apply_patch", "input": patch, "call_id": "call_p" },
            { "type": "custom_tool_call_output", "call_id": "call_p", "output": "Success. Updated the following files:\nA a.txt" }
        ]}));
        let msgs = to_chat_messages(&next);
        let call = &msgs[1].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.function.name, "apply_patch");
        assert_eq!(serde_json::from_str::<Value>(&call.function.arguments).unwrap()["input"], patch);
        assert_eq!((msgs[2].role.as_str(), msgs[2].tool_call_id.as_deref()), ("tool", Some("call_p")));
    }

    fn summary(tokens: u64, tool_calls: Vec<ToolCall>) -> Box<ServeSummary> {
        let mut s = ServeSummary::default();
        s.tokens = tokens;
        s.ok = true;
        s.tool_calls = tool_calls;
        s.metrics.engine.prompt_eval_count = 12;
        Box::new(s)
    }

    async fn run(events: Vec<GatewayEvent>) -> Vec<Value> {
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        for e in events {
            tx.send(e).await.unwrap();
        }
        drop(tx);
        let (otx, mut orx) = tokio::sync::mpsc::channel(64);
        let names = ToolNames { namespaces: vec!["ns".into()], custom: vec!["apply_patch".into()] };
        responses_worker("m".into(), names, rx, std::time::Instant::now(), Arc::new(Metrics::default()), otx).await;
        let mut out = Vec::new();
        while let Some(v) = orx.recv().await {
            out.push(v);
        }
        out
    }

    fn types(events: &[Value]) -> Vec<&str> {
        events.iter().map(|e| e["type"].as_str().unwrap()).collect()
    }

    #[tokio::test]
    async fn text_streams_as_a_message_item() {
        let ev = run(vec![GatewayEvent::Delta("Hel".into()), GatewayEvent::Delta("lo".into()), GatewayEvent::Done(summary(2, vec![]))]).await;
        assert_eq!(types(&ev), [
            "response.created", "response.output_item.added", "response.content_part.added",
            "response.output_text.delta", "response.output_text.delta", "response.output_text.done",
            "response.content_part.done", "response.output_item.done", "response.completed",
        ]);
        let seqs: Vec<u64> = ev.iter().map(|e| e["sequence_number"].as_u64().unwrap()).collect();
        assert_eq!(seqs, (0..ev.len() as u64).collect::<Vec<_>>());
        let done = &ev[7]["item"];
        assert_eq!((done["type"].as_str(), done["role"].as_str()), (Some("message"), Some("assistant")));
        assert_eq!(done["content"][0], json!({ "type": "output_text", "text": "Hello", "annotations": [] }));
        let r = &ev[8]["response"];
        assert!(r["id"].as_str().unwrap().starts_with("resp_"));
        assert_eq!(r["status"], "completed");
        assert_eq!(r["usage"], json!({
            "input_tokens": 12, "input_tokens_details": { "cached_tokens": 0 },
            "output_tokens": 2, "output_tokens_details": { "reasoning_tokens": 0 }, "total_tokens": 14,
        }));
        assert_eq!(r["output"][0]["content"][0]["text"], "Hello");
    }

    #[tokio::test]
    async fn tool_calls_become_function_call_items() {
        let calls = vec![tool_call("call_1", "exec_command", None, "{\"cmd\":\"ls\"}".into()), tool_call("call_2", "ns__go", None, "{}".into())];
        let ev = run(vec![GatewayEvent::Done(summary(5, calls))]).await;
        assert_eq!(types(&ev), [
            "response.created",
            "response.output_item.added", "response.function_call_arguments.done", "response.output_item.done",
            "response.output_item.added", "response.function_call_arguments.done", "response.output_item.done",
            "response.completed",
        ]);
        let item = &ev[3]["item"];
        assert_eq!(item["type"], "function_call");
        assert_eq!((item["call_id"].as_str(), item["name"].as_str(), item["arguments"].as_str()), (Some("call_1"), Some("exec_command"), Some("{\"cmd\":\"ls\"}")));
        assert_eq!((ev[6]["item"]["name"].as_str(), ev[6]["item"]["namespace"].as_str()), (Some("go"), Some("ns")));
        assert_eq!(ev[7]["response"]["output"].as_array().unwrap().len(), 2);
    }

    /// The patches Qwen3-Coder-30B actually sent through Codex 0.172 (26 Nov), each refused by
    /// Codex, and what they become: only the anchored and Add File cases change.
    #[test]
    fn unified_diff_habits_in_an_apply_patch_are_undone() {
        // A header with git's anchor text and context lines: Codex's own anchor.
        let anchored = "*** Begin Patch\n*** Update File: calc.py\n@@ -1,3 +1,3 @@ def add(a, b):\n-    return a - b\n+    return a + b\n*** End Patch";
        assert_eq!(
            normalize_apply_patch(anchored),
            "*** Begin Patch\n*** Update File: calc.py\n@@ def add(a, b):\n-    return a - b\n+    return a + b\n*** End Patch"
        );
        // Add File with a header: "'@@ -1,1 +1,1 @@' is not a valid hunk header".
        let add = "*** Begin Patch\n*** Add File: hello.txt\n@@ -1,1 +1,1 @@\n+OPENHYDRA-PATCH-OK\n*** End Patch";
        assert_eq!(normalize_apply_patch(add), "*** Begin Patch\n*** Add File: hello.txt\n+OPENHYDRA-PATCH-OK\n*** End Patch");
        // Several files, an old-range-only header, CRLF line ends, `*** End of File`.
        let mixed = "*** Begin Patch\r\n*** Update File: a.py\r\n@@ -10 +10 @@ def f():\r\n-x\r\n+y\r\n*** End of File\r\n@@ -20,2 @@ class C:\r\n-z\r\n*** Add File: b.txt\r\n@@\r\n+hi\r\n*** End Patch\r\n";
        assert_eq!(
            normalize_apply_patch(mixed),
            "*** Begin Patch\r\n*** Update File: a.py\r\n@@ def f():\r\n-x\r\n+y\r\n*** End of File\r\n@@ class C:\r\n-z\r\n*** Add File: b.txt\r\n+hi\r\n*** End Patch\r\n"
        );
    }

    /// Reviews 26 Nov (with Codex's own applier): every rewrite that could land a hunk somewhere
    /// the model didn't mean is left as sent, for Codex to refuse.
    #[test]
    fn a_normalised_patch_never_lands_somewhere_else() {
        // Line numbers only: they were the only clue to which of two identical spots is meant.
        let numbers = "*** Begin Patch\n*** Update File: calc.py\n@@ -6,1 +6,1 @@\n-    return 1\n+    return 2\n*** End Patch";
        assert_eq!(normalize_apply_patch(numbers), numbers);
        // Added lines only, even with an anchor: Codex would put them at the end of the file.
        let insert = "*** Begin Patch\n*** Update File: a.py\n@@ -4,0 +5,1 @@ def g():\n+    x = 1\n*** End Patch";
        assert_eq!(normalize_apply_patch(insert), insert);
        // A blank line is not context: it would place the hunk at the file's first blank line.
        let blank = "*** Begin Patch\n*** Update File: a.py\n@@ -7,0 +8,1 @@ def h():\n+    return 3\n\n*** End Patch";
        assert_eq!(normalize_apply_patch(blank), blank);
        let spaces = "*** Begin Patch\n*** Update File: a.py\n@@ -7,1 +8,2 @@ def h():\n \n+    return 3\n*** End Patch";
        assert_eq!(normalize_apply_patch(spaces), spaces, "a context line of only whitespace places nothing");
        // With a real context line under the anchor, the anchor is used.
        let placed = "*** Begin Patch\n*** Update File: a.py\n@@ -2,1 +2,2 @@ import os\n import sys\n+import re\n*** End Patch";
        assert_eq!(normalize_apply_patch(placed), "*** Begin Patch\n*** Update File: a.py\n@@ import os\n import sys\n+import re\n*** End Patch");
    }

    #[test]
    fn a_valid_or_foreign_patch_is_left_exactly_as_it_is() {
        // Codex's own anchors (`@@` and `@@ <line>`), and patch lines that merely contain `@@`.
        let valid = "*** Begin Patch\n*** Update File: notes.md\n@@ class Foo:\n@@\n-see @@ -1,2 +1,2 @@ below\n+@@ -3 +3 @@\n*** Delete File: old.txt\n*** End Patch\n";
        assert_eq!(normalize_apply_patch(valid), valid);
        // Not a Codex patch at all: untouched.
        let diff = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n";
        assert_eq!(normalize_apply_patch(diff), diff);
        // Near misses of a unified header are not headers.
        for not in ["@@ -1 +1", "@@ -1", "@@ -1,3", "@@ -a,1 +1,1 @@", "@@ -1, +1 @@", "@@-1 +1 @@", "@@ def f(): -1 +1 @@"] {
            assert_eq!(unified_hunk_anchor(not), None, "{not}");
        }
        assert_eq!(unified_hunk_anchor("@@ -12,7 +12,8 @@ fn main() {"), Some("fn main() {"));
        assert_eq!(unified_hunk_anchor("@@ -1,3 @@ def add(a, b):"), Some("def add(a, b):"), "the new range left out");
        assert_eq!(unified_hunk_anchor("@@ -2,5 +2,5 @@"), Some(""));
        // Only Codex's apply_patch is touched; another freeform tool's input passes as sent.
        let names = ToolNames { namespaces: vec![], custom: vec!["apply_patch".into(), "notes".into()] };
        let patch = "*** Begin Patch\n*** Update File: a\n@@ -1 +1 @@\n-x\n+y\n*** End Patch";
        let other = function_call_item(&tool_call("c", "notes", None, json!({ "input": patch }).to_string()), &names);
        assert_eq!(other["input"], patch);
        let anchored = "*** Begin Patch\n*** Update File: a\n@@ -1 +1 @@ fn a() {\n-x\n+y\n*** End Patch";
        let fixed = function_call_item(&tool_call("c", "apply_patch", None, json!({ "input": anchored }).to_string()), &names);
        assert_eq!(fixed["input"], "*** Begin Patch\n*** Update File: a\n@@ fn a() {\n-x\n+y\n*** End Patch");
    }

    #[test]
    fn failures_carry_codes_codex_acts_on() {
        let c = |st: u16, et: &'static str, m: &str| codex_error_code(StatusCode::from_u16(st).unwrap(), et, m);
        assert_eq!(c(502, "upstream_error", "This model's maximum context length is 32768 tokens"), "context_length_exceeded");
        assert_eq!(c(503, "upstream_overloaded", "busy"), "server_is_overloaded");
        assert_eq!(c(429, "rate_limited", "slow down"), "rate_limit_exceeded");
        assert_eq!(c(503, "no_provider", "no provider serves x"), "invalid_prompt", "a refusal Codex should not retry");
        assert_eq!(c(400, "invalid_request_error", "bad"), "invalid_prompt");
        assert_eq!(c(502, "upstream_error", "connection reset"), "upstream_error", "a network error stays retryable");
        assert_eq!(c(504, "upstream_timeout", "timed out"), "upstream_timeout");
        assert_eq!(c(502, "upstream_error", "the request (40000 tokens) exceeds the available context size (32768 tokens)"), "context_length_exceeded", "llama.cpp");
        assert_eq!(c(413, "too_large", "the reply passed 128 MiB"), "invalid_prompt", "a refusal, not retried");
        // Overload carries how long to wait, or Codex ends the turn instead of backing off.
        let ev = failed_event("r", 1, "m", "busy", (StatusCode::SERVICE_UNAVAILABLE, "upstream_overloaded"), None);
        assert_eq!(ev["response"]["error"]["headers"]["retry-after"], "5");
        let other = failed_event("r", 1, "m", "x", (StatusCode::BAD_REQUEST, "invalid_request_error"), None);
        assert!(other["response"]["error"].get("headers").is_none());
    }

    #[test]
    fn a_buffered_failure_keeps_its_status_and_details_and_a_fallback_is_marked() {
        let ev = failed_event("r", 1, "m", "no provider serves m", (StatusCode::SERVICE_UNAVAILABLE, "no_provider"), Some(json!({ "reason": "offline" })));
        let resp = buffered_reply(Some(ev), "m");
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let done = json!({ "type": "response.completed", "response": { "id": "r", "model": "qwen3:8b", "status": "completed", "output": [] } });
        let resp = buffered_reply(Some(done), "openhydra/auto");
        assert_eq!(resp.headers().get(ROUTE_HEADER).unwrap(), "auto:fallback");
        assert_eq!(resp.headers().get(MODEL_HEADER).unwrap(), "qwen3:8b");
    }

    /// Codex drops a stream with no event for 300 s and ignores SSE comments: a slow reply gets
    /// `response.in_progress` heartbeats from the start (review 26 Nov).
    #[tokio::test(start_paused = true)]
    async fn a_slow_reply_gets_heartbeats_codex_counts() {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let (otx, mut orx) = tokio::sync::mpsc::channel(64);
        let names = ToolNames::default();
        let worker = tokio::spawn(responses_worker("m".into(), names, rx, std::time::Instant::now(), Arc::new(Metrics::default()), otx));
        assert_eq!(orx.recv().await.unwrap()["type"], "response.created", "sent before the engine says anything");
        tokio::time::sleep(HEARTBEAT * 3 + std::time::Duration::from_secs(1)).await;
        tx.send(GatewayEvent::Done(summary(1, vec![]))).await.unwrap();
        drop(tx);
        worker.await.unwrap();
        let mut kinds = Vec::new();
        while let Some(v) = orx.recv().await {
            assert!(v.get(STATUS_FIELD).is_none() || v["type"] == "response.failed");
            kinds.push(v["type"].as_str().unwrap().to_string());
        }
        assert_eq!(kinds.iter().filter(|k| *k == "response.in_progress").count(), 3, "{kinds:?}");
        assert_eq!(kinds.last().unwrap(), "response.completed");
    }

    #[test]
    fn a_gateway_command_is_found_in_the_last_user_message() {
        // Codex 0.172's shape: developer messages, its environment as a user message, the prompt.
        let r = req(json!({ "model": "m", "input": [
            { "type": "message", "role": "developer", "content": [{ "type": "input_text", "text": "You are Codex" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "<environment_context>…</environment_context>" }] },
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "/models" }] }
        ]}));
        assert_eq!(latest_user_text(&r).as_deref(), Some("/models"));
        assert!(slash::parse(&latest_user_text(&r).unwrap()).is_some());
        // A tool output last is no command; nor is a plain prompt.
        let tool = req(json!({ "model": "m", "input": [{ "type": "function_call_output", "call_id": "c", "output": "/models" }] }));
        assert_eq!(latest_user_text(&tool), None);
        assert!(slash::parse(&latest_user_text(&req(json!({ "model": "m", "input": "fix the bug" }))).unwrap()).is_none());
    }

    #[test]
    fn an_image_turn_says_so_and_previous_response_id_is_named() {
        let r = req(json!({ "model": "m", "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_image", "image_url": "data:image/png;base64,AA" }] }
        ]}));
        let msgs = to_chat_messages(&r);
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].content.contains("image or file was attached"), "{}", msgs[0].content);
        let prev: ResponsesRequest = serde_json::from_value(json!({ "model": "m", "input": "hi", "previous_response_id": "resp_1" })).unwrap();
        assert_eq!(prev.previous_response_id.as_deref(), Some("resp_1"));
    }

    #[tokio::test]
    async fn a_freeform_tool_call_streams_as_a_custom_tool_call_item() {
        let calls = vec![tool_call("call_p", "apply_patch", None, json!({ "input": "*** Begin Patch" }).to_string())];
        let ev = run(vec![GatewayEvent::Done(summary(5, calls))]).await;
        assert_eq!(types(&ev), [
            "response.created",
            "response.output_item.added", "response.custom_tool_call_input.done", "response.output_item.done",
            "response.completed",
        ]);
        assert_eq!(ev[2]["input"], "*** Begin Patch");
        let item = &ev[3]["item"];
        assert_eq!((item["type"].as_str(), item["input"].as_str()), (Some("custom_tool_call"), Some("*** Begin Patch")));
        assert_eq!(ev[4]["response"]["output"][0]["type"], "custom_tool_call");
    }

    #[tokio::test]
    async fn a_failure_and_a_cut_reply_are_reported() {
        let ev = run(vec![GatewayEvent::Error("no provider".into(), (StatusCode::SERVICE_UNAVAILABLE, "upstream_error"), None)]).await;
        assert_eq!(types(&ev), ["response.created", "response.failed"]);
        assert_eq!(ev[1]["response"]["error"], json!({ "code": "upstream_error", "type": "upstream_error", "message": "no provider" }));
        assert_eq!(ev[1][STATUS_FIELD], 503, "kept for a non-streaming reply's status (removed from a stream)");

        let mut cut = summary(4, vec![]);
        cut.metrics.hit_token_limit = true;
        let ev = run(vec![GatewayEvent::Delta("abc".into()), GatewayEvent::Done(cut)]).await;
        let last = ev.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
    }
}
