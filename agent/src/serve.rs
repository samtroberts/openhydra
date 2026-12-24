// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! The provider-side serve protocol — what a consumer sends to ask a provider to
//! generate, and the streamed frames the provider sends back.
//!
//! This is **transport-agnostic**: [`handle_serve_request`] decodes a request, drives
//! the engine via [`EngineAdapter::serve_stream`], and emits encoded [`ServeChunk`]s to
//! an injected sink. The libp2p wiring (advertise to the DHT, poll inbound proxy
//! requests, and *how* the chunks travel back — pushed to the consumer's peer via
//! `proxy_forward_no_wait`, since the inbound response is one-shot) lands on top in the
//! `network` integration step. Keeping the protocol + handler here makes it unit-testable
//! against a stub adapter with no swarm and no live engine.
//!
//! Wire formats:
//! * [`ServeRequest`] — JSON (one per request; structured, low-frequency).
//! * [`ServeChunk`] — compact tagged framing (one per token on the hot path): a 1-byte
//!   tag + payload (`0x01` delta ‖ utf8 · `0x02` done ‖ u64-LE tokens · `0x03` error ‖
//!   utf8).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::adapter::{
    AdapterError, ChatMessage, EngineAdapter, EngineMetrics, InferenceRequest, ToolCall,
};

/// The input (prompt) tokens an answer's engine counted, from its metrics: None when the engine
/// reports none (0). What an answer priced on input tokens is charged for (receipt v6).
pub fn input_tokens(metrics: &ServeMetrics) -> Option<u64> {
    Some(metrics.engine.prompt_eval_count).filter(|n| *n > 0)
}

/// The timing figures an answer carries, the same for every engine (12 Dec 2026). Computers must
/// not say which engine they run, and the engines' own figures did: only Ollama reports a load time,
/// its durations are its own timers while the OpenAI-compatible adapters measure theirs, and the
/// hosted ones report none. So what is sent is the provider's own measurement of the serve, made the
/// same way whatever the engine:
///
/// * `total_duration_ns`: the time inside the engine call (`total_ns`, as `provider_serve_ns`);
/// * `prompt_eval_duration_ns`: from the start to the first piece of text (all of it when none came);
/// * `eval_duration_ns`: the rest, from the first piece of text to the end;
/// * `load_duration_ns`: always 0 (kept on the wire: older apps and gateways need the field);
/// * `eval_count`: `tokens`, the serve's own count (the engine's where it reports one, else the
///   pieces of text sent: [`crate::adapter::ServeOutcome::tokens`]);
/// * `prompt_eval_count`: the input tokens the engine counted (0 when it counts none): billing for
///   input tokens ([`input_tokens`], receipt v6) needs it, and it is a count, not a timing.
pub fn uniform_engine_metrics(reported: &EngineMetrics, tokens: u64, total_ns: u64, first_text_ns: Option<u64>) -> EngineMetrics {
    let prefill_ns = first_text_ns.map_or(total_ns, |t| t.min(total_ns));
    EngineMetrics {
        total_duration_ns: total_ns,
        load_duration_ns: 0,
        prompt_eval_count: reported.prompt_eval_count,
        prompt_eval_duration_ns: prefill_ns,
        eval_count: tokens,
        eval_duration_ns: total_ns - prefill_ns,
    }
}

/// Per-request metrics carried on the terminal `Done` frame: the serve's timing figures, the same
/// for every engine ([`uniform_engine_metrics`]), plus the provider's serve-side wall time (so the
/// consumer can separate network RTT from provider processing).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServeMetrics {
    /// The serve's timing figures and counts, measured the same way for every engine
    /// ([`uniform_engine_metrics`]; before 12 Dec 2026, the engine's own, which told its kind).
    pub engine: EngineMetrics,
    /// Provider wall time inside `serve_stream` (engine HTTP call + reading its stream), ns.
    pub provider_serve_ns: u64,
    /// The billing rule the provider's token count follows: [`BILLING_VERSION`] when it reports
    /// [`billable_tokens`] (so a count above what the consumer computes is a false claim), `0` from a
    /// provider that predates it (which reported the engine's own count).
    #[serde(default)]
    pub billing: u8,
    /// The provider stopped generating before the engine finished: its consumer's credit window
    /// ran out, or nobody was reading. The answer is cut short, and the client is told so
    /// (`finish_reason: "length"`) rather than shown it as complete (review round 4 H8).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopped: bool,
    /// The engine itself ended the reply at its token limit ([`ServeOutcome::hit_token_limit`]): the
    /// client is told `finish_reason: "length"`, as for [`ServeMetrics::stopped`]. Absent (false) from
    /// providers that predate it.
    ///
    /// [`ServeOutcome::hit_token_limit`]: crate::adapter::ServeOutcome::hit_token_limit
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hit_token_limit: bool,
    /// The provider's load as this serve ended ([`ProviderLoad`]), so consumers can spread work across
    /// providers. Absent from providers that predate it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load: Option<ProviderLoad>,
    /// What the provider says, now, about the model that answered (cards contract, 11 Dec 2026 §5):
    /// sent only to a consumer that lists [`ACCEPTS_STATEMENT`]. Absent otherwise, and from providers
    /// that predate it (an older consumer ignores it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statement: Option<crate::card_drift::ModelStatement>,
    /// Fix round 9 (P4-1): the output limit the provider lowered this priced channel answer's to, so
    /// its worst case fits what its buyer may still owe (a new buyer at a high price: the earned
    /// allowance). An answer that stops there ends with `finish_reason` "length", and the gateway
    /// says the limit, so the app can say why it was cut short. Self-reported and only shown, never
    /// billed by: the buyer pays for the tokens it received. Absent when the request was served as
    /// asked, and from providers that predate it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_limit: Option<u32>,
}

/// How busy a provider is, reported with each serve it finishes: what consumers use to pick the less
/// loaded of their candidates. Self-reported, so a consumer only ever uses it to order providers it
/// would route to anyway, never to admit one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderLoad {
    /// Serves still running on the provider, not counting the one this report ends.
    pub in_flight: u32,
    /// How many serves it runs at once (its worker count; 1 for an engine that takes one at a time).
    pub capacity: u32,
    /// Its recent decode speed, tokens a second (0 when unknown).
    pub decode_tok_s: u32,
}

impl ProviderLoad {
    /// Busy fraction: serves running per serve slot, 0 when idle, 1 when every slot is busy. Requests
    /// waiting in the provider's queue aren't counted. A report with no capacity reads as one slot.
    pub fn busy(&self) -> f64 {
        f64::from(self.in_flight) / f64::from(self.capacity.max(1))
    }
}

/// The billing rule this build follows: the reported count is [`billable_tokens`]. 3: whitespace
/// runs count by length, and only real calls to offered tools earn the template allowance
/// ([`allowance_earners`]). 4: a stream that ends early is owed for what the consumer read of it
/// ([`StreamTally`]); a completed one is billed as in 3.
pub const BILLING_VERSION: u8 = 4;

/// Whether a provider reporting billing rule `billing` computes a completed serve's count as this
/// build does: 3 and 4 differ only for streams that end early.
pub fn same_completed_billing(billing: u8) -> bool {
    (3..=BILLING_VERSION).contains(&billing)
}

/// How a provider that charges starts the error refusing a serve over payment (the consumer's offer
/// or its unpaid serves). A consumer doesn't hold it against the provider: it is a price, not a fault.
pub const PAYMENT_REFUSAL: &str = "payment required: ";

/// Whether a serve error is a [`PAYMENT_REFUSAL`]: the provider's error frame, starting with it.
/// (Not an error that merely mentions it: a provider's other errors, an engine's text among them,
/// can say anything.) Only a refusal before anything was delivered is one; a provider refuses at
/// admission, never mid-stream.
pub fn is_payment_refusal(error: &crate::adapter::AdapterError) -> bool {
    matches!(error, crate::adapter::AdapterError::Provider(m) | crate::adapter::AdapterError::Http(m) if m.starts_with(PAYMENT_REFUSAL))
}

/// How a channel seller's [`PAYMENT_REFUSAL`] starts when what the buyer's channel owes it (billed
/// and not yet paid by a voucher), with its priced answers in flight at their worst and this
/// request's worst case, would pass the seller's allowance (fix round 3, `--channel-max-unpaid`, in
/// USDC). The buyer clears it by paying (its node sends its newest voucher again), so a consumer
/// doesn't put the provider last for it (N4, review 24 Dec).
pub const UNPAID_LIMIT: &str = "unpaid limit: ";

/// How a channel seller's [`PAYMENT_REFUSAL`] starts when the price a request offers
/// ([`ServeRequest::channel_terms`]) is below what it asks for the model now (fix round 3): the
/// buyer's quote is out of date. Nothing was served. The consumer asks the provider's prices again
/// (and a rise is paid only once the buyer accepts it, B6).
pub const PRICE_CHANGED: &str = "price changed: ";

/// The words of a [`PRICE_CHANGED`] refusal (after it): the price the provider asks for `model` now
/// (`ours`) and the one the request offered. P3-1 (devnet run, 24 Dec): they carry the new price, which
/// the consumer takes into its quote at once ([`changed_price`]) instead of after its next price round.
pub fn price_changed_words(model: &str, ours: crate::prices::Price, offered: crate::prices::Price) -> String {
    use crate::prices::format_usdc;
    format!(
        "this provider now asks {} in, {} out USDC per million tokens for {model}; the request offers {} in, {} out: ask its prices again",
        format_usdc(ours.in_micros),
        format_usdc(ours.out_micros),
        format_usdc(offered.in_micros),
        format_usdc(offered.out_micros)
    )
}

/// The provider's price now, read from a [`PRICE_CHANGED`] refusal ([`price_changed_words`]).
pub fn changed_price(error: &crate::adapter::AdapterError) -> Option<crate::prices::Price> {
    let (crate::adapter::AdapterError::Provider(m) | crate::adapter::AdapterError::Http(m)) = error else { return None };
    let words = m.strip_prefix(PAYMENT_REFUSAL)?.strip_prefix(PRICE_CHANGED)?.strip_prefix("this provider now asks ")?;
    let (input, rest) = words.split_once(" in, ")?;
    let (output, _) = rest.split_once(" out USDC per million tokens")?;
    Some(crate::prices::Price { in_micros: crate::prices::parse_usdc(input).ok()?, out_micros: crate::prices::parse_usdc(output).ok()? })
}

/// Whether a serve error is a [`PAYMENT_REFUSAL`] for a [`PRICE_CHANGED`].
pub fn is_price_changed_refusal(error: &crate::adapter::AdapterError) -> bool {
    matches!(error, crate::adapter::AdapterError::Provider(m) | crate::adapter::AdapterError::Http(m) if m.strip_prefix(PAYMENT_REFUSAL).is_some_and(|r| r.starts_with(PRICE_CHANGED)))
}

/// What a request paid from a payment channel says about its payment (fix round 3): the price the
/// buyer pays for this answer (the quote it holds, no higher than the price its channel pinned,
/// B6), in micro-USDC per million tokens, and the most this buyer pays for one answer, if it caps
/// that. The provider bills the answer at this price, refuses it before serving when its own price
/// is higher ([`PRICE_CHANGED`]), and refuses one whose worst case is over `max_charge` (F7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelTerms {
    pub in_per_mtok: u64,
    pub out_per_mtok: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_charge: Option<u64>,
}

impl ChannelTerms {
    pub fn price(&self) -> crate::prices::Price {
        crate::prices::Price { in_micros: self.in_per_mtok, out_micros: self.out_per_mtok }
    }
}

/// Whether a serve error is a [`PAYMENT_REFUSAL`] for the [`UNPAID_LIMIT`].
pub fn is_unpaid_limit_refusal(error: &crate::adapter::AdapterError) -> bool {
    matches!(error, crate::adapter::AdapterError::Provider(m) | crate::adapter::AdapterError::Http(m) if m.strip_prefix(PAYMENT_REFUSAL).is_some_and(|r| r.starts_with(UNPAID_LIMIT)))
}

/// Tokens with no text of their own (end-of-turn and other special markers) allowed on top of the
/// delivered text in [`billable_tokens`].
pub const BILLABLE_TOKEN_SLACK: u64 = 16;
/// Per tool call: the template tokens it is wrapped in (`<tool_call>`, the JSON envelope around the
/// name and arguments), which the engine generates but neither side sees as text.
pub const TOOL_CALL_TOKEN_ALLOWANCE: u64 = 32;

/// Whitespace characters one unit of a whitespace run stands for: tokenizers merge runs of spaces
/// and newlines into tokens of up to about this length, so a long run (deep indentation, a table)
/// is still paid for, while padding is worth a sixteenth of its size.
const WHITESPACE_PER_UNIT: u64 = 16;

/// A measure of generated text that bounds the tokens it could have taken: the UTF-8 bytes of its
/// non-whitespace characters, plus one per [`WHITESPACE_PER_UNIT`] characters of each run of
/// whitespace. Every token decodes to at least one byte, and whitespace tokens merge runs, so padding
/// (spaces in tool-call arguments, blank lines in a reasoning block) adds little. Fed delta by delta;
/// a run split across two deltas is one run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeliveredText {
    units: u64,
    /// Length of the whitespace run the text currently ends in (0 = not in one).
    run: u64,
}

impl DeliveredText {
    pub fn push(&mut self, text: &str) {
        for c in text.chars() {
            if c.is_whitespace() {
                if self.run % WHITESPACE_PER_UNIT == 0 {
                    self.units += 1;
                }
                self.run += 1;
            } else {
                self.units += c.len_utf8() as u64;
                self.run = 0;
            }
        }
    }

    pub fn units(&self) -> u64 {
        self.units
    }
}

/// The most bytes of a remote peer's message (a provider's error, a rig's refusal) passed on.
pub const MAX_REMOTE_TEXT_BYTES: usize = 512;

/// A remote peer's message made safe to show and log: control characters (newlines, escapes, ANSI
/// sequences) become spaces and it is cut to [`MAX_REMOTE_TEXT_BYTES`] on a character boundary, with
/// an ellipsis when cut. Another node writes this text; it must not forge log lines, recolour a
/// terminal or bury the gateway's own message.
pub fn clean_remote_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(MAX_REMOTE_TEXT_BYTES + 3));
    for c in s.chars() {
        let c = if c.is_control() { ' ' } else { c };
        if out.len() + c.len_utf8() > MAX_REMOTE_TEXT_BYTES {
            out.push('…');
            break;
        }
        out.push(c);
    }
    out
}

/// The most tool calls in one completion that earn [`TOOL_CALL_TOKEN_ALLOWANCE`].
pub const MAX_ALLOWED_TOOL_CALLS: usize = 16;

/// The function names a request's OpenAI `tools` offer.
pub fn offered_tool_names(tools: &[Value]) -> std::collections::HashSet<String> {
    tools
        .iter()
        .filter_map(|t| t.get("function").and_then(|f| f.get("name")).or_else(|| t.get("name")))
        .filter_map(|n| n.as_str().map(str::to_string))
        .collect()
}

/// Which of `tool_calls` earn [`TOOL_CALL_TOKEN_ALLOWANCE`]: a call to a tool the request offered
/// (`offered`, [`offered_tool_names`]) whose arguments are a JSON object, as a real call's are, once
/// per distinct call, for at most [`MAX_ALLOWED_TOOL_CALLS`] calls. A call to nothing offered, with
/// junk arguments, repeated, or past the cap is billed for its text only, so made-up calls can't pad
/// a bill. Provider and consumer (and the token-count check) all use this.
pub fn allowance_earners(tool_calls: &[ToolCall], offered: &std::collections::HashSet<String>) -> Vec<bool> {
    let mut seen = std::collections::HashSet::new();
    tool_calls
        .iter()
        .map(|c| {
            let earns = seen.len() < MAX_ALLOWED_TOOL_CALLS
                && offered.contains(&c.function.name)
                && serde_json::from_str::<Value>(&c.function.arguments).is_ok_and(|v| v.is_object())
                && seen.insert((c.function.name.as_str(), c.function.arguments.as_str()));
            earns
        })
        .collect()
}

/// [`DeliveredText`] units of `tool_calls` (name and arguments), plus [`TOOL_CALL_TOKEN_ALLOWANCE`]
/// for each call that earns it ([`allowance_earners`]).
pub fn tool_call_units(tool_calls: &[ToolCall], offered: &std::collections::HashSet<String>) -> u64 {
    tool_calls
        .iter()
        .zip(allowance_earners(tool_calls, offered))
        .map(|(c, earns)| {
            let mut t = DeliveredText::default();
            t.push(&c.function.name);
            let mut a = DeliveredText::default();
            a.push(&c.function.arguments);
            t.units() + a.units() + if earns { TOOL_CALL_TOKEN_ALLOWANCE } else { 0 }
        })
        .sum()
}

/// [`tool_call_units`] at their most, whatever tools were offered: every call earns the allowance, up
/// to [`MAX_ALLOWED_TOOL_CALLS`]. Never less than [`tool_call_units`] for any offered set, so bounding
/// an honest count by it changes nothing.
pub fn tool_call_units_at_most(tool_calls: &[ToolCall]) -> u64 {
    tool_calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut t = DeliveredText::default();
            t.push(&c.function.name);
            let mut a = DeliveredText::default();
            a.push(&c.function.arguments);
            t.units() + a.units() + if i < MAX_ALLOWED_TOOL_CALLS { TOOL_CALL_TOKEN_ALLOWANCE } else { 0 }
        })
        .sum()
}

/// The completion tokens a serve is billed for, which provider and consumer each compute from the
/// same inputs: the engine's count, but never more than the request allowed (`max_tokens`) nor more
/// than the delivered text (`delivered`, from [`DeliveredText`] and [`tool_call_units`]) could have
/// taken, plus [`BILLABLE_TOKEN_SLACK`]. The provider reports this count and commits to it; the
/// consumer co-signs for the same count from the text it received, so an honest provider's receipt
/// always matches. Tokens the engine counted but never sent (hidden reasoning, padding) aren't billed.
pub fn billable_tokens(engine_tokens: u64, max_tokens: Option<u32>, delivered: u64) -> u64 {
    let by_text = delivered.saturating_add(BILLABLE_TOKEN_SLACK);
    let by_request = max_tokens.map_or(u64::MAX, u64::from);
    engine_tokens.min(by_text).min(by_request)
}

/// The billable count of a stream as far as one side has it, frame by frame ([`BILLING_VERSION`] 4).
/// Provider and consumer feed it the same frames (the provider those a poll returned, the consumer
/// those it received), so they arrive at the same count:
/// * up to the `Done` frame, a stream that ends early is owed [`billable_tokens`] of its text
///   fragments (about one token each, as the engine streams them) for its text: what a stopped serve
///   reports too;
/// * the `Done` frame carries the count for the whole completion, tool calls included, bounded as
///   any count is by [`billable_tokens`]: by `max_tokens`, and by the text and tool calls the frames
///   carried (a provider can't make its consumer sign for more by putting a bigger number in a
///   `Done`, review round 4 C1). The tool calls are bounded at their most ([`tool_call_units_at_most`]),
///   so an honest `Done`, already bounded by the offered tools, passes unchanged on both sides.
///
/// A `ToolCalls` or `Error` frame adds nothing on its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamTally {
    fragments: u64,
    text: DeliveredText,
    tools: u64,
    done: Option<u64>,
    /// The input (prompt) tokens the engine reported in the `Done` frame; None when it reported
    /// none (an engine that doesn't count them says 0).
    input: Option<u64>,
}

impl StreamTally {
    /// Count one received text fragment.
    pub fn push_delta(&mut self, text: &str) {
        self.fragments += 1;
        self.text.push(text);
    }

    /// Count one encoded frame ([`ServeChunk::encode`]).
    pub fn push_encoded(&mut self, frame: &[u8]) {
        match frame.first() {
            Some(&TAG_DELTA) => self.push_delta(&String::from_utf8_lossy(&frame[1..])),
            Some(&TAG_DONE) => {
                if let Ok(ServeChunk::Done { tokens, metrics }) = ServeChunk::decode(frame) {
                    self.done = Some(tokens);
                    self.input = input_tokens(&metrics);
                }
            }
            Some(&TAG_TOOLCALLS) => {
                if let Ok(ServeChunk::ToolCalls(calls)) = ServeChunk::decode(frame) {
                    self.tools = self.tools.saturating_add(tool_call_units_at_most(&calls));
                }
            }
            _ => {}
        }
    }

    /// The input tokens the engine counted, once the `Done` frame is in (see [`input_tokens`]).
    pub fn input_tokens(&self) -> Option<u64> {
        self.input
    }

    /// Count the tool calls a stream delivered (the consumer gets them decoded, not as a frame).
    pub fn push_tool_calls(&mut self, calls: &[ToolCall]) {
        self.tools = self.tools.saturating_add(tool_call_units_at_most(calls));
    }

    /// What the frames counted so far are billed for, under a request for `max_tokens`.
    pub fn billable(&self, max_tokens: Option<u32>) -> u64 {
        match self.done {
            Some(done) => billable_tokens(done, max_tokens, self.text.units().saturating_add(self.tools)),
            None => billable_tokens(self.fragments, max_tokens, self.text.units()),
        }
    }

    /// Text fragments counted so far.
    pub fn fragments(&self) -> u64 {
        self.fragments
    }
}

/// What a serve that ended in an error is billed for (round 8 S8-2): the text fragments its reply
/// carried, counted as a stream that ends early is ([`StreamTally`]). The consumer counts the same
/// fragments as they reach it, so both sides arrive at this count.
pub fn failed_serve_billable(frames: &[Vec<u8>], max_tokens: Option<u32>) -> u64 {
    let mut tally = StreamTally::default();
    for frame in frames.iter().filter(|f| f.first() == Some(&TAG_DELTA)) {
        tally.push_encoded(frame);
    }
    tally.billable(max_tokens)
}

/// A consumer's request for a provider to serve a streaming completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServeRequest {
    /// The consumer's libp2p peer id — where the provider pushes the response chunks.
    /// (Carried for the wiring layer; [`handle_serve_request`] itself is transport-agnostic.)
    pub reply_to: String,
    /// The model the consumer wants. The provider maps this (canonical id or engine
    /// handle) to one of its engine's models.
    pub model_ref: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    /// OpenAI `tools` specs the consumer forwards for the provider's engine (empty ⇒ none).
    /// `#[serde(default)]` so an older consumer that omits the field still deserializes.
    #[serde(default)]
    pub tools: Vec<Value>,
    /// Deterministic thinking-mode control for reasoning models. `Some(false)` asks the engine
    /// to skip its chain-of-thought (answer goes straight to `content`); `Some(true)` forces it
    /// on; `None` leaves the engine's default. Normalised at the consumer from the OpenAI-body
    /// `think` / `chat_template_kwargs.enable_thinking` fields. `#[serde(default)]` keeps the
    /// wire backward-compatible — an older consumer omits it, an older provider ignores it.
    #[serde(default)]
    pub think: Option<bool>,
    /// The receipt nonce the consumer commits *before* the serve (B-S1). The provider
    /// records the tokens it serves under this nonce and later co-signs the settlement
    /// receipt only if the same nonce is presented with `tokens <= served`, the same model,
    /// once, and fresh. Required: a serve carrying no committed nonce cannot be settled.
    pub nonce: [u8; 16],
    /// M4-base: a swarm membership credential the consumer presents to reach a provider's
    /// **private** (swarm-scoped) model. `#[serde(default)]` keeps the wire backward-compatible — an
    /// older consumer omits it (and can't reach a private model), an older provider ignores it (it
    /// has no private models to gate). The provider verifies it against a swarm it owns and binds it
    /// to the authenticated sender before generating; a `global` model ignores it entirely.
    #[serde(default)]
    pub credential: Option<openhydra_network::membership::MembershipCredential>,
    /// UNIFIED_TRUST_STACK Increment 2b: when set, ask the provider for a **deterministic serve** —
    /// temperature pinned to 0 and the carried seed pinned — so the same `(model, quant, prompt)`
    /// reproduces the same output and a fingerprint / redundant-exec check is meaningful
    /// (PROOF_OF_INFERENCE §12 Phase 1). Overrides [`temperature`](Self::temperature) to 0.
    /// `#[serde(default)]` keeps the wire backward-compatible — an older consumer omits it, an older
    /// provider ignores it (its adapter simply won't pin the seed).
    #[serde(default)]
    pub deterministic: Option<DeterministicParams>,
    /// The settlement peg (micro-USDC per credit) the consumer will pay at, when it settles on the
    /// crypto rail. A provider that charges refuses a serve that doesn't offer its own peg, before
    /// running the engine, rather than serving and then refusing an unpaid receipt. `None` from a
    /// consumer that doesn't pay (or predates the field).
    #[serde(default)]
    pub settlement_peg: Option<u64>,
    /// The on-chain deployment the consumer settles on ([`openhydra_protocol::settlement::ChainDomain::fingerprint`]).
    /// A provider settling on a chain refuses a serve for another deployment (or none), before running
    /// the engine. `None` from a consumer off-chain (or predating the field).
    #[serde(default)]
    pub settlement_domain: Option<String>,
    /// On Base, the wallet (`0x`-prefixed hex address) whose channel the consumer's claims draw on. A
    /// provider holding a pair's live claim from another wallet refuses the serve up front, rather
    /// than serving and then refusing the receipt. `None` elsewhere (or predating the field).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settlement_wallet: Option<String>,
    /// Streaming only: how long (ms) the provider may hold the reply to this request's open, and to
    /// each poll, until there is something new to send (long-poll). A provider that holds answers in
    /// the held reply shape ([`FetchChunksResponse::encode_held`]), so the consumer knows to keep
    /// asking for holds; an older provider ignores the field and is polled as before. `None` from an
    /// older consumer (and absent from the wire, so its requests are unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_hold_ms: Option<u32>,
    /// Streaming only: its client takes the reply whole, not streamed (#3), so a provider that holds
    /// may keep the open and each poll until the reply is done (or the hold runs out) instead of
    /// answering each frame. Absent when false; an older provider ignores it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stream_whole: bool,
    /// What this consumer understands beyond the basic replies (sharing scheduler, stage 1). A
    /// consumer that lists [`ACCEPTS_CLOSED`] is told "closed" when the provider is paused, off by
    /// schedule or no longer shares the model, and moves on at once; any other consumer is told
    /// "busy" instead. Absent when empty; an older provider ignores it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepts: Vec<String>,
    /// A holder card's proof (cards-access §2.4): the card's key signed this request's provider,
    /// consumer, model and nonce. Sent only to the card's own provider, never on a public route;
    /// absent otherwise (so every other request is unchanged on the wire). An older provider
    /// ignores it (it has no holder models).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_proof: Option<CardProof>,
    /// A request whose answer is paid from a payment channel: the price it is paid at and the
    /// buyer's per-answer cap ([`ChannelTerms`]). Absent otherwise (so other requests are unchanged
    /// on the wire); an older provider ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_terms: Option<ChannelTerms>,
}

/// A holder card's proof for one request: the card's `holder_key` (64 hex) and its Ed25519
/// signature (base64url, 64 bytes) over [`openhydra_network::card::holder_proof_message`] for this
/// request. Useless for any other request, provider, consumer or model, so it is safe to log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardProof {
    pub holder_key: String,
    pub sig: String,
}

impl CardProof {
    /// The proof for `req` (its model and nonce as sent) to `provider` from `consumer`, signed with
    /// `secret`. `None` when a field holds a newline.
    pub fn sign(secret: &openhydra_network::card::HolderSecret, provider: &str, consumer: &str, model_ref: &str, nonce: &[u8; 16]) -> Option<CardProof> {
        use base64::Engine;
        let holder_key = secret.public_key_hex();
        let msg = openhydra_network::card::holder_proof_message(provider, consumer, model_ref, &hex::encode(nonce), &holder_key)?;
        Some(CardProof { holder_key, sig: base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(secret.sign(&msg)) })
    }

    /// The signature's bytes (64), or `None` when it isn't base64url of 64 bytes.
    pub fn sig_bytes(&self) -> Option<[u8; 64]> {
        use base64::Engine;
        let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(self.sig.trim_end_matches('=')).ok()?;
        raw.as_slice().try_into().ok()
    }
}

/// In [`ServeRequest::accepts`]: this consumer understands the "closed" reply.
pub const ACCEPTS_CLOSED: &str = "closed";
/// In [`ServeRequest::accepts`]: this consumer holds a card from this provider for the model and
/// asks what the provider now says about it ([`ServeMetrics::statement`]).
pub const ACCEPTS_STATEMENT: &str = "model_statement";
/// A "closed" reply is an error frame whose text starts with this, then a short reason. It stands as
/// one only as the first frame of a reply (a refusal at admission); later it is an ordinary failure.
pub const CLOSED_PREFIX: &str = "closed: ";
/// The busy reply: this provider can't take the request now (its workers are all taken), try again
/// or elsewhere. Costs the provider nothing. Also what a consumer that doesn't understand "closed"
/// is told in its place.
pub const BUSY_REPLY: &str = "provider overloaded, retry";

/// The text of a "closed" reply for `reason`.
pub fn closed_reply(reason: &str) -> String {
    format!("{CLOSED_PREFIX}{reason}")
}
/// The reason of a "closed" reply, when `msg` is one.
pub fn closed_reason(msg: &str) -> Option<&str> {
    msg.strip_prefix(CLOSED_PREFIX)
}

impl ServeRequest {
    /// Does this consumer understand the "closed" reply?
    pub fn accepts_closed(&self) -> bool {
        self.accepts.iter().any(|a| a == ACCEPTS_CLOSED)
    }

    /// Does this consumer ask for the provider's statement about the model ([`ACCEPTS_STATEMENT`])?
    pub fn wants_statement(&self) -> bool {
        self.accepts.iter().any(|a| a == ACCEPTS_STATEMENT)
    }

    /// The reply that refuses this request at admission for `reason`, at no cost to the provider:
    /// "closed" to a consumer that understands it, "busy" to any other.
    pub fn refusal(&self, reason: &str) -> ServeChunk {
        ServeChunk::Error(if self.accepts_closed() { closed_reply(reason) } else { BUSY_REPLY.to_string() })
    }

    /// This request, marked as taken whole (or not, #3); a whole one asks for the shorter hold
    /// `whole_hold_ms` (when it asked for holds at all).
    pub fn taken_whole_with(mut self, whole: bool, whole_hold_ms: u32) -> Self {
        self.stream_whole = whole;
        if whole && self.stream_hold_ms.is_some() {
            self.stream_hold_ms = Some(whole_hold_ms);
        }
        self
    }
}

/// Parameters for a deterministic (reproducible) serve. The model's quantisation is already pinned
/// by the canonical model id the consumer routed to, so only the RNG seed needs carrying;
/// temperature is forced to 0 by the provider when this is present. See [`ServeRequest::deterministic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicParams {
    /// The RNG seed the provider pins for this serve. A fixed value makes generation reproducible
    /// across providers running the same model + quant.
    pub seed: u64,
}

impl ServeRequest {
    pub fn encode(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("ServeRequest serializes")
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, AdapterError> {
        serde_json::from_slice(bytes).map_err(|e| AdapterError::Parse(e.to_string()))
    }
}

const TAG_DELTA: u8 = 0x01;
const TAG_DONE: u8 = 0x02;

/// Whether `frame` is an encoded [`ServeChunk::Done`], without decoding it.
pub fn is_done_frame(frame: &[u8]) -> bool {
    frame.first() == Some(&TAG_DONE)
}
const TAG_ERROR: u8 = 0x03;
const TAG_TOOLCALLS: u8 = 0x04;

/// One frame the provider streams back to the consumer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeChunk {
    /// A text fragment of the completion.
    Delta(String),
    /// The tool calls the model requested this turn (OpenAI `tool_calls`). Sent once,
    /// terminal, just before `Done` — structured data that can't ride the text `Delta`
    /// path. Absent when the model produced plain text.
    ToolCalls(Vec<ToolCall>),
    /// End of stream + the completion token count (for the co-signed receipt) and the
    /// per-request [`ServeMetrics`] (engine numbers + provider serve time).
    Done { tokens: u64, metrics: ServeMetrics },
    /// The provider/engine failed; the stream ends with this instead of `Done`.
    Error(String),
}

impl ServeChunk {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            ServeChunk::Delta(s) => {
                let mut b = Vec::with_capacity(1 + s.len());
                b.push(TAG_DELTA);
                b.extend_from_slice(s.as_bytes());
                b
            }
            ServeChunk::Done { tokens, metrics } => {
                // tag · u64 tokens · JSON(metrics). One frame per request, so JSON's fine
                // and keeps the metric set extensible.
                let json = serde_json::to_vec(metrics).unwrap_or_default();
                let mut b = Vec::with_capacity(9 + json.len());
                b.push(TAG_DONE);
                b.extend_from_slice(&tokens.to_le_bytes());
                b.extend_from_slice(&json);
                b
            }
            ServeChunk::Error(s) => {
                let mut b = Vec::with_capacity(1 + s.len());
                b.push(TAG_ERROR);
                b.extend_from_slice(s.as_bytes());
                b
            }
            ServeChunk::ToolCalls(calls) => {
                // tag · JSON(Vec<ToolCall>). One frame per request (terminal), so JSON is
                // fine and keeps the tool-call shape extensible.
                let json = serde_json::to_vec(calls).unwrap_or_default();
                let mut b = Vec::with_capacity(1 + json.len());
                b.push(TAG_TOOLCALLS);
                b.extend_from_slice(&json);
                b
            }
        }
    }

    /// Whether an encoded frame is a **terminal** (`Done`/`Error`) chunk — the last frame of
    /// a stream. The provider's streaming buffer sets its `done` flag atomically with appending
    /// such a frame, so a poll never observes `done` without the terminal chunk being fetchable.
    pub fn frame_is_terminal(encoded: &[u8]) -> bool {
        matches!(encoded.first(), Some(&TAG_DONE) | Some(&TAG_ERROR))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, AdapterError> {
        match bytes.first() {
            Some(&TAG_DELTA) => Ok(ServeChunk::Delta(
                String::from_utf8_lossy(&bytes[1..]).into_owned(),
            )),
            Some(&TAG_DONE) if bytes.len() >= 9 => {
                let mut t = [0u8; 8];
                t.copy_from_slice(&bytes[1..9]);
                let metrics = serde_json::from_slice(&bytes[9..]).unwrap_or_default();
                Ok(ServeChunk::Done { tokens: u64::from_le_bytes(t), metrics })
            }
            Some(&TAG_ERROR) => Ok(ServeChunk::Error(
                String::from_utf8_lossy(&bytes[1..]).into_owned(),
            )),
            Some(&TAG_TOOLCALLS) => serde_json::from_slice(&bytes[1..])
                .map(ServeChunk::ToolCalls)
                .map_err(|e| AdapterError::Parse(format!("serve chunk: bad tool_calls frame: {e}"))),
            _ => Err(AdapterError::Parse("serve chunk: bad/short frame".into())),
        }
    }
}

/// Outcome of serving one request (returned to the wiring layer for the receipt).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServeSummary {
    /// Completion tokens generated (0 on a failed request).
    pub tokens: u64,
    /// Whether the stream completed cleanly (vs ending in an error frame).
    pub ok: bool,
    /// Engine + provider-serve metrics from the `Done` frame.
    pub metrics: ServeMetrics,
    /// Consumer-side: time spent in `discover` (ns). Set by the consumer; 0 provider-side.
    pub discover_ns: u64,
    /// Consumer-side: the `proxy_forward` round-trip (ns) = network RTT + provider serve.
    /// Set by the consumer; 0 provider-side.
    pub proxy_roundtrip_ns: u64,
    /// Tool calls the model requested (OpenAI `tool_calls`), from the `ToolCalls` frame;
    /// empty for a plain-text completion. The gateway emits these as the assistant turn's
    /// `tool_calls` with `finish_reason: "tool_calls"`.
    pub tool_calls: Vec<ToolCall>,
    /// Consumer-side: the authenticity tier this consumer had established for the provider that
    /// served (shown to the client, which can require a minimum). `None` provider-side and for a
    /// serve by our own provider.
    pub authenticity: Option<openhydra_protocol::trust::AuthenticityTier>,
    /// Consumer-side: the provider streamed this serve, so `proxy_roundtrip_ns` is the time to its
    /// first acknowledgement (sent before it generates), not the whole serve.
    pub streamed: bool,
    /// Consumer-side: the tokens the provider claimed, when that is more than `tokens` (what this
    /// consumer signs for and pays, after the delivered-text bound and the tokenizer recount).
    pub claimed_tokens: Option<u64>,
    /// Consumer-side: the tokenizer check of this serve's bill is still running (the counters were
    /// busy); `tokens` is the bill until it settles.
    pub recount_pending: bool,
    /// Consumer-side: the provider that served (its libp2p id), for per-provider metrics. Empty
    /// provider-side.
    pub provider: String,
    /// Consumer-side: the name the model was served under (the announced name: an old weight-file
    /// name the client asked for resolves to its stem). Metrics label by this, never by whatever
    /// string the client sent. Empty provider-side.
    pub served_model: String,
    /// Consumer-side: the model's card provider couldn't serve (`offline`, `overloaded`, `refused`)
    /// and another provider of the same version did instead. `None` otherwise.
    pub card_fallback: Option<String>,
    /// Consumer-side: where the reply was served, for people to see (the app under each reply,
    /// `/model` in a coding tool). `Unknown` provider-side.
    pub served_on: ServedOn,
    /// Gateway-side: `openhydra/auto`'s earlier choices that failed before answering, as
    /// (model, reason), when a later choice answered. Empty otherwise.
    pub auto_skipped: Vec<(String, String)>,
    /// Consumer-side: facts about this one answer for the person who asked (the app's "About this
    /// answer"). Default provider-side.
    pub facts: AnswerFacts,
    /// Provider-side: it failed because the engine serving the model is gone
    /// ([`AdapterError::engine_gone`]): the provider looks at its engines again (18 Dec 2026).
    pub engine_gone: bool,
}

/// Facts about one answer, as the consumer saw it, reported to its own client (the gateway's
/// `openhydra` block). Nothing here goes on the network.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnswerFacts {
    /// How this consumer was connected to the provider when the answer finished: `this_computer`
    /// (its own provider), `direct` or `relayed`; `None` when not known.
    pub route: Option<&'static str>,
    /// The receipt number this answer settles under, when a receipt is asked for.
    pub receipt_nonce: Option<[u8; 16]>,
    /// The question (and the start of the answer) is kept for a while and may be sent again to other
    /// providers of the model to check this one (audit replay).
    pub audit_copy: bool,
    /// Tokens a second as this consumer received the answer, first delta to last, in tenths; `None`
    /// when it came at once or had fewer than 2 tokens.
    pub measured_tps_tenths: Option<u32>,
    /// A paid answer's charge, from the consumer's payment channel with the provider (U1, devnet test
    /// 23 Dec): `None` for an answer settled in credit, and while [`Self::payment_pending`].
    pub payment: Option<PaidCharge>,
    /// The answer is paid from a channel, but its charge is worked out after the answer (its token
    /// count is still being checked): it is on the answer's receipt once known.
    pub payment_pending: bool,
}

/// What one paid answer cost, as the consumer charged it from its payment channel with the provider:
/// `charge_micros` is exactly `input_tokens × in + output_tokens × out` at the provider's price per
/// million tokens (rounded up, as [`crate::prices::Price::charge`] does).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PaidCharge {
    /// The input tokens charged for: the engine's count of the prompt, which in a conversation is
    /// the whole chat so far, not only the last question.
    pub input_tokens: u64,
    /// The output tokens charged for (after the consumer's checks of the provider's count).
    pub output_tokens: u64,
    /// The charge, in micro-USDC (the token's smallest unit).
    pub charge_micros: u64,
    /// The price, in micro-USDC per million tokens, input and output.
    pub in_per_mtok_micros: u64,
    pub out_per_mtok_micros: u64,
    /// The provider's libp2p id.
    pub provider: String,
    /// The channel it is paid from (its address, base58); "" when not known.
    pub channel: String,
    /// Fix round 12 (P7-1): its prompt was charged at its input bound, the most the request could
    /// be charged for, because no count of the engine's reached this node (an answer stopped
    /// before its provider could count its prompt, a provider that predates the count on Stop, an
    /// engine that counts none). Left out when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub input_at_bound: bool,
}

/// The rate, in tenths of a token a second, of `tokens` received over `span`: `None` under 2 tokens or
/// 50 ms (a reply that arrived at once says nothing about speed).
pub fn measured_tps_tenths(tokens: u64, span: std::time::Duration) -> Option<u32> {
    if tokens < 2 || span < std::time::Duration::from_millis(50) {
        return None;
    }
    let tps = tokens as f64 / span.as_secs_f64();
    u32::try_from((tps * 10.0).round() as u64).ok()
}

/// Where a reply was served, as a person would put it: on this machine, in a private swarm, inside
/// the private (keyed) network, by someone on the public network, or by a hosted API.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ServedOn {
    #[default]
    Unknown,
    /// By this machine's own provider, on a gateway only this machine reaches: nothing left it.
    ThisMachine,
    /// By the gateway's own provider, on a gateway other machines reach: the caller may be
    /// elsewhere, so "your machine" would be wrong.
    GatewayMachine,
    /// On the private route to a private card's provider (the request carried the swarm's
    /// membership credential): inside that swarm, named from the credential ("" if unnamed).
    PrivateSwarm(String),
    /// On a keyed private network: by one of the organisation's nodes.
    PrivateNetwork,
    /// On a private deployment that isn't keyed (its own bootstraps, not OpenHydra's): by another
    /// node of that deployment.
    Deployment,
    /// By a provider on OpenHydra's public network.
    PublicNetwork,
    /// By a hosted API through a BYOK key (its name, e.g. "Anthropic").
    HostedApi(String),
}

impl ServedOn {
    /// The machine-readable name (`served_on` in a response's `openhydra` block); `None` when unknown.
    pub fn key(&self) -> Option<&'static str> {
        match self {
            ServedOn::Unknown => None,
            ServedOn::ThisMachine => Some("this_machine"),
            ServedOn::GatewayMachine => Some("gateway_machine"),
            ServedOn::PrivateSwarm(_) => Some("private_swarm"),
            ServedOn::PrivateNetwork => Some("private_network"),
            ServedOn::Deployment => Some("private_deployment"),
            ServedOn::PublicNetwork => Some("public_network"),
            ServedOn::HostedApi(_) => Some("hosted_api"),
        }
    }

    /// Where, in words: "on your machine", "in the private swarm “Acme”", "in the private network",
    /// "on the public network", "on Anthropic's hosted API". A swarm's name is its owner's choice:
    /// shown cleaned ([`clean_label`]).
    pub fn phrase(&self) -> Option<String> {
        Some(match self {
            ServedOn::Unknown => return None,
            ServedOn::ThisMachine => "on your machine".into(),
            ServedOn::GatewayMachine => "on the gateway's own machine".into(),
            ServedOn::PrivateSwarm(label) => match clean_label(label).as_str() {
                "" => "in a private swarm".into(),
                n => format!("in the private swarm “{n}”"),
            },
            ServedOn::PrivateNetwork => "in the private network".into(),
            ServedOn::Deployment => "on your private deployment".into(),
            ServedOn::PublicNetwork => "on the public network".into(),
            ServedOn::HostedApi(name) => format!("on {name}'s hosted API"),
        })
    }
}

/// An owner-chosen name, safe to show inside a sentence (the app escapes it anyway, but `/model`
/// puts it in text a coding tool, and its model, reads): only letters, digits, spaces and plain
/// punctuation that means nothing in Markdown, at most 40 characters. Invisible and direction
/// characters, line breaks, quotes, backticks and Markdown syntax all go.
pub fn clean_label(label: &str) -> String {
    let ok = |c: char| c.is_alphanumeric() || c == ' ' || matches!(c, '-' | '.' | ',' | ':' | ';' | '/' | '&' | '+' | '\'' | '@');
    let kept: String = label.chars().map(|c| if c.is_whitespace() { ' ' } else { c }).filter(|&c| ok(c)).take(40).collect();
    kept.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Provider-side: decode an inbound `request`, serve it via `adapter`, and emit each
/// response frame (encoded [`ServeChunk`]) to `send_chunk`.
///
/// The stream always terminates with exactly one `Done` *or* one `Error` frame, so the
/// consumer knows the generation ended. A malformed request, or an engine failure, is
/// reported as an `Error` frame (never panics, never silently drops the stream). The
/// returned [`ServeSummary.tokens`] feeds the co-signed receipt at the wiring layer.
pub fn handle_serve_request(
    request: &[u8],
    adapter: &dyn EngineAdapter,
    send_chunk: &mut dyn FnMut(&[u8]),
) -> ServeSummary {
    let req = match ServeRequest::decode(request) {
        Ok(r) => r,
        Err(e) => {
            send_chunk(&ServeChunk::Error(format!("bad serve request: {e}")).encode());
            return ServeSummary {
                tokens: 0,
                ok: false,
                metrics: ServeMetrics::default(),
                discover_ns: 0,
                proxy_roundtrip_ns: 0,
                tool_calls: Vec::new(),
                authenticity: None,
                streamed: false,
                claimed_tokens: None,
                recount_pending: false,
                provider: String::new(),
                served_model: String::new(),
                card_fallback: None,
                served_on: Default::default(),
                auto_skipped: Vec::new(),
                facts: Default::default(),
                engine_gone: false,
            };
        }
    };
    handle_serve_request_parsed(req, adapter, send_chunk)
}

/// F-C5: serve an already-decoded [`ServeRequest`]. The provider decodes the request once on
/// the inbound path and threads it through throttle/AUP/dispatch, so the hot serve path no
/// longer re-decodes the (potentially large) prompt several times per request.
pub fn handle_serve_request_parsed(
    req: ServeRequest,
    adapter: &dyn EngineAdapter,
    send_chunk: &mut dyn FnMut(&[u8]),
) -> ServeSummary {
    handle_serve_request_within(req, adapter, send_chunk, &mut |_| true)
}

/// [`handle_serve_request_parsed`] that ends the serve early once `keep_going(tokens)` says no, given
/// the tokens sent so far (the stream's text fragments, about one token each): the engine stops,
/// and the serve finishes normally, reported and billed for what was sent.
pub fn handle_serve_request_within(
    req: ServeRequest,
    adapter: &dyn EngineAdapter,
    send_chunk: &mut dyn FnMut(&[u8]),
    keep_going: &mut dyn FnMut(u64) -> bool,
) -> ServeSummary {
    handle_serve_request_watched(req, adapter, send_chunk, keep_going, None)
}

/// How often [`handle_serve_request_watched`] asks whether the serve is still wanted.
const STILL_WANTED_EVERY: std::time::Duration = std::time::Duration::from_millis(250);

/// [`handle_serve_request_within`], plus `still_wanted`, asked every [`STILL_WANTED_EVERY`] from a helper
/// thread while the engine runs. `keep_going` is only asked when text is sent; this also stops the
/// engine when its consumer is gone while no text flows (a long prefill, a tool call being buffered).
pub fn handle_serve_request_watched(
    req: ServeRequest,
    adapter: &dyn EngineAdapter,
    send_chunk: &mut dyn FnMut(&[u8]),
    keep_going: &mut dyn FnMut(u64) -> bool,
    still_wanted: Option<&(dyn Fn() -> bool + Sync)>,
) -> ServeSummary {
    handle_serve_request_counted(req, adapter, send_chunk, keep_going, still_wanted, false)
}

/// [`handle_serve_request_watched`]; with `count_on_stop` (a priced channel answer, fix round 12,
/// P7-1), a serve stopped before the engine reported the prompt's count (its buyer's Stop, its
/// consumer gone, an engine dropped past its limit) asks the engine for it
/// ([`EngineAdapter::count_prompt`]), so its `Done` carries it and the answer is billed its prompt at
/// the engine's count, as one that finishes is, not at its input bound. Asked once, bounded by
/// [`crate::adapter::PROMPT_RECOUNT_TIMEOUT`]; without a count, the `Done` says none, as before.
pub fn handle_serve_request_counted(
    req: ServeRequest,
    adapter: &dyn EngineAdapter,
    send_chunk: &mut dyn FnMut(&[u8]),
    keep_going: &mut dyn FnMut(u64) -> bool,
    still_wanted: Option<&(dyn Fn() -> bool + Sync)>,
    count_on_stop: bool,
) -> ServeSummary {
    // A deterministic serve pins temperature to 0 and carries a fixed seed, overriding any
    // temperature the request also set (2b). Otherwise the request's own sampling is used.
    // Engines disagree on what a zero cap means (some read it as "no limit"), and nothing generated
    // under it is billable; refuse it before the engine runs.
    if req.max_tokens == Some(0) {
        send_chunk(&ServeChunk::Error("max_tokens must be at least 1".into()).encode());
        return ServeSummary { ok: false, ..Default::default() };
    }
    let max_tokens = req.max_tokens;
    let offered = offered_tool_names(&req.tools);
    let (temperature, seed) = match req.deterministic {
        Some(d) => (Some(0.0), Some(d.seed)),
        None => (req.temperature, None),
    };
    let asked = clean_remote_text(&req.model_ref);
    let infer = InferenceRequest {
        model_ref: req.model_ref,
        messages: req.messages,
        max_tokens: req.max_tokens,
        temperature,
        tools: req.tools,
        think: req.think,
        seed,
        stop: Default::default(),
    };
    let stop = infer.stop.clone();

    // Scope the delta sink so its &mut borrow of `send_chunk` ends before the terminal
    // Done/Error frame is sent. Time the whole serve so the consumer can separate network
    // RTT from provider-side processing.
    let serve_start = std::time::Instant::now();
    // The text exactly as sent, measured for the billable count (the consumer measures what it
    // receives the same way).
    let mut delivered = DeliveredText::default();
    let mut fragments = 0u64;
    // When the first piece of text came: the uniform timing figures split the serve there.
    let mut first_text: Option<std::time::Instant> = None;
    let outcome = {
        let mut on_delta = |d: &str| {
            first_text.get_or_insert_with(std::time::Instant::now);
            delivered.push(d);
            fragments += 1;
            send_chunk(&ServeChunk::Delta(d.to_string()).encode());
            if !stop.is_set() && !keep_going(fragments) {
                // Fix round 10 (P5-1): stopped at the request's own limit, the one its engine was asked
                // for (`max_tokens`), the engine ends there by itself: the adapter reads on to its final
                // chunk, for its counts, sending nothing more. Stopped short of it (the credit window,
                // the consumer gone), at once.
                if max_tokens.is_some_and(|m| fragments >= u64::from(m)) {
                    stop.set_at_limit();
                } else {
                    stop.set();
                }
            }
        };
        match still_wanted {
            None => adapter.serve_stream(&infer, &mut on_delta),
            Some(still_wanted) => {
                // The watcher waits on `finished` rather than sleeping, so the engine finishing wakes
                // it at once: the scope can't end, and the terminal frame can't go out, until it has
                // returned (a sleep held every reply's `Done` back by up to STILL_WANTED_EVERY:
                // 250 ms on a 1-token reply, measured 18 Nov).
                let (finished, wait) = std::sync::mpsc::channel::<()>();
                let watched = stop.clone();
                std::thread::scope(|scope| {
                    scope.spawn(move || {
                        // Still watched while the adapter reads on past the limit (its consumer may go).
                        while !watched.stopped_now() {
                            if !still_wanted() {
                                watched.set();
                                break;
                            }
                            match wait.recv_timeout(STILL_WANTED_EVERY) {
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                                _ => break,
                            }
                        }
                    });
                    let outcome = adapter.serve_stream(&infer, &mut on_delta);
                    drop(finished);
                    outcome
                })
            }
        }
    };
    // Stopped early, the engine's count isn't the answer's: what was sent stands in for it. (Stopped at
    // the limit, the engine's prompt count, read from its final chunk, stays in `o.engine`.)
    let outcome = outcome.map(|mut o| {
        if stop.is_set() {
            o.tokens = fragments;
            o.done = true;
        }
        o
    });
    let provider_serve_ns = serve_start.elapsed().as_nanos() as u64;
    let first_text_ns = first_text.map(|t| t.duration_since(serve_start).as_nanos() as u64);
    // P7-1: stopped before the engine's count came (it comes only at the end, on every engine here
    // but MLX's, which counts first), the engine is asked for it, after the serve's own timing.
    let outcome = outcome.map(|mut o| {
        if count_on_stop && stop.is_set() && o.engine.prompt_eval_count == 0 {
            if let Some(n) = adapter.count_prompt(&infer) {
                o.engine.prompt_eval_count = n;
            }
        }
        o
    });

    match outcome {
        Ok(o) => {
            let metrics = ServeMetrics {
                engine: uniform_engine_metrics(&o.engine, o.tokens, provider_serve_ns, first_text_ns),
                provider_serve_ns,
                billing: BILLING_VERSION,
                stopped: stop.is_set(),
                hit_token_limit: o.hit_token_limit && !stop.is_set(),
                load: None,
                statement: None,
                output_limit: None,
            };
            // Tool calls (terminal, structured) go in their own frame just before `Done`, so
            // the consumer sees text deltas → tool_calls → done in order.
            if !o.tool_calls.is_empty() {
                send_chunk(&ServeChunk::ToolCalls(o.tool_calls.clone()).encode());
            }
            // Reported and committed to (and so paid) is the billable count, not the engine's:
            // the serve's own count stays in `metrics.engine` (`eval_count`).
            let tokens =
                billable_tokens(o.tokens, max_tokens, delivered.units() + tool_call_units(&o.tool_calls, &offered));
            send_chunk(&ServeChunk::Done { tokens, metrics: metrics.clone() }.encode());
            ServeSummary {
                tokens,
                ok: true,
                metrics,
                discover_ns: 0,
                proxy_roundtrip_ns: 0,
                tool_calls: o.tool_calls,
                authenticity: None,
                streamed: false,
                claimed_tokens: None,
                recount_pending: false,
                provider: String::new(),
                served_model: String::new(),
                card_fallback: None,
                served_on: Default::default(),
                auto_skipped: Vec::new(),
                facts: Default::default(),
                engine_gone: false,
            }
        }
        Err(e) => {
            // The engine's words stay here.
            eprintln!("openhydra-agent: {} couldn't be answered: {}", asked, clean_remote_text(&e.to_string()));
            send_chunk(&ServeChunk::Error(e.for_others().into()).encode());
            ServeSummary {
                tokens: 0,
                ok: false,
                metrics: ServeMetrics { provider_serve_ns, ..Default::default() },
                discover_ns: 0,
                proxy_roundtrip_ns: 0,
                tool_calls: Vec::new(),
                authenticity: None,
                streamed: false,
                claimed_tokens: None,
                recount_pending: false,

                provider: String::new(),

                served_model: String::new(),

                card_fallback: None,
                served_on: Default::default(),
                auto_skipped: Vec::new(),
                facts: Default::default(),
                engine_gone: e.engine_gone(),
            }
        }
    }
}

/// Frame a buffered sequence of encoded chunks for one-shot delivery: repeated
/// `[u32-LE len][encoded ServeChunk]`. The first transport is buffered request/response
/// (the inbound libp2p reply is one-shot); push-based incremental streaming is a later
/// refinement that pushes each [`ServeChunk`] to the consumer's `reply_to` directly.
pub fn frame_response(encoded_chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut buf = Vec::new();
    for c in encoded_chunks {
        buf.extend_from_slice(&(c.len() as u32).to_le_bytes());
        buf.extend_from_slice(c);
    }
    buf
}

/// Reconnect-and-fetch (long-serve drop tolerance): a consumer whose serve connection was
/// evicted during a long generation re-requests the buffered result **by nonce** on a fresh
/// circuit, instead of losing the completed work. The provider keys the buffer on the same
/// [`ServeRequest::nonce`] it already records for settlement, so no new correlation id is
/// needed. See `RECONNECT_AND_FETCH_PLAN.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchResponse {
    /// The buffered serve frames — byte-identical to what a fresh serve round-trip returns,
    /// so the consumer decodes them with [`parse_response`] exactly as usual.
    Ready(Vec<u8>),
    /// The serve is still running (buffer holds a Generating marker); retry after a backoff.
    Generating,
    /// No buffered result under this nonce — the provider restarted or the buffer TTL expired.
    /// The consumer re-serves from scratch (deterministic engines cache-hit).
    NotFound,
    /// The fetch's libp2p-authenticated sender is not the consumer that committed the nonce.
    /// Guards against a peer that learns/guesses a nonce fetching another consumer's result.
    Forbidden,
}

const FETCH_READY: u8 = 0x01;
const FETCH_GENERATING: u8 = 0x02;
const FETCH_NOTFOUND: u8 = 0x03;
const FETCH_FORBIDDEN: u8 = 0x04;

impl FetchResponse {
    /// Whether an encoded response is [`FetchResponse::Ready`] (carries the result), without
    /// decoding it.
    pub fn encoded_is_ready(bytes: &[u8]) -> bool {
        bytes.first() == Some(&FETCH_READY)
    }

    pub fn encode(&self) -> Vec<u8> {
        match self {
            FetchResponse::Ready(framed) => {
                let mut b = Vec::with_capacity(1 + framed.len());
                b.push(FETCH_READY);
                b.extend_from_slice(framed);
                b
            }
            FetchResponse::Generating => vec![FETCH_GENERATING],
            FetchResponse::NotFound => vec![FETCH_NOTFOUND],
            FetchResponse::Forbidden => vec![FETCH_FORBIDDEN],
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, AdapterError> {
        match bytes.first() {
            Some(&FETCH_READY) => Ok(FetchResponse::Ready(bytes[1..].to_vec())),
            Some(&FETCH_GENERATING) => Ok(FetchResponse::Generating),
            Some(&FETCH_NOTFOUND) => Ok(FetchResponse::NotFound),
            Some(&FETCH_FORBIDDEN) => Ok(FetchResponse::Forbidden),
            _ => Err(AdapterError::Parse("fetch response: bad/empty frame".into())),
        }
    }
}

/// Response to a `FETCH_CHUNKS` poll (streaming serve, P1): the newly-produced serve frames at
/// or after the requested chunk offset, the offset to poll from next, and whether the stream is
/// complete (a terminal `Done`/`Error` chunk is included). `NotFound`/`Forbidden` mirror
/// [`FetchResponse`]. Unlike the buffered `FetchResponse::Ready` (the *whole* result), this
/// carries only the incremental slice `[offset..]`, so a long generation streams in bounded polls
/// instead of one blob under a total-time cap.
#[derive(Debug, PartialEq, Eq)]
pub enum FetchChunksResponse {
    /// `framed` = [`frame_response`] of the chunks `[offset..]` — decode with [`parse_response`].
    /// `next_offset` is the chunk index to request next; `done` marks end-of-stream.
    Chunks { framed: Vec<u8>, next_offset: u32, done: bool },
    /// No buffer under this nonce (provider restarted / TTL expired) — the consumer re-serves.
    NotFound,
    /// The poll's authenticated sender is not the consumer that committed the nonce.
    Forbidden,
    /// The provider shed the `SERVE_STREAM` at submit (worker pool full) — no buffer was
    /// created. Only ever returned as the immediate ack to a `SERVE_STREAM`; the consumer
    /// fails over to another provider (or retries) rather than polling a stream that will
    /// never exist.
    Overloaded,
}

// High, unambiguous discriminator bytes so a streaming consumer can tell a real
// `FetchChunksResponse` from a legacy provider's reply by structural decode alone. A legacy
// provider that doesn't know the `SERVE_STREAM` method byte answers it with a *fixed*
// `frame_response([Error("unsupported method")])`, which begins with that frame's little-endian
// `u32` length prefix (low byte `0x13` = 19, the frame's byte length) — far below `0xF1`. So a
// reply whose first byte is `0xF1..=0xF4` is unambiguously a real streaming reply, and the
// legacy error blob decodes cleanly to a decode error (→ the consumer falls back to the buffered
// `SERVE_REQUEST`). The bytes are kept in the high range as defense-in-depth against any other
// small `frame_response` blob a consumer might mis-probe.
const FC_CHUNKS: u8 = 0xF1;
const FC_NOTFOUND: u8 = 0xF2;
const FC_FORBIDDEN: u8 = 0xF3;
const FC_OVERLOADED: u8 = 0xF4;
/// [`FetchChunksResponse::Chunks`] from a provider that holds polls (long-poll), sent only to a
/// consumer that asked for holds: `0xF5 ‖ next_offset(4 BE) ‖ done(1) ‖ held_ms(4 BE) ‖ framed`.
/// `held_ms` is how long the provider kept the request before answering, so the consumer can tell
/// the network's share of the wait from the provider's.
const FC_CHUNKS_HELD: u8 = 0xF5;

impl FetchChunksResponse {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            FetchChunksResponse::Chunks { framed, next_offset, done } => {
                let mut b = Vec::with_capacity(6 + framed.len());
                b.push(FC_CHUNKS);
                b.extend_from_slice(&next_offset.to_be_bytes());
                b.push(u8::from(*done));
                b.extend_from_slice(framed);
                b
            }
            FetchChunksResponse::NotFound => vec![FC_NOTFOUND],
            FetchChunksResponse::Forbidden => vec![FC_FORBIDDEN],
            FetchChunksResponse::Overloaded => vec![FC_OVERLOADED],
        }
    }

    /// [`encode`](Self::encode) for a consumer that asked for holds: `Chunks` in the held shape,
    /// saying it was kept `held_ms`. The other replies are the same in both shapes.
    pub fn encode_held(&self, held_ms: u32) -> Vec<u8> {
        match self {
            FetchChunksResponse::Chunks { framed, next_offset, done } => {
                let mut b = Vec::with_capacity(10 + framed.len());
                b.push(FC_CHUNKS_HELD);
                b.extend_from_slice(&next_offset.to_be_bytes());
                b.push(u8::from(*done));
                b.extend_from_slice(&held_ms.to_be_bytes());
                b.extend_from_slice(framed);
                b
            }
            other => other.encode(),
        }
    }

    /// How long the provider held this reply, when it is in the held shape (`None` otherwise: an
    /// older provider, or a reply it didn't hold, such as a shed poll's).
    pub fn held_ms(bytes: &[u8]) -> Option<u32> {
        match bytes {
            [FC_CHUNKS_HELD, _, _, _, _, _, a, b, c, d, ..] => Some(u32::from_be_bytes([*a, *b, *c, *d])),
            _ => None,
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, AdapterError> {
        match bytes.first() {
            Some(&FC_CHUNKS_HELD) => {
                if bytes.len() < 10 {
                    return Err(AdapterError::Parse("fetch-chunks: short header".into()));
                }
                let next_offset = u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
                let done = bytes[5] != 0;
                Ok(FetchChunksResponse::Chunks { framed: bytes[10..].to_vec(), next_offset, done })
            }
            Some(&FC_CHUNKS) => {
                if bytes.len() < 6 {
                    return Err(AdapterError::Parse("fetch-chunks: short header".into()));
                }
                let next_offset = u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
                let done = bytes[5] != 0;
                Ok(FetchChunksResponse::Chunks { framed: bytes[6..].to_vec(), next_offset, done })
            }
            Some(&FC_NOTFOUND) => Ok(FetchChunksResponse::NotFound),
            Some(&FC_FORBIDDEN) => Ok(FetchChunksResponse::Forbidden),
            Some(&FC_OVERLOADED) => Ok(FetchChunksResponse::Overloaded),
            _ => Err(AdapterError::Parse("fetch-chunks: bad/empty frame".into())),
        }
    }
}

/// Parse a [`frame_response`] buffer back into chunks (consumer side).
pub fn parse_response(buffer: &[u8]) -> Result<Vec<ServeChunk>, AdapterError> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < buffer.len() {
        if i + 4 > buffer.len() {
            return Err(AdapterError::Parse("serve response: truncated length prefix".into()));
        }
        let len = u32::from_le_bytes(buffer[i..i + 4].try_into().unwrap()) as usize;
        i += 4;
        if i + len > buffer.len() {
            return Err(AdapterError::Parse("serve response: truncated chunk body".into()));
        }
        out.push(ServeChunk::decode(&buffer[i..i + len])?);
        i += len;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_measured_rate_needs_two_tokens_over_a_real_span() {
        use std::time::Duration;
        assert_eq!(measured_tps_tenths(42, Duration::from_secs(2)), Some(210));
        assert_eq!(measured_tps_tenths(1, Duration::from_secs(2)), None);
        assert_eq!(measured_tps_tenths(500, Duration::from_millis(10)), None, "all at once says nothing");
    }

    #[test]
    fn a_held_chunks_reply_reads_back_and_says_how_long_it_was_held() {
        let r = FetchChunksResponse::Chunks { framed: vec![1, 2, 3], next_offset: 9, done: true };
        let held = r.encode_held(4_321);
        assert_eq!(FetchChunksResponse::held_ms(&held), Some(4_321));
        assert_eq!(FetchChunksResponse::decode(&held).unwrap(), r);
        // The plain shape says nothing about holding, and the other replies are the same in both.
        assert_eq!(FetchChunksResponse::held_ms(&r.encode()), None);
        assert_eq!(FetchChunksResponse::NotFound.encode_held(5), FetchChunksResponse::NotFound.encode());
        assert_eq!(FetchChunksResponse::held_ms(&FetchChunksResponse::Overloaded.encode()), None);
        assert!(FetchChunksResponse::decode(&held[..9]).is_err(), "short held header");
    }

    #[test]
    fn a_request_that_asks_no_hold_is_unchanged_on_the_wire() {
        let json = String::from_utf8(req("p").encode()).unwrap();
        assert!(!json.contains("stream_hold_ms"));
        let mut asked = req("p");
        asked.stream_hold_ms = Some(10_000);
        let back = ServeRequest::decode(&asked.encode()).unwrap();
        assert_eq!(back.stream_hold_ms, Some(10_000));
        // An older consumer's request (no field) reads as asking none.
        assert_eq!(ServeRequest::decode(json.as_bytes()).unwrap().stream_hold_ms, None);
    }

    #[test]
    fn remote_text_is_cut_and_has_no_control_characters() {
        assert_eq!(clean_remote_text("engine down"), "engine down");
        assert_eq!(clean_remote_text("a\nFAKE LOG\r\x1b[31mred\x07"), "a FAKE LOG  [31mred ");
        let long = "é".repeat(1000);
        let c = clean_remote_text(&long);
        assert!(c.len() <= MAX_REMOTE_TEXT_BYTES + '…'.len_utf8() && c.ends_with('…'), "{}", c.len());
        assert!(c.chars().all(|ch| !ch.is_control()));
    }
    use crate::adapter::{DetectedModel, ServeOutcome, ToolCallFunction};

    fn tool_call(name: &str) -> ToolCall {
        ToolCall {
            id: "call_1".into(),
            kind: "function".into(),
            function: ToolCallFunction { name: name.into(), arguments: "{}".into() },
        }
    }

    /// An engine that sends no text and runs until it is told to stop (a long prefill, a buffered call).
    struct Silent;
    impl EngineAdapter for Silent {
        fn engine_name(&self) -> &'static str {
            "silent"
        }
        fn detect_models(&self) -> Result<Vec<crate::adapter::DetectedModel>, AdapterError> {
            Ok(vec![])
        }
        fn serve_stream(&self, r: &InferenceRequest, _: &mut dyn FnMut(&str)) -> Result<crate::adapter::ServeOutcome, AdapterError> {
            let started = std::time::Instant::now();
            while !r.stop.is_set() {
                if started.elapsed() > std::time::Duration::from_secs(10) {
                    return Err(AdapterError::Provider("never stopped".into()));
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Ok(Default::default())
        }
    }

    #[test]
    fn a_serve_with_no_text_flowing_stops_once_it_is_no_longer_wanted() {
        let started = std::time::Instant::now();
        let deadline = started + std::time::Duration::from_millis(300);
        let still_wanted = move || std::time::Instant::now() < deadline;
        let mut frames = Vec::new();
        handle_serve_request_watched(req("p"), &Silent, &mut |c| frames.push(c.to_vec()), &mut |_| true, Some(&still_wanted));
        assert!(started.elapsed() < std::time::Duration::from_secs(2), "{:?}", started.elapsed());
    }

    /// Fix round 10 (P5-1): a serve stopped at its request's own limit (the `max_tokens` its engine is
    /// asked for) is stopped at the limit, not now: its adapter reads on to the engine's final chunk,
    /// and the prompt count there reaches the `Done` (which a priced answer is billed by). Stopped
    /// short of the limit (the credit window, the consumer gone), it is stopped now, as before.
    #[test]
    fn a_serve_stopped_at_its_limit_keeps_the_engines_prompt_count() {
        /// Sends a piece at a time until stopped; its final chunk (the prompt's 17 tokens) is read only
        /// when it isn't stopped now.
        struct Engine;
        impl EngineAdapter for Engine {
            fn engine_name(&self) -> &'static str {
                "engine"
            }
            fn detect_models(&self) -> Result<Vec<crate::adapter::DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(&self, r: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<crate::adapter::ServeOutcome, AdapterError> {
                for _ in 0..10 {
                    if r.stop.is_set() {
                        break;
                    }
                    on_delta("ab");
                }
                let prompt_eval_count = if r.stop.stopped_now() { 0 } else { 17 };
                Ok(crate::adapter::ServeOutcome { tokens: 10, done: true, engine: EngineMetrics { prompt_eval_count, eval_count: 10, ..Default::default() }, ..Default::default() })
            }
        }
        for (budget, prompt) in [(4u64, Some(17)), (3, None)] {
            let mut r = req("p");
            r.max_tokens = Some(4);
            let mut frames = Vec::new();
            let summary = handle_serve_request_within(r, &Engine, &mut |c| frames.push(c.to_vec()), &mut |sent| sent < budget);
            assert_eq!((summary.tokens, input_tokens(&summary.metrics), summary.metrics.stopped), (budget, prompt, true), "stopped at {budget}");
            let mut tally = StreamTally::default();
            frames.iter().for_each(|f| tally.push_encoded(f));
            assert_eq!((tally.billable(Some(4)), tally.input_tokens()), (budget, prompt), "the consumer counts the same");
        }
    }

    /// Fix round 12 (P7-1): a priced answer (`count_on_stop`) stopped before its engine's count is
    /// counted by its engine once stopped, so its `Done` carries the count, and the consumer reads
    /// it; once, and only then: not for an answer that isn't priced, one that finished, or one whose
    /// engine had counted already (stopped at its limit, its final chunk read). An engine that can't
    /// count leaves the `Done` with none, as before.
    #[test]
    fn a_priced_serve_stopped_before_its_count_is_counted_once_stopped() {
        struct Engine {
            counts: std::sync::atomic::AtomicU32,
            answer: Option<u64>,
        }
        impl EngineAdapter for Engine {
            fn engine_name(&self) -> &'static str {
                "engine"
            }
            fn detect_models(&self) -> Result<Vec<crate::adapter::DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(&self, r: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<crate::adapter::ServeOutcome, AdapterError> {
                for _ in 0..10 {
                    if r.stop.is_set() {
                        break;
                    }
                    on_delta("ab");
                }
                let prompt_eval_count = if r.stop.stopped_now() { 0 } else { 17 };
                Ok(crate::adapter::ServeOutcome { tokens: 10, done: true, engine: EngineMetrics { prompt_eval_count, eval_count: 10, ..Default::default() }, ..Default::default() })
            }
            fn count_prompt(&self, r: &InferenceRequest) -> Option<u64> {
                assert_eq!(r.max_tokens, Some(4), "the answer's own request (the adapter asks for one token of it)");
                self.counts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.answer
            }
        }
        // (priced, stopped after, the engine's own count when it isn't stopped now) → (counted, prompt in the Done)
        for (priced, budget, answer, counted, prompt) in [
            (true, 3u64, Some(17), 1, Some(17)),   // stopped now: counted once stopped
            (true, 3, None, 1, None),              // the engine can't count: no count, as before
            (false, 3, Some(17), 0, None),         // not priced: not asked
            (true, 4, Some(17), 0, Some(17)),      // stopped at its limit, its final chunk read
            (true, 100, Some(17), 0, Some(17)),    // finished
        ] {
            let engine = Engine { counts: Default::default(), answer };
            let mut r = req("p");
            r.max_tokens = Some(4);
            let mut frames = Vec::new();
            let summary = handle_serve_request_counted(r, &engine, &mut |c| frames.push(c.to_vec()), &mut |sent| sent < budget, None, priced);
            let case = format!("priced {priced}, stopped after {budget}, count {answer:?}");
            assert_eq!(engine.counts.load(std::sync::atomic::Ordering::SeqCst), counted, "{case}");
            assert_eq!(input_tokens(&summary.metrics), prompt, "{case}");
            let mut tally = StreamTally::default();
            frames.iter().for_each(|f| tally.push_encoded(f));
            assert_eq!((tally.billable(Some(4)), tally.input_tokens()), (budget.min(4), prompt), "{case}: the consumer counts the same");
        }
    }

    /// An engine that answers one token at once.
    struct Quick;
    impl EngineAdapter for Quick {
        fn engine_name(&self) -> &'static str {
            "quick"
        }
        fn detect_models(&self) -> Result<Vec<crate::adapter::DetectedModel>, AdapterError> {
            Ok(vec![])
        }
        fn serve_stream(&self, _: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<crate::adapter::ServeOutcome, AdapterError> {
            on_delta("OK");
            Ok(crate::adapter::ServeOutcome { tokens: 1, done: true, ..Default::default() })
        }
    }

    /// 18 Nov: the watcher slept STILL_WANTED_EVERY between looks, and the serve waited for it, so a
    /// reply's terminal frame went out up to 250 ms after the engine finished (every 1-token reply
    /// took 250 ms at the provider).
    #[test]
    fn a_watched_serve_ends_as_soon_as_its_engine_does() {
        let still_wanted = || true;
        let mut frames = Vec::new();
        let started = std::time::Instant::now();
        handle_serve_request_watched(req("p"), &Quick, &mut |c| frames.push(c.to_vec()), &mut |_| true, Some(&still_wanted));
        let took = started.elapsed();
        assert!(took < STILL_WANTED_EVERY / 5, "the Done waited for the watcher: {took:?}");
        assert!(matches!(ServeChunk::decode(frames.last().unwrap()), Ok(ServeChunk::Done { .. })));
    }

    fn req(reply_to: &str) -> ServeRequest {
        ServeRequest {
            reply_to: reply_to.into(),
            model_ref: "qwen2.5:7b".into(),
            messages: vec![ChatMessage { role: "user".into(), content: "hi".into(), ..Default::default() }],
            max_tokens: Some(64),
            temperature: None,
            tools: Vec::new(),
            think: None,
            nonce: [0u8; 16],
            credential: None,
            deterministic: None,
            settlement_peg: None,
            settlement_domain: None,
            settlement_wallet: None,
            stream_hold_ms: None, stream_whole: false, accepts: Vec::new(), card_proof: None, channel_terms: None,
        }
    }

    /// A canned adapter: emits fixed deltas (or fails) without any engine.
    struct StubAdapter {
        deltas: Vec<String>,
        tokens: u64,
        fail: Option<AdapterError>,
    }

    impl EngineAdapter for StubAdapter {
        fn engine_name(&self) -> &'static str {
            "stub"
        }
        fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
            Ok(vec![])
        }
        fn serve_stream(
            &self,
            _request: &InferenceRequest,
            on_delta: &mut dyn FnMut(&str),
        ) -> Result<ServeOutcome, AdapterError> {
            if let Some(e) = &self.fail {
                return Err(e.clone());
            }
            for d in &self.deltas {
                on_delta(d);
            }
            Ok(ServeOutcome { tokens: self.tokens, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
        }
    }

    // ── uniform timing figures (12 Dec 2026) ──

    /// An engine that reports figures of its own (`reported`), waits `before_first` before its first
    /// piece of text, then sends three pieces `gap` apart.
    struct TimedStub {
        reported: EngineMetrics,
        before_first: std::time::Duration,
        gap: std::time::Duration,
        texts: usize,
    }
    impl EngineAdapter for TimedStub {
        fn engine_name(&self) -> &'static str {
            "stub"
        }
        fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
            Ok(vec![])
        }
        fn serve_stream(&self, _r: &InferenceRequest, on_delta: &mut dyn FnMut(&str)) -> Result<ServeOutcome, AdapterError> {
            std::thread::sleep(self.before_first);
            for i in 0..self.texts {
                if i > 0 {
                    std::thread::sleep(self.gap);
                }
                on_delta("x");
            }
            Ok(ServeOutcome { tokens: 9, done: true, engine: self.reported, tool_calls: Vec::new(), hit_token_limit: false })
        }
    }

    /// Ollama's figures (its own timers, a load time), an OpenAI-compatible server's (measured, no
    /// load), a hosted engine's (counts only).
    fn engines_reported() -> [(&'static str, EngineMetrics); 3] {
        [
            ("ollama", EngineMetrics { total_duration_ns: 7_400_000_000, load_duration_ns: 7_000_000_000, prompt_eval_count: 17, prompt_eval_duration_ns: 123_456, eval_count: 4242, eval_duration_ns: 999 }),
            ("openai", EngineMetrics { total_duration_ns: 31_000_000, prompt_eval_count: 17, prompt_eval_duration_ns: 11_000_000, eval_count: 9, eval_duration_ns: 20_000_000, ..Default::default() }),
            ("hosted", EngineMetrics { prompt_eval_count: 17, eval_count: 9, ..Default::default() }),
        ]
    }

    fn served_metrics(reported: EngineMetrics, texts: usize) -> ServeMetrics {
        let ms = std::time::Duration::from_millis;
        let adapter = TimedStub { reported, before_first: ms(30), gap: ms(15), texts };
        let (frames, _) = collect_chunks(&req("c").encode(), &adapter);
        match frames.last() {
            Some(ServeChunk::Done { metrics, .. }) => metrics.clone(),
            other => panic!("{other:?}"),
        }
    }

    /// Every engine's answer carries the same figures, filled the same way: the provider's own
    /// measurement, never the engine's (no load time from Ollama alone).
    #[test]
    fn an_answer_carries_the_same_timing_figures_whatever_the_engine() {
        for (engine, reported) in engines_reported() {
            let m = served_metrics(reported, 3);
            let e = m.engine;
            assert_eq!(e.load_duration_ns, 0, "{engine}: no engine's load time is sent");
            assert_eq!(e.total_duration_ns, m.provider_serve_ns, "{engine}: the provider's own measurement");
            assert!(e.prompt_eval_duration_ns >= 30_000_000, "{engine}: time to the first text: {e:?}");
            assert!(e.eval_duration_ns >= 30_000_000, "{engine}: first text to the end: {e:?}");
            assert_eq!(e.prompt_eval_duration_ns + e.eval_duration_ns, e.total_duration_ns, "{engine}");
            assert_eq!(e.eval_count, 9, "{engine}: the serve's own count");
            assert_eq!(e.prompt_eval_count, 17, "{engine}: the input count billing needs");
        }
    }

    /// The figures themselves, without the clock: the engine's are dropped, the measured ones kept.
    #[test]
    fn the_uniform_figures_come_from_the_provider_measurement_alone() {
        for (engine, reported) in engines_reported() {
            assert_eq!(
                uniform_engine_metrics(&reported, 9, 1_000, Some(250)),
                EngineMetrics { total_duration_ns: 1_000, load_duration_ns: 0, prompt_eval_count: 17, prompt_eval_duration_ns: 250, eval_count: 9, eval_duration_ns: 750 },
                "{engine}"
            );
            // No text at all (tool calls only): all of it is before the first text.
            let none = uniform_engine_metrics(&reported, 0, 1_000, None);
            assert_eq!((none.prompt_eval_duration_ns, none.eval_duration_ns), (1_000, 0), "{engine}");
            // A first text after the end (clock skew) can't make a negative decode time.
            assert_eq!(uniform_engine_metrics(&reported, 9, 1_000, Some(5_000)).eval_duration_ns, 0, "{engine}");
        }
    }

    /// The wire keeps every field (an older gateway or app reads all six), so an answer from this
    /// provider still decodes there.
    #[test]
    fn the_uniform_figures_keep_every_wire_field() {
        let m = served_metrics(engines_reported()[0].1, 2);
        let v = serde_json::to_value(&m).unwrap();
        for f in ["total_duration_ns", "load_duration_ns", "prompt_eval_count", "prompt_eval_duration_ns", "eval_count", "eval_duration_ns"] {
            assert!(v["engine"].get(f).is_some(), "{f} missing: {v}");
        }
        assert_eq!(v["engine"]["load_duration_ns"], 0);
    }

    fn collect_chunks(request: &[u8], adapter: &dyn EngineAdapter) -> (Vec<ServeChunk>, ServeSummary) {
        let mut frames: Vec<ServeChunk> = Vec::new();
        let summary = handle_serve_request(request, adapter, &mut |bytes| {
            frames.push(ServeChunk::decode(bytes).unwrap());
        });
        (frames, summary)
    }

    #[test]
    fn a_serve_out_of_budget_stops_the_engine_and_bills_what_was_sent() {
        struct Long;
        impl EngineAdapter for Long {
            fn engine_name(&self) -> &'static str {
                "long"
            }
            fn detect_models(&self) -> Result<Vec<crate::adapter::DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(
                &self,
                req: &InferenceRequest,
                on_delta: &mut dyn FnMut(&str),
            ) -> Result<crate::adapter::ServeOutcome, AdapterError> {
                let mut sent = 0;
                for _ in 0..100 {
                    if req.stop.is_set() {
                        break;
                    }
                    on_delta("tok ");
                    sent += 1;
                }
                // An engine that ran to the end would report 100.
                Ok(crate::adapter::ServeOutcome { tokens: if sent == 100 { 100 } else { 0 }, done: sent == 100, ..Default::default() })
            }
        }
        let mut req = req("p");
        req.max_tokens = Some(1000);
        let mut frames = Vec::new();
        let summary = handle_serve_request_within(req, &Long, &mut |c| frames.push(c.to_vec()), &mut |sent| sent < 7);
        assert!(summary.ok);
        let deltas = frames.iter().filter(|f| matches!(ServeChunk::decode(f), Ok(ServeChunk::Delta(_)))).count();
        assert_eq!(deltas, 7, "the engine stopped once the budget said so");
        assert_eq!(summary.tokens, 7, "billed for what was sent");
        // A consumer that read the stream up to just before Done is owed the same count as the
        // stopped serve reports (rule 4), and with the Done frame, exactly what it says.
        let mut before_done = StreamTally::default();
        let mut all = StreamTally::default();
        for f in &frames {
            if matches!(ServeChunk::decode(f), Ok(ServeChunk::Delta(_))) {
                before_done.push_encoded(f);
            }
            all.push_encoded(f);
        }
        assert_eq!(before_done.billable(Some(1000)), 7);
        assert_eq!(all.billable(Some(1000)), summary.tokens);
    }

    /// Tool-call template overhead measured per model family (review B4): the tokens of the
    /// assistant's tool-call turn, as the family's own chat template renders it (end-of-turn
    /// included), beyond the tokens of the call's name and arguments. Measured with each family's
    /// tokenizer and template (transformers `apply_chat_template`) on three calls; the worst is kept.
    /// Families not yet measured: Mistral, Gemma 3, DeepSeek, gpt-oss.
    const MEASURED_TOOL_CALL_OVERHEAD: &[(&str, u64)] = &[
        ("Qwen3 0.6B/4B (empty think block included)", 17),
        ("Llama 3.2 1B", 9),
    ];

    #[test]
    fn the_tool_call_allowance_covers_every_measured_template() {
        for (family, overhead) in MEASURED_TOOL_CALL_OVERHEAD {
            assert!(TOOL_CALL_TOKEN_ALLOWANCE >= overhead + 4, "{family}: overhead {overhead}");
        }
    }

    #[test]
    fn a_partial_stream_is_counted_by_fragment_within_the_text_and_request_bounds() {
        let mut t = StreamTally::default();
        assert_eq!(t.billable(None), 0);
        for _ in 0..40 {
            t.push_delta("ab");
        }
        assert_eq!(t.billable(None), 40, "one per fragment");
        assert_eq!(t.billable(Some(25)), 25, "never past max_tokens");
        // Fragments with no text are bounded by the text measure (+ the slack), as any count is.
        let mut empty = StreamTally::default();
        for _ in 0..500 {
            empty.push_delta("");
        }
        assert_eq!(empty.billable(None), BILLABLE_TOKEN_SLACK);
        // Counting encoded frames is the same as counting received fragments; tool calls and errors
        // add nothing before Done.
        let mut enc = StreamTally::default();
        for _ in 0..40 {
            enc.push_encoded(&ServeChunk::Delta("ab".into()).encode());
        }
        enc.push_encoded(&ServeChunk::ToolCalls(vec![]).encode());
        enc.push_encoded(&ServeChunk::Error("engine died".into()).encode());
        assert_eq!(enc, t);
        enc.push_encoded(&ServeChunk::Done { tokens: 33, metrics: Default::default() }.encode());
        assert_eq!(enc.billable(Some(40)), 33, "an honest Done count stands");
        assert_eq!(enc.billable(Some(25)), 25, "never past max_tokens");
    }

    /// Review round 4 C1: a `Done` frame can't bill more than the frames carried, so a provider's
    /// reply to a stream close can't make its consumer sign for an invented count.
    #[test]
    fn a_done_count_is_bounded_by_what_the_stream_carried() {
        let mut t = StreamTally::default();
        for _ in 0..10 {
            t.push_encoded(&ServeChunk::Delta("ab".into()).encode());
        }
        t.push_encoded(&ServeChunk::Done { tokens: 10_000_000, metrics: Default::default() }.encode());
        assert_eq!(t.billable(None), 20 + BILLABLE_TOKEN_SLACK, "bounded by the text it carried");
        assert_eq!(t.billable(Some(15)), 15);
        // Tool calls raise the bound by at most their units and the allowance.
        let call = ToolCall {
            id: "c".into(),
            kind: "function".into(),
            function: crate::adapter::ToolCallFunction { name: "f".into(), arguments: "{}".into() },
        };
        let mut with_calls = t;
        with_calls.push_encoded(&ServeChunk::ToolCalls(vec![call.clone()]).encode());
        assert_eq!(with_calls.billable(None), 20 + 3 + TOOL_CALL_TOKEN_ALLOWANCE + BILLABLE_TOKEN_SLACK);
        // The bound is never below the exact allowance for any offered set.
        let offered: std::collections::HashSet<String> = ["f".to_string()].into();
        assert!(tool_call_units_at_most(&[call.clone()]) >= tool_call_units(&[call], &offered));
    }

    #[test]
    fn only_a_provider_error_starting_with_the_refusal_is_one() {
        use crate::adapter::AdapterError;
        assert!(is_payment_refusal(&AdapterError::Http(format!("{PAYMENT_REFUSAL}settle first"))));
        // An error that merely mentions it (an engine's text, say) isn't one.
        assert!(!is_payment_refusal(&AdapterError::Http(format!("engine said: {PAYMENT_REFUSAL}x"))));
        assert!(!is_payment_refusal(&AdapterError::Parse(format!("{PAYMENT_REFUSAL}x"))));
    }

    #[test]
    fn the_billable_count_is_bounded_by_the_request_and_the_text() {
        // An honest count is billed as reported.
        assert_eq!(billable_tokens(40, Some(64), 150), 40);
        assert_eq!(billable_tokens(40, None, 150), 40);
        // A billion tokens claimed for a short reply is held to what the text could have taken…
        assert_eq!(billable_tokens(1_000_000_000, None, 30), 30 + BILLABLE_TOKEN_SLACK);
        // …and never past the request's own limit (an engine that runs one over is billed the cap).
        assert_eq!(billable_tokens(1_000_000_000, Some(8), 10_000), 8);
        assert_eq!(billable_tokens(65, Some(64), 10_000), 64);
        // A few textless tokens (end of turn) are allowed for.
        assert_eq!(billable_tokens(12, None, 10), 12);
        assert_eq!(billable_tokens(u64::MAX, None, u64::MAX), u64::MAX);
    }

    #[test]
    fn padding_with_whitespace_adds_nothing_to_the_measure() {
        let measure = |parts: &[&str]| {
            let mut t = DeliveredText::default();
            parts.iter().for_each(|p| t.push(p));
            t.units()
        };
        assert_eq!(measure(&["héllo"]), 6, "bytes of non-whitespace text");
        assert_eq!(measure(&["a b"]), 3);
        assert_eq!(measure(&["a", "               ", " b"]), 3, "one run of 16, across deltas");
        assert_eq!(measure(&["a", "                ", "\n\n\n\t", " b"]), 4, "a run of 21: two units");
        assert_eq!(measure(&["<think>", "\n\n\n\n\n\n", "</think>"]), 16);
        assert_eq!(measure(&[&"\n".repeat(4_000)]), 250, "a long run is still paid for");
        let call = |args: &str| ToolCall {
            id: "c".into(),
            kind: "function".into(),
            function: crate::adapter::ToolCallFunction { name: "ls".into(), arguments: args.into() },
        };
        let ls = offered_tool_names(&[serde_json::json!({"type": "function", "function": {"name": "ls"}})]);
        assert_eq!(tool_call_units(&[call(r#"{"p":"/"}"#)], &ls), 2 + 9 + TOOL_CALL_TOKEN_ALLOWANCE);
        assert_eq!(
            tool_call_units(&[call(r#"{"p":"/"}"#)], &ls),
            tool_call_units(&[call("{ \"p\" :                  \"/\" }")], &ls) - 5,
            "padding in the arguments counts little"
        );
        assert_eq!(
            tool_call_units(&[call(r#"{"a":1}"#), call(r#"{"a":2}"#)], &ls),
            2 * (2 + 7 + TOOL_CALL_TOKEN_ALLOWANCE)
        );
        // A call to a tool nobody offered, with arguments that aren't a JSON object, repeated, or past
        // the cap earns no allowance: made-up calls can't pad.
        let none = std::collections::HashSet::new();
        assert_eq!(tool_call_units(&[call("{}")], &none), 4);
        assert_eq!(tool_call_units(&[call("junk")], &ls), 6);
        assert_eq!(tool_call_units(&[call("[1]")], &ls), 5);
        assert_eq!(tool_call_units(&[call("{}"), call("{}")], &ls), 2 * 4 + TOOL_CALL_TOKEN_ALLOWANCE);
        let many: Vec<ToolCall> = (0..40).map(|i| call(&format!(r#"{{"i":{i}}}"#))).collect();
        let text: u64 = many.iter().map(|c| 2 + c.function.arguments.len() as u64).sum();
        assert_eq!(tool_call_units(&many, &ls), text + MAX_ALLOWED_TOOL_CALLS as u64 * TOOL_CALL_TOKEN_ALLOWANCE);
    }

    #[test]
    fn a_provider_reports_the_billable_count_the_consumer_recomputes() {
        // The engine counts 500 tokens (hidden reasoning, say) for 11 bytes of answer: the provider
        // reports and commits to the billable count, which is what the consumer computes from the
        // frames it receives — so the honest provider's receipt matches.
        let adapter = StubAdapter { deltas: vec!["Hello".into(), "   ".into(), "world".into()], tokens: 500, fail: None };
        let (frames, summary) = collect_chunks(&req("p").encode(), &adapter);
        let mut seen = DeliveredText::default();
        let mut reported = None;
        for f in &frames {
            match f {
                ServeChunk::Delta(d) => seen.push(d),
                ServeChunk::Done { tokens, .. } => reported = Some(*tokens),
                _ => {}
            }
        }
        let max_tokens = req("p").max_tokens;
        let consumer_signs = billable_tokens(reported.unwrap(), max_tokens, seen.units());
        assert_eq!(summary.tokens, 11 + BILLABLE_TOKEN_SLACK);
        assert_eq!(reported, Some(summary.tokens));
        assert_eq!(consumer_signs, summary.tokens);
    }

    #[test]
    fn a_zero_token_cap_is_refused_before_the_engine_runs() {
        let adapter = StubAdapter { deltas: vec!["never".into()], tokens: 5, fail: None };
        let mut r = req("p");
        r.max_tokens = Some(0);
        let (frames, summary) = collect_chunks(&r.encode(), &adapter);
        assert!(!summary.ok);
        assert_eq!(summary.tokens, 0);
        assert!(matches!(frames.as_slice(), [ServeChunk::Error(_)]));
    }

    #[test]
    fn serve_request_round_trips() {
        let r = req("12D3KooWConsumer");
        assert_eq!(ServeRequest::decode(&r.encode()).unwrap(), r);
    }

    #[test]
    fn serve_request_think_round_trips_and_is_back_compatible() {
        // The new `think` field round-trips…
        let mut r = req("12D3KooWConsumer");
        r.think = Some(false);
        assert_eq!(ServeRequest::decode(&r.encode()).unwrap().think, Some(false));
        // …and an OLD consumer that omits the key still decodes (defaults to None) — no wire break.
        let legacy = br#"{"reply_to":"c","model_ref":"m","messages":[],"nonce":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}"#;
        let decoded = ServeRequest::decode(legacy).expect("legacy ServeRequest without `think` decodes");
        assert_eq!(decoded.think, None);
    }

    #[test]
    fn deterministic_request_pins_temp_zero_and_threads_the_seed() {
        use std::cell::Cell;
        // A capturing adapter that records the temperature + seed it was handed.
        struct CaptureAdapter {
            temperature: Cell<Option<f64>>,
            seed: Cell<Option<u64>>,
        }
        impl EngineAdapter for CaptureAdapter {
            fn engine_name(&self) -> &'static str {
                "capture"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(
                &self,
                request: &InferenceRequest,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<ServeOutcome, AdapterError> {
                self.temperature.set(request.temperature);
                self.seed.set(request.seed);
                Ok(ServeOutcome { tokens: 1, done: true, engine: Default::default(), tool_calls: Vec::new(), hit_token_limit: false })
            }
        }

        // A deterministic request overrides even an explicit temperature and pins the seed.
        let mut r = req("c");
        r.temperature = Some(0.9);
        r.deterministic = Some(DeterministicParams { seed: 7 });
        let adapter = CaptureAdapter { temperature: Cell::new(None), seed: Cell::new(None) };
        let _ = handle_serve_request_parsed(r, &adapter, &mut |_| {});
        assert_eq!(adapter.temperature.get(), Some(0.0), "deterministic pins temp=0");
        assert_eq!(adapter.seed.get(), Some(7), "deterministic threads the seed");

        // A plain request keeps its own sampling and pins no seed.
        let mut r = req("c");
        r.temperature = Some(0.9);
        let adapter = CaptureAdapter { temperature: Cell::new(None), seed: Cell::new(None) };
        let _ = handle_serve_request_parsed(r, &adapter, &mut |_| {});
        assert_eq!(adapter.temperature.get(), Some(0.9));
        assert_eq!(adapter.seed.get(), None);
    }

    #[test]
    fn serve_request_deterministic_round_trips_and_is_back_compatible() {
        // The new `deterministic` field round-trips…
        let mut r = req("c");
        r.deterministic = Some(DeterministicParams { seed: 42 });
        assert_eq!(
            ServeRequest::decode(&r.encode()).unwrap().deterministic,
            Some(DeterministicParams { seed: 42 })
        );
        // …and an OLD consumer that omits the key still decodes (defaults to None) — no wire break.
        let legacy = br#"{"reply_to":"c","model_ref":"m","messages":[],"nonce":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}"#;
        let decoded = ServeRequest::decode(legacy).expect("legacy ServeRequest without `deterministic` decodes");
        assert_eq!(decoded.deterministic, None);
    }

    #[test]
    fn serve_chunk_round_trips_each_variant() {
        for c in [
            ServeChunk::Delta("héllo".into()), // multi-byte utf8
            ServeChunk::ToolCalls(vec![tool_call("get_weather"), tool_call("get_time")]),
            ServeChunk::Done {
                tokens: 4096,
                metrics: ServeMetrics {
                    engine: EngineMetrics { eval_count: 4096, eval_duration_ns: 1_234_567, ..Default::default() },
                    provider_serve_ns: 9_000,
                    billing: BILLING_VERSION,
                    stopped: true,
                    hit_token_limit: true,
                    load: Some(ProviderLoad { in_flight: 2, capacity: 4, decode_tok_s: 87 }),
                    statement: Some(crate::card_drift::ModelStatement { canonical_id: "qwen2/0.5b/q4_k_m/abc".into(), tool_calling: crate::adapter::ToolEvidence::Supported, ..Default::default() }),
                    output_limit: Some(947),
                },
            },
            ServeChunk::Error("boom".into()),
        ] {
            assert_eq!(ServeChunk::decode(&c.encode()).unwrap(), c);
        }
    }

    #[test]
    fn handles_request_streaming_deltas_then_done() {
        let adapter = StubAdapter {
            deltas: vec!["Hello".into(), ", ".into(), "world".into()],
            tokens: 9,
            fail: None,
        };
        let (frames, summary) = collect_chunks(&req("c").encode(), &adapter);
        // The metrics' provider_serve_ns is wall-timed, so check the deltas + Done.tokens
        // structurally rather than comparing the whole metrics struct.
        assert_eq!(frames.len(), 4);
        assert_eq!(frames[0], ServeChunk::Delta("Hello".into()));
        assert_eq!(frames[2], ServeChunk::Delta("world".into()));
        assert!(matches!(frames[3], ServeChunk::Done { tokens: 9, .. }));
        assert_eq!(summary.tokens, 9);
        assert!(summary.ok);
    }

    #[test]
    fn serve_emits_a_tool_calls_frame_before_done() {
        // An adapter that returns tool calls (no text) must produce exactly: ToolCalls → Done,
        // and the summary must carry the calls for the gateway to shape into the assistant turn.
        struct ToolStub;
        impl EngineAdapter for ToolStub {
            fn engine_name(&self) -> &'static str {
                "toolstub"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(
                &self,
                _request: &InferenceRequest,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<ServeOutcome, AdapterError> {
                Ok(ServeOutcome {
                    tokens: 2,
                    done: true,
                    engine: Default::default(),
                    tool_calls: vec![tool_call("get_weather")],
                    hit_token_limit: false,
                })
            }
        }
        let (frames, summary) = collect_chunks(&req("c").encode(), &ToolStub);
        assert_eq!(frames.len(), 2, "no text deltas → just ToolCalls then Done");
        assert!(matches!(&frames[0], ServeChunk::ToolCalls(tc) if tc.len() == 1));
        assert!(matches!(frames[1], ServeChunk::Done { tokens: 2, .. }));
        assert_eq!(summary.tool_calls.len(), 1);
        assert_eq!(summary.tool_calls[0].function.name, "get_weather");
    }

    #[test]
    fn an_engine_at_its_token_limit_says_so_in_done() {
        struct LimitStub;
        impl EngineAdapter for LimitStub {
            fn engine_name(&self) -> &'static str {
                "limitstub"
            }
            fn detect_models(&self) -> Result<Vec<DetectedModel>, AdapterError> {
                Ok(vec![])
            }
            fn serve_stream(
                &self,
                _request: &InferenceRequest,
                on_delta: &mut dyn FnMut(&str),
            ) -> Result<ServeOutcome, AdapterError> {
                on_delta("cut");
                Ok(ServeOutcome { tokens: 1, done: true, hit_token_limit: true, ..Default::default() })
            }
        }
        let (frames, summary) = collect_chunks(&req("c").encode(), &LimitStub);
        assert!(matches!(frames.last(), Some(ServeChunk::Done { metrics, .. }) if metrics.hit_token_limit && !metrics.stopped));
        assert!(summary.metrics.hit_token_limit);
        // The flag survives the wire, and a provider that predates it reads as false.
        let done = ServeChunk::Done { tokens: 1, metrics: summary.metrics }.encode();
        assert!(matches!(ServeChunk::decode(&done), Ok(ServeChunk::Done { metrics, .. }) if metrics.hit_token_limit));
        let old: ServeMetrics = serde_json::from_str(r#"{"engine":{"total_duration_ns":0,"load_duration_ns":0,"prompt_eval_count":0,"prompt_eval_duration_ns":0,"eval_count":1,"eval_duration_ns":0},"provider_serve_ns":0,"billing":4}"#).unwrap();
        assert!(!old.hit_token_limit && !old.stopped);
    }

    #[test]
    fn a_malformed_load_report_keeps_the_rest_of_the_metrics() {
        // A newer or odd provider's `load` must not knock out billing, stopped or hit_token_limit.
        let m: ServeMetrics = serde_json::from_str(
            r#"{"engine":{"total_duration_ns":0,"load_duration_ns":0,"prompt_eval_count":0,"prompt_eval_duration_ns":0,"eval_count":3,"eval_duration_ns":0},"provider_serve_ns":5,"billing":4,"stopped":true,"hit_token_limit":true,"load":{"in_flight":2,"future_field":"x"}}"#,
        )
        .unwrap();
        assert_eq!((m.billing, m.stopped, m.hit_token_limit), (4, true, true));
        assert_eq!(m.load, Some(ProviderLoad { in_flight: 2, capacity: 0, decode_tok_s: 0 }));
        assert!(is_done_frame(&ServeChunk::Done { tokens: 1, metrics: m }.encode()));
        assert!(!is_done_frame(&ServeChunk::Delta("x".into()).encode()));
    }

    #[test]
    fn malformed_request_yields_a_single_error_frame() {
        let adapter = StubAdapter { deltas: vec![], tokens: 0, fail: None };
        let (frames, summary) = collect_chunks(b"not json", &adapter);
        assert_eq!(frames.len(), 1);
        assert!(matches!(frames[0], ServeChunk::Error(_)));
        assert!(!summary.ok);
    }

    #[test]
    fn a_failed_serve_is_billed_for_the_text_it_returned() {
        // Round 8 S8-2: counted from the text frames, as the consumer counts what reached it.
        let frames = vec![
            ServeChunk::Delta("ab".into()).encode(),
            ServeChunk::Delta("cd".into()).encode(),
            ServeChunk::Error("engine timed out".into()).encode(),
        ];
        assert_eq!(failed_serve_billable(&frames, None), 2);
        assert_eq!(failed_serve_billable(&frames, Some(1)), 1);
        let mut consumer = StreamTally::default();
        consumer.push_delta("ab");
        consumer.push_delta("cd");
        assert_eq!(consumer.billable(None), failed_serve_billable(&frames, None));
        assert_eq!(failed_serve_billable(&[ServeChunk::Error("refused".into()).encode()], None), 0);
    }

    #[test]
    fn frame_response_round_trips() {
        let chunks: Vec<Vec<u8>> = vec![
            ServeChunk::Delta("Hi".into()).encode(),
            ServeChunk::Delta(" there".into()).encode(),
            ServeChunk::Done { tokens: 2, metrics: ServeMetrics::default() }.encode(),
        ];
        let parsed = parse_response(&frame_response(&chunks)).unwrap();
        assert_eq!(
            parsed,
            vec![
                ServeChunk::Delta("Hi".into()),
                ServeChunk::Delta(" there".into()),
                ServeChunk::Done { tokens: 2, metrics: ServeMetrics::default() },
            ]
        );
        assert!(parse_response(b"\xff\xff\xff\xff").is_err()); // truncated chunk body
    }

    #[test]
    fn engine_failure_ends_the_stream_with_an_error_frame() {
        let adapter = StubAdapter {
            deltas: vec![],
            tokens: 0,
            fail: Some(AdapterError::Http("engine down".into())),
        };
        let (frames, summary) = collect_chunks(&req("c").encode(), &adapter);
        assert!(matches!(frames.last().unwrap(), ServeChunk::Error(_)));
        assert!(!summary.ok);
        assert_eq!(summary.tokens, 0);
    }

    #[test]
    fn fetch_response_roundtrips_each_variant() {
        // Ready carries the framed serve response verbatim, so the consumer parses it exactly
        // like a first-try round-trip.
        let framed = frame_response(&[
            ServeChunk::Delta("hi".into()).encode(),
            ServeChunk::Done { tokens: 3, metrics: ServeMetrics::default() }.encode(),
        ]);
        for r in [
            FetchResponse::Ready(framed.clone()),
            FetchResponse::Generating,
            FetchResponse::NotFound,
            FetchResponse::Forbidden,
        ] {
            assert_eq!(FetchResponse::decode(&r.encode()).unwrap(), r);
        }
        // The Ready payload really is the framed serve bytes.
        if let FetchResponse::Ready(bytes) = FetchResponse::decode(&FetchResponse::Ready(framed.clone()).encode()).unwrap() {
            assert_eq!(parse_response(&bytes).unwrap().len(), 2);
        } else {
            panic!("expected Ready");
        }
        // An empty frame is a decode error, not a silent misparse.
        assert!(FetchResponse::decode(&[]).is_err());
    }

    #[test]
    fn fetch_chunks_response_round_trips() {
        // Frame two deltas as the incremental slice; carry next_offset + done.
        let framed = frame_response(&[
            ServeChunk::Delta("he".into()).encode(),
            ServeChunk::Delta("llo".into()).encode(),
        ]);
        let r = FetchChunksResponse::Chunks { framed: framed.clone(), next_offset: 2, done: false };
        let back = FetchChunksResponse::decode(&r.encode()).unwrap();
        assert_eq!(back, r);
        // The carried `framed` decodes with the normal serve parser.
        if let FetchChunksResponse::Chunks { framed, next_offset, done } = back {
            assert_eq!((next_offset, done), (2, false));
            let chunks = parse_response(&framed).unwrap();
            assert_eq!(chunks.len(), 2);
        } else {
            panic!("expected Chunks");
        }
        // A terminal slice (done=true) + the sentinels round-trip.
        for r in [
            FetchChunksResponse::Chunks { framed: frame_response(&[ServeChunk::Done { tokens: 5, metrics: Default::default() }.encode()]), next_offset: 3, done: true },
            FetchChunksResponse::NotFound,
            FetchChunksResponse::Forbidden,
            FetchChunksResponse::Overloaded,
        ] {
            assert_eq!(FetchChunksResponse::decode(&r.encode()).unwrap(), r);
        }
        assert!(FetchChunksResponse::decode(&[]).is_err());
        assert!(FetchChunksResponse::decode(&[FC_CHUNKS, 0, 0]).is_err()); // short header
    }

    #[test]
    fn fetch_chunks_discriminator_cannot_collide_with_a_legacy_error_blob() {
        // A legacy provider answers the unknown SERVE_STREAM method byte with the fixed
        // `frame_response([Error("unsupported method")])`. That blob begins with the frame's
        // little-endian u32 length prefix — low byte 0x13 (= the 19-byte frame length), which is
        // far below the 0xF1..=0xF4 streaming discriminators. So the consumer can tell a real
        // streaming reply from that blob by structural decode alone.
        let legacy = frame_response(&[ServeChunk::Error("unsupported method".into()).encode()]);
        let lead = legacy.first().copied().unwrap();
        assert!(lead < 0xF1, "legacy blob leads with a length byte ({lead:#x}) below the discriminators");
        assert!(FetchChunksResponse::decode(&legacy).is_err(), "must not misdecode as a streaming reply");
        for tag in [FC_CHUNKS, FC_NOTFOUND, FC_FORBIDDEN, FC_OVERLOADED] {
            assert!(tag >= 0xF1);
        }
    }

    #[test]
    fn frame_is_terminal_flags_done_and_error_only() {
        assert!(ServeChunk::frame_is_terminal(&ServeChunk::Done { tokens: 1, metrics: Default::default() }.encode()));
        assert!(ServeChunk::frame_is_terminal(&ServeChunk::Error("x".into()).encode()));
        assert!(!ServeChunk::frame_is_terminal(&ServeChunk::Delta("hi".into()).encode()));
        assert!(!ServeChunk::frame_is_terminal(&ServeChunk::ToolCalls(vec![tool_call("f")]).encode()));
        assert!(!ServeChunk::frame_is_terminal(&[]));
    }

    /// F3 (audit): the serve decoders run on RAW, UNTRUSTED bytes — the network layer hands any
    /// inbound `request_response` body straight to the agent, which decodes it with these. They
    /// MUST return `Err`, never panic, on adversarial input. Restores the guarantee the deleted
    /// `network/tests/adversarial.rs::decoders_never_panic_on_malformed_input` gave the (removed)
    /// sharding parsers, for the surface that replaced them. Passing = no unwind escapes the loop.
    #[test]
    fn serve_decoders_never_panic_on_malformed_input() {
        // A corpus of hostile shapes: empty, every single-byte tag, truncated/oversized length
        // prefixes, valid-tag-then-truncated-body, short headers, and a few pseudo-random blobs.
        let mut corpus: Vec<Vec<u8>> = vec![
            vec![],
            vec![0x00],
            vec![0x01],
            vec![0x02],           // TAG_DONE with no u64 tokens
            vec![0x02, 1, 2, 3],  // TAG_DONE, truncated (<9)
            vec![0x04],           // TAG_TOOLCALLS with no JSON
            vec![0x04, b'{'],     // TAG_TOOLCALLS, truncated JSON
            vec![0xFF],
            vec![0xF1],           // FC_CHUNKS, no header
            vec![0xF1, 0, 0],     // FC_CHUNKS, short header (<6)
            vec![0xF1, 0, 0, 0, 0, 1, 0xFF, 0xFF, 0xFF, 0xFF], // FC_CHUNKS ok header + truncated framed
            vec![0xF2],
            vec![0xF4, 9, 9, 9],  // FC_OVERLOADED with trailing garbage
            vec![0xFF, 0xFF, 0xFF, 0xFF],             // parse_response: claims a 4GB chunk
            vec![0x01, 0x00, 0x00, 0x00],             // parse_response: len=1, no body
            vec![0x00, 0x00, 0x00],                   // parse_response: truncated length prefix
            b"not json at all".to_vec(),
            b"{".to_vec(),
            vec![0x7b, 0xff, 0xfe, 0x00, 0x80],       // invalid utf8 tail
        ];
        // A handful of deterministic pseudo-random blobs (no rng in the test path).
        for seed in 0u16..64 {
            let n = (seed % 37) as usize;
            corpus.push((0..n).map(|i| (seed.wrapping_mul(31).wrapping_add(i as u16)) as u8).collect());
        }

        for bytes in &corpus {
            // Every decoder on every input — results ignored; the point is "no panic".
            let _ = ServeRequest::decode(bytes);
            let _ = ServeChunk::decode(bytes);
            let _ = FetchResponse::decode(bytes);
            let _ = FetchChunksResponse::decode(bytes);
            let _ = parse_response(bytes);
            let _ = ServeChunk::frame_is_terminal(bytes);
        }
    }

    #[test]
    fn a_stream_tally_keeps_the_engines_input_count_from_the_done_frame() {
        let done = |prompt: u64| {
            let metrics = ServeMetrics { engine: EngineMetrics { prompt_eval_count: prompt, eval_count: 2, ..Default::default() }, ..Default::default() };
            ServeChunk::Done { tokens: 2, metrics }.encode()
        };
        let mut tally = StreamTally::default();
        tally.push_encoded(&ServeChunk::Delta("hi".into()).encode());
        assert_eq!(tally.input_tokens(), None, "not before the end");
        tally.push_encoded(&done(1_234));
        assert_eq!(tally.input_tokens(), Some(1_234));
        let mut silent = StreamTally::default();
        silent.push_encoded(&done(0));
        assert_eq!(silent.input_tokens(), None, "an engine that doesn't count them says 0");
        assert_eq!(input_tokens(&ServeMetrics::default()), None);
    }
}
