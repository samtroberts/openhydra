// The chat screen: the thread, the composer (shared with Home), the answer-style pane, the model
// menu and the small menus around an answer, "About this answer", and the two dialogs chat owns.
// The sessions and the send pipeline are in ./chats.js.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { snap, sessions, curChat } from "../state.js";
import { netModels, displayModelName, modelIdle, remoteProviders } from "../models.js";
import { nameParams } from "../format.js";
import { ensureMarket, marketOf, marketPending, priceWords, fmtUsdc, NOT_CHARGED } from "./prices.js";
import { renderMarkdownMarkup } from "../markdown.js";
import { hl, parseFences, mediaKind } from "../text.js";
import { S, UI, go, render, toast, errorToast } from "./core.js";
import { mname, ic, tech, planned, plannedInline, pill, sw, chk, seg, segAct, sel, fld, note, empty, code, trust, heads, mlogo, hopDiagram, tierNum, TRUST, more, moreLine, moreNote } from "./kit.js";
import { sharing, gateway, ownPeerIds } from "./live.js";
import { chat, AUTO_MODEL, CARD_REASON, currentModel, kindOf, isMedia, bestOfKind, modelFacts, privateGroupOf, keepChatTemp, retryLast, nudgeOf, payOf, saveSessions } from "./chats.js";
import { peerRegion, blockedPeers } from "./s-network.js";
import { peerShort } from "../dom.js";

const KIND = { chat: "Chat", code: "Code", image: "Image", audio: "Audio", video: "Video", embed: "Embeddings" };
/** P7-1 (fix round 12): Stop's tooltip while an answer paid from a channel streams. A peer counts a
 *  stopped answer's prompt when its engine can; an older peer, or an engine too busy to count in time,
 *  charges it at its most, so stopping can then cost more than letting the answer finish. */
export const STOP_PAID_TIP = "A stopped answer is charged for what arrived. If the peer can't count the prompt, it is charged at its most.";
const known = (v) => v != null && v !== "" && v !== "—";

// ── the composer (Home and Chat) ──
/** The question box: the text, the model menu, attachments, and Send (Stop while a reply streams). */
export function askBox(id, ph) {
  const mode = S.mode, busy = S.busy, model = currentModel();
  const label = !model ? "No models yet" : model === AUTO_MODEL ? "Best available" : displayModelName(model);
  const holder = mode === "image" ? "Describe an image…" : mode === "audio" ? "Describe the music or sound…" : mode === "video" ? "Describe a short clip…" : ph;
  const sendBtn = S.streaming
    ? html`<button class="btn sm badf" data-act="stop"${S.livePaid ? html` title="${STOP_PAID_TIP}"` : ""} ${S.stopping ? html`disabled` : ""}>${ic("stop")}${S.stopping ? "Stopping…" : "Stop"}</button>`
    : html`<button class="btn pri sm" data-act="send" data-arg="${id}" title="Enter to send · Shift+Enter for a new line" ${busy ? html`disabled` : ""}>${mode === "chat" ? "Send" : "Generate"} ${ic("send")}</button>`;
  // The text itself is not in the markup: it lives in S.draft and is put back after each repaint
  // (syncDom), so typing never makes the thread above it redraw.
  return html`<div class="ask" id="${"ask-" + id}">
    ${chat.attachments.length ? html`<div class="att">${chat.attachments.map((a, i) => html`<span title="${a.name}">${ic("file", "sm")}${a.name}<button class="ib sm" style="width:16px;height:16px" data-act="rmAtt" data-arg="${i}" title="Remove">${ic("x", "sm")}</button></span>`)}</div>` : ""}
    <textarea id="${id}" data-bind="draft" data-enter="sendText" placeholder="${holder}" rows="2" aria-label="${holder}"></textarea>
    <div class="askrow">
      <button class="mpick" data-act="pop" data-arg="picker||470" title="Choose a model">${!model || model === AUTO_MODEL ? ic("spark") : mlogo(model, "sm")}<span style="overflow:hidden;text-overflow:ellipsis">${label}</span>${ic("chev", "sm")}</button>
      <button class="ib" data-act="pop" data-arg="attach||240" title="Attach files">${ic("clip")}</button>
      ${plannedInline(html`<button class="mpick" title="Where your question may be sent">${ic("globe", "sm")}Anywhere${ic("chev", "sm")}</button>`, "Choosing where a question may go is an idea, not built")}
      <span class="grow"></span>
      ${sendBtn}
    </div></div>`;
}


// ── messages ──
const media = new Map();        // "chat:message:n" -> { src, kind, label } for the media in an answer
const openThink = new Set();    // "chat:message" of each "Thinking" the reader has opened
const bodies = new WeakMap();   // message -> its drawn body (messages never change once written)

const whereText = (w) => (!w ? "" : w === "on your machine" ? "on this device" : w === "on the gateway's own machine" ? "on the gateway's own device" : String(w).replace(/^in the private swarm\b/, "in the private group"));
const isLocal = (m) => m?.where === "on your machine";

function meMarkup(x) {
  const files = Array.isArray(x[4]) ? x[4] : [];
  let text = typeof x[1] === "string" ? x[1] : String(x[1] ?? "");
  // A question with files shows the file names, not the inlined file text (the model gets both).
  if (files.length) { const marker = text.lastIndexOf("\n\n"); text = x[5] ?? (marker >= 0 ? text.slice(marker + 2) : text); }
  return html`<div class="m me"><div class="bub">${files.length ? html`<div class="xs dim mfiles">${files.map((n) => html`<span>${ic("file", "sm")} ${n}</span>`)}</div>` : ""}${text}</div></div>`;
}
// Prose: inline media (images, audio, video as data URLs) get a player; everything else is markdown.
function proseMarkup(prose, key, next) {
  // Bounded so a long run of brackets can't make this scan quadratic (data URLs have no "[", "(" or spaces).
  const re = /!?\[([^\]\n]{0,500})\]\(([^)\s[(]+)\)/g;
  const out = []; let last = 0, m, buf = "";
  const flush = () => { if (buf) { out.push(html`<div>${renderMarkdownMarkup(buf)}</div>`); buf = ""; } };
  while ((m = re.exec(prose))) {
    const src = m[2].trim(), kind = mediaKind(src);
    buf += prose.slice(last, m.index);
    if (kind) {
      flush();
      const mk = key + ":" + next();
      media.set(mk, { src, kind, label: m[1] });
      // The player and the download link get their data URL from the map after the paint (mountMedia):
      // markup never carries a URL.
      out.push(html`<div class="media" data-media="${mk}"></div><div class="row tight mediabar"><button class="btn sm out" data-act="mediaCopy" data-arg="${mk}">${ic("copy")}Copy</button><a class="btn sm out" data-dl="${mk}" download>${ic("dl")}Download</a>${kind === "image" ? plannedInline(html`<button class="btn sm gh">${ic("redo")}More like this</button>`, "Making more from the same description is planned") : ""}</div>`);
    } else buf += m[0];
    last = re.lastIndex;
  }
  buf += prose.slice(last); flush();
  return html`<div class="md">${out}</div>`;
}
function aiBody(x, i, id) {
  const hit = bodies.get(x); if (hit && hit.k === id + "|" + i) return hit.m;
  const content = typeof x[1] === "string" ? x[1] : "", meta = x[2] && typeof x[2] === "object" ? x[2] : null, reasoning = x[3];
  const key = id + ":" + i, out = [];
  if (reasoning) out.push(html`<details class="think" data-k="${key}"><summary>${ic("spark", "sm")} Thinking</summary><div class="tb">${reasoning}</div></details>`);
  const st = meta?.stopped;
  if (content.trim()) {
    let n = 0, c = 0;
    for (const part of parseFences(content)) {
      if (part.code != null) out.push(html`<div class="codew"><div class="row nw xs dim" style="padding:0 2px 3px"><span>${part.lang}</span></div><code class="code">${hl(part.code)}</code><button class="ib sm" style="top:22px" data-act="copyCode" data-arg="${i + ":" + c++}" title="Copy code">${ic("copy", "sm")}</button></div>`);
      else out.push(proseMarkup(part.prose, key, () => n++));
    }
    if (st) out.push(html`<p class="dim sm">${st === true || st === "stopped" ? "Stopped." : st === "ended early" ? "The reply ended early. What arrived is kept." : `The reply ${st}. What arrived is kept.`}</p>`);
  } else {
    // No visible answer: say why instead of an empty reply.
    out.push(html`<p class="dim sm">${st
      ? (st === true || st === "stopped" ? "Stopped before any reply arrived." : `No reply: it ${st}.`)
      : reasoning
      ? "The model produced only its reasoning, not an answer. Expand “Thinking” above, or ask it to answer directly."
      : "The model returned no visible text. It may be in “thinking” mode: ask it to answer directly, or turn off reasoning in the provider’s engine (for example, add /no_think to your question)."}</p>`);
  }
  const m = html`${out}`;
  bodies.set(x, { k: id + "|" + i, m });
  return m;
}
const nf = (n) => Number(n || 0).toLocaleString("en-US");
/** A paid answer's cost, for the line under it: "0.00084 USDC · 39 tokens in, 3 out". */
export function payWords(p) {
  if (!p) return "";
  if (p.refused) return "Not paid";
  if (p.unconfirmed) return "Payment not taken yet";
  if (p.pending) return "Paid from your payment channel";
  return `${fmtUsdc(p.usdc)} USDC · ${nf(p.tin)} tokens in, ${nf(p.tout)} out${p.atMost ? " · prompt counted at its most" : ""}`;
}
/** P4-1 (fix round 9): the line under an answer a peer cut short at the limit it lowered. */
export function cutWords(n) {
  return `Cut short at ${nf(n)} tokens: the peer allows longer answers once this device has paid it more.`;
}
/** What the cost line says on hover: where it was paid from, at what rate, and why the input is large. */
export function payTip(p) {
  if (p.refused) return `This device didn't pay for this answer${p.reason ? `: ${p.reason}` : ""}. It signed nothing for it, so the peer can't claim it.`;
  if (p.unconfirmed) return `This device signed its payment for this answer, but the peer hasn't taken it yet${p.reason ? `: ${p.reason}` : ""}. This device sends it again until the peer has it.`;
  if (p.pending) return "The exact cost is worked out in a moment. Wallet › History shows it.";
  const rate = p.pin != null && p.pout != null ? `, at ${priceWords({ in: p.pin, out: p.pout })}` : "";
  return `Paid from your payment channel with this peer${rate}. Tokens in are your question and the chat before it, which is sent again with each question.${p.atMost ? " The peer couldn't count the prompt this time, so it was charged at the most it could be." : ""}`;
}
/** A paid answer's charge: as the answer said, or, while it was still being worked out, from its receipt. */
function payOfAnswer(m) {
  if (!m.pay?.pending || !m.receipt) return m.pay || null;
  const res = receiptOf(m.receipt)?.res;
  // B6: the charge came out over what this device signs (the per-answer ceiling, the input bound).
  if (res?.state === "payment_refused") return { refused: true, reason: res.reason || "" };
  // P3-1: signed, but the provider hasn't taken the voucher: not shown as paid.
  if (res?.state === "payment_unconfirmed") return { unconfirmed: true, reason: res.reason || "" };
  const charged = payOf(res?.charge);
  // Kept with the answer once known (a stopped answer's comes only here), so it stays after a restart.
  if (charged) { m.pay = charged; saveSessions(); }
  return charged || m.pay;
}
// Under an answer: the model, where it ran, how far that computer is trusted, the time, what it cost
// when it was paid from a channel; then what can be done with the answer.
function metaRow(x, i, last) {
  const m = x[2]; if (!m || typeof m !== "object") return "";
  const parts = [html`<span class="mname" style="font-size:12px">${displayModelName(m.model)}</span>`];
  const where = whereText(m.where);
  if (where) parts.push(html`<span>${where}</span>`);
  if (m.tier) parts.push(trust(tierNum(m.tier)));
  if (known(m.at)) parts.push(html`<span>${m.at}</span>`);
  const pay = payOfAnswer(m);
  if (pay) parts.push(html`<span class="num" title="${payTip(pay)}">${payWords(pay)}</span>`);
  // A paid answer's tokens are on its cost line, each way.
  const nums = [known(m.tok) && !(pay && !pay.pending && !pay.refused && !pay.unconfirmed) && `${m.tok} tokens`, known(m.tps) && `${m.tps} tok/s`, known(m.rtt) && `${m.rtt} ms network`].filter(Boolean).join(" · ");
  const hasText = typeof x[1] === "string" && x[1].trim();
  return html`<div class="meta">${parts.map((p, k) => (k ? html`·${p}` : p))}
    ${nums ? tech(html`·<span class="num">${nums}</span>`) : ""}
    <span class="acts">${hasText ? html`<button class="ib sm" data-act="copyMsg" data-arg="${i}" title="Copy">${ic("copy", "sm")}</button>` : ""}${last && !S.busy ? html`<button class="ib sm" data-act="pop" data-arg="${"retry|" + i + "|260"}" title="Try again">${ic("redo", "sm")}</button>` : ""}${plannedInline(html`<button class="ib sm" title="Good answer">${ic("thumbu", "sm")}</button><button class="ib sm" title="Bad answer">${ic("thumbd", "sm")}</button>`, "Rating an answer is an idea, not built")}<button class="ib sm" data-act="drawer" data-arg="${"answer|" + i}" title="Who answered, and how">${ic("shield", "sm")}</button></span>
  </div>${m.avoided ? html`<div class="xs dim" style="margin-top:3px">Asked on a different peer than the answer before.</div>` : ""}${m.claimed != null && known(m.tok) ? html`<div class="xs dim" style="margin-top:3px" title="The provider billed more tokens than its answer holds; your gateway pays only what was delivered">Charged ${m.tok} tokens (provider asked for ${m.claimed}, corrected).</div>` : ""}${m.note ? html`<div class="xs dim" style="margin-top:3px">${m.note}</div>` : ""}${Number.isInteger(m.cut) && m.cut > 0 ? html`<div class="xs dim" style="margin-top:3px">${cutWords(m.cut)}</div>` : ""}`;
}
function msgMarkup(x, i, id, last) {
  if (!Array.isArray(x)) return "";
  if (x[0] === "me") return meMarkup(x);
  return html`<div class="m ai">${aiBody(x, i, id)}${metaRow(x, i, last)}</div>`;
}
// Best available had no computer it trusts yet: one button per model the app lists now (chat and
// code models, at most four), each asking the same question with that model.
const MAX_CHOICES = 4;
export function modelChoices() {
  return netModels().filter((m) => { const k = kindOf(m); return k === "chat" || k === "code"; }).slice(0, MAX_CHOICES);
}
function errMarkup(e) {
  const choices = e.pickModel ? modelChoices() : [];
  const acts = [...choices.map((m) => [html`Ask ${mname(m)}`, "retryWith", m]), ...e.acts];
  const body = e.pickModel && !choices.length ? "No model is listed right now. Try again in a minute." : e.body;
  return html`<div class="m"><div class="panel pad" style="border-color:var(--line2)"><div class="row nw top">${ic("warn")}<div class="grow"><b>${e.title}</b>${body ? html`<div class="sub">${body}</div>` : ""}
    <div class="row tight" style="margin-top:9px">${acts.map((b, k) => html`<button class="btn sm ${k ? "out" : "pri"}" data-act="${b[1]}" data-arg="${b[2] || ""}">${b[0]}</button>`)}${e.later ? plannedInline(html`<button class="btn sm out">${e.later}</button>`, "Asking a different peer after a timeout isn't available yet") : ""}<button class="btn sm gh" data-act="toggle" data-arg="errDet">${S.errDet ? "Hide" : "Show"} details</button></div>
    ${S.errDet ? html`<div class="mono sub" style="margin-top:8px;font-size:11.5px">${e.raw} · gateway ${gateway().url.replace(/^https?:\/\//, "")}</div>` : ""}</div></div></div></div>`;
}

// ── the answer-style pane ──
const PRESETS = { concise: [0.3, 512], creative: [1.2, 2048], det: [0, 2048] };
// The three answer styles set the one sampling value a chat request carries: the temperature (top-p
// and the rest aren't sent). Balanced sends none, so the model's own default applies: what a chat did
// before styles. The style is read back from the temperature, so the slider and presets never fight it.
export const STYLES = { precise: 0, balanced: null, creative: 1.2 };
/** The style a temperature is: "precise", "balanced", "creative", or "custom" for any other value. */
export const styleOf = (temp) => (temp == null ? "balanced" : +temp === 0 ? "precise" : +temp === 1.2 ? "creative" : "custom");
const STYLE_HELP = { precise: "The same question gets the same answer. Best for facts and code.", balanced: "A sensible middle. Good for most things.", creative: "More varied wording. Best for ideas and stories." };
const STYLE_TECH = "Precise asks for temperature 0. Balanced sends no temperature, so the model's own default applies. Creative asks for 1.2. No other sampling value (such as top-p) is sent.";
/** The advanced Style field's help: one line in view, what each style sends behind More. */
const styleTechHelp = () => { const m = more("chat.style-tech", "what each style sends", STYLE_TECH); return html`The temperature each style asks for. ${m.btn}${m.body}`; };
const customHelp = () => `Custom: temperature ${(+S.inf.temp).toFixed(1)}, set under advanced details. Pick a style to go back to one.`;
const LENGTHS = { short: 512, medium: 2048, long: 4096 };
const lenOf = (max) => (max <= 512 ? "short" : max <= 2048 ? "medium" : "long");
const STYLE_NAMES = { precise: "Precise", balanced: "Balanced", creative: "Creative" };
/** The three styles; none is selected while the temperature is a custom one. */
const styleSeg = () => segAct("inf.style", styleOf(S.inf.temp), "infStyle", Object.entries(STYLE_NAMES));
function infPane() {
  const simple = !S.adv, kind = kindOf(currentModel()), style = styleOf(S.inf.temp);
  // The sliders' positions and the numbers beside them are put in after each repaint (syncDom), so
  // dragging one never redraws the pane under the pointer.
  const params = isMedia(kind)
    ? note("info", "image", `${KIND[kind]} model selected.`, "", "It is generated with the provider's own settings: size and steps are set by its workflow.", "chat.media-note")
    : simple
    ? html`${fld("Style", styleSeg(), STYLE_HELP[style] || customHelp())}
      ${fld("Length", segAct("inf.len", lenOf(+S.inf.max || 2048), "infLen", [["short", "Short"], ["medium", "Medium"], ["long", "Long"]]), "How long an answer may run before it is cut off.")}`
    : html`${fld(html`Style · <span id="inf-style-v"></span>`, styleSeg(), styleTechHelp())}
      ${fld(html`Temperature · <span id="inf-temp-v"></span>`, html`<input type="range" id="inf-temp" min="0" max="2" step="0.1" data-bind="inf.temp" data-input="infRange" aria-label="Temperature">`, "0 gives the same answer every time, and lets your gateway use the request to check providers.")}
      ${fld(html`Max tokens · <span id="inf-max-v"></span>`, html`<input type="range" id="inf-max" min="16" max="4096" step="16" data-bind="inf.max" data-input="infRange" aria-label="Max tokens">`)}
      ${fld("Preset", html`<select class="sel" id="inf-preset" data-change="infPreset" aria-label="Preset"><option value="">Load a preset…</option><option value="concise">Concise · temp 0.3</option><option value="creative">Creative · temp 1.2</option><option value="det">Deterministic · temp 0</option><option value="custom">Custom</option></select>`, "Sets temperature and max tokens.")}`;
  return html`<aside class="col" style="border-left:1px solid var(--line);padding:14px 14px;overflow-y:auto;gap:14px;background:var(--side)" data-scroll="inf">
    <div class="row nw"><h3 class="grow">${simple ? "Answer style" : "Inference"}</h3><span class="pill">${netModels().length} live</span><button class="ib sm" data-act="toggle" data-arg="inf.open" title="Hide">${ic("x", "sm")}</button></div>
    ${params}
    ${planned(fld("Instructions for this chat", html`<textarea class="ta" rows="3" placeholder="For example: answer in British English, and keep it brief." aria-label="Instructions for this chat"></textarea>`, "The model follows these in every reply."), "Instructions for a chat are an idea, not built")}
    ${planned(html`<div class="setrow" style="padding:6px 0"><div class="sl"><b>Show the model's thinking</b><div>For models that reason before answering. Thinking is currently always shown; turning it off isn't available yet.</div></div>${sw("inf.think", "Thinking")}</div>`, "Turning thinking off isn't available yet")}
    ${tech(html`${planned(fld("Stricter trust for this chat", sel("inf.floor", [["", "Use my setting"], ["A1", "Trusted or better"], ["A2", "Verified model or better (not reachable yet)"]], { label: "Stricter trust for this chat" }), "Sent as x-openhydra-min-authenticity. It can raise your setting for one chat, never lower it."), "A stricter trust level for one chat isn't available yet")}
      ${fld("If a card's peer is offline", sel("inf.fb", [["ask", "Ask me (or the card's saved choice)"], ["same", "Use another of the same version"], ["never", "Never use another"]], { label: "If a card's peer is offline" }), "Sent with each question as its fallback choice.")}`)}
  </aside>`;
}

// A suggestion: its title and the body's first sentence in view, the rest of the body behind More
// (a body marked `whole` in nudges.js stays whole: it says what the button does).
function offerNote(n) {
  const btns = html`<button class="btn sm gh" data-act="offerNo">Not now</button><button class="btn sm brand" data-act="offerDo">${n.cta}</button>`;
  const cut = n.whole ? -1 : n.body.search(/[.?!] (?=[A-Z“])/);
  if (cut < 0) return note("br", "share", html`<b>${n.title}</b><br>${n.body}`, btns);
  return note("br", "share", html`<b>${n.title}</b><br>${n.body.slice(0, cut + 1)}`, btns, n.body.slice(cut + 2), "chat.nudge." + n.id);
}

// ── the screen ──
// One row, as tall as the room left under any banner (s-chat.css) and no taller: with an automatic
// row a long thread stretched the chat instead of scrolling inside it, which pushed the question box
// out of the window.
const GRID_ONE = "display:grid;grid-template:minmax(0,1fr) / minmax(0,1fr);flex:1 1 0;min-height:0";
const GRID_TWO = "display:grid;grid-template:minmax(0,1fr) / minmax(0,1fr) 290px;flex:1 1 0;min-height:0";
UI.screens.chat = () => {
  const id = curChat || "", s = sessions[id];
  const th = s && Array.isArray(s.m) ? s.m : [];
  const group = privateGroupOf(currentModel());
  const live = chat.live && chat.live.chat === id;
  const err = !S.busy && chat.errors[id];
  // One thing at a time: the offer waits until the tour is closed. It sits under the chat's first
  // answer from another computer, once, not under every answer after it.
  const at = chat.offerAt[id], offerAt = at == null ? -1 : Math.min(at, th.length - 1);
  const nudge = offerAt >= 0 && !S.busy && !S.tour ? nudgeOf(id) : null;
  const offer = nudge
    ? html`<div class="m">${offerNote(nudge)}</div>` : "";
  const kept = S.queued && chat.queuedChat === id && id
    ? note("warn", "clock", html`<b>Kept. It is sent the moment a model is reachable.</b><br><i class="sub">${S.queued}</i>`, html`<button class="btn sm gh" data-act="set" data-arg="queued=null">Cancel</button><button class="btn sm out" data-act="netRetry">Retry</button>`) : "";
  return html`<div style="${S.inf.open ? GRID_TWO : GRID_ONE}"><div class="chat">
    <div class="chead"><h2>${s?.t || "New chat"}</h2>${group ? html`<span class="pill info">${ic("lock", "sm")}Stays in ${group}</span>` : ""}<span class="grow"></span>
      ${s ? html`<button class="ib" data-act="pop" data-arg="${"chatexport|" + id + "|260"}" title="Export this chat">${ic("dl")}</button>` : ""}
      <button class="ib" style="${S.inf.open ? "background:var(--hover)" : ""}" data-act="toggle" data-arg="inf.open" title="Answer style and settings">${ic("filter")}</button></div>
    <div class="msgs" id="msgs" data-scroll="${"msgs-" + id}" data-bottom="1">${th.length || live || err ? th.map((x, i) => html`${msgMarkup(x, i, id, i === th.length - 1)}${i === offerAt ? offer : ""}`) : empty("chat", "Ask anything", "Your question goes through the network to a peer that shares the model.")}${err ? errMarkup(err) : ""}${live ? html`<div class="m ai" id="live-reply"></div>` : ""}</div>
    <div class="comp">${kept}${askBox("cp", "Reply…")}</div></div>${S.inf.open ? infPane() : ""}</div>`;
};

// ── popovers ──
/** A model's price in the picker, as the Models list states it: the lowest a computer asks, or Free. */
export function pickPrice(m) {
  const a = marketOf(m);
  if (!a) return marketPending() ? html`<span title="Asking the peers that share it what they ask">price…</span>` : html`<span title="No peer sharing it states a price. Use counts credits.">Free</span>`;
  const tip = `The lowest price a peer sharing it states. ${NOT_CHARGED}`;
  const n = remoteProviders().filter((p) => p.model_id === m).length;
  return html`<span class="num" title="${tip}">${n > a.priced ? "Free or " : ""}${priceWords(a.from)}</span>`;
}
UI.pops.picker = () => {
  const q = (S.pickq || "").toLowerCase();
  const all = netModels().filter((m) => kindOf(m) !== "embed");
  // Matched on the name as shown (a path-addressed model shows its file name, never its folders).
  const ms = all.filter((m) => !q || String(displayModelName(m)).toLowerCase().includes(q) || KIND[kindOf(m)].toLowerCase().includes(q));
  const cur = currentModel(), facts = modelFacts();
  const pins = Array.isArray(S.pins) ? S.pins : [];
  const cards = new Set((snap?.card_providers || []).map((p) => p.model_id));
  ensureMarket();
  const row = (m) => {
    const f = facts(m), idle = modelIdle(m), size = nameParams(m);
    // Size and price as the Models list shows them; the line is cut with "…" rather than widen the menu.
    const sub = [heads(f.provs, 4), size ? html`<span title="The size the model's name states">${size}</span>` : "", f.tps ? `${f.tps} tok/s` : "", pickPrice(m), idle ? "not seen recently" : ""].filter(Boolean);
    return html`<button class="mi ${cur === m ? "sel" : ""}" data-act="pickModel" data-arg="${m}" style="${idle ? "opacity:.55" : ""}">${mlogo(m, "sm")}<span class="col tight grow" style="gap:0;min-width:0"><span class="row nw tight" style="min-width:0">${mname(m)}${pins.includes(m) ? ic("pin", "sm") : ""}${f.mine ? html`<span class="pill br" style="height:16px">yours too</span>` : ""}</span><span class="xs dim pksub">${sub.map((p, k) => (k ? html` · ${p}` : p))}</span></span><small>${f.tier != null ? trust(f.tier, true) : ""}</small></button>`;
  };
  const grp = (t, list) => (list.length ? html`<div class="gh">${t}</div>${list.map(row)}` : "");
  return html`<div class="srch" style="margin:2px 2px 6px">${ic("search", "sm")}<input class="inp" id="pickq" data-bind="pickq" data-filter data-autofocus value="${S.pickq || ""}" placeholder="Find a model" aria-label="Find a model" autocomplete="off" spellcheck="false"></div>
    ${!q && all.length ? html`<button class="mi ${cur === AUTO_MODEL ? "sel" : ""}" data-act="pickModel" data-arg="${AUTO_MODEL}">${ic("spark")}<span class="col tight grow" style="gap:0"><b style="font-weight:500">Best available</b><span class="xs dim" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="Your own device first, then your cards, then peers you have a good record with">Your device, then your cards, then peers with a good record</span></span></button>
    ${planned(html`<div class="row tight" style="padding:2px 9px 6px 34px">${[["balanced", "Balanced"], ["fast", "Fastest"], ["best", "Strongest"], ["cheap", "Cheapest"]].map(([k, l]) => html`<button class="chip" style="height:23px;padding:0 9px;font-size:11.5px" aria-pressed="${k === "balanced" ? "true" : "false"}">${l}</button>`)}</div>`, "Telling Best available what to favour is planned")}<hr>` : ""}
    ${grp("Pinned", ms.filter((m) => pins.includes(m)))}${grp("From your cards", ms.filter((m) => cards.has(m)))}${grp("Chat", ms.filter((m) => kindOf(m) === "chat"))}${grp("Code", ms.filter((m) => kindOf(m) === "code"))}${grp("Image, audio and video", ms.filter((m) => isMedia(kindOf(m))))}
    ${ms.length ? "" : html`<div class="empty" style="padding:18px">${all.length ? "No model matches." : "No models on the network yet."}</div>`}
    <hr><button class="mi" data-act="go" data-arg="models|modelTab=explore">${ic("compass")}All models shared now<small>${all.length}</small></button>`;
};
// Export: Markdown first (most readers open it), JSON for other programs.
UI.pops.chatexport = (id) => (sessions[id] ? html`<div class="gh">Export this chat</div><button class="mi" data-act="exportChat" data-arg="${"md|" + id}">${ic("file")}Markdown<small>.md</small></button><button class="mi" data-act="exportChat" data-arg="${"json|" + id}">${ic("code")}JSON<small>.json</small></button>
  <hr><div class="xs dim" style="padding:4px 9px 6px">You choose where it goes. Attached files are named, not included.</div>` : "");
UI.pops.attach = () => html`<button class="mi" data-act="addAtt">${ic("file")}Add files<small>text, 512 KB each</small></button>
  ${plannedInline(html`<button class="mi">${ic("image")}Add an image</button>`, "Sending an image with a question is planned")}
  ${plannedInline(html`<button class="mi">${ic("mic")}Dictate</button>`, "Dictation is an idea, not built")}
  <hr><div class="xs dim" style="padding:4px 9px 6px">File contents are sent with your question.</div>`;
UI.planned.pops.add("scope").add("thumbdown");
UI.pops.scope = () => planned(html`<div class="gh">Where your question may be sent</div>${[["any", "globe", "Anywhere", "Any peer that shares the model"], ["groups", "lock", "My private groups only", "Never leaves the groups you belong to"], ["local", "home", "This device only", "Uses a model you run here; nothing is sent"]].map(([k, i, l, d]) => html`<button class="mi ${k === "any" ? "sel" : ""}">${ic(i)}<span class="col tight" style="gap:0"><b style="font-weight:500">${l}</b><span class="xs dim">${d}</span></span></button>`)}`, "Choosing where a question may go is an idea, not built");
/** Whether answer `i` can be asked again on another computer: `{ ok }`, or `{ why }`. */
export function otherComputer(i) {
  const m = sessions[curChat]?.m?.[+i]?.[2];
  if (!m || typeof m !== "object" || !m.provider) return { why: "This answer doesn't say which peer gave it." };
  // The computers the page knows for the model: those announcing it, usable cards' and this one's.
  if (modelFacts()(m.model).provs < 2) return { why: `No other peer shares ${displayModelName(m.model)} right now.` };
  if (!netModels().includes(m.model)) return { why: `${displayModelName(m.model)} isn't reachable right now.` };
  return { ok: true, model: m.model, provider: m.provider };
}
UI.pops.retry = (i) => {
  const o = otherComputer(i);
  return html`<button class="mi" data-act="retrySame">${ic("redo")}Try again</button>
  ${o.ok ? html`<button class="mi" data-act="retryOther" data-arg="${i}">${ic("swap")}Try on another peer</button>` : html`<button class="mi" disabled title="${o.why}">${ic("swap")}<span class="col tight" style="gap:0"><span>Try on another peer</span><span class="xs dim">${o.why}</span></span></button>`}
  <button class="mi" data-act="pop" data-arg="picker|retry|470" data-keep>${ic("compass")}Try with a different model…</button>
  ${plannedInline(html`<button class="mi">${ic("layers")}Compare two models</button>`, "Comparing two models side by side is an idea, not built")}`;
};
UI.pops.thumbdown = () => planned(html`<div class="gh">What was wrong?</div>${["It was incorrect", "It ignored what I asked", "It was cut off", "It was slow", "It doesn't seem to be the model it claims"].map((r) => html`<button class="mi">${r}</button>`)}<hr><div class="xs dim" style="padding:4px 9px 6px">This lowers the provider's standing with you. Nothing is sent to anyone else.</div>`, "Rating an answer is an idea, not built");

// ── about this answer ──
// An answer's receipt, read from the chat helper by its number (answer_receipt). It settles just
// after the answer, so a pending one is asked again a few times: for up to about 16 s, as a stopped
// answer's settles only once its peer has counted its prompt (up to 7.5 s, fix round 12).
const receipts = new Map();   // nonce -> { res, at, tries, busy }
const RECEIPT_TRIES = 10;
function receiptOf(nonce) {
  let r = receipts.get(nonce);
  const again = !r || (!r.busy && r.res?.state === "pending" && r.tries < RECEIPT_TRIES && Date.now() - r.at > 1500);
  if (!again) return r;
  r = r || { res: undefined, at: 0, tries: 0, busy: false };
  r.busy = true; r.tries++; receipts.set(nonce, r);
  call("answer_receipt", { nonce }).then((res) => { r.res = res ?? null; r.err = ""; }, (e) => { r.err = String(e); r.res = null; })
    .finally(() => { r.busy = false; r.at = Date.now(); render(); if (r.res?.state === "pending" && r.tries < RECEIPT_TRIES) setTimeout(render, 1600); });
  return r;
}
/** For tests: forget the receipts read. */
export function forgetReceipts() { receipts.clear(); }
/** "Paid" in an answer's numbers: the charge and the rate. */
function paidRows(p) {
  if (!p) return "";
  if (p.refused) return html`<dt>Paid</dt><dd>Not paid${p.reason ? html` <span class="dim sm">· ${p.reason}</span>` : ""}</dd>`;
  if (p.unconfirmed) return html`<dt>Paid</dt><dd>Not taken by the peer yet${p.reason ? html` <span class="dim sm">· ${p.reason}</span>` : ""}</dd>`;
  if (p.pending) return html`<dt>Paid</dt><dd class="dim">Being worked out</dd>`;
  return html`<dt>Paid</dt><dd class="num">${fmtUsdc(p.usdc)} USDC${p.pin != null && p.pout != null ? html` <span class="dim sm">at ${priceWords({ in: p.pin, out: p.pout })}</span>` : ""}</dd>`;
}
function receiptMarkup(m, here) {
  if (here) return html`<div class="sm sub">None: a model on this device answered, so there was nothing to sign for.</div>`;
  if (!m.receipt) return html`<div class="sm sub">${m.provider ? "No receipt was asked for this answer." : "This answer doesn't carry a receipt number."}</div>`;
  const r = receiptOf(m.receipt), res = r?.res;
  const nonce = tech(html`<dt>Number</dt><dd class="mono">${m.receipt}</dd>`);
  if (!r || res === undefined) return html`<div class="row tight sm sub"><span class="spin"></span>Reading the receipt…</div>`;
  if (r.err) return html`<div class="sm sub">The receipt couldn't be read: ${r.err}</div>`;
  if (res === null) return html`<div class="sm sub">${moreLine("chat.answer.receipt-gone", "The local API no longer has this receipt.", "It keeps the receipts of the latest 256 answers, and forgets them when it restarts.", "receipts the local API keeps")}</div>${S.adv ? html`<dl class="kv">${nonce}</dl>` : ""}`;
  const state = { pending: "Being settled. This device and the peer that answered both sign it just after the answer.", co_signed: "Both signatures check out: this device's and the answering peer's.", not_co_signed: `Not co-signed${res.reason ? `: ${res.reason}` : ""}. Nothing was counted for it.`, paid: "Settled through a payment channel at the peer's price.", payment_unconfirmed: `Signed, but the peer hasn't taken this device's payment yet${res.reason ? `: ${res.reason}` : ""}. This device sends it again until the peer has it.`, payment_refused: `Not paid${res.reason ? `: ${res.reason}` : ""}. This device signed nothing for it, so the peer can't claim it, and no credits were counted.` }[res.state] || res.state;
  const charge = payOf(res.charge);
  return html`<div class="sm">${state}</div><dl class="kv">${charge ? html`<dt>Paid</dt><dd class="num">${fmtUsdc(charge.usdc)} USDC</dd><dt>Tokens</dt><dd class="num">${nf(charge.tin)} in, ${nf(charge.tout)} out${charge.atMost ? " · prompt counted at its most" : ""}</dd>` : html`<dt>Tokens</dt><dd class="num">${res.tokens}</dd>`}${res.credits != null ? html`<dt>Credits counted</dt><dd class="num">${res.credits.toLocaleString("en-US")}</dd>` : ""}<dt>With</dt><dd class="mono" title="${res.provider}">${peerShort(res.provider)}</dd>${nonce}</dl>${moreNote("chat.answer.receipt-note", "Both sides sign each receipt. It is what credits and reputation are built from.", { label: "About receipts", name: "receipts" })}`;
}
// "Don't use this computer again": blocks the computer that answered, as Network › Peers does
// (block_peer, after the same question). Not offered for an answer from this computer or one that
// doesn't say which computer gave it.
function blockButton(m, here) {
  const p = typeof m.provider === "string" ? m.provider : "";
  if (here || !p || ownPeerIds().has(p)) return "";
  if (blockedPeers().includes(p)) return html`<button class="btn sm out" disabled title="Unblock it in Settings › Trust and safety">${ic("eyeoff")}Blocked</button>`;
  return html`<button class="btn sm out" data-act="peerBlock" data-arg="${p}">${ic("eyeoff")}Don't use this peer again</button>`;
}
UI.drawers.answer = (i) => {
  if (i == null || i === "") return null;
  const x = sessions[curChat]?.m?.[+i];
  if (!Array.isArray(x) || x[0] !== "ai") return null;
  const m = x[2] && typeof x[2] === "object" ? x[2] : {};
  const n = m.tier ? tierNum(m.tier) : null, where = whereText(m.where), name = displayModelName(m.model || "");
  const paid = payOfAnswer(m);
  const steps = [["Says it runs " + name, "The provider's own claim."], ["Agrees with other peers", "Your gateway re-asked some questions elsewhere and the answers matched."], ["Passed a model check", "A fingerprint test only this model answers correctly. The app does not run it yet."], ["Hardware attested", "The chip signs a statement of what it ran. Not reachable yet."]];
  const claim = n != null
    ? html`<div class="row">${trust(n)}<span class="sub sm grow">${TRUST[n][1]}</span></div>
      <div class="tl" style="margin-top:6px">${steps.map(([a, b], k) => html`<div class="ti"><span class="td" style="${n >= k ? "background:var(--brand)" : "border-color:var(--line2)"}"></span><div><b style="${n >= k ? "font-weight:500" : "font-weight:500;color:var(--ink3)"}">${a}</b><div class="sm sub">${b}</div></div></div>`)}</div>`
    : html`<div class="row nw top">${ic(isLocal(m) ? "home" : "info")}<div>${isLocal(m) ? "It was answered by a model on this device, so there is no peer to check." : "This reply doesn't say how far the peer that answered has been checked."}</div></div>`;
  const here = isLocal(m) || m.route === "this_computer";
  const row = (icon, body) => html`<div class="row nw top">${ic(icon)}<div>${body}</div></div>`;
  const who = m.provider ? html`<span class="mono" title="${m.provider}">${peerShort(m.provider)}</span>` : "";
  // Who could read it: what the code guarantees (contract item 3), for this answer.
  const kept = m.audit === true
    ? row("eye", html`<b>A copy for checking.</b> This question and the start of the answer are kept in this app's memory for a while, and may be sent again, unchanged, to one to four other peers that share the model, to check this one.`)
    : "";
  const readers = here
    ? html`<div class="panel pad col">${row("home", "Nobody else. It was answered by a model on this device, and nothing left it.")}</div>`
    : m.provider
    ? html`<div class="panel pad col">${row("eye", html`<b>The peer that answered</b> (${who}) could read your question and its reply: it runs them through its engine.`)}
      ${m.route === "relayed" ? row("lock", moreLine("chat.answer.relay", html`<b>The relay in between</b> could not.`, "The connection is encrypted end to end between this device and the peer; the relay passed on data it can't read.", "the relay")) : m.route === "direct" ? row("lock", html`<b>Nothing in between.</b> It came over a direct connection, encrypted end to end.`) : ""}
      ${row("lock", html`<b>What is kept.</b> This app keeps the chat on this device. OpenHydra on the peer that answered keeps no chat text on disk, but its engine and its owner could.`)}${kept}</div>`
    : note("", "info", "This answer doesn't say which peer gave it.", "", "This answer doesn't say which peer gave it (it came before the app kept that, or from a hosted service). The peer that answers a question can always read it.", "chat.answer.no-provider");
  // How it got here: the route this answer took, and where the computer is when the app knows.
  let route;
  if (here) route = html`<div class="sm sub">It stayed on this device.</div>`;
  else if (m.provider && (m.route === "direct" || m.route === "relayed")) {
    const r = peerRegion(m.provider);
    const place = r.words || (r.why === "relay" || m.route === "relayed" ? "region not known (no address is seen through a relay)" : "region not known");
    route = html`<div class="tw">${hopDiagram(m.route === "relayed" ? [["This device", "you"], ["Relay", ""], [peerShort(m.provider), r.words || "region not known"]] : [["This device", "you"], [peerShort(m.provider), r.words || "region not known"]], m.route === "relayed" ? ["encrypted", "relay"] : ["direct"], false)}</div>
      <div class="sm sub">${m.route === "relayed" ? "A direct connection couldn't be made, so it went through a relay. That is slower but just as private." : "It went straight to the peer that answered."} Where it is: ${place}.</div>`;
  } else route = html`<div class="sm sub">${m.provider ? "The network didn't say which way it went." : "This answer doesn't say which way it went."}</div>`;
  return { t: "About this answer", b: html`
    <div class="col tight"><h4>Who could read it</h4>${readers}</div>
    <div class="col tight"><h4>Is it the model it claims?</h4><div class="panel pad col">${claim}</div></div>
    <div class="col tight"><h4>How it got here</h4>${route}${m.avoided ? html`<div class="sm sub">Asked on a different peer than the answer before (<span class="mono" title="${m.avoided}">${peerShort(m.avoided)}</span>).</div>` : ""}</div>
    <div class="col tight"><h4>Numbers</h4><dl class="kv"><dt>Model</dt><dd class="mname">${name}</dd>${where ? html`<dt>Answered</dt><dd>${where}</dd>` : ""}${m.provider ? html`<dt>Peer</dt><dd>${who}</dd>` : ""}${known(m.at) ? html`<dt>Time</dt><dd>${m.at}</dd>` : ""}${paidRows(paid)}<dt>Tokens</dt><dd class="num">${paid?.tin != null ? `${nf(paid.tin)} in, ${nf(paid.tout)} out${paid.atMost ? " · prompt counted at its most" : ""}` : known(m.tok) ? m.tok : "—"}${m.claimed != null && known(m.tok) ? ` (provider claimed ${m.claimed})` : ""}</dd><dt>Speed</dt><dd class="num">${known(m.tps) ? `${m.tps} tokens a second` : "—"}</dd>${Number.isFinite(m.mtps) ? html`<dt>Received at</dt><dd class="num">${m.mtps} tokens a second</dd>` : ""}<dt>Network round trip</dt><dd class="num">${known(m.rtt) ? `${m.rtt} ms` : "—"}</dd></dl>
      ${planned(html`<dl class="kv"><dt>First word</dt><dd class="num">0.6 s</dd></dl>`, "How long the first word took isn't kept with an answer yet. Example shown.")}</div>
    <div class="col tight"><h4>Receipt</h4>${receiptMarkup(m, here)}</div>`,
    f: html`${blockButton(m, here)}<span class="grow"></span><button class="btn sm gh" data-act="openLink" data-arg="report">Report a problem</button>` };
};

// ── dialogs ──
UI.modals.howitworks = () => ({ t: "How OpenHydra works", b: html`<div class="g3">${[["chat", "You ask", "Your question leaves this device encrypted."], ["share", "A peer answers", "A person who shares the model runs it themselves. They can read your question."], ["shieldc", "Your app checks", "It compares answers and runs tests, so peers earn trust over time."]].map(([i, a, b]) => html`<div class="panel pad col tight"><span class="ei" style="width:34px;height:34px;border-radius:9px;background:var(--brand-soft);color:var(--brand-text);display:flex;align-items:center;justify-content:center">${ic(i)}</span><b>${a}</b><span class="sm sub">${b}</span></div>`)}</div>
  <dl class="kv"><dt>Account</dt><dd>None. This device holds a pair of keys; that is your identity.</dd><dt>Cost</dt><dd>Chats cost no money unless you turn on payment channels in Wallet and use a peer that states a price. Credits keep count of give and take; they are not money. A larger model counts more credits once your app trusts the peer that answers.</dd><dt>At first</dt><dd>With no history yet, Best available starts with servers OpenHydra itself runs, from a signed list.</dd><dt>Privacy</dt><dd>Don't send secrets to the public network. For private things use a model on this device or a private group.</dd></dl>`,
  f: html`<button class="btn sm out" data-act="startTour">Take the tour</button><span class="grow"></span><button class="btn sm pri" data-act="close">Got it</button>` });
// Asked by the send pipeline when a public card's computer couldn't answer (chats.js: askFallback).
UI.modals.cardfallback = () => {
  const a = chat.ask; if (!a) return null;
  const n = Number(a.details?.alternatives) || 0;
  return { t: "Use another peer?", b: html`<p><b class="mname">${displayModelName(a.model)}</b>: the peer from your card ${CARD_REASON[a.details?.reason] || "couldn't serve it"}.</p><p class="sub">${n === 1 ? "1 other peer announces" : `${n} other peers announce`} the same model and version. That is their own claim. Each is a different peer, which can read what you send and the reply.</p>${chk("fbRemember", "Remember my choice for this model")}`,
    f: html`<button class="btn sm out" data-act="fallbackNo">Don't send</button><span class="grow"></span><button class="btn sm pri" data-act="fallbackYes">Use another peer</button>` };
};

// ── what is kept in the page, not in the markup ──
// These are put back after every repaint, so the markup of the screen stays the same while a
// question is typed, a slider is dragged, "Thinking" is opened or a reply streams, and the thread
// (with its images and players) isn't rebuilt under the reader.
let caret = null;   // the selection in the question box, as last seen
const grow = (el) => { if (!el.style) return; el.style.height = "auto"; const h = Math.min(el.scrollHeight || 0, 220); if (h) el.style.height = h + "px"; };
const setText = (id, t) => { const el = document.getElementById(id); if (el && el.textContent !== t) el.textContent = t; };
function syncInf() {
  const t = document.getElementById("inf-temp"), mx = document.getElementById("inf-max"), ps = document.getElementById("inf-preset");
  const tv = String(S.inf.temp ?? 1), mv = String(S.inf.max);
  if (t && t.value !== tv) t.value = tv;
  if (mx && mx.value !== mv) mx.value = mv;
  if (ps && ps.value !== (S.inf.preset || "")) ps.value = S.inf.preset || "";
  setText("inf-temp-v", S.inf.temp == null ? "model default" : (+S.inf.temp).toFixed(1));
  setText("inf-max-v", mv);
  // The style follows the slider as it moves (the pane isn't redrawn under the pointer).
  const st = styleOf(S.inf.temp);
  setText("inf-style-v", st === "custom" ? "Custom" : STYLE_NAMES[st]);
  document.querySelectorAll('[data-k="inf.style"] button').forEach((b) => { const on = b.dataset.arg === st ? "true" : "false"; if (b.getAttribute("aria-selected") !== on) b.setAttribute("aria-selected", on); });
}
function mountMedia(win) {
  const hosts = win.querySelectorAll("[data-media]");
  if (!hosts.length) return;
  const box = document.getElementById("msgs");
  const near = !!box && box.scrollHeight - box.scrollTop - box.clientHeight < 160;
  const settle = () => { if (near && box.isConnected) box.scrollTop = box.scrollHeight; };
  hosts.forEach((host) => {
    const m = media.get(host.dataset.media);
    if (!m || host.firstChild) return;
    // Only inline data: media reaches here (mediaKind): nothing loads from the network by itself.
    const el = document.createElement(m.kind === "image" ? "img" : m.kind);
    if (m.kind === "image") { el.alt = m.label || ""; el.addEventListener("load", settle); } else el.controls = true;
    el.src = m.src;
    host.appendChild(el);
  });
  win.querySelectorAll("a[data-dl]").forEach((a) => {
    const m = media.get(a.dataset.dl);
    if (!m || a.getAttribute("href")) return;
    a.href = m.src;
    a.download = (m.label && m.label.trim()) || `openhydra-${m.kind}.${m.kind === "image" ? "png" : m.kind === "video" ? "mp4" : "flac"}`;
  });
  settle();
}
function syncDom(win) {
  const draft = S.draft || "";
  for (const id of ["hp", "cp"]) {
    const el = document.getElementById(id);
    if (!el || el.value === draft) continue;
    el.value = draft; grow(el);
    if (document.activeElement === el && caret) { try { el.setSelectionRange(caret.s, caret.e); } catch { /* not focusable yet */ } }
  }
  syncInf();
  win.querySelectorAll("details.think[data-k]").forEach((d) => { const o = openThink.has(d.dataset.k); if (d.open !== o) d.open = o; });
  mountMedia(win);
}
UI.after.push(syncDom);
// The model picker's search is forgotten whenever it closes (Escape, a click away, a pick), so the
// next picker opens with every model listed.
UI.after.push(() => { if (S.pickq && S.pop?.name !== "picker") S.pickq = ""; });

const isAsk = (el) => !!el?.matches?.("#hp, #cp");
document.addEventListener("selectionchange", () => { const el = document.activeElement; if (isAsk(el)) caret = { s: el.selectionStart, e: el.selectionEnd }; });
document.addEventListener("input", (e) => { if (isAsk(e.target)) { grow(e.target); caret = { s: e.target.selectionStart, e: e.target.selectionEnd }; } });
document.addEventListener("toggle", (e) => {
  const d = e.target;
  if (!d?.matches?.("details.think[data-k]")) return;
  if (d.open) openThink.add(d.dataset.k); else openThink.delete(d.dataset.k);
}, true);
// Links in answers open in the default browser, never inside the app window.
document.addEventListener("click", (e) => {
  const a = e.target.closest?.(".m.ai .md a[href]:not([download])"); if (!a) return;
  e.preventDefault(); e.stopPropagation();
  call("open_external", { url: a.getAttribute("href") }).catch((err) => errorToast(`Couldn't open the link: ${err}`));
}, true);
// A very large paste is cut to 100 KB (a whole pasted page once froze the question box).
const PASTE_CAP = 100 * 1024;
document.addEventListener("paste", (e) => {
  const el = e.target; if (!isAsk(el)) return;
  const t = e.clipboardData?.getData("text/plain") || "";
  if (t.length <= PASTE_CAP) return;
  e.preventDefault();
  el.setRangeText(t.slice(0, PASTE_CAP), el.selectionStart, el.selectionEnd, "end");
  S.draft = el.value; grow(el);
  toast("Pasted text truncated to 100 KB");
});
// Escape leaves a chat's name as it was.
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && S.renaming && e.target?.id === "ren") { S.renaming = null; render(); } });

// ── attachments ──
// An attachment's contents go with the question to the computer that answers. A ".env" file
// (".env", ".env.local", "prod.env", any case) usually holds passwords and keys, so it is never
// attached. The picker is the only way a file enters a chat: a drop goes to Cards, a paste is text.
export const secretFileName = (name) => {
  const n = String(name || "").split(/[\\/]/).pop().toLowerCase();
  return n === ".env" || n.startsWith(".env.") || n.endsWith(".env");
};
export const secretFileNote = (name) => `“${name}” wasn't attached: files like this usually hold passwords and keys, and an attachment is sent to the peer that answers.`;
/** Attaches the picked files that can go; says why each one that can't was left out. */
export async function addFiles(files) {
  for (const f of files || []) {
    if (secretFileName(f.name)) { toast(secretFileNote(f.name)); continue; }
    if (f.size > 512 * 1024) { toast(`${f.name}: too large (512 KB max)`); continue; }
    const text = await f.text();
    if (text.includes("\u0000")) { toast(`${f.name}: not a text file`); continue; }
    chat.attachments.push({ name: f.name, text });
  }
}
let fileInput = null;
function pickFiles() {
  if (!fileInput) {
    fileInput = document.createElement("input");
    fileInput.type = "file"; fileInput.multiple = true; fileInput.hidden = true;
    // Text only: the panel greys out pictures and other files that could not be read as text anyway.
    fileInput.accept = "text/*,.txt,.md,.markdown,.json,.jsonl,.csv,.tsv,.log,.xml,.yaml,.yml,.toml,.ini,.html,.css,.js,.mjs,.ts,.tsx,.jsx,.py,.rs,.go,.java,.kt,.swift,.c,.h,.cpp,.hpp,.cs,.rb,.php,.sh,.sql,.tex";
    fileInput.addEventListener("change", async () => {
      await addFiles(fileInput.files);
      fileInput.value = "";
      render();
    });
    document.body.appendChild(fileInput);
  }
  fileInput.click();
}

// ── actions ──
const msgAt = (i) => { const x = sessions[curChat]?.m?.[+i]; return Array.isArray(x) ? x : null; };
const clip = async (text) => { try { await navigator.clipboard.writeText(text); toast("Copied"); } catch { errorToast("Couldn't copy"); } };
Object.assign(UI.acts, {
  starter: (t) => UI.acts.sendText(t),
  setMode: (k) => {
    if (k === "chat") { S.mode = "chat"; S.model = AUTO_MODEL; return; }
    const m = bestOfKind(k);
    if (!m) { toast(`No ${KIND[k].toLowerCase()} models on the network right now.`); return; }
    S.mode = k; S.model = m;
  },
  pickModel: (id) => {
    const thenRetry = S.pop?.name === "picker" && S.pop.arg === "retry";
    if (id !== AUTO_MODEL && !netModels().includes(id)) { toast(`${displayModelName(id)} isn't reachable right now.`); return; }
    S.model = id; S.pickq = "";
    const k = kindOf(id); S.mode = isMedia(k) ? k : "chat";
    if (thenRetry) UI.acts.retrySame();
  },
  addAtt: () => { pickFiles(); },
  rmAtt: (i) => { chat.attachments.splice(+i, 1); },
  copyMsg: (i) => { const x = msgAt(i); if (x) clip(String(x[1] ?? "")); return false; },
  copyCode: (a) => {
    const [i, c] = String(a).split(":"); const x = msgAt(i); if (!x) return false;
    const part = parseFences(String(x[1] ?? "")).filter((p) => p.code != null)[+c];
    if (part) clip(part.code);
    return false;
  },
  // An image goes to the clipboard as an image when the system allows; otherwise its data is copied.
  mediaCopy: async (mk) => {
    const m = media.get(mk); if (!m) return;
    try {
      if (m.kind === "image" && window.ClipboardItem) {
        const blob = await (await fetch(m.src)).blob();
        await navigator.clipboard.write([new ClipboardItem({ [blob.type]: blob })]);
      } else await navigator.clipboard.writeText(m.src);
      toast("Copied");
    } catch { try { await navigator.clipboard.writeText(m.src); toast("Copied"); } catch { errorToast("Couldn't copy"); } }
  },
  infLen: (v) => { if (LENGTHS[v]) { S.inf.max = LENGTHS[v]; S.inf.preset = "custom"; } },
  // Presets set both sliders (temperature, max tokens).
  infPreset: (v) => {
    S.inf.preset = v;
    const p = PRESETS[v];
    if (p) { S.inf.temp = p[0]; S.inf.max = p[1]; keepChatTemp(); }
    syncInf();
    return false;
  },
  // A slider moved by hand leaves the preset: show "Custom". (The value is already in S.) The style
  // follows the temperature, so it reads "Custom" too unless the slider lands on a style's value.
  infRange: () => { S.inf.preset = "custom"; keepChatTemp(); syncInf(); return false; },
  // A style sets the temperature (Balanced: none, the model's own default) for this chat.
  infStyle: (v) => {
    if (!Object.prototype.hasOwnProperty.call(STYLES, v)) return false;
    S.inf.temp = STYLES[v]; S.inf.preset = "";
    keepChatTemp();
  },
  goTrust: () => { go("prefs", { prefTab: "trust" }); },
  // The same question, the same model, any computer but the one that answered.
  retryOther: (i) => {
    const o = otherComputer(i);
    if (!o.ok) { toast(o.why); return; }
    retryLast({ model: o.model, avoid: [o.provider] });
  },
  goGroups: () => { go("groups"); },
});
