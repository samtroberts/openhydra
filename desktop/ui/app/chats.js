// Chats: the sessions (kept in ../state.js, written through to the backend file with
// save_sessions) and the send pipeline. One request runs at a time; its reply streams into its own
// node (#live-reply) and is written into the session when it ends. Home and Chat both import this;
// the sidebar reads the sessions from ../state.js.
//
// A session is { t: title, m: messages }; a message is ["me", content, null, null, files, text] or
// ["ai", answer, meta, reasoning] with meta { model, tok, claimed, tps, rtt, tier, where, at, note,
// stopped }. That shape, and the file's { sessions, order, device, used }, are the older app's.
import { html, setHTML, insertHTML } from "../html.js";
import { call } from "../bridge.js";
import { store } from "../storage.js";
import { on } from "../bus.js";
import { state, snap, engines, sessions, sessionOrder, curChat, deviceName, usedTokens, setSessions, setSessionOrder, setCurChat, setDeviceName, setUsedTokens } from "../state.js";
import { netModels, displayModelName, remoteProviders, localSharedModels } from "../models.js";
import { AUTO_MODEL, pickerSelection, looksLikeAuto } from "../picker.js";
import { splitThink } from "../text.js";
import { LiveText } from "./livemd.js";
import { fallbackToSend, shouldOfferFallback, fellBackNote, REASON } from "../cardfallback.js";
import { rttSamples, tpsSamples, pushSample } from "../telemetry.js";
import { trustByPeerModel, repKey } from "../econ.js";
import { S, UI, defaults, go, run, render, toast, failToast, confirmAsk, openByApp, dropByApp } from "./core.js";
import { hopMini, tierNum } from "./kit.js";
import { ensureGateway, privateDeployment, sharing, boot } from "./live.js";
import { NUDGES, nextNudge, nudgeById, nudgeNo, nudgeDone, nudgeState, nudgeGood, nudgesAgain, strongComputer } from "./nudges.js";

export { AUTO_MODEL };

defaults({
  mode: "chat", model: AUTO_MODEL, draft: "", busy: false, streaming: false, stopping: false, queued: null, pickq: "",
  offer: !nudgeState().off, errDet: false, fbRemember: false,
  // temp null: not set by the user, so the provider's own default for the model applies.
  inf: { open: false, temp: null, max: 2048, preset: "", think: true, floor: "", fb: "ask" },
});

/** What the pipeline holds outside S: the reply being streamed, the last error of each chat (not
 *  saved, as before), the files waiting for the next question. */
export const chat = { live: null, stream: null, errors: {}, attachments: [], queuedChat: null, offerAt: {}, offerId: {}, ask: null, hereNext: null };

// ── a conversation on this computer (18 Dec 2026) ──
// A conversation on this computer never moves to another one unless the person says so. It is
// "here" (the session's `here`: the model it is held to, kept with the chat across restarts) when
// Discover's Chat began it, or when its last answer came from this computer (the answer's own
// record). Then only this computer may answer it (`here` to the chat commands; the gateway refuses
// with `not_here` rather than ask anyone else). A model of the same name this computer also has says
// nothing: a chat with a network model or a card stays as it was. It stops when the person picks a
// model, asks another computer, or chooses "Ask another computer" on the error.
/** The model the current chat is held to on this computer, or null. */
export function heldHere(id = curChat) {
  const h = sessions[id]?.here;
  return typeof h === "string" && h ? h : null;
}
/** The person chose otherwise: the current chat (on the chat screen) and the next new one aren't held here. */
export function leaveHere() {
  chat.hereNext = null;
  if (S.screen === "chat" && heldHere()) { delete sessions[curChat].here; saveSessions(); }
}
/** Whether an answer's record says this computer gave it (as the chat shows "on this computer"); null when it doesn't say. */
const answeredHere = (meta) => (meta.where || meta.route ? meta.where === "on your machine" || meta.route === "this_computer" : null);

// ── sessions ──
// Coerce persisted sessions into the canonical `{ id: {t, m} }` object. A legacy build stored them
// as an ARRAY of `{ id, name, history, preset }`; an array would drop every chat added under a
// string key when saved. Normalising here also migrates the old shape (name→t, history→m).
export function coerceSessions(raw) {
  if (Array.isArray(raw)) {
    const obj = {};
    raw.forEach((s, i) => {
      if (!s) return;
      const id = s.id || ("mig" + i);               // synthesize an id rather than drop the chat
      const src = Array.isArray(s.m) ? s.m : Array.isArray(s.history) ? s.history : [];
      const msgs = src.map((h) => {
        if (Array.isArray(h)) return h;             // already [role, content, …]: keep verbatim
        if (typeof h === "string") return ["me", h]; // bare-string message
        if (h && typeof h === "object") {
          const text = typeof h.content === "string" ? h.content : (h.text ?? (h.content != null ? JSON.stringify(h.content) : ""));
          return [h.role === "assistant" || h.role === "ai" ? "ai" : "me", text];
        }
        return ["me", String(h ?? "")];
      });
      obj[id] = { t: s.t || s.name || "New chat", m: msgs };
    });
    return obj;
  }
  return raw && typeof raw === "object" ? raw : {};
}
// The cache first (fast); the durable file replaces it in the boot step below.
setSessions(coerceSessions(store.get("oh_sessions", {})));
{ const o = store.get("oh_order", []); setSessionOrder(Array.isArray(o) ? o : []); }
setUsedTokens(+store.get("oh_used", 0) || 0);

export function saveSessions() {
  if (Array.isArray(sessions)) setSessions(coerceSessions(sessions)); // never persist an array
  store.set("oh_sessions", sessions); store.set("oh_order", sessionOrder);
  // The durable copy (the webview's own storage doesn't survive every restart). Not awaited.
  try { Promise.resolve(call("save_sessions", { data: JSON.stringify({ sessions, order: sessionOrder, device: deviceName, used: usedTokens }) })).catch(() => {}); } catch { /* no backend */ }
}
async function loadSessions() {
  // `loadOk` gates the rewrite below: after a failed read the cache must not be written back over
  // the durable file (it could hold chats the cache lost). `migrated`: the file's shape needed fixing.
  let loadOk = false, migrated = false;
  try {
    const blob = await call("load_sessions");
    loadOk = true;
    if (blob) {
      const d = JSON.parse(blob);
      if (d.sessions) { const co = coerceSessions(d.sessions); migrated = co !== d.sessions; setSessions(co); }
      if (Array.isArray(d.order)) setSessionOrder(d.order);
      if (d.device) setDeviceName(d.device);
      if (typeof d.used === "number") { setUsedTokens(d.used); store.set("oh_used", usedTokens); }
    }
  } catch { loadOk = false; }
  // Repair drift: drop order ids with no session, and append any session missing from the order.
  const orderBefore = sessionOrder.join("");
  setSessionOrder(sessionOrder.filter((id) => sessions[id]));
  for (const id in sessions) if (!sessionOrder.includes(id)) sessionOrder.push(id);
  const orderRepaired = sessionOrder.join("") !== orderBefore;
  if (loadOk && (migrated || orderRepaired) && Object.keys(sessions).length) saveSessions();
}
(UI.boot ||= []).push(loadSessions);
on("save-sessions", saveSessions);   // e.g. after the device name changes (it is stored in the same file)

/** A chat's automatic title: its first question, cut at a word with an ellipsis when long. */
export function chatTitle(text, max = 40) {
  const t = String(text ?? "").replace(/\s+/g, " ").trim();
  if (t.length <= max) return t;
  let cut = t.lastIndexOf(" ", max);
  if (cut < max / 2) cut = max;   // one very long word: cut inside it
  return t.slice(0, cut).replace(/[\s.,;:!?\-–—]+$/, "") + "…";
}

export function newSession(title) {
  const id = "c" + Date.now().toString(36);
  sessions[id] = { t: title || "New chat", m: [] };
  sessionOrder.unshift(id);
  saveSessions();
  return id;
}

// ── models ──
const KIND_RX = [
  ["embed", /embed|nomic/i],
  ["image", /flux|sdxl|stable[-_ ]?(diffusion|cascade)|image|(^|[^a-z])sd($|[^a-z])/i],
  ["video", /(^|[^a-z])wan\d|t2v|i2v|video/i],
  ["audio", /ace-?step|musicgen|audio|(^|[^a-z])tts($|[^a-z])/i],
  ["code", /coder|code/i],
];
/** What a model is for, read from its name: chat, code, image, audio, video or embed. */
export const kindOf = (id) => (KIND_RX.find(([, rx]) => rx.test(id || "")) || ["chat"])[0];
export const isMedia = (kind) => kind === "image" || kind === "audio" || kind === "video";
/**
 * A paid answer's charge as the gateway (`openhydra.payment`) or its receipt (`charge`) states it, as
 * kept with the answer: `{ usdc, tin, tout, pin, pout }` in micro-USDC and tokens (and `atMost` when its
 * prompt was charged at its most, fix round 12); `{ pending: true }`
 * while the bill is still being checked; null for an answer that wasn't paid from a channel.
 */
export function payOf(p) {
  if (!p || typeof p !== "object") return null;
  if (p.state === "pending") return { pending: true };
  const n = (v) => (Number.isFinite(v) && v >= 0 ? v : null);
  const usdc = n(p.charge_micros);
  if (usdc == null || (p.state != null && p.state !== "charged")) return null;
  const price = p.price || {};
  const out = { usdc, tin: n(p.input_tokens), tout: n(p.output_tokens), pin: n(price.input ?? p.in_per_mtok_micros), pout: n(price.output ?? p.out_per_mtok_micros) };
  // P7-1: its prompt charged at its most (no count of the engine's came).
  if (p.input_at_bound === true) out.atMost = true;
  return out;
}
const modeOf = (id) => { const k = kindOf(id); return isMedia(k) ? k : "chat"; };
/**
 * The output limit a peer cut an answer short at (P4-1, fix round 9): the gateway's
 * `openhydra.output_limit`, when the answer ended at a limit (`finish_reason` "length", or not said);
 * null otherwise.
 */
export function cutAt(limit, finish) {
  if (!Number.isInteger(limit) || limit <= 0) return null;
  return finish == null || finish === "length" ? limit : null;
}

/** The model a question goes to now: "" when none is reachable, the chosen one while it is live,
 *  otherwise Best available (never the first name on the network, which anyone can announce). */
export function currentModel() {
  // The open chat is held to a model of this computer: that one, also while the list doesn't show it.
  const held = S.screen === "chat" && heldHere();
  if (held) return held;
  const models = netModels();
  if (wanted && S.model === wanted.id && Date.now() < wanted.until) {
    if (models.includes(wanted.id)) wanted = null; else return wanted.id;
  }
  return pickerSelection(S.model, models);
}
// A model chosen on another screen (a card just added, say) that the model list doesn't show yet:
// it stays chosen for a short while, and the gateway says so if it can't be reached.
let wanted = null;

/** A lookup of what the app knows about each live model: computers serving it, the best trust it
 *  has with this gateway, the speed seen, whether a card or this computer provides it. */
export function modelFacts() {
  const by = {};
  for (const p of remoteProviders()) (by[p.model_id] ||= []).push(p);
  const mine = new Set(localSharedModels()), tm = trustByPeerModel();
  return (id) => {
    const provs = by[id] || [];
    let tier = null;
    for (const p of provs) { const t = tm[repKey(p.openhydra_peer_id, p.model_id)]; tier = Math.max(tier ?? 0, t?.tier ? tierNum(t.tier) : 0); }
    const tr = snap?.transfers;
    const tps = Math.round(tr?.consumed_per_model?.[id]?.avg_native_tps || tr?.per_model?.[id]?.avg_native_tps || 0) || null;
    return { provs: provs.length + (mine.has(id) ? 1 : 0), mine: mine.has(id), card: provs.some((p) => p.via_card), tier, tps };
  };
}
/** The live model of a kind to prefer: this computer's, then a card's, then the most trusted. */
export function bestOfKind(kind) {
  const facts = modelFacts();
  const ms = netModels().filter((m) => kindOf(m) === kind).map((m) => ({ m, f: facts(m) }));
  ms.sort((a, b) => (b.f.mine - a.f.mine) || (b.f.card - a.f.card) || ((b.f.tier ?? -1) - (a.f.tier ?? -1)) || (b.f.provs - a.f.provs) || a.m.localeCompare(b.m));
  return ms[0]?.m || "";
}

// The private group a model's card pins it to (its name), for "Stays in …". Read when asked for.
const groups = { at: 0, loading: false, byModel: {} };
export function privateGroupOf(model) {
  if (!model || model === AUTO_MODEL || privateDeployment()) return null;
  if (!(snap?.card_providers || []).some((p) => p.model_id === model && p.private)) return null;
  if (!groups.loading && Date.now() - groups.at > 10000) {
    groups.loading = true;
    Promise.all([call("list_cards"), call("list_swarms")]).then(([cards, swarms]) => {
      const names = {}, next = {};
      for (const s of swarms || []) names[s.swarm_public_key] = s.label;
      for (const c of cards || []) if (c.swarm_public_key && names[c.swarm_public_key]) next[c.model_id] = names[c.swarm_public_key];
      const changed = JSON.stringify(next) !== JSON.stringify(groups.byModel);
      groups.byModel = next;
      if (changed) render();
    }).catch(() => {}).finally(() => { groups.at = Date.now(); groups.loading = false; });
  }
  return groups.byModel[model] || "your private group";
}

// ── the composer's text ──
/** Set the question being typed (S.draft) and the fields that show it. */
export function setDraft(v) {
  S.draft = v;
  for (const id of ["hp", "cp"]) { const el = document.getElementById(id); if (el && el.value !== v) el.value = v; }
}

// ── the reply being streamed ──
const mb = (n) => (n / (1024 * 1024)).toFixed(1);
// What the live reply shows: the answer so far ("Thinking…" while only reasoning has arrived).
// Media arriving as a data URL, or a very long reply, shows its progress instead of megabytes of text.
function livePreview(text, reasoning) {
  if (/\]\(data:(image|video|audio)\//i.test(text.slice(0, 4096)) || /\]\(data:(image|video|audio)\//i.test(text.slice(-4096))) return { status: `Receiving media… ${mb(text.length)} MB` };
  if (text.length > 512 * 1024) return { status: `Receiving a long reply… ${mb(text.length)} MB so far` };
  const sp = splitThink(text);
  if (sp.answer) return { text: sp.answer };
  return { status: sp.reasoning || reasoning ? "Thinking…" : "" };
}
const waitingMarkup = (t) => html`${hopMini()}<span class="typing"><i></i><i></i><i></i></span> <span class="dim sm">${t}</span>`;
/** The live reply: `{ wait }` markup while there is no text, else the answer's blocks (LiveText.read). */
function liveParts(v) {
  if (!v.started) return { wait: waitingMarkup(v.note || (v.reconnecting ? "Reconnecting to your group…" : v.slow ? "Waiting for the provider. The first request to a model can take up to 20 seconds while it loads…" : "Thinking…")) };
  const p = livePreview(v.text, v.reasoning);
  return p.text ? (v.live ||= new LiveText()).read(p.text) : { wait: waitingMarkup(p.status || "Thinking…") };
}
const wholeMarkup = (p) => p.wait || html`${p.done}<div class="livetail">${p.tail}</div>`;
export const liveMarkup = (v) => wholeMarkup(liveParts(v));

// Where the reader is in the thread while a reply streams: { v, top, end }. `end`: at the end, so
// the thread follows the text. Scrolling up, however little, lets go of it; coming back to the end
// takes it up again.
let reader = null;
/** Where the reader is now in `box`, after where they were (`was`, null at the start of a reply). */
export function readerAt(box, was) {
  const top = box.scrollTop, left = box.scrollHeight - top - box.clientHeight;
  if (!was) return { top, end: left <= 160 };
  if (top < was.top - 1) return { top, end: left <= 2 };
  // Still following (a smaller window alone moves the end away), or scrolled back down to the end.
  return { top, end: was.end || (top > was.top && left <= 40) };
}
const wasReader = (v) => (reader?.v === v ? reader : null);
document.addEventListener("scroll", (e) => {
  if (e.target?.id === "msgs" && chat.live && wasReader(chat.live)) reader = { v: chat.live, ...readerAt(e.target, reader) };
}, { capture: true, passive: true });

/** Draw the reply being streamed into its node, if its chat is on screen. */
export function paintLive() {
  const v = chat.live; if (!v) return;
  const node = document.getElementById("live-reply");
  if (!node || curChat !== v.chat || S.screen !== "chat") return;
  const box = document.getElementById("msgs");
  const tail = node.querySelector(".livetail"), was = wasReader(v);
  // A repaint of the screen empties the node, which moves the thread: the reader is where they were.
  const redrawn = !!was && !node.firstChild;
  const at = !box ? null : redrawn ? was : readerAt(box, was);
  const p = liveParts(v);
  if (tail && p.done && node.dataset.gen === String(p.gen)) {
    for (let i = +node.dataset.n; i < p.done.length; i++) insertHTML(tail, "beforebegin", p.done[i]);
    setHTML(tail, p.tail);
  } else setHTML(node, wholeMarkup(p));
  node.dataset.gen = String(p.gen ?? ""); node.dataset.n = String(p.done?.length ?? 0);
  if (!box) return;
  if (at.end) box.scrollTop = box.scrollHeight; else if (redrawn) box.scrollTop = at.top;
  reader = { v, top: box.scrollTop, end: at.end };
}
// ── "Reconnecting to your group…" (fix plan G3) ──
// A request for a private group's model waits (2 s at most) while the local API reads a group whose
// list has gone stale. While an answer waits and nothing has arrived, ask the local API which groups
// it is reading now (swarm_reconnect_state), and say so when one of them lists the model asked for.
// The reading happens as a request is routed, so the asking stops once the answer starts, the wait
// ends, or after RECONNECT_WATCH.forMs: never a steady poll.
export const RECONNECT_WATCH = { everyMs: 700, forMs: 15000 };
const modelInGroup = (g, model) => (g?.catalogue || []).some((e) => e && (e.name === model || e.canonical_id === model));
/** Whether a group being read now is one the model can come from (Best available: any group). */
async function reconnectingFor(view, model, reading) {
  if (model === AUTO_MODEL) return true;
  if (!view.groups) { try { view.groups = await call("list_swarms"); } catch { view.groups = []; } }
  const keys = new Set(reading.map((k) => String(k).toLowerCase()));
  return (view.groups || []).some((g) => keys.has(String(g.swarm_public_key).toLowerCase()) && modelInGroup(g, model));
}
/** Watch for a group being read while `view` waits for its first words. Resolves when it stops watching. */
export async function watchReconnect(view, model) {
  if (view.watching) return;
  view.watching = true;
  const until = Date.now() + RECONNECT_WATCH.forMs;
  const waiting = () => chat.live === view && !view.started && Date.now() < until;
  try {
    while (waiting()) {
      let st = null;
      try { st = await call("swarm_reconnect_state"); } catch { st = null; }
      if (!waiting()) break;
      const reading = Array.isArray(st?.reconnecting) ? st.reconnecting : [];
      const now = reading.length > 0 && (await reconnectingFor(view, model, reading));
      if (now !== !!view.reconnecting) { view.reconnecting = now; paintLive(); }
      await new Promise((r) => setTimeout(r, RECONNECT_WATCH.everyMs));
    }
  } finally {
    view.watching = false;
    if (view.reconnecting) { view.reconnecting = false; paintLive(); }
  }
}

/** Keep the thread at its end over the next repaint, if the reader is there now. */
function stickIfNear(view) {
  const box = document.getElementById("msgs");
  if (!box || readerAt(box, view && wasReader(view)).end) S._toBottom = true;
}
// A repaint draws the node empty (its markup never changes while a reply streams): fill it again.
UI.after.push(() => { paintLive(); if (chat.ask && S.modal?.name !== "cardfallback") chat.ask.done(false); });

// Run one chat request. In the app it streams: the answer appears as it is generated and Send turns
// into Stop. Resolves to the shape of a non-streamed reply (choices / usage / openhydra), or
// { stopped, text } when it was stopped or cut off. The browser preview asks in one go.
async function completeChat(args, view, slow) {
  const Channel = window.__TAURI__?.core?.Channel;
  if (!Channel) return call("chat_completion", args);
  const streamId = "s" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  let done = null, error = null, stopped = false, incomplete = false, errorDetails = null, answering = "";
  // P7-1: the receipt number of an answer paid from a channel, said before its text: a stopped one's
  // charge is read from that receipt.
  let paid = null;
  // The last event is "end": large messages (an image as a data URL) can arrive after the command
  // itself has returned, so the reply is complete only once "end" is seen.
  let ended; const endSeen = new Promise((r) => (ended = r));
  const ch = new Channel();
  // Redraw at most once a frame, not on every fragment (re-reading the whole reply per fragment is
  // quadratic, and froze the window on a long one).
  let frame = 0;
  const paint = () => { frame = 0; paintLive(); };
  ch.onmessage = (ev) => {
    if (ev.kind === "delta" || ev.kind === "reasoning") {
      if (ev.kind === "delta") { view.text += ev.text; if (typeof ev.model === "string" && ev.model) answering = ev.model; } else view.reasoning += ev.text;
      if (!view.started) { view.started = true; clearTimeout(slow); }
      if (!frame) frame = requestAnimationFrame(paint);
    } else if (ev.kind === "done") done = ev;
    else if (ev.kind === "error") { error = ev.message; errorDetails = ev.details || null; }
    else if (ev.kind === "paid" && typeof ev.nonce === "string" && /^[0-9a-f]{32}$/.test(ev.nonce)) { paid = ev.nonce; if (!S.livePaid) { S.livePaid = true; render(); } }
    else if (ev.kind === "stopped") stopped = true;
    else if (ev.kind === "incomplete") incomplete = true;
    else if (ev.kind === "end") ended();
  };
  chat.stream = streamId; S.streaming = true; render();
  try {
    await call("chat_completion_stream", { streamId, model: args.model, messages: args.messages, maxTokens: args.maxTokens, temperature: args.temperature, fallback: args.fallback, ...(args.avoid ? { avoid: args.avoid } : {}), ...(args.here ? { here: true } : {}), onEvent: ch });
    await Promise.race([endSeen, new Promise((r) => setTimeout(r, 30000))]);
  } finally {
    if (frame) cancelAnimationFrame(frame);
    if (chat.stream === streamId) { chat.stream = null; S.streaming = false; S.stopping = false; S.livePaid = false; }
  }
  const text = view.text, reasoning = view.reasoning, sp = splitThink(text);
  // A stopped, failed or cut-off reply keeps what arrived (and says so) instead of losing it.
  if (stopped || ((error || incomplete) && (sp.answer || sp.reasoning || reasoning))) {
    return { stopped: true, why: stopped ? "stopped" : error ? `ended with an error: ${error}` : "ended early", text: sp.answer, reasoning: [reasoning, sp.reasoning].filter(Boolean).join("\n"), model: answering, ...(paid ? { paid } : {}) };
  }
  // The details (a card's provider that couldn't serve) ride along: String(e) is still the message.
  if (error) throw errorDetails ? Object.assign(new String(error), { details: errorDetails }) : error;
  return {
    choices: [{ message: { content: text, reasoning_content: reasoning || undefined }, finish_reason: done?.finish_reason ?? null }],
    usage: done?.usage || {}, openhydra: done?.openhydra || {}, model: done?.model || args.model,
  };
}

// ── a card's computer couldn't answer: ask before another one gets the question ──
export const CARD_REASON = REASON;
function askFallback(model, details) {
  return new Promise((res) => {
    S.fbRemember = false;
    // Opened by the app, mid-chat: it never replaces a dialog the person has open (core.js openByApp).
    const m = { name: "cardfallback" };
    chat.ask = { model, details, done: (yes) => { if (!chat.ask) return; chat.ask = null; dropByApp(m); if (S.modal === m) S.modal = null; res(yes); render(); } };
    openByApp(m);
    render();
  });
}
async function answerFallback(yes) {
  const a = chat.ask; if (!a) { if (S.modal?.name === "cardfallback") S.modal = null; return; }
  if (S.fbRemember) {
    try { await call("set_card_fallback", { model: a.model, choice: yes ? "same-version" : "never" }); }
    catch (e) { failToast("Couldn't save your choice", e); }
  }
  a.done(yes);
}

// ── errors, in plain words ──
// The models of cards that work as keys added on this computer (their errors read differently).
const holderModels = new Set();
async function readHolderModels() {
  try { const list = (await call("list_cards")) || []; holderModels.clear(); for (const c of list) if (c && c.holder_key) holderModels.add(c.model_id); } catch { /* keep */ }
}
(UI.boot ||= []).push(readHolderModels);
// Returns { title, body, raw, acts: [[label, action]], later: a next step that isn't built }.
export function explain(e, { secs, model, declined, elsewhere }) {
  const es = String(e), name = displayModelName(model), d = e?.details;
  const again = ["Try again", "retrySame"], best = ["Use Best available", "retryBest"];
  // "Ask another computer" found no computer but this one.
  if (elsewhere && /other than the (computer|peer) this request avoids/.test(es)) return { title: `No other peer offers ${name} right now.`, body: "The question wasn't sent anywhere.", raw: es, acts: [again] };
  // "On another computer" found none other than the one that answered before.
  if (/other than the (computer|peer) this request avoids/.test(es)) return { title: `No other peer is sharing ${name} right now.`, body: "The peer that answered before is the only one. Try again on it, or choose another model.", raw: es, acts: [again] };
  // A card's provider that couldn't serve: the gateway's own sentence (written for people), never
  // reworded by the patterns below, which its text could otherwise steer. Sorted by its fields only.
  if (d) {
    // A card that works as a key: used only with its own computer. The gateway's sentence says what
    // happened; nothing else is offered (no other computer, no group).
    if (d.private === true && (d.holder === true || holderModels.has(model))) {
      return { title: es, body: "", raw: `card_provider_unavailable · works as a key · reason: ${d.reason}`, acts: [again] };
    }
    const why = CARD_REASON[d.reason] || "couldn't serve it";
    const raw = `card_provider_unavailable · private: ${d.private === true} · reason: ${d.reason} · others of the same version: ${Number(d.alternatives) || 0} · fallback: ${d.fallback}`;
    if (declined) return { title: `${name}: the peer from your card ${why}.`, body: "Not sent to another peer.", raw, acts: [again] };
    if (d.private === true) {
      return d.reason === "offline"
        ? { title: "Your private group's peer is offline.", body: `${es} It was not sent anywhere else.`, raw, acts: [again, ["Open Private groups", "goGroups"]] }
        : { title: es, body: "This model stays inside its private group, so it was not sent anywhere else.", raw, acts: [again, ["Open Private groups", "goGroups"]] };
    }
    return { title: es, body: "", raw, acts: [again] };
  }
  // A gateway error reply arrives as "gateway <status> <type>: <message>"; anything else is ours.
  const gw = /^gateway (\d{3}) ([a-z_]*): ([\s\S]*)$/.exec(es);
  if (/is verified at A\d/.test(es)) return { title: "No peer meets your “Only use trusted peers” setting yet.", body: "Lower it in Settings (it applies when the local API restarts), or keep using the network so peers build a track record with you. It can't be lowered for one chat.", raw: es, acts: [["Open the setting", "goTrust"], again] };
  if (/upstream_overloaded|server_overloaded/.test(es)) return { title: "The peers sharing this model are all busy.", body: model === AUTO_MODEL ? "Try again in a moment." : "Try again in a moment, or let Best available pick another model.", raw: es, acts: model === AUTO_MODEL ? [again] : [again, best] };
  if (/504|timeout|timed out/i.test(es)) return { title: "The peer answering didn't respond in time.", body: `It waited ${secs} s and no reply came. A model that was asleep can be slow the first time; a second try is usually quicker.`, raw: es, acts: [again], later: "Try another peer" };
  // Best available trusts no computer yet (none of this computer's, a card's, or one that answered
  // well before). Trying again fails the same way: the error offers the listed models instead
  // (s-chat.js draws one button per model), and keeps the gateway's words under "Show details".
  if (gw && gw[2] === "no_provider" && model === AUTO_MODEL) return { title: "Best available has no peer to use yet.", body: "Best available only uses peers it has had a good answer from before, and it has none yet. Choose a model to ask the same question.", raw: es, acts: [again], pickModel: true };
  if (gw && gw[2] === "no_provider" && model !== AUTO_MODEL) return { title: `No peer is sharing ${name} right now.`, body: "You can use the best model that is available, or try again in a minute.", raw: es, acts: [best, again] };
  // Nobody could reach the computer, or the relays turned the dials away (live test 10 Dec): the
  // gateway's sentence, and its code under the details; a card that works as a key is never offered
  // another computer.
  if (gw && (gw[2] === "provider_unreachable" || gw[2] === "relays_busy")) {
    const key = holderModels.has(model);
    return { title: gw[3], body: "", raw: gw[2], acts: key || model === AUTO_MODEL ? [again] : [again, best] };
  }
  // This conversation is held to this computer, which doesn't serve the model now (18 Dec 2026): the
  // gateway's sentence; another computer only when the person chooses it, told what that means.
  if (gw && gw[2] === "not_here") return { title: gw[3], body: `“Ask another peer” sends this question, and the conversation before it, to a peer that offers ${name}. Its owner can read them.`, raw: es, acts: [again, ["Ask another peer", "askElsewhere"]] };
  if (gw && /length limit exceeded/i.test(gw[3])) return { title: "That message is too large to send.", body: "The limit is 2 MB including attachments. Remove a file or shorten the text.", raw: es, acts: [] };
  if (gw) return { title: gw[3], body: "", raw: es, acts: [again] };   // the gateway's own words (a refusal, a bad request)
  if (/control character|expected value|invalid|parse|json/i.test(es)) return { title: "The reply couldn't be read.", body: "Some reasoning models send raw formatting that breaks reading. Try again, or turn off thinking on the provider (for example, add /no_think to your question).", raw: es, acts: [again] };
  return { title: es, body: "", raw: es, acts: [again] };
}

// ── send ──
const clock = () => new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

/** Send what was typed: kept instead when no model is reachable yet (and sent when one is). */
export function submit(text) {
  text = String(text ?? "").trim();
  if (!text) return;
  if (S.busy) { toast("Wait for the reply, or press Stop"); return; }
  const inChat = S.screen === "chat" && !!sessions[curChat];
  if (!currentModel()) {
    S.queued = text; chat.queuedChat = inChat ? curChat : null;
    setDraft("");
    if (S.screen !== "chat" && S.screen !== "home") go("home");
    return;
  }
  setDraft("");
  doSend(text, !inChat);
}
/** One request at a time, from Home or a chat. `fresh` starts a new chat. */
export async function doSend(text, fresh, opts = {}) {
  if (S.busy) return;
  S.busy = true;
  try { await sendOne(text, fresh, opts); }
  catch (e) { console.error(e); failToast("That question couldn't be sent", e); }
  finally {
    const view = chat.live;
    S.busy = false; S.streaming = false; S.stopping = false; S.livePaid = false; chat.live = null; chat.stream = null;
    stickIfNear(view); render();
  }
}
async function sendOne(text, fresh, opts) {
  // A chat held to this computer goes on with its model there; asking another computer (a retry
  // that avoids the one that answered) is the person saying otherwise.
  const before = !fresh && curChat && sessions[curChat] ? sessions[curChat] : null;
  if (before && heldHere(curChat) && (opts.elsewhere || opts.avoid?.length)) { delete before.here; saveSessions(); }
  const held = before ? heldHere(curChat) : null;
  // A retry names its model (the one the chat was held to, the one that answered, the one an error
  // was for): that one exactly, also while the list doesn't show it. The gateway's plain refusal
  // says so when nobody has it; another model is never asked instead (live test 18 Dec 2026).
  const model = opts.model || held || currentModel();
  if (!model) { if (!opts.retry) S.queued = text; return; }
  const startsHere = !before && chat.hereNext && chat.hereNext === model;
  chat.hereNext = null;
  if (!before) { setCurChat(newSession(chatTitle(text))); keepChatTemp(); }
  const id = curChat, s = sessions[id];
  // Begun by Discover's Chat with this computer's model.
  if (startsHere) { s.here = model; saveSessions(); }
  const here = !!heldHere(id);
  if (!opts.retry) {
    let content = text, files = null;
    if (chat.attachments.length) {
      content = chat.attachments.map((a) => `--- file: ${a.name} ---\n${a.text}`).join("\n\n") + `\n\n${text}`;
      files = chat.attachments.map((a) => a.name); chat.attachments = [];
    }
    s.m.push(["me", content, null, null, files, files ? text : undefined]);
    if (s.t === "New chat") s.t = chatTitle(text);
    saveSessions();
  }
  delete chat.errors[id]; S.errDet = false;
  const view = chat.live = { chat: id, started: false, slow: false, note: "", text: "", reasoning: "" };
  if (opts.quiet) toast("Your question was sent.", { act: "openChat", arg: id, actLabel: "Open" });
  else if (S.screen !== "chat") go("chat");
  S._toBottom = true; render();
  // A provider loading the model can take ~20 s on the first request: say so instead of a bare wait.
  const slow = setTimeout(() => { view.slow = true; paintLive(); }, 3000);
  try {
    if (!(await ensureGateway())) return;
    watchReconnect(view, model);
    const messages =s.m.map((x) => ({ role: x[0] === "me" ? "user" : "assistant", content: x[1] }));
    const t0 = Date.now();
    // A card's model: "ask" unless a choice is saved for it (or set for this chat), so a person
    // decides before another computer gets the question.
    let prefs = {};
    try { prefs = await call("card_prefs"); } catch { /* none saved */ }
    let fallback = S.inf.fb === "same" ? "same-version" : S.inf.fb === "never" ? "never" : fallbackToSend(model, prefs);
    for (let tries = 0; ; tries++) {
      try {
        // Max tokens: the slider's value; if it is somehow missing the backend applies its own
        // generous default. Temperature: sent once the user has set it (slider or preset).
        const maxTokens = Math.round(+S.inf.max) || undefined;
        const tv = S.inf.temp;
        const temperature = tv != null && Number.isFinite(+tv) ? Math.round(+tv * 100) / 100 : undefined;
        const resp = await completeChat({ model, messages, maxTokens, temperature, fallback, ...(opts.avoid ? { avoid: opts.avoid } : {}), ...(here ? { here: true } : {}) }, view, slow);
        if (resp?.stopped) {
          const meta = { model: resp.model || model, tok: "—", tps: "—", rtt: "—", tier: null, at: clock(), stopped: resp.why || "stopped" };
          // P7-1: a paid answer stopped part-way is charged for what arrived; its charge comes on its
          // receipt a moment later, and shows under it as a finished answer's does.
          if (resp.paid) { meta.receipt = resp.paid; meta.pay = { pending: true }; }
          s.m.push(["ai", resp.text || "", meta, resp.reasoning || null]);
          saveSessions();
          return;
        }
        const msg = resp?.choices?.[0]?.message || {};
        const split = splitThink(msg.content || "");                 // pull inline <think> out of the answer
        const reasoning = [msg.reasoning_content, split.reasoning].filter(Boolean).join("\n").trim();
        const reply = split.answer;                                  // may be "": the thread says so
        const oh = resp?.openhydra || {};
        const meta = { model: resp?.model || model, tok: resp?.usage?.completion_tokens ?? "—", claimed: Number.isFinite(oh.claimed_tokens) ? oh.claimed_tokens : null, tps: oh.engine?.native_tps ? Math.round(oh.engine.native_tps) : "—", rtt: oh.hops_ms?.network_rtt ?? "—", tier: oh.provider_authenticity || null, where: oh.served_on_text || null, at: clock() };
        pushSample(tpsSamples, oh.engine?.native_tps, "oh_tps");   // rolling throughput and latency
        pushSample(rttSamples, oh.hops_ms?.network_rtt, "oh_rtt");
        // Best available's first choice couldn't answer and its next choice did: never silent, as
        // with a card's fallback.
        const tried = (oh.auto_fallback?.tried || []).map((t) => displayModelName(t.model));
        const autoNote = tried.length ? `Best available’s ${tried.length > 1 ? "first choices" : "first choice"} (${tried.join(", then ")}) couldn’t answer, so its next choice did.` : "";
        const note = [fellBackNote(oh.card), autoNote].filter(Boolean).join(" ");
        if (note) meta.note = note;
        // About this answer (item 3): who answered, how it got here, its receipt; each only when the gateway said.
        if (typeof oh.provider === "string" && oh.provider) meta.provider = oh.provider;
        if (["this_computer", "direct", "relayed"].includes(oh.route)) meta.route = oh.route;
        if (typeof oh.receipt?.nonce === "string" && /^[0-9a-f]{32}$/.test(oh.receipt.nonce)) meta.receipt = oh.receipt.nonce;
        if (typeof oh.audit_copy === "boolean") meta.audit = oh.audit_copy;
        if (Number.isFinite(oh.measured_tps)) meta.mtps = oh.measured_tps;
        // Paid from a payment channel: what it cost and the tokens it was for, each way (U1). The input
        // is the chat so far, not only the question, which the output count alone hid.
        const pay = payOf(oh.payment);
        if (pay) meta.pay = pay;
        // P4-1: the peer cut the answer short at the output limit it lowered (what this device may
        // still owe it, until it has paid it more): the line under the answer says so.
        const cut = cutAt(oh.output_limit, resp?.choices?.[0]?.finish_reason);
        if (cut) meta.cut = cut;
        if (opts.avoid?.length) meta.avoided = opts.avoid[0];
        // Where the conversation is from now on: here when this computer answered (a concrete model:
        // Best available picks anew each time), not here when another one did (a card's included).
        const onThis = answeredHere(meta);
        if (onThis === true && model !== AUTO_MODEL) s.here = model;
        else if (onThis === false) delete s.here;
        s.m.push(["ai", reply, meta, reasoning || null]);
        saveSessions();
        if (note) toast(note, { ms: 6000 });
        // A reply from another computer counts as used; one from this computer (no trust tier) doesn't.
        if (resp?.usage?.completion_tokens && oh.provider_authenticity) { setUsedTokens(usedTokens + resp.usage.completion_tokens); store.set("oh_used", usedTokens); }
        if (reply) afterGoodAnswer(id, meta);
        return;
      } catch (e) {
        const secs = Math.round((Date.now() - t0) / 1000);
        // A public card's provider couldn't serve and others of the same version can: ask, once.
        let declined = false;
        if (e?.details?.private === true) await readHolderModels();
        if (tries === 0 && shouldOfferFallback(e?.details)) {
          chat.live = null; render();
          if (await askFallback(model, e.details)) {
            fallback = "same-version";
            Object.assign(view, { started: false, slow: false, text: "", reasoning: "", note: "Asking another peer of the same version…" });
            chat.live = view; S._toBottom = true; render();
            watchReconnect(view, model);
            continue;
          }
          declined = true;
        }
        // "Try again" asks the same again: this model, and another computer when this was asked of one.
        const again = { model, ...(opts.avoid?.length ? { avoid: opts.avoid } : {}), ...(opts.elsewhere ? { elsewhere: true } : {}) };
        chat.errors[id] = { ...explain(e, { secs, model, declined, elsewhere: !!opts.elsewhere }), again };
        return;
      }
    }
  } finally { clearTimeout(slow); }
}
// After the first answer that worked: the tour (once, never at launch), and the offer to share.
export function afterGoodAnswer(id, meta) {
  const watching = S.screen === "chat" && curChat === id;
  if (watching && !S.tour && !store.get("oh_tour_done", false) && !store.get("oh_tour_offered", false)) {
    store.set("oh_tour_offered", true);
    S.tour = 1;
  }
  // An answer from another computer counts towards the app asking a favour (./nudges.js, EARNED).
  if (meta.tier) nudgeGood();
  // A suggestion (./nudges.js): once per chat, under its first answer from another computer.
  if (meta.tier && S.offer && chat.offerAt[id] == null && sessions[id]) {
    const n = nextNudge(nudgeFacts());
    if (n) { chat.offerAt[id] = sessions[id].m.length - 1; chat.offerId[id] = n.id; }
  }
}
/**
 * What the suggestions go by (./nudges.js, `c`): is this computer sharing, is it a powerful one, is it
 * on the public network, is an engine running, is a model on it, "Allow authenticity checks". Facts a
 * screen keeps (what Create can make, the private groups) come from that screen, as UI.facts[name]().
 */
export function nudgeFacts() {
  const set = state?.settings;
  const f = { sharing: sharing().state !== "off", strong: strongComputer(boot.system), pub: !privateDeployment(),
    engine: engines.length > 0, local: engines.some((e) => (e.models || []).length > 0),
    checks: set && typeof set.authenticity_checks === "boolean" ? set.authenticity_checks : set ? false : null };
  for (const [k, g] of Object.entries(UI.facts || {})) { try { f[k] = g(); } catch { f[k] = null; } }
  return f;
}
// Each suggestion's guide, by name, for the guides' runner (shell.js): "nudge:<id>".
for (const n of NUDGES) if (n.flow) (UI.flows ||= {})["nudge:" + n.id] = n.flow;
/** The suggestion under chat `id`, while it still fits (sharing may have started since); null for none. */
export function nudgeOf(id) {
  const n = S.offer && chat.offerId[id] ? nudgeById(chat.offerId[id]) : null;
  return n && !nudgeState().done.includes(n.id) && n.when(nudgeFacts()) ? n : null;
}
/** Ask the last question of this chat again (what came after it is replaced). */
export function retryLast(opts = {}) {
  if (S.busy) { toast("Wait for the reply, or press Stop"); return; }
  const s = sessions[curChat];
  if (!s || !Array.isArray(s.m)) return;
  let k = s.m.length - 1;
  while (k >= 0 && s.m[k][0] !== "me") k--;
  if (k < 0) return;
  if (!opts.model && !currentModel()) { toast("No model is reachable yet. Try again in a moment."); return; }
  if (k < s.m.length - 1) { s.m.length = k + 1; saveSessions(); }
  doSend("", false, { retry: true, ...opts });
}

// ── the answer style, kept per chat ──
// A chat keeps its temperature (the answer style is read from it) as `temp` on the session; a chat
// without one is Balanced, the model's own default. A new chat starts Balanced.
let tempSave = null;
/** Keep the temperature now in use as the current chat's (saved shortly after, so a slider's drag is one write). */
export function keepChatTemp() {
  const s = curChat && sessions[curChat]; if (!s) return;
  const t = S.inf.temp == null || !Number.isFinite(+S.inf.temp) ? null : +S.inf.temp;
  if ((s.temp ?? null) === t) return;
  if (t == null) delete s.temp; else s.temp = t;
  clearTimeout(tempSave);
  tempSave = setTimeout(saveSessions, 400);
}
/** Use chat `id`'s temperature (Balanced when it has none). */
function useChatTemp(id) {
  const t = sessions[id]?.temp;
  S.inf.temp = typeof t === "number" && Number.isFinite(t) ? t : null;
  S.inf.preset = "";
}

// ── as the network comes and goes ──
on("live", () => {
  // A chosen model that left the network: back to Best available (as the old picker did).
  const cur = currentModel();
  if (cur !== S.model) { S.model = cur || AUTO_MODEL; S.mode = modeOf(S.model); }
  // A question kept while no model was reachable: send it now that one is.
  if (S.queued && !S.busy && cur) {
    const text = S.queued, into = chat.queuedChat && sessions[chat.queuedChat] ? chat.queuedChat : null;
    S.queued = null; chat.queuedChat = null;
    if (into) setCurChat(into);
    doSend(text, !into, { quiet: S.screen !== "home" && S.screen !== "chat" });
  }
});

// ── export a chat (to a file chosen in the system's Save dialog) ──
/** A question's text as typed (attached files are named, not included) and the files' names. */
function questionParts(x) {
  const files = Array.isArray(x[4]) ? x[4].map(String) : [];
  let text = typeof x[1] === "string" ? x[1] : String(x[1] ?? "");
  if (files.length) { const marker = text.lastIndexOf("\n\n"); text = x[5] ?? (marker >= 0 ? text.slice(marker + 2) : text); }
  return { text: String(text), files };
}
/**
 * Chat `id` as a file's text: Markdown (title, date, each turn with who said it, the model's name
 * for answers) or JSON. Attached files are named, never included. `now` is the export's time.
 */
export function chatExport(id, format, now = new Date()) {
  const s = sessions[id]; if (!s) return "";
  const msgs = (Array.isArray(s.m) ? s.m : []).filter(Array.isArray);
  const when = now.toLocaleString(undefined, { dateStyle: "long", timeStyle: "short" });
  if (format === "json") {
    return JSON.stringify({
      format: "openhydra-chat", version: 1, title: s.t || "Chat", exported_at: now.toISOString(),
      messages: msgs.map((x) => {
        if (x[0] === "me") { const q = questionParts(x); return q.files.length ? { role: "user", text: q.text, files: q.files } : { role: "user", text: q.text }; }
        const m = x[2] && typeof x[2] === "object" ? x[2] : {};
        const out = { role: "assistant", model: m.model ? displayModelName(m.model) : null, text: typeof x[1] === "string" ? x[1] : "" };
        if (m.at && m.at !== "—") out.at = m.at;
        if (m.stopped) out.stopped = m.stopped === true ? "stopped" : String(m.stopped);
        return out;
      }),
    }, null, 2) + "\n";
  }
  const out = [`# ${s.t || "Chat"}`, "", `Exported from OpenHydra on ${when}.`];
  for (const x of msgs) {
    if (x[0] === "me") {
      const q = questionParts(x);
      out.push("", "### You", "", q.text);
      if (q.files.length) out.push("", `Files sent with it (not included here): ${q.files.join(", ")}`);
    } else {
      const m = x[2] && typeof x[2] === "object" ? x[2] : {};
      out.push("", `### ${m.model ? displayModelName(m.model) : "Answer"}${m.at && m.at !== "—" ? ` (${m.at})` : ""}`, "", typeof x[1] === "string" && x[1].trim() ? x[1] : "(no text)");
      if (m.stopped) out.push("", "(The reply stopped early. What arrived is above.)");
    }
  }
  return out.join("\n") + "\n";
}
/** Export chat `id`: the Save dialog first; nothing is written without it, and Cancel says nothing. */
export async function exportChat(id, format = "md") {
  const s = sessions[id]; if (!s) return;
  let path;
  try { path = await call("export_chat", { text: chatExport(id, format), fileName: s.t || "Chat", format }); }
  catch (e) { failToast("Couldn't export the chat", e); return; }
  if (!path) return;
  toast(`Chat saved to ${path}`, { act: "revealPath", arg: path, actLabel: "Show", ms: 10000 });
}

// ── actions the shell and the other screens call by name ──
Object.assign(UI.acts, {
  newChat: () => { setDraft(""); chat.attachments = []; S.inf.temp = null; S.inf.preset = ""; go("home"); },
  openChat: (id, e) => {
    if (e?.target?.closest?.("#ren")) return false;   // a click in the rename field isn't a click on the row
    if (!sessions[id]) return;
    setCurChat(id); useChatTemp(id); S.modal = null; go("chat"); S._toBottom = true;
    // A chat held to this computer shows the model it goes on with.
    const held = heldHere(id); if (held) { S.model = held; S.mode = modeOf(held); }
  },
  exportChat: (a) => { const i = String(a).indexOf("|"); return exportChat(a.slice(i + 1), a.slice(0, i) === "json" ? "json" : "md"); },
  renameChat: (id) => { if (sessions[id]) { S.renaming = id; S._focus = true; } },
  renameDone: (value) => {
    const id = S.renaming; if (!id) return;
    S.renaming = null;
    const t = String(value ?? "").trim();
    if (sessions[id] && t) { sessions[id].t = t.slice(0, 80); saveSessions(); }
  },
  deleteChat: async (id) => {
    const s = sessions[id]; if (!s) return;
    if (!(await confirmAsk({ title: `Delete "${s.t}"?`, body: "The conversation is removed from this device. This can't be undone.", yes: "Delete", danger: true }))) return;
    if (chat.live?.chat === id && chat.stream) call("chat_stop", { streamId: chat.stream }).catch(() => {});
    delete sessions[id]; delete chat.errors[id]; delete chat.offerAt[id]; delete chat.offerId[id];
    setSessionOrder(sessionOrder.filter((x) => x !== id));
    if (chat.queuedChat === id) chat.queuedChat = null;
    saveSessions();
    if (curChat === id) { setCurChat(null); if (S.screen === "chat") go("home"); }
  },
  /** Open a new chat with this model. */
  useModel: (id) => {
    chat.hereNext = null;
    S.modal = null; setDraft(""); go("home");
    // A peer's model named like Best available could only be there to pass for it: never chosen.
    if (id !== AUTO_MODEL && looksLikeAuto(id)) { S.model = AUTO_MODEL; S.mode = "chat"; toast("That model can't be chosen. Using Best available."); return; }
    wanted = id !== AUTO_MODEL && !netModels().includes(id) ? { id, until: Date.now() + 20000 } : null;
    S.model = id; S.mode = modeOf(id);
    toast(id === AUTO_MODEL ? "Chatting with Best available" : `Chatting with ${displayModelName(id)}`);
  },
  /** Discover's Chat, once `chat_here` answered `ready`: a new chat with this computer's model, held here. */
  useModelHere: (id) => {
    UI.acts.useModel(id);
    if (S.model === id) chat.hereNext = id;
  },
  /** On `not_here`: the person chooses another computer for this conversation. */
  // The model the chat was held to, by name, never another; and never this computer (its own
  // provider is left out, as "Try on another computer" leaves out the one that answered).
  askElsewhere: () => {
    const held = heldHere() || chat.errors[curChat]?.again?.model;
    chat.hereNext = null;
    if (!held) return;
    const me = state?.provider?.status?.peer_id;
    retryLast({ model: held, elsewhere: true, ...(me ? { avoid: [me] } : {}) });
  },
  sendText: (text) => { submit(text ?? S.draft); },
  send: () => { submit(S.draft); },
  stop: () => {
    if (!chat.stream || S.stopping) return false;
    S.stopping = true;
    call("chat_stop", { streamId: chat.stream }).catch(() => {});
  },
  // An error's Try again: the same question to the same model, the same way (another computer when it
  // was asked of one). Elsewhere, the chat's model as the picker shows it.
  retrySame: () => { const a = chat.errors[curChat]?.again; retryLast(a ? { ...a } : {}); },
  /** Ask the last question again with this model (from Best available's "no computer yet"). */
  retryWith: (id) => {
    if (!netModels().includes(id)) { toast(`${displayModelName(id)} isn't reachable right now.`); return; }
    leaveHere(); S.model = id; S.mode = modeOf(id); retryLast();
  },
  retryBest: () => { leaveHere(); S.model = AUTO_MODEL; S.mode = "chat"; retryLast(); },
  fallbackYes: () => answerFallback(true),
  fallbackNo: () => answerFallback(false),
  // "Not now" puts that suggestion away; three in a row put them all away.
  offerNo: () => { const n = nudgeOf(curChat); if (n && nudgeNo(n.id)) S.offer = false; },
  // Its button: its short guide (never over a dialog nor during the tour: then nothing happens and it
  // stays), or its one action; either way it is put away.
  offerDo: async () => {
    const n = nudgeOf(curChat); if (!n) return false;
    if (n.flow) {
      if (!UI.startFlow || !UI.startFlow("nudge:" + n.id)) { toast("Close what is open first, then try again."); return; }
      nudgeDone(n.id);
      return;
    }
    nudgeDone(n.id);
    if (n.act === "open") {
      if (!/^https:\/\//.test(n.arg || "")) return;
      try { await call("open_external", { url: n.arg }); toast(n.done || "Opened in your browser."); } catch (e) { failToast("Couldn't open the link", e); }
      return;
    }
    return run(n.act, n.arg);
  },
  // Settings › Help and about: what was put away comes back.
  nudgesAgain: () => { nudgesAgain(); S.offer = true; toast("Suggestions will show again under answers from other peers."); },
});

// The chat's model picker and its kinds (s-chat.js) are the person choosing a model: the chat isn't
// held here any more. Wrapped once, after every screen has added its actions.
(UI.boot ||= []).push(() => {
  for (const a of ["pickModel", "setMode"]) {
    const f = UI.acts[a];
    if (typeof f !== "function" || f.leavesHere) continue;
    const w = (...x) => { leaveHere(); return f(...x); };
    w.leavesHere = true;
    UI.acts[a] = w;
  }
});
