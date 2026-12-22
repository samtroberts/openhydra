// Create: make images, sound and short clips with the media models reachable on the network.
//
// A media model is asked exactly as the chat asks one: one chat request through the local API
// (streamed in the app, so Stop works and a large reply shows how much has arrived), and the
// reply carries the media as a markdown link to an inline `data:` URL. Only inline `data:` media
// is ever drawn (mediaKind in ../text.js): answers come from network providers, and a remote URL
// would load on its own or carry another scheme into the download link.
//
// The network doesn't say what kind of model an id is, so the kind is read from its name (below).
//
// What you make is kept on this computer (owner, 18 Dec 2026), by the backend in the app's own data
// folder: each result is saved when it arrives (`created_save`) while "Keep what I make in Create" is
// on (setting `keep_created`, default on), and the results list shows what is kept, from this run and
// earlier ones, newest first. A picture's bytes are read (`created_read`, the file's raw bytes) as it
// comes into view, a sound's or clip's only when it is played or saved, and drawn from a `blob:` URL
// made here (the app's security policy allows blob: pictures and media), given back when the result
// leaves the screen or is deleted. Nothing is sent anywhere. A save that is refused leaves the result
// on screen, marked as not kept, with the backend's reason.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { state } from "../state.js";
import { netModels, displayModelName } from "../models.js";
import { modelCat } from "../format.js";
import { mediaKind, splitThink, parseFences } from "../text.js";
import { fallbackToSend, shouldOfferFallback, offerText, declinedText, fellBackNote } from "../cardfallback.js";
import { rttSamples, tpsSamples, pushSample } from "../telemetry.js";
import { S, UI, defaults, render, toast, errorToast, failToast, confirmAsk } from "./core.js";
import { ic, seg, sel, fld, note, tech, planned, plannedInline, trust, tierNum, moreLine } from "./kit.js";
import { ensureGateway } from "./live.js";

defaults({ createTab: "image", createPrompt: "", createModel: "", createN: 2, genBusy: false, genPct: 0, genErr: null, createItems: [] });

const KIND = { image: "Image", audio: "Audio", video: "Video" };
const A_KIND = { image: "an image", audio: "any audio", video: "a clip" };
const EXT = { image: "png", video: "mp4", audio: "flac" };

// ── which reachable models make media ──
// Read from the name, as the old chat chose its image mode: the provider record carries no kind.
const VIDEO_RX = /video|(^|[^a-z])wan(?![a-z])|(^|[^a-z])t2v(?![a-z])/i;
const AUDIO_RX = /audio|music|ace[-_ ]?step/i;
const IMAGE_RX = /flux|sdxl|(^|[^a-z])sd($|[^a-z])/i;   // the old chat's image-mode test
const CKPT_RX = /\.(safetensors|ckpt)$/i;                // a ComfyUI checkpoint: served by its text-to-image graph
function kindOf(id) {
  const n = displayModelName(id) || "";
  if (/\.gguf$/i.test(n)) return "";
  if (VIDEO_RX.test(n)) return "video";
  if (AUDIO_RX.test(n)) return "audio";
  return IMAGE_RX.test(n) || CKPT_RX.test(n) || modelCat(n) === "image" ? "image" : "";
}
const mediaModels = (kind) => netModels().filter((m) => kindOf(m) === kind);
// For the suggestions (nudges.js): whether Create has a model of each kind to offer now.
UI.facts.media = () => ({ image: mediaModels("image").length > 0, audio: mediaModels("audio").length > 0, video: mediaModels("video").length > 0 });
/** The model Generate will ask: the one picked if it is still in the list, else the first. */
const chosen = (ms) => (ms.includes(S.createModel) ? S.createModel : ms[0] || "");

// ── results: this run's (S.createItems) and what is kept on this computer ──
let seq = 0;
/** Is "Keep what I make in Create" on (on unless switched off)? */
export const keepOn = () => state?.settings?.keep_created !== false;
// What the backend keeps: { state: "" | "busy" | "ok" | "failed", items (newest first), bytes, folder, why }.
let kept = { state: "", items: [], bytes: 0, folder: "", why: "" };
// A kept result's bytes, by its id: { busy } | { src } | { why } (it couldn't be read). `src` is this
// run's data: URL or a blob: URL made here from what `created_read` gave (in `blobs`).
const srcs = new Map();
const blobs = new Set();
/** Give back a blob: URL made here (a data: URL from this run is left alone). */
function release(id) {
  const src = srcs.get(id)?.src;
  if (src && blobs.has(src)) { blobs.delete(src); URL.revokeObjectURL(src); }
  srcs.delete(id);
}
/** The kind of media `src` holds, as drawn: a data: URL that mediaKind accepts, or a blob: URL made here for a result of that kind. */
const srcKind = (it) => mediaKind(it.src) || (blobs.has(it.src) ? it.kind : "");
/** A kept result's type, as the list says it: one of the kind it was kept as. */
const mimeOk = (k) => typeof k.mime === "string" && new RegExp(`^${k.kind}/[a-z0-9.+-]{1,40}$`).test(k.mime) && !/^image\/svg/.test(k.mime);
const keptIdOk = (id) => typeof id === "string" && /^[A-Za-z0-9_-]{1,64}$/.test(id);
/** Read the list again (when Create is drawn first, and after a change). */
export function loadKept() {
  if (kept.state === "busy") return kept.flight;
  kept = { ...kept, state: "busy" };
  kept.flight = call("created_list").then((r) => {
    const items = (Array.isArray(r?.items) ? r.items : []).filter((x) => x && keptIdOk(x.id) && KIND[x.kind]);
    kept = { state: "ok", items, bytes: Number.isFinite(r?.bytes_total) ? r.bytes_total : items.reduce((a, x) => a + (+x.bytes || 0), 0), folder: typeof r?.folder === "string" ? r.folder : "", why: "" };
    for (const id of [...srcs.keys()]) if (!items.some((x) => x.id === id)) release(id);
  }, (e) => { kept = { ...kept, state: "failed", why: String(e) }; }).finally(render);
  return kept.flight;
}
/** For Settings › Privacy and data: what is kept now. */
export const keptNow = () => ({ state: kept.state, n: kept.items.length, bytes: kept.bytes, folder: kept.folder });
// One kept result's bytes, a few at a time, in the order asked for.
const READ_AT_ONCE = 3;
let reading = 0; const readQueue = [];
/** Ask for a kept result's bytes (once): it is drawn when they arrive. */
export function wantSrc(id) {
  if (!keptIdOk(id) || srcs.has(id) || readQueue.includes(id)) return;
  readQueue.push(id); pumpReads();
}
function pumpReads() {
  while (reading < READ_AT_ONCE && readQueue.length) {
    const id = readQueue.shift(), k = kept.items.find((x) => x.id === id);
    if (!k || srcs.has(id)) continue;
    srcs.set(id, { busy: true }); reading++;
    call("created_read", { id }).then((r) => {
      // The file's raw bytes. Drawn only as the type the list gives, of the kind it was kept as.
      const buf = r instanceof ArrayBuffer ? r : ArrayBuffer.isView(r) ? r : null;
      if (!buf || !buf.byteLength || !mimeOk(k)) { srcs.set(id, { why: "It isn't the kind of file it was kept as." }); return; }
      if (!srcs.has(id) || srcs.get(id).busy !== true) return;   // deleted meanwhile
      const src = URL.createObjectURL(new Blob([buf], { type: k.mime }));
      blobs.add(src);
      srcs.set(id, { src });
    }, (e) => {
      srcs.set(id, { why: String(e) });
      // The backend repairs a broken item and leaves it out: the list follows.
      loadKept();
    }).finally(() => { reading--; pumpReads(); render(); });
  }
}
/** Keep a new result. Refused: the result stays on screen, with why it wasn't kept. */
async function keep(it) {
  if (!keepOn()) return;
  try {
    const r = await call("created_save", { kind: it.kind, dataUrl: it.src, prompt: it.prompt, model: it.model });
    if (!r || !keptIdOk(r.id)) throw new Error("It wasn't kept.");
    it.keptId = r.id; it.keepWhy = "";
    srcs.set(r.id, { src: it.src });
    if (kept.state === "ok" && !kept.items.some((x) => x.id === r.id)) kept = { ...kept, items: [r, ...kept.items], bytes: kept.bytes + (+r.bytes || 0) };
  } catch (e) {
    it.keepWhy = String(e?.message || e) || "It wasn't kept.";
    errorToast(`Not kept on this device: ${it.keepWhy}`);
  }
}
/** The results shown for `kind`, newest first: what is kept, with what this run knows of each, and this run's results that weren't kept. */
function shownItems(kind) {
  const mine = S.createItems.filter((i) => i.kind === kind);
  const byKept = new Map(mine.filter((i) => i.keptId).map((i) => [i.keptId, i]));
  const keptIds = new Set(kept.items.map((x) => x.id));
  const out = kept.items.filter((x) => x.kind === kind).map((x) => {
    const run = byKept.get(x.id) || {}, got = srcs.get(x.id) || {};
    return { ...run, id: "k-" + x.id, kept: x.id, kind: x.kind, prompt: String(x.prompt || ""), model: String(x.model || ""), at_ms: +x.at_ms || 0, bytes: +x.bytes || 0, mime: String(x.mime || ""), src: got.src || run.src || "", why: got.why || "", busy: !!got.busy };
  });
  // This run's results the list doesn't have (not kept, or kept but not listed yet).
  for (const i of mine) if (!i.keptId || !keptIds.has(i.keptId)) out.push({ ...i, kept: i.keptId || "" });
  return out.sort((a, b) => (b.at_ms || 0) - (a.at_ms || 0));
}
const item = (id) => (id && id.startsWith("k-") ? shownItems(kept.items.find((x) => "k-" + x.id === id)?.kind || "image").find((x) => x.id === id) : S.createItems.find((i) => i.id === id));
const EXT_OF = { jpeg: "jpg", "svg+xml": "svg", mpeg: "mp3", "x-wav": "wav", wave: "wav", "x-flac": "flac", quicktime: "mov" };
const extOf = (it) => { const m = /^data:[a-z]+\/([a-z0-9.+-]+)[;,]/i.exec(it.src || "")?.[1]?.toLowerCase() || String(it.mime || "").split("/")[1] || ""; return (it.kind === "video" && m === "mpeg" ? "mpg" : EXT_OF[m] || m.replace(/[^a-z0-9]/g, "")) || EXT[it.kind]; };
const fileName = (it) => (it.label && it.label.trim()) || `openhydra-${it.kind}${it.at_ms ? "-" + new Date(it.at_ms).toISOString().slice(0, 10) : ""}.${extOf(it)}`;
/** When it was made: the time today, the date and time before. */
function madeWords(it) {
  if (!it.at_ms) return it.at || "";
  const d = new Date(it.at_ms), t = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return d.toDateString() === new Date().toDateString() ? t : `${d.toLocaleDateString([], { day: "numeric", month: "short", year: d.getFullYear() === new Date().getFullYear() ? undefined : "numeric" })}, ${t}`;
}

/** The inline media in a reply, in order: [{ kind, src, label }]. Fenced code is left alone. */
function mediaIn(content) {
  const out = [];
  for (const part of parseFences(content)) {
    if (part.code != null) continue;
    // Bounded so a long run of brackets can't make this scan quadratic (data URLs have no "[", "(" or spaces).
    const re = /!?\[([^\]\n]{0,500})\]\(([^)\s[(]+)\)/g; let m;
    while ((m = re.exec(part.prose))) {
      const src = m[2].trim(), kind = mediaKind(src);
      if (kind) out.push({ kind, src, label: m[1] });
    }
  }
  return out;
}

// The media elements are built as elements (their URL is set as a property, after mediaKind has
// checked it) and put into the slots the markup leaves for them after each paint. One element per
// slot is kept, so a repaint moves it instead of decoding the media again. Save as… builds its link
// the same way when pressed.
const nodes = new Map();
// Kept sounds and clips whose Play was pressed: they start once their bytes are here.
const playNow = new Set();
function mediaNode(it) {
  const kind = srcKind(it); if (!kind) return null;
  const el = document.createElement(kind === "image" ? "img" : kind);
  el.src = it.src;
  if (kind === "image") el.alt = it.prompt; else { el.controls = true; el.preload = "metadata"; if (playNow.delete(it.kept)) el.autoplay = true; }
  return el;
}
// A kept picture's bytes are read as its tile comes into view (every slot at once without an observer).
let io = null; const watched = new WeakSet();
function whenSeen(slot, id) {
  if (watched.has(slot)) return;
  watched.add(slot);
  if (typeof IntersectionObserver !== "function") { wantSrc(id); return; }
  io ||= new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) { io.unobserve(e.target); wantSrc(e.target.dataset.crwant); } }, { rootMargin: "300px" });
  io.observe(slot);
}
/** Give back the blob: URLs of results not on screen now: off Create, or of another kind than its tab (the open result excepted). */
function releaseUnseen() {
  const open = S.modal?.name === "createview" ? S.modal.arg : "";
  const tab = KIND[S.createTab] ? S.createTab : "image";
  for (const [id, v] of [...srcs]) {
    if (!v.src || !blobs.has(v.src) || "k-" + id === open) continue;
    const k = kept.items.find((x) => x.id === id);
    if (S.screen !== "create" || !k || k.kind !== tab) release(id);
  }
}
UI.after.push((win) => {
  releaseUnseen();
  win.querySelectorAll("[data-crwant]").forEach((slot) => whenSeen(slot, slot.dataset.crwant));
  const seen = new Set();
  const all = new Map([...shownItems("image"), ...shownItems("audio"), ...shownItems("video")].map((x) => [x.id, x]));
  win.querySelectorAll("[data-crm]").forEach((slot) => {
    const [id, style] = slot.dataset.crm.split(":");
    const it = all.get(id); if (!it || !it.src) return;
    const key = id + ":" + style;
    let n = nodes.get(key);
    if (!n) { n = mediaNode(it); if (!n) return; nodes.set(key, n); }
    seen.add(key);
    if (n.parentNode !== slot) slot.replaceChildren(n);
  });
  for (const k of [...nodes.keys()]) if (!seen.has(k)) nodes.delete(k);
});

// ── one request ──
let gen = null;   // the request in progress: { bytes, media, streamId, stopping, note }
const mb = (n) => (n / (1024 * 1024)).toFixed(1);

/**
 * Ask the model. In the app the reply streams (Stop works, and a large reply reports how much has
 * arrived); the browser preview asks in one go. Resolves to the shape of a non-streamed reply, with
 * `ended` set when it was cut short after something arrived, or to { stopped } when the user stopped it.
 */
async function ask(args, g) {
  const Channel = window.__TAURI__?.core?.Channel;
  if (!Channel) return call("chat_completion", args);
  const streamId = "s" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  let text = "", reasoning = "", done = null, error = null, errorDetails = null, stopped = false, incomplete = false, answering = "";
  // The last event is "end": a large message (an image as a data URL) can arrive after the command
  // itself has returned, so the reply is complete only once "end" is seen.
  let ended; const endSeen = new Promise((r) => (ended = r));
  let tick = 0;
  const ch = new Channel();
  ch.onmessage = (ev) => {
    if (ev.kind === "delta" || ev.kind === "reasoning") {
      if (ev.kind === "delta") { text += ev.text; if (typeof ev.model === "string" && ev.model) answering = ev.model; } else reasoning += ev.text;
      g.bytes = text.length;
      if (!g.media && /\]\(data:(image|video|audio)\//i.test(text.slice(0, 4096))) g.media = true;
      // Repaint the progress line a few times a second, not on every fragment.
      if (!tick) tick = setTimeout(() => { tick = 0; render(); }, 300);
    } else if (ev.kind === "done") done = ev;
    else if (ev.kind === "error") { error = ev.message; errorDetails = ev.details || null; }
    else if (ev.kind === "stopped") stopped = true;
    else if (ev.kind === "incomplete") incomplete = true;
    else if (ev.kind === "end") ended();
  };
  g.streamId = streamId; g.bytes = 0; g.media = false; render();
  try {
    await call("chat_completion_stream", { streamId, model: args.model, messages: args.messages, maxTokens: args.maxTokens, temperature: args.temperature, fallback: args.fallback, onEvent: ch });
    await Promise.race([endSeen, new Promise((r) => setTimeout(r, 30000))]);
  } finally {
    clearTimeout(tick);
    g.streamId = null;
  }
  if (stopped) return { stopped: true };
  // The details (a card's provider that couldn't serve) ride along: String(e) is still the message.
  if (error && !text) throw errorDetails ? Object.assign(new String(error), { details: errorDetails }) : error;
  return {
    choices: [{ message: { content: text, reasoning_content: reasoning || undefined } }],
    usage: done?.usage || {}, openhydra: done?.openhydra || {}, model: done?.model || answering || args.model,
    ended: error ? `ended with an error (${error})` : incomplete ? "ended early" : "",
  };
}

/** A failed request in plain words, with the gateway's own text kept for the advanced details. */
function plainError(e, secs) {
  const raw = String(e), gw = /^gateway (\d{3}) ([a-z_]*): ([\s\S]*)$/.exec(raw);
  const msg = /is verified at A\d/.test(raw) ? "No peer meets your “Only use trusted peers” setting yet. Lower it in Settings (it applies when the local API restarts), or keep using the network so peers build a track record with you."
    : /upstream_overloaded|server_overloaded/.test(raw) ? "The peers sharing this model are all busy. Try again in a moment."
    : /504|timeout|timed out/i.test(raw) ? `The peer answering didn't respond in time (${secs}s). A model that was asleep can be slow the first time. Try again.`
    : gw ? gw[3]   // the gateway's own words (a refusal, a bad request): shown as they are
    : /control character|expected value|invalid|parse|json/i.test(raw) ? "The provider's response couldn't be read. Try again."
    : raw;
  return { msg, raw: msg === raw ? "" : raw };
}

async function generateOne(kind, model, prompt, g) {
  const t0 = Date.now();
  if (!(await ensureGateway())) return;   // it says why itself
  // A media model takes the last user message as its prompt: each request stands alone.
  const messages = [{ role: "user", content: prompt }];
  // A card's model: "ask" unless the user saved a choice, so a person decides before another
  // provider (another machine) gets the prompt.
  let prefs = {};
  try { prefs = await call("card_prefs"); } catch { /* none saved */ }
  let fallback = fallbackToSend(model, prefs);
  for (let tries = 0; ; tries++) {
    try {
      // Max tokens and temperature are left to the backend's and the provider's defaults: this
      // screen has no controls for them (size and steps are set by the provider's workflow).
      const resp = await ask({ model, messages, maxTokens: undefined, temperature: undefined, fallback }, g);
      if (resp?.stopped) { toast("Stopped"); return; }
      const msg = resp?.choices?.[0]?.message || {};
      const answer = splitThink(msg.content || "").answer;
      const found = mediaIn(answer);
      const oh = resp?.openhydra || {};
      pushSample(tpsSamples, oh.engine?.native_tps, "oh_tps");
      pushSample(rttSamples, oh.hops_ms?.network_rtt, "oh_rtt");
      const answered = displayModelName(resp?.model || model);
      if (!found.length) {
        const said = answer.replace(/\s+/g, " ").slice(0, 200);
        S.genErr = resp?.ended
          ? { msg: `The reply ${resp.ended} before ${A_KIND[kind]} arrived. Try again.`, raw: "" }
          : { msg: `${answered} answered without ${A_KIND[kind]}.${said ? ` It said: “${said}${answer.length > 200 ? "…" : ""}”` : ""}`, raw: "" };
        return;
      }
      const fell = fellBackNote(oh.card);
      const at = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }), atMs = Date.now();
      const made = [];
      for (const f of found.reverse()) {
        made.push({
          id: "g" + ++seq, kind: f.kind, src: f.src, label: f.label, prompt, model: resp?.model || model, at, at_ms: atMs,
          where: oh.served_on_text || "", tier: oh.provider_authenticity || null, note: fell,
          billed: resp?.usage?.completion_tokens ?? null, claimed: Number.isFinite(oh.claimed_tokens) ? oh.claimed_tokens : null,
        });
        S.createItems.unshift(made[made.length - 1]);
      }
      // Kept on this computer as they arrive (the screen shows them meanwhile from memory).
      for (const it of made) await keep(it);
      // Show what arrived, whatever kind the model turned out to make.
      const got = S.createItems[0].kind;
      if (S.screen === "create") { S.createTab = got; toast("Done. Added to your results."); }
      else toast("Done. Added to your results.", { act: "go", arg: "create|createTab=" + got, actLabel: "Show" });
      if (resp?.ended) toast(`The reply ${resp.ended} after the media arrived.`);
      if (fell) toast(fell);
      return;
    } catch (e) {
      const secs = Math.round((Date.now() - t0) / 1000);
      // A public card's provider couldn't serve and others of the same version can: ask, once.
      if (tries === 0 && shouldOfferFallback(e?.details)) {
        const q = offerText(displayModelName(model), e.details);
        if (await confirmAsk({ title: q.title, body: html`${q.body.split("\n\n").map((p) => html`<p>${p}</p>`)}`, yes: q.ok })) {
          fallback = "same-version"; g.note = "Asking another provider of the same version…"; render();
          continue;
        }
        S.genErr = { msg: declinedText(displayModelName(model), e.details), raw: "" };
        return;
      }
      // A card's provider that couldn't serve: the gateway's own sentence (written for people).
      S.genErr = e?.details ? { msg: String(e), raw: "" } : plainError(e, secs);
      return;
    }
  }
}

Object.assign(UI.acts, {
  generate: async () => {
    if (S.genBusy) return false;
    const kind = KIND[S.createTab] ? S.createTab : "image";
    const model = chosen(mediaModels(kind)), prompt = (S.createPrompt || "").trim();
    if (!model) return false;
    if (!prompt) { toast("Describe what to make first"); document.getElementById("cr-prompt")?.focus(); return false; }
    const g = { bytes: 0, media: false, streamId: null, stopping: false, note: "" };
    gen = g; S.genBusy = true; S.genErr = null;
    try { await generateOne(kind, model, prompt, g); }
    catch (e) { S.genErr = { msg: String(e), raw: "" }; }
    finally { S.genBusy = false; gen = null; }
  },
  genStop: () => {
    if (!gen?.streamId || gen.stopping) return false;
    gen.stopping = true;
    call("chat_stop", { streamId: gen.streamId }).catch(() => {});
  },
  createCopy: async (id) => {
    const it = item(id); if (!it) return false;
    if (!it.src) { toast("Still loading. Try again in a moment."); if (it.kept) wantSrc(it.kept); return; }
    // The image itself when the clipboard takes it; otherwise (and for sound and clips) its data URL.
    if (it.kind === "image" && window.ClipboardItem) {
      try {
        const blob = await (await fetch(it.src)).blob();
        await navigator.clipboard.write([new ClipboardItem({ [blob.type]: blob })]);
        toast("Copied"); return;
      } catch { /* fall through to text */ }
    }
    try {
      // A kept result is held as a blob: URL, which means nothing elsewhere: its data URL is copied.
      const text = blobs.has(it.src) ? await new Promise(async (res, rej) => { const fr = new FileReader(); fr.onload = () => res(String(fr.result)); fr.onerror = () => rej(fr.error); fr.readAsDataURL(await (await fetch(it.src)).blob()); }) : it.src;
      await navigator.clipboard.writeText(text); toast("Copied as a data URL");
    } catch (e) { errorToast(`Couldn't copy: ${e}`); }
  },
  createPrompt: async (id) => {
    const it = item(id); if (!it) return false;
    try { await navigator.clipboard.writeText(it.prompt); toast("Prompt copied"); } catch (e) { errorToast(`Couldn't copy: ${e}`); }
  },
  // Save as…: the bytes are read first when they aren't here (a sound or clip not played yet).
  createSaveAs: async (id) => {
    let it = item(id); if (!it) return false;
    if (!it.src && it.kept) {
      const k = it.kept;
      if (srcs.get(k)?.why) release(k);
      wantSrc(k);
      for (let i = 0; i < 600 && !srcs.get(k)?.src && !srcs.get(k)?.why; i++) await new Promise((r) => setTimeout(r, 50));
      it = item(id);
    }
    if (!it?.src || !srcKind(it)) { errorToast(`Couldn't save it: ${it?.why || "it couldn't be read."}`); return; }
    const a = document.createElement("a");
    a.href = it.src; a.download = fileName(it);
    a.click?.();
  },
  // A sound or clip: its bytes are read when it is played.
  createLoad: (id) => { const it = item(id); if (!it?.kept || srcs.get(it.kept)?.busy) return false; if (srcs.get(it.kept)?.why) release(it.kept); playNow.add(it.kept); wantSrc(it.kept); },
  createRemove: async (id) => {
    const it = item(id); if (!it) return false;
    const ok = await confirmAsk({ title: "Delete this result?", body: it.kept ? "It is deleted from this device. This can't be undone." : "It wasn't kept on this device, so it is gone once you delete it.", yes: "Delete", danger: true });
    if (!ok) return;
    if (it.kept) {
      try { await call("created_delete", { id: it.kept }); } catch (e) { failToast("Couldn't delete it", e); return; }
      release(it.kept);
      kept = { ...kept, items: kept.items.filter((x) => x.id !== it.kept), bytes: Math.max(0, kept.bytes - (+it.bytes || 0)) };
      loadKept();
    }
    S.createItems = S.createItems.filter((i) => i.id !== id && !(it.kept && i.keptId === it.kept));
    if (S.modal?.name === "createview" && S.modal.arg === id) S.modal = null;
    toast("Deleted");
  },
  createOpenFolder: () => { call("created_open_folder").catch((e) => failToast("Couldn't open the folder", e)); return false; },
  createReload: () => { loadKept(); },
  // Settings › Privacy and data: everything kept goes, after asking.
  createClearAll: async () => {
    if (kept.state !== "ok") await loadKept();
    const n = kept.items.length;
    if (!n) { toast("Nothing is kept"); return; }
    const ok = await confirmAsk({ title: "Delete everything you made?", body: `${n === 1 ? "The 1 result" : `All ${n} results`} kept from Create ${n === 1 ? "is" : "are"} deleted from this device. This can't be undone.`, yes: "Delete all", danger: true });
    if (!ok) return;
    let gone;
    try { gone = await call("created_clear"); } catch (e) { failToast("Couldn't delete them", e); await loadKept(); return; }
    for (const id of [...srcs.keys()]) release(id);
    S.createItems = S.createItems.filter((i) => !i.keptId);
    await loadKept();
    toast(Number.isFinite(gone) ? `Deleted ${gone === 1 ? "1 result" : `${gone} results`}` : "Deleted");
  },
});

// ── the screen ──
const NO_MANY = "Asking for several images at once is planned: currently a provider makes the same image for the same words";
const NO_PCT = "A provider doesn't report how far along it is yet";
const NO_PACK = "The ComfyUI node pack is planned";

const WAITING = "Waiting for the provider. Nothing arrives until it has finished, and a model's first request takes longer while it loads.";
function busyLine() {
  const g = gen || {};
  const now = g.stopping ? "Stopping…"
    : g.note && !g.bytes ? g.note
    : g.media ? `Receiving media… ${mb(g.bytes)} MB.`
    : g.bytes ? "Receiving the reply…"
    : WAITING;
  // The state in view; how a request goes behind More.
  const line = now === WAITING ? "Waiting for the provider." : now;
  const full = `${now === WAITING ? "Nothing arrives until it has finished, and a model's first request takes longer while it loads. " : ""}If the connection drops, it tries for up to a minute to pick up where it left off.`;
  return html`<div class="col tight cr-busy">${plannedInline(html`<div class="prog"><i style="width:54%"></i></div>`, NO_PCT)}<div class="sm sub">${moreLine("create.busy", line, full, "the request in progress")}</div></div>`;
}

// Each result: Copy, Save as…, Copy prompt, Delete (asks first).
const itemActs = (it) => html`<button class="ib sm" data-act="createCopy" data-arg="${it.id}" title="Copy" aria-label="Copy">${ic("copy", "sm")}</button><button class="ib sm" data-act="createSaveAs" data-arg="${it.id}" title="Save as…" aria-label="Save as…">${ic("dl", "sm")}</button><button class="ib sm" data-act="createPrompt" data-arg="${it.id}" title="Copy prompt" aria-label="Copy prompt">${ic("chat", "sm")}</button><button class="ib sm" data-act="createRemove" data-arg="${it.id}" title="Delete" aria-label="Delete">${ic("trash", "sm")}</button>`;
const itemLine = (it) => html`<div class="row tight xs dim cr-line"><span class="cr-cap">${displayModelName(it.model)}</span>${it.where ? html`<span>· ${it.where}</span>` : ""}${it.tier ? trust(tierNum(it.tier), true) : ""}<span>· ${madeWords(it)}</span>${it.note ? html`<span title="Why another provider answered this time">· ${it.note}</span>` : ""}</div>`;
/** Under a result that wasn't kept: why, in the backend's words. */
const notKept = (it) => (it.keepWhy ? html`<div class="xs cr-notkept" role="status">Not kept on this device: ${it.keepWhy}</div>` : "");
/** Where a result's media goes: the element once its bytes are here; before that, for a picture a slot read as it comes into view, for a sound or clip a Play button. */
function slot(it, style) {
  if (it.src) return html`<span class="cr-m" data-crm="${it.id + ":" + style}"></span>`;
  if (it.why) return html`<span class="cr-m cr-gone sm sub" role="status">Couldn't be read: ${it.why}</span>`;
  if (it.kind === "image") return html`<span class="cr-m cr-wait" data-crwant="${it.kept}" aria-hidden="true">${it.busy ? html`<span class="spin"></span>` : ""}</span>`;
  return html`<span class="cr-m"><button class="btn sm out" data-act="createLoad" data-arg="${it.id}" ${it.busy ? html`disabled` : ""}>${it.busy ? html`<span class="spin"></span>Loading…` : html`${ic("play", "sm")}Play`}</button></span>`;
}

function results(k, mine) {
  if (k === "image") return html`<div class="gen">${mine.map((it) => html`<div class="col tight cr-img"><button class="thumb cr-thumb" data-act="modal" data-arg="${"createview|" + it.id}" title="${it.prompt}">${slot(it, "t")}<span class="cr-cap">${it.prompt}</span></button><div class="row nw tight cr-acts"><span class="grow xs dim cr-cap" title="${displayModelName(it.model)}">${displayModelName(it.model)} · ${madeWords(it)}</span>${itemActs(it)}</div>${notKept(it)}</div>`)}</div>`;
  if (k === "audio") return html`<div class="col">${mine.map((it) => html`<div class="panel pad col tight cr-aud"><div class="row nw tight"><span class="grow sm cr-cap" title="${it.prompt}">${it.prompt}</span>${itemActs(it)}</div>${slot(it, "a")}${itemLine(it)}${notKept(it)}</div>`)}</div>`;
  return html`<div class="gen" style="grid-template-columns:repeat(auto-fill,minmax(220px,1fr))">${mine.map((it) => html`<div class="col tight cr-vid">${slot(it, "p")}<div class="row nw tight"><span class="grow sm cr-cap" title="${it.prompt}">${it.prompt}</span>${itemActs(it)}</div>${itemLine(it)}${notKept(it)}</div>`)}</div>`;
}
/** The results' heading: kept on this computer, and where; or why not. */
function keptHead(kl) {
  const on = keepOn();
  const where = on ? html`<span class="sm sub">Kept only on this device, in OpenHydra's own folder.</span><button class="btn sm gh" data-act="createOpenFolder" title="${kept.folder || "Open the folder"}">${ic("folder", "sm")}Open folder</button>`
    : html`<span class="sm sub">Not kept after you quit: “Keep what I make in Create” is off.</span><button class="btn sm gh" data-act="go" data-arg="prefs|prefTab=privacy">Settings</button>`;
  return html`<div class="row cr-head"><h3>Your ${kl} results</h3>${where}</div>`;
}

UI.screens.create = () => {
  const k = KIND[S.createTab] ? S.createTab : "image", kl = KIND[k].toLowerCase();
  const ms = mediaModels(k);
  // The kept results are read when Create is first drawn (and again after a change).
  if (!kept.state) loadKept();
  const mine = shownItems(k);
  const ph = k === "image" ? "A poster for a pottery kiln opening, warm evening light, hand-lettered title" : k === "audio" ? "A calm piano loop, 30 seconds, for a pottery studio" : "Clay spinning on a wheel, slow motion, 4 seconds";
  const err = S.genErr;
  return html`<div class="pg"><div class="ph"><div><h2>Create</h2><p>Make images, sound and short clips with models people share.</p></div><span class="grow"></span>${seg("createTab", [["image", html`${ic("image", "sm")}Image`], ["audio", html`${ic("music", "sm")}Audio`], ["video", html`${ic("video", "sm")}Video`]])}</div>
  <div class="split"><div class="col wide">
    <div class="panel pad col"><textarea class="ta" id="cr-prompt" data-bind="createPrompt" rows="3" placeholder="${ph}" aria-label="What to make">${S.createPrompt || ""}</textarea>
      <div class="row">${ms.length ? sel("createModel", ms.map((id) => [id, displayModelName(id)]), { cls: "auto", label: "Model" }) : html`<span class="sub sm">No ${kl} models online right now.</span>`}
        ${k === "image" ? plannedInline(html`${fld("", seg("createN", [[1, "1"], [2, "2"], [4, "4"]]))}<span class="sub sm">images</span>`, NO_MANY) : ""}<span class="grow"></span>${S.genBusy && gen?.streamId ? html`<button class="btn out" data-act="genStop" ${gen.stopping ? html`disabled` : ""}>${ic("stop")}Stop</button>` : ""}<button class="btn pri" data-act="generate" ${ms.length && !S.genBusy ? "" : html`disabled`}>${S.genBusy ? html`<span class="spin"></span>Generating…` : "Generate"}</button></div>
      ${S.genBusy ? busyLine() : ""}
      ${err ? html`<div class="note bad">${ic("warn")}<div class="nb">${err.msg}${err.raw ? tech(html`<div class="mono xs sub cr-raw">${err.raw}</div>`) : ""}</div><button class="ib sm" data-act="set" data-arg="genErr=null" title="Dismiss">${ic("x", "sm")}</button></div>` : ""}</div>
    ${keptHead(kl)}
    ${kept.state === "failed" ? note("warn", "warn", html`Earlier results couldn't be read. ${kept.why}`, html`<button class="btn sm out" data-act="createReload">Try again</button>`) : ""}
    ${mine.length ? results(k, mine) : kept.state === "busy" && !kept.items.length ? html`<div class="dim sm"><span class="spin"></span> Reading what you made before…</div>` : html`<div class="dim sm">What you make appears here.</div>`}
  </div>
  <div class="col">
    <div class="panel pad col"><h3>About ${kl} models</h3><dl class="kv"><dt>Settings</dt><dd>Size and steps are set by the provider's workflow, not by you.</dd><dt>Cost</dt><dd>Counted in steps, not words. ${k === "video" ? "Video is the most costly thing on the network." : ""}</dd><dt>Trust</dt><dd>No hardware badge exists for media models.</dd><dt>Safety</dt><dd>Providers may refuse requests that break the acceptable use policy.</dd></dl></div>
    ${note("br", "share", html`<b>Have ComfyUI?</b> Share your own workflows; each one becomes a model others can use.`, html`<button class="btn sm out" data-act="go" data-arg="engines">Engines</button>`)}
    ${planned(note("", "plug", html`<b>Use network models inside ComfyUI</b> with the OpenHydra node pack.`, html`<button class="btn sm out">Details</button>`), NO_PACK)}
  </div></div></div>`;
};

// ── one image, large, with copy and download ──
UI.modals.createview = (id) => {
  const it = item(id);
  if (it && !it.src && it.kept && !it.why) wantSrc(it.kept);
  if (!it) return { t: "Result", b: html`<p class="sub">This result is no longer here.</p>`, f: html`<span class="grow"></span><button class="btn out sm" data-act="close">Close</button>` };
  return {
    t: KIND[it.kind], w: "wide",
    b: html`${it.src ? html`<span class="cr-m cr-view" data-crm="${it.id + ":v"}"></span>` : it.why ? html`<p class="sub" role="status">Couldn't be read: ${it.why}</p>` : html`<div class="cr-view"><span class="spin"></span></div>`}<p>${it.prompt}</p>${notKept(it)}
      <dl class="kv"><dt>Model</dt><dd class="mname">${displayModelName(it.model)}</dd>${it.where ? html`<dt>Where</dt><dd>${it.where}</dd>` : ""}${it.tier ? html`<dt>Trust</dt><dd>${trust(tierNum(it.tier))}</dd>` : ""}<dt>Made</dt><dd>${madeWords(it)}</dd>${it.kept ? html`<dt>Kept</dt><dd>On this device</dd>` : ""}
      ${it.note ? html`<dt>Note</dt><dd>${it.note}</dd>` : ""}${tech(it.billed != null ? html`<dt>Billed</dt><dd class="num" title="Media models are counted in steps, not words.">${it.billed}${it.claimed != null ? ` (the provider asked for ${it.claimed}; corrected)` : ""}</dd>` : "")}</dl>`,
    f: html`<button class="btn out sm" data-act="createCopy" data-arg="${it.id}">${ic("copy")}Copy</button><button class="btn out sm" data-act="createSaveAs" data-arg="${it.id}">${ic("dl")}Save as…</button><button class="btn gh sm" data-act="createPrompt" data-arg="${it.id}">Copy prompt</button><span class="grow"></span><button class="btn gh sm" data-act="createRemove" data-arg="${it.id}">${ic("trash")}Delete</button>`,
  };
};
