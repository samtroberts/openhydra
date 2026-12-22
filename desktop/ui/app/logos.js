// Company logos beside model names and on coding tools. A model's mark (kit.js's mlogo) carries the
// model's name; a coding tool's mark (s-connect.js's toolMark) carries the tool's kind. After each
// paint this module asks the backend which company each new name belongs to and for that company's
// logo, then paints it over the mark. A model maker's logo is fetched by the backend once, from
// Hugging Face, and kept on this computer, only while the "Model logos" setting is on and never in a
// private deployment. A coding tool's logo ships inside the app (a small WebP): it is always there,
// whatever that setting says, and nothing is fetched for it. A model or tool with no known company,
// or no logo, keeps its two-letter mark.
//
// A model's logo can follow its source link (settings-network contract, "Added (third round, L5b)"):
// this computer's own link for its own models (asked by plain name; the backend finds it), a card's
// `source` for a card's model (the mark carries data-link and data-origin="card"), and the gateway's
// pick (get_state.model_sources) for a model only other computers share. An answer is kept by
// `name + "\u0000" + source` when a source was sent, so two cards for one name can differ. A logo is
// never trust: it only names who made or packaged a model, and the tooltip says on whose word.
//
// The picture is set on the element itself, between paints (never written into markup), and only
// if it is a data: URL of a bitmap image kind (never an SVG). It is drawn as a CSS background image.
// An organisation with no picture shown ("initials") gets its own two letters, set as text.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { on } from "../bus.js";
import { state } from "../state.js";
import { UI, render, toast, errorToast } from "./core.js";
import { localOf } from "./weights.js";

const SAFE = /^data:image\/(png|jpeg|webp|gif);base64,[A-Za-z0-9+/=]+$/;
// The tools' logos that ship with the app are WebP: the same bitmap kinds as a model's.
const SAFE_TOOL = SAFE;
// One source per kind of mark, by the attribute it carries. `queue`: key → what to ask.
function source(attr, safe) {
  return { attr, safe, sel: `.mlogo[data-${attr}]`, known: new Map(), queue: new Map(), timer: null, asking: false };
}
const MODELS = source("m", SAFE);      // mark key → answer | null
const TOOLS = source("tool", SAFE_TOOL);      // tool kind → { company, logo } | null
// An engine's mark (Discover, the Engines screen): its logo ships inside the app like a tool's, asked
// for as `engine:<id>`. The mark keeps its own tooltip (what the engine is to this computer).
const ENGINES = source("eng", SAFE_TOOL);     // "engine:<id>" → { company, logo } | null
ENGINES.plain = true;
const SOURCES = [MODELS, TOOLS, ENGINES];
const own = (o, k) => !!o && Object.prototype.hasOwnProperty.call(o, k);

/**
 * What to ask about a model's mark: `{ key, ask, reply }`. `key` keeps the answer on the page,
 * `ask` is sent (a plain name, or `{ name, source?, origin? }`) and `reply` is the key the backend
 * answers under (the name, or `name + "\u0000" + source`). A model this computer has is asked by
 * plain name (the backend knows its own link). A model only other computers share is asked with the
 * gateway's pick (get_state.model_sources), unless the mark states its own source (a card's).
 */
export function logoAsk(name, src = "", origin = "") {
  if (!src && !origin && !localOf(name)) {
    const st = own(state?.model_sources, name) ? state.model_sources[name] : null;
    if (st && st.basis !== "own" && st.basis !== "none") { origin = st.basis === "card" ? "card" : "network"; src = st.disagree ? "" : st.link || ""; }
  }
  // "discover" (Models › Discover's rows) is the page's own word: the backend hears only the link,
  // which it treats as stated elsewhere (its rules and budgets for those apply).
  if (src) return { key: name + "\u0000" + src, reply: name + "\u0000" + src, ask: { name, source: src, ...(origin && origin !== "discover" ? { origin } : {}) } };
  if (origin) return { key: name + "\u0001" + origin, reply: name, ask: { name, origin } };
  return { key: name, reply: name, ask: name };
}
const askOfEl = (src, el) => (src === ENGINES ? (el.dataset.eng ? { key: "engine:" + el.dataset.eng, reply: "engine:" + el.dataset.eng, ask: "engine:" + el.dataset.eng } : null) : src === TOOLS ? (el.dataset.tool ? { key: el.dataset.tool, reply: el.dataset.tool, ask: el.dataset.tool } : null) : el.dataset.m ? logoAsk(el.dataset.m, el.dataset.link || "", el.dataset.origin || "") : null);
/** Two letters of an organisation's name ("bartowski" → "Ba"). */
export const orgLetters = (org) => { const a = String(org || "").replace(/[^A-Za-z0-9]/g, ""); return a ? a[0].toUpperCase() + (a[1] || "") : "?"; };

// A logo picture is loaded in the background before it is drawn: the mark keeps its letters until the
// picture has loaded, so a slow or broken picture never leaves an empty box. `loaded`: pictures that
// loaded once (drawn at once after that); `loading`: one load per picture, its marks waiting on it.
const loaded = new Set();
const loading = new Map();   // picture → Set of [mark, sig]
function paint(el, url) {
  el.style.backgroundImage = `url("${url}")`;
  el.classList.add("img");
  el.dataset.on = "1";
}
function showPicture(el, url, sig) {
  const Img = globalThis.Image;
  if (loaded.has(url) || typeof Img !== "function") { paint(el, url); return; }
  const waiting = loading.get(url);
  if (waiting) { waiting.add([el, sig]); return; }
  const marks = new Set([[el, sig]]);
  loading.set(url, marks);
  const img = new Img();
  img.onload = () => {
    loading.delete(url);
    loaded.add(url);
    // Only a mark that still wants this answer (not cleared or repainted since).
    for (const [m, s] of marks) if (m.dataset.sig === s) paint(m, url);
  };
  img.onerror = () => { loading.delete(url); };
  img.src = url;
}
function clearMark(el, keepTitle = false) {
  el.style.backgroundImage = ""; el.classList.remove("img"); delete el.dataset.on; delete el.dataset.sig; if (!keepTitle) el.removeAttribute("title");
  if (el.dataset.ini0 != null) { el.textContent = el.dataset.ini0; delete el.dataset.ini0; }
}
function applyOne(src, root) {
  for (const el of root.querySelectorAll(src.sel)) {
    const a = askOfEl(src, el);
    if (!a) continue;
    const k = src.known.get(a.key);
    if (k === undefined) { src.queue.set(a.key, a); continue; }
    // An answer asked again can change (a model's own link found later, a pick that moved): repaint.
    const sig = k ? `${k.org || k.company}|${k.logo || ""}|${k.basis || ""}|${k.stated ? 1 : 0}|${k.from_link ? 1 : 0}` : "";
    if (el.dataset.sig != null && el.dataset.sig !== sig) clearMark(el, src.plain);
    if (!k || el.dataset.sig === sig) continue;
    el.dataset.sig = sig;
    if (!src.plain) el.title = logoTitle(k, el.dataset.link || "", el.dataset.origin || "");
    if (k.basis === "initials") {
      if (el.dataset.ini0 == null) el.dataset.ini0 = el.textContent;
      el.textContent = orgLetters(k.org || k.company);
    } else if (k.logo && src.safe.test(k.logo)) {
      showPicture(el, k.logo, sig);
    }
  }
  if (src.queue.size && !src.timer && !src.asking) src.timer = setTimeout(() => flush(src), 120);
}
function apply(root) {
  if (!root || !root.querySelectorAll) return;
  for (const src of SOURCES) applyOne(src, root);
}
/**
 * The mark's tooltip: the organisation, and on whose word (never "verified"). `src` is the mark's
 * stated link, when it has one (an Ollama namespace isn't on Hugging Face); `origin` the mark's own.
 */
export function logoTitle(k, src = "", origin = "") {
  const org = k.org || k.company;
  const where = /^ollama:/.test(src) ? "on Ollama" : "on Hugging Face";
  if (k.basis === "family") return `${org} (from the model's name)`;
  // A Discover row: the repository the search listed, not something a peer states.
  if (origin === "discover" && (k.basis === "source" || k.basis === "initials")) return `${org} on Hugging Face`;
  if (k.basis === "initials") return k.stated ? `${org} ${where} (stated by its peer)` : `${org} ${where}`;
  if (k.basis === "source") return k.stated ? `${org} ${where}, as its peer states` : `${org} ${where}, from this device's files`;
  // The first version's answer: company and logo only.
  return k.from_link ? `${org} on Hugging Face, from this device's files` : org;
}
// The backend finds the links of at most this many new local models a call; the rest are answered
// from the family list until asked again. Those are asked again once (never in a loop).
export const LINKS_PER_CALL = 32;
const reasked = new Set();
async function flush(src) {
  src.timer = null;
  // One ask per answer key a call (a plain name and a network ask without a source share one):
  // a second one waits for the next call.
  const batch = [], replies = new Set();
  for (const a of src.queue.values()) {
    if (batch.length >= (src === MODELS ? 256 : 32)) break;
    if (replies.has(a.reply)) continue;
    replies.add(a.reply); batch.push(a);
  }
  for (const a of batch) src.queue.delete(a.key);
  if (!batch.length) return;
  src.asking = true;
  let got = null;
  try { got = await (src !== MODELS ? call("tool_logos", { kinds: batch.map((a) => a.ask) }) : call("model_logos", { models: batch.map((a) => a.ask) })); } catch { got = null; }
  for (const a of batch) src.known.set(a.key, (got && own(got, a.reply) && got[a.reply]) || null);
  src.asking = false;
  if (src === MODELS) {
    const local = batch.filter((a) => typeof a.ask === "string" && localOf(a.ask));
    if (local.length > LINKS_PER_CALL) {
      const again = local.filter((a) => !src.known.get(a.key)?.from_link && !reasked.has(a.key));
      for (const a of again) { reasked.add(a.key); src.known.delete(a.key); src.queue.set(a.key, a); }
      if (again.length) { await flush(src); return; }
    }
    // Model details and the card viewer offer "Hide this logo" once an answer is in: draw them again.
    render();
  }
  if (src.queue.size && !src.timer) src.timer = setTimeout(() => flush(src), 0);
  if (typeof document !== "undefined") apply(document);
}
/** Forget what was learned (the setting changed), and take the pictures off the page. */
export function resetLogos() {
  for (const src of SOURCES) { src.known.clear(); src.queue.clear(); }
  reasked.clear();
  if (typeof document === "undefined" || !document.querySelectorAll) return;
  for (const el of document.querySelectorAll(".mlogo[data-sig], .mlogo.img")) clearMark(el, el.dataset.eng != null);
  apply(document);
}
/** What is known of a model's logo by plain name (for tests). */
export const logoOf = (model) => MODELS.known.get(model);
/** What is known of the logo of a mark for `name` (with its source and origin, as the mark has them). */
export const logoFor = (name, src = "", origin = "") => MODELS.known.get(logoAsk(name, src, origin).key);
/** What is known of a coding tool's logo (for tests). */
export const toolLogoOf = (kind) => TOOLS.known.get(kind);
async function nowFor(src, root, names) {
  for (const m of names) {
    const a = typeof m === "string" ? (src === TOOLS ? { key: m, reply: m, ask: m } : logoAsk(m)) : logoAsk(m.name, m.source || "", m.origin || "");
    if (!src.known.has(a.key)) src.queue.set(a.key, a);
  }
  if (root && root.querySelectorAll) applyOne(src, root);
  if (src.timer) { clearTimeout(src.timer); src.timer = null; }
  await flush(src);
}
/** Ask now for every model mark on the page (for tests: the timer is skipped). */
export const loadLogosNow = (root, models = []) => nowFor(MODELS, root, models);
/** Ask now for every tool mark on the page (for tests: the timer is skipped). */
export const loadToolLogosNow = (root, kinds = []) => nowFor(TOOLS, root, kinds);

UI.after.push((win) => apply(win || (typeof document !== "undefined" ? document : null)));
on("logos-changed", resetLogos);

// ── "Hide this logo" ──
// Offered where a logo that another computer's link chose is shown in detail (Model details, the
// card viewer). The backend never fetches or shows that organisation's logo again until shown again.
// What is hidden comes from the backend (hidden_logos: lowercase organisation names, sorted), so a
// logo hidden earlier or elsewhere is listed too, for Settings › Privacy's "Show again".
let hidden = [];
let hiddenBusy = false;
/** Read the hidden list again (after a change, and when Settings › Privacy is drawn). */
export async function loadHiddenLogos() {
  if (hiddenBusy) return;
  hiddenBusy = true;
  try { const l = await call("hidden_logos"); if (Array.isArray(l)) hidden = l.filter((o) => typeof o === "string"); } catch { /* keep what was read */ }
  finally { hiddenBusy = false; }
}
(UI.boot ||= []).push(loadHiddenLogos);
let hiddenAt = 0;
/** Read the list again when it was last read over 5 s ago (Settings › Privacy calls it as it draws). */
export function ensureHiddenLogos() {
  if (hiddenBusy || Date.now() - hiddenAt < 5000) return;
  hiddenAt = Date.now();
  loadHiddenLogos().then(() => render());
}
/** The hidden organisations, as the backend lists them. */
export const hiddenLogos = () => hidden;
/** The quiet "Hide this logo" control for a mark whose logo another computer's link chose, or "". */
export function hideLogoControl(name, src = "", origin = "") {
  const k = logoFor(name, src, origin);
  if (!k || !k.stated || (k.basis !== "source" && k.basis !== "initials")) return "";
  const org = k.org || k.company;
  if (!org || hiddenLogos().includes(String(org).toLowerCase())) return "";
  return html`<div class="xs dim row tight nw">Logo: ${logoTitle(k, src)}.<button class="lnk xs" data-act="hideLogo" data-arg="${org}" title="${"Never show " + org + "'s logo on this device"}">Hide this logo</button></div>`;
}
Object.assign(UI.acts, {
  hideLogo: async (org) => {
    if (!org) return false;
    try {
      await call("hide_logo", { org });
      await loadHiddenLogos();
      resetLogos();
      toast(`${org}'s logo is hidden. Two letters are shown instead.`, { act: "unhideLogo", arg: org, actLabel: "Undo" });
    } catch (e) { errorToast(String(e)); }
  },
  unhideLogo: async (org) => {
    if (!org) return false;
    try {
      await call("unhide_logo", { org });
      await loadHiddenLogos();
      resetLogos();
      toast(`${org}'s logo can be shown again.`);
    } catch (e) { errorToast(String(e)); }
  },
});
