// The app's runtime: one UI-state object, screens that are functions of it, and one delegated
// event path.
//
//   S            what the UI itself remembers (screen, tabs, dialogs, drafts). Live data (the node's
//                status, sharing policy, engines, groups) is read from ../state.js and ./live.js.
//   UI.screens   name -> () => markup for the main area.   UI.modals / drawers / pops likewise,
//                each given its argument.
//   UI.acts      name -> (arg, event, element) => void | false | Promise. Markup names an action as
//                data-act="name" data-arg="…"; one click listener runs it and renders after
//                (and again when a returned promise settles). Return false to skip the render.
//   UI.keys      (event) => true when it handled a key press (the palette's arrows and Enter).
//   UI.sideTabs  screen -> what its sidebar row expands to: { key, tabs, when? } (the screen's own tab
//                list and the S key of its tab) or { list, act, cur } (Private groups' groups).
//   UI.flows     name -> the steps of a short guide on coach cards (shell.js runs it; S.flow).
//   UI.facts     name -> () => a fact a screen keeps, for the suggestions (chats.js › nudgeFacts).
//   data-bind    an input writes its value to S at that path as the user types; data-live also
//                renders on change (selects, ranges), data-filter renders on every keystroke.
//
// Markup is built only with html`` (../html.js). render() repaints a region only when its markup
// changed, so the node's periodic status reads don't disturb a menu, a selection or a field.
import { html, setHTML, markupString } from "../html.js";
import { hidePlanned } from "./flags.js";

export const UI = { screens: {}, modals: {}, drawers: {}, pops: {}, acts: {}, cmd: [], parts: {}, after: [], keys: [], sideTabs: {}, flows: {}, facts: {} };
// The screens, dialogs and popovers that are Planned as a whole. In a build without Planned parts
// (flags.js) they can't be opened: going to such a screen goes Home, and such a dialog or popover
// doesn't open. Each screen module adds its own names.
UI.planned = { screens: new Set(), modals: new Set(), pops: new Set() };
/** Is the screen, dialog or popover `name` (of kind "screens", "modals", "pops") left out of this build? */
export const plannedOut = (kind, name) => hidePlanned() && !!name && UI.planned[kind].has(name);

/** UI state. Screens add their own defaults with defaults(). */
export const S = {
  screen: "home", adv: false, rail: false, theme: "system", os: "mac",
  modal: null, drawer: null, pop: null, confirm: null, toasts: [], tour: 0, flow: null,
};

/** Add default UI state (kept if already set, e.g. restored). */
export function defaults(obj) {
  for (const [k, v] of Object.entries(obj)) if (!(k in S)) S[k] = v;
}

export const get = (path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), S);
export function set(path, v) {
  const ks = path.split(".");
  let o = S;
  for (let i = 0; i < ks.length - 1; i++) { if (o[ks[i]] == null) o[ks[i]] = {}; o = o[ks[i]]; }
  o[ks[ks.length - 1]] = v;
}
/** "true"/"false"/"null"/numbers from a data-arg; anything else stays text. */
export const parse = (v) => (v === "true" ? true : v === "false" ? false : v === "null" ? null : v !== "" && !isNaN(v) ? +v : v);

// ── navigation ──
const hist = []; let hi = -1;
export function go(screen, patch) {
  // Settings isn't a screen: it opens over whatever screen is showing, and closing it leaves you
  // where you were. Everything that used to go to it (the sidebar, ⌘,, links) still calls go("prefs").
  if (screen === "prefs") {
    S.settingsOpen = true; S.pop = null; S.modal = null; S._focus = true;
    if (patch) for (const k in patch) set(k, patch[k]);
    return;
  }
  S.settingsOpen = false;
  if (plannedOut("screens", screen)) { screen = "home"; patch = undefined; }
  S.screen = screen; S.pop = null; S.drawer = null; S.modal = null;
  if (patch) for (const k in patch) set(k, patch[k]);
  S._scrollTop = true;
  if (hist[hi] !== screen) { hist.splice(hi + 1); hist.push(screen); hi = hist.length - 1; }
}
export const canBack = () => hi > 0;
export const canForward = () => hi < hist.length - 1;
function step(d) { const n = hi + d; if (n < 0 || n >= hist.length) return; hi = n; S.screen = hist[hi]; S.pop = S.drawer = S.modal = null; S._scrollTop = true; }

// The control that opened the popover: Escape gives it the focus back. Kept by its action too, as a
// repaint may have replaced the element itself.
let popFrom = null;
/** Open the popover `name` under (or above) `el`. */
export function openPop(name, el, arg, o = {}) {
  const win = document.getElementById("win"); if (!win) return;
  popFrom = { el, act: el.dataset?.act, arg: el.dataset?.arg };
  const r = el.getBoundingClientRect(), w = win.getBoundingClientRect();
  const width = o.w || 300;
  let l = o.right ? r.right - w.left - width : r.left - w.left;
  l = Math.max(8, Math.min(l, w.width - width - 8));
  const t = r.bottom - w.top + 6;
  const up = o.up || t + (o.h || 320) > w.height - 34;
  S.pop = { name, arg, l, t, up, b: w.bottom - r.top + 6, w: width };
}

// ── toasts and the in-app confirm ──
let toastSeq = 0;
/** A short message; `err` ones stay long enough to read (6–15 s by length). */
export function toast(msg, o = {}) {
  const id = ++toastSeq;
  msg = String(msg);
  S.toasts.push({ id, msg, err: !!o.err, act: o.act, arg: o.arg, actLabel: o.actLabel });
  const ms = o.err ? Math.min(15000, Math.max(6000, msg.length * 70)) : o.ms || 2800;
  setTimeout(() => { S.toasts = S.toasts.filter((t) => t.id !== id); render(); }, ms);
  render();
}
export const errorToast = (msg) => toast(msg, { err: true });
/** A command the user declined in its native confirmation rejects with "Cancelled": not an error. */
export const isCancelled = (e) => String(e) === "Cancelled";
export function failToast(what, e) { if (!isCancelled(e)) errorToast(`${what}: ${e}`); }

let confirmDone = null;
/** Ask in the app (window.confirm does nothing in the webview). Resolves true or false. */
export function confirmAsk({ title, body, yes = "OK", no = "Cancel", danger = false }) {
  if (confirmDone) confirmDone(false);
  S.confirm = { title, body, yes, no, danger };
  render();
  return new Promise((res) => { confirmDone = (v) => { confirmDone = null; S.confirm = null; res(v); }; });
}

/**
 * Close the open dialog. One opened as `S.modal = { name, arg, back }` returns to `back` (the
 * dialog it was opened from) instead: on Escape, on its close button and on a click outside it.
 */
export function closeModal() { lastClosed = S.modal; S.modal = (S.modal && S.modal.back) || null; S._focus = !!S.modal; }
// The dialog the person closed last (Escape, its close button, a click outside it): a dialog that
// went away any other way (replaced, or closed by the app) wasn't closed by the person.
let lastClosed = null;
/** Did the person close the dialog `m` themselves? */
export const closedByPerson = (m) => !!m && lastClosed === m;

// ── dialogs the app opens by itself ──
// The app opens some dialogs without a click (a card's computer couldn't answer mid-chat, a result
// that arrives later, the tray's "Share…"). Such a dialog never replaces one the person has open,
// nor an in-app confirmation: it waits and opens when the screen is free. A dialog that says it may
// give way (UI.yields(modal) true: a card that arrived by itself) is replaced, and comes back later.
const byApp = [];
const screenFree = () => !S.confirm && (!S.modal || (UI.yields && UI.yields(S.modal)));
/** Open dialog `m` when nothing the person has open would be replaced. True when opened now. */
export function openByApp(m) {
  if (plannedOut("modals", m?.name)) return false;
  if (screenFree()) { S.modal = m; S.pop = null; S._focus = true; return true; }
  byApp.push(m);
  return false;
}
/** Is dialog `m` (opened by openByApp) still waiting for the screen? */
export const waitingByApp = (m) => byApp.includes(m);
/** Forget a waiting dialog that is no longer needed. */
export function dropByApp(m) { const i = byApp.indexOf(m); if (i >= 0) byApp.splice(i, 1); }
UI.after.push(() => {
  if (!byApp.length || !screenFree()) return;
  S.modal = byApp.shift(); S.pop = null; S._focus = true;
  render();
});

// ── core actions ──
Object.assign(UI.acts, {
  go: (a) => { const [s, ...rest] = a.split("|"); const patch = {}; rest.forEach((kv) => { const i = kv.indexOf("="); patch[kv.slice(0, i)] = parse(kv.slice(i + 1)); }); go(s, patch); },
  back: () => step(-1),
  forward: () => step(1),
  set: (a) => { a.split("|").forEach((kv) => { const i = kv.indexOf("="); set(kv.slice(0, i), parse(kv.slice(i + 1))); }); },
  toggle: (a) => { set(a, !get(a)); },
  inc: (a) => { const [p, d, mn, mx] = a.split(":"); set(p, Math.max(+mn, Math.min(+mx, (+get(p) || 0) + +d))); },
  modal: (a) => { const [n, arg] = (a || "").split("|"); if (plannedOut("modals", n)) return false; S.modal = n ? { name: n, arg } : null; S.pop = null; S._focus = true; },
  drawer: (a) => { const [n, arg] = (a || "").split("|"); S.drawer = n ? { name: n, arg } : null; S.pop = null; },
  close: () => { if (S.confirm) { if (confirmDone) confirmDone(false); } else if (S.modal) closeModal(); else if (S.settingsOpen) S.settingsOpen = false; else if (S.drawer) S.drawer = null; S.pop = null; },
  closeSettings: () => { S.settingsOpen = false; S.pop = null; },
  closeAll: () => { if (confirmDone) confirmDone(false); S.modal = S.drawer = S.pop = null; },
  pop: (a, e, el) => { const [n, arg, w] = a.split("|"); if (plannedOut("pops", n)) return false; if (S.pop && S.pop.name === n && S.pop.arg === arg) { S.pop = null; return; } openPop(n, el, arg, { w: +w || undefined }); S._focus = true; },
  toast: (a) => { toast(a); },
  copy: (a) => { try { navigator.clipboard.writeText(a).catch(() => {}); } catch { /* no clipboard */ } toast("Copied"); },
  confirmYes: () => { if (confirmDone) confirmDone(true); },
  confirmNo: () => { if (confirmDone) confirmDone(false); },
  noop: () => false,
});

// ── keyboard in popup menus and list popovers ──
/** The items of a popover the arrow keys move through: its buttons, minus disabled and Planned ones. */
export function menuItems(pop) {
  return [...pop.querySelectorAll("button, [role=menuitem], [role=option]")]
    .filter((b) => !b.disabled && b.getAttribute("aria-disabled") !== "true" && !b.closest(".planned, [inert]"));
}
/** Where the highlight goes: the index among `n` items from `cur` (-1: none yet) for `key`. */
export function menuMove(n, cur, key) {
  if (!n) return -1;
  if (key === "Home") return 0;
  if (key === "End") return n - 1;
  if (key === "ArrowDown") return cur < 0 ? 0 : (cur + 1) % n;
  if (key === "ArrowUp") return cur < 0 ? n - 1 : (cur - 1 + n) % n;
  return cur;
}
const isText = (el) => !!el && typeof el.matches === "function" && el.matches("input, textarea, select, [contenteditable]");
// Up and Down move the focus through the open popover's items, Home and End jump to the first and
// last; Enter or Space on the focused item chooses it (the button's own click). From a search field
// inside the popover (the model picker's) Down goes to the list and Up from its first item comes
// back. A text field outside the popover keeps its keys, and so does the ⌘K palette (shell.js).
UI.keys.push((e) => {
  if (!S.pop || e.isComposing || e.metaKey || e.ctrlKey || e.altKey) return false;
  if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return false;
  const pop = document.getElementById("win")?.querySelector?.(".pop"); if (!pop) return false;
  const ae = document.activeElement, inPop = !!ae && pop.contains(ae);
  if (isText(ae) && (!inPop || e.key === "Home" || e.key === "End")) return false;
  const items = menuItems(pop); if (!items.length) return false;
  const cur = items.indexOf(ae);
  const field = pop.querySelector("input.inp");
  if (e.key === "ArrowUp" && cur === 0 && field) { field.focus(); return true; }
  const i = menuMove(items.length, cur, e.key);
  if (i >= 0) { items[i].focus(); try { items[i].scrollIntoView({ block: "nearest" }); } catch { /* no layout */ } }
  return true;
});
/** Give the focus back to the control that opened the popover (after Escape closed it). */
function focusPopOpener(win) {
  const f = popFrom; popFrom = null;
  if (!f) return;
  let el = f.el && f.el.isConnected !== false && win.contains(f.el) ? f.el : null;
  if (!el && f.act) el = [...win.querySelectorAll(`[data-act="${f.act}"]`)].find((b) => b.dataset.arg === f.arg) || null;
  if (el) el.focus();
}

// ── the details drawer closes on a click outside it ──
/**
 * Does this click, at `target`, close the open drawer? Yes when it lands outside the drawer, with no
 * popover, dialog, confirmation or Settings open (a click then closes those first, or belongs to
 * them), and not on a toast or the tour's card. The click still does what it was on: an action that
 * opens the same drawer leaves it open.
 */
export function closesDrawer(target) {
  if (!S.drawer || S.pop || S.modal || S.confirm || S.settingsOpen) return false;
  if (!target || typeof target.closest !== "function") return false;
  return !target.closest(".drawer, .pop, .scrim, .toasts, .coach");
}

/** Run an action by name. */
export function run(act, arg, e, el) {
  const f = UI.acts[act];
  if (!f) { console.warn("no action", act); return false; }
  return f(arg, e, el);
}
/** Run an action and repaint (again when a returned promise settles), as a click does. */
export function runAndRender(act, arg, e, el) {
  let r;
  try { r = run(act, arg, e, el); } catch (err) { console.error(err); errorToast(String(err)); }
  if (r && typeof r.then === "function") { r.then(render, (err) => { failToast("That didn't work", err); render(); }); }
  if (r !== false) render();
}

// ── rendering ──
const REGIONS = ["tbar", "side", "main", "drawer", "sbar", "over"];
const last = {};
let queued = false;
// Set while a user's click, key press or typing is being handled: renders asked for then are
// painted once, straight away, when the handler ends (see userTurn), not on the next screen frame.
// macOS gives no frames to a covered or hidden window, so a click there used to take effect with
// nothing redrawn until the window was seen again.
let turn = 0, wanted = false;
/** Repaint what changed: at once after a user's input, else coalesced to the next frame. */
export function render() {
  if (turn) { wanted = true; return; }
  if (queued) return;
  queued = true;
  let done = false;
  const fire = () => { if (done) return; done = true; queued = false; paint(); };
  const raf = globalThis.requestAnimationFrame;
  // A hidden page gets no frames: a timer keeps it up to date for the moment it is seen. A
  // visible one that is covered may get none either, so a slower timer backs the frame up.
  if (!raf || (typeof document !== "undefined" && document.hidden)) { setTimeout(fire, 0); return; }
  raf(fire);
  setTimeout(fire, 250);
}
/** Run a handler for the user's input; whatever it asks to render is painted when it ends. */
function userTurn(f) {
  turn++;
  try { f(); } finally {
    if (--turn === 0 && wanted) { wanted = false; paint(); }
  }
}
/** Paint now (tests, and the first paint). */
export function paint() {
  const win = document.getElementById("win"); if (!win) return;
  win.className = "win" + (S.rail ? " rail" : "") + " os-" + S.os + (S.adv ? " adv" : "");
  const ae = document.activeElement;
  const focus = ae && ae.id ? { id: ae.id, s: safe(() => ae.selectionStart), e: safe(() => ae.selectionEnd) } : null;
  // A popover item with the focus (moved there by the arrow keys) keeps it when the popover is redrawn.
  const popNow = win.querySelector(".pop");
  const popIdx = ae && popNow && !ae.id && popNow.contains(ae) ? menuItems(popNow).indexOf(ae) : -1;
  const scroll = {};
  win.querySelectorAll("[data-scroll]").forEach((el) => { scroll[el.dataset.scroll] = el.scrollTop; });
  let changed = false;
  // Replacing a focused, edited field makes the browser fire "change" (and blur) on it. That is the
  // repaint's doing, not the user's: the change listener ignores events while this is set.
  painting = true;
  try {
  for (const name of REGIONS) {
    const el = document.getElementById("r-" + name); const part = UI.parts[name];
    if (!el || !part) continue;
    if (composing && el.contains(ae)) continue;   // never replace a field mid-composition (IME)
    let m;
    try { m = html`${part()}`; } catch (err) { console.error(`render ${name}:`, err); m = html`<div class="ph"><div class="note bad"><div class="nb">This screen couldn't be drawn. <span class="mono xs">${String(err)}</span></div></div></div>`; }
    const str = markupString(m);
    if (last[name] === str) continue;
    last[name] = str; changed = true;
    setHTML(el, m);
  }
  } finally { painting = false; }
  if (!changed) return;
  win.querySelectorAll("[data-scroll]").forEach((el) => {
    const k = el.dataset.scroll;
    if (el.dataset.bottom != null && S._toBottom) el.scrollTop = el.scrollHeight;
    else if (k === "main" && S._scrollTop) el.scrollTop = 0;
    else if (scroll[k] != null) el.scrollTop = scroll[k];
  });
  S._toBottom = false; S._scrollTop = false;
  if (focus && document.activeElement?.id !== focus.id) {
    const el = document.getElementById(focus.id);
    if (el) { el.focus({ preventScroll: true }); try { if (focus.s != null) el.setSelectionRange(focus.s, focus.e); } catch { /* not a text field */ } }
  }
  // Never scrolled by placing the focus: a dialog opens at its top, heading and close button in view
  // (live test 10 Dec: at 900×500 three dialogs opened scrolled down to a focused footer button).
  if (S._focus) { const af = win.querySelector("[data-autofocus]"); if (af) { af.focus({ preventScroll: true }); S._focus = false; } }
  if (popIdx >= 0) { const p = win.querySelector(".pop"), it = p && menuItems(p)[popIdx]; if (it && document.activeElement !== it) it.focus(); }
  if (S._popBack) { S._popBack = false; if (!S.pop) focusPopOpener(win); }
  for (const f of UI.after) { try { f(win); } catch (err) { console.error(err); } }
}
const safe = (f) => { try { return f(); } catch { return null; } };
/** Forget a region's last markup, so the next render repaints it (after changing its DOM by hand). */
export function invalidate(name) { delete last[name]; }

// ── events ──
let composing = false;
let painting = false;
export function wireEvents(doc = document) {
  doc.addEventListener("compositionstart", () => { composing = true; });
  doc.addEventListener("compositionend", () => { composing = false; });
  doc.addEventListener("click", (e) => userTurn(() => {
    // Outside the details drawer: it closes, and the click goes on to do what it was on.
    if (closesDrawer(e.target)) { S.drawer = null; render(); }
    const el = e.target.closest("[data-act]");
    if (!el) { if (S.pop && !e.target.closest(".pop")) { S.pop = null; render(); } return; }
    // Not built yet: shown, never run (the markup is inert too).
    if (el.closest(".planned")) return;
    if (el.disabled || el.getAttribute("aria-disabled") === "true") return;
    if (el.classList.contains("scrim") && e.target !== el) return;
    const act = el.dataset.act;
    if (S.pop && act !== "pop" && !el.closest(".pop")) S.pop = null;
    const keepPop = el.closest(".pop") && el.dataset.keep != null;
    const inPop = !!el.closest(".pop");
    runAndRenderFrom(act, el, e);
    if (inPop && !keepPop && act !== "pop") { S.pop = null; render(); }
  }));
  doc.addEventListener("input", (e) => userTurn(() => {
    const el = e.target; const d = el.dataset;
    if (!d || !d.bind || el.closest(".planned")) return;
    set(d.bind, el.type === "checkbox" ? el.checked : el.type === "range" || el.type === "number" ? +el.value : el.value);
    if (d.live != null && (el.tagName !== "INPUT" || el.type === "range")) render();
    if (d.filter != null) render();
    if (d.input) runAndRender(d.input, el.value, e, el);
  }));
  doc.addEventListener("change", (e) => userTurn(() => {
    const el = e.target; const d = el.dataset;
    if (painting || !d || el.closest(".planned")) return;
    if (d.change) { runAndRender(d.change, el.type === "checkbox" ? String(el.checked) : el.value, e, el); return; }
    if (d.bind && d.live != null && el.tagName === "INPUT" && el.type !== "range") render();
  }));
  doc.addEventListener("keydown", (e) => userTurn(() => {
    const mod = e.metaKey || e.ctrlKey;
    // The palette opens empty, with its first result highlighted.
    if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); if (S.modal && S.modal.name === "palette") S.modal = null; else { S.palq = ""; S.palSel = 0; S.modal = { name: "palette" }; } S._focus = true; render(); return; }
    if (mod && e.key === ",") { e.preventDefault(); if (S.settingsOpen) S.settingsOpen = false; else go("prefs"); render(); return; }
    if (mod && e.key.toLowerCase() === "n" && UI.acts.newChat) { e.preventDefault(); runAndRender("newChat"); return; }
    for (const f of UI.keys) { let done = false; try { done = f(e); } catch (err) { console.error(err); } if (done) { e.preventDefault(); render(); return; } }
    if (e.key === "Escape" && (S.modal || S.pop || S.drawer || S.confirm || S.tour || S.flow || S.settingsOpen)) {
      if (S.pop) { S.pop = null; S._popBack = true; } else if (S.confirm) { if (confirmDone) confirmDone(false); } else if (S.modal) closeModal(); else if (S.settingsOpen) S.settingsOpen = false; else if (S.drawer) S.drawer = null; else if (S.tour) S.tour = 0; else S.flow = null;
      render(); return;
    }
    const t = e.target;
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && t.matches && t.matches("[data-enter]")) { e.preventDefault(); runAndRender(t.dataset.enter, t.value, e, t); }
  }));
}
function runAndRenderFrom(act, el, e) { runAndRender(act, el.dataset.arg, e, el); }
