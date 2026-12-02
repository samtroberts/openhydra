// Shared UI chrome: transient toast + popover menu (wireframe verbatim). Module-local ephemeral
// state (the toast element/timer, the currently-open menu anchor); no app state.
import { $, $$ } from "./dom";
import { html, setHTML } from "./html";
import { nextQuery, matches } from "./menufilter.js";

let toastEl, toastT;
// `ms`: how long it stays. A click puts it away sooner.
export function toast(m, ms = 1600) { if (!toastEl) { toastEl = document.createElement("div"); toastEl.className = "toast"; toastEl.onclick = () => { clearTimeout(toastT); toastEl.classList.remove("show"); }; document.body.appendChild(toastEl); } toastEl.textContent = m; toastEl.classList.add("show"); clearTimeout(toastT); toastT = setTimeout(() => toastEl.classList.remove("show"), ms); }
// An error stays long enough to read: 6 s, longer for a long one (up to 15 s). At 1.6 s a config
// parse error was gone before it could be read (26 Nov).
export function errorToast(m) { toast(m, Math.min(15000, Math.max(6000, m.length * 70))); }

let menuFor = null;
// Keyboard for an open menu: ↑/↓ move, Enter picks, Escape closes.
document.addEventListener("keydown", (e) => {
  const m = document.querySelector(".menu"); if (!m) return;
  // While typing, only Escape reaches the menu (Enter sends the message, arrows move the caret).
  const a = document.activeElement, typing = a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName));
  if (typing && e.key !== "Escape") return;
  if (e.key === "Escape") { e.preventDefault(); closeMenus(); return; }
  // A filterable menu (⌘K): typing narrows it; the first match is ready for Enter.
  if (m.dataset.filter) {
    const q = nextQuery(m.dataset.q || "", e);
    if (q !== null) {
      e.preventDefault();
      m.dataset.q = q;
      const qline = m.querySelector(".mq"); if (qline) qline.textContent = q ? "Filter: " + q : "Type to filter";
      const all = [...m.querySelectorAll(".mi")];
      all.forEach((x) => { x.style.display = matches(x.textContent, q) ? "" : "none"; x.classList.remove("kb"); });
      const first = all.find((x) => x.style.display !== "none"); if (first) first.classList.add("kb");
      return;
    }
  }
  const items = [...m.querySelectorAll(".mi")].filter((x) => x.style.display !== "none"); if (!items.length) return;
  let i = items.findIndex((x) => x.classList.contains("kb"));
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    i = e.key === "ArrowDown" ? (i + 1) % items.length : (i <= 0 ? items.length - 1 : i - 1);
    items.forEach((x, k) => x.classList.toggle("kb", k === i));
    items[i].scrollIntoView({ block: "nearest" });
  } else if (e.key === "Enter" && i >= 0) { e.preventDefault(); items[i].click(); }
});
// A command the user declined in its native confirmation dialog rejects with "Cancelled": not an
// error to report. failToast reports anything else as "<what>: <error>".
export const isCancelled = (e) => String(e) === "Cancelled";
export function failToast(what, e) { if (!isCancelled(e)) errorToast(`${what}: ${e}`); }
export function closeMenus() { $$(".menu").forEach((m) => m.remove()); menuFor = null; }
export function menu(anchor, items, opts = {}) {
  if (menuFor === anchor) { closeMenus(); return; }
  closeMenus(); menuFor = anchor;
  const m = document.createElement("div"); m.className = "menu";
  if (opts.filter) { m.dataset.filter = "1"; const q = document.createElement("div"); q.className = "mq"; q.textContent = "Type to filter"; m.appendChild(q); }
  items.forEach((it) => { if (it.sep) { const s = document.createElement("div"); s.className = "msep"; m.appendChild(s); return; } const mi = document.createElement("div"); mi.className = "mi"; setHTML(mi, html`<span class="ck">${it.on ? "✓" : ""}</span>${it.label}`); mi.onclick = (e) => { e.stopPropagation(); closeMenus(); it.fn && it.fn(); }; m.appendChild(mi); });
  document.body.appendChild(m);
  const r = anchor.getBoundingClientRect(); m.style.left = Math.max(8, Math.min(r.left, innerWidth - m.offsetWidth - 10)) + "px"; let t = r.bottom + 5; if (t + m.offsetHeight > innerHeight - 8) t = r.top - m.offsetHeight - 5; m.style.top = Math.max(8, t) + "px";
}

// In-app confirm dialog. window.confirm() does nothing in the Tauri webview, so every "are you sure"
// goes through this. Resolves true (OK) or false (Cancel, backdrop click, Escape).
// `opts.okOnly`: an information box, with OK and no Cancel (round 2: an "OK / Cancel" box for
// something already done read as a question).
export function confirmModal(title, body, okLabel, opts = {}) {
  return new Promise((resolve) => {
    const back = document.createElement("div");
    back.className = "cmodal-back";
    const cancel = opts.okOnly ? "" : html`<button class="btn ghost sm cx">Cancel</button>`;
    setHTML(back, html`<div class="cmodal"><div class="cmodal-h"><b>${title}</b></div>
      <div class="cmodal-b"><div class="cmodal-path" style="white-space:pre-line">${body}</div></div>
      <div class="cmodal-f">${cancel}<button class="btn sm cok">${okLabel || "OK"}</button></div></div>`);
    document.body.appendChild(back);
    // Escape closes this box only: no other handler (a modal beneath, the view's own) sees it.
    const onKey = (e) => { if (e.key === "Escape") { e.stopImmediatePropagation(); e.preventDefault(); done(false); } };
    const done = (v) => { document.removeEventListener("keydown", onKey, true); back.remove(); resolve(v); };
    document.addEventListener("keydown", onKey, true);
    const cx = $(".cx", back);
    if (cx) cx.onclick = () => done(false);
    $(".cok", back).onclick = () => done(true);
    back.onclick = (e) => { if (e.target === back) done(false); };
    // A stray Enter/Space cancels instead of re-triggering the button behind (an info box has only OK).
    (cx || $(".cok", back)).focus();
  });
}
