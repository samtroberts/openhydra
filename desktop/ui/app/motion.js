// The quiet micro-interactions, applied after each paint: things that just appeared animate in
// once (dialogs, the drawer, popovers, toasts, the signature check), the selected tab's pill slides
// to its new place, and a switch that was just flipped springs. All of it is off when the system
// asks for reduced motion (data-motion="off" on <html>); the rest is plain CSS in app.css.
import { UI } from "./core.js";

let seen = new Set();
let segs = {};
let swClick = null;

const motionOn = () => document.documentElement.dataset.motion === "on";
const swKey = (el) => (el.dataset.act || "") + "|" + (el.dataset.arg || "");

export function wireMotion(doc = document) {
  doc.addEventListener("click", (e) => {
    const el = e.target.closest && e.target.closest(".sw");
    swClick = el ? { k: swKey(el), was: el.getAttribute("aria-checked") === "true" } : null;
  }, true);
  UI.after.push(afterPaint);
}

function afterPaint(win) {
  // Enter animations, once per thing: an element carries data-ek (its identity across paints).
  const now = new Set();
  win.querySelectorAll("[data-ek]").forEach((el) => { const k = el.dataset.ek; now.add(k); if (!seen.has(k)) el.classList.add("enter"); });
  seen = now;
  if (!motionOn()) { segs = {}; swClick = null; return; }
  // The selected segment's pill slides from where it was.
  const next = {};
  win.querySelectorAll(".seg").forEach((seg, idx) => {
    const sel = seg.querySelector('[aria-selected="true"]'); if (!sel || seg.querySelector(".segpill")) return;
    const key = seg.dataset.k || "i" + idx;
    const r = { l: sel.offsetLeft, w: sel.offsetWidth, t: sel.offsetTop, h: sel.offsetHeight }; if (!r.w) return;
    const pill = document.createElement("i"); pill.className = "segpill";
    Object.assign(pill.style, { left: r.l + "px", width: r.w + "px", top: r.t + "px", height: r.h + "px", bottom: "auto" });
    seg.classList.add("haspill"); seg.insertBefore(pill, seg.firstChild);
    const p = segs[key];
    if (p && p.t === r.t && (p.l !== r.l || p.w !== r.w)) {
      try { pill.animate([{ left: p.l + "px", width: p.w + "px" }, { left: r.l + "px", width: r.w + "px" }], { duration: 160, easing: "cubic-bezier(.16,1,.3,1)" }); } catch { /* no Web Animations */ }
    }
    next[key] = r;
  });
  segs = next;
  // The switch that was just clicked springs to its new side.
  if (swClick) {
    const c = swClick; swClick = null;
    win.querySelectorAll(".sw").forEach((el) => {
      if (swKey(el) !== c.k) return;
      const on = el.getAttribute("aria-checked") === "true"; if (on === c.was) return;
      try { el.animate([{ left: c.was ? "16px" : "2px" }, { left: on ? "16px" : "2px" }], { duration: 240, easing: "cubic-bezier(.34,1.56,.64,1)", pseudoElement: "::after" }); } catch { /* no Web Animations */ }
    });
  }
}
