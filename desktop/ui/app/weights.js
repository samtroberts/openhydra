// "Weights match the published file": a label for the models on this computer (contract
// docs/plans-2026-12-09/weights-match-contract.md). Information only: nothing in the app reads it for
// trust, sorting, routing or cards. The page never asks anyone itself: the backend's three commands
// answer from this computer (its engine, its caches) and, when allowed, look up the publisher in the
// background, then send `weights-check-changed`.
//
//   weightsView(engine, model)   one model's view (Model details, the card maker): asked for once,
//                                again about once a second while a file is read or the publisher is
//                                asked, and again on the event.
//   weightsMarks(pairs)          many models' views from the cache only (Share models, a group's Models).
//   checkNow(engine, model)      "Check now".
//   weightsMark(view)            the short mark for a row: a check, a warning sign, or nothing.
import { html } from "../html.js";
import { call, listen } from "../bridge.js";
import { engines } from "../state.js";
import { publicName } from "../models.js";
import { render, UI } from "./core.js";
import { ic } from "./kit.js";

const key = (engine, model) => engine + "\u0000" + model;
const views = new Map();     // key -> { view, at, busy }
const IN_PROGRESS = new Set(["hashing", "asking"]);
const POLL_MS = 1000, FRESH_MS = 30000;

function ask(engine, model, now = false) {
  const k = key(engine, model);
  const e = views.get(k) || { view: null, at: 0, busy: false };
  if (e.busy) return;
  e.busy = true; views.set(k, e);
  (now ? call("weights_check_now", { engine, model }) : call("weights_check", { engine, model })).then(
    (v) => { if (v && typeof v === "object") e.view = v; },
    () => { /* no answer: keep what was shown */ },
  ).finally(() => {
    e.busy = false; e.at = Date.now(); render();
    // While a file is read or the publisher asked, ask again so the percentage moves.
    if (e.view && IN_PROGRESS.has(e.view.state)) setTimeout(() => { if (views.get(k) === e) { e.at = 0; render(); } }, POLL_MS);
  });
}
/** One model's view, or null while it is first asked for. */
export function weightsView(engine, model) {
  if (!engine || !model) return null;
  const e = views.get(key(engine, model));
  if (!e || (!e.busy && Date.now() - e.at > (e.view && IN_PROGRESS.has(e.view.state) ? POLL_MS - 50 : FRESH_MS))) ask(engine, model);
  return e?.view || null;
}
/** "Check now": the backend asks the publisher (and reads the file) and answers with the first state. */
export function checkNow(engine, model) {
  const e = views.get(key(engine, model));
  if (e) e.busy = false;
  ask(engine, model, true);
}

// ── many at once, from the cache only ──
const marks = new Map();     // key -> view
let marksAt = 0, marksBusy = false, marksWant = "";
/** The views for `pairs` ([engine, model]); read again when the set changes, on the event, or every half minute. */
export function weightsMarks(pairs) {
  const want = pairs.map(([e, m]) => key(e, m)).join("\u0001");
  if (!marksBusy && pairs.length && (want !== marksWant || Date.now() - marksAt > FRESH_MS)) {
    marksBusy = true; marksWant = want;
    call("weights_checks", { models: pairs.slice(0, 256) }).then((list) => {
      if (Array.isArray(list)) for (const v of list) if (v && v.engine != null) marks.set(key(v.engine, v.model), v);
    }, () => {}).finally(() => { marksBusy = false; marksAt = Date.now(); render(); });
  }
  return (engine, model) => marks.get(key(engine, model)) || views.get(key(engine, model))?.view || null;
}
/** The short mark for a list row (contract 3.1): only for a match or a warning. The tick needs the
 * state too (review 11 Dec 2026, finding 12): only a real match ("matches") ever gets it, so a weaker
 * result (by Ollama's record) can't show one even if `mark` says "match". */
export function weightsMark(v) {
  if (!v || !v.mark) return "";
  if (v.mark === "match" && v.state !== "matches") return "";
  return v.mark === "match"
    ? html`<span class="wmark ok" title="Matches the published file">${ic("check", "sm")}</span>`
    : html`<span class="wmark warn" title="${v.label}">${ic("warn", "sm")}</span>`;
}
/** The engine and engine name of this computer's model that goes by `name` on the network, or null. */
export function localOf(name) {
  for (const e of engines || []) for (const m of e.models || []) if (m === name || publicName(m) === name) return [e.label, m];
  return null;
}
/** The tooltip of "Check now": who is asked, and what they learn. */
export const checkNowTip = (v) => (v?.host ? `Asks ${v.host} for the published fingerprint. ${v.host} learns that this computer has this model.` : "Ask where it was published");

/** For tests: forget everything read. */
export function forgetWeights() { views.clear(); marks.clear(); marksAt = 0; marksWant = ""; marksBusy = false; }

// When background work for a model ends, read it again.
listen("weights-check-changed", (p) => {
  const k = key(p?.engine, p?.model);
  const e = views.get(k); if (e) e.at = 0;
  marks.delete(k); marksAt = 0;
  render();
});
UI.acts.weightsNow = (a) => { const i = String(a).indexOf("|"); if (i < 0) return false; checkNow(a.slice(0, i), a.slice(i + 1)); };
