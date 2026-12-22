// The component kit: small functions that return markup in the app's class vocabulary (app.css).
// Everything is built with html``, so a value from the network (a model name, a peer's label)
// can only ever be text. Controls name their action with data-act / data-arg (see core.js).
import { html } from "../html.js";
import { ic } from "../icons.js";
import { S, UI, get } from "./core.js";
import { displayModelName } from "../models.js";
import { hidePlanned } from "./flags.js";

export { ic };

/** Extra detail, shown when "Show advanced details" is on in Settings. */
export const tech = (m) => (S.adv ? m : "");

// ── not built yet ──
// In a build made with OH_HIDE_PLANNED=1 (flags.js) every helper here draws nothing: it returns
// HIDDEN, an empty piece of markup that the row helpers below (setrow, fld) recognise, so a row whose
// only control is planned goes with it. A tab list drops its planned tabs (liveTabs).
export { hidePlanned };
/** What a planned part is in a build without them: nothing, and recognisably so. */
export const HIDDEN = html``;
/** Is `m` a planned part that this build leaves out? */
export const isHidden = (m) => m === HIDDEN;
/** The tag on anything the app shows but doesn't do yet. */
export const plannedTag = (label = "Planned") => (hidePlanned() ? HIDDEN : html`<span class="st planned" title="Shown so you can see what's coming. It doesn't do anything yet.">${label}</span>`);
/**
 * A part of a screen that isn't built: drawn as designed, dimmed, tagged and inert (it can't be
 * clicked, focused or typed in). Anything inside may use example values; `why` says what is missing.
 */
export function planned(m, why = "") {
  if (hidePlanned()) return HIDDEN;
  return html`<div class="planned" inert aria-disabled="true" title="${why || "Planned: not built yet"}"><span class="ptag">${plannedTag()}</span>${m}</div>`;
}
/** The same for something inline (a button, a chip, a row's control). */
export function plannedInline(m, why = "") {
  if (hidePlanned()) return HIDDEN;
  return html`<span class="planned inl" inert aria-disabled="true" title="${why || "Planned: not built yet"}">${m}${plannedTag()}</span>`;
}
/** A whole screen or tab that isn't built: a line saying so, then the design with example values. */
export function plannedScreen(m, why = "This part of OpenHydra isn't built yet. The values shown are examples.") {
  if (hidePlanned()) return HIDDEN;
  return html`<div class="note info plnote">${ic("info")}<div class="nb"><b>Planned.</b> ${why}</div></div>${planned(m, why)}`;
}
/** `live` in a build without Planned parts, else `full`: for a sentence that names a planned part. */
export const unlessPlanned = (full, live = "") => (hidePlanned() ? live : full);
/**
 * Is tab entry [id, label, planned?, plannedContent?] planned? The third element badges the tab as
 * Planned; the fourth marks a tab that isn't badged but whose whole content is planned (Cards ›
 * Directory, Connect › Your own keys): both leave a build without Planned parts.
 */
export const isPlannedTab = (t) => !!(t && (t[2] || t[3]));
/** A screen's tab list as this build shows it: without its planned tabs when they are hidden. */
export const liveTabs = (list) => (hidePlanned() ? list.filter((t) => !isPlannedTab(t)) : list);
/** Tab `cur` of `list`; in a build without Planned parts, its first live tab when `cur` is planned or unknown. */
export const liveTab = (list, cur) => { if (!hidePlanned()) return cur; const l = liveTabs(list); return l.some((t) => t[0] === cur) ? cur : (l[0] || [cur])[0]; };

// ── small pieces ──
export const pill = (t, cls = "") => html`<span class="pill ${cls}">${t}</span>`;
export const dot = (cls = "") => html`<span class="dot ${cls}"></span>`;
export const kbd = (t) => html`<span class="kbd">${t}</span>`;
export const mod = () => (S.os === "mac" ? "⌘" : "Ctrl");

/** A switch bound to S[path] (flipped by the core "toggle" action). */
export const sw = (path, label = "") => html`<button class="sw" role="switch" aria-checked="${get(path) ? "true" : "false"}" data-act="toggle" data-arg="${path}" ${label ? html`aria-label="${label}"` : ""}></button>`;
/** A switch whose state and action the caller owns (a live setting). */
export const swAct = (on, act, arg = "", label = "", disabled = false) =>
  html`<button class="sw" role="switch" aria-checked="${on ? "true" : "false"}" data-act="${act}" data-arg="${arg}" aria-label="${label}" ${disabled ? html`disabled` : ""}></button>`;
export const chk = (path, label) => html`<button class="chk" role="checkbox" aria-checked="${get(path) ? "true" : "false"}" data-act="toggle" data-arg="${path}"><span class="cb">${get(path) ? ic("check") : ""}</span><span>${label}</span></button>`;
export const chkAct = (on, act, arg, label) => html`<button class="chk" role="checkbox" aria-checked="${on ? "true" : "false"}" data-act="${act}" data-arg="${arg}"><span class="cb">${on ? ic("check") : ""}</span><span>${label}</span></button>`;
/** A large option row (a radio with a title and a line under it). */
export const opt = (path, val, label, sub = "", dis = false) =>
  html`<button class="opt" role="radio" aria-checked="${get(path) === val ? "true" : "false"}" data-act="set" data-arg="${path + "=" + val}" ${dis ? html`disabled` : ""}><span class="rb"></span><span class="ob"><b>${label}</b>${sub ? html`<small>${sub}</small>` : ""}</span></button>`;
export const optAct = (on, act, arg, label, sub = "", dis = false) =>
  html`<button class="opt" role="radio" aria-checked="${on ? "true" : "false"}" data-act="${act}" data-arg="${arg}" ${dis ? html`disabled` : ""}><span class="rb"></span><span class="ob"><b>${label}</b>${sub ? html`<small>${sub}</small>` : ""}</span></button>`;
export const radio = (path, val, label, sub = "") =>
  html`<button class="radio" role="radio" aria-checked="${get(path) === val ? "true" : "false"}" data-act="set" data-arg="${path + "=" + val}"><span class="rb"></span><span>${label}${sub ? html`<small>${sub}</small>` : ""}</span></button>`;
/** A segmented control over S[path]: items are [value, label]. */
export const seg = (path, items) =>
  html`<span class="seg" role="tablist" data-k="${path}">${items.map(([v, l]) => html`<button role="tab" aria-selected="${get(path) === v ? "true" : "false"}" data-act="set" data-arg="${path + "=" + v}">${l}</button>`)}</span>`;
/** The same with the caller's action: items are [value, label]; `cur` is the selected value. */
export const segAct = (key, cur, act, items) =>
  html`<span class="seg" role="tablist" data-k="${key}">${items.map(([v, l]) => html`<button role="tab" aria-selected="${cur === v ? "true" : "false"}" data-act="${act}" data-arg="${v}">${l}</button>`)}</span>`;
/**
 * A screen's tabs as [id, label, planned?]: one list for its tab row and its sidebar sub-items.
 * As tab-row items: a Planned tab gets the Planned tag; `extra` adds markup to a tab by id (a count).
 */
export const tabItems = (list, extra = {}) => liveTabs(list).map(([v, l, p]) => [v, l, p ? plannedTag() : Object.prototype.hasOwnProperty.call(extra, v) ? extra[v] : ""]);
/** A screen's tab row over S[path]: items are [value, label, extraMarkup?]. */
export const tabs = (path, items) =>
  html`<div class="tabs" role="tablist">${items.map(([v, l, extra]) => html`<button role="tab" aria-selected="${get(path) === v ? "true" : "false"}" data-act="set" data-arg="${path + "=" + v}">${l}${extra || ""}</button>`)}</div>`;
export const stepper = (path, min = 0, max = 99, step = 1) =>
  html`<span class="step"><button data-act="inc" data-arg="${[path, -step, min, max].join(":")}" aria-label="Less">−</button><span>${get(path)}</span><button data-act="inc" data-arg="${[path, step, min, max].join(":")}" aria-label="More">+</button></span>`;
/** A select bound to S[path]: items are values or [value, label]. `change` names an action run with the new value. */
export function sel(path, items, { cls = "", change = "", label = "" } = {}) {
  const cur = String(get(path));
  return html`<select class="sel ${cls}" data-bind="${path}" data-live data-change="${change}" ${label ? html`aria-label="${label}"` : ""}>${items.map((i) => {
    const [v, l] = Array.isArray(i) ? i : [i, i];
    return String(v) === cur ? html`<option value="${v}" selected>${l}</option>` : html`<option value="${v}">${l}</option>`;
  })}</select>`;
}
/**
 * A text input bound to S[path]. `enter` names an action run with the value on Enter; `change` on blur.
 * `label`: what a screen reader calls it (else its placeholder; never the internal path).
 */
export function inp(path, ph = "", { cls = "", type = "text", id = "", enter = "", change = "", filter = false, autofocus = false, label = "" } = {}) {
  const name = label || ph;
  return html`<input class="inp ${cls}" type="${type}" id="${id || "i-" + path.replace(/\W/g, "-")}" data-bind="${path}" data-enter="${enter}" data-change="${change}" ${filter ? html`data-filter` : ""} ${autofocus ? html`data-autofocus` : ""} value="${get(path) ?? ""}" placeholder="${ph}" ${name ? html`aria-label="${name}"` : ""} autocomplete="off" spellcheck="false">`;
}
export const fld = (label, ctl, help = "") => isHidden(ctl) ? HIDDEN : html`<div class="fld"><span class="lb">${label}</span>${ctl}${help ? html`<span class="hp">${help}</span>` : ""}</div>`;
// ── the full explanation behind "More" (owner, 18 Dec 2026: one line each, the rest a click away) ──
// Opened in place by a small chevron that a keyboard and a screen reader can use. Which are open is
// kept only while the app runs (never saved). The button has an id, so a repaint keeps its focus.
const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60) || "x";
/** Is the explanation `key` open now? */
export const moreOpen = (key) => !!S.moreOpen && Object.prototype.hasOwnProperty.call(S.moreOpen, key) && S.moreOpen[key] === true;
/**
 * `key`'s "More" button ({ btn }) and the explanation it opens ({ body }, hidden while closed). `name` is what it is about, for a screen reader.
 * `label`: the button's words in place of "More" / "Less" (a note under a list: "About this list"); the chevron still turns.
 * `keep`: inside a pop-up, the click leaves the pop-up open (`data-keep`, core.js), so it can open in place.
 */
export function more(key, name, full, label = "", { keep = false } = {}) {
  const id = "more-" + slug(key), open = moreOpen(key);
  return {
    btn: keep
      ? html`<button class="lnk setmore" id="${"mb-" + slug(key)}" aria-expanded="${open ? "true" : "false"}" aria-controls="${id}" aria-label="${(open ? "Less about " : "More about ") + name}" data-act="moreToggle" data-arg="${key}" data-keep>${label || (open ? "Less" : "More")}${ic("chev", "sm")}</button>`
      : html`<button class="lnk setmore" id="${"mb-" + slug(key)}" aria-expanded="${open ? "true" : "false"}" aria-controls="${id}" aria-label="${(open ? "Less about " : "More about ") + name}" data-act="moreToggle" data-arg="${key}">${label || (open ? "Less" : "More")}${ic("chev", "sm")}</button>`,
    body: html`<div class="setfull" id="${id}" ${open ? "" : html`hidden`}>${full}</div>`,
  };
}
UI.acts.moreToggle = (key) => { if (typeof key !== "string" || !key) return false; S.moreOpen = { ...(S.moreOpen || {}), [key]: !moreOpen(key) }; };
/** A line with its full explanation behind "More": for text outside a settings row (a note, a table cell). `name`: what a screen reader calls it (else the key). */
export function moreLine(key, line, full, name = "") {
  const m = more(key, name || key, full);
  return html`<span class="setline">${line} ${m.btn}</span>${m.body}`;
}
// Progressive disclosure on the screens (owner, 20 Dec 2026): one short line in view, the rest behind
// "More" with the same button and the same look as a settings row's. Keys are stable strings, unique
// across the app (a screen's name first: "models.list-note").
/** A paragraph: `line` in view in a <p class="cls">, `full` (the whole text, or what follows the line) behind More under it. */
export function moreP(key, line, full, { name = "", cls = "" } = {}) {
  const m = more(key, name || key, full);
  return html`<p class="${cls ? cls + " setp" : "setp"}">${line} ${m.btn}</p>${m.body}`;
}
/** A note under a table or a list: only "About this list ⌄" in view; the note itself opens under it. */
export function moreNote(key, full, { label = "About this list", name = "" } = {}) {
  const m = more(key, name || label.replace(/^About /, ""), full, label);
  return html`<div class="morenote">${m.btn}${m.body}</div>`;
}
/**
 * A settings row: a name, one short line, a control on the right. `full`: the whole explanation,
 * behind "More" on the row. `below`: what must stay in view under the line (a warning before a risk,
 * or what is so now). `key`: the More key when the label alone isn't unique in the app (else the label).
 */
export function setrow(label, desc, ctl, full = "", below = "", key = "") {
  if (isHidden(ctl)) return HIDDEN;   // a row whose only control is planned, in a build without them
  if (!full) return html`<div class="setrow"><div class="sl"><b>${label}</b>${desc ? html`<div>${desc}</div>` : ""}${below}</div>${ctl}</div>`;
  const m = more(key || label, label, full);
  return html`<div class="setrow"><div class="sl"><b>${label}</b><div class="setline">${desc} ${m.btn}</div>${below}${m.body}</div>${ctl}</div>`;
}
export const copyBtn = (text, label = "Copy", cls = "btn sm out") => html`<button class="${cls}" data-act="copy" data-arg="${text}">${ic("copy")}${label}</button>`;
export const copyIc = (text) => html`<button class="ib sm" data-act="copy" data-arg="${text}" title="Copy">${ic("copy", "sm")}</button>`;
/** A code to copy. `capped`: a long one (a request or pass code) scrolls inside a box about five lines high, its Copy button in view. */
export const code = (text, one = false, capped = false) => html`<div class="codew"><code class="${["code", one ? "one" : "", capped ? "cap" : ""].filter((c) => c !== "").join(" ").replace(/^code$/, "code ")}">${text}</code><button class="ib sm" data-act="copy" data-arg="${text}" title="Copy">${ic("copy", "sm")}</button></div>`;
/** An empty state. `full` (with its `key`): the explanation, behind More under the line. */
export const empty = (icon, title, body, cta = "", full = "", key = "") => {
  if (!full) return html`<div class="empty"><span class="ei">${ic(icon, "lg")}</span><b>${title}</b><p>${body}</p>${cta}</div>`;
  const m = more(key || "empty." + String(title), String(title), full);
  return html`<div class="empty"><span class="ei">${ic(icon, "lg")}</span><b>${title}</b><p>${body} ${m.btn}</p>${m.body}${cta}</div>`;
};
/** A note: kind is "", "info", "warn", "bad" or "ok". `full`: the rest of it, behind More under the line; give it a unique `key`. */
export const note = (kind, icon, body, cta = "", full = "", key = "") => {
  if (!full) return html`<div class="note ${kind}">${ic(icon)}<div class="nb">${body}</div>${cta}</div>`;
  const m = more(key || "note", "this note", full);
  return html`<div class="note ${kind}">${ic(icon)}<div class="nb"><span class="setline">${body} ${m.btn}</span>${m.body}</div>${cta}</div>`;
};

// ── trust, people, models ──
export const TRUST = [
  ["New", "Not checked yet. Tier A0: only the provider’s own claim."],
  ["Trusted", "Has answered reliably and passed spot checks. Tier A1."],
  ["Verified model", "Checks confirm it runs the model it claims. Tier A2. The app does not run these checks yet."],
  ["Verified hardware", "The hardware itself proves what ran. Tier A3. Not reachable yet."],
];
/** A provider tier label ("A1 · …") as 0–3. */
export const tierNum = (label) => { const m = /^A([0-3])(?![0-9])/.exec(String(label || "")); return m ? +m[1] : 0; };
export function trust(n, short = false) {
  n = Math.max(0, Math.min(3, n | 0));
  return html`<span class="trust t${n}" title="${TRUST[n][1]}"><span class="bars">${[0, 1, 2, 3].map((i) => html`<i class="${i <= n ? "f" : ""}"></i>`)}</span>${short ? "" : TRUST[n][0]}</span>`;
}
/** A row of heads for "n computers". */
export function heads(n, max = 6) {
  const shown = Math.min(max, Math.max(n, 1));
  return html`<span class="heads" title="${n} peers">${Array.from({ length: shown }, (_, i) => html`<i class="${i < n ? "" : "o"}"></i>`)}${n > max ? html`<span class="xs dim">+${n - max}</span>` : ""}</span>`;
}
const FAM = { qwen: ["Qw", "c-qwen"], gemma: ["Ge", "c-gemma"], phi: ["Φ", "c-phi"], mistral: ["Mi", "c-mistral"], deepseek: ["Ds", "c-deepseek"], llama: ["Ll", "c-llama"], flux: ["Fx", "c-flux"], sd: ["Sd", "c-sd"], wan: ["Wn", "c-wan"], ace: ["Ac", "c-ace"], whisper: ["Wh", "c-whisper"], auto: ["∗", "c-auto"] };
const FAM_RX = [[/qwen|qwq/i, "qwen"], [/gemma/i, "gemma"], [/phi/i, "phi"], [/mistral|mixtral|codestral|devstral|dolphin/i, "mistral"], [/deepseek/i, "deepseek"], [/llama/i, "llama"], [/flux/i, "flux"], [/sdxl|stable|(^|[^a-z])sd($|[^a-z])/i, "sd"], [/wan/i, "wan"], [/ace-?step/i, "ace"], [/whisper/i, "whisper"], [/^openhydra\/auto$/, "auto"]];
/** The model family of an id ("qwen3:8b" -> "qwen"), or "" when unknown. */
export const famOf = (id) => (FAM_RX.find(([rx]) => rx.test(id || "")) || [])[1] || "";
/**
 * A model's two-letter mark, coloured by family (the colours are in app.css). Given a model's name
 * (not a bare family), the mark carries it, and logos.js paints the company's logo over it when
 * there is one. `src` is a source link stated for this copy of the model (a card's `source`) and
 * `origin` where the mark's model is ("card", "network"); logos.js asks with them. The link goes in
 * `data-link`, not the contract's `data-src`: ui-hygiene.test.mjs treats any `…src=` attribute as a URL.
 */
export function mlogo(idOrFam, cls = "", { src = "", origin = "" } = {}) {
  const own = (k) => Object.prototype.hasOwnProperty.call(FAM, k);   // a model may be named "constructor"
  const isFam = own(idOrFam), fam = isFam ? idOrFam : famOf(idOrFam);
  const f = own(fam) ? FAM[fam] : ["M", "c-other"];
  const name = !isFam && idOrFam && idOrFam !== "openhydra/auto" ? String(idOrFam) : "";
  if (!name) return html`<span class="mlogo ${f[1]} ${cls}">${f[0]}</span>`;
  if (src || origin) return html`<span class="mlogo ${f[1]} ${cls}" data-m="${name}" data-link="${src ? String(src) : ""}" data-origin="${origin ? String(origin) : ""}">${f[0]}</span>`;
  return html`<span class="mlogo ${f[1]} ${cls}" data-m="${name}">${f[0]}</span>`;
}
/** Initials in a circle. */
export function ava(name, cls = "") {
  const ini = String(name || "?").split(/\s+/).map((w) => w[0] || "").slice(0, 2).join("").toUpperCase();
  return html`<span class="ava ${cls}">${ini}</span>`;
}
/** 12_300 -> "12k", 1_250_000 -> "1.3M". */
export const fmtN = (n) => { n = Math.round(+n || 0); const a = Math.abs(n); return a >= 1e6 ? (n / 1e6).toFixed(1) + "M" : a >= 1e4 ? Math.round(n / 1e3) + "k" : a >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n); };
export const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;

// ── charts (numbers only: nothing here takes text from the network except labels, which are escaped) ──
const num = (v) => (Number.isFinite(+v) ? (+v).toFixed(1) : "0");
/** Bars: `series` is one array per colour, `labels` one per column. */
export function barChart(series, labels, { h = 150, stack = false, colors = ["c1", "c2", "c3"], unit = "" } = {}) {
  const W = 640, P = { l: 34, r: 8, t: 8, b: 20 }, n = labels.length || 1;
  const tot = (i) => (stack ? series.reduce((a, s) => a + (s[i] || 0), 0) : Math.max(...series.map((s) => s[i] || 0)));
  const mx = Math.max(1, ...labels.map((_, i) => tot(i)));
  const stepv = mx > 40 ? 10 : mx > 8 ? 5 : 1;
  const nice = Math.ceil(mx / 4 / stepv) * stepv * 4;
  const y = (v) => P.t + (h - P.t - P.b) * (1 - v / nice);
  const bw = (W - P.l - P.r) / n;
  const grid = [0, 1, 2, 3, 4].map((k) => { const v = (nice * k) / 4; return html`<line class="gl" x1="${P.l}" x2="${W - P.r}" y1="${num(y(v))}" y2="${num(y(v))}"/><text x="${P.l - 6}" y="${num(y(v) + 3)}" text-anchor="end">${fmtN(v)}</text>`; });
  const bars = labels.map((l, i) => {
    let base = 0;
    const inner = stack ? bw * 0.56 : (bw * 0.7) / series.length;
    const col = series.map((s, k) => {
      const v = s[i] || 0; if (!v) return "";
      const x = P.l + i * bw + (stack ? bw * 0.22 : bw * 0.15 + k * inner);
      const yy = stack ? y(base + v) : y(v);
      if (stack) base += v;
      return html`<rect class="bar ${colors[k] || "c1"}" x="${num(x)}" y="${num(yy)}" width="${num(inner - (stack ? 0 : 2))}" height="${num(y(0) - y(v))}" rx="2"><title>${l}: ${v}${unit}</title></rect>`;
    });
    const every = Math.ceil(n / 12);
    return html`${col}${i % every === 0 ? html`<text x="${num(P.l + i * bw + bw / 2)}" y="${h - 5}" text-anchor="middle">${l}</text>` : ""}`;
  });
  return html`<svg class="chart" viewBox="0 0 ${W} ${h}" role="img">${grid}${bars}</svg>`;
}
export function lineChart(vals, labels, { h = 150, color = "c1", fill = true } = {}) {
  if (vals.length < 2) return html`<svg class="chart" viewBox="0 0 640 ${h}" role="img"></svg>`;
  const W = 640, P = { l: 38, r: 10, t: 10, b: 20 };
  const mx = Math.max(...vals), mn = Math.min(0, ...vals), span = mx - mn || 1;
  const x = (i) => P.l + ((W - P.l - P.r) * i) / (vals.length - 1), y = (v) => P.t + (h - P.t - P.b) * (1 - (v - mn) / span);
  const grid = [0, 1, 2, 3].map((k) => { const v = mn + (span * k) / 3; return html`<line class="gl" x1="${P.l}" x2="${W - P.r}" y1="${num(y(v))}" y2="${num(y(v))}"/><text x="${P.l - 6}" y="${num(y(v) + 3)}" text-anchor="end">${fmtN(v)}</text>`; });
  const pts = vals.map((v, i) => `${num(x(i))},${num(y(v))}`).join(" ");
  return html`<svg class="chart" viewBox="0 0 ${W} ${h}" role="img">${grid}${fill ? html`<polygon class="area ${color}" points="${P.l},${num(y(mn))} ${pts} ${num(x(vals.length - 1))},${num(y(mn))}"/>` : ""}<polyline class="line ${color}" points="${pts}"/><circle class="pt ${color}" cx="${num(x(vals.length - 1))}" cy="${num(y(vals[vals.length - 1]))}" r="3.5"/>${labels.map((l, i) => (l ? html`<text x="${num(x(i))}" y="${h - 5}" text-anchor="middle">${l}</text>` : ""))}</svg>`;
}
export function spark(vals, color = "c1") {
  if (vals.length < 2) return "";
  const W = 90, H = 24, mx = Math.max(...vals), mn = Math.min(...vals), sp = mx - mn || 1;
  const pts = vals.map((v, i) => `${num((W * i) / (vals.length - 1))},${num(H - 3 - ((H - 6) * (v - mn)) / sp)}`).join(" ");
  return html`<svg class="spark" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true"><polyline class="line ${color}" points="${pts}"/></svg>`;
}
/** A row of `of` cells with the first `n` lit (and those from `warnAt` on in the warning colour). */
export const meter = (n, of = 10, warnAt = 99) => html`<span class="meter">${Array.from({ length: of }, (_, i) => html`<i class="${i < n ? (i >= warnAt ? "w" : "on") : ""}"></i>`)}</span>`;

// ── the route of a request, as a line drawing ──
/** nodes: [[name, sub]], links: ["direct" | "relay"] between them; `live` runs a pulse along it. */
export function hopDiagram(nodes, links, live = false) {
  const gap = 150, pad = 64, W = pad * 2 + gap * (nodes.length - 1), y = 22;
  const motion = document.documentElement.dataset.motion === "on";
  const parts = nodes.map((n, i) => {
    const x = pad + gap * i;
    let link = "";
    if (i) {
      const x0 = pad + gap * (i - 1) + 7, x1 = x - 7, kind = links[i - 1] === "relay" ? "relay" : "";
      const dur = "1.5s", begin = `${(i - 1) * 0.5}s`;
      link = html`<path class="ln ${kind}" d="M${x0} ${y}H${x1}"/><path class="ln" d="M${x1 - 5} ${y - 3.5}L${x1} ${y}L${x1 - 5} ${y + 3.5}"/><text class="s" x="${(x0 + x1) / 2}" y="${y - 8}" text-anchor="middle">${links[i - 1]}</text>${live && motion ? html`<circle class="pulse" r="2.6"><animateMotion dur="${dur}" begin="${begin}" repeatCount="indefinite" path="M${x0} ${y}H${x1}"/><animate attributeName="opacity" values="0;1;1;0" keyTimes="0;.15;.85;1" dur="${dur}" begin="${begin}" repeatCount="indefinite"/></circle>` : ""}`;
    }
    return html`${link}<circle class="nd ${i === 0 ? "f" : ""}" cx="${x}" cy="${y}" r="5.5"/>${i === nodes.length - 1 ? html`<circle class="ln" cx="${x}" cy="${y}" r="9"/>` : ""}<text x="${x}" y="${y + 26}" text-anchor="middle">${n[0]}</text><text class="s" x="${x}" y="${y + 40}" text-anchor="middle">${n[1]}</text>`;
  });
  return html`<svg class="hopsvg" viewBox="0 0 ${W} 70" width="${W}" role="img" aria-label="Route: ${nodes.map((n) => n[0]).join(" to ")}">${parts}</svg>`;
}
export const hopMini = () => html`<span class="hopmini" aria-hidden="true"><i class="n f"></i><span class="w live"></span><i class="n"></i></span>`;

// ── overlays ──
/** What a UI.modals entry returns: a titled sheet. `w` is "", "wide" or "narrow"; steps is [at, of]. */
export const sheet = ({ t, b, f = "", w = "", tag = "", steps = null, label = "" }) => ({ t, b, f, w, tag, steps, label });

// ── a model's name where it may be cut ──
// Versions of one model differ only at the end (LM Studio's `K@q2_k` and `K@q4_k_m`, Ollama's tags,
// a GGUF file's quantisation), and they can stand side by side. Where a name is cut, its end stays
// and the middle goes ("qwen2.5-0.5b-ins…@q4_k_m"); the whole name is the tooltip, and a screen
// reader reads it whole. A name with no such end is drawn as before (18 Dec 2026).
/** [what may be cut, the end that stays] of a shown name; the end is "" when there is none. */
export function nameParts(shown) {
  const n = String(shown ?? "");
  const at = n.lastIndexOf("@") > 0 ? n.lastIndexOf("@") : n.lastIndexOf(":") > 0 ? n.lastIndexOf(":") : /\.gguf$/i.test(n) ? n.lastIndexOf("-") : -1;
  return at > 0 && n.length - at <= 28 ? [n.slice(0, at), n.slice(at)] : [n, ""];
}
/** Model `id`'s name in a `.mname` span (`cls`, `style` added), its end kept when it is cut. */
export function mname(id, { cls = "", style = "", shown = displayModelName(id) } = {}) {
  const [head, tail] = nameParts(shown);
  const c = "mname" + (tail ? " mcut" : "") + (cls ? " " + cls : "");
  return tail
    ? html`<span class="${c}" title="${shown}"${style ? html` style="${style}"` : ""}><span class="mn-h">${head}</span><span class="mn-t">${tail}</span></span>`
    : html`<span class="${c}" title="${shown}"${style ? html` style="${style}"` : ""}>${shown}</span>`;
}
