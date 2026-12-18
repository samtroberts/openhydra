// Pure formatters + model-family badge. No app state.
import { html } from "./html.js";

// ── model family badge ──
const FAMILY = [[/qwen/i, "qwen"], [/llama|tinyllama/i, "llama"], [/gemma/i, "gemma"], [/mi(s|x)tral/i, "mistral"], [/phi/i, "phi"], [/deepseek/i, "deepseek"], [/flux|sdxl|stable/i, "flux"], [/nomic|embed/i, "nomic"]];
const FAMSTYLE = { qwen: ["Q", "#6d49c4"], llama: ["L", "#0866ff"], gemma: ["G", "#1a73e8"], mistral: ["M", "#fa5210"], phi: ["φ", "#12a3a6"], deepseek: ["DS", "#4d6bfe"], flux: ["F", "#111418"], nomic: ["N", "#127a6b"] };
export function modelIcon(id) { const k = (FAMILY.find(([rx]) => rx.test(id || "")) || [])[1]; const s = k && FAMSTYLE[k]; if (s) return html`<span class="micon" style="background:${s[1]}">${s[0]}</span>`; const hues = ["#64748b", "#0891b2", "#7c3aed", "#db2777", "#ca8a04", "#059669"]; return html`<span class="micon" style="background:${hues[(String(id).charCodeAt(0) || 0) % hues.length]}">${(String(id)[0] || "?").toUpperCase()}</span>`; }
export const modelCat = (m) => /coder|code/i.test(m) ? "code" : /flux|sdxl|stable[-_ ]?(diffusion|cascade)|image/i.test(m) ? "image" : /embed|nomic/i.test(m) ? "embeddings" : "chat";

export function fmtUptime(s) { if (s == null) return "—"; s = Math.floor(s); if (s < 60) return s + "s"; const m = Math.floor(s / 60); if (m < 60) return m + "m"; const h = Math.floor(m / 60); if (h < 24) return `${h}h ${m % 60}m`; const d = Math.floor(h / 24); return `${d}d ${h % 24}h`; }
export function repBadge(v) { if (v == null) return html`<span class="mut">—</span>`; v = Math.round(v); const cls = v >= 66 ? "ok" : v >= 40 ? "warn" : "secondary"; return html`<span class="badge ${cls}">${v}</span>`; }
// Authenticity tiers in plain language, from the agent's label (e.g. "A1-reputation-redundant").
// A missing or unrecognised label reads as not verified: no track record with this gateway yet.
// One word or two, the same everywhere in the app (SL3): New, Trusted, Verified model, Verified hardware.
const TIERS = {
  A0: ["New", "secondary", "No track record with your gateway yet: every provider starts here."],
  A1: ["Trusted", "ok", "Agreed with other providers when your gateway checked it, and has built a reputation with you."],
  A2: ["Verified model", "ok", "Also passed a check that it runs the model it names."],
  A3: ["Verified hardware", "ok", "Its hardware attested to the model it runs."],
};
export function tierOf(label) { const m = /^A([0-3])(?![0-9])/.exec(String(label || "")); return m ? "A" + m[1] : "A0"; }
export function tierBadge(label) { const t = tierOf(label); const [txt, cls, tip] = TIERS[t]; return html`<span class="badge ${cls}" title="${t + ": " + tip}">${txt}</span>`; }
// A provider's trust: its tier, plus its latest model check when that adds something (a failed one,
// or a pass that hasn't yet earned A2; A2 already says the model was checked).
export function trustCell(tier, check) {
  const passedA2 = tierOf(tier) === "A2" && /^pass/i.test(check || "");
  return passedA2 || !check ? tierBadge(tier) : html`${tierBadge(tier)} ${checkBadge(check)}`;
}
// The latest log-prob ("model check") verdict, e.g. "pass 0.97x" / "fail 1.62x"; nothing when none.
export function checkBadge(verdict) {
  if (!verdict) return html``;
  const pass = /^pass/i.test(verdict);
  return html`<span class="badge ${pass ? "ok" : "bad"}" title="${"Model check: " + verdict}">${pass ? "Model check passed" : "Model check failed"}</span>`;
}
export function fmtNum(n) { n = Math.round(n); return n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + "k" : String(n); }
/** A signed amount (+1.2k / −340 / 0), compact like [`fmtNum`]. */
export function fmtSigned(n) { n = Math.round(n || 0); return (n > 0 ? "+" : n < 0 ? "−" : "") + fmtNum(Math.abs(n)); }
// ── credits ──
// The ledger's rule, in one place (agent/src/consumer.rs record_contribution, protocol/src/weight.rs
// and trust.rs). Credits for an answer = the model's size weight, capped by how far this app trusts
// the computer that answered, times 2.5 for each token, rounded down. The size weight comes from the
// parameter count the model's name states, at 4-bit (half a GB per billion); a name that states no
// size counts as the smallest. The cap: a computer new to this app ×1, a trusted one at most ×12, a
// verified model its full weight. 2.5 a token because the split between question and answer isn't
// known when credits are counted (each token is weighed halfway between a question's ×1 and an
// answer's ×4). Nothing here changes what is charged: it only says it.
export const SIZE_TIERS = [[2, "nano", 1], [6, "small", 4], [18, "medium", 12], [45, "large", 30], [110, "frontier", 75], [Infinity, "mega", 150]];
const PARAMS_RX = /^[A-Za-z]?\d+(\.\d+)?[BbMm]$/;
/** The size a model's name states ("qwen3:8b" -> "8B"), or "" when it states none. */
export function nameParams(id) {
  const base = String(id || "").split(/[/\\]/).pop() || "";
  const tok = base.replace(/:/g, "-").split("-").find((s) => PARAMS_RX.test(s));
  return tok ? tok.toUpperCase() : "";
}
/** A model's size weight by the size its name states: `{ x, tier, stated }`. */
export function sizeWeight(id) {
  const p = nameParams(id);
  let gb = 0;
  if (p) {
    const m = /^[A-Z]?(\d+(?:\.\d+)?)([BM])$/.exec(p);
    const billions = m ? +m[1] * (m[2] === "M" ? 0.001 : 1) : 0;
    gb = billions > 0 && Number.isFinite(billions) ? billions * 0.5 : 0;
  }
  const t = gb > 0 ? SIZE_TIERS.find(([max]) => gb <= max) : SIZE_TIERS[0];
  return { x: t[2], tier: t[1], stated: gb > 0 };
}
/** The most weight a trusted (not verified) computer's answers count (trust.rs: Medium). */
export const TRUSTED_CAP = 12;
/** How far this app trusts a computer for a model, from its authenticity label: no label is new. */
export function trustLevel(label) {
  const n = +tierOf(label).slice(1);
  return n >= 2 ? "verified" : n === 1 ? "trusted" : "new";
}
/**
 * What a token of `id` counts, in credits: `now` from a computer at trust `label` (unknown = new to
 * this app), `trusted` once this app trusts it, `full` for a verified model. The `*W` fields are the
 * capped weights the ledger multiplies by.
 */
export function creditRate(id, label) {
  const w = sizeWeight(id).x, level = trustLevel(label);
  const trustedW = Math.min(w, TRUSTED_CAP);
  const nowW = level === "new" ? 1 : level === "trusted" ? trustedW : w;
  return { weight: w, level, nowW, trustedW, now: 2.5 * nowW, trusted: 2.5 * trustedW, full: 2.5 * w };
}
/** The credits `tokens` count at capped weight `w`, rounded as the ledger does (the 2.5 first, then ×w). */
export function creditsFor(tokens, w) { return Math.floor((Math.max(0, Math.floor(tokens || 0)) * 5) / 2) * w; }
const num = (v) => v.toLocaleString("en-US");
/** For a model, what is always true: "2.5 credits a token", or "2.5 to 10 credits a token". */
export function rateRange(id) {
  const r = creditRate(id);
  return r.trusted === r.now ? `${num(r.now)} credits a token` : `${num(r.now)} to ${num(r.trusted)} credits a token`;
}
/** Why the range: for the column's tooltip and the details. */
export function rateWhy(id) {
  const r = creditRate(id);
  const verified = r.full > r.trusted ? ` A computer whose model is verified counts its full size: up to ${num(r.full)} a token.` : "";
  const base = r.trusted === r.now
    ? `Each token counts ${num(r.now)} credits, whichever computer answers.`
    : `Each token counts ${num(r.now)} credits while your app is still checking the computer that answers, and ${num(r.trusted)} once your app trusts it.`;
  const size = sizeWeight(id).stated ? "It comes from the size the model's name states." : "The model's name states no size, so it counts as the smallest.";
  return `${base}${verified} ${size} Credits are a count, not money.`;
}
/** For one computer: what a token costs now, from this app's trust in it ("2.5 now, 10 once trusted"). */
export function rateNow(id, label) {
  const r = creditRate(id, label);
  if (r.level === "new" && r.trusted > r.now) return `${num(r.now)} now, ${num(r.trusted)} once trusted`;
  return num(r.now);
}
/** What a credit is, for tooltips beside every credits figure. */
export const CREDITS_NOTE = "Credits are a count, not money, and nothing is bought with them. A chat counts 2.5 credits a token, question and answer together, times the model's size: ×1 up to 4B parameters, ×4 up to 12B, ×12 up to 36B, more above. While your app is still checking the computer that answers, it counts ×1 whatever the size; once your app trusts it, at most ×12. When your computer answers, it earns what the asking computer's app counts for that answer, so both keep the same number. Answers to apps older than this one still earn by the model's full size.";
// Stable per-model hue for the timeline + legend.
export function modelColor(id) { let h = 0; for (const c of id) h = (h * 31 + c.charCodeAt(0)) % 360; return `hsl(${h} 60% 55%)`; }
// Relative "Nm ago" timestamp for the ledger rows.
export function relTime(ms) {
  const s = Math.max(0, (Date.now() - ms) / 1000);
  if (s < 60) return Math.round(s) + "s ago";
  const m = s / 60; if (m < 60) return Math.round(m) + "m ago";
  const h = m / 60; if (h < 24) return Math.round(h) + "h ago";
  return Math.round(h / 24) + "d ago";
}
export function fmtGB(bytes) { if (!bytes) return "—"; const gb = bytes / 1073741824; const s = gb >= 10 ? String(Math.round(gb)) : gb.toFixed(1).replace(/\.0$/, ""); return s + " GB"; }
