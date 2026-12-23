// Prices: what this computer asks for the models it shares, and what other computers ask.
//
// A price is USDC for a million tokens, one for the question (input) and one for the answer
// (output), kept as whole micro-USDC (a millionth of a USDC), never as a fraction.
//   This computer's prices  ~/.openhydra/prices.json, through read_prices / save_prices. Its
//                           provider answers price questions from the file (an x402 v2 quote).
//   Other computers' prices the gateway asks each provider it knows of and keeps the answers
//                           (model_prices → GET /v1/openhydra/prices).
// Nothing is charged in this version: a price is the provider's own statement, and use still counts
// credits. Every place that shows a price says so (NOT_CHARGED).
import { call } from "../bridge.js";
import { state } from "../state.js";
import { UI, render } from "./core.js";

export const NOT_CHARGED = "Nothing is charged unless payment channels are on (Wallet → Payment channels): then priced answers are paid in USDC after each one. Without them, use counts credits.";
export const MAX_MICROS = 1000 * 1000000;

/**
 * "0.10" → 100000 micro-USDC, by the agent's own rule (agent/src/prices.rs parse_usdc): digits, at
 * most one point, at most six places after it; no sign, exponent or separators; at most 1,000.
 * `null` when it isn't a price. "" is 0 (free).
 */
export function parseUsdc(text) {
  const t = String(text ?? "").trim();
  if (t === "") return 0;
  if (!/^(\d{1,4}(\.\d{0,6})?|\.\d{1,6})$/.test(t)) return null;
  const [whole, frac = ""] = t.split(".");
  const micros = Number(whole || "0") * 1000000 + Number((frac + "000000").slice(0, 6));
  return micros <= MAX_MICROS ? micros : null;
}
/** 100000 → "0.10": at least two places, no trailing zeros past them. */
export function fmtUsdc(micros) {
  const n = Math.max(0, Math.floor(Number(micros) || 0));
  let f = String(n % 1000000).padStart(6, "0");
  while (f.length > 2 && f.endsWith("0")) f = f.slice(0, -1);
  return `${Math.floor(n / 1000000)}.${f}`;
}
/** "0.10 USDC": an amount, never with a dollar sign (it is USDC, not dollars). */
export const usd = (micros) => fmtUsdc(micros) + " USDC";
/** What a price is counted in, written after the figures or in a table's heading. */
export const PRICE_UNIT = "USDC per 1M tokens";
/** "0.10 in / 0.30 out": a price `{ in, out }` in micro-USDC, for a table cell whose heading says {@link PRICE_UNIT}. */
export const priceShort = (p) => `${fmtUsdc(p.in)} in / ${fmtUsdc(p.out)} out`;
/** "0.10 in / 0.30 out USDC per 1M tokens": the same, with its unit, anywhere else. */
export const priceWords = (p) => `${priceShort(p)} ${PRICE_UNIT}`;
/**
 * About how many tokens `micros` buys at price `p`, counting every token at the dearer of the two
 * rates (so it is a floor for that mix); null when the price is free on both sides.
 */
export function tokensFor(micros, p) {
  const rate = dearest(p);
  return rate > 0 ? Math.floor((Number(micros) || 0) * 1e6 / rate) : null;
}
/** 1234567 → "about 1.2 million", 52000 → "about 52,000": a rough count for people. */
export function aboutTokens(n) {
  if (n == null) return "";
  if (n >= 1e6) return `about ${(Math.round(n / 1e5) / 10).toLocaleString("en-US")} million`;
  if (n >= 1e4) return `about ${(Math.round(n / 1e3) * 1e3).toLocaleString("en-US")}`;
  return `about ${Math.round(n).toLocaleString("en-US")}`;
}
export const isFree = (p) => !p || (!p.in && !p.out);
/** The dearer of a price's two sides: what a cap is held against. */
export const dearest = (p) => (p ? Math.max(p.in, p.out) : 0);

// ── this computer's prices ──
let own = null, ownError = "";
export const ownPrices = () => own;
export const ownPricesError = () => ownError;
export async function loadOwnPrices() {
  try { own = await call("read_prices"); ownError = ""; } catch (e) { ownError = String(e); }
  return own;
}
(UI.boot ||= []).push(loadOwnPrices);
/** What this computer asks for `model` (its engine's name for it), or null when it is free. */
export function ownPriceOf(model) {
  const p = own?.models && Object.prototype.hasOwnProperty.call(own.models, model) ? own.models[model] : null;
  if (!p) return null;
  const price = { in: parseUsdc(p.in_per_mtok) || 0, out: parseUsdc(p.out_per_mtok) || 0 };
  return isFree(price) ? null : price;
}
/** Change the prices file with `edit(file)` and save it. Throws what the backend said when it refuses. */
export async function saveOwnPrices(edit) {
  if (!own) await loadOwnPrices();
  if (!own) throw new Error(ownError || "The prices couldn't be read.");
  const next = { version: own.version || 1, models: { ...(own.models || {}) } };
  edit(next);
  own = await call("save_prices", { prices: next });
  return own;
}
/** Set (or, with a free price, clear) what this computer asks for `model`. */
export const setOwnPrice = (model, price) => saveOwnPrices((f) => {
  if (isFree(price)) delete f.models[model];
  else f.models[model] = { in_per_mtok: fmtUsdc(price.in), out_per_mtok: fmtUsdc(price.out) };
});

// ── what other computers ask ──
const FRESH_MS = 60000, AGAIN_MS = 4000, MAX_AGAIN = 5;
let market = null, marketAt = 0, marketBusy = false, again = null, asks = 0;
// `settled`: the first reading is complete (an answer that isn't still asking providers, or the last
// re-read). Until then a model with no price yet may only be waiting for its answer, so the page says
// prices are being read rather than "Free". `failed`: the last read threw.
let settled = false, failed = false;
async function loadMarket() {
  if (marketBusy) return;
  marketBusy = true;
  try {
    const got = await call("model_prices");
    marketAt = Date.now(); failed = false;
    if (got) {
      const changed = JSON.stringify(got.models || {}) !== JSON.stringify(market?.models || {});
      market = got;
      // The gateway answers with what it knows and asks the rest in the background: read again soon.
      // A few times at most: a provider that never answers must not keep the page asking.
      if (got.refreshing && !again && asks < MAX_AGAIN) { asks++; again = setTimeout(() => { again = null; marketAt = 0; loadMarket(); }, AGAIN_MS); }
      else if (!got.refreshing) asks = 0;
      if (!got.refreshing || !again) { if (!settled) { settled = true; render(); } }
      if (changed) render();
    } else if (!settled) { settled = true; render(); }   // no local API to ask: nothing to wait for
  } catch { marketAt = Date.now(); failed = true; if (!settled) { settled = true; render(); } } finally { marketBusy = false; }
}
/** Whether the first reading of other computers' prices is still on its way. */
export const marketPending = () => !settled;
/** Whether the last reading failed and nothing was read before it. */
export const marketFailed = () => failed && !market;
/** Read other computers' prices when what is kept is older than a minute. Call it from a screen that shows them. */
export function ensureMarket() {
  if (!marketBusy && Date.now() - marketAt > FRESH_MS) { asks = 0; loadMarket(); }
}
const offerPrice = (o) => (o ? { in: Number(o.input_micros) || 0, out: Number(o.output_micros) || 0, provider: o.provider || "" } : null);
/**
 * What is asked for `model` on the network: `{ from, offers, priced }`: the cheapest offer, every
 * offer (cheapest first) and how many providers state a price. `null` when none does.
 */
export function marketOf(model) {
  const m = market?.models;
  const e = m && Object.prototype.hasOwnProperty.call(m, model) ? m[model] : null;
  if (!e || !e.from) return null;
  return { from: offerPrice(e.from), offers: (e.offers || []).map(offerPrice), priced: e.priced_providers || (e.offers || []).length };
}
/** What `provider` (a libp2p peer id) asks for `model`, or null. */
export const offerOf = (model, provider) => marketOf(model)?.offers.find((o) => o.provider === provider) || null;

// ── the most this user would pay ──
/** The price cap, in micro-USDC for a million tokens; 0 when there is none. */
export const capMicros = () => parseUsdc(state?.settings?.max_price_per_mtok) || 0;
/** Whether `price` asks more than the cap (never, with no cap). */
export const overCap = (price) => { const cap = capMicros(); return !!cap && dearest(price) > cap; };

/** Test hook: forget what is kept. */
export function resetPrices() { own = null; ownError = ""; market = null; marketAt = 0; asks = 0; settled = false; failed = false; if (again) { clearTimeout(again); again = null; } }
