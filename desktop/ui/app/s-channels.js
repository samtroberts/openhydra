// Payment channels (x402 batch-settlement on Solana), the Wallet screen's "Payment channels" tab.
//
//   Paying       this computer deposits once into a channel with a provider, from its own wallet;
//                each answer from that provider is then paid after it is given, at its price, by a
//                voucher in the answer's signed receipt. What is left comes back when it closes.
//                (channel_wallet, payment_channels, open_payment_channel, close_payment_channel →
//                the gateway's /v1/openhydra/channels). A provider that doesn't answer or won't close
//                is left on one's own (payment_channel_leave_state, leave_payment_channel,
//                finish_leaving_payment_channel → /channels/leave, B1); a price that rose since the
//                channel opened is paid only once accepted (accept_channel_price, B6).
//   Being paid   the channels paying this computer's shared models, from its provider's saved count
//                and the chain (seller_channels). The provider claims by itself.
//   Settings     on or off, the network (devnet: no real money), the Solana endpoint, the wallet's
//                keypair file, and how this computer is paid (channel_settings / save_channel_settings).
//                Saved, they apply once the local API and sharing restart, which this tab does.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { state } from "../state.js";
import { privateDeployment } from "./live.js";
import { peerShort } from "../dom.js";
import { S, UI, defaults, render, toast, failToast, confirmAsk, isCancelled } from "./core.js";
import { ic, pill, fld, inp, sel, note, empty, copyIc, segAct, swAct, setrow, plural, moreLine, moreP } from "./kit.js";
import { fmtUsdc, parseUsdc, priceWords, tokensFor, aboutTokens, PRICE_UNIT } from "./prices.js";

defaults({ chForm: {}, chOpenForm: { provider: "", amount: "" } });

// ── what is known ──
let settings = null, wallet = null, mine = null, theirs = [], offers = [], loadedAt = 0, loadErr = "";
// The gateway's list also says how many records of its state file are another network's (or can't
// be read): kept, never used (B3).
let aside = 0;
// The last deposit refused because new deposits are paused (the program pin or the signed list,
// WAVE2-T): its sentence, shown over the channels until a deposit goes through.
let depositsPaused = "";
// What each provider takes as its smallest top-up, when known: from its offer, or from a refusal.
const minTopUp = {};
// Where leaving each channel on one's own stands (B1), as last read: seller → { st, busy, err }.
const leaves = {};
// A close the provider didn't do (seller → its words), so the row offers leaving on one's own.
const closeFailed = {};
// A price accepted that had changed meanwhile (`provider|model` → the gateway's words).
const quoteChanged = {};
// While an open is being confirmed (B2), the list is read again every few seconds.
let pendingTimer = null, pendingTries = 0;
const PENDING_AGAIN_MS = 5000, MAX_PENDING_TRIES = 120;
// Reads run one after another, each after the ones asked for before it: a read asked for after a
// change (an open, a save) never answers with what an earlier read found.
let chain = Promise.resolve(), queued = 0;
// Which parts are being read now (each panel says it is updating while its own part is).
const reading = { wallet: false, paying: false, paid: false, prices: false };
const running = (role) => !!state?.[role]?.status?.running;
// The gateway's price check (model_prices): it answers `refreshing` while it asks providers, and
// for a while after it starts with channels on, until it has heard from one. Until then the tab says
// it is looking, not that no provider takes channels (devnet test 23 Dec, A2), and asks again.
let pricesRead = false, pricesRefreshing = false, priceTimer = null, priceTries = 0;
const PRICE_AGAIN_MS = 3000, MAX_PRICE_TRIES = 60;
// Channels being closed (seller → "checking" while the chain is read for the question's words,
// then "closing"): the row's buttons are off meanwhile.
const closing = {};
/** The rent an open locks, in lamports, when the wallet read didn't say: today's figure on devnet and
 * mainnet for the 256-byte channel account (988,800) and its 165-byte token account (754,475). */
export const OPEN_RENT_LAMPORTS = 1_743_275;

/** Read everything the tab shows (each part on its own, shown as it lands: one failing or slow part
 * doesn't hide or hold up the rest), after any read already asked for. */
export function load() {
  queued++;
  const done = chain.then(read).finally(() => { queued--; loadedAt = Date.now(); render(); });
  chain = done.catch(() => {});
  return done;
}
async function read() {
  try {
    settings = await call("channel_settings");
    loadErr = "";
    const on = settings?.enabled;
    const part = (name, ask, take) => {
      reading[name] = true;
      return Promise.resolve(ask).then((v) => take(v, null), (e) => take(null, e)).finally(() => { reading[name] = false; render(); });
    };
    await Promise.all([
      part("wallet", on ? call("channel_wallet") : null, (v, e) => { wallet = e ? { error: String(e) } : v; }),
      part("paying", on ? call("payment_channels") : null, (v, e) => { mine = e ? null : v?.channels ?? null; aside = e ? 0 : Number(v?.other_network_records) || 0; }),
      part("paid", call("seller_channels"), (v, e) => { theirs = e ? [] : v || []; }),
      part("prices", on ? call("model_prices") : null, (v, e) => notePrices(e ? null : v, !on)),
    ]);
  } catch (e) { loadErr = String(e); }
  watchPending();
}
/** While some channel is being opened (sent, not yet confirmed: B2), read the list again soon; the
 * gateway's own round settles it from the chain. Bounded. */
function watchPending() {
  const opening = (mine || []).some((c) => c.state === "opening");
  if (!opening) { pendingTries = 0; return; }
  if (pendingTimer || pendingTries >= MAX_PENDING_TRIES) return;
  pendingTries++;
  pendingTimer = setTimeout(() => { pendingTimer = null; if (settings?.enabled) load(); }, PENDING_AGAIN_MS);
}
/** Test hook: forget the pending-open timer. */
export function resetPendingWatch() { if (pendingTimer) { clearTimeout(pendingTimer); pendingTimer = null; } pendingTries = 0; }
/** Take a price list; while the gateway says it is still asking, ask again in a few seconds (a
 * bounded number of times). `off`: channels are off, so there is nothing to wait for. */
function notePrices(v, off = false) {
  offers = channelOffers(v);
  pricesRead = true;
  pricesRefreshing = !off && !!v?.refreshing && priceTries < MAX_PRICE_TRIES;
  if (!pricesRefreshing || priceTimer) return;
  priceTries++;
  priceTimer = setTimeout(() => {
    priceTimer = null;
    if (!settings?.enabled) { pricesRefreshing = false; render(); return; }
    call("model_prices").then((p) => notePrices(p), () => { pricesRefreshing = false; }).finally(render);
  }, PRICE_AGAIN_MS);
}
/** Whether the tab is still waiting for the first word on which providers take channels. */
export const lookingForProviders = () => !!settings?.enabled && running("gateway") && (!pricesRead || pricesRefreshing) && !offers.length;
/** Test hook: forget the price check's state. */
export function resetChannelPrices() { pricesRead = false; pricesRefreshing = false; priceTries = 0; if (priceTimer) { clearTimeout(priceTimer); priceTimer = null; } }
/** The channel settings as last read (read once here if the tab never was), for Settings' privacy
 * table and the question before leaving the public network; the state's copy until then. */
let lightBusy = false;
export function channelSettingsNow() {
  if (!settings && !lightBusy) {
    lightBusy = true;
    call("channel_settings").then((s) => { if (!settings && s && typeof s === "object") settings = s; }, () => {}).finally(() => { lightBusy = false; render(); });
  }
  return settings || state?.settings?.channels || null;
}
/** The host of a Solana endpoint address ("api.devnet.solana.com"); the address as typed if it has none. */
export function rpcHost(rpc) {
  const a = String(rpc || "").trim();
  try { return new URL(a).host || a; } catch { return a; }
}
// Owner, 11 Dec 2026: channels are allowed in a private deployment, and said so (contract
// settings-network, "payment channels in a private deployment").
const outsideWords = (host) => `While payment channels are on, this device connects to ${host} to read the Solana network and send channel transactions. That connection goes outside your private deployment.`;
/** The sentence added to "Leave OpenHydra's public network?" while channels are on; "" when they're off. */
export function channelsLeaveWords() {
  const c = channelSettingsNow();
  return c?.enabled ? `Payment channels stay on: they still connect to ${rpcHost(c.rpc)}, outside your private deployment.` : "";
}

// Owner, 12 Dec 2026: cards that work as a key are allowed with payment channels on, with a warning
// (contract cards-holder, "Changed 12 Dec 2026: key cards with payment channels on: a warning"). A key
// card is never announced or listed, but a channel is an account on a public chain: its payer is the
// paying computer's wallet and its voucher signer that computer's network key (main.rs: Buyer::new
// with the node key; svm.rs ChannelSeeds), its payee the seller's wallet (seller.rs Offer: fee_payer),
// with the deposit and the claimed total (svm.rs Channel). A claim carries the channel, an amount and
// a signature only (program.rs settle); the open's memo is a random nonce (buyer.rs). No model name.
// Shown only while this computer's channels are on; it blocks nothing.
export const KEY_PAY_MAKER = "Payment channels are on: if people pay for answers through this card, the payments are recorded on a public blockchain, where anyone can see which peers pay this device, and the running totals. The model's name isn't recorded.";
export const KEY_PAY_HOLDER = "Payment channels are on: if you pay for answers through this card, the payments are recorded on a public blockchain, where anyone can see that this device pays the peer that made the card, and the running totals. The model's name isn't recorded.";
/** Are this computer's payment channels on (as last read)? */
export const channelsOn = () => !!channelSettingsNow()?.enabled;
/** The warning for a key card, for its maker ("maker") or someone who holds it ("holder"); "" while channels are off. */
export function keyPayNote(side) {
  return channelsOn() ? note("warn", "wallet", side === "maker" ? KEY_PAY_MAKER : KEY_PAY_HOLDER) : "";
}
/** The tab's one line when key cards are made or added here (s-cards.js: UI.keyCards); "" otherwise. */
function keyCardsLine() {
  const k = UI.keyCards?.() || { made: 0, added: 0 };
  if (!(k.made + k.added)) return "";
  return note("warn", "key", `You have cards that work as a key (${k.made} made, ${k.added} added). Paying or being paid through them is recorded on a public blockchain like any other channel: anyone can see which peers deal with each other, and the running totals, but not the model's name.`);
}

/** Refresh when the tab is drawn and what it shows is over 20 seconds old. */
function freshen() { if (!queued && Date.now() - loadedAt > 20000) load(); }

/** The providers whose quotes offer channels: provider → { models, min, network, prices, grace?,
 * minTopUp? }, with `prices` the model → { in, out } each asks (micro-USDC for a million tokens),
 * `grace` the channel's grace period in seconds. */
export function channelOffers(prices) {
  const out = {};
  for (const [model, entry] of Object.entries(prices?.models || {})) {
    for (const o of entry.offers || []) {
      if (!o.channels) continue;
      const k = (out[o.provider] ||= { provider: o.provider, models: [], min: Number(o.channels.min_deposit || 0), network: o.channels.network, prices: {} });
      // How long leaving on one's own takes (G7), and the smallest top-up, when the offer says.
      if (Number.isFinite(Number(o.channels.grace_secs)) && o.channels.grace_secs != null) k.grace = Number(o.channels.grace_secs);
      if (Number(o.channels.min_top_up) > 0) k.minTopUp = Number(o.channels.min_top_up);
      k.models.push(model);
      k.prices[model] = { in: Number(o.input_micros) || 0, out: Number(o.output_micros) || 0 };
    }
  }
  return Object.values(out);
}
/** "about 0.0017 SOL": what an open locks in rent, from the wallet read (the chain's own figure) or today's. */
export const rentWords = () => "about " + sol(Number(wallet?.open_rent_lamports) || OPEN_RENT_LAMPORTS);
/** The SOL leaving a channel on one's own takes, in lamports, when the wallet read didn't say: an
 * empty account's rent (329,600), a token account's (754,475) and two fees at the shared priority
 * ceiling (26,000), today's figures on devnet and mainnet. */
export const SOL_TO_LEAVE_LAMPORTS = 1_110_075;
/** The SOL leaving on one's own takes (the chain's figure as the wallet read found it, or today's). */
export const solToLeave = () => Number(wallet?.sol_to_leave_lamports) || SOL_TO_LEAVE_LAMPORTS;
/** The Mainnet Beta's caps (micro-USDC), as the wallet read gives them; the agent's defaults on
 * mainnet when it didn't say; none on devnet. */
export const MAINNET_LIMITS = { max_channel_deposit: 10_000_000, max_wallet_deposit: 25_000_000, max_answer_charge: 500_000, max_price_per_mtok: 50_000_000, max_grace_secs: 172_800 };
export function limits() {
  if (wallet?.limits && typeof wallet.limits === "object") return wallet.limits;
  return settings?.network === "mainnet" ? MAINNET_LIMITS : {};
}
/** "Limits: at most 10.00 USDC in one channel, … A price may be at most …"; "" with no caps (devnet). */
export function limitsWords(l = limits()) {
  if (!(l.max_channel_deposit && l.max_wallet_deposit)) return "";
  const first = `Limits: at most ${usdc(l.max_channel_deposit)} in one channel, ${usdc(l.max_wallet_deposit)} across all your channels${l.max_answer_charge ? `, and ${usdc(l.max_answer_charge)} for one answer` : ""}.`;
  const price = l.max_price_per_mtok ? `a price may be at most ${fmtUsdc(l.max_price_per_mtok)} ${PRICE_UNIT}` : "";
  const grace = l.max_grace_secs ? `a grace period may be at most ${graceWords(l.max_grace_secs)}` : "";
  const second = [price, grace].filter(Boolean).join(", and ");
  return second ? `${first} ${second[0].toUpperCase()}${second.slice(1)}.` : first;
}
/** Where the caps hold (owner, 25 Dec): the app has them on mainnet only. */
const EXPERIMENTAL_SCOPE = "on mainnet while payment channels are experimental";
/** Why a deposit of `micros` to `provider` would pass a cap; "" when it wouldn't (the agent checks again). */
export function capRefusal(provider, micros, l = limits(), rows = mine || []) {
  const held = rows.find((c) => c.seller === provider)?.deposit || 0;
  const all = rows.reduce((n, c) => n + (Number(c.deposit) || 0), 0);
  if (l.max_channel_deposit && held + micros > l.max_channel_deposit) {
    const room = Math.max(0, l.max_channel_deposit - held);
    return held ? `A channel may hold at most ${usdc(l.max_channel_deposit)} ${EXPERIMENTAL_SCOPE}. This one holds ${usdc(held)}, so it takes ${room ? `at most ${usdc(room)} more` : "no more"}.` : `A channel may hold at most ${usdc(l.max_channel_deposit)} ${EXPERIMENTAL_SCOPE}.`;
  }
  if (l.max_wallet_deposit && all + micros > l.max_wallet_deposit) {
    const room = Math.max(0, l.max_wallet_deposit - all);
    return `Your channels may hold at most ${usdc(l.max_wallet_deposit)} together ${EXPERIMENTAL_SCOPE}. They hold ${usdc(all)}, so ${room ? `at most ${usdc(room)} more fits` : "no more fits"}.`;
  }
  return "";
}
/** A grace period in words: "15 minutes", "24 hours", "3 days" (as the deposit question says it). */
export function graceWords(secs) {
  const n = Number(secs) || 0;
  if (n < 3600) return plural(Math.max(1, Math.ceil(n / 60)), "minute");
  if (n > 48 * 3600 && n % 86400 === 0) return plural(n / 86400, "day");
  if (n % 3600 === 0) return plural(n / 3600, "hour");
  return `${(n / 3600).toFixed(1)} hours`;
}
/** "23 hours 10 minutes", "4 minutes", "less than a minute": a time left. */
export function timeLeft(secs) {
  const n = Math.max(0, Math.round(Number(secs) || 0));
  if (n < 60) return "less than a minute";
  const d = Math.floor(n / 86400), h = Math.floor((n % 86400) / 3600), m = Math.floor((n % 3600) / 60);
  // Days only past 48 hours (the beta's longest grace period reads "48 hours", as it is set).
  if (n > 48 * 3600) return h ? `${plural(d, "day")} ${plural(h, "hour")}` : plural(d, "day");
  const hours = Math.floor(n / 3600);
  if (hours) return m ? `${plural(hours, "hour")} ${plural(m, "minute")}` : plural(hours, "hour");
  return plural(m, "minute");
}
/** A chain time (Unix seconds, the Solana network's clock) as this device writes a date and time. */
const chainTime = (unix) => new Date(Number(unix) * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
/**
 * What a refused deposit says, in one plain sentence (G4 and the signed list, WAVE2-T; B4; B5).
 * `e` is the gateway's refusal as `open_payment_channel` passes it on: its body ({ error, code,
 * paused, refusal, reason, min_amount }), whose stable codes say what it is (N5, review 24 Dec), or
 * plain words (an error of the app's own, an older gateway).
 * kind: "paused" (new deposits are paused: the program changed, the list is stale, expired, not
 * watched, or the stop flag is on, here or at the provider; channels already open still pay out,
 * close and leave), "top_up" and "open" (the provider's smallest amounts, from `min_amount`), "cap"
 * (the beta's caps) or "other" (the words as they came, from the provider or this device).
 */
export function depositRefusal(e) {
  const body = e && typeof e === "object" ? e : null;
  const t = String(body ? body.error ?? "" : e ?? "").trim();
  const reason = String(body?.reason || "");
  const least = Number(body?.min_amount) || 0;
  // The pause's own sentence, from "New deposits are …" (this device's) or "new deposits are paused
  // at this provider: …" (the provider's), to the end of "… closed and left.".
  const pausedText = () => { const m = t.match(/new deposits are (paused|refused)\b[\s\S]*?(closed and left\.|$)/i); return sentence(m ? m[0] : t); };
  if (body?.paused || reason === "paused" || reason === "deposits_paused") return { kind: "paused", text: pausedText() };
  if (reason === "below_min_top_up" && least) return { kind: "top_up", micros: least, text: `This provider takes top-ups of at least ${usdc(least)}.` };
  if (reason === "below_min_deposit" && least) return { kind: "open", micros: least, text: `This provider opens channels with at least ${usdc(least)}.` };
  // Words alone: only the pause is told apart (its sentence is the agent's own, either case).
  if (!body && /new deposits are (paused|refused)\b/i.test(t)) return { kind: "paused", text: pausedText() };
  const cap = t.match(/(a channel may hold at most|this wallet's channels may hold at most)[\s\S]*/);
  if (reason === "over_cap" || cap) return { kind: "cap", text: sentence(cap ? cap[0] : t) };
  return { kind: "other", text: sentence(t) };
}
/** A clause as a sentence: a capital first, a full stop last. */
const sentence = (t) => { const x = String(t || "").trim(); if (!x) return ""; const y = x[0].toUpperCase() + x.slice(1); return /[.!?]$/.test(y) ? y : y + "."; };
/**
 * The models whose price rose since a channel with their provider opened (B6), from each open
 * channel's pinned prices and the providers' quotes now: [{ provider, model, pin, now }]. A lower
 * price is paid as it is, so it isn't listed.
 */
export function priceRaises(rows = mine || [], quotes = offers) {
  const out = [];
  for (const c of rows) {
    if (c.state && c.state !== "open") continue;
    const pins = c.pinnedPrices || {}, o = quotes.find((x) => x.provider === c.seller);
    if (!o || !Object.keys(pins).length) continue;
    for (const [model, now] of Object.entries(o.prices || {})) {
      const pin = pins[model];
      const was = pin ? { in: Number(pin.input_micros) || 0, out: Number(pin.output_micros) || 0 } : null;
      if (!was ? now.in || now.out : now.in > was.in || now.out > was.out) out.push({ provider: c.seller, model, pin: was, now });
    }
  }
  return out;
}
/** The public mainnet endpoint: shared and rate-limited, so warned about on mainnet (G3). */
export const PUBLIC_MAINNET_HOST = "api.mainnet-beta.solana.com";
/** The addresses in the endpoint setting, in the order tried (commas or spaces between them). */
export const endpointList = (rpc) => String(rpc || "").split(/[\s,]+/).map((x) => x.trim()).filter(Boolean);
/** Does this mainnet setting use the public endpoint? */
export const usesPublicMainnet = (network, rpc) => network === "mainnet" && endpointList(rpc).some((u) => rpcHost(u).split(":")[0].toLowerCase() === PUBLIC_MAINNET_HOST);
export const PUBLIC_ENDPOINT_WORDS = "The public Solana endpoint is shared and rate-limited, so channel transactions can fail or wait. Put your own endpoint first: the others are tried in turn.";
/** The wallet holds less SOL than leaving a channel on one's own takes: the sentence, or "". */
export function lowSolWords(w = wallet) {
  const have = w?.lamports, need = Number(w?.sol_to_leave_lamports) || SOL_TO_LEAVE_LAMPORTS;
  if (have == null || have >= need) return "";
  return `This wallet holds ${sol(have)}, less than leaving a channel on your own takes (about ${sol(need)}). Add a little SOL to it.`;
}
/**
 * The close question's first sentence, from what the chain says the provider has claimed (`claimed`,
 * null when it couldn't be read) against what is spent: it has claimed, or will claim as it closes.
 */
export function closeWords(c) {
  const spent = Number(c?.spent) || 0, claimed = c?.claimed == null ? null : Number(c.claimed) || 0;
  let first;
  if (!spent) first = "Nothing has been spent from it.";
  else if (claimed == null) first = `The provider claims what you've spent (${usdc(spent)}), if it hasn't already.`;
  else if (claimed >= spent) first = `The provider has already claimed what you've spent (${usdc(spent)}).`;
  else if (claimed > 0) first = `The provider has claimed ${usdc(claimed)} of what you've spent (${usdc(spent)}), and will claim the rest as the channel closes.`;
  else first = `The provider will claim what you've spent (${usdc(spent)}) as the channel closes.`;
  return `${first} ${usdc(c?.remaining)} comes back to your wallet. You can open a new channel any time.`;
}
const updating = (part) => (reading[part] ? html`<span class="row tight sm sub nw" role="status"><span class="spin"></span>Updating…</span>` : "");

const usdc = (micros) => (micros == null ? "—" : fmtUsdc(micros) + " USDC");
const sol = (lamports) => (lamports == null ? "—" : (lamports / 1e9).toFixed(4) + " SOL");
// Mainnet is real USDC, experimental and capped; devnet is the test network (item 9; owner, 25 Dec).
export const MAINNET_LABEL = "Real USDC · x402 on Solana · experimental";
const netPill = (n) => (n === "mainnet" ? html`<span class="pill warn" title="${"Solana mainnet. " + (limitsWords() || "Payment channels on mainnet are experimental, with low limits.")}">${MAINNET_LABEL}</span>` : pill("Test network: no real money", "ok"));
/** The tag on payment channels, on either network: on the Wallet's tab and in the open dialog (owner, 25 Dec).
 * Not a Planned part, so a build without them (OH_HIDE_PLANNED=1) shows it too. */
export const experimentalPill = () => html` <span class="pill warn" style="height:18px" title="Payment channels are experimental.">Experimental</span>`;

// ── the tab ──
export function walletChannels() {
  freshen();
  if (!settings) return html`<div class="panel pad">${loadErr ? note("warn", "warn", `Payment channels couldn't be read: ${loadErr}`) : html`<span class="sub">Loading…</span>`}</div>`;
  if (!settings.enabled) return setUp();
  return html`<div class="col wide">${keyCardsLine()}${walletPanel()}${paying()}${beingPaid()}
  <p class="sm sub">A channel's money stays in the channel's own account on the Solana network until it is paid out; OpenHydra holds no one's funds. Each answer is paid after it is given, for exactly the tokens it took at the provider's price, and this device and the peer both sign what was paid.</p></div>`;
}

function setUp() {
  return html`<div class="col wide"><div class="panel pad col">
    <h3>Pay for answers, and be paid for yours</h3>
    <p class="sub">Some providers ask a price for their models. To use them, put some USDC into a <b>payment channel</b> with the provider, once. Each answer is then paid after you get it, for exactly what it cost, and what you don't spend comes back when you close the channel. Sharing your own models works the same way the other round: people who use them pay you through channels.</p>
    <dl class="kv sm"><dt>What you need</dt><dd>A Solana wallet as a keypair file (made by <span class="mono">solana-keygen</span>) with USDC in it to pay, or a little SOL to be paid (it pays the network fees of the channels people open with you).</dd>
    <dt>Start safely</dt><dd>The test network (devnet) is the default: its USDC isn't real money.</dd></dl>
    <div class="row"><button class="btn pri sm" data-act="modal" data-arg="chset">${ic("wallet")}Set up payment channels</button></div></div>
    ${theirs.length ? beingPaid() : ""}</div>`;
}

function walletPanel() {
  const w = wallet;
  const restart = (!running("gateway") ? note("warn", "warn", "The local API isn't running: start it to see and use your channels.") : "");
  return html`<div class="panel pad col"><div class="row"><h3>Wallet</h3>${netPill(settings.network)}<span class="grow"></span>${updating("wallet")}
    <button class="btn sm out" data-act="chRefresh" ${queued ? html`disabled` : ""}>${ic("refresh")}Refresh</button><button class="btn sm out" data-act="modal" data-arg="chset">${ic("gear")}Settings</button></div>
    ${w?.address ? html`<dl class="kv"><dt>Address</dt><dd><span class="mono">${w.address}</span> ${copyIc(w.address)}</dd><dt>USDC</dt><dd class="num">${usdc(w.usdc_micros)}</dd><dt>SOL</dt><dd class="num">${sol(w.lamports)} <span class="sm dim">for network fees</span></dd></dl>` : ""}
    ${w?.error ? note("warn", "warn", `The wallet couldn't be read from the network: ${w.error}`) : ""}${restart}
    ${lowSolWords(w) ? note("warn", "warn", lowSolWords(w)) : ""}
    ${settings.network === "mainnet" && limitsWords() ? html`<span class="sm sub">${limitsWords()}</span>` : ""}
    ${usesPublicMainnet(settings.network, settings.rpc) ? note("warn", "warn", PUBLIC_ENDPOINT_WORDS) : ""}</div>`;
}

/** A channel row's state, beside its provider: opening, leaving (and when the rest is back), closed. */
function rowState(c) {
  if (c.state === "opening") return html` <span class="pill info" title="The deposit was sent and the Solana network hasn't confirmed it yet. This device checks by itself."><span class="spin"></span>Opening…</span>`;
  if (c.state === "leaving") {
    const ends = Number(c.leaveEndsAt), left = ends ? ends - Date.now() / 1000 : 0;
    return html` <span class="pill warn" title="${ends ? "The grace period ends " + chainTime(ends) + " by the Solana network's clock." : "The grace period is over."}">${left > 60 ? `Leaving · about ${timeLeft(left)} left` : "Leaving · ready"}</span>`;
  }
  if (c.state === "closing") return html` <span class="pill" title="The Solana network no longer shows this channel. This device checks again a few times before it forgets it.">Closed</span>`;
  return "";
}
/** A row's buttons, by its state: an open channel tops up, closes, or is left on one's own. */
function rowActs(c) {
  const busy = closing[c.seller], off = busy ? html`disabled` : "";
  if (c.state === "opening") return html`<button class="btn sm out" disabled>Top up</button> <button class="btn sm gh" disabled>Close</button>`;
  if (c.state === "leaving") return html`<button class="btn sm out" data-act="modal" data-arg="${"chleave|" + c.seller}">Leaving…</button>`;
  if (c.state === "closing") return "";
  return html`<button class="btn sm out" data-act="modal" data-arg="${"chopen|" + c.seller}" ${off}>Top up</button> <button class="btn sm gh" data-act="chClose" data-arg="${c.seller}" ${off}>${busy === "closing" ? html`<span class="spin"></span>Closing…` : busy ? "Checking…" : "Close"}</button> <button class="btn sm gh" data-act="modal" data-arg="${"chleave|" + c.seller}" title="Leave without the provider, for when it doesn't answer or won't close the channel" ${off}>Leave…</button>`;
}
/** The price-raised banners (B6): one per model whose price rose since its channel opened. */
function raisedNotes() {
  return priceRaises().map((r, i) => {
    const changed = quoteChanged[r.provider + "|" + r.model];
    const was = r.pin ? `Your channel opened at ${priceWords(r.pin)}.` : "It had no price when your channel opened.";
    return note("warn", "wallet", html`<b class="mname">${r.model}</b> at <span class="mono" title="${r.provider}">${peerShort(r.provider)}</span> now asks ${priceWords(r.now)}. ${was} This device doesn't pay the new price until you accept it.${changed ? html`<br><span class="sm">The quote changed while you accepted it: ${changed}. The figures here are its price now.</span>` : ""}`,
      html`<button class="btn sm out" data-act="chAcceptPrice" data-arg="${String(i)}">Accept the new price</button>`);
  });
}
/** What is said over the channels when new deposits are paused (the program pin or the signed list). */
const pausedNote = () => (depositsPaused ? note("warn", "pause", depositsPaused) : "");
/** The quiet line for records of another network kept in this network's file (B3). */
const asideLine = () => (aside ? moreP("channels.aside", `This device's channel file also keeps ${plural(aside, "record")} of another network, or that it can't read.`, "They are kept as they are and not used here. Switch Settings to that network to see its channels.", { cls: "sm sub pad", name: "records of another network" }) : "");
/** A close the provider didn't do: leaving on one's own is offered for that channel. */
function closeFailedNotes() {
  return Object.entries(closeFailed).filter(([seller]) => (mine || []).some((c) => c.seller === seller && (!c.state || c.state === "open"))).map(([seller, why]) =>
    note("warn", "warn", html`The provider <span class="mono" title="${seller}">${peerShort(seller)}</span> didn't close the channel: ${why}. You can leave on your own.`, html`<button class="btn sm out" data-act="modal" data-arg="${"chleave|" + seller}">Leave on your own</button>`));
}

function paying() {
  const rows = mine || [];
  const offer = offers.length ? html`<button class="btn sm pri" data-act="modal" data-arg="chopen" ${running("gateway") ? "" : html`disabled`}>${ic("plus")}Open a channel</button>` : "";
  const none = lookingForProviders()
    ? html`<div class="empty" aria-busy="true"><span class="ei"><span class="spin"></span></span><b>Looking for providers</b><p>Asking the peers this device knows of whether they take payment through channels. It can take a minute after the local API starts.</p></div>`
    : empty("wallet", "No channels yet", offers.length ? `${plural(offers.length, "provider")} you know of take${offers.length === 1 ? "s" : ""} payment through channels. Open one to use their priced models.` : "No provider you know of takes payment through channels yet. Their priced models aren't offered to you until you have a channel with them.");
  const notes = [pausedNote(), ...raisedNotes(), ...closeFailedNotes()].filter(Boolean);
  return html`<div class="panel"><div class="phd"><h3>Paying</h3><span class="sm sub">Channels this device pays from</span><span class="grow"></span>${rows.length ? updating("paying") : ""}${offer}</div>
    ${notes.length ? html`<div class="col pad">${notes}</div>` : ""}
    ${rows.length ? html`<div class="tw"><table><thead><tr><th>Provider</th><th class="n">Put in</th><th class="n">Spent</th><th class="n">Left</th><th class="n" title="Signed for, but not yet confirmed by the provider">Not yet confirmed</th><th></th></tr></thead><tbody>${rows.map((c) => {
      const busy = closing[c.seller] || c.state === "opening";
      return html`<tr ${busy ? html`aria-busy="true"` : ""}>
      <td><span class="mono" title="${c.seller}">${peerShort(c.seller)}</span> ${copyIc(c.seller)}${rowState(c)}</td><td class="n">${usdc(c.deposit)}</td><td class="n">${usdc(c.spent)}</td><td class="n">${usdc(c.remaining)}</td><td class="n">${c.atRisk ? usdc(c.atRisk) : "—"}</td>
      <td class="n nw">${rowActs(c)}</td></tr>`;
    })}</tbody></table></div>`
    : none}${asideLine()}</div>`;
}

function beingPaid() {
  if (!theirs.length) return settings?.enabled ? html`<div class="panel"><div class="phd"><h3>Being paid</h3></div>${empty("share", "No one pays you through a channel yet", "When you share a model with a price and someone opens a channel with this device, it shows here. The money is claimed and paid out to you by itself.")}</div>` : "";
  const owed = (c) => (c.claimed == null ? null : Math.max(0, c.charged - c.claimed));
  const total = theirs.reduce((n, c) => n + (owed(c) || 0), 0);
  const stat = { open: ["Open", "ok"], closing: ["Closing", "warn"], sealed: ["Closed", ""], distributed: ["Paid out", ""] };
  return html`<div class="panel"><div class="phd"><h3>Being paid</h3><span class="sm sub">Channels paying this device's shared models</span><span class="grow"></span>${total ? pill(`${usdc(total)} to claim`, "ok") : ""}</div>
    <div class="tw"><table><thead><tr><th>Channel</th><th>Paid by</th><th class="n">Put in</th><th class="n">Earned</th><th class="n">Claimed</th><th>State</th></tr></thead><tbody>${theirs.map((c) => {
      const s = stat[c.status] || [c.status || "Unknown", ""];
      return html`<tr><td><span class="mono" title="${c.channel}">${c.channel.slice(0, 8)}…</span> ${copyIc(c.channel)}</td><td><span class="mono" title="${c.buyer}">${c.buyer.slice(0, 8)}…</span></td><td class="n">${usdc(c.deposit)}</td><td class="n">${usdc(c.charged)}</td><td class="n">${usdc(c.claimed)}</td><td>${pill(s[0], s[1])}</td></tr>`;
    })}</tbody></table></div>
    <p class="sm sub pad">What you've earned is claimed on the network once it reaches your threshold, and at once when the person paying closes the channel.</p></div>`;
}

// ── settings ──
let setRef = null, setBusy = false;
UI.modals.chset = () => {
  if (S.modal && S.modal !== setRef) {   // just opened
    setRef = S.modal;
    const s = settings || {};
    S.chForm = { enabled: true, network: s.network || "devnet", rpc: s.rpc || "https://api.devnet.solana.com", wallet: s.wallet || "", pay_to: s.pay_to || "", min_deposit: s.min_deposit || "1.00", claim_at: s.claim_at || "0.10", grace_h: String(Math.round((s.grace_secs || 86400) / 3600)), err: "" };
  }
  const f = S.chForm, was = settings?.enabled;
  return {
    t: "Payment channels", label: "Payment channel settings",
    b: html`<div class="col">
      ${setrow("Payment channels", "Pay for priced answers, and be paid for yours.", swAct(f.enabled, "chFormToggle", "", "Payment channels"))}
      ${fld("Network", segAct("chnet", f.network, "chFormNet", [["devnet", "Test network"], ["mainnet", MAINNET_LABEL]]), f.network === "mainnet" ? "Solana mainnet: real USDC. " + limitsWords(MAINNET_LIMITS) : "Solana devnet: its USDC isn't real money.")}
      ${fld("Solana endpoints", inp("chForm.rpc", "https://api.devnet.solana.com", { filter: true, label: "Solana endpoints" }), "The address of a Solana node the app reads and sends through. Several, separated by commas, are tried in turn.")}
      ${usesPublicMainnet(f.network, f.rpc) ? note("warn", "warn", PUBLIC_ENDPOINT_WORDS) : ""}
      ${fld("Wallet keypair file", inp("chForm.wallet", "/Users/you/.config/solana/id.json", { filter: true }), html`The file <span class="mono">solana-keygen new</span> writes. It stays on this device.`)}
      ${f.network === "mainnet" ? note("warn", "key", "Use a wallet kept for this, holding only what you mean to spend: its key is a plain file on this device.") : ""}
      <details><summary class="sm">Being paid</summary><div class="col" style="margin-top:8px">
        ${fld("Pay out to", inp("chForm.pay_to", "This wallet", { filter: true }), "Another Solana address of yours, or leave it empty.")}
        <div class="g3">${fld("Smallest deposit (USDC)", inp("chForm.min_deposit", "1.00", { filter: true }), `You pay each channel's rent, ${rentWords()}. It comes back when the channel closes.`)}${fld("Claim at (USDC)", inp("chForm.claim_at", "0.10", { filter: true }), "Claims cost network fees.")}${fld("Grace period (hours)", inp("chForm.grace_h", "24", { filter: true }), f.network === "mainnet" ? "Your time to claim when someone leaves without you. At most 48 on mainnet while payment channels are experimental." : "Your time to claim when someone leaves without you.")}</div></div></details>
      ${f.err ? note("warn", "warn", f.err) : ""}</div>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button>${was ? html`<button class="btn sm out" data-act="chSave" data-arg="off" ${setBusy ? html`disabled` : ""}>Switch off</button>` : ""}<span class="grow"></span><button class="btn sm pri" data-act="chSave" ${setBusy ? html`disabled` : ""}>Save and restart</button>`,
  };
};

/** What the form becomes, checked here as the app checks it; null with `f.err` set when it isn't right. */
export function formToSettings(f, off = false) {
  const hours = Number(f.grace_h);
  if (!off) {
    if (!String(f.wallet || "").trim()) { f.err = "Give the wallet's keypair file."; return null; }
    if (parseUsdc(f.min_deposit) == null || parseUsdc(f.claim_at) == null) { f.err = "Write amounts as plain USDC, such as 1.00."; return null; }
    if (!(hours >= 0.25 && hours <= 720)) { f.err = "The grace period is 15 minutes to 30 days."; return null; }
    if (f.network === "mainnet" && hours > 48) { f.err = "The grace period is at most 48 hours on mainnet while payment channels are experimental."; return null; }
    if (!endpointList(f.rpc).length) { f.err = "Give the address of a Solana endpoint."; return null; }
  }
  return { enabled: !off && !!f.enabled, network: f.network === "mainnet" ? "mainnet" : "devnet", rpc: String(f.rpc || "").trim(), wallet: String(f.wallet || "").trim(), pay_to: String(f.pay_to || "").trim(), min_deposit: String(f.min_deposit || "1.00").trim(), claim_at: String(f.claim_at || "0.10").trim(), grace_secs: Math.round((hours || 24) * 3600) };
}

/** Restart the local API and sharing (whichever run) so they take up the saved settings. */
async function restartRoles() {
  if (running("gateway")) { await call("stop_gateway"); await call("start_gateway"); }
  if (running("provider")) await call("restart_provider");
}

// ── opening, topping up ──
/** A provider's rate for each of its priced models, one line each (a few at most). */
function rateLines(o) {
  const ms = o.models.slice(0, 4);
  return html`${ms.map((m, k) => html`${k ? html`<br>` : ""}<span class="mname">${m}</span>: ${o.prices?.[m] ? priceWords(o.prices[m]) : "priced"}`)}${o.models.length > ms.length ? html`<br>and ${plural(o.models.length - ms.length, "more model")}` : ""}`;
}
/** "5.00 USDC buys about 250,000 tokens at this rate (an estimate)": at the dearest rate among the
 * provider's models; "" when there is no rate to go by. */
export function openEstimate(o, micros) {
  const rates = Object.values(o?.prices || {});
  if (!rates.length || !(micros > 0)) return "";
  const dearestRate = rates.reduce((a, b) => (Math.max(b.in, b.out) > Math.max(a.in, a.out) ? b : a));
  const n = tokensFor(micros, dearestRate);
  if (n == null) return "";
  return `${usdc(micros)} buys ${aboutTokens(n)} tokens${rates.length > 1 ? " at its dearest rate" : " at this rate"}. An estimate.`;
}
/** The prices an open's dialog shows for offer `o`, as the agent's open takes them:
 * model → { input_micros, output_micros } (micro-USDC for a million tokens). */
export function shownPrices(o) {
  const out = {};
  for (const [m, p] of Object.entries(o?.prices || {})) out[m] = { input_micros: Number(p.in) || 0, output_micros: Number(p.out) || 0 };
  return out;
}
let openRef = null, openBusy = false;
UI.modals.chopen = (seller) => {
  if (S.modal && S.modal !== openRef) {
    openRef = S.modal;
    S.chOpenForm = { provider: seller || offers[0]?.provider || "", amount: "", err: "" };
  }
  const f = S.chOpenForm, row = (mine || []).find((c) => c.seller === f.provider), topUp = !!row;
  const o = offers.find((x) => x.provider === f.provider), min = topUp ? 0 : o?.min || 0;
  // The provider's smallest top-up, when its offer says or a refusal told it (B5).
  const topMin = topUp ? o?.minTopUp || minTopUp[f.provider] || 0 : 0;
  const grace = o?.grace ?? row?.graceSecs;
  const lim = limitsWords();
  const choices = offers.map((x) => [x.provider, `${peerShort(x.provider)} · ${x.models.slice(0, 3).join(", ")}${x.models.length > 3 ? "…" : ""}`]);
  // R9-2 (fix round 11): the prices this dialog shows go with the open, so the agent refuses it
  // (`price_rose`) when the provider asks more now than what was shown. A top-up pins no price.
  f.shown = !topUp && o ? shownPrices(o) : null;
  const est = openEstimate(o, parseUsdc(f.amount) || min || 5_000_000);
  return {
    t: topUp ? "Top up a channel" : "Open a payment channel", label: "Open a payment channel", tag: experimentalPill(),
    b: html`<div class="col">
      ${fld("Provider", seller ? html`<span class="mono">${seller}</span>` : sel("chOpenForm.provider", choices, { label: "Provider" }), o ? rateLines(o) : "")}
      ${fld("Amount (USDC)", inp("chOpenForm.amount", min ? fmtUsdc(min) : topMin ? fmtUsdc(topMin) : "5.00", { filter: true, autofocus: true, enter: "chOpen" }), min ? `It opens channels with at least ${usdc(min)}.` : topMin ? `Added to what the channel holds. This provider takes top-ups of at least ${usdc(topMin)}.` : "Added to what the channel holds.")}
      ${est ? html`<span class="sm">${moreLine("channels.open.estimate", est, "An estimate, counting every token at the dearer of the two rates. Each question also sends the chat before it, which counts as input again, so a long chat uses tokens faster.", "the estimate")}</span>` : ""}
      <span class="sm sub">From your wallet${wallet?.usdc_micros != null ? html` (${usdc(wallet.usdc_micros)})` : ""}. It is spent only on this provider's answers; what's left comes back when the channel closes. The provider pays the network fee and the channel's rent (${rentWords()}), which it gets back when the channel closes.</span>
      <span class="sm">${moreLine("channels.open.leave", `If the provider stops answering, you can leave on your own: it takes ${grace != null ? `the channel's grace period of ${graceWords(grace)}` : "the channel's grace period"} and about ${sol(solToLeave())} from this wallet (SOL to leave).`, "Leaving on your own is the fallback for when the provider doesn't answer or won't close the channel. This device asks the Solana network to close it, waits out the grace period, then takes what is left back to your wallet. The SOL pays the network fees and a small amount the wallet must keep.", "leaving on your own")}</span>
      ${lim ? html`<span class="sm">${lim}</span>` : ""}
      ${row?.state === "opening" ? note("info", "info", "A deposit to this provider is still being confirmed by the Solana network. It shows here once it is.") : ""}
      ${f.err ? note("warn", "warn", f.err) : ""}</div>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="chOpen" ${openBusy || row?.state === "opening" ? html`disabled` : ""}>${openBusy ? "Waiting for the network…" : topUp ? "Top up" : "Open the channel"}</button>`,
  };
};

// ── leaving on one's own (B1, G6) ──
/** Read where leaving `seller`'s channel stands (the gateway reads the chain). */
async function readLeave(seller) {
  const l = (leaves[seller] ||= { st: null, busy: false, err: "" });
  if (l.busy) return;
  l.busy = true; render();
  try { l.st = await call("payment_channel_leave_state", { provider: seller }); l.err = ""; }
  catch (e) { l.err = String(e); }
  finally { l.busy = false; render(); }
}
/** "SOL to leave": what it takes, and what the wallet holds or lacks. */
export function solToLeaveWords(st) {
  if (!st) return "";
  const need = Number(st.sol_needed_lamports) || 0, have = Number(st.sol_balance_lamports) || 0, short = Number(st.sol_short_lamports) || 0;
  if (!need) return "None: nothing is left to send.";
  return short ? `About ${sol(need)}. This wallet holds ${sol(have)}: ${sol(short)} short.` : `About ${sol(need)}. This wallet holds ${sol(have)}.`;
}
/** The sentence for the wallet's USDC account, when it isn't simply there to take the refund. */
export function tokenAccountWords(st) {
  if (st?.token_account === "missing") return `Your wallet's USDC account is gone. It is made again as you leave, and its rent (about ${sol(Number(st.account_rent_lamports) || 0)}) is in the SOL above.`;
  if (st?.token_account === "frozen" || st?.token_account === "not_usable") return "Your wallet's USDC account can't take the refund (it is frozen or isn't a plain USDC account), so leaving now would send nothing. Fix the account first.";
  return "";
}
let leaveRef = null, leaveBusy = false;
UI.modals.chleave = (seller) => {
  if (S.modal && S.modal !== leaveRef) {
    leaveRef = S.modal;
    if (seller) readLeave(seller);
  }
  const c = (mine || []).find((x) => x.seller === seller), l = leaves[seller] || {}, st = l.st;
  const phase = st?.phase || (c?.state === "leaving" ? "waiting" : "open");
  const grace = st?.grace_secs ?? c?.graceSecs;
  const rows = st ? html`<dl class="kv">
      <dt>Grace period</dt><dd>${grace != null ? graceWords(grace) : "—"}</dd>
      ${phase === "waiting" && st.ends_at ? html`<dt>Back from</dt><dd>${chainTime(st.ends_at)} <span class="dim">· ${st.seconds_left != null ? `about ${timeLeft(st.seconds_left)} from now` : ""}</span></dd>` : ""}
      ${phase === "ready" ? html`<dt>Back from</dt><dd>Now: the grace period is over.</dd>` : ""}
      <dt>Comes back</dt><dd class="num">at least ${usdc(st.refund_at_least_micros)}</dd>
      <dt>SOL to leave</dt><dd class="num ${Number(st.sol_short_lamports) ? "down" : ""}">${solToLeaveWords(st)}</dd></dl>` : "";
  const lead = phase === "open"
    ? "For when the provider doesn't answer or won't close the channel. This device asks the Solana network to close it, waits out the channel's grace period, then takes what is left back to your wallet."
    : phase === "waiting" ? "This device asked the Solana network to close the channel. The rest comes back once the grace period is over; the app takes it back by itself while the local API runs."
    : phase === "ready" ? "The grace period is over: the rest can be taken back now. The app also does it by itself while the local API runs."
    : "Nothing is left to do: the channel is closed.";
  const acct = tokenAccountWords(st);
  const short = Number(st?.sol_short_lamports) ? `This wallet needs ${sol(Number(st.sol_short_lamports))} more to leave. Add a little SOL to ${wallet?.address || "it"}, then try again.` : "";
  const go = phase === "open" ? html`<button class="btn sm pri" data-act="chLeave" data-arg="${seller}" ${leaveBusy || l.busy || !st ? html`disabled` : ""}>${leaveBusy ? html`<span class="spin"></span>Asking the network…` : "Leave the channel"}</button>`
    : phase === "ready" ? html`<button class="btn sm pri" data-act="chLeaveFinish" data-arg="${seller}" ${leaveBusy ? html`disabled` : ""}>${leaveBusy ? html`<span class="spin"></span>Taking it back…` : "Take it back now"}</button>` : "";
  return {
    t: "Leave on your own", label: "Leave a payment channel on your own",
    b: html`<div class="col">
      <p>${lead}</p>
      ${seller ? html`<span class="sm sub">With <span class="mono">${seller}</span></span>` : ""}
      ${l.busy && !st ? html`<span class="row tight sm sub" role="status"><span class="spin"></span>Reading the channel from the Solana network…</span>` : rows}
      ${short ? note("warn", "warn", short) : ""}
      ${acct ? note("warn", "warn", acct) : ""}
      ${l.err ? note("warn", "warn", `The channel couldn't be read: ${l.err}`) : ""}
      ${moreP("channels.leave.more", "The provider can still claim what you've signed for during the grace period.", "So at least the figure above comes back; usually it is what the row shows as Left. The times are the Solana network's own clock, which can differ from this device's by a few minutes. The SOL pays two network fees and a small amount the wallet must keep.", { cls: "sm sub", name: "leaving on your own" })}</div>`,
    f: html`<button class="btn sm gh" data-act="close">${phase === "open" ? "Cancel" : "Close"}</button><span class="grow"></span>${go}`,
  };
};

Object.assign(UI.acts, {
  chLeave: async (seller) => {
    if (leaveBusy || !seller) return false;
    leaveBusy = true; render();
    const l = (leaves[seller] ||= { st: null, busy: false, err: "" });
    try {
      const r = await call("leave_payment_channel", { provider: seller });
      if (r?.code === "needs_sol") { l.st = r.leaving || l.st; l.err = ""; }
      else { l.st = r?.leaving || l.st; l.err = ""; delete closeFailed[seller]; toast("Leaving: the rest comes back after the grace period"); }
    } catch (e) { if (!isCancelled(e)) l.err = String(e); }
    finally { leaveBusy = false; loadedAt = 0; load(); }
  },
  chLeaveFinish: async (seller) => {
    if (leaveBusy || !seller) return false;
    leaveBusy = true; render();
    const l = (leaves[seller] ||= { st: null, busy: false, err: "" });
    try {
      const r = await call("finish_leaving_payment_channel", { provider: seller });
      if (r?.closed) { S.modal = null; delete leaves[seller]; toast("Taken back: the rest is in your wallet"); }
      else { l.st = r?.leaving || l.st; l.err = r?.code === "grace_period" ? "The grace period isn't over yet." : ""; }
    } catch (e) { if (!isCancelled(e)) l.err = String(e); }
    finally { leaveBusy = false; loadedAt = 0; load(); }
  },
  // B6: pay a provider's raised price for a model, at the figures its quote says now.
  chAcceptPrice: async (i) => {
    const r = priceRaises()[Number(i)];
    if (!r) return false;
    const key = r.provider + "|" + r.model;
    try {
      const a = await call("accept_channel_price", { provider: r.provider, model: r.model, inputMicros: r.now.in, outputMicros: r.now.out });
      if (a?.quote_changed) {
        // The quote moved meanwhile: read it again, so the banner shows the price it is now.
        quoteChanged[key] = String(a.error || "the provider's price is different now");
        await call("model_prices").then((p) => notePrices(p), () => {});
      } else { delete quoteChanged[key]; toast(`Accepted: your channel pays ${priceWords(r.now)} for ${r.model}`); }
    } catch (e) { failToast("Couldn't accept the price", e); }
    finally { loadedAt = 0; load(); }
  },
  chRefresh: () => { loadedAt = 0; priceTries = 0; load(); return false; },
  chFormToggle: () => { S.chForm.enabled = !S.chForm.enabled; },
  chFormNet: (v) => { S.chForm.network = v === "mainnet" ? "mainnet" : "devnet"; if (v === "mainnet" && /devnet/.test(S.chForm.rpc)) S.chForm.rpc = "https://api.mainnet-beta.solana.com"; if (v === "devnet" && /mainnet/.test(S.chForm.rpc)) S.chForm.rpc = "https://api.devnet.solana.com"; },
  chSave: async (arg) => {
    if (setBusy) return false;
    const f = S.chForm, next = formToSettings(f, arg === "off");
    if (!next) return;
    // In a private deployment, switching channels on (or onto another endpoint) is said plainly, once.
    const was = settings || {};
    if (next.enabled && privateDeployment() && (!was.enabled || rpcHost(was.rpc) !== rpcHost(next.rpc))) {
      const host = rpcHost(next.rpc);
      if (!(await confirmAsk({ title: "Payment channels connect outside your private deployment", body: outsideWords(host), yes: "Switch on" }))) return;
    }
    setBusy = true; f.err = ""; render();
    try {
      settings = await call("save_channel_settings", { channels: next });
      S.modal = null;
      await restartRoles();
      toast(next.enabled ? "Payment channels are on" : "Payment channels are off");
    } catch (e) { if (!isCancelled(e)) f.err = String(e); }
    // The price check starts over: the gateway restarted, and asks the providers it knows of at once.
    finally { setBusy = false; loadedAt = 0; resetChannelPrices(); load(); }
  },
  chOpen: async () => {
    if (openBusy) return false;
    const f = S.chOpenForm, micros = parseUsdc(f.amount);
    if (!f.provider) { f.err = "Choose a provider."; return; }
    if (!micros) { f.err = "Write an amount of USDC, such as 5.00."; return; }
    // One open at a time per provider (B2): a deposit still being confirmed isn't sent again.
    if ((mine || []).some((c) => c.seller === f.provider && c.state === "opening")) { f.err = "A deposit to this provider is still being confirmed by the Solana network. It shows here once it is."; return; }
    // The beta's caps, said before asking (the agent refuses them too, before signing: B4).
    const over = capRefusal(f.provider, micros);
    if (over) { f.err = over; return; }
    openBusy = true; f.err = ""; render();
    const refused = (e) => {
      const why = depositRefusal(e);
      if (why.kind === "paused") depositsPaused = why.text;
      if (why.kind === "top_up") minTopUp[f.provider] = why.micros;
      f.err = why.text;
    };
    const topUp = (mine || []).some((c) => c.seller === f.provider && c.state !== "opening");
    try {
      const args = { provider: f.provider, amount: fmtUsdc(micros) };
      if (!topUp && f.shown) args.shownPrices = f.shown;
      const r = await call("open_payment_channel", args);
      // N5: a refusal is the gateway's body, with its codes.
      if (r?.refused) refused(r);
      else {
        S.modal = null;
        depositsPaused = "";
        // B2, N6: sent but not confirmed yet (the gateway's 202): an open is listed as opening until
        // the chain shows it; a top-up is counted once it does.
        toast(!r?.pending ? "The channel holds the deposit"
          : topUp ? "Sent: the Solana network hasn't confirmed the top-up yet. The channel shows it once it does."
          : "Sent: the Solana network hasn't confirmed the deposit yet. The channel shows as Opening… until it does.");
      }
    } catch (e) {
      if (!isCancelled(e)) refused(e);
    }
    finally { openBusy = false; loadedAt = 0; load(); }
  },
  chClose: async (seller) => {
    let c = (mine || []).find((x) => x.seller === seller);
    if (!c || closing[seller]) return false;
    // What the provider has claimed is read from the chain now, so the question says what is so.
    closing[seller] = "checking"; render();
    try { c = (await call("payment_channels", { claimed: true }))?.channels?.find((x) => x.seller === seller) || c; } catch { /* the row as last read */ }
    delete closing[seller]; render();
    const yes = await confirmAsk({ title: "Close this channel?", body: closeWords(c), yes: "Close the channel" });
    if (!yes) return false;
    closing[seller] = "closing"; render();
    try { await call("close_payment_channel", { provider: seller }); delete closeFailed[seller]; toast("Closed: the rest is back in your wallet"); }
    // The provider didn't close it (gone, or it refused): the row offers leaving on one's own (B1).
    catch (e) { if (!isCancelled(e)) { closeFailed[seller] = String(e); toast(`Couldn't close the channel: ${e}`, { err: true, act: "modal", arg: "chleave|" + seller, actLabel: "Leave on your own" }); } }
    // The row stays marked until the list is read again, so it doesn't come back for a moment.
    finally { loadedAt = 0; await load(); delete closing[seller]; render(); }
  },
});
