// Payment channels (x402 batch-settlement on Solana), the Wallet screen's "Payment channels" tab.
//
//   Paying       this computer deposits once into a channel with a provider, from its own wallet;
//                each answer from that provider is then paid after it is given, at its price, by a
//                voucher in the answer's signed receipt. What is left comes back when it closes.
//                (channel_wallet, payment_channels, open_payment_channel, close_payment_channel →
//                the gateway's /v1/openhydra/channels)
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
import { ic, pill, fld, inp, sel, note, empty, copyIc, segAct, swAct, setrow, plural, moreLine } from "./kit.js";
import { fmtUsdc, parseUsdc, priceWords, tokensFor, aboutTokens } from "./prices.js";

defaults({ chForm: {}, chOpenForm: { provider: "", amount: "" } });

// ── what is known ──
let settings = null, wallet = null, mine = null, theirs = [], offers = [], loadedAt = 0, loadErr = "";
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
      part("paying", on ? call("payment_channels") : null, (v, e) => { mine = e ? null : v?.channels ?? null; }),
      part("paid", call("seller_channels"), (v, e) => { theirs = e ? [] : v || []; }),
      part("prices", on ? call("model_prices") : null, (v, e) => notePrices(e ? null : v, !on)),
    ]);
  } catch (e) { loadErr = String(e); }
}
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

/** The providers whose quotes offer channels: provider → { models, min, network, prices }, with
 * `prices` the model → { in, out } each asks (micro-USDC for a million tokens). */
export function channelOffers(prices) {
  const out = {};
  for (const [model, entry] of Object.entries(prices?.models || {})) {
    for (const o of entry.offers || []) {
      if (!o.channels) continue;
      const k = (out[o.provider] ||= { provider: o.provider, models: [], min: Number(o.channels.min_deposit || 0), network: o.channels.network, prices: {} });
      k.models.push(model);
      k.prices[model] = { in: Number(o.input_micros) || 0, out: Number(o.output_micros) || 0 };
    }
  }
  return Object.values(out);
}
/** "about 0.0017 SOL": what an open locks in rent, from the wallet read (the chain's own figure) or today's. */
export const rentWords = () => "about " + sol(Number(wallet?.open_rent_lamports) || OPEN_RENT_LAMPORTS);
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
const netPill = (n) => (n === "mainnet" ? pill("Real money (Solana)", "warn") : pill("Test network: no real money", "ok"));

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
    ${w?.error ? note("warn", "warn", `The wallet couldn't be read from the network: ${w.error}`) : ""}${restart}</div>`;
}

function paying() {
  const rows = mine || [];
  const offer = offers.length ? html`<button class="btn sm pri" data-act="modal" data-arg="chopen" ${running("gateway") ? "" : html`disabled`}>${ic("plus")}Open a channel</button>` : "";
  const none = lookingForProviders()
    ? html`<div class="empty" aria-busy="true"><span class="ei"><span class="spin"></span></span><b>Looking for providers</b><p>Asking the peers this device knows of whether they take payment through channels. It can take a minute after the local API starts.</p></div>`
    : empty("wallet", "No channels yet", offers.length ? `${plural(offers.length, "provider")} you know of take${offers.length === 1 ? "s" : ""} payment through channels. Open one to use their priced models.` : "No provider you know of takes payment through channels yet. Their priced models aren't offered to you until you have a channel with them.");
  return html`<div class="panel"><div class="phd"><h3>Paying</h3><span class="sm sub">Channels this device pays from</span><span class="grow"></span>${rows.length ? updating("paying") : ""}${offer}</div>
    ${rows.length ? html`<div class="tw"><table><thead><tr><th>Provider</th><th class="n">Put in</th><th class="n">Spent</th><th class="n">Left</th><th class="n" title="Signed for, but not yet confirmed by the provider">Not yet confirmed</th><th></th></tr></thead><tbody>${rows.map((c) => {
      const busy = closing[c.seller], off = busy ? html`disabled` : "";
      return html`<tr ${busy ? html`aria-busy="true"` : ""}>
      <td><span class="mono" title="${c.seller}">${peerShort(c.seller)}</span> ${copyIc(c.seller)}</td><td class="n">${usdc(c.deposit)}</td><td class="n">${usdc(c.spent)}</td><td class="n">${usdc(c.remaining)}</td><td class="n">${c.atRisk ? usdc(c.atRisk) : "—"}</td>
      <td class="n nw"><button class="btn sm out" data-act="modal" data-arg="${"chopen|" + c.seller}" ${off}>Top up</button> <button class="btn sm gh" data-act="chClose" data-arg="${c.seller}" ${off}>${busy === "closing" ? html`<span class="spin"></span>Closing…` : busy ? "Checking…" : "Close"}</button></td></tr>`;
    })}</tbody></table></div>`
    : none}</div>`;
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
      ${fld("Network", segAct("chnet", f.network, "chFormNet", [["devnet", "Test network"], ["mainnet", "Real money"]]), f.network === "mainnet" ? "Solana mainnet: USDC here is real money." : "Solana devnet: its USDC isn't real money.")}
      ${fld("Solana endpoint", inp("chForm.rpc", "https://api.devnet.solana.com", { filter: true }), "The address of a Solana node the app reads and sends through.")}
      ${fld("Wallet keypair file", inp("chForm.wallet", "/Users/you/.config/solana/id.json", { filter: true }), html`The file <span class="mono">solana-keygen new</span> writes. It stays on this device.`)}
      <details><summary class="sm">Being paid</summary><div class="col" style="margin-top:8px">
        ${fld("Pay out to", inp("chForm.pay_to", "This wallet", { filter: true }), "Another Solana address of yours, or leave it empty.")}
        <div class="g3">${fld("Smallest deposit (USDC)", inp("chForm.min_deposit", "1.00", { filter: true }), `You pay each channel's rent, ${rentWords()}. It comes back when the channel closes.`)}${fld("Claim at (USDC)", inp("chForm.claim_at", "0.10", { filter: true }), "Claims cost network fees.")}${fld("Grace period (hours)", inp("chForm.grace_h", "24", { filter: true }), "Your time to claim when someone leaves without you.")}</div></div></details>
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
let openRef = null, openBusy = false;
UI.modals.chopen = (seller) => {
  if (S.modal && S.modal !== openRef) {
    openRef = S.modal;
    S.chOpenForm = { provider: seller || offers[0]?.provider || "", amount: "", err: "" };
  }
  const f = S.chOpenForm, topUp = (mine || []).some((c) => c.seller === f.provider);
  const o = offers.find((x) => x.provider === f.provider), min = topUp ? 0 : o?.min || 0;
  const choices = offers.map((x) => [x.provider, `${peerShort(x.provider)} · ${x.models.slice(0, 3).join(", ")}${x.models.length > 3 ? "…" : ""}`]);
  const est = openEstimate(o, parseUsdc(f.amount) || min || 5_000_000);
  return {
    t: topUp ? "Top up a channel" : "Open a payment channel", label: "Open a payment channel",
    b: html`<div class="col">
      ${fld("Provider", seller ? html`<span class="mono">${seller}</span>` : sel("chOpenForm.provider", choices, { label: "Provider" }), o ? rateLines(o) : "")}
      ${fld("Amount (USDC)", inp("chOpenForm.amount", min ? fmtUsdc(min) : "5.00", { filter: true, autofocus: true, enter: "chOpen" }), min ? `It opens channels with at least ${usdc(min)}.` : "Added to what the channel holds.")}
      ${est ? html`<span class="sm">${moreLine("channels.open.estimate", est, "An estimate, counting every token at the dearer of the two rates. Each question also sends the chat before it, which counts as input again, so a long chat uses tokens faster.", "the estimate")}</span>` : ""}
      <span class="sm sub">From your wallet${wallet?.usdc_micros != null ? html` (${usdc(wallet.usdc_micros)})` : ""}. It is spent only on this provider's answers; what's left comes back when the channel closes. The provider pays the network fee and the channel's rent (${rentWords()}), which it gets back when the channel closes.</span>
      ${f.err ? note("warn", "warn", f.err) : ""}</div>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="chOpen" ${openBusy ? html`disabled` : ""}>${openBusy ? "Waiting for the network…" : topUp ? "Top up" : "Open the channel"}</button>`,
  };
};

Object.assign(UI.acts, {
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
    openBusy = true; f.err = ""; render();
    try {
      await call("open_payment_channel", { provider: f.provider, amount: fmtUsdc(micros) });
      S.modal = null;
      toast("The channel holds the deposit");
    } catch (e) { if (!isCancelled(e)) f.err = String(e); }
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
    try { await call("close_payment_channel", { provider: seller }); toast("Closed: the rest is back in your wallet"); }
    catch (e) { failToast("Couldn't close the channel", e); }
    // The row stays marked until the list is read again, so it doesn't come back for a moment.
    finally { loadedAt = 0; await load(); delete closing[seller]; render(); }
  },
});
