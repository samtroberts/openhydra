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
import { ic, pill, fld, inp, sel, note, empty, copyIc, segAct, swAct, setrow, plural } from "./kit.js";
import { fmtUsdc, parseUsdc } from "./prices.js";

defaults({ chForm: {}, chOpenForm: { provider: "", amount: "" } });

// ── what is known ──
let settings = null, wallet = null, mine = null, theirs = [], offers = [], loadedAt = 0, loadErr = "";
// Reads run one after another, each after the ones asked for before it: a read asked for after a
// change (an open, a save) never answers with what an earlier read found.
let chain = Promise.resolve(), queued = 0;
const running = (role) => !!state?.[role]?.status?.running;

/** Read everything the tab shows (each part on its own: one failing doesn't hide the rest), after
 * any read already asked for. */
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
    const [w, m, t, p] = await Promise.allSettled([
      on ? call("channel_wallet") : null,
      on ? call("payment_channels") : null,
      call("seller_channels"),
      on ? call("model_prices") : null,
    ]);
    wallet = w.status === "fulfilled" ? w.value : { error: String(w.reason) };
    mine = m.status === "fulfilled" ? m.value?.channels ?? null : null;
    theirs = t.status === "fulfilled" ? t.value || [] : [];
    offers = channelOffers(p.status === "fulfilled" ? p.value : null);
  } catch (e) { loadErr = String(e); }
}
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

/** The providers whose quotes offer channels: provider → { models, min, network }. */
export function channelOffers(prices) {
  const out = {};
  for (const [model, entry] of Object.entries(prices?.models || {})) {
    for (const o of entry.offers || []) {
      if (!o.channels) continue;
      const k = (out[o.provider] ||= { provider: o.provider, models: [], min: Number(o.channels.min_deposit || 0), network: o.channels.network });
      k.models.push(model);
    }
  }
  return Object.values(out);
}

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
  return html`<div class="panel pad col"><div class="row"><h3>Wallet</h3>${netPill(settings.network)}<span class="grow"></span>
    <button class="btn sm out" data-act="chRefresh" ${queued ? html`disabled` : ""}>${ic("refresh")}Refresh</button><button class="btn sm out" data-act="modal" data-arg="chset">${ic("gear")}Settings</button></div>
    ${w?.address ? html`<dl class="kv"><dt>Address</dt><dd><span class="mono">${w.address}</span> ${copyIc(w.address)}</dd><dt>USDC</dt><dd class="num">${usdc(w.usdc_micros)}</dd><dt>SOL</dt><dd class="num">${sol(w.lamports)} <span class="sm dim">for network fees</span></dd></dl>` : ""}
    ${w?.error ? note("warn", "warn", `The wallet couldn't be read from the network: ${w.error}`) : ""}${restart}</div>`;
}

function paying() {
  const rows = mine || [];
  const offer = offers.length ? html`<button class="btn sm pri" data-act="modal" data-arg="chopen" ${running("gateway") ? "" : html`disabled`}>${ic("plus")}Open a channel</button>` : "";
  return html`<div class="panel"><div class="phd"><h3>Paying</h3><span class="sm sub">Channels this device pays from</span><span class="grow"></span>${offer}</div>
    ${rows.length ? html`<div class="tw"><table><thead><tr><th>Provider</th><th class="n">Put in</th><th class="n">Spent</th><th class="n">Left</th><th class="n" title="Signed for, but not yet confirmed by the provider">Not yet confirmed</th><th></th></tr></thead><tbody>${rows.map((c) => html`<tr>
      <td><span class="mono" title="${c.seller}">${peerShort(c.seller)}</span> ${copyIc(c.seller)}</td><td class="n">${usdc(c.deposit)}</td><td class="n">${usdc(c.spent)}</td><td class="n">${usdc(c.remaining)}</td><td class="n">${c.atRisk ? usdc(c.atRisk) : "—"}</td>
      <td class="n"><button class="btn sm out" data-act="modal" data-arg="${"chopen|" + c.seller}">Top up</button> <button class="btn sm gh" data-act="chClose" data-arg="${c.seller}">Close</button></td></tr>`)}</tbody></table></div>`
    : empty("wallet", "No channels yet", offers.length ? `${plural(offers.length, "provider")} you know of take${offers.length === 1 ? "s" : ""} payment through channels. Open one to use their priced models.` : "No provider you know of takes payment through channels yet. Their priced models aren't offered to you until you have a channel with them.")}</div>`;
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
        <div class="g3">${fld("Smallest deposit (USDC)", inp("chForm.min_deposit", "1.00", { filter: true }), "Each channel holds about 0.0047 SOL of yours until it closes.")}${fld("Claim at (USDC)", inp("chForm.claim_at", "0.10", { filter: true }), "Claims cost network fees.")}${fld("Grace period (hours)", inp("chForm.grace_h", "24", { filter: true }), "Your time to claim when someone leaves without you.")}</div></div></details>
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
let openRef = null, openBusy = false;
UI.modals.chopen = (seller) => {
  if (S.modal && S.modal !== openRef) {
    openRef = S.modal;
    S.chOpenForm = { provider: seller || offers[0]?.provider || "", amount: "", err: "" };
  }
  const f = S.chOpenForm, topUp = (mine || []).some((c) => c.seller === f.provider);
  const o = offers.find((x) => x.provider === f.provider), min = topUp ? 0 : o?.min || 0;
  const choices = offers.map((x) => [x.provider, `${peerShort(x.provider)} · ${x.models.slice(0, 3).join(", ")}${x.models.length > 3 ? "…" : ""}`]);
  return {
    t: topUp ? "Top up a channel" : "Open a payment channel", label: "Open a payment channel",
    b: html`<div class="col">
      ${fld("Provider", seller ? html`<span class="mono">${seller}</span>` : sel("chOpenForm.provider", choices, { label: "Provider" }), o ? `Its priced models: ${o.models.join(", ")}` : "")}
      ${fld("Amount (USDC)", inp("chOpenForm.amount", min ? fmtUsdc(min) : "5.00", { filter: true, autofocus: true, enter: "chOpen" }), min ? `It opens channels with at least ${usdc(min)}.` : "Added to what the channel holds.")}
      <span class="sm sub">From your wallet${wallet?.usdc_micros != null ? html` (${usdc(wallet.usdc_micros)})` : ""}. It is spent only on this provider's answers; what's left comes back when the channel closes. The provider pays the network fee.</span>
      ${f.err ? note("warn", "warn", f.err) : ""}</div>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="chOpen" ${openBusy ? html`disabled` : ""}>${openBusy ? "Waiting for the network…" : topUp ? "Top up" : "Open the channel"}</button>`,
  };
};

Object.assign(UI.acts, {
  chRefresh: () => { loadedAt = 0; load(); return false; },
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
    finally { setBusy = false; loadedAt = 0; load(); }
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
    const c = (mine || []).find((x) => x.seller === seller);
    if (!c) return false;
    const yes = await confirmAsk({ title: "Close this channel?", body: `The provider claims what you've spent (${usdc(c.spent)}) and ${usdc(c.remaining)} comes back to your wallet. You can open a new channel any time.`, yes: "Close the channel" });
    if (!yes) return false;
    try { await call("close_payment_channel", { provider: seller }); toast("Closed: the rest is back in your wallet"); }
    catch (e) { failToast("Couldn't close the channel", e); }
    finally { loadedAt = 0; load(); }
  },
});
