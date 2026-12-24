// Wallet and usage: what this computer has given and taken, counted in tokens and in credits.
//
//   Summary   net credits, tokens served and used, give-to-get; the served-and-used chart
//             (24 hours, 7 days, 30 days) from the hourly buckets in ../stats.js; how credits work.
//   History   the node's recent transactions (snap.transfers.recent): one row per co-signed receipt,
//             or per answer paid in USDC from a payment channel ("paid", with the USDC and the tokens
//             each way), with filters, search, and the visible rows as CSV on the clipboard. An
//             answer this device refused to pay (its receipt `payment_refused`, B6: over the
//             per-answer ceiling, more input than the question holds, a price not agreed) is a
//             "Not paid" row, from the answers' receipts the local API keeps while it runs.
//   Payment channels  paying for priced answers, and being paid for this computer's (./s-channels.js).
//   Buy credits, Payouts, the spending limit   not built: drawn as designed, inert, example values.
//
// Nothing here is money, except the Payment channels tab. Elsewhere the figures outside a Planned
// block are real token and credit counts.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { snap } from "../state.js";
import { store } from "../storage.js";
import { peerShort } from "../dom.js";
import { statsSeries } from "../stats.js";
import { displayModelName } from "../models.js";
import { relTime, fmtUptime, CREDITS_NOTE, SIZE_TIERS, TRUSTED_CAP, creditRate, creditsFor } from "../format.js";
import { mean, tpsSamples, rttSamples } from "../telemetry.js";
import { S, UI, defaults, render, toast, failToast } from "./core.js";
import { fmtUsdc } from "./prices.js";
import { ic, tech, planned, plannedInline, plannedScreen, plannedTag, pill, swAct, optAct, inp, fld, setrow, note, empty, code, copyIc, copyBtn, tabs, segAct, barChart, mlogo, fmtN, plural, tabItems, moreP, moreNote, hidePlanned } from "./kit.js";
import { wallet } from "./live.js";
import { walletChannels, channelSettingsNow, experimentalPill } from "./s-channels.js";

// The chart's ranges: S.range value -> [the key ../stats.js takes, the words in the heading].
const RANGES = { d: ["24h", "last 24 hours"], w: ["7d", "last 7 days"], m: ["30d", "last 30 days"] };
// The range is remembered where the older interface kept it.
const savedRange = Object.keys(RANGES).find((k) => RANGES[k][0] === (store.get("oh_chartrange", null) || {}).activity);

// The tabs, [id, label, planned?]: the tab row and the sidebar's sub-items both use this list.
export const WALLET_TABS = [["summary", "Summary"], ["history", "History"], ["channels", "Payment channels"], ["buy", "Buy credits", true], ["payouts", "Payouts", true]];
UI.sideTabs.wallet = { key: "walletTab", tabs: WALLET_TABS };
defaults({ walletTab: "summary", lf: "all", lq: "", lmore: false, range: "w" });
if (savedRange) S.range = savedRange;

// ── numbers ──
/** +1.2k / −340 / 0, compact. */
const signed = (n) => { n = Math.round(+n || 0); return (n > 0 ? "+" : n < 0 ? "−" : "") + fmtN(Math.abs(n)); };
/** +1,234 / −340 / 0, in full. */
const signedFull = (n) => { n = Math.round(+n || 0); return (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n).toLocaleString(); };
const whenFull = (ms) => new Date(ms).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

// ── group members' names (to show a name instead of an id in the history) ──
let swarms = [], swarmsAt = 0, swarmsBusy = false;
async function loadSwarms() {
  if (swarmsBusy) return;
  swarmsBusy = true;
  try { swarms = (await call("list_swarms")) || []; } catch { /* keep the last list */ }
  swarmsAt = Date.now(); swarmsBusy = false;
}
(UI.boot ||= []).push(loadSwarms);
/** Re-read the groups when the list is old (started while drawing; paints when it lands). */
function refreshNames() { if (!swarmsBusy && Date.now() - swarmsAt > 15000) loadSwarms().then(render); }
/**
 * Peer id -> { name, group } for the members of groups this computer owns. A "used" row names the
 * provider by its OpenHydra id, a "served" row by its network id: the provider list joins the two.
 */
function memberNames() {
  const byOh = {};
  for (const s of swarms) for (const m of s.members || []) if (m.member_openhydra_peer_id && m.label) byOh[m.member_openhydra_peer_id] = { name: m.label, group: s.label || "" };
  const out = { ...byOh };
  for (const p of snap?.network?.known_providers || []) if (byOh[p.openhydra_peer_id]) out[p.libp2p_peer_id] = byOh[p.openhydra_peer_id];
  return out;
}
/** The other computer of a row: a member's name when known, else its id; always with a copy button. */
function withCell(id, names) {
  const who = names[id];
  return html`${who ? html`<span title="${(who.group ? who.group + " · " : "") + id}">${ic("lock", "sm")} ${who.name}</span>` : html`<span class="mono" title="${id + " (the peer's id)"}">${peerShort(id)}</span>`} ${id ? copyIc(id) : ""}`;
}

// ── summary ──
function slotLabel(range, end) {
  const d = new Date(end);
  if (range === "d") return d.getHours() + "h";
  if (range === "w") return ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d.getDay()];
  return d.getDate() + " " + ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][d.getMonth()];
}
/** Served and used per slot of the range, and per model over the whole range. */
function series(range) {
  const { slots } = statsSeries(RANGES[range][0]);
  const served = [], used = [], labels = [], byModel = {};
  for (const s of slots) {
    let sv = 0, uv = 0;
    for (const [id, v] of Object.entries(s.models)) {
      sv += v.s; uv += v.u;
      const m = (byModel[id] ||= { s: 0, u: 0 }); m.s += v.s; m.u += v.u;
    }
    served.push(sv); used.push(uv); labels.push(slotLabel(range, s.end));
  }
  return { served, used, labels, byModel };
}
function chartPanel(w) {
  const range = RANGES[S.range] ? S.range : "w";
  const { served, used, labels, byModel } = series(range);
  const ids = Object.keys(byModel).sort((a, b) => byModel[b].s + byModel[b].u - (byModel[a].s + byModel[a].u));
  const top = ids.slice(0, 6), more = ids.length - top.length;
  // The agent reports speed and round trip per request: the last few chats, averaged.
  const tps = mean(tpsSamples), rtt = mean(rttSamples), parts = [];
  if (tps != null) parts.push(`${Math.round(tps)} tokens a second on average`);
  if (rtt != null) parts.push(`${Math.round(rtt)} ms round trip`);
  const up = snap?.uptime_secs != null ? `Network service up ${fmtUptime(snap.uptime_secs)}.` : "";
  return html`<div class="panel pad col"><div class="row"><h3 class="grow">Served and used · ${RANGES[range][1]}</h3><span class="lgd"><i></i>You served</span><span class="lgd"><i style="background:var(--c3)"></i>You used</span>${segAct("range", range, "walletRange", [["d", "24h"], ["w", "7d"], ["m", "30d"]])}</div>
   ${ids.length ? barChart([served, used], labels, { h: 170, unit: " tokens", colors: ["c1", "c3"] }) : empty("chart", w.served || w.used ? `Nothing in the ${RANGES[range][1]}` : "Nothing yet", "Serve a model or have a chat, and the chart fills in.")}
   ${ids.length ? tech(html`<div class="tw"><table><thead><tr><th>Model</th><th class="n">Served</th><th class="n">Used</th></tr></thead><tbody>${top.map((id) => html`<tr><td><div class="row tight nw">${mlogo(id, "sm")}<span class="mname" title="${displayModelName(id)}">${displayModelName(id)}</span></div></td><td class="n">${byModel[id].s.toLocaleString()}</td><td class="n">${byModel[id].u.toLocaleString()}</td></tr>`)}</tbody></table></div>${more > 0 ? html`<span class="xs dim">and ${plural(more, "more model")}</span>` : ""}`) : ""}
   ${parts.length || up ? html`<span class="sm sub">${parts.length ? `Your recent chats: ${parts.join(" · ")}. ` : ""}${up}</span>` : ""}</div>`;
}
// What a token counts by the size a model's name states (../format.js holds the rule): from a computer
// new to your app, from one it trusts, and for a verified model. One example for each size.
const SIZE_EXAMPLES = ["gemma3:4b", "qwen3:8b", "qwen3-coder:30b", "llama3.3:70b", "a 120B model", "a 405B model"];
const n1 = (v) => v.toLocaleString("en-US");
function howCredits() {
  const rows = SIZE_TIERS.map(([gb, , w], i) => [Number.isFinite(gb) ? `Up to ${gb * 2}B` : "Above that", SIZE_EXAMPLES[i], 2.5, 2.5 * Math.min(w, TRUSTED_CAP), 2.5 * w]);
  const ex = "qwen3:8b", r = creditRate(ex, "A1");
  return html`<div class="panel pad col"><h3>How credits work</h3>${moreP("wallet.credits-intro", "Credits are a count of give and take, not money, and nothing is bought with them.", html`A chat counts 2.5 credits for each token, question and answer together, times the model's size. How far your app trusts the peer that answers caps the size: a peer new to your app counts as the smallest size, a trusted one at most as a model of up to 36B. A verified model counts its full size.`, { cls: "sm sub", name: "how credits work" })}
   <span class="sm sub">Credits a token.</span><div class="tw"><table><thead><tr><th title="The number of parameters the model's name states">Size</th><th class="n" title="A peer new to your app">New</th><th class="n" title="A peer your app trusts">Trusted</th><th class="n" title="A peer whose model is verified">Verified</th></tr></thead><tbody>${rows.map((r) => html`<tr><td>${r[0]}<div class="xs dim mname">${r[1]}</div></td><td class="n">${n1(r[2])}</td><td class="n">${n1(r[3])}</td><td class="n">${n1(r[4])}</td></tr>`)}</tbody></table></div>${moreNote("wallet.credits-note", html`<div class="col tight"><span class="sm sub">For example, a chat of 642 tokens with ${ex} counts ${n1(creditsFor(642, 1))} credits when a peer new to your app answers, and ${n1(creditsFor(642, r.nowW))} when one your app trusts answers. Your app trusts a peer after a few good answers and a spot check against another peer that shares the same model.</span><dl class="kv sm"><dt>A tally</dt><dd>Apart from credits, each peer that answers you keeps its own tally, in tokens, of your give and take with it. It halves about every 30 days.</dd><dt>A start</dt><dd>You can take about 5,000 tokens from a peer before it counts you as a heavy taker.</dd><dt>One source</dt><dd>At most 20,000 tokens you gave a peer count in its tally.</dd><dt>Never blocked</dt><dd>A heavy taker waits a little before each answer, about 2 seconds at most.</dd></dl><span class="xs dim">Size is the number of parameters the model's name states. These are what the app currently counts.</span></div>`, { label: "About this table", name: "the credits table" })}</div>`;
}
/** Credit per pair of computers (snap.economy.credit), shown with advanced details. */
function pairsPanel() {
  const rows = snap?.economy?.credit || [], names = memberNames();
  return html`<div class="panel pad col"><h3>With each peer</h3>${moreP("wallet.pairs-intro", html`Each line is that peer's standing with this device.`, "Underneath, credit is kept per peer, not as one purse. Heavy takers are slowed, never blocked. Counted in tokens; each peer starts 5,000 up.", { cls: "sm sub", name: "credit with each peer" })}
   ${rows.length ? html`<div class="tw"><table><tbody>${rows.slice(0, 12).map((c) => html`<tr><td>${withCell(c.libp2p_peer_id, names)}</td><td class="n">${signedFull(c.balance)}</td><td class="sm sub">${c.rate_cap == null ? "" : c.rate_cap >= 1 ? "full speed" : `slowed to ${Math.round(c.rate_cap * 100)}%`}</td></tr>`)}</tbody></table></div>${rows.length > 12 ? html`<span class="xs dim">and ${rows.length - 12} more</span>` : ""}` : html`<span class="sm dim">No peers yet. A line appears once this device has served one or used one.</span>`}</div>`;
}
function walletSummary() {
  const w = wallet(), t = snap?.transfers;
  const local = t?.tokens_local ?? 0;   // answered by this computer for its own chats: not a transaction
  const ratio = w.used > 0 ? w.served / w.used : w.served > 0 ? null : 0;
  const figs = [
    [signed(w.credits), "credits, earned minus spent", `${signed(w.net)} tokens, served minus used`, CREDITS_NOTE],
    [fmtN(w.served), "tokens served", plural(t?.receipts_ledgered ?? 0, "co-signed receipt"), ""],
    [fmtN(w.used), "tokens used", local ? `from the network · ${fmtN(local)} more answered by this device` : "from the network", ""],
    [ratio == null ? "∞" : ratio ? ratio.toFixed(1) + "×" : "—", "give-to-get", "served ÷ used", ""],
  ];
  return html`<div class="figs">${figs.map((f) => html`<div class="panel fig" title="${f[3]}"><div class="v">${f[0]}</div><div class="l">${f[1]}</div><div class="d dim">${f[2]}</div></div>`)}</div>
  ${!w.everShared ? note("br", "gift", html`<b>Chats cost no money unless you turn on payment channels in Wallet and use a peer that states a price.</b>`, html`<button class="btn sm brand" data-act="shareStart">Earn by sharing</button>${hidePlanned() ? "" : html`<button class="btn sm out" data-act="set" data-arg="walletTab=buy">Buy credits${plannedTag()}</button>`}`, "Credits keep count of give and take. A peer that takes far more than it gives waits a little before each answer, and is never blocked.", "wallet.summary-note") : ""}
  ${chartPanel(w)}
  ${hidePlanned() && !S.adv ? howCredits() : html`<div class="g2">${howCredits()}
  <div class="col">${planned(html`<div class="panel pad col"><h3>Spending limit</h3>${setrow("Stop paid models at", "A ceiling on what tools and chats can spend each month.", html`<select class="sel auto" aria-label="Stop paid models at"><option selected>No limit</option><option>2 million credits a month</option><option>10 million credits a month</option></select>`)}${setrow("Warn me when the balance is low", "", swAct(true, "noop", "", "Warn"))}</div>`, "A monthly spending limit and a low-balance warning are planned. Chats cost no money unless you turn on payment channels in Wallet and use a peer that states a price.")}
   ${tech(pairsPanel())}</div></div>`}`;
}

// ── history ──
const LK = { served: ["Served", "ok"], used: ["Used", ""], check: ["Check", "info"], paid: ["Paid", "br"], unpaid: ["Not paid", "warn"], topup: ["Credits bought", "br"], payout: ["Paid out", "plan"] };
const UNPAID_NOTE = "This device signed nothing for this answer, so the peer can't claim it, and no credits were counted";
const PAID_NOTE = "An answer paid in USDC from a payment channel, for its tokens in and out at the peer's price";
const PAID_TEST_NOTE = "An answer paid in test USDC from a payment channel on the test network, for its tokens in and out at the peer's price. Test USDC isn't real money";
const CHECK_NOTE = "A request your app made on its own to check a provider";
/** Solana devnet (CAIP-2), the test network; and Solana mainnet. A paid row names the one it was paid on. */
const DEVNET = "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1", MAINNET = "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp";
/** A paid row's network as the CSV writes it: "devnet", "mainnet", the name as recorded, or "" (rows from before it was recorded). */
const netName = (n) => (n === DEVNET ? "devnet" : n === MAINNET ? "mainnet" : n || "");
/** What a row is, as its pill, its details and the search read it: a paid row on the test network is "Paid (test)". */
const kindLabel = (r) => (r.paid?.test ? "Paid (test)" : r.unpaid?.test ? "Not paid (test)" : LK[r.kind][0]);
const kindPill = (r) => (r.kind === "check" ? html`<span class="pill info" title="${CHECK_NOTE}">Check</span>` : r.kind === "paid" ? html`<span class="pill br" title="${r.paid?.test ? PAID_TEST_NOTE : PAID_NOTE}">${kindLabel(r)}</span>` : r.kind === "unpaid" ? html`<span class="pill warn" title="${r.unpaid.reason || UNPAID_NOTE}">${kindLabel(r)}</span>` : pill(LK[r.kind][0], LK[r.kind][1]));
/** An answer's refusal reason as a sentence (the agent's words: a capital first, a full stop last). */
const asSentence = (t) => { const x = String(t || "").trim(); if (!x) return ""; const y = x[0].toUpperCase() + x.slice(1); return /[.!?]$/.test(y) ? y : y + "."; };
/**
 * Answers this device refused to pay (B6), from the receipts the local API keeps while it runs: one
 * "Not paid" row each, newest first. Their network is the one the local API runs on now (it restarts
 * when the network changes, and forgets them then).
 */
function unpaidRows() {
  const test = (channelSettingsNow()?.network || "devnet") !== "mainnet";
  return (snap?.transfers?.answers || []).filter((a) => a?.state === "payment_refused").map((a) => ({
    ts: Number(a.at_ms) || 0, kind: "unpaid", model: a.model || "", peer: a.provider || "", tokens: Number(a.tokens) || 0, credits: null, paid: null,
    unpaid: { reason: asSentence(a.reason), test }, key: "unpaid-" + a.nonce,
  }));
}
/** The node's recent transactions, newest first, each with a key that stays the same between reads. */
function ledgerRows() {
  const seen = {};
  return (snap?.transfers?.recent || []).map((r) => {
    const n = (seen[r.ts_ms] = (seen[r.ts_ms] ?? -1) + 1);
    const kind = ["served", "check", "paid"].includes(r.kind) ? r.kind : "used";
    const paid = kind === "paid" && Number.isFinite(r.usdc_micros) ? { usdc: r.usdc_micros, tin: Number(r.input_tokens) || 0, tout: Number(r.tokens) || 0, network: typeof r.network === "string" ? r.network : "", test: r.network === DEVNET } : null;
    // A paid row's tokens are what it was charged for, in and out together.
    return { ts: r.ts_ms, kind, model: r.model || "", peer: r.counterparty || "", tokens: paid ? paid.tin + paid.tout : Number(r.tokens) || 0, credits: r.credits == null ? null : Number(r.credits) || 0, paid, key: `${r.ts_ms}-${n}` };
  }).concat(unpaidRows()).sort((a, b) => b.ts - a.ts);
}
/** A row's credits: earned for a served row, spent otherwise; rows from older versions have none. */
function creditsOf(r) {
  if (r.kind === "paid" || r.kind === "unpaid") return { text: "—", cls: "sub", n: null };   // paid in USDC, not credits (or not paid at all)
  if (r.credits == null) return { text: "—", cls: "sub", n: null };
  if (!r.credits) return { text: "0", cls: "sub", n: 0 };   // never "−0"
  const up = r.kind === "served";
  return { text: (up ? "+" : "−") + r.credits.toLocaleString(), cls: up ? "up" : "down", n: up ? r.credits : -r.credits };
}
/** A row's USDC: what a paid answer cost ("−0.00084"); "—" for every other row. */
function usdcOf(r) {
  if (!r.paid) return { text: "—", cls: "sub", n: null };
  return { text: (r.paid.usdc ? "−" : "") + fmtUsdc(r.paid.usdc), cls: r.paid.usdc ? "down" : "sub", n: r.paid.usdc };
}
/** The rows the filter chips and the search box leave. */
function filteredRows(names) {
  const all = ledgerRows(), f = S.lf, q = (S.lq || "").trim().toLowerCase();
  const rows = all.filter((r) => (f === "all" || r.kind === f || (f === "paid" && r.kind === "unpaid")) && (!q || [displayModelName(r.model), r.peer, names[r.peer]?.name || "", kindLabel(r)].join(" ").toLowerCase().includes(q)));
  return { all, rows };
}
/** One history row: a click opens its details. */
function ledgerRow(r, names) {
  const c = creditsOf(r), u = usdcOf(r);
  const tokTip = r.paid ? `${r.paid.tin.toLocaleString()} in, ${r.paid.tout.toLocaleString()} out` : "";
  return html`<tr class="clk" data-act="drawer" data-arg="${"receipt|" + r.key}"><td class="sub" title="${whenFull(r.ts)}">${relTime(r.ts)}</td><td>${kindPill(r)}</td><td class="mname" title="${displayModelName(r.model)}">${displayModelName(r.model)}</td><td>${withCell(r.peer, names)}</td><td class="n" ${tokTip ? html`title="${tokTip}"` : ""}>${r.tokens.toLocaleString()}</td><td class="n ${c.cls}">${c.text}</td><td class="n ${u.cls}">${u.text}</td></tr>`;
}
function walletHistory() {
  refreshNames();
  const names = memberNames(), f = S.lf;
  const { all, rows } = filteredRows(names);
  const shown = rows.slice(0, S.lmore ? rows.length : 100);
  const chip = ([k, l]) => html`<button class="chip" aria-pressed="${f === k ? "true" : "false"}" data-act="set" data-arg="${"lf=" + k}">${l}</button>`;
  const moneyChip = (l) => plannedInline(html`<button class="chip" aria-pressed="false">${l}</button>`, "Buying credits and payouts are planned");
  return html`<div class="row"><div class="row tight">${[["all", "All"], ["served", "Served"], ["used", "Used"], ["paid", "Paid"], ["check", "Checks"]].map(chip)}${moneyChip("Bought")}${moneyChip("Paid out")}</div><span class="grow"></span><div class="srch" style="width:200px">${ic("search", "sm")}${inp("lq", "Search", { filter: true })}</div><button class="btn sm out" data-act="ledgerCsv" title="Copy the rows shown here, as CSV" ${rows.length ? "" : html`disabled`}>${ic("copy")}Copy as CSV</button>${plannedInline(html`<button class="btn sm out">${ic("dl")}Export</button>`, "Saving the history as a file is planned")}</div>
  <div class="panel tw">${shown.length ? html`<table><thead><tr><th>When</th><th>What</th><th>Model</th><th>With</th><th class="n">Tokens</th><th class="n" title="${CREDITS_NOTE}">Credits</th><th class="n" title="What answers paid from a payment channel cost">USDC</th></tr></thead><tbody>${shown.map((r) => ledgerRow(r, names))}</tbody></table>`
    : all.length ? empty("search", "Nothing matches", "No transaction matches the filter or the search.", html`<button class="btn sm out" data-act="set" data-arg="lf=all|lq=">Show everything</button>`)
    : empty("chart", "No transactions yet", "Serve a model or have a chat, and signed receipts appear here.")}</div>
  ${rows.length > shown.length ? html`<div class="row sm sub">Showing ${shown.length} of ${rows.length}. <button class="lnk" data-act="set" data-arg="lmore=true">Show all</button></div>` : ""}
  ${moreNote("wallet.history-note", "Each row is backed by a receipt signed by this device and the peer. “Paid” rows are answers paid in USDC from a payment channel; their tokens are the question with the chat before it, and the answer. “Paid (test)” rows were paid on the test network, whose USDC isn't real money. “Not paid” rows are answers this device refused to pay, for example one that would cost more than one answer may; they are listed while the local API runs. “Check” rows are your app re-asking a question elsewhere to test a provider. They are paid for like any request, but are not counted as your own use. The list holds the 250 most recent transactions.", { name: "the history list" })}`;
}

// ── buy credits, payouts (not built: the design, with example values) ──
const WHY_BUY = "Buying credits is not available yet. This is what it will look like. Chats cost no money unless you turn on payment channels in Wallet and use a peer that states a price.";
const WHY_PAYOUT = "Payouts are not available yet. They follow card payments, and need the company to be set up first.";
const PACKS = [[5, 5e6, ""], [20, 22e6, "10% more"], [50, 6e7, "20% more"]];   // dollars, credits, bonus
const EX = { pack: 1, payout: "bank" };   // what the example screens have selected
function walletBuy() {
  return plannedScreen(html`<div class="col wide">
  <div class="g3">${PACKS.map(([usd, cr, x], i) => html`<button class="opt" role="radio" aria-checked="${EX.pack === i ? "true" : "false"}" style="flex-direction:column;gap:4px;padding:14px"><span class="row nw" style="width:100%"><span class="rb"></span><b style="font-family:var(--display);font-size:22px">$${usd}</b><span class="grow"></span>${x ? pill(x, "ok") : ""}</span><span class="num">${cr.toLocaleString()} credits</span><small>About ${Math.round(((cr / 300) * 0.75) / 1000)}k words from the largest models</small></button>`)}</div>
  <div class="g2"><div class="panel pad col"><h3>Pay by card</h3><span class="sm sub">A hosted checkout opens in your browser. OpenHydra never sees your card. Taxes are handled by the payment partner.</span><div class="row"><button class="btn brand">Buy ${PACKS[EX.pack][1].toLocaleString()} credits</button></div>
   ${setrow("Top up by itself", "Buy this pack again when the balance falls below 500,000 credits.", swAct(false, "noop", "", "Auto top-up"))}</div>
  <div class="panel pad col"><h3>Pay with USDC</h3><span class="sm sub">From your own wallet, on Solana. OpenHydra never holds your money: you approve a small ceiling and the app draws on it as you use paid models.</span><span class="xs dim">Payment channels on Solana are available in Wallet → Payment channels. They are off unless you turn them on, and start on the test network.</span>
   <div class="row">${pill(html`${ic("check", "sm")}Wallet connected`, "ok")}<span class="mono sm">Examp1e…7Wq9</span><span class="grow"></span><button class="btn sm gh">Disconnect</button></div>${setrow("Session ceiling", "The most the app may draw before asking again.", html`<select class="sel auto" aria-label="Session ceiling"><option>2 USDC</option><option selected>5 USDC</option><option>20 USDC</option></select>`)}
   <span class="xs dim">Not offered in the EU, some US states and India.</span></div></div>
  <div class="panel pad col"><h3>Good to know</h3><dl class="kv sm"><dt>Refunds</dt><dd>Unused credits bought by card can be refunded within 14 days. A refund or chargeback lowers the balance.</dd><dt>Unpaid use</dt><dd>A provider that charges will refuse a request that can't pay. Three unpaid requests in a day and it stops answering you for a while.</dd><dt>No token</dt><dd>Credits are an accounting unit pegged to the dollar. They are not a coin and can't be traded.</dd></dl></div></div>`, WHY_BUY);
}
function walletPayouts() {
  return plannedScreen(html`<div class="col wide">
  <div class="figs">${[["$12.40", "ready to pay out"], ["$3.10", "still clearing", "held until checks on those answers pass"], ["$118.00", "paid out so far"]].map((f) => html`<div class="panel fig"><div class="v">${f[0]}</div><div class="l">${f[1]}</div>${f[2] ? html`<div class="d dim">${f[2]}</div>` : ""}</div>`)}</div>
  <div class="g2"><div class="panel pad col"><h3>Where to send it</h3><div role="radiogroup" class="col">${optAct(EX.payout === "bank", "noop", "", "Bank or PayPal", "Through a payments partner. An identity check is needed once. Minimum $20.")}${optAct(EX.payout === "usdc", "noop", "", "USDC to my wallet", "Straight to an address you control, on Solana. No minimum beyond the network fee.")}</div>
   ${EX.payout === "bank" ? html`<div class="row">${pill("Identity check needed", "warn")}<span class="grow"></span><button class="btn sm out">Start the check ${ic("ext", "sm")}</button></div>` : fld("Your wallet address", html`<input class="inp mono" type="text" placeholder="A Solana address" aria-label="Your wallet address">`)}
   <div class="row"><button class="btn pri sm">Pay out $12.40</button><span class="sm sub">You receive $11.90 after the 4% network fee.</span></div></div>
  <div class="panel"><div class="phd"><h3>Past payouts</h3></div><div class="tw"><table><thead><tr><th>Date</th><th>To</th><th class="n">Amount</th><th>Status</th></tr></thead><tbody>${[["18 Nov", "Bank ••61", "$60.00", "Paid"], ["2 Nov", "Bank ••61", "$58.00", "Paid"]].map((r) => html`<tr><td>${r[0]}</td><td>${r[1]}</td><td class="n">${r[2]}</td><td>${pill(r[3], "ok")}</td></tr>`)}</tbody></table></div></div></div>
  <p class="sm sub">You earn real money only from paid requests. Free requests earn credits you can spend, not cash out.</p></div>`, WHY_PAYOUT);
}

UI.screens.wallet = () => {
  const t = S.walletTab;
  return html`<div class="pg"><div class="ph"><div><h2>Wallet and usage</h2><p>What you've used, what your device has given, and your balance.</p></div><span class="grow"></span>${hidePlanned() ? "" : html`<button class="btn out sm" data-act="set" data-arg="walletTab=buy">${ic("plus")}Add credits${plannedTag()}</button>`}</div>
 ${tabs("walletTab", tabItems(WALLET_TABS, { channels: experimentalPill() }))}${t === "history" ? walletHistory() : t === "channels" ? walletChannels() : t === "buy" ? walletBuy() : t === "payouts" ? walletPayouts() : walletSummary()}</div>`;
};

// ── one transaction ──
// What a co-signed receipt holds, as an example: the app reads the history row, not the receipt.
const EX_RECEIPT = "provider_key   ed25519:9f04…de\nconsumer_key   ed25519:7c1e…4b\nmodel_id       qwen3:8b\ncanonical_id   qwen3/8b/q4_k_m/9f2c8a1b4d6e0f37\ntokens         212\nnonce          41ab9f2c…\nts_unix_ms     1795723400212\nsignatures     consumer ✓  provider ✓";
/** The details of the history row `key` (no key: the newest row). */
UI.drawers.receipt = (key) => {
  refreshNames();
  const rows = ledgerRows();
  const r = key ? rows.find((x) => x.key === key) : rows[0];
  if (!r) return key ? { t: "Receipt", b: note("", "info", "This transaction is no longer in the recent history. The list holds the 250 most recent.") } : null;
  const names = memberNames(), who = names[r.peer], c = creditsOf(r), u = usdcOf(r);
  const role = r.kind === "served" ? "Asked by" : "Answered by";
  const why = r.unpaid?.reason || "";
  const tokens = r.paid ? `${r.paid.tin.toLocaleString()} in, ${r.paid.tout.toLocaleString()} out` : r.tokens.toLocaleString();
  const text = [`When: ${whenFull(r.ts)}`, `What: ${kindLabel(r)}`, `Model: ${displayModelName(r.model)}`, `${role}: ${who ? who.name + " · " : ""}${r.peer}`, `Tokens: ${tokens}`, r.paid ? `${r.paid.test ? "Paid (test)" : "Paid"}: ${fmtUsdc(r.paid.usdc)} USDC` : r.unpaid ? `Not paid: ${why || UNPAID_NOTE}` : `Credits: ${c.text}`].join("\n");
  return {
    t: "Receipt",
    b: html`<dl class="kv"><dt>When</dt><dd>${whenFull(r.ts)} <span class="dim">· ${relTime(r.ts)}</span></dd><dt>What</dt><dd>${kindPill(r)}</dd><dt>Model</dt><dd class="mname">${displayModelName(r.model)}</dd><dt>${role}</dt><dd>${who ? html`${ic("lock", "sm")} ${who.name}${who.group ? html` <span class="dim">· ${who.group}</span>` : ""}<br>` : ""}<span class="mono">${r.peer || "—"}</span> ${r.peer ? copyIc(r.peer) : ""}</dd><dt>Tokens</dt><dd class="num">${tokens}</dd>${r.paid ? html`<dt>${r.paid.test ? "Paid (test)" : "Paid"}</dt><dd class="num ${u.cls}">${fmtUsdc(r.paid.usdc)} USDC</dd>` : r.unpaid ? html`<dt>Why</dt><dd>${why || "—"}</dd>` : html`<dt>Credits</dt><dd class="num ${c.cls}" title="${CREDITS_NOTE}">${c.text}</dd>`}</dl>
 ${r.kind === "check" ? moreP("wallet.receipt-check", `${CHECK_NOTE}.`, "It is paid for like any request, but is not counted as your own use.", { cls: "sm sub", name: "check rows" }) : ""}${r.kind === "paid" ? moreP("wallet.receipt-paid", `${r.paid?.test ? PAID_TEST_NOTE : PAID_NOTE}.`, "Tokens in are the question and the chat before it, which is sent again with each question. No credits are counted for it.", { cls: "sm sub", name: "paid rows" }) : r.kind === "unpaid" ? moreP("wallet.receipt-unpaid", `${UNPAID_NOTE}.`, "The local API keeps these while it runs, and forgets them when it restarts.", { cls: "sm sub", name: "not paid rows" }) : r.credits == null ? html`<p class="sm sub">This row was recorded by an older version, which didn't keep the credits.</p>` : ""}
 ${planned(html`<div class="col tight"><dl class="kv"><dt>Network</dt><dd>Public network</dd></dl><h4>Signed receipt</h4>${code(EX_RECEIPT)}<span class="xs dim">Example values. The app can't show a row's signed receipt, or which network it went over, yet.</span></div>`, "Showing the signed receipt itself is planned. The app currently reads only the history row above.")}
 <span class="sm sub">Receipts are kept on this device. They are not sent anywhere.</span>`,
    f: html`${copyBtn(text, "Copy")}${plannedInline(html`<button class="btn sm out">${ic("dl")}Save</button>`, "Saving a receipt as a file is planned")}<span class="grow"></span>${plannedInline(html`<button class="btn sm gh">Dispute this</button>`, "Disputing a transaction is an idea, not built")}`,
  };
};

// ── buying (not built) ──
UI.planned.modals.add("topup");
UI.modals.topup = () => ({
  t: "Buy credits",
  b: plannedScreen(html`<div class="col"><div class="panel pad row">${ic("wallet", "lg")}<div class="grow"><b>${PACKS[EX.pack][1].toLocaleString()} credits</b><div class="sm sub">$${PACKS[EX.pack][0]}.00 plus tax where it applies</div></div></div><p class="sub">Your browser opens a secure checkout run by the payment partner. When it finishes, the credits appear here within a minute.</p></div>`, "Buying credits is not available yet. This is what it will look like. Nothing in the app asks for money until payments are live."),
  f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${plannedInline(html`<button class="btn sm brand">Open checkout ${ic("ext", "sm")}</button>`, "Buying credits is planned")}`,
});

// ── actions ──
/** A CSV cell. Text from the network that a spreadsheet would read as a formula is quoted as text. */
function csvCell(v, fromNetwork = false) {
  let s = String(v ?? "");
  if (fromNetwork && /^[=+\-@\t\r]/.test(s)) s = "'" + s;
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
Object.assign(UI.acts, {
  walletRange: (v) => {
    if (!RANGES[v]) return false;
    S.range = v;
    store.set("oh_chartrange", { ...(store.get("oh_chartrange", null) || {}), activity: RANGES[v][0] });
  },
  // The rows the filter and the search leave, as CSV on the clipboard (there is no command to save a file).
  ledgerCsv: async () => {
    const names = memberNames(), { rows } = filteredRows(names);
    if (!rows.length) { toast("Nothing to copy"); return; }
    const lines = [["when", "what", "model", "with", "name", "tokens", "credits", "usdc", "network"].join(",")];
    for (const r of rows) {
      const c = creditsOf(r);
      lines.push([new Date(r.ts).toISOString(), r.kind === "unpaid" ? "not paid" : r.kind, csvCell(displayModelName(r.model), true), csvCell(r.peer, true), csvCell(names[r.peer]?.name || "", true), r.tokens, c.n == null ? "" : c.n, r.paid ? "-" + fmtUsdc(r.paid.usdc) : "", r.paid ? csvCell(netName(r.paid.network), true) : r.unpaid ? (r.unpaid.test ? "devnet" : "mainnet") : ""].join(","));
    }
    try { await navigator.clipboard.writeText(lines.join("\n")); toast(`Copied ${plural(rows.length, "row")} as CSV`); } catch (e) { failToast("Couldn't copy the history", e); }
  },
});
