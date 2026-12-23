// Models: the catalogue of models this app knows on the network ("Shared now"), finding a model to
// download ("Discover", ./s-discover.js), a model's details, and the designs that aren't built yet (top and wanted, value for money, the uncensored opt-in, hosting a
// wanted model in one step).
//
// Prices (./prices.js): what each computer says it asks, in USDC for a million tokens, read from the
// gateway. They are the computers' own statements and nothing is charged in this version.
// What is live: the model list (the sticky list in ../models.js: announced models, this computer's
// shared ones, what the local API can serve), the computers behind each model (announced providers
// and the providers of imported cards), what this app has learned about them (reputation, trust
// tier, model check), the credit weight by the size a model's name states, speed where this
// computer has measured it, pins (kept on this computer), Refresh, and Use.
// A provider record carries a model id and two peer ids, nothing else. For a model this computer
// runs, its engine is asked (`model_facts`, on this computer only) for size, context, abilities,
// licence and who made it; for one only other computers run those aren't known yet. Per computer:
// its region (the Network screen's place lookup, connected computers only) and the speed this app
// measured from it (transfers.provider_speeds). Other computers' engines are never shown.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { snap, state, engines, sessions, deviceName } from "../state.js";
import { store } from "../storage.js";
import { peerShort } from "../dom.js";
import { netModels, displayModelName, remoteProviders, localSharedModels, publicName, modelIdle, seenCount } from "../models.js";
import { repByPeerModel, trustByPeerModel, repKey, modelReputation, modelAvgTps } from "../econ.js";
import { modelCat, nameParams, sizeWeight, creditRate, rateRange, rateWhy, rateNow } from "../format.js";
import { S, UI, defaults, render, toast, failToast } from "./core.js";
import { mname, ic, pill, seg, sel, inp, fld, tabs, chk, empty, note, code, tech, trust, tierNum, heads, mlogo, famOf, planned, plannedInline, plannedScreen, plannedTag, tabItems, moreP, moreNote, liveTab, unlessPlanned } from "./kit.js";
import { hideLogoControl } from "./logos.js";
import { reachText, scopeIn, groupsIn } from "./reach.js";
import { net, refreshStatus, refreshState, sharing, boot } from "./live.js";
import { peerRegion } from "./s-network.js";
import { weightsView, checkNowTip } from "./weights.js";
import { pfRows, seedSection, runSection, hfRepoOf } from "./pirateface.js";
import { discoverTab } from "./s-discover.js";
import { sourceRow, sourceWords } from "./s-cards.js";
import { toolList, freshTools, toolMark, toolModels, useModelInTool, connectToolWith } from "./s-connect.js";
import { AUTO_MODEL, looksLikeAuto } from "../picker.js";
import { NOT_CHARGED, ensureMarket, marketPending, marketFailed, marketOf, offerOf, ownPriceOf, priceWords, dearest, overCap, capMicros, parseUsdc, fmtUsdc, priceShort, PRICE_UNIT } from "./prices.js";

const PINS_KEY = "oh_model_pins";
// The tabs, [id, label, planned?]: the tab row and the sidebar's sub-items both use this list.
// ("explore" is the id the first tab had when it was called Explore: kept, so links and kept state work.)
export const MODEL_TABS = [["explore", "Shared now"], ["discover", "Discover"], ["wanted", "Top and wanted", true], ["value", "Value for money", true]];
UI.sideTabs.models = { key: "modelTab", tabs: MODEL_TABS };
defaults({
  mf: { q: "", kind: "all", view: "table", sort: "provs", free: false, trusted: false, cards: false, pinned: false },
  modelTab: "explore", votes: {}, suggest: "", uncOk: false, pins: [],
  // The price-cap dialog's field (decimal text).
  capText: "", capErr: "",
});
// Pins are this computer's own list (nothing in the backend keeps favourites).
{
  const saved = store.get(PINS_KEY, null);
  if (Array.isArray(saved)) S.pins = saved.filter((x) => typeof x === "string");
}

const KIND = { chat: "Chat", code: "Code", image: "Image", audio: "Audio", video: "Video", embed: "Embeddings" };
const KINDS = ["all", "chat", "code", "image", "audio", "video", "embed"];
/** What a model is for, from its name (the old app's rule, plus audio and video by family). */
function kindOf(id) {
  const c = modelCat(id);
  if (c === "embeddings") return "embed";
  if (c !== "chat") return c;
  const fam = famOf(id);
  if (fam === "wan" || /(^|[^a-z])(t2v|i2v|video)($|[^a-z])/i.test(id)) return "video";
  if (fam === "ace" || fam === "whisper" || /(^|[^a-z])(tts|audio|music)($|[^a-z])/i.test(id)) return "audio";
  if (fam === "flux" || fam === "sd") return "image";
  return "chat";
}

// ── credits a token ──
// The rule and its wording live in ../format.js (sizeWeight, creditRate, rateRange, rateWhy, rateNow):
// the size a model's name states sets its weight; this app's trust in the computer that answers caps it.
const WEIGHT_TIP = "Credits a token of a chat counts, question and answer together. The lower figure is while your app is still checking the peer that answers, the higher once your app trusts it (a few good answers and a spot check against another peer sharing the same model). A verified model can count more for the largest sizes. It comes from the size the model's name states. Credits are a count, not money.";
const priceTxt = (m) => rateRange(m.id);

// ── speed ──
/** model id -> tokens per second this computer measured in its own chats (mean of the last few answers). */
function chatSpeeds() {
  const by = new Map();
  for (const s of Object.values(sessions || {})) {
    for (const msg of (s && Array.isArray(s.m) ? s.m : [])) {
      const meta = Array.isArray(msg) && msg[0] === "ai" ? msg[2] : null;
      if (!meta || typeof meta.model !== "string" || typeof meta.tps !== "number" || !(meta.tps > 0)) continue;
      if (!by.has(meta.model)) by.set(meta.model, []);
      by.get(meta.model).push(meta.tps);
    }
  }
  for (const [k, xs] of by) { const last = xs.slice(-5); by.set(k, Math.round(last.reduce((x, y) => x + y, 0) / last.length)); }
  return by;
}
/** { v, src } where src says where the number is from, or null when this computer has none. */
function speedOf(id, chats) {
  const served = modelAvgTps(id);
  if (served != null) return { v: served, src: "Measured while this device served it" };
  const used = chats.get(id);
  return used != null ? { v: used, src: "Measured in your chats with it" } : null;
}

// ── the catalogue ──
// Model names come from peers, and "constructor" is a valid one: every lookup keyed by a name goes
// through a Map or an own-property check, never a plain object's prototype.
const own = (o, k) => (o && Object.prototype.hasOwnProperty.call(o, k) ? o[k] : undefined);
function engineHas(id) {
  for (const e of engines || []) for (const m of e.models || []) if (m === id || publicName(m) === id) return { engine: e.label, model: m };
  return null;
}
/** Is engine model `m` shared with anyone (everyone, or only a private group)? */
function sharedAtAll(m) {
  if (!state?.provider?.status?.running) return false;
  const sv = snap?.share;
  if (!sv) return true;   // an agent without a share view shares what its engine has
  return sv.share_mode === "all" || (sv.shared_models || []).includes(m);
}
function build(id, ctx) {
  const remote = (ctx.byModel.get(id) || []).map((p) => ({ ...p, t: ctx.trust[repKey(p.openhydra_peer_id, p.model_id)] || {}, rep: ctx.rep[repKey(p.openhydra_peer_id, p.model_id)] }));
  const shared = ctx.shared.has(id);   // announced to the network
  const here = engineHas(id) || (shared ? { engine: "", model: id } : null);
  const seen = +own(seenCount, id) || 0;   // the last-known count: it rides out gaps in discovery
  return {
    id, name: displayModelName(id), fam: famOf(id), kind: kindOf(id), params: nameParams(id), w: sizeWeight(id),
    remote, shared, here, sharedQuietly: !shared && !!here && sharedAtAll(here.model),
    cnt: Math.max(seen, remote.length) + (shared ? 1 : 0),
    idle: modelIdle(id),
    speed: speedOf(id, ctx.chats),
    rep: modelReputation(id, ctx.rep),
    trusted: remote.filter((p) => tierNum(p.t.tier) >= 1).length,
    viaCard: remote.some((p) => p.via_card),
    pinned: S.pins.includes(id),
    ask: askOf(id, remote.length),
  };
}
/**
 * What the computers sharing `id` ask: `{ from, priced, free }`: the cheapest stated price (micro-USDC
 * for a million tokens), how many computers state one, and how many of the `n` known state none.
 * `null` when no computer states a price.
 */
function askOf(id, n) {
  const m = marketOf(id);
  if (!m) return null;
  const priced = Math.min(m.priced, Math.max(n, m.priced));
  return { from: m.from, priced, free: Math.max(0, n - priced) };
}
/** What one computer asks for a model, for its row in the model's details (`mine`: the model is on this computer, so never over the cap). */
function provAsk(id, peer, mine = false) {
  const o = offerOf(id, peer);
  if (!o) return html`<span class="dim">Free</span>`;
  return html`<span class="num" style="white-space:nowrap" title="${priceWords(o)}">${priceShort(o)}</span>${!mine && overCap(o) ? html` ${pill("over your cap", "warn")}` : ""}`;
}
/** What using a model costs at the least, for sorting: 0 when some computer asks nothing. */
const lowest = (m) => (m.ask && !m.ask.free ? dearest(m.ask.from) : 0);
/**
 * Whether every computer that shares it asks more than the user's cap. Never for a model on this
 * computer: your own chats use your own model first, and it is never priced to you.
 */
const aboveCap = (m) => !m.here && !!m.ask && !m.ask.free && overCap(m.ask.from);
const FREE_TIP = "No peer sharing it states a price. Use counts credits.";
const READING_TIP = "Asking the peers that share it what they ask. It takes a few seconds after the app opens.";
/** Before the first price reading is back, a model with no price yet may only be waiting for its answer. */
const notYet = () => (marketPending() ? html`<span class="dim" title="${READING_TIP}">Reading…</span>`
  : marketFailed() ? html`<span class="dim" title="Prices couldn't be read just now. The app tries again in a minute.">—</span>` : "");
/** The Price cell: the lowest stated price, or Free. */
function askCell(m) {
  const a = m.ask;
  if (!a) return notYet() || html`<span class="dim" title="${FREE_TIP}">Free</span>`;
  const from = html`<span class="num" style="white-space:nowrap" title="${"The lowest price a peer sharing it states: " + priceWords(a.from) + ". " + NOT_CHARGED}">${priceShort(a.from)}</span>`;
  if (a.free) return html`<span title="${"Some peers sharing it state no price. " + NOT_CHARGED}">Free</span><div class="xs dim">or ${from} from ${a.priced} of ${a.priced + a.free}</div>`;
  return html`${from}${aboveCap(m) ? html`<div>${pill("over your cap", "warn")}</div>` : ""}`;
}
const askShort = (m) => (!m.ask ? (marketPending() ? "reading the price…" : marketFailed() ? "price not read" : "free") : m.ask.free ? "free, or " + priceWords(m.ask.from) : priceWords(m.ask.from));
function context() {
  const byModel = new Map();
  for (const p of remoteProviders()) { if (!byModel.has(p.model_id)) byModel.set(p.model_id, []); byModel.get(p.model_id).push(p); }
  return { byModel, rep: repByPeerModel(), trust: trustByPeerModel(), shared: new Set(localSharedModels()), chats: chatSpeeds() };
}
function catalogue() {
  const ctx = context();
  return netModels().map((id) => build(id, ctx));
}

// ── pieces ──
const checkPill = (verdict) => {
  const pass = /^pass/i.test(verdict);
  return html`<span class="pill ${pass ? "ok" : "bad"}" title="${"Model check: " + verdict}">${pass ? "Model check passed" : "Model check failed"}</span>`;
};
/** One computer's trust: its tier, and its latest model check when that adds something. */
function provTrust(t, short = false) {
  const n = tierNum(t.tier);
  const passedA2 = n === 2 && /^pass/i.test(t.check || "");
  return html`${trust(n, short)}${t.check && !passedA2 ? html` ${checkPill(t.check)}` : ""}`;
}
/** A model's trust: one computer's badge, or how many of several your app trusts. */
function modelTrust(m) {
  if (!m.remote.length) return m.here ? html`<span class="sm sub">This device</span>` : html`<span class="dim">—</span>`;
  if (m.remote.length === 1) return provTrust(m.remote[0].t);
  return trustedOf(m, "sm");
}
/** "1 of 2 others trusted": counts the other computers only (this computer is never rated). */
function trustedOf(m, cls) {
  const others = m.here || m.cnt > m.remote.length;
  const tip = "How many of the other peers that share it your app trusts (Trusted or higher)." + (others ? " This device isn't counted." : "");
  return html`<span class="${cls} ${m.trusted ? "" : "dim"}" title="${tip}">${m.trusted} of ${m.remote.length} ${others ? "others " : ""}trusted</span>`;
}
const marks = (m) => html`${m.shared ? pill("your device shares it", "br") : m.here ? pill("on this device", "br") : ""}${m.viaCard ? pill(html`${ic("ticket", "sm")}via card`, "") : ""}${m.idle ? html`<span class="xs dim" title="Not seen in the last couple of minutes. It stays listed for a while in case it is only a gap in discovery.">idle</span>` : ""}${m.pinned ? html`<span title="Pinned">${ic("pin", "sm")}</span>` : ""}`;
const computers = (n) => `${n} peer${n === 1 ? "" : "s"}`;
const speedTxt = (m) => (m.speed ? html`<span title="${m.speed.src}">${m.speed.v} tok/s</span>` : "—");

let refreshing = false;
const refreshBtn = (cls = "btn out sm") => html`<button class="${cls}" data-act="modelsRefresh" title="Read the network's model list now, instead of at the next update (up to 5 minutes away while your device is idle)" ${refreshing ? html`disabled` : ""}>${refreshing ? html`<span class="spin"></span>` : ic("redo")}Refresh</button>`;

// ── Shared now ──
function sharedNow(all) {
  const f = S.mf, q = (f.q || "").trim().toLowerCase(), n = net();
  let ms = all.filter((m) => (f.kind === "all" || m.kind === f.kind)
    && (!q || m.id.toLowerCase().includes(q) || m.name.toLowerCase().includes(q))
    && (!f.free || m.w.x <= 4)
    && (!f.trusted || m.trusted > 0 || !!m.here)
    && (!f.cards || m.viaCard)
    && (!f.pinned || m.pinned));
  const byName = (a, b) => a.id.localeCompare(b.id);
  const sorts = {
    provs: (a, b) => b.cnt - a.cnt || byName(a, b),
    rep: (a, b) => (b.rep ?? -1) - (a.rep ?? -1) || byName(a, b),
    speed: (a, b) => (b.speed ? b.speed.v : -1) - (a.speed ? a.speed.v : -1) || byName(a, b),
    price: (a, b) => creditRate(a.id).trusted - creditRate(b.id).trusted || byName(a, b),
    usdc: (a, b) => lowest(a) - lowest(b) || byName(a, b),
    name: byName,
  };
  ms = [...ms].sort(sorts[f.sort] || sorts.provs);
  const tg = (k, l) => html`<button class="chip" aria-pressed="${f[k] ? "true" : "false"}" data-act="toggle" data-arg="${"mf." + k}">${l}</button>`;
  const dimmed = (m) => (m.idle ? html`style="opacity:.5"` : "");

  let body;
  if (!all.length && n.state === "offline") {
    body = html`<div class="panel">${empty("wifi", "Can't reach the network", "Models you run on this device still work.", html`<button class="btn sm out" data-act="netRetry">Retry</button>`)}</div>`;
  } else if (!all.length && n.state !== "online") {
    body = html`<div class="panel"><div class="empty"><span class="spin"></span><b>Searching…</b><p>Finding peers that share models.</p></div></div>`;
  } else if (!all.length) {
    body = html`<div class="panel">${empty("compass", "No models discovered yet", "They appear as peers announce them.", refreshBtn("btn sm out"))}</div>`;
  } else if (!ms.length) {
    const title = q ? "No models match your search" : `No ${f.kind === "all" ? "" : (KIND[f.kind] || f.kind).toLowerCase() + " "}models match these filters`;
    body = html`<div class="panel">${empty("compass", title, "Clear a filter to see more.", html`<button class="btn sm out" data-act="set" data-arg="mf.q=|mf.free=false|mf.trusted=false|mf.cards=false|mf.pinned=false|mf.kind=all">Clear filters</button>`)}</div>`;
  } else if (f.view === "tiles") {
    // A tile opens the model's details (its upper part is the button, for the keyboard; a click on the
    // tile's free space does the same); its foot holds the same "Use ▾" as a list row.
    body = html`<div class="gauto">${ms.map((m) => html`<div class="panel pad col mtile" data-act="drawer" data-arg="${"model|" + m.id}"><button class="mtileb" data-act="drawer" data-arg="${"model|" + m.id}" title="${"Details of " + m.name}"><div class="row nw" ${dimmed(m)}>${mlogo(m.id)}<span class="col tight grow" style="gap:0">${mname(m.id, { shown: m.name })}<span class="xs dim">${KIND[m.kind]}${m.params ? " · " + m.params : ""} · ${askShort(m)} · ${priceTxt(m)}</span></span>${m.remote.length === 1 ? trust(tierNum(m.remote[0].t.tier), true) : m.remote.length ? trustedOf(m, "xs") : ""}</div><div class="row tight">${m.cnt ? heads(m.cnt) : ""}<span class="xs dim">${m.cnt ? computers(m.cnt) : "No peer listed now"}${m.speed ? " · " + m.speed.v + " tok/s" : ""}</span></div></button><div class="row tight mtft">${marks(m)}<span class="mtuse">${useButton(m.id)}</span></div></div>`)}</div>`;
  } else {
    body = html`<div class="panel tw mlist"><table><thead><tr><th>Model</th><th>For</th><th class="n" title="The size the model's name states, in parameters.${unlessPlanned(html` Download size is planned.`)}">Size</th><th>Peers</th><th class="n" title="Known for models this device has served or chatted with">Speed</th><th class="n" title="${"What the peers sharing it say they ask for the question (in) and the answer (out): the lowest. " + NOT_CHARGED}">Price<div class="xs dim" style="font-weight:400">${PRICE_UNIT}</div></th>${tech(html`<th class="n" title="${WEIGHT_TIP}">Credits a token</th>`)}<th title="${"How far your app has checked the peers that share it" + (S.adv ? ". Under it, with advanced details: what your app has learned from using them (reputation)." : "")}">Trust</th><th></th></tr></thead><tbody>
      ${ms.map((m) => html`<tr class="clk" data-act="drawer" data-arg="${"model|" + m.id}" ${dimmed(m)}><td><div class="row tight mrow"><span class="row nw tight">${mlogo(m.id, "sm")}${mname(m.id, { shown: m.name })}</span>${marks(m)}</div></td><td class="sub">${KIND[m.kind]}</td><td class="n">${m.params || "—"}</td><td><span class="row nw tight">${m.cnt ? html`${heads(m.cnt, 5)}<span class="num sm">${m.cnt}</span>` : html`<span class="dim">—</span>`}</span></td><td class="n">${speedTxt(m)}</td><td class="n">${askCell(m)}</td>${tech(html`<td class="n" style="white-space:nowrap" title="${rateWhy(m.id)}">${rateRange(m.id).replace(" credits a token", "")}</td>`)}<td>${modelTrust(m)}${tech(m.rep != null ? html`<div class="xs dim num repl" title="What your app has learned from using the peers that share it">reputation ${m.rep}</div>` : "")}</td><td class="act">${useButton(m.id)}</td></tr>`)}</tbody></table></div>`;
  }

  return html`<div class="row"><div class="row tight">${KINDS.map((k) => html`<button class="chip" aria-pressed="${f.kind === k ? "true" : "false"}" data-act="set" data-arg="${"mf.kind=" + k}">${k === "all" ? "All" : KIND[k]}</button>`)}</div><span class="grow"></span>${seg("mf.view", [["table", html`${ic("filter", "sm")}List`], ["tiles", html`${ic("layers", "sm")}Tiles`]])}</div>
    <div class="row">${tg("free", "Small models only")}${tg("trusted", "Trusted or better")}${tg("cards", "From my cards")}${tg("pinned", "Pinned")}${plannedInline(html`<button class="chip">${ic("eyeoff", "sm")}Show uncensored models</button>`, "Hiding uncensored models until you opt in is planned. Currently every announced model is listed.")}<span class="grow"></span><span class="row nw tight sortby"><span class="sm sub">Sort</span>${sel("mf.sort", [["provs", "Most peers"], ["rep", "Reputation"], ["speed", "Fastest"], ["usdc", "Lowest price"], ["price", "Fewest credits"], ["name", "Name"]], { cls: "auto", label: "Sort" })}</span></div>
    ${all.length && (n.state === "starting" || n.state === "connecting") ? html`<div class="row tight sm sub"><span class="spin"></span>Searching… Finding peers that share models.</div>` : ""}
    ${body}`;
}

// ── Top and wanted, Value for money: designs with example values (inert) ──
const EX_TOP = [["qwen3:8b", 6, 41, "4.1M"], ["gemma3:4b", 9, 58, "2.8M"], ["qwen3-coder:30b", 2, 76, "2.2M"], ["llama3.3:70b", 1, 14, "1.9M"]];
const EX_WANTED = [["llama3.3:70b", 212, 1, true], ["qwen3-coder:30b", 148, 2, false], ["flux.1-schnell", 96, 1, false], ["phi-4:14b", 61, 3, false]];
// id, kind, credit weight, computers, size in GB, tokens per second, capability score
const EX_VALUE = [["qwen3:8b", "chat", 4, 6, 5.2, 41, 58], ["gemma3:4b", "chat", 1, 9, 3.3, 58, 44], ["phi-4:14b", "chat", 12, 3, 9.1, 27, 66], ["mistral-small:24b", "chat", 12, 2, 14, 19, 71], ["llama3.3:70b", "chat", 30, 1, 43, 14, 86], ["qwen3-coder:30b", "code", 12, 2, 19, 76, 79], ["deepseek-r1:8b", "code", 4, 4, 5.2, 38, 61]];
// id -> [download size in GB, publisher's repository]
const EX_HOST = { "llama3.3:70b": [43, "meta-llama/Llama-3.3-70B-Instruct"], "qwen3-coder:30b": [19, "Qwen/Qwen3-Coder-30B"], "flux.1-schnell": [23, "black-forest-labs/FLUX.1-schnell"], "phi-4:14b": [9.1, "microsoft/phi-4"], "qwen3:8b": [5.2, "Qwen/Qwen3-8B-GGUF"], "gemma3:4b": [3.3, "google/gemma-3-4b-it"] };

function wanted() {
  return html`<div class="g2"><div class="panel"><div class="phd"><h3 class="grow">Top on the network this week</h3></div><div class="tw"><table><thead><tr><th>Model</th><th class="n">Peers</th><th class="n">Speed</th><th class="n">Tokens, 7 days</th><th></th></tr></thead><tbody>${EX_TOP.map((r) => html`<tr><td class="mname">${r[0]}</td><td class="n">${r[1]}</td><td class="n">${r[2]} tok/s</td><td class="n">${r[3]}</td><td class="act"><button class="btn sm out">Chat now</button></td></tr>`)}</tbody></table></div></div>
    <div class="panel"><div class="phd"><h3 class="grow">Wanted: asked for, but few peers serve it</h3></div><div class="tw"><table><thead><tr><th>Model</th><th class="n">Votes</th><th class="n">Peers</th><th></th></tr></thead><tbody>${EX_WANTED.map((r) => html`<tr><td><span class="mname">${r[0]}</span>${r[3] ? html` ${pill("needs a large GPU", "")}` : ""}</td><td class="n">${r[1]}</td><td class="n">${r[2]}</td><td class="act"><button class="btn sm out">Vote</button><button class="btn sm out">Host this</button></td></tr>`)}</tbody></table></div>
    <div class="row" style="padding:10px 14px;border-top:1px solid var(--line)"><input class="inp" type="text" id="i-suggest" placeholder="Suggest a model, for example a Hugging Face name" aria-label="Suggest a model" autocomplete="off" spellcheck="false"><button class="btn sm out">Suggest</button></div></div></div>
`;
}
function value() {
  const W = 640, H = 230;
  const r1 = (v) => (Math.round(v * 10) / 10).toFixed(1);
  const x = (p) => 50 + ((W - 70) * Math.log10(1 + p)) / Math.log10(160), y = (c) => H - 28 - ((H - 48) * (c - 40)) / 50;
  const dot = (m, i) => {
    const cx = x(m[2]) + (m[2] > 4 ? 0 : (i % 3) * 16 - 10), cy = y(m[6]);
    return html`<g><circle cx="${r1(cx)}" cy="${r1(cy)}" r="${5 + m[3]}" fill="${m[1] === "code" ? "var(--c3)" : "var(--c1)"}" opacity=".8"><title>${m[0]}</title></circle><text x="${r1(cx)}" y="${r1(cy - 9 - m[3])}" text-anchor="middle" style="fill:var(--ink2)">${m[0]}</text></g>`;
  };
  return html`<div class="panel pad col"><div class="row"><h3 class="grow">What you get for what you pay</h3><span class="lgd"><i></i>Chat</span><span class="lgd"><i style="background:var(--c3)"></i>Code</span></div>
    <div class="tw"><svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Capability against price" style="min-width:520px">${[40, 50, 60, 70, 80, 90].map((c) => html`<line class="gl" x1="50" x2="${W - 20}" y1="${r1(y(c))}" y2="${r1(y(c))}"/><text x="44" y="${r1(y(c) + 3)}" text-anchor="end">${c}</text>`)}${[1, 4, 12, 30, 75, 150].map((p) => html`<text x="${r1(x(p))}" y="${H - 10}" text-anchor="middle">×${p}</text>`)}
      <text x="12" y="16">Capability score</text>
      ${EX_VALUE.map(dot)}</svg></div>
</div>
    <div class="panel tw"><table><thead><tr><th>Model</th><th class="n">General</th><th class="n">Coding</th><th class="n">Maths</th><th class="n" title="${WEIGHT_TIP}">Credits a token</th><th class="n">First word</th><th class="n">Speed</th></tr></thead><tbody>${EX_VALUE.map((m) => html`<tr><td class="mname">${m[0]}</td><td class="n">${m[6]}</td><td class="n">${m[6] + (m[1] === "code" ? 9 : -6)}</td><td class="n">${m[6] - 4}</td><td class="n" style="white-space:nowrap">${rateRange(m[0]).replace(" credits a token", "")}</td><td class="n">${(0.3 + m[4] / 30).toFixed(1)} s</td><td class="n">${m[5]} tok/s</td></tr>`)}</tbody></table></div>`;
}

const tabRow = (n) => tabs("modelTab", tabItems(MODEL_TABS, { explore: html` <span class="pill" style="height:18px">${n}</span>` }));
UI.screens.models = () => {
  ensureMarket();
  const f = S.mf, all = catalogue(), tab = liveTab(MODEL_TABS, S.modelTab);
  // Discover has its own search and nothing to refresh.
  if (tab === "discover") {
    return html`<div class="pg"><div class="ph"><div><h2>Models</h2>${moreP("models.discover.intro", "Find a model to download and run.", "You can share it afterwards.", { name: "the Discover tab" })}</div></div>
    ${tabRow(all.length)}
    ${discoverTab()}</div>`;
  }
  return html`<div class="pg"><div class="ph"><div><h2>Models</h2><p>Every model people are sharing right now: how fast it is, what it costs, and how far it has been checked.</p></div><span class="grow"></span>${refreshBtn()}<div class="srch" style="width:240px">${ic("search", "sm")}<input class="inp" id="mq" data-bind="mf.q" data-filter value="${f.q || ""}" placeholder="Search models" aria-label="Search models" autocomplete="off" spellcheck="false"></div></div>
    ${tabRow(all.length)}
    ${tab === "wanted" ? html`${plannedScreen(wanted(), "The top list and the wanted board aren't built yet. The values shown are examples.")}${moreNote("models.wanted.note", "Votes and hosting pledges are counted by a small public service. If it can't be reached this page says “Board unavailable” and the rest of the app carries on.", { label: "About these boards", name: "the top and wanted boards" })}`
      : tab === "value" ? html`${plannedScreen(value(), "Capability scores and a price for each model aren't in the app yet. The values shown are examples.")}${moreNote("models.value.note", "Higher is more capable; further left counts fewer credits; a bigger dot has more peers behind it. Scores come from public tests of each model family. A model with no score is marked “unrated”.", { label: "About this chart", name: "the value for money chart" })}`
      : sharedNow(all)}</div>`;
};

// ── the most this user would pay (opened from the ⌘K palette) ──
let capRef = null, capBusy = false;
UI.modals.pricecap = () => {
  if (S.modal && S.modal !== capRef) { capRef = S.modal; S.capText = String(state?.settings?.max_price_per_mtok || ""); S.capErr = ""; }
  const has = !!capMicros();
  return {
    t: "The most you'd pay", label: "Price cap",
    b: html`${moreP("models.pricecap.intro", "A ceiling in USDC for a million tokens.", "It is held against the dearer side of a price (question or answer).", { cls: "sub", name: "the price cap" })}
      ${fld("USDC for a million tokens", inp("capText", "2.00", { enter: "capSave", autofocus: true }), "Leave it empty for no ceiling")}
      ${S.capErr ? note("warn", "warn", S.capErr) : ""}
      ${note("", "info", html`<b>Currently it only marks models.</b> A model whose every peer asks more is marked “over your cap” in the list. ${NOT_CHARGED} The cap doesn't keep a peer that asks more from being used, with or without payment channels.`)}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button>${has ? html`<button class="btn sm out" data-act="capSave" data-arg="clear" ${capBusy ? html`disabled` : ""}>No ceiling</button>` : ""}<span class="grow"></span><button class="btn sm pri" data-act="capSave" ${capBusy ? html`disabled` : ""}>Save</button>`,
  };
};

// ── model details ──
const PATHS = { direct: "Direct", relay: "Relay", mixed: "Direct and relay" };
// This app opens a connection to another computer only when it sends it a request, and closes it
// after a while unused: no open connection is the usual state, not a fault.
const ON_USE_TIP = "No connection is open to it right now. This app connects to a peer when it sends it a request, and closes the connection after a while unused.";
/** Engine model `m`'s reach by Share models' policy: its scope and the real groups it is limited to. */
const reachOfOwn = (m) => { const p = boot.policy || {}; return { scope: scopeIn(p, m), groups: groupsIn(p, m) }; };
/**
 * How this computer's own copy of a model is shared, for the details drawer: `{ row, note }`.
 * A model that is shared but not on the network now is either shared with a group only, or shared
 * with everyone while sharing is paused, held by a rule or still starting.
 */
function ownSharing(m) {
  if (m.shared) return { row: "sharing it", note: "You are sharing it." };
  if (!m.sharedQuietly) return { row: "not shared", note: "" };
  // Card holders (perhaps a group as well), or a group: never announced, so worded by its reach.
  const r = reachOfOwn(m.here.model);
  if (r.scope !== "global") { const t = reachText(r.scope, r.groups); return { row: t.row, note: t.note }; }
  const sh = sharing();
  if (sh.state === "paused" || sh.state === "held" || sh.state === "scheduled_off") return { row: "shared with everyone · paused", note: `You share it with everyone, but sharing is paused now (${sh.label}). It is back on the network when sharing resumes.` };
  if (sh.state === "stopping") return { row: "shared with everyone · stopping", note: "You share it with everyone, but sharing is stopping." };
  if (snap?.gate?.state === "private_only") return { row: "shared with everyone · groups only now", note: "You share it with everyone, but right now this device shares with your groups only." };
  return { row: "shared with everyone · starting", note: "You share it with everyone. It joins the network in a moment." };
}
/** The drawer's Credits fact: the range and its reason, in one sentence. */
function creditWords(m) {
  const r = creditRate(m.id);
  const why = m.w.stated ? ", by the size its name states." : ": its name states no size, so it counts as the smallest.";
  if (r.trusted === r.now) return `${r.now} credits a token, whichever peer answers${why}`;
  return `${r.now} credits a token while your app is still checking the peer that answers, up to ${r.trusted.toLocaleString("en-US")} once your app trusts it${why}`;
}
// ── what a model's engine on this computer reports about it (model_facts) ──
// The backend asks the engine at its standard local address, caches the answer and never fails;
// the drawer asks once when it opens, draws what it has, and repaints when the answer comes.
// Kept here per (engine, model): an answer for good this session, a failed read for 20 s.
const factsCache = new Map();
const factsKey = (engine, model) => engine + "\u0000" + model;
/** The facts answer for (engine, model): { pending } while asked, the answer, or { error }. */
function factsFor(engine, model) {
  const k = factsKey(engine, model), c = factsCache.get(k);
  if (c && (c.pending || c.res?.state === "read" || c.res?.state === "not_local" || Date.now() - c.at < 20000)) return c;
  const entry = { pending: true, at: Date.now() };
  factsCache.set(k, entry);
  call("model_facts", { engine, model }).then(
    (res) => { factsCache.set(k, { res: res || null, at: Date.now() }); },
    (e) => { factsCache.set(k, { error: String(e), at: Date.now() }); },
  ).finally(render);
  return entry;
}
const ABILITY = { tools: "Tool calling", thinking: "Thinking", vision: "Images in", audio: "Audio in", embedding: "Embeddings", insert: "Fill in the middle" };
const fmtBytes = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);
const fmtInt = (n) => Math.round(n).toLocaleString("en-US");
const fromName = (f) => (f && f.source === "name" ? html` <span class="dim sm">(stated in its name)</span>` : "");
const NOT_KNOWN = html`<span class="dim">Not known</span>`;
/** The engine's facts about model `id` as rows of the drawer's Facts list (with a line under them). */
function engineFacts(id, here) {
  // A model shared from this computer whose engine the app can't name: nothing to ask.
  if (here && !here.engine) return { rows: "", line: "Its engine on this device couldn't be named, so its size, context and abilities aren't known." };
  const engine = here ? here.engine : "", model = here ? here.model : id;
  const c = factsFor(engine, model);
  if (c.pending) return { rows: "", line: here ? "Reading what its engine reports…" : "" };
  if (c.error) return { rows: "", line: `Couldn't read what its engine reports: ${c.error}` };
  const r = c.res || { state: "not_local", facts: {} };
  const f = r.facts || {};
  const val = (k) => (f[k] && f[k].value != null && f[k].value !== "" ? f[k] : null);
  const link = (k) => (val(k) && /^https:\/\//.test(String(f[k].value)) ? html` <button class="ib sm" data-act="factLink" data-arg="${k + "|" + engine + "|" + model}" title="${String(f[k].value)}">${ic("ext", "sm")}</button>` : "");
  const local = r.state !== "not_local";
  const ctx = val("context_max"), run = val("context_loaded");
  const ctxWords = ctx
    ? html`up to ${fmtInt(ctx.value)} tokens <span class="dim sm">(about ${fmtInt(ctx.value * 0.75)} words)</span>${run && run.value < ctx.value ? html`, running with ${fmtInt(run.value)} now` : ""}`
    : run ? html`${fmtInt(run.value)} tokens, as its engine runs it now` : "";
  const ab = val("abilities") && Array.isArray(f.abilities.value) ? f.abilities.value.filter((a) => Object.prototype.hasOwnProperty.call(ABILITY, a)) : null;
  const params = val("parameters"), count = val("parameter_count");
  const rows = html`
    ${local ? html`<dt>Size</dt><dd class="num">${val("size_bytes") ? `${fmtBytes(f.size_bytes.value)} on disk` : NOT_KNOWN}</dd>` : ""}
    ${params && (params.source === "engine" || !local) ? html`<dt>Parameters</dt><dd class="num" title="${count ? fmtInt(count.value) + " parameters" : ""}">${params.value}${fromName(params)}</dd>` : count && local ? html`<dt>Parameters</dt><dd class="num">${fmtInt(count.value)}</dd>` : ""}
    ${val("quantization") ? html`<dt>Quantisation</dt><dd class="mono">${f.quantization.value}${fromName(f.quantization)}</dd>` : ""}
    ${local ? html`<dt>Context</dt><dd class="num">${ctxWords || NOT_KNOWN}</dd>` : ""}
    ${local ? html`<dt>Can do</dt><dd class="row tight">${ab ? (ab.length ? ab.map((a) => pill(ABILITY[a], "br")) : html`<span>Text only</span>`) : NOT_KNOWN}</dd>` : ""}
    ${local ? html`<dt>Licence</dt><dd>${val("licence") ? html`<span title="As its file states it">${f.licence.value}</span>${link("licence_link")}` : NOT_KNOWN}</dd>` : ""}
    ${local ? html`<dt>Published by</dt><dd>${val("published_by") ? f.published_by.value : NOT_KNOWN}</dd>` : ""}
    ${val("based_on") ? html`<dt>Based on</dt><dd>${f.based_on.value}${val("based_on_by") ? ` by ${f.based_on_by.value}` : ""}${link("based_on_link")}</dd>` : ""}
    ${tech(html`${val("format") ? html`<dt>File format</dt><dd class="mono">${f.format.value}</dd>` : ""}${val("family") ? html`<dt>Architecture</dt><dd class="mono">${f.family.value}</dd>` : ""}`)}`;
  const line = !local
    ? "Size, context, abilities and licence aren't known for models that only other peers run yet."
    : r.state === "read" ? `As ${engineWord(engine)} on this device reports it.` : r.detail || "Its engine didn't say.";
  return { rows, line };
}
const ENGINE_WORDS = { ollama: "Ollama", "llama.cpp": "llama.cpp", "lm-studio": "LM Studio", vllm: "vLLM", sglang: "SGLang", moex: "MoE-X", exo: "Exo", comfyui: "ComfyUI" };
const engineWord = (e) => ENGINE_WORDS[e] || e || "its engine";
/** For tests: forget the facts read so far. */
export function forgetModelFacts() { factsCache.clear(); }

// ── where a model came from: this computer's own record, and what sharers state ──
const localSrc = new Map();   // engine model -> { res, busy, at } (model_source asks only this computer's engine)
function localSource(model) {
  let e = localSrc.get(model);
  if (!e || (!e.busy && Date.now() - e.at > 60000)) {
    e = e || { res: null, busy: false, at: 0 };
    e.busy = true; localSrc.set(model, e);
    call("model_source", { model }).then((r) => { e.res = r || null; }, () => {}).finally(() => { e.busy = false; e.at = Date.now(); render(); });
  }
  return e.res;
}
/** "Where it came from" for this computer's copy, and "Source (stated by the sharer)" with any disagreement. Information only. */
function sourceFacts(id, here) {
  const own = here && here.model ? localSource(here.model) : null;
  const st = state?.model_sources && Object.prototype.hasOwnProperty.call(state.model_sources, id) ? state.model_sources[id] : null;
  const stated = st && st.disagree ? (Array.isArray(st.stated) ? st.stated.map((l) => sourceWords(l)?.words || l).join("; ") : typeof st.stated === "number" ? `${st.stated} sources` : String(st.stated || "")) : "";
  const rows = html`${own?.text ? html`<dt>Where it came from</dt><dd>${own.text}</dd>` : ""}${st?.link && st.basis !== "own" ? sourceRow(st.link, "Source (stated by the sharer)") : ""}`;
  if (!own?.text && !st) return "";
  return html`<dl class="kv">${rows}</dl>${st?.disagree ? html`<span class="xs dim">Peers sharing this model state different sources (${stated}).</span>` : ""}`;
}
// ── "Published file": whether this computer's copy is the file its publisher put out ──
// Information only (contract weights-match): it changes no trust, sorting or routing.
const ROLE = { weights: "weights", projector: "vision part", adapter: "adapter", config: "settings" };
const MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const dayWords = (ms) => { const d = new Date(ms); return `${d.getDate()} ${MON[d.getMonth()]} ${d.getFullYear()}`; };
// Eight characters of a fingerprint (the whole value on hover), so the file table fits the drawer.
// A settings file is compared by Hugging Face's Git blob id (40 hex, no prefix): labelled so on hover,
// never called a fingerprint.
const fpShort = (d, kind = "sha256") => (d ? html`<span class="mono" title="${kind === "git_blob" ? "Git blob id " + d : d}">${String(d).replace(/^sha256:/, "").slice(0, 8)}…</span>` : html`<span class="dim">Not known</span>`);
/**
 * A line as the backend wrote it. A command in brackets in it (the Ollama service account's advice:
 * "(sudo usermod -aG ollama $USER)") is shown as text to select and copy, never as something to run.
 */
function lineWords(line) {
  const m = /^([\s\S]*?)\((sudo [^()]+)\)([\s\S]*)$/.exec(String(line));
  return m ? html`${m[1]}(<code class="mono selall">${m[2]}</code>)${m[3]}` : String(line);
}
// Checked by Ollama's own record, not by reading the file (contract weights-match, Changed 11 Dec 2026).
const BY_RECORD = new Set(["record_matches", "record_differs"]);
/** The row for a model on this computer (`here`: { engine, model }); nothing for a model only other computers run. */
export function publishedFile(here) {
  if (!here || !here.engine) return "";
  const v = weightsView(here.engine, here.model);
  if (!v) return html`<dl class="kv wpub"><dt>Published file</dt><dd class="dim">Reading…</dd></dl>`;
  const pct = v.state === "hashing" && v.progress?.total > 0 ? Math.max(0, Math.min(100, Math.floor((v.progress.done * 100) / v.progress.total))) : null;
  const btn = v.can_check_now ? html`<button class="btn sm out" data-act="weightsNow" data-arg="${here.engine + "|" + here.model}" title="${checkNowTip(v)}">Check now</button>` : "";
  // "Not checked": its line is the button's tooltip, not a line of its own.
  const line = v.state === "not_checked" ? "" : v.line;
  const files = Array.isArray(v.files) && v.files.length ? html`<div class="tw"><table class="wfiles"><thead><tr><th>File</th><th>Part</th><th>${BY_RECORD.has(v.state) ? "Ollama's record" : "This device"}</th><th>Published</th><th></th></tr></thead><tbody>${v.files.map((f) => html`<tr><td class="mono sm" title="${f.name}">${f.name}</td><td class="sm">${ROLE[f.role] || f.role}</td><td>${fpShort(f.local, f.id_kind)}</td><td>${fpShort(f.published, f.id_kind)}</td><td>${f.same === true ? html`<span title="The same">${ic("check", "sm")}</span>` : f.same === false ? html`<span title="Different">${ic("x", "sm")}</span>` : html`<span class="dim" title="Not compared">—</span>`}</td></tr>`)}</tbody></table></div>` : "";
  const adv = tech(html`<dl class="kv"><dt>Fingerprint</dt><dd class="mono wfp">${v.digest || html`<span class="dim">Not known yet</span>`}</dd>${v.source_text ? html`<dt>Published as</dt><dd>${v.source_text}${v.source?.guessed ? html` <span class="dim sm">(guessed from where the file is kept)</span>` : ""}</dd>` : ""}${v.checked_at_ms ? html`<dt>Publisher asked</dt><dd>${dayWords(v.checked_at_ms)}</dd>` : ""}</dl>${files}${v.note ? html`<span class="xs dim">${v.note}</span>` : ""}`);
  return html`<dl class="kv wpub"><dt>Published file</dt><dd><div class="row tight"><span>${v.label}</span>${btn}</div>${pct != null ? html`<div class="wbar" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><i style="${"width:" + pct + "%"}"></i></div>` : ""}${line ? html`<div class="xs dim">${lineWords(line)}</div>` : ""}</dd></dl>${adv}`;
}
/** One computer's credits a token now, from this app's trust in it for this model (no answer yet: new to your app). */
/** The speed this app measured from `peer` for `model` (`transfers.provider_speeds`), or null. */
function provSpeed(model, peer) {
  const r = (snap?.transfers?.provider_speeds || []).find((x) => x.model === model && x.provider === peer);
  return r && Number.isFinite(r.tps) ? r : null;
}
/** A computer's region line: the Network screen's place lookup, for computers connected now only. */
function provRegion(peer) {
  const r = peerRegion(peer);
  if (r.words) return html`<div class="xs dim" title="From the place lookup on this device, by the address it is connected on">${r.words}</div>`;
  const why = r.why === "relay" ? "Reached through a relay, so no address is seen." : r.why === "gone" ? "Region is known only for peers connected now." : "Its address isn't on the place list.";
  return html`<div class="xs dim" title="${why}">Region not known</div>`;
}
const provCredits = (id, t) => html`<div class="xs dim" title="${"Credits a token from this peer, from how far your app trusts it for this model. " + rateWhy(id)}">Credits a token: ${rateNow(id, t && t.tier)}</div>`;
UI.drawers.model = (id) => {
  if (!id) return null;
  const all = catalogue();
  const m = all.find((x) => x.id === id) || build(id, context());
  const listed = all.some((x) => x.id === id);
  const fam = famOf(id), n = net();
  const conn = new Map();
  for (const p of snap?.network?.peers || []) conn.set(p.peer_id, p.path);
  const rows = m.remote.length + (m.here ? 1 : 0);
  const sharers = m.remote.length + (m.shared ? 1 : 0);
  const mine = m.here ? ownSharing(m) : null;
  const ownTps = modelAvgTps(id);
  const myAsk = m.here ? ownPriceOf(m.here.model) : null;
  const facts = html`<dl class="kv">${fam ? html`<dt>Family</dt><dd>${[fam, m.params].filter(Boolean).join(" · ")}</dd>` : m.params ? html`<dt>Parameters</dt><dd>${m.params} <span class="dim sm">(stated in its name)</span></dd>` : ""}<dt>For</dt><dd>${KIND[m.kind]} <span class="dim sm">(read from its name)</span></dd><dt>Price</dt><dd>${m.ask ? html`<span class="num">${priceWords(m.ask.from)}</span> <span class="dim sm">(${m.ask.free ? `stated by ${m.ask.priced} of ${m.ask.priced + m.ask.free} peers, the rest ask nothing` : m.ask.priced > 1 ? "the lowest stated" : "as its peer states"}; charged only with payment channels on)</span>${aboveCap(m) ? html` ${pill("over your cap", "warn")}` : ""}` : marketPending() ? html`<span class="dim">Reading what each peer asks…</span>` : marketFailed() ? html`<span class="dim">Couldn't be read just now</span>` : html`Free <span class="dim sm">(no peer sharing it states a price)</span>`}</dd><dt>Credits</dt><dd title="${rateWhy(id)}">${creditWords(m)}</dd>${m.speed ? html`<dt>Speed</dt><dd class="num">${m.speed.v} tok/s <span class="dim sm">(${m.speed.src.toLowerCase()})</span></dd>` : ""}${tech(html`${m.rep != null ? html`<dt>Reputation</dt><dd class="num">${m.rep}</dd>` : ""}<dt>Model id</dt><dd class="mono">${id}</dd>`)}</dl>`;
  const ef = engineFacts(id, m.here);
  // Pirate Face (contract pirateface): the lookup and the check for this computer's own copy, and the
  // seed command when its source is a Hugging Face repository. Not for a source the app only guessed
  // from a folder name (review 11 Dec, finding 7): seeding asks the user to fetch and hand out a
  // repository nobody has said this file came from. "Where it came from" still shows the guess as one.
  const ownSrc = m.here && m.here.engine ? localSource(m.here.model) : null;
  const ownLink = ownSrc && ownSrc.found !== "guess" ? ownSrc.link : "";
  const pf = m.here && m.here.engine ? html`${pfRows(m.here, weightsView(m.here.engine, m.here.model))}${seedSection(ownLink, m.here.model)}` : "";
  const more = html`${ef.rows ? html`<dl class="kv">${ef.rows}</dl>` : ""}${ef.line ? html`<span class="xs dim">${ef.line}</span>` : ""}${publishedFile(m.here)}${pf}${sourceFacts(id, m.here)}`;
  // Four columns, so the table fits the drawer: a computer's trust and what a token from it counts sit under its id.
  const table = rows ? html`<div class="panel tw"><table class="provs"><thead><tr><th>Peer</th><th title="${"How this app reaches it now. " + ON_USE_TIP}">Path</th><th class="n">Speed</th><th class="n" title="${"What it says it asks for the question (in) and the answer (out). " + NOT_CHARGED}">Price<div class="xs dim" style="font-weight:400">${PRICE_UNIT}</div></th></tr></thead><tbody>
      ${m.here ? html`<tr><td><b style="font-weight:500">This device</b><div class="xs dim">${mine.row}${tech(m.here.engine ? " · " + m.here.engine : "")}</div></td><td class="sm">Local</td><td class="n">${ownTps ?? "—"}</td><td class="n">${myAsk ? html`<span class="num" style="white-space:nowrap" title="${"What this device asks others: " + priceWords(myAsk) + ". Your own chats with it are never priced."}">${priceShort(myAsk)}</span>` : html`<span class="dim">Free</span>`}</td></tr>` : ""}
      ${m.remote.map((p) => html`<tr><td><span class="mono" title="${p.libp2p_peer_id}">${peerShort(p.libp2p_peer_id)}</span>${p.via_card ? html` ${pill(p.private ? html`${ic("lock", "sm")}your private card` : "your card", p.private ? "info" : "")}` : ""}<div class="row tight">${provTrust(p.t, true)}</div>${provCredits(id, p.t)}${tech(p.rep != null ? html`<div class="xs dim">reputation ${Math.round(p.rep)}</div>` : "")}</td><td class="sm">${own(PATHS, conn.get(p.libp2p_peer_id)) || html`<span class="dim" title="${ON_USE_TIP}">Connects when used</span>`}${provRegion(p.libp2p_peer_id)}</td><td class="n">${(() => { const sp = provSpeed(id, p.libp2p_peer_id); return sp ? html`<span class="num" title="${`Measured by this app over ${sp.answers} answer${sp.answers === 1 ? "" : "s"} from this peer, since the app started`}">${Math.round(sp.tps)}</span>` : html`<span class="dim" title="This app hasn't had an answer from this peer since it started">Not known</span>`; })()}</td><td class="n">${provAsk(id, p.libp2p_peer_id, !!m.here)}</td></tr>`)}</tbody></table></div>`
    : html`<div class="panel">${empty("compass", "No peer is sharing it right now", listed ? "It is still listed because your local API can serve it, or it was seen a moment ago." : "It may have left the network. Refresh the list to check.")}</div>`;
  // The source the computers sharing it state (one they agree on): "Run it yourself" with Pirate Face.
  const stSrc = !m.here && state?.model_sources && Object.prototype.hasOwnProperty.call(state.model_sources, id) ? state.model_sources[id] : null;
  const netSource = stSrc && !stSrc.disagree && typeof stSrc.link === "string" ? stSrc.link : "";
  const yours = m.here
    ? note("br", "share", html`<b>You have this model.</b> ${mine.note || "Share it and earn credits when others use it."}`, m.shared || m.sharedQuietly ? html`<button class="btn sm out" data-act="go" data-arg="share">Manage</button>` : html`<button class="btn sm brand" data-act="shareStart" data-arg="${m.here.model}">Share it</button>`)
    : netSource && hfRepoOf(netSource) ? runSection(netSource, "", "network", id)
    : planned(note("", "dl", html`<b>Run it yourself.</b> It would run well on this device.`, html`<button class="btn sm out">Get it</button>`), "Getting a model in one step, with a check that it fits this device, is planned");
  return {
    t: m.name, label: "Model details",
    h: html`${mlogo(id, "lg")}<div class="col tight" style="gap:0"><h2 class="mname" style="font-size:15px" title="${m.name}">${m.name}</h2><span class="sm sub">${KIND[m.kind]} · ${priceTxt(m)}</span></div>`,
    b: html`${hideLogoControl(id)}<div class="row tight"><button class="btn brand sm" data-act="useModel" data-arg="${id}">${ic("chat")}Chat with it</button><button class="btn out sm" data-act="pin" data-arg="${id}">${ic("pin")}${m.pinned ? "Unpin" : "Pin"}</button>${toolUsable(id) ? html`<button class="btn out sm" data-act="pop" data-arg="${"usein|" + id + "|340"}" aria-haspopup="menu">${ic("term")}Use in a tool</button>` : ""}</div>
      <div class="col tight"><h4>Facts</h4>${facts}${more}</div>
      <div class="col tight"><div class="row"><h4 class="grow">${rows === sharers ? `${computers(sharers)} ${sharers === 1 ? "shares" : "share"} it` : `${computers(rows)} ${rows === 1 ? "has" : "have"} it · ${sharers} ${sharers === 1 ? "shares" : "share"} it now`}</h4>${!rows ? "" : m.idle ? html`<span class="pill" title="Not seen in the last couple of minutes">idle</span>` : n.state === "online" || m.here ? pill("live", "ok") : ""}</div>
        ${table}${moreNote("models.drawer.peers-note", "Speed is tokens a second as this app received answers from that peer since the app started. Region comes from the address a peer is connected on, so it is known only while connected directly. A peer this app hasn't used for a while reads “Connects when used”: there is no connection open to it until a request goes there.", { name: "the peers that have it" })}</div>
      ${yours}`,
    f: html`${plannedInline(html`<button class="btn sm gh">${ic("flag")}Ask for more peers</button>`, "Votes for a model are planned")}<span class="grow"></span><button class="btn sm gh" data-act="openLink" data-arg="report" title="Opens a problem report on GitHub">Report this model</button>`,
  };
};

// ── use in a tool ──
// POSIX single-quoting, the CLI's own rule (agent/src/launch.rs shell_quote): a model name from the
// network can't run anything when the line is pasted into a terminal.
const shellQuote = (v) => `'${String(v).replace(/'/g, `'\\''`)}'`;
// Whether the `openhydra` command is installed (the lines below need it). Unknown until read.
let cli = null, cliAt = 0, cliBusy = false;
function wantCli() {
  if (cliBusy || Date.now() - cliAt < 10000) return;
  cliBusy = true;
  call("cli_status").then((s) => { cli = s || null; }, () => { cli = null; }).finally(() => { cliBusy = false; cliAt = Date.now(); render(); });
}
// "Use ▾" in the Models list and "Use in a tool" in a model's details are this one menu: chat with
// the model here, or hand it to a coding tool. What each tool line does is said on it. A tool line goes
// through Connect tools' own Connect action, so the system asks first and names the file; the menu
// never writes a tool's settings by itself. Tools are read from connector_status, never guessed.
const TOOL_KINDS = new Set(["chat", "code"]);
/** A name that looks like Best available can't be chosen (as the plain Use refuses it). */
const refusedName = (id) => id !== AUTO_MODEL && looksLikeAuto(id);
/** A model a coding tool can be given: chat or code, and a real model's name (not Best available, not one dressed as it). */
export const toolUsable = (id) => !!id && id !== AUTO_MODEL && !looksLikeAuto(id) && TOOL_KINDS.has(kindOf(id));
const REFUSED = "That model can't be chosen: its name looks like Best available.";
/** The single model "Copy a command…" sets (Claude Code and Codex take one; `launch --model` saves it in their settings). */
const launchLine = (key, id) => `openhydra launch ${key} --model ${shellQuote(id)}`;
/** Whether this model is reached only through a card (or only through a private group's card): `"card"`, `"group"` or "". */
function onlyVia(m) {
  if (m.here || !m.remote.length || !m.remote.every((p) => p.via_card)) return "";
  return m.remote.every((p) => p.private) ? "group" : "card";
}
const toolLine = (st, act, id, title, sub) => html`<button class="mi" data-act="${act}" data-arg="${st.key + "|" + id}">${toolMark(st, "sm")}<span class="col tight" style="gap:0"><b style="font-weight:500">${title}</b><span class="xs dim">${sub}</span></span></button>`;
const offLine = (st, title, sub) => html`<button class="mi useoff" disabled title="${sub}">${toolMark(st, "sm")}<span class="col tight" style="gap:0"><b style="font-weight:500">${title}</b><span class="xs dim">${sub}</span></span></button>`;
/** One tool's line, by its state; null for a tool that isn't on this computer (folded under "Connect another tool…"). */
function toolUseLine(st, id) {
  const label = st.label || st.key;
  if (st.config_error) return offLine(st, label, "Its settings file can't be read. Connect tools says how to fix it.");
  if (!st.declares_models) return st.installed || st.connected ? offLine(st, `${label} always uses Best available`, "It can't be given one model.") : null;
  if (st.connected) {
    const has = toolModels(st);
    if (st.single_model) {
      return has[0] === id ? offLine(st, `${label} already uses it`, "It is the model in its settings.")
        : toolLine(st, "useInTool", id, `Make it ${label}'s model`, "Saved in its settings. Your system asks first.");
    }
    return has.includes(id) ? offLine(st, `Already in ${label}'s models`, `Choose it in ${label}'s model menu.`)
      : toolLine(st, "useInTool", id, `Add to ${label}'s models`, `Then choose it in ${label}'s model menu. Your system asks first.`);
  }
  if (st.installed) return toolLine(st, "connectInTool", id, `Connect ${label} with this model…`, "Shows what changes first.");
  return null;
}
UI.pops.usein = (id) => {
  if (!id) return "";
  const name = displayModelName(id);
  const another = (missing) => html`<button class="mi" data-act="go" data-arg="connect">${ic("plug")}<span class="col tight" style="gap:0"><b style="font-weight:500">Connect another tool…</b>${missing.length ? html`<span class="xs dim">Not found on this device: ${missing.join(", ")}</span>` : ""}</span></button>`;
  if (refusedName(id)) return html`<div class="xs dim usenote">${REFUSED}</div><hr>${another([])}`;
  const chat = html`<button class="mi" data-act="useModel" data-arg="${id}">${ic("chat")}<span class="col tight" style="gap:0"><b style="font-weight:500">Chat here</b><span class="xs dim">A new chat with ${name}</span></span></button>`;
  if (!toolUsable(id)) return html`${chat}<hr>${another([])}`;
  wantCli(); freshTools();
  const t = toolList(), m = catalogue().find((x) => x.id === id) || build(id, context());
  const missing = [], lines = [];
  for (const st of t.list) { const l = toolUseLine(st, id); if (l) lines.push(l); else missing.push(st.label || st.key); }
  const tools = !t.ready ? html`<div class="xs dim usenote"><span class="spin"></span> Looking for coding tools on this device…</div>`
    : !t.list.length ? html`<div class="xs dim usenote">Couldn't look for your coding tools.${t.err ? " " + t.err : ""}</div>`
    : lines;
  // Claude Code and Codex take one model: `launch --model` saves it in their settings, then starts them.
  const launchable = t.list.filter((st) => (st.key === "claude" || st.key === "codex") && st.installed);
  const cliMissing = cli && (!cli.on_path || cli.managed_broken);
  const copies = launchable.length ? html`<div class="gh">Or start it from a terminal</div>${launchable.map((st) => html`<button class="mi" data-act="copy" data-arg="${launchLine(st.key, id)}">${ic("copy")}<span class="col tight" style="gap:0"><b style="font-weight:500">Copy a command that starts ${st.label} with it</b><span class="xs dim">It also saves it as ${st.label}'s model.</span><span class="mono xs dim">${launchLine(st.key, id)}</span></span></button>`)}
    ${cliMissing ? html`<div class="xs dim usenote">The <span class="mono">openhydra</span> command ${cli.managed_broken ? "is installed but broken" : "isn't installed yet"}. Connect tools sets it up.</div>` : ""}` : "";
  const via = onlyVia(m);
  const viaNote = via ? html`<div class="xs dim usenote">${via === "group" ? "You have this model through a private group. A tool loses it when you leave the group." : "You have this model through a card. A tool loses it when the card expires."}</div>` : "";
  return html`<div class="gh">Use ${name}</div>${chat}<hr><div class="gh">In a coding tool</div>${tools}${viaNote}${copies}
    <hr><button class="mi" data-act="copy" data-arg="${id}">${ic("code")}Copy the model id for the API</button>${another(missing)}`;
};
/**
 * The "Use" button with its menu: the main part chats with the model (as before), the arrow opens the
 * menu above. A model a coding tool can't take (image, sound, video) keeps the plain button.
 */
export function useButton(id, label = "Use") {
  const plain = html`<button class="btn sm out" data-act="useModel" data-arg="${id}">${label}</button>`;
  if (!toolUsable(id)) return plain;
  return html`<span class="usebtn">${plain}<button class="btn sm out chev" data-act="pop" data-arg="${"usein|" + id + "|340"}" aria-haspopup="menu" aria-label="${"Other ways to use " + displayModelName(id)}" title="Chat here, or use it in a coding tool">${ic("chev", "sm")}</button></span>`;
}
/** "k|model": split at the first bar (a tool's key has none). */
const toolArg = (a) => { const s = String(a || ""), i = s.indexOf("|"); return i < 0 ? ["", ""] : [s.slice(0, i), s.slice(i + 1)]; };
Object.assign(UI.acts, {
  // Both go through Connect tools' own Connect action (the system asks first), never a write from here.
  useInTool: (a) => { const [k, id] = toolArg(a); if (!toolUsable(id)) { toast(refusedName(id) ? REFUSED : "A coding tool can't use that model."); return; } return useModelInTool(k, id); },
  connectInTool: (a) => { const [k, id] = toolArg(a); if (!toolUsable(id)) { toast(refusedName(id) ? REFUSED : "A coding tool can't use that model."); return; } return connectToolWith(k, id); },
});

// ── planned dialogs ──
UI.planned.modals.add("uncgate").add("hostmodel");
UI.modals.uncgate = () => ({
  t: "Show uncensored models?", tag: plannedTag(),
  b: planned(html`<div class="col"><p>Some shared models have had their refusals removed. They answer questions other models decline, including on adult or harmful subjects.</p><ul style="margin:0;padding-left:20px" class="sub"><li>They are listed by their real names and marked <b>Uncensored</b>.</li><li>What they write can be wrong, offensive or unsafe to act on.</li><li>The acceptable use policy still applies to what you do with the network.</li></ul>${chk("uncOk", "I understand, and I am an adult")}</div>`, "Hiding uncensored models until you opt in is planned. Currently every announced model is listed."),
  f: html`<button class="btn sm gh" data-act="close">Keep them hidden</button><span class="grow"></span>${plannedInline(html`<button class="btn sm pri" disabled>Show them</button>`, "Planned")}`,
});
UI.modals.hostmodel = (id) => {
  id = id || "phi-4:14b";
  const [size, repo] = own(EX_HOST, id) || [2, "publisher/" + id];
  const big = size > 12;
  return {
    t: `Host ${id} on this device`, tag: plannedTag(),
    b: planned(html`<div class="col">${big ? note("warn", "warn", html`<b>This device can't run it well.</b> ${id} needs about ${Math.round(size * 1.3)} GB of memory; this device has 16 GB.`) : note("ok", "check", html`<b>It fits.</b> ${size} GB to download, and it leaves room to keep working.`)}
      <dl class="kv"><dt>Engine</dt><dd>Ollama (already installed)</dd><dt>Download</dt><dd>${size} GB from the model's publisher, <span class="mono">${repo}</span></dd><dt>Command</dt><dd>${code("ollama pull " + id, true)}</dd><dt>After that</dt><dd>It appears in Share models, switched off until you choose who can use it.</dd></dl></div>`, "Hosting a model in one step, with a check that it fits this device, is planned. The values are examples."),
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${plannedInline(html`<button class="btn sm pri" disabled>Download and add</button>`, "Planned")}`,
  };
};

// ── actions ──
Object.assign(UI.acts, {
  // A link the engine's facts carry (licence, base model): https only, opened in the browser.
  factLink: (a) => {
    const [k, engine, ...rest] = String(a || "").split("|");
    const c = factsCache.get(factsKey(engine, rest.join("|")));
    const url = c?.res?.facts?.[k]?.value;
    if (typeof url === "string" && /^https:\/\//.test(url)) call("open_external", { url }).catch((e) => failToast("Couldn't open the link", e));
    return false;
  },
  pin: (id) => {
    if (!id) return false;
    S.pins = S.pins.includes(id) ? S.pins.filter((p) => p !== id) : [...S.pins, id];
    store.set(PINS_KEY, S.pins);
    toast(S.pins.includes(id) ? "Pinned" : "Unpinned");
  },
  capSave: async (arg) => {
    if (capBusy) return false;
    if (!state?.settings) { toast("Still loading. Try again in a moment."); return; }
    const text = arg === "clear" ? "" : String(S.capText || "").trim();
    const micros = parseUsdc(text);
    if (micros == null) { S.capErr = "Type an amount as plain decimals, such as 2.00: at most 1,000."; return; }
    capBusy = true;
    try {
      await call("save_settings", { settings: { ...state.settings, max_price_per_mtok: micros ? fmtUsdc(micros) : "", device_name: deviceName } });
      await refreshState();
      S.modal = null; toast(micros ? `Saved: at most ${fmtUsdc(micros)} ${PRICE_UNIT}` : "No ceiling now");
    } catch (e) { failToast("Save failed", e); } finally { capBusy = false; }
  },
  // Read the network's model list now. One read at a time, as the old Refresh button.
  modelsRefresh: async () => {
    if (refreshing) return;
    refreshing = true;
    try {
      const n = await call("refresh_models");
      toast(`Model list updated: ${n} model${n === 1 ? "" : "s"} on the network`);
      // Read the status now, so the list shows the fresh models instead of waiting for the next poll.
      await refreshStatus();
    } catch (e) { failToast("Refresh failed", e); } finally { refreshing = false; }
  },
});

UI.cmd.push(["redo", "Refresh the model list", "modelsRefresh", ""]);
UI.cmd.push(["wallet", "Set the most you'd pay for a model", "modal", "pricecap"]);
