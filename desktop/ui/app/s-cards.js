// Cards. A card is a signed pointer to one model on one computer: a link or a .openhydra file.
//
//   Added by me   the cards on this computer (list_cards), each with its rule for when its computer
//                 can't answer (card_prefs / set_card_fallback), details and Remove.
//   Add a card    paste a link, open or drop a file; preview_card checks it and the result is one of
//                 seven verdicts (valid, expired, tampered, damaged, newer, your own, private);
//                 import_card adds it. A card file or link opened from outside lands here too.
//   Make a card   export_card signs a card for a model this computer shares (public, or private to a
//                 group you own); the share sheet copies the link or JSON, saves the file, and opens
//                 WhatsApp, X, Reddit or an email with the link filled in (in the browser or mail
//                 app, only when clicked: the app sends nothing).
//
// Not built in the backend, so drawn as designed and inert: the list of cards you made with use
// counts, renewing, the public directory, the web page of a link.
import { html } from "../html.js";
import { runSection } from "./pirateface.js";
import { store } from "../storage.js";
import { cardFacts, cardSvg, loadAssets, renderPng, cardDate } from "./cardimage.js";
import { logoFor, loadLogosNow } from "./logos.js";
import { call, listen } from "../bridge.js";
import { snap, engines, state } from "../state.js";
import { emit } from "../bus.js";
import { displayModelName, publicName, isDecisionModel } from "../models.js";
import { trustByPeerModel, repKey } from "../econ.js";
import { cardVersionLine, selectedFallback } from "../cardfallback.js";
import { S, UI, defaults, go, render, run, toast, errorToast, failToast, invalidate, closeModal, confirmAsk, closedByPerson, isCancelled } from "./core.js";
import { mname, ic, tech, planned, plannedInline, plannedScreen, pill, sw, swAct, chkAct, chk, optAct, segAct, tabs, sel, inp, fld, note, empty, moreP, moreLine, moreNote, trust, tierNum, mlogo, barChart, sheet, tabItems, hidePlanned, liveTab, unlessPlanned } from "./kit.js";
import { hideLogoControl } from "./logos.js";
import { reachText, scopeIn, groupsIn, everyoneText } from "./reach.js";
import { useButton } from "./s-models.js";
import { shareStateOf, setModelScope, applyShare, agreeUncensored, isUncensoredModel, NO_GROUP, openHostGate } from "./s-share.js";
import { cardsThatStop, stopWords, warnCardsStop } from "./cardwarn.js";
import { weightsView, localOf } from "./weights.js";
import { sharing, boot, gateway, wallet, privateDeployment, readSharePolicy, policyKnows } from "./live.js";
import { NOT_CHARGED, parseUsdc, fmtUsdc, priceWords, isFree, ownPriceOf, setOwnPrice } from "./prices.js";
import { keyPayNote } from "./s-channels.js";

const CARD_TTL_SECS = 30 * 24 * 3600;   // every card lasts 30 days
const MAX_CARD_BYTES = 256 * 1024;      // the backend's own limit for a card file
const DAY = 86400000;

const freshCa = () => ({ src: "paste", text: "", stage: "", file: "", err: "", more: "", busy: false });
const freshCw = () => ({ step: 1, model: "", group: "", busy: false, reach: "", consent: false, label: "", ttl: "30", region: "", listed: false, pin: "", pout: "", perr: "", pricedFor: null });
// The tabs, [id, label, planned?]: the tab row and the sidebar's sub-items both use this list.
// Directory isn't badged, but all of it is planned (the fourth element): a build without Planned parts leaves it out.
export const CARD_TABS = [["mine", "My cards"], ["received", "Added by me"], ["directory", "Directory", false, true]];
UI.sideTabs.cards = { key: "cardTab", tabs: CARD_TABS };
defaults({ cardTab: "mine", cw: freshCw(), ca: freshCa(), cardfb: {}, cardListed: {}, dirq: "", dirkind: "all", dirreg: "all", cardDrag: false });

// ── what this screen keeps ──
let cards = [];           // list_cards(): the cards added here (verified, not expired)
let prefs = {};           // card_prefs(): model -> the saved rule for when its computer can't answer
let groups = [];          // list_swarms(): a private card's group name, and whether you are in it
let groupsKnown = false;
let myPeer = "";          // this computer's sharing id (a card signed by it is your own)
let pol = null;           // read_share_policy(), read again whenever a card is made
let loading = null, lastDraw = 0, openedAt = 0, loadFrom = 0;
let pv = null;            // the last card checked: { text, card, own, member }
let added = null;         // the card just added: { card, usable }
let verifySeq = 0;
// The cards this computer made (made_cards: kept by the backend across restarts, newest first). The
// newest card of a model is kept under the model's name, so "Share" for a model finds it; an older
// one under "<model>@<signed_at>". Each: { key, model, card, magnet, json, at, status }.
const made = new Map();
let madeInfo = { state: "ok", note: null, skipped: 0 };
let madeRaw = [];   // made_cards' entries as read (for counting the cards a change would stop)
const madeEntry = (key, c, magnet, at, status = "", kind = "", access = null) => ({ key, model: c.model_id, card: c, magnet, json: JSON.stringify(c, null, 2), at, status, kind: kind || (c.holder_key ? "holder" : c.swarm_public_key ? "private" : "public"), access });
/** A card that works as a key (its link carries the key: never kept here, asked for with card_link). */
const isHolder = (m) => m?.kind === "holder";
/** A holder card's state: active, paused, cancelled or expired (made_cards' access.state). */
const holderState = (m) => m?.access?.state || (Number(m?.card?.expires_at) <= Date.now() ? "expired" : "active");
let uses = {};   // card_uses(): holder key -> { card_id, total, week, days, last_used_ms, devices, devices_over }
/** Read the kept list of cards made here. Keeps what was read before when the backend can't answer. */
export async function loadMade() {
  let r;
  try { r = await call("made_cards"); } catch { return; }
  if (!r || !Array.isArray(r.cards)) return;
  madeInfo = { state: r.state || "ok", note: r.note || null, skipped: Number(r.skipped) || 0 };
  madeRaw = r.cards;
  made.clear();
  for (const mc of r.cards) {
    const c = mc.card; if (!c || (!mc.magnet && mc.kind !== "holder")) continue;
    const key = made.has(c.model_id) ? `${c.model_id}@${c.signed_at}` : c.model_id;
    made.set(key, { ...madeEntry(key, c, mc.magnet || "", Number(mc.made_at_ms) || Number(c.signed_at) || Date.now(), mc.status, mc.kind, mc.access || null), outOfDate: Array.isArray(mc.out_of_date) ? mc.out_of_date : [], now: mc.now || null, notServing: mc.not_serving || null });
  }
  if (r.cards.some((c) => c.kind === "holder")) { try { uses = (await call("card_uses")) || {}; usesAt = Date.now(); } catch { /* keep */ } }
}
// Use counts while My cards stays open (live test 10 Dec, B: they changed only after leaving the
// screen): read again every 30 s, and soon after this computer served something (the backend writes
// them at most once a minute). Never more than once every 5 s.
let usesAt = 0, usesBusy = false, servedSeen = null, usesSoon = false;
export const USES_EVERY_MS = 30000, USES_SOON_MS = 5000;
function refreshUses(now) {
  if (usesBusy || !madeRaw.some((c) => c.kind === "holder")) return;
  const served = wallet().served;
  if (servedSeen != null && served !== servedSeen) usesSoon = true;
  servedSeen = served;
  if (now - usesAt < (usesSoon ? USES_SOON_MS : USES_EVERY_MS)) return;
  usesBusy = true; usesAt = now; usesSoon = false;
  call("card_uses").then((u) => { if (u) uses = u; }, () => {}).finally(() => { usesBusy = false; render(); });
}
const jobs = new Map();   // model -> { state: busy | pick | nogroup | unbound | err, owned, err }
let addRef = null, newRef = null, shareRef = null;   // the dialog object last drawn (a new one: just opened)
const agreed = new Set(); // models whose licence and acceptable-use box was ticked while making a card
/** For tests: forget the ticked boxes, as a restart of the app does. */
export function forgetAgreements() { agreed.clear(); }

async function loadCards() {
  if (loading) return loading;
  const from = Date.now();
  loading = (async () => {
    try { cards = (await call("list_cards")) || []; } catch { /* keep the list last read */ }
    try { prefs = (await call("card_prefs")) || {}; } catch { /* keep */ }
    try { groups = (await call("list_swarms")) || []; groupsKnown = true; } catch { /* keep */ }
    await loadMade();
    if (!myPeer) { try { myPeer = (await call("identity_info"))?.sharing?.peer_id || ""; } catch { /* unknown */ } }
    loadFrom = from;
  })();
  try { await loading; } finally { loading = null; }
}
/**
 * Read again when the screen is opened (not on every repaint while it stays open): what is shown
 * after an open was read after it. Run 3 (11 Dec): a read from just before the open (the app's own at
 * start, or one still under way) counted as fresh, and the open was used up, so cards made meanwhile
 * (from the command line) showed only after leaving the screen for more than 4 s.
 */
function refreshOnOpen() {
  const now = Date.now(), opened = now - lastDraw > 4000;
  lastDraw = now;
  if (opened) openedAt = now;
  if (loadFrom < openedAt) { if (!loading) loadCards().then(render); }   // one under way: read again after it
  else if (!opened && !loading) {
    if (now - loadFrom >= CARDS_EVERY_MS && !S.modal && !S.pop) loadCards().then(render);
    else refreshUses(now);
  }
}
/**
 * While My cards stays open (a card's drawer too), its list is read again every 30 s (confirmation
 * run 11 Dec, L4: a tile kept saying "Active" for a stopped engine until the screen was left and
 * opened again). 30 s is the backend's own rule: it reports a card's model as not served only once
 * that has lasted 30 s, and each read asks the local engines. Not while a dialog or a menu is open
 * over the screen (nothing moves under the pointer; what is typed in a dialog is never touched); the
 * first redraw after it closes reads. Actions that change the list read it at once, as before.
 */
export const CARDS_EVERY_MS = 30000;
async function loadSharing() {
  try { pol = await readSharePolicy(); } catch { /* keep the one last read */ }
  try { groups = (await call("list_swarms")) || []; groupsKnown = true; } catch { /* keep */ }
}
const afterChange = () => { emit("refresh"); emit("refresh-status"); };   // the model list follows the cards

// ── small helpers ──
const shortId = (p) => (p && p.length > 14 ? p.slice(0, 4) + "…" + p.slice(-6) : p || "—");
// The app's date (cardimage.js cardDate): the same helper draws the card's picture.
const dayMonth = (ms) => cardDate(ms, false) || "—";
const clock = (ms) => new Date(Number(ms)).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const daysLeft = (ms) => Math.ceil((Number(ms) - Date.now()) / DAY);
const daysWord = (n) => (n === 1 ? "1 day" : n + " days");
const cardKey = (c) => c.libp2p_peer_id + "~" + encodeURIComponent(c.model_id);
const findCard = (arg) => cards.find((c) => cardKey(c) === arg) || cards.find((c) => c.model_id === arg) || null;
const groupOf = (pk) => groups.find((g) => g.swarm_public_key === pk) || null;
const groupLabel = (pk) => { const g = groupOf(pk); return g ? g.label || "Unnamed group" : ""; };
/** In the group: you own it, or hold a credential for it that hasn't run out. */
const inGroup = (pk) => { const g = groupOf(pk); return !!g && (g.role === "owner" || Number(g.credential_expires_at) > Date.now()); };
const tierOfCard = (c) => tierNum((trustByPeerModel()[repKey(c.openhydra_peer_id, c.model_id)] || {}).tier);
/** The price a card states, `{ in, out }` in micro-USDC for a million tokens, or null (none, or a unit this app doesn't know). */
const cardRate = (c) => {
  const r = c.rate_card;
  if (!r || r.unit !== "usdc_micros_per_mtok") return null;
  const p = { in: Number(r.in_per_mtok) || 0, out: Number(r.out_per_mtok) || 0 };
  return isFree(p) ? null : p;
};
const priceWord = (c) => { const r = cardRate(c); return r ? priceWords(r) : c.pricing_mode === "paid" ? "Paid" : c.pricing_mode === "ad_supported" ? "Ad-supported" : "Free"; };
/** A card's price as a pill, with what it means on hover. */
const pricePill = (c, cls = "") => html`<span class="pill ${cls}" title="${cardRate(c) ? "In USDC for a million tokens. The provider's own statement, signed into the card. " + NOT_CHARGED : "The provider's own label."}">${priceWord(c)}</span>`;
/** A card's price spelled out, for its details. */
const priceLong = (c) => {
  const r = cardRate(c);
  return r ? `${priceWords(r)}, in USDC for a million tokens. That is the provider's own statement, signed into the card. ${NOT_CHARGED}`
    : c.pricing_mode === "paid" ? "Says “paid”. That is the provider's own label. "+NOT_CHARGED
    : c.pricing_mode === "ad_supported" ? "Says “ad-supported”. That is the provider's own label." : "Free: people give back by sharing.";
};
const copyText = (t) => { try { navigator.clipboard.writeText(t).catch(() => {}); } catch { /* no clipboard */ } };
/**
 * Is the card's computer in sight now: linked to this app, or announcing the model. null: not known.
 * A card that works as a key is never announced, and an idle local API isn't linked to its computer,
 * so for one of those "not in sight" says nothing: it is "not known" until a request has failed
 * (live test 10 Dec, B4).
 */
function seenNow(c) {
  const n = snap?.network; if (!n) return null;
  const seen = (n.peers || []).some((p) => p.peer_id === c.libp2p_peer_id)
    || (n.known_providers || []).some((p) => p.libp2p_peer_id === c.libp2p_peer_id && p.model_id === c.model_id);
  if (seen) return true;
  return c.holder_key || c.verdict === "holder" ? null : false;
}
/** Can the local API use this card: any public card, a private one when you are in its group. */
function usableNow(c) {
  if (!c.swarm_public_key) return true;
  if (Array.isArray(snap?.card_providers)) return snap.card_providers.some((p) => p.libp2p_peer_id === c.libp2p_peer_id && p.model_id === c.model_id);
  return groupsKnown ? inGroup(c.swarm_public_key) : null;
}
const privPill = (c) => pill(html`${ic("lock", "sm")}${groupLabel(c.swarm_public_key) || "Private"}`, "info");
/** A card you added, by kind, in the words My cards uses (run 3, 11 Dec: a key card was called
 *  "Public card"): a key card, a group card, a public card. */
export const heldKindPill = (c) => (c.holder_key ? html`<span class="pill br" title="Only people who hold a card for this model can use it, and only its own peer serves it. This card works as a key: keep it to yourself.">${ic("key", "sm")}Card holders only</span>`
  : c.swarm_public_key ? privPill(c) : pill("Public card"));
const reachTag = (c) => (c.holder_key ? pill(html`${ic("key", "sm")}Card holders only`, "br") : c.swarm_public_key ? pill(html`${ic("lock", "sm")}Private: ${groupLabel(c.swarm_public_key) || "a group"}`, "info") : pill(html`${ic(everyoneText().icon, "sm")}${everyoneText().pill}`));

// ── stale cards and tool-calling (cards contract, 11 Dec 2026) ──
/** A card's tool-calling statement in words: "supported", or "not stated". A card never says "not
 *  supported" (it would name the engine; review finding 2, 11 Dec 2026), and anything else reads as
 *  not stated. */
export const toolWords = (c) => (c?.capability?.tool_calling === "supported" ? "supported" : "not stated");
const toolRow = (c) => html`<dt>Tool-calling</dt><dd>${toolWords(c)}${c?.capability?.tool_calling === "supported" ? html` <span class="dim">(the sharer's own statement)</span>` : ""}</dd>`;
const FACT_NAMES = { description: "Description", fingerprint: "Weights fingerprint", source: "Source", tool_calling: "Tool-calling" };
const FILES_CHANGED = "Out of date: this model's files changed since the card was made";
const TOOLS_CHANGED = "Out of date: tool-calling for this model changed since the card was made";
const RENEW_HOLDER = "The new card is a new link: send it to the people who hold this one. This card keeps working until it expires or you cancel it.";
/**
 * After the card maker made the new card for a Replace: cancel the old one (the backend asks
 * natively first). Declined or failed, the new card stays and the old one keeps working; said so.
 */
async function cancelReplaced(w, model) {
  const r = w.replaces; if (!r || r.model !== model) return;
  w.replaces = null;
  try { await call("cancel_made_card", { model, id: r.id }); }
  catch (e) {
    if (isCancelled(e)) toast("New card made. The old card still works until it expires or you cancel it.");
    else failToast("The new card was made, but the old one wasn't cancelled", e);
    await loadMade(); return;
  }
  await loadMade();
  toast("New card made. The old card is cancelled: send the new link to the people who held it.");
}
// Replace, when the licence box must be ticked again (it is remembered only while the app runs).
const REPLACE_HOLDER = "Replacing your card: tick the licence box and create the new card.";
const REPLACE_HOLDER_MORE = "Then the old card is cancelled (you're asked first), and you send the new link to the people who hold the old one.";
const OUT_OF_DATE_TIP = "People who hold this card still reach the model, but the card describes it as it was. Make a new one to describe it as it is now.";
/** A made card's out-of-date pill text, or "" (none of its statements contradicted now). */
export function outOfDateWords(codes) {
  const c = codes || [];
  if (c.some((x) => x === "description" || x === "fingerprint" || x === "source")) return FILES_CHANGED;
  return c.includes("tool_calling") ? TOOLS_CHANGED : "";
}
/** What the card says about one fact, and what is said now, as one line. "Not supported" and "doesn't
 *  report it" reach this only on the maker's own screen ("this computer now says"): another computer
 *  states tool-calling only as "supported" (review finding 2). */
function factLine(code, c, now, who) {
  const tc = (v) => (v === "supported" ? "supported" : v === "not_supported" ? "not supported" : v === "not_reported" ? "doesn't report it" : "not known");
  const card = code === "description" ? c.canonical_id : code === "fingerprint" ? c.weight_hash : code === "source" ? c.source : toolWords(c);
  const nowV = code === "description" ? now?.canonical_id : code === "fingerprint" ? now?.weight_hash : code === "source" ? now?.source : tc(now?.tool_calling);
  const mono = code !== "tool_calling";
  // Run 3 (11 Dec): a long value ran out of the box. A fingerprint is shortened as Model details shows
  // one (the whole value on hover), long enough to show where the two differ; other values wrap.
  const shown = code === "fingerprint" ? fpPair(card, nowV) : [card, nowV];
  const val = (v, full) => (v ? html`<span class="mono" style="overflow-wrap:anywhere" title="${full || ""}">${v}</span>` : html`<span class="mono">nothing</span>`);
  return html`<div class="row tight sm" style="min-width:0"><span style="min-width:0;overflow-wrap:anywhere"><b>${FACT_NAMES[code] || code}:</b> the card says ${mono ? val(shown[0], card) : card}; ${who} ${mono ? val(shown[1], nowV) : nowV}.</span></div>`;
}
/** Two fingerprints, shortened alike (without "sha256:"): 8 characters, or up to 4 past where they
 *  first differ, then "…". Each whole value stays on hover. */
export function fpPair(a, b) {
  const x = String(a || "").replace(/^sha256:/, ""), y = String(b || "").replace(/^sha256:/, "");
  let i = 0; while (i < x.length && i < y.length && x[i] === y[i]) i++;
  const n = Math.max(8, i + 4);
  const cut = (v) => (!v ? "" : v.length > n ? v.slice(0, n) + "…" : v);
  return [cut(x), cut(y)];
}
/** The gateway's warning for a held card: its computer described the model differently on its last answer. */
const driftOf = (c) => (Array.isArray(snap?.card_drift) ? snap.card_drift.find((d) => d.libp2p_peer_id === c.libp2p_peer_id && d.model_id === c.model_id && Number(d.signed_at) === Number(c.signed_at) && Array.isArray(d.differs) && d.differs.length) : null) || null;
const DRIFT_HEAD = "The card's peer now describes this model differently from the card you hold.";

// The rule for when a card's computer is offline or busy. "" is no saved choice (the default).
const FB_LONG = [["", "Ask me here; other apps use another peer of the same version"], ["ask", "Ask me here; other apps get an error"], ["same-version", "Use another peer of the same version, everywhere"], ["never", "Never use another peer"]];
const FB_SHORT = [["", "Ask me"], ["ask", "Ask me; other apps get an error"], ["same-version", "Use another of the same version"], ["never", "Never use another"]];
function fbSelect(id, model, items, cls = "") {
  const cur = selectedFallback(model, prefs);
  const opts = items.map(([v, l]) => (v === cur ? html`<option value="${v}" selected>${l}</option>` : html`<option value="${v}">${l}</option>`));
  return html`<select class="sel ${cls}" id="${id}" data-change="cardFallback" data-model="${model}" aria-label="If its peer is offline or busy">${opts}</select>`;
}

// ── example values, shown only inside parts marked Planned ──
const EX_DIR = [
  ["llama3.3:70b", "Asha’s workstation", "Europe", 1, "Paid", "A 70B model on two A6000s. Evenings, UK time."],
  ["qwen3-coder:30b", "Acme Labs", "Asia", 1, "Free", "For coding tools. Tool calling works."],
  ["flux.1-schnell", "kiln-rig", "Europe", 0, "Paid", "Images in about 6 seconds."],
  ["phi-4:14b", "cloph-dsp", "N. America", 1, "Free", "Homelab node, on most of the day."],
];
// Use counts: only cards that work as keys can be counted (their requests prove the card).
const NOT_COUNTED = "Requests for public and group cards don't say which card they came from, so they can't be counted per card.";
const ago = (ms) => { const s = Math.max(0, (Date.now() - Number(ms)) / 1000); return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} days ago`; };
/** A made card's use, in one line: counted for a holder card, "Not counted" for the rest. */
function useLine(m) {
  if (!isHolder(m)) return html`<span title="${NOT_COUNTED}">Not counted</span>`;
  const u = uses[m.access?.holder_key || m.card.holder_key];
  if (!u || !u.total) return html`<span>No requests yet</span>`;
  const dev = u.devices_over ? "1,000+ devices" : `${u.devices} device${u.devices === 1 ? "" : "s"}`;
  return html`<span>${(u.week || 0).toLocaleString("en-US")} request${u.week === 1 ? "" : "s"} this week · last used ${u.last_used_ms ? ago(u.last_used_ms) : "never"} · ${dev}</span>`;
}

// ── the screen ──
/** When a card was made, in words. */
const madeWords = (at) => (new Date(at).toDateString() === new Date().toDateString() ? `Made today at ${clock(at)}` : `Made ${dayMonth(at)}`);
/** A made card's state now: expired, expiring (under two days), active; and whether its model is still shared. */
function madeState(m) {
  if (isHolder(m)) {
    const st = holderState(m), days = daysLeft(m.card.expires_at);
    if (st === "cancelled") return pill(`Cancelled ${m.access?.cancelled_at_ms ? dayMonth(m.access.cancelled_at_ms) : ""}`.trim(), "bad");
    if (st === "expired") return pill(`Expired ${dayMonth(m.card.expires_at)}`, "bad");
    if (st === "paused") return pill(`Paused: ${displayModelName(m.model)} isn't shared with card holders now`, "warn");
    const why = notWorkingWhy(m);
    if (why) return html`<span class="pill warn" title="${notWorkingTip(m)}">${why}</span>`;
    const stale = outOfDateWords(m.outOfDate);
    if (stale) return html`<span class="pill warn" data-ek="out-of-date" title="${OUT_OF_DATE_TIP}">${stale}</span>`;
    return pill("Active · " + daysWord(days) + " left", "ok");
  }
  const left = Number(m.card.expires_at) - Date.now(), days = daysLeft(m.card.expires_at);
  if (left <= 0) return pill(`Expired ${dayMonth(m.card.expires_at)}`, "bad");
  const why = notWorkingWhy(m);
  if (why) return html`<span class="pill warn" title="${notWorkingTip(m)}">${why}</span>`;
  const stale = outOfDateWords(m.outOfDate);
  if (stale) return html`<span class="pill warn" data-ek="out-of-date" title="${OUT_OF_DATE_TIP}">${stale}</span>`;
  return left < 2 * DAY ? pill(`Expires in ${daysWord(Math.max(days, 1))}`, "warn") : pill("Active · " + daysWord(days) + " left", "ok");
}
/**
 * Why a public or group card made here doesn't work right now, or "" when it does: the warning's rule
 * (cardwarn.js cardsThatStop) the other way round, with how the model is shared now (the live policy).
 * A public card needs the model shared with everyone; a group card, privately with its group.
 */
function notWorkingWhy(m) {
  return sharedWhy(m) || servingWhy(m);
}
/**
 * Run 3 (11 Dec): this computer doesn't serve the card's model now. The backend says so (made_cards'
 * `not_serving`) from the same look at this computer's engines that finds "Out of date", and only
 * once it has lasted 30 s over two looks: a slow start or one busy look is never called "not working".
 */
function servingWhy(m) {
  if (m.notServing === "engine_off") return "Not working now: no engine is running on this device";
  if (m.notServing === "model_missing") return `Not working now: ${displayModelName(m.model)} isn't available on this device`;
  return "";
}
/** The "Not working now" pill's tooltip: how it works again. */
function notWorkingTip(m) {
  return sharedWhy(m) ? "People who hold this card are told the model isn't available. It works again by itself when the model is shared that way again."
    : "People who hold this card are told the model isn't available. Its engine isn't running, or no longer has this model. The card works again by itself once the model runs on this device again.";
}
/** Why a public or group card doesn't work now because of how its model is shared (the policy), or "". */
function sharedWhy(m) {
  if (isHolder(m)) return "";
  const p = boot.policy || policy(); if (!p.mode) return "";
  const name = displayModelName(m.model);
  const ref = engines.flatMap((e) => e.models || []).find((x) => x === m.model || publicName(x) === m.model) || m.model;
  // A model that appeared after the sharing choices were read: nothing is said until they are again.
  if (!policyKnows(ref, p)) return "";
  const shared = p.mode === "all" || (p.models || []).includes(ref);
  const scope = !shared ? "off" : ((p.scopes || {})[ref] || p.default_scope || "global");
  const swarms = ((p.swarms || {})[ref] || []).filter((k) => k !== NO_GROUP);
  const asCard = { model: m.model, kind: m.kind === "private" ? "private" : "public", swarm: m.card.swarm_public_key || null, status: "valid", expires_at_ms: Number(m.card.expires_at) };
  const n = cardsThatStop([asCard], m.model, scope === "off" ? "off" : scope, swarms);
  if (!n.public && !n.group) return "";
  if (scope === "off") return `Not working now: ${name} isn't shared`;
  return asCard.kind === "private" ? `Not working now: ${name} isn't shared with that group` : `Not working now: ${name} isn't shared with everyone`;
}
function madeTile(m) {
  const c = m.card, dead = Number(c.expires_at) <= Date.now() || (isHolder(m) && holderState(m) === "cancelled");
  return html`<div class="ohcard ${dead ? "dead" : ""}"><div class="top">${mlogo(c.model_id)}<div class="col tight grow" style="gap:1px">${mname(c.model_id)}<span class="sm sub">${madeWords(m.at)}</span></div>${ic("ticket")}</div>
    <div class="bd"><div class="row tight">${reachTag(c)}${madeState(m)}${pricePill(c)}</div><div class="row sm sub"><span>${Number(c.expires_at) <= Date.now() ? "expired" : "expires"} ${dayMonth(c.expires_at)}</span></div><div class="row sm sub">${useLine(m)}</div></div>
    <div class="ft">${dead ? html`<button class="btn sm pri" data-act="cardRenew" data-arg="${m.key}">${ic("plus")}Make a new one</button>` : outOfDateWords(m.outOfDate) ? html`<button class="btn sm pri" data-act="cardRenew" data-arg="${m.key}">${ic("plus")}Make a new one</button><button class="btn sm out" data-act="modal" data-arg="${"cardshare|" + m.key}">${ic("share")}Share</button>` : html`<button class="btn sm pri" data-act="modal" data-arg="${"cardshare|" + m.key}">${ic("share")}Share</button>`}<button class="btn sm out" data-act="drawer" data-arg="${"card|" + m.key}">Details</button><span class="grow"></span><button class="ib sm" data-act="pop" data-arg="${"cardmenu|" + m.key + "|220"}" title="More">${ic("more", "sm")}</button></div></div>`;
}
function mineTab() {
  const list = [...made.values()], sh = sharing();
  const p = policy(), sharesSomething = p.mode === "all" || (p.models || []).length > 0;
  const off = !(list.length || sharesSomething) ? ""
    : !sh.running ? note("warn", "warn", html`<b>Sharing is off.</b> People who hold your cards get “offline” until you turn it back on.`, html`<button class="btn sm out" data-act="shareStart">Turn on</button>`)
    : sh.state === "paused" ? note("warn", "pause", html`<b>${sh.label}.</b> People who hold your cards are told this device is closed until it resumes.`, html`<button class="btn sm out" data-act="shareResume">Resume</button>`)
    : sh.state === "stopping" ? note("warn", "warn", html`<b>Sharing is stopping.</b> People who hold your cards get “offline” until you share again.`)
    : "";
  // The list can't be read (damaged) or was written by a newer app: said in place of the list, which
  // the backend leaves as it is. Making, cancelling and removing then say the backend's own refusal.
  if (madeInfo.state === "damaged" || madeInfo.state === "newer") {
    const why = madeInfo.state === "newer"
      ? note("warn", "dl", html`<b>Your list of cards was written by a newer version of OpenHydra.</b> It was left as it is. Update the app to see it.`)
      : note("bad", "warn", html`<b>Your list of cards can't be read.</b> Cards that work as a key made on this device can't be accepted by this device until it is fixed. The list was left as it is.`, html`<button class="btn sm out" data-act="cardsStartNew">Start a new list…</button>`);
    return html`${off}${why}<div class="row"><button class="btn sm out" data-act="modal" data-arg="cardnew">${ic("plus")}New card</button></div>`;
  }
  const kept = madeInfo.skipped ? note("", "info", madeInfo.note || `${madeInfo.skipped} kept card${madeInfo.skipped === 1 ? " was" : "s were"} left out: not signed by this device, or the signature didn't check out.`) : "";
  return html`${off}${kept}
    ${list.length ? html`<h4>Cards you made</h4>` : ""}
    <div class="gauto" style="grid-template-columns:repeat(auto-fill,minmax(280px,1fr))">${list.map(madeTile)}<button class="drop" style="min-height:150px;justify-content:center" data-act="modal" data-arg="cardnew">${ic("plus", "lg")}<b>New card</b><span class="sm">Pick a model you share</span></button></div>
    ${moreNote("cards.mine.list-note", "Public and group cards carry no secret: to cut access, stop sharing the model, or remove the person from the group. Cards for card holders can be cancelled one by one.", { label: "About stopping these cards", name: "stopping the cards you made" })}`;
}
function recvRow(c) {
  const key = cardKey(c), seen = seenNow(c), usable = usableNow(c), days = daysLeft(c.expires_at);
  const expText = (days <= 0 ? "expired " : "expires ") + dayMonth(c.expires_at);
  const exp = days <= 10 ? html`<div class="xs" style="color:var(--warn)">${expText}</div>` : html`<div class="xs dim">${expText}</div>`;
  const now = seen ? "Online" : seen === false ? "Not seen now" : "Not known";
  const rule = c.holder_key ? html`<span class="sm sub" title="A card that works as a key is used only with its own peer">Only its own peer serves it</span>`
    : c.swarm_public_key ? html`<span class="sm sub" title="A private card's requests never leave its group">Stays in the group</span>`
    : html`<span data-act="noop">${fbSelect("cfb-" + key, c.model_id, FB_SHORT, "auto")}</span>`;
  return html`<tr class="clk" data-act="drawer" data-arg="${"cardin|" + key}"><td><div class="row nw tight">${mlogo(c.model_id, "sm", { src: c.source || "", origin: "card" })}${mname(c.model_id)}${c.swarm_public_key ? privPill(c) : ""}${driftOf(c) ? html`<span class="pill warn" data-ek="drift" title="${DRIFT_HEAD}">Described differently now</span>` : ""}</div></td>
    <td><span class="mono" title="${c.libp2p_peer_id}">${shortId(c.libp2p_peer_id)}</span></td><td>${trust(tierOfCard(c))}</td>
    <td><div class="row tight" title="${seen ? "This app can see its peer now." : seen === false ? "This app doesn't see its peer right now. It is looked for when you ask it something." : c.holder_key ? "A card that works as a key isn't listed on the network, so whether its peer is up shows only when you use it." : "Not known yet."}"><span class="dot ${seen ? "" : "off"}"></span>${now}</div>${exp}${usable === false ? html`<div class="xs dim">You are not in its group</div>` : ""}</td>
    <td>${rule}</td><td class="act">${useButton(c.model_id, "Chat")}</td></tr>`;
}
// The browser keeps a public or group card opened before installing (card-open-flow design §5).
const firstRunPanel = () => html`<div class="panel pad col tight pffirst"><b>Did someone send you a card?</b><div class="row tight"><button class="btn sm out" data-act="cardOpenWaiting">${ic("ext", "sm")}Open it from your browser</button><button class="btn sm out" data-act="cardPasteLink">Paste a card link</button></div><div class="xs dim">${moreLine("cards.received.firstrun", "Your browser keeps a card for 7 days if you opened it there before installing.", "Cards that work as keys aren't kept.", "cards kept by your browser")}</div></div>`;
function recvTab() {
  const list = cards.length
    ? html`<div class="panel tw"><table><thead><tr><th>Model</th><th>From</th><th>Trust</th><th>Status</th><th>If its peer is offline</th><th></th></tr></thead><tbody>${cards.map(recvRow)}</tbody></table></div>`
    : html`<div class="panel">${empty("ticket", "No cards added yet", "When someone shares a model with you, their card appears here and the model joins your model menu.")}</div>${firstRunPanel()}`;
  // Payment channels on and a key card added: said once above the list (owner, 12 Dec 2026).
  const keyPay = cards.some((c) => c.holder_key) ? keyPayNote("holder") : "";
  return html`${keyPay}<div class="drop ${S.cardDrag ? "over" : ""}" id="dropzone">${ic("upl", "lg")}<b>Drop a <span class="mono">.openhydra</span> file here</b><span class="sm">or</span>
    <div class="row tight"><button class="btn sm pri" data-act="modal" data-arg="cardadd|paste">Paste a link</button><button class="btn sm out" data-act="modal" data-arg="cardadd|file">Choose a file</button></div>
    <span class="xs dim">Double-clicking a card file, or opening an <span class="mono">openhydra:</span> link, also brings it here.</span></div>
    ${list}`;
}
function dirTab() {
  const tile = (r) => html`<div class="ohcard"><div class="top">${mlogo(r[0])}<div class="col tight grow" style="gap:1px"><span class="mname">${r[0]}</span><span class="sm sub">${r[1]} · ${r[2]}</span></div>${trust(r[3], true)}</div><div class="bd"><span class="sm sub">${r[5]}</span><div class="row tight">${pill(r[4], r[4] === "Free" ? "ok" : "")}${pill("Listed", "br")}</div></div><div class="ft"><button class="btn sm pri">Add</button><button class="btn sm out">View card</button></div></div>`;
  const kinds = sel("dirkind", [["all", "All kinds"], ["chat", "Chat"], ["code", "Code"], ["image", "Image"]], { cls: "auto", label: "Kind" });
  const regions = sel("dirreg", [["all", "Any region"], ["asia", "Asia"], ["eu", "Europe"], ["na", "N. America"]], { cls: "auto", label: "Region" });
  const body = html`<div class="col"><div class="row"><div class="srch grow">${ic("search", "sm")}${inp("dirq", "Search listed cards")}</div>${kinds}${regions}</div>
    <div class="gauto" style="grid-template-columns:repeat(auto-fill,minmax(280px,1fr))">${EX_DIR.map(tile)}</div></div>`;
  return plannedScreen(body, "The public directory isn't built yet. It will list cards whose owners chose “List it in the public directory”, at openhydra.co/cards and here. The values shown are examples.");
}
UI.screens.cards = () => {
  refreshOnOpen();
  const t = liveTab(CARD_TABS, S.cardTab), count = (n) => (n ? html` <span class="pill" style="height:18px">${n}</span>` : "");
  return html`<div class="pg"><div class="ph"><div><h2>Cards</h2>${moreP("cards.intro", "A card points to one model on one peer.", "Send yours so people can find your model; add someone else's to use theirs.", { name: "how cards work" })}</div><span class="grow"></span><button class="btn out sm" data-act="modal" data-arg="cardadd">${ic("upl")}Add a card</button><button class="btn pri sm" data-act="modal" data-arg="cardnew">${ic("plus")}New card</button></div>
    ${tabs("cardTab", tabItems(CARD_TABS, { mine: count(made.size), received: count(cards.length) }))}
    ${t === "received" ? recvTab() : t === "directory" ? dirTab() : mineTab()}</div>`;
};

// ── a model's source link (stated by whoever signed the card, never checked here) ──
// "<kind>:<name>@<revision>" (contract 3). Only the three kinds this app reads become words and a
// link to open; anything else is shown as nothing.
const SRC_PART = "[A-Za-z0-9][A-Za-z0-9._-]{0,127}";
const SRC_RX = new RegExp(`^(hf|ollama|hf-ollama):(${SRC_PART})/(${SRC_PART})@([A-Za-z0-9._-]{1,128})$`);
/** `{ words, url }` for a source link, or null when it isn't one this app reads. */
export function sourceWords(link) {
  const m = SRC_RX.exec(String(link || ""));
  if (!m) return null;
  const [, kind, org, repo, rev] = m;
  if (`${org}/${repo}`.includes("..") || (kind !== "ollama" && `${org}/${repo}`.includes("--"))) return null;
  if (kind === "ollama") return org === "library"
    ? { words: `${repo}:${rev} in the Ollama library`, url: `https://ollama.com/library/${repo}` }
    : { words: `${org}/${repo}:${rev} in the Ollama library`, url: `https://ollama.com/${org}/${repo}` };
  return { words: `${org}/${repo} on Hugging Face`, url: `https://huggingface.co/${org}/${repo}` };
}
/** The card's Source row: its words, "stated by the sharer", and a button that opens it (only on click). */
export function sourceRow(link, label = "Source") {
  const w = sourceWords(link); if (!w) return "";
  return html`<dt>${label}</dt><dd>${w.words} <span class="dim sm" title="Stated by whoever signed the card. This app hasn't checked it.">(stated by the sharer)</span> <button class="lnk sm" data-act="openSourceLink" data-arg="${link}" title="${"Opens " + w.url}">Open</button></dd>`;
}
UI.acts.openSourceLink = (link) => { const w = sourceWords(link); if (w) call("open_external", { url: w.url }).catch((e) => failToast("Couldn't open it", e)); return false; };

// ── adding a card ──
/** What the user pasted, as the checker takes it: a web link's card part, else the text as it is. */
function cardInput(raw) {
  const t = String(raw || "").trim();
  const i = t.indexOf("openhydra:card:");
  return !t.startsWith("{") && i > 0 ? t.slice(i).split(/\s/)[0] : t;
}
/** The checker's refusal, as one of the results the dialog words. */
function verdictOf(msg) {
  if (/unsupported card schema version|unsupported signature algorithm/i.test(msg)) return ["newer", ""];
  const ex = /card expired \(expires_at=(\d+)/.exec(msg);
  if (ex) return ["expired", ex[1]];
  if (/signature verification failed/i.test(msg)) return ["bad", "sig"];
  if (/peer_id mismatch/i.test(msg)) return ["bad", "key"];
  if (/missing signature or public key/i.test(msg)) return ["bad", "none"];
  if (/privacy check failed/i.test(msg)) return ["leak", ""];
  if (/card is malformed|card crypto error/i.test(msg)) return ["broken", ""];
  return ["fail", ""];
}
async function verify() {
  const a = S.ca, text = cardInput(a.text);
  if (!text) { toast(a.src === "file" ? "Choose a card file first" : "Paste a card first"); return; }
  const seq = ++verifySeq;
  a.stage = "checking"; a.err = ""; a.more = ""; pv = null; added = null;
  render();
  try {
    const card = await call("preview_card", { input: text });
    // A card that works as a key but came without it can't be added (contract 16: verdict "nokey").
    if (card?.verdict === "nokey") { if (seq !== verifySeq) return; a.stage = "nokey"; render(); return; }
    prefs = (await call("card_prefs").catch(() => null)) || prefs;
    const ids = await call("identity_info").catch(() => null);
    if (ids?.sharing?.peer_id) myPeer = ids.sharing.peer_id;
    let member = true;
    if (card.swarm_public_key) {
      let known = true;
      try { groups = (await call("list_swarms")) || []; groupsKnown = true; } catch { known = false; }
      member = known ? inGroup(card.swarm_public_key) : null;
    }
    if (seq !== verifySeq) return;
    const own = !!myPeer && myPeer === card.libp2p_peer_id;
    pv = { text, card, own, member, holder: card.verdict === "holder" || !!card.holder_key };
    a.stage = own ? "own" : member === true ? "ok" : "private";
  } catch (e) {
    if (seq !== verifySeq) return;
    const [stage, more] = verdictOf(String(e));
    a.stage = stage; a.more = more; a.err = String(e);
  }
  render();
}
/** A card that arrived from outside (a file or link opened, a file dropped or chosen): show the check. */
function showCheck(patch) {
  S.ca = { ...freshCa(), ...patch };
  pv = null; added = null;
  if (!S.modal || S.modal.name !== "cardadd") { S.modal = { name: "cardadd" }; S.pop = null; }
  addRef = S.modal;
  render();
}
async function readCardFile(f) {
  if (f.size > MAX_CARD_BYTES) { showCheck({ src: "file", file: f.name, stage: "broken", err: "The file is larger than a card can be (256 KB)." }); return; }
  let text = "";
  try { text = (await f.text()).trim(); } catch (e) { showCheck({ src: "file", file: f.name, stage: "broken", err: String(e) }); return; }
  showCheck({ src: "file", file: f.name, text });
  await verify();
}
// ── a card handed to the app from outside: a browser's "Open in OpenHydra", a double-clicked link ──
// (card-open-flow design; cards-holder contract, "Card open flow: as built"). The backend keeps
// arrivals in a queue of at most 5 and answers the first one's CHECK (peek_pending_card), never its
// text: a key card's key never reaches the page. Nothing is added and nothing is sent because a card
// arrived: the check is shown with one main button, and only import_pending_card({ id }) adds it.
// The arrival is acknowledged (clear_pending_card) once it is dealt with: added, cancelled, dismissed
// or closed. A reload finds it again. An arrival never replaces a dialog the person has open: a banner
// says a card is waiting. The cases (already held, replaces, …) and their sentences are the backend's.
const arr = { cur: null, shown: false, waiting: false, done: new Set(), asking: false, again: false, busy: false, modal: null, armedAt: 0, trail: [], pos: 0, showWhenFree: false };
let cardNote = null;    // after "Add and start a chat": { model, holder, unreachable, waiting }
// The key in this run's start-up details (Windows, Linux): get_state.card_key_in_args, or the answer
// of cold_launch_had_key read once at start. "Later" hides it for this run.
let coldKey = false, keyLater = false, restarting = false;
const keyInArgs = () => S.os !== "mac" && !keyLater && !!(state?.card_key_in_args ?? coldKey);
/** Is something open that an arrival mustn't replace? */
const busyScreen = () => !!(S.modal || S.confirm || S.settingsOpen);
const noteOf = (v, code) => (v?.notes || []).find((n) => n.code === code) || null;
const moreWaiting = () => Math.max(0, (+arr.cur?.waiting || 1) - 1);
// The arrival's adding buttons stay inert a moment after it appears or changes to another card, so a
// click meant for something else can't add it (C9).
export const arrivalTiming = { armMs: 500 };   // tests shorten it
const armed = () => Date.now() >= arr.armedAt;
function arm() { const ms = arrivalTiming.armMs; arr.armedAt = Date.now() + ms; if (ms > 0) setTimeout(render, ms + 20); }
// The arrival dialog gives way to a dialog the app opens by itself (core.js openByApp): it waits, and comes back.
UI.yields = (m) => !!m && m === arr.modal;
/** How many cards wait to be added (the update prompt says they aren't kept across its restart). */
UI.cardsWaiting = () => (arr.cur ? Math.max(1, +arr.cur.waiting || 1) : 0);
/** Take the first waiting arrival's check, if none is being dealt with. `banner`: as a banner, not at once. */
async function nextArrival(banner = false) {
  if (arr.asking) { arr.again = true; return; }   // asked while a read runs: read once more after it
  arr.asking = true;
  let v = null;
  try { v = await call("peek_pending_card"); } catch { v = null; }
  arr.asking = false;
  if (arr.again) { arr.again = false; return nextArrival(banner); }
  if (arr.cur && v && v.id === arr.cur.id) { arr.cur = v; render(); return; }   // the same one, with a new count
  if (arr.cur) { render(); return; }
  if (!v || v.id == null || arr.done.has(v.id)) { render(); return; }
  arr.cur = v; arr.trail = [v.id]; arr.pos = 0;
  if (banner || busyScreen()) { arr.waiting = true; render(); return; }
  showArrival();
}
function showArrival() {
  if (!arr.cur) return;
  arr.waiting = false; arr.shown = true; arr.showWhenFree = false;
  S.ca = { ...freshCa(), arrival: arr.cur.id }; pv = null; added = null;
  arr.modal = { name: "cardadd" };
  S.modal = arr.modal; S.pop = null; S._focus = true;
  addRef = S.modal;
  arm();
  render();
}
/** The arrival on screen is done (added, cancelled, dismissed, closed): acknowledge it once; the next waits as a banner. */
function finishArrival() {
  const cur = arr.cur;
  arr.cur = null; arr.shown = false; arr.waiting = false; arr.modal = null; arr.trail = []; arr.pos = 0; arr.showWhenFree = false;
  if (S.ca.arrival != null && S.ca.stage !== "added") S.ca = freshCa();
  if (!cur || arr.done.has(cur.id)) return;
  arr.done.add(cur.id);
  call("clear_pending_card", { id: cur.id }).catch(() => {}).finally(() => nextArrival(true));
}
(UI.after ||= []).push(() => {
  // The arrival's dialog went away: closed by the person (Escape, its close button, a click outside)
  // is its Close; replaced or closed by the app, the card isn't dealt with and waits again (C6).
  if (arr.shown && arr.cur && S.modal !== arr.modal) {
    if (closedByPerson(arr.modal)) finishArrival();
    else { arr.shown = false; arr.waiting = true; arr.modal = null; render(); }
  }
  // "Show" pressed while another dialog was open: shown once the person has closed it.
  if (arr.waiting && arr.showWhenFree && arr.cur && !busyScreen()) showArrival();
  // "Add and start a chat when ready": the chat opens once the local API is up.
  if (cardNote?.waiting && gateway().on) { cardNote.waiting = false; run("useModel", cardNote.model); render(); }
});
const moreWords = (n) => (n === 1 ? "1 more card is waiting." : `${n} more cards are waiting.`);
const arrivedWords = () => { const m = arr.cur?.card?.model_id; return `${m ? `A card arrived for ${displayModelName(m)}.` : "A card arrived."}${moreWaiting() ? ` ${moreWords(moreWaiting())}` : ""}`; };
(UI.banners ||= []).push(() => {
  const out = [];
  if (arr.waiting && arr.cur && !busyScreen()) out.push(html`<div class="banner br">${ic("ticket")}<span class="grow">${arrivedWords()}</span><button class="btn sm out" data-act="cardArrivalShow">Show</button><button class="btn sm gh" data-act="cardArrivalDismiss">Dismiss</button></div>`);
  if (cardNote && (S.screen === "home" || S.screen === "chat")) {
    const name = displayModelName(cardNote.model);
    const line = cardNote.waiting ? "Starting OpenHydra… the chat opens when it's ready."
      : `Using ${name} on the peer that shared the card. That peer can read what you send.${cardNote.unreachable ? " This app doesn't see that peer right now. If it doesn't answer, your card is kept: try again later." : ""}`;
    out.push(html`<div class="banner">${ic("ticket")}<span class="grow">${line}</span><button class="ib sm" data-act="cardNoteClose" title="Dismiss">${ic("x", "sm")}</button></div>`);
  }
  if (S.cardFirstRun && !cards.length && S.screen === "home" && !arr.cur) out.push(html`<div class="banner">${ic("ticket")}<span class="grow"><b>Did someone send you a card?</b> Your browser keeps a card for 7 days if you opened it there before installing.</span><button class="btn sm out" data-act="cardOpenWaiting">Open it from your browser</button><button class="btn sm gh" data-act="cardPasteLink">Paste a card link</button><button class="ib sm" data-act="set" data-arg="cardFirstRun=false" title="Dismiss">${ic("x", "sm")}</button></div>`);
  if (keyInArgs()) out.push(html`<div class="banner">${ic("key")}<span class="grow">${KEY_IN_ARGS}</span><button class="btn sm out" data-act="cardRestart" ${restarting ? html`disabled` : ""}>${restarting ? "Restarting…" : "Restart now"}</button><button class="btn sm gh" data-act="cardKeyLater">Later</button></div>`);
  return out.length ? html`${out}` : "";
});
// True for a start-up link the app couldn't read too (it may have held a key): worded for both.
const KEY_IN_ARGS = "OpenHydra was started with a card link, which may hold a card's key: it stays in OpenHydra's start-up details, which other programs on this device can read while it runs, even if the link couldn't be read. Restart OpenHydra to clear it. Restarting clears it from OpenHydra, but your system's own logs or security tools may have kept a copy of how OpenHydra was started.";
// Above an open dialog (its dimming hides the banners): a short line, never taking the focus.
(UI.overLines ||= []).push(() => (arr.waiting && arr.cur && busyScreen()
  ? html`<div class="cardwait" role="status">${ic("ticket", "sm")}<span class="grow">${arrivedWords()}${arr.showWhenFree ? " It opens when you close this dialog." : ""}</span>${arr.showWhenFree ? "" : html`<button class="btn sm out" data-act="cardArrivalShow" tabindex="-1">Show</button>`}<button class="btn sm gh" data-act="cardArrivalDismiss" tabindex="-1">Dismiss</button></div>`
  : ""));
// A card the backend refused before keeping it: its sentence (the contract's own words, by code), quietly.
const REFUSED = {
  too_long: "Could not read this card. The link is longer than a card can be. Ask for it again, or use the file instead.",
  too_many: "Too many cards arrived at once, so some were ignored. Open the link again if you meant to.",
  queue_full: "5 cards are already waiting, so this one was ignored. Deal with the waiting cards, then open the link again.",
};
// restart_app's refusals, in the contract's words; anything else in plain words of our own.
const RESTART_SAID = [/^OpenHydra is already restarting\.$/, /^Couldn't restart OpenHydra\. It is still running, and the cards waiting are still here\. Quit it and open it again instead\.$/, /^OpenHydra doesn't need a restart: no card's key is in its start-up details\.$/];
const restartWords = (e) => { const t = String(e); return RESTART_SAID.some((rx) => rx.test(t)) ? t : "Couldn't restart OpenHydra. Quit it and open it again instead."; };
/** A card arrived while one is on screen: only the count changes (peek_pending_card asks the engines; this doesn't). */
async function recount() {
  try { const n = +(await call("pending_card_count")); if (arr.cur && Number.isFinite(n)) { arr.cur = { ...arr.cur, waiting: n }; render(); } } catch { /* the count stays */ }
}
/** Forget the page's own record of arrivals, as a fresh page after a reload has none (tests). */
export function forgetArrivals() { Object.assign(arr, { cur: null, shown: false, waiting: false, done: new Set(), asking: false, again: false, busy: false, modal: null, armedAt: 0, trail: [], pos: 0, showWhenFree: false }); cardNote = null; keyLater = false; restarting = false; }
/** Arrivals: one event per card handed over while the app runs, and those waiting from launch. */
async function wireCardDeepLinks() {
  // The first start: offer the card the browser may be keeping (once; the panel stays on Cards while the list is empty).
  if (!store.get("oh_card_firstrun_seen", false)) { S.cardFirstRun = true; store.set("oh_card_firstrun_seen", true); }
  try {
    listen("card-opened", () => { if (arr.cur) recount(); else nextArrival(); });
    listen("card-refused", (e) => { const t = REFUSED[e?.code]; if (t) toast(t, { ms: 6000 }); });
  } catch { /* no event bridge */ }
  if (S.os !== "mac") { try { coldKey = !!(await call("cold_launch_had_key")); } catch { coldKey = false; } }
  await nextArrival();
}
/** The arrival's check: the backend's verdict and sentences, never worked out again here. */
function arrivalBody(v) {
  const n = Math.max(1, +v.waiting || 1);
  const nav = n > 1 ? html`<div class="row tight nw"><span class="xs dim grow">${n} cards are waiting. This is card ${arr.pos + 1}.</span><button class="btn sm gh" data-act="cardArrivalPrev" ${arr.pos > 0 ? "" : html`disabled`}>Previous</button><button class="btn sm gh" data-act="cardArrivalNext" ${arr.pos + 1 < n ? "" : html`disabled`}>Next</button></div>` : "";
  if (v.check !== "ok" || !v.card) {
    const icon = v.check === "expired" ? "clock" : v.check === "newer" ? "dl" : "warn";
    const kind = v.check === "expired" || v.check === "newer" ? "warn" : "bad";
    const cta = v.check === "newer" ? html`<button class="btn sm out" data-act="modal" data-arg="update">Update</button>` : "";
    return html`${note(kind, icon, v.message || "Could not read this card.", cta)}${nav}`;
  }
  const c = v.card;
  if (c.verdict === "nokey") return html`${note("bad", "key", c.text || "This card is missing its key. Ask the person who sent it for the full link.")}${nav}`;
  const own = !!noteOf(v, "own");
  const rule = c.verdict === "holder" ? html`${note("info", "key", c.text || "A card that works as a key.")}${keyPayNote("holder")}` : "";
  const WARN = ["private_deployment", "not_member", "serves", "older", "route_unused", "repair_key", "runs_here"];
  const LOCK = ["private_deployment", "not_member", "group_unknown"];
  const notes = (v.notes || []).map((x) => note(WARN.includes(x.code) ? "warn" : "info", LOCK.includes(x.code) ? "lock" : x.code === "held" ? "check" : x.code.startsWith("route_") ? "share" : "info", x.text));
  return html`${facts(c, own ? "own" : "ok")}${own ? "" : note("", "eye", "The provider runs the model itself and can read your questions and the replies.")}${rule}${notes}${nav}`;
}
/**
 * The arrival's buttons, by the backend's note codes (the first that applies):
 *   own → Close only · private_deployment → Open settings · held → Start a chat (nothing added) ·
 *   repair_key → Add again (imports, putting the key back) · route_unused → Add anyway, never a chat ·
 *   not_member, group_unknown, serves, older → Add anyway, no chat ·
 *   replaces, same_time → Replace and start a chat · otherwise (route_group, route_key, route_either,
 *   runs_here, none) → Add model + Add and start a chat ("…when ready" while the local API starts).
 * Adding buttons are inert for a moment after the card appears (C9); the focus starts on Cancel.
 */
function arrivalFoot(v) {
  const wait = arr.busy || !armed();
  const dis = wait ? html`disabled title="One moment"` : "";
  const ok = v.check === "ok" && v.card && v.card.verdict !== "nokey";
  const cancel = html`<button class="btn sm gh" data-act="cardDecline" data-autofocus>${ok && !noteOf(v, "own") ? "Cancel" : "Close"}</button><span class="grow"></span>`;
  if (!ok || noteOf(v, "own")) return cancel;
  if (noteOf(v, "private_deployment")) return html`${cancel}<button class="btn sm pri" data-act="go" data-arg="prefs|prefTab=network">Open settings</button>`;
  if (noteOf(v, "held")) return html`${cancel}<button class="btn sm brand" data-act="cardHeldChat">${ic("chat")}Start a chat</button>`;
  if (noteOf(v, "repair_key")) return html`${cancel}<button class="btn sm brand" data-act="cardArrivalAdd" ${dis}>${ic("key")}Add again</button>`;
  const anyway = html`${cancel}<button class="btn sm out" data-act="cardArrivalAdd" ${dis}>Add anyway</button>`;
  if (["route_unused", "not_member", "group_unknown", "serves", "older"].some((k) => noteOf(v, k))) return anyway;
  const replaces = !!(noteOf(v, "replaces") || noteOf(v, "same_time")), ready = gateway().on;
  const main = replaces ? "Replace and start a chat" : ready ? "Add and start a chat" : "Add and start a chat when ready";
  return html`${cancel}${replaces ? "" : html`<button class="btn sm out" data-act="cardArrivalAdd" ${dis}>Add model</button>`}<button class="btn sm brand" data-act="cardOpenChat" ${dis}>${arr.busy ? html`<span class="spin"></span>` : ic("chat")}${main}</button>`;
}

function wireDrop() {
  // A card file dropped anywhere on the window opens the Add a card dialog, already checking it.
  // (The app's window leaves drops to the page; a text field keeps its own drops.)
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  const inField = (e) => !!(e.target && e.target.closest && e.target.closest("input, textarea, [contenteditable]"));
  // Not over another dialog: a drop there isn't meant for cards.
  const open = () => !S.confirm && (!S.modal || S.modal.name === "cardadd");
  document.addEventListener("dragover", (e) => {
    if (!hasFiles(e) || inField(e)) return;
    e.preventDefault();   // always: otherwise the webview would try to open the file itself
    if (open() && !S.cardDrag) { S.cardDrag = true; render(); }
  });
  document.addEventListener("dragleave", (e) => { if (S.cardDrag && !e.relatedTarget) { S.cardDrag = false; render(); } });
  document.addEventListener("drop", (e) => {
    if (!hasFiles(e) || inField(e)) return;
    e.preventDefault();
    const was = S.cardDrag; S.cardDrag = false;
    const f = open() ? e.dataTransfer.files?.[0] : null;
    if (f) readCardFile(f); else if (was) render();
  });
}

function facts(c, stage) {
  const version = cardVersionLine(c.canonical_id), days = daysLeft(c.expires_at);
  const price = priceLong(c);
  const sig = html`<span class="pill ok snap" data-ek="sig-ok">${ic("check", "sm")}Signature valid</span>`;
  const cap = c.capability || {};
  const more = tech(html`<dt>Context</dt><dd>${cap.context_length ? cap.context_length + " tokens" : "not stated"}</dd><dt>Weights fingerprint</dt><dd>${c.weight_hash ? html`<span class="mono">${c.weight_hash}</span> — stated by whoever signed the card. This app hasn't checked it.` : "not stated"}</dd>${c.swarm_public_key ? html`<dt>Group key</dt><dd class="mono">${shortId(c.swarm_public_key)}</dd>` : ""}`);
  return html`<div class="ohcard"><div class="top">${mlogo(c.model_id, "", { src: c.source || "", origin: "card" })}<div class="col tight grow" style="gap:1px">${mname(c.model_id)}<span class="sm sub">${version || "version not stated"}</span></div>${trust(tierOfCard(c))}</div><div class="bd"><div class="row tight">${sig}${c.holder_key ? pill(html`${ic("key", "sm")}Works as a key`, "br") : c.swarm_public_key ? privPill(c) : ""}${pricePill(c)}${c.region ? pill(c.region) : ""}${c.aup_flags?.uncensored ? pill("Uncensored", "warn") : ""}${stage === "own" ? pill("Yours", "br") : ""}</div>
    <dl class="kv sm"><dt>From</dt><dd class="mono" title="${c.libp2p_peer_id}">${shortId(c.libp2p_peer_id)}</dd><dt>Valid until</dt><dd>${dayMonth(c.expires_at)} (${daysWord(Math.max(days, 0))} left)</dd><dt>Price</dt><dd>${price}</dd>${toolRow(c)}${sourceRow(c.source)}${more}</dl></div></div>${stage !== "own" ? runSection(c.source, c.weight_hash, "card", "card|" + c.model_id) : ""}`;
}
function checkResult(a) {
  const st = a.stage, c = pv?.card;
  const raw = a.err ? tech(html`<div class="xs dim mono">${a.err}</div>`) : "";
  if (st === "checking") return html`<div class="row"><span class="spin"></span>Verifying…</div>`;
  if (st === "nokey") return note("bad", "key", html`<b>This card is missing its key.</b> Ask the person who sent it for the full link.`);
  if (st === "ok" && c) {
    const rule = pv.holder
      ? html`${note("info", "key", html`<b>A card that works as a key.</b> Anyone who has this link can use ${displayModelName(c.model_id)} on the peer that made it.`, "", "The owner can see how often this card is used. If you add it, its key is kept on this device in a file only your account can read. Removing the card deletes the key. Only its own peer serves it.", "cards.add.holder-note")}${keyPayNote("holder")}`
      : c.swarm_public_key
      ? note("info", "lock", html`<b>Private to the group “${groupLabel(c.swarm_public_key) || "a group you are in"}”.</b> Requests stay inside the group.`, "", "If its peer is offline, requests fail rather than going anywhere else.", "cards.add.group-note")
      : html`${fld("If its peer is offline or busy", fbSelect("ca-fb", c.model_id, FB_LONG), cardVersionLine(c.canonical_id) ? "" : "With no version stated, no other peer can stand in for it.")}`;
    return html`${facts(c, st)}${note("", "eye", "The provider runs the model itself and can read your questions and the replies.")}${rule}`;
  }
  if (st === "own" && c) return html`${facts(c, st)}${note("info", "info", html`<b>This is your own model's card.</b> You don't need to add it: your device already uses its own models first.`)}`;
  if (st === "private" && c) {
    const body = pv.member === false ? html`<b>Private to a group you are not in.</b> You are not a member, so this card gives you nothing yet. Ask its owner to invite you.`
      : html`<b>Private to a group.</b> Only its members can use it. Your groups couldn't be read just now, so the app can't tell whether you are one.`;
    return html`${facts(c, st)}${note("warn", "lock", body, html`<button class="btn sm out" data-act="go" data-arg="groups">Private groups</button>`)}`;
  }
  if (st === "expired") return html`${note("warn", "clock", html`<b>Genuine, but expired on ${dayMonth(a.more)}.</b> Ask the person who sent it for a new card.`)}${raw}`;
  if (st === "bad") {
    const why = a.more === "key" ? "The key inside it does not belong to the peer it names." : a.more === "none" ? "It carries no signature."
      : "The signature does not match the provider key inside it, so it was changed after it was made.";
    return html`${note("bad", "warn", html`<b>Not a genuine card. Do not use it.</b> ${why}`)}${raw}`;
  }
  if (st === "broken") return html`${note("bad", "warn", html`<b>Could not read this card.</b> The link is damaged or cut short. Ask for it again, or use the file instead.`)}${a.err && !S.adv && !/^card /.test(a.err) ? html`<div class="xs dim">${a.err}</div>` : raw}`;
  if (st === "newer") return html`${note("warn", "dl", html`<b>This card was made by a newer version of OpenHydra.</b> Update the app to add it.`, html`<button class="btn sm out" data-act="modal" data-arg="update">Update</button>`)}${raw}`;
  if (st === "leak") return html`${note("bad", "warn", html`<b>This card was refused.</b> It names a file path or a username, which a card must never carry. Ask for one made again from the app.`)}${raw}`;
  if (st === "fail") return note("bad", "warn", html`<b>Couldn't check this card.</b> ${a.err}`);
  return "";
}
function addedStep() {
  const c = added.card, name = displayModelName(c.model_id);
  const tools = html`<div class="row tight">${["Claude Code", "Codex", "OpenCode"].map((n) => html`<button class="btn sm out">${ic("term")}${n}</button>`)}</div>`;
  const body = added.usable
    ? html`${note("ok", "check", html`<b>${name} was added.</b> It is in your model menu.`)}
      <div class="col tight"><h4>Start chatting in…</h4><div class="row tight"><button class="btn sm out" data-act="cardChat" data-arg="${c.model_id}">${ic("chat")}OpenHydra chat</button></div>
      ${planned(tools, "Starting a coding tool with this model from here is planned. Set tools up in Connect tools.")}</div>`
    : html`${note("warn", "lock", html`<b>${name} was added, but you can't use it yet.</b> It is private to a group you are not in. It starts working when its owner lets you in.`, html`<button class="btn sm out" data-act="go" data-arg="groups">Private groups</button>`)}`;
  const foot = added.usable
    ? html`<button class="btn sm gh" data-act="cardAddLater">Not now</button><span class="grow"></span><button class="btn sm brand" data-act="cardChat" data-arg="${c.model_id}">${ic("chat")}Chat with it</button>`
    : html`<span class="grow"></span><button class="btn sm pri" data-act="cardAddLater">Done</button>`;
  return sheet({ t: "Card added", b: body, f: foot });
}
UI.modals.cardadd = (arg) => {
  if (S.modal && S.modal !== addRef) {   // just opened
    addRef = S.modal;
    if (S.ca.stage === "added") { S.ca = freshCa(); pv = null; added = null; }
    if (arg === "paste" || arg === "file") S.ca.src = arg;
  }
  const a = S.ca;
  if (a.stage === "added" && added) return addedStep();
  // A card handed over from outside: the backend's check of it, and one main button. The page never
  // has the card's text.
  if (a.arrival != null && arr.cur && arr.cur.id === a.arrival) {
    return sheet({ t: "Someone shared a model with you.", b: arrivalBody(arr.cur), f: arrivalFoot(arr.cur) });
  }
  const st = a.stage, canAdd = !!pv && (st === "ok" || st === "own" || st === "private");
  const src = a.src === "file"
    ? html`<div class="drop ${S.cardDrag ? "over" : ""}">${ic("file", "lg")}<b>Drop the <span class="mono">.openhydra</span> file here</b>${a.file ? html`<span class="sm mono">${a.file}</span>` : ""}<label class="btn sm out filebtn">Choose a file…<input type="file" id="ca-file" accept=".openhydra,.json,application/json" data-change="cardFile"></label></div>`
    : html`<textarea class="ta mono" id="ca-text" data-bind="ca.text" data-input="cardEdited" data-autofocus rows="3" placeholder="openhydra:card:…   or https://openhydra.co/card#…   or the file's contents" aria-label="Card link or file contents" autocomplete="off" spellcheck="false">${a.text || ""}</textarea>`;
  const checking = st === "checking";
  const check = html`<button class="btn sm ${st === "ok" ? "out" : "pri"}" data-act="cardVerify" ${checking ? html`disabled` : ""}>Check card</button>`;
  const add = !canAdd ? "" : st === "ok"
    ? html`<button class="btn sm brand" data-act="cardAddDone" ${a.busy ? html`disabled` : ""}>${a.busy ? html`<span class="spin"></span>` : ""}Add model</button>`
    : html`<button class="btn sm out" data-act="cardAddDone" ${a.busy ? html`disabled` : ""}>Add anyway</button>`;
  return sheet({
    t: "Add a card",
    b: html`${moreP("cards.add.intro", "Someone shared an AI model with you.", "Paste their link or open their file to see what it is and check it really came from them.", { cls: "sub", name: "adding a card" })}
      ${segAct("ca.src", a.src, "caSrc", [["paste", "Paste a link"], ["file", "Open a file"]])}
      ${src}
      ${checkResult(a)}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${st === "ok" ? "" : add}${st === "ok" ? add : check}`,
  });
};
UI.drawers.cardin = (arg) => {
  const c = arg ? findCard(arg) : null; if (!c) return null;
  const seen = seenNow(c), usable = usableNow(c), days = daysLeft(c.expires_at), version = cardVersionLine(c.canonical_id), cap = c.capability || {};
  const checks = ["The file is a well-formed card", "It was signed, and the signature matches", "The key inside belongs to the peer it names", "It has not expired", "It reveals no file paths or usernames"];
  const rule = c.holder_key
    ? html`<span class="sm sub">A card that works as a key is used only with its own peer. If it is offline, requests fail rather than going anywhere else.</span>`
    : c.swarm_public_key
    ? html`<span class="sm sub">Stays in the group. If its peer is offline, requests fail rather than going anywhere else.</span>`
    : html`${fbSelect("cfd-" + cardKey(c), c.model_id, FB_LONG)}<span class="xs dim">${version ? "The rule is kept for this model's name, so it covers every card you add for it." : "With no version stated, no other peer can stand in for it."}</span>`;
  const more = tech(html`<dt>Network id</dt><dd class="mono">${c.openhydra_peer_id}</dd><dt>Canonical id</dt><dd class="mono">${c.canonical_id || "not stated"}</dd><dt>Signed</dt><dd>${dayMonth(c.signed_at)}</dd><dt>Context</dt><dd>${cap.context_length ? cap.context_length + " tokens" : "not stated"}</dd><dt>Weights fingerprint</dt><dd>${c.weight_hash ? html`<span class="mono">${c.weight_hash}</span> — stated by whoever signed the card. This app hasn't checked it.` : "not stated"}</dd><dt>Card format</dt><dd>${c.schema_version}</dd>${c.swarm_public_key ? html`<dt>Group key</dt><dd class="mono">${c.swarm_public_key}</dd>` : ""}`);
  return {
    t: "A card you added",
    b: html`<div class="ohcard"><div class="top">${mlogo(c.model_id, "", { src: c.source || "", origin: "card" })}<div class="col tight grow" style="gap:1px">${mname(c.model_id)}<span class="sm sub">from <span class="mono">${shortId(c.libp2p_peer_id)}</span></span></div>${trust(tierOfCard(c), true)}</div><div class="bd"><div class="row tight">${pill(html`${ic("check", "sm")}Signature valid`, "ok")}${heldKindPill(c)}${pricePill(c)}${c.aup_flags?.uncensored ? pill("Uncensored", "warn") : ""}</div></div></div>
      ${hideLogoControl(c.model_id, c.source || "", "card")}
      ${(() => { const d = driftOf(c); return d ? note("warn", "warn", html`<b>${DRIFT_HEAD}</b><div class="col tight" style="margin-top:4px">${d.differs.map((code) => factLine(code, c, d.now, "now"))}</div><div class="xs dim">Both are the sharer's own statements. Requests still go to it.</div>`) : ""; })()}
      ${c.holder_key ? keyPayNote("holder") : ""}
      ${usable === false ? note("warn", "lock", html`<b>You are not in its group.</b> This card is private, so it gives you nothing until its owner lets you in.`, html`<button class="btn sm out" data-act="go" data-arg="groups">Private groups</button>`) : ""}
      <div class="col tight"><h4>What was checked</h4><div class="panel pad col tight sm">${checks.map((x) => html`<div class="row nw tight">${ic("check", "sm")}<span>${x}</span></div>`)}<div class="row nw tight dim">${ic("info", "sm")}<span>The weights fingerprint is the sharer's own statement. This app can't see which file their peer runs.</span></div>${sourceWords(c.source) ? html`<div class="row nw tight dim">${ic("info", "sm")}<span>The source is the sharer's own statement.</span></div>` : ""}</div></div>
      <div class="col tight"><h4>What a card does not tell you</h4><p class="sm sub">That the peer is honest, fast or online. Trust builds as your app uses it. The provider can read what you send.</p></div>
      <div class="col tight"><h4>If its peer is offline or busy</h4>${rule}</div>
      <dl class="kv"><dt>Peer</dt><dd class="mono">${c.libp2p_peer_id}</dd>${sourceRow(c.source)}${c.holder_key ? html`<dt>Its key</dt><dd>Kept on this device in a file only your account can read. Removing the card deletes it.</dd>` : ""}<dt>Version</dt><dd class="mono">${version || "not stated"}</dd><dt>Price</dt><dd>${priceLong(c)}</dd>${toolRow(c)}<dt>Region</dt><dd>${c.region || "not stated"}</dd><dt>Expires</dt><dd>${dayMonth(c.expires_at)} (${daysWord(Math.max(days, 0))})</dd><dt>Now</dt><dd>${seen ? "Online" : seen === false ? "Not seen now" : "Not known"}</dd>${more}</dl>
      ${runSection(c.source, c.weight_hash, "card", "cardin|" + cardKey(c))}`,
    f: html`<button class="btn sm pri" data-act="useModel" data-arg="${c.model_id}">${ic("chat")}Chat</button><span class="grow"></span><button class="btn sm gh bad" data-act="cardRemove" data-arg="${cardKey(c)}">Remove</button>`,
  };
};

// ── making a card ──
const policy = () => pol || boot.policy || {};
function localModels() {
  const seen = new Set(), out = [];
  // Not a decision model: it doesn't chat, so a card for it would open nothing (18 Dec 2026).
  for (const e of engines) for (const m of e.models || []) if (!seen.has(m) && !isDecisionModel(m)) { seen.add(m); out.push({ id: m, engine: e.label || "" }); }
  return out;
}
const isShared = (m) => { const p = policy(); return p.mode === "all" || (p.models || []).includes(m); };
// Shared with groups (a card for it is a group card). Card holders only is its own reach, not a group.
const isPrivate = (m) => scopeIn(policy(), m) === "private";
/** Who a card for `m` reaches: everyone, or one of the groups you own that the model is shared with. */
function reachOf(m) {
  if (!isPrivate(m)) return { priv: false, owned: [], problem: "" };
  let owned = groups.filter((g) => g.role === "owner");
  if (!owned.length) return { priv: true, owned, problem: "nogroup" };
  const bound = ((policy().swarms || {})[m] || []).filter((k) => k !== NO_GROUP);   // "no group" is never a group
  if (bound.length) owned = owned.filter((g) => bound.includes(g.swarm_public_key));
  return { priv: true, owned, problem: owned.length ? "" : "unbound" };
}
function problemNote(p) {
  if (p === "nogroup") return note("warn", "users", html`<b>Create a group first.</b> A private card is bound to a group you own.`, html`<button class="btn sm out" data-act="go" data-arg="groups">Private groups</button>`);
  if (p === "unbound") return note("warn", "users", html`<b>This model isn't shared with any group you own.</b> Choose its groups first.`, html`<button class="btn sm out" data-act="go" data-arg="share">Share models</button>`);
  return "";
}
/**
 * Sign a card for `model` (for the group `pk` when it is private). Returns the state it ended in.
 * The card maker says which kind (`o.priv`) and how long it works (`o.ttlSecs`); without them the
 * card follows how the model is shared now and lasts 30 days.
 */
async function makeCard(model, pk, o = {}) {
  jobs.set(model, { state: "busy" });
  await loadSharing();
  // A model shared only with card holders gets a card that works as a key.
  if (o.priv === undefined && !o.holder && ((policy().scopes || {})[model] || "") === "holder") o = { ...o, holder: true };
  const r = o.holder ? { priv: false, owned: [], problem: "" } : o.priv === undefined ? reachOf(model) : o.priv ? { priv: true, owned: groups.filter((g) => g.role === "owner" && g.swarm_public_key === pk), problem: pk ? "" : "nogroup" } : { priv: false, owned: [], problem: "" };
  let swarm = null;
  // A public card only after the licence and acceptable-use box was ticked for this model.
  if (!r.priv && !agreed.has(model)) { jobs.set(model, { state: "consent" }); return "consent"; }
  if (r.priv) {
    if (r.problem) { jobs.set(model, { state: r.problem }); return r.problem; }
    const g = r.owned.find((s) => s.swarm_public_key === pk) || (r.owned.length === 1 ? r.owned[0] : null);
    if (!g) { jobs.set(model, { state: "pick", owned: r.owned }); return "pick"; }
    swarm = g.swarm_public_key;
  }
  try {
    // A card states what this computer asks for the model (Share › Models), so the two never differ.
    const ask = ownPriceOf(model);
    // holder: a card that works as a key (its link comes from card_link); includeGuess / noSource: the
    // source choice in step 3. Each is left out (undefined) unless set.
    const out = await call("export_card", { model, ttlSecs: o.ttlSecs || CARD_TTL_SECS, region: null, swarm: o.holder ? null : swarm, rateIn: ask ? fmtUsdc(ask.in) : null, rateOut: ask ? fmtUsdc(ask.out) : null, holder: o.holder || undefined, includeGuess: o.includeGuess || undefined, noSource: o.noSource || undefined });
    // The backend keeps it in the list of cards made here; read the list again (newest first).
    await loadMade();
    const top = made.get(model);
    if (!top || top.card.signed_at !== out.card.signed_at) made.set(model, madeEntry(model, out.card, out.magnet, Date.now(), "valid"));
    jobs.delete(model);
    return "ok";
  } catch (e) {
    jobs.set(model, { state: "err", err: String(e) });
    return "err";
  }
}
// ── the share targets ──
/** Where someone without OpenHydra gets the app (the website's live downloads page). */
export const GET_APP = "https://openhydra.co/downloads";
/** The key-card sentence: the person getting it learns the link is a key and shouldn't be passed on. */
export const KEY_LINE = "This link works as a key: anyone who has it can use the model, so please don't pass it on.";
/**
 * The short message sent with a card's link: what it is, for a private card who it works for, for a
 * card that works as a key that it is one, and where to get the app.
 */
export function shareText(name, group = null, { holder = false } = {}) {
  const lines = [`Here is a card for ${name} on OpenHydra. To use the model, paste this link into Add a card in the OpenHydra app.`];
  if (group != null) lines.push(group ? `It only works for members of the private group “${group}”.` : "It only works for members of my private group.");
  if (holder) lines.push(KEY_LINE);
  lines.push(`New to OpenHydra? Get the app at ${GET_APP}`);
  return lines.join(" ");
}
// A card is shared as a web address with the card after "#" (card access design 6.1): the part after
// "#" never leaves the reader's browser. The page there isn't online until the website is published;
// the message says to paste the link into OpenHydra, which works either way (cardInput).
export const CARD_WEB = "https://openhydra.co/card#";
// A card made here can have its own link preview: a signed summary (model, maker, who can use it,
// price, expiry) before the "#", `https://openhydra.co/c/<summary>#<card>` (contract 19). Only the
// summary's own alphabet is accepted, so nothing else can get before the "#".
const SUMMARY_RX = /^[A-Za-z0-9_-]{100,500}$/;
/** The web address for a card link: with its summary when there is one, else the plain form. */
export const webLinkOf = (magnet, summary = null) => (summary && SUMMARY_RX.test(summary) ? `https://openhydra.co/c/${summary}#${magnet}` : CARD_WEB + magnet);

// ── link previews: PARKED (owner, 11 Dec 2026) ──
// The website's preview function is parked (not deployed), so the app hands out plain /card# links:
// with `cardLinks.previews` off (as `CARD_PREVIEW_LINKS` in the backend) the page never asks for a
// summary and doesn't show the switch below. The code stays for when it is revived; tests turn it on.
export const cardLinks = { previews: false };
// "Show this card's details in link previews" (on by default, remembered) — only while previews are on.
const PREVIEW_KEY = "oh_card_previews";
export const previewsOn = () => store.get(PREVIEW_KEY, true) !== false;
const summaries = new Map();   // card signature -> { summary, because, busy, preview }
/** card_summary's answer for a made card, asked for once per signature and setting; null while asked. */
function summaryOf(m) {
  const sig = m?.card?.signature; if (!sig) return { summary: null, because: "not_made_here" };
  const want = previewsOn();
  let e = summaries.get(sig);
  if (!e || (e.preview !== want && !e.busy)) {
    e = { summary: null, because: null, busy: true, preview: want };
    summaries.set(sig, e);
    call("card_summary", { signature: sig, preview: want }).then((r) => { e.summary = typeof r?.summary === "string" ? r.summary : null; e.because = r?.plain_because || (e.summary ? null : "cant_make"); }, () => { e.because = "cant_make"; })
      .finally(() => { e.busy = false; render(); });
  }
  return e.busy ? null : e;
}
/** For tests: forget the summaries read. */
export function forgetSummaries() { summaries.clear(); }
const PREVIEW_ON_WORDS = "With this on, the model's name, its maker, who can use it, its price and expiry are sent to openhydra.co when someone opens or previews the link. The card itself is not.";
const PREVIEW_OFF_WORDS = "With this off, links show a general OpenHydra picture.";
function previewRow(m) {
  const s = summaryOf(m), on = previewsOn();
  const why = s?.because === "off" ? "This version of OpenHydra sends plain links, with a general OpenHydra picture."
    : s?.because === "cant_make" ? "This card can't have its own preview, so its link shows a general OpenHydra picture."
    : s?.because === "not_made_here" ? "This card wasn't made with this device's key, so it can't have its own preview." : "";
  return html`<div class="setrow" style="padding:6px 0"><div class="sl"><b>Show this card's details in link previews</b><div>${on ? PREVIEW_ON_WORDS : PREVIEW_OFF_WORDS}</div>${why ? html`<div class="xs dim">${why}</div>` : ""}</div>${swAct(on, "cardPreviews", "", "Show this card's details in link previews", s?.because === "off")}</div>`;
}
UI.acts.cardPreviews = () => { store.set(PREVIEW_KEY, !previewsOn()); };
// X takes at most 280 characters in a post and counts any web address as 23.
const X_MAX = 280, X_URL = 23;
export const X_TOO_LONG = "This message is longer than X allows in one post (280 characters). Use another way.";
/**
 * Where a share target goes for a card: `{ url }`, or `{ why }` when it can't take the link. Each is
 * the service's own share address with the text and link filled in; nothing is sent until the person
 * sends it there.
 */
export function shareTarget(target, { name, link, group = null }) {
  const text = shareText(name, group), e = encodeURIComponent;
  if (target === "whatsapp") return { url: `https://wa.me/?text=${e(text + "\n\n" + link)}` };
  // Telegram's documented share page (core.telegram.org/widgets/share): the link and the text apart.
  if (target === "telegram") return { url: `https://t.me/share/url?url=${e(link)}&text=${e(text)}` };
  // Discord and Slack have no page that fills in a message: the message is copied, and their web app opened.
  if (target === "discord") return { url: "https://discord.com/channels/@me", copy: text + "\n\n" + link };
  if (target === "slack") return { url: "https://app.slack.com/client", copy: text + "\n\n" + link };
  if (target === "x") {
    const post = text + "\n" + link;
    return [...text].length + 1 + X_URL > X_MAX ? { why: X_TOO_LONG } : { url: `https://twitter.com/intent/tweet?text=${e(post)}` };
  }
  if (target === "reddit") return { url: `https://www.reddit.com/submit?type=TEXT&title=${e(`A card for ${name} on OpenHydra`)}&text=${e(text + "\n\n" + link)}` };
  if (target === "email") return { url: `mailto:?subject=${e(`A card for ${name} on OpenHydra`)}&body=${e(text + "\r\n\r\n" + link)}` };
  return { why: "Unknown share target" };
}
export const SHARE_TARGETS = [["whatsapp", "WhatsApp"], ["telegram", "Telegram"], ["x", "X"], ["reddit", "Reddit"], ["discord", "Discord"], ["slack", "Slack"], ["email", "Email"]];
/** What a made card is shared as: its name, its web address, and its group for a private card ("" when the group's name isn't known). */
const shareFacts = (m, link = m.magnet) => ({ name: displayModelName(m.card.model_id), link: webLinkOf(link, cardLinks.previews ? summaryOf(m)?.summary || null : null), group: m.card.swarm_public_key ? groupLabel(m.card.swarm_public_key) : null });

/** Who a made card works for, in the card maker's words. */
const worksFor = (c) => (c.holder_key ? "Anyone who holds this card" : c.swarm_public_key ? `Members of ${groupLabel(c.swarm_public_key) || "your private group"} only` : everyoneText().worksFor);
const lifeDays = (c) => Math.max(1, Math.round((Number(c.expires_at) - Number(c.signed_at)) / DAY));
// ── the card's picture, made on this computer (cardimage.js) ──
// Drawn once per sheet: the card's own facts only (never its key or link), at 2×, as a PNG the person
// can copy and paste beside the link. Forgotten when the sheet closes.
const pics = new Map();   // card key -> { url, blob, err, busy }
function pictureOf(m) {
  let p = pics.get(m.key);
  if (p) return p;
  p = { url: "", blob: null, err: "", busy: true };
  pics.set(m.key, p);
  (async () => {
    const a = await loadAssets();
    // The logo the page shows on the model's mark (the same answer, asked now if it isn't in yet);
    // the two letters when there is none (live test 10 Dec, B: the picture showed letters beside a logo).
    const name = m.card.model_id;
    if (logoFor(name) === undefined) { try { await loadLogosNow(null, [name]); } catch { /* the letters */ } }
    const logo = logoFor(name)?.logo || null;
    const f = cardFacts(m.card, { name: displayModelName(m.card.model_id), priceWords: priceWord(m.card), logo, signed: true, privateNetwork: privateDeployment() });
    const { svg, width, height } = cardSvg(f, { img: a.img, fonts: a.fonts });
    p.blob = await renderPng(svg, width, height);
    p.url = typeof URL !== "undefined" && URL.createObjectURL ? URL.createObjectURL(p.blob) : "";
  })().catch((e) => { p.err = "The picture couldn't be drawn on this device."; p.stage = e?.stage || "other"; if (!e?.stage) { try { console.warn(`[card picture] other: ${e && e.message ? e.message : String(e)}`); } catch { /* no console */ } } })
    .finally(() => { p.busy = false; render(); });
  return p;
}
function forgetPictures() { for (const p of pics.values()) if (p.url && typeof URL !== "undefined" && URL.revokeObjectURL) URL.revokeObjectURL(p.url); pics.clear(); }
const canCopyImage = () => typeof ClipboardItem !== "undefined" && !!navigator.clipboard?.write;
function pictureBlock(m) {
  const p = pictureOf(m);
  const view = p.err ? note("warn", "image", p.err)
    : p.busy ? html`<span class="row tight sm sub"><span class="spin"></span>Drawing the card's picture…</span>`
    : html`<img class="cardpic" data-cardpic="${m.key}" alt="${"The card's picture: " + displayModelName(m.card.model_id)}">`;
  return html`<div class="col tight cardpicw"><span class="sm"><b>Picture of the card</b></span>${view}
    ${!p.err && !p.busy && p.blob ? html`<div class="row tight">${canCopyImage() ? html`<button class="btn sm out" data-act="cardPicCopy" data-arg="${m.key}">${ic("copy")}Copy image</button>` : ""}<button class="btn sm out" data-act="cardPicSave" data-arg="${m.key}">${ic("dl")}Save image…</button></div>` : ""}
    <span class="xs dim">The picture is made on this device. Nothing is sent anywhere.</span></div>`;
}
// The preview's picture is put in after each paint (markup never carries an address).
UI.after.push((win) => {
  if (!win || !win.querySelectorAll) return;
  win.querySelectorAll("img[data-cardpic]").forEach((el) => { const p = pics.get(el.dataset.cardpic); if (p?.url && el.getAttribute("src") !== p.url) el.src = p.url; });
});
/** The picture's PNG as plain base64 (no data: prefix), as save_card_image takes it. */
async function pngBase64(blob) {
  const a = new Uint8Array(await blob.arrayBuffer());
  let s = ""; for (let i = 0; i < a.length; i += 0x8000) s += String.fromCharCode(...a.subarray(i, i + 0x8000));
  return btoa(s);
}
// A long path is said by its file name only.
const fileWords = (path) => { const p = String(path || ""); return p.length > 60 ? p.split(/[\\/]/).pop() : p; };
/** Save the picture where the person chooses (the backend's Save dialog); Cancel says nothing. */
UI.acts.cardPicSave = async (key) => {
  const p = pics.get(key), m = made.get(key); if (!p?.blob || !m) return false;
  let path;
  try { path = await call("save_card_image", { model: m.model, pngBase64: await pngBase64(p.blob) }); }
  catch (e) { failToast("Couldn't save the picture", e); return; }
  if (path) toast(`Picture saved: ${fileWords(path)}`, { ms: 6000 });
};
UI.acts.cardPicCopy = async (key) => {
  const p = pics.get(key); if (!p?.blob) return false;
  // Writes only: nothing here reads the clipboard. On Windows the webview may still ask whether this
  // app may use the clipboard (live test 10 Dec, C D5); refused, Save image… keeps it as a file.
  try { await navigator.clipboard.write([new ClipboardItem({ "image/png": p.blob })]); toast("Picture copied. Paste it next to the link."); }
  catch (e) {
    const blocked = /NotAllowed|denied|permission/i.test(`${e?.name || ""} ${e?.message || e || ""}`);
    toast(blocked ? "Copying the picture wasn't allowed on this device. Use Save image… to keep it as a file." : "Couldn't copy the picture. Use Save image… to keep it as a file.", { err: true });
  }
};

// ── a holder card's link: it carries the key ──
// Asked for with card_link each time a sheet for the card opens, kept only while that sheet is open,
// and shown only in the sheet's link box (hidden until Show). Never in a toast, a log or another call.
let keyLink = null;          // { key, link } or { key, err }
let keyAsking = "";
function holderLink(m) {
  if (keyLink?.key === m.key) return keyLink;
  if (keyAsking !== m.key && m.access?.card_id) {
    keyAsking = m.key;
    call("card_link", { id: m.access.card_id }).then((link) => { keyLink = { key: m.key, link: String(link || "") }; }, (e) => { keyLink = { key: m.key, err: String(e) }; })
      .finally(() => { keyAsking = ""; render(); });
  }
  return null;
}
/** The key's link for one action (Copy, Save) when the sheet isn't open: asked for, used, dropped. */
async function linkNow(m) {
  if (keyLink?.key === m.key && keyLink.link) return keyLink.link;
  return String((await call("card_link", { id: m.access.card_id })) || "");
}
// The link is forgotten as soon as no sheet for the card is open.
UI.after.push(() => {
  if (["cardshare", "cardnew", "cardpage"].includes(S.modal?.name)) return;
  if (keyLink) { keyLink = null; S.keyShown = false; }
  if (pics.size) forgetPictures();
});
const HOLDER_WARN = (name) => `This link is a key. Anyone who has it can use ${name} until the card expires or you cancel it. Send it only to people you trust.`;

function shareSheet(m) {
  const c = m.card, priv = !!c.swarm_public_key, holder = isHolder(m), days = daysLeft(c.expires_at), name = displayModelName(c.model_id);
  const kl = holder ? holderLink(m) : null;
  const sumReady = !cardLinks.previews || !!summaryOf(m);   // with previews on, the link's form waits for card_summary's answer
  const facts = shareFacts(m, holder ? kl?.link || "" : m.magnet);
  const socials = html`<span class="row tight">${SHARE_TARGETS.map(([k, n]) => {
    const t = shareTarget(k, facts);
    const tip = holder ? `Copies the message and opens ${n}, for you to paste it` : k === "email" ? "Opens your email app with the link filled in" : t.copy ? `Copies the message and opens ${n}, for you to paste it into a chat` : `Opens ${n} in your browser with the link filled in. Nothing is sent until you send it there.`;
    return t.url && sumReady && (!holder || kl?.link) ? html`<button class="btn sm out" data-act="cardShareTo" data-arg="${k + "|" + m.key}" title="${tip}">${n}</button>`
      : html`<button class="btn sm out" disabled title="${t.why || "Getting the card's link…"}">${n}</button>`;
  })}</span>`;
  const reminder = html`<span>OpenHydra reminds you before it expires so you can send a fresh one.</span>`;
  // No "Copy magnet string": it copied exactly what Copy link copies (owner, 12 Dec 2026).
  const raw = tech(html`<div class="row tight"><button class="btn sm gh" data-act="cardCopy" data-arg="${"json|" + m.key}">Copy JSON</button></div>`);
  const who = holder
    ? html`<span class="sm sub">Cards that need no group can't be listed: the card itself is the key.</span>`
    : priv
    ? note("info", "lock", html`Only members of <b>${groupLabel(c.swarm_public_key) || "the group"}</b> can use this card.`, html`<button class="btn sm out" data-act="go" data-arg="groups">Invite</button>`, "Passing it to anyone else gives them nothing. Invite new people from Private groups first.", "cards.share.group-note")
    : planned(html`<div class="setrow" style="padding:8px 0"><div class="sl"><b>List it in the public directory</b><div>Show this card on openhydra.co/cards so people can find it without your link.</div></div>${sw("cardListed.x", "List publicly")}</div>`, "The public directory is planned");
  const linkBox = !holder ? html`<code class="code one grow">${m.magnet}</code>`
    : kl?.err ? html`<div class="grow">${note("bad", "warn", kl.err)}</div>`
    : !kl ? html`<span class="grow row tight sm sub"><span class="spin"></span>Getting the card's link…</span>`
    : html`<code class="code one grow keybox">${S.keyShown ? kl.link : "openhydra:card:… (hidden)"}</code><button class="btn sm out" data-act="toggle" data-arg="keyShown">${ic(S.keyShown ? "eyeoff" : "eye")}${S.keyShown ? "Hide" : "Show"}</button>`;
  const canLink = !holder || !!kl?.link;
  const canWeb = canLink && sumReady;
  const notNow = notWorkingWhy(m);
  return html`${holder ? html`${note("warn", "key", HOLDER_WARN(name))}${keyPayNote("maker")}` : ""}${notNow ? note("warn", "warn", html`<b>This card doesn't work now.</b> ${notNow.replace(/^Not working now: /, "")}, so people who get it are told the model isn't available. ${sharedWhy(m) ? "It works again when the model is shared that way again." : "It works again by itself once the model runs on this device again."}`) : ""}<div class="row top wide" style="flex-wrap:nowrap"><div class="col grow" style="min-width:0"><div class="row tight">${mlogo(c.model_id, "sm")}<span class="mname">${name}</span>${reachTag(c)}${pricePill(c, "ok")}</div><div class="sm sub">Signed by this device · expires in ${daysWord(Math.max(days, 0))}</div>
    <dl class="kv"><dt>Works for</dt><dd>${worksFor(c)}${notNow ? html` <span class="dim sm">(not now)</span>` : ""}</dd><dt>Until</dt><dd>${dayMonth(c.expires_at)} (${daysWord(lifeDays(c))} from when it was made)</dd>${sourceRow(c.source, "Source on the card")}</dl>
    <div class="row nw">${linkBox}<button class="btn pri sm" data-act="cardCopy" data-arg="${"link|" + m.key}" ${canLink ? "" : html`disabled`}>${ic("copy")}Copy link</button></div>
    <div class="row tight">${socials}<button class="btn sm out" data-act="cardCopy" data-arg="${"web|" + m.key}" title="${webLinkOf("openhydra:card:…")}" ${canWeb ? "" : html`disabled`}>${ic("link")}Copy web link</button><button class="btn sm out" data-act="cardSave" data-arg="${m.key}" ${canLink ? "" : html`disabled`}>${ic("dl")}Save file</button></div>
    <div class="xs dim">${holder
      ? moreLine("cards.share.links-note", `The key is the part of the link after "#", so anyone who has the link has the key.`, html`For a card that works as a key, each of these copies the message for you to paste, then opens the service's page, or your email app, without the link. X and Reddit ask first: a post there would give the model to everyone who reads it. The link in each message is a web address on openhydra.co with the card after "#". That page isn't online yet, so the message tells people to paste the link into Add a card in OpenHydra.`, "sharing this link")
      : moreLine("cards.share.links-note", "Discord and Slack have no share page, so the message is copied for you to paste.", html`The link in each message is a web address on openhydra.co with the card after "#". That page isn't online yet, so the message tells people to paste the link into Add a card in OpenHydra.${priv ? " The message sent with the link says it only works for members of the group." : ""}`, "sharing this link")}</div>
    ${cardLinks.previews ? previewRow(m) : ""}
    ${pictureBlock(m)}
    ${raw}</div></div>
    ${who}
    <div class="row"><span class="sm sub grow">It works until ${dayMonth(c.expires_at)}. ${plannedInline(reminder, "A reminder before a card expires is planned")}</span>${hidePlanned() ? "" : html`<button class="btn sm gh" data-act="cardPage">${ic("eye")}Preview the page they'll see</button>`}</div>`;
}
// ── this computer's "published file" label for the model (contract weights-match 3.2) ──
// Shown above Create; a file that differs from the published one, or is damaged, asks first. The card
// itself is made as before.
const engineOf = (model) => localModels().find((x) => x.id === model)?.engine || "";
/** Whether the model's file warning still waits for "Make it anyway". */
function fileWarns(model) {
  const v = model ? weightsView(engineOf(model), model) : null;
  return !!v && !!v.card_note && S.cw.anyway !== model;
}
function fileNote(model) {
  const v = model ? weightsView(engineOf(model), model) : null;
  if (!v) return "";
  // "Published file, by Ollama's record" names itself: no "Published file:" before it.
  const label = /^Published file\b/.test(v.label || "") ? html`<div class="row tight sm"><span>${v.label}</span></div>` : html`<div class="row tight sm"><span class="sub">Published file:</span><span>${v.label}</span></div>`;
  // The backend's own note for a different or damaged file (card_note): shown as text, never as markup.
  if (!v.card_note) return label;
  return html`${label}${note("warn", "warn", v.card_note, S.cw.anyway === model ? "" : html`<button class="btn sm out" data-act="cwAnyway" data-arg="${model}">Make it anyway</button>`)}`;
}
// ── where the model came from (step 3, model-source-link design 3.3) ──
// model_source asks only this computer's engine. A found source goes on the card by itself; a guess
// only when ticked; "Leave the source off" keeps a public or group card readable by older apps.
const srcs = new Map();   // model -> { res, busy, at }
function modelSourceOf(model) {
  if (!model) return null;
  let e = srcs.get(model);
  if (!e || (!e.busy && Date.now() - e.at > 30000)) {
    e = e || { res: null, busy: false, at: 0 };
    e.busy = true; srcs.set(model, e);
    call("model_source", { model }).then((r) => { e.res = r || null; }, () => { e.res = { found: "none", text: "Not known. Where this file came from isn't recorded on this device.", link: "" }; })
      .finally(() => { e.busy = false; e.at = Date.now(); render(); });
  }
  return e.res;
}
/** Read it again at the next draw, showing what was read until the answer comes. */
const staleSource = (model) => { const e = srcs.get(model); if (e) e.at = 0; };
/** Whether a source would go on the card, as chosen now. */
function sourceGoes(model) {
  const r = srcs.get(model)?.res;
  if (!r || S.cw.noSource) return false;
  return r.found === "typed" || r.found === "local" || (r.found === "guess" && !!S.cw.includeGuess);
}
/** What export_card is told about the source. */
function sourceChoice(model) {
  const r = srcs.get(model)?.res, w = S.cw;
  const has = !!r && (r.found === "typed" || r.found === "local" || (r.found === "guess" && !!w.includeGuess));
  return { includeGuess: !!r && r.found === "guess" && !!w.includeGuess && !w.noSource, noSource: has && !!w.noSource };
}
function sourcePanel(model) {
  const r = modelSourceOf(model), w = S.cw;
  if (!r) return html`<div class="panel pad col tight"><h4>Where it came from</h4><span class="sm sub">Reading…</span></div>`;
  const found = r.found === "typed" || r.found === "local";
  const edit = w.srcOpen ? html`<div class="row nw tight">${inp("cw.srcText", "org/repo or name:tag", { enter: "cwSrcSave", cls: "grow mono" })}<button class="btn sm out" data-act="cwSrcSave" ${w.srcBusy ? html`disabled` : ""}>${w.srcBusy ? html`<span class="spin"></span>` : ""}Save (checks huggingface.co)</button></div>
      <div class="xs dim">${moreLine("cards.new.source-help", "A Hugging Face repository (org/repo) or an Ollama model name (name:tag).", "Others see it as your statement.", "the source")}</div>` : "";
  const msg = w.srcErr ? note("warn", "warn", w.srcErr) : w.srcMsg ? html`<span class="sm">${w.srcMsg}</span>` : "";
  const add = r.found === "none" && !w.srcOpen ? html`<button class="btn sm out" data-act="cwSrcOpen">Add a source…</button>`
    : found && !w.srcOpen ? html`<button class="lnk sm" data-act="cwSrcOpen">${r.found === "typed" ? "Change it…" : "Use another source…"}</button>${r.found === "typed" ? html` <button class="lnk sm" data-act="cwSrcRemove">Remove my source</button>` : ""}` : "";
  // A guess can be wrong, and then the right one is typed (Linux run 17 Dec 2026: there was no way to).
  const wrong = r.found === "guess" && !w.srcOpen ? html`<button class="lnk sm" data-act="cwSrcOpen">Not right? Type the source…</button>` : "";
  const guess = r.found === "guess" ? chkAct(!!w.includeGuess, "toggle", "cw.includeGuess", "Put this on the card") : "";
  const goes = sourceGoes(model) || (w.noSource && (found || (r.found === "guess" && w.includeGuess)));
  const off = goes && w.reach !== "holder" ? html`<div class="setrow" style="padding:6px 0"><div class="sl"><b>Leave the source off so older apps can open this card</b><div>A card that states a source needs a newer app than v0.3.25 to open it.</div></div>${swAct(!!w.noSource, "toggle", "cw.noSource", "Leave the source off so older apps can open this card")}</div>`
    : w.reach === "holder" ? html`<span class="xs dim">A card that works as a key needs a newer app than v0.3.25 to open it, with or without a source.</span>` : "";
  return html`<div class="panel pad col tight"><h4>Where it came from</h4><span class="sm">${r.text}</span>${guess}<div class="row tight">${add}${wrong}</div>${edit}${msg}${off}</div>`;
}
// ── "What the card will carry" (advanced details): field names as signed, words plain ──
function carryReach(w) {
  if (w.reach === "holder") return html`<dt>holder_key</dt><dd>A key made for this card alone. The card carries only its public half; the link you send carries the key itself.</dd><dt>swarm_public_key</dt><dd>Empty: no group</dd>`;
  if (w.reach === "group") return html`<dt>swarm_public_key</dt><dd><span class="mono">${w.group ? shortId(w.group) : "—"}</span> (your group's public key)</dd>`;
  return html`<dt>swarm_public_key</dt><dd>Empty: anyone on OpenHydra</dd>`;
}
function carrySource(model) {
  const r = srcs.get(model)?.res;
  if (!r) return "";
  const off = S.cw.noSource && (r.found === "typed" || r.found === "local" || (r.found === "guess" && S.cw.includeGuess));
  const words = sourceGoes(model) && r.link ? html`<span class="mono">${r.link}</span>` : off ? "Left off, as you chose" : r.found === "guess" ? "Left off (a guess, not ticked)" : "None: where it came from isn't known";
  return html`<dt>source</dt><dd>${words}</dd>`;
}
/** The model the wizard is on: the one picked, else the only one on this computer. Unshared models can be picked: the card maker shares them. */
function cwModel() {
  const all = localModels().map((m) => m.id);
  return all.includes(S.cw.model) ? S.cw.model : all.length === 1 ? all[0] : "";
}
// ── who can use it: the card maker's step 2 (card access design 4.2) ──
// The choice sets how the model is shared, through Share models' own path (shareStateOf,
// setModelScope, applyShare), when the card is made. "Only people who hold the card" is drawn
// Planned until the card can carry a key (L7: add "holder" to CW_REACH and its row becomes real).
const CW_REACH = ["public", "group", "holder"];
let cwShare = null;
/** The card's lifetime chosen in step 3: 7, 30 or 90 days. */
const cwDays = () => ({ 7: 7, 30: 30, 90: 90 })[+S.cw.ttl] || 30;   // { model, shared, scope, swarms, uncensoredOk }: how the model is shared now, read on entering step 2
const ownedGroups = () => groups.filter((g) => g.role === "owner");
/** The choice that matches how the model is shared now ("" when it isn't shared, or only on this computer). */
function presetReach(st) {
  if (!st?.shared) return "";
  if (st.scope === "global") return "public";
  if (st.scope === "private") return "group";
  if (st.scope === "holder") return "holder";
  return "";
}
/** Where the model goes for a choice: [scope, the groups it would be limited to afterwards]. */
function targetOf(reach, st, pk) {
  if (reach === "public") return ["global", []];
  if (reach === "holder") return ["holder", []];
  const bound = st?.swarms || [];
  return ["private", bound.length && pk ? [...new Set([...bound, pk])] : bound];
}
/** Whether making the card changes how the model is shared. */
function changesSharing(reach, st, pk) {
  if (!st?.shared) return true;
  if (reach === "public") return st.scope !== "global" || !st.uncensoredOk;
  if (reach === "holder") return st.scope !== "holder" || !st.uncensoredOk;
  return st.scope !== "private" || (st.swarms.length > 0 && !st.swarms.includes(pk));
}
/** The step-2 warning, from the kept cards (4.3): "" when no card would stop. */
function cwWarning(model, reach, pk) {
  if (!reach || !cwShare || cwShare.model !== model || !changesSharing(reach, cwShare, pk)) return "";
  const [to, swarms] = targetOf(reach, cwShare, pk);
  return stopWords(model, cardsThatStop(madeRaw, model, to, swarms));
}
UI.modals.cardnew = () => {
  const w = S.cw;
  if (S.modal && S.modal !== newRef) {   // just opened
    newRef = S.modal;
    if (w.step >= 4) Object.assign(w, freshCw());
    loadSharing().then(render);
  }
  const m4 = w.step >= 4 ? made.get(w.model) : null;
  if (m4) {
    return sheet({ t: html`Your card for ${displayModelName(m4.card.model_id)} is ready`, label: "Your card is ready", w: "wide", steps: [4, 4], b: html`<p class="sub">Send the link or pass the file along.</p>${shareSheet(m4)}`,
      f: html`<span class="sm sub">It is kept in My cards, so you can share it again later.</span><span class="grow"></span><button class="btn sm brand" data-act="cardDone">Done</button>` });
  }
  const step = Math.max(1, Math.min(3, w.step | 0)), all = localModels(), model = cwModel(), name = displayModelName(publicName(model));
  let body;
  if (step === 1) {
    const rows = all.map((m) => {
      // A model that appeared after the sharing choices were read: its reach isn't known yet.
      const known = policyKnows(m.id, policy()), on = known && isShared(m.id), r = on ? reachText(scopeIn(policy(), m.id), groupsIn(policy(), m.id)) : null;
      const sub = !known ? "Reading how it is shared…" : !on ? "Not shared yet. You'll choose who can use it next." : r.now;
      return html`<button class="opt" role="radio" aria-checked="${model === m.id ? "true" : "false"}" data-act="cwModel" data-arg="${m.id}"><span class="rb"></span><span class="ob"><span class="row tight">${mname(m.id)}<span class="dim sm">${m.engine}</span>${on ? pill(r.pill[0], r.pill[1]) : ""}</span><small>${sub}</small></span></button>`;
    });
    const none = !all.length ? note("", "info", html`<b>No model found on this device.</b> Start an engine that has one, then come back.`) : "";
    body = html`<p class="sub">Models found on this device. You can make more cards later.</p>${rows}${none}
      <button class="lnk sm" style="align-self:flex-start" data-act="go" data-arg="engines">Don't see your model? Check Engines</button>`;
  } else if (step === 2) {
    const reach = w.reach, owned = ownedGroups();
    const pick = reach !== "group" ? ""
      : !owned.length ? note("warn", "users", "You don't own a group yet.", html`<button class="btn sm out" data-act="go" data-arg="groups">Create a group</button>`)
      : owned.length > 1 ? fld("Which group?", sel("cw.group", owned.map((g) => [g.swarm_public_key, g.label || "Unnamed group"]), { label: "Group" }), "Only members of the group you pick will be able to use this card.")
      : html`<p class="sm sub">It is for your group <b>${owned[0].label || "Unnamed group"}</b>.</p>`;
    const holder = optAct(reach === "holder", "cwReach", "holder", "Only people who hold the card", "Not listed. Anyone you send the card to can use it, and so can anyone they pass it on to. You can cancel the card at any time.");
    // Strangers can use the model for Everyone and for card holders: the licence box for both.
    const consent = reach !== "public" && reach !== "holder" ? "" : html`<div class="panel pad sunk col tight">${chk("cw.consent", "I'm allowed to share this model under its licence, and people using it must follow the acceptable use policy.")}<span class="sm sub">It runs only while OpenHydra is open, and uses this device's memory while someone is using it. People who use it send it their questions, and this device processes them to answer. Nobody can see your files.</span>${w.consent ? "" : html`<span class="sm sub">Tick the box to continue.</span>`}</div>`;
    const warn = cwWarning(model, reach, w.group);
    body = html`<p class="sub">This also changes how the model is shared.</p>
      <div role="radiogroup" aria-label="${"Who can use " + name}" class="col">${optAct(reach === "public", "cwReach", "public", everyoneText().label, everyoneText().line)}${optAct(reach === "group", "cwReach", "group", "Only a private group", "Not listed. Only members of the group you choose. Everyone else is refused.")}${holder}</div>
      ${pick}${consent}${reach === "holder" ? keyPayNote("maker") : ""}${warn ? note("warn", "warn", warn) : ""}`;
  } else {
    const life = fld("Works for", sel("cw.ttl", [["7", "7 days"], ["30", "30 days (standard)"], ["90", "90 days"]], { label: "Works for" }), "The card stops working after this. Make a new one to carry on.");
    const form = html`<div class="col"><div class="g2">${fld("A note to yourself", inp("cw.label", "For example: for the pottery studio"), "Only you see this.")}</div>
      <div class="g2">${fld("Region shown on the card", sel("cw.region", [["", "Not set"], "Asia", "Europe", "N. America"], { label: "Region shown on the card" }), "Helps people pick a nearby peer. The app currently leaves it empty.")}</div>
      ${w.reach === "group" ? "" : w.reach === "holder" ? html`<span class="sm sub">Cards that need no group can't be listed: the card itself is the key.</span>` : html`<div class="setrow" style="padding:8px 0"><div class="sl"><b>List it in the public directory</b><div>Show this card on openhydra.co/cards.</div></div>${sw("cw.listed", "List")}</div>`}</div>`;
    const carry = tech(html`<div class="panel pad sunk"><h4>What the card will carry</h4><dl class="kv" style="margin-top:6px"><dt>model_id</dt><dd class="mono">${publicName(model)}</dd>${carryReach(w)}${carrySource(model)}<dt>expires_at</dt><dd class="mono">+${cwDays()} days</dd><dt>rate_card</dt><dd class="mono">${parseUsdc(w.pin) || parseUsdc(w.pout) ? `${parseUsdc(w.pin) || 0} / ${parseUsdc(w.pout) || 0} usdc_micros_per_mtok` : "(none: free)"}</dd><dt>signature</dt><dd class="mono">Ed25519, this device's sharing key</dd></dl></div>`);
    // The price fields start as what this computer asks for the model now.
    if (w.pricedFor !== model) { const ask = ownPriceOf(model); Object.assign(w, { pricedFor: model, pin: ask ? fmtUsdc(ask.in) : "", pout: ask ? fmtUsdc(ask.out) : "", perr: "" }); }
    const priceForm = html`<div class="panel pad col tight"><h4>Price on the card</h4>
      <div class="g2">${fld("For the question (input)", inp("cw.pin", "Free"), "USDC for a million tokens")}${fld("For the answer (output)", inp("cw.pout", "Free"), "USDC for a million tokens")}</div>
      ${w.perr ? note("warn", "warn", w.perr) : ""}
      <div class="sm sub">${moreLine("cards.new.price-note", `Leave both empty for a free card. ${NOT_CHARGED}`, html`A price is signed into the card and its link, and becomes what this device asks for ${name}, so the two always agree.`, "the price on the card")}</div></div>`;
    body = html`${moreP("cards.new.details-intro", "A card names the model and this device, and is signed by this device.", unlessPlanned("You can state a price on it and choose how long it works; the other choices below are planned.", "You can state a price on it and choose how long it works."), { cls: "sub", name: "these details" })}
      ${priceForm}${life}${sourcePanel(model)}${planned(form, "A note, a region and public listing are planned.")}${carry}${fileNote(model)}`;
  }
  // Step 2: a choice; a group for a group card; the licence box for everyone. Creating checks again.
  const reachOk = w.reach === "public" || w.reach === "holder" ? !!w.consent : w.reach === "group" ? ownedGroups().some((g) => g.swarm_public_key === w.group) : false;
  const can = step === 1 ? !!model : step === 2 ? reachOk : !!model && !w.busy && reachOk && !fileWarns(model);
  const next = step === 3
    ? html`<button class="btn sm brand" data-act="cardCreate" ${can ? "" : html`disabled`}>${w.busy ? html`<span class="spin"></span>` : ""}Create my card</button>`
    : html`<button class="btn sm brand" data-act="cwNext" ${can ? "" : html`disabled`}>Continue</button>`;
  if (w.replaces && w.replaces.model === model && w.reach === "holder") body = html`${note("", "info", REPLACE_HOLDER, "", REPLACE_HOLDER_MORE, "cards.new.replace-note")}${body}`;
  else if (w.renewHolder && w.reach === "holder") body = html`${note("", "info", RENEW_HOLDER)}${body}`;
  return sheet({ t: step === 1 ? "Which model is this card for?" : step === 2 ? html`Who can use ${name}?` : "A few details", label: "Make a card", steps: [step, 4], b: body,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${step > 1 ? html`<button class="btn sm out" data-act="inc" data-arg="cw.step:-1:1:4">Back</button>` : ""}${next}` });
};
UI.modals.cardshare = (arg) => {
  const done = html`<span class="sm sub">It is kept in My cards.</span><span class="grow"></span><button class="btn sm pri" data-act="close">Done</button>`;
  if (!arg) {
    return sheet({ t: "Share a card", b: empty("ticket", "No card to share yet", "Make a card for a model you share: a link and a file you can send to people.", html`<button class="btn brand sm" data-act="modal" data-arg="cardnew">${ic("plus")}Make a card</button>`), f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">Close</button>` });
  }
  if (S.modal && S.modal !== shareRef) {   // just opened: make the card if there is none yet
    shareRef = S.modal;
    if (!made.has(arg) && jobs.get(arg)?.state !== "busy") makeCard(arg).then(render);
  }
  const j = jobs.get(arg), m = made.get(arg), name = displayModelName(m ? m.model : arg);
  let body;
  if (j?.state === "busy") body = html`<div class="row"><span class="spin"></span>Making the card…</div>`;
  else if (j?.state === "pick") body = html`<p class="sub">Which group is this card for? Only members of the group you pick will be able to use it.</p>${j.owned.map((g) => html`<button class="opt" data-act="cardPickGroup" data-arg="${g.swarm_public_key}"><span class="ob"><b>${g.label || "Unnamed group"}</b><small class="mono">${g.fingerprint || ""}</small></span></button>`)}`;
  else if (j?.state === "nogroup" || j?.state === "unbound") body = problemNote(j.state);
  else if (j?.state === "consent") body = html`<p class="sub">A public card for ${name} is made in New card, where you confirm you're allowed to share it under its licence.</p><div class="row"><button class="btn brand sm" data-act="cardForModel" data-arg="${arg}">${ic("plus")}Make the card</button></div>`;
  else if (j?.state === "err") body = note("bad", "warn", html`<b>Couldn't make the card.</b> ${j.err}`, html`<button class="btn sm out" data-act="cardRetry" data-arg="${arg}">Try again</button>`);
  else if (m) body = shareSheet(m);
  else body = html`<p class="sub">No card has been made for ${name} yet.</p><div class="row"><button class="btn brand sm" data-act="cardRetry" data-arg="${arg}">${ic("plus")}Make the card</button></div>`;
  return sheet({ t: html`Share ${name}`, label: "Share a card", w: "wide", b: body, f: done });
};
UI.drawers.card = (arg) => {
  if (!arg) return null;
  const m = made.get(arg);
  if (!m) return { t: "Your card", b: empty("ticket", "No card made for this model yet", "Cards you make are kept in My cards.", html`<button class="btn brand sm" data-act="modal" data-arg="${"cardshare|" + arg}">${ic("plus")}Make a card</button>`) };
  const c = m.card, priv = !!c.swarm_public_key, days = daysLeft(c.expires_at);
  const more = tech(html`<dt>Canonical id</dt><dd class="mono">${c.canonical_id || "not stated"}</dd><dt>Card format</dt><dd>${c.schema_version}</dd>`);
  return {
    t: "Your card",
    b: html`<div class="ohcard"><div class="top">${mlogo(c.model_id)}<div class="col tight grow" style="gap:1px">${mname(c.model_id)}<span class="sm sub">${madeWords(m.at)}</span></div>${ic("ticket")}</div><div class="bd"><div class="row tight">${reachTag(c)}${madeState(m)}${pricePill(c)}</div></div></div>
      ${outOfDateWords(m.outOfDate) ? note("warn", "warn", html`<b>${outOfDateWords(m.outOfDate)}.</b> ${OUT_OF_DATE_TIP}<div class="col tight" style="margin-top:4px">${m.outOfDate.map((code) => factLine(code, c, m.now, "this device now says"))}</div>`, html`<button class="btn sm out" data-act="cardRenew" data-arg="${m.key}">${ic("plus")}Make a new one</button>`) : ""}
      <div class="col tight"><h4>Use, last 7 days</h4>${useChart(m)}</div>
      <div class="col tight"><h4>Details</h4><dl class="kv"><dt>Model</dt><dd class="mname">${c.model_id}</dd><dt>Who can use it</dt><dd>${isHolder(m) ? "Anyone who holds this card" : priv ? "Members of " + (groupLabel(c.swarm_public_key) || "one of your groups") : everyoneText().worksFor}</dd>${isHolder(m) ? html`<dt>Card id</dt><dd class="mono">${m.access?.card_id || ""}</dd><dt>Devices</dt><dd>${(() => { const u = uses[m.access?.holder_key]; return !u ? "None yet" : u.devices_over ? "1,000+" : String(u.devices); })()}</dd>` : ""}<dt>Made</dt><dd>${dayMonth(c.signed_at)}</dd><dt>Expires</dt><dd>${dayMonth(c.expires_at)}</dd><dt>Price</dt><dd>${priceLong(c)}</dd>${toolRow(c)}<dt>Region</dt><dd>${c.region || "Not shown"}</dd><dt>Signed by</dt><dd class="mono">${c.libp2p_peer_id} (this device)</dd>${more}</dl></div>
      ${isHolder(m) ? note("", "info", html`<b>Stopping a card.</b> Cancel this card to refuse anyone using it from now on.`, "", "Other cards for this model keep working.", "cards.made.stop-holder") : note("", "info", html`<b>Stopping a card.</b> A card can't be cancelled on its own.`, "", `Stop sharing the model and every card for it stops working at once${priv ? "; or remove a person from the group to cut only them off." : "."}`, "cards.made.stop")}`,
    f: html`<button class="btn sm pri" data-act="modal" data-arg="${"cardshare|" + arg}">${ic("share")}Share</button>${plannedInline(html`<button class="btn sm out">Renew</button>`, "Renewing a card is planned. Make a new card instead.")}<span class="grow"></span><button class="btn sm gh" data-act="go" data-arg="share">Manage sharing</button>`,
  };
};
/** The last 7 days of a holder card's use, as a chart; "Not counted" for public and group cards. */
function useChart(m) {
  if (!isHolder(m)) return html`<div class="sm sub">${moreLine("cards.made.not-counted", "Not counted.", NOT_COUNTED, "why use isn't counted")}</div>`;
  const u = uses[m.access?.holder_key];
  const today = Math.floor(Date.now() / 86400000), by = new Map((u?.days || []).map(([d, n]) => [Number(d), Number(n) || 0]));
  const days = Array.from({ length: 7 }, (_, i) => today - 6 + i);
  const labels = days.map((d) => new Date(d * 86400000).toLocaleDateString(undefined, { weekday: "short" }));
  return html`<div class="panel pad">${barChart([days.map((d) => by.get(d) || 0)], labels, { h: 120 })}</div><span class="xs dim">${useLine(m)}. Counted by the sharing side, up to a minute behind.</span>`;
}
UI.pops.cardmenu = (arg) => {
  const m = arg ? made.get(arg) : null; if (!m) return "";
  if (isHolder(m)) {
    const st = holderState(m), live = st !== "cancelled" && st !== "expired";
    return html`${live ? html`<button class="mi" data-act="cardCopy" data-arg="${"link|" + arg}">${ic("link")}Copy link</button><button class="mi" data-act="cardSave" data-arg="${arg}">${ic("dl")}Save file</button>` : ""}
      ${live ? html`<button class="mi" data-act="cardReplace" data-arg="${arg}">${ic("redo")}Replace with a new card</button>` : ""}
      <hr>${live ? html`<button class="mi bad" data-act="cardCancel" data-arg="${arg}">${ic("x")}Cancel this card…</button><button class="mi" disabled title="${HOLDER_ACTIVE}">${ic("trash")}<span class="col tight" style="gap:0"><span>Remove from this list</span><span class="xs dim">${HOLDER_ACTIVE}</span></span></button>` : html`<button class="mi bad" data-act="cardDelete" data-arg="${arg}">${ic("trash")}Remove from this list</button>`}`;
  }
  return html`<button class="mi" data-act="cardCopy" data-arg="${"link|" + arg}">${ic("link")}Copy link</button><button class="mi" data-act="cardSave" data-arg="${arg}">${ic("dl")}Save file</button>${hidePlanned() ? "" : html`<button class="mi" data-act="cardPage">${ic("eye")}Preview the web page</button>`}
    ${plannedInline(html`<button class="mi">${ic("redo")}Renew for 30 days</button>`, "Renewing a card is planned. Make a new card instead.")}
    <hr><button class="mi" data-act="go" data-arg="share">${ic("share")}Stop sharing it in Share models</button><button class="mi bad" data-act="cardDelete" data-arg="${arg}">${ic("trash")}Remove from this list</button>`;
};
UI.planned.modals.add("cardpage");
UI.modals.cardpage = () => {
  const page = html`<div class="panel" style="overflow:hidden"><div class="row nw" style="padding:7px 10px;background:var(--sunk);border-bottom:1px solid var(--line)"><span class="dots" style="display:flex;gap:5px"><span style="width:9px;height:9px;border-radius:50%;background:var(--line2)"></span><span style="width:9px;height:9px;border-radius:50%;background:var(--line2)"></span></span><span class="code one grow" style="padding:3px 9px;font-size:11px">openhydra.co/card#openhydra:card:pGJtb2RlbF9pZG…</span></div>
    <div class="col" style="padding:18px 22px;gap:12px"><div class="row"><img src="/logo-mark.png" width="26" height="26" alt=""><b style="font-family:var(--display);font-size:17px">Open a model card</b><span class="grow"></span><span class="seg"><button aria-selected="true">Simple</button><button aria-selected="false">Technical</button></span></div>
    ${note("ok", "shieldc", html`<b>Genuine card.</b> Signed by provider <span class="mono">12D3…7c1e4b</span>. Valid until 12 Dec (15 days left).`)}
    <div class="row top wide"><div class="col grow"><div class="row tight">${mlogo("llama")}<b class="mname" style="font-size:15px">llama3.3:70b</b>${pill("Free to use", "ok")}</div><p class="sub">Someone shared an AI model with you. Open it in the OpenHydra app to chat with it. The model runs on their peer, which can read what you send.</p>
      <div class="row tight"><button class="btn sm brand">Open in OpenHydra</button><button class="btn sm out">Get OpenHydra</button><button class="btn sm gh">Download .openhydra file</button></div>
      <div class="sm sub">Use it from the command line</div><code class="code one">openhydra card import --magnet "openhydra:card:pGJtb2RlbF9pZG…"</code></div></div>
    <div class="xs dim">The part of the link after # never leaves the visitor's browser.</div></div></div>`;
  return sheet({ t: "What people see when they open your link", w: "wide", b: plannedScreen(page, "The web page for a card link isn't online yet, so a card is sent as its openhydra: link or its file. This is the page's design, with example values."), f: html`<span class="grow"></span><button class="btn sm pri" data-act="cardPageClose">${S.modal?.back ? "Back" : "Close"}</button>` });
};

// ── actions ──
Object.assign(UI.acts, {
  cardVerify: () => verify(),
  // Typing after a check: the result no longer describes what is in the box.
  cardEdited: (value) => {
    const a = S.ca;
    if (!a.stage || a.stage === "checking" || a.stage === "added" || (pv && cardInput(value) === pv.text)) return false;
    a.stage = ""; a.err = ""; a.more = ""; pv = null;
  },
  cardFile: (_v, _e, el) => { const f = el?.files?.[0]; if (!f) return false; return readCardFile(f); },
  cardAddDone: async () => {
    const a = S.ca; if (!pv || a.busy) return;
    a.busy = true; render();
    try {
      const c = await call("import_card", { input: pv.text });   // the exact text that was checked
      added = { card: c, usable: !c.swarm_public_key || pv.member === true };
      if (c.holder_key) { S.ca.text = ""; pv = { ...pv, text: "" }; }   // the key is kept by the backend now, not in the page
      a.stage = "added";
      toast("Added " + displayModelName(c.model_id) + " via card");
      await loadCards();
      afterChange();
    } catch (e) { failToast("Couldn't add the card", e); }
    a.busy = false;
  },
  // An arrival: add the card, choose its model, open a new chat with it, and say so in one line.
  cardOpenChat: async () => {
    const v = arr.cur; if (!v || arr.busy || !armed()) return false;
    arr.busy = true; render();
    try {
      const c = await call("import_pending_card", { id: v.id });
      finishArrival();
      await loadCards(); afterChange();
      cardNote = { model: c.model_id, holder: c.verdict === "holder" || !!c.holder_key, unreachable: seenNow(c) === false, waiting: !gateway().on };
      S.modal = null;
      if (!cardNote.waiting) run("useModel", c.model_id);
      toast(`Added ${displayModelName(c.model_id)}`);
    } catch (e) { failToast("Couldn't add the card", e); }
    arr.busy = false;
  },
  // An arrival added without a chat ("Add model", "Add anyway"): the dialog says it was added.
  cardArrivalAdd: async () => {
    const v = arr.cur; if (!v || arr.busy || !armed()) return false;
    arr.busy = true; render();
    try {
      const c = await call("import_pending_card", { id: v.id });
      finishArrival();
      added = { card: c, usable: !c.swarm_public_key || !(noteOf(v, "not_member") || noteOf(v, "group_unknown")) };
      S.ca = { ...freshCa(), stage: "added" };
      S.modal = { name: "cardadd" }; addRef = S.modal;
      toast(noteOf(v, "repair_key") ? `The key for ${displayModelName(c.model_id)} is back on this device` : "Added " + displayModelName(c.model_id) + " via card");
      await loadCards(); afterChange();
    } catch (e) { failToast("Couldn't add the card", e); }
    arr.busy = false;
  },
  // "You already have this card": nothing added, just the chat.
  cardHeldChat: () => {
    const c = arr.cur?.card; if (!c) return false;
    finishArrival();
    S.modal = null;
    cardNote = { model: c.model_id, holder: c.verdict === "holder", unreachable: seenNow(c) === false, waiting: !gateway().on };
    if (!cardNote.waiting) run("useModel", c.model_id);
  },
  cardDecline: () => { S.modal = null; S.ca = freshCa(); pv = null; finishArrival(); },
  // Show never closes an open dialog: the card opens once the person has closed it.
  cardArrivalShow: () => { if (!arr.cur) return false; if (busyScreen()) { arr.showWhenFree = true; return; } showArrival(); },
  // Look at the other waiting cards without dealing with this one.
  cardArrivalNext: async () => {
    const v = arr.cur; if (!v) return false;
    let n = null;
    try { n = await call("peek_pending_card", { after: v.id }); } catch { n = null; }
    if (!n || n.id === v.id || arr.cur !== v) return;
    arr.trail = [...arr.trail.slice(0, arr.pos + 1), n.id]; arr.pos += 1;
    arr.cur = n; S.ca = { ...freshCa(), arrival: n.id }; arm();
  },
  cardArrivalPrev: async () => {
    const v = arr.cur; if (!v || arr.pos < 1) return false;
    let p = null;
    try { p = arr.pos - 1 === 0 ? await call("peek_pending_card") : await call("peek_pending_card", { after: arr.trail[arr.pos - 2] }); } catch { p = null; }
    if (!p || arr.cur !== v) return;
    arr.pos -= 1; arr.trail[arr.pos] = p.id;
    arr.cur = p; S.ca = { ...freshCa(), arrival: p.id }; arm();
  },
  cardArrivalDismiss: () => { finishArrival(); },
  cardNoteClose: () => { cardNote = null; },
  cardKeyLater: () => { keyLater = true; },
  // The restart skips the quit question about answers in flight: asked here first when there are some.
  cardRestart: async () => {
    const n = sharing().active || 0;
    if (n > 0 && !(await confirmAsk({ title: "Restart OpenHydra now?", body: `This device is answering ${n === 1 ? "someone" : `${n} people`} right now. Restarting cuts ${n === 1 ? "that answer" : "those answers"} off.`, yes: "Restart now", danger: true }))) return;
    if (restarting) return false;
    restarting = true; render();
    try { await call("restart_app"); }
    catch (e) { errorToast(restartWords(e)); }
    finally { restarting = false; }
  },
  // First run: the website's waiting page, opened by the backend (the page holds no address).
  cardOpenWaiting: () => { call("open_card_waiting_page").catch((e) => failToast("Couldn't open the browser", e)); return false; },
  cardPasteLink: () => { S.ca = freshCa(); pv = null; added = null; S.modal = { name: "cardadd", arg: "paste" }; S._focus = true; },
  cardAddLater: () => { S.ca = freshCa(); pv = null; added = null; go("cards", { cardTab: "received" }); },
  cardChat: (model) => {
    S.ca = freshCa(); pv = null; added = null; S.modal = null;
    const r = run("useModel", model);
    return r === false ? undefined : r;
  },
  cardRemove: async (key) => {
    const c = findCard(key); if (!c) return;
    try {
      await call("remove_imported_card", { libp2pPeerId: c.libp2p_peer_id, modelId: c.model_id });
      if (S.drawer?.name === "cardin") S.drawer = null;
      toast(c.holder_key ? "Removed. The key was deleted from this device." : "Removed the card for " + displayModelName(c.model_id));
      await loadCards();
      afterChange();
    } catch (e) { failToast("Couldn't remove the card", e); }
  },
  cardFallback: async (value, _e, el) => {
    const model = el?.dataset?.model; if (!model) return false;
    try {
      await call("set_card_fallback", { model, choice: value || null });   // "" clears the saved choice
      const next = { ...prefs };
      if (value) next[model] = value; else delete next[model];
      prefs = next;
      const label = (FB_LONG.find(([v]) => v === value) || ["", "saved"])[1];
      toast(displayModelName(model) + ": " + label.toLowerCase());
    } catch (e) {
      failToast("Couldn't save", e);
      invalidate("main"); invalidate("drawer"); invalidate("over");   // put the menu back on the saved choice
    }
  },
  cwModel: (id) => { if (S.cw.model !== id) Object.assign(S.cw, { consent: false, reach: "", group: "", renewHolder: false, replaces: null, includeGuess: false, noSource: false, srcOpen: false, srcText: "", srcMsg: "", srcErr: "" }); S.cw.model = id; },
  // Step 1 → 2 reads how the model is shared now and preselects that choice; nothing changes yet.
  cwNext: async () => {
    const w = S.cw, model = cwModel(); if (!model) return;
    w.model = model;
    if (w.step === 1) {
      await loadSharing();
      try { cwShare = { model, ...(await shareStateOf(model)) }; } catch { cwShare = { model, shared: false, scope: "", swarms: [], uncensoredOk: false }; }
      if (!CW_REACH.includes(w.reach)) w.reach = presetReach(cwShare);
      if (w.reach === "group" && !w.group) UI.acts.cwReach("group");
    } else if (w.step === 2) {
      if ((w.reach === "public" || w.reach === "holder") && !w.consent) { toast("Tick the licence box to continue"); return; }
      if (!w.reach) return;
      staleSource(model);   // read where it came from afresh for step 3
    }
    w.step = Math.min(3, (w.step | 0) + 1);
  },
  cwSrcOpen: () => { S.cw.srcOpen = true; S.cw.srcErr = ""; S.cw.srcMsg = ""; S._focus = true; },
  /** Save a typed source (the backend checks it on huggingface.co, on the public network only). */
  cwSrcSave: async () => {
    const w = S.cw, model = cwModel(); if (!model || w.srcBusy) return;
    const typed = String(w.srcText || "").trim(); if (!typed) return;
    w.srcBusy = true; w.srcErr = ""; w.srcMsg = ""; render();
    try {
      const r = await call("set_model_source", { model, typed });
      w.srcMsg = r?.text || ""; w.srcOpen = false; w.srcText = "";
      staleSource(model);
    } catch (e) { w.srcErr = String(e); }
    finally { w.srcBusy = false; }
  },
  cwSrcRemove: async () => {
    const w = S.cw, model = cwModel(); if (!model) return;
    try { await call("set_model_source", { model, typed: null }); w.srcMsg = ""; staleSource(model); } catch (e) { w.srcErr = String(e); }
  },
  // The file warning: make the card anyway.
  cwAnyway: (model) => { S.cw.anyway = model; return UI.acts.cardCreate(); },
  cwReach: (v) => {
    if (!CW_REACH.includes(v)) return false;
    const w = S.cw; w.reach = v;
    if (v === "group") {
      const owned = ownedGroups(), bound = cwShare?.model === w.model ? cwShare.swarms : [];
      if (!owned.some((g) => g.swarm_public_key === w.group)) w.group = (owned.find((g) => bound.includes(g.swarm_public_key)) || owned[0])?.swarm_public_key || "";
    }
  },
  /**
   * Create: ask about cards already sent (4.3), set who can use the model through Share models'
   * path (its native questions included), then sign the card. A declined question changes nothing.
   */
  cardCreate: async () => {
    const w = S.cw, model = cwModel(); if (!model || w.busy) return;
    // The price typed here becomes what this computer asks for the model; the card then carries it.
    const pin = parseUsdc(w.pin), pout = parseUsdc(w.pout);
    if (pin == null || pout == null) { w.perr = "Type a price as plain decimals, such as 0.10: at most six places after the point, and at most 1,000."; return; }
    w.perr = "";
    if (!CW_REACH.includes(w.reach)) { w.step = 2; return; }
    if ((w.reach === "public" || w.reach === "holder") && !w.consent) { w.step = 2; toast("Tick the licence box first"); return; }
    const pk = w.reach === "group" ? w.group : "";
    if (w.reach === "group" && !ownedGroups().some((g) => g.swarm_public_key === pk)) { w.step = 2; toast("Choose which group this card is for"); return; }
    if (fileWarns(model)) return;   // the note about the model's file is answered first
    w.model = model; w.busy = true; render();
    try {
      const st = { model, ...(await shareStateOf(model)) };
      cwShare = st;
      // Card holders for a model named as uncensored: the app's own explanation first (as for
      // everyone); agreeing comes back here, Cancel returns to this dialog with nothing changed.
      if (w.reach === "holder" && isUncensoredModel(model) && !st.uncensoredOk && w.holderOk !== model) {
        const back = S.modal;
        openHostGate([model], async () => { S.cw.holderOk = model; S.modal = back; await UI.acts.cardCreate(); }, "holder", back);
        return;
      }
      if (changesSharing(w.reach, st, pk)) {
        const [to, swarms] = targetOf(w.reach, st, pk);
        if (!(await warnCardsStop(model, to, swarms))) return;
        let ok;
        // Card holders: the backend asks "Let card holders use <model>?" once per model (and, for a
        // model named as uncensored, its own question); a declined question changes nothing.
        if (!st.shared) ok = await applyShare([model], w.reach === "public" ? "public" : w.reach === "holder" ? "link" : "group", true, w.reach !== "group" && isUncensoredModel(model));
        else if (w.reach === "public" && !st.uncensoredOk) ok = await agreeUncensored([model]);
        else ok = await setModelScope(model, w.reach === "public" ? "global" : w.reach === "holder" ? "holder" : "private", { swarm: pk, agreeUncensored: w.reach === "holder" });
        if (!ok) return;   // declined or failed: sharing as it was, no card made (a failure says so itself)
      }
      if (w.reach === "public" || w.reach === "holder") agreed.add(model);
      const now = ownPriceOf(model) || { in: 0, out: 0 };
      if (now.in !== pin || now.out !== pout) {
        try { await setOwnPrice(model, { in: pin, out: pout }); }
        catch (e) { failToast("Couldn't save the price", e); return; }
      }
      const res = await makeCard(model, pk, { priv: w.reach === "group", holder: w.reach === "holder", ttlSecs: cwDays() * 86400, ...sourceChoice(model) });
      if (res === "ok") { w.step = 4; await cancelReplaced(w, model); return; }
      const j = jobs.get(model); jobs.delete(model);
      if (res === "err") failToast("Couldn't make the card", j?.err);
      else w.step = 2;
    } finally { w.busy = false; }
  },
  cardForModel: (model) => { jobs.delete(model); if (S.cw.model !== model) Object.assign(S.cw, freshCw(), { model }); S.modal = { name: "cardnew" }; S._focus = true; },
  // "Make a new one" for a card made here (review 11 Dec, finding 11): the card maker opens on the
  // same model and the same kind (and group); the licence box is still the user's to tick. A key card
  // that still works keeps working, so the maker says the new one is a new link to send again.
  cardRenew: (key) => {
    const m = made.get(key); if (!m) return false;
    jobs.delete(m.model);
    const reach = isHolder(m) ? "holder" : m.card.swarm_public_key ? "group" : "public";
    const live = isHolder(m) && !["cancelled", "expired"].includes(holderState(m)) && Number(m.card.expires_at) > Date.now();
    Object.assign(S.cw, freshCw(), { model: m.model, reach, group: reach === "group" ? m.card.swarm_public_key : "", renewHolder: live });
    S.modal = { name: "cardnew" }; S._focus = true;
  },
  caSrc: (src) => {
    const a = S.ca;
    if (a.src === src) return false;
    a.src = src;
    // The last check described what was in the other tab: drop it (and its error).
    if (a.stage && a.stage !== "checking") { a.stage = ""; a.err = ""; a.more = ""; pv = null; }
  },
  // The preview remembers the dialog it was opened from: Back, Escape and a click outside return there.
  cardPage: () => { if (hidePlanned()) return false; const back = S.modal && S.modal.name !== "cardpage" ? S.modal : S.modal?.back || null; S.modal = { name: "cardpage", back }; S.pop = null; },
  cardPageClose: () => { closeModal(); },
  // A share target: its own share page in the browser (or the email app), only on this click.
  cardShareTo: async (a) => {
    const i = String(a).indexOf("|"), target = a.slice(0, i), m = made.get(a.slice(i + 1)); if (!m) return;
    const label = (SHARE_TARGETS.find(([k]) => k === target) || [, target])[1];
    if (isHolder(m)) return shareHolder(m, target, label);
    const t = shareTarget(target, shareFacts(m)); if (!t.url) { toast(t.why); return; }
    try {
      if (t.copy) {
        try { await navigator.clipboard.writeText(t.copy); } catch { toast("Couldn't copy the message", { err: true }); return; }
        await call("open_external", { url: t.url });
        toast(`Message copied. Paste it into a ${label} chat.`);
        return;
      }
      await call("open_external", { url: t.url });
      toast(target === "email" ? "Opened your email app with the link filled in." : `Opened ${label} in your browser. Nothing is sent until you send it there.`);
    } catch (e) { failToast(`Couldn't open ${label}`, e); }
  },
  cardDone: () => { S.cw = freshCw(); go("cards", { cardTab: "mine" }); },
  cardRetry: (model) => makeCard(model),
  cardPickGroup: (pk) => { const model = S.modal?.name === "cardshare" ? S.modal.arg : ""; if (model) return makeCard(model, pk); },
  cardCopy: (a) => {
    const i = a.indexOf("|"), what = a.slice(0, i), m = made.get(a.slice(i + 1)); if (!m) return false;
    if (isHolder(m) && what !== "json") {
      return linkNow(m).then((link) => { copyText(what === "web" ? webLinkOf(link, cardLinks.previews ? summaryOf(m)?.summary || null : null) : link); toast("Copied. Anyone you paste it to can use the model."); }, (e) => failToast("Couldn't get the card's link", e));
    }
    copyText(what === "json" ? m.json : what === "web" ? webLinkOf(m.magnet, cardLinks.previews ? summaryOf(m)?.summary || null : null) : m.magnet);
    toast(what === "json" ? "Card JSON copied" : what === "web" ? "Web link copied. People paste it into Add a card in OpenHydra." : "Card copied. Send it to add your model.");
  },
  cardSave: async (model) => {
    const m = made.get(model); if (!m) return;
    try {
      // A holder card's file carries its key: the link from card_link goes with it (written for this account only).
      const path = isHolder(m) ? await call("save_card_file", { model: m.model, card: m.card, link: await linkNow(m) }) : await call("save_card_file", { model: m.model, card: m.card });   // null: the save dialog was cancelled
      if (path) toast("Card saved to " + path, { ms: 5000 });
    } catch (e) { failToast("Couldn't save the card", e); }
  },
  // Taken off the list only: the card itself still works until it expires.
  cardDelete: async (key) => {
    const m = made.get(key); if (!m) return;
    if (isHolder(m) && holderState(m) !== "cancelled" && holderState(m) !== "expired") { toast(HOLDER_ACTIVE); return; }
    try { await call("forget_made_card", { model: m.model, signedAt: m.card.signed_at }); }
    catch (e) { failToast("Couldn't remove it from your list", e); return; }
    await loadMade();
    jobs.delete(m.model);
    if (S.drawer?.name === "card" && S.drawer.arg === key) S.drawer = null;
    toast(isHolder(m) ? "Removed from your list." : "Removed from your list. The card itself still works until it expires.");
  },
  /** The list can't be read: start a new one (the backend asks natively first; Cancel changes nothing). */
  cardsStartNew: async () => {
    try { await call("start_new_made_cards"); }
    catch (e) { failToast("Couldn't start a new list", e); return; }
    await loadMade();
    toast("Started a new list of cards.");
  },
  /** Cancel a holder card: the backend asks natively first; declined, nothing changes. */
  cardCancel: async (key) => {
    const m = made.get(key); if (!m || !isHolder(m)) return;
    let r;
    try { r = await call("cancel_made_card", { model: m.model, id: m.access.card_id }); }
    catch (e) { failToast("Couldn't cancel the card", e); return; }
    if (keyLink?.key === key) keyLink = null;
    if (r && Array.isArray(r.cards)) await loadMade(); else await loadMade();
    toast("Card cancelled. Anyone using it is refused from now on.");
  },
  /**
   * Replace a holder card: a new card first, then the old one cancelled (its own question). The new
   * card needs the licence box ticked; that is remembered only while the app runs, so after a restart
   * the card maker opens on the same model, kind and length, and the old card is cancelled once the
   * new one is made (12 Dec 2026: this used to stop with "Couldn't make the new card: undefined").
   */
  cardReplace: async (key) => {
    const m = made.get(key); if (!m || !isHolder(m)) return;
    const st = await makeCard(m.model, "", { holder: true, ttlSecs: lifeDays(m.card) * 86400 });
    if (st === "consent") {
      jobs.delete(m.model);
      const ttl = String(lifeDays(m.card));
      Object.assign(S.cw, freshCw(), { model: m.model, reach: "holder", ttl: ["7", "30", "90"].includes(ttl) ? ttl : "30", replaces: { model: m.model, id: m.access.card_id } });
      S.modal = { name: "cardnew" }; S.pop = null; S._focus = true;
      return;
    }
    if (st !== "ok") { const j = jobs.get(m.model); jobs.delete(m.model); failToast("Couldn't make the new card", j?.err || "Try again from Make a new one."); return; }
    try { await call("cancel_made_card", { model: m.model, id: m.access.card_id }); }
    catch (e) { failToast("The new card was made, but the old one wasn't cancelled", e); }
    await loadMade();
    S.modal = { name: "cardshare", arg: m.model }; S.pop = null;
  },
});

const HOLDER_ACTIVE = "This card works as a key and is still active. Cancel it first.";
// A holder card's link goes nowhere but the clipboard: the message is copied, then the service's own
// page opens without it (a web address would carry the key to that service). X and Reddit ask first.
const HOLDER_HOME = { whatsapp: "https://web.whatsapp.com/", telegram: "https://web.telegram.org/", x: "https://x.com/compose/post", reddit: "https://www.reddit.com/submit", discord: "https://discord.com/channels/@me", slack: "https://app.slack.com/client" };
async function shareHolder(m, target, label) {
  const name = displayModelName(m.model);
  if (target === "x" || target === "reddit") {
    const ok = await confirmAsk({ title: "Post a key publicly?", body: `Everyone who sees the post will be able to use ${name} on this device. You can cancel the card later.`, yes: "Post anyway", no: "Cancel", danger: true });
    if (!ok) return;
  }
  let link;
  try { link = await linkNow(m); } catch (e) { failToast("Couldn't get the card's link", e); return; }
  const facts = shareFacts(m, link), msg = shareText(facts.name, facts.group, { holder: true }) + "\n\n" + facts.link;
  try { await navigator.clipboard.writeText(msg); } catch { toast("Couldn't copy the message", { err: true }); return; }
  const url = target === "email" ? `mailto:?subject=${encodeURIComponent(`A card for ${facts.name} on OpenHydra`)}` : HOLDER_HOME[target];
  if (!url) return;
  try { await call("open_external", { url }); } catch (e) { failToast(`Couldn't open ${label}`, e); return; }
  toast(target === "email" ? "Message copied. Paste it into your email." : `Message copied. Paste it into ${label}.`);
}

// ── registration ──
(UI.badges ||= {}).cards = () => cards.length;
UI.cmd.push(["ticket", "See the cards you added", "go", "cards|cardTab=received"]);
/** Key cards made here that still work, and key cards added here (Wallet › Payment channels' line). */
UI.keyCards = () => ({
  made: madeRaw.filter((c) => c?.kind === "holder" && c.card && !["cancelled", "expired"].includes(c.access?.state || "") && Number(c.card.expires_at) > Date.now()).length,
  added: cards.filter((c) => c.holder_key).length,
});
(UI.boot ||= []).push(loadCards, wireCardDeepLinks);
if (typeof document !== "undefined" && document.addEventListener) wireDrop();
