// Network: whether this computer can reach the network, and how. A plain summary for everyone;
// with "Show advanced details" on, the health figures, the peers table, the directory records, the
// logs and the connection check.
//
// Everything is read from the node's status (snap.network), the saved settings and the two log
// rings in get_state. The status is the sharing side's while this computer shares, otherwise the
// chat side's (status_snapshot reads the provider first). Where a computer is comes from a list
// bundled with the app (DB-IP's free country list), searched on this computer for the addresses
// it already sees; a computer reached only through a relay has no address to place, so it is shown
// at its relay (the status's `relayed_via`), never at a place of its own. "You" is placed by this
// computer's confirmed public address, else by the address the servers it is connected to say they
// see it at (`observed_addr`: for the map only, never shown or used as an address). OpenHydra's own
// servers (`openhydra_servers`) and the bootstrap servers in Settings are infrastructure: never
// peers, and drawn in a colour and shape of their own. Only this computer's own connections are
// known, so the lines on the map are a star around "you", not the network's shape.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { state, snap, engines, deviceName, infraPeerIds } from "../state.js";
import { repByLibp2p } from "../econ.js";
import { netModels, displayModelName, publicName } from "../models.js";
import { kindOf } from "./chats.js";
import { rttSamples, mean } from "../telemetry.js";
import { S, UI, defaults, render, toast, failToast, confirmAsk } from "./core.js";
import { ic, pill, tabs, empty, chkAct, plural, tabItems, more, moreLine, moreP, moreNote } from "./kit.js";
import { net, gateway, privateDeployment, refreshState, refreshStatus, boot, ownPeerIds, exportLogsFlow, LOGS_HOLD, cantReachWords } from "./live.js";
import { LAND_PATH, W as MAP_W, H as MAP_H, project } from "./worldmap.js";

// The tabs, [id, label, planned?]: the tab row and the sidebar's sub-items both use this list.
export const NET_TABS = [["health", "Health"], ["peers", "Peers"], ["dir", "Directory"], ["logs", "Logs"], ["doctor", "Check"]];
UI.sideTabs.network = { key: "netTab", tabs: NET_TABS, when: () => S.adv };
defaults({ netTab: "health", pf: "all", peerq: "", peerLimit: 10, logSrc: "all", logq: "", logWarn: false, doc: { stage: "", n: 0 }, peerGroups: null, mapAbout: false, netListen: false });

// Clicks in flight (each button is disabled until its command answers).
const busy = { announce: false, refresh: false, exportLogs: false, verbose: false, peer: false };

// ── where computers are ──
// ip → { country, continent, city?, region?, lat?, lon? }, for the addresses asked about so far;
// asked again when new ones show, and all over again when the city list arrives or is switched off
// (`city` is its state: ready | fetching | waiting | failed | off).
const geo = { places: {}, month: "", asked: new Set(), loading: false, city: { state: "" }, at: 0 };
const CONTINENT = { AF: "Africa", AN: "Antarctica", AS: "Asia", EU: "Europe", NA: "N. America", OC: "Oceania", SA: "S. America" };
let regionNames = null;
function countryName(cc) {
  if (cc === "EU") return "Europe";
  if (cc === "AP") return "Asia-Pacific";
  try { regionNames ||= new Intl.DisplayNames(["en"], { type: "region" }); return regionNames.of(cc) || cc; } catch { return cc; }
}
const ipOf = (addr) => (/^\/ip[46]\/([^/]+)/.exec(addr) || [])[1] || "";
// Addresses no map can place: this computer's own (loopback) and a local network's (private ranges).
const isLoopback = (ip) => /^127\./.test(ip) || ip === "::1";
const isLocalNet = (ip) => /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|169\.254\.)/.test(ip) || /^(f[cd][0-9a-f]{2}|fe[89ab][0-9a-f]):/i.test(ip);
/** The peer ids of this app's own two sides (sharing and chat). */
const ownIds = () => new Set([state?.provider?.status?.peer_id, state?.gateway?.status?.peer_id].filter(Boolean));
/** The addresses a server can be placed by: what it is connected on, then the addresses it is listed or known under. */
function serverIps(r, p) {
  const out = [...(p?.direct_ips || [])];
  const lit = (h) => (/^[\d.]+$/.test(h) || h.includes(":") ? h : "");
  for (const h of r?.hosts || []) { const ip = lit(h); if (ip) out.push(ip); }
  for (const a of p?.addrs || []) { const ip = a.includes("/p2p-circuit") ? "" : ipOf(a); if (ip) out.push(ip); }
  return [...new Set(out)];
}
function ensurePlaces(f) {
  const want = [];
  for (const p of f.all) for (const ip of p.direct_ips || []) if (!geo.asked.has(ip)) want.push(ip);
  // Servers: the status may list no connected address for a bootstrap (the node counts a link to
  // one of OpenHydra's relays as relayed), so their listed addresses are asked about too.
  for (const r of servers(f)) for (const ip of serverIps(r, f.byId.get(r.id))) if (!geo.asked.has(ip)) want.push(ip);
  for (const a of f.n?.external_addrs || []) { const ip = a.includes("/p2p-circuit") ? "" : ipOf(a); if (ip && !geo.asked.has(ip)) want.push(ip); }
  // Where others see this computer: asked about on this computer like the rest, for the map only.
  const seen = observedIp(f.n);
  if (seen && !geo.asked.has(seen)) want.push(seen);
  // While the city list is on its way, look again every half minute (with nothing new to ask
  // about, the question is only "is it here yet").
  const recheck = (geo.city.state === "fetching" || geo.city.state === "waiting" || geo.city.state === "") && Date.now() - geo.at > 30000;
  if ((!want.length && !recheck) || geo.loading) return;
  geo.loading = true; geo.at = Date.now();
  for (const ip of want) geo.asked.add(ip);
  call("ip_places", { ips: [...new Set(want)] }).then((r) => {
    Object.assign(geo.places, r?.places || {}); geo.month = r?.data_month || geo.month;
    const before = geo.city.state, now = r?.city || { state: "" };
    geo.city = now;
    // The city list came (or went): what was learned at country level is asked again.
    if (before && before !== now.state && (before === "ready" || now.state === "ready")) { geo.asked.clear(); geo.places = {}; geo.at = 0; }
  }, () => { /* no regions this time */ }).then(() => { geo.loading = false; render(); });
}
/**
 * Where a computer this app is connected to is, by the same place lookup the Network screen uses
 * (its connected addresses only; nothing else is asked): `{ words }` when the list places it,
 * `{ why: "relay" }` (reached through a relay: no address is seen), `{ why: "gone" }` (not connected
 * now) or `{ why: "unknown" }` (not placed, or still being asked about).
 */
export function peerRegion(peerId) {
  const p = (snap?.network?.peers || []).find((x) => x.peer_id === peerId);
  if (!p) return { why: "gone" };
  const ips = (p.direct_ips || []).filter((ip) => !isLoopback(ip) && !isLocalNet(ip));
  if (!ips.length) return { why: (p.direct_ips || []).length ? "unknown" : "relay" };
  const pl = placeOfIps(ips);
  if (pl) return { words: placeWords(pl) };
  const want = ips.filter((ip) => !geo.asked.has(ip));
  if (want.length && !geo.loading) {
    geo.loading = true;
    for (const ip of want) geo.asked.add(ip);
    call("ip_places", { ips: want }).then((r) => { Object.assign(geo.places, r?.places || {}); }, () => { /* not placed this time */ }).then(() => { geo.loading = false; render(); });
  }
  return { why: "unknown" };
}
/** Forget what was learned about places (tests; and so a new list is asked about at once). */
export function forgetPlaces() { geo.places = {}; geo.asked.clear(); geo.city = { state: "" }; geo.at = 0; geo.loading = false; }
/** "Navi Mumbai, India", or the country alone when the city isn't known. */
const placeWords = (pl) => (pl.city ? `${pl.city}, ${countryName(pl.country)}` : countryName(pl.country));
/** Where a peer (a row of the status) is: { country, continent } from the first of its addresses the list places. */
const placeOfIps = (ips) => { for (const ip of ips || []) if (geo.places[ip]) return geo.places[ip]; return null; };
const placeOfPeer = (p) => placeOfIps(p?.direct_ips);
/**
 * Why a connected computer is or isn't on the map: placed (the list knows its address), self (this
 * app's own other side, or a loopback address), lan (a private address on the local network), relay
 * (reached only through a relay: no address is seen), or unlisted (a public address the list doesn't place).
 */
function whereKind(p, ips = p?.direct_ips || []) {
  if (p && ownIds().has(p.peer_id)) return "self";
  if (placeOfIps(ips)) return "placed";
  if (!ips.length) return "relay";
  if (ips.every(isLoopback)) return "self";
  if (ips.every((ip) => isLoopback(ip) || isLocalNet(ip))) return "lan";
  return "unlisted";
}
/** The relay a computer reached only through a relay comes through, and where that relay is: { id, place } (place null when not known), or null. */
function relayOf(p, f) {
  const ids = Array.isArray(p?.relayed_via) ? p.relayed_via : [];
  if (!ids.length) return null;
  for (const id of ids) { const pl = relayPlace(id, f); if (pl) return { id, place: pl }; }
  return { id: ids[0], place: null };
}
/** Where a relay is: a server's place (its connected or listed addresses), or a computer's that relays. */
function relayPlace(id, f) {
  const row = (f?.byId || new Map()).get(id) || (snap?.network?.peers || []).find((x) => x.peer_id === id);
  const listed = f ? servers(f).find((r) => r.id === id) : null;
  return placeOfIps(serverIps(listed, row));
}
function regionCell(p, ips = p?.direct_ips || [], f = null) {
  const place = placeOfIps(ips);
  if (place) return html`<span title="${`About: ${[place.region, CONTINENT[place.continent] || "region unknown"].filter(Boolean).join(", ")}, from ${place.city ? "the city list on this device" : "this device's bundled country list"}`}">${placeWords(place)}</span>`;
  const kind = whereKind(p, ips);
  if (kind === "self") return html`<span title="This same device (the app's other side, or its own loopback address): it has no place on a map">This device</span>`;
  if (kind === "lan") return html`<span title="${`A private address on your local network (${ips[0]}): it has no place on a map`}">Local network</span>`;
  if (kind === "relay") {
    // Never a place of its own: the relay's region, said as the relay's.
    const via = relayOf(p, f);
    if (via?.place) return html`<span title="${`Reached through the relay ${shortId(via.id)}, which is about in ${placeWords(via.place)}. This peer's own address isn't visible, so where it is isn't known.`}">Through a relay in ${placeWords(via.place)}</span>`;
    return html`<span class="dim" title="${via ? `Reached through the relay ${shortId(via.id)}, whose place isn't known; this peer's own address isn't visible` : "Reached through a relay, so its address isn't visible to this device"}">${via ? "Through a relay" : "—"}</span>`;
  }
  return html`<span class="dim" title="The bundled list doesn't place this address">—</span>`;
}
const rttCell = (p) => (p?.rtt_ms != null ? html`<span title="The last ping's round trip">${p.rtt_ms} ms</span>` : html`<span class="dim" title="No ping has answered yet">—</span>`);
const DBIP = html`<button class="lnk" data-act="netCredit" title="Opens db-ip.com">IP geolocation by DB-IP</button>`;

// The computers this user blocked (peer ids), kept by the backend across restarts.
let blocked = [];
/** The computers blocked here (peer ids), for Settings › Trust and safety and an answer's details. */
export const blockedPeers = () => blocked;
(UI.boot ||= []).push(async () => { try { blocked = (await call("blocked_peers")) || []; } catch { blocked = []; } });
let pendingVerbose = null;   // the "Detailed" box keeps its new value until the save lands

// The chat side's clock reading (clock_skew asks the gateway); re-read while the screen is open.
const skew = { v: null, at: 0, loading: false };
function ensureSkew() {
  if (skew.loading || Date.now() - skew.at < 10000) return;
  skew.loading = true;
  call("clock_skew").then((v) => { skew.v = v || null; }, () => { skew.v = null; })
    .then(() => { skew.at = Date.now(); skew.loading = false; render(); });
}

// ── facts from the status ──
const shortId = (p) => (p && p.length > 14 ? `${p.slice(0, 4)}…${p.slice(-6)}` : p || "—");
const CIRCUIT = /\/p2p\/([^/]+)\/p2p-circuit/;
const P2P = /\/p2p\/([^/]+)/;
const hostOf = (addr) => (/^\/(?:dns4|dns6|dnsaddr|dns|ip4|ip6)\/([^/]+)/.exec(addr) || [])[1] || "";
const secs = (s) => (s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${Math.round(s / 3600)} h`);
/** A multiaddr that may wrap only between its parts: "/ip4/127.0.0.1" | "/udp/4111/quic-v1" | "/p2p/…" (each kind with its value). */
const BREAK_BEFORE = new Set(["ip4", "ip6", "dns", "dns4", "dns6", "dnsaddr", "tcp", "udp", "p2p", "p2p-circuit", "ws", "wss", "tls", "webrtc-direct", "certhash"]);
export const wrapAddr = (a) => html`${String(a).split(/(?=\/)/).map((seg, i) => html`${i && BREAK_BEFORE.has(seg.slice(1)) ? html`<wbr>` : ""}${seg}`)}`;
/** A host (an IPv6 address may wrap after its colons). */
const wrapHost = (h) => html`${String(h).split(/(?<=:)/).map((seg, i) => html`${i ? html`<wbr>` : ""}${seg}`)}`;

function facts() {
  const n = snap?.network || null;
  const all = n?.peers || [];
  const infra = infraPeerIds(), own = ownPeerIds();
  // Bootstraps and relay hops aren't peers, and nor are this app's own two helpers (sharing and chat).
  const peers = all.filter((p) => !infra.has(p.peer_id) && !own.has(p.peer_id));
  const relayed = peers.filter((p) => p.path === "relay").length;
  const connected = new Set(all.map((p) => p.peer_id));
  const held = new Set();                                        // relays holding a place for this computer
  for (const a of n?.relay_reservations || []) { const m = CIRCUIT.exec(a); if (m) held.add(m[1]); }
  // Every bootstrap the node is configured with; from Settings when the status doesn't say.
  let boots = n?.bootstrap_ids || [];
  if (!boots.length) boots = [...new Set((state?.settings?.bootstraps || []).map((a) => (P2P.exec(a) || [])[1]).filter(Boolean))];
  // How many are set at all (the built-in ones have no address in Settings, only a count).
  const bootsSet = (state?.settings?.bootstraps || []).filter((a) => String(a).trim()).length + (privateDeployment() ? 0 : state?.builtin_bootstraps || 0);
  const sharingOn = !!state?.provider?.status?.running;
  const anyOn = sharingOn || !!state?.gateway?.status?.running;
  // How others reach this computer: public | relay | private | unknown | off (no status).
  // `unreachable`: the address test's dial-back failed (helpers before 20 Dec 2026 called it `symmetric`).
  const reach = !n ? "off" : n.nat?.is_public ? "public" : held.size ? "relay" : n.autonat_private || ["unreachable", "symmetric"].includes(n.nat?.nat_type) ? "private" : "unknown";
  const byId = new Map(all.map((p) => [p.peer_id, p]));
  return { n, all, byId, peers, relayed, direct: peers.length - relayed, connected, held, boots, bootsUp: boots.filter((b) => connected.has(b)), bootsSet, sharingOn, anyOn, reach, idle: !!n?.on_demand?.idle };
}

// ── the summary everyone sees ──
const HERO_OK = "width:52px;height:52px;border-radius:15px;display:flex;align-items:center;justify-content:center;background:var(--ok-soft);color:var(--ok)";
const HERO_WARN = "width:52px;height:52px;border-radius:15px;display:flex;align-items:center;justify-content:center;background:var(--warn-soft);color:var(--warn)";
function netHero(f) {
  const st = f.idle ? "idle" : state && !f.anyOn ? "stopped" : net().state;
  const ok = st === "online";
  const title = { online: "Everything is working", idle: "Resting: nothing is wrong", stopped: "Not on the network yet", starting: "Starting…", connecting: "Connecting…" }[st] || "Can't reach the network";
  const sub = ok ? (f.peers.length ? `Connected to ${plural(f.peers.length, "peer")}. ${f.direct} directly, ${f.relayed} through a relay.` : "Connected to the network. No peers are connected to this device right now.")
    : st === "idle" ? "This device only chats and hasn't used the network for 3 minutes, so it closed its connections. Your next question reconnects."
    : st === "stopped" ? "Nothing is running yet. The app joins the network when you chat or share."
    : st === "starting" ? "Reading this device's status."
    : st === "connecting" ? "Looking for the network. This usually takes a few seconds."
    : `${cantReachWords()} Then run a check.`;
  return html`<div class="panel pad row wide"><span style="${ok || st === "idle" ? HERO_OK : HERO_WARN}">${ic(ok ? "check" : st === "idle" ? "moon" : "wifi", "lg")}</span><div class="grow"><div style="font-family:var(--display);font-size:20px;font-weight:650">${title}</div><div class="sub">${sub}</div></div><button class="btn pri sm" data-act="doctor" ${S.doc.stage === "run" ? html`disabled` : ""}>Run a check</button></div>`;
}
function netPlain(f) {
  const ok = net().state === "online";
  const rtt = mean(rttSamples);
  const reach = { public: "Directly", relay: "Through a relay: slower, still private", private: f.sharingOn ? "Not yet: no relay holds a place for this device" : "Not from outside. That only matters when you share", unknown: "Not known yet: the network is still testing", off: "Not known yet" }[f.reach];
  const cards = [
    ["globe", "You can reach others", ok ? "Yes" : f.idle ? "Resting. Your next question reconnects" : "No"],
    ["share", "Others can reach you", reach],
    ["bolt", "Speed of your link", rtt == null ? "Not measured yet. It shows after a chat with a model on the network" : `${Math.round(rtt)} ms round trip in your recent chats`],
  ];
  return html`<div class="g3">${cards.map((r) => html`<div class="panel pad col tight">${ic(r[0])}<b>${r[1]}</b><span class="sm sub">${r[2]}</span></div>`)}</div>
 ${S.doc.stage ? doctorPanel() : ""}${moreP("network.plain-note", html`Peers, the directory and logs appear here when advanced details are on. <button class="lnk" data-act="toggleAdv">Show advanced details</button>`, "A device that only chats goes quiet after 3 minutes without use: no peers connected is then normal, and your next question reconnects.", { cls: "sm sub", name: "a device that only chats" })}`;
}

// ── the connection check ──
// Six tests: one asks the local API, one opens a connection to the internet, three read the
// status, and the last sends one short question to a model another peer shares (see testCandidates).
/** The internet test's line, from the backend's answer. */
function internetLine(r) {
  if (!r) return { s: "warn", t: "Internet: not tested", d: "The app couldn't run the test." };
  if (!r.tested) return { s: "warn", t: "Internet: not tested", d: r.detail };
  return r.ok ? { s: "ok", t: "The internet is reachable", d: r.detail } : { s: "bad", t: "The internet isn't reachable", d: r.detail };
}
// ── the test question ──
// It goes to a text model that another peer shares now, never to one of this device's own (an answer
// from here proves nothing about the network), and never to a priced peer while payment channels are
// on. A model is named, not `openhydra/auto`: `auto` keeps a device that owns or is in a private group
// inside that group, so it chose this device's own group model, whose only peer was this device
// (live report, 19 Dec 2026). Up to TEST_TRIES models, a try's wait capped, none started after the
// budget. A private group's model only when no public one is listed.
export const TEST_TRIES = 3, TEST_TRY_MS = 30000, TEST_BUDGET_MS = 60000, TEST_TOKENS = 8;
const TEST_KINDS = new Set(["chat", "code"]);
/** Billions of parameters a model's name gives ("llama3.2:1b" → 1, "qwen2.5:0.5b" → 0.5), or null. */
export function sizeFromName(id) {
  const name = String(id || "").split(/[/\\]/).pop().replace(/:/g, "-");
  const m = /(?:^|[^a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z0-9])/i.exec(name);
  return m ? Number(m[1]) : null;
}
// A name that gives no size sorts after the small ones (4B and under) and before the larger ones.
const UNSIZED = 4.5;
/** How this device shares engine model `m`: "global", "private", "device"… (the Share screen's reading). */
function scopeHere(m) {
  const p = boot.policy;
  return (p?.scopes || {})[m] ?? (p?.default_scope === "holder" ? "device" : p?.default_scope || "global");
}
/**
 * What the test question may be sent to, best first. `prices`: the gateway's price list (null when
 * not read); `channels`: whether payment channels are (or may be) on. Returns
 * `{ list: [{ model, avoid, priv }], why }`: `list` public candidates, else private group ones (`priv`);
 * `why` says why it is empty: "own" (no other peer shares a model; this device's own are listed),
 * "priced" (every one is priced while channels are on), "none".
 */
export function testCandidates({ prices = null, channels = false } = {}) {
  const listed = new Set(netModels());
  const own = ownPeerIds();
  const me = state?.provider?.status?.peer_id || "";
  // This device's own models, by engine and network name, and whether each is shared with everyone.
  const mine = new Map();
  for (const e of engines) for (const m of e.models || []) { const g = scopeHere(m) === "global"; mine.set(m, g); mine.set(publicName(m), g || !!mine.get(publicName(m))); }
  // A private card pins its model to its group: such a name is never a public candidate.
  const cards = snap?.card_providers || [];
  const privCard = new Set(cards.filter((c) => c.private).map((c) => c.model_id));
  // Other peers announcing each model now.
  const by = new Map();
  for (const p of snap?.network?.known_providers || []) {
    if (!p?.model_id || own.has(p.libp2p_peer_id) || (me && p.libp2p_peer_id === me)) continue;
    const s = by.get(p.model_id) || new Set(); s.add(p.libp2p_peer_id); by.set(p.model_id, s);
  }
  const offers = (m) => { const e = prices?.models && Object.prototype.hasOwnProperty.call(prices.models, m) ? prices.models[m] : null; return (e?.offers || []).filter((o) => o && (Number(o.input_micros) || Number(o.output_micros))); };
  const out = [];
  let pricedOut = 0;
  for (const [model, peers] of by) {
    if (!listed.has(model) || !TEST_KINDS.has(kindOf(model)) || privCard.has(model)) continue;
    const isMine = mine.has(model);
    // This device's model that it shares only privately (or keeps here) is routed to its group.
    if (isMine && !mine.get(model)) continue;
    const priced = new Set(offers(model).map((o) => o.provider));
    const avoid = me ? [me] : [];
    if (channels && priced.size) {
      // Leave the priced peers out; none free left (or too many to name): not a candidate.
      const free = [...peers].filter((p) => !priced.has(p));
      if (!free.length || avoid.length + priced.size > 8) { pricedOut++; continue; }
      avoid.push(...priced);
    }
    out.push({ model, avoid, priv: false, mine: isMine, priced: !!priced.size, size: sizeFromName(model) ?? UNSIZED, peers: peers.size });
  }
  // Models no device here serves first, then free ones, smaller, served by more peers, by name.
  out.sort((a, b) => (a.mine - b.mine) || (a.priced - b.priced) || (a.size - b.size) || (b.peers - a.peers) || a.model.localeCompare(b.model));
  if (out.length) return { list: out, why: "" };
  // No public candidate: a private group's model whose peer is another device.
  const priv = [...new Set(cards.filter((c) => c.private && c.libp2p_peer_id !== me && !own.has(c.libp2p_peer_id) && listed.has(c.model_id) && TEST_KINDS.has(kindOf(c.model_id))).map((c) => c.model_id))]
    .sort((a, b) => ((sizeFromName(a) ?? UNSIZED) - (sizeFromName(b) ?? UNSIZED)) || a.localeCompare(b))
    .map((model) => ({ model, avoid: me ? [me] : [], priv: true }));
  if (priv.length) return { list: priv, why: "" };
  return { list: [], why: pricedOut ? "priced" : !by.size ? "own" : "none" };
}
/** One try: the answer, or throws; a try that takes longer than `ms` is given up on (its late answer is ignored). */
function askOnce(c, ms) {
  let timer;
  const late = new Promise((_, no) => { timer = setTimeout(() => no(new Error(`no answer within ${Math.round(ms / 1000)} s`)), ms); });
  const ask = call("chat_completion", { model: c.model, messages: [{ role: "user", content: "Reply with the single word: ok" }], maxTokens: TEST_TOKENS, temperature: 0, ...(c.avoid.length ? { avoid: c.avoid } : {}) });
  return Promise.race([ask, late]).finally(() => clearTimeout(timer));
}
const why = (e) => String(e?.message || e).replace(/^gateway \d{3} [a-z_]+: /, "").slice(0, 200);
/** Ask the candidates in order until one answers: { ok, model, route, secs, tried: [{ model, why }], priv } or { ok: false, tried, priv }. */
export async function askTestQuestion(list, { tries = TEST_TRIES, tryMs = TEST_TRY_MS, budgetMs = TEST_BUDGET_MS, onTry = () => {} } = {}) {
  const began = Date.now(), tried = [];
  for (const c of list.slice(0, tries)) {
    if (tried.length && Date.now() - began >= budgetMs) break;
    onTry(c, tried.length);
    const started = Date.now();
    try {
      const r = await askOnce(c, Math.min(tryMs, Math.max(1000, budgetMs - (Date.now() - began))));
      const route = r?.openhydra?.route || "", on = r?.openhydra?.served_on || "";
      // Answered here after all (an older gateway, or no other peer left): it doesn't test the network.
      if (route === "this_computer" || on === "this_machine") { tried.push({ model: c.model, why: "it was answered on this device, which doesn't test the network" }); continue; }
      return { ok: true, model: r?.model || c.model, route, secs: Math.max(0.1, Math.round((Date.now() - started) / 100) / 10), tried, priv: c.priv };
    } catch (e) { tried.push({ model: c.model, why: why(e) }); }
  }
  return { ok: false, tried, priv: list[0]?.priv || false };
}
const routeWords = (r) => (r === "direct" ? "on a peer connected directly" : r === "relayed" || r === "relay" ? "on a peer reached through a relay" : "on another peer");
const triedWords = (tried) => tried.map((t) => `${displayModelName(t.model)} (${t.why})`).join("; ");
/** The test question's line: what askTestQuestion found, or { skipped } when it wasn't sent, with why. */
function questionLine(q) {
  if (!q || q.skipped) return { s: "warn", t: "A test question: not sent", d: q?.skipped || "The app couldn't send it." };
  if (q.ok) {
    const before = q.tried?.length ? ` First tried: ${triedWords(q.tried)}.` : "";
    const priv = q.priv ? "Only a private group's model was available, so the question went to that group. " : "";
    return { s: "ok", t: `A test question was answered in ${q.secs} s`, d: `${priv}By ${displayModelName(q.model)}, ${routeWords(q.route)}.${before}` };
  }
  // A private group's peer that didn't answer says nothing about this device's network.
  if (q.priv) return { s: "warn", t: "A test question: only a private model was available, and it wasn't answered", d: `No public model is listed. ${triedWords(q.tried)}` };
  return { s: "bad", t: "A test question wasn't answered", d: `Tried ${plural(q.tried.length, "model")} that other peers share: ${triedWords(q.tried)}` };
}
/** Why no test question was sent when there was nobody suitable to ask. */
const NO_CANDIDATE = {
  own: "No other peer is sharing a model right now. The models listed are this device's own, and an answer from this device wouldn't test the network. Run the check again in a minute.",
  priced: "Payment channels are on, and every text model other peers share right now is priced. This check never pays, so it asked none. Run it again when a peer shares a free one.",
  none: "No other peer is sharing a text model right now, so there is nobody to ask. Run the check again in a minute.",
};
/** The local API's line. When another program holds a port it needs, the app's own sentence says so
 *  (live run 11 Dec: the gateway restarted in a loop with nothing on screen saying why). */
export function apiCheckLine(apiOk, g) {
  const api = `127.0.0.1:${g.port}`;
  if (apiOk) return { s: "ok", t: `Local API answers on ${api}` };
  return { s: "bad", t: `Local API does not answer on ${api}`, d: g.blocked || "It starts with your first chat. To start it now, click the API address in the status bar." };
}
function checks(apiOk, f, internet) {
  const out = [], g = gateway(), n = f.n;
  out.push(apiCheckLine(apiOk, g));
  out.push(internetLine(internet));
  if (!n) {
    const d = "This device isn't on the network yet. It joins when you chat or share.";
    out.push({ s: "warn", t: "Bootstrap servers: not tested", d }, { s: "warn", t: "Others can connect to this device: not tested", d }, { s: "warn", t: "Models on the network: not tested", d });
    return out;
  }
  const up = f.bootsUp.length, of = f.boots.length, avoided = (n.avoided_bootstraps || []).length;
  out.push(!of && f.bootsSet ? { s: "warn", t: `Bootstrap servers: ${f.bootsSet} set, not tested`, d: "The status doesn't name them, so this test can't tell which are connected." }
    : !of ? { s: "warn", t: "No bootstrap servers are set", d: "Only peers on your local network can be found. Bootstrap servers are added under Settings, Network." }
    : up ? { s: "ok", t: `Bootstrap servers: connected to ${up} of ${of}`, d: of > 1 && up < of ? "This device holds the nearest one. The others are fallbacks." : "" }
    : f.idle ? { s: "ok", t: "Bootstrap servers: resting", d: "This device closed its connections after 3 minutes without use. Your next question reconnects." }
    : { s: "bad", t: `Bootstrap servers: none of ${of} is connected`, d: `${avoided ? `${avoided} passed over for now (full, or no answer). ` : ""}${cantReachWords()}` });
  out.push(f.reach === "public" ? { s: "ok", t: "Others can connect to this device" }
    : f.reach === "relay" ? { s: "warn", t: "Others can connect to this device through a relay", d: "Your router blocks incoming connections, so a relay is used. Turning on UPnP or IPv6 pinholes on the router would allow direct connections." }
    : f.reach === "unknown" ? { s: "warn", t: "Others can connect to this device: not known yet", d: "The network hasn't finished testing this device's address. Run the check again in a minute." }
    : f.sharingOn ? { s: "bad", t: "Others can't connect to this device", d: "Your router blocks incoming connections and no relay holds a place for this device yet." }
    : { s: "ok", t: "Others can't connect to this device from outside", d: "That only matters when you share, and this device isn't sharing." });
  const models = netModels().length;
  out.push(models ? { s: "ok", t: `${plural(models, "model")} listed for you to use` }
    : { s: "warn", t: "No models are listed yet", d: "The list fills in within a minute of connecting." });
  return out;
}
const TONE = { ok: "color:var(--ok)", warn: "color:var(--warn)", bad: "color:var(--bad)" };
const clock = (ms) => { const d = new Date(ms), p = (v) => String(v).padStart(2, "0"); return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`; };
function report(d) {
  const lines = (d.res || []).map((r) => `[${r.s}] ${r.t}${r.d ? ` (${r.d})` : ""}`);
  return [`OpenHydra connection check${boot.version ? " · v" + boot.version : ""} · ${new Date(d.at || Date.now()).toISOString()}`, ...lines].join("\n");
}
function doctorPanel() {
  const d = S.doc, res = d.res || [];
  const row = (r) => html`<div class="row nw top"><span style="${TONE[r.s] || TONE.warn}">${ic(r.s === "ok" ? "check" : r.s === "bad" ? "x" : "warn")}</span><div><span>${r.t}</span>${r.d ? html`<div class="sm sub">${r.d}</div>` : ""}</div></div>`;
  return html`<div class="panel"><div class="phd"><h3 class="grow">Connection check</h3>${d.stage === "run" ? html`<span class="spin"></span>` : html`<span class="sm sub">${d.at ? "Checked at " + clock(d.at) : ""}</span><button class="btn sm gh" data-act="copy" data-arg="${report(d)}">${ic("copy")}Copy report</button><button class="btn sm out" data-act="doctor">Run again</button>`}</div><div class="col tight" style="padding:12px 16px">${d.stage === "run"
    ? html`<div class="row nw dim"><span class="spin"></span>${d.step || "Asking the local API and reading the network status…"}</div>`
    : res.map(row)}</div>${d.stage === "run" ? "" : html`<div class="listnote">${moreNote("network.check-note", "The internet test opens one connection to openhydra.co and sends nothing. The last test sends one short question, with an answer of at most 8 tokens, to a text model another peer shares: never to this device's own models, and never to a priced peer while payment channels are on. If that model doesn't answer, the next is tried, up to 3 models and about a minute in all. A private group's model is asked only when no public one is listed. The question isn't saved to your chats, and its answer counts a few credits, as any chat does.", { label: "About this check", name: "the connection check" })}</div>`}</div>`;
}

// ── health ──
const r1 = (v) => Math.round(v * 10) / 10;
// Where each continent's mark sits on the map when only countries are known: a point inside it.
const CONTINENT_AT = { NA: [40, -100], SA: [-15, -60], EU: [50, 12], AF: [5, 20], AS: [35, 100], OC: [-25, 135] };
// The dotted world, drawn once: it never changes.
// The land: small dots that draw the continents' shapes, as one path (see worldmap.js).
const LAND_MARKUP = html`<path class="nm-land" d="${LAND_PATH}"/>`;
/** What the map's foot says about the city list. */
function cityListLine() {
  const c = geo.city || {};
  if (c.state === "ready") return `To the city, from the ${c.month || "latest"} list.`;
  if (c.state === "fetching") return "Fetching the city list from db-ip.com (about 59 MB); countries only until it is here.";
  if (c.state === "waiting") return "The city list is fetched shortly after the app starts; countries only until then.";
  if (c.state === "failed") return `The city list couldn't be fetched${c.problem ? ` (${c.problem})` : ""}; it is tried again later. Countries only for now.`;
  return privateDeployment() ? "To the country: a private deployment doesn't fetch the city list." : "To the country: city-level locations are off (Settings, Privacy and data).";
}
/** Why the computers not on the map aren't, from whereKind's counts: "1 is on your local network, …; 1 is …". */
function unplacedWhy(why, { alone = false, more = false } = {}) {
  const who = (n) => (alone ? "it is" : `${n}${more ? " more" : ""} ${n === 1 ? "is" : "are"}`);
  const out = [];
  if (why.lan) out.push(`${who(why.lan)} on your local network, which has no place on a map`);
  if (why.self) out.push(`${who(why.self)} this same device (the app's other side)`);
  if (why.relay) out.push(`${who(why.relay)} reached through a relay whose place isn't known, so ${why.relay === 1 ? "it isn't" : "they aren't"} shown`);
  if (why.unlisted) out.push(`${who(why.unlisted)} at an address the list doesn't place`);
  return out.join("; ");
}
/**
 * The observed address the map may place "you" by (`observed_addr`, where the others say they see
 * this computer): only when a server reported it or at least two computers agree. The node already
 * gives nothing else; the page holds to the same rule. Never shown: it is looked up for a place.
 */
function observedIp(n) {
  const o = n?.observed_addr;
  return o && typeof o.ip === "string" && o.ip && ((o.servers || 0) >= 1 || (o.peers || 0) >= 2) ? o.ip : "";
}
// At most this many marks get a line from "you": those with the most connections. More would bury the map.
export const MAP_LINE_CAP = 20;
const spotXY = (pl) => (!pl ? null : pl.lat != null && pl.lon != null ? project(pl.lat, pl.lon) : CONTINENT_AT[pl.continent] ? project(...CONTINENT_AT[pl.continent]) : null);
const markLabel = (pl) => (pl.lat != null ? placeWords(pl) : CONTINENT[pl.continent]);
/**
 * What the map shows, from the status and the places learned so far (exported for the tests):
 * `spots` (each `{ kind: "peer"|"server", x, y, labels, peers, servers, oh, via }`: connected
 * computers placed there, servers there (`oh` of them OpenHydra's), computers reached through a
 * relay there), `me` ({ place, from: "confirmed"|"observed", by } or null), `lines` from "you" (to
 * at most MAP_LINE_CAP marks; none without "you"), and the counts the words under the map use.
 */
export function mapModel(f) {
  const spots = new Map();
  const spotAt = (kind, pl) => {
    const xy = spotXY(pl);
    if (!xy) return null;
    // Computers within a few degrees of each other share a mark; servers have marks of their own.
    const key = `${kind}:${Math.round(xy[0] / 10)},${Math.round(xy[1] / 10)}`;
    let s = spots.get(key);
    if (!s) spots.set(key, (s = { key, kind, x: xy[0], y: xy[1], labels: [], peers: 0, servers: 0, oh: 0, via: 0 }));
    const label = markLabel(pl);
    if (!s.labels.includes(label)) s.labels.push(label);
    return s;
  };
  const oh = new Set(privateDeployment() ? [] : f.n?.openhydra_servers || []);
  // The servers this computer is connected to, each at its place.
  const relayAt = new Map();   // server id → its mark
  let serversPlaced = 0;
  for (const r of servers(f)) {
    if (!r.id || !f.connected.has(r.id) || relayAt.has(r.id)) continue;
    const s = spotAt("server", placeOfIps(serverIps(r, f.byId.get(r.id))));
    if (s) { s.servers++; if (oh.has(r.id)) s.oh++; relayAt.set(r.id, s); serversPlaced++; }
  }
  let placed = 0, unplaced = 0, viaPlaced = 0;
  const why = { self: 0, lan: 0, relay: 0, unlisted: 0 };
  const peerAt = new Map();   // peer id → its mark (a computer may relay for others)
  for (const p of f.peers) {
    const s = spotAt("peer", placeOfPeer(p));
    if (s) { s.peers++; placed++; peerAt.set(p.peer_id, s); }
  }
  for (const p of f.peers) {
    if (peerAt.has(p.peer_id)) continue;
    const k = whereKind(p);
    if (k === "relay") {
      // Shown at its relay: the relay's mark carries it, never a place of its own.
      const ids = Array.isArray(p.relayed_via) ? p.relayed_via : [];
      const s = ids.map((id) => relayAt.get(id) || peerAt.get(id)).find(Boolean);
      if (s) { s.via++; viaPlaced++; continue; }
    }
    unplaced++; why[k === "placed" ? "unlisted" : k]++;
  }
  // "You": by the confirmed public address first; else by where the servers say they see it.
  let me = null;
  for (const a of f.n?.external_addrs || []) { const pl = a.includes("/p2p-circuit") ? null : geo.places[ipOf(a)]; if (pl) { me = { place: pl, from: "confirmed" }; break; } }
  const seen = observedIp(f.n);
  if (!me && seen && geo.places[seen]) me = { place: geo.places[seen], from: "observed", by: f.n.observed_addr };
  const meAt = me && (me.place.lat != null ? project(me.place.lat, me.place.lon) : CONTINENT_AT[me.place.continent] ? project(...CONTINENT_AT[me.place.continent]).map((v, i) => v + (i ? 9 : -9)) : null);
  // Lines: only with "you"; to the marks with the most connections first; none to a mark under "you".
  const weight = (s) => s.peers + s.servers + s.via;
  const to = meAt ? [...spots.values()].filter((s) => Math.hypot(s.x - meAt[0], s.y - meAt[1]) > 6).sort((a, b) => weight(b) - weight(a) || a.key.localeCompare(b.key)) : [];
  const lines = to.slice(0, MAP_LINE_CAP).flatMap((s) => [...(s.peers || s.servers ? [{ to: s, kind: "direct" }] : []), ...(s.via ? [{ to: s, kind: "via" }] : [])]);
  return { spots: [...spots.values()], me, meAt, lines, capped: Math.max(0, to.length - MAP_LINE_CAP), placed, unplaced, why, viaPlaced, serversPlaced };
}
/** The map as it would be drawn now (tests). */
export const mapNow = () => mapModel(facts());
function markTitle(s) {
  const where = `${s.labels.slice(0, 4).join("; ")}${s.labels.length > 4 ? "; …" : ""}`;
  const parts = [];
  if (s.kind === "server") parts.push(s.oh === s.servers ? (s.servers === 1 ? "an OpenHydra server" : `${s.servers} OpenHydra servers`) : s.oh ? `${plural(s.servers, "server")}, ${s.oh} of them OpenHydra's` : s.servers === 1 ? "a bootstrap server of yours" : `${s.servers} bootstrap servers of yours`);
  else parts.push(plural(s.peers, "peer"));
  if (s.via) parts.push(`${plural(s.via, "peer")} through this relay`);
  return `${where}: ${parts.join("; ")}`;
}
/**
 * A line from "you" to a mark: a shallow curve whose hump is always on top (owner, 18 Dec 2026),
 * solid for a direct connection and dotted for computers reached through a relay. The dotted one
 * rises a little higher, so both stay apart when they go to the same mark. Over each, a faint
 * pulse that travels from "you" when the app's motion setting is on (CSS; it isn't drawn otherwise).
 */
function lineMarkup(from, l) {
  const [x1, y1] = from, x2 = l.to.x, y2 = l.to.y, via = l.kind !== "direct";
  const len = Math.hypot(x2 - x1, y2 - y1) || 1, rise = Math.min(via ? 40 : 26, len * (via ? 0.24 : 0.14));
  // The normal of the line that points up the screen (y grows downwards); for a line straight up or down, to the left.
  let nx = -(y2 - y1) / len, ny = (x2 - x1) / len;
  if (ny > 0 || (ny === 0 && nx > 0)) { nx = -nx; ny = -ny; }
  const cx = (x1 + x2) / 2 + nx * rise, cy = (y1 + y2) / 2 + ny * rise;
  const d = `M${r1(x1)} ${r1(y1)} Q${r1(cx)} ${r1(cy)} ${r1(x2)} ${r1(y2)}`;
  return html`<path class="${via ? "nm-ln nm-via" : "nm-ln"}" d="${d}"/><path class="nm-pulse" d="${d}" pathLength="100"/>`;
}
const LEGEND_DOT = (fill) => html`<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="4" fill="${fill}"/></svg>`;
const LEGEND_SERVER = html`<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><rect x="2" y="2" width="6" height="6" transform="rotate(45 5 5)" fill="var(--c3)"/></svg>`;
const LEGEND_LINE = (via) => html`<svg width="22" height="10" viewBox="0 0 22 10" aria-hidden="true"><path class="${via ? "nm-ln nm-via" : "nm-ln"}" d="M1 8 Q11 0 21 8"/></svg>`;
/** The relays' marks in words: "2 computers are reached through the relay in Frankfurt am Main, Germany, and shown there." */
function viaWords(m) {
  const at = m.spots.filter((s) => s.via).map((s) => [s.labels[0], s.via]);
  if (!at.length) return "";
  if (at.length === 1) return `${plural(at[0][1], "peer")} ${at[0][1] === 1 ? "is" : "are"} reached through the relay in ${at[0][0]}, and shown there.`;
  return `${plural(m.viaPlaced, "peer")} are reached through relays, and shown at them: ${at.map(([w, n]) => `${n} in ${w}`).join(", ")}.`;
}
/** "You: about Bengaluru, India, by …": how "you" was placed, never the address itself. */
function meWords(me) {
  if (!me) return "";
  if (me.from === "confirmed") return `You: about ${placeWords(me.place)}, by this device's confirmed public address`;
  const by = me.by || {};
  const who = by.servers ? (by.servers === 1 ? "a server this device is connected to sees" : `${by.servers} servers this device is connected to see`) : `${by.peers || 2} connected peers agree they see`;
  return `You: about ${placeWords(me.place)}, by the address ${who} it at. That isn't a confirmed address`;
}
/**
 * The connected computers on the map: each where the city list puts it, or by continent when only its
 * country is known. A mark's "+N" (to its left, clear of "you"'s label on the right) counts the
 * computers reached through it as a relay.
 */
function netMap(f) {
  const m = mapModel(f);
  // Computers first, then the servers' small diamonds over them, then "you" on top.
  const marks = [...m.spots].sort((a, b) => (a.kind === "server") - (b.kind === "server")).map((s) => {
    if (s.kind === "server") {
      const d = 6;
      return html`<g class="nm-server"><title>${markTitle(s)}</title><rect x="${r1(s.x - d / 2)}" y="${r1(s.y - d / 2)}" width="${d}" height="${d}" transform="${`rotate(45 ${s.x} ${s.y})`}" fill="var(--c3)" stroke="var(--surface)" stroke-width="1.2"/>${s.via ? html`<text x="${r1(s.x - 6)}" y="${r1(s.y - 5)}" text-anchor="end" style="fill:var(--ink2)">+${s.via}</text>` : ""}</g>`;
    }
    const n = s.peers + s.via, r = Math.min(13, 3 + Math.sqrt(n) * 2.4);
    return html`<g class="nm-peer"><title>${markTitle(s)}</title><circle cx="${s.x}" cy="${s.y}" r="${r1(r * 1.6)}" fill="var(--c1)" opacity=".22"/><circle cx="${s.x}" cy="${s.y}" r="${r1(r * 0.62)}" fill="var(--c1)"/>${s.peers > 1 ? html`<text x="${s.x}" y="${r1(s.y - r * 1.6 - 3)}" text-anchor="middle" style="fill:var(--ink2)">${s.peers}</text>` : ""}${s.via ? html`<text x="${r1(s.x - r * 1.6 - 2)}" y="${r1(s.y + 4)}" text-anchor="end" style="fill:var(--ink2)">+${s.via}</text>` : ""}</g>`;
  });
  const lines = m.meAt && m.lines.length ? html`<g class="nm-lines" aria-hidden="true">${m.lines.map((l) => lineMarkup(m.meAt, l))}</g>` : "";
  const you = m.meAt ? html`<g class="nm-you"><title>${meWords(m.me)}</title><circle cx="${m.meAt[0]}" cy="${m.meAt[1]}" r="4.5" fill="var(--c2)" stroke="var(--surface)" stroke-width="2"/><text x="${r1(m.meAt[0] + 8)}" y="${r1(m.meAt[1] + 4)}" style="fill:var(--ink)">you</text></g>` : "";
  // In a few words (owner, 18 Dec 2026: "way too much text"); the full account is behind "About this map".
  const brief = [];
  if (!f.n) brief.push("Not on the network yet");
  else {
    const here = [m.placed ? plural(m.placed, "peer") : "", m.serversPlaced ? plural(m.serversPlaced, "server") : ""].filter(Boolean);
    brief.push(here.length ? `${here.join(" and ")} on the map` : f.peers.length ? "No peer can be placed" : "No peer is connected");
    if (m.viaPlaced) brief.push(`${m.viaPlaced} shown at ${m.spots.filter((s) => s.via).length === 1 ? "a relay" : "relays"}`);
    if (m.why.lan) brief.push(`${m.why.lan} on your local network`);
    if (m.why.relay) brief.push(`${m.why.relay} behind a relay with no place`);
    if (m.why.unlisted) brief.push(`${m.why.unlisted} the list can't place`);
    brief.push(m.me ? `You: about ${placeWords(m.me.place)}` : "You aren't placed");
  }
  const reasons = unplacedWhy(m.why, { alone: !m.placed && !m.viaPlaced && m.unplaced === 1, more: m.placed + m.viaPlaced > 0 });
  const said = [];
  if (!f.n) said.push("Not on the network yet.");
  else if (!f.peers.length) said.push("No peer is connected right now.");
  else if (m.placed || m.viaPlaced) {
    if (m.placed) said.push(`${plural(m.placed, "connected peer")} placed.`);
    if (m.viaPlaced) said.push(viaWords(m));
    if (reasons) said.push(`${reasons[0].toUpperCase()}${reasons.slice(1)}.`);
  } else said.push(`${m.unplaced === 1 ? "The connected peer can't" : "None of the connected peers can"} be placed: ${reasons}.`);
  if (f.n && m.serversPlaced) said.push(privateDeployment() ? `${m.serversPlaced === 1 ? "Your bootstrap server is" : `${m.serversPlaced} of your bootstrap servers are`} shown as ${m.serversPlaced === 1 ? "a diamond" : "diamonds"}.` : `${plural(m.serversPlaced, "server")} shown as ${m.serversPlaced === 1 ? "a diamond" : "diamonds"}: OpenHydra's own and your bootstrap servers.`);
  if (f.n) said.push(m.me ? `${meWords(m.me)}.` : "You aren't placed: this device has no confirmed public address, and no server has said where it sees it.");
  if (m.lines.length) said.push(`Lines from you: solid for a direct connection, dotted to the relay for peers reached through one. Only this device's own connections are known, so they make a star around you, not a map of the whole network.${m.capped ? ` Lines go to the ${MAP_LINE_CAP} marks with the most connections; ${plural(m.capped, "more mark")} ${m.capped === 1 ? "has" : "have"} none.` : ""}`);
  const legend = html`<div class="row sm sub nm-legend" aria-hidden="true"><span class="row nw tight">${LEGEND_DOT("var(--c2)")}you</span><span class="row nw tight">${LEGEND_DOT("var(--c1)")}peers</span><span class="row nw tight">${LEGEND_SERVER}servers</span>${m.lines.length ? html`<span class="row nw tight">${LEGEND_LINE(false)}direct</span><span class="row nw tight">${LEGEND_LINE(true)}through a relay</span><span class="dim">your own connections only</span>` : ""}</div>`;
  return html`<div class="panel pad col"><div class="col tight"><h3>Where the network is</h3><span class="sm sub">The peers connected to this device.</span></div>
   <svg class="chart nm" viewBox="${`0 0 ${MAP_W} ${MAP_H}`}" role="img" aria-label="Map of connected peers">${LAND_MARKUP}${lines}${marks}${you}</svg>
   ${legend}<div class="row sm sub nm-brief"><span class="grow">${brief.join(" · ")}.</span><button class="lnk nm-more" data-act="toggle" data-arg="mapAbout" aria-expanded="${S.mapAbout ? "true" : "false"}">About this map${ic("chev", "sm")}</button>${DBIP}</div>
   ${S.mapAbout ? html`<p class="sm sub nm-about">${said.join(" ")} ${cityListLine()} Worked out on this device; it is about right, not exact, and no address is sent anywhere.</p>` : ""}</div>`;
}

const NONE = html`<span class="dim">—</span>`;

/** The bootstrap and relay servers this computer is set up with, and what the status says of each. */
function servers(f) {
  const n = f.n, out = [], byId = new Map();
  const add = (id, host, kind) => {
    let r = id ? byId.get(id) : null;
    if (!r) { r = { id, hosts: [], kind }; out.push(r); if (id) byId.set(id, r); }
    if (host && !r.hosts.includes(host)) r.hosts.push(host);   // one server may be listed with several addresses
  };
  for (const id of n?.bootstrap_ids || []) add(id, "", "bootstrap");
  for (const a of state?.settings?.bootstraps || []) { const s = String(a).trim(); if (s) add((P2P.exec(s) || [])[1] || "", hostOf(s) || s, "bootstrap"); }
  for (const a of n?.relay_reservations || []) { const m = CIRCUIT.exec(a); if (m) add(m[1], hostOf(a), "relay"); }
  // OpenHydra's own servers this computer is connected to, listed in Settings or not (the node names
  // them only on the public network). One not connected isn't listed: it isn't used now.
  const oh = privateDeployment() ? [] : n?.openhydra_servers || [];
  for (const id of oh) if (f.connected.has(id)) add(id, "", "bootstrap");
  for (const r of out) r.oh = !!r.id && oh.includes(r.id);
  return out;
}
/**
 * The mark on the bootstrap server this computer holds. It is chosen among the bootstrap servers in
 * Settings (the first to answer, measured again later), so it is called "Nearest" only when no
 * server in this table answers faster; otherwise "In use" (seen 18 Dec 2026: a profile listing one
 * bootstrap, 238 ms away, was called nearest beside an OpenHydra relay at 43 ms).
 */
function heldPill(r, f) {
  const rtt = (id) => f.byId.get(id)?.rtt_ms;
  const mine = rtt(r.id), others = servers(f).map((s) => rtt(s.id)).filter((v) => v != null);
  const nearest = mine != null && others.every((v) => mine <= v);
  return nearest
    ? html`<span class="pill ok" title="The bootstrap server this device stays connected to. No server here answers faster.">Nearest</span>`
    : html`<span class="pill ok" title="The bootstrap server this device stays connected to. It is chosen among the bootstrap servers listed in Settings, so a server that isn't listed there can answer faster.">In use</span>`;
}
function serverStatus(r, f) {
  const n = f.n;
  if (!n) return html`<span class="dim">Not running</span>`;
  if (!r.id) return html`<span class="dim" title="This address has no peer id, so the status can't be matched to it.">Listed in Settings</span>`;
  if (f.connected.has(r.id)) return html`<div class="row tight"><span class="dot"></span>Connected${r.id === n.home_bootstrap ? heldPill(r, f) : ""}</div>`;
  if ((n.avoided_bootstraps || []).includes(r.id)) return html`<div class="row tight" title="It was full or didn't answer. The app tries it again later."><span class="dot bad"></span>Passed over for now</div>`;
  if (f.idle) return html`<div class="row tight" title="This device closed its connections after 3 minutes without use."><span class="dot off"></span>Resting</div>`;
  if (n.home_bootstrap && r.kind === "bootstrap") return html`<div class="row tight" title="This device holds one bootstrap server. The others are fallbacks."><span class="dot off"></span>Standby</div>`;
  return html`<div class="row tight"><span class="dot bad"></span>Not connected</div>`;
}
function serversPanel(f) {
  const rows = servers(f);
  // Each address on its own line, broken only between its parts, so the table fits its panel (and scrolls if it still can't).
  const region = (r) => { const p = f.byId.get(r.id), ips = serverIps(r, p); return p || placeOfIps(ips) ? regionCell(p, ips) : html`<span class="dim" title="Not connected, so its address isn't known">—</span>`; };
  return html`<div class="panel"><div class="phd"><h3 class="grow">Bootstrap and relay servers</h3></div>${rows.length ? html`<div class="tw"><table><thead><tr><th>Server</th><th>Region</th><th>Status</th><th title="Whether this server holds a relay place for this device">Relay place</th><th class="n">Round trip</th></tr></thead><tbody>${rows.map((r) => html`<tr><td class="mono sm" style="overflow-wrap:anywhere;min-width:12ch" title="${r.id || r.hosts[0] || ""}">${r.hosts.length ? html`${r.hosts.map((h, i) => html`${i ? html`<br>` : ""}${wrapHost(h)}`)}${r.id ? html`<div class="xs dim">${shortId(r.id)}</div>` : ""}` : shortId(r.id)}${r.kind === "relay" ? html` <span class="pill">Relay</span>` : ""}${r.oh ? html` <span class="pill" title="One of OpenHydra's own servers, built into the app">OpenHydra</span>` : ""}</td><td class="sm">${region(r)}</td><td>${serverStatus(r, f)}</td><td>${f.held.has(r.id) ? pill("Yes", "ok") : html`<span class="dim">No</span>`}</td><td class="n">${f.byId.has(r.id) ? rttCell(f.byId.get(r.id)) : NONE}</td></tr>`)}</tbody></table></div>`
    : html`<div class="sm sub" style="padding:12px 16px">No bootstrap servers are set. Peers on your local network still find each other.</div>`}<div class="listnote">${moreNote("network.servers-note", html`These servers only introduce peers to each other and pass encrypted data. They never see chats. Regions: ${DBIP}.${privateDeployment() ? html` This is a private deployment: only the bootstrap servers you listed are used, and OpenHydra's relays are off.` : ""}`, { label: "About these servers", name: "these servers" })}</div></div>`;
}
function clockText(n) {
  const sk = skew.v && skew.v.state ? skew.v : n ? { state: n.clock_skew_state, skew_ms: n.clock_skew_ms } : null;
  const st = sk?.state || "";
  if (st === "ok") return "In step with the network";
  if (st !== "warn" && st !== "error") return "Not compared yet";
  const ms = Number(sk.skew_ms || 0);
  return `About ${Math.round(Math.abs(ms) / 60000)} min ${ms > 0 ? "ahead" : "behind"}. ${st === "error" ? "Peers refuse this device's records until its clock is within 5 minutes" : "Joining and renewing private groups need it within 5 minutes"}: set the clock to update automatically.`;
}
// The Health panel's "Router type": the kind of router this device is behind, as the agent's hole-punch
// work item E measures it (`network.punch.router`: one outside port for every destination,
// `same_port`, or one per destination, `per_destination`, per transport; only verdicts two
// measurements agree on, else `unknown`). The agent's `nat_type` only says whether the address test's
// dial-back worked, which is not a router kind, so it is not shown here (hole-punch plan, 20 Dec 2026).
export const ROUTER_TYPE = "Not known yet";
export function routerTypeText(router) {
  const u = router?.udp_mapping, t = router?.tcp_mapping;
  const same = (v) => v === "same_port", per = (v) => v === "per_destination";
  if (same(u) && same(t)) return "Ordinary: direct paths can form";
  if (same(u) && per(t)) return "Strict for TCP: direct paths over QUIC only";
  if (per(u) && same(t)) return "Strict for UDP: direct paths over TCP only";
  if (per(u) && per(t)) return "Strict: direct paths can't form, peers use a relay";
  if (same(t)) return "Ordinary for TCP, UDP not known yet";
  if (per(t)) return "Strict for TCP, UDP not known yet";
  if (same(u)) return "Ordinary for UDP, TCP not known yet";
  if (per(u)) return "Strict for UDP, TCP not known yet";
  return ROUTER_TYPE;
}
// ── direct connection attempts (hole-punch plan, work item G; wording approved by the owner, 21 Dec 2026) ──
// Everything here comes from the status's `network.punch` block (both helpers, merged by the app).
// A peer's address is never shown (owner's decision 13): attempts and offers are named by kind only.
/** A direct connection's transport, as the Peers table names it. */
export const PUNCH_TRANSPORT = { quic_v4: "QUIC v4", quic_v6: "QUIC v6", tcp: "TCP" };
/** The kind of an address (`QUIC v4`, `TCP v6`, …), never the address itself; "" for a relayed or unknown one. */
export function addrKind(a) {
  const s = String(a || "");
  if (s.includes("/p2p-circuit")) return "";
  const v6 = /^\/ip6\//.test(s);
  if (/\/quic(-v1)?(\/|$)/.test(s)) return v6 ? "QUIC v6" : "QUIC v4";
  if (/\/tcp\//.test(s)) return v6 ? "TCP v6" : "TCP v4";
  return "";
}
const offerKind = (o) => (o?.transport === "quic" || o?.transport === "tcp") && (o?.family === "v4" || o?.family === "v6") ? `${o.transport === "quic" ? "QUIC" : "TCP"} ${o.family}` : "";
/** Why a peer stays on a relay: one sentence per reason (Peers menu, Path tooltip). */
export const REASON_LINE = {
  no_live_addr_here: "This device had no fresh outside address to offer.",
  no_usable_addr_peer: "The peer offered no address this device can reach.",
  in_use: "An earlier connection still held this device's port.",
  timed_out: "No attempt got an answer in time.",
  refused: "The addresses the peer offered refused the connection.",
  own_router_per_destination: "This device's router gives each destination its own port, so a direct path can't form.",
  peer_router_per_destination: "The peer's router seems to give each destination its own port, so a direct path can't form.",
  udp_blocked: "This network blocks UDP, and the peer offered no TCP address that answered.",
  no_answer_to_request: "The peer didn't answer the request to connect directly.",
  relay_closed: "The relay connection closed during the attempt.",
  other: "The attempt failed. Logs › Export has the details.",
};
export const NO_RECORD = "No attempt at a direct path is recorded.";
export const TRYING_NOW = "Trying now…";
/** The same reasons, short, for the counts (Hole punches › More). */
export const REASON_SHORT = {
  no_live_addr_here: "no fresh address here", no_usable_addr_peer: "nothing usable from the peer", in_use: "port still in use", timed_out: "timed out", refused: "refused",
  own_router_per_destination: "this device's router", peer_router_per_destination: "the peer's router", udp_blocked: "UDP blocked", no_answer_to_request: "no answer to the request", relay_closed: "relay closed", other: "other",
};
/** What became of one address tried. */
export const TRIED_WORD = { connected: "connected", timed_out: "timed out", refused: "refused", in_use: "port still in use", unsupported: "not usable from this device", wrong_peer: "reached a different device", other: "failed" };
/** The punch record and the retried procedure for peer `id`, from the merged status. */
function punchOf(id) {
  const p = snap?.network?.punch || {};
  const rec = (p.peers || []).find((e) => e.peer_id === id) || null;
  const all = Object.entries(p.retry_by_side || {}).flatMap(([side, r]) => (r?.peers || []).filter((x) => x.peer_id === id).map((x) => ({ side, e: x, limits: r.limits || {} })));
  const pick = all.find((x) => rec && x.side === rec.side) || all.find((x) => x.e.state !== "idle") || all[0] || null;
  const fresh = (rec && p.fresh_quic_by_side?.[rec.side]) || Object.values(p.fresh_quic_by_side || {})[0] || null;
  return { rec, retry: pick ? pick.e : null, limits: pick ? pick.limits : {}, freshLimits: fresh?.limits || {} };
}
const busyNow = (r) => r && (r.state === "preparing" || r.state === "exchanging");
/** Line 2 of a Relay row: why it isn't direct ("" when the last record went direct). */
export function relayReason(id) {
  const { rec, retry } = punchOf(id);
  if (busyNow(retry)) return TRYING_NOW;
  if (!rec) return NO_RECORD;
  if (rec.result !== "relay") return "";
  return REASON_LINE[rec.reason] || REASON_LINE.other;
}
/** Line 3 of a Relay row: what happens next. */
export function nextTry(id) {
  const { rec, retry, limits } = punchOf(id);
  const st = retry ? retry.state : (rec?.next_try_why || rec?.next_try_in_s != null) ? "waiting" : "";
  const why = retry ? retry.why : rec?.next_try_why || "";
  const inS = retry ? retry.next_try_in_s : rec?.next_try_in_s;
  if (!st) return "No more tries: the relay stays.";
  const N = secs(Math.max(0, +inS || 0));
  if (st === "preparing" || st === "exchanging" || st === "direct" || why === "direct") return "";
  if (why === "idle") return "Nothing more until this device is used again.";
  if (st === "paused" || why === "empty_rounds") return `Paused for ${N}.`;
  if (why === "router_kind") return `Stopped for ${N}: this device's router can't make a direct path to this peer.`;
  if (st === "stopped" || why === "stopped") return `Stopped for ${N} after ${limits.stop_after_failed ?? 8} failed tries in an hour.`;
  if (why === "no_relayed_connection") return "Tries again when the peer next connects through a relay.";
  if (why === "peer_starts") return "The peer starts the next try.";
  if (why === "retry_circuit") return `Asks the peer to try again in ${N}.`;
  if (why === "waiting_for_use") return "Tries again when this peer is next used.";
  if (why === "exchange_running") return "Tries again in a moment.";
  if (why === "tcp_lockout") return `Tries again in ${N}, when the port is free.`;
  if (why === "per_peer_hour") return `Tries again in ${N}: at most ${limits.per_peer_hour ?? 8} tries an hour with one peer.`;
  if (why === "node_minute") return `Tries again in ${N}: at most ${limits.node_minute ?? 30} tries a minute on this device.`;
  return inS != null ? `Tries again in ${N}.` : "";
}
/** The lines behind the Peers menu's More, those that apply. */
export function peerDetails(id) {
  const { rec, retry, limits, freshLimits } = punchOf(id);
  const out = [];
  if (rec) out.push(rec.try != null ? `Last tried at ${clock(rec.at_unix_ms)} (try ${rec.try}).` : `Last tried at ${clock(rec.at_unix_ms)}.`);
  const groups = [];
  for (const t of rec?.tried || []) {
    const k = addrKind(t.addr), w = TRIED_WORD[t.result] || TRIED_WORD.other;
    if (!k) continue;
    const g = groups.find((x) => x.k === k && x.w === w);
    if (g) g.n++; else groups.push({ k, w, n: 1 });
  }
  if (groups.length) out.push(`Attempts: ${groups.map((g) => `${g.k} ${g.w} (${g.n})`).join(" · ")}`);
  if (retry) out.push(`Tries in the last hour: ${retry.rounds_last_hour || 0}, ${retry.failed_last_hour || 0} failed.`);
  if (retry?.side === "answers") out.push("This device answers; the peer starts each try.");
  const fq = rec?.fresh_quic || "";
  if (fq === "limited:per_minute") out.push(`It went ahead without a fresh address: the limit of ${freshLimits.per_minute ?? 4} fresh-address checks a minute was reached.`);
  else if (fq === "limited:per_hour") out.push(`It went ahead without a fresh address: the limit of ${freshLimits.per_hour ?? 24} fresh-address checks an hour was reached.`);
  else if (fq === "skipped:no_ipv4_quic_listener") out.push("No fresh address: this device doesn't listen on QUIC over IPv4.");
  else if (fq === "skipped:no_bootstrap_quic_v4") out.push("No fresh address: no connected bootstrap server offers QUIC over IPv4.");
  const lock = rec?.tcp_lock_s != null ? rec.tcp_lock_s - (Date.now() - (rec.at_unix_ms || 0)) / 1000 : 0;
  if (lock > 0) out.push(`This device's port is free again in ${secs(lock)}.`);
  if (retry?.state === "paused" || retry?.why === "empty_rounds") out.push(`This device had no fresh address to offer ${limits.pause_after_empty ?? 6} times in a row. It goes on as soon as it has one, or after a network change.`);
  else if (retry?.why === "router_kind") out.push("It tries again if the router type or the network changes.");
  else if (retry?.state === "stopped") out.push("A network change or a new router type ends the stop early.");
  return out;
}
/** The Peers menu's "Connection" section for the row `p` of `network.peers`. */
function connSection(p) {
  if (!p) return "";
  const id = p.peer_id, path = p.path || "", lines = [];
  if (path === "direct" || path === "mixed") {
    lines.push(`Direct over ${transportOf(p) || "—"}.${path === "mixed" ? " A relayed connection is also open." : ""}`);
    const { rec } = punchOf(id);
    if (rec && rec.result === "direct") lines.push(`Made by a direct connection attempt ${secs(Math.max(0, (Date.now() - (rec.at_unix_ms || 0)) / 1000))} ago.`);
  } else if (path === "relay") {
    lines.push("Through a relay.");
    const why = relayReason(id), next = nextTry(id);
    if (why) lines.push(why);
    if (next) lines.push(next);
  }
  if (!lines.length) return "";
  const det = peerDetails(id);
  const m = det.length ? more("network.peer-connection", "this connection", html`${det.map((l) => html`<div>${l}</div>`)}`, "", { keep: true }) : null;
  return html`<div class="gh">Connection</div><div class="sm col tight" style="padding:2px 9px 6px;gap:2px">${lines.map((l) => html`<div>${l}</div>`)}${m ? html`<div>${m.btn}</div>${m.body}` : ""}</div><hr>`;
}

// Health › This device: the IPv6 row (work item F's block when a helper has it, else today's words).
export function ipv6Words(state, n) {
  const ext = !!n?.nat?.external_ipv6;
  switch (state) {
    case "announcing": return ext ? "In use, with a temporary address, and reachable from outside" : "In use, with a temporary address";
    case "no_temporary_address": return "Not announced: temporary addresses are off on this device";
    case "unreadable": return "Not announced: the system's address types can't be read";
    case "not_listening": return n?.ipv6_capable ? "Available, but the app isn't listening on it" : "Not available";
    case "no_global_address": return "Not available: no public IPv6 address";
    default: return "";
  }
}
function ipv6Row(n) {
  const old = n.ipv6_capable ? (n.nat?.external_ipv6 ? "Available, and reachable from outside" : "Available") : "Not available";
  const by = n.punch?.ipv6_by_side || {}, sides = Object.keys(by).filter((k) => by[k] && typeof by[k] === "object");
  if (!sides.length) return old;
  const base = by.provider ? "provider" : sides[0], v = by[base];
  const line = ipv6Words(v.state, n) || old;
  let full = "The app announces only the temporary IPv6 address your system changes from time to time, never the fixed one, and none when temporary addresses are off.";
  if ((+v.withheld || 0) > 0) full += ` ${plural(+v.withheld, "fixed address", "fixed addresses")} held back.`;
  if (by.provider && by.gateway && by.provider.state !== by.gateway.state) full += ` Sharing side: ${ipv6Words(by.provider.state, n)}. Chat side: ${ipv6Words(by.gateway.state, n)}.`;
  return moreLine("network.ipv6-note", line, full, "IPv6");
}

const SIDE_NAME = { provider: "Sharing side", gateway: "Chat side" };
const SOURCE_WORDS = { bootstrap: "seen by a bootstrap server", peer: "seen by one peer", address_test: "confirmed by the address test", port_mapping: "from a port mapping", this_device: "this device's own" };
/** The fresh-address limit in force on a side, if any: [which, seconds left, limits]. */
function freshLimited(fq) {
  const e = (fq?.recent || []).find((x) => x.why !== "router_companion");
  if (!e || e.result !== "limited") return null;
  const left = (+e.next_allowed_in_s || 0) - (+e.age_s || 0);
  return left > 0 ? [e.why, left, fq.limits || {}] : null;
}
const FRESH_SKIP = { confirmed_quic_v4_held: "wasn't needed: a confirmed address was open", no_ipv4_quic_listener: "wasn't made: this device doesn't listen on QUIC over IPv4", no_bootstrap_quic_v4: "wasn't made: no connected bootstrap server offers QUIC over IPv4", idle: "wasn't made: this device was resting", dial_not_started: "couldn't start" };
function freshOutcome(e) {
  if (e.result === "limited") return "wasn't made: the limit was reached";
  if (e.result === "skipped") return FRESH_SKIP[e.why] || "";
  const pr = e.progress || "dialling";
  if (pr === "observed" || pr === "closed" || pr === "shed") return "got the address";
  if (pr === "refused") return "was turned away by the server";
  if (pr === "failed" || pr === "no_answer") return "got no answer";
  return "is under way";
}
function offerLine(o) {
  const parts = [offerKind(o)];
  const src = o.source === "peers" ? `seen by ${o.observers ?? 2} peers` : SOURCE_WORDS[o.source] || "";
  const age = o.age_s != null ? `${secs(o.age_s)} ago` : "";
  if (src || age) parts.push([src, age].filter(Boolean).join(" "));
  if (o.conn_open === true) parts.push("connection open");
  else if (o.conn_open === false) parts.push("connection closed");
  return parts.join(" · ") + (o.live === "stale" ? " · may be out of date" : "");
}
function offersRow(n) {
  const p = n.punch;
  const offers = p.offers || [], fresh = p.fresh_quic_by_side || {}, freshOn = Object.keys(fresh).length > 0;
  const live = offers.filter((o) => o.live === "live");
  const kinds = [...new Set(live.map(offerKind).filter(Boolean))];
  let line = kinds.length ? `${kinds.join(", ")} on offer`
    : offers.length && offers.every((o) => o.live === "unknown") ? `${offers.length} on offer, age not known`
    : freshOn ? "None fresh now. One is fetched when a peer is reached through a relay." : "None fresh now.";
  const lim = Object.values(fresh).map(freshLimited).find(Boolean);
  if (lim) {
    const [which, left, l] = lim;
    line = which === "per_hour" ? `Fresh-address limit reached (${l.per_hour ?? 24} an hour). Next allowed in ${secs(left)}.` : `Fresh-address limit reached (${l.per_minute ?? 4} a minute). Next allowed in ${secs(left)}.`;
  }
  const sides = [...new Set([...Object.keys(p.switches_by_side || {}), ...offers.map((o) => o.side).filter(Boolean), ...Object.keys(fresh)])].sort((a, b) => (a === "provider" ? -1 : b === "provider" ? 1 : 0));
  const heads = sides.length > 1;
  const full = [html`<div>Before a direct connection attempt this device asks a bootstrap server which address it is seen at over QUIC (a fresh-address check).</div>`];
  for (const side of sides) {
    const own = offers.filter((o) => (o.side || sides[0]) === side), fq = fresh[side];
    const lines = own.map(offerLine);
    if (fq) {
      const l = fq.limits || {};
      lines.push(`Fresh-address checks: ${fq.last_minute || 0} in the last minute, ${fq.last_hour || 0} in the last hour (at most ${l.per_minute ?? 4} a minute and ${l.per_hour ?? 24} an hour).`);
      const e = (fq.recent || []).find((x) => x.why !== "router_companion" && x.why !== "in_flight");
      const what = e ? freshOutcome(e) : "";
      if (what) lines.push(`The last, ${secs(+e.age_s || 0)} ago, ${what}.`);
    }
    if (!lines.length) continue;
    full.push(html`<div>${heads ? html`<b style="font-weight:500">${SIDE_NAME[side] || side}</b>` : ""}${lines.map((l) => html`<div>${l}</div>`)}</div>`);
  }
  const heldBack = (+p.offers_total || 0) - offers.length;
  if (heldBack > 0) full.push(html`<div>${plural(heldBack, "other address", "other addresses")} held back.</div>`);
  if (lim) full.push(html`<div>Until then direct connection attempts go ahead with the addresses this device already has.</div>`);
  return moreLine("network.offers-note", line, html`${full}`, "direct-path addresses");
}

const TCP_ORDER = ["gave_up", "retrying", "waiting_lock", "dialling", "suspended", "kept_duplicate", "up", "ok"];
const TCP_SUSPENDED = { idle: "Resting", home_moving: "Changing bootstrap server…", no_home: "No bootstrap server held", no_tcp_v4_listener: "Not listening on TCP over IPv4", no_home_tcp_v4_address: "The bootstrap server has no TCP address over IPv4" };
/** One side's TCP port state in words. */
export function tcpLine(t) {
  const h = t?.home;
  if (!h) return TCP_SUSPENDED.no_home;
  const N = secs(Math.max(0, +h.restore_in_s || 0));
  switch (h.state) {
    case "ok": return h.listening ? "Ready" : "Not open to the bootstrap server now";
    case "up": return "Restored";
    case "kept_duplicate": return `Ready. A second connection to the server closes in ${N}`;
    case "waiting_lock": return `Locked after a close, back in ${N}`;
    case "dialling": return "Restoring now…";
    case "retrying": return h.why === "final_attempt" ? `Still locked, a last try in ${N}` : `Still locked, tries again in ${N}`;
    case "gave_up": return `Still locked 5 minutes after the close. Tries again in ${N} or after a network change`;
    case "suspended": return TCP_SUSPENDED[h.why] || "Resting";
    default: return "";
  }
}
const tcpState = (t) => (t?.home ? t.home.state : "suspended");
function tcpRow(n) {
  const by = n.punch?.tcp_repair_by_side || {}, sides = Object.keys(by).filter((k) => by[k] && typeof by[k] === "object").sort((a, b) => (a === "provider" ? -1 : b === "provider" ? 1 : 0));
  if (!sides.length) return "";
  const rank = (s) => { const i = TCP_ORDER.indexOf(tcpState(by[s])); return i < 0 ? TCP_ORDER.length : i; };
  const worst = [...sides].sort((a, b) => rank(a) - rank(b))[0];
  const line = tcpLine(by[worst]);
  const full = [html`<div>After this device closes a connection, the system holds its port for a while (about 30 s on macOS, 2 min on Windows). Until the connection from the port is back, direct connection attempts use QUIC.</div>`];
  if (sides.length > 1) for (const s of sides) { const port = by[s].listen_port_v4; full.push(html`<div>${SIDE_NAME[s] || s}${port ? ` (port ${port})` : ""}: ${tcpLine(by[s])}.</div>`); }
  const sum = (path) => sides.reduce((a, s) => a + (+path.reduce((v, k) => v?.[k], by[s]) || 0), 0);
  const restored = sum(["counters", "restores_ok"]);
  full.push(html`<div>Restored ${restored} ${restored === 1 ? "time" : "times"} since the app's network side last started.</div>`);
  const held = sum(["guard", "refused_already_connected"]) + sum(["guard", "refused_busy"]) + sum(["guard", "refused_locked"]) + sum(["guard", "refused_by_system"]);
  if (held > 0) full.push(html`<div>${held} connection ${held === 1 ? "try" : "tries"} held back to keep the port free.</div>`);
  return html`<dt>TCP port</dt><dd>${moreLine("network.tcp-port-note", line, html`${full}`, "the TCP port")}</dd>`;
}

function punchesRow(n) {
  const c = n.counters || {}, pc = n.punch?.counters;
  if (!pc) return `${c.dcutr_successes ?? 0} worked, ${c.dcutr_failures ?? 0} failed`;
  const ok = pc.ok || {}, worked = (+ok.quic_v4 || 0) + (+ok.quic_v6 || 0) + (+ok.tcp || 0) + (+ok.other || 0), failed = +pc.failed || 0;
  const full = [html`<div>Direct: QUIC v4 ${ok.quic_v4 || 0}, QUIC v6 ${ok.quic_v6 || 0}, TCP ${ok.tcp || 0}.${ok.other ? ` Another way: ${ok.other}.` : ""}</div>`];
  if (failed > 0) {
    const by = Object.entries(pc.by_reason || {}).filter(([, v]) => +v > 0).sort((a, b) => b[1] - a[1]);
    if (by.length) full.push(html`<div>Stayed on a relay: ${by.map(([k, v]) => `${REASON_SHORT[k] || REASON_SHORT.other} ${v}`).join(", ")}.</div>`);
  }
  const latest = [...(n.punch.peers || [])].sort((a, b) => (b.at_unix_ms || 0) - (a.at_unix_ms || 0)).slice(0, 3);
  if (latest.length) full.push(html`<div>Latest:${latest.map((e) => html`<div>${clock(e.at_unix_ms)} · ${shortId(e.peer_id)} · ${e.result === "direct" ? `direct over ${PUNCH_TRANSPORT[e.transport] || "—"}` : `stayed on a relay: ${REASON_SHORT[e.reason] || REASON_SHORT.other}`}</div>`)}</div>`);
  const retry = n.punch.retry_by_side || {}, rs = Object.values(retry).filter((r) => r && typeof r === "object");
  if (rs.length) {
    const started = rs.reduce((a, r) => a + (+r.counters?.rounds_started || 0), 0), direct = rs.reduce((a, r) => a + (+r.counters?.rounds_direct || 0), 0);
    full.push(html`<div>Tries: ${started}, ${direct} went direct.</div>`);
    const st = new Map();
    for (const r of rs) for (const e of r.peers || []) { const s = e.state; if (s === "waiting" || s === "paused" || s === "stopped") { const have = st.get(e.peer_id); if (!have || have === "waiting") st.set(e.peer_id, s); } }
    const count = (s) => [...st.values()].filter((v) => v === s).length;
    const parts = [[count("waiting"), "waiting for another try"], [count("paused"), "paused"], [count("stopped"), "stopped"]].filter(([k]) => k > 0).map(([k, w]) => `${k} ${w}`);
    if (parts.length) full.push(html`<div>Now: ${parts.join(", ")}.</div>`);
  }
  full.push(html`<div>Counted since the app's network side last started. A direct IPv6 path that forms before a direct connection attempt begins isn't counted.</div>`);
  return moreLine("network.punches-note", `${worked} worked, ${failed} failed`, html`${full}`, "hole punches");
}

function thisComputer(f) {
  const n = f.n;
  if (!n) return html`<div class="panel pad col"><h3>This device</h3><span class="sm sub">Not on the network yet. Its addresses and reachability show here once the app connects: when you chat or share.</span><dl class="kv sm"><dt>Clock</dt><dd>${clockText(null)}</dd></dl></div>`;
  const od = n.on_demand || {};
  const ext = (n.external_addrs || []).filter((a) => !a.includes("/p2p-circuit")), viaRelay = (n.external_addrs || []).length - ext.length;
  const listen = n.listen_addrs || [];
  const lines = (list, max) => html`${list.slice(0, max).map((a, i) => html`${i ? html`<br>` : ""}${wrapAddr(a)}`)}${list.length > max ? html`<br><span class="dim">and ${list.length - max} more</span>` : ""}`;
  const reachable = f.reach === "public" ? "Yes (public address)" : f.reach === "unknown" ? "Not known yet" : f.reach === "relay" ? "No: behind a router. A relay passes connections on" : "No: behind a router";
  return html`<div class="panel pad col"><h3>This device</h3><dl class="kv sm"><dt>Reachable from outside</dt><dd>${reachable}</dd><dt>Router type (IPv4)</dt><dd>${routerTypeText(n.punch?.router)}</dd><dt>IPv6</dt><dd>${ipv6Row(n)}</dd><dt>External address</dt><dd class="mono">${ext.length ? lines(ext, 4) : html`<span class="dim">None confirmed</span>`}${viaRelay ? html`<br><span class="dim">and ${viaRelay} through a relay</span>` : ""}</dd>${n.punch ? html`<dt>Direct-path addresses</dt><dd>${offersRow(n)}</dd>` : ""}${tcpRow(n)}<dt>Listening on</dt><dd>${listen.length ? html`<button class="lnk nm-more" data-act="toggle" data-arg="netListen" aria-expanded="${S.netListen ? "true" : "false"}">${plural(listen.length, "address", "addresses")}${ic("chev", "sm")}</button>` : html`<span class="dim">Nothing yet</span>`} <span class="dim">${f.sharingOn ? "the sharing side of the app" : "the chat side of the app"}</span>${listen.length && S.netListen ? html`<div class="mono nm-listen">${lines(listen, 12)}</div>` : ""}</dd><dt>Directory role</dt><dd>${n.kad_server_mode ? "Server" : "Client"} · ${n.kad_routing_peers ?? 0} routing peers</dd><dt>Relay places held</dt><dd>${(n.relay_reservations || []).length}</dd><dt>Hole punches</dt><dd>${punchesRow(n)}</dd><dt>When idle</dt><dd>${od.idle ? "Resting now. " : ""}${moreLine("network.idle-note", "Closes its connections after 3 minutes without use, if it only chats.", "A device that only chats closes its connections after 3 minutes without use and re-reads the model list every few minutes. No peers is then normal; the next question reconnects.", "when a device is idle")}${od.catalogue_age_s != null ? html`<div>The model list was last read ${secs(od.catalogue_age_s)} ago (${plural(od.catalogue_models || 0, "model")}).</div>` : ""}</dd><dt>Clock</dt><dd>${clockText(n)}</dd></dl></div>`;
}
/** Connections made since the node started, by how (the status counts each rung of the ladder). */
function howConnected(f) {
  const t = f.n?.counters?.tier_connect_success || {};
  const rows = [["Direct, IPv6", (t.direct_quic_v6 || 0) + (t.direct_tcp_v6 || 0)], ["Direct, IPv4", (t.direct_quic_v4 || 0) + (t.direct_tcp_v4 || 0)], ["Relay", t.relay || 0]];
  const total = rows.reduce((a, r) => a + r[1], 0);
  return html`<div class="panel pad col"><h3>How connections were made</h3>${total ? rows.map((r) => html`<div class="col tight"><div class="row nw sm"><span class="grow">${r[0]}</span><span class="num">${r[1]}</span></div><div class="prog"><i style="width:${r1((r[1] / total) * 100)}%"></i></div></div>`) : html`<span class="sm sub">No connections yet.</span>`}${total ? html`<span class="xs dim">Counted since the app's network side last started.</span>` : ""}</div>`;
}
function netHealth(f) {
  const figs = [[f.n ? f.peers.length : "—", "peers connected"], [f.n ? f.direct : "—", "direct"], [f.n ? f.relayed : "—", "through a relay"],
    [{ public: "Open", relay: "Behind a router", private: "Behind a router", unknown: "Not known yet", off: "—" }[f.reach], "how others reach you"],
    [f.n && f.boots.length ? `${f.bootsUp.length} of ${f.boots.length}` : "—", "bootstrap servers connected"]];
  return html`<div class="figs">${figs.map((v) => html`<div class="panel fig"><div class="v" style="${String(v[0]).length > 6 ? "font-size:18px;padding-top:6px" : ""}">${v[0]}</div><div class="l">${v[1]}</div></div>`)}</div>
 ${netMap(f)}
 ${serversPanel(f)}
 <div class="split aside-col"><div class="col wide">${thisComputer(f)}</div>
  <div class="col wide">${howConnected(f)}
   ${S.doc.stage ? "" : html`<button class="btn out" data-act="doctor">${ic("pulse")}Run a connection check</button>`}</div></div>${S.doc.stage ? doctorPanel() : ""}`;
}

// ── peers ──
function transportOf(p) {
  const out = [];
  if (p.quic_direct_v6) out.push("QUIC v6");
  if (p.quic_direct_v4) out.push("QUIC v4");
  if (p.tcp_direct) out.push("TCP");
  return out.join(", ");
}
/** Which side of this app a connection is on, from the status's `sides`: [words, tooltip]. */
export function sideOf(p) {
  const s = Array.isArray(p?.sides) ? p.sides : [], sh = s.includes("provider"), ch = s.includes("gateway");
  if (sh && ch) return ["Sharing and chat", "Connected to both sides of this app: the side that shares your models and the side you chat from"];
  if (sh) return ["Sharing", "Connected to the side of this app that shares your models"];
  if (ch) return ["Chat", "Connected to the side of this app you chat from"];
  return ["", "Not reported"];
}
function netPeers(f) {
  const pf = S.pf, q = (S.peerq || "").trim().toLowerCase();
  const rep = repByLibp2p(), models = {};
  for (const p of [...(f.n?.known_providers || []), ...(snap?.card_providers || [])]) { const l = (models[p.libp2p_peer_id] ||= []); const m = displayModelName(p.model_id); if (m && !l.includes(m)) l.push(m); }
  const rows = f.peers.map((p) => ({ id: p.peer_id, p, path: p.path || "", transport: transportOf(p), conns: `QUIC over IPv6: ${p.quic_direct_v6 || 0} · QUIC over IPv4: ${p.quic_direct_v4 || 0} · TCP: ${p.tcp_direct || 0} · relayed: ${p.tcp_relay || 0}`, models: models[p.peer_id] || [], rep: rep[p.peer_id], side: sideOf(p) }))
    .filter((r) => (pf === "all" || r.path === pf) && (!q || [r.id, r.path, r.transport, r.side[0], ...r.models].join(" ").toLowerCase().includes(q)));
  const limit = Math.max(10, +S.peerLimit || 10), shown = rows.slice(0, limit);
  const none = !f.n ? empty("users", "No peers yet", "Chat or share to connect, then peers appear here.")
    : !f.peers.length ? (f.all.length ? empty("users", "Only infrastructure is connected", "Waiting for peers on the network.") : f.idle ? empty("moon", "Resting", "This device closed its connections after 3 minutes without use. Your next question reconnects.") : empty("users", "No peers connected yet", "Connecting."))
    : empty("search", "No peers match", "Try another filter or search.");
  const repTone = (v) => (v >= 66 ? "color:var(--ok)" : v >= 40 ? "color:var(--warn)" : "color:var(--ink3)");
  return html`<div class="row"><div class="row tight">${[["all", "All"], ["direct", "Direct"], ["relay", "Relay"], ["mixed", "Mixed"]].map(([k, l]) => html`<button class="chip" aria-pressed="${pf === k ? "true" : "false"}" data-act="set" data-arg="${"pf=" + k}">${l}</button>`)}</div><span class="grow"></span><div class="srch" style="width:220px">${ic("search", "sm")}<input class="inp" id="peerq" data-bind="peerq" data-filter value="${S.peerq || ""}" placeholder="Search peers" aria-label="Search peers" autocomplete="off" spellcheck="false"></div></div>
 <div class="panel tw">${shown.length ? html`<table><thead><tr><th>Peer</th><th title="Which side of this app the peer is connected to: the side that shares your models, the side you chat from, or both">Connected to</th><th>Path</th><th>Transport</th><th>Models</th><th>Region</th><th class="n" title="Earned by the answers this device got from it. Empty until you have used it.">Reputation</th><th class="n">Round trip</th><th></th></tr></thead><tbody>${shown.map((r) => html`<tr><td class="mono" title="${r.id}">${shortId(r.id)}</td><td class="sm" title="${r.side[1]}">${r.side[0] || NONE}</td><td>${r.path ? (r.path === "relay" && relayReason(r.id) ? html`<span title="${relayReason(r.id)}">${pill("Relay", "warn")}</span>` : pill(r.path[0].toUpperCase() + r.path.slice(1), r.path === "direct" ? "ok" : r.path === "relay" ? "warn" : "")) : NONE}</td><td class="sm" title="${r.conns}">${r.transport || "—"}</td><td class="mname" style="font-weight:400">${r.models.length ? r.models.join(", ") : html`<span class="dim" title="No model is known to be shared from this peer id (a peer's chat side has an id of its own)">—</span>`}</td><td class="sm">${regionCell(r.p, undefined, f)}</td><td class="n" style="${r.rep == null ? "" : repTone(r.rep)}">${r.rep == null ? NONE : Math.round(r.rep)}</td><td class="n">${rttCell(r.p)}</td><td class="act"><button class="ib sm" data-act="pop" data-arg="${"peermenu|" + r.id + "|280"}" title="More" aria-label="More">${ic("more", "sm")}</button></td></tr>`)}</tbody></table>` : none}</div>
 ${blocked.length ? html`<div class="panel pad col tight"><div class="row"><h3 class="grow">Blocked peers</h3><span class="sm sub">They can't connect to this device, and it never asks them for answers.</span></div>${blocked.map((id) => html`<div class="row nw"><span class="mono grow" title="${id}">${shortId(id)}</span><button class="btn sm out" data-act="peerUnblock" data-arg="${id}" ${busy.peer ? html`disabled` : ""}>Unblock</button></div>`)}</div>` : ""}
 <div class="row"><span class="sm sub grow">${rows.length > shown.length ? `${shown.length} of ${plural(rows.length, "peer")}` : plural(rows.length, "peer")}. </span><span class="sm">${DBIP}</span>${rows.length > shown.length ? html`<button class="btn sm out" data-act="peerMore">Show more${ic("chev", "sm")}</button>` : ""}</div>
 ${moreNote("network.peers-note", html`${f.sharingOn ? html`Peers connected to either side of this app are listed, the side that shares your models and the side you chat from; “Connected to” says which. ` : ""}OpenHydra's own servers and your bootstrap servers are infrastructure and are listed under Health, not here. A region is shown for peers connected directly (${DBIP}). One on your local network shows “Local network” and one at this device's own address “This device”: neither has a place on a map. A relayed one's address isn't visible: it shows the region of the relay it comes through, never a place of its own.`, { name: "the Peers list" })}`;
}

// ── directory ──
/** How long ago the newest of `provs`' records was made ("2 min ago"); "—" when none carries a time. */
function lastSeen(provs) {
  const newest = Math.max(0, ...provs.map((p) => p.updated_unix_ms || 0));
  if (!newest) return html`<span class="dim" title="The record carries no time (this device's own model, or a card)">—</span>`;
  const ago = Math.max(0, (Date.now() - newest) / 1000);
  return ago < 45 ? "just now" : `${secs(ago)} ago`;
}
function netDir(f) {
  const n = f.n, known = n?.known_models || [], provs = n?.known_providers || [], od = n?.on_demand || {};
  const gone = n?.recently_withdrawn || [];
  const lan = state?.settings?.lan_discovery !== false;
  const mesh = n?.gossip_mesh_peers, topic = n?.gossip_topic_peers;
  return html`<div class="row"><span class="sm sub grow">What this device knows about who serves which model.</span><button class="btn sm out" data-act="netRefreshModels" ${busy.refresh || !f.anyOn ? html`disabled` : ""} title="${f.anyOn ? "Read the network's model list from a bootstrap server now" : "Chat or share first"}">${ic("redo")}Refresh the model list</button><button class="btn sm out" data-act="netAnnounce" ${busy.announce || !f.sharingOn ? html`disabled` : ""} title="${f.sharingOn ? "Tell the network about the models you share now, instead of at the next announcement" : "Start sharing first"}">${ic("upl")}Announce my models now</button></div>
 <div class="panel tw">${known.length ? html`<table><thead><tr><th>Key</th><th>Kind</th><th class="n">Providers</th><th title="When the newest record of it was made, by its provider's own clock">Last seen</th></tr></thead><tbody>${known.map((m) => html`<tr><td class="mono" title="${displayModelName(m)}">/openhydra/model/${displayModelName(m)}/&lt;peer id&gt;</td><td class="sm">provider</td><td class="n">${provs.filter((p) => p.model_id === m).length || 1}</td><td class="sm sub">${lastSeen(provs.filter((p) => p.model_id === m))}</td></tr>`)}</tbody></table>` : empty("compass", "No records yet", n ? "Records appear as this device learns who serves which model." : "Chat or share to connect, then records appear here.")}</div>
 <div class="g2"><div class="panel pad col"><h3>How models are found</h3><dl class="kv sm"><dt>Local network</dt><dd>${lan ? "On" : "Off"}: finds peers on your Wi-Fi at once</dd><dt>Directory (DHT)</dt><dd>${n ? `${n.kad_routing_peers ?? 0} routing peers · ${n.kad_server_mode ? "server" : "client"} mode` : "Not running"}</dd><dt>Word of mouth (gossip)</dt><dd>${!n ? "Not running" : Array.isArray(mesh) ? `${plural(mesh.length, "mesh peer")} on the provider topic${Array.isArray(topic) ? `, ${topic.length} subscribed` : ""}` : "Not reported"}</dd><dt>Bootstrap registry</dt><dd>Asked “who serves X” when a model is named${od.catalogue_age_s != null ? `. The model list was read ${secs(od.catalogue_age_s)} ago: ${plural(od.catalogue_models || 0, "model")}` : ""}</dd></dl></div>
 <div class="panel pad col"><h3>Recently withdrawn</h3><div class="sm sub">${moreLine("network.withdrawn-note", "Models whose owners stopped sharing.", "They leave lists at once instead of timing out.", "recently withdrawn models")}</div>${gone.length ? html`<div class="row tight">${gone.map((m) => html`<span class="pill"><span class="mname" style="font-size:11px">${displayModelName(m)}</span></span>`)}</div>` : html`<span class="sm dim">None just now.</span>`}</div></div>`;
}

// ── logs ──
// One ring of lines for sharing (the provider) and one for chat (the gateway), 200 lines each.
// Warnings from the network layer (libp2p, QUIC) are routine on real networks: folded away unless
// asked for, and dimmed then, so they don't read as faults.
const NOISY = /\b(WARN|DEBUG)\b.*\b(libp2p|quinn|quinn_udp|yamux|multistream|kad|mdns|netlink)\b/i;
// A line starts with its time (the app stamps the helper's plain status lines when it reads them);
// the level word after it is optional. A timed line without one is plain information.
const LOG_LINE = /^\s*(?:(\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-][\d:]+)?)\s+)?(?:(ERROR|WARN|INFO|DEBUG|TRACE)\s+)?(.*)$/;
/** One log line: `{ t, lv, msg }` (t: unix ms or null; lv: "" only for a line with neither time nor level). */
export function parseLogLine(line) {
  // The helper's own tracing lines carry microseconds (".123456Z"): kept to milliseconds, which
  // every webview's Date.parse reads.
  const m = LOG_LINE.exec(line), t = m && m[1] ? Date.parse(m[1].replace(/(\.\d{3})\d+/, "$1")) : NaN;
  if (!m || (!m[1] && !m[2])) return { t: null, lv: "", msg: line };
  // The helper starts its plain status lines with its own name; the column beside them already says which helper.
  return { t: isNaN(t) ? null : t, lv: m[2] || "INFO", msg: m[3].replace(/^openhydra-agent: /, "") };
}
function logLines(src) {
  const raw = (src === "provider" ? state?.provider?.logs : state?.gateway?.logs) || [];
  let last = -Infinity;
  return raw.map((line) => {
    const p = parseLogLine(line);
    if (p.t != null) last = p.t;
    // A line without a time of its own (from an older app) sorts with the one before it.
    return { src, raw: line, t: p.t, k: last, lv: p.lv, msg: p.msg };
  });
}
/** Both logs as one, oldest first, by each line's time (each log keeps its own order). */
function mergedLogs() {
  const a = logLines("provider"), b = logLines("gateway"), out = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) out.push(j >= b.length || (i < a.length && a[i].k <= b[j].k) ? a[i++] : b[j++]);
  return out;
}
function netLogs() {
  const src = S.logSrc, q = (S.logq || "").trim().toLowerCase();
  const all = src === "provider" || src === "gateway" ? logLines(src) : mergedLogs();
  const match = q ? all.filter((l) => (l.src + " " + l.raw).toLowerCase().includes(q)) : all;
  const hidden = S.logWarn ? 0 : match.filter((l) => NOISY.test(l.raw)).length;
  const rows = (S.logWarn ? match : match.filter((l) => !NOISY.test(l.raw))).reverse();   // newest first
  const verbose = pendingVerbose ?? !!state?.settings?.verbose_logs;
  const line = (l, i) => {
    const body = html`<span class="d">${l.t == null ? "        " : clock(l.t)}</span>  <span class="${l.lv === "ERROR" ? "e" : l.lv === "WARN" ? "w" : "p"}">${l.lv.padEnd(5)}</span> <span class="d">${l.src.padEnd(8)}</span> ${l.msg}`;
    return html`${i ? "\n" : ""}${NOISY.test(l.raw) ? html`<span class="d" title="A routine network-layer line">${body}</span>` : body}`;
  };
  return html`<div class="row"><div class="row tight">${[["all", "All"], ["gateway", "Chat (gateway)"], ["provider", "Sharing (provider)"]].map(([k, l]) => html`<button class="chip" aria-pressed="${src === k ? "true" : "false"}" data-act="set" data-arg="${"logSrc=" + k}">${l}</button>`)}</div><span class="grow"></span><div class="srch" style="width:220px">${ic("search", "sm")}<input class="inp" id="logq" data-bind="logq" data-filter value="${S.logq || ""}" placeholder="Filter lines" aria-label="Filter lines" autocomplete="off" spellcheck="false"></div><span title="More detail in the logs. Applies after the local API, and sharing if it is on, restart.">${chkAct(verbose, "netVerbose", "", "Detailed")}</span><button class="btn sm out" data-act="netExportLogs" ${busy.exportLogs ? html`disabled` : ""} title="${"Save both logs as one file, in a place you choose. " + LOGS_HOLD}">${ic("dl")}Export</button></div>
 <div class="term" style="min-height:240px;max-height:440px" data-scroll="netlogs">${rows.length ? rows.map(line) : html`<span class="d">${all.length ? (q ? `No lines match “${S.logq.trim()}”.` : "No lines to show: only routine network warnings so far.") : "No log lines yet."}</span>`}</div>
 <div class="row sm sub">${q && all.length ? html`<span>${match.length} of ${all.length} lines match “${S.logq.trim()}”.</span>` : ""}<span>${S.logWarn ? "Showing routine network warnings, dimmed." : hidden ? `${plural(hidden, "routine network warning")} hidden (the network layer retrying; nothing is wrong).` : "No routine network warnings hidden."}</span>${S.logWarn || hidden ? html`<button class="lnk" data-act="toggle" data-arg="logWarn">${S.logWarn ? "Hide them" : "Show"}</button>` : ""}<span class="grow"></span><span title="${LOGS_HOLD}">${LOGS_HOLD}</span></div>`;
}

// ── the screen ──
// The clock reading and the places are asked for after the screen is painted, never while it is
// drawn: the screen shows at once and fills them in as the answers arrive (live test 2026-12-07,
// "Show advanced details" seemed to freeze the window). Only the tabs that show them ask.
let askQueued = false;
function askAfterPaint(tab) {
  if (askQueued || (tab !== "health" && tab !== "peers")) return;
  askQueued = true;
  setTimeout(() => {
    askQueued = false;
    if (!S.adv || S.screen !== "network") return;
    if (S.netTab === "health") ensureSkew();
    ensurePlaces(facts());
  }, 0);
}
UI.screens.network = () => {
  const f = facts(), t = S.netTab;
  if (S.adv) askAfterPaint(t);
  return html`<div class="pg"><div class="ph"><div><h2>Network</h2><p>Whether this device can reach the network, and how.</p></div></div>
 ${netHero(f)}${!S.adv ? netPlain(f) : html`${tabs("netTab", tabItems(NET_TABS, { peers: html` <span class="pill" style="height:18px">${f.peers.length}</span>` }))}${t === "peers" ? netPeers(f) : t === "dir" ? netDir(f) : t === "logs" ? netLogs() : t === "doctor"
    ? (S.doc.stage ? doctorPanel() : html`<div class="panel">${empty("pulse", "Run a connection check", "Six tests of how this device reaches the network.", html`<button class="btn sm pri" data-act="doctor">Run the check</button>`, "Six tests: the local API, the internet, the bootstrap servers, whether others can reach you, whether models are listed, and one short test question to a model another peer shares.", "network.check-empty")}</div>`)
    : netHealth(f)}`}</div>`;
};

// A peer's menu. Its address (to keep it as a starting point) comes from the status row.
UI.pops.peermenu = (id) => {
  const p = (snap?.network?.peers || []).find((x) => x.peer_id === id);
  const canPin = !!bootstrapAddr(p);
  return html`${connSection(p)}<button class="mi" data-act="copy" data-arg="${id || ""}">${ic("copy")}Copy peer id</button>
    <button class="mi" data-act="peerGroups" data-arg="${id || ""}">${ic("users")}Groups in common</button>
    <button class="mi" data-act="peerBootstrap" data-arg="${id || ""}" ${canPin ? "" : html`disabled`} title="${canPin ? "Add its address to your bootstrap servers, so the app also starts from it next time" : "No direct address is known for this peer (it is reached through a relay)"}">${ic("pin")}Use as a bootstrap</button>
    <hr><button class="mi" data-act="peerDisconnect" data-arg="${id || ""}" title="Close this device's connections with it now. Either side may connect again.">${ic("x")}Disconnect</button>
    <button class="mi bad" data-act="peerBlock" data-arg="${id || ""}">${ic("eyeoff")}Block this peer</button>`;
};
/** The multiaddr to list a peer under as a bootstrap: a direct address it can be dialled at, a public one if there is one, ending in its id. */
function bootstrapAddr(p) {
  const addrs = (p?.addrs || []).filter((a) => !a.includes("/p2p-circuit"));
  if (!addrs.length) return "";
  const lan = (a) => /^\/ip4\/(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|127\.|169\.254\.)/.test(a) || /^\/ip6\/(::1|f[cd]|fe80)/i.test(a);
  const pick = addrs.find((a) => !lan(a)) || addrs[0];
  return pick.includes("/p2p/") ? pick : `${pick}/p2p/${p.peer_id}`;
}
UI.modals.peergroups = (arg) => {
  const g = S.peerGroups || {};
  const rows = g.id === arg ? g.list : null;
  return { t: "Groups in common", b: html`<p class="sm sub mono" title="${arg || ""}">${shortId(arg)}</p>${rows == null ? html`<div class="row nw dim"><span class="spin"></span>Reading your groups…</div>`
      : rows.length ? html`<div class="col tight">${rows.map((r) => html`<div class="row nw">${ic("users")}<div class="grow"><b>${r.label || "Unnamed group"}</b><div class="sm sub">${r.their_role === "owner" ? "This peer owns the group; you are a member." : "A member of this group, which you own."}</div></div><span class="mono dim xs">${r.fingerprint}</span></div>`)}</div>`
      : moreP("network.peergroups-none", html`None that this device's records show.`, html`A fellow member of a group someone else owns isn't known here: only the owner sees who the members are.`, { cls: "sub", name: "groups in common" })}`,
    f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">Close</button>` };
};

// ── actions ──
Object.assign(UI.acts, {
  // The connection check: ask the local API, try the internet, re-read the status and judge what
  // it says, then send one short question to a model.
  doctor: async () => {
    if (S.doc.stage === "run") return false;
    S.doc = { stage: "run", n: 0 };
    if (S.adv) S.netTab = S.netTab === "health" ? "health" : "doctor";
    render();
    let apiOk = false, internet = null;
    try { apiOk = !!(await call("gateway_health")); } catch { apiOk = false; }
    S.doc = { stage: "run", n: 1, step: "Trying the internet…" }; render();
    try { internet = await call("internet_check"); } catch { internet = null; }
    await refreshState(); await refreshStatus();
    const res = checks(apiOk, facts(), internet);
    // The test question: only when there is a model to ask, and the local API to ask through. It goes
    // to a model another peer shares (testCandidates), never through `openhydra/auto`.
    let q;
    if (!apiOk) q = { skipped: "The local API isn't answering, so there is nothing to send it through." };
    else if (!netModels().length) q = { skipped: "No model is listed yet, so there is nobody to ask." };
    else {
      // With payment channels on (or not known to be off), a priced peer would be paid: read who
      // asks a price, and leave them out. Prices that can't be read then mean nothing is sent.
      let channels = true, prices = null, noPrices = false;
      try { channels = !!(await call("channel_settings"))?.enabled; } catch { channels = true; }
      if (channels) {
        const read = async () => { try { return await call("model_prices"); } catch { return null; } };
        prices = await read();
        // The gateway answers with what it knows and asks the rest in the background: once more, shortly.
        if (prices?.refreshing) { S.doc = { stage: "run", n: res.length, step: "Reading the prices peers ask…" }; render(); await new Promise((r) => setTimeout(r, 4000)); prices = (await read()) || prices; }
        noPrices = !prices;
      }
      const { list, why: none } = noPrices ? { list: [], why: "" } : testCandidates({ prices, channels });
      if (noPrices) q = { skipped: "Payment channels may be on, and the prices peers ask couldn't be read. This check never pays, so it asked no model." };
      else if (!list.length) q = { skipped: NO_CANDIDATE[none] || NO_CANDIDATE.none };
      else {
        q = await askTestQuestion(list, { onTry: (c, i) => { S.doc = { stage: "run", n: res.length, step: `Asking ${displayModelName(c.model)} one short question${i ? ` (try ${i + 1} of ${Math.min(TEST_TRIES, list.length)})` : ""}…` }; render(); } });
      }
    }
    res.push(questionLine(q));
    S.doc = { stage: "done", n: res.length, res, at: Date.now() };
  },
  netCredit: () => call("open_external", { url: "https://db-ip.com" }).catch((e) => failToast("Couldn't open the link", e)),
  // ── one peer ──
  peerGroups: async (id) => {
    S.pop = null; S.peerGroups = { id, list: null }; S.modal = { name: "peergroups", arg: id };
    render();
    try { S.peerGroups = { id, list: (await call("groups_with_peer", { peer: id })) || [] }; }
    catch (e) { S.modal = null; failToast("Couldn't read your groups", e); }
  },
  peerBootstrap: async (id) => {
    const p = (snap?.network?.peers || []).find((x) => x.peer_id === id), addr = bootstrapAddr(p);
    if (!addr) { toast("No direct address is known for this peer."); return; }
    if (!state?.settings) { toast("Still loading. Try again in a moment"); return; }
    const have = state.settings.bootstraps || [];
    if (have.some((b) => b.includes(id))) { toast("It is already one of your bootstrap servers."); return; }
    // The address on its own line, wrapping between its parts so it stays inside the dialog.
    const body = html`<p>Its address is added to your bootstrap servers (Settings, Network), so the app also starts from it next time. It then counts as a server here, not a peer.</p><p class="mono sm" style="overflow-wrap:anywhere;margin:0">${wrapAddr(addr)}</p>`;
    if (!(await confirmAsk({ title: "Use this peer as a bootstrap?", body, yes: "Add it" }))) return;
    try {
      await call("save_settings", { settings: { ...state.settings, bootstraps: [...have, addr], device_name: deviceName } });
      toast("Added. It is used from the next start of the app's network side.");
    } catch (e) { failToast("Couldn't add it", e); }
    await refreshState().catch(() => {});
  },
  peerDisconnect: async (id) => {
    if (busy.peer) return false;
    busy.peer = true; render();
    try {
      const closed = await call("disconnect_peer", { peer: id });
      toast(closed ? "Disconnected. It may connect again; block it to keep it out." : "There was no connection with it to close.");
      await refreshStatus();
    } catch (e) { failToast("Couldn't disconnect", e); } finally { busy.peer = false; }
  },
  peerBlock: async (id) => {
    if (busy.peer) return false;
    if (!(await confirmAsk({ title: "Block this peer?", body: `It won't be able to connect to this device, and this device won't connect to it or ask it for answers. Its connections are closed now. You can unblock it in Settings › Trust and safety. ${shortId(id)}`, yes: "Block", danger: true }))) return;
    busy.peer = true; render();
    try { blocked = (await call("block_peer", { peer: id })) || []; toast("Blocked."); await refreshStatus(); }
    catch (e) { failToast("Couldn't block it", e); } finally { busy.peer = false; }
  },
  peerUnblock: async (id) => {
    if (busy.peer) return false;
    busy.peer = true; render();
    try { blocked = (await call("unblock_peer", { peer: id })) || []; toast("Unblocked. It may connect again."); }
    catch (e) { failToast("Couldn't unblock it", e); } finally { busy.peer = false; }
  },
  peerMore: () => { S.peerLimit = (+S.peerLimit || 10) + 10; },
  // The provider announces at most once every 15 s: within that it answers "recent", and the
  // message says when another announce can be asked for.
  netAnnounce: async () => {
    if (busy.announce) return false;
    busy.announce = true; render();
    try {
      const r = await call("announce_now");
      if (r?.announce === "recent") toast(`Your models were announced ${r.seconds_ago} s ago; you can announce again in ${r.retry_in} s`, { ms: 4000 });
      else toast("Announcing your models now");
    } catch (e) { failToast("Announce failed", e); } finally { busy.announce = false; }
  },
  netRefreshModels: async () => {
    if (busy.refresh) return false;
    busy.refresh = true; render();
    try {
      const n = await call("refresh_models");
      toast(`Model list updated: ${n} model${n === 1 ? "" : "s"} on the network`);
      await refreshStatus();   // show the fresh list now, not at the next status read
    } catch (e) { failToast("Refresh failed", e); } finally { busy.refresh = false; }
  },
  netExportLogs: async () => {
    if (busy.exportLogs) return false;
    busy.exportLogs = true; render();
    try {
      await exportLogsFlow();
    } finally { busy.exportLogs = false; }
  },
  // "Detailed": the verbose_logs setting. Each side of the app reads it when it starts.
  netVerbose: async () => {
    if (busy.verbose) return false;
    // Never save before the first state read: the payload would reset every other setting.
    if (!state?.settings) { toast("Still loading. Try again in a moment"); return; }
    const on = !(pendingVerbose ?? !!state.settings.verbose_logs);
    busy.verbose = true; pendingVerbose = on; render();
    try {
      await call("save_settings", { settings: { ...state.settings, verbose_logs: on, device_name: deviceName } });
      toast(`Saved · restart the gateway${state?.provider?.status?.running ? " and restart sharing" : ""} to apply`);
    } catch (e) { failToast("Save failed", e); }
    await refreshState().catch(() => {});
    pendingVerbose = null; busy.verbose = false;
  },
});
