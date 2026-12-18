// The Network screen's map, 18 Dec 2026: "you" placed by the address the servers see when none is
// confirmed; OpenHydra's own servers as infrastructure, never peers, drawn as diamonds; a computer
// reached through a relay shown at its relay, never at a place of its own; lines from "you", a star
// of this computer's own connections. Against the stand-in backend's real status shapes. Run with
// `node --test desktop/ui-tests/app-network-map-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const netMod = await import("../ui/app/s-network.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const mk = globalThis.window.__ohMock;
const settle = () => new Promise((r) => setTimeout(r, 0));
const plain = (s) => s.replace(/<wbr>/g, "").replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const page = async (tab) => {
  S.adv = true; S.screen = "network"; S.netTab = tab;
  if (!page.brief) { S.mapAbout = true; S.netListen = true; }   // the full account ("About this map") and the addresses, as opened
  markupString(html`${UI.screens.network()}`);   // the first draw asks where the addresses are
  await settle(); await settle(); await settle();
  return plain(markupString(html`${UI.screens.network()}`));
};
/** The map's panel alone. */
const mapPanel = (health) => health.slice(health.indexOf("<h3>Where the network is</h3>"), health.indexOf("Bootstrap and relay servers"));
const NETCUP = "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua";
const RELAYED = "12D3KooWEzegXr4qcjEW3WT";
/** Set stand-in switches (and settings), read the status again, forget the places learned. */
async function setup(sw = {}, saved = null) {
  for (const k of ["noConfirmedAddr", "observed", "netcup", "relayVia", "manyPeers"]) delete mk[k];
  Object.assign(mk, sw);
  mk.saved = { ...(mk.saved || {}), bootstraps: ["/dns4/bootstrap-us.openhydra.co/tcp/4001"], public_network: true, ...(saved || {}) };
  await live.refreshState(); await live.refreshStatus();
  netMod.forgetPlaces();
}
const reset = () => setup();

// ── 1. "you" ──
test("you: by the address a server sees when none is confirmed, said as about and never as an address", async () => {
  try {
    await setup({ noConfirmedAddr: true });
    const health = await page("health"), map = mapPanel(health);
    assert.match(health, /External address<\/dt><dd class="mono"><span class="dim">None confirmed</, "the confirmed-address line is unchanged");
    assert.match(map, /<g class="nm-you"><title>You: about [^<]+, by the address a server this computer is connected to sees it at\. That isn't a confirmed address<\/title>/);
    assert.match(map, /You: about [^.]+, by the address a server this computer is connected to sees it at\. That isn't a confirmed address\./, "the same in the words under the map");
    assert.doesNotMatch(health, /49\.36\.1\.2/, "the observed address is never shown, anywhere on the screen");
    assert.equal(netMod.mapNow().me.from, "observed");
  } finally { await reset(); }
});

test("you: a confirmed public address still wins over what the servers see", async () => {
  try {
    // The confirmed one (49.…) and the observed one (16.…) are in different countries in the stand-in.
    await setup({ observed: { ip: "16.1.1.1", servers: 3, peers: 4 } });
    const map = mapPanel(await page("health"));
    assert.match(map, /<title>You: about Austin, United States, by this computer's confirmed public address<\/title>/);
    assert.doesNotMatch(map, /<title>You: about Bengaluru/, "the observed place isn't used");
    assert.equal(netMod.mapNow().me.from, "confirmed");
  } finally { await reset(); }
});

test("you: one computer's word alone isn't used; two agreeing are; none is nothing", async () => {
  try {
    await setup({ noConfirmedAddr: true, observed: { ip: "16.1.1.1", servers: 0, peers: 1 } });
    let map = mapPanel(await page("health"));
    assert.doesNotMatch(map, /class="nm-you"/, "one peer's claim places nothing");
    assert.match(map, /You aren't placed: this computer has no confirmed public address, and no server has said where it sees it\./);
    assert.equal(netMod.mapNow().me, null);
    await setup({ noConfirmedAddr: true, observed: { ip: "16.1.1.1", servers: 0, peers: 2 } });
    map = mapPanel(await page("health"));
    assert.match(map, /<title>You: about Bengaluru, India, by the address 2 connected computers agree they see it at\. That isn't a confirmed address<\/title>/);
    await setup({ noConfirmedAddr: true, observed: null });
    map = mapPanel(await page("health"));
    assert.doesNotMatch(map, /class="nm-you"/, "nothing to go by: no place, as before");
  } finally { await reset(); }
});

// ── 2. OpenHydra's own servers ──
test("a built-in server is infrastructure: never a peer or counted as one, also when Settings lists none", async () => {
  try {
    for (const bootstraps of [["/dns4/bootstrap-us.openhydra.co/tcp/4001"], []]) {
      await setup({}, { bootstraps });
      assert.ok(st.snap.network.peers.some((p) => p.peer_id === NETCUP), "the status lists the netcup server among its connections");
      assert.ok(st.infraPeerIds().has(NETCUP), `infrastructure (Settings lists ${bootstraps.length})`);
      const peers = await page("peers");
      assert.doesNotMatch(peers, new RegExp(`title="${NETCUP}"`), "not in the Peers list");
      const shown = Number(/data-arg="netTab=peers">Peers <span class="pill"[^>]*>(\d+)</.exec(peers)[1]);
      const all = st.snap.network.peers.filter((p) => !st.infraPeerIds().has(p.peer_id) && !live.ownPeerIds().has(p.peer_id)).length;
      assert.equal(shown, all, "the Peers count leaves it out");
      assert.equal(live.net().peers, all, "and so does the status bar");
      const health = await page("health");
      const row = new RegExp(`<tr><td class="mono sm"[^>]*title="${NETCUP}"[\\s\\S]*?</tr>`).exec(health);
      assert.ok(row, "in the servers table");
      assert.match(row[0], /<span class="pill" title="One of OpenHydra's own servers, built into the app">OpenHydra<\/span>/);
      assert.match(row[0], /Connected/);
      const map = mapPanel(health);
      assert.match(map, /<g class="nm-server"><title>[^<]*: an OpenHydra server(; \d+ computers? through this relay)?<\/title><rect /, "on the map as a server, a diamond");
      assert.match(map, /fill="var\(--c3\)"/, "in the servers' colour");
      assert.match(map, /servers? shown as (a diamond|diamonds): OpenHydra's own and your bootstrap servers\./);
      assert.match(map, /<span class="row nw tight"><svg[^>]*><rect[^>]*fill="var\(--c3\)"\/><\/svg>servers<\/span>/, "the legend says so");
    }
    // Even announcing a model doesn't make one of OpenHydra's servers a peer.
    st.snap.network.known_providers.push({ model_id: "x:1b", openhydra_peer_id: "oh_x", libp2p_peer_id: NETCUP });
    assert.ok(st.infraPeerIds().has(NETCUP));
  } finally { await reset(); }
});

test("a private deployment: OpenHydra's servers aren't used, and nothing about them changes", async () => {
  try {
    await setup({}, { public_network: false });
    assert.deepEqual(st.snap.network.openhydra_servers, [], "the node names none");
    assert.doesNotMatch(await page("health"), /OpenHydra's own and your bootstrap servers|>OpenHydra<\/span>/);
    // A status that still names them (it shouldn't) changes nothing either.
    st.snap.network.openhydra_servers = [NETCUP];
    st.snap.network.peers.unshift({ peer_id: NETCUP, path: "direct", tcp_direct: 1, direct_ips: ["85.209.48.209"] });
    assert.ok(!st.infraPeerIds().has(NETCUP), "not taken for infrastructure");
    assert.match(await page("peers"), new RegExp(`title="${NETCUP}"`), "a computer like any other there");
  } finally { await reset(); }
});

// ── 3. relayed computers ──
test("a computer reached through a relay is shown at its relay, never at a place of its own", async () => {
  try {
    await setup();
    const peers = await page("peers");
    const row = new RegExp(`<tr><td class="mono" title="${RELAYED}">[\\s\\S]*?</tr>`).exec(peers)[0];
    assert.match(row, /<span title="Reached through the relay 12D3KooWEL, which is about in Austin, United States\. This computer's own address isn't visible, so where it is isn't known\.">Through a relay in Austin, United States<\/span>/);
    assert.doesNotMatch(row, /About: /, "no place of its own");
    const m = netMod.mapNow();
    const relayMark = m.spots.find((s) => s.kind === "server" && s.labels.includes("Austin, United States"));
    assert.ok(relayMark && relayMark.via >= 1, "the relay's mark carries it");
    const viaTotal = m.spots.reduce((a, s) => a + s.via, 0);
    const relayed = st.snap.network.peers.filter((p) => p.path === "relay" && !(p.direct_ips || []).length && !st.infraPeerIds().has(p.peer_id)).length;
    assert.equal(viaTotal, relayed, "every relayed computer is at a relay");
    assert.equal(m.spots.filter((s) => s.kind === "peer").reduce((a, s) => a + s.peers, 0), m.placed, "and none at a computer's mark of its own");
    const map = mapPanel(await page("health"));
    assert.match(map, /<title>Austin, United States: an OpenHydra server; \d+ computers? through this relay<\/title>/);
    assert.match(map, /\d+ computers are reached through relays, and shown at them: \d+ in Austin, United States, \d+ in /);
  } finally { await reset(); }
});

test("a relayed computer whose relay isn't placed, or isn't named, has no place either", async () => {
  try {
    await setup();
    st.snap.network.peers = st.snap.network.peers.map((p) => (p.peer_id === RELAYED ? { ...p, relayed_via: ["12D3KooWUnknownRelay"] } : p));
    let peers = await page("peers");
    let row = new RegExp(`<tr><td class="mono" title="${RELAYED}">[\\s\\S]*?</tr>`).exec(peers)[0];
    assert.match(row, /<span class="dim" title="Reached through the relay 12D3…nRelay, whose place isn't known; this computer's own address isn't visible">Through a relay<\/span>/);
    assert.match(mapPanel(await page("health")), /1 more is reached through a relay whose place isn't known, so it isn't shown/);
    await setup({ relayVia: false });
    peers = await page("peers");
    row = new RegExp(`<tr><td class="mono" title="${RELAYED}">[\\s\\S]*?</tr>`).exec(peers)[0];
    assert.match(row, /title="Reached through a relay, so its address isn't visible to this computer">—</, "an older status: as before");
  } finally { await reset(); }
});

// ── 4. lines ──
test("lines go from you only: solid to direct connections, dotted to a relay; none without you", async () => {
  try {
    await setup();
    let map = mapPanel(await page("health"));
    const solid = (map.match(/<path class="nm-ln" /g) || []).length, dotted = (map.match(/<path class="nm-ln nm-via" /g) || []).length;
    assert.ok(solid >= 2 && dotted >= 1, `solid ${solid}, dotted ${dotted}`);
    assert.ok(map.indexOf('class="nm-lines"') < map.indexOf('class="nm-peer"') && map.indexOf('class="nm-lines"') < map.indexOf('class="nm-you"'), "under the marks");
    assert.match(map, /<g class="nm-lines" aria-hidden="true">/);
    assert.match(map, /Lines from you: solid for a direct connection, dotted to the relay for computers reached through one\. Only this computer's own connections are known, so they make a star around you, not a map of the whole network\./);
    assert.match(map, /direct<\/span><span class="row nw tight">[\s\S]*?through a relay<\/span><span class="dim">your own connections only<\/span>/, "the legend says it is a star");
    const m = netMod.mapNow();
    for (const l of m.lines) assert.ok(l.kind === "direct" ? l.to.peers + l.to.servers > 0 : l.to.via > 0, "each line says what is there");
    await setup({ noConfirmedAddr: true, observed: null });
    map = mapPanel(await page("health"));
    assert.doesNotMatch(map, /nm-lines|<line class="nm-ln" |nm-via"|Lines from you/, "no lines when you have no place");
    assert.doesNotMatch(map, /your own connections only/);
    assert.deepEqual(netMod.mapNow().lines, []);
  } finally { await reset(); }
});

test("many marks: lines to the 20 with the most connections, and the words say how many have none", async () => {
  try {
    await setup({ manyPeers: 120 });
    await page("health");
    const m = netMod.mapNow();
    assert.ok(m.spots.length > netMod.MAP_LINE_CAP, `${m.spots.length} marks`);
    assert.equal(new Set(m.lines.map((l) => l.to.key)).size, netMod.MAP_LINE_CAP, "lines to 20 marks");
    const map = mapPanel(await page("health"));
    assert.match(map, new RegExp(`Lines go to the 20 marks with the most connections; ${m.capped} more marks? ha(s|ve) none\\.`));
    const weights = m.spots.map((s) => s.peers + s.servers + s.via).sort((a, b) => b - a);
    for (const l of m.lines) assert.ok(l.to.peers + l.to.servers + l.to.via >= weights[netMod.MAP_LINE_CAP - 1], "the biggest marks");
  } finally { await reset(); }
});

test("the lines are thin and quiet, and move only when the app's motion setting is on", () => {
  const css = readFileSync(new URL("../ui/app/s-network.css", import.meta.url), "utf8");
  assert.match(css, /\.nm \.nm-ln,[^{]*\{[^}]*stroke-width:1;[^}]*opacity:\.5/);
  const anim = css.split("\n").filter((l) => /animation:/.test(l));
  assert.ok(anim.length >= 1 && anim.every((l) => l.startsWith(':root[data-motion="on"]')), "every animation behind the motion setting");
});

// ── the status: local, and its shapes ──
test("the stand-in gives the node's shapes, and the node's status endpoint is loopback with a token", () => {
  const n = st.snap.network;
  assert.ok(Array.isArray(n.openhydra_servers));
  assert.deepEqual(Object.keys(n.observed_addr).sort(), ["ip", "peers", "servers"]);
  assert.ok(n.peers.some((p) => Array.isArray(p.relayed_via)));
  const types = readFileSync(new URL("../../network/src/types.rs", import.meta.url), "utf8");
  for (const f of ["pub relayed_via: Vec<String>", "pub openhydra_servers: Vec<String>", "pub observed_addr: Option<ObservedAddr>", "pub ip: String", "pub servers: u32", "pub peers: u32"]) assert.ok(types.includes(f), f);
  const main = readFileSync(new URL("../src-tauri/src/main.rs", import.meta.url), "utf8");
  assert.match(main, /"--status-bind"\.into\(\), format!\("127\.0\.0\.1:\{status\}"\)/, "bound to loopback");
  assert.match(main, /\.env\("OPENHYDRA_STATUS_TOKEN", status_token\(\)\)/, "with the app's token");
});

// ── The owner's five requests after seeing it in the real app (18 Dec 2026) ──
const briefPage = async (tab) => { page.brief = true; S.mapAbout = false; S.netListen = false; try { return await page(tab); } finally { page.brief = false; } };

test("under the map: a few words; the full account only behind About this map", async () => {
  await setup({ noConfirmedAddr: true });
  const short = mapPanel(await briefPage("health"));
  const line = (short.match(/<div class="row sm sub nm-brief"><span class="grow">([^<]*)<\/span>/) || [])[1] || "";
  assert.match(line, /^(\d+ computers?( and \d+ servers?)?|\d+ servers?) on the map( · \d+ [a-z' ]+)* · You: about [^·]+\.$/, line);
  assert.ok(line.length <= 140, `${line.length}: ${line}`);
  assert.match(short, /data-act="toggle" data-arg="mapAbout" aria-expanded="false">About this map/);
  const under = short.slice(short.indexOf("</svg>"));   // the words under the map (the "you" mark keeps its own tooltip)
  for (const long of [/That isn't a confirmed address/, /star around you/, /Worked out on this computer/, /shown as diamonds/]) assert.doesNotMatch(under, long);
  assert.match(short, /IP geolocation by DB-IP/, "the list's credit stays in view");
  const open = mapPanel(await page("health"));
  assert.match(open, /aria-expanded="true">About this map/);
  assert.match(open, /<p class="sm sub nm-about">[^<]*That isn't a confirmed address[^<]*star around you[^<]*Worked out on this computer; it is about right, not exact, and no address is sent anywhere\.<\/p>/);
  // Not on the network, and nobody to place: still one short line.
  await setup({ noConfirmedAddr: true, observed: null });
  assert.match(mapPanel(await briefPage("health")), /nm-brief"><span class="grow">[^<]*You aren't placed\.<\/span>/);
  await reset();
});

test("the map has the page's width: then the servers, then This computer; the addresses wait behind a chevron", async () => {
  await setup({ netcup: true });
  const h = await briefPage("health");
  const at = (s) => h.indexOf(s);
  assert.ok(at("<h3>Where the network is</h3>") > 0 && at("<h3>Where the network is</h3>") < at("Bootstrap and relay servers") && at("Bootstrap and relay servers") < at("<h3>This computer</h3>"), "map, servers, this computer");
  assert.ok(at('<div class="split aside-col">') > at("Bootstrap and relay servers"), "the map and the servers aren't in the two-column part");
  assert.match(h, /<dt>Listening on<\/dt><dd><button class="lnk nm-more" data-act="toggle" data-arg="netListen" aria-expanded="false">\d+ address(es)?/);
  assert.doesNotMatch(h, /nm-listen/, "no address until asked");
  const open = await page("health");
  assert.match(open, /aria-expanded="true">\d+ address(es)?.*<div class="mono nm-listen">\/ip[46]\//s);
  const css = readFileSync(new URL("../ui/app/s-network.css", import.meta.url), "utf8");
  assert.match(css, /\.chart\.nm\{width:100%;max-height:min\(62vh,560px\)\}/);
  await reset();
});

test("lines curve a little, both kinds, and a pulse runs along them only with motion on", async () => {
  await setup();
  const map = mapPanel(await page("health"));
  const paths = [...map.matchAll(/<path class="(nm-ln|nm-ln nm-via)" d="M([\d.-]+) ([\d.-]+) Q([\d.-]+) ([\d.-]+) ([\d.-]+) ([\d.-]+)"\/><path class="nm-pulse" d="[^"]+" pathLength="100"\/>/g)];
  assert.ok(paths.length >= 2, String(paths.length));
  assert.doesNotMatch(map.slice(map.indexOf('class="nm-lines"')), /<line /, "no straight line left");
  const rise = (p) => { const [x1, y1, cx, cy, x2, y2] = p.slice(2).map(Number), len = Math.hypot(x2 - x1, y2 - y1) || 1; return { len, off: Math.abs((x2 - x1) * (y1 - cy) - (x1 - cx) * (y2 - y1)) / len, up: (y1 + y2) / 2 - cy, left: (x1 + x2) / 2 - cx, flat: Math.abs(x2 - x1) < 0.05 }; };
  for (const p of paths) {
    const r = rise(p);
    assert.ok(r.len < 1 || (r.off > 0.5 && r.off <= (p[1] === "nm-ln" ? 26.5 : 40.5)), `a shallow curve: ${r.off} over ${r.len}`);
    // The hump is on top: the control point is above the middle of the line (to the left for a line straight up or down).
    assert.ok(r.len < 1 || (r.flat ? r.left > 0 : r.up > 0), `hump on top: ${JSON.stringify(r)}`);
  }
  // A relay's dotted line rises higher than a solid one of the same length would, so the two stay apart.
  const via = paths.find((p) => p[1] === "nm-ln nm-via");
  if (via) { const r = rise(via); assert.ok(r.len < 1 || r.off >= Math.min(40, r.len * 0.24) - 0.6, JSON.stringify(r)); }
  const css = readFileSync(new URL("../ui/app/s-network.css", import.meta.url), "utf8");
  assert.match(css, /\.nm \.nm-pulse\{display:none;/, "not drawn without motion");
  assert.match(css, /:root\[data-motion="on"\] \.nm \.nm-pulse\{display:inline;animation:nmpulse 4\.5s ease-in-out infinite\}/);
  assert.equal((css.match(/animation:/g) || []).length, (css.match(/:root\[data-motion="on"\][^{]*\{[^}]*animation:/g) || []).length, "every animation waits for the motion setting");
  await reset();
});

test("the held bootstrap is called Nearest only when no server here answers faster; otherwise In use", async () => {
  await setup({ netcup: true });
  const net = (await import("../ui/state.js")).snap.network;   // the status the page reads
  const other = net.peers.find((p) => p.peer_id === NETCUP);
  assert.ok(other, "an OpenHydra server is connected in the stand-in");
  // The held bootstrap: one of the servers in the table, connected.
  const id = (net.bootstrap_ids || [])[0] || "12D3KooWEL";
  let home = net.peers.find((p) => p.peer_id === id);
  if (!home) { home = { peer_id: id, path: "direct", tcp_direct: 1, direct_ips: [], rtt_ms: 1 }; net.peers.push(home); }
  const hadHome = net.home_bootstrap; net.home_bootstrap = id;
  const was = [home.rtt_ms, other.rtt_ms];
  try {
    home.rtt_ms = 238; other.rtt_ms = 43;
    let h = await briefPage("health");
    assert.match(h, /<span class="pill ok" title="[^"]*a server that isn't listed there can answer faster\.">In use<\/span>/);
    assert.doesNotMatch(h, />Nearest<\/span>/);
    home.rtt_ms = 20;
    h = await briefPage("health");
    assert.match(h, /<span class="pill ok" title="[^"]*No server here answers faster\.">Nearest<\/span>/);
    assert.doesNotMatch(h, />In use<\/span>/);
    home.rtt_ms = null;
    assert.match(await briefPage("health"), />In use<\/span>/, "not measured: not called nearest");
  } finally { [home.rtt_ms, other.rtt_ms] = was; net.home_bootstrap = hadHome; }
  await reset();
});

test("Settings is a gear: teeth around a hub, not rays", async () => {
  const { ICONS } = await import("../ui/icons.js").then((m) => ({ ICONS: m.ICONS || m.icons || m.default })).catch(() => ({}));
  const src = readFileSync(new URL("../ui/icons.js", import.meta.url), "utf8");
  const gear = (src.match(/gear:'([^']*)'/) || [])[1] || "";
  assert.match(gear, /^<path d="M[\d. L-]+Z"\/><circle cx="12" cy="12" r="3"\/>$/, "one closed outline and the hub");
  assert.equal((gear.match(/L/g) || []).length, 31, "eight teeth of four corners each");
  assert.doesNotMatch(gear, /M12 2v3/, "the old rays");
  const shell = readFileSync(new URL("../ui/app/shell.js", import.meta.url), "utf8");
  assert.match(shell, /ic\("gear"/, "the account row's Settings mark");
  void ICONS;
});

test("the land is the continents' shapes in small dots, drawn as one path", async () => {
  const w = await import("../ui/app/worldmap.js");
  assert.deepEqual([w.COLS, w.ROWS, w.CELL, w.TOP, w.W, w.H], [240, 88, 1.5, 75, 640, 235]);
  assert.ok(w.LAND.every((r) => /^[0-9a-f]{60}$/.test(r)), "88 rows of 240 cells");
  const land = (lat, lon) => { const c = Math.floor((lon + 180) / w.CELL), r = Math.floor((w.TOP - lat) / w.CELL); return !!(parseInt(w.LAND[r][c >> 2], 16) & (8 >> (c & 3))); };
  // Where nobody lives is land too (the old map, made from the city list, left these empty).
  for (const [name, lat, lon] of [["the Sahara", 23, 10], ["the Amazon", -3, -60], ["Siberia", 62, 100], ["central Australia", -25, 134], ["Greenland", 70, -40], ["Bengaluru", 12.97, 77.59], ["London", 51.5, -0.1], ["Tokyo", 35.7, 139.7]]) assert.ok(land(lat, lon), name);
  for (const [name, lat, lon] of [["the Atlantic", 30, -40], ["the Pacific", 0, -150], ["the Indian Ocean", -20, 75], ["the Arabian Sea", 15, 65]]) assert.ok(!land(lat, lon), name);
  assert.ok(w.LAND_DOTS.length > 6000 && w.LAND_DOTS.length < 7500, String(w.LAND_DOTS.length));
  assert.match(w.LAND_PATH, /^(M[\d.]+ [\d.]+h\.01)+$/);
  assert.equal((w.LAND_PATH.match(/M/g) || []).length, w.LAND_DOTS.length);
  await setup();
  const map = mapPanel(await page("health"));
  assert.equal((map.match(/<path class="nm-land" d="M/g) || []).length, 1, "one element for the land");
  assert.ok(map.indexOf('class="nm-land"') < map.indexOf('class="nm-lines"'), "under the lines and the marks");
  assert.doesNotMatch(map, /<circle [^>]*r="1\.7"/, "no dot of its own left");
  const css = readFileSync(new URL("../ui/app/s-network.css", import.meta.url), "utf8");
  assert.match(css, /\.nm \.nm-land\{fill:none;stroke:var\(--line2\);stroke-width:1\.7;stroke-linecap:round\}/);
  const src = readFileSync(new URL("../ui/app/worldmap.js", import.meta.url), "utf8");
  assert.match(src, /Natural Earth's land outline \(`ne_110m_land\.geojson`, public domain/, "where the shapes come from is written down");
  await reset();
});
