// The Network view, wired (nothing in it is a "Planned" block any more): where computers are and
// the map, round trip, last seen, the six-test connection check, and what can be done about one
// peer (groups in common, use as a bootstrap, disconnect, block and unblock). Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-network-live.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const mk = globalThis.window.__ohMock;
const settle = () => new Promise((r) => setTimeout(r, 0));
const page = async (tab) => {
  S.adv = true; S.screen = "network"; S.netTab = tab;
  S.mapAbout = true; S.netListen = true;              // "About this map" and the addresses, as opened
  markupString(html`${UI.screens.network()}`);        // the first draw asks where the addresses are
  await settle(); await settle();
  return markupString(html`${UI.screens.network()}`);
};
const PEER = "12D3KooWM2qsVg5WbR6Asusn2XN7";
// As page(), after forgetting what the screen learned about places (as when the app restarts).
const netMod = await import("../ui/app/s-network.js");
const pageFresh = async (tab) => { netMod.forgetPlaces(); return page(tab); };

test("nothing in the Network view is a Planned block", async () => {
  const src = readFileSync(new URL("../ui/app/s-network.js", import.meta.url), "utf8");
  assert.doesNotMatch(src, /planned\w*\(/, "no planned(), plannedInline() or plannedScreen() left");
  for (const tab of ["health", "peers", "dir", "logs", "doctor"]) assert.doesNotMatch(await page(tab), /class="(st )?planned/, tab);
});

test("peers and servers show a region and a round trip; relayed ones say why not", async () => {
  const peers = await page("peers");
  assert.match(peers, /<th>Region<\/th>/);
  assert.match(peers, /<th class="n">Round trip<\/th>/);
  assert.match(peers, /38 ms/, "the last ping's round trip");
  assert.match(peers, /title="Reached through the relay 12D3KooWEL, which is about in [^"]+">Through a relay in /, "a relayed one: its relay's region, said as the relay's (18 Dec)");
  assert.match(peers, /About: [A-Z][A-Za-zã ]+, [A-Z][A-Za-z. ]+, from the city list on this computer/, "the region and continent, on hover");
  assert.match(peers, />Austin, United States</, "to the city");
  assert.match(peers, /data-act="netCredit"[^>]*>IP geolocation by DB-IP</, "the list's credit, with its link, where its results show");
  const health = await page("health");
  assert.match(health, /212 ms/, "a server's round trip");
  assert.match(health, /Where the network is/);
  assert.match(health, /connected computers? placed/);
  assert.match(health, /<title>[^<]*: \d+ computers?<\/title>/, "a mark where computers are, saying where and how many");
  assert.match(health, /To the city, from the 2026-12 list\./);
  assert.ok(((health.match(/<path class="nm-land" d="([^"]+)"/) || [])[1] || "").split("M").length > 6000, "the dotted world: one path of small dots (18 Dec 2026)");
  assert.match(health, /IP geolocation by DB-IP/);
});

test("without the city list, regions are countries and the map says why", async () => {
  const world = await import("../ui/app/worldmap.js");
  assert.deepEqual(world.project(0, -180), [0, Math.round(world.H * (75 / 132) * 10) / 10], "the equator at the map's left edge");
  assert.equal(world.project(80, 0), null, "north of the map");
  assert.equal(world.project(NaN, 0), null);
  for (const [state, words] of [["fetching", /Fetching the city list from db-ip\.com \(about 59 MB\)/], ["waiting", /fetched shortly after the app starts/], ["failed", /couldn(&#39;|')t be fetched \(db-ip\.com couldn(&#39;|')t be reached\)/], ["off", /city-level locations are off/]]) {
    mk.cityList = state;
    const health = await pageFresh("health");
    assert.match(health, words, state);
    assert.doesNotMatch(await page("peers"), />Austin, United States</, state + ": no city is claimed");
    assert.match(await page("peers"), />United States</, state + ": the country still shows");
  }
  mk.cityList = "ready";
  assert.match(await pageFresh("health"), /To the city, from the 2026-12 list/);
});

test("the directory says when each record was last seen", async () => {
  const dir = await page("dir");
  assert.match(dir, /Last seen<\/th>/);
  assert.match(dir, /2 min ago/, "from the newest record's own time");
  assert.match(dir, /The record carries no time/, "a record without one says so");
});

test("the connection check runs six tests, the internet and a test question among them", async () => {
  await UI.acts.doctor();
  const res = S.doc.res.map((r) => r.s + " " + r.t);
  assert.equal(res.length, 6, res.join(" | "));
  assert.match(res[0], /^ok Local API answers/);
  assert.match(res[1], /^ok The internet is reachable/);
  assert.match(res[5], /^ok A test question was answered in [\d.]+ s/);
  const shown = await page("doctor");
  assert.match(shown, /opens one connection to openhydra\.co and sends nothing/);
  // Offline: the internet test says so, and the report carries every line.
  mk.offline = true;
  await UI.acts.doctor();
  assert.match(S.doc.res[1].t, /The internet isn't reachable/);
  assert.equal(S.doc.res[1].s, "bad");
  mk.offline = false;
  const shownBad = await page("doctor");
  const report = /data-act="copy" data-arg="([^"]*)"/.exec(shownBad)[1];
  assert.match(report, /\[bad\] The internet isn(&#39;|')t reachable/);
  assert.doesNotMatch(report, /planned/);
});

test("a peer's menu: groups in common, use as a bootstrap, disconnect, block", async () => {
  await live.refreshStatus();
  const menu = markupString(html`${UI.pops.peermenu(PEER)}`);
  for (const act of ["peerGroups", "peerBootstrap", "peerDisconnect", "peerBlock"]) assert.match(menu, new RegExp(`data-act="${act}" data-arg="${PEER}"`), act);
  assert.doesNotMatch(menu, /data-act="peerBootstrap"[^>]*disabled/, "a direct address is known for it");
  // A relayed peer has no address to keep.
  assert.match(markupString(html`${UI.pops.peermenu("12D3KooWEzegXr4qcjEW3WT")}`), /data-act="peerBootstrap"[^>]*disabled/);

  await UI.acts.peerGroups(PEER);
  assert.equal(S.modal?.name, "peergroups");
  const m = UI.modals.peergroups(PEER);
  assert.match(markupString(html`${m.b}`), /Roberts family/);
  assert.match(markupString(html`${m.b}`), /A member of this group, which you own/);
  await UI.acts.peerGroups("12D3KooWEzegXr4qcjEW3WT");
  assert.match(markupString(html`${UI.modals.peergroups("12D3KooWEzegXr4qcjEW3WT").b}`), /None that this computer's records show/);
  S.modal = null;

  // Use as a bootstrap: asks first, then adds its public address, ending in its id.
  const before = (await call("get_state")).settings.bootstraps.length;
  const adding = UI.acts.peerBootstrap(PEER);
  await settle();
  // (The body is markup: the address may wrap between its parts.)
  assert.match(markupString(html`${S.confirm.body}`).replace(/<wbr>/g, ""), /\/ip4\/49\.36\.7\.9\/udp\/4111\/quic-v1\/p2p\/12D3KooWM2qsVg5WbR6Asusn2XN7/, "the public address, not the 192.168 one");
  UI.acts.confirmYes(); await adding;
  const after = (await call("get_state")).settings.bootstraps;
  assert.equal(after.length, before + 1);
  assert.ok(after.at(-1).endsWith("/p2p/" + PEER));

  // Disconnect, then block (which asks first) and unblock.
  await UI.acts.peerDisconnect("12D3KooWPeer01abcd");
  assert.ok(S.toasts.some((t) => /Disconnected\. It may connect again/.test(t.msg)));
  const blocking = UI.acts.peerBlock("12D3KooWPeer04abcd");
  await settle();
  assert.match(S.confirm.title, /Block this computer\?/);
  UI.acts.confirmYes(); await blocking;
  assert.deepEqual(await call("blocked_peers"), ["12D3KooWPeer04abcd"]);
  const peers = await page("peers");
  assert.match(peers, /Blocked computers/);
  assert.match(peers, /data-act="peerUnblock" data-arg="12D3KooWPeer04abcd"/);
  await UI.acts.peerUnblock("12D3KooWPeer04abcd");
  assert.deepEqual(await call("blocked_peers"), []);
  assert.doesNotMatch(await page("peers"), /Blocked computers/);
});
