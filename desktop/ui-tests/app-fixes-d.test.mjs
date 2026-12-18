// Fixes from the 7 Dec 2026 live test, part D (Network, Private groups, Settings): what Settings says
// about bootstrap servers, clearing the device name, the map's and the Peers table's reasons for not
// placing a computer, a server's region, wrapping long addresses, plain errors next to the field, and
// one Invite button on a group's page. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-fixes-d.test.mjs`.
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
const str = (m) => markupString(html`${m}`);
// Entities and the address-wrapping <wbr> out of the way, for matching words.
const plain = (s) => s.replace(/<wbr>/g, "").replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const settingsNet = () => { S.settingsOpen = true; S.prefTab = "network"; return plain(str(UI.settingsSheet())); };
const field = (key, value) => ({ dataset: { key }, value, blur() {} });
const net = async (tab) => {
  S.adv = true; S.screen = "network"; S.netTab = tab;
  S.mapAbout = true; S.netListen = true;   // "About this map" and the addresses, as opened
  str(UI.screens.network());
  await settle(); await settle();
  return plain(str(UI.screens.network()));
};
async function withSettings(patch) { mk.saved = { ...(mk.saved || {}), ...patch }; await live.refreshState(); }

test("D1: Settings says which bootstrap servers are used, in every case", async () => {
  const keep = st.state.builtin_bootstraps;
  try {
    await withSettings({ bootstraps: [], public_network: true });
    st.state.builtin_bootstraps = 0;
    let s = settingsNet();
    assert.match(s, /no bootstrap server built in and none is listed, so only computers on your local network are found: OpenHydra's public servers and relays aren't used/);
    assert.doesNotMatch(s, /add one here to join the public network/, "the old text, which the backend no longer matches");
    st.state.builtin_bootstraps = 8;
    s = settingsNet();
    assert.match(s, /added to OpenHydra's own \(8 addresses built into this version\)/);
    st.state.builtin_bootstraps = 0;
    await withSettings({ bootstraps: ["/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWAbcdefghijkmnopqrstuvwxyz1"] });
    assert.match(settingsNet(), /no bootstrap server built in, so only the ones listed here are used/);
    await withSettings({ public_network: false });
    assert.match(settingsNet(), /This is a private deployment/);
  } finally { st.state.builtin_bootstraps = keep; await withSettings({ public_network: true, bootstraps: ["/dns4/bootstrap-us.openhydra.co/tcp/4001"] }); S.settingsOpen = false; }
});

test("D1: Settings doesn't contradict Health when the running node still uses bootstrap servers", async () => {
  const keep = st.state.builtin_bootstraps;
  try {
    await withSettings({ bootstraps: [], public_network: true });
    st.state.builtin_bootstraps = 0;
    st.snap.network.bootstrap_ids = ["12D3KooWEL"];   // as a node that fell back on OpenHydra's own says
    const s = settingsNet();
    assert.match(s, /Right now this computer still uses \d+ bootstrap servers?/);
    assert.match(s, /Restart the local API/);
    st.state.builtin_bootstraps = 4;
    assert.doesNotMatch(settingsNet(), /Right now this computer still uses/, "no warning when the settings explain the servers");
  } finally { delete st.snap.network.bootstrap_ids; st.state.builtin_bootstraps = keep; await withSettings({ bootstraps: ["/dns4/bootstrap-us.openhydra.co/tcp/4001"] }); S.settingsOpen = false; }
});

test("D2: the device name can be cleared: it saves empty and the default name shows again", async () => {
  await UI.acts.prefText("Sam’s MacBook Air TEST", null, field("device_name", ""));
  assert.equal(mk.saved.device_name, "Sam’s MacBook Air TEST");
  assert.equal(st.deviceName, "Sam’s MacBook Air TEST");
  await UI.acts.prefText("   ", null, field("device_name", ""));
  assert.equal(mk.saved.device_name, "", "an empty name is saved, not the old one");
  assert.equal(st.deviceName, "Sam’s MacBook Air", "the computer's own name is used again");
  S.settingsOpen = true; S.prefTab = "general";
  assert.match(str(UI.settingsSheet()), /id="pf-device"[^>]*value="Sam’s MacBook Air"/);
  S.settingsOpen = false;
});

test("D9: a bootstrap address that isn't one is explained next to the field, and what was typed stays", async () => {
  const before = JSON.stringify(mk.saved?.bootstraps ?? null);
  const r = await UI.acts.prefText("not-a-real-address", null, field("bootstraps", ""));
  assert.equal(r, undefined, "nothing saved");
  assert.equal(JSON.stringify(mk.saved?.bootstraps ?? null), before);
  let s = settingsNet();
  await settle();   // (a field isn't saved while the screen is being drawn)
  assert.match(s, /“not-a-real-address” isn't a bootstrap server address\. An address looks like \/ip4\/1\.2\.3\.4\/tcp\/4001\/p2p\/12D3KooW…/);
  assert.match(s, /<textarea[^>]*id="pf-boots"[^>]*aria-invalid="true"[^>]*>not-a-real-address<\/textarea>/, "the typed text is kept in the field");
  assert.doesNotMatch(s, /multiaddr/, "no jargon");
  // The backend refuses one the app let through: the same, in words, next to the field.
  await settle();
  mk.saveError = "bootstrap address isn't a multiaddr like /ip4/1.2.3.4/tcp/4001/p2p/12D3Koo…: /ip4/1.2.3.4/tcp/4001/p2p/12D3KooWAbcdefghijkmnopqrstuvwxyz1";
  try { assert.equal(await UI.acts.prefText("/ip4/1.2.3.4/tcp/4001/p2p/12D3KooWAbcdefghijkmnopqrstuvwxyz1", null, field("bootstraps", "")), false); }
  finally { delete mk.saveError; }
  s = settingsNet();
  assert.match(s, /“\/ip4\/1\.2\.3\.4\/tcp\/4001\/p2p\/12D3KooWAbcdefghijkmnopqrstuvwxyz1” isn't a bootstrap server address/);
  assert.match(s, />\/ip4\/1\.2\.3\.4\/tcp\/4001\/p2p\/12D3KooWAbcdefghijkmnopqrstuvwxyz1<\/textarea>/);
  assert.doesNotMatch(s, /Save failed/);
  // Fixing it (here: emptying the field) clears the message.
  await settle();
  await UI.acts.prefText("", null, field("bootstraps", ""));
  assert.doesNotMatch(settingsNet(), /isn't a bootstrap server address/);
  S.settingsOpen = false;
  await withSettings({ bootstraps: ["/dns4/bootstrap-us.openhydra.co/tcp/4001"] });
});

test("D9: joining with text that isn't an invitation says so next to the field, and keeps the text", async () => {
  S.gj.invite = "garbage"; S.gj.busy = false;
  await UI.acts.groupJoinInvite();
  S.modal = { name: "groupjoin" };
  let m = plain(str(UI.modals.groupjoin().b));
  assert.match(m, /That isn't an invitation link\. A link starts with openhydra:invite:/);
  assert.match(m, /<textarea[^>]*id="gj-invite"[^>]*aria-invalid="true"[^>]*>garbage<\/textarea>/);
  assert.doesNotMatch(m, /crypto error/);
  S.gj.invite = "openhydra:invite:YWJj";
  await UI.acts.groupJoinInvite();
  m = plain(str(UI.modals.groupjoin().b));
  assert.doesNotMatch(m, /isn't an invitation link/, "a good link clears the message");
  assert.match(m, /Asked to join Acme lab/);
  S.modal = null;
});

test("D4: the map and the Peers table say why a direct computer has no place: this computer, or the local network", async () => {
  const n = st.snap.network, keepPeers = n.peers, keepReserve = n.relay_reservations, keepBoot = n.bootstrap_ids;
  const ownGw = st.state?.gateway?.status?.peer_id;
  try {
    n.relay_reservations = []; n.bootstrap_ids = [];
    n.peers = [
      { peer_id: "12D3KooWLanPeer0000000000000Xzfof8", path: "direct", quic_direct_v4: 1, direct_ips: ["192.168.0.5"], rtt_ms: 4 },
      { peer_id: "12D3KooWLoopPeer000000000000x15uV9", path: "direct", tcp_direct: 1, direct_ips: ["127.0.0.1"], rtt_ms: 1 },
    ];
    netMod.forgetPlaces();
    const health = await net("health");
    assert.doesNotMatch(health, /reached through a relay, so their addresses aren't visible/, "the old, wrong reason");
    assert.match(health, /None of the connected computers can be placed: 1 is on your local network, which has no place on a map; 1 is this same computer/);
    const peers = await net("peers");
    assert.match(peers, />Local network</);
    assert.match(peers, />This computer</);
    assert.match(peers, /One on your local network shows “Local network” and one at this computer's own address “This computer”/);
    // A relayed one still says why, and the sentence counts each reason.
    n.peers.push({ peer_id: "12D3KooWRelayed00000000000000abcdef", path: "relay", tcp_relay: 1 });
    // (18 Dec: a relayed computer is shown at its relay; one whose relay isn't known says so.)
    assert.match(await net("health"), /1 is reached through a relay whose place isn't known, so it isn't shown/);
    if (ownGw) {
      n.peers = [{ peer_id: ownGw, path: "direct", tcp_direct: 1, direct_ips: ["10.0.0.9"] }];
      // Finding C (8 Dec): the app's own other side isn't a peer at all, so it isn't listed.
      assert.doesNotMatch(await net("peers"), new RegExp(`title="${ownGw}"`), "this app's own chat side, by its peer id");
    }
  } finally { n.peers = keepPeers; n.relay_reservations = keepReserve; n.bootstrap_ids = keepBoot; netMod.forgetPlaces(); }
});

test("D4: a bootstrap server is placed by its listed address when the status gives none it is connected on", async () => {
  const n = st.snap.network, keepPeers = n.peers;
  try {
    // The node counts a link to one of OpenHydra's relays as relayed, so no direct_ips: the address
    // it is known under places it.
    n.peers = keepPeers.map((p) => (p.peer_id === "12D3KooWEL" ? { ...p, direct_ips: [], addrs: ["/ip4/45.79.190.172/tcp/4001"] } : p));
    netMod.forgetPlaces();
    const health = await net("health");
    const row = /<tr><td class="mono sm"[^>]*title="12D3KooWEL"[\s\S]*?<\/tr>/.exec(health);
    assert.ok(row, "the bootstrap's row");
    assert.doesNotMatch(row[0], /<td class="sm"><span class="dim"[^>]*>—<\/span><\/td>/, "a region, not a dash");
    assert.match(row[0], /title="About: /);
  } finally { n.peers = keepPeers; netMod.forgetPlaces(); }
});

test("D5: the places and the clock are asked for after the screen is drawn, not while", async () => {
  const src = readFileSync(new URL("../ui/app/s-network.js", import.meta.url), "utf8");
  const screen = src.slice(src.indexOf("UI.screens.network = () =>"), src.indexOf("// A peer's menu."));
  assert.doesNotMatch(screen, /ensureSkew\(\)|ensurePlaces\(/, "the draw itself calls neither");
  assert.match(src, /setTimeout\(\(\) => \{\s*askQueued = false;/, "they run after the paint");
  netMod.forgetPlaces();
  S.adv = true; S.screen = "network"; S.netTab = "peers";
  const first = plain(str(UI.screens.network()));
  assert.doesNotMatch(first, />Austin, United States</, "the first draw doesn't wait for the places");
  await settle(); await settle();
  assert.match(plain(str(UI.screens.network())), />Austin, United States</, "they fill in once the answer is in");
});

test("D6: the Models column is filled from the providers the app knows, keyed by peer id", async () => {
  const peers = await net("peers");
  const row = /<tr><td class="mono" title="12D3KooWM2qsVg5WbR6Asusn2XN7">[\s\S]*?<\/tr>/.exec(peers);
  assert.ok(row);
  assert.match(row[0], /tinyllama/);
});

test("D12: long addresses wrap between their parts, in Health, the server table and the bootstrap dialog", async () => {
  assert.equal(str(netMod.wrapAddr("/ip4/127.0.0.1/tcp/4111")), "/ip4/127.0.0.1<wbr>/tcp/4111");
  assert.equal(str(netMod.wrapAddr("/ip4/192.168.0.5/udp/4001/quic-v1/p2p/12D3KooWCq")), "/ip4/192.168.0.5<wbr>/udp/4001/quic-v1<wbr>/p2p/12D3KooWCq");
  S.adv = true; S.screen = "network"; S.netTab = "health"; S.netListen = true;
  const health = str(UI.screens.network());
  assert.match(health, /<div class="mono nm-listen">\/ip4\/0\.0\.0\.0<wbr>\/udp\/4111/);
  assert.match(health, /<th title="Whether this server holds a relay place for this computer">Relay place<\/th>/, "a shorter last-but-one header, so the table fits");
  const adding = UI.acts.peerBootstrap("12D3KooWM2qsVg5WbR6Asusn2XN7");
  await settle();
  const body = str(S.confirm.body);
  assert.match(body, /<p class="mono sm" style="overflow-wrap:anywhere;margin:0">\/ip4\/49\.36\.7\.9<wbr>\/udp\/4111/, "the address on its own line, wrapping inside the dialog");
  UI.acts.confirmNo(); await adding;
});

test("a group's page shows one Invite button", async () => {
  S.gc.name = "Fix D group"; S.gc.busy = false;
  await UI.acts.groupCreate();
  assert.ok(S.groupId, "the new group is open");
  S.modal = null; S.screen = "groups"; S.groupTab = "members";
  const invites = (m) => (m.match(/data-arg="groupinvite\|/g) || []).length;
  let page = str(UI.screens.groups());
  assert.equal(invites(page), 1, "no members: the empty list's button, alone");
  assert.match(page, /No members yet[\s\S]*data-arg="groupinvite\|/);
  S.groupTab = "settings";
  page = str(UI.screens.groups());
  assert.equal(invites(page), 1, "another tab: the header's");
});
