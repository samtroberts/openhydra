// Hole-punch reliability plan, phase 0 (20 Dec 2026). The status now carries a `punch` block (what
// this device would offer in a hole punch, each peer's last punch, counters), and the agent calls a
// failed address test "unreachable" where it used to say "symmetric". The page shows none of the
// punch block (a peer's addresses go to the exported log file only, owner's decision 13), and the
// Health panel's "Router type" no longer prints the agent's word: the kind of router is not measured
// yet (work item E measures it), so it says so. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-punch-status-1220.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const net = await import("../ui/app/s-network.js");
const state = await import("../ui/state.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const settle = () => new Promise((r) => setTimeout(r, 0));
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/<[^>]+>/g, " ").replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/\s+/g, " ");

async function network(tab) {
  S.adv = true; S.screen = "network"; S.netTab = tab;
  str(UI.screens.network());
  await settle();
  return str(UI.screens.network());
}

/** The Health panel's "Router type" value. */
async function routerType() {
  const page = plain(await network("health"));
  const m = page.match(/Router type \(IPv4\) (.*?) IPv6 /);
  assert.ok(m, page.slice(0, 400));
  return m[1].trim();
}

/** Run `f` with fields of the status's `network` replaced (the page reads `snap`), then put them back. */
async function withNetwork(fields, f) {
  const n = state.snap.network;
  const saved = Object.fromEntries(Object.keys(fields).map((k) => [k, n[k]]));
  Object.assign(n, fields);
  try {
    return await f();
  } finally {
    Object.assign(n, saved);
  }
}
const withNat = (nat) => withNetwork({ nat: { ...state.snap.network.nat, ...nat } }, routerType);

test("Router type says the kind is not measured yet, whatever the agent's address test says", async () => {
  assert.equal(net.ROUTER_TYPE, "Not known yet");
  assert.equal(await routerType(), "Not known yet");
  for (const nat_type of ["unreachable", "symmetric", "open", "unknown", ""]) {
    assert.equal(await withNat({ nat_type }), "Not known yet", nat_type);
  }
  const page = plain(await network("health"));
  assert.doesNotMatch(page, /Router type \(IPv4\) (unreachable|symmetric|cone|unknown)\b/);
});

test("nat_type symmetric without measurement reads Not measured yet, and unreachable still means behind a router", async () => {
  const reach = (nat_type) =>
    withNetwork({ autonat_private: false, relay_reservations: [], nat: { ...state.snap.network.nat, nat_type, is_public: false } }, async () =>
      plain(await network("health")).match(/Reachable from outside (.*?) Router type \(IPv4\)/)[1].trim());
  // Today's word and the one older helpers send: both a failed dial-back, so "behind a router".
  assert.equal(await reach("unreachable"), "No: behind a router");
  assert.equal(await reach("symmetric"), "No: behind a router");
  assert.equal(await reach("unknown"), "Not known yet");
});

test("the page shows none of the punch block: no peer's addresses, no offers", async () => {
  const p = state.snap.network.punch;
  assert.ok(p && p.peers.length && p.offers.length, "the stand-in carries a punch block");
  const addrs = [
    ...p.offers.map((o) => o.addr),
    ...p.peers.flatMap((e) => [...e.offered_by_peer, ...e.offered_here, ...e.tried.map((t) => t.addr)]),
  ];
  for (const tab of ["health", "peers", "dir", "logs", "doctor"]) {
    const page = await network(tab);
    for (const a of addrs) assert.ok(!page.includes(a), `${tab} shows ${a}`);
    assert.ok(!page.includes("203.0.113.77"), `${tab} shows the peer's IP address`);
  }
});

test("the Hole punches row is unchanged in form", async () => {
  const page = plain(await network("health"));
  assert.match(page, /Hole punches \d+ worked, \d+ failed/);
});

test("the new words follow the copy rules", () => {
  for (const s of [net.ROUTER_TYPE]) {
    assert.doesNotMatch(s, /\b(we|our|us)\b/i, s);
    assert.doesNotMatch(s, /\b(for now|not built|coming soon|planned)\b/i, s);
    assert.ok(s.length <= 40, "one short line");
  }
});
