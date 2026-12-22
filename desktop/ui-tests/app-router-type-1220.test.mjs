// Hole-punch reliability plan, work item E (20 Dec 2026): the Health panel's "Router type" says the
// kind of router this device is behind, from the agent's `network.punch.router` (only verdicts two
// measurements agree on; `unknown` otherwise), in the words below. Nothing else on the page changes.
// Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-router-type-1220.test.mjs`.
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

async function routerType(router) {
  const n = state.snap.network;
  const saved = n.punch;
  n.punch = router === undefined ? undefined : { ...(saved || {}), router };
  try {
    S.adv = true; S.screen = "network"; S.netTab = "health";
    str(UI.screens.network());
    await settle();
    const page = plain(str(UI.screens.network()));
    const m = page.match(/Router type \(IPv4\) (.*?) IPv6 /);
    assert.ok(m, page.slice(0, 400));
    return m[1].trim();
  } finally {
    n.punch = saved;
  }
}

const WORDS = [
  ["unknown", "unknown", "Not known yet"],
  ["same_port", "same_port", "Ordinary: direct paths can form"],
  ["same_port", "per_destination", "Strict for TCP: direct paths over QUIC only"],
  ["per_destination", "same_port", "Strict for UDP: direct paths over TCP only"],
  ["per_destination", "per_destination", "Strict: direct paths can't form, peers use a relay"],
  ["unknown", "same_port", "Ordinary for TCP, UDP not known yet"],
  ["unknown", "per_destination", "Strict for TCP, UDP not known yet"],
  ["same_port", "unknown", "Ordinary for UDP, TCP not known yet"],
  ["per_destination", "unknown", "Strict for UDP, TCP not known yet"],
];

test("router type words for each kind", async () => {
  for (const [udp_mapping, tcp_mapping, words] of WORDS) {
    assert.equal(net.routerTypeText({ udp_mapping, tcp_mapping }), words, `${udp_mapping}/${tcp_mapping}`);
    assert.equal(await routerType({ udp_mapping, tcp_mapping, servers: 2 }), words, `${udp_mapping}/${tcp_mapping} on the page`);
  }
});

test("no punch block, or an older helper's, reads Not measured yet", async () => {
  assert.equal(await routerType(undefined), "Not known yet");
  assert.equal(await routerType({}), "Not known yet");
  assert.equal(net.routerTypeText(null), "Not known yet");
  assert.equal(net.routerTypeText({ udp_mapping: "symmetric", tcp_mapping: "cone" }), "Not known yet");
});

test("the router type words have no we and no roadmap words", () => {
  for (const [, , words] of WORDS) {
    assert.doesNotMatch(words, /\bwe\b|\bour\b|for now|not built|coming soon|today/i, words);
    assert.ok(words.length <= 60, words);
  }
});
