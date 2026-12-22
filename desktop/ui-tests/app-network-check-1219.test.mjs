// The connection check's test question (19 Dec 2026). The owner's report: connected to 2 peers,
// sharing off, 4 models listed; the check asked `openhydra/auto`, which in a device that owns a
// private group stays in that group, chose this device's own group model `qwen2.5:0.5b`, and ended in
// a red ✗ ("the group's provider is offline … nothing else was tried") while other peers served
// public models. Now the check names a text model another peer shares, leaves this device's own
// provider out, tries up to 3, never pays, and says plainly when only a private model, only this
// device's own, or nothing at all was there to ask. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-network-check-1219.test.mjs`.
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
const mk = globalThis.window.__ohMock;

const OWN = "12D3KooWQvXm4cAsusDEuXRH";            // this device's provider in the stand-in
const LLAMA = "12D3KooWPubLlama1bPeer", TINY = "12D3KooWPubTinyPeer22", QWEN = "12D3KooWEzegXr4qcjEW3WT";
const GROUP_OFFLINE = "gateway 503 card_provider_unavailable: qwen2.5:0.5b: the group's provider is offline (it couldn't be reached). This private model is never sent outside its group, so nothing else was tried.";
// Exactly the reported state, set before the app's first reading: sharing off; this device's only
// model `qwen2.5:0.5b`, shared only to its private groups; other peers serve public models; the
// gateway lists 4 models (the 3 public ones and the group model).
Object.assign(mk, {
  provider: false,
  deletedModels: ["tinyllama:latest", "llama3.2:1b"], extraOllama: ["qwen2.5:0.5b"],
  sharePolicy: { version: 3, mode: "list", models: ["qwen2.5:0.5b"], default_scope: "private", scopes: { "qwen2.5:0.5b": "private" } },
  servers: [{ model: "llama3.2:1b", id: LLAMA, route: "direct" }, { model: "tinyllama:latest", id: TINY, route: "relayed" }, { model: "qwen2.5:7b", id: QWEN, route: "relayed" }],
  gatewayModels: ["llama3.2:1b", "qwen2.5:0.5b", "qwen2.5:7b", "tinyllama:latest"],
  chatFail: { "qwen2.5:0.5b": GROUP_OFFLINE, "openhydra/auto": GROUP_OFFLINE },
  noPrices: true,
});
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const settle = () => new Promise((r) => setTimeout(r, 0));
const page = async () => {
  S.adv = true; S.screen = "network"; S.netTab = "doctor";
  markupString(html`${UI.screens.network()}`);
  await settle();
  return markupString(html`${UI.screens.network()}`);
};
const lastLine = () => S.doc.res[5];
async function check() { mk.lastChat = null; await UI.acts.doctor(); return lastLine(); }

test("the reported state: a public model another peer shares answers, not this device's group model", async () => {
  await UI.acts.doctor();
  assert.equal(S.doc.res.length, 6, S.doc.res.map((r) => r.t).join(" | "));
  assert.match(S.doc.res[4].t, /^4 models listed for you to use$/, "the count is as reported");
  const q = lastLine();
  assert.equal(q.s, "ok", JSON.stringify(q));
  assert.match(q.t, /^A test question was answered in [\d.]+ s$/);
  assert.equal(q.d, "By llama3.2:1b, on a peer connected directly.");
  assert.equal(mk.lastChat.model, "llama3.2:1b", "a named model, never openhydra/auto");
  assert.deepEqual(mk.lastChat.avoid, [OWN], "this device's own provider is left out");
  assert.equal(mk.lastChat.maxTokens, net.TEST_TOKENS);
  assert.equal(mk.lastChat.temperature, 0);
  const shown = await page();
  assert.match(shown, /to a text model another peer shares: never to this device(&#39;|')s own models, and never to a priced peer while payment channels are on/);
  assert.match(shown, /up to 3 models and about a minute in all/);
  const report = /data-act="copy" data-arg="([^"]*)"/.exec(shown)[1];
  assert.match(report, /\[ok\] A test question was answered in [\d.]+ s \(By llama3\.2:1b, on a peer connected directly\.\)/, "Copy report carries the new line");
  assert.doesNotMatch(report, /\[bad\]/);
});

test("the candidates: text models other peers share, small first; never this device's private model", () => {
  const { list } = net.testCandidates();
  assert.deepEqual(list.map((c) => c.model), ["llama3.2:1b", "tinyllama:latest", "qwen2.5:7b"]);
  assert.ok(!list.some((c) => c.model === "qwen2.5:0.5b"));
  assert.equal(net.sizeFromName("qwen2.5:0.5b"), 0.5);
  assert.equal(net.sizeFromName("llama3.2:1b"), 1);
  assert.equal(net.sizeFromName("/home/u/Qwen3.5-9B-UD-Q4_K_XL.gguf"), 9);
  assert.equal(net.sizeFromName("tinyllama:latest"), null);
  assert.equal(net.sizeFromName("qwen3:30b-a3b"), 30);
});

test("the first model fails, the second answers, and the line says what was tried first", async () => {
  mk.chatFail = { "llama3.2:1b": "gateway 503 upstream_overloaded: provider overloaded: stream shed at open" };
  const q = await check();
  assert.equal(q.s, "ok", JSON.stringify(q));
  assert.equal(mk.lastChat.model, "tinyllama:latest");
  assert.equal(q.d, "By tinyllama:latest, on a peer reached through a relay. First tried: llama3.2:1b (provider overloaded: stream shed at open).");
});

test("at most 3 models are tried; then the line is a failure that names each", async () => {
  mk.servers = [...mk.servers, { model: "phi3:3.8b", id: "12D3KooWPubPhiPeer333", route: "direct" }];
  await live.refreshStatus();
  const nope = "gateway 503 no_provider: no provider found";
  mk.chatFail = { "llama3.2:1b": nope, "phi3:3.8b": nope, "tinyllama:latest": nope, "qwen2.5:7b": nope };
  const q = await check();
  assert.equal(q.s, "bad");
  assert.equal(q.t, "A test question wasn't answered");
  assert.equal(q.d, "Tried 3 models that other peers share: llama3.2:1b (no provider found); phi3:3.8b (no provider found); tinyllama:latest (no provider found)");
  assert.equal(mk.lastChat.model, "tinyllama:latest", "the 4th (qwen2.5:7b) is never asked");
  mk.chatFail = {};
});

test("only a private group's model, its peer offline: a warning that says so, not a network failure", async () => {
  mk.servers = [];
  mk.cardProviders = [{ libp2p_peer_id: "12D3KooWGroupMacPeer77", openhydra_peer_id: "oh_groupmac", model_id: "mistral:7b", private: true }];
  mk.gatewayModels = ["mistral:7b", "qwen2.5:0.5b"];
  const off = "gateway 503 card_provider_unavailable: mistral:7b: the group's provider is offline (it couldn't be reached). This private model is never sent outside its group, so nothing else was tried.";
  mk.chatFail = { "mistral:7b": off };
  await live.refreshStatus();
  const q = await check();
  assert.equal(mk.lastChat.model, "mistral:7b");
  assert.equal(q.s, "warn", JSON.stringify(q));
  assert.equal(q.t, "A test question: only a private model was available, and it wasn't answered");
  assert.equal(q.d, "No public model is listed. mistral:7b (mistral:7b: the group's provider is offline (it couldn't be reached). This private model is never sent outside its group, so nothing else was tried.)");
  // Answered: still said plainly.
  mk.chatFail = {};
  const ok = await check();
  assert.equal(ok.s, "ok");
  assert.match(ok.d, /^Only a private group's model was available, so the question went to that group\. By /);
  mk.cardProviders = [];
});

test("only this device's own models are listed: nothing is sent, and the line says why", async () => {
  mk.provider = true;
  mk.deletedModels = []; mk.extraOllama = [];
  mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1787000000000 };
  mk.servers = [{ model: "tinyllama:latest", id: OWN, route: "direct" }];   // this device's own advert
  mk.gatewayModels = ["llama3.2:1b", "tinyllama:latest"];
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
  const q = await check();
  assert.equal(mk.lastChat, null, "no question was sent");
  assert.equal(q.s, "warn");
  assert.equal(q.t, "A test question: not sent");
  assert.equal(q.d, "No other peer is sharing a model right now. The models listed are this device's own, and an answer from this device wouldn't test the network. Run the check again in a minute.");
});

test("this device's own public model, also served by another peer: asked last, with this device left out", async () => {
  mk.servers = [{ model: "tinyllama:latest", id: OWN, route: "direct" }, { model: "tinyllama:latest", id: TINY, route: "relayed" }, { model: "qwen2.5:7b", id: QWEN, route: "relayed" }];
  await live.refreshStatus();
  assert.deepEqual(net.testCandidates().list.map((c) => c.model), ["qwen2.5:7b", "tinyllama:latest"], "a model this device doesn't have comes first");
  mk.chatFail = { "qwen2.5:7b": "gateway 503 no_provider: no provider found" };
  const q = await check();
  assert.equal(q.s, "ok");
  assert.equal(mk.lastChat.model, "tinyllama:latest");
  assert.deepEqual(mk.lastChat.avoid, [OWN]);
  assert.match(q.d, /^By tinyllama:latest, on a peer reached through a relay\./, "another peer answered, not this device");
  mk.chatFail = {};
});

test("no text model to ask (an image model only): a warning with the next step", async () => {
  mk.provider = false;
  mk.servers = [{ model: "flux.1-schnell", id: "12D3KooWFluxPeer0001", route: "direct" }];
  mk.gatewayModels = ["flux.1-schnell"];
  await live.refreshState(); await live.refreshStatus();
  const q = await check();
  assert.equal(mk.lastChat, null);
  assert.equal(q.s, "warn");
  assert.equal(q.d, "No other peer is sharing a text model right now, so there is nobody to ask. Run the check again in a minute.");
});

test("payment channels on: a priced peer is left out, and a model only priced peers serve isn't asked", async () => {
  mk.noPrices = false;
  mk.channels = { enabled: true, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "/w.json", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
  // The stand-in's prices: qwen2.5:7b by QWEN and tinyllama by 12D3KooWSecondTiny99xyz are priced.
  const PRICED_TINY = "12D3KooWSecondTiny99xyz";
  mk.servers = [{ model: "qwen2.5:7b", id: QWEN, route: "relayed" }, { model: "tinyllama:latest", id: PRICED_TINY, route: "relayed" }, { model: "tinyllama:latest", id: TINY, route: "direct" }];
  mk.gatewayModels = ["qwen2.5:7b", "tinyllama:latest"];
  await live.refreshStatus();
  let q = await check();
  assert.equal(q.s, "ok", JSON.stringify(q));
  assert.equal(mk.lastChat.model, "tinyllama:latest", "qwen2.5:7b has only a priced peer");
  assert.deepEqual(mk.lastChat.avoid, [OWN, PRICED_TINY], "the priced peer is left out");
  // Only priced peers: nothing is sent.
  mk.servers = [{ model: "qwen2.5:7b", id: QWEN, route: "relayed" }, { model: "tinyllama:latest", id: PRICED_TINY, route: "relayed" }];
  await live.refreshStatus();
  q = await check();
  assert.equal(mk.lastChat, null);
  assert.equal(q.s, "warn");
  assert.equal(q.d, "Payment channels are on, and every text model other peers share right now is priced. This check never pays, so it asked none. Run it again when a peer shares a free one.");
  mk.channels = { ...mk.channels, enabled: false };
});
