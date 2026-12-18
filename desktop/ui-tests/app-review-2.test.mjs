// Review of the 7–8 Dec fixes (Share, Engines, Network, Settings, Wallet, credits): the status bar
// isn't "online" on a link to the app's own other helper, log times with microseconds (the helper's
// tracing lines) read in a webview that takes milliseconds only, the credits wording for a name with
// no size and the tier boundaries, and a cancelled first share that says nothing about sharing.
// Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-review-2.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const F = await import("../ui/format.js");
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const netMod = await import("../ui/app/s-network.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
await reread();
const clone = (o) => JSON.parse(JSON.stringify(o));
const draw = (f, arg) => markupString(html`${f(arg)}`);

test("the status bar isn't online when the only link is to this app's own other helper", () => {
  const n = st.snap.network, keep = n.peers;
  const own = st.state.gateway.status.peer_id || st.state.provider?.status?.peer_id;
  assert.ok(own, "the mock gives the helper a peer id");
  try {
    // An older helper still lists the app's other side as a peer.
    n.peers = [{ peer_id: own, path: "direct", tcp_direct: 1, direct_ips: ["127.0.0.1"] }];
    const r = live.net();
    assert.equal(r.peers, 0);
    assert.equal(r.links, 0, "a link to itself isn't a link to the network");
    assert.notEqual(r.state, "online");
    // With one other computer it is online again.
    n.peers.push({ peer_id: "12D3KooWOtherComputer000000000000aa", path: "direct", tcp_direct: 1, direct_ips: ["49.36.7.9"], sides: ["gateway"] });
    assert.equal(live.net().state, "online");
    assert.equal(live.net().peers, 1);
  } finally { n.peers = keep; }
});

test("log lines: the helper's tracing shape (microseconds, padded level), a stamped plain line, and neither", () => {
  // A webview whose Date.parse takes at most three digits after the point (stricter than V8).
  const real = Date.parse;
  Date.parse = (s) => (/\.\d{4,}/.test(s) ? NaN : real(s));
  try {
    const tr = netMod.parseLogLine("2026-12-07T09:41:05.123456Z  WARN openhydra_agent::http: engine request failed url=http://127.0.0.1:8000/v1/models");
    assert.equal(tr.t, real("2026-12-07T09:41:05.123Z"), "the time is read, to the millisecond");
    assert.equal(tr.lv, "WARN");
    assert.equal(tr.msg, "openhydra_agent::http: engine request failed url=http://127.0.0.1:8000/v1/models");
    const info = netMod.parseLogLine("2026-12-07T09:41:05.000001Z  INFO openhydra_network: listening");
    assert.equal(info.lv, "INFO"); assert.equal(info.t, real("2026-12-07T09:41:05Z"));
  } finally { Date.parse = real; }
  const plain = netMod.parseLogLine("2026-12-07T09:41:05.123Z openhydra-agent: re-announced 1 model(s)");
  assert.equal(plain.t, Date.parse("2026-12-07T09:41:05.123Z"));
  assert.equal(plain.lv, "INFO");
  assert.equal(plain.msg, "re-announced 1 model(s)");
  assert.deepEqual(netMod.parseLogLine("thread 'main' panicked"), { t: null, lv: "", msg: "thread 'main' panicked" });
});

test("credits: tier boundaries at 4-bit, a name with no size, and a ×1 model with no range", () => {
  for (const [id, x] of [["m:4b", 1], ["m:4.1b", 4], ["m:12b", 4], ["m:13b", 12], ["m:36b", 12], ["m:37b", 30], ["m:90b", 30], ["m:91b", 75], ["m:220b", 75], ["m:221b", 150], ["m:500m", 1], ["qwen3-30b-a3b", 12], ["gemma3n:e4b", 1]]) {
    assert.equal(F.sizeWeight(id).x, x, id);
  }
  // Trusted is capped at ×12, so the range tops out at 30 credits however large the model.
  assert.equal(F.rateRange("m:221b"), "2.5 to 30 credits a token");
  assert.equal(F.creditRate("m:221b", "A2").now, 375);
  // No size in the name: the smallest, said as such, and 2.5 either way.
  assert.equal(F.sizeWeight("phi:latest").stated, false);
  assert.equal(F.rateRange("phi:latest"), "2.5 credits a token");
  assert.equal(F.rateNow("phi:latest", null), "2.5");
  assert.match(F.rateWhy("phi:latest"), /name states no size, so it counts as the smallest/);
  assert.doesNotMatch(F.rateWhy("phi:latest"), /comes from the size the model's name states/);
  assert.match(F.rateWhy("qwen2.5:7b"), /comes from the size the model's name states/);
  // Rounded down, the 2.5 first.
  assert.equal(F.creditsFor(1, 1), 2);
  assert.equal(F.creditsFor(3, 4), 28);
});

test("a first share cancelled in “Start sharing?” says nothing about sharing, and shows what was there", async () => {
  if (mk.provider) { await call("stop_provider_now"); }
  mk.provider = false; mk.stopping = false; mk.hold = undefined;
  mk.sharePolicy = { version: 3, mode: "list", models: [], default_scope: "private" };
  mk.sharingConfirmed = false; mk.declineStart = true;
  emit("share-policy-reset"); await reread();
  S.toasts = [];
  try {
    await UI.acts.shareStart();
    assert.equal(S.modal?.name, "shareflow");
    UI.acts.flowStep("2"); UI.acts.flowPick("tinyllama:latest"); UI.acts.flowStep("3"); UI.acts.flowReach("public"); UI.acts.flowStep("4");
    await UI.acts.flowShare();
    await reread();
    assert.equal(S.sf.step, 3, "back on the question of who");
    assert.deepEqual(S.toasts.map((t) => t.msg).filter((m) => /shar|start|fail|Cancel/i.test(m)), [], "no toast says it started, or failed");
    assert.equal(live.sharing().state, "off");
    assert.equal(live.sharing().label, "Not sharing");
    S.modal = null; UI.after.forEach((f) => f(document.getElementById("win")));
    S.screen = "share"; S.shareTab = "overview";
    const over = draw(UI.screens.share);
    assert.doesNotMatch(over, /You(&#39;|')re sharing|Sharing is starting/);
    S.shareTab = "models";
    assert.match(draw(UI.screens.share), /0 of 2/, "the policy shown is the one before");
    assert.equal(mk.sharingConfirmed, false);
  } finally { mk.declineStart = false; S.modal = null; S.shareTab = "overview"; }
});

test("a helper's status line drops the helper's own name, which the column beside it already gives", async () => {
  const { parseLogLine } = await import("../ui/app/s-network.js");
  const p = parseLogLine("2026-12-07T09:41:05.123Z openhydra-agent: node up");
  assert.equal(p.msg, "node up");
  assert.equal(p.lv, "INFO");
  assert.equal(p.t, Date.parse("2026-12-07T09:41:05.123Z"));
  assert.equal(parseLogLine("2026-12-07T09:41:05.123456Z  WARN openhydra_agent::http: engine request failed").msg, "openhydra_agent::http: engine request failed");
});
