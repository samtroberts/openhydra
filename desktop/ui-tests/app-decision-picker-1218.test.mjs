// Item 7 of the checks of 18 Dec 2026 (docs/live-test-2026-12-18/TO-FIX.md): a model this
// computer's engine reports as a decision model leaves the chat picker and Connect's model list as
// soon as the app reads the engines, not when the network's list catches up (4.5 minutes in the Linux
// run). Against the stand-in. Run with `node --test desktop/ui-tests/app-decision-picker-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
await import("../ui/app/s-chat.js");
await import("../ui/app/s-connect.js");
const models = await import("../ui/models.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.window.__ohMock;
mk.provider = true;
for (const f of UI.boot || []) await f();
await call("start_gateway");
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
await reread();
const str = (x) => markupString(html`${x}`);
const M = "tinyllama:latest";   // in an engine here, and listed by the network

test("a model that became a decision model leaves the chat picker and Connect at the next engine read", async () => {
  assert.ok(models.netModels().includes(M) && models.liveModels().includes(M), "a chat model first");
  assert.match(str(UI.pops.picker()), new RegExp(`data-arg="${M}"`));
  // Ollama now reports it as a decision model (a tag swapped); the network still lists it.
  mk.decisionModels = { ollama: [M] };
  try {
    await live.refreshEngines();
    await live.refreshStatus();
    assert.ok(!models.netModels().includes(M), "not in the chat's list");
    assert.doesNotMatch(str(UI.pops.picker()), new RegExp(`data-arg="${M}"`));
    assert.ok(!models.liveModels().includes(M), "not in Connect's list");
    // Others stay.
    assert.ok(models.netModels().includes("qwen2.5:7b"));
  } finally { mk.decisionModels = {}; }
  await live.refreshEngines();
  assert.ok(models.netModels().includes(M), "back once the engine says it chats");
});
