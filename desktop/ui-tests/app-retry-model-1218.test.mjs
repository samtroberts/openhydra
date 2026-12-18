// Item 1 of the checks of 18 Dec 2026 (docs/live-test-2026-12-18/TO-FIX.md): "Ask another computer"
// asks for the model the chat was held to, by name, never another; and every other retry (Try
// again, Try on another computer) asks for the model it says it does. Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-retry-model-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
await import("../ui/app/s-chat.js");
const state = await import("../ui/state.js");
const models = await import("../ui/models.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
mk.provider = true;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const cur = () => state.sessions[state.curChat];
const lastMeta = () => cur().m[cur().m.length - 1][2];
async function idle() { while (S.busy) await wait(5); }
const OWN = state.state.provider.status.peer_id;
// The page's clock moved on by `ms` (and stays so for the rest of the file).
const realNow = Date.now; let skew = 0;
Date.now = () => realNow() + skew;
const later = (ms) => { skew += ms; };
const HELD = "m-Q4_K_M";

/** A chat Discover's Chat began with this computer's HELD, whose engine then stopped; this computer still has tinyllama (Best available's pick). */
async function heldThenStopped() {
  mk.hereServes = [HELD, "tinyllama:latest"];
  S.screen = "discover"; UI.acts.useModelHere(HELD);
  chats.submit("hello here"); await wait(1); await idle();
  assert.equal(chats.heldHere(), HELD);
  S.screen = "chat";
  // Minutes later (in the live run, about two), the engine is stopped.
  later(120000);
  mk.hereServes = ["tinyllama:latest"];
  await chats.doSend("still there?", false);
  assert.deepEqual(chats.chat.errors[state.curChat].acts.map(([, a]) => a), ["retrySame", "askElsewhere"]);
}

test("Ask another computer names the held model even when the list doesn't show it, and never this computer", async () => {
  mk.strictRoute = true;
  try {
    await heldThenStopped();
    assert.ok(!models.netModels().includes(HELD), "the case of the live run: the model isn't in the list");
    UI.acts.askElsewhere(); await idle();
    assert.equal(mk.lastChat.model, HELD, "by name, not Best available's pick on this computer");
    assert.equal(mk.lastChat.here, undefined);
    assert.deepEqual(mk.lastChat.avoid, [OWN], "this computer's own provider is left out");
    // Nobody else has it: the plain refusal, naming it; nothing answered.
    const e = chats.chat.errors[state.curChat];
    assert.equal(e.title, `No computer is sharing ${HELD} right now.`);
    assert.notEqual(lastMeta()?.where, "on your machine");
    assert.equal(chats.heldHere(), null, "the person chose another computer");
    // Try again asks the same again: that model, another computer.
    S.model = chats.AUTO_MODEL;
    UI.acts.retrySame(); await idle();
    assert.equal(mk.lastChat.model, HELD);
    assert.deepEqual(mk.lastChat.avoid, [OWN]);
  } finally { mk.strictRoute = false; mk.hereServes = []; }
});

test("Ask another computer when this computer has the name again: it says no other computer offers it", async () => {
  mk.strictRoute = true;
  try {
    await heldThenStopped();
    mk.hereServes = [HELD, "tinyllama:latest"];   // its engine came back meanwhile
    UI.acts.askElsewhere(); await idle();
    assert.equal(mk.lastChat.model, HELD);
    const e = chats.chat.errors[state.curChat];
    assert.equal(e.title, `No other computer offers ${HELD} right now.`);
    assert.equal(e.body, "The question wasn't sent anywhere.");
    assert.deepEqual(e.acts.map(([, a]) => a), ["retrySame"]);
  } finally { mk.strictRoute = false; mk.hereServes = []; }
});

test("Ask another computer, offered elsewhere: answered there, by that model", async () => {
  mk.hereServes = ["tinyllama:latest"];
  S.screen = "discover"; UI.acts.useModelHere("tinyllama:latest");
  chats.submit("hi"); await wait(1); await idle();
  S.screen = "chat"; mk.hereServes = [];
  await chats.doSend("again", false);
  UI.acts.askElsewhere(); await idle();
  assert.equal(mk.lastChat.model, "tinyllama:latest");
  assert.equal(lastMeta().route, "direct");
  assert.notEqual(lastMeta().where, "on your machine");
});

test("Try again after the picker changed, and Try on another computer after the model left the list: the same model", async () => {
  mk.strictRoute = true;
  try {
    UI.acts.newChat(); S.model = "qwen2.5:7b"; S.screen = "chat";
    mk.hereServes = [];
    // An error for qwen2.5:7b (its only computer is avoided).
    await chats.doSend("first", true);
    chats.retryLast({ model: "qwen2.5:7b", avoid: ["12D3KooWEzegXr4qcjEW3WT"] }); await idle();
    assert.match(chats.chat.errors[state.curChat].title, /No other computer is sharing qwen2\.5:7b/);
    S.model = "tinyllama:latest";
    UI.acts.retrySame(); await idle();
    assert.equal(mk.lastChat.model, "qwen2.5:7b", "Try again: the model the error was for");
    // A retry naming a model the list no longer shows still names it.
    chats.retryLast({ model: "gone:1b", avoid: ["12D3KooWEzegXr4qcjEW3WT"] }); await idle();
    assert.equal(mk.lastChat.model, "gone:1b");
    assert.match(chats.chat.errors[state.curChat].title, /No computer is sharing gone:1b right now/);
  } finally { mk.strictRoute = false; }
});

// A card whose computer says it isn't sharing the model now: said so, not "offline" (18 Dec 2026).
test("a card's computer that isn't sharing the model is said so", async () => {
  const { CARD_REASON } = await import("../ui/app/chats.js");
  assert.equal(CARD_REASON.not_sharing, "isn't sharing this model now");
  const src = (await import("node:fs")).readFileSync(new URL("../ui/cardfallback.js", import.meta.url), "utf8");
  assert.match(src, /not_sharing: "isn't sharing this model now"/);
});
