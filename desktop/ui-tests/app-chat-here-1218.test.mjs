// A conversation on this computer never moves to another one unless the person says so (18 Dec
// 2026). It is held here when Discover's Chat began it, or when its last answer came from this
// computer; a model of the same name this computer also has says nothing. Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-chat-here-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
await import("../ui/app/s-chat.js");
const state = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const cur = () => state.sessions[state.curChat];
const lastMeta = () => cur().m[cur().m.length - 1][2];
async function idle() { while (S.busy) await wait(5); }

test("the two that broke: a name this computer also has, with sharing off or a key card for it, goes where it went before", async () => {
  mk.hereServes = [];
  // qwen2.5:7b in an engine here (the old guess looked at that), sharing off, the network offers it.
  UI.acts.newChat(); S.model = "qwen2.5:7b";
  await chats.doSend("from the network", true);
  assert.equal(mk.lastChat.here, undefined, "no mark: nobody began it here, no answer came from here");
  assert.equal(lastMeta().route, "relayed");
  assert.equal(chats.heldHere(), null);
  // A key card's computer answers a name this computer also has: the next question goes there too.
  S.screen = "chat";
  await chats.doSend("again, from the card's computer", false);
  assert.equal(mk.lastChat.here, undefined);
  assert.equal(chats.heldHere(), null);
  assert.equal(chats.explain("gateway 503 no_provider: x", { model: "qwen2.5:7b" }).acts.some(([, a]) => a === "askElsewhere"), false);
});

test("begun by Discover's Chat: held here, and not_here says so with a way to ask another computer", async () => {
  mk.hereServes = ["m-Q4_K_M"];
  S.screen = "discover";
  UI.acts.useModelHere("m-Q4_K_M");
  const before = state.curChat;
  chats.submit("hello here"); await wait(1); await idle();
  assert.notEqual(state.curChat, before, "a new chat");
  assert.equal(mk.lastChat.here, true);
  assert.equal(chats.heldHere(), "m-Q4_K_M");
  assert.equal(lastMeta().route, "this_computer");
  // Regenerating keeps it here.
  S.screen = "chat";
  chats.retryLast(); await idle();
  assert.equal(mk.lastChat.here, true);
  // Its engine stopped: the plain sentence and two buttons; nothing is sent elsewhere by itself.
  mk.hereServes = [];
  await chats.doSend("still there?", false);
  const e = chats.chat.errors[state.curChat];
  assert.match(e.title, /isn't available on this computer now/);
  assert.match(e.body, /Ask another computer.*Its owner can read them/);
  assert.deepEqual(e.acts.map(([, a]) => a), ["retrySame", "askElsewhere"]);
  assert.equal(chats.heldHere(), "m-Q4_K_M", "still held: the person hasn't said otherwise");
  UI.acts.retrySame(); await idle();
  assert.equal(mk.lastChat.here, true, "Try again: here again");
  // Asking another computer: the mark goes, the same question goes to whoever offers the model.
  UI.acts.askElsewhere(); await idle();
  assert.equal(mk.lastChat.here, undefined);
  assert.equal(mk.lastChat.messages.at(-1).content, "still there?");
  assert.equal(chats.heldHere(), null);
});

test("an answer from this computer holds the conversation; picking a model or another computer lets it go", async () => {
  mk.hereServes = ["tinyllama:latest"];
  UI.acts.newChat(); S.model = "tinyllama:latest";
  await chats.doSend("first", true);
  assert.equal(mk.lastChat.here, undefined, "the first question went the usual way");
  assert.equal(chats.heldHere(), "tinyllama:latest", "and this computer answered it");
  S.screen = "chat";
  await chats.doSend("second", false);
  assert.equal(mk.lastChat.here, true);
  // The picker: the person chose.
  UI.acts.pickModel("tinyllama:latest");
  assert.equal(chats.heldHere(), null);
  // Held again, then "Try on another computer" (a retry avoiding the one that answered).
  await chats.doSend("third", false);
  assert.equal(chats.heldHere(), "tinyllama:latest");
  mk.hereServes = [];
  chats.retryLast({ model: "tinyllama:latest", avoid: ["12D3KooWM2qsVg5WbR6Asusn2XN7"] }); await idle();
  assert.equal(mk.lastChat.here, undefined);
  assert.equal(chats.heldHere(), null, "answered by another computer: not here");
  // Choosing a kind (code, an image model) is choosing a model too.
  mk.hereServes = ["tinyllama:latest"];
  await chats.doSend("fourth", false);
  assert.equal(chats.heldHere(), "tinyllama:latest");
  UI.acts.setMode("chat");
  assert.equal(chats.heldHere(), null);
  // An error's other buttons choose another model.
  await chats.doSend("fifth", false);
  UI.acts.retryBest(); await idle();
  assert.equal(chats.heldHere(), null);
  mk.hereServes = [];
});

test("Best available answered here: it picks anew each time, so the chat isn't held", async () => {
  mk.hereServes = ["tinyllama:latest"];
  UI.acts.newChat(); S.model = chats.AUTO_MODEL;
  await chats.doSend("auto", true);
  assert.equal(chats.heldHere(), null);
  mk.hereServes = [];
});

test("a chat held here is still held after a restart, and shows its model", async () => {
  mk.hereServes = ["m-Q4_K_M"];
  S.screen = "discover"; UI.acts.useModelHere("m-Q4_K_M");
  chats.submit("before the restart"); await wait(1); await idle();
  assert.equal(mk.lastChat.here, true);
  const id = state.curChat;
  // What is saved holds the mark, as the chat file keeps it.
  assert.equal(JSON.parse(JSON.stringify(state.sessions[id])).here, "m-Q4_K_M");
  UI.acts.newChat(); S.model = chats.AUTO_MODEL;
  UI.acts.openChat(id);
  assert.equal(S.model, "m-Q4_K_M");
  // The list doesn't show it (sharing off a moment): the chat still goes on with its model.
  S.model = chats.AUTO_MODEL;
  assert.equal(chats.currentModel(), "m-Q4_K_M", "also while the network's list doesn't show it");
  await chats.doSend("after", false);
  assert.equal(mk.lastChat.here, true);
  assert.equal(mk.lastChat.model, "m-Q4_K_M");
  mk.hereServes = [];
});

test("only Discover's Chat begins a chat here; a plain Use doesn't, and a card's chat goes to its computer", () => {
  UI.acts.useModelHere("x"); assert.equal(chats.chat.hereNext, "x");
  UI.acts.useModel("x"); assert.equal(chats.chat.hereNext, null);
  const src = readFileSync(new URL("../ui/app/s-discover.js", import.meta.url), "utf8");
  assert.match(src, /if \(r\?\.state === "ready" && same\(open\(\), repo, ver\)\) return run\("useModelHere", publicName\(m\)\);/);
  const c = readFileSync(new URL("../ui/app/chats.js", import.meta.url), "utf8");
  assert.match(c, /\.\.\.\(args\.here \? \{ here: true \} : \{\}\), onEvent: ch \}\);/, "the streamed chat passes the mark");
});
