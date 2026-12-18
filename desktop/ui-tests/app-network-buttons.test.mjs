// "Announce my models now" and "Refresh the model list" (Network > Directory): each is one request
// at a time however often it is clicked, so repeated clicks can't queue repeated announces or
// bootstrap reads; a refresh re-reads the status so the new list shows at once; an announce within
// 15 s of the last says so. (Replaces the old page's control-buttons test.)
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

// A stand-in backend: counts each command, and holds the two under test until released.
const calls = {};
let hold = null;
const answers = { announce_now: { announce: "queued" }, refresh_models: 6 };
globalThis.__TAURI__ = { core: { invoke: (cmd) => {
  calls[cmd] = (calls[cmd] || 0) + 1;
  if (cmd in answers) return new Promise((res) => { hold = () => res(answers[cmd]); });
  return Promise.resolve(null);
} } };

const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/s-network.js");
const settle = () => new Promise((r) => setTimeout(r, 0));

for (const [act, cmd] of [["netAnnounce", "announce_now"], ["netRefreshModels", "refresh_models"]]) {
  test(`${act}: one request at a time`, async () => {
    calls[cmd] = 0;
    const first = UI.acts[act]();
    assert.equal(calls[cmd], 1);
    assert.equal(await UI.acts[act](), false, "a second click while the first is in flight does nothing");
    assert.equal(await UI.acts[act](), false);
    assert.equal(calls[cmd], 1, "and sends nothing");
    hold(); await first; await settle();
    const again = UI.acts[act]();
    assert.equal(calls[cmd], 2, "once it has answered, the next click goes through");
    hold(); await again;
  });
}

test("a refresh re-reads the status, so the new list shows at once", async () => {
  calls.status_snapshot = 0;
  const p = UI.acts.netRefreshModels();
  hold(); await p;
  assert.ok(calls.status_snapshot >= 1);
  assert.ok(S.toasts.some((t) => /Model list updated: 6 models/.test(t.msg)), JSON.stringify(S.toasts.map((t) => t.msg)));
});

test("an announce within 15 s of the last says so", async () => {
  answers.announce_now = { announce: "recent", seconds_ago: 4, retry_in: 11 };
  const p = UI.acts.netAnnounce();
  hold(); await p;
  assert.ok(S.toasts.some((t) => /announced 4 s ago.*again in 11 s/.test(t.msg)), JSON.stringify(S.toasts.map((t) => t.msg)));
});
