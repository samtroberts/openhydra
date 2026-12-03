// The Share view's "Announce now" and the Models view's "Refresh" (Phase 2b controls). main.js
// wires the whole DOM and imports ~25 modules at load, so it isn't imported here: each test takes
// the real source of one function (a click handler, `refreshStatus`) out of main.js and RUNS it
// against stubs, and reads index.html for where the buttons are. Adversarial review 29 Nov: both
// buttons stay disabled while their click is in flight; a successful refresh re-reads the status
// and the Models view re-renders; "Announce now" within 15 s of the last announce says so.
// Not covered: main.js's wiring of these handlers to the live DOM at load (`$("#id").onclick = …`
// is only located by text), and the real Tauri command round trip.
// Run with `node --test desktop/ui-tests`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const mainJs = readFileSync(join(here, "..", "ui", "main.js"), "utf8");
const indexHtml = readFileSync(join(here, "..", "ui", "index.html"), "utf8");

// The handler `async (e) => { … }` assigned by `$("#id").onclick = async (e) => { … });`, as a
// function built from main.js's own source, its free names bound to `env`.
function handler(id, env) {
  const marker = `$("#${id}").onclick = `;
  const start = mainJs.indexOf(marker);
  assert.ok(start >= 0, `#${id} has a click handler`);
  const end = mainJs.indexOf("\n});", start);
  assert.ok(end > start, `#${id}'s handler ends`);
  const src = mainJs.slice(start + marker.length, end + 2);
  return new Function(...Object.keys(env), `return (${src});`)(...Object.values(env));
}

// main.js's `refreshStatus`, from its source, bound to `env`.
function refreshStatusFn(env) {
  const m = mainJs.match(/^async function refreshStatus\(\) \{.*\}$/m);
  assert.ok(m, "refreshStatus is defined on one line");
  return new Function(...Object.keys(env), `${m[0]}; return refreshStatus;`)(...Object.values(env));
}

// The view section (`v-<name>`) an element id sits in, from index.html.
function viewOf(id) {
  const at = indexHtml.indexOf(`id="${id}"`);
  assert.ok(at >= 0, `#${id} exists in index.html`);
  const sections = [...indexHtml.slice(0, at).matchAll(/<section class="view[^"]*" id="v-([\w-]+)"/g)];
  assert.ok(sections.length, `#${id} is inside a view`);
  const view = sections.at(-1)[1];
  assert.ok(!indexHtml.slice(sections.at(-1).index, at).includes("</section>"), `#${id} is inside v-${view}`);
  return view;
}

function deferred() { let resolve, reject; const p = new Promise((r, j) => { resolve = r; reject = j; }); return { p, resolve, reject }; }
const click = (b) => ({ stopPropagation() {}, currentTarget: b });

test("the buttons sit in the views their labels name", () => {
  assert.equal(viewOf("announcenow"), "share");
  assert.equal(viewOf("provrefresh"), "providers");
  assert.match(indexHtml, /<div class="nav" data-v="providers"[^>]*>.*Models<\/div>/, "v-providers is the Models view");
});

for (const [id, cmd, reply] of [["announcenow", "announce_now", { ok: true, announce: "queued" }], ["provrefresh", "refresh_models", 3]]) {
  test(`#${id} is disabled while its click is in flight, and calls ${cmd} once`, async () => {
    const calls = [], pending = deferred();
    const env = { call: (c) => { calls.push(c); return pending.p; }, toast() {}, failToast() {}, refreshStatus: async () => {} };
    const onclick = handler(id, env), b = { disabled: false };
    const first = onclick(click(b));
    assert.equal(b.disabled, true, "disabled at once");
    onclick(click(b));   // a second click while the first is in flight (not awaited: it would wait on the first's call)
    await Promise.resolve();
    assert.deepEqual(calls, [cmd], "the second click did nothing");
    pending.resolve(reply);
    await first;
    assert.equal(b.disabled, false, "re-enabled on success");
    const failing = handler(id, { ...env, call: () => Promise.reject("boom") });
    await failing(click(b));
    assert.equal(b.disabled, false, "re-enabled on error");
  });
}

test("Announce now says when the provider announced recently", async () => {
  const toasts = [];
  const run = async (reply) => {
    await handler("announcenow", { call: async () => reply, toast: (m) => toasts.push(m), failToast() {}, refreshStatus: async () => {} })(click({ disabled: false }));
    return toasts.at(-1);
  };
  assert.equal(await run({ ok: true, announce: "queued" }), "Announcing your models now");
  assert.equal(await run({ ok: true, announce: "recent", seconds_ago: 4, retry_in: 11 }),
    "Your models were announced 4 s ago; you can announce again in 11 s");
});

test("a successful refresh re-reads the status and re-renders the Models view", async () => {
  const log = [];
  const view = viewOf("provrefresh");   // the view the button is in
  const refreshStatus = refreshStatusFn({
    call: async (c) => { log.push(c); return { known_models: ["a", "b"] }; },
    setSnap: () => log.push("setSnap"), noteSeen() {}, accumulateStats() {}, renderStatusbar() {},
    renderView: () => log.push("renderView"), activeView: view,
  });
  const onclick = handler("provrefresh", {
    call: async (c) => { log.push(c); return 2; }, toast() {}, failToast: (_w, e) => { throw e; }, refreshStatus,
  });
  await onclick(click({ disabled: false }));
  assert.deepEqual(log, ["refresh_models", "status_snapshot", "setSnap", "renderView"],
    `refresh, then the status re-read, then v-${view} re-rendered`);
});

test("the bridge mocks answer as the Rust commands do", async () => {
  globalThis.window ??= {};
  const { call } = await import("../ui/bridge.js");
  await assert.rejects(call("announce_now"), /Start sharing first/);
  await assert.rejects(call("refresh_models"), /Start the gateway or sharing first/);
  await call("start_provider");
  // announce_now -> Result<serde_json::Value, String>: the provider's answer.
  assert.deepEqual(await call("announce_now"), { ok: true, announce: "queued" });
  const again = await call("announce_now");
  assert.equal(again.announce, "recent");
  assert.equal(again.seconds_ago + again.retry_in, 15);
  // refresh_models -> Result<u64, String>.
  assert.equal(typeof await call("refresh_models"), "number");
});
