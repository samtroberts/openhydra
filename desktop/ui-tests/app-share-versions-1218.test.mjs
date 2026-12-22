// What Builder 1's backend (18 Dec 2026, docs/review-pirateface-2026-12-17/fixed-1.md) adds to the
// share policy and to Discover's additions, on the page: a version LM Studio renamed, a model shared by
// a name LM Studio no longer uses, a model uncensored by its source's repository name, one addition to
// LM Studio waiting for another, and an engine that names the model its own way. Against the stand-in.
// Run with `node --test desktop/ui-tests/app-share-versions-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const SH = await import("../ui/app/s-share.js");
const dc = await import("../ui/app/s-discover.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const share = () => { S.screen = "share"; S.shareTab = "models"; return plain(markupString(html`${UI.screens.share()}`)); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const K = "qwen2.5-0.5b-instruct", V4 = K + "@q4_k_m", V8 = K + "@q8_0";
const fresh = async (pol) => { mk.sharePolicy = JSON.parse(JSON.stringify(pol)); emit("share-policy-reset"); await reread(); await SH.reloadScope?.(); await wait(20); };

mk.sharingConfirmed = true; mk.provider = true;
mk.runningEngines = ["ollama", "lm-studio"]; mk.otherModels = { "lm-studio": [V4, V8] };
await call("start_gateway");
await reread();

test("under Share everything, a version LM Studio renamed says whose reach it keeps", async () => {
  await fresh({ version: 3, mode: "all", models: [], default_scope: "global", versions: { [V4]: K, [V8]: K } });
  share(); await wait(30);
  const p = share();
  assert.match(p, new RegExp(`A version of ${K.replace(/\./g, "\\.")}, which LM Studio renamed\\. <button class="lnk setmore"[\\s\\S]*?<\\/button><\\/span><div class="setfull" id="more-share-models-version-[^"]*" hidden>It reaches no more people than ${K.replace(/\./g, "\\.")} did until you choose\\.<\\/div>`));
});
test("in a list, a model LM Studio no longer calls by its name: not shared any more, cards stop, choose", async () => {
  await fresh({ version: 3, mode: "list", models: [K], default_scope: "global", versions: { [V4]: K, [V8]: K } });
  share(); await wait(30);
  const p = share();
  assert.match(p, new RegExp(`<b>${K.replace(/\./g, "\\.")} isn't shared any more</b><br>LM Studio now calls it ${V4.replace(/\./g, "\\.")} or ${V8.replace(/\./g, "\\.")}\\. Choose which to share\\. Cards made for ${K.replace(/\./g, "\\.")} stop working\\.`));
  assert.match(p, new RegExp(`data-act="shareToggle" data-arg="${V4.replace(/\./g, "\\.")}">Share`));
  assert.doesNotMatch(p, /A version of .* which LM Studio renamed/, "that line is for Share everything");
  // Nothing of it when the old name is still there, or wasn't shared.
  await fresh({ version: 3, mode: "list", models: [], default_scope: "global", versions: { [V4]: K } });
  share(); await wait(30);
  assert.doesNotMatch(share(), /isn't shared any more/);
});
test("a model uncensored by its source's repository name is marked, and asked about before everyone", async () => {
  await fresh({ version: 3, mode: "list", models: [V4], default_scope: "global", scopes: { [V4]: "global" }, uncensored_by_source: [V4] });
  share(); await wait(30);
  const p = share();
  assert.match(p, /Uncensored \(by its repository's name\)/);
  assert.match(p, /Needs OK/);
  assert.ok(SH.isUncensoredModel(V4) && !SH.isUncensoredName(V4));
  assert.equal((await SH.shareStateOf(V4)).uncensoredOk, false);
});

// ── Discover's additions ──
const GGUF = "Qwen/Qwen2.5-1.5B-Instruct-GGUF";
async function ready(rows) {
  for (const k of ["dcChecked", "dcAddName", "dcAddWhy", "dcLmWait", "dcLmWhy", "dcLm", "dcAdd", "dcRows"]) delete mk[k];
  if (rows) mk.dcRows = rows;
  mk.dcDelay = 0; dc.forgetDiscover(); S.modal = null; S.screen = "models"; S.modelTab = "discover";
  S.dc.q = "qwen2.5"; UI.acts.dcSearch(); for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2);
  UI.acts.dcOpen(GGUF); await wait(15); await UI.acts.dcPick(); await wait(10);
}
const sheet = () => { const o = UI.modals.discover(S.modal.arg); return plain(markupString(html`${o.t}|${o.b}|${o.f}`)); };
test("Ollama names it its own way: that name is used after, and why is said beside the success", async () => {
  await ready();
  mk.dcAddName = "hf.co/qwen/qwen2.5-1.5b-instruct-gguf:Q4_K_M"; mk.dcAddWhy = "Ollama had this model already under hf.co/qwen/qwen2.5-1.5b-instruct-gguf:Q4_K_M; that name is kept to this computer.";
  await UI.acts.dcAdd();
  const s = sheet();
  assert.match(s, /<b>In Ollama<\/b>/);
  assert.match(s, /class="note info"[\s\S]*Ollama had this model already under hf\.co\/qwen\/qwen2\.5-1\.5b-instruct-gguf:Q4_K_M/);
  mk.callLog = [];
  await UI.acts.dcShare();
  assert.deepEqual(S.sf.only, ["hf.co/qwen/qwen2.5-1.5b-instruct-gguf:Q4_K_M"], "the returned name, not the one asked for");
});
test("LM Studio: one addition waiting for another says so, with Cancel; a done with a note says it", async () => {
  await ready([{ id: "lm-studio", how: "link", command: null }]);
  mk.dcLmWait = true; mk.dcDelay = 40;
  const going = UI.acts.dcLm(""); await wait(15);
  let s = sheet();
  assert.match(s, /Waiting for another model to be added to LM Studio first\./);
  assert.match(s, /data-act="dcCancel"/);
  await going;
  delete mk.dcLmWait; mk.dcLmWhy = "It is in LM Studio, but new models stay held back until the app's next start.";
  await UI.acts.dcLm(""); s = sheet();
  assert.match(s, /<b>In LM Studio<\/b>/);
  assert.match(s, /class="note info"[\s\S]*new models stay held back until the app's next start/);
});
