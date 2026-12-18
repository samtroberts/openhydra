// Decision models (18 Dec 2026): a model its engine reports as a decision model only (it answers yes
// or no, picks a label or gives a score, and doesn't chat) stays on Share models, so nobody wonders
// where it went, marked "Decision model" with one sentence why, with no switch, no card button, not
// counted as shared, and not in the first-share dialog, Add model, the card maker or a group's list.
// The same model, when the engine says nothing of it, is an ordinary row. Against the stand-in
// backend (`mk.decisionModels` is what detect_engines_now's `decision` reports).
// Run with `node --test desktop/ui-tests/app-decision-models-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const SH = await import("../ui/app/s-share.js");
const GR = await import("../ui/app/s-groups.js");
await import("../ui/app/s-cards.js");
const { isDecisionModel } = await import("../ui/models.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const str = (m) => plain(markupString(html`${m}`));
const share = () => { S.screen = "share"; S.shareTab = "models"; return str(UI.screens.share()); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const D = "d3:2b";
const fresh = async (pol, decision) => {
  mk.decisionModels = decision ? { ollama: [D] } : {};
  mk.sharePolicy = JSON.parse(JSON.stringify(pol));
  emit("share-policy-reset"); await reread(); await SH.reloadScope?.(); await wait(20);
};
const ALL = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
const rowOf = (page, m) => (page.split("<tr").find((r) => r.includes(`title="${m}"`)) || "");

mk.sharingConfirmed = true; mk.provider = true;
mk.runningEngines = ["ollama"]; mk.extraOllama = [D];
await call("start_gateway");
await reread();

test("a decision model is on Share models, marked, with one sentence why and nothing to switch", async () => {
  await fresh(ALL, true);
  assert.ok(isDecisionModel(D) && !isDecisionModel("tinyllama:latest"));
  share(); await wait(20);
  const p = share(), row = rowOf(p, D);
  assert.ok(row, "still listed");
  assert.match(row, /Decision model/);
  assert.match(row, /It answers yes or no, picks a label or gives a score, and doesn't chat, so it can't be shared yet\./);
  assert.match(row, /Can't be shared yet/);
  assert.doesNotMatch(row, /data-act="shareToggle"|role="switch"|data-act="cardFor"|data-act="pop" data-arg="reach\|/, "no switch, no card, no reach to choose");
  assert.doesNotMatch(row, /Live|Announcing/);
  // The others as before.
  assert.match(rowOf(p, "tinyllama:latest"), /data-act="shareToggle"/);
  // Not counted in either number (live test 18 Dec 2026: "1 of 4" counted three of them): 2 of 2 under "Share everything".
  assert.match(p, />2 of 2</);
});

test("the same model, when its engine says nothing of it, is an ordinary row", async () => {
  await fresh(ALL, false);
  share(); await wait(20);
  const row = rowOf(share(), D);
  assert.match(row, /data-act="shareToggle"/);
  assert.doesNotMatch(row, /Decision model/);
  assert.match(share(), />3 of 3</);
});

test("not offered by Add model, the first-share dialog, the card maker or a group's list", async () => {
  await fresh({ version: 3, mode: "list", models: [], default_scope: "private", global_consent: {}, scopes: {}, swarms: {} }, true);
  const add = str(UI.pops.addmodel());
  assert.match(add, /data-act="shareAdd" data-arg="tinyllama:latest"/);
  assert.doesNotMatch(add, new RegExp(`data-arg="${D}"`));
  await UI.acts.shareAdd(D);
  assert.notEqual(S.modal?.name, "shareflow", "no dialog to share it");
  S.modal = null;
  // Card maker.
  Object.assign(S.cw, { step: 1, model: "", reach: "", group: "", consent: false, busy: false });
  S.modal = { name: "cardnew" };
  const offered = [...str(UI.modals.cardnew().b).matchAll(/data-act="cwModel" data-arg="([^"]*)"/g)].map((m) => m[1]);
  assert.ok(offered.includes("tinyllama:latest") && !offered.includes(D), offered.join(","));
  S.modal = null;
  // A group this computer owns, with every model Private to it.
  await fresh({ version: 3, mode: "all", models: [], default_scope: "private", global_consent: {}, scopes: {}, swarms: {} }, true);
  const mine = GR.sharedHere({ swarm_public_key: "ab".repeat(32), role: "owner" });
  assert.ok(mine.includes("tinyllama:latest") && !mine.includes(D), String(mine));
  // Both ways: without the engine's word it is listed for the group.
  await fresh({ version: 3, mode: "all", models: [], default_scope: "private", global_consent: {}, scopes: {}, swarms: {} }, false);
  assert.ok(GR.sharedHere({ swarm_public_key: "ab".repeat(32), role: "owner" }).includes(D));
});

test("its switch can't be pressed into a change, and the saved choice stays as it is", async () => {
  const listed = { version: 3, mode: "list", models: [D, "tinyllama:latest"], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
  await fresh(listed, true);
  mk.callLog = [];
  await UI.acts.shareToggle(D);
  assert.ok(!mk.callLog.some(([c]) => c === "save_share_policy"), "nothing saved");
  assert.deepEqual(mk.sharePolicy.models, [D, "tinyllama:latest"], "its entry is kept");
  // Not counted as shared, though its entry says so.
  share(); await wait(20);
  assert.match(share(), />1 of 2</);
});

test("a pass in which the engine's description wasn't read keeps what was known: no flicker", async () => {
  await fresh(ALL, true);
  share(); await wait(20);
  assert.match(rowOf(share(), D), /Decision model/, "read: a decision model");
  // Ollama busy: the model is listed, its description not read.
  mk.decisionModels = {}; mk.unreadModels = { ollama: [D] };
  await reread(); share(); await wait(20);
  assert.ok(isDecisionModel(D));
  assert.match(rowOf(share(), D), /Decision model/, "still the decision row");
  assert.match(share(), />2 of 2</);
  // Read again, and it chats now: an ordinary row.
  mk.unreadModels = {};
  await reread(); share(); await wait(20);
  assert.ok(!isDecisionModel(D));
  assert.match(rowOf(share(), D), /data-act="shareToggle"/);
  // Never read as one: an unread pass marks nothing.
  mk.unreadModels = { ollama: [D] };
  await reread(); share(); await wait(20);
  assert.ok(!isDecisionModel(D));
  mk.unreadModels = {};
});
