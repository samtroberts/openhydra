// Share models › Models (8 Dec 2026): the header's words while sharing is closed, "Share
// everything" and its note, the consent step before a model named as uncensored goes to everyone
// (asked once per model, also through "Share everything" and the first-share dialog), deleting a
// model from Ollama, and serving a group this computer belongs to. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-share-models.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const SH = await import("../ui/app/s-share.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const { setEngines } = await import("../ui/state.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
const draw = (f, arg) => markupString(html`${f(arg)}`);
const modal = (name, arg) => { S.modal = { name, arg }; const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };
const share = () => { S.screen = "share"; S.shareTab = "models"; return draw(UI.screens.share); };
const clone = (o) => JSON.parse(JSON.stringify(o));
const fresh = async (pol) => { mk.sharePolicy = clone(pol); emit("share-policy-reset"); await reread(); };
const MODEL = "tinyllama:latest", ABL = "dolphin-mistral:7b-abliterated";
const LIST = (models, scopes = {}) => ({ version: 3, mode: "list", models, default_scope: "private", scopes, global_consent: Object.fromEntries(Object.entries(scopes).filter(([, v]) => v === "global").map(([k]) => [k, 1])) });
const rs = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

mk.sharingConfirmed = true;
await call("start_gateway");
await reread();

test("the page's name rule and delete reasons are the backend's", () => {
  const agent = rs("../../agent/src/share_policy.rs");
  assert.match(agent, /\["abliterat", "uncensor", "decensor"\]\.iter\(\)\.any/, "the agent's words");
  assert.deepEqual(SH.UNCENSORED_WORDS, ["abliterat", "uncensor", "decensor"]);
  for (const yes of [ABL, "huihui_ai/Qwen3-ABLITERATED:8b", "llama3-uncensored", "x-Decensored"]) assert.ok(SH.isUncensoredName(yes), yes);
  for (const no of ["qwen3:8b", "dolphin-mistral:7b", MODEL]) assert.ok(!SH.isUncensoredName(no), no);
  const main = rs("../src-tauri/src/main.rs");
  for (const [engine, why] of Object.entries(SH.CANNOT_DELETE)) assert.ok(main.includes(JSON.stringify(why)), `${engine}: the backend says the same`);
});

test("“Share everything” and the note under the table say what the saved policy does", async () => {
  await fresh(LIST([MODEL], { [MODEL]: "global" }));
  let page = share();
  assert.match(page, /aria-checked="mixed" data-act="shareAll"/, "a hand-picked list is a selection");
  assert.match(page, /New models appear here switched off/, "mode list: a new model isn't shared");
  assert.match(page, /title="Sharing a selection, so a model added later stays off\.[^"]*goes to everyone, and you&#39;re asked first\."/);
  await fresh({ version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1 });
  page = share();
  assert.match(page, /aria-checked="true" data-act="shareAll"/);
  assert.match(page, /New models are shared as soon as they appear/);
});

test("paused: the header says so beside the count, and “Announce now” is off; the tab's count says what it counts", async () => {
  await fresh(LIST([MODEL], { [MODEL]: "global" }));
  await call("start_provider"); await reread();
  let page = share();
  assert.match(page, />\d+ announced</);
  assert.match(page, /data-act="shareAnnounce" (?!disabled)/);
  await call("pause_sharing", { untilMs: null }); await reread();
  page = share();
  assert.match(page, />Paused · \d+ announced</, "paused: not a bare count beside “1 of 2”");
  assert.match(page, /title="Sharing is paused, so nothing is listed now\./);
  assert.match(page, /data-act="shareAnnounce" disabled title="Sharing is paused, so nothing would be announced"/);
  assert.match(page, /title="Switched on for sharing: 1 of 2 models on this computer\./);
  await call("resume_sharing"); await call("stop_provider_now"); await reread();
});

test("an uncensored model: the consent step before everyone, asked once, never skipped by the page", async () => {
  mk.extraOllama = [ABL]; mk.nativeAsked = [];
  await fresh(LIST([MODEL], { [MODEL]: "global" }));
  // The menu says it will ask.
  assert.match(draw(UI.pops.reach, ABL), /Named as uncensored: you&#39;re asked first/);
  await UI.acts.setReach("public:" + ABL);
  assert.equal(S.modal?.name, "hostgate", "the step comes first");
  assert.ok(!(mk.sharePolicy.models || []).includes(ABL), "nothing saved yet");
  let dlg = modal("hostgate", S.modal.arg);
  assert.doesNotMatch(dlg, /From the model's page|Planned|Limits/, "no made-up quote, no example, no planned limits");
  assert.match(dlg, /named as uncensored or abliterated/);
  assert.match(dlg, /data-act="hostAgree" disabled/, "not without the box");
  await UI.acts.hostAgree();
  assert.ok(!(mk.sharePolicy.models || []).includes(ABL), "an unticked box shares nothing");
  // Declined in the computer's own dialog: nothing recorded.
  mk.declineNative = true;
  await UI.acts.setReach("public:" + ABL);
  S.hostOk = true;
  assert.match(modal("hostgate", S.modal.arg), /data-act="hostAgree" >|data-act="hostAgree">/);
  await UI.acts.hostAgree();
  assert.deepEqual(mk.nativeAsked, [ABL], "the backend asked");
  assert.equal(mk.sharePolicy.uncensored_consent?.[ABL], undefined);
  mk.declineNative = false; mk.nativeAsked = [];
  await UI.acts.setReach("public:" + ABL);
  S.hostOk = true; await UI.acts.hostAgree(); await reread();
  assert.ok(mk.sharePolicy.models.includes(ABL) && mk.sharePolicy.scopes[ABL] === "global");
  assert.ok(mk.sharePolicy.uncensored_consent[ABL] > 0, "recorded with the model");
  assert.deepEqual(mk.nativeAsked, [ABL]);
  assert.doesNotMatch(share(), /Needs OK/);
  // Off and on again: not asked again (the agreement stays with the model).
  await UI.acts.shareToggle(ABL); await reread();
  assert.ok(mk.sharePolicy.uncensored_consent[ABL] > 0, "kept when switched off");
  S.modal = null;
  await UI.acts.setReach("public:" + ABL); await reread();
  assert.notEqual(S.modal?.name, "hostgate", "asked once per model");
  assert.ok(mk.sharePolicy.models.includes(ABL));
});

test("an uncensored model can't reach everyone through “Share everything” without the step", async () => {
  mk.extraOllama = [ABL]; mk.nativeAsked = [];
  await fresh(LIST([MODEL], { [MODEL]: "global" }));
  await UI.acts.shareAll(); await reread();
  assert.equal(mk.sharePolicy.mode, "all");
  assert.equal(S.modal?.name, "hostgate", "asked after “Share everything”");
  assert.match(modal("hostgate", S.modal.arg), /“Share everything” is on\. This model is not shared with anyone else until you agree here\./);
  assert.equal(mk.sharePolicy.uncensored_consent?.[ABL], undefined);
  S.modal = null;
  const page = share();
  assert.match(page, /Needs OK/, "the row says it waits");
  await UI.acts.setReach("public:" + ABL);
  S.hostOk = true; await UI.acts.hostAgree(); await reread();
  assert.ok(mk.sharePolicy.uncensored_consent[ABL] > 0);
  assert.deepEqual(mk.nativeAsked, [ABL]);
  await call("stop_provider_now"); await reread();
});

test("the first-share dialog asks in its last step, and shares only with the box ticked", async () => {
  mk.extraOllama = [ABL]; mk.nativeAsked = [];
  await fresh(LIST([]));
  await UI.acts.shareAdd(ABL);
  assert.equal(S.modal?.name, "shareflow");
  UI.acts.flowReach("public"); UI.acts.flowStep("4");
  let step = modal("shareflow");
  assert.match(step, /is named as uncensored/);
  assert.match(step, /data-act="flowShare" disabled/);
  await UI.acts.flowShare();
  assert.ok(!(mk.sharePolicy.models || []).includes(ABL), "not without the box");
  UI.acts.flowHostOk();
  step = modal("shareflow");
  assert.match(step, /data-act="flowShare" >|data-act="flowShare">/);
  await UI.acts.flowShare(); await reread();
  assert.ok(mk.sharePolicy.models.includes(ABL) && mk.sharePolicy.uncensored_consent[ABL] > 0);
  assert.deepEqual(mk.nativeAsked, [ABL]);
  // For private groups there is no such step.
  mk.extraOllama = [ABL, "llama3-uncensored"];
  await reread();
  await UI.acts.shareAdd("llama3-uncensored");
  UI.acts.flowReach("group"); UI.acts.flowStep("4");
  assert.doesNotMatch(modal("shareflow"), /named as uncensored/);
  S.modal = null;
  await call("stop_provider_now");
  mk.extraOllama = []; await reread();
});

test("Delete from this computer: Ollama only, never while shared, named with its engine and size, gone after", async () => {
  await fresh(LIST([MODEL], { [MODEL]: "global" }));
  // Ollama: the menu item works.
  assert.match(draw(UI.pops.lmodel, MODEL), /data-act="delAsk" data-arg="tinyllama:latest"/);
  assert.doesNotMatch(draw(UI.pops.lmodel, MODEL), /Deleting a model from its engine is planned/);
  // Shared: refused, with the way out.
  let dlg = modal("delmodel", MODEL);
  assert.match(dlg, /Delete tinyllama/);
  assert.match(dlg, /<dt>Engine<\/dt><dd>Ollama<\/dd><dt>Size<\/dt><dd>0\.6 GB<\/dd>/);
  assert.match(dlg, /This can't be undone/);
  assert.match(dlg, /This model is shared\. Switch it off first/);
  assert.match(dlg, /class="btn sm badf" data-act="delModel" data-arg="tinyllama:latest" disabled/);
  // A page that skipped the dialog is refused by the backend.
  await assert.rejects(call("delete_engine_model", { model: MODEL }), /Switch it off first/);
  // Under “Share everything”: the dialog says so.
  await fresh({ version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1 });
  assert.match(modal("delmodel", MODEL), /“Share everything” is on/);
  // Not shared: it goes, and the row with it.
  await fresh(LIST([]));
  dlg = modal("delmodel", "llama3.2:1b");
  assert.match(dlg, /data-act="delModel" data-arg="llama3\.2:1b" ?>/);
  S.modal = { name: "delmodel", arg: "llama3.2:1b" };
  await UI.acts.delModel("llama3.2:1b");
  assert.deepEqual(mk.deletedModels, ["llama3.2:1b"]);
  assert.equal(S.modal, null);
  assert.doesNotMatch(share(), /llama3\.2:1b/);
  mk.deletedModels = []; await reread();
  // Another engine: the item stays, switched off, with the true reason.
  setEngines([{ label: "lm-studio", url: "http://127.0.0.1:1234", models: ["qwen3-4b"], sizes: {} }]);
  const menu = draw(UI.pops.lmodel, "qwen3-4b");
  assert.match(menu, /<button class="mi bad" disabled title="LM Studio has no way to delete a model from another app\./);
  assert.doesNotMatch(menu, /data-act="delAsk"/);
  await reread();
});

test("a group this computer belongs to and may serve can be chosen for a model", async () => {
  const PK = "ab".repeat(32);
  mk.swarms = [{ swarm_public_key: PK, fingerprint: "ABCD-EF01", label: "Roberts family", role: "member", member_can_provide: true, members: [], revoked_members: [], pending: [], catalogue: [] },
    { swarm_public_key: "cd".repeat(32), fingerprint: "1111-2222", label: "Club", role: "member", member_can_provide: false, members: [], revoked_members: [], pending: [], catalogue: [] }];
  await fresh(LIST([MODEL], { [MODEL]: "private" }));
  assert.match(draw(UI.pops.reach, MODEL), /Choose which groups…/);
  await UI.acts.groupScope(MODEL);
  assert.equal(S.modal?.name, "groupscope", "no owned group, but one to serve: the dialog opens");
  assert.equal(S.gsMode, "some");
  const dlg = modal("groupscope", MODEL);
  assert.match(dlg, /Roberts family/);
  assert.match(dlg, /you're a member and may serve it/);
  assert.doesNotMatch(dlg, /Club/, "a group it may only use isn't offered");
  assert.doesNotMatch(dlg, /Planned/);
  assert.match(dlg, /you own none yet, so nobody else could use it/);
  UI.acts.gsTick(PK);
  await UI.acts.groupScopeSave(MODEL); await reread();
  assert.deepEqual(mk.sharePolicy.swarms[MODEL], [PK], "bound to the group, as the agent's serve gate and adverts read it");
  assert.doesNotMatch(share(), /Nobody yet/);
  mk.swarms = [];
});
