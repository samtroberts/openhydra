// 12 Dec 2026, "a model's audience never widens silently" (live run incident): a model shared only
// with card holders was found shared with everyone after a session on the Scheduler tab. These tests
// replay that session and every other action that saves the share policy, and check that a model's
// scope changes only when the action is a choice of scope for that model; that the backend (here its
// stand-in, mirroring desktop/src-tauri/src/main.rs › guard_share_widening) refuses a wider audience
// nobody chose; and that overlays (menus, dialogs, toasts) are never drawn transparent while their
// opening animation waits for a frame a covered window doesn't get (the clicks that "didn't
// register"). Run with `node --test desktop/ui-tests/app-audience-1212.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const share = await import("../ui/app/s-share.js");
const { emit } = await import("../ui/bus.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
const OWN = "5a1f".repeat(16), NG = "0".repeat(64);
const H = "tinyllama:latest", B = "llama3.2:1b";
mk.swarms = [{ swarm_public_key: OWN, fingerprint: "5A1F", label: "Roberts family", role: "owner", created_at: 0, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] }];
for (const f of UI.boot || []) await f();
await call("start_gateway");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };

/** The file: H for card holders only (its "no group" mark), nothing else; sharing on or off. */
async function holderFile(sharing = true, extra = {}) {
  mk.sharePolicy = { version: 3, mode: "list", models: [H], default_scope: "global", scopes: { [H]: "holder" }, global_consent: {}, default_global_consent: null, swarms: { [H]: [NG] }, ...extra };
  mk.provider = sharing; mk.sharingConfirmed = true;
  mk.declineStart = false; mk.declineGlobal = false; mk.declineHolder = false; mk.declineNative = false;
  S.modal = null; S.confirm = null; S.pop = null;
  emit("share-policy-reset"); await reread();
}
const scopeOf = (m) => (mk.sharePolicy.scopes || {})[m];
const holderStays = (what) => {
  assert.equal(scopeOf(H), "holder", `${what}: still card holders only`);
  assert.ok((mk.sharePolicy.models || []).includes(H) || mk.sharePolicy.mode === "all", `${what}: still shared`);
  assert.equal((mk.sharePolicy.global_consent || {})[H], undefined, `${what}: no consent to everyone`);
};
/** Run an action that may ask in the in-app confirm, answering yes. */
async function yes(run) {
  const p = run();
  for (let i = 0; i < 40 && !S.confirm; i++) await wait(5);
  if (S.confirm) UI.acts.confirmYes();
  return p;
}

test("the incident, replayed: card holders chosen in the set-up dialog, then the two pause rules switched off: still card holders only", async () => {
  await holderFile(false);
  mk.sharingConfirmed = false;   // Cards › "Turn on" opened the set-up dialog in the live run
  await reread();
  S.screen = "cards";
  await UI.acts.shareStart(); await wait(10);
  assert.equal(S.modal?.name, "shareflow");
  UI.modals.shareflow();
  UI.acts.flowStep(2); UI.acts.flowStep(3); UI.acts.flowReach("link"); UI.acts.flowStep(4); UI.modals.shareflow();
  await UI.acts.flowShare(); await wait(10);
  holderStays("after the set-up dialog");
  assert.equal(mk.provider, true);
  UI.acts.go("share|shareTab=models"); S.modal = null; await reread();
  S.shareTab = "schedule"; UI.screens.share();
  const saves = mk.policySaves || 0;
  await UI.acts.schedRule("not_on_battery"); await reread();
  await UI.acts.schedRule("not_while_in_use"); await reread();
  assert.equal(mk.schedule.rules.not_on_battery, false, "On battery: off");
  assert.equal(mk.schedule.rules.not_while_in_use, false, "I'm using this computer: off");
  assert.equal(mk.policySaves || 0, saves, "a pause rule never writes the share policy");
  S.shareTab = "models"; UI.screens.share(); await wait(20); await reread(); UI.screens.share();
  holderStays("after the pause rules");
});

test("every other action that saves something leaves the card-holder model's scope alone", async () => {
  await holderFile(true);
  const steps = [
    ["the scheduler switch", () => UI.acts.schedToggle()],
    ["an hour painted", () => UI.acts.schedCell("0,3")],
    ["a pause rule", () => UI.acts.schedRule("not_on_battery")],
    ["the quiet minutes", () => UI.acts.schedQuiet("", null, { value: "15" })],
    ["Limits › memory for models", () => UI.acts.schedMemCap("", null, { value: "8" })],
    ["a price", async () => { S.modal = { name: "price", arg: H }; S.priceForm = { in: "0.10", out: "0.20", err: "" }; await UI.acts.priceSave(H); }],
    ["Rescan", () => UI.acts.shareRescan()],
    ["another model's Shared switch", () => UI.acts.shareToggle(B)],
    ["another model's Shared switch, off again", () => yes(() => UI.acts.shareToggle(B))],
    ["the set-up dialog for another model, everyone", () => share.applyShare([B], "public", true)],
    ["the set-up dialog for another model, my groups", () => share.applyShare([B], "group", true)],
    ["the set-up dialog for another model, this computer", () => share.applyShare([B], "device", true)],
    ["Share everything", () => UI.acts.shareAll()],
    ["Share everything, off", () => UI.acts.shareAll()],
    ["Let my other devices make a model public", () => UI.acts.shareRemote()],
    ["the card maker, for card holders", async () => {
      Object.assign(S.cw, { step: 1, model: H, reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: H, ttl: "30" });
      S.modal = { name: "cardnew" }; UI.modals.cardnew();
      await UI.acts.cwNext(); assert.equal(S.cw.reach, "holder", "preselected from the file"); S.cw.consent = true; await UI.acts.cwNext();
      await UI.acts.cardCreate(); S.modal = null;
    }],
  ];
  for (const [what, run] of steps) {
    await run(); await wait(5); await reread();
    holderStays(what);
  }
});

test("the set-up dialog for the card-holder model itself, with each choice: only the chosen scope", async () => {
  for (const [reach, scope] of [["group", "private"], ["device", "device"], ["public", "global"], ["link", "holder"]]) {
    await holderFile(true);
    assert.ok(await share.applyShare([H], reach, true), reach);
    assert.equal(scopeOf(H), scope, reach);
    const c = mk.policyCalls.at(-1)?.choice;
    if (scope === "global") assert.deepEqual(c?.models, { [H]: "global" }, "the save names the choice");
  }
});

test("the backend's guard (stand-in): a whole-policy save that makes a model reach more people than chosen is refused, and nothing changes", async () => {
  await holderFile(true);
  const before = JSON.stringify(mk.sharePolicy);
  const wider = { ...mk.sharePolicy, scopes: { [H]: "global" }, global_consent: { [H]: Date.now() }, swarms: {} };
  await assert.rejects(call("save_share_policy", { policy: wider }), /Not saved: this would let more people use tinyllama:latest than you chose/);
  assert.equal(JSON.stringify(mk.sharePolicy), before);
  // A page copy that leaves the scope out keeps the file's.
  const gap = { ...mk.sharePolicy, scopes: {}, default_global_consent: 5 };
  await call("save_share_policy", { policy: gap });
  assert.equal(scopeOf(H), "holder");
  // Chosen: allowed.
  await call("save_share_policy", { policy: wider, choice: { models: { [H]: "global" } } });
  assert.equal(scopeOf(H), "global");
});

test("Who can use it › Everyone on the card-holder model: allowed, because the save carries that choice", async () => {
  await holderFile(true);
  await UI.acts.setReach(`public:${H}`);
  assert.equal(scopeOf(H), "global");
  assert.deepEqual(mk.policyCalls.at(-1).choice, { models: { [H]: "global" }, all: false });
});

test("the Shared switch on a model whose file still says 'everyone' shares it with your groups, not everyone", async () => {
  await holderFile(false, { scopes: { [H]: "holder", [B]: "global" }, global_consent: { [B]: 1 } });
  await UI.acts.shareToggle(B); await wait(5);
  assert.ok(mk.sharePolicy.models.includes(B));
  assert.equal(scopeOf(B), "private", "the switch never makes a model public");
  assert.equal((mk.sharePolicy.global_consent || {})[B], undefined);
  holderStays("another model switched on");
});

test("a share that didn't start is put back exactly, also when that means 'everyone' again", async () => {
  await holderFile(false, { scopes: { [H]: "global" }, global_consent: { [H]: 7 }, swarms: {} });
  mk.declineStart = true;
  assert.equal(await share.applyShare([H], "link", true), false);
  assert.equal(scopeOf(H), "global", "put back");
  assert.equal(mk.sharePolicy.global_consent[H], 7);
  mk.declineStart = false;
});

test("sharing off: after a save, the screen follows the file again, and never writes an old copy back", async () => {
  // "Share everything" saved from this screen while sharing is off ...
  await holderFile(false);
  await UI.acts.shareAll(); await reread();
  assert.equal(mk.sharePolicy.mode, "all");
  mk.provider = false; await reread();   // and sharing stopped again (the tray, say)
  // ... then the file changes elsewhere (another screen, a group device): nothing shared but H.
  mk.sharePolicy = { version: 3, mode: "list", models: [H], default_scope: "global", scopes: { [H]: "holder" }, global_consent: {}, default_global_consent: 1, swarms: { [H]: [NG] } };
  await live.refreshPolicy();
  mk.policyCalls = [];
  // A change for B only: written over the file as it is now, not over this screen's old copy.
  await share.setModelScope(B, "device");
  const sent = mk.policyCalls.at(-1)?.policy;
  assert.ok(sent, "saved");
  assert.equal(sent.mode, "list", "not the old 'everything'");
  assert.deepEqual([...sent.models].sort(), [H].sort(), "B isn't shared by a scope change");
  holderStays("after a scope change elsewhere");
  assert.equal(mk.sharePolicy.mode, "list");
});

// ── the clicks that didn't register ──
test("menus, dialogs, the drawer and toasts never open transparent: a covered window that runs no animation frame still shows them", () => {
  const css = readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8");
  const enter = [...css.matchAll(/([^{}]*\.enter[^{}]*)\{animation:(\w+)/g)].map((x) => x[2]);
  for (const k of ["sheetIn", "popIn", "drawerIn", "toastIn"]) assert.ok(enter.includes(k), `the enter animation ${k} is found`);
  for (const name of new Set(enter)) {
    const kf = (css.match(new RegExp(`@keyframes ${name}\\{([^}]*\\})`)) || [])[1];
    assert.ok(kf != null, `@keyframes ${name}`);
    assert.doesNotMatch(kf, /opacity\s*:\s*0(?![.\d])/, `${name} starts transparent: an overlay you can click but not see`);
  }
});
