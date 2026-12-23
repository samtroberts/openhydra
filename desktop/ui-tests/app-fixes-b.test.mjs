// Fixes from the live test of 7 Dec 2026, part B (Engines and Share models): the first share saves
// nothing until "Start sharing?" is answered, a rule holding sharing is named and can be lifted, a
// pause made under a rule shows and can be resumed, one "Starting…" while sharing starts, the
// Models row fits, no "Live" while closed or with nobody to use it, the price example follows the
// boxes, "Next Monday", the engine cards and address dialog, examples marked as examples, the
// scheduler's own line, and give-to-get. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-fixes-b.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { pauseUntil, untilWords, atWords, pauseChoices, PAUSE_CHOICES } = await import("../ui/app/pause.js");
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const { setSnap, snap } = await import("../ui/state.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
await reread();
const draw = (f, arg) => markupString(html`${f(arg)}`);
const modal = (name, arg) => { S.modal = { name, arg }; const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };
const share = (tab = "overview") => { S.screen = "share"; S.shareTab = tab; return draw(UI.screens.share); };
const MODEL = "tinyllama:latest";
const NOTHING = { version: 3, mode: "list", models: [], default_scope: "private" };
const clone = (o) => JSON.parse(JSON.stringify(o));

/** Walk the first-share dialog to "Start sharing" with one model for everyone. */
async function firstShare() {
  await UI.acts.shareStart();
  assert.equal(S.modal?.name, "shareflow", "a first share opens the dialog");
  UI.acts.flowStep("2"); UI.acts.flowPick(MODEL); UI.acts.flowStep("3"); UI.acts.flowReach("public"); UI.acts.flowStep("4");
  await UI.acts.flowShare();
}

test("B1: declining “Start sharing?” leaves the share policy as it was", async () => {
  mk.sharePolicy = clone(NOTHING); mk.sharingConfirmed = false; mk.declineStart = true;
  emit("share-policy-reset"); await reread();
  const before = clone(mk.sharePolicy);
  await firstShare();
  assert.equal(mk.provider, false, "nothing started");
  assert.deepEqual(mk.sharePolicy, before, "the policy file is put back: no model, no scope, no consent");
  assert.equal(S.sf.step, 3, "the dialog goes back to the question of who");
  S.modal = null; UI.after.forEach((f) => f(document.getElementById("win")));
  assert.match(share("models"), /0 of 2/, "the Models tab doesn't count it as shared");
  mk.declineStart = false;
});

test("B2: a share held by “not while I'm using this computer” says so, and can share while in use", async () => {
  mk.hold = "in_use";
  S.toasts = [];
  await firstShare();
  assert.equal(mk.provider, true);
  assert.equal(mk.sharePolicy.scopes[MODEL], "global");
  const step5 = modal("shareflow");
  assert.match(step5, /Ready to share/);
  assert.doesNotMatch(step5, /You're sharing/);
  assert.match(step5, /set up to share with everyone/);
  assert.match(step5, /quiet for 10 minutes/);
  assert.match(step5, /data-act="shareInUseToo"/);
  const t = S.toasts.find((x) => /set up to share/.test(x.msg));
  assert.ok(t && t.act === "shareInUseToo", JSON.stringify(S.toasts));
  S.modal = null;
  const page = share();
  assert.match(page, /Sharing is paused while you use this device/, "the Overview names the rule");
  assert.doesNotMatch(page, /paused by a rule/);
  assert.match(page, /data-act="shareInUseToo"/);
  await UI.acts.shareInUseToo();
  assert.equal(mk.schedule.rules.not_while_in_use, false, "the rule is unticked");
  mk.schedule.rules.not_while_in_use = true;   // the default again, for the tests below
  await UI.acts.schedReload();
});

test("B3: a pause made while a rule holds is shown, with Resume, here and in the title-bar menu", async () => {
  S.toasts = [];
  await UI.acts.sharePause("1 h"); await reread();
  let sh = live.sharing();
  assert.equal(sh.state, "paused");
  assert.equal(sh.hold, "in_use");
  // A one-hour pause made after 23:00 ends tomorrow, and says so (20 Dec: this failed only late in the evening).
  assert.match(sh.long, /^Paused until (tomorrow at )?\d\d:\d\d · also paused while you use this device/);
  let page = share();
  assert.match(page, /Sharing is paused until (tomorrow at )?\d\d:\d\d/);
  assert.match(page, /also paused while you use this device/);
  assert.match(page, /data-act="shareResume"/);
  const menu = draw(UI.pops.sharemenu);
  assert.match(menu, /Resume sharing/);
  assert.match(menu, /also paused while you use this device/);
  // Until resumed: the gate doesn't say, the app's record does.
  S.pauseSel = "manual"; await UI.acts.sharePause("sel"); await reread();
  sh = live.sharing();
  assert.equal(sh.state, "paused");
  assert.equal(sh.pausedUntil, null);
  assert.ok(S.toasts.some((x) => x.act === "shareResume"));
  // Resume ends the pause; the rule still holds, and the pause's toast goes.
  await UI.acts.shareResume(); await reread();
  sh = live.sharing();
  assert.equal(sh.state, "held");
  assert.equal(sh.label, "Paused while in use");
  assert.ok(!S.toasts.some((x) => x.act === "shareResume"), JSON.stringify(S.toasts));
});

test("B7: no row says Live while sharing is held, or when nobody can use it", async () => {
  let page = share("models");
  assert.doesNotMatch(page, />Live</, "held: no Live");
  assert.match(page, />Paused</);
  mk.hold = undefined; await reread();
  // My private groups, with no group: nobody can use it.
  await UI.acts.setReach("group:" + MODEL); await reread();
  page = share("models");
  assert.match(page, /Nobody yet/);
  await UI.acts.setReach("public:" + MODEL); await reread();
});

test("B6: one “Starting…” while sharing starts, before the provider answers", async () => {
  await call("stop_provider_now"); await reread();
  await call("start_provider"); await live.refreshState();   // running, but no word from the provider yet
  const old = snap;
  setSnap(old ? { ...old, gate: undefined, share: undefined } : null);
  const sh = live.sharing();
  assert.equal(sh.state, "warming");
  assert.equal(sh.label, "Starting up…");
  const page = share();
  assert.match(page, /Sharing is starting/);
  assert.doesNotMatch(page, /You're sharing/);
  if (!(snap?.network?.peers || []).length) assert.equal(live.net().state, "starting");
  await reread();
  assert.notEqual(live.sharing().state, "warming");
});

test("B4: a priced row shows the price short, spelled out on hover, in a table that may scroll", async () => {
  S.modal = { name: "price", arg: MODEL }; UI.modals.price(MODEL);
  S.priceForm.in = "0.20"; S.priceForm.out = "0.60";
  await UI.acts.priceSave(MODEL);
  const page = share("models");
  assert.match(page, />0\.20 in \/ 0\.60 out</);
  assert.doesNotMatch(page, />0\.20 in \/ 0\.60 out USDC per 1M tokens</, "the long form isn't in the row: its heading gives the unit");
  assert.match(page, /title="0\.20 in \/ 0\.60 out USDC per 1M tokens\./);
  assert.match(page, /class="tw shtab"/);
  assert.match(page, />Everyone</);
});

test("B8: the price example follows the two boxes", () => {
  let dlg = modal("price", MODEL);
  assert.match(dlg, /At 0\.20 in \/ 0\.60 out USDC per 1M tokens, a 1,000-token question with a 500-token answer comes to 0\.0005 USDC\./);
  S.priceForm.in = ""; S.priceForm.out = "";
  dlg = markupString(html`${UI.modals.price(MODEL).b}`);
  assert.match(dlg, /At 0\.10 in \/ 0\.30 out USDC per 1M tokens, .* comes to 0\.00025 USDC\./, "the placeholders when empty");
  S.priceForm.in = "abc";
  assert.match(markupString(html`${UI.modals.price(MODEL).b}`), /Type a price in each box/);
  assert.match(dlg, /data-filter/, "the boxes repaint as they are typed in (focus is kept by id)");
  S.modal = null;
});

test("B9: on a Monday, “Monday at 8:00” is next Monday, and says so", () => {
  const mon = new Date(2026, 11, 7, 3, 22);
  assert.equal(pauseChoices(mon).find(([k]) => k === "monday")[1], "Next Monday at 8:00");
  assert.equal(pauseChoices(new Date(2026, 11, 8, 3, 22)).find(([k]) => k === "monday")[1], "Monday at 8:00");
  assert.equal(pauseChoices(mon).length, PAUSE_CHOICES.length);
  const until = pauseUntil("monday", mon);
  assert.equal(untilWords(until, mon), "next Monday at 08:00");
  assert.equal(atWords(until, mon), "next Monday at 08:00");
  assert.equal(untilWords(new Date(2026, 11, 15, 8, 0).getTime(), mon), "15 Dec at 08:00");
});

test("B10, B11: Engines — no “can be started for you” beside Running; a bad address is refused beside the field", async () => {
  S.screen = "engines";
  const page = draw(UI.screens.engines);
  assert.match(page, /Running/);
  assert.doesNotMatch(page, /can be started for you/);
  await UI.acts.engineCustom();
  S.custEngine = "not a url";
  const saved = clone(mk.saved || {});
  await UI.acts.engineCustomSave();
  assert.equal(S.modal?.name, "enginecustom", "the dialog stays open");
  assert.match(S.custErr, /starts with http:\/\/ or https:\/\//);
  const dlg = modal("enginecustom");
  assert.match(dlg, /value="not a url"/, "what was typed is kept");
  assert.match(dlg, /isn(&#39;|')t an address this device can use/);
  assert.deepEqual(clone(mk.saved || {}), saved, "nothing saved");
  assert.ok(!S.toasts.some((t) => /Save failed/.test(t.msg)));
  S.custEngine = "http://user:pw@127.0.0.1:8000";
  await UI.acts.engineCustomSave();
  assert.match(S.custErr, /no user name or password/);
  S.modal = null;
});

test("B12, B15, B14, D11: examples marked, step 4 not repeated, the scheduler's own line, give-to-get", async () => {
  const earn = share("earnings");
  assert.match(earn, /<span class="exv">e\.g\.<\/span> \+21,288/);
  const over = share();
  assert.match(over, /class="exv"[^>]*>Example</);
  // Step 4.
  S.sf = { step: 4, only: null, pick: { [MODEL]: true }, reach: "public" };
  S.modal = { name: "shareflow" };
  const m = UI.modals.shareflow();
  assert.match(markupString(html`${m.t}`), /^While you(&#39;|')re away$/);
  assert.doesNotMatch(markupString(html`${m.b}`), /<h3>While you/);
  S.modal = null;
  // A rule holds: the scheduler's line still describes the scheduler.
  mk.hold = "battery"; await reread(); await UI.acts.schedReload();
  const tab = share("schedule");
  const line = tab.match(/<b>Use the scheduler<\/b><div>([^<]*)<\/div>/)[1];
  assert.doesNotMatch(line, /held|battery/i, line);
  assert.match(tab, /Sharing is held on battery\./, "said in the rules' panel");
  mk.hold = undefined; await reread();
  // Nothing served: "—", as Wallet says.
  const { giveToGet } = await import("../ui/app/s-share.js");
  assert.equal(giveToGet(0, 40), "—");
  assert.equal(giveToGet(0, 0), "—");
  assert.equal(giveToGet(10, 0), "∞");
  assert.equal(giveToGet(30, 20), "1.5×");
  assert.match(share(), /<div class="v">[^<]*<\/div><div class="l">give-to-get/);
});
