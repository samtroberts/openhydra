// Fixes from the 7 Dec 2026 live test, part C (Models, Cards, Connect tools): report-C defects 1–12,
// report-B defect 5, and the two extras (prices read on opening Models, logos on the Models screen).
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-fixes-c.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const P = await import("../ui/app/prices.js");
const ST = await import("../ui/state.js");   // a namespace: ST.snap is the live value
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await call("start_provider"); await call("confirm_sharing", {}).catch(() => {});
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
await reread();
const mk = globalThis.window.__ohMock;
const draw = (f, arg) => markupString(html`${f(arg)}`);
const settle = () => new Promise((r) => setTimeout(r, 0));
const modal = (name, arg) => { if (!S.modal || S.modal.name !== name) S.modal = { name, arg }; const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };
const drawer = (name, arg) => { const d = UI.drawers[name](arg); return markupString(html`${d.h || ""}${d.b}${d.f || ""}`); };
const MODEL = "tinyllama:latest";   // on this computer, shared with everyone, and shared by two others
/** The markup inside the planned blocks, and outside them. */
function split(m) {
  const parts = m.split('<div class="planned"');
  return { outside: parts[0] + parts.slice(1).map((p) => p.slice(p.indexOf("</div>") + 6)).join(""), planned: parts.slice(1).join("") };
}

test("C1 + C6: a public card needs the licence box, which is live; only the other choices are planned", async () => {
  S.modal = null;
  Object.assign(S.cw, { step: 2, model: MODEL, consent: false, busy: false, reach: "public" });   // (9 Dec: step 2 is a real choice; see app-card-scope)
  let dlg = modal("cardnew");
  const box = dlg.indexOf("I&#39;m allowed to share this model") >= 0 ? "I&#39;m allowed to share this model" : "I'm allowed to share this model";
  assert.ok(dlg.includes(box), "the box is asked");
  const pl = dlg.indexOf('class="planned'), chkAt = dlg.indexOf('data-arg="cw.consent"');
  assert.ok(chkAt > 0 && (pl < 0 || chkAt < pl || chkAt > dlg.indexOf("</button></div>", pl)), "the tick box is outside the planned (inert) block");
  assert.match(dlg, /data-act="cwNext" disabled/, "Continue is off until it is ticked");
  await UI.acts.cwNext();
  assert.equal(S.cw.step, 2, "and Continue does nothing without it");
  // (L7: all three choices are real now; nothing in step 2 is Planned.)
  const plannedPart = pl < 0 ? "" : dlg.slice(pl);
  assert.doesNotMatch(plannedPart, /Everyone on OpenHydra|Only a private group|Only people who hold the card/, "the real choices aren't tagged Planned");
  assert.doesNotMatch(plannedPart, /aria-checked="true"/, "nothing in the planned list reads as chosen");
  // Ticked: Continue works.
  UI.acts.toggle("cw.consent");
  dlg = modal("cardnew");
  assert.doesNotMatch(dlg, /data-act="cwNext" disabled/);
  await UI.acts.cwNext();
  assert.equal(S.cw.step, 3);
  // Step 3: the region the app leaves empty reads "Not set".
  dlg = modal("cardnew");
  assert.match(dlg, /<option value="" selected>Not set<\/option>/);
  assert.doesNotMatch(dlg, /<option value="Asia" selected>/);
  // Creating is refused without the box too (not only the button): back to step 2, nothing made.
  S.cw.consent = false;
  dlg = modal("cardnew");
  assert.match(dlg, /data-act="cardCreate" disabled/);
  const before = JSON.stringify(mk.prices.models);
  await UI.acts.cardCreate();
  assert.equal(S.cw.step, 2, "sent back to the box");
  assert.equal(JSON.stringify(mk.prices.models), before, "nothing saved");
  // A different model needs its own tick.
  S.cw.consent = true; UI.acts.cwModel("llama3.2:1b");
  assert.equal(S.cw.consent, false);
  S.modal = null;
});

test("C1: the share sheet doesn't make a public card nobody agreed to", async () => {
  S.modal = { name: "cardshare", arg: "llama3.2:1b" };
  UI.modals.cardshare("llama3.2:1b");    // just opened: it tries to make the card
  await settle(); await settle();
  const m = UI.modals.cardshare("llama3.2:1b");
  const out = markupString(html`${m.b}`);
  assert.match(out, /data-act="cardForModel"/, "it sends you to New card instead");
  assert.doesNotMatch(out, /Copy link/);
  S.modal = null;
});

test("C2 + C10: a card's price shows on its tile and in Details; the preview goes back to the sheet", async () => {
  S.modal = { name: "cardnew" };
  Object.assign(S.cw, { step: 3, model: MODEL, consent: true, busy: false, reach: "public" });
  modal("cardnew");                       // drawn once: the dialog is open
  Object.assign(S.cw, { pricedFor: MODEL, pin: "0.25", pout: "0.75" });
  await UI.acts.cardCreate();
  assert.equal(S.cw.step, 4, "made");
  S.screen = "cards"; S.cardTab = "mine";
  const page = draw(UI.screens.cards);
  assert.match(page, /0\.25 in \/ 0\.75 out USDC per 1M tokens/, "on the tile");
  const det = drawer("card", MODEL);
  assert.match(det, /0\.25 in \/ 0\.75 out USDC per 1M tokens\. That is the provider/);
  assert.match(det, /Nothing is charged unless payment channels are on/);
  assert.doesNotMatch(det, /<dd>Paid<\/dd>/);
  // Preview the page, then Back: the same sheet (the card made, not a fresh dialog).
  const sheet = S.modal;
  UI.acts.cardPage();
  assert.equal(S.modal.name, "cardpage");
  assert.match(modal("cardpage"), /data-act="cardPageClose">Back</);
  UI.acts.cardPageClose();
  assert.equal(S.modal, sheet, "back to the share sheet");
  assert.match(modal("cardnew"), /is ready/);
  // From the card's menu (no dialog open), it just closes.
  S.modal = null; UI.acts.cardPage(); UI.acts.cardPageClose();
  assert.equal(S.modal, null);
  await P.setOwnPrice(MODEL, null);
});

test("C8: switching between Paste a link and Open a file drops the last error", () => {
  S.modal = { name: "cardadd" }; modal("cardadd");
  Object.assign(S.ca, { src: "paste", text: "openhydra:card:junk", stage: "broken", err: "card is malformed" });
  assert.match(modal("cardadd"), /Could not read this card/);
  UI.acts.caSrc("file");
  const dlg = modal("cardadd");
  assert.equal(S.ca.src, "file");
  assert.doesNotMatch(dlg, /Could not read this card/);
  assert.match(dlg, /data-act="caSrc" data-arg="paste"/);
  S.modal = null;
});

test("C3 + B5: model details: paths in plain words, a count that matches the rows, a table that fits", async () => {
  await live.refreshStatus();
  let d = drawer("model", MODEL);
  assert.doesNotMatch(d, /Not connected/);
  assert.match(d, /Connects when used/, "a computer with no open connection");
  assert.match(d, />Direct</, "an open connection keeps its path");
  const ths = (d.match(/<th[ >]/g) || []).length;
  assert.equal(ths, 4, "four columns: trust sits under the computer's id");
  assert.match(d, /3 peers share it/, "the heading counts the rows");
  // Shared with everyone, but paused by a rule: say paused, not "not with everyone".
  ST.snap.share.announced_models = [];
  ST.snap.gate = { ...(ST.snap.gate || {}), state: "held", hold: "in_use" };
  d = drawer("model", MODEL);
  assert.doesNotMatch(d, /not with everyone/);
  assert.match(d, /shared with everyone · paused/);
  assert.match(d, /sharing is paused now \(Paused while in use\)/);
  const rows = (d.match(/<tr>/g) || []).length - 1;   // minus the header row
  assert.equal(rows, 3);
  assert.match(d, /3 peers have it · 2 share it now/, "the count matches the rows");
  // Shared with a group only: that is what "not with everyone" means.
  mk.sharePolicy = { ...mk.sharePolicy, default_scope: "swarm" }; await live.refreshPolicy();
  ST.snap.share.announced_models = [];
  d = drawer("model", MODEL);
  assert.match(d, /with your private groups only, not with everyone/);
  mk.sharePolicy = { ...mk.sharePolicy, default_scope: "global" }; await live.refreshPolicy();
  await live.refreshStatus();
});

test("C4 + C5: a model on this computer is never over the cap; trusted counts say they count others", async () => {
  P.resetPrices(); await P.loadOwnPrices();
  S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table"; S.mf.q = "";
  draw(UI.screens.models); await settle(); await settle();
  S.modal = { name: "pricecap" }; modal("pricecap");
  S.capText = "0.01"; await UI.acts.capSave();
  assert.match(drawer("model", "qwen2.5:7b"), /over your cap/, "another computer's model is marked");
  assert.doesNotMatch(drawer("model", MODEL), /over your cap/, "this computer's own model is not");
  S.modal = { name: "pricecap" }; modal("pricecap"); await UI.acts.capSave("clear");
  let page = draw(UI.screens.models);
  assert.match(page, /2 of 2 others trusted/);
  assert.match(page, /This device isn(&#39;|')t counted/);
  S.mf.view = "tiles";
  page = draw(UI.screens.models);
  assert.match(page, /2 of 2 others trusted/);
  S.mf.view = "table";
});

test("C12 + extras: Sort sits with its menu; prices read as reading at first; marks carry the model id", async () => {
  P.resetPrices();
  S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table"; S.mf.q = "";
  let page = draw(UI.screens.models);   // the first draw starts the price reading
  assert.match(page, /Reading…/, "not Free before the first reading");
  // (9 Dec: the notes under the Models list were removed at the owner's request; app-partly-1-10.test.mjs R5.)
  await settle(); await settle();
  page = draw(UI.screens.models);
  assert.doesNotMatch(page, /Reading…/);
  assert.match(page, /0\.15 in \/ 0\.60 out/);
  // Sort and its menu stay together.
  assert.match(page, /<span class="row nw tight sortby"><span class="sm sub">Sort<\/span><select/);
  // Logos: the marks carry the model's id, which logos.js asks about.
  assert.match(page, /class="mlogo c-qwen sm" data-m="qwen2\.5:7b"/);
  S.mf.view = "tiles";
  assert.match(draw(UI.screens.models), /data-m="qwen2\.5:7b"/);
  S.mf.view = "table";
  assert.match(markupString(html`${UI.drawers.model("qwen2.5:7b").h}`), /data-m="qwen2\.5:7b"/);
});

test("C7: See what changes shows the plan and writes only after Connect; Connect itself goes straight to apply", async () => {
  S.screen = "connect"; S.connectTab = "tools";
  draw(UI.screens.connect); await settle(); await settle();
  if (mk.connected) delete mk.connected.continue;
  assert.match(draw(UI.screens.connect), /data-act="toolPlan" data-arg="continue">See what changes/);
  await UI.acts.toolPlan("continue");
  assert.equal(S.modal?.name, "connpreview");
  assert.ok(!mk.connected?.continue, "nothing written yet");
  const dlg = modal("connpreview");
  assert.match(dlg, /Nothing is written until you press Connect/);
  assert.match(dlg, /~\/\.continue\/config\.yaml/, "the file from connector_plan");
  assert.match(dlg, /comments\/spacing are not preserved/, "the plan's warning for a YAML config");
  assert.match(dlg, /data-act="toolConnectApply" data-arg="continue"/);
  assert.match(dlg, /data-act="close">Cancel/);
  UI.acts.close();
  assert.ok(!mk.connected?.continue, "Cancel writes nothing");
  await UI.acts.toolConnect("continue");
  assert.notEqual(S.modal?.name, "connpreview", "Connect opens no dialog of the app's own");
  assert.equal(mk.connected.continue, true, "Connect applies (the backend's own confirmation is the one ask)");
  await call("connector_disconnect", { key: "continue" });
  S.modal = null;
});

test("C9 + C11: the shown key wraps; code boxes wrap long lines", async () => {
  S.screen = "connect"; S.connectTab = "api";
  await UI.acts.keyShow();
  const page = draw(UI.screens.connect);
  assert.match(page, /<code class="code keybox" style="white-space:pre-wrap;overflow-wrap:anywhere"[^>]*>oh-/);
  UI.acts.keyHide();
  const css = readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8");
  assert.match(css, /\.codew>\.code\{white-space:pre-wrap;overflow-wrap:anywhere/);
  S.screen = "home";
});
