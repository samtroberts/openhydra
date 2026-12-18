// 12 Dec 2026: "Replace with a new card" after the app restarted stopped with "Couldn't make the new
// card: undefined" — the licence box is remembered only while the app runs, so making the new card
// asked for it again, and Replace took that as a failure. Now Replace opens the card maker on the
// same model, kind and length with a note; once the new card is made the old one is cancelled (the
// backend asks first). Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-replace-1212.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function setPolicy(p) { mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, ...p }; mk.provider = true; await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus(); }
const MODEL = "tinyllama:latest";
/** A key card made long ago (a card the backend lists, not one made in this run, so the box isn't remembered). */
async function oldKeyCard() {
  cards.forgetAgreements();   // as after a restart: the licence box isn't remembered
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  await setPolicy({ mode: "list", models: [MODEL], scopes: { [MODEL]: "holder" } });
  await call("export_card", { model: MODEL, ttlSecs: 7 * 86400, region: null, swarm: null, holder: true });
  await cards.loadMade();
  return { id: (await call("made_cards")).cards[0].access.card_id };
}
const madeList = async () => (await call("made_cards")).cards;
const state = (c) => (c.access?.status === "cancelled" ? "cancelled" : "live");

test("after a restart: Replace opens the card maker (same model, card holders, same length, a note) instead of 'undefined'", async () => {
  await oldKeyCard();
  const before = await madeList();
  S.toasts = []; mk.exportArgs = [];
  await UI.acts.cardReplace(MODEL); UI.modals.cardnew();   // drawn, as on screen
  assert.ok(!S.toasts.some((t) => /undefined/.test(t.msg) || t.err), JSON.stringify(S.toasts));
  assert.equal(S.modal?.name, "cardnew");
  assert.equal(S.cw.model, MODEL); assert.equal(S.cw.reach, "holder"); assert.equal(S.cw.ttl, "7"); assert.equal(S.cw.consent, false, "the box is the user's to tick");
  assert.ok(S.cw.replaces && S.cw.replaces.model === MODEL);
  await UI.acts.cwNext(); // to step 2
  const d = plain(str(UI.modals.cardnew().b));
  assert.match(d, /Replacing your card: tick the licence box and create the new card\./);
  assert.equal(JSON.stringify(await madeList()), JSON.stringify(before), "nothing made or cancelled yet");
});

test("ticked and created: the new card is made, then the old one is cancelled (asked first); a closed maker cancels nothing", async () => {
  const old = await oldKeyCard();
  await UI.acts.cardReplace(MODEL); UI.modals.cardnew();   // drawn, as on screen
  await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext();
  mk.declineCancel = false; S.toasts = [];
  await UI.acts.cardCreate(); await wait(20);
  assert.equal(S.cw.step, 4, "the new card's share sheet");
  const list = await madeList();
  assert.equal(list.length, 2, "old and new");
  const oldNow = list.find((c) => c.access.card_id === old.id), fresh = list.find((c) => c.access.card_id !== old.id);
  assert.equal(state(oldNow), "cancelled"); assert.equal(state(fresh), "live");
  assert.equal(S.toasts.at(-1).msg, "New card made. The old card is cancelled: send the new link to the people who held it.");
  assert.equal(S.cw.replaces, null);

  // Opened, then closed without making a card: nothing cancelled.
  const old2 = await oldKeyCard();
  await UI.acts.cardReplace(MODEL); UI.modals.cardnew();   // drawn, as on screen
  S.modal = null;
  assert.equal(state((await madeList()).find((c) => c.access.card_id === old2.id)), "live");
});

test("'Keep it' at the cancel question: the new card stays, the old one keeps working, and the app says so", async () => {
  const old = await oldKeyCard();
  await UI.acts.cardReplace(MODEL); UI.modals.cardnew();   // drawn, as on screen
  await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext();
  mk.declineCancel = true; S.toasts = [];
  await UI.acts.cardCreate(); await wait(20);
  mk.declineCancel = false;
  const list = await madeList();
  assert.equal(list.length, 2);
  assert.equal(state(list.find((c) => c.access.card_id === old.id)), "live");
  assert.equal(S.toasts.at(-1).msg, "New card made. The old card still works until it expires or you cancel it.");
  assert.ok(!S.toasts.some((t) => t.err));
});

test("choosing another model in the maker drops the replace: no card of the first model is cancelled", async () => {
  const old = await oldKeyCard();
  await UI.acts.cardReplace(MODEL); UI.modals.cardnew();   // drawn, as on screen
  UI.acts.cwModel("llama3.2:1b");
  assert.equal(S.cw.replaces, null);
  S.modal = null;
  assert.equal(state((await madeList()).find((c) => c.access.card_id === old.id)), "live");
});

test("in the same run (the box already ticked): Replace makes the new card and cancels the old one at once, as before", async () => {
  const old = await oldKeyCard();
  await UI.acts.cardReplace(MODEL); UI.modals.cardnew();
  await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext(); await UI.acts.cardCreate(); await wait(20);   // ticks the box once
  await oldKeyCardKeepingBox();
  const oldId = (await madeList())[0].access.card_id;
  S.modal = null; S.toasts = [];
  await UI.acts.cardReplace(MODEL);
  assert.equal(S.modal?.name, "cardshare", "straight to the new card's share sheet");
  const after = await madeList();
  assert.equal(after.length, 2);
  assert.equal(state(after.find((c) => c.access.card_id === oldId)), "cancelled");
  assert.equal(state(after.find((c) => c.access.card_id !== oldId)), "live");
  assert.ok(!S.toasts.some((t) => t.err));
});
async function oldKeyCardKeepingBox() {
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  await setPolicy({ mode: "list", models: [MODEL], scopes: { [MODEL]: "holder" } });
  const out = await call("export_card", { model: MODEL, ttlSecs: 7 * 86400, region: null, swarm: null, holder: true });
  await cards.loadMade();
  return out;
}
