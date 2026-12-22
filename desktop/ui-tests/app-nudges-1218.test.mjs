// The suggestions under a chat's first answer from another computer (owner, 18 Dec 2026): several
// messages in turn, each true of the app and with one button; calm rules (one a day, "Not now" puts
// one away, three in a row put them all away). Run with `node --test desktop/ui-tests/app-nudges-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { store } = await import("../ui/storage.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const N = await import("../ui/app/nudges.js");
const chats = await import("../ui/app/chats.js");
const DAY = 86400000, T0 = Date.UTC(2026, 11, 18, 10);
const clear = () => { store.set("oh_nudges", null); store.set("oh_offer_done", false); };
const NOT_SHARING = { sharing: false, strong: false, pub: true }, RIG = { sharing: false, strong: true, pub: true };

test("every message is complete, short, and does something the page can do", () => {
  const ids = new Set();
  for (const n of N.NUDGES) {
    assert.match(n.id, /^[a-z]+$/); assert.ok(!ids.has(n.id), n.id); ids.add(n.id);
    assert.equal(typeof n.when, "function");
    for (const k of ["title", "body", "cta"]) { assert.equal(typeof n[k], "string"); assert.ok(n[k].length >= 8 || k === "cta", `${n.id}.${k}`); assert.doesNotMatch(n[k], /[<>—]|  /, `${n.id}.${k}`); }
    assert.ok(n.title.length <= 80 && n.body.length <= 110 && n.cta.length <= 24, n.id);
    assert.match(n.title, /[.?!]$/); assert.match(n.body, /\.$/);
    // Its button: a short guide (app-nudges-flows-1218.test.mjs checks each step's target), or one
    // action with nothing to explain: copy a link, or open one in the browser.
    if (n.flow) assert.ok(!n.act && n.flow.length >= 2 && n.flow.length <= 4, `${n.id}: a guide of two to four steps`);
    else assert.ok(n.act === "copy" ? typeof n.arg === "string" && n.arg : n.act === "open" && /^https:\/\//.test(n.arg) && typeof n.done === "string", `${n.id}: copies or opens something`);
  }
  assert.ok(N.NUDGES.length >= 8);
  // The owner's own lines are there, in their words' sense.
  const all = N.NUDGES.map((n) => n.title).join("\n");
  for (const re of [/Your device can answer too/, /gaming rig\? Share it on a schedule/, /Know someone with a powerful rig\?.*herd/, /tinker with open-weight models\?.*get discovered/]) assert.match(all, re);
  assert.match(N.nudgeById("share").body, /Pause any time\./);
  // The invite's link is the one cards send.
  assert.match(readFileSync(new URL("../ui/app/s-cards.js", import.meta.url), "utf8"), /export const GET_APP = "https:\/\/openhydra\.co\/downloads";/);
  assert.equal(N.GET_APP, "https://openhydra.co/downloads"); assert.equal(N.nudgeById("invite").arg, N.GET_APP);
  // The tabs they open exist under those names.
  assert.match(readFileSync(new URL("../ui/app/s-share.js", import.meta.url), "utf8"), /\["schedule", "Scheduler"\]/);
  assert.match(readFileSync(new URL("../ui/app/s-models.js", import.meta.url), "utf8"), /"discover"/);
});

test("which messages fit: by what is true of this computer", () => {
  // (The asks, which have rules of their own, and the facts these leave out: app-nudges-flows-1218.test.mjs.)
  const fit = (c) => N.NUDGES.filter((n) => !n.ask && n.when(c)).map((n) => n.id);
  assert.deepEqual(fit(NOT_SHARING), ["share", "invite", "tinker", "idle", "priority", "tools", "discover", "addcard"]);
  assert.deepEqual(fit(RIG), ["share", "schedule", "invite", "tinker", "priority", "tools", "discover", "addcard"], "a powerful computer: the gaming-rig line, not the idle one");
  assert.deepEqual(fit({ sharing: true, strong: true, pub: true }), ["schedule", "invite", "card", "tools", "discover", "addcard", "limits"], "sharing already: nothing asks to share");
  assert.deepEqual(fit({ sharing: false, strong: false, pub: false }), ["share", "tinker", "idle", "tools"], "a private deployment: no invite, no Discover, no word about the public network");
  assert.equal(N.strongComputer(null), false);
  assert.equal(N.strongComputer({ ram_bytes: 8 * 2 ** 30, gpus: [{ unified: true }] }), false, "an 8 GB Mac");
  assert.equal(N.strongComputer({ ram_bytes: 64 * 2 ** 30, gpus: [{ unified: true }] }), true);
  assert.equal(N.strongComputer({ ram_bytes: 16 * 2 ** 30, gpus: [{ unified: false, vram_bytes: 12e9 }] }), true, "a 12 GB graphics card");
  assert.equal(N.strongComputer({ ram_bytes: 16 * 2 ** 30, gpus: [{ unified: false, vram_bytes: 4e9 }] }), false);
});

test("in turn, one a day; Not now puts one away, three in a row put them all away; a button puts its own away", () => {
  clear();
  assert.equal(N.nextNudge(NOT_SHARING, T0).id, "share");
  assert.equal(N.nextNudge(NOT_SHARING, T0 + 3600e3).id, "share", "the same day, another chat: the same one");
  assert.equal(N.nextNudge(NOT_SHARING, T0 + DAY).id, "invite", "the next day: the next that fits");
  assert.equal(N.nextNudge(NOT_SHARING, T0 + 2 * DAY).id, "tinker");
  // Today's message no longer fits (sharing started): nothing more today.
  assert.equal(N.nextNudge({ ...NOT_SHARING, sharing: true }, T0 + 2 * DAY + 60e3), null);
  // Not now: away for good; the turn goes on, and comes round to the start.
  assert.equal(N.nudgeNo("tinker"), false);
  assert.equal(N.nextNudge(NOT_SHARING, T0 + 3 * DAY).id, "idle");
  for (const [d, id] of [[4, "priority"], [5, "tools"], [6, "discover"], [7, "addcard"], [8, "share"], [9, "invite"], [10, "idle"]]) assert.equal(N.nextNudge(NOT_SHARING, T0 + d * DAY).id, id, `day ${d}`);
  // A button pressed: away, and the count of Not now starts again.
  assert.equal(N.nudgeNo("idle"), false, "the second in a row"); N.nudgeDone("share");
  assert.deepEqual(N.nudgeState().done, ["tinker", "idle", "share"]); assert.equal(N.nudgeState().nos, 0);
  assert.equal(N.nudgeNo("invite"), false); assert.equal(N.nudgeNo("priority"), false);
  assert.equal(N.nudgeNo("tools"), true, "three in a row: all off");
  assert.equal(N.nudgeState().off, true); assert.equal(N.nextNudge(NOT_SHARING, T0 + 20 * DAY), null);
  // All put away one by one: nothing left, without being switched off.
  clear(); for (const n of N.NUDGES) N.nudgeDone(n.id);
  assert.equal(N.nudgeState().off, false); assert.equal(N.nextNudge(NOT_SHARING, T0), null);
  // The one message there was before, answered then: still away, the others come.
  clear(); store.set("oh_offer_done", true);
  assert.equal(N.nextNudge(NOT_SHARING, T0).id, "invite");
  // What is kept is read with care.
  store.set("oh_offer_done", false); store.set("oh_nudges", { done: "x", last: 7, day: null, nos: -3, off: "yes" });
  assert.deepEqual(N.nudgeState(), { done: [], last: "", day: "", nos: 0, off: false, good: 0, askDay: "" });
  clear();
});

test("in the chat: the message under the first network answer, its two buttons, and what they do", async () => {
  clear(); S.offer = true; S.tour = 0; S.busy = false;
  const { sessions, setCurChat } = await import("../ui/state.js");
  const id = "c-nudge"; sessions[id] = { t: "Tides", m: [["me", "How do tides work?"], ["ai", "The moon.", { model: "qwen2.5:7b", tier: "A0", provider: "12D3KooWx" }]] };
  setCurChat(id); S.screen = "chat";
  chats.chat.offerAt[id] = 1; chats.chat.offerId[id] = "invite";
  const page = () => markupString(html`${UI.screens.chat()}`).replace(/&#39;/g, "'");
  let p = page();
  assert.match(p, /<b>Know someone with a powerful rig\? Bring them into the herd\.<\/b><br>Send them OpenHydra\./);
  assert.match(p, /data-act="offerNo">Not now<\/button><button class="btn sm brand" data-act="offerDo">Copy the link<\/button>/);
  // During the tour, or while an answer is being written, it waits.
  S.tour = 1; assert.doesNotMatch(page(), /offerDo/); S.tour = 0;
  S.busy = true; assert.doesNotMatch(page(), /offerDo/); S.busy = false;
  // Its button copies the link and puts the message away.
  let copied = ""; const was = globalThis.navigator;
  Object.defineProperty(globalThis, "navigator", { value: { ...(was || {}), clipboard: { writeText: (t) => { copied = t; return Promise.resolve(); } } }, configurable: true });
  UI.acts.offerDo();
  assert.equal(copied, "https://openhydra.co/downloads"); assert.deepEqual(N.nudgeState().done, ["invite"]);
  assert.doesNotMatch(page(), /offerDo/, "gone from the chat once done");
  Object.defineProperty(globalThis, "navigator", { value: was, configurable: true });
  // Not now on another chat's message: that one away; the page keeps offering later ones.
  chats.chat.offerId[id] = "tools"; assert.match(page(), /Connect a tool/);
  UI.acts.offerNo(); assert.deepEqual(N.nudgeState().done, ["invite", "tools"]); assert.equal(S.offer, true); assert.doesNotMatch(page(), /offerDo/);
  // A message that stopped fitting isn't shown (sharing started since).
  chats.chat.offerId[id] = "share"; const mk = globalThis.__ohMock; mk.provider = true;
  const live = await import("../ui/app/live.js"); await live.refreshState(); await live.refreshStatus();
  if (live.sharing().state !== "off") assert.doesNotMatch(page(), /Your device can answer too/);
  mk.provider = false; await live.refreshState(); await live.refreshStatus();
  delete sessions[id]; delete chats.chat.offerAt[id]; delete chats.chat.offerId[id]; clear();
});
