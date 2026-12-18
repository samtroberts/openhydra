// Fixes from the 7 Dec 2026 live test, report A (shell, Home, Chat): Best available's first
// "no computer yet" error, the chat search, the palette's keyboard and theme actions, the model
// picker, the tour's placement, the theme icon, chat titles, the offer to share, the account line.
// Run with `node --test desktop/ui-tests/app-fixes-a.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI, paint } = await import("../ui/app/core.js");
const shell = await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
const { modelChoices } = await import("../ui/app/s-chat.js");
const state = await import("../ui/state.js");
const { netModels } = await import("../ui/models.js");
for (const f of UI.boot || []) await f();
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();

// Six models the gateway can serve (the mock lists none): five for chat or code, one image model.
const LISTED = ["flux-schnell", "llama3.2:1b", "mistral:7b", "qwen2.5-coder:7b", "qwen2.5:0.5b", "qwen2.5:7b"];
state.setSnap({ ...(state.snap || {}), gateway_models: LISTED });
const draw = (f, arg) => markupString(html`${f(arg)}`);
const AUTO_ERR = "gateway 503 no_provider: openhydra/auto found no model it can trust (none from your own machine, an imported card, or a provider you've used or verified before). Choose a model explicitly";
const key = (k, target = { id: "palq" }) => { for (const f of UI.keys) if (f({ key: k, target, preventDefault() {} })) return true; return false; };

test("A1: Best available with no trusted computer offers the listed models, not just Try again", () => {
  const e = chats.explain(AUTO_ERR, { secs: 1, model: chats.AUTO_MODEL });
  assert.equal(e.pickModel, true);
  assert.doesNotMatch(e.title + e.body, /openhydra\/auto|provider|`/, "plain words, no internal names");
  assert.match(e.body, /only uses computers it has had a good answer from before/);
  assert.equal(e.raw, AUTO_ERR, "the gateway's words stay behind Show details");
  // A chosen model that isn't served is still the old message.
  assert.match(chats.explain("gateway 503 no_provider: none", { secs: 1, model: "qwen2.5:7b" }).title, /No computer is sharing/);

  const id = chats.newSession("t"); state.setCurChat(id);
  state.sessions[id].m.push(["me", "What is the capital of France?"]);
  chats.chat.errors[id] = e;
  S.screen = "chat"; S.busy = false; S.errDet = false;
  const m = draw(UI.screens.chat);
  const choices = modelChoices();
  assert.ok(netModels().length > 0, "the mock lists models");
  assert.deepEqual(choices, ["llama3.2:1b", "mistral:7b", "qwen2.5-coder:7b", "qwen2.5:0.5b"], "at most four chat or code models, from the app's own list");
  for (const c of choices) assert.ok(m.includes(`data-act="retryWith" data-arg="${c}"`), c);
  assert.match(m, /data-act="retrySame"/, "Try again is still there, but not alone");
  assert.doesNotMatch(m, /found no model it can trust/, "raw text hidden until Show details");
  S.errDet = true;
  assert.match(draw(UI.screens.chat), /found no model it can trust/);
  S.errDet = false;
  // A pick chooses that model and re-asks (busy here, so nothing is actually sent in the test).
  S.busy = true;
  UI.acts.retryWith(choices[0]);
  S.busy = false;
  assert.equal(S.model, choices[0]);
  delete chats.chat.errors[id];
});

test("A1: retryWith refuses a model that isn't listed", () => {
  S.model = chats.AUTO_MODEL;
  UI.acts.retryWith("not-a-model:1b");
  assert.equal(S.model, chats.AUTO_MODEL);
});

test("A2: closing the chat search clears its filter", () => {
  S.chatSearch = false; S.chatq = "";
  UI.acts.chatSearch();
  assert.equal(S.chatSearch, true);
  S.chatq = "zzzz";
  assert.match(draw(UI.parts.side), /No chats match/);
  UI.acts.chatSearch();
  assert.equal(S.chatSearch, false);
  assert.equal(S.chatq, "");
  assert.doesNotMatch(draw(UI.parts.side), /No chats match/);
});

test("A3/A9: the palette opens empty, highlights the first result, arrows move it, Enter runs it and closes", () => {
  S.palq = "old"; S.palSel = 3;
  UI.acts.palette();
  assert.equal(S.modal?.name, "palette");
  assert.equal(S.palq, "", "the query is empty each time it opens");
  let m = draw(UI.modals.palette);
  const rows = [...m.matchAll(/<button class="mi ([^"]*)" data-act="palRun" data-arg="(\d+)"/g)];
  assert.ok(rows.length > 3);
  assert.equal(rows[0][1].trim(), "sel", "first row highlighted");
  assert.equal(rows.filter((r) => r[1].includes("sel")).length, 1);
  assert.ok(key("ArrowDown"));
  assert.equal(S.palSel, 1);
  m = draw(UI.modals.palette);
  assert.match(m, /<button class="mi sel" data-act="palRun" data-arg="1"/);
  assert.ok(key("ArrowUp")); assert.ok(key("ArrowUp"));
  assert.equal(S.palSel, rows.length - 1, "Up from the first wraps to the last");

  // "dark" finds a theme action that sets it directly; Enter runs it and the palette closes.
  S.theme = "system";
  S.palq = "dark"; UI.acts.palInput();
  m = draw(UI.modals.palette);
  assert.match(m, /Use the dark theme/);
  assert.match(m, /Switch theme/, "Switch theme is kept");
  assert.ok(key("Enter"));
  assert.equal(S.theme, "dark");
  assert.equal(S.modal, null, "running an action closes the palette");
  for (const [q, want] of [["light", "light"], ["system", "system"]]) {
    UI.acts.palette(); S.palq = q; UI.acts.palInput(); draw(UI.modals.palette);
    key("Enter");
    assert.equal(S.theme, want, q);
  }
  // A click on a row (palRun) closes it too, even for an action that doesn't navigate.
  UI.acts.palette(); S.palq = "advanced"; draw(UI.modals.palette);
  const adv = S.adv;
  UI.acts.palRun("0");
  assert.equal(S.adv, !adv); assert.equal(S.modal, null);
  UI.acts.toggleAdv();
  // ⌘K opens it empty too (core.js), and closes it when open.
  S.palq = "zz"; S.modal = null;
  assert.equal(key("Escape"), false, "Escape is left to core");
});

test("A6/A7: the picker's Best available row fits one line each, and its search is forgotten on close", () => {
  S.pickq = "";
  const m = draw(UI.pops.picker);
  assert.match(m, /<span class="xs dim" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis"/);
  S.pop = { name: "picker", l: 0, t: 0, w: 470 }; S.pickq = "zzz";
  paint();
  assert.equal(S.pickq, "zzz", "kept while the picker is open");
  S.pop = null;
  paint();
  assert.equal(S.pickq, "", "cleared once it closed");
});

test("A8: tour cards sit beside their target, never over it, inside a 1100 × 720 window", () => {
  const win = { w: 1100, h: 720 }, card = { w: 300, h: 175 };
  const overlap = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
  const box = (l, t, r, b) => ({ left: l, top: t, right: r, bottom: b });
  // Approximate places at 1100 × 720 (sidebar 232 px, title bar 44 px).
  const ask = box(306, 300, 1026, 440), mpick = box(322, 398, 470, 428);
  const cases = [
    ["t1", { side: "below" }, ask, null, ask],
    ["t2", { side: "below" }, mpick, ask, ask],
    ["t3", { side: "right" }, box(8, 140, 224, 171), null, null],
    ["t4", { side: "below", align: "right" }, box(860, 8, 1010, 36), null, null],
    ["t5", { side: "right" }, box(8, 174, 224, 205), null, null],
  ];
  for (const [n, spec, t, y, cover] of cases) {
    const p = shell.placeCoach(spec, t, y, card, win);
    const c = box(p.left, p.top, p.left + card.w, p.top + card.h);
    assert.ok(!overlap(c, t), `${n} covers its target`);
    if (cover) assert.ok(!overlap(c, cover), `${n} covers the question box`);
    assert.ok(c.left >= 8 && c.top >= 8 && c.right <= win.w - 8 && c.bottom <= win.h - 8, `${n} leaves the window`);
  }
  // The sidebar ones sit next to their row.
  const t3 = shell.placeCoach({ side: "right" }, box(8, 140, 224, 171), null, card, win);
  assert.equal(t3.left, 236);
  // In a chat the question box is at the bottom: the card goes above it.
  const low = box(306, 560, 1026, 700);
  const up = shell.placeCoach({ side: "below" }, low, null, card, win);
  assert.ok(up.top + card.h <= low.top);
  // A target near the window's edge, and no target at all: still inside.
  const edge = shell.placeCoach({ side: "right" }, box(900, 690, 1090, 715), null, card, win);
  assert.ok(edge.left >= 8 && edge.left + card.w <= 1092 && edge.top + card.h <= 712);
  const none = shell.placeCoach({ side: "below" }, null, null, card, win);
  assert.ok(none.left >= 8 && none.top >= 8);
  // The card carries its step, so it can be placed.
  S.tour = 2;
  assert.match(draw(UI.tourCard), /data-tour="t2"/);
  S.tour = 0;
});

// A10 (the title bar's theme button) was removed on 9 Dec at the owner's request: the theme is set in
// Settings › General. app-partly-1-10.test.mjs checks the button is gone.

test("A11: a chat's automatic title ends at a word, with an ellipsis", () => {
  assert.equal(chats.chatTitle("What is the capital of France? Answer in one sentence."), "What is the capital of France? Answer in…");
  assert.equal(chats.chatTitle("Say hello in French."), "Say hello in French.");
  assert.equal(chats.chatTitle("  Many   spaces\nand lines  "), "Many spaces and lines");
  const t = chats.chatTitle("Explain, in detail, the economics of renting out spare graphics cards");
  assert.ok(t.endsWith("…") && t.length <= 41);
  assert.match(t, /^Explain, in detail, the economics of…$/);
  assert.equal(chats.chatTitle("a".repeat(60)).length, 41, "a single long word is cut inside");
});

test("A12: the offer to share sits once under the chat's first answer", () => {
  const id = chats.newSession("Capitals"); state.setCurChat(id);
  const meta = { model: "qwen2.5:7b", tier: "A0", where: "on the public network", at: "3:10" };
  state.sessions[id].m.push(["me", "q1"], ["ai", "a1", meta], ["me", "q2"], ["ai", "a2", meta], ["me", "q3"], ["ai", "a3", meta]);
  chats.chat.offerAt[id] = 1; chats.chat.offerId[id] = "share";   // which suggestion (nudges.js, 18 Dec 2026)
  S.screen = "chat"; S.offer = true; S.tour = 0; S.busy = false;
  const m = draw(UI.screens.chat);
  const n = m.split("That answer came from someone").length - 1;
  assert.equal(n, 1, "shown once");
  assert.ok(m.indexOf("That answer came from someone") < m.indexOf(">q2<"), "under the first answer, not the last");
  S.offer = false;
  assert.doesNotMatch(draw(UI.screens.chat), /That answer came from someone/, "not after Not now");
  delete chats.chat.offerAt[id]; delete chats.chat.offerId[id];
});

test("B13: the account line can shorten its status while Settings stays whole", () => {
  S.adv = false;
  const m = draw(UI.parts.side);
  assert.match(m, /<span class="acctl" style="display:flex;min-width:0"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0">[^<]+<\/span><span style="flex:none;white-space:pre"> · Settings<\/span>/);
});
