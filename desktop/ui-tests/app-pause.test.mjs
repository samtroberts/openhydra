// Pausing and stopping sharing (sharing scheduler, stage 1): when each pause choice ends, how a
// pause is worded, and that the title bar, the share menu and the Share screen say what the
// provider's gate says (open, paused, answers finishing, stopping) and offer the matching controls.
// Run with `node --test desktop/ui-tests/app-pause.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { pauseUntil, untilWords, atWords, answers, PAUSE_CHOICES } = await import("../ui/app/pause.js");

test("each pause choice ends when it says", () => {
  const wed = new Date(2026, 11, 2, 15, 30, 0);          // Wednesday 2 Dec 2026, 15:30 local
  const t = wed.getTime();
  assert.equal(pauseUntil("30 min", wed), t + 30 * 60000);
  assert.equal(pauseUntil("1 h", wed), t + 3600000);
  assert.equal(pauseUntil("3 h", wed), t + 3 * 3600000);
  assert.equal(pauseUntil("tomorrow", wed), new Date(2026, 11, 3, 8, 0, 0).getTime());
  assert.equal(pauseUntil("monday", wed), new Date(2026, 11, 7, 8, 0, 0).getTime());
  assert.equal(pauseUntil("manual", wed), null, "until resumed");
  assert.equal(pauseUntil("nonsense", wed), null);
  // On a Monday, "Monday" is next week's; on a Sunday, tomorrow's. Across a month's and a year's end.
  assert.equal(pauseUntil("monday", new Date(2026, 11, 7, 7, 0)), new Date(2026, 11, 14, 8, 0).getTime());
  assert.equal(pauseUntil("monday", new Date(2026, 11, 6, 23, 59)), new Date(2026, 11, 7, 8, 0).getTime());
  assert.equal(pauseUntil("tomorrow", new Date(2026, 11, 31, 23, 0)), new Date(2027, 0, 1, 8, 0).getTime());
  assert.equal(pauseUntil("monday", new Date(2026, 11, 29, 12, 0)), new Date(2027, 0, 4, 8, 0).getTime());
  // Every choice the dialog offers is one of these.
  for (const [k] of PAUSE_CHOICES) assert.ok(k === "manual" || pauseUntil(k, wed) > t, k);
});

test("a pause's end is worded by how far off it is", () => {
  const now = new Date(2026, 11, 2, 15, 30);
  assert.equal(untilWords(new Date(2026, 11, 2, 17, 5).getTime(), now), "17:05");
  assert.equal(untilWords(new Date(2026, 11, 3, 8, 0).getTime(), now), "tomorrow at 08:00");
  assert.equal(untilWords(new Date(2026, 11, 7, 8, 0).getTime(), now), "Monday at 08:00");
  assert.equal(untilWords(new Date(2027, 0, 12, 8, 0).getTime(), now), "12 Jan at 08:00");
  // Just past midnight is tomorrow, however few minutes away.
  assert.equal(untilWords(new Date(2026, 11, 3, 0, 10).getTime(), new Date(2026, 11, 2, 23, 50)), "tomorrow at 00:10");
  assert.equal(atWords(new Date(2026, 11, 2, 17, 5).getTime(), now), "at 17:05");
  assert.equal(atWords(new Date(2026, 11, 3, 8, 0).getTime(), now), "tomorrow at 08:00");
  assert.equal(atWords(new Date(2026, 11, 7, 8, 0).getTime(), now), "on Monday at 08:00");
  assert.equal(answers(1), "1 answer");
  assert.equal(answers(3), "3 answers");
});

// The screens, against the preview's stand-in backend.
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await live.refreshEngines(); await live.refreshPolicy();
const reread = async () => { await live.refreshState(); await live.refreshStatus(); };
const draw = (f) => markupString(html`${f()}`);
const share = () => { S.screen = "share"; S.shareTab = "overview"; return draw(UI.screens.share); };
const menu = () => draw(UI.pops.sharemenu);
const mk = globalThis.window.__ohMock;

test("sharing says what the provider's gate says, and offers the matching controls", async () => {
  await call("confirm_sharing"); await call("start_provider"); await reread();
  assert.equal(live.sharing().state, "on");
  assert.match(share(), /data-act="sharePause" data-arg="1 h"/);
  assert.match(menu(), /Pause for 1 hour/);
  assert.doesNotMatch(share(), /shareResume/);

  // Paused until a time: worded with it, Resume offered, Pause not.
  const until = pauseUntil("tomorrow");
  await UI.acts.sharePause("tomorrow"); await reread();
  let sh = live.sharing();
  assert.equal(sh.state, "paused");
  assert.equal(sh.pausedUntil, until);
  assert.equal(sh.label, "Paused until " + untilWords(until));
  assert.ok(sh.running, "paused is still running: its own chats work, and Stop is offered");
  assert.match(share(), /Sharing is paused until tomorrow at 08:00/);
  assert.match(share(), /data-act="shareResume"/);
  assert.doesNotMatch(share(), /data-act="sharePause"/);
  assert.match(menu(), /Resume sharing/);
  assert.doesNotMatch(menu(), /Pause for 1 hour/);
  assert.ok(S.toasts.some((t) => /paused until tomorrow at 08:00/.test(t.msg)));

  // Until resumed, with answers still being given.
  mk.inFlight = 2;
  S.pauseSel = "manual"; await UI.acts.sharePause("sel"); await reread();
  sh = live.sharing();
  assert.equal(sh.pausedUntil, null);
  assert.equal(sh.active, 2);
  assert.equal(sh.label, "Sharing paused", "short, for the title bar");
  assert.equal(sh.long, "Sharing paused · finishing 2 answers");
  assert.match(menu(), /Sharing paused · finishing 2 answers/);
  assert.match(share(), /2 answers are finishing/);

  await UI.acts.shareResume(); await reread();
  assert.equal(live.sharing().state, "on");
  assert.match(share(), /Giving 2 answers now/);
});

test("stopping with answers in flight waits for them, and offers Stop now", async () => {
  mk.inFlight = 1;
  await UI.acts.stopShare(); await reread();          // no click event: no confirmation
  const sh = live.sharing();
  assert.equal(sh.state, "stopping");
  assert.equal(sh.label, "Stopping · 1 answer to finish");
  assert.ok(S.toasts.some((t) => /1 answer finishes first/.test(t.msg) && t.act === "stopShareNow"), JSON.stringify(S.toasts));
  const page = share();
  assert.match(page, /Sharing is stopping/);
  assert.match(page, /data-act="stopShareNow"/);
  assert.doesNotMatch(page, /data-act="(sharePause|shareResume|stopShare|shareStart)"/, "nothing else to press while it stops");
  assert.match(menu(), /Stop now/);
  await assert.rejects(() => call("start_provider"), /finishing its last answers/);
  // "Stop now" (confirmed) takes it down.
  const stopping = UI.acts.stopShareNow();
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(S.confirm, "Stop now asks first: it cuts answers off");
  UI.acts.confirmYes();
  await stopping; await reread();
  assert.equal(live.sharing().state, "off");
  mk.inFlight = 0;
});

test("stopping with nothing in flight stops at once", async () => {
  await call("start_provider"); await reread();
  await UI.acts.stopShare(); await reread();
  assert.equal(live.sharing().state, "off");
  assert.ok(S.toasts.some((t) => /^Stopped\./.test(t.msg)));
});
