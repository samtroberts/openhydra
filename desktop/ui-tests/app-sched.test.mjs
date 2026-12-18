// The Scheduler tab (sharing scheduler, stages 2 and 3): the week's letters and starting points,
// the schedule's own clock, and the tab against the preview's stand-in backend: the switch, the
// greyed week while it is off, starting points, painting, the rules, light sharing, the time zone,
// a model that ignores the scheduler, the memory cap, and a refused save.
// Run with `node --test desktop/ui-tests/app-sched.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { DAYS, MODES, PRESETS, presetOf, paint, paintRect, clockIn, whenIn, hoursByMode } = await import("../ui/app/sched.js");

test("starting points, painting and counting hours", () => {
  for (const [k, [, week]] of Object.entries(PRESETS)) {
    assert.deepEqual(Object.keys(week), DAYS, k);
    for (const d of DAYS) assert.match(week[d], /^[FOLP]{24}$/, `${k} ${d}`);
    assert.equal(presetOf(week), k);
  }
  const always = PRESETS.always[1];
  assert.deepEqual(hoursByMode(always), { F: 168, L: 0, P: 0, O: 0 });
  assert.equal(hoursByMode(PRESETS.nights[1]).O, 50, "ten hours off on each of five weekdays");
  assert.equal(hoursByMode(PRESETS.away[1]).F, 45, "nine hours on, on each of five weekdays");
  // Painting one hour gives a new week; painting what is there gives the same one back.
  const one = paint(always, 2, 7, "O");
  assert.notEqual(one, always);
  assert.equal(one.wed, "FFFFFFFOFFFFFFFFFFFFFFFF");
  assert.equal(always.wed, "F".repeat(24), "the week it came from is untouched");
  assert.equal(presetOf(one), "custom");
  assert.equal(paint(one, 2, 7, "O"), one);
  assert.equal(paint(one, 2, 24, "O"), one, "no hour 24");
  assert.equal(paint(one, 7, 0, "O"), one, "no eighth day");
  assert.equal(paint(one, 0, 0, "X"), one, "no such mode");
  assert.equal(paint(one, 6, 23, "P").sun, "F".repeat(23) + "P");
  assert.deepEqual(Object.keys(MODES), ["F", "L", "P", "O"]);
  // A drag paints the rectangle between its two corners, whichever way it went.
  const rect = paintRect(always, 3, 9, 1, 7, "O");
  assert.equal(rect.tue, "FFFFFFFOOOFFFFFFFFFFFFFF");
  assert.equal(rect.wed, rect.tue); assert.equal(rect.thu, rect.tue);
  assert.equal(rect.mon, always.mon); assert.equal(rect.fri, always.fri);
  assert.deepEqual(paintRect(always, 1, 7, 3, 9, "O"), rect);
  assert.equal(hoursByMode(rect).O, 9);
});

test("the schedule's clock is its own time zone's, not this computer's", () => {
  // 2 Dec 2026 10:00 UTC is Wednesday 15:30 in Kolkata, 05:00 in New York, 21:00 in Sydney.
  const at = new Date(Date.UTC(2026, 11, 2, 10, 0));
  assert.deepEqual(clockIn("Asia/Kolkata", at), { day: 2, hour: 15, words: "Wed 15:30" });
  assert.deepEqual(clockIn("America/New_York", at), { day: 2, hour: 5, words: "Wed 05:00" });
  assert.deepEqual(clockIn("Australia/Sydney", at), { day: 2, hour: 21, words: "Wed 21:00" });
  // Midnight is hour 0 of the new day; Sunday is the seventh day.
  assert.deepEqual(clockIn("UTC", new Date(Date.UTC(2026, 11, 6, 0, 5))), { day: 6, hour: 0, words: "Sun 00:05" });
  assert.deepEqual(clockIn("UTC", new Date(Date.UTC(2026, 11, 7, 0, 5))), { day: 0, hour: 0, words: "Mon 00:05" });
  assert.equal(clockIn("Mars/Olympus", at), null, "a zone this system doesn't know");
  assert.equal(whenIn("Asia/Kolkata", at.getTime()), "Wed 15:30");
});

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await live.refreshEngines(); await live.refreshPolicy();
const reread = async () => { await live.refreshState(); await live.refreshStatus(); };
await reread();
const tab = () => { S.screen = "share"; S.shareTab = "schedule"; return markupString(html`${UI.screens.share()}`); };
const file = async () => (await call("read_schedule")).schedule;
const mk = globalThis.window.__ohMock;

test("off: the week is shown greyed, kept, and not in force", async () => {
  const page = tab();
  assert.doesNotMatch(page, /class="planned"[^>]*>(?:(?!<\/div>).)*Use the scheduler/s, "the tab is live, not a planned block");
  assert.match(page, /class="schedwrap off" data-act="schedOffHint"/, "greyed, and a click says why");
  assert.match(page, /These hours are kept but not in force/);
  assert.equal((page.match(/data-cell="/g) || []).length, 168, "the whole week is always in view");
  assert.match(page, /Asia\/Kolkata · now [A-Z][a-z]{2} \d\d:\d\d/);
  // Painting does nothing while it is off, and says to turn it on.
  await UI.acts.schedCell("0,0");
  assert.equal((await file()).week.mon, "F".repeat(24));
  assert.ok(S.toasts.some((t) => /Turn on “Use the scheduler”/.test(t.msg)));
});

test("on: starting points and painting change the file at once", async () => {
  await UI.acts.schedToggle();
  assert.equal((await file()).enabled, true);
  assert.match(tab(), /class="schedwrap "/);
  await UI.acts.schedPreset("nights");
  assert.deepEqual((await file()).week, PRESETS.nights[1]);
  assert.match(tab(), /data-arg="nights" aria-pressed="true"/);
  S.schedBrush = "O";
  await UI.acts.schedCell("5,3");                      // Saturday 03:00
  assert.equal((await file()).week.sat, "FFFOFFFFFFFFFFFFFFFFFFFF");
  const page = tab();
  assert.match(page, /<span class="chip" aria-pressed="true" title="Your own hours">Custom<\/span>/, "no longer a starting point");
  assert.match(page, /data-cell="5,3"[^>]*aria-label="Sat 3:00, Off"/);
  assert.match(page, /class="cell O[^"]*" data-cell="5,3"/);
});

test("the rules, light sharing, the time zone and the memory cap are saved as they change", async () => {
  await UI.acts.schedRule("not_on_battery");
  assert.equal((await file()).rules.not_on_battery, false);
  await UI.acts.schedRule("not_on_battery");
  await UI.acts.schedQuiet("", null, { value: "30" });
  assert.equal((await file()).rules.quiet_minutes, 30);
  await UI.acts.schedQuiet("", null, { value: "0" });
  assert.equal((await file()).rules.quiet_minutes, 30, "a nonsense value is ignored");
  await UI.acts.schedLight("1"); await UI.acts.schedLight("1");
  assert.equal((await file()).light_requests, 3);
  for (let i = 0; i < 9; i++) await UI.acts.schedLight("1");
  assert.equal((await file()).light_requests, 8, "capped");
  await UI.acts.schedZone("Europe/Berlin");
  assert.equal((await file()).timezone, "Europe/Berlin");
  assert.match(tab(), /This computer's clock is on <b>Asia\/Kolkata<\/b> time; the schedule runs on <b>Europe\/Berlin<\/b> time/);
  assert.match(tab(), /data-act="schedZone" data-arg="Asia\/Kolkata"/, "offered when they differ");
  await UI.acts.schedZone("Asia/Kolkata");
  assert.doesNotMatch(tab(), /data-act="schedZone"/);
  // A model that ignores the scheduler, from its menu.
  await UI.acts.schedAlways("tinyllama:latest");
  assert.deepEqual((await file()).always_share, ["tinyllama:latest"]);
  assert.match(markupString(html`${UI.pops.lmodel("tinyllama:latest")}`), /Ignoring the scheduler/);
  assert.match(tab(), /Ignoring the scheduler: <span class="pill">/);
  await UI.acts.schedAlways("tinyllama:latest");
  assert.deepEqual((await file()).always_share, []);
  // The memory cap, on the Limits tab.
  await UI.acts.schedMemCap("", null, { value: "8" });
  assert.equal((await file()).memory_cap_gb, 8);
  S.shareTab = "limits";
  assert.match(markupString(html`${UI.screens.share()}`), /<option value="8" selected>Up to 8 GB<\/option>/);
  await UI.acts.schedMemCap("", null, { value: "" });
  assert.equal((await file()).memory_cap_gb, undefined, "no cap");
});

test("a save the backend refuses puts the screen back, and says so", async () => {
  const before = await file();
  const real = globalThis.window.__ohMock.schedule;
  // The stand-in backend refuses a week that isn't 24 letters a day; make the next save one.
  const page0 = tab();
  const savedPaint = UI.acts.schedPreset;
  await (async () => {
    const { PRESETS: P } = await import("../ui/app/sched.js");
    P.broken = ["Broken", { ...P.always[1], mon: "FFF" }];
    await UI.acts.schedPreset("broken");
    delete P.broken;
  })();
  assert.deepEqual(await file(), before, "nothing was saved");
  assert.equal(tab(), page0, "and the screen shows the schedule that is in force");
  assert.ok(S.toasts.some((t) => t.err && /Couldn't save the schedule/.test(t.msg)), JSON.stringify(S.toasts.map((t) => t.msg)));
  assert.equal(globalThis.window.__ohMock.schedule, real);
  assert.equal(savedPaint, UI.acts.schedPreset);
});

test("the title bar and the tab say what the schedule and the rules are doing", async () => {
  await call("confirm_sharing"); await call("start_provider");
  // Off at every hour: off by schedule.
  await UI.acts.schedPreset("always");
  for (let d = 0; d < 7; d++) for (let h = 0; h < 24; h++) mk.schedule.week[DAYS[d]] = "O".repeat(24);
  await reread();
  assert.equal(live.sharing().state, "scheduled_off");
  assert.equal(live.sharing().label, "Off by schedule");
  await UI.acts.schedReload();
  assert.match(tab(), /Off at this hour\./);
  // A rule holds: said in both places, and it beats the schedule.
  mk.hold = "battery"; await reread();
  assert.equal(live.sharing().state, "held");
  assert.equal(live.sharing().label, "Paused on battery");
  assert.match(tab(), /Sharing is held on battery\./);
  mk.hold = "in_use"; await reread();
  assert.equal(live.sharing().label, "Paused while in use");
  mk.hold = undefined;
  // Light sharing and private only are still sharing.
  for (const d of DAYS) mk.schedule.week[d] = "L".repeat(24);
  await reread();
  assert.equal(live.sharing().state, "on");
  assert.match(live.sharing().label, /^Light sharing · /);
  for (const d of DAYS) mk.schedule.week[d] = "P".repeat(24);
  await reread();
  assert.equal(live.sharing().label, "Sharing with your groups only");
  await call("stop_provider_now");
});
