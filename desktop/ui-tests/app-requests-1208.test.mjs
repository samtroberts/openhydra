// App requests of 8 Dec 2026: the details drawer closes on a click outside it (1), a double-click
// on the title bar maximises and restores the window (2), Settings › General's rows (3: keyboard
// shortcuts for sections and for moving in menus) and real model facts in Model details (4).
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-requests-1208.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI, wireEvents, paint } = core;
const shell = await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

// A document whose listeners the test calls by hand, as a browser would on a click or key press.
const handlers = {};
wireEvents({ addEventListener: (type, f) => { handlers[type] = f; } });
/** A clicked element: `inside` lists the selectors its closest() finds (e.g. ".drawer"); `act` makes it a control. */
function target({ inside = [], act = null, arg = "" } = {}) {
  const ctl = act ? { dataset: { act, arg }, disabled: false, getAttribute: () => null, classList: { contains: () => false }, closest: (s) => (inside.some((i) => s.includes(i)) ? {} : null) } : null;
  return { closest: (sel) => (sel === "[data-act]" ? ctl : inside.some((i) => sel.split(",").map((x) => x.trim()).includes(i)) ? {} : null) };
}
const click = (t) => handlers.click({ target: t });
const key = (k, o = {}) => handlers.keydown({ key: k, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, preventDefault() {}, target: { matches: () => false }, ...o });
const reset = () => { S.drawer = null; S.pop = null; S.modal = null; S.confirm = null; S.settingsOpen = false; S.tour = 0; };

// ── 1. the drawer closes on a click outside it ──
test("1: a click outside the details drawer closes it; a click inside it doesn't", () => {
  reset(); S.screen = "models";
  S.drawer = { name: "model", arg: "qwen2.5:0.5b" };
  click(target({ inside: [".drawer"] }));
  assert.deepEqual(S.drawer, { name: "model", arg: "qwen2.5:0.5b" }, "inside: stays open");
  click(target({ inside: [".drawer"], act: "noop" }));
  assert.ok(S.drawer, "a control inside: stays open");
  click(target());
  assert.equal(S.drawer, null, "empty space outside: closed");
});

test("1: a click on a control outside closes the drawer and still does what the control does", () => {
  reset();
  let ran = 0;
  UI.acts.__outside = () => { ran++; };
  try {
    S.drawer = { name: "model", arg: "a" };
    click(target({ act: "__outside" }));
    assert.equal(ran, 1, "the control's action ran");
    assert.equal(S.drawer, null, "and the drawer closed");
    // A control that opens the same drawer leaves it open (on the same model).
    S.drawer = { name: "model", arg: "a" };
    click(target({ act: "drawer", arg: "model|a" }));
    assert.deepEqual(S.drawer, { name: "model", arg: "a" });
    // One that opens another model's details shows that one.
    click(target({ act: "drawer", arg: "model|b" }));
    assert.deepEqual(S.drawer, { name: "model", arg: "b" });
    // A Planned or disabled control outside still counts as a click outside.
    click(target({ inside: [".planned"], act: "__outside" }));
    assert.equal(S.drawer, null);
    assert.equal(ran, 1, "the Planned control itself did nothing");
  } finally { delete UI.acts.__outside; }
});

test("1: a menu, dialog or confirmation opened over the drawer takes the click; the drawer stays", () => {
  reset();
  S.drawer = { name: "model", arg: "a" };
  // A popover open (from the drawer's "Use in a tool"): a click outside closes the popover only.
  S.pop = { name: "usein", arg: "a" };
  click(target());
  assert.equal(S.pop, null);
  assert.ok(S.drawer, "the drawer is still open after the first click");
  // A click in a popover, a dialog's scrim or a toast never closes it.
  for (const where of [".pop", ".scrim", ".toasts", ".coach"]) {
    click(target({ inside: [where] }));
    assert.ok(S.drawer, `a click in ${where} leaves it open`);
  }
  S.modal = { name: "pricecap" };
  click(target());
  assert.ok(S.drawer, "with a dialog open the click is the dialog's");
  S.modal = null; S.settingsOpen = true;
  click(target());
  assert.ok(S.drawer, "with Settings open too");
  S.settingsOpen = false;
  assert.equal(core.closesDrawer(target()), true);
  assert.equal(core.closesDrawer(target({ inside: [".drawer"] })), false);
  reset();
});

// ── 2. double-click on the title bar ──
// Tauri's own page script drags on a press and, on a double press, asks for
// `internal_toggle_maximize` (granted in capabilities/default.json by the Rust side). The page
// only has to mark the bar so that a press on any part of it that isn't a control counts.
test("2: the whole title bar is a drag region, its controls opt out, and the page never toggles maximise itself", async () => {
  const { readFileSync } = await import("node:fs");
  for (const on of [false, true]) {
    S.adv = on;
    const bar = str(UI.parts.tbar());
    assert.match(bar, /^<div class="tbar" data-tauri-drag-region="deep">/, "deep: a press on a gap, the padding or plain text counts");
    // Every direct child is a control Tauri leaves alone (a button), or opts out.
    const inner = bar.slice(bar.indexOf(">") + 1, bar.lastIndexOf("</div>"));
    let depth = 0; const tops = [];
    for (const m of inner.matchAll(/<(\/?)([a-z]+)([^>]*)>/g)) {
      if (m[1]) { depth--; continue; }
      if (depth === 0) tops.push(m[2] + m[3]);
      if (!/^(img|input|br|hr|path|circle|line|rect|polyline|polygon)$/.test(m[2]) && !m[3].endsWith("/")) depth++;
    }
    assert.ok(tops.length >= 6, tops.join(" | "));
    for (const t of tops) assert.ok(/^button\b/.test(t) || /data-tauri-drag-region="false"/.test(t), `not a control: <${t}>`);
    // The Planned bell (inert, so a press on it lands on what is under it) sits in a wrapper that opts out.
    assert.match(bar, /<span data-tauri-drag-region="false"><span class="planned inl" inert/);
  }
  S.adv = false;
  // Calling it here as well would toggle twice with Tauri's own handler.
  for (const f of ["core.js", "main.js"]) assert.doesNotMatch(readFileSync(new URL(`../ui/app/${f}`, import.meta.url), "utf8"), /toggleMaximize|toggle_maximize/);
  // (Linux only, since 10 Dec: the bar there has no drag region, and the page toggles it itself; see app-live-1210.)
  const sh = readFileSync(new URL("../ui/app/shell.js", import.meta.url), "utf8");
  assert.equal((sh.match(/toggleMaximize/g) || []).length, 1, "one call, in the Linux handler");
});

// ── 3. keyboard ──
test("3: ⌘ 1 … 9 and ⌘ 0 jump to the sidebar's sections in their order (Ctrl on Windows and Linux)", () => {
  reset();
  const side = str(UI.parts.side());
  const order = [...side.matchAll(/class="nv" data-act="go" data-arg="([a-z]+)"/g)].map((m) => m[1]).filter((id) => id !== "prefs");
  assert.deepEqual(order, shell.SECTIONS, "the list is the sidebar's own order");
  assert.match(side, /title="Models \(⌘ 3\)"/, "each row names its key");
  S.os = "mac"; S.screen = "home";
  key("3", { metaKey: true });
  assert.equal(S.screen, "models");
  key("0", { metaKey: true });
  assert.equal(S.screen, "network");
  key("2", { ctrlKey: true });
  assert.equal(S.screen, "network", "Ctrl isn't the Mac's key");
  key("2", { metaKey: true, shiftKey: true });
  assert.equal(S.screen, "network", "with Shift: not this shortcut");
  S.os = "win";
  key("6", { ctrlKey: true });
  assert.equal(S.screen, "share");
  key("1", { metaKey: true });
  assert.equal(S.screen, "share", "the Windows key isn't Ctrl");
  // It closes Settings and dialogs on the way.
  S.settingsOpen = true; S.modal = { name: "palette" };
  key("8", { ctrlKey: true });
  assert.equal(S.screen, "engines"); assert.equal(S.settingsOpen, false); assert.equal(S.modal, null);
  assert.match(str(UI.parts.side()), /title="Models \(Ctrl 3\)"/);
  S.os = "mac";
});

test("3: Up, Down, Home and End move through a popover's items, skipping disabled and Planned ones; Escape gives the focus back", () => {
  reset();
  const win = document.getElementById("win");
  const keep = { qs: win.querySelector, qsa: win.querySelectorAll, contains: win.contains, gbr: win.getBoundingClientRect };
  const mkItem = (name, o = {}) => {
    const it = { name, disabled: !!o.disabled, dataset: {}, getAttribute: (a) => (a === "aria-disabled" && o.aria ? "true" : null), closest: (s) => (o.planned && /\.planned/.test(s) ? {} : null), focus() { document.activeElement = it; }, scrollIntoView() {}, matches: () => false };
    return it;
  };
  const a = mkItem("a"), off = mkItem("off", { disabled: true }), b = mkItem("b"), pl = mkItem("planned", { planned: true }), c = mkItem("c", { aria: true }), d = mkItem("d");
  const all = [a, off, b, pl, c, d];
  const pop = { querySelectorAll: () => all, querySelector: () => null, contains: (el) => all.includes(el) };
  const opener = { dataset: { act: "pop", arg: "chatmenu|x|180" }, getBoundingClientRect: () => ({ left: 0, top: 0, right: 10, bottom: 10, width: 10, height: 10 }), isConnected: true, focus() { document.activeElement = opener; }, matches: () => false };
  win.querySelector = (s) => (s === ".pop" && S.pop ? pop : null);
  win.querySelectorAll = () => [];
  win.contains = (el) => el === opener || all.includes(el);
  win.getBoundingClientRect = () => ({ left: 0, top: 0, right: 1100, bottom: 720, width: 1100, height: 720 });
  try {
    UI.acts.pop("chatmenu|x|180", {}, opener);
    assert.equal(S.pop.name, "chatmenu");
    document.activeElement = opener;
    key("ArrowDown"); assert.equal(document.activeElement, a, "Down from the opener: the first item");
    key("ArrowDown"); assert.equal(document.activeElement, b, "the disabled item is skipped");
    key("ArrowDown"); assert.equal(document.activeElement, d, "the Planned and aria-disabled items are skipped");
    key("ArrowDown"); assert.equal(document.activeElement, a, "and it wraps round");
    key("ArrowUp"); assert.equal(document.activeElement, d);
    key("Home"); assert.equal(document.activeElement, a);
    key("End"); assert.equal(document.activeElement, d);
    assert.deepEqual(core.menuItems(pop), [a, b, d]);
    // Escape closes it and gives the focus back to the control that opened it.
    key("Escape");
    assert.equal(S.pop, null);
    paint();
    assert.equal(document.activeElement, opener, "focus is back on the opener");
    // With no popover open the arrows are left alone.
    document.activeElement = null;
    key("ArrowDown");
    assert.equal(document.activeElement, null);
  } finally { Object.assign(win, { querySelector: keep.qs, querySelectorAll: keep.qsa, contains: keep.contains, getBoundingClientRect: keep.gbr }); document.activeElement = null; reset(); }
});

test("3: from a popover's search field Down goes to the list and Up from its first item comes back", () => {
  reset();
  const win = document.getElementById("win");
  const keep = { qs: win.querySelector };
  const field = { focus() { document.activeElement = field; }, matches: (s) => /input/.test(s) };
  const mk = (n) => { const it = { n, disabled: false, getAttribute: () => null, closest: () => null, focus() { document.activeElement = it; }, scrollIntoView() {}, matches: () => false }; return it; };
  const x = mk("x"), y = mk("y");
  const pop = { querySelectorAll: () => [x, y], querySelector: (s) => (s === "input.inp" ? field : null), contains: (el) => [x, y, field].includes(el) };
  win.querySelector = (s) => (s === ".pop" ? pop : null);
  try {
    S.pop = { name: "picker", arg: "" };
    document.activeElement = field;
    key("Home"); assert.equal(document.activeElement, field, "Home in the field moves the caret, not the list");
    key("ArrowDown"); assert.equal(document.activeElement, x);
    key("ArrowUp"); assert.equal(document.activeElement, field, "Up from the first item: back to the field");
    assert.equal(core.menuMove(3, -1, "ArrowUp"), 2);
    assert.equal(core.menuMove(0, -1, "ArrowDown"), -1);
  } finally { win.querySelector = keep.qs; document.activeElement = null; reset(); }
});

test("3: Settings › General shows both shortcuts with the platform's key, no longer Planned", () => {
  reset();
  S.settingsOpen = true; S.prefTab = "general"; S.prefq = "";
  for (const [os, k] of [["mac", "⌘"], ["win", "Ctrl"], ["linux", "Ctrl"]]) {
    S.os = os;
    const page = plain(str(UI.settingsSheet()));
    const kb = page.slice(page.indexOf("<h3>Keyboard</h3>"));
    assert.match(kb, new RegExp(`<span class="kbd">${k} 1 … 9, 0</span><span class="sub">Jump to a section, in the sidebar's order</span>`));
    assert.match(kb, /<span class="kbd">↑ ↓<\/span><span class="sub">Move in menus and lists<\/span>/);
    assert.doesNotMatch(kb.slice(0, kb.indexOf("</div></div>") + 12), /planned/, "nothing in the keyboard table is Planned");
  }
  S.os = "mac"; reset();
});

// ── 3. Settings › General: open at sign-in, keep running, updates (against the contract's mock) ──
const mk = globalThis.window.__ohMock;
const settle = (n = 3) => new Promise((r) => setTimeout(r, n));
const toasts = () => S.toasts.map((t) => t.msg).join(" | ");
/** Settings › General as text, after the reads it starts have answered. */
async function general() {
  S.settingsOpen = true; S.prefTab = "general"; S.prefq = ""; S.modal = null;
  str(UI.settingsSheet()); await settle(5);
  return plain(str(UI.settingsSheet()));
}
const rowOf = (page, name) => { const i = page.indexOf(`<b>${name}</b>`); assert.ok(i >= 0, name); return page.slice(i, page.indexOf('<div class="setrow">', i + 1) > 0 ? page.indexOf('<div class="setrow">', i + 1) : i + 1500); };

test("3: Open OpenHydra when I sign in reads the system's entry and changes it", async () => {
  const keep = { ...mk }; const now = Date.now; let t = now();
  Date.now = () => t;   // each read is at least 10 s after the last
  try {
    delete mk.loginItem; delete mk.loginError;
    t += 20000; let row = rowOf(await general(), "Open OpenHydra when I sign in");
    assert.match(row, /Starts quietly in the menu bar, without its window\./);
    assert.match(row, /role="switch" aria-checked="false" data-act="loginItemSet"/);
    assert.doesNotMatch(row, /planned/, "no longer Planned");
    await UI.acts.loginItemSet();
    assert.equal(mk.loginItem.enabled, true, "the entry was written");
    assert.match(toasts(), /OpenHydra will open when you sign in/);
    row = rowOf(await general(), "Open OpenHydra when I sign in");
    assert.match(row, /aria-checked="true" data-act="loginItemSet"/);
    assert.match(row, /It takes effect the next time you sign in\./);
    // What the system says, not a saved flag: switched off there, or another copy's entry.
    mk.loginItem = { supported: true, enabled: false, elsewhere: null, disabled_by_system: true, note: null };
    t += 20000; row = rowOf(await general(), "Open OpenHydra when I sign in");
    assert.match(row, /aria-checked="false"/);
    assert.match(row, /It is switched off in System Settings › General › Login Items\. Turn it on here to switch it back on\./);
    mk.loginItem = { supported: true, enabled: false, elsewhere: "/Volumes/OpenHydra/OpenHydra.app", disabled_by_system: false, note: null };
    t += 20000; row = rowOf(await general(), "Open OpenHydra when I sign in");
    assert.match(row, /It is set to open another copy of OpenHydra, at \/Volumes\/OpenHydra\/OpenHydra\.app\. Turn it on to open this copy instead\./);
    // This copy can't be added: the switch is off and says why.
    mk.loginItem = { supported: false, enabled: false, elsewhere: null, disabled_by_system: false, note: "Move OpenHydra to Applications first." };
    t += 20000; row = rowOf(await general(), "Open OpenHydra when I sign in");
    assert.match(row, /Move OpenHydra to Applications first\./);
    assert.match(row, /data-act="loginItemSet" data-arg="" aria-label="Open OpenHydra when I sign in" disabled/);
    // A change that fails says so, and the switch stays as the system has it.
    mk.loginItem = { supported: true, enabled: false }; mk.loginError = "permission denied";
    t += 20000; await general();
    S.toasts = [];
    await UI.acts.loginItemSet();
    assert.match(toasts(), /Couldn't add OpenHydra to the apps that open when you sign in: permission denied/);
    assert.equal(mk.loginItem.enabled, false);
    // Windows and Linux say tray.
    S.os = "win"; delete mk.loginError;
    t += 20000; assert.match(rowOf(await general(), "Open OpenHydra when I sign in"), /Starts quietly in the system tray/);
  } finally { Date.now = now; S.os = "mac"; for (const k of ["loginItem", "loginError"]) { if (k in keep) mk[k] = keep[k]; else delete mk[k]; } S.toasts = []; reset(); }
});

test("3: Keep running when I close the window is a saved switch, on by default", async () => {
  delete (mk.saved || {}).keep_running_on_close;
  await live.refreshState();
  let row = rowOf(await general(), "Keep running when I close the window");
  assert.match(row, /Sharing and your tools keep working\. Reopen from the Dock or menu bar\./);
  assert.match(row, /role="switch" aria-checked="true" data-act="prefToggle" data-arg="keep_running_on_close"/);
  assert.doesNotMatch(row, /planned/);
  await UI.acts.prefToggle("keep_running_on_close");
  assert.equal(mk.saved.keep_running_on_close, false, "saved through save_settings");
  row = rowOf(await general(), "Keep running when I close the window");
  assert.match(row, /Closing the window quits OpenHydra\. Sharing stops until you open it again\./);
  assert.match(row, /aria-checked="false"/);
  await UI.acts.prefToggle("keep_running_on_close");
  assert.equal(mk.saved.keep_running_on_close, true);
  reset();
});

test("3: Check for updates: the switch, Check now's plain-word outcomes, and a private deployment (checks run there too, 11 Dec)", async () => {
  mk.updateDelay = 0;
  await live.refreshState();
  let row = rowOf(await general(), "Check for updates automatically");
  assert.match(row, /Hourly while OpenHydra is open\./);
  assert.match(row, /aria-checked="true" data-act="prefToggle" data-arg="auto_update_check"/);
  assert.doesNotMatch(row, /planned/);
  // Off: saved; the backend's reason is shown; Check now still works.
  await UI.acts.prefToggle("auto_update_check");
  assert.equal(mk.saved.auto_update_check, false);
  row = rowOf(await general(), "Check for updates automatically");
  assert.match(row, /Automatic checks are off\. Use Check now to look for a new version\./);
  assert.match(row, /aria-checked="false"/);
  assert.doesNotMatch(row, /data-act="checkUpdate"[^>]*disabled/);
  // Check now: up to date, couldn't check (with the reason), a new version.
  mk.updateCheck = "none"; await UI.acts.checkUpdate();
  assert.match(rowOf(await general(), "Check for updates automatically"), /<div class="said" role="status">OpenHydra is up to date( \(version [0-9.]+\))?\.<\/div>/);
  mk.updateCheck = "error"; await UI.acts.checkUpdate();
  assert.match(rowOf(await general(), "Check for updates automatically"), /<div class="said bad" role="status">Couldn't check for updates: error sending request for url \(https:\/\/dl\.openhydra\.co\/updater\/latest\.json\): the name dl\.openhydra\.co couldn't be looked up<\/div>/);
  // A private deployment (owner, 11 Dec 2026): checks run there too, and the row says so
  // (more in app-private-1211.test.mjs).
  mk.saved.public_network = false; await live.refreshState();
  row = rowOf(await general(), "Check for updates automatically");
  assert.match(row, /In a private deployment too: it asks dl\.openhydra\.co\./);
  assert.doesNotMatch(row, /data-act="checkUpdate"[^>]*disabled/);
  assert.doesNotMatch(row, /data-arg="auto_update_check" aria-label="Check for updates automatically" disabled/);
  let asked = 0; const keepCheck = mk.updateCheck; mk.updateCheck = "none";
  const keepDelay = mk.updateDelay; Object.defineProperty(mk, "updateDelay", { configurable: true, get: () => { asked++; return 0; } });
  await UI.acts.checkUpdate();
  assert.ok(asked > 0, "Check now contacts the update server");
  delete mk.updateDelay; mk.updateDelay = keepDelay; mk.updateCheck = keepCheck;
  // About's button too.
  S.prefTab = "about";
  assert.doesNotMatch(plain(str(UI.settingsSheet())), /data-act="checkUpdate"[^>]*disabled/);
  mk.saved.public_network = true; await live.refreshState();
  S.prefTab = "general";
  live.boot.system = { os: "macos" };   // macOS stages the download quietly
  mk.updateCheck = "found"; await UI.acts.checkUpdate();
  assert.match(rowOf(await general(), "Check for updates automatically"), /Version 0\.3\.26 is downloaded\. Restart OpenHydra to use it\./);
  assert.equal(S.update, "ready", "the sidebar's restart card shows");
  await UI.acts.prefToggle("auto_update_check");
  assert.equal(mk.saved.auto_update_check, true);
  reset();
});

// ── 4. Model details: what the engine on this computer reports ──
const drawerText = (id) => { const d = UI.drawers.model(id); return plain(str(html`${d.h || ""}${d.b}${d.f || ""}`)); };
const factsOf = (t) => t.slice(t.indexOf("<h4>Facts</h4>"), t.indexOf("<h4 class=\"grow\">"));
async function drawerAfterRead(id) { drawerText(id); await settle(5); return drawerText(id); }

test("4: a model this computer runs shows its engine's facts; nothing is an example any more", async () => {
  mk.factsDelay = 0; delete mk.factsEngine;
  const mod = await import("../ui/app/s-models.js"); mod.forgetModelFacts();
  const first = factsOf(drawerText("tinyllama:latest"));
  assert.match(first, /Reading what its engine reports…/, "the drawer doesn't wait for the engine");
  await settle(5);
  const t = drawerText("tinyllama:latest"), f = factsOf(t);
  assert.match(f, /<dt>Size<\/dt><dd class="num">637\.7 MB on disk<\/dd>/);
  assert.match(f, /<dt>Context<\/dt><dd class="num">up to 2,048 tokens <span class="dim sm">\(about 1,536 words\)<\/span><\/dd>/);
  assert.match(f, /<dt>Quantisation<\/dt><dd class="mono">Q4_0<\/dd>/);
  assert.match(f, /<dt>Can do<\/dt><dd class="row tight"><span>Text only<\/span><\/dd>/);
  assert.match(f, /<dt>Licence<\/dt><dd><span title="As its file states it">Apache License<\/span><\/dd>/);
  assert.match(f, /<dt>Published by<\/dt><dd><span class="dim">Not known<\/span><\/dd>/, "what the engine doesn't say is Not known");
  assert.match(f, /As Ollama on this device reports it\./);
  assert.doesNotMatch(t, /Example values|5\.2 GB|32,000 tokens|class="planned"[^>]*>[\s\S]*Size/, "no example values");
  assert.doesNotMatch(f, /class="planned/, "the facts aren't Planned");
  // (8–9 Dec: region and speed per computer are shown now; other computers' engines are never shown.)
  assert.doesNotMatch(t, /which engine they run|Region, engine and speed per computer are planned/);
  // Another model: abilities, base model with its link (opened by the app, never a page URL).
  const l = factsOf(await drawerAfterRead("llama3.2:1b"));
  assert.match(l, /<dt>Can do<\/dt><dd class="row tight"><span class="pill br">Tool calling<\/span><\/dd>/);
  assert.match(l, /<dt>Context<\/dt><dd class="num">up to 131,072 tokens/);
  assert.match(l, /<dt>Based on<\/dt><dd>Llama 3\.2 1B by Meta Llama <button class="ib sm" data-act="factLink" data-arg="based_on_link\|ollama\|llama3\.2:1b"/);
  assert.match(l, /<dt>Licence<\/dt><dd><span title="As its file states it">LLAMA 3\.2 COMMUNITY LICENSE AGREEMENT<\/span><\/dd>/);
  // Advanced details add the file format and architecture.
  S.adv = true;
  assert.match(factsOf(drawerText("llama3.2:1b")), /<dt>File format<\/dt><dd class="mono">gguf<\/dd><dt>Architecture<\/dt><dd class="mono">llama<\/dd>/);
  S.adv = false;
});

test("4: a model only other computers run says what isn't known; an engine that doesn't answer says so", async () => {
  const mod = await import("../ui/app/s-models.js"); mod.forgetModelFacts();
  mk.factsDelay = 0;
  const f = factsOf(await drawerAfterRead("qwen2.5:7b"));
  assert.match(f, /Size, context, abilities and licence aren't known for models that only other peers run yet\./);
  assert.match(f, /<dt>Parameters<\/dt><dd class="num" title="">7B <span class="dim sm">\(stated in its name\)<\/span><\/dd>/);
  assert.doesNotMatch(f, /<dt>Size<\/dt>|<dt>Licence<\/dt>|<dt>Context<\/dt>|Not known/, "nothing is invented for it");
  mk.factsEngine = "unreachable"; mod.forgetModelFacts();
  const u = factsOf(await drawerAfterRead("tinyllama:latest"));
  assert.match(u, /Ollama didn't answer at http:\/\/127\.0\.0\.1:11434\./);
  assert.match(u, /<dt>Size<\/dt><dd class="num"><span class="dim">Not known<\/span><\/dd>/);
  delete mk.factsEngine; mod.forgetModelFacts();
  // A failed read is asked again after 20 s, a good one is kept.
  let asks = 0; const keepCall = mk.factsDelay;
  Object.defineProperty(mk, "factsDelay", { configurable: true, get: () => { asks++; return 0; } });
  await drawerAfterRead("tinyllama:latest"); drawerText("tinyllama:latest"); drawerText("tinyllama:latest");
  assert.equal(asks, 1, "one read for a model, kept");
  delete mk.factsDelay; mk.factsDelay = keepCall;
});

// ── extra: a share that doesn't start puts the policy back with its teams ──
test("extra: after a failed start, the roll-back writes back exactly what was there, teams included", async () => {
  const keep = { provider: mk.provider, sharePolicy: mk.sharePolicy, declineStart: mk.declineStart };
  try {
    if (mk.provider) await call("stop_provider_now").catch(() => {});
    mk.provider = false; mk.stopping = false;
    const before = { version: 3, mode: "list", models: ["llama3.2:1b"], default_scope: "global", scopes: { "llama3.2:1b": "global" }, global_consent: { "llama3.2:1b": 1787000000000 }, default_global_consent: null, allow_remote_publish: true, swarms: {}, uncensored_consent: {}, teams: { "llama3.2:1b": ["research"] } };
    mk.sharePolicy = JSON.parse(JSON.stringify(before));
    await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
    mk.declineStart = true;
    // The screen's two reads answer; the read of the file to put back doesn't (no earlier file to copy).
    mk.policyReadsLeft = 2;
    await UI.acts.setReach("device:tinyllama:latest");
    assert.equal(mk.provider, false, "sharing didn't start");
    assert.deepEqual(mk.sharePolicy.teams, { "llama3.2:1b": ["research"] }, "the teams are back");
    assert.deepEqual(mk.sharePolicy, before, "and everything else as it was");
  } finally { delete mk.policyReadsLeft; Object.assign(mk, keep); await live.refreshState(); reset(); }
});

// ── A. a shared model's ⋯ menu has no typed-in name or quantisation ──
test("A: Share models › a model's menu no longer offers a typed-in name or quantisation", () => {
  for (const adv of [false, true]) {
    S.adv = adv;
    const menu = plain(str(UI.pops.lmodel("tinyllama:latest")));
    assert.doesNotMatch(menu, /Name shown on the network|Declare quantisation/);
    assert.match(menu, /data-act="drawer" data-arg="model\|tinyllama:latest">[\s\S]*Model details/, "Model details stays");
  }
  S.adv = false;
});

// ── B. expandable sidebar sections ──
const sideNow = () => plain(str(UI.parts.side()));
const chevrons = (side) => [...side.matchAll(/<button class="nvx" id="nvx-[a-z]+" data-act="sideExpand" data-arg="([a-z]+)"/g)].map((m) => m[1]);
const subItems = (side) => [...side.matchAll(/<button class="nv sub" data-act="([a-zA-Z]+)" data-arg="([^"]*)"( aria-current="true")?[^>]*><span class="t">([^<]*)<\/span>(<span class="st planned")?/g)].map((m) => ({ act: m[1], arg: m[2], cur: !!m[3], label: m[4], planned: !!m[5] }));

test("B: sections with tabs get a chevron; all start collapsed; Chat, Create and Engines stay plain", () => {
  reset(); S.adv = false; S.rail = false; S.screen = "home";
  assert.deepEqual(S.sideOpen, {}, "nothing is expanded at start (and nothing is restored)");
  let side = sideNow();
  assert.deepEqual(chevrons(side), ["models", "cards", "connect", "share", "wallet"], "no groups yet, Network only with advanced details");
  assert.doesNotMatch(side, /class="subnav"/);
  assert.match(side, /<div class="nvrow"><button class="nv" data-act="go" data-arg="share"[^>]*>[\s\S]*?<\/button><button class="nvx" id="nvx-share" data-act="sideExpand" data-arg="share" aria-expanded="false" aria-label="Show the tabs of Share models"/);
  S.adv = true;
  assert.deepEqual(chevrons(sideNow()), ["models", "cards", "connect", "share", "wallet", "network"]);
  S.adv = false;
  // The middle scrolls on its own: "New chat" above it, the footer below it.
  assert.match(side, /^<nav class="side" aria-label="App">\s*<button class="nv new"[\s\S]*?<\/button>\s*<div class="sscroll" data-scroll="side">[\s\S]*<div class="chatlist[\s\S]*<\/div>\s*<\/div>\s*<div class="foot">/);
});

test("B: the row navigates without expanding; the chevron expands; a sub-item opens that tab", () => {
  reset(); S.screen = "home";
  UI.acts.go("share");
  assert.equal(S.screen, "share");
  assert.ok(!S.sideOpen.share, "clicking the row doesn't expand it");
  UI.acts.sideExpand("share");
  let side = sideNow();
  assert.match(side, /id="nvx-share" data-act="sideExpand" data-arg="share" aria-expanded="true" aria-label="Hide the tabs of Share models"/, "the chevron keeps an id, so its focus survives a redraw");
  assert.match(side, /<div class="subnav" data-ek="subnav-share" role="group" aria-label="Tabs of Share models">/, "a stable key: it animates in once");
  const items = subItems(side);
  assert.deepEqual(items.map((i) => i.label), ["Overview", "Models", "Scheduler", "Limits", "Earnings"]);
  assert.deepEqual(items.map((i) => i.cur), [S.shareTab === "overview", S.shareTab === "models", S.shareTab === "schedule", S.shareTab === "limits", S.shareTab === "earnings"]);
  S.screen = "home";
  UI.acts.go(items[2].arg);
  assert.equal(S.screen, "share"); assert.equal(S.shareTab, "schedule");
  side = sideNow();
  assert.deepEqual(subItems(side).filter((i) => i.cur).map((i) => i.label), ["Scheduler"], "the tab on screen is highlighted");
  assert.match(side, /data-arg="share" aria-current="page"/, "and the row as before");
  UI.acts.sideExpand("share");
  assert.doesNotMatch(sideNow(), /class="subnav"/, "the chevron collapses it again");
  // Chat, Create and Engines have nothing to expand.
  for (const id of ["home", "create", "engines"]) assert.equal(UI.acts.sideExpand(id), false);
});

test("B: each section's sub-items are the screen's own tabs; a Planned tab shows its tag and still goes there", () => {
  reset();
  for (const [screen, key] of [["models", "modelTab"], ["cards", "cardTab"], ["connect", "connectTab"], ["share", "shareTab"], ["wallet", "walletTab"]]) {
    S.screen = screen; S.sideOpen = { [screen]: true };
    let page = str(UI.screens[screen]());
    page = page.slice(page.indexOf('<div class="tabs"'), page.indexOf("</div>", page.indexOf('<div class="tabs"')));
    const tabIds = [...page.matchAll(new RegExp(`data-arg="${key}=([a-z]+)"`, "g"))].map((m) => m[1]);
    const subIds = subItems(sideNow()).map((i) => i.arg.split("=")[1]);
    assert.deepEqual(subIds, tabIds, `${screen}: the same tabs, in the same order`);
  }
  S.sideOpen = { wallet: true };
  const buy = subItems(sideNow()).find((i) => i.label === "Buy credits");
  assert.ok(buy.planned, "tagged Planned like its tab");
  assert.doesNotMatch(sideNow(), /class="nv sub"[^>]*inert/, "but not inert");
  UI.acts.go(buy.arg);
  assert.equal(S.walletTab, "buy");
  // Network's tabs only with advanced details.
  S.sideOpen = { network: true }; S.adv = false;
  assert.equal(subItems(sideNow()).length, 0);
  S.adv = true;
  assert.deepEqual(subItems(sideNow()).map((i) => i.label), ["Health", "Peers", "Directory", "Logs", "Check"]);
  S.adv = false; reset(); S.sideOpen = {};
});

test("B: Private groups expands to this computer's groups; each opens its page", async () => {
  reset(); S.sideOpen = {};
  const keep = { swarms: mk.swarms, demo: mk.demoGroups };
  const now = Date.now;
  try {
    mk.swarms = undefined; mk.demoGroups = true;
    Date.now = () => now() + 60000; UI.screens.groups(); Date.now = now;
    await settle(10);
    assert.ok(chevrons(sideNow()).includes("groups"));
    UI.acts.sideExpand("groups");
    const items = subItems(sideNow());
    assert.ok(items.length >= 2, JSON.stringify(items));
    assert.ok(items.every((i) => i.act === "sideGroup"));
    assert.match(sideNow(), /aria-label="Hide your private groups"/);
    S.screen = "home";
    await UI.acts.sideGroup(items[1].arg);
    assert.equal(S.screen, "groups"); assert.equal(S.groupId, items[1].arg);
    assert.deepEqual(subItems(sideNow()).filter((i) => i.cur).map((i) => i.arg), [items[1].arg], "the open group is highlighted");
  } finally {
    Date.now = now; mk.swarms = []; mk.demoGroups = keep.demo; await settle(10);
    Date.now = () => now() + 120000; UI.screens.groups(); Date.now = now; await settle(10);
    S.groupId = null; S.sideOpen = {}; reset();
  }
  assert.ok(!chevrons(sideNow()).includes("groups"), "no groups: nothing to expand");
});

test("B: Right and Left on a focused section row expand and collapse it; the rail hides chevrons and sub-items", () => {
  reset(); S.sideOpen = {};
  const row = { dataset: { arg: "connect" }, matches: (s) => s === ".side .nvrow > .nv" };
  key("ArrowRight", { target: row });
  assert.equal(S.sideOpen.connect, true);
  key("ArrowLeft", { target: row });
  assert.equal(S.sideOpen.connect, false);
  const css = (globalThis.__css ||= (await_import_css()));
  assert.match(css, /\.win\.rail [^{]*\.nvx,\.win\.rail \.subnav\{display:none\}/);
  assert.match(css, /:root\[data-motion="on"\] \.nvx svg\{transition/, "the chevron turns only with motion on");
  // The sub-list animates only when it first appears, and never from transparent.
  assert.doesNotMatch(css, /\.subnav(?!\.enter)[^{,]*\{[^}]*animation/, "no animation on a bare .subnav: it would replay on every redraw");
  assert.match(css, /:root\[data-motion="on"\] \.subnav\.enter\{animation:subin /);
  assert.doesNotMatch(css.match(/@keyframes subin\{[^]*?\}\}/)[0], /opacity/, "it never starts invisible");
  S.sideOpen = {};
});
function await_import_css() { return readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8"); }

// ── Help and about: who builds it, and ways to contribute ──
async function aboutPage() { S.settingsOpen = true; S.prefTab = "about"; S.prefq = ""; return plain(str(UI.settingsSheet())); }

test("About: the sponsorship sentence names who builds OpenHydra; no 'small team' anywhere", async () => {
  const page = await aboutPage();
  // One full-width row: the heart mark, the words, the button, in that order.
  assert.ok(page.includes('<div class="panel pad row wide"><span style="width:38px;height:38px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:var(--brand-soft);color:var(--brand-text)"><svg'), "the row panel starts with the 38 px mark");
  assert.match(page, /<div class="panel pad row wide"><span style="width:38px[^"]*"><svg[\s\S]*?<\/svg><\/span><div class="grow"><b>Sponsor OpenHydra<\/b><div class="sm sub"><span class="setline">OpenHydra is free and open source, built and maintained by Sam Terence Roberts\. <button class="lnk setmore" id="mb-prefs-about-sponsor"[\s\S]*?<\/button><\/span><div class="setfull" id="more-prefs-about-sponsor" hidden>Sponsoring on GitHub pays for the servers that introduce peers to each other, and for the work\.<\/div><\/div><\/div><button class="btn sm pri" data-act="openLink" data-arg="sponsor"><svg[\s\S]*?<\/svg>Sponsor on GitHub<\/button><\/div>/);
  // Where it was: after Help and Get in touch, before the command-line tool; Contribute right after it, on its own.
  const sp = page.indexOf("<b>Sponsor OpenHydra</b>");
  assert.ok(page.indexOf("<h3>Get in touch</h3>") < sp && sp < page.indexOf("<b>Command-line tool</b>"));
  const end = page.indexOf("Sponsor on GitHub</button></div>", sp) + "Sponsor on GitHub</button></div>".length;
  assert.match(page.slice(end), /^\s*<div class="panel pad col pfcontrib"><h3>Contribute to OpenHydra<\/h3>/, "the Contribute panel follows it, not beside it");
  assert.doesNotMatch(page, /pfsponsor|pfheart/);
  const { readdirSync } = await import("node:fs");
  for (const f of readdirSync(new URL("../ui/app/", import.meta.url)).filter((n) => n.endsWith(".js"))) {
    assert.doesNotMatch(readFileSync(new URL(`../ui/app/${f}`, import.meta.url), "utf8"), /small team/i, f);
  }
  reset();
});

test("About: Contribute to OpenHydra lists the ways that exist today, each opening its place; translating is Planned", async () => {
  const page = await aboutPage();
  const at = page.indexOf("<h3>Contribute to OpenHydra</h3>");
  assert.ok(at > 0, "the block is there");
  const block = page.slice(at, page.indexOf("</div></div>", page.indexOf('class="planned"', at)) + 12);
  const rows = [...block.matchAll(/<button class="mi" data-act="([a-zA-Z]+)" data-arg="([^"]*)">[\s\S]*?<b style="font-weight:500">([^<]+)<\/b><span class="xs dim">([^<]+)<\/span>/g)].map((m) => [m[3], m[1], m[2], m[4]]);
  assert.deepEqual(rows.slice(0, 4), [
    ["Report a problem", "openLink", "report", "Opens a form on GitHub with your version filled in."],
    ["Suggest an idea or ask a question", "prefLink", "discussions", "Opens GitHub Discussions in your browser."],
    ["Fix or build something", "prefLink", "contributing", "Opens the guide for contributors on GitHub."],
    ["Share a model", "go", "share", "Running a model for others helps too. Opens Share models."],
  ]);
  // The rows sit in a grid: two columns where there is room, one when narrow.
  assert.match(block, /<div class="pfgrid"><button class="mi" data-act="openLink" data-arg="report">/);
  assert.match(readFileSync(new URL("../ui/app/s-prefs.css", import.meta.url), "utf8"), /\.pfgrid\{display:grid;grid-template-columns:repeat\(auto-fit,minmax\(260px,1fr\)\)/);
  // Translating: Planned, inert, with its note.
  assert.match(block, /<div class="planned" inert aria-disabled="true" title="The app's text isn't ready for translators yet\.">[\s\S]*Translate the app/);
  // The report row isn't shown twice.
  assert.equal(page.split('data-act="openLink" data-arg="report"').length - 1, 1, "one report row on the page");
  assert.doesNotMatch(page, /Report a problem on GitHub/);
  // Where the links go: the app opens them in the browser, as its other outside links.
  const opened = [];
  const keep = globalThis.window.open; globalThis.window.open = (u) => { opened.push(u); };
  try { UI.acts.prefLink("discussions"); UI.acts.prefLink("contributing"); await settle(2); } finally { globalThis.window.open = keep; }
  assert.deepEqual(opened, ["https://github.com/samtroberts/openhydra/discussions", "https://github.com/samtroberts/openhydra/blob/main/CONTRIBUTING.md"]);
  // Share a model leaves Settings for Share models.
  UI.acts.go("share");
  assert.equal(S.settingsOpen, false); assert.equal(S.screen, "share");
  // Settings' search finds it.
  S.settingsOpen = true; S.prefq = "contribute";
  assert.match(plain(str(UI.settingsSheet())), /title="Contribute to OpenHydra"/);
  reset(); S.prefq = "";
});
