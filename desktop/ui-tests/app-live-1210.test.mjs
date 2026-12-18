// Fixes from the real-app runs on Linux and Windows (live test 10 Dec, reports B and C): a key
// card's computer isn't called off the network for not being announced; card-holder sharing in the
// Share flow; the Linux title bar; use counts while My cards is open; dialogs open at their top; the
// card picture's logo; one confirmation for starting to share; Copy image refused; Settings before
// the first state; the hardware line; a settings file that couldn't be read. Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-live-1210.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI, paint } = core;
const shell = await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const logos = await import("../ui/app/logos.js");
const ci = await import("../ui/app/cardimage.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.window.__ohMock;
cards.arrivalTiming.armMs = 0;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const settle = async (n = 30) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const banners = () => plain((UI.banners || []).map((f) => str(f() || "")).join("\n"));
const WIN = { querySelectorAll: () => [], querySelector: () => null, contains: () => false };
const after = () => { for (const f of UI.after) try { f(WIN); } catch { /* none */ } };
const reset = () => { S.modal = null; S.confirm = null; S.settingsOpen = false; S.toasts = []; after(); };

// ── 1. a key card's computer isn't "off the network" because it isn't announced ──
test("B4: a card that works as a key is 'Not known' until used, never 'isn't on the network'; a public card unseen is 'Not seen now'", async () => {
  reset();
  mk.importedCards = [];
  await call("import_card", { input: "openhydra:card:holder.x" });
  await UI.boot.find((f) => f.name === "loadCards")();
  S.screen = "cards"; S.cardTab = "received";
  let page = plain(str(UI.screens.cards()));
  assert.match(page, /title="A card that works as a key isn't listed on the network, so whether its computer is up shows only when you use it\."><span class="dot off"><\/span>Not known/);
  assert.doesNotMatch(page, /Not seen now/);
  // Added from a link and chatted with: nothing said about reachability.
  mk.cardQueue = []; cards.forgetArrivals();
  mk.arriveCard("holder"); await settle();
  await UI.acts.cardOpenChat(); await settle();
  assert.match(banners(), /Using granite4\.1:3b on the computer that shared the card\. That computer can read what you send\./);
  assert.doesNotMatch(banners(), /doesn't see|isn't on the network/);
  // A public card that isn't seen: said as what the app sees, not as a fact about the computer.
  cards.forgetArrivals(); mk.importedCards = [];
  mk.arriveCard("public"); await settle();
  await UI.acts.cardOpenChat(); await settle();
  assert.match(banners(), /This app doesn't see that computer right now\. If it doesn't answer, your card is kept: try again later\./);
  assert.doesNotMatch(banners(), /isn't on the network/);
  await UI.boot.find((f) => f.name === "loadCards")();
  page = plain(str(UI.screens.cards()));
  assert.match(page, /Not seen now/);
  cards.forgetArrivals(); mk.importedCards = []; mk.cardQueue = []; reset();
});

// ── 2. card-holder sharing in the Share flow ──
test("B/C D7: the Share flow offers 'Only people who hold a card' for one model; for several it says why not; never 'Not possible today'", async () => {
  reset();
  S.sf = { step: 3, only: ["tinyllama:latest"], pick: { "tinyllama:latest": true }, reach: "" };
  S.modal = { name: "shareflow" };
  let b = plain(str(UI.modals.shareflow().b));
  assert.match(b, /<button class="opt" role="radio" aria-checked="false" data-act="flowReach" data-arg="link" ><span class="rb"><\/span><span class="ob"><b>Only people who hold a card<\/b><small>Not listed\. Only people you send a card to can use it; the card works as a key\. You make the card next, and you can cancel it at any time\.<\/small>/);
  assert.doesNotMatch(b, /Not possible today|class="planned/);
  // Several models at once: kept off, saying why.
  S.sf = { step: 3, only: null, pick: { "tinyllama:latest": true, "llama3.2:1b": true }, reach: "" };
  b = plain(str(UI.modals.shareflow().b));
  assert.match(b, /data-arg="link" disabled><span class="rb"><\/span><span class="ob"><b>Only people who hold a card<\/b><small>Choose this for one model at a time: each model gets its own card, made after it is shared\.<\/small>/);
  assert.doesNotMatch(b, /Not possible today/);
  for (const f of ["s-share.js", "s-cards.js"]) assert.doesNotMatch(readFileSync(new URL(`../ui/app/${f}`, import.meta.url), "utf8"), /Not possible today/, f);
  // Chosen for one model: the summary says so, and sharing applies it.
  S.sf = { step: 4, only: ["tinyllama:latest"], pick: { "tinyllama:latest": true }, reach: "link" };
  assert.match(plain(str(UI.modals.shareflow().b)), /<b>tinyllama:latest<\/b> will be shared with <b>people who hold a card<\/b>\./);
  mk.provider = true; await live.refreshState();
  await UI.acts.flowShare(); await settle();
  assert.equal(mk.sharePolicy.scopes["tinyllama:latest"], "holder");
  mk.provider = false; await live.refreshState(); reset();
});

// ── 7. starting to share: one confirmation, the system's ──
test("B: the Share flow's last step leads to the system's 'Start sharing?' instead of asking first itself", async () => {
  reset();
  mk.provider = false; await live.refreshState();
  S.sf = { step: 4, only: ["tinyllama:latest"], pick: { "tinyllama:latest": true }, reach: "public", hostOk: true };
  S.modal = { name: "shareflow" };
  const m = UI.modals.shareflow();
  assert.match(plain(str(m.b)), /will be shared with <b>everyone<\/b>\. Next, your system asks you to confirm\./);
  assert.match(plain(str(m.f)), /data-act="flowShare" >Continue<\/button>$/);
  assert.doesNotMatch(plain(str(m.f)), /Start sharing/);
  reset();
});

// ── 3. the title bar on Linux ──
test("B6: on Linux a double-click on the title bar maximises; a press and a move drags; controls do neither", () => {
  const keep = S.os;
  const calls = [];
  globalThis.window.__TAURI__ = { window: { getCurrentWindow: () => ({ toggleMaximize: async () => calls.push("max"), startDragging: async () => calls.push("drag") }) } };
  const h = {};
  shell.wireTitlebarLinux({ addEventListener: (t, f) => { h[t] = f; } });
  const node = (sel, parent = null) => ({ parentElement: parent, matches: (s) => s.split(",").map((x) => x.trim()).includes(sel) });
  const bar = node(".tbar"), gap = bar, btn = node("button", bar), inBtn = { parentElement: btn, matches: () => false };
  const press = (t, x = 100, y = 10) => h.mousedown({ button: 0, target: t, clientX: x, clientY: y, preventDefault() {} });
  try {
    S.os = "linux";
    assert.match(str(UI.parts.tbar()), /^<div class="tbar" data-bar>/, "no Tauri drag region on Linux");
    assert.doesNotMatch(str(UI.parts.tbar()), /data-tauri-drag-region="deep"/);
    press(gap); h.mouseup({}); press(gap);
    assert.deepEqual(calls, ["max"], "the second press within the double-click time maximises");
    calls.length = 0;
    press(gap); h.mousemove({ buttons: 1, clientX: 110, clientY: 10 });
    assert.deepEqual(calls, ["drag"], "a press then a move drags");
    h.mouseup({}); calls.length = 0;
    press(btn); h.mouseup({}); press(btn); press(inBtn); h.mousemove({ buttons: 1, clientX: 140, clientY: 30 });
    assert.deepEqual(calls, [], "a button: nothing");
    press(gap, 100); h.mouseup({}); press(gap, 160);
    assert.deepEqual(calls, [], "presses far apart aren't a double-click");
    S.os = "win"; calls.length = 0;
    press(gap); h.mouseup({}); press(gap);
    assert.deepEqual(calls, [], "Windows and macOS keep Tauri's own handling");
    assert.match(str(UI.parts.tbar()), /data-tauri-drag-region="deep"/);
  } finally { S.os = keep; delete globalThis.window.__TAURI__; }
});

// ── helpers for made cards (as app-holder-cards.test.mjs) ──
async function setPolicy(p, sharing = mk.provider) {
  mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, ...p };
  mk.provider = sharing;
  await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
}
async function holderCard(model = "tinyllama:latest") {
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  await setPolicy({ mode: "all", models: [] }, true);
  Object.assign(S.cw, { step: 1, model, reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: model, ttl: "30", includeGuess: false, noSource: false, srcOpen: false, srcText: "", srcMsg: "", srcErr: "", anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew();
  await UI.acts.cwNext();
  UI.acts.cwReach("holder"); S.cw.consent = true; await UI.acts.cwNext();
  UI.modals.cardnew(); await wait(20);
  await UI.acts.cardCreate();
  S.modal = null; after();
}

// ── 4. use counts while My cards is open ──
test("B: use counts are read again while My cards stays open (every 30 s), not only after leaving it; no busy reading", async () => {
  await holderCard();
  S.screen = "cards"; S.cardTab = "mine";
  const now = Date.now; let t = now();
  Date.now = () => t;
  try {
    str(UI.screens.cards()); await settle();       // opened: everything is read
    t += 1000; mk.callLog = [];
    str(UI.screens.cards()); str(UI.screens.cards()); await settle();
    assert.equal(mk.callLog.filter(([c]) => c === "card_uses").length, 0, "not on every redraw");
    // The screen stays open: redrawn every 3 s (as the live reads do), never left for 4 s.
    for (let k = 0; k < 11; k++) { t += 3000; str(UI.screens.cards()); await settle(); }
    // Changed 11 Dec (confirmation run L4, defect 3): the list itself is read again every 30 s while
    // the screen stays open, and that read brings the use counts with it: once in these 33 s.
    assert.equal(mk.callLog.filter(([c]) => c === "made_cards").length, 1, "the list's own 30 s read, not an 'open'");
    assert.equal(mk.callLog.filter(([c]) => c === "card_uses").length, 1, "read again while the screen is open");
    t += 2000; str(UI.screens.cards()); await settle();
    assert.equal(mk.callLog.filter(([c]) => c === "card_uses").length, 1);
  } finally { Date.now = now; }
  S.screen = "home";
});

// ── 5. dialogs open at their top; the drawer doesn't squeeze its content ──
test("B: placing the focus never scrolls a dialog; a dialog's steps each open at their top; the drawer's parts keep their height", () => {
  const win = document.getElementById("win");
  const keepQs = win.querySelector, keepMain = UI.parts.main;
  let opts = "none";
  const af = { focus: (o) => { opts = o; } };
  win.querySelector = (sel) => (sel === "[data-autofocus]" ? af : null);
  UI.parts.main = () => html`<b>focus test ${Date.now()}</b>`;
  try { S._focus = true; paint(); } finally { win.querySelector = keepQs; UI.parts.main = keepMain; }
  assert.deepEqual(opts, { preventScroll: true });
  S.sf = { step: 3, only: ["tinyllama:latest"], pick: { "tinyllama:latest": true }, reach: "" };
  S.modal = { name: "shareflow" };
  assert.match(str(UI.parts.over()), /data-scroll="modal-shareflow-3"/);
  S.modal = null;
  assert.match(readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8"), /\.drawer \.db>\*\{flex-shrink:0\}/);
});

// ── 6 and 8. the card picture's logo; Copy image refused ──
test("B: a card made here gets the logo its mark shows; with none, the letters. C D5: a refused Copy image points to Save image…", async () => {
  const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
  const FONTS = { sans: "data:font/woff2;base64,d09GMgABAAAAAA==", mono: "data:font/woff2;base64,d09GMgABAAAAAB==" };
  const drawn = [], realDeps = { ...ci.pngDeps };
  ci.pngDeps.assets = async () => ({ sans: FONTS.sans, mono: FONTS.mono, watermark: PNG });
  ci.pngDeps.image = () => ({ src: "", decode: async function () { drawn.push(Buffer.from(this.src.split(",")[1], "base64").toString()); } });
  ci.pngDeps.canvas = () => ({ width: 0, height: 0, getContext: () => ({ drawImage() {} }), toBlob(cb) { cb(new Blob(["png"], { type: "image/png" })); } });
  globalThis.ClipboardItem = class { constructor(o) { this.o = o; } };
  const keepWrite = navigator.clipboard.write;
  try {
    ci.forgetAssets();
    await holderCard();
    logos.resetLogos();      // the logo isn't known yet when the sheet opens
    S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(40);
    const svg = drawn.at(-1) || "";
    assert.match(svg, /<image x="[\d.]+" y="[\d.]+" width="26" height="26"[^>]*href="data:image\/png;base64,/, "the maker's logo, as the mark has it");
    // Copy refused by the system: a plain line pointing to Save image….
    navigator.clipboard.write = async () => { const e = new Error("Write permission denied."); e.name = "NotAllowedError"; throw e; };
    S.toasts = [];
    await UI.acts.cardPicCopy("tinyllama:latest");
    assert.equal(S.toasts.at(-1).msg, "Copying the picture wasn't allowed on this computer. Use Save image… to keep it as a file.");
    // Nothing on the page reads the clipboard.
    for (const f of ["s-cards.js", "s-create.js", "s-chat.js"]) assert.doesNotMatch(readFileSync(new URL(`../ui/app/${f}`, import.meta.url), "utf8"), /clipboard\.read|readText\(|clipboard-read/, f);
  } finally {
    navigator.clipboard.write = keepWrite; delete globalThis.ClipboardItem;
    Object.assign(ci.pngDeps, realDeps); S.modal = null; after();
  }
});

// ── 9. Settings before the first state ──
test("C D10: before the first state, Settings shows 'Loading your settings…' and no controls; About still works", async () => {
  const real = st.state;
  st.setState(null);
  try {
    S.settingsOpen = true;
    for (const t of ["general", "network", "sharing", "privacy", "trust", "advanced"]) {
      S.prefTab = t;
      const p = plain(str(UI.settingsSheet()));
      assert.match(p, /<div class="panel pad row tight pfloading" role="status"><span class="spin"><\/span><span class="sub">Loading your settings…<\/span><\/div>/, t);
      assert.doesNotMatch(p, /role="switch"|data-act="prefToggle"/, t + ": no control drawn from defaults");
    }
    S.prefTab = "about";
    assert.doesNotMatch(plain(str(UI.settingsSheet())), /Loading your settings/);
  } finally { st.setState(real); S.settingsOpen = false; S.prefTab = "general"; }
  await live.refreshState();
});

// ── 10. the hardware line ──
test("C D8: a CPU name that isn't known is left out (no 'Unknown CPU · —')", async () => {
  const keep = live.boot.system;
  live.boot.system = { os: "windows", arch: "x86_64", cpu: "Unknown CPU", ram_bytes: 0, gpus: [] };
  try {
    S.screen = "engines";
    const p = plain(str(UI.screens.engines()));
    assert.doesNotMatch(p, /Unknown CPU|· —/);
    assert.match(p, /<b>windows · x86_64<\/b>/, "the system's name instead");
    live.boot.system = { os: "windows", arch: "x86_64", cpu: "Unknown CPU", ram_bytes: 17179869184, gpus: [] };
    assert.match(plain(str(UI.screens.engines())), /<b>16 GB<\/b>/);
  } finally { live.boot.system = keep; S.screen = "home"; }
});

// ── 11. a settings file that couldn't be read (the backend's get_state.settings_unreadable) ──
test("a settings file that couldn't be read: the backend's sentence as a banner with Open settings; Settings says a save replaces it", async () => {
  mk.settingsUnreadable = true;
  await live.refreshState();
  try {
    assert.match(banners(), /<span class="grow">Your settings file couldn't be read, so OpenHydra started in its most private state[^<]*The file hasn't been changed; a copy is kept beside it as desktop\.json\.corrupt\.bak\.[^<]*<\/span><button class="btn sm out" data-act="go" data-arg="prefs">Open settings<\/button>/);
    S.settingsOpen = true; S.prefTab = "network";
    assert.match(plain(str(UI.settingsSheet())), /<b>Your settings file couldn't be read\.<\/b> What you see are the most private settings, which OpenHydra is using now\. Saving any setting replaces the unreadable file with these; a copy of it is kept beside it as <span class="mono">desktop\.json\.corrupt\.bak<\/span>\./);
    // A save clears it (the backend's rule).
    await UI.acts.prefToggle("connection_reversal"); await live.refreshState();
    assert.doesNotMatch(plain(str(UI.settingsSheet())), /couldn't be read/);
    await UI.acts.prefToggle("connection_reversal");
  } finally { delete mk.settingsUnreadable; S.settingsOpen = false; await live.refreshState(); }
  assert.doesNotMatch(banners(), /settings file couldn't be read/);
});

// ── the network can't be reached: a private deployment's words ──
test("live test 10 Dec: in a private deployment, can't reach the network says the bootstrap servers in Settings, with Open settings", async () => {
  const keepNet = live.net;
  mk.saved = { ...(mk.saved || {}), public_network: false }; await live.refreshState();
  try {
    assert.equal(live.cantReachWords(), "Can't reach the bootstrap servers listed in Settings.");
    for (const f of ["s-home.js", "s-network.js", "shell.js"]) assert.doesNotMatch(readFileSync(new URL(`../ui/app/${f}`, import.meta.url), "utf8"), /Check your internet connection/, f + ": only through cantReachWords");
  } finally { mk.saved.public_network = true; await live.refreshState(); }
  assert.equal(live.cantReachWords(), "Check your internet connection.");
  void keepNet;
});

// ── an unreachable provider in a chat ──
test("live test 10 Dec: provider_unreachable and relays_busy show the gateway's sentence and code, no prefix; a key card offers no other computer", async () => {
  const { explain } = await import("../ui/app/chats.js");
  const said = "The computer that shares granite4.1:3b couldn't be reached. It may be off or asleep, or both computers are behind routers and no relay could connect them. Try again later.";
  let r = explain(`gateway 503 provider_unreachable: ${said}`, { secs: 30, model: "granite4.1:3b" });
  assert.equal(r.title, said); assert.equal(r.raw, "provider_unreachable");
  assert.deepEqual(r.acts.map((a) => a[1]), ["retrySame", "retryBest"]);
  r = explain("gateway 503 relays_busy: The relays turned this computer's connection away. Try again in a minute.", { secs: 30, model: "granite4.1:3b" });
  assert.equal(r.raw, "relays_busy"); assert.doesNotMatch(r.title, /gateway 503/);
  // A key card's model: only Try again.
  mk.importedCards = []; await call("import_card", { input: "openhydra:card:holder.x" });
  await UI.boot.find((f) => f.name === "readHolderModels")();
  r = explain(`gateway 503 provider_unreachable: ${said}`, { secs: 30, model: "granite4.1:3b" });
  assert.deepEqual(r.acts.map((a) => a[1]), ["retrySame"]);
  mk.importedCards = []; await UI.boot.find((f) => f.name === "readHolderModels")();
});
