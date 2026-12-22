// A card handed to the app from outside (card-open-flow design; cards-holder contract, "Card open
// flow: as built"): the backend's check of it with one main button, nothing added or sent on
// arrival, never over an open dialog, the queue, acknowledging once, a reload, refusals, the
// first-run panel, and a key card's key never reaching the page. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-card-open.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.window.__ohMock;
cards.arrivalTiming.armMs = 0;   // the arming delay has its own test
const core = await import("../ui/app/core.js");
const logged = [];
for (const k of ["log", "info", "warn", "error", "debug"]) { const f = console[k].bind(console); console[k] = (...a) => { logged.push(a.map(String).join(" ")); f(...a); }; }
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const settle = async (n = 30) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const dialog = () => { const m = UI.modals.cardadd(S.modal?.arg); return plain(str(html`${m.t}|${m.b}|${m.f}`)); };
const banners = () => plain((UI.banners || []).map((f) => str(f() || "")).join("\n"));
const after = () => { for (const f of UI.after) try { f({ querySelectorAll: () => [], querySelector: () => null, contains: () => false }); } catch { /* none */ } };
const cmds = () => (mk.callLog || []).map(([c]) => c);
const cleared = () => mk.cardCleared || [];
/** Back to nothing waiting, nothing open, no card added. */
async function fresh() {
  S.modal = null; S.confirm = null; S.settingsOpen = false; S.toasts = [];
  mk.cardQueue = []; mk.cardCleared = []; mk.importedCards = []; mk.coldKey = false; mk.keyInArgs = false; mk.restartOutcome = undefined; mk.restarted = 0; mk.inFlight = 0;
  cards.forgetArrivals();
  S.ca = { src: "paste", text: "", stage: "", file: "", err: "", more: "", busy: false };
  await UI.boot.find((f) => f.name === "loadCards")();
  mk.callLog = [];
}
async function arrive(kind) { const id = mk.arriveCard(kind); await settle(); return id; }

test("an arrival shows the backend's check with one main button; nothing is added and nothing acknowledged", async () => {
  await fresh();
  await arrive("public");
  assert.equal(S.modal?.name, "cardadd");
  const d = dialog();
  assert.match(d, /^Someone shared a model with you\.\|/);
  assert.match(d, /Signature valid/);
  assert.match(d, /<button class="btn sm gh" data-act="cardDecline" data-autofocus>Cancel<\/button><span class="grow"><\/span><button class="btn sm out" data-act="cardArrivalAdd" >Add model<\/button><button class="btn sm brand" data-act="cardOpenChat" >[\s\S]*Add and start a chat<\/button>$/);
  assert.equal((d.match(/btn sm brand/g) || []).length, 1, "one main button");
  assert.ok(cmds().includes("peek_pending_card"));
  for (const c of ["import_pending_card", "import_card", "preview_card", "clear_pending_card"]) assert.ok(!cmds().includes(c), `arrival alone: no ${c}`);
  assert.equal(mk.importedCards.length, 0);
});

test("an open dialog isn't replaced: a banner says a card is waiting; Show opens it, Dismiss clears it", async () => {
  await fresh();
  S.modal = { name: "pricecap" };
  await arrive("public");
  assert.equal(S.modal.name, "pricecap", "the open dialog stays");
  // Above the open dialog's dimming: a line that doesn't take the focus.
  const over = () => plain((UI.overLines || []).map((f) => str(f() || "")).join(""));
  assert.match(over(), /<div class="cardwait" role="status">[\s\S]*A card arrived for granite4\.1:3b\.<\/span><button class="btn sm out" data-act="cardArrivalShow" tabindex="-1">Show<\/button><button class="btn sm gh" data-act="cardArrivalDismiss" tabindex="-1">Dismiss<\/button>/);
  assert.doesNotMatch(banners(), /A card arrived/, "the banner under the dimming isn't drawn twice");
  // Show waits for the person to close their dialog: it never closes it.
  UI.acts.cardArrivalShow(); after(); await settle();
  assert.equal(S.modal.name, "pricecap");
  assert.match(over(), /It opens when you close this dialog\./);
  UI.acts.close(); after(); await settle();
  assert.equal(S.modal.name, "cardadd");
  assert.match(dialog(), /Add and start a chat/);
  await fresh();
  S.settingsOpen = true;
  const id = await arrive("public");
  assert.equal(S.modal, null);
  S.settingsOpen = false; assert.match(banners(), /A card arrived for granite4\.1:3b\./); S.settingsOpen = true;
  UI.acts.cardArrivalDismiss(); await settle();
  assert.deepEqual(cleared(), [id]); assert.equal(mk.importedCards.length, 0);
  assert.doesNotMatch(banners(), /A card arrived/);
  S.settingsOpen = false;
});

test("Add and start a chat: import_pending_card, then the model and a new chat, then one plain line", async () => {
  await fresh();
  const id = await arrive("public");
  const keepUse = UI.acts.useModel;
  UI.acts.useModel = (m) => { mk.callLog.push(["useModel", m]); return keepUse(m); };
  S.screen = "cards"; mk.callLog = [];
  try { await UI.acts.cardOpenChat(); await settle(); } finally { UI.acts.useModel = keepUse; }
  assert.deepEqual(cmds().filter((c) => c === "import_pending_card" || c === "useModel"), ["import_pending_card", "useModel"]);
  assert.equal(JSON.parse(mk.callLog.find(([c]) => c === "import_pending_card")[1]).id, id, "added by its handle");
  assert.ok(!cmds().includes("import_card"));
  assert.equal(mk.importedCards.length, 1);
  assert.equal(S.model, "granite4.1:3b"); assert.equal(S.screen, "home"); assert.equal(S.modal, null);
  assert.deepEqual(cleared(), [id], "acknowledged once it was dealt with");
  assert.match(banners(), /Using granite4\.1:3b on the peer that shared the card\. That peer can read what you send\./);
  after(); after(); await settle();
  assert.deepEqual(cleared(), [id], "and only once");
});

test("a key card's computer isn't announced: added, and nothing is said about whether it is up (live test 10 Dec, B4)", async () => {
  await fresh();
  await arrive("holder");
  await UI.acts.cardOpenChat(); await settle();
  assert.equal(mk.importedCards.length, 1);
  const b = banners();
  assert.match(b, /Using granite4\.1:3b on the peer that shared the card\./);
  assert.doesNotMatch(b, /isn't on the network|doesn't see|another (computer|peer)/i);
});

test("decline leaves nothing behind: Cancel, and closing the check another way", async () => {
  await fresh();
  const id = await arrive("public");
  UI.acts.cardDecline(); await settle();
  assert.equal(S.modal, null); assert.equal(mk.importedCards.length, 0); assert.deepEqual(cleared(), [id]);
  assert.equal(mk.cardQueue.length, 0);
  assert.ok(!cmds().includes("import_pending_card"));
  const id2 = await arrive("public");
  UI.acts.close(); after(); await settle();     // Escape or the dialog's close button: the person closed it
  assert.deepEqual(cleared(), [id, id2]); assert.equal(mk.importedCards.length, 0);
});

test("a reload shows the same waiting card again", async () => {
  await fresh();
  const id = await arrive("public");
  S.modal = null; cards.forgetArrivals();     // the page reloads: nothing of its own is left
  assert.deepEqual(cleared(), []);
  await UI.boot.find((f) => f.name === "wireCardDeepLinks")(); await settle();
  assert.equal(S.modal?.name, "cardadd");
  assert.equal(mk.cardQueue[0].id, id);
  assert.match(dialog(), /granite4\.1:3b/);
  UI.acts.cardDecline(); await settle();
});

test("several waiting: the first is shown and the rest counted; none is cleared until dealt with; a sixth is refused", async () => {
  await fresh();
  const a = mk.arriveCard("public"); mk.arriveCard("group"); mk.arriveCard("expired");
  await settle();
  assert.match(dialog(), /3 cards are waiting\. This is card 1\.<\/span><button class="btn sm gh" data-act="cardArrivalPrev" disabled>Previous<\/button><button class="btn sm gh" data-act="cardArrivalNext" >Next<\/button>/);
  // Next and Previous look at the others without dealing with any of them.
  await UI.acts.cardArrivalNext(); await settle();
  assert.match(dialog(), /Private to a group you are not in\./); assert.match(dialog(), /This is card 2\./);
  await UI.acts.cardArrivalNext(); await settle();
  assert.match(dialog(), /Genuine, but this card has expired\./); assert.match(dialog(), /data-act="cardArrivalNext" disabled>Next/);
  await UI.acts.cardArrivalPrev(); await UI.acts.cardArrivalPrev(); await settle();
  assert.match(dialog(), /This is card 1\./); assert.match(dialog(), /Signature valid/);
  assert.deepEqual(cleared(), [], "nothing cleared by looking");
  assert.equal(mk.cardQueue.length, 3);
  UI.acts.cardDecline(); await settle();
  assert.deepEqual(cleared(), [a]);
  assert.match(banners(), /A card arrived for granite4\.1:3b\. 1 more card is waiting\./, "the next waits as a banner");
  UI.acts.cardArrivalShow(); await settle();
  assert.match(dialog(), /Private to a group you are not in\./);
  mk.arriveCard("public"); mk.arriveCard("public"); mk.arriveCard("public");
  S.toasts = [];
  assert.equal(mk.arriveCard("public"), null, "a sixth isn't kept");
  await settle();
  assert.equal(mk.cardQueue.length, 5, "the five stay");
  assert.equal(S.toasts.at(-1).msg, "5 cards are already waiting, so this one was ignored. Deal with the waiting cards, then open the link again.");
  await fresh();
});

test("refused arrivals are said in plain words, by code; nothing else is shown", async () => {
  await fresh();
  for (const [code, words] of [["too_long", "Could not read this card. The link is longer than a card can be. Ask for it again, or use the file instead."], ["too_many", "Too many cards arrived at once, so some were ignored. Open the link again if you meant to."]]) {
    S.toasts = []; mk.refuseCard(code); await settle();
    assert.equal(S.toasts.at(-1)?.msg, words, code);
    assert.ok(!S.toasts.at(-1).err, "quietly");
  }
  // Whatever text comes with it, the page says its own sentence for the code; an unknown code says nothing.
  S.toasts = []; mk.refuseCard("too_many", "Error: arrivals rate limiter tripped (11/60s) at card_arrivals.rs:212"); await settle();
  assert.equal(S.toasts.at(-1)?.msg, "Too many cards arrived at once, so some were ignored. Open the link again if you meant to.");
  S.toasts = []; mk.refuseCard("something_new", "raw text"); await settle();
  assert.equal(S.toasts.length, 0);
  assert.equal(S.modal, null, "a refusal opens nothing");
});

test("each case's wording and buttons come from the backend", async () => {
  const check = async (kind, rx, { main = null, none = false, chat = true } = {}) => {
    await fresh();
    await arrive(kind);
    const d = dialog();
    assert.match(d, rx, kind);
    if (main) assert.match(d, main, kind + ": its main button");
    if (none) assert.doesNotMatch(d, /cardArrivalAdd|cardOpenChat|cardHeldChat/, kind + ": nothing to add");
    if (!chat) assert.doesNotMatch(d, /cardOpenChat/, kind + ": no chat");
    assert.ok(!cmds().some((c) => /import/.test(c)), kind);
  };
  await check("public", /Signature valid/, { main: /data-act="cardOpenChat" >[\s\S]*Add and start a chat</ });
  await check("holder", /A card that works as a key\. Anyone who has this link can use granite4\.1:3b on the peer that made it\./, { main: /Add and start a chat</ });
  await check("nokey", /This card is missing its key\. Ask the person who sent it for the full link\./, { none: true });
  await check("group", /Private to a group you are not in\. You are not a member, so this card gives you nothing yet\. Ask its owner to invite you\./, { main: /data-act="cardArrivalAdd" >Add anyway</, chat: false });
  await check("group_unknown", /Your groups couldn't be read just now/, { main: /Add anyway</, chat: false });
  await check("held", /You already have this card\./, { main: /data-act="cardHeldChat">[\s\S]*Start a chat</ });
  await check("replaces", /This replaces the card you added on 6 Dec 2026\./, { main: /Replace and start a chat</ });
  await check("older", /You already have a newer card from this peer for granite4\.1:3b\. Adding this one replaces it with this older one\./, { main: /Add anyway</, chat: false });
  await check("serves", /This device shares tinyllama:latest itself, so it answers requests for tinyllama:latest first\. Other peers are used only when it can't\./, { main: /Add anyway</, chat: false });
  await check("runs_here", /This device runs tinyllama:latest but doesn't share it, so OpenHydra doesn't send requests for tinyllama:latest to this device\./, { main: /Add and start a chat</ });
  await check("route_either", /After adding, requests for granite4\.1:3b can go to either this card's peer or your other card's peer\./, { main: /Add and start a chat</ });
  await check("route_key", /go only to this card's peer\. Your other card for granite4\.1:3b stops being used\./, { main: /Add and start a chat</ });
  await check("route_group", /go only to the peers of your group cards for granite4\.1:3b, this one included\./, { main: /Add and start a chat</ });
  await check("route_unused", /This card won't be used: requests for granite4\.1:3b go only to the peer of your card that works as a key/, { main: /data-act="cardArrivalAdd" >Add anyway</, chat: false });
  await check("same_time", /made at the same moment\. Adding this one replaces it\./, { main: /Replace and start a chat</ });
  assert.doesNotMatch(dialog(), /newer|older/i, "same time: neither newer nor older");
  await check("repair_key", /You have this card, but its key isn't on this device any more/, { main: /data-act="cardArrivalAdd" >[\s\S]*Add again</, chat: false });
  await check("own", /This is your own model's card\./, { none: true });
  await check("private_deployment", /This app is set to your organisation's private network, so it can't reach this card's peer\./, { main: /data-act="go" data-arg="prefs\|prefTab=network">Open settings</, none: true });
  await check("expired", /Genuine, but this card has expired\. Ask the person who sent it for a new card\./, { none: true });
  await check("newer", /This card was made by a newer version of OpenHydra\. Update the app to add it\./, { none: true });
  assert.match(dialog(), /data-act="modal" data-arg="update">Update</);
  await check("tampered", /Not a genuine card\. Do not use it\./, { none: true });
  await check("path", /It names a file path or a username/, { none: true });
  await check("malformed", /Could not read this card\. The link is damaged or cut short\./, { none: true });
  await fresh();
});

test("Add model: added without a chat; the dialog says so", async () => {
  await fresh();
  const id = await arrive("group");
  await UI.acts.cardArrivalAdd(); await settle();
  assert.equal(mk.importedCards.length, 1); assert.deepEqual(cleared(), [id]);
  assert.match(dialog(), /^Card added\|[\s\S]*was added, but you can't use it yet\./);
  S.modal = null; after(); await settle();
  assert.deepEqual(cleared(), [id], "still once");
  await fresh();
});

test("not ready yet: the card is added at once, and the chat opens when the local API is up", async () => {
  await fresh();
  await call("stop_gateway"); await live.refreshState();
  await arrive("public");
  assert.match(dialog(), /Add and start a chat when ready</);
  S.screen = "cards";
  await UI.acts.cardOpenChat(); await settle();
  assert.equal(mk.importedCards.length, 1);
  assert.equal(S.screen, "cards", "no chat yet");
  S.screen = "home";
  assert.match(banners(), /Starting OpenHydra… the chat opens when it's ready\./);
  S.screen = "cards";
  await call("start_gateway"); await live.refreshState(); after(); await settle();
  assert.equal(S.screen, "home"); assert.equal(S.model, "granite4.1:3b");
  await fresh();
});

test("a key card's arrival: the page never has its link or key, in any command or in its state", async () => {
  await fresh();
  await arrive("holder");
  await UI.acts.cardOpenChat(); await settle();
  const args = mk.callLog.map(([, a]) => a).join("\n");
  assert.doesNotMatch(args, /openhydra:card:|holder_secret/, "no command argument carries a link or a key");
  assert.ok(!cmds().includes("preview_card") && !cmds().includes("import_card"));
  const pageState = JSON.stringify(S);
  assert.doesNotMatch(pageState, /openhydra:card:|holder_secret/);
  for (const t of S.toasts) assert.doesNotMatch(t.msg, /openhydra:card:/);
  assert.ok(!logged.some((l) => /openhydra:card:|holder_secret/.test(l)), "console");
  await fresh();
});

test("C3: the key in the start-up details is said whenever get_state says so (not only after an add); never on macOS", async () => {
  const LINE = /OpenHydra was started with a card link, which may hold a card's key: it stays in OpenHydra's start-up details, which other programs on this device can read while it runs, even if the link couldn't be read\. Restart OpenHydra to clear it\. Restarting clears it from OpenHydra, but your system's own logs or security tools may have kept a copy of how OpenHydra was started\.<\/span><button class="btn sm out" data-act="cardRestart" >Restart now<\/button><button class="btn sm gh" data-act="cardKeyLater">Later<\/button>/;
  for (const [os, shows] of [["win", true], ["linux", true], ["mac", false]]) {
    await fresh();
    S.os = os; mk.keyInArgs = true; await live.refreshState();
    // Declined, not added: still said.
    await arrive("holder"); UI.acts.cardDecline(); await settle();
    if (!shows) { assert.doesNotMatch(banners(), /start-up details/, os); continue; }
    assert.match(banners(), LINE, os);
    // Later: not again this run.
    UI.acts.cardKeyLater();
    assert.doesNotMatch(banners(), /start-up details/);
  }
  // With no arrival at all (the card failed its check or was refused): said too.
  await fresh(); S.os = "linux"; mk.keyInArgs = true; await live.refreshState();
  assert.match(banners(), LINE);
  mk.keyInArgs = false; await live.refreshState();
  assert.doesNotMatch(banners(), /start-up details/, "false: nothing");
  S.os = "mac"; await fresh();
});

test("Restart now: straight away, or asked first while answering someone; its refusals in the contract's words", async () => {
  await fresh(); S.os = "linux"; mk.keyInArgs = true; await live.refreshState();
  await UI.acts.cardRestart();
  assert.equal(mk.restarted, 1, "not answering anyone: straight away");
  await call("start_provider"); mk.inFlight = 2; await live.refreshState(); await live.refreshStatus();
  let p = UI.acts.cardRestart(); await settle();
  assert.equal(S.confirm?.title, "Restart OpenHydra now?");
  assert.equal(S.confirm.body, "This device is answering 2 people right now. Restarting cuts those answers off.");
  UI.acts.confirmNo(); await p;
  assert.equal(mk.restarted, 1);
  mk.inFlight = 0; await call("stop_provider_now").catch(() => {}); await live.refreshState(); await live.refreshStatus();
  for (const [outcome, words] of [["already", "OpenHydra is already restarting."], ["failed", "Couldn't restart OpenHydra. It is still running, and the cards waiting are still here. Quit it and open it again instead."]]) {
    mk.restartOutcome = outcome; S.toasts = [];
    await UI.acts.cardRestart();
    assert.equal(S.toasts.at(-1)?.msg, words, outcome); assert.ok(S.toasts.at(-1).err);
  }
  mk.restartOutcome = undefined;
  S.os = "mac"; await fresh();
});

test("an update's restart says that waiting cards aren't kept across it", async () => {
  await fresh();
  S.modal = { name: "pricecap" };
  mk.arriveCard("public"); mk.arriveCard("public"); await settle();
  S.update = "ready";
  const m = UI.modals.update();
  assert.match(plain(str(m.b)), /2 cards are waiting to be added\. They aren't kept across this restart: open their links again afterwards\./);
  S.update = null; await fresh();
  assert.doesNotMatch(plain(str(UI.modals.update().b)), /waiting to be added/);
});

// Windows ships the .msi only (11 Dec): it installs for everyone on the computer, so the update asks
// Windows' permission; said where it applies (a known Windows system), nowhere else.
test("on Windows the update says that Windows asks for permission to install it", async () => {
  await fresh();
  const was = live.boot.system;
  const words = "Windows then asks for permission to install it, as it installs for everyone on this device. If permission isn't given, nothing is changed and OpenHydra stays closed: open it again to go on with this version.";
  try {
    S.update = "ready";
    for (const [system, says] of [[{ os: "windows" }, true], [{ os: "Windows" }, true], [{ os: "macos" }, false], [{ os: "linux" }, false], [null, false]]) {
      live.boot.system = system;
      const b = plain(str(UI.modals.update().b));
      assert.match(b, /Restart now downloads it, checks it and installs it; the app closes while it does\./);
      assert.equal(b.includes(words), says, JSON.stringify(system));
    }
  } finally { live.boot.system = was; S.update = null; await fresh(); }
});

test("C6: a dialog the app opens by itself never discards the card on screen; the card waits and comes back", async () => {
  await fresh();
  const id = await arrive("public");
  // The card fallback question (a chat's card couldn't answer) opens over it.
  const asked = { name: "cardfallback" };
  core.openByApp(asked);
  assert.equal(S.modal, asked, "the arrival gives way");
  after(); await settle();
  assert.deepEqual(cleared(), [], "not cleared");
  assert.equal(mk.cardQueue[0].id, id);
  S.modal = null; after(); await settle();
  assert.match(banners(), /A card arrived for granite4\.1:3b\./, "it waits again");
  assert.deepEqual(cleared(), []);
  UI.acts.cardArrivalShow(); await settle();
  assert.equal(S.modal?.name, "cardadd");
  // Navigating away (a shortcut) isn't the person closing it either.
  core.go("models"); after(); await settle();
  assert.deepEqual(cleared(), []);
  // A dialog the person has open is never replaced by one the app opens: it waits for the screen.
  S.modal = { name: "pricecap" };
  const later = { name: "connnote" };
  assert.equal(core.openByApp(later), false);
  after(); assert.equal(S.modal.name, "pricecap");
  UI.acts.close(); after();
  assert.equal(S.modal, later, "opened once the screen is free");
  S.modal = null; await fresh();
});

test("C9: the adding buttons are inert a moment after the card appears or changes; the focus starts on Cancel", async () => {
  await fresh();
  cards.arrivalTiming.armMs = 400;
  // The page's clock stands still unless the test moves it: on a busy computer the steps below can
  // take longer than the 400 ms themselves (Windows run, 18 Dec 2026), and the arming is what is tested.
  const realNow = Date.now; let skew = 0, frozen = realNow();
  Date.now = () => frozen + skew;
  const pass = (ms) => { skew += ms; };
  try {
    await arrive("public");
    let d = dialog();
    assert.match(d, /data-act="cardArrivalAdd" disabled title="One moment">Add model/);
    assert.match(d, /data-act="cardOpenChat" disabled title="One moment">/);
    assert.match(d, /data-act="cardDecline" data-autofocus>Cancel/);
    await UI.acts.cardOpenChat(); await settle();
    assert.equal(mk.importedCards.length, 0, "a click before it is armed adds nothing");
    pass(399);
    assert.match(dialog(), /data-act="cardOpenChat" disabled title="One moment">/, "not a moment before");
    pass(51);
    d = dialog();
    assert.match(d, /data-act="cardOpenChat" >/);
    // Changing to another card arms again.
    mk.arriveCard("public"); await settle();
    await UI.acts.cardArrivalNext(); await settle();
    assert.match(dialog(), /data-act="cardOpenChat" disabled title="One moment">/);
    pass(450);
    assert.match(dialog(), /data-act="cardOpenChat" >/);
  } finally { cards.arrivalTiming.armMs = 0; Date.now = realNow; }
  await fresh();
});

test("first run: 'Did someone send you a card?' asks the backend to open the waiting page, or opens the paste box", async () => {
  await fresh();
  S.screen = "cards"; S.cardTab = "received";
  const page = plain(str(UI.screens.cards()));
  assert.match(page, /<b>Did someone send you a card\?<\/b><div class="row tight"><button class="btn sm out" data-act="cardOpenWaiting">[\s\S]*Open it from your browser<\/button><button class="btn sm out" data-act="cardPasteLink">Paste a card link<\/button><\/div><div class="xs dim"><span class="setline">Your browser keeps a card for 7 days if you opened it there before installing\. <button class="lnk setmore" id="mb-cards-received-firstrun"[\s\S]*?<\/button><\/span><div class="setfull" id="more-cards-received-firstrun" hidden>Cards that work as keys aren't kept\.<\/div><\/div>/);
  mk.callLog = [];
  const keep = globalThis.window.open; globalThis.window.open = () => {};
  try { UI.acts.cardOpenWaiting(); await settle(); } finally { globalThis.window.open = keep; }
  // Only this command: the page's own regular reads may fall in between on a slow computer.
  assert.deepEqual(mk.callLog.filter(([c]) => c.startsWith("open_")), [["open_card_waiting_page", ""]], "the page passes no address");
  const src = (await import("node:fs")).readFileSync(new URL("../ui/app/s-cards.js", import.meta.url), "utf8");
  assert.doesNotMatch(src, /openhydra\.co\/card#waiting/, "the page holds no such address");
  UI.acts.cardPasteLink();
  assert.deepEqual(S.modal, { name: "cardadd", arg: "paste" });
  S.modal = null;
  await call("import_card", { input: "openhydra:card:pub.mock" }); await UI.boot.find((f) => f.name === "loadCards")();
  assert.doesNotMatch(str(UI.screens.cards()), /Did someone send you a card/);
  await fresh();
});
