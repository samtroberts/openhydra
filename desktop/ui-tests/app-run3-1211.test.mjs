// Run 3 (11 Dec 2026, Linux, docs/live-test-2026-12-11-run3/run3-L3.md): the defects fixed from it
// that show on screen. A local API port held by another program is said plainly; My cards says "Not
// working now" when this computer doesn't serve a card's model (the backend's `not_serving`, only
// once it has lasted: never a slow start); a key card you hold is called what it is in its drawer;
// long fingerprints fit; My cards reads its list fresh when opened.
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-run3-1211.test.mjs`.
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
const net = await import("../ui/app/s-network.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
mk.provider = true;
const POLICY = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
mk.sharePolicy = POLICY;
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const M = "tinyllama:latest";

async function madeOne(holder = false) {
  localStorage.setItem("oh_mock_made_cards", "[]");
  await call("export_card", { model: M, holder });
  await cards.loadMade();
  S.screen = "cards"; S.cardTab = "mine";
}

test("the connection check says plainly when another program holds a port the local API needs", async () => {
  const SENT = "Another program on this computer is using 127.0.0.1:16527, which the local API needs, so the local API can't start. OpenHydra tries again about once a minute. Quit that program, or choose another Local API port in Settings › Network.";
  mk.portBusy = SENT; mk.gateway = false;
  await live.refreshState();
  assert.equal(live.gateway().blocked, SENT, "from get_state().gateway.status.port_busy");
  assert.deepEqual(net.apiCheckLine(false, live.gateway()), { s: "bad", t: "Local API does not answer on 127.0.0.1:16527", d: SENT });
  mk.portBusy = undefined; mk.gateway = true;
  await live.refreshState();
  assert.equal(live.gateway().blocked, "");
  assert.match(net.apiCheckLine(false, live.gateway()).d, /^It starts with your first chat\./, "otherwise, as before");
  assert.deepEqual(net.apiCheckLine(true, live.gateway()), { s: "ok", t: "Local API answers on 127.0.0.1:16527" });
});

test("My cards: a card whose model this computer doesn't serve now says 'Not working now', and why", async () => {
  mk.madeNotServing = undefined; mk.madeOutOfDate = undefined;
  await madeOne();
  // Nothing reported (the backend reports only once it has lasted 30 s over two looks): Active.
  assert.match(plain(str(UI.screens.cards())), /Active · /);
  mk.madeNotServing = { [M]: "engine_off" };
  await cards.loadMade();
  let page = plain(str(UI.screens.cards()));
  assert.match(page, /title="People who hold this card are told the model isn't available\. Its engine isn't running, or no longer has this model\. The card works again by itself once the model runs on this computer again\.">Not working now: no engine is running on this computer<\/span>/);
  assert.doesNotMatch(page, /Active · /);
  // The share sheet says it too, and how it works again.
  S.modal = "cardshare|" + M;
  let d = plain(str(UI.modals.cardshare(M).b));
  S.modal = null;
  assert.match(d, /<b>This card doesn't work now\.<\/b> no engine is running on this computer, so people who get it are told the model isn't available\. It works again by itself once the model runs on this computer again\./);
  mk.madeNotServing = { [M]: "model_missing" };
  await cards.loadMade();
  page = plain(str(UI.screens.cards()));
  assert.match(page, />Not working now: tinyllama:latest isn't available on this computer<\/span>/);
  // "Not working now" wins over "Out of date".
  mk.madeOutOfDate = { [M]: { out_of_date: ["fingerprint"], now: { weight_hash: "sha256:" + "22".repeat(32) } } };
  await cards.loadMade();
  page = plain(str(UI.screens.cards()));
  assert.match(page, /Not working now: /);
  assert.doesNotMatch(page, /data-ek="out-of-date"/);
  // How it is shared comes first among the reasons (it is the person's own choice to change).
  mk.sharePolicy = { ...POLICY, mode: "list", models: [] };
  await live.refreshPolicy();
  assert.match(plain(str(UI.screens.cards())), />Not working now: tinyllama:latest isn't shared<\/span>/);
  mk.sharePolicy = POLICY; await live.refreshPolicy();
  // Expired comes first of all (and the backend never marks an expired card).
  const kept = JSON.parse(localStorage.getItem("oh_mock_made_cards"));
  kept[0].card.expires_at = Date.now() - 86400000;
  localStorage.setItem("oh_mock_made_cards", JSON.stringify(kept));
  await cards.loadMade();
  page = plain(str(UI.screens.cards()));
  assert.match(page, /Expired /);
  assert.doesNotMatch(page, /Not working now/);
  mk.madeNotServing = undefined; mk.madeOutOfDate = undefined;
});

test("My cards: a key card says 'Not working now' too, after Cancelled, Expired and Paused", async () => {
  mk.sharePolicy = { ...POLICY, scopes: { [M]: "holder" } };
  await live.refreshPolicy();
  await madeOne(true);
  assert.match(plain(str(UI.screens.cards())), /Active · /);
  mk.madeNotServing = { [M]: "engine_off" };
  await cards.loadMade();
  assert.match(plain(str(UI.screens.cards())), />Not working now: no engine is running on this computer<\/span>/);
  // Not shared with card holders now: Paused says that first.
  mk.sharePolicy = { ...POLICY, scopes: {} };
  await live.refreshPolicy(); await cards.loadMade();
  const page = plain(str(UI.screens.cards()));
  assert.match(page, /Paused: tinyllama:latest isn't shared with card holders now/);
  assert.doesNotMatch(page, /Not working now/);
  mk.madeNotServing = undefined; mk.sharePolicy = POLICY;
  await live.refreshPolicy();
});

test("a card you hold is called what it is in its drawer: a key card, a group card, a public card", async () => {
  mk.sharePolicy = { ...POLICY, scopes: { [M]: "holder" } };
  await live.refreshPolicy();
  const key = (await call("export_card", { model: M, holder: true })).card;
  const pub = (await call("export_card", { model: "llama3.2:1b" })).card;
  const grp = { ...pub, model_id: "qwen2.5:7b", swarm_public_key: "ab".repeat(32) };
  mk.importedCards = [key, pub, grp];
  await UI.boot.find((f) => f.name === "loadCards")();
  const kd = plain(str(UI.drawers.cardin(key.model_id).b));
  assert.match(kd, /<span class="pill br" title="Only people who hold a card for this model can use it, and only its own computer serves it\. This card works as a key: keep it to yourself\.">[\s\S]*?Card holders only<\/span>/);
  assert.doesNotMatch(kd, /Public card/, "run 3: a key card was called a public card");
  assert.doesNotMatch(kd, /holder scope/i);
  assert.match(plain(str(UI.drawers.cardin(pub.model_id).b)), />Public card</);
  const gd = plain(str(UI.drawers.cardin(grp.model_id).b));
  assert.match(gd, /class="pill info"/);
  assert.doesNotMatch(gd, /Public card|Card holders only/);
  mk.importedCards = []; mk.sharePolicy = POLICY;
  await live.refreshPolicy();
});

test("fingerprints that differ fit the box: shortened alike, far enough to show where they differ, whole on hover", () => {
  const a = "sha256:" + "ab".repeat(32), b = "sha256:" + "ab".repeat(10) + "cd" + "ab".repeat(21);
  assert.deepEqual(cards.fpPair("sha256:" + "11".repeat(32), "sha256:" + "22".repeat(32)), ["11111111…", "22222222…"]);
  const [x, y] = cards.fpPair(a, b);
  assert.equal(x, "ab".repeat(10) + "abab…");
  assert.equal(y, "ab".repeat(10) + "cdab…");
  assert.notEqual(x, y, "where they differ is shown");
  assert.deepEqual(cards.fpPair("", b), ["", "abababab…"], "one side unknown: shown as nothing");
  assert.deepEqual(cards.fpPair("abc", "abc"), ["abc", "abc"], "short values whole");
});

test("My cards reads its list fresh when opened, even right after an earlier read", async () => {
  mk.madeNotServing = undefined;
  localStorage.setItem("oh_mock_made_cards", "[]");
  await UI.boot.find((f) => f.name === "loadCards")();       // the app's own read at start
  // A card made outside the page (the command line) just after that read.
  await call("export_card", { model: M });
  S.screen = "cards"; S.cardTab = "mine";
  const realNow = Date.now;
  try {
    // Opened (nothing drawn for over 4 s), but within 5 s of that read: it used to count as fresh.
    Date.now = () => realNow() + 4500;
    str(UI.screens.cards());
    await new Promise((r) => setTimeout(r, 20));
    assert.match(plain(str(UI.screens.cards())), /data-arg="card\|tinyllama:latest"/, "the new card shows on the first open");
  } finally {
    Date.now = realNow;
  }
});

// Confirmation run (11 Dec, Linux L4, defect 3): a tile said "Active" for a stopped engine until the
// screen was left and opened again. While My cards (or a card's drawer) stays open, the list is read
// again every 30 s (the backend's own rule); never while a dialog or a menu is open over it.
test("My cards reads its list again every 30 s while it stays open, not under a dialog or a menu", async () => {
  const settle = async (n = 30) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
  const reads = () => mk.callLog.filter(([c]) => c === "made_cards").length;
  mk.madeNotServing = undefined; mk.madeOutOfDate = undefined;
  await madeOne();
  S.modal = null; S.pop = null; S.drawer = null;
  assert.equal(cards.CARDS_EVERY_MS, 30000);
  const realNow = Date.now; let t = realNow() + 60000;
  Date.now = () => t;
  try {
    str(UI.screens.cards()); await settle();          // opened: read
    assert.match(plain(str(UI.screens.cards())), /Active · /);
    // The engine stops; the backend says so (after its own 30 s).
    mk.madeNotServing = { [M]: "engine_off" }; mk.callLog = [];
    // Redrawn every 3 s by the live reads, never left: nothing read before 30 s.
    for (let k = 0; k < 9; k++) { t += 3000; str(UI.screens.cards()); await settle(); }
    assert.equal(reads(), 0, "not on every redraw");
    assert.match(plain(str(UI.screens.cards())), /Active · /);
    t += 3000; str(UI.screens.cards()); await settle();   // 30 s since the last read
    assert.equal(reads(), 1, "read again while the screen stays open");
    let page = plain(str(UI.screens.cards()));
    assert.match(page, /Not working now: no engine is running on this computer/);
    assert.doesNotMatch(page, /Active · /);
    // The card's drawer is open: still read.
    S.drawer = { name: "card", arg: M }; mk.madeNotServing = undefined; mk.callLog = [];
    for (let k = 0; k < 10; k++) { t += 3000; str(UI.screens.cards()); await settle(); }
    assert.equal(reads(), 1, "with the drawer open too");
    assert.match(plain(str(UI.screens.cards())), /Active · /);
    S.drawer = null;
    // A dialog over the screen: nothing is read, however long it stays open; the first redraw after
    // it closes reads.
    S.modal = { name: "cardnew" }; mk.callLog = [];
    for (let k = 0; k < 15; k++) { t += 3000; str(UI.screens.cards()); await settle(); }
    assert.equal(reads(), 0, "not while a dialog is open");
    S.modal = null; t += 3000; str(UI.screens.cards()); await settle();
    assert.equal(reads(), 1, "read once the dialog closed");
    // The same for a menu.
    S.pop = { name: "cardmenu", arg: M }; mk.callLog = [];
    for (let k = 0; k < 15; k++) { t += 3000; str(UI.screens.cards()); await settle(); }
    assert.equal(reads(), 0, "not while a menu is open");
    S.pop = null; t += 3000; str(UI.screens.cards()); await settle();
    assert.equal(reads(), 1);
  } finally {
    Date.now = realNow; S.modal = null; S.pop = null; S.drawer = null;
  }
});
