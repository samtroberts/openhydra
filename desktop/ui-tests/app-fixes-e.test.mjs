// Fixes from the 7 Dec 2026 live test, round two, UI part E: a repaint that doesn't wait for a screen
// frame after the user's input (finding A), Escape in a card's page preview (left-over C10), the
// Peers table with both sides of the app (finding C), saving the logs where the user chooses
// (finding D), log lines without a level word (finding E) and the first share that the backend
// records only once "Start sharing?" is accepted (left-over B1). Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-fixes-e.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI, wireEvents, render } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const netMod = await import("../ui/app/s-network.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
await reread();
const settle = () => new Promise((r) => setTimeout(r, 0));
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/<wbr>/g, "").replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const net = async (tab) => {
  S.adv = true; S.screen = "network"; S.netTab = tab;
  str(UI.screens.network());
  await settle(); await settle();
  return plain(str(UI.screens.network()));
};
const clone = (o) => JSON.parse(JSON.stringify(o));

// A document whose listeners the test calls by hand, as a browser would on a click or key press.
const handlers = {};
wireEvents({ addEventListener: (type, f) => { handlers[type] = f; } });
const button = (act, arg = "") => ({ dataset: { act, arg }, disabled: false, getAttribute: () => null, classList: { contains: () => false }, closest: () => null });
const clickOn = (el) => handlers.click({ target: { closest: (sel) => (sel === "[data-act]" ? el : null) } });
const key = (k) => handlers.keydown({ key: k, metaKey: false, ctrlKey: false, shiftKey: false, preventDefault() {}, target: { matches: () => false } });

test("A: a click paints at once, even when no screen frame ever comes", async () => {
  const keepRaf = globalThis.requestAnimationFrame, keepMain = UI.parts.main;
  let frames = 0;
  globalThis.requestAnimationFrame = () => { frames++; };   // a covered window: no frame fires
  UI.acts.__bump = () => { S.__n = (S.__n || 0) + 1; };
  UI.parts.main = () => html`<b>clicked ${S.__n || 0}</b>`;
  try {
    const main = document.getElementById("r-main");
    clickOn(button("__bump"));
    assert.match(main.innerHTML, /clicked 1/, "painted before the handler returned");
    clickOn(button("__bump"));
    assert.match(main.innerHTML, /clicked 2/);
    // Typing into a field that filters a list paints at once too.
    S.__q = "";
    UI.parts.main = () => html`<b>q=${S.__q}</b>`;
    handlers.input({ target: { dataset: { bind: "__q", filter: "" }, value: "abc", type: "text", tagName: "INPUT", closest: () => null } });
    assert.match(main.innerHTML, /q=abc/);
    assert.equal(frames, 0, "no frame was asked for: nothing waited on one");
  } finally { globalThis.requestAnimationFrame = keepRaf; UI.parts.main = keepMain; delete UI.acts.__bump; }
});

test("A: a hidden page that gets no frames is painted by a timer", async () => {
  const keepRaf = globalThis.requestAnimationFrame, keepMain = UI.parts.main;
  globalThis.requestAnimationFrame = () => {};   // never fires
  document.hidden = true;
  UI.parts.main = () => html`<i>later ${S.__late || 0}</i>`;
  try {
    await new Promise((r) => setTimeout(r, 300));   // anything queued before is done
    S.__late = 7;
    render();
    await new Promise((r) => setTimeout(r, 5));
    assert.match(document.getElementById("r-main").innerHTML, /later 7/);
    // Visible but covered (frames held back): a slower timer still paints it.
    document.hidden = false;
    S.__late = 8;
    render();
    await new Promise((r) => setTimeout(r, 300));
    assert.match(document.getElementById("r-main").innerHTML, /later 8/);
  } finally { globalThis.requestAnimationFrame = keepRaf; UI.parts.main = keepMain; delete document.hidden; }
});

test("C10: Escape in a card's page preview goes back to the share sheet, as Back does", async () => {
  const sheet = { name: "cardshare", arg: "tinyllama:latest" };
  S.modal = sheet; S.pop = null; S.confirm = null;
  UI.acts.cardPage();
  assert.equal(S.modal.name, "cardpage");
  assert.match(str(UI.modals.cardpage().f), /data-act="cardPageClose">Back</);
  key("Escape");
  assert.equal(S.modal, sheet, "Escape returns to the sheet it came from");
  key("Escape");
  assert.equal(S.modal, null, "and a second Escape closes the sheet");
  // The close button (and a click outside) go back the same way.
  S.modal = sheet; UI.acts.cardPage(); UI.acts.close();
  assert.equal(S.modal, sheet);
  // Opened from the card's menu (no dialog behind it), Escape just closes.
  S.modal = null; UI.acts.cardPage(); key("Escape");
  assert.equal(S.modal, null);
});

test("C: the app's own helpers aren't peers; the Peers table says which side each computer is on", async () => {
  mk.provider = true; await reread();
  const n = st.snap.network, keep = n.peers;
  const ownShare = st.state.provider.status.peer_id;
  try {
    n.peers = [
      { peer_id: "12D3KooWM2qsVg5WbR6Asusn2XN7", path: "direct", quic_direct_v4: 1, direct_ips: ["49.36.7.9"], sides: ["provider", "gateway"] },
      { peer_id: "12D3KooWEzegXr4qcjEW3WT", path: "relay", tcp_relay: 1, sides: ["gateway"] },
      { peer_id: "12D3KooWPeer01abcd", path: "direct", quic_direct_v4: 1, direct_ips: ["43.4.5.6"], sides: ["provider"] },
      { peer_id: "12D3KooWOwnChatSide000000000000abc", path: "direct", tcp_direct: 1, direct_ips: ["127.0.0.1"], sides: ["provider"] },
      { peer_id: ownShare, path: "direct", tcp_direct: 1, direct_ips: ["127.0.0.1"], sides: ["gateway"] },
    ];
    st.state.gateway.status.peer_id = "12D3KooWOwnChatSide000000000000abc";
    assert.equal(live.net().peers, 3, "the status bar counts other computers only");
    const peers = await net("peers");
    assert.match(peers, /<span class="pill" style="height:18px">3<\/span>/, "the tab counts 3");
    assert.doesNotMatch(peers, /OwnChatSide|abc">/, "the app's chat side isn't listed");
    assert.ok(!peers.includes(`title="${ownShare}"`), "nor its sharing side");
    assert.match(peers, /<th title="Which side of this app[^"]*">Connected to<\/th>/);
    assert.match(peers, /title="Connected to both sides of this app[^"]*">Sharing and chat</);
    assert.match(peers, /title="Connected to the side of this app you chat from">Chat</);
    assert.match(peers, /title="Connected to the side of this app that shares your models">Sharing</);
    // A computer only the chat side talks to now shows the model it serves.
    assert.match(peers, /title="12D3KooWEzegXr4qcjEW3WT"[\s\S]*?qwen2\.5/);
    assert.doesNotMatch(peers, /computers that only its chat side talks to aren't listed/);
    // Searching finds the side's words.
    S.peerq = "chat";
    const found = await net("peers");
    assert.match(found, />2 peers\. /, "the two connected to the chat side");
    S.peerq = "";
  } finally { n.peers = keep; st.state.gateway.status.peer_id = st.state.provider.status.peer_id; }
});

test("C: the mock's peers carry their sides", async () => {
  const s = await call("status_snapshot");
  assert.ok(s.network.peers.every((p) => Array.isArray(p.sides) && p.sides.length && p.sides.every((x) => x === "provider" || x === "gateway")));
});

test("D: exporting the logs: cancelled says nothing, saved says where with Show, an error is said plainly", async () => {
  for (const act of ["netExportLogs", "exportLogs"]) {
    S.toasts = [];
    mk.cancelExport = true;
    await UI.acts[act]();
    assert.deepEqual(S.toasts, [], `${act}: a cancelled Save dialog says nothing`);
    mk.cancelExport = false;
    await UI.acts[act]();
    const t = S.toasts.at(-1);
    assert.match(t.msg, /^Logs saved to \/Users\/me\/Downloads\/OpenHydra logs .*\.txt$/);
    assert.equal(t.act, "revealPath"); assert.equal(t.actLabel, "Show"); assert.match(t.arg, /OpenHydra logs/);
    assert.ok(!t.err);
  }
  // Show opens the folder only when pressed (reveal_path), and says so if it can't.
  assert.equal(UI.acts.revealPath("/Users/me/Downloads/x.txt"), false);
  // An error from the backend (the mock made to fail by reading its switch).
  S.toasts = [];
  Object.defineProperty(mk, "cancelExport", { configurable: true, get() { throw "Permission denied"; } });
  try { await live.exportLogsFlow(); } finally { delete mk.cancelExport; mk.cancelExport = false; }
  assert.equal(S.toasts.length, 1);
  assert.equal(S.toasts[0].msg, "Couldn't save the logs: Permission denied");
  assert.ok(S.toasts[0].err);
  S.toasts = [];
});

test("D: the text beside each Export says what the file holds", async () => {
  const logs = await net("logs");
  assert.match(logs, /data-act="netExportLogs"[^>]*title="Save both logs as one file, in a place you choose\. The file holds the latest lines from sharing and chat \(up to 500 each\): peer ids, IP addresses \(this device's public one too\) and file paths that include your user name\. It never holds keys or the text of your chats\."/);
  assert.match(logs, />The file holds the latest lines from sharing and chat \(up to 500 each\): peer ids, IP addresses \(this device's public one too\) and file paths that include your user name\. It never holds keys or the text of your chats\.</);
  assert.doesNotMatch(logs, /show it in its folder/);
  S.settingsOpen = true; S.prefTab = "advanced";
  const prefs = plain(str(UI.settingsSheet()));
  S.settingsOpen = false;
  if (prefs.includes("Send logs to the developers")) {
    assert.match(prefs, /Saves recent logs to a file in a place you choose, for you to send\./);
    assert.match(prefs, /The file holds the latest lines from sharing and chat \(up to 500 each\): peer ids, IP addresses \(this device's public one too\) and file paths that include your user name\. It never holds keys or the text of your chats\./);
  }
  const src = (await import("node:fs")).readFileSync(new URL("../ui/app/s-prefs.js", import.meta.url), "utf8");
  // 18 Dec 2026: one short line on the row; the whole text, with what the file holds, behind More, and what it holds in view.
  assert.match(src, /setrow\("Send logs to the developers", "Saves recent logs to a file for you to send\.", [\s\S]*?"Saves recent logs to a file in a place you choose, for you to send\.", warn\(LOGS_HOLD\)\)/);
});

test("E: a log line with a time and no level word shows its time and counts as information", async () => {
  const p = netMod.parseLogLine("2026-12-08T09:30:01.123Z openhydra-agent: announced tinyllama:latest");
  assert.equal(p.t, Date.parse("2026-12-08T09:30:01.123Z"));
  assert.equal(p.lv, "INFO");
  assert.equal(p.msg, "announced tinyllama:latest");
  const w = netMod.parseLogLine("2026-12-08T09:30:02Z WARN openhydra_agent::http: engine request failed");
  assert.equal(w.lv, "WARN"); assert.equal(w.msg, "openhydra_agent::http: engine request failed");
  assert.deepEqual(netMod.parseLogLine("node up"), { t: null, lv: "", msg: "node up" });
  // On the Logs tab: the time is shown, not a blank column.
  const keep = st.state.provider.logs;
  st.state.provider.logs = ["2026-12-08T09:30:01Z openhydra-agent: provider ready"];
  S.logSrc = "provider"; S.logq = "";
  try {
    const logs = await net("logs");
    assert.match(logs, /<span class="d">\d\d:\d\d(:\d\d)?[^<]*<\/span>  <span class="p">INFO <\/span> <span class="d">provider<\/span> provider ready/);
  } finally { st.state.provider.logs = keep; S.logSrc = "all"; }
});

test("B1: the first share starts with confirmSharing; a Cancel in “Start sharing?” leaves sharing_confirmed off", async () => {
  if (mk.provider) { mk.provider = false; mk.stopping = false; }
  const NOTHING = { version: 3, mode: "list", models: [], default_scope: "private" };
  mk.sharePolicy = clone(NOTHING); mk.sharingConfirmed = false; mk.declineStart = true;
  emit("share-policy-reset"); await reread();
  const before = clone(mk.sharePolicy);
  const firstShare = async () => {
    await UI.acts.shareStart();
    assert.equal(S.modal?.name, "shareflow");
    UI.acts.flowStep("2"); UI.acts.flowPick("tinyllama:latest"); UI.acts.flowStep("3"); UI.acts.flowReach("public"); UI.acts.flowStep("4");
    await UI.acts.flowShare();
  };
  await firstShare();
  assert.equal(mk.provider, false, "nothing started");
  assert.equal(mk.sharingConfirmed, false, "the agreement wasn't recorded before the sheet was answered");
  assert.deepEqual(mk.sharePolicy, before, "the policy file is put back");
  S.modal = null;
  mk.declineStart = false;
  await reread();
  await firstShare();
  assert.equal(mk.provider, true);
  assert.equal(mk.sharingConfirmed, true, "recorded by start_provider once accepted");
  const src = (await import("node:fs")).readFileSync(new URL("../ui/app/s-share.js", import.meta.url), "utf8");
  assert.match(src, /call\("start_provider", \{ confirmSharing: true \}\)/);
  S.modal = null;
});
