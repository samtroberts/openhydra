// Owner's decisions of 11 Dec 2026 about a private deployment (Settings › "Use OpenHydra's public
// network" off): update checks run there too and every screen says so (item 4); payment channels are
// allowed there, listed in the privacy table and warned about once (item 5). Contract:
// docs/plans-2026-12-09/settings-network-contract.md, "Changed 11 Dec 2026". Against the preview's
// stand-in backend: no real update server and no real Solana endpoint is contacted.
// Run with `node --test desktop/ui-tests/app-private-1211.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const prefs = await import("../ui/app/s-prefs.js");
const C = await import("../ui/app/s-channels.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState();
const mk = globalThis.window.__ohMock;
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/&rsaquo;/g, "›");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function sheet(tab) { S.settingsOpen = true; S.prefTab = tab; str(UI.settingsSheet()); await wait(10); return plain(str(UI.settingsSheet())); }
const rowOf = (page, name) => { const i = page.indexOf(`<b>${name}</b>`); assert.ok(i >= 0, name); const j = page.indexOf('<div class="setrow">', i + 1); return page.slice(i, j > 0 ? j : i + 1500); };
/** The privacy table's row: [what, goes to, why, last cell]. */
function privacyRow(page, what) {
  const i = page.indexOf(`<b style="font-weight:500">${what}</b>`); assert.ok(i >= 0, what);
  const tr = page.slice(i, page.indexOf("</tr>", i));
  const cells = [...tr.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((m) => m[1]);
  // 18 Dec 2026: the whole of why is behind More (its words unchanged); the short line is the fifth.
  const full = /<div class="setfull" id="[^"]+" hidden>([\s\S]*?)<\/div>/.exec(cells[1]);
  return full ? [what, cells[0], full[1], cells[2], cells[1].replace(/<button[\s\S]*$/, "").replace(/^<span class="setline">/, "").trim()] : [what, ...cells, cells[1]];   // [what, goes to, why, last cell, its line]
}
async function withConfirm(run, yes) {
  const p = run();
  for (let i = 0; i < 50 && !S.confirm; i++) await wait(5);
  const asked = S.confirm ? { ...S.confirm } : null;
  if (asked) (yes ? UI.acts.confirmYes : UI.acts.confirmNo)();
  await p;
  return asked;
}
async function privateMode(on) { mk.saved = { ...(mk.saved || {}), public_network: !on }; await live.refreshState(); }

// ── item 4: update checks run in a private deployment ──
test("4: in a private deployment the automatic check follows its switch and Check now works", async () => {
  await privateMode(true);
  mk.saved.auto_update_check = true; await live.refreshState();
  assert.deepEqual(prefs.updatesAllowed(), { automatic: true, manual: true, why: "" });
  let row = rowOf(await sheet("general"), "Check for updates automatically");
  assert.match(row, /In a private deployment too: it asks dl\.openhydra\.co\./);
  assert.doesNotMatch(row, /data-act="checkUpdate"[^>]*disabled/);
  assert.match(row, /aria-checked="true" data-act="prefToggle" data-arg="auto_update_check" aria-label="Check for updates automatically"\s*>/, "the switch works");
  // Check now asks the (stand-in) update server.
  let asked = 0; const keep = mk.updateDelay; mk.updateCheck = "none";
  Object.defineProperty(mk, "updateDelay", { configurable: true, get: () => { asked++; return 0; } });
  await UI.acts.checkUpdate();
  delete mk.updateDelay; mk.updateDelay = keep;
  assert.ok(asked > 0, "Check now contacts the update server");
  assert.match(rowOf(await sheet("general"), "Check for updates automatically"), /<div class="said" role="status">OpenHydra is up to date/);
  // Automatic checks off: still Check now, and the reason.
  await UI.acts.prefToggle("auto_update_check");
  assert.equal(mk.saved.auto_update_check, false);
  assert.deepEqual(prefs.updatesAllowed(), { automatic: false, manual: true, why: "Automatic checks are off. Use Check now to look for a new version." });
  row = rowOf(await sheet("general"), "Check for updates automatically");
  assert.match(row, /aria-checked="false"/);
  assert.doesNotMatch(row, /data-act="checkUpdate"[^>]*disabled/);
  assert.doesNotMatch(await sheet("about"), /data-act="checkUpdate"[^>]*disabled/, "About's button too");
  // A backend without `updates`: the page's own rule is the same.
  const u = st.state.updates; delete st.state.updates;
  assert.deepEqual({ ...prefs.updatesAllowed(), why: "" }, { automatic: false, manual: true, why: "" });
  st.state.updates = u;
  await UI.acts.prefToggle("auto_update_check");
  await privateMode(false); S.settingsOpen = false;
});

test("4: every place that said a private deployment contacts nothing now names the update check", async () => {
  await privateMode(true);
  const p = await sheet("privacy");
  const upd = privacyRow(p, "Update checks");
  assert.equal(upd[1], "dl.openhydra.co");
  assert.equal(upd[2], "To see if a new version exists: hourly when automatic checks are on (Settings › General), and when you press Check now. In a private deployment too: this is a connection outside it, to dl.openhydra.co. Turn off automatic checks to stop it; Check now then asks only when you press it.");
  assert.match(upd[3], /aria-checked="true" data-act="prefToggle" data-arg="auto_update_check" aria-label="Automatic update checks"\s*>/, "active, and can be switched off");
  // Nothing else that is blocked in a private deployment is unblocked.
  assert.match(privacyRow(p, "Model file check")[2], /^Never in a private deployment\.$/);
  assert.match(privacyRow(p, "Model logos")[2], /Never fetched in a private deployment/);
  assert.match(privacyRow(p, "City-level locations")[2], /Never fetched in a private deployment/);
  assert.match(privacyRow(p, "Signed lists: OpenHydra's own computers, and model word-lists")[2], /never in a private deployment/);
  // Settings › Network.
  const n = await sheet("network");
  const pubRow = rowOf(n, "Use OpenHydra's public network");
  assert.match(pubRow, /Off is for a private deployment: only your own bootstrap servers and computers on your local network, no OpenHydra relays, and no downloads from Hugging Face unless you allow them\. Update checks still go to dl\.openhydra\.co unless automatic checks are off\./);
  assert.doesNotMatch(n, /no update checks|update checks or downloads/);
  assert.match(pubRow, /This computer is off OpenHydra's public network: it reaches only your own bootstrap servers and, if local discovery is on, computers on your local network\. No OpenHydra relays or downloads\. Update checks still go to dl\.openhydra\.co unless you turn off automatic checks \(Settings › General\)\./);
  S.adv = true;
  assert.match(rowOf(await sheet("network"), "Network key"), /While a key is used, QUIC and local discovery are off and the network never contacts OpenHydra's servers\. Update checks still go to dl\.openhydra\.co unless automatic checks are off\./);
  S.adv = false;
  // The Home screen's line.
  S.screen = "home"; S.settingsOpen = false;
  const home = plain(str(UI.screens.home()));
  assert.match(home, /Your questions stay inside your private deployment\./);
  assert.doesNotMatch(home, /Everything stays inside/);
  // The question before leaving the public network.
  await privateMode(false);
  const asked = await withConfirm(() => UI.acts.prefToggle("public_network"), false);
  assert.equal(asked.title, "Leave OpenHydra's public network?");
  assert.match(asked.body, /No OpenHydra relays or downloads\. Update checks still go to dl\.openhydra\.co unless you turn off automatic checks \(Settings › General\)\./);
  assert.equal(mk.saved.public_network, true, "No: nothing changed");
});

test("4: no screen says a private deployment contacts nothing outside itself", () => {
  const dir = new URL("../ui/app/", import.meta.url);
  const files = readdirSync(dir).filter((f) => f.endsWith(".js")).map((f) => [f, readFileSync(new URL(f, dir), "utf8")]);
  files.push(["bridge.js", readFileSync(new URL("../ui/bridge.js", import.meta.url), "utf8")]);
  for (const [f, src] of files) {
    assert.doesNotMatch(src, /contacts nothing outside itself|doesn't look for updates|Everything stays inside your private deployment/, f);
  }
});

// ── item 5: payment channels in a private deployment ──
test("5: the privacy table lists payment channels: active only when on, with the endpoint's host, in both modes", async () => {
  mk.channels = { enabled: false, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
  await C.load();
  for (const priv of [false, true]) {
    await privateMode(priv);
    let r = privacyRow(await sheet("privacy"), "Payment channels");
    assert.equal(r[1], "api.devnet.solana.com");
    assert.equal(r[2], "Only while payment channels are on (Wallet › Payment channels). Off now: nothing is sent.");
    assert.match(r[3], /<span class="pill[^"]*">Off<\/span>/);
    assert.match(r[3], /data-act="modal" data-arg="chset"/, "the way to its settings");
    mk.channels = { ...mk.channels, enabled: true, wallet: "/k.json", rpc: "https://rpc.example.org:8899/path" };
    await C.load();
    r = privacyRow(await sheet("privacy"), "Payment channels");
    assert.equal(r[1], "rpc.example.org:8899", "the host the user configured");
    assert.equal(r[2], "To pay for priced answers and be paid for yours: the app, the local API and sharing read the Solana network and send channel transactions through this address. It learns this computer's wallet address and its channels, never your questions." + (priv ? " This connection goes outside your private deployment." : ""));
    assert.match(r[3], /<span class="pill ok">On<\/span>/);
    mk.channels = { ...mk.channels, enabled: false, rpc: "https://api.devnet.solana.com" };
    await C.load();
  }
  await privateMode(false); S.settingsOpen = false;
});

test("5: switching channels on in a private deployment warns once, naming the host; No saves nothing", async () => {
  mk.channels = { enabled: false, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
  await C.load();
  await privateMode(true);
  const open = () => { S.modal = { name: "chset" }; UI.modals.chset(); S.chForm.wallet = "/Users/me/.config/solana/id.json"; };
  open();
  let asked = await withConfirm(() => UI.acts.chSave(), false);
  assert.equal(asked.title, "Payment channels connect outside your private deployment");
  assert.equal(asked.body, "While payment channels are on, this computer connects to api.devnet.solana.com to read the Solana network and send channel transactions. That connection goes outside your private deployment.");
  assert.equal(asked.yes, "Switch on");
  assert.equal(mk.channels.enabled, false, "No: nothing saved");
  asked = await withConfirm(() => UI.acts.chSave(), true);
  assert.ok(asked);
  assert.equal(mk.channels.enabled, true, "Yes: saved");
  await C.load();
  // Saved again with the same host: no second question.
  open();
  asked = await withConfirm(() => UI.acts.chSave(), true);
  assert.equal(asked, null);
  // Another host: asked again, naming it.
  open(); S.chForm.rpc = "https://my-rpc.example.net";
  asked = await withConfirm(() => UI.acts.chSave(), true);
  assert.match(asked.body, /connects to my-rpc\.example\.net to read/);
  await C.load();
  // On the public network: no question.
  await privateMode(false);
  mk.channels.enabled = false; await C.load();
  open();
  asked = await withConfirm(() => UI.acts.chSave(), true);
  assert.equal(asked, null);
  assert.equal(mk.channels.enabled, true);
  await C.load();
  // Leaving the public network while channels are on: the one question says so too.
  asked = await withConfirm(() => UI.acts.prefToggle("public_network"), false);
  assert.equal(asked.title, "Leave OpenHydra's public network?");
  assert.match(asked.body, /Payment channels stay on: they still connect to my-rpc\.example\.net, outside your private deployment\.$/);
  mk.channels.enabled = false; await C.load();
  asked = await withConfirm(() => UI.acts.prefToggle("public_network"), false);
  assert.doesNotMatch(asked.body, /Payment channels/);
  S.modal = null;
});
