// The owner's requests of 20 Dec 2026: the sidebar group "Network & Usage" (was "Account"); Home's
// heading and the line under it; in Models › Discover, the author's logo beside each model, a
// "Details" button (was "Open") that stays in every state of a row, and "Custom licence" (was "its
// own licence"); the status bar's "N models" opens Models › Shared now. Against the stand-in backend.
// Run with `node --test desktop/ui-tests/app-1220-requests.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const dc = await import("../ui/app/s-discover.js");
const logos = await import("../ui/app/logos.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
live.boot.system = await call("system_info");
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const src = (f) => readFileSync(new URL("../ui/app/" + f, import.meta.url), "utf8");
const GGUF = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", CHECK = "Qwen/Qwen2.5-0.5B-Instruct-GGUF", NOT_PF = "Qwen/Qwen2.5-3B-Instruct-GGUF";

async function reset() {
  for (const k of ["dcChecked", "dcGated", "dcHfModel", "dcHf", "dcPf", "dcFiles", "dcCheck", "dcMagnet", "dcFile", "dcAdd", "discoverTool", "dcHold", "dcSetup", "dcDownload", "dcDownloads", "dcPfOnly"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.saved = undefined; mk.provider = false;
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.screen = "models"; S.modelTab = "discover"; S.os = "mac";
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy();
}
const page = () => plain(str(UI.screens.models()));
async function quiet() { for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2); await wait(5); }
async function search(q = "qwen2.5") { S.dc.q = q; UI.acts.dcSearch(); await quiet(); }
const row = (repo) => page().split("<tr>").find((r) => r.includes(`data-arg="${repo}"`)) || "";
const details = (repo) => new RegExp(`<button class="btn sm out" data-act="dcOpen" data-arg="${repo.replace(/[./]/g, (c) => "\\" + c)}" aria-label="Details of [^"]+">Details</button>`);
const emit = (repo, version, total = 1000) => (o) => mk.dcEmit({ repo, version, total, done: null, speed: null, eta: null, via: "", from_swarm: 0, from_hf: 0, had: 0, hf_why: null, why: "", ...o });

// ── A ──
test("the sidebar group of Wallet and usage and Network is called Network & Usage", () => {
  S.screen = "home";
  const side = str(UI.parts.side());
  assert.match(side, /<div class="sgrp">Network &amp; Usage<\/div>\s*(?:<div class="nvrow">)?<button class="nv" data-act="go" data-arg="wallet"/);
  assert.doesNotMatch(side, />Account</);
  // The status bar's own sentence is unchanged.
  assert.match(src("shell.js"), /: "No account\. Free to use\."\}<\/button>/);
});

// ── B ──
test("Home's heading and the line under it; each phrase held together with no-break spaces", () => {
  S.screen = "home"; S.homeCode = false; S.mode = "chat";
  const p = str(UI.screens.home());
  assert.match(p, /<h2>AI\u00a0by\u00a0the\u00a0people, for\u00a0the\u00a0people\.<\/h2>/);
  assert.match(p, /<p class="lede">Peer-to-peer models\. Free to use, no account\.<\/p>/);
  assert.doesNotMatch(p, /of\u00a0the\u00a0people|No account\. Free to use\./);
  // The Code, Image, Audio and Video views share the one heading.
  for (const m of ["image", "audio", "video"]) { S.mode = m; assert.match(str(UI.screens.home()), /<h2>AI\u00a0by\u00a0the\u00a0people, for\u00a0the\u00a0people\.<\/h2>/, m); }
  S.mode = "chat"; S.homeCode = true;
  assert.match(str(UI.screens.home()), /<p class="lede">Peer-to-peer models\. Free to use, no account\.<\/p>/);
  S.homeCode = false;
  assert.doesNotMatch(src("s-home.js"), /of\\u00a0the|No account\. Free to use\./);
});

// ── C2 ──
test("a Discover row keeps its Details button before, during and after a Check, on every answer", async () => {
  await reset(); mk.dcDelay = 30; await search(); mk.dcDelay = 0;
  // Before: Pirate Face's search didn't list it, so its column has Check.
  assert.match(row(CHECK), /data-act="dcCheck"/); assert.match(row(CHECK), details(CHECK));
  // During.
  mk.dcDelay = 40; const p = UI.acts.dcCheck(CHECK);
  assert.match(row(CHECK), /Checking…/); assert.match(row(CHECK), details(CHECK));
  await p; mk.dcDelay = 0;
  // After: on Pirate Face (its column's button opens the same dialog), and Details stays.
  assert.match(row(CHECK), /class="dcmag" data-act="dcOpen"/); assert.match(row(CHECK), details(CHECK));
  // Listed by the search itself, not on Pirate Face, and a Check that couldn't ask.
  assert.match(row(GGUF), /class="dcmag"/); assert.match(row(GGUF), details(GGUF));
  await UI.acts.dcCheck(NOT_PF); assert.match(row(NOT_PF), /Not on Pirate Face/); assert.match(row(NOT_PF), details(NOT_PF));
  await reset(); await search(); mk.dcCheck = { [CHECK]: "unreachable" };
  await UI.acts.dcCheck(CHECK); assert.match(row(CHECK), /Couldn't ask/); assert.match(row(CHECK), details(CHECK));
  // Details does what Open did: the model's download dialog.
  UI.acts.dcOpen(CHECK); assert.equal(S.modal?.name, "discover"); assert.equal(S.modal.arg, CHECK); S.modal = null;
  // The controls of the last cell sit in one centred row.
  assert.match(row(GGUF), /<td class="act"><div class="dcacts">/);
  assert.match(src("../app/s-models.css"), /\.dcacts\{display:flex;align-items:center;justify-content:flex-end;gap:4px\}/);
});

test("Details stays while downloading and once downloaded, with Pirate Face on and off", async () => {
  for (const pfOff of [false, true]) {
    await reset(); mk.discoverTool = "ready"; mk.dcHold = true;
    if (pfOff) { mk.saved = { discover_pf: false }; await live.refreshState(); }
    await search();
    UI.acts.dcOpen(GGUF); await wait(15); await UI.acts.dcDownload();
    const ev = emit(GGUF, "Q4_K_M");
    ev({ state: "running", done: 300, via: "hf" }); S.modal = null;
    assert.match(row(GGUF), details(GGUF), "downloading");
    if (pfOff) assert.match(row(GGUF), /<span class="sm sub">Downloading<\/span>/);
    ev({ state: "done", done: 1000, from_hf: 1, hf_why: "not_in_torrent" }); S.modal = null;
    assert.match(row(GGUF), details(GGUF), "downloaded");
    if (pfOff) assert.match(row(GGUF), /<span class="sm sub">Downloaded<\/span>/);
    assert.doesNotMatch(row(GGUF), />Open<\/button>/);
  }
});

// ── C3 ──
test("a licence Hugging Face calls \"other\" reads Custom licence, in the row and the dialog", async () => {
  await reset(); await search();
  assert.match(row(NOT_PF), /<span class="org">Qwen · Custom licence<\/span>/);
  UI.acts.dcOpen(NOT_PF); await wait(15);
  const o = UI.modals.discover(S.modal.arg);
  assert.match(plain(str(html`${o.t}${o.b}`)), /Qwen · Custom licence/);
  assert.doesNotMatch(page() + src("s-discover.js"), /its own licence/);
  S.modal = null;
});

// ── C1 ──
test("each Discover row has its author's mark, asked through the logo cache with the repository as its link", async () => {
  await reset(); await search();
  assert.match(row(GGUF), /<td><div class="dcm"><span class="mlogo c-qwen sm" data-m="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF" data-link="hf:Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF@main" data-origin="discover">Qw<\/span><div class="dcmt"><span class="mname">Qwen2\.5-1\.5B-Instruct-GGUF<\/span>/);
  // The stand-in answers as the backend: an organisation with a picture, and one shown as two letters.
  const ML = "mlx-community/Qwen2.5-0.5B-Instruct-4bit";
  const asks = [{ name: GGUF, source: `hf:${GGUF}@main`, origin: "discover" }, { name: ML, source: `hf:${ML}@main`, origin: "discover" }];
  mk.logoAsks = [];
  await logos.loadLogosNow(null, asks);
  // The backend hears the link only, never the page's own "discover".
  assert.deepEqual(mk.logoAsks.at(-1), [{ name: GGUF, source: `hf:${GGUF}@main` }, { name: ML, source: `hf:${ML}@main` }]);
  const q = logos.logoFor(GGUF, `hf:${GGUF}@main`, "discover"), m = logos.logoFor(ML, `hf:${ML}@main`, "discover");
  assert.equal(q.org, "Qwen"); assert.equal(q.basis, "source"); assert.match(q.logo, /^data:image\/png;base64,/);
  assert.equal(m.org, "mlx-community"); assert.equal(m.basis, "initials");
  // The tooltip names the organisation as Hugging Face lists it, not "as its peer states".
  assert.equal(logos.logoTitle(q, `hf:${GGUF}@main`, "discover"), "Qwen on Hugging Face");
  assert.equal(logos.logoTitle(m, `hf:${ML}@main`, "discover"), "mlx-community on Hugging Face");
  // A name Discover can't vouch for gets the family's mark only: nothing is asked.
  mk.dcHostile = true; await search(); delete mk.dcHostile;
  assert.doesNotMatch(page(), /data-m="&lt;img|data-link="hf:&lt;img/);
  // Settings › Privacy says Discover's logos come from the repository's organisation.
  assert.match(src("s-prefs.js"), /in Models › Discover, from the organisation each listed repository is under\./);
});

// ── D ──
test("the status bar's model count is a button that opens Models › Shared now", async () => {
  await live.refreshStatus();
  S.screen = "home"; S.modelTab = "discover";
  const bar = str(UI.parts.sbar());
  const m = /<button data-act="go" data-arg="models\|modelTab=explore" title="Open Models › Shared now">(\d+) models?<\/button>/.exec(bar);
  assert.ok(m, "a real button");
  UI.acts.go("models|modelTab=explore");
  assert.equal(S.screen, "models"); assert.equal(S.modelTab, "explore");
});
