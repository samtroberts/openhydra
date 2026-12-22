// Items 3 and 9, and the owner's "Hugging Face alone", of the checks of 18 Dec 2026
// (docs/live-test-2026-12-18/TO-FIX.md, FIX-BRIEF.md), in Models › Discover: a model only Pirate
// Face's search found has no kind until Hugging Face says what it is (opening it asks), so no fit, no
// "works with Ollama", not under those filters, no engine; a model Hugging Face lists opens and
// downloads in the app with Pirate Face switched off, or without the version, and the dialog is then
// about Hugging Face only; a decision model is never "Ready to use"; a refused "Check again" isn't
// "Downloading". Against the stand-in, whose discover_model answers with `pipeline`, `decision`
// and `kind_known` as settled. Run with `node --test desktop/ui-tests/app-discover-live-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const dc = await import("../ui/app/s-discover.js");
const { call, listen } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const MAC = await call("system_info");
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const PF_ONLY = "adithya-balaji/FLUX.2-klein-4B-GGUF", GGUF = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", DEC = "t-tech/T-Decision-1-4B-GGUF";

async function reset() {
  for (const k of ["dcPipe", "dcUnchecked", "dcKept", "dcChecked", "dcGated", "dcHfModel", "dcVision", "dcHf", "dcPf", "dcFiles", "dcCheck", "dcMagnet", "dcFile", "dcAdd", "discoverTool", "dcHold", "dcSetup", "dcDownload", "dcDownloads", "dcPfOnly", "dcKind", "dcOldModel", "dcRows"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.saved = undefined; mk.provider = false;
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.screen = "models"; S.modelTab = "discover"; S.os = "mac"; live.boot.system = MAC;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy();
}
const page = () => plain(str(UI.screens.models()));
async function quiet() { for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2); await wait(5); }
async function search(q) { S.dc.q = q; UI.acts.dcSearch(); await quiet(); }
const sheet = () => { const o = UI.modals[S.modal.name](S.modal.arg); return plain(str(html`${o.t}|${o.b}|${o.f}`)); };
async function openModel(repo) { UI.acts.dcOpen(repo); await wait(15); return sheet(); }
const row = (repo) => page().split("<tr>").find((r) => r.includes(`data-arg="${repo}"`)) || "";

test("a model only Pirate Face found: no fit, not for Ollama, not under the filters, until Hugging Face says what it is (item 3)", async () => {
  await reset(); mk.dcPfOnly = true; mk.discoverTool = "ready";
  await search("flux");
  let r = row(PF_ONLY);
  assert.ok(r, "listed");
  assert.match(r, /Not known yet/);
  assert.doesNotMatch(r, /Runs well|Tight fit|Runs on |Image model/);
  S.dc.eng = ["ollama"]; assert.equal(row(PF_ONLY), "", "not under Works with Ollama");
  S.dc.eng = []; S.dc.fits = true; assert.equal(row(PF_ONLY), "", "not under Fits this device");
  S.dc.fits = false;
  // Opening it asks Hugging Face, which says it is an image model: the pill and dialog as for any other.
  const s = await openModel(PF_ONLY);
  assert.ok(mk.dcLog.some(([c, a]) => c === "discover_model" && a.repo === PF_ONLY));
  assert.match(s, /<b>Image model<\/b><span>as Hugging Face lists it<\/span>/);
  assert.match(s, /This is an image model\./);
  S.modal = null;
  r = row(PF_ONLY);
  assert.match(r, /<span class="pill" title="[^"]*">Image model<\/span>/);
  assert.doesNotMatch(r, /Runs on |Runs well/);
});

test("its answer didn't come (or an older backend): still nothing claimed, and no engine after a file is checked", async () => {
  for (const flag of ["dcKind", "dcOldModel"]) {
    await reset(); mk.dcPfOnly = true; mk[flag] = flag === "dcKind" ? false : true;
    await search("flux");
    let s = await openModel(PF_ONLY);
    assert.match(s, /<b>—<\/b><span>until Hugging Face says what it is<\/span>/, flag);
    assert.doesNotMatch(s, /Runs well|Image model/);
    await UI.acts.dcPick(); s = sheet();
    assert.match(s, /^Downloaded\|/, "not Ready to use");
    assert.match(s, /Not known what kind of model this is[\s\S]*Hugging Face hasn't said, so OpenHydra doesn't add it to an engine\./);
    assert.doesNotMatch(s, /dcAdd|dcLm|dcRun|dcShare/);
    assert.match(row(PF_ONLY), /Not known yet/);
  }
});

test("Pirate Face switched off: a model Hugging Face lists opens and downloads, about Hugging Face only (owner)", async () => {
  await reset(); mk.discoverTool = "ready"; mk.saved = { discover_pf: false }; await live.refreshState();
  await search("qwen2.5");
  const r = row(GGUF);
  assert.match(r, /<button class="btn sm out" data-act="dcOpen" data-arg="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF"[^>]*>Details<\/button>/);
  const s = await openModel(GGUF);
  assert.match(s, /^<span class="dcmag0">[\s\S]*?<\/span>Download\|/);
  assert.match(s, /data-act="dcDownload"/);
  assert.match(s, /It downloads from Hugging Face\./);
  assert.doesNotMatch(s, /Pirate Face|torrent|magnet|Share pieces|sharing it|None/i);
  await UI.acts.dcDownload();
  assert.ok(mk.dcLog.some(([c, a]) => c === "discover_download" && a.repo === GGUF), "downloaded in the app");
});

test("Pirate Face on, the model not on it: it opens from the list, and the version it lacks has no torrent buttons", async () => {
  await reset(); mk.discoverTool = "ready";
  await search("qwen2.5");
  // Qwen2.5-3B-Instruct-GGUF isn't on Pirate Face (its Check says so).
  const R3 = "Qwen/Qwen2.5-3B-Instruct-GGUF";
  await UI.acts.dcCheck(R3);
  assert.match(row(R3), /Not on Pirate Face/);
  assert.match(row(R3), /data-act="dcOpen" data-arg="Qwen\/Qwen2\.5-3B-Instruct-GGUF"[^>]*>Details</);
  // A model Pirate Face lists opens from its column too, and keeps its Details button (owner, 20 Dec 2026).
  assert.match(row(GGUF), /<button class="btn sm out" data-act="dcOpen" data-arg="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF"[^>]*>Details<\/button>/);
  const s = await openModel(R3);
  assert.match(s, /data-act="dcDownload"/);
  assert.doesNotMatch(s, /data-act="dcTorrent"|data-act="dcMagnet"|<b>None<\/b>|sharing this version/);
});

test("a decision model is downloaded and checked, never \"Ready to use\" (item 9)", async () => {
  await reset(); await search("decision");
  await openModel(DEC);
  await UI.acts.dcPick();
  const s = sheet();
  assert.match(s, /^Downloaded\|/);
  assert.doesNotMatch(s, /Ready to use/, "not in the title nor in what a screen reader hears");
});

test("a refused Check again isn't a download that didn't finish (item 9)", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcUnchecked = true;
  await search("qwen2.5");
  await openModel(GGUF);
  await UI.acts.dcDownload();
  for (let i = 0; i < 400 && !/Downloaded, not checked/.test(sheet()); i++) await wait(5);
  assert.match(sheet(), /^Not checked yet\|/);
  // Check again: Hugging Face says a file isn't the one it publishes (the backend removes it).
  mk.dcRecheckWhy = "tokenizer_config.json isn't the file Hugging Face publishes, so it was removed.";
  try { await UI.acts.dcRecheck(); for (let i = 0; i < 100 && !/^Not checked\|/.test(sheet()); i++) await wait(5); } finally { delete mk.dcRecheckWhy; }
  const s = sheet();
  assert.match(s, /^Not checked\|/);
  assert.match(s, /<b>It couldn't be used\.<\/b> tokenizer_config\.json isn't the file Hugging Face publishes, so it was removed\./);
  assert.doesNotMatch(s, /Downloading|didn't finish/);
  assert.match(s, /data-act="dcDownload"[^>]*>[\s\S]*Download<\/button>/);
});
