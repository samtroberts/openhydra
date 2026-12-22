// The fixes after the Windows and Linux runs of Discover (17 Dec 2026), the page's part: contract
// docs/plans-2026-12-11/discover-contract.md, stage 3a, items 1, 2, 3, 7 and 10; findings in
// docs/live-test-2026-12-11-run3/discover11-W11.md and -L11.md. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-discover-fixes-1217.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const dc = await import("../ui/app/s-discover.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const MAC = await call("system_info");
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const GGUF = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", MLX = "mlx-community/Qwen2.5-0.5B-Instruct-4bit", ST = "Qwen/Qwen2.5-0.5B-Instruct";
const NAME = `hf.co/${GGUF}:Q4_K_M`;

async function reset({ os = "mac", system = MAC } = {}) {
  for (const k of ["dcChecked", "dcGated", "dcHfModel", "dcVision", "dcCancelLate", "dcSetupMs", "dcHf", "dcPf", "dcFiles", "dcCheck", "dcMagnet", "dcFile", "dcAdd", "discoverTool", "discoverAsks", "dcHold", "dcSetup", "dcDownload", "dcDownloads", "extraOllama", "runningEngines", "installedEngines", "deletedModels", "pullFails", "otherModels"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.saved = undefined; mk.provider = false;
  mk.sharePolicy = { version: 3, mode: "list", models: [], default_scope: "private" };
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.sf = null; S.screen = "models"; S.modelTab = "discover"; S.os = os; live.boot.system = system;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy();
}
const page = () => plain(str(UI.screens.models()));
async function quiet() { for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2); await wait(5); }
async function search(q = "qwen2.5") { S.dc.q = q; UI.acts.dcSearch(); await quiet(); }
const sheet = () => { const o = UI.modals[S.modal.name](S.modal.arg); return plain(str(html`${o.t}|${o.b}|${o.f}`)); };
async function openModel(repo) { UI.acts.dcOpen(repo); await wait(15); return sheet(); }
const row = (name) => page().split("<tr>").find((r) => r.includes(`<span class="mname">${name}</span>`)) || "";
async function until(f, what) { for (let i = 0; i < 1600; i++) { if (f()) return; await wait(5); } assert.fail(what); }
const LINUX = { os: "linux", arch: "x86_64", cpu: "AMD", ram_bytes: 64 * 2 ** 30, gpus: [] };

// ── 1. the sources survive ──
test("1: the Share screen's saves keep every model's source and carry every other field", async () => {
  await reset();
  const T = "tinyllama:latest";
  mk.sharePolicy = { version: 3, mode: "list", models: [T], scopes: { [T]: "private" }, default_scope: "private", global_consent: {}, default_global_consent: null, allow_remote_publish: false, swarms: {}, teams: { [T]: ["research"] }, uncensored_consent: {}, sources: { [NAME]: `hf-ollama:${GGUF}@Q4_K_M`, [T]: "hf:unsloth/g@main" } };
  const sources = structuredClone(mk.sharePolicy.sources);
  await live.refreshPolicy();
  mk.policyCalls = [];
  await UI.acts.shareToggle(T); await wait(10);
  assert.equal(mk.policyCalls.length, 1);
  assert.deepEqual(mk.sharePolicy.models, []);
  assert.deepEqual(mk.sharePolicy.sources, sources);
  // Every other field the file always has is sent (the backend's list: main.rs › page_policy).
  for (const k of ["version", "mode", "models", "scopes", "default_scope", "global_consent", "default_global_consent", "allow_remote_publish"]) assert.ok(k in mk.policyCalls[0].policy, k);
  assert.equal(mk.sharePolicy.allow_remote_publish, false);
  // One that limits a model goes on with it: teams, groups, the agreement about an uncensored one.
  const X = "llama3.2:1b";
  mk.sharePolicy = { ...mk.sharePolicy, models: [T, X], scopes: { [T]: "private", [X]: "private" }, teams: { [T]: ["research"] }, swarms: { [T]: ["ab".repeat(32)] }, uncensored_consent: { gone: 5 } };
  await live.refreshPolicy(); await UI.acts.shareToggle(X); await wait(10);
  assert.deepEqual([mk.sharePolicy.models, mk.sharePolicy.teams, mk.sharePolicy.swarms, mk.sharePolicy.uncensored_consent, mk.sharePolicy.sources], [[T], { [T]: ["research"] }, { [T]: ["ab".repeat(32)] }, { gone: 5 }, sources]);
  // A reset keeps them too.
  await call("reset_share_policy");
  assert.deepEqual(mk.sharePolicy.sources, sources);
});

// ── 2. a model comes with an engine only when asked for ──
async function install(id) {
  mk.installedEngines = []; mk.runningEngines = [];
  await live.refreshEngines();
  UI.acts.engineInstall(id); await wait(10);
}
test("2: installing Ollama offers a model with its name and size, off; nothing is downloaded unasked", async () => {
  await reset(); await install("ollama");
  let s = sheet();
  assert.match(s, /<b>Also download a first model<\/b>/);
  assert.match(s, /qwen2\.5:7b, 4\.7 GB, from Ollama's library\. Or choose one later in Models › Discover\./);
  assert.match(s, /role="switch" aria-checked="false" data-act="engineFirstModel"/);
  assert.match(s, /<span class="pill [^"]*"[^>]*>(Runs well|Tight fit|Too large)<\/span>/, "and whether it fits here");
  mk.callLog = [];
  UI.acts.engineInstallGo(); await wait(5);
  assert.deepEqual(JSON.parse(mk.callLog.find((c) => c[0] === "install_engine")[1]), { engine: "ollama", accel: null, variant: null, withModel: false });
  await until(() => S.inst.stage === "done", "installed");
  await live.refreshEngines(); s = sheet();
  assert.doesNotMatch(s, /pulling|qwen2\.5:7b/);
  // What the person sees next: an engine with no model, and where to get one.
  assert.match(s, /<b>Done\.<\/b> Ollama is installed and running\. It has no model yet: find one in Models › Discover, then add it to Ollama there\./);
  assert.match(s, /data-act="go" data-arg="models\|modelTab=discover">Find a model<\/button>/);
  assert.doesNotMatch(s, /Go to Share models/);
});
test("2: the model is downloaded when chosen, and a failed download doesn't undo the install", async () => {
  await reset(); await install("ollama");
  UI.acts.engineFirstModel();
  assert.match(sheet(), /aria-checked="true" data-act="engineFirstModel"/);
  mk.callLog = [];
  UI.acts.engineInstallGo(); await wait(5);
  assert.equal(JSON.parse(mk.callLog.find((c) => c[0] === "install_engine")[1]).withModel, true);
  await until(() => S.inst.stage === "done", "installed");
  await live.refreshEngines();
  assert.match(sheet(), /Ollama is installed and running, with qwen2\.5:7b\. Models it serves appear in Share models/);
  await reset(); await install("ollama"); mk.pullFails = "the download stopped before it had finished";
  UI.acts.engineFirstModel(); UI.acts.engineInstallGo();
  await until(() => S.inst.stage === "done", "installed all the same");
  await live.refreshEngines();
  assert.match(sheet(), /Ollama is installed and running\. qwen2\.5:7b wasn't downloaded: the download stopped before it had finished\. It has no model yet: find one/);
  // Off again for the next install, whatever was chosen before.
  await reset(); await install("ollama");
  assert.match(sheet(), /aria-checked="false" data-act="engineFirstModel"/);
  // Other engines offer none.
  await reset(); await install("llama.cpp");
  assert.doesNotMatch(sheet(), /first model/);
});
test("2: an engine that runs without a model says so wherever a model was expected", async () => {
  await reset();
  mk.deletedModels = ["tinyllama:latest", "llama3.2:1b"]; await live.refreshEngines();
  S.screen = "engines";
  assert.match(plain(str(UI.screens.engines())), /<span>0 models<\/span>.*data-act="go" data-arg="models\|modelTab=discover">Find a model<\/button>/s);
  S.screen = "share"; S.shareTab = "models";
  let p = plain(str(UI.screens.share()));
  assert.match(p, /<b>No model yet<\/b><p>Ollama is running but has no model\. Find one in Models › Discover\./);
  assert.doesNotMatch(p, /No engine is answering/);
  S.toasts = []; await UI.acts.shareAdd(NAME); await wait(5);
  assert.match(JSON.stringify(S.toasts), /Ollama is running but has no model\. Find one in Models › Discover\./);
  // In a private deployment Discover is closed: its words aren't offered.
  await call("save_settings", { settings: { ...(await call("get_state")).settings, public_network: false } });
  await live.refreshState();
  p = plain(str(UI.screens.share()));
  assert.match(p, /Ollama is running but has no model\. Download one with it, for example <span class="mono">ollama pull qwen2\.5:7b<\/span>/);
  assert.doesNotMatch(p, /Discover/);
  // No engine at all: as before.
  mk.runningEngines = []; await live.refreshEngines();
  assert.match(plain(str(UI.screens.share())), /<b>No engine is answering<\/b>/);
});

test("8: the commands an install ends with can be copied whole", async () => {
  await reset();
  const run = "docker run -d --gpus all -v ~/.cache/huggingface:/root/.cache/huggingface:ro vllm/vllm-openai:latest <hf-model>";
  S.inst = { id: "vllm", stage: "done", msg: `vLLM installed. 2. Start it: \`${run}\`. On a T4 GPU add \`--dtype half\` at the end.`, log: [] };
  S.modal = { name: "engineinstall", arg: "vllm" };
  const s = str(html`${UI.modals.engineinstall("vllm").b}`), esc = run.replace("<", "&lt;").replace(">", "&gt;");
  assert.ok(s.includes(`data-act="copy" data-arg="${esc}"`), s);
  assert.match(s, /<\/button><\/div>On a T4 GPU add <span class="mono">--dtype half<\/span> at the end\. Models it serves appear/);
  assert.doesNotMatch(s, /`/);
});

// ── 3. Windows' question ──
test("3: before the first swarm download on Windows, one line says what Python is", async () => {
  // The first sentence in view, the other two behind its More (20 Dec 2026).
  const LINE = /Windows may ask whether Python can use your network\. <button class="lnk setmore" id="mb-discover-python-note"[\s\S]*?<div class="setfull" id="more-discover-python-note" hidden>That is Pirate Face's download tool\. The download works whichever you choose\./;
  await reset({ os: "win", system: { ...LINUX, os: "windows" } }); mk.discoverTool = "needs_setup"; mk.discoverAsks = true;
  // 18 Dec 2026: a version the tool gets from Hugging Face all the same doesn't join the swarm.
  assert.doesNotMatch(await openModel(GGUF), LINE);
  assert.match(await openModel(ST), LINE);
  await UI.acts.dcDownload();
  assert.match(sheet(), LINE, "also in the set-up step, which goes on to the download by itself");
  // Sharing off: the file comes plainly from Hugging Face and Windows doesn't ask.
  UI.acts.dcBack(); await UI.acts.dcShareFlip();
  assert.doesNotMatch(sheet(), LINE);
  await UI.acts.dcShareFlip();
  // Not on Pirate Face; asked before; not Windows (the backend says so).
  assert.doesNotMatch(await openModel("Qwen/Qwen2.5-3B-Instruct"), LINE);
  mk.discoverAsks = false;
  assert.doesNotMatch(await openModel(ST), LINE);
  mk.discoverAsks = true; delete mk.discoverTool;
  assert.doesNotMatch(await openModel(ST), LINE, "no download here at all");
});

// ── 7. MLX ──
test("7: an MLX model needs an Apple silicon Mac, in the list, the filter and the dialog", async () => {
  for (const [os, system] of [["linux", LINUX], ["win", { ...LINUX, os: "windows" }], ["mac", { os: "macos", arch: "x86_64", cpu: "Intel", ram_bytes: 64 * 2 ** 30, gpus: [] }], ["linux", null]]) {
    await reset({ os, system }); await search();
    const r = row("Qwen2.5-0.5B-Instruct-4bit");
    assert.match(r, /<span class="pill "[^>]*>Needs an Apple silicon Mac<\/span>/, os);
    assert.doesNotMatch(r, /Runs well/);
    assert.equal([...page().matchAll(/<tr><td>(?:(?!<\/td>).)*?<span class="mname">([^<]*)/g)].at(-1)[1], "Qwen2.5-0.5B-Instruct-4bit", "last in Best for this device");
    S.dc.fits = true;
    assert.equal(row("Qwen2.5-0.5B-Instruct-4bit"), "", "not among those that fit");
    // Safetensors as before, but on Windows, where no engine runs it (18 Dec 2026).
    if (system) assert.equal(row("Qwen2.5-0.5B-Instruct") !== "", os !== "win", os);
    const s = await openModel(MLX);
    assert.match(s, /<b>No<\/b><span>on this device<\/span>/);
    assert.match(s, /This is an MLX model\. It needs an Apple silicon Mac, so it won't run on this device\./);
    assert.doesNotMatch(s, /Runs well/);
    assert.match(s, /<button class="btn out" data-act="dcTorrent"/, "not offered as the thing to do");
  }
  await reset(); await search();
  assert.match(row("Qwen2.5-0.5B-Instruct-4bit"), /Runs well/);
  assert.match(await openModel(MLX), /<b>Runs well<\/b><span>on this device<\/span>/);
  // The kind of Mac isn't known yet: nothing is claimed either way.
  await reset({ system: null }); await search();
  assert.match(row("Qwen2.5-0.5B-Instruct-4bit"), /<td><span class="dim">—<\/span><\/td><td>MLX/);
});

// ── 10. words ──
test("10: the set-up's sizes are each system's own", async () => {
  for (const [os, want] of [["mac", "It downloads about 50 MB and keeps about 120 MB on this device, in OpenHydra's own folder."], ["linux", "It downloads about 65 MB and keeps about 155 MB on this device, in OpenHydra's own folder."], ["win", "It downloads about 50 MB and keeps about 140 MB on this device, in OpenHydra's own folder."]]) {
    await reset({ os }); mk.discoverTool = "needs_setup";
    await openModel(GGUF); await UI.acts.dcDownload();
    assert.ok(sheet().includes(want), `${os}: ${sheet()}`);
  }
});
test("10: a file chosen by hand takes the place of an earlier download's result", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true;
  await openModel(GGUF); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "done", done: 1, total: 1, from_swarm: 0, from_hf: 1, had: 0, hf_why: "not_in_torrent", why: "" });
  (mk.dcChecked ||= new Set()).add(GGUF.toLowerCase() + "\u0000Q4_K_M");
  assert.match(sheet(), /Came from Hugging Face, not from the swarm/);
  // Closing the file dialog without choosing changes nothing.
  UI.acts.dcBack(); mk.dcFile = "cancelled"; await UI.acts.dcPick();
  UI.acts.dcOpen(GGUF); await wait(10);
  assert.match(sheet(), /Came from Hugging Face, not from the swarm/);
  UI.acts.dcBack(); delete mk.dcFile; await UI.acts.dcPick();
  let s = sheet();
  assert.match(s, /<b>Checked<\/b><br>The file you chose matches/);
  assert.doesNotMatch(s, /Came from|Hugging Face cache/);
  // Opened again, also with the download still in the app's list of this run's: not back.
  UI.acts.dcOpen(GGUF); await wait(10); s = sheet();
  assert.match(s, /Ready to use/); assert.doesNotMatch(s, /Came from/);
  // A file that was refused: the download's result is gone too, as the app no longer holds it checked.
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true;
  await openModel(GGUF); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "done", done: 1, total: 1, from_swarm: 0, from_hf: 1, had: 0, hf_why: null, why: "" });
  UI.acts.dcBack(); mk.dcFile = "mismatch"; await UI.acts.dcPick();
  assert.match(sheet(), /<b>Not accepted<\/b>/);
  UI.acts.dcOpen(GGUF); await wait(10);
  assert.match(sheet(), /Download with Pirate Face/);
});
test("10: choosing a file leaves a download that is still running alone", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true;
  await openModel(GGUF); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "running", done: 5, total: 10, via: "hf", from_swarm: 0, from_hf: 0, had: 0, hf_why: null, why: "" });
  S.dd.step = "ask"; mk.dcFile = "failed"; await UI.acts.dcPick();
  UI.acts.dcOpen(GGUF); await wait(10);
  assert.match(sheet(), /^Downloading\|/);
});
test("10: Share… says why it is greyed out", async () => {
  await reset();
  await openModel(GGUF); await UI.acts.dcPick();
  assert.match(sheet(), /It isn't shared until you choose to\. Add it to Ollama first\.<\/small><\/div><button class="btn sm out" data-act="dcShare"[^>]* disabled title="Add it to Ollama first">Share…<\/button>/);
  await UI.acts.dcAdd();
  assert.match(sheet(), /It isn't shared until you choose to\.<\/small><\/div><button class="btn sm out" data-act="dcShare"(?![^>]*disabled)[^>]*>Share…<\/button>/);
  await openModel(ST); await UI.acts.dcPick();
  assert.match(sheet(), /It isn't shared until you choose to\. Load it in an engine first; then it is in Share models\.<\/small>.*data-act="dcShare"[^>]* disabled title="Load it in an engine first">/);
});
test("10: switching a source on searches for the words in the box", async () => {
  await reset(); await search("coder");
  await UI.acts.dcSource("pf"); await UI.acts.dcSource("hf"); await quiet();
  mk.dcLog = [];
  await UI.acts.dcSource("pf"); await quiet();
  assert.deepEqual(mk.dcLog.filter((x) => /search/.test(x[0])), [["discover_search_pf", { query: "coder" }]]);
  assert.match(page(), /Qwen2\.5-Coder-1\.5B-Instruct-GGUF/);
  // Nothing, or too little, in the box: nothing is sent.
  for (const q of ["", "a"]) {
    await reset(); await UI.acts.dcSource("hf"); S.dc.q = q; mk.dcLog = [];
    await UI.acts.dcSource("hf"); await quiet();
    assert.deepEqual(mk.dcLog, []);
  }
});
test("10: the torrent step says what to do when the file stays at 0%", async () => {
  await reset();
  await openModel(GGUF); await UI.acts.dcTorrent();
  assert.match(sheet(), /If it stays at 0%, your torrent app may be too old for this kind of torrent\. Update it, or use a current version of qBittorrent or Transmission\./);
});
