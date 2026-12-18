// Fixes after the adversarial review of 17 Dec 2026 (docs/review-pirateface-2026-12-17, findings A, B
// and D), the page's part: states the stand-in backend couldn't give before (a model behind a licence,
// one Hugging Face doesn't list, a download still ending after Cancel, a file gone since it was
// checked), what is said about who sees this computer, which models a text engine runs, and the
// keyboard. Against the preview's stand-in backend, which contacts nobody. Run with
// `node --test desktop/ui-tests/app-discover-review-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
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
const GGUF = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", ST = "Qwen/Qwen2.5-0.5B-Instruct", LLAMA = "meta-llama/Llama-3.2-1B-Instruct", FLUX = "unsloth/FLUX.2-klein-4B-GGUF";
const key = (repo, v) => repo.toLowerCase() + "\u0000" + v;

async function reset({ os = "mac", system = MAC } = {}) {
  for (const k of ["dcPipe", "dcUnchecked", "dcKept", "dcChecked", "dcGated", "dcHfModel", "dcVision", "dcCancelLate", "dcSetupMs", "dcHf", "dcPf", "dcFiles", "dcCheck", "dcMagnet", "dcFile", "dcAdd", "discoverTool", "discoverAsks", "dcHold", "dcSetup", "dcDownload", "dcDownloads", "extraOllama", "runningEngines", "installedEngines"]) delete mk[k];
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
const LINUX = { os: "linux", arch: "x86_64", cpu: "AMD", ram_bytes: 64 * 2 ** 30, gpus: [] };

// ── D1: behind a licence on Hugging Face ──
test("D1: a model behind a licence on Hugging Face is said to be that, never to have no files", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcGated = true; await search("llama");
  let s = await openModel(LLAMA);
  assert.doesNotMatch(s, /no GGUF, MLX or Safetensors files/);
  assert.match(s, /Its licence must be accepted on Hugging Face first\. OpenHydra doesn't use your Hugging Face account, so it can't download it here or check a file you download\./);
  assert.match(s, /<b>2\.5 GB<\/b><span>to download<\/span>/, "its version and size");
  assert.doesNotMatch(s, /data-act="dcDownload"|data-act="dcPick"/, "no download here, no file to choose: neither could be checked");
  assert.match(s, /data-act="dcTorrent"(?![^>]*disabled)[^>]*>/, "Pirate Face has it: the torrent app can get it");
  // Pirate Face wants its own licence accepted too: its note, with the way there.
  await reset(); mk.discoverTool = "ready"; mk.dcGated = "terms"; await search("llama");
  s = await openModel(LLAMA);
  assert.match(s, /Its licence must be accepted on Hugging Face first/);
  assert.match(s, /data-act="dcTorrent"[^>]* disabled/);
  assert.doesNotMatch(s, /data-act="dcDownload"/);
});

// ── A2/D7: what Hugging Face doesn't list ──
test("A2/D7: a model Hugging Face doesn't list: said before the download that it can't be checked or used", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHfModel = "not_listed"; await search();
  let s = await openModel(GGUF);
  assert.match(s, /Hugging Face doesn't list this model, so OpenHydra can't check a file of it or add it to an engine\. Your torrent app can still download it\./);
  assert.doesNotMatch(s, /data-act="dcDownload"|data-act="dcPick"/);
  assert.doesNotMatch(s, /list of this model's files couldn't be read/, "it was read: it isn't there");
  await UI.acts.dcTorrent(); s = sheet();
  assert.match(s, /Finish in your torrent app\|/);
  assert.match(s, /<b>OpenHydra can't check it<\/b><small>Hugging Face doesn't list this model/);
  assert.doesNotMatch(s, /data-act="dcPick"|Download it here instead/);
  // Its list couldn't be read, or it is switched off: no download here either, and why.
  await reset(); mk.discoverTool = "ready"; mk.dcHfModel = "unreachable"; await search();
  s = await openModel(GGUF);
  assert.match(s, /Hugging Face's list of this model's files couldn't be read, so OpenHydra can't download it here: it couldn't check what arrives\./);
  assert.doesNotMatch(s, /data-act="dcDownload"/);
  await reset(); mk.discoverTool = "ready"; mk.saved = { discover_hf: false }; await live.refreshState(); await search();
  s = await openModel(GGUF);
  assert.match(s, /Hugging Face is switched off in Discover\. OpenHydra downloads here only with its list, to check what arrives\./);
  assert.doesNotMatch(s, /data-act="dcDownload"/);
});

// ── A5/D3: who sees this computer ──
test("A5/D3: the address is said to be seen only where the app's download joins the swarm, with the tracker and the router", async () => {
  await reset(); mk.discoverTool = "ready"; await search();
  let s = await openModel(ST);
  assert.match(s, /While it downloads, pirateface\.co, the people sharing or downloading this model, and computers on BitTorrent's public network \(DHT\), which help find them, can see your IP address\. The tool asks your router to open a port for it\./);
  assert.match(s, /data-act="dcShareFlip"/);
  // Share pieces off: the app's download asks only Hugging Face.
  await UI.acts.dcShareFlip(); s = sheet();
  assert.match(s, /If you open it in your torrent app, pirateface\.co and the people sharing/);
  assert.doesNotMatch(s, /While it downloads, pirateface/);
  await UI.acts.dcShareFlip();
  // One file the tool gets from Hugging Face all the same: no swarm, no switch.
  s = await openModel(GGUF);
  assert.doesNotMatch(s, /While it downloads, pirateface|dcShareFlip/);
  // Settings › Privacy says the same.
  S.settingsOpen = true; S.prefTab = "privacy";
  const p = plain(str(UI.settingsSheet()));
  S.settingsOpen = false;
  assert.match(p, /Downloading models here<\/b><\/td><td class="mono sm">huggingface\.co, pirateface\.co, the people sharing the model, BitTorrent's public network \(DHT\)<\/td>[\s\S]*?it also joins BitTorrent's public network \(DHT\) to find the people sharing it: pirateface\.co, those people and computers on the DHT can see your IP address and which model it is, you send pieces, and the tool asks your router to open a port for it \(NAT-PMP; it can't be switched off\)\. Otherwise only Hugging Face is asked, and no DHT is used\./);
});

// ── D4: Cancel, then open it again at once ──
test("D4: cancelled, then opened again while the tool ends: back to the first step, never Downloading for ever", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search();
  await openModel(GGUF); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "running", done: 5, total: 10, via: "hf", from_swarm: 0, from_hf: 0, had: 0, hf_why: null, why: "" });
  await UI.acts.dcCancel();
  assert.equal(S.modal, null);
  // A page drawn anew, told by an older backend that it still runs.
  mk.dcDownloads = [{ repo: GGUF, version: "Q4_K_M", state: "running", done: 5, total: 10, via: "hf" }];
  let s = await openModel(GGUF);
  assert.match(s, /^Downloading\|/);
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "cancelled" });
  s = sheet();
  assert.doesNotMatch(s, /^Downloading\|/);
  assert.match(s, /data-act="dcDownload"/, "it can be downloaded again");
});

// ── D5: the keyboard and a screen reader ──
test("D5: every control has an id, each step names the one to focus, the state is announced, the dialog is modal", async () => {
  await reset(); mk.discoverTool = "needs_setup"; mk.dcHold = true; await search();
  const ids = () => { const s = sheet(); return [...s.matchAll(/<button[^>]*>/g)].map((m) => m[0]).filter((b) => !/data-act="(pfOpen|go)"/.test(b) && !/class="ib"/.test(b)).every((b) => /\sid="/.test(b)); };
  const focusOne = () => (sheet().match(/data-autofocus/g) || []).length;
  let s = await openModel(GGUF);
  assert.ok(ids(), "ask: every button has an id"); assert.equal(focusOne(), 1);
  assert.match(s, /<p class="dclive" role="status" aria-live="polite"><\/p>/);
  // A step change moves the focus to the new step's own first control.
  S._focus = false; await UI.acts.dcDownload(); s = sheet();
  assert.equal(S._focus, true); assert.ok(ids(), "setup"); assert.equal(focusOne(), 1);
  assert.match(s, /aria-live="polite">One-time setup</);
  await UI.acts.dcSetup(); await wait(20); s = sheet();
  assert.match(s, /^Downloading\|/); assert.ok(ids(), "run"); assert.equal(focusOne(), 1);
  assert.match(s, /aria-live="polite">Waiting its turn</);
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "running", done: 5, total: 10, via: "hf" });
  assert.match(sheet(), /aria-live="polite">Downloading</);
  // Progress alone changes nothing a screen reader hears, and doesn't move the focus.
  S._focus = false;
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "running", done: 7, total: 10, via: "hf" });
  sheet(); assert.equal(S._focus, false);
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "failed", why: "This computer's disk is full." });
  assert.match(sheet(), /aria-live="polite">The download didn't finish</);
  // The dialog is modal.
  const shell = plain(str(UI.parts.over()));
  assert.match(shell, /role="dialog" aria-modal="true"/);
});
test("D5: the versions are a radio group the arrow keys move through", async () => {
  await reset(); await search(); await openModel(GGUF);
  const radio = { matches: (sel) => sel === ".dcvers [role=radio]" };
  const press = (k) => UI.keys.some((f) => f({ key: k, target: radio }));
  assert.equal(S.dd.ver, "Q4_K_M");
  assert.ok(press("ArrowDown")); assert.equal(S.dd.ver, "Q5_K_M");
  assert.ok(press("ArrowDown")); assert.equal(S.dd.ver, "Q8_0");
  assert.ok(press("ArrowDown")); assert.equal(S.dd.ver, "Q4_K_M", "round");
  assert.ok(press("ArrowUp")); assert.equal(S.dd.ver, "Q8_0");
  assert.match(sheet(), /aria-checked="true" data-act="dcVer" data-arg="Q8_0" id="dcv-Q8_0" tabindex="0" data-autofocus/);
  assert.match(sheet(), /data-arg="Q4_K_M" id="dcv-Q4_K_M" tabindex="-1"/, "one stop for Tab, the arrows for the rest");
  assert.ok(!UI.keys.some((f) => f({ key: "ArrowDown", target: { matches: () => false } })), "elsewhere the arrows are the page's");
});

// ── D6: what runs here ──
test("D6: an image model is shown as one: not 'runs', not 'works with Ollama', not under the filters; Safetensors on Windows doesn't run", async () => {
  await reset(); await search("flux");
  let r = row("FLUX.2-klein-4B-GGUF");
  assert.match(r, /<span class="pill" title="[^"]*">Image model<\/span>/, "a neutral pill");
  assert.doesNotMatch(r, /Runs on |Runs well|Not a text model|pill warn|pill ok/);
  S.dc.eng = ["ollama"]; assert.equal(row("FLUX.2-klein-4B-GGUF"), "");
  S.dc.eng = []; S.dc.fits = true; assert.equal(row("FLUX.2-klein-4B-GGUF"), "");
  S.dc.fits = false;
  let s = await openModel(FLUX);
  assert.match(s, /<b>Image model<\/b><span>as Hugging Face lists it<\/span>/);
  assert.match(s, /This is an image model\. OpenHydra can't add it to Ollama, LM Studio or llama\.cpp: they answer in text\. ComfyUI can make pictures with GGUF files like this one only with its add-on ComfyUI-GGUF, which OpenHydra doesn't set up\./);
  // After a download: no engine is offered for it, and nothing to share.
  await UI.acts.dcPick(); s = sheet();
  assert.match(s, /^Downloaded\|/);
  assert.match(s, /<b>Image model<\/b><small>This is an image model\./);
  assert.doesNotMatch(s, /dcAdd|dcLm|dcRun|Add it to Ollama|LM Studio<\/b>|llama\.cpp<\/b>|dcShare/);
  // A text GGUF works with Ollama; one that reads images is a text model, with the note on its image part.
  await reset(); await search();
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /Runs on Ollama/);
  await reset(); mk.dcPipe = { [GGUF]: "image-text-to-text" }; mk.dcVision = true; await search();
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /Runs on Ollama/); assert.doesNotMatch(row("Qwen2.5-1.5B-Instruct-GGUF"), /model<\/span>/);
  assert.match(await openModel(GGUF), /This copy works with text only\./);
  // Windows: Safetensors.
  await reset({ os: "win", system: { ...LINUX, os: "windows" } }); await search();
  r = row("Qwen2.5-0.5B-Instruct");
  assert.match(r, /Nothing here runs it/); assert.doesNotMatch(r, /Runs well/);
  s = await openModel(ST);
  assert.match(s, /<b>No<\/b><span>on this computer/); assert.doesNotMatch(s, /Runs well/);
  // A GGUF of a model that reads images: its image part is said to be left out.
  await reset(); mk.dcVision = true; await search();
  assert.match(await openModel(GGUF), /This model also reads images, with a separate part \(an mmproj file\) that isn't downloaded here\. This copy works with text only\./);
});
test("each kind by its own word; a tag with no word is 'Other kind of model'; none, or a wrong one, says nothing more", async () => {
  for (const [tag, label, words] of [
    ["text-to-image", "Image model", /This is an image model\. OpenHydra can't add it/],
    ["unconditional-image-generation", "Image model", /This is an image model\./],
    ["text-to-video", "Video model", /This is a video model\./], ["image-to-video", "Video model", /This is a video model\./],
    ["text-to-audio", "Audio model", /This is an audio model\./], ["text-to-speech", "Speech model", /This is a speech model\./],
    ["automatic-speech-recognition", "Speech model", /This is a speech model\./],
    ["feature-extraction", "Embedding model", /This is an embedding model\./], ["sentence-similarity", "Embedding model", /This is an embedding model\./],
    ["tabular-classification", "Other kind of model", /Hugging Face doesn't list this as a model that answers in text\./],
  ]) {
    await reset(); mk.dcPipe = { [ST]: tag }; await search();
    const r = row("Qwen2.5-0.5B-Instruct");
    assert.match(r, new RegExp(`<span class="pill" title="[^"]*">${label}</span>`), tag);
    assert.doesNotMatch(r, /Runs well|Tight fit|Too large/, tag);
    S.dc.fits = true; assert.equal(row("Qwen2.5-0.5B-Instruct"), "", tag); S.dc.fits = false;
    const s = await openModel(ST);
    assert.match(s, words, tag);
    assert.doesNotMatch(s, /ComfyUI/, `${tag}: nothing claimed of ComfyUI for a Safetensors file`);
  }
  // No tag, or one that isn't a tag: only what the format and size say.
  for (const tag of [null, "<b>x</b>", "Text To Image"]) {
    await reset(); mk.dcPipe = { [ST]: tag }; await search();
    const r = row("Qwen2.5-0.5B-Instruct");
    assert.match(r, /Runs well/, String(tag)); assert.doesNotMatch(r, /model<\/span>|Other kind/, String(tag));
  }
  assert.equal(dc.kindOf("text-generation"), null); assert.equal(dc.kindOf(undefined), null);
});

// ── D8, D9, D10 ──
test("D8: a version whose file went since is no longer Downloaded and checked", async () => {
  await reset(); await search(); await openModel(GGUF); await UI.acts.dcPick();
  assert.match(sheet(), /Ready to use\|/);
  S.modal = null; assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /Downloaded<\/button>/);
  mk.dcChecked.delete(key(GGUF, "Q4_K_M"));
  const s = await openModel(GGUF);
  assert.doesNotMatch(s, /Ready to use|Downloaded and checked/);
  assert.match(s, /data-act="dcPick"/, "a way back");
  S.modal = null; assert.doesNotMatch(row("Qwen2.5-1.5B-Instruct-GGUF"), /Downloaded<\/button>/);
});
test("D9: a download under way isn't hidden by another version's finished one", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search();
  await openModel(GGUF); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "done", done: 1, total: 1, from_swarm: 0, from_hf: 1, had: 0, hf_why: null, why: "" });
  mk.dcChecked = new Set([key(GGUF, "Q4_K_M")]);
  UI.acts.dcBack(); UI.acts.dcVer("Q8_0"); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q8_0", state: "running", done: 1, total: 4, via: "hf" });
  S.modal = null;
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /25%<\/button>/);
  await openModel(GGUF);
  assert.equal(S.dd.ver, "Q8_0"); assert.match(sheet(), /^Downloading\|/);
  UI.acts.dcBack(); UI.acts.dcVer("Q4_K_M"); assert.match(sheet(), /^Ready to use\|/);
  UI.acts.dcVer("Q8_0"); assert.match(sheet(), /^Downloading\|/, "the chosen version's own download");
});
test("D10: the last step says a shared model is shared", async () => {
  await reset(); await search(); await openModel(GGUF); await UI.acts.dcPick(); await UI.acts.dcAdd();
  assert.match(sheet(), /It isn't shared until you choose to\./);
  const m = `hf.co/${GGUF}:Q4_K_M`;
  mk.provider = true; mk.sharePolicy = { version: 3, mode: "list", models: [m], default_scope: "global" };
  await live.refreshState(); await live.refreshPolicy();
  const s = sheet();
  assert.match(s, /It is shared now: Share models says with whom\./);
  assert.doesNotMatch(s, /It isn't shared until you choose to/);
});

// ── D11: set-up ──
test("D11: set-up: the torrent app only where Pirate Face has the version; it can be cancelled; closed, it goes on", async () => {
  await reset(); mk.discoverTool = "needs_setup"; await search();
  await openModel(GGUF); UI.acts.dcVer("Q8_0"); await UI.acts.dcDownload();
  assert.match(sheet(), /One-time setup\|/); assert.doesNotMatch(sheet(), /Use my torrent app instead/, "Pirate Face doesn't have Q8_0");
  UI.acts.dcBack(); UI.acts.dcVer("Q4_K_M"); await UI.acts.dcDownload();
  assert.match(sheet(), /Use my torrent app instead/);
  // Cancelled while it runs.
  mk.dcSetupMs = 200;
  const going = UI.acts.dcSetup(); await wait(20);
  assert.match(sheet(), /data-act="dcSetupCancel"/);
  await UI.acts.dcSetupCancel(); await going;
  assert.ok(mk.dcLog.some(([c, a]) => c === "discover_cancel" && a.setup === true));
  assert.equal(mk.discoverTool, "needs_setup"); assert.match(sheet(), /data-act="dcDownload"/, "back to the first step");
  // Closed while it runs: when it is done, the download asked for starts, and the person is told.
  await UI.acts.dcDownload(); mk.dcSetupMs = 30; mk.dcHold = true;
  const closed = UI.acts.dcSetup(); S.modal = null; await closed; await wait(10);
  assert.deepEqual(mk.dcLog.filter(([c]) => c === "discover_download").map(([, a]) => [a.repo, a.version]), [[GGUF, "Q4_K_M"]]);
  assert.ok(S.toasts.some((t) => /The download tool is set up\. Qwen2\.5-1\.5B-Instruct-GGUF is downloading\./.test(t.msg)));
});
test("D11: the title says Pirate Face only for a version it has", async () => {
  await reset(); await search(); await openModel(GGUF);
  assert.match(sheet(), /Download with Pirate Face\|/);
  UI.acts.dcVer("Q8_0"); assert.match(sheet(), /^<span class="dcmag0">[\s\S]*<\/span>Download\|/);
});

// ── a check that can't be done now (coordinator, 18 Dec 2026) ──
test("a download Hugging Face can't check now: kept, said, Check again, Remove; never ready", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcUnchecked = true; mk.dcDelay = 0; await search();
  await openModel(GGUF); await UI.acts.dcDownload();
  for (let i = 0; i < 400 && !/Downloaded, not checked/.test(sheet()); i++) await wait(5);
  let s = sheet();
  assert.match(s, /<b>Downloaded, not checked<\/b><br>It is downloaded, but Hugging Face couldn't be asked to check it, so OpenHydra doesn't use it yet\. Its files are in <span class="mono">\/Users\/you\/\.cache\/huggingface\/hub\/models--Qwen--Qwen2\.5-1\.5B-Instruct-GGUF\/snapshots\//);
  assert.match(s, /data-act="dcRecheck"[^>]*>Check again/); assert.match(s, /data-act="dcRemove"[^>]*>Remove what was downloaded/);
  assert.doesNotMatch(s, /Ready to use|Downloaded and checked|dcAdd|dcRun/, "never ready");
  S.modal = null; assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /Not checked<\/button>/);
  // Its first step says so too.
  s = await openModel(GGUF); UI.acts.dcBack(); assert.match(sheet(), /Downloaded, not checked/);
  // Check again: the check only.
  mk.dcLog = []; delete mk.dcUnchecked;
  UI.acts.dcRecheck(); await wait(30);
  assert.deepEqual(mk.dcLog.filter(([c]) => c === "discover_download").map(([, a]) => a.checkOnly), [true]);
  assert.match(sheet(), /^Ready to use\|/);
  // Remove what was downloaded.
  await reset(); mk.discoverTool = "ready"; mk.dcUnchecked = true; await search();
  await openModel(GGUF); await UI.acts.dcDownload();
  for (let i = 0; i < 400 && !/Downloaded, not checked/.test(sheet()); i++) await wait(5);
  await UI.acts.dcRemove();
  assert.ok(mk.dcLog.some(([c, a]) => c === "discover_remove_download" && a.version === "Q4_K_M"));
  s = sheet(); assert.doesNotMatch(s, /Downloaded, not checked/); assert.match(s, /data-act="dcDownload"/);
});
test("waiting for the check: said, with Cancel, which keeps the files", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search();
  await openModel(GGUF); await UI.acts.dcDownload();
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "waiting_check", done: 1, total: 1, why: "Downloaded. Waiting for Hugging Face to check it…", kept: "/x" });
  let s = sheet();
  assert.match(s, /<b>Downloaded\. Waiting for Hugging Face to check it…<\/b>/); assert.match(s, /aria-live="polite">Waiting for Hugging Face to check it</);
  await UI.acts.dcCancel();
  assert.equal(S.modal?.name, "discover", "nothing closed: what is downloaded stays");
  mk.dcEmit({ repo: GGUF, version: "Q4_K_M", state: "unchecked", done: 1, total: 1, why: "It is downloaded, but Hugging Face couldn't be asked to check it, so OpenHydra doesn't use it yet.", kept: "/x" });
  assert.match(sheet(), /Downloaded, not checked/);
});

// ── decision models (owner, 18 Dec 2026) ──
test("a decision model is its repository's tag: its own pill, a plain sentence, and no engine offered, also where it is listed as a text model", async () => {
  const T = "T-Decision-1-4B-GGUF", O = "OTel-2.0-Decision-26B-A4B-4bit", L = "LP-Decision-4B";
  await reset(); await search("decision");
  // No pipeline tag: decision model only; no fit, not under the filters, nothing offered after.
  let r = row(T);
  assert.match(r, /<span class="pill" title="[^"]*">Decision model<\/span>/); assert.doesNotMatch(r, /Runs on |Runs well|pill warn/);
  S.dc.eng = ["ollama"]; assert.equal(row(T), ""); assert.equal(row(O), "", "also listed as a text model: Ollama turns chat off for it");
  S.dc.eng = []; S.dc.fits = true; assert.equal(row(T), ""); S.dc.fits = false;
  let s = await openModel("t-tech/T-Decision-1-4B-GGUF");
  assert.match(s, /This is a decision model: it answers yes or no with a probability, picks a label or gives a score, instead of chatting\. OpenHydra can't ask it that way yet, so it doesn't add it to an engine\./);
  await UI.acts.dcPick(); s = sheet();
  assert.match(s, /^Downloaded\|/); assert.doesNotMatch(s, /dcAdd|dcLm|dcRun|dcShare/);
  // Hugging Face also lists it as a text model: the same, as chat with it fails in Ollama.
  r = (S.modal = null, row(O));
  assert.match(r, /Decision model<\/span>/); assert.doesNotMatch(r, /Runs on |Runs well|Tight fit|Too large/);
  s = await openModel("farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit");
  assert.match(s, /OpenHydra can't ask it that way yet, so it doesn't add it to an engine\./);
  await UI.acts.dcPick(); s = sheet();
  assert.match(s, /^Downloaded\|/); assert.doesNotMatch(s, /dcAdd|dcLm|dcRun|dcShare|Ready to chat with/);
  // "decision" in its name only: an ordinary text model.
  S.modal = null; r = row(L);
  assert.doesNotMatch(r, /Decision model/); assert.match(r, /Runs on |Runs well/);
});
