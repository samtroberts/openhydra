// Models › Discover, "Ready to use": the engines besides Ollama (17 Dec 2026), contract
// docs/plans-2026-12-11/discover-contract.md, stage 3b: which rows show, adding to LM Studio, running
// llama.cpp and stopping it, the commands to copy, sharing only through the Share dialog, and a
// version that is here from before. Against the preview's stand-in backend. Run with
// `node --test desktop/ui-tests/app-discover-engines-1217.test.mjs`.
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
const GGUF = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", OTHER = "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", BIG = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", MLX = "mlx-community/Qwen2.5-0.5B-Instruct-4bit", ST = "Qwen/Qwen2.5-0.5B-Instruct";
const LM = "qwen2.5-1.5b-instruct", RUN = "qwen2.5-1.5b-instruct-q4_k_m", RUN2 = "qwen2.5-coder-1.5b-instruct-q4_k_m";

async function reset({ installed = ["ollama", "lm-studio", "llama.cpp"], sharing = false } = {}) {
  for (const k of ["dcChecked", "dcGated", "dcHfModel", "dcVision", "dcCancelLate", "dcSetupMs", "dcHf", "dcPf", "dcFiles", "dcCheck", "dcMagnet", "dcFile", "dcAdd", "discoverTool", "discoverAsks", "dcHold", "dcSetup", "dcDownload", "dcDownloads", "extraOllama", "deletedModels", "otherModels", "dcRows", "dcLm", "dcLlama", "run", "runAnswers", "dcHere", "sharingConfirmed", "chatHere"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.saved = undefined; mk.provider = sharing; mk.installedEngines = installed; mk.runningEngines = installed.includes("ollama") ? ["ollama"] : [];
  mk.sharePolicy = { version: 3, mode: "list", models: [], default_scope: "private" };
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.sf = null; S.screen = "models"; S.modelTab = "discover"; S.os = "mac"; live.boot.system = MAC;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
}
const sheet = () => { const o = UI.modals[S.modal.name](S.modal.arg); return plain(str(html`${o.t}|${o.b}|${o.f}`)); };
/** A model whose file was chosen and checked: the last step. */
async function ready(repo = GGUF) { UI.acts.dcOpen(repo); await wait(10); await UI.acts.dcPick(); await wait(5); return sheet(); }
/** The line of one engine in step 1, by its title. */
const line = (title) => sheet().split(/<div class="dcrow/).find((x) => x.includes(`<b>${title}</b>`)) || "";
const titles = () => [...sheet().matchAll(/<div class="dcrow(?: ok)?">.*?<b>(.*?)<\/b>/gs)].map((m) => m[1]);
const log = (c) => mk.dcLog.filter((x) => x[0] === c).map((x) => x[1]);
const until = async (f, what) => { for (let i = 0; i < 400; i++) { if (f()) return; await wait(5); } assert.fail(what); };
const SHARING = ["save_share_policy", "start_provider", "confirm_sharing", "set_model_source"];
const ran = () => mk.callLog.map((c) => c[0]);

test("one row for each engine that is here and takes the file; nothing for the others but a quiet line", async () => {
  await reset(); await ready();
  assert.deepEqual(titles(), ["Add it to Ollama", "Add it to LM Studio", "Run it in llama.cpp"]);
  assert.match(sheet(), /<button class="lnk sm dcmore" data-act="go" data-arg="engines">More engines<\/button>/);
  // One of them is the main button.
  assert.equal((sheet().match(/btn sm brand/g) || []).length, 1);
  await reset({ installed: ["ollama", "llama.cpp"] }); await ready(); assert.deepEqual(titles(), ["Add it to Ollama", "Run it in llama.cpp"]);
  await reset({ installed: ["ollama"] }); await ready(); assert.deepEqual(titles(), ["Add it to Ollama"]);
  assert.doesNotMatch(sheet(), /LM Studio|llama\.cpp|vLLM|SGLang|Exo/);
  // Ollama isn't here: the engine that is leads, with the step's number and the main button.
  await reset({ installed: ["lm-studio"] }); await ready(); assert.deepEqual(titles(), ["Add it to LM Studio"]);
  assert.match(line("Add it to LM Studio"), /<span class="n">1<\/span>[\s\S]*btn sm brand/);
  // No engine at all: as before, Ollama.
  await reset({ installed: [] }); await ready(); assert.deepEqual(titles(), ["Add it to Ollama"]);
  // The rows are asked for that repository and version, never with a path.
  assert.deepEqual(log("discover_engines").at(-1), { repo: GGUF, version: "Q4_K_M" });
});

test("LM Studio: what it does to the disk is said, then it is added, and nothing is shared by it", async () => {
  await reset({ sharing: true }); await ready();
  assert.match(line("Add it to LM Studio"), /Links to this file, so it takes no more space\. If you remove the download, the link breaks\./);
  mk.callLog = [];
  const p = UI.acts.dcLm(""); assert.match(line("Add it to LM Studio"), /LM Studio is adding the file…[\s\S]*data-act="dcCancel"/);
  assert.equal(await UI.acts.dcLm(""), false, "one at a time");
  await p;
  assert.deepEqual(log("discover_add_lmstudio"), [{ repo: GGUF, version: "Q4_K_M", copy: false }]);
  assert.match(line("In LM Studio"), /Ready to chat with\.[\s\S]*data-act="dcChat" data-arg="lm-studio"/);
  for (const c of SHARING) assert.ok(!ran().includes(c), c);
  assert.equal(S.modal.name, "discover");
  // Share… is for this model, through the ordinary dialog, with nothing chosen.
  assert.match(sheet(), /data-act="dcShare"(?![^>]*disabled)[^>]*>/);
  await UI.acts.dcShare();
  assert.deepEqual([S.modal.name, S.sf.only, S.sf.reach], ["shareflow", [LM], ""]);
  // Cancelled: the row is as it was.
  await reset(); await ready(); const q = UI.acts.dcLm(""); await UI.acts.dcCancel(); await q;
  assert.match(line("Add it to LM Studio"), />Add<\/button>/);
});

test("LM Studio: a copy is said before it is made; a drive that can't link asks for one", async () => {
  await reset(); mk.dcRows = [{ id: "lm-studio", how: "copy", command: null }]; await ready();
  assert.match(line("Add it to LM Studio"), /Makes a copy: 1\.1 GB more, on the disk where LM Studio keeps its models\.[\s\S]*data-arg="copy">Add</);
  await reset(); mk.dcRows = [{ id: "lm-studio", how: "hard_link", command: null }]; await ready();
  assert.match(line("Add it to LM Studio"), /Uses this same file, so it takes no more space\./);
  assert.doesNotMatch(sheet(), /link breaks/, "not so for a second name of the file");
  mk.dcLm = "only_copy"; await UI.acts.dcLm("");
  assert.match(sheet(), /LM Studio can't use this file where it is\. It needs its own copy\./);
  assert.match(line("Add it to LM Studio"), /Makes a copy: 1\.1 GB more, on the disk where LM Studio keeps its models\.[\s\S]*data-arg="copy">Add a copy</);
  await UI.acts.dcLm("copy");
  assert.deepEqual(log("discover_add_lmstudio").map((x) => x.copy), [false, true]);
  assert.ok(line("In LM Studio"));
});

test("LM Studio: a failure is said and can be tried again; there but not answering isn't “ready”", async () => {
  for (const [st, rx] of [["name_taken", /already has a different file under this name\. Nothing was changed\./], ["no_room", /needs its own copy here, which takes 2\.2 GB free/], ["failed", /said it was added, but the link it made doesn't lead to the file\. It was taken away again\./]]) {
    await reset(); await ready(); mk.dcLm = st; await UI.acts.dcLm("");
    assert.match(sheet(), rx); assert.match(line("Add it to LM Studio"), />Add<\/button>/); assert.match(sheet(), /data-act="dcShare"[^>]* disabled/);
  }
  for (const [st, rx] of [["no_server", /its server couldn't be started\. Start it in LM Studio, under Developer/], ["not_seen", /its server doesn't list it yet\. Load the model in LM Studio/]]) {
    await reset(); await ready(); mk.dcLm = st; await UI.acts.dcLm("");
    assert.match(sheet(), rx); assert.match(line("In LM Studio"), /data-act="dcLm" data-arg=""[^>]*>Try again</);
    assert.match(sheet(), /data-act="dcShare"[^>]* disabled/, st);
    mk.dcLm = "already"; await UI.acts.dcLm("");
    assert.match(line("In LM Studio"), /To chat with it here, start sharing\. It stays on this computer unless you choose to share it\.[\s\S]*data-act="go" data-arg="share">Open sharing</);
  }
});

test("llama.cpp: run, chat, stop; it says how long it runs, and nothing is shared by it", async () => {
  await reset({ sharing: true }); await ready();
  assert.match(line("Run it in llama.cpp"), /No copy is made\. It runs until you stop it or quit OpenHydra\.[\s\S]*>Run<\/button>/);
  mk.callLog = []; mk.dcDelay = 30;
  const p = UI.acts.dcRun(""); await wait(5);
  assert.match(sheet(), /Loading the model\. A large one can take a few minutes\.[\s\S]*data-act="engineRunStop" data-arg="">Cancel</);
  await p;
  assert.deepEqual(log("discover_run"), [{ repo: GGUF, version: "Q4_K_M", replace: false }]);
  assert.match(line("Running in llama.cpp"), /It runs until you stop it or quit OpenHydra\.[\s\S]*data-act="dcChat" data-arg="llama\.cpp"[\s\S]*data-act="engineRunStop" data-arg="">Stop</);
  for (const c of SHARING) assert.ok(!ran().includes(c), c);
  await UI.acts.dcShare(); assert.deepEqual(S.sf.only, [RUN]);
  // The Engines screen has the same Stop, instead of the command to type.
  const card = plain(str(UI.screens.engines())).split('class="panel pad col"').find((x) => x.includes("<b>llama.cpp</b>"));
  assert.match(card, /Started from Discover\. It runs until you stop it or quit OpenHydra\.[\s\S]*data-act="engineRunStop"/);
  assert.doesNotMatch(card, /llama-server -m/);
  S.modal = { name: "discover", arg: GGUF };
  await UI.acts.engineRunStop("");
  assert.match(line("Run it in llama.cpp"), />Run<\/button>/); assert.match(sheet(), /data-act="dcShare"[^>]* disabled/);
  assert.doesNotMatch(plain(str(UI.screens.engines())), /engineRunStop/);
});

test("llama.cpp: one at a time; the app's own is replaced only after asking, somebody else's never", async () => {
  await reset(); await ready(); await UI.acts.dcRun("");
  S.modal = null; await ready(OTHER);
  assert.match(sheet(), /data-act="dcShare"[^>]* disabled/, "this one runs nowhere yet"); assert.doesNotMatch(sheet(), /Running in llama\.cpp/);
  await UI.acts.dcRun("");
  assert.equal(mk.run.model, RUN, "nothing stopped yet");
  assert.match(line("Run it in llama.cpp"), new RegExp(`llama\\.cpp runs one model at a time, and it is running ${RUN.replace(/\./g, "\\.")}, which you started here\\. Stop that one\\?<`));
  UI.acts.dcRunKeep(); assert.match(line("Run it in llama.cpp"), />Run<\/button>/);
  await UI.acts.dcRun(""); await UI.acts.dcRun("replace");
  assert.deepEqual([mk.run.model, log("discover_run").map((x) => x.replace)], [RUN2, [false, false, false, true]]);
  assert.ok(line("Running in llama.cpp"));
  // That one is shared: said before it is stopped.
  mk.provider = true; mk.sharePolicy = { ...mk.sharePolicy, models: [RUN2], scopes: { [RUN2]: "global" } };
  await live.refreshState(); await live.refreshPolicy();
  S.modal = null; await ready(GGUF); await UI.acts.dcRun("");
  assert.match(line("Run it in llama.cpp"), /It is shared now: that ends first\./);
  // Not ours: named, and no button that would stop it.
  await reset(); await ready(); mk.dcLlama = "foreign"; await UI.acts.dcRun("");
  assert.match(sheet(), /A llama\.cpp that OpenHydra didn't start is running llama-3\.1-8b-instruct-q4_k_m on this computer\. Stop it where you started it, then try again\./);
  assert.doesNotMatch(sheet(), /engineRunStop|replace/);
  mk.dcLlama = "port_taken"; await UI.acts.dcRun("");
  assert.match(sheet(), /Port 8080, where OpenHydra looks for llama\.cpp, is taken by another program\.[\s\S]*/); assert.match(line("Run it in llama.cpp"), />Try again<\/button>/);
});

test("llama.cpp: stopping a shared model ends the sharing first, waits for answers, and says so", async () => {
  await reset(); await ready(); await UI.acts.dcRun("");
  mk.provider = true; mk.sharePolicy = { ...mk.sharePolicy, models: [RUN], scopes: { [RUN]: "global" } };
  await live.refreshState(); await live.refreshPolicy();
  assert.match(line("Running in llama.cpp"), /Shared now: stopping it ends the sharing first\./);
  mk.runAnswers = 2; S.toasts = [];
  const p = UI.acts.engineRunStop(""); await until(() => line("Stopping llama.cpp"), "finishing");
  assert.equal(mk.sharePolicy.scopes[RUN], "device");
  assert.match(line("Stopping llama.cpp"), /It is giving 2 answers to others and stops when those are finished\.[\s\S]*data-arg="now">Stop now</);
  mk.runAnswers = 0; await p;
  assert.equal(mk.run, null);
  assert.match(JSON.stringify(S.toasts), /has stopped and isn't shared any more/);
  assert.match(line("Run it in llama.cpp"), />Run</);
});

test("llama.cpp: a model that doesn't fit is said before it is started; one that dies says why", async () => {
  await reset(); await ready(BIG);   // 4.7 GB
  live.boot.system = { ...MAC, ram_bytes: 6 * 2 ** 30 };
  assert.match(line("Run it in llama.cpp"), /A tight fit: close other apps first\./);
  live.boot.system = { ...MAC, ram_bytes: 4 * 2 ** 30 };
  assert.match(line("Run it in llama.cpp"), /This computer has 4 GB of memory, which isn't enough to run this version\.[\s\S]*btn sm out" data-act="dcRun"[^>]*>Run anyway</);
  mk.dcLlama = "failed"; await UI.acts.dcRun("");
  assert.match(sheet(), /This computer doesn't have enough free memory for this model\. Close other apps, or use a smaller version\./);
  // It ran, and stopped by itself.
  await reset(); await ready(); await UI.acts.dcRun(""); S.toasts = [];
  mk.runEmit({ ...mk.run, state: "ended", why: "llama.cpp was ended while it ran, and didn't say why. It may not have had enough memory." });
  assert.match(JSON.stringify(S.toasts), /stopped\. llama\.cpp was ended while it ran/);
  assert.match(sheet(), /llama\.cpp was ended while it ran, and didn't say why/); assert.match(line("Run it in llama.cpp"), />Try again</);
});

test("several engines have it: each says so, and Share… names the one it is about", async () => {
  await reset(); await ready(); await UI.acts.dcAdd(); await UI.acts.dcLm("");
  assert.deepEqual(titles(), ["In Ollama", "In LM Studio", "Run it in llama.cpp"]);
  assert.match(sheet(), new RegExp(`This shares ${LM.replace(/\./g, "\\.")}\\.`), "the one used last");
  await UI.acts.dcShare(); assert.deepEqual(S.sf.only, [LM]);
});

test("vLLM, SGLang and Exo: the command to copy, as the backend made it; the app runs nothing", async () => {
  const cmd = (e) => `docker run -d --gpus all ${e}:latest "${ST}" && echo <x>`;
  await reset(); mk.dcRows = [{ id: "vllm", how: "", command: cmd("vllm") }, { id: "sglang", how: "", command: cmd("sglang") }]; await ready(ST);
  assert.deepEqual(titles(), ["Run it in vLLM", "Or in SGLang"]);
  const raw = str(UI.modals.discover(ST).b);
  for (const e of ["vllm", "sglang"]) assert.ok(raw.includes(`data-act="copy" data-arg="${cmd(e).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}"`), e);
  assert.doesNotMatch(sheet(), /See engines|dcAdd|dcRun|dcLm/); assert.match(sheet(), /More engines/);
  await reset(); mk.dcRows = [{ id: "exo", how: "", command: "EXO x" }]; await ready(MLX);
  assert.match(line("Run it in Exo"), /Quit Exo if it is open, copy this into a terminal, then choose the model in Exo\./);
  // An engine this page doesn't know, or one without a command, shows nothing.
  await reset(); mk.dcRows = [{ id: "constructor", command: "x" }, { id: "vllm", command: null }]; await ready(ST);
  assert.match(sheet(), /<b>Load it in an engine<\/b>/);
});

test("a version that is on this computer from before can be used again without a download", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHere = { [GGUF]: ["Q8_0"] };
  UI.acts.dcOpen(GGUF); await wait(10);
  let s = sheet();
  assert.match(s, /aria-checked="true" data-act="dcVer" data-arg="Q8_0"/);
  assert.match(s, /<b>This version is on this computer already<\/b>/);
  assert.match(s, /btn brand" data-act="dcHere"[^>]*>Use it</); assert.doesNotMatch(s, /dcDownload|dcPick|dcShareFlip|from Hugging Face/, "nothing about a download that isn't needed");
  UI.acts.dcHere(); await wait(5); s = sheet();
  assert.match(s, /^Ready to use/); assert.ok(line("Run it in llama.cpp"));
  UI.acts.dcBack(); UI.acts.dcVer("Q4_K_M");
  assert.match(sheet(), /dcDownload/); assert.doesNotMatch(sheet(), /dcHere/);
});

// ── after the Windows and Linux runs of 17 Dec 2026 ──
test("Chat opens the model to this computer, waits until the chat can reach it, and says when it can't", async () => {
  await reset({ sharing: true }); await ready(); await UI.acts.dcRun("");
  mk.callLog = [];
  await UI.acts.dcChat("llama.cpp");
  assert.deepEqual(mk.callLog.filter(([c]) => c === "chat_here"), [["chat_here", JSON.stringify({ model: RUN })]]);
  assert.deepEqual([S.modal, S.model], [null, RUN]);
  for (const c of SHARING) assert.ok(!ran().includes(c), c);
  // Not found yet, or paused: the dialog stays and says so.
  await reset({ sharing: true }); await ready(); await UI.acts.dcRun(""); mk.chatHere = "waiting";
  await UI.acts.dcChat("llama.cpp");
  assert.equal(S.modal.name, "discover"); assert.equal(S.screen, "models");
  assert.match(line("Running in llama.cpp"), /OpenHydra doesn't see it yet\. Try again in a moment\./);
  // Sharing off: no Chat button that would fail.
  await reset(); await ready(); await UI.acts.dcRun("");
  assert.doesNotMatch(sheet(), /dcChat|Ready to chat/);
  assert.match(line("Running in llama.cpp"), /To chat with it here, start sharing\./);
});

test("an engine that has the model from before says so, and is used, not added again", async () => {
  await reset(); mk.dcRows = [{ id: "ollama", how: "", command: null, here: true }, { id: "lm-studio", how: "link", command: null, here: true }]; await ready();
  assert.deepEqual(titles(), ["Ollama has this model", "LM Studio has this file"]);
  assert.match(line("Ollama has this model"), /data-act="dcAdd"[^>]*>Use it</); assert.match(line("LM Studio has this file"), /data-act="dcLm" data-arg=""[^>]*>Use it</);
});

test("an MLX model on a computer that can't run it, and Safetensors on Windows, say so", async () => {
  await reset(); S.os = "win"; await ready(MLX);
  assert.match(sheet(), /^Downloaded\|/); assert.match(sheet(), /It needs an Apple silicon Mac, so no engine on this computer runs it\./);
  await reset(); S.os = "win"; UI.acts.dcOpen(ST); await wait(10);
  assert.match(sheet(), /on Windows don't run Safetensors files\. A GGUF version of this model would work\./);
  S.os = "linux"; assert.doesNotMatch(sheet(), /don't run Safetensors/);
  // LM Studio's own windows are announced where they open.
  await reset(); S.os = "win"; await ready(); const p = UI.acts.dcLm("");
  assert.match(sheet(), /LM Studio may open black windows for a moment\./); await p;
});

test("Engines: the command that fits how an engine is installed, shown apart to copy", async () => {
  await reset({ installed: ["ollama", "vllm"] });
  const plan = { supported: false, verified: false, already_installed: false, cli_available: false, summary: "", blocker: null, first_model: null, start_command: null };
  mk.plans = { vllm: { ...plan, engine: "vllm", supported: true, start_command: "docker run -d vllm <hf-model>" }, "llama.cpp": { ...plan, engine: "llama.cpp", blocker: "To install llama.cpp, run this command in a terminal, then press Rescan: `winget install llama.cpp`" } };
  UI.acts.engineRescan?.(); S.screen = "engines"; str(UI.screens.engines()); await wait(30);
  const card = (n) => plain(str(UI.screens.engines())).split('class="panel pad col"').find((x) => x.includes(`<b>${n}</b>`));
  await until(() => /docker run/.test(card("vLLM")), "its plan is read");
  assert.match(card("vLLM"), /installed as a Docker image[\s\S]*docker run -d vllm &lt;hf-model&gt;/); assert.doesNotMatch(card("vLLM"), /vllm serve/);
  assert.match(card("llama.cpp"), /run this command in a terminal, then press Rescan\.<[\s\S]*winget install llama\.cpp/); assert.doesNotMatch(card("llama.cpp"), /`/);
  delete mk.plans; await reset();
});

test("models kept to this computer aren't counted as shared", async () => {
  await reset({ installed: ["ollama"], sharing: true });
  const all = (await import("../ui/state.js")).engines.flatMap((e) => e.models);
  assert.ok(all.length > 1);
  mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, scopes: { [all[0]]: "device" } };
  await live.refreshPolicy(); await live.refreshStatus();
  assert.equal(live.sharing().count, all.length - 1);
  mk.sharePolicy = { ...mk.sharePolicy, scopes: Object.fromEntries(all.map((m) => [m, "device"])) };
  await live.refreshPolicy(); await live.refreshStatus();
  assert.deepEqual([live.sharing().count, live.sharing().here], [0, true]);
  S.screen = "share"; S.shareTab = "overview";
  const page = plain(str(UI.screens.share()));
  assert.match(page, /Sharing is on, for this computer only/); assert.doesNotMatch(page, /sharing 0 models/);
  await reset();
});
