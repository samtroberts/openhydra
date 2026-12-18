// Engine memory (18 Dec 2026): "Matching the memory numbers would be useful where the engines report
// them." Exo (/state › nodeMemory, nodeIdentities), ComfyUI (/system_stats) and Ollama (/api/ps) say
// something of memory; the app reads this computer's own. On each engine's card on the Engines screen,
// one or two short sentences say what follows, and nothing when nothing does:
// - when what the engine reports clearly isn't this computer (several devices, more memory than this
//   computer has, another Apple chip, a graphics card on a Mac): what it has, and that "fits this
//   computer" doesn't describe its models; their fit is then judged by the engine's memory, or not shown;
// - when it agrees with this computer, or reports less (a container's limit): nothing;
// - Ollama: a listed model loaded only partly on the graphics card.
// Against the stand-in backend (`mk.engineMemory[label]` is detect_engines_now's `memory`).
// Run with `node --test desktop/ui-tests/app-engine-memory-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const SH = await import("../ui/app/s-share.js");
const FIT = await import("../ui/app/fit.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const str = (m) => plain(markupString(html`${m}`));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const GIB = 1073741824;

const MAC8 = { os: "macos", arch: "aarch64", cpu: "Apple M1", ram_bytes: 8 * GIB, gpus: [{ name: "Apple M1 (7-core GPU)", vram_bytes: 8 * GIB, unified: true }] };
const LINUX32 = { os: "linux", arch: "x86_64", cpu: "AMD Ryzen 9 7900X", ram_bytes: 32 * GIB, gpus: [] };
// Exo's own fixture (app/EXO/EXOTests/Fixtures/state.json): a Mac Studio and a Mac mini.
const STUDIO = { ram_bytes: 206158430208, chip: "Apple M3 Ultra" }, MINI = { ram_bytes: 68719476736, chip: "Apple M4 Pro" };
const mem = (m) => ({ devices: [], ram_bytes: 0, cards: [], unified: false, partly_on_processor: [], ...m });

/** The Engines screen with `running` engines answering, each reporting `memory[label]`, on `system`. */
async function engines(system, memory, { running = Object.keys(memory), other = {}, sizes = {} } = {}) {
  mk.systemInfo = system;
  mk.installedEngines = [...new Set(["ollama", ...running])]; mk.runningEngines = running;
  mk.engineMemory = memory; mk.otherModels = other; mk.otherSizes = sizes;
  live.boot.system = system ? await call("system_info") : null;
  await live.refreshState(); await live.refreshEngines();
  S.screen = "engines";
  return str(UI.screens.engines());
}
/** The card of engine `id` (its panel, from its logo to the next card). */
function card(page, id) {
  const at = page.indexOf(`<span class="mlogo" data-eng="${id}">`);
  assert.ok(at > 0, `the ${id} card is there`);
  const start = page.lastIndexOf('<div class="panel pad col">', at), end = page.indexOf('<div class="panel pad col">', at);
  return page.slice(start, end < 0 ? undefined : end);
}
const said = (c) => (/data-engmem="[^"]*">([^<]*)</.exec(c) || [])[1] || "";

// ── Exo ──

test("Exo across several devices: how many, their memory together, and that fits don't describe its models", async () => {
  const c = card(await engines(MAC8, { exo: mem({ devices: [MINI, STUDIO] }) }, { other: { exo: ["mlx-community/Llama-3.3-70B-4bit"] } }), "exo");
  assert.equal(said(c), "Exo reports 2 devices with 256 GB of memory together. Its models run on more than this computer, so “fits this computer” doesn't describe them.");
});

test("Exo on one device with more memory than this computer, or another Apple chip: that it isn't this computer", async () => {
  let c = card(await engines(MAC8, { exo: mem({ devices: [STUDIO] }) }), "exo");
  assert.equal(said(c), "Exo reports a device with 192 GB of memory (Apple M3 Ultra). That isn't this computer, so “fits this computer” doesn't describe its models.");
  c = card(await engines(MAC8, { exo: mem({ devices: [{ ram_bytes: 8 * GIB, chip: "Apple M4" }] }) }), "exo");
  assert.equal(said(c), "Exo reports a device with 8 GB of memory (Apple M4). That isn't this computer, so “fits this computer” doesn't describe its models.");
  c = card(await engines(MAC8, { exo: mem({ devices: [{ ram_bytes: 0, chip: "Apple M2 Max" }] }) }), "exo");
  assert.equal(said(c), "Exo reports a device with an Apple M2 Max chip. That isn't this computer, so “fits this computer” doesn't describe its models.");
});

test("Exo on this computer, or with less memory, or close enough: nothing", async () => {
  for (const d of [{ ram_bytes: 8 * GIB, chip: "Apple M1" }, { ram_bytes: 8 * GIB, chip: "" }, { ram_bytes: 8 * GIB, chip: "apple  m1" },
    { ram_bytes: 4 * GIB, chip: "Apple M1" }, { ram_bytes: 8.7 * GIB, chip: "Apple M1" }, { ram_bytes: 0, chip: "" }]) {
    assert.equal(said(card(await engines(MAC8, { exo: mem({ devices: [d] }) }), "exo")), "", JSON.stringify(d));
  }
  // A small computer: more than 10 % but under 1 GiB more is still nothing (4 GB here, 4.6 GB reported).
  const MAC4 = { ...MAC8, ram_bytes: 4 * GIB, gpus: [{ ...MAC8.gpus[0], vram_bytes: 4 * GIB }] };
  assert.equal(said(card(await engines(MAC4, { exo: mem({ devices: [{ ram_bytes: 4.6 * GIB, chip: "Apple M1" }] }) }), "exo")), "");
  // A chip that isn't an Apple one is never compared: Linux's names differ from this computer's.
  assert.equal(said(card(await engines(LINUX32, { exo: mem({ devices: [{ ram_bytes: 32 * GIB, chip: "NVIDIA GB10" }] }) }), "exo")), "");
});

test("Exo with a device whose memory isn't readable: the devices, no total", async () => {
  const c = card(await engines(MAC8, { exo: mem({ devices: [MINI, { ram_bytes: 0, chip: "" }, STUDIO] }) }), "exo");
  assert.equal(said(c), "Exo reports 3 devices. Its models run on more than this computer, so “fits this computer” doesn't describe them.");
});

test("when this computer's hardware isn't known: only several devices is said", async () => {
  assert.equal(said(card(await engines(null, { exo: mem({ devices: [STUDIO] }) }), "exo")), "");
  assert.match(said(card(await engines(null, { exo: mem({ devices: [MINI, STUDIO] }) }), "exo")), /^Exo reports 2 devices/);
  assert.equal(said(card(await engines(null, { comfyui: mem({ ram_bytes: 512 * GIB }) }), "comfyui")), "");
});

// ── ComfyUI ──

test("ComfyUI with more memory than this computer: what it has, and that it runs on other hardware", async () => {
  let c = card(await engines(LINUX32, { comfyui: mem({ ram_bytes: 64 * GIB, cards: [{ kind: "cuda", vram_bytes: 24 * GIB }] }) }), "comfyui");
  assert.equal(said(c), "ComfyUI reports 64 GB of memory and a graphics card with 24 GB. It runs on other hardware, so “fits this computer” doesn't describe its models.");
  c = card(await engines(LINUX32, { comfyui: mem({ ram_bytes: 256 * GIB, cards: [{ kind: "cuda", vram_bytes: 80 * GIB }, { kind: "cuda", vram_bytes: 80 * GIB }] }) }), "comfyui");
  assert.equal(said(c), "ComfyUI reports 256 GB of memory and 2 graphics cards with 160 GB together. It runs on other hardware, so “fits this computer” doesn't describe its models.");
});

test("ComfyUI reporting a graphics card on a Mac: a Mac has none, so it is other hardware", async () => {
  const c = card(await engines(MAC8, { comfyui: mem({ ram_bytes: 8 * GIB, cards: [{ kind: "cuda", vram_bytes: 24 * GIB }] }) }), "comfyui");
  assert.equal(said(c), "ComfyUI reports 8 GB of memory and a graphics card with 24 GB. It runs on other hardware, so “fits this computer” doesn't describe its models.");
});

test("ComfyUI on this computer, in a container with less memory, or on Apple's GPU: nothing", async () => {
  const cases = [
    [LINUX32, mem({ ram_bytes: 32 * GIB, cards: [{ kind: "cuda", vram_bytes: 24 * GIB }] })], // a card here: card sizes aren't compared
    [LINUX32, mem({ ram_bytes: 32 * GIB, cards: [{ kind: "cuda", vram_bytes: 80 * GIB }] })],
    [LINUX32, mem({ ram_bytes: 8 * GIB })],                                                     // a container's limit
    [LINUX32, mem({ ram_bytes: 34 * GIB })],                                                    // within 10 %
    [MAC8, mem({ ram_bytes: 8 * GIB, unified: true })],
    [MAC8, mem({ ram_bytes: 8 * GIB })],
  ];
  for (const [sys, m] of cases) assert.equal(said(card(await engines(sys, { comfyui: m }), "comfyui")), "", JSON.stringify(m));
});

// ── Ollama ──

test("Ollama: a listed model loaded only partly on the graphics card runs partly on the processor", async () => {
  let c = card(await engines(MAC8, { ollama: mem({ partly_on_processor: ["llama3.2:1b"] }) }), "ollama");
  assert.equal(said(c), "llama3.2:1b runs partly on the processor, so it is slower.");
  c = card(await engines(MAC8, { ollama: mem({ partly_on_processor: ["llama3.2:1b", "tinyllama:latest"] }) }), "ollama");
  assert.match(said(c), /^(llama3\.2:1b|tinyllama(:latest)?) and (llama3\.2:1b|tinyllama(:latest)?) run partly on the processor, so they are slower\.$/);
  mk.extraOllama = ["qwen3:32b"];
  c = card(await engines(MAC8, { ollama: mem({ partly_on_processor: ["llama3.2:1b", "tinyllama:latest", "qwen3:32b"] }) }), "ollama");
  assert.equal(said(c), "3 loaded models run partly on the processor, so they are slower.");
  mk.extraOllama = [];
});

test("Ollama: nothing for a model it doesn't list, an empty list, or no answer", async () => {
  for (const m of [mem({ partly_on_processor: ["other:7b"] }), mem({}), null]) {
    assert.equal(said(card(await engines(MAC8, { ollama: m }), "ollama")), "", JSON.stringify(m));
  }
});

test("an engine that isn't running, or reports nothing: nothing", async () => {
  const page = await engines(MAC8, { exo: mem({ devices: [MINI, STUDIO] }) }, { running: ["ollama"] });
  assert.equal(said(card(page, "exo")), "");
  for (const id of ["vllm", "sglang", "llama.cpp", "lm-studio"]) assert.equal(said(card(await engines(MAC8, { [id]: null }), id)), "", id);
});

test("never worded as a check: no word of trust, proof, cheating or verifying", async () => {
  const words = [
    said(card(await engines(MAC8, { exo: mem({ devices: [MINI, STUDIO] }) }), "exo")),
    said(card(await engines(LINUX32, { comfyui: mem({ ram_bytes: 64 * GIB }) }), "comfyui")),
    said(card(await engines(MAC8, { ollama: mem({ partly_on_processor: ["llama3.2:1b"] }) }), "ollama")),
  ].join(" ");
  assert.ok(words.length > 100);
  assert.doesNotMatch(words, /trust|proo?f|prove|cheat|verif|check|lie|honest|suspicious|wrong/i);
});

// ── fits of the engine's own models ──

test("on the Engines screen: an engine on other hardware's models are judged by its memory, with a title that says so", async () => {
  const sizes = { comfyui: { "sdxl.safetensors": 6 * GIB } };
  // This 8 GB Mac: a 6 GB model is a tight fit here.
  let c = card(await engines(MAC8, { comfyui: mem({ ram_bytes: 8 * GIB }) }, { other: { comfyui: ["sdxl.safetensors"] }, sizes }), "comfyui");
  assert.match(c, /title="An estimate from the model's size and this computer's memory\.">Tight fit</);
  // The same model on a ComfyUI with a 24 GB card elsewhere: by its card.
  c = card(await engines(MAC8, { comfyui: mem({ ram_bytes: 64 * GIB, cards: [{ kind: "cuda", vram_bytes: 24 * GIB }] }) }, { other: { comfyui: ["sdxl.safetensors"] }, sizes }), "comfyui");
  assert.match(c, /title="An estimate from the model's size and the memory ComfyUI reports\.">Runs well</);
  assert.doesNotMatch(c, /this computer's memory/);
  // Too large for what it reports.
  c = card(await engines(MAC8, { comfyui: mem({ ram_bytes: 16 * GIB, cards: [{ kind: "cuda", vram_bytes: 4 * GIB }] }) }, { other: { comfyui: ["sdxl.safetensors"] }, sizes: { comfyui: { "sdxl.safetensors": 40 * GIB } } }), "comfyui");
  assert.match(c, /the memory ComfyUI reports\.">Too large</);
});

test("Exo across devices: its models' fit isn't shown (it splits a model across them)", async () => {
  const c = card(await engines(MAC8, { exo: mem({ devices: [MINI, STUDIO] }) }, { other: { exo: ["m/big"] }, sizes: { exo: { "m/big": 40 * GIB } } }), "exo");
  assert.match(c, /m\/big|big/);
  assert.doesNotMatch(c, /Runs well|Tight fit|Too large/);
  // On this computer (nothing said): this computer's fit, as before.
  const here = card(await engines(MAC8, { exo: mem({ devices: [{ ram_bytes: 8 * GIB, chip: "Apple M1" }] }) }, { other: { exo: ["m/big"] }, sizes: { exo: { "m/big": 40 * GIB } } }), "exo");
  assert.match(here, /this computer's memory\.">Too large</);
});

test("fit.js: fitOfEngine is this computer's fit unless the engine is clearly elsewhere", async () => {
  await engines(LINUX32, { comfyui: mem({ ram_bytes: 512 * GIB }), exo: mem({ devices: [MINI, STUDIO] }), ollama: mem({ partly_on_processor: ["llama3.2:1b"] }) });
  assert.equal(FIT.elsewhere("comfyui"), "more");
  assert.equal(FIT.elsewhere("exo"), "several");
  assert.equal(FIT.elsewhere("ollama"), "", "partly on the processor says nothing of where it runs");
  assert.equal(FIT.elsewhere("vllm"), "");
  assert.equal(FIT.fitOfEngine("ollama", 20 * GIB), FIT.fitOf(20 * GIB));
  assert.equal(FIT.fitOf(20 * GIB), "tight", "this 32 GB computer without a card");
  assert.equal(FIT.fitOfEngine("comfyui", 20 * GIB), "well", "a 512 GB ComfyUI");
  assert.equal(FIT.fitOfEngine("exo", 20 * GIB), "", "not shown");
  assert.equal(FIT.fitOfEngine("comfyui", 0), "", "no size, no fit");
});

test("in Share models: the fit of an engine's model is judged the same way", async () => {
  mk.sharingConfirmed = true; mk.provider = true;
  mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
  const sizes = { comfyui: { "sdxl.safetensors": 6 * GIB } }, other = { comfyui: ["sdxl.safetensors"] };
  await call("start_gateway");
  const shareRow = async (m) => {
    await engines(MAC8, { comfyui: m }, { other, sizes });
    emit("share-policy-reset"); await live.refreshPolicy(); await live.refreshStatus(); await SH.reloadScope?.(); await wait(20);
    S.screen = "share"; S.shareTab = "models"; str(UI.screens.share()); await wait(20);
    const page = str(UI.screens.share());
    return page.split("<tr").find((r) => r.includes("sdxl")) || "";
  };
  let row = await shareRow(mem({ ram_bytes: 64 * GIB, cards: [{ kind: "cuda", vram_bytes: 24 * GIB }] }));
  assert.ok(row, "the model is on Share models");
  assert.match(row, /the memory ComfyUI reports\.">Runs well</);
  row = await shareRow(mem({ ram_bytes: 8 * GIB }));
  assert.match(row, /this computer's memory\.">Tight fit</);
});

// ── the stand-in says what the backend says ──

test("the stand-in's shape is the backend's EngineMemoryView", () => {
  const rs = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "src-tauri", "src", "main.rs"), "utf8");
  const view = rs.slice(rs.indexOf("struct EngineMemoryView"), rs.indexOf("fn memory_view"));
  for (const f of ["devices: Vec<DeviceMemoryView>", "ram_bytes: u64", "cards: Vec<CardMemoryView>", "unified: bool", "partly_on_processor: Vec<String>", "chip: String", "kind: String", "vram_bytes: u64"]) {
    assert.ok(view.includes(f), f);
  }
  assert.ok(rs.includes("memory: Option<EngineMemoryView>,"));
});
