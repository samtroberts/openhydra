// Discover says which engines run a model, not Ollama alone (owner, 18 Dec 2026): each row carries
// the engines' marks (their logos, shipped in the app), dimmed when the engine isn't on this
// computer; the filter has one chip per engine that can run here; the model's window names them in
// words. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-discover-engines-1218.test.mjs`.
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
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const MAC = await call("system_info");
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
async function reset(os = "mac") {
  for (const k of ["dcPipe", "dcHf", "dcPf", "dcFiles", "dcPfOnly", "dcKind", "dcRows", "discoverTool"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.provider = false; mk.discoverTool = "ready";
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.screen = "models"; S.modelTab = "discover"; S.os = os; live.boot.system = MAC;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy();
}
const page = () => plain(str(UI.screens.models()));
async function quiet() { for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2); await wait(5); }
async function search(q = "qwen2.5") { S.dc.q = q; UI.acts.dcSearch(); await quiet(); }
const sheet = () => { const o = UI.modals[S.modal.name](S.modal.arg); return plain(str(html`${o.t}|${o.b}|${o.f}`)); };
async function openModel(repo) { UI.acts.dcOpen(repo); await wait(15); return sheet(); }
const row = (name) => page().split("<tr>").find((r) => r.includes(`<span class="mname">${name}</span>`)) || "";
const names = () => [...page().matchAll(/<tr><td><span class="mname">([^<]+)<\/span>/g)].map((m) => m[1]);
const marks = (html) => [...html.matchAll(/<span class="mlogo (xs|sm)( off)?" data-eng="([^"]+)" title="([^"]+)"/g)].map((m) => ({ id: m[3], off: !!m[2], title: m[4] }));

test("a row names the engines that run it, by format; the ones not on this computer are dimmed", async () => {
  await reset(); st.setInstalledEngines(["ollama"]); st.setEngines([]); await search();
  let r = row("Qwen2.5-1.5B-Instruct-GGUF");
  assert.match(r, /<td>GGUF<span class="dcengs" role="img" aria-label="Runs on Ollama, LM Studio or llama\.cpp">/);
  assert.deepEqual(marks(r), [
    { id: "ollama", off: false, title: "Ollama: on this computer" },
    { id: "lm-studio", off: true, title: "LM Studio: not on this computer yet" },
    { id: "llama.cpp", off: true, title: "llama.cpp: not on this computer yet" }]);
  // Each mark is hidden from screen readers: the group's one sentence says it.
  assert.equal((r.match(/data-eng="[^"]+" title="[^"]+" aria-hidden="true"/g) || []).length, 3);
  // Safetensors: vLLM and SGLang, which need Linux with an NVIDIA card: dimmed here, and said why.
  r = row("Qwen2.5-7B-Instruct");
  assert.match(r, /aria-label="Runs on vLLM or SGLang"/);
  assert.deepEqual(marks(r).map((m) => [m.id, m.off, m.title]), [["vllm", true, "vLLM: needs Linux with an NVIDIA graphics card and Docker"], ["sglang", true, "SGLang: needs Linux with an NVIDIA graphics card and Docker"]]);
  // MLX: LM Studio and Exo, on a Mac with an Apple chip (more in the MLX test below).
  r = row("Qwen2.5-0.5B-Instruct-4bit");
  assert.deepEqual(marks(r).map((m) => [m.id, m.title]), [["lm-studio", "LM Studio: not on this computer yet; you add MLX models in LM Studio itself"], ["exo", "Exo: not on this computer yet"]]);
  S.os = "win";
  assert.deepEqual(marks(row("Qwen2.5-0.5B-Instruct-4bit")).map((m) => [m.off, m.title]), [[true, "LM Studio: needs a Mac with an Apple chip"], [true, "Exo: needs a Mac with an Apple chip"]]);
  // An engine that answers now counts as here, under either spelling of llama.cpp.
  S.os = "mac"; st.setInstalledEngines([]); st.setEngines([{ label: "llama-cpp", models: [] }]);
  assert.deepEqual(marks(row("Qwen2.5-1.5B-Instruct-GGUF")).map((m) => m.off), [true, true, false]);
  st.setEngines([]);
});

test("no engine is named for a model that doesn't answer in text, a decision model, or one whose kind isn't known", async () => {
  await reset(); await search("flux");
  assert.doesNotMatch(row("FLUX.2-klein-4B-GGUF"), /dcengs|data-eng/);
  await reset(); await search("decision");
  for (const n of ["T-Decision-1-4B-GGUF", "OTel-2.0-Decision-26B-A4B-4bit"]) assert.doesNotMatch(row(n), /dcengs|data-eng/, n);
  assert.match(row("LP-Decision-4B"), /Runs on Ollama, LM Studio or llama\.cpp/, "only 'decision' in its name: an ordinary text model");
  assert.deepEqual(dc.enginesOf({ fmt: "gguf", pipe: "text-generation", known: false }), []);
  assert.deepEqual(dc.enginesOf({ fmt: "gguf", pipe: "text-generation", decision: true }), []);
  assert.deepEqual(dc.enginesOf({ fmt: "gguf", pipe: "text-to-image" }), []);
  assert.deepEqual(dc.enginesOf({ fmt: "", pipe: "text-generation" }), [], "a format nobody named");
  assert.deepEqual(dc.enginesOf({ fmt: "gguf", pipe: "image-text-to-text" }), ["ollama", "lm-studio", "llama.cpp"], "reads images, answers in text");
  assert.deepEqual(dc.enginesOf({ fmt: "gguf", pipe: "" }), ["ollama", "lm-studio", "llama.cpp"], "listed without a tag: offered as the dialog's last step offers it");
  assert.deepEqual(dc.enginesOf({ fmt: "gguf", pipe: "some-new-tag" }), [], "a kind there is no word for: no engine claimed");
});

test("the filter: one chip per engine that can run on this computer; any chosen engine; nothing chosen shows all", async () => {
  await reset(); await search();
  const chips = () => [...page().matchAll(/<button class="chip eng" aria-pressed="(true|false)" data-act="dcEng" data-arg="([^"]+)"/g)].map((m) => [m[2], m[1] === "true"]);
  assert.deepEqual(chips(), [["ollama", false], ["lm-studio", false], ["llama.cpp", false], ["exo", false]], "a Mac: no vLLM or SGLang chip");
  assert.doesNotMatch(page(), /Works with Ollama/);
  const all = names();
  assert.ok(all.includes("Qwen2.5-7B-Instruct") && all.includes("Qwen2.5-0.5B-Instruct-4bit"), "nothing chosen: every format shows");
  UI.acts.dcEng("lm-studio");
  assert.deepEqual(chips().filter(([, on]) => on), [["lm-studio", true]]);
  assert.ok(names().length > 0); assert.deepEqual(names().filter((n) => !/GGUF/.test(n)), ["Qwen2.5-0.5B-Instruct-4bit"], "LM Studio: GGUF rows, and MLX on a Mac with an Apple chip");
  UI.acts.dcEng("exo");
  assert.ok(names().includes("Qwen2.5-0.5B-Instruct-4bit") && names().some((n) => /GGUF/.test(n)), "LM Studio or Exo");
  assert.ok(!names().includes("Qwen2.5-7B-Instruct"), "Safetensors: neither");
  assert.deepEqual(S.dc.eng, ["lm-studio", "exo"], "kept in the engines' order");
  UI.acts.dcEng("lm-studio"); assert.deepEqual(S.dc.eng, ["exo"]);
  assert.deepEqual(names(), ["Qwen2.5-0.5B-Instruct-4bit"]);
  assert.equal(UI.acts.dcEng("__proto__"), false); assert.equal(UI.acts.dcEng("comfyui"), false, "not an engine Discover adds models to");
  assert.deepEqual(S.dc.eng, ["exo"]);
  // Clear filters puts both kinds back.
  S.dc.fits = true; UI.acts.dcClear(); assert.deepEqual([S.dc.fits, S.dc.eng], [false, []]); assert.deepEqual(names(), all);
  // Linux: vLLM and SGLang can run, Exo can't; an engine that can't run here filters nothing in.
  S.os = "linux";
  assert.deepEqual(chips().map(([id]) => id), ["ollama", "lm-studio", "llama.cpp", "vllm", "sglang"]);
  S.dc.eng = ["exo"]; assert.deepEqual(names(), [], "a choice left from another system matches nothing");
  S.dc.eng = ["vllm"]; assert.ok(names().includes("Qwen2.5-7B-Instruct")); assert.deepEqual(names().filter((n) => /GGUF|4bit/.test(n)), []);
  // Windows: the three GGUF engines only.
  S.os = "win"; S.dc.eng = [];
  assert.deepEqual(chips().map(([id]) => id), ["ollama", "lm-studio", "llama.cpp"]);
});

test("the model's window names the engines in words, and says what the others need", async () => {
  await reset(); st.setInstalledEngines(["ollama"]); st.setEngines([]); await search();
  let b = await openModel("Qwen/Qwen2.5-1.5B-Instruct-GGUF");
  assert.match(b, /<div class="dcruns"><span class="sm sub">Runs on<\/span>/);
  assert.match(b, /data-eng="ollama"[^>]*>OL<\/span><span>Ollama<\/span>/);
  assert.match(b, /data-eng="lm-studio"[^>]*>LM<\/span><span>LM Studio <span class="dim">\(not on this computer yet\)<\/span><\/span>/);
  assert.doesNotMatch(b, /dcneeds/);
  S.modal = null; b = await openModel("Qwen/Qwen2.5-7B-Instruct");
  assert.match(b, /vLLM and SGLang need Linux with an NVIDIA graphics card and Docker, so no engine OpenHydra works with on this computer runs it\./);
  S.os = "linux"; b = sheet();
  assert.match(b, /data-eng="vllm"/); assert.doesNotMatch(b, /dcneeds/);
  S.os = "mac"; S.modal = null;
  // An image model's window names no engine here: its own sentence says why.
  await reset(); await search("flux");
  assert.doesNotMatch(await openModel("unsloth/FLUX.2-klein-4B-GGUF"), /dcruns/);
  S.modal = null;
});

test("an engine's mark gets its logo from the app, keeps its own tooltip, and the Engines screen uses the same marks", async () => {
  const logos = readFileSync(new URL("../ui/app/logos.js", import.meta.url), "utf8");
  assert.match(logos, /const ENGINES = source\("eng", SAFE_TOOL\)/);
  assert.match(logos, /key: "engine:" \+ el\.dataset\.eng/, "asked for as engine:<id>");
  assert.match(logos, /if \(!src\.plain\) el\.title = logoTitle/, "the mark's own tooltip stays");
  assert.match(logos, /clearMark\(el, el\.dataset\.eng != null\)/, "also when logos are reset");
  // The stand-in (as the backend) answers engine kinds from what ships in the app, for the engines' ids only.
  const got = await call("tool_logos", { kinds: ["engine:ollama", "engine:llama.cpp", "engine:nope", "ollama", "claude"] });
  assert.deepEqual(Object.keys(got).sort(), ["claude", "engine:llama.cpp", "engine:ollama"]);
  assert.match(got["engine:ollama"].logo, /^data:image\/webp;base64,/);
  S.screen = "engines"; await live.refreshState();
  const eng = plain(str(UI.screens.engines()));
  for (const id of ["ollama", "lm-studio", "llama.cpp", "comfyui", "vllm", "sglang", "exo"]) assert.match(eng, new RegExp(`<span class="mlogo" data-eng="${id.replace(".", "\\.")}">[A-Z]{2}</span>`), id);
  const css = readFileSync(new URL("../ui/app/s-models.css", import.meta.url), "utf8");
  assert.match(css, /\.mlogo\.off\{opacity:\.38;filter:grayscale\(1\)\}/);
  // A mark's own rules never use the `background` shorthand: it would reset the logo's size, and
  // only a corner of the picture would show (seen in the real app, 18 Dec 2026).
  const mine = css.slice(css.indexOf("/* Discover: which engines run a model"));
  assert.ok(mine.length > 100); assert.doesNotMatch(mine, /background:/);
  assert.match(mine, /\.mlogo\.xs:not\(\.img\)[^{]*\{background-color:/);
});

// LM Studio runs MLX models on a Mac with an Apple chip (owner, 18 Dec 2026; LM Studio's documentation,
// "Run llama.cpp (GGUF) or MLX models"). The app doesn't add them to it (`lms import` takes one file;
// an MLX model is a folder): the person does, in LM Studio. One rule for the list, the filter and the window.
const MLX = "mlx-community/Qwen2.5-0.5B-Instruct-4bit", MLXN = "Qwen2.5-0.5B-Instruct-4bit";
const intel = () => { live.boot.system = { ...MAC, arch: "x86_64" }; };
test("MLX: LM Studio is listed beside Exo on a Mac with an Apple chip, and dimmed with the reason elsewhere", async () => {
  await reset(); st.setInstalledEngines(["lm-studio"]); st.setEngines([]); await search();
  assert.match(row(MLXN), /aria-label="Runs on LM Studio or Exo"/);
  assert.deepEqual(marks(row(MLXN)), [
    { id: "lm-studio", off: false, title: "LM Studio: on this computer; you add MLX models in LM Studio itself" },
    { id: "exo", off: true, title: "Exo: not on this computer yet" }]);
  // The same LM Studio, for a GGUF row: the app adds it, so nothing about adding it yourself.
  assert.deepEqual(marks(row("Qwen2.5-1.5B-Instruct-GGUF")).find((m) => m.id === "lm-studio"), { id: "lm-studio", off: false, title: "LM Studio: on this computer" });
  // An Intel Mac, Windows, Linux: dimmed, and why; LM Studio is still lit for GGUF.
  for (const os of ["intel", "win", "linux"]) {
    if (os === "intel") intel(); else { live.boot.system = MAC; S.os = os; }
    assert.deepEqual(marks(row(MLXN)).map((m) => [m.id, m.off, m.title]), [["lm-studio", true, "LM Studio: needs a Mac with an Apple chip"], ["exo", true, "Exo: needs a Mac with an Apple chip"]], os);
    assert.deepEqual(marks(row("Qwen2.5-1.5B-Instruct-GGUF")).find((m) => m.id === "lm-studio").off, false, os);
  }
  // No engine for an MLX model of another kind, a decision model, or one not known yet.
  for (const r of [{ fmt: "mlx", pipe: "text-to-image" }, { fmt: "mlx", pipe: "text-generation", decision: true }, { fmt: "mlx", pipe: "text-generation", known: false }]) assert.deepEqual(dc.enginesOf(r), [], JSON.stringify(r));
  assert.deepEqual(dc.enginesOf({ fmt: "mlx", pipe: "text-generation" }), ["lm-studio", "exo"]);
});

test("MLX: the LM Studio chip matches MLX rows only where LM Studio can run them", async () => {
  await reset(); st.setInstalledEngines([]); st.setEngines([]); await search();
  S.dc.eng = ["lm-studio"];
  assert.ok(names().includes(MLXN), "an Apple-chip Mac");
  assert.ok(!names().includes("Qwen2.5-7B-Instruct"), "Safetensors: not LM Studio");
  for (const os of ["intel", "win", "linux"]) {
    if (os === "intel") intel(); else { live.boot.system = MAC; S.os = os; }
    assert.ok(!names().includes(MLXN), os); assert.ok(names().some((n) => /GGUF/.test(n)), os);
    // The chip is offered everywhere (for GGUF), with its plain tooltip.
    assert.match(page(), /data-act="dcEng" data-arg="lm-studio" title="Show only models LM Studio runs\. LM Studio is not on this computer yet\."/, os);
  }
  S.dc.eng = [];
});

test("MLX: the window says LM Studio runs it and that the person adds it there; elsewhere what it needs", async () => {
  await reset(); st.setInstalledEngines(["lm-studio"]); st.setEngines([]); await search();
  let b = await openModel(MLX);
  assert.match(b, /data-eng="lm-studio"[^>]*>LM<\/span><span>LM Studio<\/span>/);
  assert.match(b, /data-eng="exo"[^>]*>EX<\/span><span>Exo <span class="dim">\(not on this computer yet\)<\/span>/);
  assert.match(b, /<span class="sm dim dcneeds">OpenHydra adds only GGUF files to LM Studio: you add this one in LM Studio itself\.<\/span>/);
  // A GGUF model's window: no such sentence.
  S.modal = null; assert.doesNotMatch(await openModel("Qwen/Qwen2.5-1.5B-Instruct-GGUF"), /dcneeds|add this one in LM Studio/);
  S.modal = null; await openModel(MLX);
  for (const os of ["intel", "win", "linux"]) {
    if (os === "intel") intel(); else { live.boot.system = MAC; S.os = os; }
    b = sheet();
    assert.match(b, /<span class="sm dim dcneeds">LM Studio and Exo need a Mac with an Apple chip, so no engine OpenHydra works with on this computer runs it\.<\/span>/, os);
    assert.doesNotMatch(b, /add this one in LM Studio/, os);
    assert.deepEqual(marks(b).find((m) => m.id === "lm-studio"), { id: "lm-studio", off: true, title: "LM Studio: needs a Mac with an Apple chip" }, os);
  }
  S.modal = null;
});

test("MLX: after the download, the last step says how to add it in LM Studio, only where LM Studio is and can run it", async () => {
  const ready = async () => { UI.acts.dcOpen(MLX); await wait(15); await UI.acts.dcPick(); await wait(5); return sheet(); };
  const line = (t) => sheet().split(/<div class="dcrow/).find((x) => x.includes(`<b>${t}</b>`)) || "";
  const titles = () => [...sheet().matchAll(/<div class="dcrow(?: ok)?">.*?<b>(.*?)<\/b>/gs)].map((m) => m[1]);
  await reset(); mk.installedEngines = ["lm-studio"]; await live.refreshEngines(); await search(); await ready();
  assert.deepEqual(titles(), ["Add it in LM Studio"]);
  const l = line("Add it in LM Studio");
  assert.match(l, /<span class="n">1<\/span>/);
  assert.match(l, /<small>OpenHydra adds only GGUF files to LM Studio\. In LM Studio, open Discover, search for this name and download it there\. LM Studio keeps its own copy, so it downloads 290 MB again\.<\/small>/);
  assert.match(l, /<code class="code one">mlx-community\/Qwen2\.5-0\.5B-Instruct-4bit<\/code><button class="ib sm" data-act="copy" data-arg="mlx-community\/Qwen2\.5-0\.5B-Instruct-4bit"/);
  assert.doesNotMatch(l, /dcLm|dcAdd/, "nothing the app would do itself");
  // With Exo's command too: LM Studio first, as in the list.
  mk.dcRows = [{ id: "exo", how: "", command: "EXO x" }]; S.modal = null; dc.forgetDiscover(); await search(); await ready();
  assert.deepEqual(titles(), ["Add it in LM Studio", "Run it in Exo"]);
  // LM Studio not on this computer: not offered (as for GGUF).
  await reset(); mk.installedEngines = []; await live.refreshEngines(); await search(); await ready();
  assert.doesNotMatch(sheet(), /Add it in LM Studio/); assert.match(sheet(), /<b>Load it in an engine<\/b>/);
  // An Intel Mac with LM Studio: it can't run MLX there.
  await reset(); mk.installedEngines = ["lm-studio"]; await live.refreshEngines(); intel(); await search(); await ready();
  assert.doesNotMatch(sheet(), /Add it in LM Studio/);
  // A GGUF version: the app adds it itself, as before.
  await reset(); mk.installedEngines = ["lm-studio"]; await live.refreshEngines(); await search();
  UI.acts.dcOpen("Qwen/Qwen2.5-1.5B-Instruct-GGUF"); await wait(15); await UI.acts.dcPick(); await wait(5);
  assert.ok(titles().includes("Add it to LM Studio")); assert.ok(!titles().includes("Add it in LM Studio"));
  S.modal = null; delete mk.dcRows; mk.installedEngines = undefined;
});
