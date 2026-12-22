// Engines: the apps on this computer that run models (Ollama, LM Studio, llama.cpp, vLLM, SGLang,
// ComfyUI, Exo, …). OpenHydra shares what they run; it does not replace them.
//
// Live: what the backend finds (detect_engines_now, installed_engines, kept in ../state.js by
// live.js), starting the engines that start without a model (run_engine), installing one
// (install_plan, then install_engine, which asks in a native dialog and reports progress as
// `install://progress` events), the address of any other server (settings.engine_kind and
// engine_endpoint, saved with save_settings), and this computer's hardware (system_info).
// The share screen owns sharing: this one only links to it.
import { html } from "../html.js";
import { call, mockInstallCbs } from "../bridge.js";
import { state, engines, installedEngines, engineServices, deviceName } from "../state.js";
import { emit } from "../bus.js";
import { fmtGB } from "../format.js";
import { displayModelName } from "../models.js";
import { S, UI, defaults, render, toast, errorToast, failToast, isCancelled } from "./core.js";
import { mname, ic, pill, tech, fld, setrow, note, moreLine, moreP, code, swAct, segAct, planned, plannedInline, plannedScreen, plannedTag, plural, mlogo, hidePlanned } from "./kit.js";
import { boot, refreshState, refreshEngines } from "./live.js";
import { budget, fitOf, fitPill, engineFitPill, elsewhere, engineMemory, sizeOfModel } from "./fit.js";
import { sizeWords, ownRun, offeredNow } from "./s-discover.js";

/** The install dialog's state. stage: plan | run | done | fail | cancel; pct null = no percentage known; model: also download the first model offered (only when chosen). */
const freshInst = (id = null) => ({ id, stage: "plan", pct: null, cli: false, model: false, plan: null, err: "", busy: false, head: "", msg: "", log: [] });
defaults({ inst: freshInst(), custEngine: null, custKind: null, custErr: "", engMore: {}, engBusy: "", engScan: false });

// ── the engines OpenHydra knows ──
// `id` is the label detect_engines_now / installed_engines / install_plan use ("llama.cpp", not
// "llama-cpp"). `auto`: run_engine can start it (it needs no model argument). `how`: what the user
// runs to start one that does (the same commands run_engine's own refusals name).
const CATALOG = [
  { id: "ollama", n: "Ollama", l: "OL", d: "General-purpose local models.", port: 11434, auto: true, site: "https://ollama.com/download" },
  { id: "lm-studio", n: "LM Studio", l: "LM", d: "MLX-optimised models on Apple silicon.", port: 1234, auto: true, site: "https://lmstudio.ai" },
  { id: "llama.cpp", n: "llama.cpp", l: "LC", d: "Lightweight GGUF runtime.", port: 8080, why: "It needs a model to start. Run this; it shows as running once it answers.", how: "llama-server -m <model.gguf>", site: "https://github.com/ggml-org/llama.cpp" },
  { id: "comfyui", n: "ComfyUI", l: "CU", d: "Images, audio and video through workflows.", port: 8188, why: "Open ComfyUI, or run this in its folder. It shows as running once it answers.", how: "comfy launch", site: "https://www.comfy.org" },
  { id: "vllm", n: "vLLM", l: "VL", d: "High-throughput serving. Needs Python and a GPU.", port: 8000, why: "It needs a model to start. Run this; it shows as running once it answers.", how: "vllm serve <model>", site: "https://docs.vllm.ai" },
  { id: "sglang", n: "SGLang", l: "SG", d: "High-throughput serving. Needs Linux and an NVIDIA GPU.", port: 30000, why: "It needs a model to start. Run this; it shows as running once it answers.", how: "sglang serve <model>", site: "https://github.com/sgl-project/sglang" },
  { id: "exo", n: "Exo", l: "EX", d: "Split big models across your own devices.", port: 52415, why: "Open Exo, or run this in its environment. It shows as running once it answers.", how: "exo", site: "https://github.com/exo-explore/exo" },
];
// Ids other screens may use (the prototype's, and the settings' engine kind).
const CANON = { llamacpp: "llama.cpp", "llama-cpp": "llama.cpp", lmstudio: "lm-studio" };
const canon = (id) => CANON[id] || id || "";
const known = (id) => CATALOG.find((e) => e.id === id);
const nameOf = (id) => known(id)?.n || id || "the engine";

// Settings › engine: the saved kind (the agent's --engine-kind value) and each kind's usual address.
const kindOf = (id) => (id === "llama.cpp" ? "llama-cpp" : id);
const KIND_NAME = { ollama: "Ollama", vllm: "vLLM", sglang: "SGLang", "lm-studio": "LM Studio", "llama-cpp": "llama.cpp", exo: "Exo", comfyui: "ComfyUI" };
const ENDPOINTS = { ollama: "http://127.0.0.1:11434", vllm: "http://127.0.0.1:8000", sglang: "http://127.0.0.1:30000", "lm-studio": "http://127.0.0.1:1234", "llama-cpp": "http://127.0.0.1:8080", exo: "http://127.0.0.1:52415", comfyui: "http://127.0.0.1:8188" };
// The kinds save_settings accepts. "vllm" is the agent's plain OpenAI-compatible adapter.
const KINDS = [["vllm", "vLLM, or another OpenAI-compatible server"], ["sglang", "SGLang"], ["lm-studio", "LM Studio"], ["llama-cpp", "llama.cpp"], ["ollama", "Ollama"], ["exo", "Exo"], ["comfyui", "ComfyUI"]];
const OPENAI_KINDS = new Set(["vllm", "sglang", "lm-studio", "llama-cpp"]);

// ── settings this screen saves (as the settings form does: the whole object, with the change) ──
// Changes waiting for save_settings to finish: shown over the saved values, so the 2.5 s state read
// can't flip a control back while its save is in flight.
const pending = {};
const cfg = () => ({ ...(state?.settings || {}), ...pending });
const APPLIES = { engine_kind: "sharing", engine_endpoint: "sharing", engine_autostart: "start" };
async function saveSetting(patch, onError = null) {
  // Never save before the first state read: the payload would reset every other setting.
  if (!state?.settings) { toast("Still loading: try again in a moment"); return false; }
  Object.assign(pending, patch);
  const settings = { ...state.settings, ...pending, device_name: deviceName };
  let ok = false;
  try {
    await call("save_settings", { settings });
    ok = true;
    const when = new Set(Object.keys(patch).map((k) => APPLIES[k]));
    if (when.has("sharing") && state?.provider?.status?.running) toast("Saved · restart sharing to apply", { ms: 9000, act: "engineRestartSharing", actLabel: "Restart sharing" });
    else if (when.has("start")) toast("Saved · applies the next time sharing starts");
    else toast("Saved");
  } catch (e) { if (onError && !isCancelled(e)) onError(e); else failToast("Save failed", e); }
  await refreshState().catch(() => {});
  for (const k of Object.keys(patch)) if (pending[k] === patch[k]) delete pending[k];
  return ok;
}

// ── this computer ──
function hwLine(s) {
  if (!s) return "";
  // A part that isn't known is left out ("Unknown CPU · —" on Windows, live test 10 Dec, C D8).
  const cpu = s.cpu && !/^unknown( cpu)?$/i.test(String(s.cpu).trim()) ? s.cpu : "";
  const bits = [cpu, +s.ram_bytes > 0 ? fmtGB(s.ram_bytes) : ""].filter(Boolean);
  const g = (s.gpus || [])[0];
  if (g) {
    if (g.unified) { const m = (String(g.name || "").match(/\((\d+-core GPU)\)/) || [])[1]; bits.push(m ? m + " · unified memory" : "unified memory"); }
    else bits.push(String(g.name || "") + (g.vram_bytes ? " " + fmtGB(g.vram_bytes) : ""));
  }
  return bits.filter(Boolean).join(" · ");
}
/**
 * How much model this computer holds, in bytes: `well` runs comfortably, up to `max` fits tightly.
 * A rule of thumb from the memory system_info reports: a little over half of unified memory (the
 * system needs the rest), most of a graphics card's own memory, half of plain memory without one.
 */
function canRun() {
  const b = budget();
  if (!b) return "";
  const gb = fmtGB(b.well);
  return b.kind === "unified" ? `Runs models up to about ${gb} well. Larger ones fit tightly or not at all.`
    : b.kind === "gpu" ? `Runs models up to about ${gb} on the graphics card.`
    : `No graphics card was found. Models up to about ${gb} fit in memory and run on the processor.`;
}
function hardware() {
  const s = boot.system;
  const sys = s ? [s.os, s.arch].filter(Boolean).join(" · ") : "";
  const line = !s ? (state ? "This device's hardware couldn't be read" : "Detecting hardware…") : hwLine(s) || sys;
  const can = canRun();
  return html`<div class="panel pad row wide">${ic("cpu", "lg")}<div class="grow"><b>${line}</b>${can ? html`<div class="sm sub">${can}</div>` : ""}</div>${sys ? tech(html`<span class="sm mono dim">${sys}</span>`) : ""}</div>`;
}

// ── what installing each engine would do here (for the cards: can it be installed at all) ──
let plans = {}, plansAt = 0, plansBusy = false;
async function loadPlans() {
  if (plansBusy) return;
  plansBusy = true;
  const out = {};
  await Promise.all(CATALOG.map(async (e) => {
    try { out[e.id] = await call("install_plan", { engine: e.id, accel: null, variant: null }); } catch { /* said when Install is pressed */ }
  }));
  plans = out; plansAt = Date.now(); plansBusy = false;
  render();
}

// ── the cards ──
const WHY_FETCH = "Choosing and downloading models from here is planned. Use the engine's own download for now.";
const WHY_WORKFLOWS = "Choosing ComfyUI's workflow folder in the app is planned. The command line has it: --comfyui-workflow-dir.";
/** An engine's models as { id, size }: size 0 when its engine doesn't report one. */
const modelsOf = (d) => (d?.models || []).map((m) => { const id = typeof m === "string" ? m : String(m?.engine_ref || m?.id || ""); return { id, size: sizeOfModel(id) }; });
/** One of engine `e`'s models: its fit is the engine's own when the engine runs on other hardware (fit.js › fitOfEngine). */
function modelRow(m, e) {
  return html`<div class="row nw tight sm">${mlogo(m.id, "sm")}${mname(m.id, { cls: "grow" })}${m.size ? html`<span class="xs dim">${fmtGB(m.size)}</span>` : ""}${engineFitPill(e.id, m.size, e.n)}${e.id === "comfyui" ? pill("Image", "") : ""}</div>`;
}
/**
 * What the engine's own memory figures tell, in one or two short sentences (18 Dec 2026); "" when
 * they tell nothing new. Said only when it is clear (fit.js › elsewhere): what the engine has and
 * that it runs on other hardware; and, for Ollama, a listed model loaded only partly on the graphics
 * card. Read on this computer only; not a check of the engine.
 */
export function memoryWords(e, ms) {
  const m = engineMemory(e.id);
  if (!m) return [];
  const out = [], n = e.n, why = elsewhere(e.id);
  const devs = Array.isArray(m.devices) ? m.devices : [];
  if (why && devs.length) {
    const total = devs.reduce((a, d) => a + (+d.ram_bytes || 0), 0), all = devs.every((d) => +d.ram_bytes > 0);
    const chip = devs.length === 1 && devs[0].chip ? String(devs[0].chip) : "";
    if (devs.length > 1) out.push(all ? `${n} reports ${devs.length} devices with ${fmtGB(total)} of memory together.` : `${n} reports ${devs.length} devices.`);
    else out.push(total ? `${n} reports a device with ${fmtGB(total)} of memory${chip ? ` (${chip})` : ""}.` : `${n} reports a device with an ${chip} chip.`);
    out.push(devs.length > 1 ? `Its models run on more than this device, so “fits this device” doesn't describe them.` : `That isn't this device, so “fits this device” doesn't describe its models.`);
  } else if (why) {
    const cards = Array.isArray(m.cards) ? m.cards : [], vram = cards.reduce((a, c) => a + (+c.vram_bytes || 0), 0);
    const cw = !cards.length ? "" : cards.length === 1 ? `a graphics card with ${fmtGB(vram)}` : `${cards.length} graphics cards with ${fmtGB(vram)} together`;
    const has = [+m.ram_bytes > 0 ? `${fmtGB(m.ram_bytes)} of memory` : "", cw].filter(Boolean).join(" and ");
    out.push(`${n} reports ${has}.`);
    out.push(`It runs on other hardware, so “fits this device” doesn't describe its models.`);
  }
  // Ollama: only its listed models (the backend names no other).
  const ids = new Set(ms.map((x) => x.id));
  const partly = (Array.isArray(m.partly_on_processor) ? m.partly_on_processor : []).filter((x) => ids.has(x)).map((x) => displayModelName(x));
  if (partly.length === 1) out.push(`${partly[0]} runs partly on the processor, so it is slower.`);
  else if (partly.length === 2) out.push(`${partly[0]} and ${partly[1]} run partly on the processor, so they are slower.`);
  else if (partly.length > 2) out.push(`${partly.length} loaded models run partly on the processor, so they are slower.`);
  return out;
}
/** Where to get a model for an engine that has none: Discover adds to Ollama (not in a private deployment). */
const findable = (id) => id === "ollama" && state?.settings?.public_network !== false;
const FIND = html`<button class="btn sm out" data-act="go" data-arg="models|modelTab=discover">Find a model</button>`;
/** A reason that ends in a command, as [, words, command]: the command is shown apart, to copy. */
const askOf = (why) => /^(.+?):? `([^`]+)`$/s.exec(why || "");
function engineCard(e, d, c) {
  const running = !!d, onDisk = installedEngines.includes(e.id);
  const st = running ? "running" : onDisk ? "installed" : "none";
  const kind = c.engine_kind || "auto", custom = !!(c.engine_endpoint || "").trim();
  const badge = st === "running" ? pill("Running", "ok") : st === "installed" ? pill("Installed, not running", "warn") : pill("Not installed", "");
  const tag = kind !== "auto" && kind === kindOf(e.id) && !custom ? "Chosen for sharing" : kind === "auto" && e.id === "ollama" && running ? "Default" : "";
  const ms = modelsOf(d), all = !!S.engMore[e.id];
  // Linux: installed as a system service (engine_services). OpenHydra never starts a second copy
  // beside it, so a stopped one gets the command to start it instead of Start (12 Dec 2026).
  const svc = st === "installed" ? engineServices[e.id] : null;
  const bits = [];
  if (S.adv && st !== "none") bits.push(html`<span class="mono dim">${running ? String(d.url || "").replace(/^https?:\/\//, "") : "127.0.0.1:" + e.port}</span>`);
  if (running) bits.push(html`<span>${plural(ms.length, "model")}</span>`);
  // Only while it isn't running: beside "Running" it would read as if it weren't.
  if (e.auto && st === "installed" && c.engine_autostart && !svc) bits.push(html`<span class="sub">can be started for you</span>`);
  const facts = bits.length ? html`<div class="row tight sm">${bits.map((b, i) => (i ? html`·${b}` : b))}</div>` : "";
  const mem = memoryWords(e, ms);   // only a running engine is in `engines`
  const memNote = mem.length ? html`<span class="sm sub" data-engmem="${e.id}">${mem.join(" ")}</span>` : "";
  const list = !ms.length ? "" : html`<div class="col tight engm">${(all ? ms : ms.slice(0, 4)).map((m) => modelRow(m, e))}${ms.length > 4 ? html`<button class="lnk sm" style="align-self:flex-start" data-act="engineMore" data-arg="${e.id}">${all ? "Show fewer" : "Show all " + ms.length}</button>` : ""}</div>`;
  const hint = svc ? html`<span class="sm sub">${svc.text}</span>${svc.command ? html`<span class="sm sub">Start the service with this command. ${e.n} shows as running once it answers.</span>${code(svc.command, true)}` : ""}`
    : st === "installed" && !e.auto && e.how ? (plans[e.id]?.start_command ? html`<span class="sm sub">It is installed as a Docker image and needs a model to start. Download the model in Models › Discover, put its Hugging Face name in place of &lt;hf-model&gt;, and run this. It shows as running once it answers.</span>${code(plans[e.id].start_command, true)}`
      : html`<span class="sm sub">${e.why}</span>${code(e.how, true)}`) : "";
  const comfy = e.id === "comfyui" && st !== "none" ? html`<div class="sm sub">${moreLine("engines.comfy-note", "The app finds its Stable Diffusion checkpoints as image models.", "Workflow files, for other images, audio and video, need the command line for now.", "ComfyUI's models")}</div>` : "";
  // The one Discover started: it ends with the app, and is stopped here too.
  const mine = e.id === "llama.cpp" ? ownRun() : null;
  const started = mine ? html`<span class="sm sub">${mine.state === "starting" ? `Starting ${mine.model}…` : mine.state === "finishing" ? `Giving ${mine.answers} answer${mine.answers === 1 ? "" : "s"} to others; it stops after that.` : mine.state === "stopping" ? "Stopping…" : `Started from Discover. It runs until you stop it or quit OpenHydra.${offeredNow(mine.model) ? " Stopping it ends the sharing first." : ""}`}</span>` : "";
  const stopOwn = mine && mine.state !== "stopping" ? html`<button class="btn sm gh" data-act="engineRunStop" data-arg="${mine.state === "finishing" ? "now" : ""}">${mine.state === "finishing" ? "Stop now" : mine.state === "starting" ? "Cancel" : "Stop"}</button>` : "";
  const p = st === "none" ? plans[e.id] : null;
  const blocked = !!p && !p.already_installed && (!!p.blocker || !p.supported);
  const nope = blocked ? p.blocker || `No one-click installer for ${e.n} yet.` : "";
  const ask = askOf(nope);
  const installing = S.inst.id === e.id && S.inst.stage === "run";
  const btn = st === "running" ? html`${ms.length || !findable(e.id) ? html`<button class="btn sm out" data-act="go" data-arg="share">Share its models</button>` : FIND}${plannedInline(html`<button class="btn sm gh">Get models</button>`, WHY_FETCH)}`
    : st === "installed" ? (!e.auto || svc ? "" : S.engBusy === e.id ? html`<button class="btn sm pri" disabled>Starting…</button>` : html`<button class="btn sm pri" data-act="engineRun" data-arg="${e.id}">Start</button>`)
    : !e.site ? ""
    : installing ? html`<button class="btn sm out" data-act="modal" data-arg="${"engineinstall|" + e.id}"><span class="spin"></span>Installing…</button>`
    : html`<button class="btn sm ${blocked ? "out" : "pri"}" data-act="engineInstall" data-arg="${e.id}">Install</button>`;
  const flow = e.id === "comfyui" && st !== "none" ? plannedInline(html`<button class="btn sm gh">Workflow folder…</button>`, WHY_WORKFLOWS) : "";
  return html`<div class="panel pad col"><div class="row nw"><span class="mlogo" data-eng="${e.id}">${e.l}</span><div class="col tight grow" style="gap:0"><b>${e.n}</b>${tag ? html`<span class="xs dim">${tag}</span>` : ""}</div>${badge}</div><span class="sm sub">${e.d}</span>
    ${facts}${list}${memNote}${mine ? started : hint}${comfy}${ask ? html`<span class="sm sub">${ask[1]}.</span>${code(ask[2], true)}` : nope ? html`<div class="sm" style="color:var(--warn)">${nope}</div>` : ""}
    <div class="row tight" style="margin-top:auto">${btn}${stopOwn}${flow}</div></div>`;
}
// OpenHydra's own engine. The app's backend has no command that starts or reports it (the agent's
// command line does, on Apple silicon: --engine-kind mlx-swift), so the whole card is the design.
function builtinCard() {
  const mac = boot.system ? boot.system.os === "macos" : S.os === "mac";
  const d = mac ? "OpenHydra’s own engine for Apple silicon Macs. Not in the app yet: it is currently a separate build, started from the command line with a model folder."
    : "OpenHydra’s own engine. Not in the app yet: on Apple silicon Macs it is a separate build, started from the command line; for Windows and Linux it is planned.";
  return planned(html`<div class="panel pad col"><div class="row nw"><span class="mlogo" style="background:var(--brand);color:var(--brand-ink)">OH</span><div class="col tight grow" style="gap:0"><b>Built-in engine</b></div></div><span class="sm sub">${d}</span>
    <div class="row tight sm">${pill(mac ? "Apple MLX" : "mistral.rs", mac ? "br" : "")}<span class="sub">one answer at a time</span></div>
    <div class="row tight" style="margin-top:auto"><button class="btn sm out">Add a model</button></div></div>`, "The built-in engine can't be started or seen from the app yet");
}
function customCard(c) {
  const kind = c.engine_kind || "auto", ep = (c.engine_endpoint || "").trim();
  const on = kind !== "auto" && !!ep;
  return html`<div class="panel pad col"><div class="row nw"><span class="mlogo">AI</span><div class="col tight grow" style="gap:0"><b>Other OpenAI-compatible server</b>${on ? html`<span class="xs dim">Chosen for sharing</span>` : ""}</div>${on ? pill("Address set", "ok") : pill("Not set", "")}</div><span class="sm sub">Any server that speaks the OpenAI API, at an address you give.</span>
    ${on ? html`<div class="row tight sm" style="overflow-wrap:anywhere"><span class="mono">${ep}</span>·<span class="sub">${KIND_NAME[kind] || kind}</span></div>` : ""}
    <div class="row tight" style="margin-top:auto"><button class="btn sm out" data-act="engineCustom">${on ? "Change address" : "Add address"}</button></div></div>`;
}

UI.screens.engines = () => {
  if (!plansAt && !plansBusy) loadPlans();   // async: paints again when the answers are in
  const c = cfg(), kind = c.engine_kind || "auto", ep = (c.engine_endpoint || "").trim();
  const det = Object.fromEntries(engines.map((e) => [e.label, e]));
  // An engine the backend found that isn't in the list above still gets a card.
  const others = engines.filter((e) => !known(e.label)).map((e) => ({ id: e.label, n: e.label, l: String(e.label).slice(0, 2).toUpperCase(), d: "An engine OpenHydra found answering on this device." }));
  const cards = [...CATALOG, ...others].map((e) => engineCard(e, det[e.id], c));
  cards.splice(1, 0, builtinCard());
  const only = kind === "auto" ? "" : note("info", "info", html`<b>Sharing uses ${KIND_NAME[kind] || kind} only</b>${ep ? html`, at <span class="mono">${ep}</span>` : ""}.`, html`<button class="btn sm out" data-act="engineAuto">Use every engine found</button>`, "Models of the other engines found here aren't shared while this is set.", "engines.only-note");
  return html`<div class="pg"><div class="ph"><div><h2>Engines</h2>${moreP("engines.intro", "Apps on this device that run models.", "OpenHydra shares what they run; it does not replace them.", { name: "the Engines screen" })}</div><span class="grow"></span><button class="btn sm out" data-act="engineRescan" ${S.engScan ? html`disabled` : ""}>${ic("redo")}Rescan</button></div>
    ${only}${hardware()}
    <div class="gauto engrid">${cards}${customCard(c)}</div>
    <div class="g2"><div class="panel pad col"><h3>Adding models</h3>${moreP("engines.adding-models", "Download models with your engine: for example the command below, or LM Studio's model search.", "They appear in Share models, where you choose which to share.", { cls: "sm sub", name: "adding models" })}${code("ollama pull qwen2.5:7b", true)}${hidePlanned() ? "" : html`<button class="btn sm out" style="align-self:flex-start" data-act="modal" data-arg="enginemodels|ollama">Models that fit this device${plannedTag()}</button>`}</div>
    <div class="panel pad col">${planned(html`<div class="col tight"><h3>Also looked for</h3><span class="sm sub">Other engines OpenHydra will detect: Unsloth, Lemonade, Jan, GPT4All, LocalAI. None found on this device.</span></div>`, "Detecting these engines is planned")}${setrow("Start the engine if it is not running", "Starts Ollama or LM Studio when sharing starts and no engine is answering.", swAct(!!c.engine_autostart, "engineAutostart", "", "Start the engine if it is not running", !state?.settings))}</div></div></div>`;
};

// ── installing an engine ──
const tauriEvent = window.__TAURI__?.event;
/** Listen to install progress; returns the function that stops listening. The app's event bus when there is one, else the browser preview's. */
function onInstallProgress(cb) {
  if (tauriEvent?.listen) {
    let un = null, dead = false;
    tauriEvent.listen("install://progress", (e) => cb(e.payload)).then((u) => { if (dead) u(); else un = u; });
    return () => { dead = true; if (un) un(); };
  }
  mockInstallCbs.push(cb);
  return () => { const i = mockInstallCbs.indexOf(cb); if (i >= 0) mockInstallCbs.splice(i, 1); };
}
let planSeq = 0, stopListening = null;
/** Read what the install would do, for the dialog (again when the app / command-line choice changes). */
async function loadPlan() {
  const i = S.inst, seq = ++planSeq;
  i.busy = true; i.plan = null; i.err = "";
  try { const p = await call("install_plan", { engine: i.id, accel: null, variant: i.cli ? "cli" : null }); if (seq !== planSeq) return; i.plan = p; }
  catch (e) { if (seq !== planSeq) return; i.err = String(e); }
  i.busy = false;
  render();
}
const logLine = (kind, text) => { const l = S.inst.log; l.push([kind, String(text)]); if (l.length > 500) l.splice(0, l.length - 500); };
function finishInstall(stage, msg) {
  const i = S.inst;
  if (stopListening) { stopListening(); stopListening = null; }
  i.stage = stage; i.msg = String(msg || ""); i.pct = null;
  logLine(stage === "done" ? "done" : "error", i.msg);
  const open = S.modal?.name === "engineinstall";
  if (stage === "done") {
    emit("refresh-engines");   // the engine list is read again (live.js)
    loadPlans();
    if (!open) toast(`${nameOf(i.id)} installed`);
  } else if (stage === "fail" && !open) errorToast(`Installing ${nameOf(i.id)} failed: ${i.msg}`);
  S._toBottom = true;
  render();
}
function onProgress(ev) {
  const i = S.inst;
  if (!ev || i.stage !== "run" || ev.engine !== i.id) return;
  const m = String(ev.message || "");
  if (ev.kind === "done") return finishInstall("done", m);
  if (ev.kind === "error") return finishInstall(/^install cancelled$/i.test(m) ? "cancel" : "fail", m);
  // A phase is the engine's own tool at work (no percentage); a download tick may carry one.
  if (ev.kind === "phase") { i.pct = null; i.head = m === "downloading" ? "Downloading…" : m === "installing" ? "Installing…" : m; logLine("phase", m); }
  else if (ev.kind === "download") { i.pct = typeof ev.percent === "number" ? ev.percent : null; i.head = "Downloading: " + m; }
  else if (ev.kind === "log") logLine("log", m);
  S._toBottom = true;
  render();
}
/** What an install ends with, its commands (between backticks): a long one in a box of its own, with Copy. */
const withCommands = (msg) => String(msg).split("`").map((t, i, all) => {
  const boxed = (x) => x?.length > 40;
  if (i % 2) return boxed(t) ? code(t) : html`<span class="mono">${t}</span>`;
  // The full stop after a command isn't left alone on the line under its box.
  return i && boxed(all[i - 1]) ? t.replace(/^\.\s*/, "") : t;
});
/** What comes next once it is installed. */
function afterInstall(id) {
  const has = modelsOf(engines.find((x) => x.label === id)).length > 0;
  if (id !== "ollama" || has) return " Models it serves appear in Share models, where you choose who can use them.";
  return findable(id) ? " It has no model yet: find one in Models › Discover, then add it to Ollama there." : " It has no model yet. The Engines screen has the command that downloads one.";
}
const LOGMARK = { phase: html`<span class="d">▸</span> `, done: html`<span class="p">✓</span> `, error: html`<span class="e">✗</span> ` };
const logView = (i) => html`<div class="term" data-scroll="instlog" data-bottom style="min-height:110px;max-height:150px">${i.log.map(([k, m]) => html`${LOGMARK[k] || ""}${m}
`)}</div>`;

UI.modals.engineinstall = (arg) => {
  let id = canon(arg) || S.inst.id;
  // Opened by name from another screen: start from the plan (unless an install is under way: show that one).
  if (id && S.inst.id !== id) { if (S.inst.stage === "run") id = S.inst.id; else { S.inst = freshInst(id); loadPlan(); } }
  const e = known(id); if (!e) return null;
  const i = S.inst, p = i.plan;
  const site = e.site ? html`<button class="btn sm gh" data-act="engineSite" data-arg="${e.id}">Download page ${ic("ext", "sm")}</button>` : "";
  const closeBtn = (label) => html`<button class="btn sm pri" data-act="close">${label}</button>`;
  let b, f;
  if (i.stage === "plan") {
    const ready = !!p && !p.already_installed && !p.blocker && p.supported;
    if (i.busy || (!p && !i.err)) b = html`<div class="row"><span class="spin"></span><span>Checking…</span></div>`;
    else if (i.err) b = note("bad", "warn", html`<b>Could not plan the install.</b> ${i.err}`);
    else if (p.already_installed) b = note("", "info", html`<b>${e.n} is already installed.</b> Nothing to do.`);
    else if (askOf(p.blocker)) b = html`<p class="sm">${askOf(p.blocker)[1]}.</p>${code(askOf(p.blocker)[2], true)}`;
    else if (p.blocker) b = html`${note("warn", "warn", html`<b>Can't install ${e.n} here.</b> ${p.blocker}`)}${p.summary ? html`<p class="sm sub">${p.summary}</p>` : ""}`;
    else if (!p.supported) b = html`${note("", "info", html`<b>No one-click installer for ${e.n} yet.</b> ${p.summary}`)}`;
    else b = html`<dl class="kv"><dt>What</dt><dd>${e.n}${i.cli ? " (command-line only)" : ""}</dd><dt>How</dt><dd>${p.summary}</dd></dl>
      ${p.cli_available ? fld("Kind", segAct("inst.cli", i.cli ? "cli" : "app", "engineInstallKind", [["app", "Desktop app"], ["cli", "Headless CLI"]])) : ""}
      ${p.verified ? "" : note("warn", "warn", "This installer has not been verified on your system yet. It may take a few minutes and could fail.")}
      ${p.first_model ? setrow("Also download a first model", html`${p.first_model.name}, ${sizeWords(p.first_model.bytes)}, from Ollama's library.${findable(e.id) ? " Or choose one later in Models › Discover." : ""} ${fitPill(fitOf(p.first_model.bytes))}`, swAct(!!i.model, "engineFirstModel", "", "Also download a first model")) : ""}
      <p class="sm sub">You are asked once more before anything is downloaded. It is fetched from its official source and installed on this device.</p>`;
    f = ready ? html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${site}<button class="btn sm pri" data-act="engineInstallGo">Install ${e.n}${i.cli ? " · CLI" : ""}</button>`
      : html`<span class="grow"></span>${p && !p.already_installed ? site : ""}${closeBtn(p && p.already_installed ? "OK" : "Close")}`;
  } else if (i.stage === "run") {
    const pct = i.pct == null ? null : Math.max(0, Math.min(100, Math.round(+i.pct || 0)));
    b = html`<div class="col"><div class="row"><span class="spin"></span><b>${i.head || "Installing " + e.n + "…"}</b><span class="grow"></span>${pct == null ? "" : html`<span class="num sm">${pct}%</span>`}</div>
      ${pct == null ? html`<div class="prog ind"><i></i></div>` : html`<div class="prog"><i style="${"width:" + pct + "%"}"></i></div>`}
      ${logView(i)}</div>`;
    f = html`<span class="sm sub grow">You can close this: the install carries on.</span>${plannedInline(html`<button class="btn sm out">Cancel</button>`, "Stopping an install part-way isn't built yet")}`;
  } else {
    const head = i.stage === "done" ? note("ok", "check", html`<b>Done.</b> ${withCommands(i.msg)}${afterInstall(i.id)}`)
      : i.stage === "fail" ? note("bad", "warn", html`<b>The install failed.</b> ${i.msg}`, site)
      : note("", "info", html`<b>Cancelled.</b> Nothing was installed.`);
    b = html`<div class="col">${head}${i.stage !== "cancel" && i.log.length ? logView(i) : ""}</div>`;
    f = html`<span class="grow"></span>${i.stage !== "done" ? "" : findable(i.id) && !modelsOf(engines.find((x) => x.label === i.id)).length ? FIND : html`<button class="btn sm out" data-act="go" data-arg="share">Go to Share models</button>`}${closeBtn(i.stage === "done" ? "Done" : "Close")}`;
  }
  return { t: `Install ${e.n}`, b, f };
};

// ── models that fit (planned: the design, with example values) ──
const FIT_EXAMPLES = [["qwen3:8b", 5.2, "well", 6, "Apache-2.0", true], ["gemma3:4b", 3.3, "well", 9, "Gemma", true], ["phi-4:14b", 9.1, "tight", 3, "MIT", true], ["llama3.2:3b", 2.0, "well", 4, "Llama 3.2", false], ["mistral-small:24b", 14, "large", 2, "Apache-2.0", false], ["sd-1.5", 4.3, "well", 3, "OpenRAIL-M", false]];
UI.planned.modals.add("enginemodels");
UI.modals.enginemodels = (id) => ({
  t: "Models that fit this device", w: "wide",
  b: plannedScreen(html`<p class="sub">Chosen for 16 GB of memory. Sizes and licences are read from the publisher's page.</p><div class="tw"><table><thead><tr><th>Model</th><th class="n">Download</th><th>Fit</th><th class="n">Peers serving it</th><th>Licence</th><th></th></tr></thead><tbody>${FIT_EXAMPLES.map((r) => html`<tr><td class="mname">${r[0]}</td><td class="n">${r[1]} GB</td><td>${fitPill(r[2])}</td><td class="n">${r[3]}</td><td class="sm">${r[4]}</td><td class="act">${r[5] ? pill("On this device", "ok") : html`<button class="btn sm out" ${r[2] === "large" ? html`disabled` : ""}>Download</button>`}</td></tr>`)}</tbody></table></div>${id === "builtin" ? note("info", "shieldc", "Models for the built-in engine come from a short, checked list, so the app can prove which one ran.") : ""}`,
    "Choosing models that fit this device, and downloading one with a click, isn't built yet. The values shown are examples."),
  f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">Done</button>`,
});

// ── any other server, by address ──
/** The dialog's kind and address: what the user has typed, else what is saved. */
function customDraft() {
  const c = cfg();
  const kind = S.custKind && KIND_NAME[S.custKind] ? S.custKind : c.engine_kind && KIND_NAME[c.engine_kind] ? c.engine_kind : "vllm";
  const addr = S.custEngine ?? c.engine_endpoint ?? "";
  return { kind, addr, saved: (c.engine_kind || "auto") !== "auto" };
}
UI.modals.enginecustom = () => {
  const { kind, addr, saved } = customDraft();
  const help = OPENAI_KINDS.has(kind) ? "Any server that answers /v1/models and /v1/chat/completions." : `Where ${KIND_NAME[kind]} answers, when that isn't its usual address.`;
  const address = html`<input class="inp mono" type="text" id="i-custEngine" data-bind="custEngine" data-enter="engineCustomSave" data-autofocus value="${addr}" placeholder="${ENDPOINTS[kind]}" aria-label="Address" autocomplete="off" autocapitalize="off" spellcheck="false">`;
  const kinds = html`<select class="sel" id="i-custKind" data-bind="custKind" data-live aria-label="Kind">${KINDS.map(([v, l]) => (v === kind ? html`<option value="${v}" selected>${l}</option>` : html`<option value="${v}">${l}</option>`))}</select>`;
  return {
    t: "Add an OpenAI-compatible server",
    b: html`${fld("Address", address, help)}${S.custErr ? note("warn", "warn", S.custErr) : ""}${fld("Kind", kinds)}<p class="sm sub">Sharing then uses this server only, in place of the engines found on this device. You are asked to confirm, because the requests your device serves are sent to it. It applies the next time sharing starts.</p>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button>${saved ? html`<button class="btn sm gh" data-act="engineAuto">Use every engine found</button>` : ""}<span class="grow"></span><button class="btn sm pri" data-act="engineCustomSave">${saved ? "Save" : "Add"}</button>`,
  };
};

// What the backend accepts as an engine's address: http(s), with no user name or password in it.
const BAD_ADDRESS = "That isn't an address this device can use. Type one that starts with http:// or https://, such as http://127.0.0.1:8000, with no user name or password in it.";
function addressOk(v) {
  let u;
  try { u = new URL(v); } catch { return false; }
  return (u.protocol === "http:" || u.protocol === "https:") && !!u.hostname && !u.username && !u.password;
}

// ── actions ──
Object.assign(UI.acts, {
  engineRescan: async () => {
    S.engScan = true; render();
    try { await refreshEngines(); } finally { S.engScan = false; }
    loadPlans();
    toast(engines.length ? `Looked again: ${plural(engines.length, "engine")} answering` : "Looked again: no engine is answering");
  },
  engineMore: (id) => { S.engMore[id] = !S.engMore[id]; },
  // Start an installed engine's server, then read the engines again so its card turns to Running.
  engineRun: async (a) => {
    const id = canon(a), name = nameOf(id);
    S.engBusy = id; render();
    toast(`Starting ${name}…`);
    try { await call("run_engine", { engine: id }); toast(`${name} started`); }
    catch (e) { failToast(`Couldn't start ${name}`, e); }
    S.engBusy = "";
    emit("refresh-engines");
    setTimeout(() => emit("refresh-engines"), 2500);   // a server takes a moment to answer
  },
  engineInstall: (a) => {
    const id = canon(a);
    if (!known(id)) return false;
    if (S.inst.stage === "run" && S.inst.id !== id) { toast(`Wait for ${nameOf(S.inst.id)} to finish installing first`); return; }
    if (!(S.inst.stage === "run" && S.inst.id === id)) { S.inst = freshInst(id); loadPlan(); }
    S.modal = { name: "engineinstall", arg: id }; S.pop = null;
  },
  engineInstallKind: (v) => { if (S.inst.stage !== "plan") return false; S.inst.cli = v === "cli"; loadPlan(); },
  engineFirstModel: () => { if (S.inst.stage !== "plan") return false; S.inst.model = !S.inst.model; },
  // The backend asks for consent itself, in a native dialog; declining comes back as an error event.
  engineInstallGo: () => {
    const i = S.inst, p = i.plan;
    if (i.stage !== "plan" || !p || p.already_installed || p.blocker || !p.supported) return false;
    const id = i.id;
    i.stage = "run"; i.pct = null; i.head = `Installing ${nameOf(id)}…`; i.msg = ""; i.log = [];
    if (stopListening) stopListening();
    stopListening = onInstallProgress(onProgress);
    call("install_engine", { engine: id, accel: null, variant: i.cli ? "cli" : null, withModel: !!(i.model && p.first_model) }).catch((e) => {
      // Normally the backend has already sent an error event; this covers a failure without one.
      if (S.inst.id === id && S.inst.stage === "run") finishInstall(isCancelled(e) ? "cancel" : "fail", isCancelled(e) ? "Install cancelled" : e);
    });
  },
  engineSite: (a) => { const e = known(canon(a)); if (e?.site) call("open_external", { url: e.site }).catch((err) => errorToast(`Couldn't open the link: ${err}`)); return false; },
  engineCustom: () => { S.custEngine = null; S.custKind = null; S.custErr = ""; S.modal = { name: "enginecustom" }; S.pop = null; S._focus = true; },
  engineCustomSave: async () => {
    const { kind, addr } = customDraft();
    const v = String(addr).trim();
    // A slip is said beside the field, and the dialog stays open with what was typed.
    if (!v) { S.custErr = "Type the server's address first, for example " + ENDPOINTS[kind] + "."; return; }
    if (!addressOk(v)) { S.custErr = BAD_ADDRESS; S.custEngine = addr; return; }
    S.custErr = "";
    // The kind's usual address isn't a custom one: saved as "use the default", as the settings form does.
    const refused = (e) => { S.custEngine = addr; S.custErr = /engine endpoint/i.test(String(e)) ? BAD_ADDRESS : `That address couldn't be saved: ${e}`; };
    if (await saveSetting({ engine_kind: kind, engine_endpoint: v === ENDPOINTS[kind] ? "" : v }, refused)) {
      S.custEngine = null; S.custKind = null; S.custErr = "";
      if (S.modal?.name === "enginecustom") S.modal = null;
    }
  },
  // Back to the default: every engine found on this computer is used.
  engineAuto: async () => {
    if (await saveSetting({ engine_kind: "auto", engine_endpoint: "" })) {
      S.custEngine = null; S.custKind = null;
      if (S.modal?.name === "enginecustom") S.modal = null;
    }
  },
  engineAutostart: () => saveSetting({ engine_autostart: !cfg().engine_autostart }),
  engineRestartSharing: async () => {
    if (!state?.provider?.status?.running) { toast("Not sharing: changes apply when you start sharing"); return; }
    try { await call("restart_provider"); toast("Sharing restarted"); } catch (e) { failToast("Restart failed", e); }
    await refreshState().catch(() => {});
  },
});
