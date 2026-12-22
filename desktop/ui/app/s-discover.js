// Models › Discover: find a model to download on Hugging Face and Pirate Face, see whether it fits
// this computer, open its torrent in the person's own torrent app, check the downloaded file and add
// it to Ollama. Contract: docs/plans-2026-12-11/discover-contract.md; look: discover-mockup.
//
// The page never asks anyone itself: every request is a backend command, sent because of something
// the person did (opening the tab, a search, Check, opening a model). Opening the tab with the search
// box empty asks Hugging Face once for its most downloaded models (`discover_popular`, owner 18 Dec
// 2026: an empty tab left people wondering why), never at app start or on another tab, and never
// Pirate Face; their sizes aren't read until a model is opened, so that is the one request. It names a
// repository and a version, never an address or a path. What the services say is put in the page as
// text (html`` escapes it), and a repository's name is checked before it is used.
//
// Downloading inside the app runs Pirate Face's own tool, set up once on a click (stage 2). Where it
// can't be, there is no Download button and "Open in your torrent app" is the main one. The dialog says
// before the download when the tool won't use the swarm (`swarm` of a version), and after it where the
// files came from, as the tool said; nobody knows how much came from people, so no number is shown.
//
// A checked file goes to the engines on this computer that take it (stage 3b): added to Ollama or LM
// Studio, run in a llama.cpp the app starts and ends with itself, or, for vLLM, SGLang and Exo, the
// command to copy. None of them shares it.
import { html } from "../html.js";
import { call, listen } from "../bridge.js";
import { state, snap, engines, installedEngines, deviceName } from "../state.js";
import { S, UI, defaults, render, run, toast, failToast } from "./core.js";
import { ic, pill, sel, empty, note, fmtN, swAct, code, more, moreP, mlogo, famOf } from "./kit.js";
import { boot, sharing, refreshState, refreshEngines, refreshPolicy, policyKnows } from "./live.js";
import { fitHere, fitPill } from "./fit.js";
import { pfRepoOk } from "./pirateface.js";

defaults({
  // What the tab remembers while the app runs: the search words, the filters and the order.
  dc: { q: "", fits: false, eng: [], sort: "best" },
  // The open dialog's own state: { repo, ver, step: ask | setup | run | sent | done, note }.
  dd: null,
});

const pub = () => state?.settings?.public_network !== false;
const low = (s) => String(s).toLowerCase();
const orgOf = (repo) => repo.split("/")[0], nameOf = (repo) => repo.split("/")[1] || repo;
const SRC = { hf: ["Hugging Face", "huggingface.co", "discover_hf"], pf: ["Pirate Face", "pirateface.co", "discover_pf"] };

// ── the switches (kept in the app's settings) ──
const pending = {};
/** Is the setting `k` on (the choice just made, before it is saved, first)? On unless switched off. */
const settingOn = (k) => (k in pending ? pending[k] : state?.settings?.[k] !== false);
const on = (src) => settingOn(SRC[src][2]);
async function flip(k) {
  if (!state?.settings) { toast("Still loading. Try again in a moment."); return false; }
  const v = !settingOn(k);
  pending[k] = v; render();
  let ok = true;
  try { await call("save_settings", { settings: { ...state.settings, ...pending, device_name: deviceName } }); } catch (e) { ok = false; failToast("Save failed", e); }
  await refreshState();
  if (pending[k] === v) delete pending[k];
  return ok;
}

// ── searching ──
// Per source: the words last searched, `busy`, and the answer. An answer to older words, or from a
// source switched off meanwhile, is dropped (its `token` is no longer the source's).
const fresh = () => ({ q: "", busy: false, state: "", rows: [], token: 0 });
const found = { hf: fresh(), pf: fresh() };
const words = () => String(S.dc.q || "").trim().replace(/\s+/g, " ");
/** Enough to search for: two letters or digits. */
const enough = (q) => (q.match(/[\p{L}\p{N}]/gu) || []).length >= 2;
export const SEARCH_PAUSE = 600;
let timer = null;
function forget(src) { found[src] = { ...fresh(), token: found[src].token + 1 }; }
/** Search each source that is on for the words now in the field: one request each, none for an answer already here. */
export function searchNow() {
  if (timer) { clearTimeout(timer); timer = null; }
  const q = words();
  if (!pub()) return;
  if (!enough(q)) { forget("hf"); forget("pf"); return; }
  for (const src of ["hf", "pf"]) {
    const f = found[src];
    if (!on(src) || (f.q === q && (f.busy || f.state === "ok"))) continue;
    const token = f.token + 1;
    // The last results stay until the new ones are here.
    found[src] = { ...f, q, busy: true, token };
    (src === "hf" ? call("discover_search_hf", { query: q }) : call("discover_search_pf", { query: q })).then((r) => r || {}, () => ({ state: "unreachable" })).then((r) => {
      if (found[src].token !== token) return;
      found[src] = { q, busy: false, token, state: String(r.state || "bad_answer"), rows: (Array.isArray(r.rows) ? r.rows : []).filter((x) => x && pfRepoOk(x.repo)) };
      wantSizes();
      render();
    });
  }
}

// ── sizes: each repository's file list, a few at a time ──
/** The most file lists asked for after one search, and at once. */
export const SIZE_ASKS = 40, SIZE_AT_ONCE = 3;
const files = new Map();   // repo (lowercase) -> { busy } | { state, format, versions }
let queue = [], asking = 0;
function wantSizes() {
  // The popular list reads its models' sizes as a search does (coordinator, 18 Dec 2026: without
  // them the list showed no size and no "fits this computer", and both filters hid every row).
  const ready = showingPopular() ? pop.state === "ok" && !pop.busy : !found.hf.busy && !(on("pf") && found.pf.busy);
  queue = on("hf") && pub() && ready ? merged().map((r) => r.repo).slice(0, SIZE_ASKS).filter((r) => !files.has(low(r))) : [];
  pump();
}
function pump() {
  while (asking < SIZE_AT_ONCE && queue.length) {
    const repo = queue.shift(), k = low(repo);
    if (files.has(k)) continue;
    files.set(k, { busy: true }); asking++;
    call("discover_files", { repo }).then((r) => r || {}, () => ({})).then((r) => {
      asking--;
      // Only an answer is kept: a list that couldn't be read is asked for again with the next search.
      if (r.state === "ok" || r.state === "not_listed") files.set(k, r); else files.delete(k);
      // Asked to slow down, switched off or private: no more for this search.
      if (r.state === "busy" || r.state === "off" || r.state === "private_deployment") queue = [];
      pump(); render();
    });
  }
}
const settled = () => !queue.length && !asking;

// ── before anyone types: Hugging Face's most downloaded models ──
/** The list kept for this run; asked for again after an hour, or with Try again after a failure. */
export const POPULAR_FOR = 60 * 60 * 1000;
let pop = { busy: false, state: "", rows: [], at: 0, token: 0 };
/** Is the popular list what the tab shows now: Hugging Face on, and nothing to search for in the box. */
const showingPopular = () => pub() && on("hf") && !enough(words());
/** Ask for it if it isn't here: drawn with the tab, so only while Discover is the tab showing. */
function wantPopular() {
  if (!showingPopular() || pop.busy) return;
  const failed = !!pop.state && pop.state !== "ok" && pop.state !== "off" && pop.state !== "private_deployment";
  if (failed || (pop.state === "ok" && Date.now() - pop.at < POPULAR_FOR)) return;
  // Hugging Face said it is off or private when the page thought otherwise: not asked again at once.
  if ((pop.state === "off" || pop.state === "private_deployment") && Date.now() - pop.at < 30000) return;
  askPopular();
}
function askPopular() {
  const token = pop.token + 1;
  pop = { ...pop, busy: true, token };
  call("discover_popular").then((r) => r || {}, () => ({ state: "unreachable" })).then((r) => {
    if (pop.token !== token) return;
    pop = { busy: false, token, at: Date.now(), state: String(r.state || "bad_answer"), rows: (Array.isArray(r.rows) ? r.rows : []).filter((x) => x && pfRepoOk(x.repo)) };
    wantSizes();
    render();
  });
}
const listOf = (repo) => { const f = files.get(low(repo)); return f && !f.busy ? f : null; };

// ── the rows ──
// What Hugging Face said a model is (its pipeline tag and the tag `decision-model`), by repository:
// from its search, or from opening the model (`discover_model`'s `kind_known`, 18 Dec 2026). A model
// only Pirate Face's search found has no kind until then: nothing is said of whether it fits, works
// with Ollama or which engine takes it (Windows run: an image model showed "Runs well").
const kinds = new Map();   // repo (lowercase) -> { pipe, decision }
/** Both sources' models, each once (names compared without regard to case), Hugging Face's first. `hf`: Hugging Face's search lists it; `known`: what kind of model it is is known. */
function merged() {
  const by = new Map();
  if (showingPopular()) { for (const r of pop.state === "ok" ? pop.rows : []) by.set(low(r.repo), hfRow(r)); return [...by.values()]; }
  if (on("hf")) for (const r of found.hf.rows) by.set(low(r.repo), hfRow(r));
  if (on("pf")) for (const r of found.pf.rows) {
    const k = low(r.repo), said = kinds.get(k);
    const m = by.get(k) || { repo: r.repo, dl: null, lic: null, fmt: null, pipe: said?.pipe || "", decision: said?.decision === true, known: !!said, hf: false };
    by.set(k, { ...m, seeders: Number.isFinite(r.seeders) ? r.seeders : null, listed: true, pfSize: Number.isFinite(r.size) ? r.size : null });
  }
  return [...by.values()];
}
/** A row as Hugging Face's search, or its popular list, gives it. */
const hfRow = (r) => ({ repo: r.repo, dl: r.downloads, lic: r.license, fmt: r.format, pipe: typeof r.pipeline === "string" ? r.pipeline : "", decision: r.decision === true, known: true, hf: true, seeders: null, pfSize: null });
/** A model's format from its files, else as its source tags it, else as its name says. */
function formatOf(r, list) {
  const f = list?.format || r.fmt;
  if (f === "safetensors" && r.fmt === "mlx") return "mlx";
  return f || (/gguf/i.test(r.repo) ? "gguf" : /mlx/i.test(r.repo) ? "mlx" : "");
}
/** What Hugging Face says the model does, when it is a text model: what the engines here run. */
const TEXT = ["text-generation", "image-text-to-text", "text2text-generation"];
/** The other kinds there is a plain word for, by Hugging Face's `pipeline_tag` (owner, 18 Dec 2026). */
const KINDS = [
  ["image", "Image model", ["text-to-image", "image-to-image", "unconditional-image-generation"]],
  ["video", "Video model", ["text-to-video", "image-to-video", "video-to-video"]],
  ["audio", "Audio model", ["text-to-audio", "audio-to-audio"]],
  ["speech", "Speech model", ["text-to-speech", "automatic-speech-recognition"]],
  ["embedding", "Embedding model", ["feature-extraction", "sentence-similarity"]],
  ["classification", "Classification model", ["text-classification", "zero-shot-classification"]],
];
/** A tag as Hugging Face writes them; anything else is no tag. */
const tagOf = (pipe) => (typeof pipe === "string" && /^[a-z0-9][a-z0-9-]{0,63}$/.test(pipe) ? pipe : "");
/** A model the engines here can chat with. Never a decision model, whatever its pipeline tag: Ollama turns chat off for one it knows as such (`server/images.go`, read 18 Dec 2026), and others of them aren't made to chat. */
const textModel = (pipe, decision = false) => decision !== true && TEXT.includes(tagOf(pipe));
/** The kind of a model Hugging Face doesn't list as a text model: { id, label }; null for a text model or no tag (nothing more is known). */
export function kindOf(pipe, decision = false) {
  // The repository's tag `decision-model` goes before the pipeline tag (owner, 18 Dec 2026).
  if (decision === true) return { id: "decision", label: "Decision model" };
  const t = tagOf(pipe);
  if (!t || TEXT.includes(t)) return null;
  const k = KINDS.find(([, , tags]) => tags.includes(t));
  return k ? { id: k[0], label: k[1] } : { id: "other", label: "Other kind of model" };
}
/** Can it run here, and how well: as `fitHere`, and also "kind" (Hugging Face lists it as a model of another kind than text: an image one, say; no engine OpenHydra adds models to runs it) or "none" (no engine on this system runs its format: Safetensors on Windows). Only what is known is said. */
export function dcFit(fmt, size, pipe, decision = false, known = true) {
  if (!known) return "unknown";
  if (kindOf(pipe, decision)) return "kind";
  if (fmt === "safetensors" && S.os === "win") return "none";
  return fitHere(fmt, size);
}
/** Said where whether it fits isn't known yet (a model only Pirate Face found). */
const NOT_KNOWN = "Not known until Hugging Face says what kind of model this is. Opening it asks.";
function dcPill(f, pipe, decision = false) {
  if (f === "unknown") return html`<span class="sm dim" title="${NOT_KNOWN}">Not known yet</span>`;
  if (decision === true) return html`<span class="pill" title="It answers yes or no with a probability, picks a label or gives a score, rather than chatting.">Decision model</span>`;
  if (f === "kind") return html`<span class="pill" title="As Hugging Face lists it. The engines OpenHydra adds models to (Ollama, LM Studio, llama.cpp) answer in text.">${kindOf(pipe).label}</span>`;
  if (f === "none") return html`<span class="pill" title="The engines OpenHydra works with on Windows don't run Safetensors files.">Nothing here runs it</span>`;
  return fitPill(f);
}
/** What a decision model is, and that the app can't ask it that way (nothing in OpenHydra speaks Ollama's `/v1/systemone`, 18 Dec 2026). */
const DECISION = "This is a decision model: it answers yes or no with a probability, picks a label or gives a score, instead of chatting. OpenHydra can't ask it that way yet, so it doesn't add it to an engine.";
/** What can use a model of another kind here, in one plain sentence. A GGUF image model in ComfyUI needs the ComfyUI-GGUF add-on (its README, read 18 Dec 2026); for other files nothing is claimed of ComfyUI. Ollama removed its image generation in 0.32.6. */
function kindWords(kind, fmt) {
  const add = "OpenHydra can't add it to Ollama, LM Studio or llama.cpp: they answer in text.";
  if (kind.id === "decision") return DECISION;
  if (kind.id === "image" && fmt === "gguf") return `This is an image model. ${add} ComfyUI can make pictures with GGUF files like this one only with its add-on ComfyUI-GGUF, which OpenHydra doesn't set up.`;
  if (kind.id === "other") return `Hugging Face doesn't list this as a model that answers in text. ${add}`;
  return `This is ${kind.id === "image" ? "an image" : kind.id === "audio" ? "an audio" : kind.id === "embedding" ? "an embedding" : "a " + kind.id} model. ${add}`;
}
// ── which engines run a model (owner, 18 Dec 2026: every engine, not Ollama alone) ──
/** The engines OpenHydra can put a Discover model in, by the Engines screen's id: [letters, name]. */
const ENG = { ollama: ["OL", "Ollama"], "lm-studio": ["LM", "LM Studio"], "llama.cpp": ["LC", "llama.cpp"], vllm: ["VL", "vLLM"], sglang: ["SG", "SGLang"], exo: ["EX", "Exo"] };
/** By format, as the dialog's last step offers them (`engine_rows.rs`): a GGUF goes to Ollama, LM Studio or llama.cpp; Safetensors to vLLM or SGLang; MLX to LM Studio or Exo. Engines the app adds the model to or gives the command for, and LM Studio for MLX, which the person adds the model to in LM Studio itself (`lmByHand`; owner, 18 Dec 2026). */
const ENG_OF = { gguf: ["ollama", "lm-studio", "llama.cpp"], safetensors: ["vllm", "sglang"], mlx: ["lm-studio", "exo"] };
const appleChip = () => S.os === "mac" && /^(aarch64|arm64)$/.test(boot.system?.arch || "arm64");
/** LM Studio runs MLX models only on a Mac with an Apple chip (its documentation, "Run llama.cpp (GGUF) or MLX models"), and OpenHydra doesn't add them to it: `lms import` takes one file, and an MLX model is a folder. The person adds it in LM Studio. */
const lmByHand = (id, fmt) => id === "lm-studio" && fmt === "mlx";
/** What an engine needs that this computer lacks, for a model of format `fmt` (none: any it takes); "" when it can run here. */
const engNeeds = (id, fmt) => (id === "vllm" || id === "sglang" ? (S.os === "linux" ? "" : "Linux with an NVIDIA graphics card and Docker") : id === "exo" || lmByHand(id, fmt) ? (appleChip() ? "" : "a Mac with an Apple chip") : "");
/** Is the engine on this computer: installed, or answering now. */
const engHere = (id) => installedEngines.includes(id) || engines.some((e) => e.label === id || (id === "llama.cpp" && e.label === "llama-cpp"));
/** The engines that run a row's model, in order: the same rule as the dialog's last step (`engineStep`). None for a model of another kind (an image one, a decision one) or one whose kind Hugging Face hasn't said yet; a model Hugging Face lists without a tag is offered as a text model, as there. */
export function enginesOf(r) {
  if (r.known === false || kindOf(r.pipe, r.decision)) return [];
  return ENG_OF[r.fmt] || [];
}
const engState = (id, fmt) => (engNeeds(id, fmt) ? `needs ${engNeeds(id, fmt)}` : `${engHere(id) ? "on this device" : "not on this device yet"}${lmByHand(id, fmt) ? "; you add MLX models in LM Studio itself" : ""}`);
/** One engine's mark (for a model of format `fmt`): its logo over its two letters, dimmed when the engine isn't on this computer or can't run the model here. */
const engMark = (id, cls = "xs", fmt) => html`<span class="mlogo ${cls}${engHere(id) && !engNeeds(id, fmt) ? "" : " off"}" data-eng="${id}" title="${ENG[id][1]}: ${engState(id, fmt)}" aria-hidden="true">${ENG[id][0]}</span>`;
const listWords = (a, last = "or") => (a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} ${last} ${a[a.length - 1]}`);
/** The row's marks, read out as one sentence. */
function engMarks(r) {
  const ids = enginesOf(r);
  if (!ids.length) return "";
  return html`<span class="dcengs" role="img" aria-label="${"Runs on " + listWords(ids.map((id) => ENG[id][1]))}">${ids.map((id) => engMark(id, "xs", r.fmt))}</span>`;
}
/** The engine filter's chips: the engines that can run on this computer. */
const engChoices = () => Object.keys(ENG).filter((id) => !engNeeds(id));
/** The dialog's line on engines, in words: which run this model, and which of them are here. */
function engLine(r) {
  const ids = enginesOf(r);
  if (!ids.length) return "";
  const f = r.fmt, can = ids.filter((id) => !engNeeds(id, f)), cant = ids.filter((id) => engNeeds(id, f));
  const one = (id) => html`<span class="dcengw">${engMark(id, "sm", f)}<span>${ENG[id][1]}${engNeeds(id, f) ? "" : engHere(id) ? "" : html` <span class="dim">(not on this device yet)</span>`}</span></span>`;
  const needs = [cant.length ? `${listWords(cant.map((id) => ENG[id][1]), "and")} ${cant.length > 1 ? "need" : "needs"} ${engNeeds(cant[0], f)}${can.length ? "." : ", so no engine OpenHydra works with on this device runs it."}` : "",
    can.some((id) => lmByHand(id, f)) ? "OpenHydra adds only GGUF files to LM Studio: you add this one in LM Studio itself." : ""].filter(Boolean).join(" ");
  return html`<div class="dcruns"><span class="sm sub">Runs on</span>${ids.map(one)}${needs ? html`<span class="sm dim dcneeds">${needs}</span>` : ""}</div>`;
}
function rowsNow() {
  const all = merged().map((r) => {
    const list = listOf(r.repo), fmt = formatOf(r, list), v = list?.versions?.[0];
    // Pirate Face's own size is for every version together: only right where there is one.
    const size = v ? v.size : !on("hf") && fmt !== "gguf" ? r.pfSize : null;
    const c = checks.get(low(r.repo));
    const people = r.listed ? r.seeders : c?.state === "ok" ? c.seeders : null;
    return { ...r, fmt, size, fit: dcFit(fmt, size, r.pipe, r.decision, r.known !== false), people };
  });
  const d = S.dc;
  let out = all.filter((r) => (!d.fits || !["large", "mac", "none", "kind", "unknown"].includes(r.fit)) && (!d.eng?.length || enginesOf(r).some((id) => d.eng.includes(id) && !engNeeds(id, r.fmt))));
  // Sizes arrive one by one: the order takes them into account once they are all here, so rows don't
  // move under the pointer again and again.
  const done = settled();
  const FIT = { well: 0, tight: 1, "": 2, unknown: 2, large: 3, mac: 4, none: 4, kind: 5 }, FMT = { gguf: 0, mlx: S.os === "mac" ? 1 : 3, safetensors: 2, "": 3 };
  const dl = (r) => r.dl ?? -1, sz = (r) => (done && r.size > 0 ? r.size : Infinity);
  const down = (a, b) => dl(b) - dl(a) || low(a.repo).localeCompare(low(b.repo));
  const sorts = {
    best: (a, b) => (done ? FIT[a.fit] - FIT[b.fit] : 0) || FMT[a.fmt] - FMT[b.fmt] || down(a, b),
    downloads: down,
    seeders: (a, b) => (b.people ?? -1) - (a.people ?? -1) || down(a, b),
    size: (a, b) => (sz(a) === sz(b) ? 0 : sz(a) - sz(b)) || down(a, b),
  };
  out = out.sort(sorts[d.sort] || sorts.best);
  return { rows: out, all: all.length };
}

const LIC = { "apache-2.0": "Apache 2.0", mit: "MIT", gemma: "Gemma", "cc-by-4.0": "CC BY 4.0", "cc-by-nc-4.0": "CC BY-NC 4.0", "cc-by-sa-4.0": "CC BY-SA 4.0", "bsd-3-clause": "BSD 3-Clause", other: "Custom licence" };
const licWords = (l) => (typeof l !== "string" || !l ? "" : Object.prototype.hasOwnProperty.call(LIC, l) ? LIC[l] : /^llama[\d.]*$/.test(l) ? "Llama " + l.slice(5) : l);
const FORMAT = { gguf: "GGUF", mlx: "MLX", safetensors: "Safetensors" };
export const sizeWords = (b) => (!(b > 0) ? "—" : b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${Math.round(b / 1e6)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`);
const people = (n) => `${n} ${n === 1 ? "person" : "people"}`;

// ── Pirate Face, one model at a time ──
const checks = new Map();   // repo (lowercase) -> { busy } | { state, seeders }
const jobs = new Map();     // "repo\u0000version" (lowercase repo) -> { dl, file, add, rows, lm, run, last }
const jobKey = (repo, ver) => low(repo) + "\u0000" + ver;
const jobOf = (repo, ver) => jobs.get(jobKey(repo, ver)) || {};
function setJob(repo, ver, part, v) { const k = jobKey(repo, ver); jobs.set(k, { ...(jobs.get(k) || {}), [part]: v }); }
/** The version of `repo` whose file was checked here, or "". */
function checkedOf(repo) {
  const pre = low(repo) + "\u0000";
  for (const [k, j] of jobs) if (k.startsWith(pre) && j.file?.state === "done") return k.slice(pre.length);
  return "";
}
/** The in-app download of any version of `repo`: { ver, dl }; one under way before a finished one. */
function dlOf(repo) {
  const pre = low(repo) + "\u0000";
  let done = null;
  for (const [k, j] of jobs) {
    if (!k.startsWith(pre) || !j.dl || ["failed", "cancelled"].includes(j.dl.state)) continue;
    if (j.dl.state !== "done") return { ver: k.slice(pre.length), dl: j.dl };
    done ||= { ver: k.slice(pre.length), dl: j.dl };
  }
  return done;
}
const pctOf = (p) => (p && p.total > 0 ? Math.max(0, Math.min(100, Math.floor((p.done * 100) / p.total))) : 0);

/** The version of `repo` known to be on this computer, checked: in this run or, once its dialog was read, an earlier one. */
const hereOf = (repo) => checkedOf(repo) || models.get(low(repo))?.m?.versions?.find((x) => x.here)?.id || "";

function pfCell(r) {
  const name = nameOf(r.repo), d = dlOf(r.repo);
  const open = (icon, label, title, aria) => html`<button class="dcmag" data-act="dcOpen" data-arg="${r.repo}" title="${title}" aria-label="${aria}">${ic(icon)}${label}</button>`;
  if (d && d.dl.state === "done") return open("check", "Downloaded", "Open this model", `Open ${name}, downloaded`);
  if (d && d.dl.state === "unchecked") return open("warn", "Not checked", "Downloaded, but not checked yet", `Open ${name}, downloaded but not checked`);
  if (d) return open("dl", d.dl.state === "queued" ? "Waiting" : d.dl.state !== "checking" && d.dl.done > 0 && d.dl.total > 0 ? pctOf(d.dl) + "%" : d.dl.state === "checking" ? "Checking" : "Downloading", "See the download", `See the download of ${name}`);
  if (hereOf(r.repo)) return open("check", "Downloaded", "Open this model", `Open ${name}, downloaded`);
  const c = checks.get(low(r.repo));
  if (r.listed || c?.state === "ok") {
    const n = r.people;
    return open("magnet", n ?? "Listed", `On Pirate Face.${n == null ? "" : n ? ` ${people(n)} sharing it.` : " Nobody is sharing it right now."}`, `Open ${name} on Pirate Face${n == null ? "" : `, ${people(n)} sharing`}`);
  }
  if (c?.busy) return html`<span class="sm sub">Checking…</span>`;
  if (c?.state === "not_listed") return html`<span class="sm dim">Not on Pirate Face</span>`;
  // Its search is still out: it may list this one.
  if (found.pf.busy) return html`<span class="sm dim" title="Pirate Face is still being searched">…</span>`;
  const failed = c && c.state !== "ok" ? html`<span class="sm dim">Couldn't ask</span> ` : "";
  return html`${failed}<button class="btn sm out" data-act="dcCheck" data-arg="${r.repo}" title="Pirate Face's search didn't list this one. Ask about this model only.">Check</button>`;
}

// ── the tab ──
const srcSwitch = (src, extra = "") => html`<button class="chip dcsrc" role="switch" id="${"dc-" + src}" aria-checked="${on(src) ? "true" : "false"}" data-act="dcSource" data-arg="${src}"><span>${SRC[src][0]}</span>${extra}<span class="sw" aria-hidden="true" aria-checked="${on(src) ? "true" : "false"}"></span></button>`;
const P2P = html`<span class="dcp2p" title="Peer to peer: pieces come from other people's devices, and from Hugging Face.">P2P</span>`;
const FAILED = { unreachable: (n) => `Couldn't reach ${n}.`, busy: (n) => `${n} asked this app to slow down. Try again in a few minutes.`, bad_answer: (n) => `${n} sent an answer this app couldn't read.`, not_listed: (n) => `${n} didn't answer the search.` };
/** A source that failed, said plainly; the other's results still show. */
function failures() {
  const bad = ["hf", "pf"].filter((s) => on(s) && !found[s].busy && Object.prototype.hasOwnProperty.call(FAILED, found[s].state));
  return bad.map((s) => {
    const other = s === "hf" ? "pf" : "hf";
    const rest = on(other) && found[other].state === "ok" ? ` The results below are from ${SRC[other][0]}.` : "";
    return note("warn", "warn", FAILED[found[s].state](SRC[s][0]) + rest, html`<button class="btn sm out" data-act="dcSearch">Try again</button>`);
  });
}
function results() {
  const q = words(), any = on("hf") || on("pf"), busy = (on("hf") && found.hf.busy) || (on("pf") && found.pf.busy);
  if (!any) return empty("search", "Nothing to search", "Turn on Hugging Face or Pirate Face to search.");
  const { rows, all } = rowsNow();
  if (!all && showingPopular()) {
    if (pop.busy || !pop.state || pop.state === "off") return html`<div class="empty"><span class="spin"></span><b>Loading popular models…</b><p>Asking Hugging Face for its most downloaded models.</p></div>`;
    if (pop.state !== "ok") return empty("wifi", "Popular models didn't load", (FAILED[pop.state] || FAILED.unreachable)("Hugging Face") + " You can still search.", html`<button class="btn sm out" data-act="dcPopular">Try again</button>`);
    return empty("search", "Search for a model", "Try a name such as llama, gemma or qwen.");
  }
  if (!all) {
    if (busy) return html`<div class="empty"><span class="spin"></span><b>Searching…</b><p>Looking for “${found.hf.busy ? found.hf.q : found.pf.q}”.</p></div>`;
    const asked = ["hf", "pf"].some((s) => on(s) && found[s].state);
    // Hugging Face off: nothing is asked until a search, and the popular list isn't shown.
    if (!enough(q) || !asked) return empty("search", "Search for a model", on("hf") ? "Try a name such as llama, gemma or qwen." : "Try a name such as llama, gemma or qwen.", "", on("hf") ? "" : "Nothing is sent until you type. Popular models show here when Hugging Face is on.", "discover.search-empty");
    if (!["hf", "pf"].some((s) => on(s) && found[s].state === "ok")) return empty("wifi", "The search didn't work", "Try again in a moment.");
    return empty("search", "No models match", "Try fewer or other words.");
  }
  if (!rows.length) return empty("search", "No models match these filters", "Clear a filter to see more.", html`<button class="btn sm out" data-act="dcClear">Clear filters</button>`);
  const loading = (r) => files.get(low(r.repo))?.busy || queue.some((x) => low(x) === low(r.repo));
  const pf = on("pf"), popular = showingPopular();
  return html`<table class="dct"><thead><tr><th>Model</th><th>On this device</th><th>Format</th><th class="n" title="The one file, or the set of files, that would be downloaded">Download size</th><th class="n" title="From Hugging Face">Downloads in 30 days</th>${pf ? html`<th title="The number is how many people are sharing it there">Pirate Face</th>` : ""}<th></th></tr></thead><tbody>${rows.map((r) => html`<tr><td><div class="dcm">${authorMark(r.repo)}<div class="dcmt"><span class="mname">${nameOf(r.repo)}</span><span class="org">${[orgOf(r.repo), licWords(r.lic)].filter(Boolean).join(" · ")}</span></div></div></td><td>${dcPill(r.fit, r.pipe, r.decision) || html`<span class="dim">—</span>`}</td><td>${FORMAT[r.fmt] || html`<span class="dim">—</span>`}${engMarks(r)}</td><td class="n">${loading(r) ? html`<span class="dim" title="Reading its file list">…</span>` : sizeWords(r.size)}</td><td class="n">${r.dl == null ? "—" : fmtN(r.dl)}</td>${pf ? html`<td>${pfCell(r)}</td>` : ""}<td class="act"><div class="dcacts">${pf ? "" : dlWord(r)}${detailsBtn(r)}<button class="ib" data-act="dcHf" data-arg="${r.repo}" title="Open on Hugging Face" aria-label="${"Open " + nameOf(r.repo) + " on Hugging Face"}">${ic("ext")}</button></div></td></tr>`)}</tbody></table>`;
}
/**
 * Every row's "Details" button, in every state (owner, 20 Dec 2026: it used to give way to the
 * Pirate Face column's button once a Check found the model there, or a download started). It opens
 * the model's download dialog, as that column's button does.
 */
const detailsBtn = (r) => html`<button class="btn sm out" data-act="dcOpen" data-arg="${r.repo}" aria-label="${"Details of " + nameOf(r.repo)}">Details</button>`;
/** With Pirate Face's column off, the row's download, said in a word (that column says it when it is on). */
function dlWord(r) {
  const d = dlOf(r.repo), had = d?.dl.state === "done" || hereOf(r.repo);
  return had ? html`<span class="sm sub">Downloaded</span>` : d ? html`<span class="sm sub">Downloading</span>` : "";
}
/**
 * The author's mark beside a row's name, as Shared now has one beside each model: the logo of the
 * organisation the repository is under, through logos.js and the backend's model_logos (its cache,
 * the "Model logos" setting, the 1,000-follower rule and its budgets), asked with the repository as
 * the model's Hugging Face link. Until an answer comes, or with none, the family's two letters.
 */
function authorMark(repo) {
  if (!pfRepoOk(repo)) return mlogo(famOf(repo) || "", "sm");
  return mlogo(repo, "sm", { src: `hf:${repo}@main`, origin: "discover" });
}
/** The Discover tab (under the Models screen's tab row). */
export function discoverTab() {
  if (!pub()) {
    return html`<div class="panel">${empty("lock", "Not in a private deployment", "Discover searches Hugging Face and Pirate Face.", html`<button class="btn sm out" data-act="go" data-arg="prefs|prefTab=network">Open settings</button>`, "It is off in a private deployment: nothing is searched, and nothing is sent to either from here.", "discover.private")}</div>`;
  }
  // Opening the tab with nothing typed: Hugging Face's popular list, asked for here only.
  wantPopular();
  const d = S.dc, hosts = ["hf", "pf"].filter(on).map((s) => SRC[s][1]), any = merged().length > 0, popular = showingPopular();
  const chip = (k, l) => html`<button class="chip" aria-pressed="${d[k] ? "true" : "false"}" data-act="toggle" data-arg="${"dc." + k}">${l}</button>`;
  const busy = any && !popular && ((on("hf") && found.hf.busy) || (on("pf") && found.pf.busy));
  const n = any ? rowsNow().rows.length : 0;
  return html`<div class="dcfind"><div class="srch">${ic("search", "sm")}<input class="inp" id="dcq" type="search" data-bind="dc.q" data-filter data-input="dcType" data-enter="dcSearch" value="${d.q || ""}" placeholder="Search for a model to download" aria-label="Search for a model to download" autocomplete="off" spellcheck="false" maxlength="100"></div>${srcSwitch("hf")}${srcSwitch("pf", P2P)}</div>
    <div class="row">${chip("fits", "Fits this device")}<span class="dcengf" role="group" aria-label="Runs on"><span class="sm sub">Runs on</span>${engChoices().map((id) => html`<button class="chip eng" aria-pressed="${d.eng?.includes(id) ? "true" : "false"}" data-act="dcEng" data-arg="${id}" title="${`Show only models ${ENG[id][1]} runs. ${ENG[id][1]} is ${engState(id)}.`}">${engMark(id)}${ENG[id][1]}</button>`)}</span></div>
    <div class="row dccount"><span class="sm sub" aria-live="polite">${busy ? "Searching…" : any ? `${n} model${n === 1 ? "" : "s"}` : ""}</span><span class="grow"></span><span class="row nw tight"><span class="sm sub">Sort</span>${sel("dc.sort", [["best", "Best for this device"], ["downloads", "Most downloaded"], ["seeders", "Most people sharing"], ["size", "Smallest"]], { cls: "auto", label: "Sort" })}</span></div>
    ${popular ? "" : failures()}
    ${popular ? html`<div class="dcpop"><h3>Popular on Hugging Face</h3><p class="sm sub">Most downloaded first. Opening this tab asks huggingface.co for this list, these models' sizes and, with Model logos on, their makers' logos: it sees your IP address, no search words.</p></div>` : ""}
    <div class="panel tw dclist">${results()}</div>
    <p class="xs dim">${hosts.length ? `Your search words go to ${hosts.join(" and ")}.` : "Both sources are off, so nothing is searched."}</p>`;
}

// ── the dialog ──
const models = new Map();   // repo (lowercase) -> { busy, m }
let tool = "unavailable";   // the in-app download: unavailable | needs_setup | ready
let setup = null;           // { step } while the one-time setup runs
let asksPython = false;     // Windows may ask about Python during the next swarm download
let setupFor = null;        // { repo, ver } the set-up was asked for, so it can go on with the dialog closed
const canDownload = () => tool === "ready" || tool === "needs_setup";
function readTool() {
  call("discover_download_status").then((r) => {
    tool = ["needs_setup", "ready"].includes(r?.state) ? r.state : "unavailable";
    asksPython = r?.asks_python === true;
    // A page drawn anew: the downloads of this run go on in the app.
    for (const e of Array.isArray(r?.downloads) ? r.downloads : []) {
      if (!e || !pfRepoOk(e.repo) || typeof e.version !== "string" || jobOf(e.repo, e.version).dl || ["failed", "cancelled"].includes(e.state)) continue;
      setJob(e.repo, e.version, "dl", e);
      const d = S.dd;
      if (d && d.step === "ask" && low(d.repo) === low(e.repo) && (!d.ver || d.ver === e.version)) { d.ver = e.version; if (e.state === "done") toDone(d); else d.step = "run"; }
    }
  }, () => { tool = "unavailable"; }).finally(render);
}
function loadModel(repo) {
  const k = low(repo), e = models.get(k);
  if (e?.busy) return;
  models.set(k, { busy: true, m: e?.m || null });
  call("discover_model", { repo }).then((m) => m || null, () => null).then((m) => {
    models.set(k, { busy: false, m });
    // Hugging Face said what it is (an answer without these fields says nothing).
    if (m?.kind_known === true) kinds.set(k, { pipe: typeof m.pipeline === "string" ? m.pipeline : "", decision: m.decision === true });
    // What the page remembers of a version is only as good as the fresh answer: a file checked here
    // that changed or went since isn't "downloaded and checked" any more.
    for (const v of m?.versions || []) {
      const j = jobOf(repo, v.id);
      if (!v.here && (j.file?.state === "done" || j.dl?.state === "done")) { setJob(repo, v.id, "file", null); setJob(repo, v.id, "dl", null); }
    }
    const d = S.dd;
    if (d && low(d.repo) === k && !d.ver) d.ver = firstVersion(m);
    if (d && low(d.repo) === k && d.step === "done" && m && !m.versions.find((x) => x.id === d.ver)?.here) { d.step = "ask"; d.note = null; }
    render();
  });
}
/** The version chosen when the dialog opens: the balanced one, unless Pirate Face has only others. */
function firstVersion(m) {
  const v = m?.versions || [], here = v.find((x) => x.here);
  if (here) return here.id;
  return (v[0]?.on_pf === false && v.find((x) => x.on_pf) || v[0])?.id || "";
}
const rowOf = (repo) => merged().find((r) => low(r.repo) === low(repo)) || { repo, lic: null, fmt: null, known: kinds.has(low(repo)), pipe: kinds.get(low(repo))?.pipe || "", decision: kinds.get(low(repo))?.decision === true };
/** The last step, and the engines here that take this version (read again each time: one may be new). */
function toDone(d) {
  d.step = "done";
  const { repo, ver } = d;
  call("discover_engines", { repo, version: ver }).then((r) => (Array.isArray(r) ? r : []), () => []).then((r) => { setJob(repo, ver, "rows", r); render(); });
}
const ollamaRuns = () => engines.some((e) => e.label === "ollama");
const ramWords = () => { const b = +boot.system?.ram_bytes || 0; return b ? `${Math.round(b / 1073741824)} GB` : ""; };

/** Does the in-app download of `v` go through Pirate Face's swarm (it then joins, and others see this computer)? */
const viaSwarm = (v) => v?.swarm === true && settingOn("discover_share") && on("pf");
/** Windows asks about "Python" when the tool first joins a swarm: said before it does. */
const pythonLine = (v) => (asksPython && viaSwarm(v) ? note("info", "info", "Windows may ask whether Python can use your network.", "", "That is Pirate Face's download tool. The download works whichever you choose.", "discover.python-note") : "");
const fmtWin = (f) => S.os === "win" && f === "safetensors";
/** Can `v` be downloaded in the app: the tool is here or can be set up, and Hugging Face's own list gives a fingerprint for every file (only then can what arrives be checked). */
const inApp = (v) => canDownload() && v?.checkable === true;
/** Why a file of this model can't be checked here, before anyone downloads it; "" when it can. */
function uncheckable(m) {
  if (m.gated) return "Its licence must be accepted on Hugging Face first. OpenHydra doesn't use your Hugging Face account, so it can't download it here or check a file you download.";
  if (m.hf === "not_listed") return "Hugging Face doesn't list this model, so OpenHydra can't check a file of it or add it to an engine. Your torrent app can still download it.";
  return "";
}
function askStep(d, m, v) {
  const rr = rowOf(m.repo), pipe = rr.pipe, dec = rr.decision === true, known = rr.known !== false;
  const fit = dcFit(m.format, v?.size, pipe, dec, known);
  // `pfHas`: Pirate Face has this version, so its torrent can be opened or copied (not when it is
  // switched off, or lacks the version: then the dialog is about Hugging Face only, owner 18 Dec 2026).
  const pfHas = v?.on_pf === true, onPf = pfHas && !m.terms, mac = fit === "mac", big = fit === "large" || mac, dl = inApp(v), cant = uncheckable(m);
  const many = m.versions.length > 1;
  const share = !on("pf") || v?.on_pf === false ? null
    : v?.on_pf == null ? ["—", "couldn't ask Pirate Face"]
    : v.seeders == null ? ["Listed", "on Pirate Face"] : [String(v.seeders), `${v.seeders === 1 ? "person" : "people"} sharing it`];
  const FITW = { well: "Runs well", tight: "Tight fit", large: "Too large", mac: "No", none: "No", kind: kindOf(pipe, dec)?.label };
  const radios = html`<div class="dcvers" role="radiogroup" aria-label="Version">${m.versions.map((x) => html`<button role="radio" aria-checked="${x.id === v?.id ? "true" : "false"}" data-act="dcVer" data-arg="${x.id}" id="${"dcv-" + x.id}" tabindex="${x.id === v?.id ? "0" : "-1"}" ${x.id === v?.id ? html`data-autofocus` : ""}><i></i><span class="mono">${x.label}</span><span class="sub">${sizeWords(x.size)}</span>${/^(UD-)?Q4_K_M$/.test(x.label) ? html`<span class="sm sub">Good balance</span>` : ""}${x.on_pf === false && on("pf") ? html`<span class="sm dim">not on Pirate Face</span>` : ""}<span class="grow"></span>${dcPill(dcFit(m.format, x.size, pipe, dec, known), pipe, dec)}</button>`)}</div>`;
  const where = v?.here || !v ? ""
    : cant ? note("info", "info", cant)
    : m.terms ? note("info", "info", `Its licence, ${m.terms}, must be accepted on Pirate Face before Pirate Face gives out the download.${dl ? " Downloading it here would get it from Hugging Face." : ""}`, html`<button class="btn sm out" data-act="pfOpen" data-arg="${m.repo}">Open on Pirate Face</button>`)
    : canDownload() && !v.checkable ? note("info", "info", on("hf") ? "Hugging Face's list of this model's files couldn't be read, so OpenHydra can't download it here: it couldn't check what arrives." : "Hugging Face is switched off in Discover. OpenHydra downloads here only with its list, to check what arrives.")
    : v.on_pf === false ? note("info", "info", dl ? "Pirate Face doesn't have this version, so it would come from Hugging Face." : "Pirate Face doesn't have this version. You can download it from its Hugging Face page.")
    : dl && v.on_pf == null ? note("info", "info", on("pf") ? "Pirate Face couldn't be asked about this version, so it would come from Hugging Face." : "It downloads from Hugging Face.")
    : dl && v.swarm === false ? note("info", "info", v.parts > 1 ? "Pirate Face's tool currently gets this version from Hugging Face, so Pirate Face isn't asked. Your torrent app uses the swarm." : "Pirate Face's tool currently gets single files like this one from Hugging Face, so Pirate Face isn't asked. Your torrent app uses the swarm.") : "";
  // Who sees this computer: Pirate Face's tracker and the swarm, for the app's own download only through the swarm.
  const swarmHere = dl && viaSwarm(v) && !v.here;
  const eye = !onPf ? "" : swarmHere
    ? "While it downloads, pirateface.co, the people sharing or downloading this model, and devices on BitTorrent's public network (DHT), which help find them, can see your IP address. The tool asks your router to open a port for it."
    : `If you open it in your torrent app, pirateface.co and the people sharing or downloading this model can see your IP address.${dl ? "" : " Your torrent app may send pieces to others while it downloads: its own settings decide that."}`;
  const b = html`${many ? radios : ""}
    <div class="dcfacts"><div><b>${sizeWords(v?.size)}</b><span>to download</span></div>${share ? html`<div><b>${share[0]}</b><span>${share[1]}</span></div>` : ""}<div><b>${FITW[fit] || "—"}</b><span>${fit === "kind" ? "as Hugging Face lists it" : fit === "unknown" ? "until Hugging Face says what it is" : "on this device"}</span></div></div>
    ${engLine({ ...rr, fmt: m.format })}
    ${m.hf !== "ok" && m.hf !== "off" && m.hf !== "not_listed" ? note("warn", "warn", "Hugging Face's list of this model's files couldn't be read, so sizes aren't known.") : ""}
    ${m.pf !== "ok" && m.pf !== "off" && m.pf !== "not_listed" ? note("warn", "warn", (FAILED[m.pf] || FAILED.unreachable)("Pirate Face")) : ""}
    ${fit === "kind" ? note("info", "info", kindWords(kindOf(pipe, dec), m.format)) : mac ? note("warn", "warn", "This is an MLX model. It needs an Apple silicon Mac, so it won't run on this device.") : fmtWin(m.format) ? note("info", "info", "The engines OpenHydra works with on Windows don't run Safetensors files. A GGUF version of this model would work.") : big ? note("warn", "warn", `This device has ${ramWords()} of memory, which isn't enough to run this version.`) : ""}
    ${m.vision && m.format === "gguf" ? note("info", "info", "This model also reads images, with a separate part (an mmproj file) that isn't downloaded here. This copy works with text only.") : ""}
    ${jobOf(m.repo, v?.id).dl?.state === "unchecked" ? keptNote(jobOf(m.repo, v.id).dl) : where}
    ${dl && !v?.here ? pythonLine(v) : ""}
    ${v?.here ? note("ok", "check", html`<b>This version is on this device already</b><br>Its files were checked: they are the ones Hugging Face publishes.`) : ""}
    ${d.note ? d.note() : ""}
    ${dl && v?.swarm === true && onPf && !v.here ? html`<div class="dcline"><div><b>Share pieces while it downloads</b><small>${settingOn("discover_share") ? "Helps others get the model. Uses your upload." : "Off: it would come from Hugging Face. Pirate Face's tool can't use the swarm without sending."}</small></div>${swAct(settingOn("discover_share"), "dcShareFlip", "", "Share pieces while it downloads")}</div>` : ""}
    ${eye ? html`<p class="sm sub dceye">${ic("eye", "sm")}<span>${eye}</span></p>` : ""}
    ${v && !v.here && !cant ? html`<p class="sm sub">Already have ${v.parts > 1 ? "the files" : "the file"}? <button class="lnk" data-act="dcPick" id="dc-pick" ${many ? "" : html`data-autofocus`}>Choose ${v.parts > 1 ? "them" : "it"}…</button></p>` : ""}`;
  const main = big || fit === "kind" || fit === "none" ? "out" : "brand", linkOff = !onPf || d.busy ? html`disabled` : "";
  // The torrent's buttons only where Pirate Face has the version (disabled while its licence waits).
  const torrent = (cls, focus) => (pfHas ? html`<button class="btn ${cls}" data-act="dcTorrent" id="dc-torrent" ${linkOff} ${focus ? html`data-autofocus` : ""}>${d.busy === "torrent" ? html`<span class="spin"></span>` : !dl && onPf ? ic("magnet") : ""}Open in your torrent app</button><button class="btn gh" data-act="dcMagnet" id="dc-magnet" ${linkOff}>Copy magnet link</button>` : "");
  if (v?.here) return { b, f: html`<button class="btn brand" data-act="dcHere" id="dc-use">Use it</button>${torrent("out", false)}` };
  const f = html`${dl ? html`<button class="btn ${main}" data-act="dcDownload" id="dc-download">${ic("dl")}Download</button>` : ""}${!dl && !onPf ? html`<button class="btn ${main}" data-act="dcHf" data-arg="${m.repo}" id="dc-hf" ${!many && cant && !onPf ? html`data-autofocus` : ""}>${ic("ext")}Open on Hugging Face</button>` : ""}${torrent(dl || !onPf ? "out" : main, !many && cant && onPf)}`;
  return { b, f };
}
/** What the set-up fetches and keeps, in MB: measured on 17 Dec 2026 (macOS 52 and 116, Linux 66 and 156, Windows keeps 139); what Windows fetches, 50, is the sum of the files' own sizes. */
const SETUP_MB = { mac: [50, 120], linux: [65, 155], win: [50, 140] };
function setupStep(v, m) {
  const [get, keep] = SETUP_MB[S.os] || SETUP_MB.linux;
  const at = setup ? setup.step : -1;
  const li = (i, t, s) => html`<li class="${at > i ? "ok" : ""}"><span class="n">${at > i ? ic("check", "sm") : i + 1}</span><div><b>${t}</b><small>${s}</small></div></li>`;
  return {
    b: html`<p>Downloads use Pirate Face's own tool. It isn't on this device yet.</p><ul class="dcsteps">${li(0, "uv", "Runs Python tools without changing your own Python. By Astral.")}${li(1, "pf", "Pirate Face's download tool, from the Python package index.")}</ul>${setup?.why ? note("bad", "warn", setup.why) : ""}${moreP("discover.setup.note", `You only do this once. It downloads about ${get} MB and keeps about ${keep} MB on this device, in OpenHydra's own folder.`, "No account and no separate torrent app are needed.", { cls: "sm sub", name: "the one-time setup" })}${pythonLine(v)}`,
    f: setup && !setup.why ? html`<span class="spin"></span><span class="sm sub">Setting up…</span><span class="grow"></span><button class="btn gh" data-act="dcSetupCancel" id="dc-setup-cancel" data-autofocus>Cancel</button>` : html`<button class="btn brand" data-act="dcSetup" id="dc-setup" data-autofocus>Set it up</button>${v?.on_pf === true && !m?.terms ? html`<button class="btn out" data-act="dcTorrent" id="dc-torrent">Use my torrent app instead</button>` : ""}`,
  };
}
const minutes = (s) => (s < 60 ? "less than a minute left" : `about ${Math.ceil(s / 60)} min left`);
/** A download kept unchecked: what is there, and the two ways on (check it, or take it away). */
function keptNote(dl) {
  return note("warn", "warn", html`<b>Downloaded, not checked</b><br>${dl.why || "Hugging Face couldn't be asked to check it, so OpenHydra doesn't use it yet."}${dl.kept ? html` Its files are in <span class="mono">${dl.kept}</span>.` : ""}`);
}
const keptButtons = (dl, back) => html`<button class="btn brand" data-act="dcRecheck" id="dc-recheck" data-autofocus>Check again</button>${dl.kept ? html`<button class="btn out bad" data-act="dcRemove" id="dc-remove">Remove what was downloaded</button>` : ""}${back ? html`<button class="btn gh" data-act="dcBack" id="dc-back">Back</button>` : ""}`;
function runStep(j) {
  const dl = j.dl || {};
  if (dl.state === "unchecked") return { b: keptNote(dl), f: keptButtons(dl, true) };
  if (dl.state === "waiting_check") return { b: html`<div class="dcline"><span class="spin"></span><div><b>Downloaded. Waiting for Hugging Face to check it…</b><small>Hugging Face couldn't be reached just now. It is tried again by itself for a few minutes. Nothing is downloaded again.</small></div></div>`, f: html`<button class="btn out" data-act="close" id="dc-hide" data-autofocus>Hide</button><span class="grow"></span><button class="btn gh" data-act="dcCancel" id="dc-cancel">Cancel</button>` };
  const p = pctOf(dl), known = dl.total > 0 && dl.done != null, checking = dl.state === "checking", waiting = dl.state === "queued";
  if (dl.state === "failed" && dl.check) return { b: note("bad", "warn", html`<b>It couldn't be used.</b> ${dl.why || ""}`), f: html`<button class="btn brand" data-act="dcDownload" id="dc-retry" data-autofocus>${ic("dl")}Download</button><button class="btn out" data-act="dcBack" id="dc-back">Back</button>` };
  if (dl.state === "failed") return { b: note("bad", "warn", html`<b>The download didn't finish.</b> ${dl.why || ""}`), f: html`<button class="btn brand" data-act="dcDownload" id="dc-retry" data-autofocus>Try again</button><button class="btn out" data-act="dcBack" id="dc-back">Back</button>` };
  const line = checking ? "Reading it and comparing its fingerprint with the one Hugging Face publishes."
    : waiting ? "It starts when the download before it has finished."
    : dl.state === "finding" ? "Looking for people sharing it…"
    : !known ? "How much has arrived isn't known until it finishes."
    : dl.speed > 0 ? `${(dl.speed / 1e6).toFixed(1)} MB/s${dl.eta > 0 ? ", " + minutes(dl.eta) : ""}` : "Starting…";
  const head = checking ? "Checking the file…" : waiting ? "Waiting its turn" : known ? `${sizeWords(dl.done) === "—" ? "0 MB" : sizeWords(dl.done)} of ${sizeWords(dl.total)}` : "Downloading…";
  const from = waiting || checking ? "" : dl.via === "swarm" ? moreP("discover.run.from", "Coming through the Pirate Face swarm: from people sharing it, and from Hugging Face behind it.", "If the swarm stops, the file comes from Hugging Face.", { cls: "sm sub", name: "where the download comes from" }) : dl.via === "hf" ? html`<p class="sm sub">Coming from Hugging Face.</p>` : "";
  return {
    b: html`<div class="dcline">${known || waiting ? "" : html`<span class="spin"></span>`}<div><b>${head}</b><small>${line}</small></div>${known ? html`<b class="num dcpct">${p}%</b>` : ""}</div>${known ? html`<div class="dcbar" role="progressbar" aria-label="${checking ? "Checking" : "Downloaded"}" aria-valuenow="${p}" aria-valuemin="0" aria-valuemax="100"><i style="${"width:" + p + "%"}"></i></div>` : ""}${from}`,
    f: html`<button class="btn out" data-act="close" id="dc-hide" data-autofocus>Hide</button><span class="grow"></span><button class="btn gh bad" data-act="dcCancel" id="dc-cancel">Cancel download</button>`,
  };
}
const SWARM_BEHIND = "The swarm is people sharing the model, with Hugging Face behind them; the tool doesn't say how much came from each.";
/** `cameFrom` for the dialog: the line in view, the swarm's explanation behind More. */
function cameFromP(dl) {
  const t = cameFrom(dl);
  if (!t.includes(" " + SWARM_BEHIND)) return html`<p class="sm sub">${t}</p>`;
  return moreP("discover.done.from", t.replace(" " + SWARM_BEHIND, ""), SWARM_BEHIND, { cls: "sm sub", name: "where the files came from" });
}
/** Where a finished download came from, from the tool's own result lines. */
export function cameFrom(dl) {
  const sw = +dl?.from_swarm || 0, hf = +dl?.from_hf || 0, n = sw + hf, files = (k) => `${k} file${k === 1 ? "" : "s"}`;
  if (!n) return `${+dl?.had > 1 ? "The files were" : "The file was"} on this device already, in the Hugging Face cache. Nothing was downloaded.`;
  const why = { stalled: "The swarm stopped sending.", no_answer: "Pirate Face or its swarm didn't answer." }[dl.hf_why] || "";
  const behind = SWARM_BEHIND;
  const where = !sw ? `Came from Hugging Face, not from the swarm.${why ? " " + why : ""}`
    : !hf ? `Came through the Pirate Face swarm. ${behind}`
    : `${files(sw)} came through the Pirate Face swarm and ${hf} from Hugging Face.${why ? " " + why : ""} ${behind}`;
  return `${where} ${n > 1 ? "They are" : "It is"} kept in this device's Hugging Face cache.`;
}
/** The file being read, or why it was refused; nothing otherwise. */
function fileLine(j) {
  const f = j.file;
  if (!f) return "";
  if (f.state === "checking") { const p = pctOf(f); return html`<div class="dcline"><div><b>Checking the file… ${p}%</b><small>Reading it and comparing its fingerprint with the one Hugging Face publishes.</small></div><button class="btn sm gh" data-act="dcCancel">Cancel</button></div><div class="dcbar" role="progressbar" aria-valuenow="${p}" aria-valuemin="0" aria-valuemax="100"><i style="${"width:" + p + "%"}"></i></div>`; }
  if (["mismatch", "incomplete", "failed", "private_deployment"].includes(f.state)) return note("bad", "warn", html`<b>${f.state === "mismatch" ? "Not accepted" : f.state === "incomplete" ? "Not finished yet" : "Couldn't check it"}</b><br>${f.why}`);
  return "";
}
function sentStep(v, j, m) {
  const several = v?.parts > 1, cant = uncheckable(m);
  const wait = more("discover.sent.wait", "waiting for your torrent app", "You can close this and open the model here again later. If it stays at 0%, your torrent app may be too old for this kind of torrent. Update it, or use a current version of qBittorrent or Transmission.");
  const show = cant ? html`<li><span class="n">2</span><div><b>OpenHydra can't check it</b><small>${cant}</small></div></li>` : html`<li><span class="n">2</span><div><b>Show OpenHydra the ${several ? "files" : "file"}</b><small>It checks the ${several ? "files" : "file"}, then you can add ${several ? "them" : "it"} to your engine.</small></div><button class="btn sm out" data-act="dcPick" id="dc-pick" ${busyFile(j) ? html`disabled` : ""}>Choose ${several ? "files" : "file"}…</button></li>`;
  return {
    b: html`${note("ok", "check", html`<b>Sent to your torrent app</b><br>It may ask where to save the file. OpenHydra can't see its progress.`)}<ul class="dcsteps"><li><span class="n">1</span><div><b>Wait for it to finish</b><small>Leave your torrent app open. ${wait.btn}</small>${wait.body}</div></li>${show}</ul>${fileLine(j)}<p class="sm sub">Nothing opened? ${inApp(v) ? html`You may not have a torrent app. <button class="lnk" data-act="dcBack" id="dc-back">Download it here instead</button>` : html`Copy the magnet link and add it in your torrent app yourself.`}</p>`,
    f: html`<button class="btn pri" data-act="close" id="dc-done" data-autofocus>Done</button><button class="btn gh" data-act="dcMagnet" id="dc-magnet">Copy magnet link</button>`,
  };
}
const busyFile = (j) => ["choosing", "checking"].includes(j.file?.state);
// ── the engines a checked file can go to ──
/** The llama.cpp the app started (backend: llama_run.rs), as it last said. */
let own = { state: "off" };
/** For Engines: that llama.cpp's model and state, or null when the app runs none. */
export const ownRun = () => (["starting", "running", "finishing", "stopping"].includes(own.state) ? own : null);
const readOwn = () => call("engine_run_status").then((v) => { own = v?.state ? v : { state: "off" }; }, () => {});
/** The name the network, and the app's chat, know an engine's model `m` by. */
const publicName = (m) => snap?.share?.public_ids?.[m] || m;
/** Is `m` offered to others now? Stopping its engine ends that first. */
export function offeredNow(m) {
  const p = boot.policy;
  if (!p || !state?.provider?.status?.running || !policyKnows(m, p)) return false;
  const shared = p.mode === "all" || (p.models || []).includes(m);
  return shared && (p.scopes?.[m] || p.default_scope) !== "device";
}
const ADDED = ["done", "already"];
/** The engines that have it and can answer: [engine, the model's name there]. */
function readyIn(d, j) {
  const out = [];
  if (ADDED.includes(j.add?.state)) out.push(["ollama", j.add.model]);
  if (ADDED.includes(j.lm?.state)) out.push(["lm-studio", j.lm.model]);
  if (own.state === "running" && ownIs(d)) out.push(["llama.cpp", own.model]);
  return out;
}
const ownIs = (d) => !!own.repo && low(own.repo) === low(d.repo) && own.version === d.ver;
/** The model Share… is about: in the engine used last. */
const readyModel = (d, j) => { const r = readyIn(d, j); return (r.find(([e]) => e === j.last) || r[0])?.[1] || ""; };
/**
 * What to say of a model an engine here has, and its button. The app's chat reaches this computer's
 * models through sharing, so it needs sharing to run (the model itself can stay on this computer).
 */
function chatPart(engine, j) {
  const sh = sharing(), busy = j.chat?.engine === engine && j.chat.busy;
  if (!sh.running) return { s: "To chat with it here, start sharing. It stays on this device unless you choose to share it.", b: html`<button class="btn sm out" data-act="go" data-arg="share">Open sharing</button>` };
  const again = j.chat?.engine === engine && j.chat.state === "waiting";
  const s = again ? (["paused", "held", "scheduled_off"].includes(sh.state) ? "Sharing is paused. You can chat with it once sharing goes on." : "OpenHydra doesn't see it yet. Try again in a moment.") : "Ready to chat with.";
  return { s, b: html`<button class="btn sm out" data-act="dcChat" data-arg="${engine}" ${busy ? html`disabled` : ""}>${busy ? html`<span class="spin"></span>` : ""}Chat</button>` };
}
const answersWords = (n) => (n === 1 ? "1 answer" : `${n} answers`);

function ollamaRow(j) {
  const a = j.add || {}, has = ADDED.includes(a.state), adding = a.state === "copying" || a.state === "creating", chat = has ? chatPart("ollama", j) : null;
  const there = !has && !adding && !!j.rows?.find((r) => r.id === "ollama")?.here;
  return { ok: has, t: has ? "In Ollama" : there ? "Ollama has this model" : "Add it to Ollama",
    s: has ? chat.s : there ? "It was added before." : adding ? (a.state === "creating" ? "Ollama is making the model…" : `Copying… ${pctOf(a)}%`) : "Makes a copy in Ollama, so you can run it.",
    b: has ? chat.b : adding ? html`<button class="btn sm brand" disabled><span class="spin"></span>Adding…</button>${a.state === "copying" ? html`<button class="btn sm gh" data-act="dcCancel">Cancel</button>` : ""}` : html`<button class="btn sm brand" data-act="dcAdd">${there ? "Use it" : "Add"}</button>`,
    // Added, with something to know (Ollama spells the name its own way): said beside the success.
    why: a.why && has ? note("info", "info", a.why) : a.why && !adding && !has ? note("bad", "warn", a.why, a.state === "not_answering" ? html`<button class="btn sm out" data-act="go" data-arg="engines">See engines</button>` : "") : "" };
}
function lmRow(r, v, j, cls) {
  const a = j.lm || {}, has = ADDED.includes(a.state), busy = a.state === "busy", copy = r.how === "copy" || a.state === "only_copy";
  // It is in LM Studio, but the app can't use it there yet.
  const almost = a.state === "no_server" || a.state === "not_seen", chat = has ? chatPart("lm-studio", j) : null, there = r.here === true && !a.state;
  const windows = S.os === "win" ? " LM Studio may open black windows for a moment." : "";
  return { ok: has, t: has || almost ? "In LM Studio" : there ? "LM Studio has this file" : "Add it to LM Studio",
    s: has ? chat.s : there ? "It was added before." : busy && a.waiting ? a.waiting : busy ? (copy ? "LM Studio is copying the file…" : "LM Studio is adding the file…") + windows : almost ? "" : copy ? `Makes a copy: ${sizeWords(v?.size)} more, on the disk where LM Studio keeps its models.` : r.how === "hard_link" ? "Uses this same file, so it takes no more space." : "Links to this file, so it takes no more space. If you remove the download, the link breaks.",
    b: has ? chat.b : busy ? html`<button class="btn sm ${cls}" disabled><span class="spin"></span>Adding…</button><button class="btn sm gh" data-act="dcCancel">Cancel</button>` : html`<button class="btn sm ${cls}" data-act="dcLm" data-arg="${copy ? "copy" : ""}">${almost ? "Try again" : a.state === "only_copy" ? "Add a copy" : there ? "Use it" : "Add"}</button>`,
    why: a.why && has ? note("info", "info", a.why) : a.why && !busy ? note(almost ? "warn" : "bad", "warn", a.why) : "" };
}
function llamaRow(d, v, j, cls) {
  const mine = ownIs(d), st = mine ? own.state : "off", run = j.run || {}, fit = fitHere("gguf", v?.size), big = fit === "large";
  const stop = (label, now = "") => html`<button class="btn sm gh" data-act="engineRunStop" data-arg="${now}">${label}</button>`;
  const t = "Run it in llama.cpp", spin = html`<button class="btn sm ${cls}" disabled><span class="spin"></span>Starting…</button>`;
  const giving = own.state === "finishing" ? `It is giving ${answersWords(own.answers)} to others and stops when ${own.answers === 1 ? "that is" : "those are"} finished.` : "";
  if (st === "running") {
    const chat = chatPart("llama.cpp", j);
    // While Run is under way the sharing choices read before it don't know the model yet.
    const s = !run.busy && offeredNow(own.model) ? "Shared now: stopping it ends the sharing first. " : chat.s === "Ready to chat with." ? "" : chat.s + " ";
    return { ok: true, t: "Running in llama.cpp", s: `${s}It runs until you stop it or quit OpenHydra.`, b: run.busy ? html`<span class="spin"></span>` : html`${chat.b}${stop("Stop")}`, why: "" };
  }
  if (st === "starting") return { t: "Starting llama.cpp", s: "Loading the model. A large one can take a few minutes.", b: html`${spin}${stop("Cancel")}`, why: "" };
  if (st === "finishing" || st === "stopping") return { t: "Stopping llama.cpp", s: giving || "One moment.", b: st === "finishing" ? stop("Stop now", "now") : html`<span class="spin"></span>`, why: "" };
  if (run.busy) return { t, s: own.state === "finishing" ? `First, ${own.model} stops. ${giving}` : own.state === "stopping" ? `Stopping ${own.model} first…` : "One moment.", b: html`${spin}${own.state === "finishing" ? stop("Stop now", "now") : ""}`, why: "" };
  if (run.ask) return { t, s: `llama.cpp runs one model at a time, and it is running ${run.ask.model}, which you started here. Stop that one?${run.ask.shared ? " It is shared now: that ends first." : ""}`, b: html`<button class="btn sm ${cls}" data-act="dcRun" data-arg="replace">Stop it and run this</button><button class="btn sm gh" data-act="dcRunKeep">Keep it</button>`, why: "" };
  const why = run.why || (mine && ["failed", "ended"].includes(own.state) ? own.why : "");
  return { t, s: big ? `This device has ${ramWords()} of memory, which isn't enough to run this version.` : `${fit === "tight" ? "A tight fit: close other apps first. " : ""}No copy is made. It runs until you stop it or quit OpenHydra.`,
    b: html`<button class="btn sm ${big ? "out" : cls}" data-act="dcRun">${big ? "Run anyway" : why ? "Try again" : "Run"}</button>`, why: why ? note("bad", "warn", why) : "" };
}
const COMMANDS = {
  vllm: ["Run it in vLLM", "Copy this into a terminal.", "Docker fetches vLLM first if it isn't here, which is large. The model appears in OpenHydra once vLLM answers, after a minute or two."],
  sglang: ["Or in SGLang", "Copy this into a terminal, instead of vLLM's: each takes the whole graphics card."],
  exo: ["Run it in Exo", "Quit Exo if it is open, copy this into a terminal, then choose the model in Exo."],
};
/** Where the file can go: the first engine carries the step's number, the others follow it. */
function engineStep(d, v, fmt, j) {
  // Not a model that answers in text: no engine here is offered for it (owner, 18 Dec 2026).
  const rr = rowOf(d.repo), kind = kindOf(rr.pipe, rr.decision);
  // Hugging Face hasn't said what it is: no engine is offered (it may be an image or a decision model).
  if (rr.known === false) return html`<li><span class="n">1</span><div><b>Not known what kind of model this is</b><small>Hugging Face hasn't said, so OpenHydra doesn't add it to an engine.</small></div></li>`;
  if (kind) return html`<li><span class="n">1</span><div><b>${kind.label}</b><small>${kindWords(kind, fmt)}</small></div></li>`;
  const rows = j.rows || [], one = fmt === "gguf" && v?.parts === 1;
  const ollama = one && (!rows.length || ollamaRuns() || installedEngines.includes("ollama"));
  const shown = ollama ? [ollamaRow(j)] : [];
  // MLX in LM Studio: the app doesn't add it (`lmByHand`), so the step says how, by LM Studio's own
  // downloader, which its documentation gives ("Download an LLM": search by `user/model`).
  if (fmt === "mlx" && engHere("lm-studio") && !engNeeds("lm-studio", fmt)) shown.push({ t: "Add it in LM Studio", s: `OpenHydra adds only GGUF files to LM Studio. In LM Studio, open Discover, search for this name and download it there. LM Studio keeps its own copy, so it downloads ${v?.size > 0 ? sizeWords(v.size) : "the model"} again.`, cmd: d.repo });
  for (const r of rows) {
    const cls = shown.length ? "out" : "brand";
    if (r.id === "lm-studio") shown.push(lmRow(r, v, j, cls));
    else if (r.id === "llama.cpp") shown.push(llamaRow(d, v, j, cls));
    else if (r.command && Object.prototype.hasOwnProperty.call(COMMANDS, r.id)) shown.push({ t: COMMANDS[r.id][0], s: COMMANDS[r.id][1], full: COMMANDS[r.id][2] || "", key: "discover.engine." + r.id, cmd: r.command });
  }
  if (!shown.length && fitHere(fmt, v?.size) === "mac") return html`<li><span class="n">1</span><div><b>Use it on a Mac</b><small>This is an MLX model. It needs an Apple silicon Mac, so no engine on this device runs it.</small></div></li>`;
  if (!shown.length) return html`<li><span class="n">1</span><div><b>Load it in an engine</b><small>${fmt === "gguf" ? `This version is split into ${v?.parts || "several"} files, and OpenHydra adds only one-file versions to Ollama.` : `${ollamaRuns() ? "Ollama is running, but this is" : "This is"} ${fmt === "mlx" ? "an MLX model" : "a Safetensors model"}. See which engines run it.`}</small></div><button class="btn sm out" data-act="go" data-arg="engines">See engines</button></li>`;
  return html`<li class="dceng">${shown.map((x, i) => html`<div class="${x.ok ? "dcrow ok" : "dcrow"}"><span class="${x.ok || !i ? "n" : "n0"}">${x.ok ? ic("check", "sm") : i ? "" : 1}</span><div><b>${x.t}</b>${x.s && x.full ? (() => { const mm = more(x.key, x.t, x.full); return html`<small>${x.s} ${mm.btn}</small>${mm.body}`; })() : x.s ? html`<small>${x.s}</small>` : ""}${x.cmd ? code(x.cmd, true) : ""}</div>${x.b || ""}</div>${x.why || ""}`)}<button class="lnk sm dcmore" data-act="go" data-arg="engines">More engines</button></li>`;
}
function doneStep(d, v, fmt, j, several) {
  const ready = readyModel(d, j), one = fmt === "gguf" && (v?.parts === 1 || j.rows?.length > 0), first = ready ? "" : one ? (j.rows?.length ? "Add it to an engine first" : "Add it to Ollama first") : "Load it in an engine first";
  const where = readyIn(d, j).length > 1 ? ` This shares ${ready}.` : "";
  // A download and a version here from before: every file of it was compared; a chosen file: that file.
  const chosen = j.file?.state === "done" && j.dl?.state !== "done", plural = v?.parts > 1 || fmt !== "gguf";
  const what = chosen ? (v?.parts > 1 ? "The files you chose match the fingerprints" : "The file you chose matches the fingerprint") : plural ? "Its files match the fingerprints" : "The file matches the fingerprint";
  const shared = ready && offeredNow(ready) ? " It is shared now: Share models says with whom." : " It isn't shared until you choose to.";
  return {
    b: html`${note("ok", "check", html`<b>${chosen ? "Checked" : "Downloaded and checked"}</b><br>${what} Hugging Face publishes.`)}${j.dl?.state === "done" ? cameFromP(j.dl) : ""}<ul class="dcsteps">${engineStep(d, v, fmt, j)}${rowOf(d.repo).known === false || kindOf(rowOf(d.repo).pipe, rowOf(d.repo).decision) ? "" : html`<li><span class="n">2</span><div><b>Share it with others</b><small>Let people who can't run it use it from your device.${shared}${first ? ` ${first}${one ? "." : "; then it is in Share models."}` : where}</small></div><button class="btn sm out" data-act="dcShare" id="dc-share" ${first ? html`disabled title="${first}"` : ""}>Share…</button></li>`}</ul>`,
    f: html`<button class="btn pri" data-act="close" id="dc-done" data-autofocus>Done</button>${several ? html`<button class="btn gh" data-act="dcBack" id="dc-other">Other versions</button>` : ""}`,
  };
}
UI.modals.discover = (repo) => {
  if (!pfRepoOk(repo)) return null;
  const r = rowOf(repo), e = models.get(low(repo)), m = e?.m, d = S.dd && low(S.dd.repo) === low(repo) ? S.dd : { repo, ver: "", step: "ask" };
  const v = m?.versions?.find((x) => x.id === d.ver) || null, fmt = m?.format || formatOf(r, listOf(repo)), j = jobOf(repo, d.ver);
  const t = { setup: "One-time setup", run: runTitle(j.dl), sent: "Finish in your torrent app", done: readyWords(r, fmt, v) }[d.step] || (v?.on_pf === true ? "Download with Pirate Face" : "Download");
  const head = html`<div><span class="mname">${nameOf(m?.repo || repo)}</span>${m?.versions?.length > 1 && d.step !== "ask" ? html` ${pill(v?.label || d.ver)}` : ""}<div class="sm sub">${[orgOf(m?.repo || repo), licWords(r.lic), FORMAT[fmt]].filter(Boolean).join(" · ")}</div></div>`;
  let s;
  if (!pub()) s = { b: note("info", "lock", "Hugging Face and Pirate Face are never contacted in a private deployment."), f: html`<button class="btn pri" data-act="close">Close</button>` };
  else if (!m) s = e && !e.busy ? { b: note("bad", "warn", "This model couldn't be read."), f: html`<button class="btn out" data-act="dcReload">Try again</button>` } : { b: html`<div class="empty"><span class="spin"></span><p>Reading its versions…</p></div>`, f: "" };
  else if (!m.versions.length) {
    const none = m.gated ? uncheckable(m) : m.hf === "ok" ? "It has no GGUF, MLX or Safetensors files, so OpenHydra can't tell what to download." : "Its files couldn't be read. Try again in a moment.";
    s = { b: note("info", "info", none), f: html`<button class="btn out" data-act="dcHf" data-arg="${m.repo}" id="dc-hf" data-autofocus>${ic("ext")}Open on Hugging Face</button>${m.hf === "ok" ? "" : html`<button class="btn out" data-act="dcReload" id="dc-reload">Try again</button>`}` };
  } else if (d.step === "setup") s = setupStep(v, m);
  else if (d.step === "run") s = runStep(j);
  else if (d.step === "sent") s = sentStep(v, j, m);
  else if (d.step === "done") s = doneStep(d, v, fmt, j, m.versions.length > 1);
  else { s = askStep(d, m, v); s = { ...s, b: html`${s.b}${fileLine(j)}` }; }
  // A new step takes the focus to its own first control (a redraw keeps it where it is: the controls
  // have ids), and a screen reader hears the state once when it changes.
  const shown = `${m ? "m" : "-"}|${d.step}|${d.ver}`;
  if (d.shown !== shown) { if (d.shown != null) S._focus = true; d.shown = shown; }
  const live = html`<p class="dclive" role="status" aria-live="polite">${liveWords(d, j, m)}</p>`;
  return { t: d.step === "ask" ? html`<span class="dcmag0">${ic(v?.on_pf === true ? "magnet" : "dl")}</span>${t}` : t, label: t, b: html`${head}${s.b}${live}`, f: s.f };
};
/** The download step's title: what the download is now. A check of a download kept here that didn't pass isn't a download that didn't finish (live test 18 Dec 2026). */
function runTitle(dl) {
  const st = dl?.state;
  return st === "unchecked" ? "Not checked yet" : st === "waiting_check" ? "Downloaded" : st === "failed" && dl.check ? "Not checked" : "Downloading";
}
/** The last step's title: "Ready to use" only for a model an engine here can run (not a decision or image model, not one whose kind isn't known, not an MLX one here). */
function readyWords(r, fmt, v) {
  return fitHere(fmt, v?.size) === "mac" || r.known === false || kindOf(r.pipe, r.decision) ? "Downloaded" : "Ready to use";
}
/** The dialog's state in a few words, for a screen reader: only what changes it, never the bytes. */
function liveWords(d, j, m) {
  if (!m) return "Reading its versions";
  const dl = j.dl || {};
  if (d.step === "run") return dl.state === "unchecked" ? "Downloaded, not checked" : dl.state === "waiting_check" ? "Waiting for Hugging Face to check it" : dl.state === "failed" ? (dl.check ? "Not checked" : "The download didn't finish") : dl.state === "checking" ? "Checking the file" : dl.state === "queued" ? "Waiting its turn" : "Downloading";
  if (d.step === "done") { const r = rowOf(d.repo), v = m.versions.find((x) => x.id === d.ver); return readyWords(r, m.format, v) === "Ready to use" ? "Downloaded and checked. Ready to use" : "Downloaded and checked"; }
  if (d.step === "setup") return setup?.why ? "The set-up didn't work" : setup ? "Setting up" : "One-time setup";
  if (d.step === "sent") return "Sent to your torrent app";
  const f = j.file?.state;
  return f === "checking" ? "Checking the file" : ["mismatch", "incomplete", "failed"].includes(f) ? "The file wasn't accepted" : "";
}

// ── what happens ──
/** The dialog open now and its version; null when another, or none, is. */
const open = () => (S.modal?.name === "discover" && S.dd ? S.dd : null);
const same = (d, repo, ver) => !!d && low(d.repo) === low(repo) && d.ver === ver;
async function magnetReply(cmd, d) {
  d.busy = cmd === "discover_open_magnet" ? "torrent" : "magnet"; d.note = null; render();
  let r;
  try { r = cmd === "discover_open_magnet" ? await call("discover_open_magnet", { repo: d.repo, version: d.ver }) : await call("discover_magnet", { repo: d.repo, version: d.ver }); } catch (e) { r = { state: "failed", why: String(e) }; }
  d.busy = "";
  return r || { state: "failed", why: "" };
}
const badNote = (r) => () => note("warn", "warn", r.why || "That didn't work.");
async function copyMagnet(d) {
  const r = await magnetReply("discover_magnet", d);
  if (r.state !== "ok" || !r.magnet) { d.note = badNote(r); if (d.step !== "ask") toast(r.why || "The link couldn't be read."); return; }
  try { await navigator.clipboard.writeText(r.magnet); toast("Magnet link copied"); } catch { toast("The link couldn't be copied."); }
}
Object.assign(UI.acts, {
  // Typing: the search runs once the typing pauses. An emptied field clears the list at once.
  dcType: () => {
    if (timer) clearTimeout(timer);
    timer = null;
    if (!enough(words())) { forget("hf"); forget("pf"); return; }
    timer = setTimeout(() => { timer = null; searchNow(); render(); }, SEARCH_PAUSE);
    timer?.unref?.();
  },
  dcSearch: () => { searchNow(); },
  // The popular list again, after it didn't load.
  dcPopular: () => { if (!showingPopular() || pop.busy) return false; askPopular(); },
  dcSource: async (src) => {
    if (!Object.prototype.hasOwnProperty.call(SRC, src)) return false;
    const was = on(src);
    // Off: its answers go, and one still on its way is dropped.
    if (was) { forget(src); if (src === "hf") queue = []; else checks.clear(); }
    // Hugging Face's popular list: asked for again, if it is wanted, once it is on.
    if (src === "hf") pop = { busy: false, state: "", rows: [], at: 0, token: pop.token + 1 };
    if (!(await flip(SRC[src][2]))) return;
    models.clear();
    // On again: it alone is asked, for the words in the box.
    if (!was && on(src) && enough(words())) searchNow(); else if (found.hf.state || found.pf.state) wantSizes();
  },
  dcCheck: async (repo) => {
    const k = low(repo);
    if (!pfRepoOk(repo) || !pub() || checks.get(k)?.busy) return false;
    const mine = { busy: true }; checks.set(k, mine); render();
    let r;
    try { r = await call("discover_check", { repo }); } catch { r = null; }
    if (checks.get(k) === mine) checks.set(k, { state: r?.state || "unreachable", seeders: Number.isFinite(r?.seeders) ? r.seeders : null });
  },
  // The engine filter: any of the chosen engines.
  dcEng: (id) => { if (!Object.prototype.hasOwnProperty.call(ENG, id)) return false; const now = new Set(S.dc.eng || []); if (now.has(id)) now.delete(id); else now.add(id); S.dc.eng = Object.keys(ENG).filter((e) => now.has(e)); },
  dcClear: () => { S.dc.fits = false; S.dc.eng = []; },
  dcHf: (repo) => { if (pfRepoOk(repo)) call("open_external", { url: `https://huggingface.co/${repo}` }).catch((e) => failToast("Couldn't open it", e)); return false; },
  dcOpen: (repo) => {
    if (!pfRepoOk(repo) || !pub()) return false;
    // Back to where it was: a download under way, or a file already checked.
    const dl = dlOf(repo), kept = models.get(low(repo))?.m, checked = dl ? "" : checkedOf(repo);
    S.dd = { repo, ver: dl?.ver || checked || (kept ? firstVersion(kept) : ""), step: dl ? (dl.dl.state === "done" ? "done" : "run") : checked ? "done" : "ask", note: null, busy: "" };
    S.modal = { name: "discover", arg: repo }; S.pop = null; S._focus = true;
    if (S.dd.step === "done") toDone(S.dd);
    readTool(); loadModel(repo);
  },
  dcReload: () => { const d = open(); if (d) loadModel(d.repo); },
  dcHere: () => { const d = open(); if (d?.ver) toDone(d); },
  // A version with a download of its own goes to it.
  dcVer: (id) => {
    const d = open(); if (!d) return;
    d.ver = id; d.note = null;
    const dl = jobOf(d.repo, id).dl;
    if (dl && !["failed", "cancelled"].includes(dl.state)) { if (dl.state === "done") toDone(d); else d.step = "run"; }
  },
  dcShareFlip: () => flip("discover_share"),
  dcBack: () => { const d = open(); if (d) { d.step = "ask"; d.note = null; } },
  dcTorrent: async () => {
    const d = open(); if (!d || d.busy) return false;
    const r = await magnetReply("discover_open_magnet", d);
    if (r.state === "opened") { d.step = "sent"; return; }
    d.step = "ask";
    d.note = r.state === "no_app"
      ? () => note("warn", "warn", html`<b>No torrent app</b><br>No app on this device opens torrent links. Install one, such as Transmission or qBittorrent, then try again. Or copy the link and use it on another device.`, html`<button class="btn sm out" data-act="dcMagnet">Copy magnet link</button>`)
      : badNote(r);
  },
  dcMagnet: () => { const d = open(); return d && !d.busy ? copyMagnet(d) : false; },
  dcPick: async () => {
    const d = open(); if (!d || !d.ver || busyFile(jobOf(d.repo, d.ver))) return false;
    const { repo, ver } = d;
    setJob(repo, ver, "file", { state: "choosing" }); setJob(repo, ver, "add", null); setJob(repo, ver, "lm", null); setJob(repo, ver, "run", null); render();
    let r;
    try { r = await call("discover_choose_file", { repo, version: ver }); } catch (e) { r = { state: "failed", why: String(e) }; }
    setJob(repo, ver, "file", r?.state && r.state !== "cancelled" ? { state: r.state, why: String(r.why || "") } : null);
    // An earlier download's result isn't this file's: where it came from, or that it was checked.
    if (r?.state !== "cancelled" && jobOf(repo, ver).dl?.state === "done") setJob(repo, ver, "dl", null);
    if (r?.state !== "done") return;
    if (same(open(), repo, ver)) toDone(open()); else toast(`${nameOf(repo)} is checked. Open it in Discover to add it to your engine.`);
  },
  dcAdd: async () => {
    const d = open(); if (!d) return false;
    const { repo, ver } = d, now = jobOf(repo, ver).add?.state;
    if (now === "copying" || now === "creating") return false;
    setJob(repo, ver, "add", { state: "copying", done: 0, total: 0 }); render();
    let r;
    try { r = await call("discover_add", { repo, version: ver }); } catch (e) { r = { state: "failed", why: String(e) }; }
    setJob(repo, ver, "add", r?.state && r.state !== "cancelled" ? { state: r.state, why: String(r.why || ""), model: r.model || "" } : null);
    if (ADDED.includes(r?.state)) {
      setJob(repo, ver, "last", "ollama");
      // So Share, Engines and the chat's model list know it now.
      await refreshEngines(); await refreshPolicy();
      if (!same(open(), repo, ver)) toast(`${nameOf(repo)} is in Ollama`);
    }
  },
  dcLm: async (copy) => {
    const d = open(); if (!d) return false;
    const { repo, ver } = d;
    if (jobOf(repo, ver).lm?.state === "busy") return false;
    setJob(repo, ver, "lm", { state: "busy" }); render();
    let r;
    try { r = await call("discover_add_lmstudio", { repo, version: ver, copy: copy === "copy" }); } catch (e) { r = { state: "failed", why: String(e) }; }
    setJob(repo, ver, "lm", r?.state && r.state !== "cancelled" ? { state: r.state, why: String(r.why || ""), model: r.model || "" } : null);
    if (!r?.model) return;
    if (ADDED.includes(r.state)) setJob(repo, ver, "last", "lm-studio");
    await refreshEngines(); await refreshPolicy();
    if (ADDED.includes(r.state) && !same(open(), repo, ver)) toast(`${nameOf(repo)} is in LM Studio`);
  },
  dcRun: async (replace) => {
    const d = open(); if (!d) return false;
    const { repo, ver } = d;
    if (jobOf(repo, ver).run?.busy) return false;
    setJob(repo, ver, "run", { busy: true }); render();
    let r;
    try { r = await call("discover_run", { repo, version: ver, replace: replace === "replace" }); } catch (e) { r = { state: "failed", why: String(e) }; }
    const why = r?.state === "foreign" ? `A llama.cpp that OpenHydra didn't start is running ${r.model || "a model"} on this device. Stop it where you started it, then try again.` : r?.state === "failed" || r?.state === "port_taken" ? String(r.why || "It couldn't be started.") : "";
    if (r?.state === "running") { setJob(repo, ver, "last", "llama.cpp"); await refreshEngines(); await refreshPolicy(); }
    setJob(repo, ver, "run", r?.state === "other" ? { ask: { model: String(r.model || "another model"), shared: r.shared === true } } : why ? { why } : null);
    await readOwn();
    if (!same(open(), repo, ver)) { if (r?.state === "running") toast(`${nameOf(repo)} is running in llama.cpp`); else if (why) toast(why); }
  },
  dcRunKeep: () => { const d = open(); if (d) setJob(d.repo, d.ver, "run", null); },
  // Also on the Engines screen. Sharing the model ends first; "now" doesn't wait for answers.
  engineRunStop: async (now) => {
    const m = own.model, was = offeredNow(m);
    try { await call("engine_run_stop", { now: now === "now" }); } catch (e) { failToast("Couldn't stop it", e); }
    await readOwn();
    if (ownRun()) return;
    if (was) toast(`${m} has stopped and isn't shared any more`);
    await refreshEngines(); await refreshPolicy();
  },
  dcCancel: async () => {
    const d = open(); if (!d) return false;
    const { repo, ver, step } = d, was = jobOf(repo, ver).dl?.state;
    try { await call("discover_cancel", { repo, version: ver }); } catch { /* nothing ran */ }
    // Waiting for the check: the files are whole and stay, unchecked (the backend says so next).
    if (was === "waiting_check") return;
    if (step === "run") { setJob(repo, ver, "dl", null); if (same(open(), repo, ver)) S.modal = null; toast("Download cancelled"); }
  },
  // Opens the model to this computer when nobody may use it yet, and waits until the chat can reach it.
  dcChat: async (engine) => {
    const d = open(), m = d && readyIn(d, jobOf(d.repo, d.ver)).find(([e]) => e === engine)?.[1];
    if (!m || jobOf(d.repo, d.ver).chat?.busy) return false;
    const { repo, ver } = d;
    setJob(repo, ver, "chat", { engine, busy: true }); render();
    let r;
    try { r = await call("chat_here", { model: m }); } catch (e) { r = { state: "failed", why: String(e) }; }
    setJob(repo, ver, "chat", r?.state === "ready" ? null : { engine, state: r?.state });
    await refreshPolicy();
    if (r?.state === "failed") toast(r.why || "It couldn't be opened.");
    if (r?.state === "ready" && same(open(), repo, ver)) return run("useModelHere", publicName(m));
  },
  // Never by itself: this opens the Share dialog, which asks who can use it and confirms as ever.
  dcShare: async () => {
    const d = open(), m = d && readyModel(d, jobOf(d.repo, d.ver)); if (!m) return false;
    await refreshEngines();
    return run("shareAdd", m);
  },
  // A download kept unchecked: the check alone, no tool and no bytes.
  dcRecheck: async () => {
    const d = open(); if (!d?.ver) return false;
    const { repo, ver } = d, was = jobOf(repo, ver).dl;
    setJob(repo, ver, "dl", { ...was, state: "checking", done: 0, check: true }); d.step = "run"; render();
    let r;
    try { r = await call("discover_download", { repo, version: ver, share: settingOn("discover_share"), checkOnly: true }); } catch (e) { r = { state: "failed", why: String(e) }; }
    if (r?.state !== "queued") setJob(repo, ver, "dl", { ...was, why: String(r?.why || was?.why || "") });
  },
  dcRemove: async () => {
    const d = open(); if (!d?.ver) return false;
    const { repo, ver } = d;
    let r;
    try { r = await call("discover_remove_download", { repo, version: ver }); } catch (e) { r = { state: "failed", why: String(e) }; }
    if (r?.state === "removed") { setJob(repo, ver, "dl", null); d.step = "ask"; toast("What was downloaded was removed"); }
    else toast(r?.why || "It couldn't be removed.");
  },
  // ── stage 2: downloading here ──
  dcDownload: async () => {
    const d = open(); if (!d || !d.ver || !canDownload()) return false;
    const { repo, ver } = d, v = models.get(low(repo))?.m?.versions.find((x) => x.id === ver);
    if (!inApp(v)) return false;
    if (tool === "needs_setup") { setupFor = { repo, ver }; d.step = "setup"; return; }
    setJob(repo, ver, "dl", { state: "queued", done: null, total: v?.size || null }); setJob(repo, ver, "file", null); d.step = "run"; render();
    let r;
    try { r = await call("discover_download", { repo, version: ver, share: settingOn("discover_share") }); } catch (e) { setJob(repo, ver, "dl", { state: "failed", why: String(e) }); return; }
    if (r?.state === "unavailable" || r?.state === "needs_setup") { tool = r.state; setJob(repo, ver, "dl", null); d.step = tool === "needs_setup" ? "setup" : "ask"; }
    // Refused before it began: what runs for this version, if anything, goes on telling how it goes.
    else if (r?.state !== "queued" && jobOf(repo, ver).dl?.state === "queued") setJob(repo, ver, "dl", { state: "failed", why: String(r?.why || "It couldn't be started.") });
  },
  dcSetup: async () => {
    if (setup && !setup.why) return false;
    const asked = setupFor || (open() ? { repo: open().repo, ver: open().ver } : null);
    setup = { step: 0 }; render();
    let r;
    try { r = await call("discover_setup"); } catch (e) { setup = { step: 0, why: String(e) }; return; }
    tool = r?.state === "ready" ? "ready" : r?.state === "needs_setup" ? "needs_setup" : "unavailable";
    const stopped = setup?.stopped;
    setup = tool === "needs_setup" && !stopped ? { step: 0, why: String(r?.why || "It couldn't be set up. Try again.") } : null;
    const d = open();
    if (d && d.step === "setup") {
      if (stopped) { d.step = "ask"; return; }
      if (tool === "ready") return UI.acts.dcDownload();
      if (tool === "unavailable") d.step = "ask";
      return;
    }
    // The dialog was closed meanwhile: said, and the download that was asked for starts.
    if (stopped || !asked) return;
    if (tool !== "ready") { toast(`The download tool wasn't set up. ${r?.why || ""}`.trim()); return; }
    const v = models.get(low(asked.repo))?.m?.versions.find((x) => x.id === asked.ver);
    setJob(asked.repo, asked.ver, "dl", { state: "queued", done: null, total: v?.size || null });
    let q;
    try { q = await call("discover_download", { repo: asked.repo, version: asked.ver, share: settingOn("discover_share") }); } catch (e) { q = { state: "failed", why: String(e) }; }
    if (q?.state === "queued") toast(`The download tool is set up. ${nameOf(asked.repo)} is downloading.`);
    else { setJob(asked.repo, asked.ver, "dl", null); toast(`The download tool is set up, but ${nameOf(asked.repo)} didn't start. ${q?.why || ""}`.trim()); }
  },
  dcSetupCancel: async () => {
    if (!setup || setup.why) return false;
    setup = { ...setup, stopped: true };
    const a = setupFor || open() || {};
    try { await call("discover_cancel", { repo: a.repo || "", version: a.ver || "", setup: true }); } catch { /* nothing ran */ }
  },
});
// The versions are a radio group: the arrow keys choose the next or the one before.
(UI.keys ||= []).push((e) => {
  const t = e.target, d = open();
  if (!d || !t?.matches?.(".dcvers [role=radio]") || !["ArrowDown", "ArrowUp", "ArrowRight", "ArrowLeft"].includes(e.key)) return false;
  const vs = models.get(low(d.repo))?.m?.versions || [];
  const i = vs.findIndex((x) => x.id === d.ver);
  if (!vs.length) return false;
  const n = vs[(Math.max(i, 0) + (e.key === "ArrowDown" || e.key === "ArrowRight" ? 1 : vs.length - 1)) % vs.length];
  UI.acts.dcVer(n.id);
  return true;
});
listen("discover-setup-changed", (p) => { if (setup) { setup = { ...setup, step: +p?.step || 0 }; render(); } });
listen("discover-changed", (p) => {
  if (!p || !pfRepoOk(p.repo) || typeof p.version !== "string") return;
  // Cancelled (here or by another way): an open dialog on that download goes back to its first step.
  if (p.state === "cancelled") { setJob(p.repo, p.version, "dl", null); const d = open(); if (same(d, p.repo, p.version) && d.step === "run") { d.step = "ask"; d.note = null; } render(); return; }
  // An event that arrives after the person cancelled starts nothing again.
  if (!jobOf(p.repo, p.version).dl && p.state !== "done") return;
  // What a "Check again" brings back stays a check (its refusal isn't a download that didn't finish).
  const check = !!jobOf(p.repo, p.version).dl?.check;
  setJob(p.repo, p.version, "dl", check && p.state !== "done" ? { ...p, check: true } : p);
  const seen = same(open(), p.repo, p.version) && open().step === "run";
  if (p.state === "done") { if (seen) toDone(open()); else toast(`${nameOf(p.repo)} is downloaded and checked. Open it in Discover to go on.`); }
  else if (p.state === "failed" && !seen) toast(check ? `${nameOf(p.repo)} couldn't be used. ${p.why || ""}` : `${nameOf(p.repo)} wasn't downloaded. ${p.why || ""}`);
  else if (p.state === "unchecked" && !seen) toast(`${nameOf(p.repo)} is downloaded, but couldn't be checked yet. Open it in Discover to check it again.`);
  render();
});
const progress = (part, states) => (p) => {
  const j = p && typeof p.version === "string" ? jobOf(p.repo || "", p.version)[part] : null;
  // Progress only while the app waits for that answer.
  if (!j || !states.includes(j.state)) return;
  setJob(p.repo, p.version, part, { state: p.state, done: +p.done || 0, total: +p.total || 0 }); render();
};
listen("discover-file-changed", progress("file", ["choosing", "checking"]));
listen("discover-add-changed", progress("add", ["copying", "creating"]));
// LM Studio takes one addition at a time: one that waits for another says so, with its Cancel.
listen("discover-add-changed", (p) => {
  if (p?.state !== "waiting" || typeof p.version !== "string" || jobOf(p.repo || "", p.version).lm?.state !== "busy") return;
  setJob(p.repo, p.version, "lm", { state: "busy", waiting: String(p.why || "Waiting for another model to be added to LM Studio first.") }); render();
});

listen("engine-run-changed", (v) => {
  if (!v?.state) return;
  own = v;
  // It ended by itself: said wherever the person is, and the model lists follow.
  if (v.state === "ended") { toast(`${v.model} stopped. ${v.why}`); refreshEngines(); }
  render();
});
(UI.boot ||= []).push(readOwn);

UI.cmd.push(["search", "Find a model to download", "go", "models|modelTab=discover", "", "discover hugging face pirate face torrent get"]);

/** For tests: forget every answer and job. */
export function forgetDiscover() {
  if (timer) clearTimeout(timer);
  timer = null; queue = []; setup = null; setupFor = null; tool = "unavailable"; asksPython = false;
  pop = { busy: false, state: "", rows: [], at: 0, token: pop.token + 1 };
  forget("hf"); forget("pf"); files.clear(); checks.clear(); models.clear(); kinds.clear(); jobs.clear(); S.dd = null; own = { state: "off" };
  S.dc = { q: "", fits: false, eng: [], sort: "best" };
  for (const k of Object.keys(pending)) delete pending[k];
}
/** For tests: is nothing being searched or read now? */
export const discoverQuiet = () => settled() && !found.hf.busy && !found.pf.busy && !pop.busy;
