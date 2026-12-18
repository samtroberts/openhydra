// Does a model fit this computer? An estimate from the model's size on disk against this
// computer's memory: it needs a little more than its file while running, and what else is running
// matters, so the label is a guide, not a promise. Used by Engines, Share models and Discover.
import { html } from "../html.js";
import { engines } from "../state.js";
import { boot } from "./live.js";
import { S } from "./core.js";

/** What this computer can hold: `well` bytes comfortably, `max` at a squeeze; null when unknown. */
export function budget() {
  return budgetOf(boot.system);
}
/** [`budget`] for the memory `s` describes (system_info's shape: ram_bytes, gpus[].vram_bytes / unified). */
function budgetOf(s) {
  const ram = +s?.ram_bytes || 0;
  const gpus = s?.gpus || [];
  // Apple silicon and other unified memory: the model shares memory with everything else.
  if (gpus.some((g) => g.unified) && ram) return { kind: "unified", well: ram * 0.5625, max: ram * 0.8 };
  const vram = Math.max(0, ...gpus.map((g) => +g.vram_bytes || 0));
  if (vram) return { kind: "gpu", well: vram * 0.83, max: Math.max(vram, ram * 0.8) };
  if (ram) return { kind: "cpu", well: ram * 0.5, max: ram * 0.8 };
  return null;
}
/** "well" | "tight" | "large" for a model of `bytes` on disk; "" when its size or the memory isn't known. */
export function fitOf(bytes) {
  return fitIn(budget(), bytes);
}
const fitIn = (b, bytes) => (!b || !(bytes > 0) ? "" : bytes <= b.well ? "well" : bytes <= b.max ? "tight" : "large");
/**
 * [`fitOf`] for a file in `format`: also "mac", for one that needs an Apple silicon Mac and can't run
 * here at any size. MLX is Apple's, for its own chips. (Exo runs MLX on Linux too, at 0.2 tokens a
 * second on 17 Dec 2026: not a way to use a model.) On a Mac whose chip isn't known yet, nothing is
 * known of its memory either: "".
 */
export function fitHere(format, bytes) {
  const apple = S.os === "mac" && /^(aarch64|arm64)$/.test(boot.system?.arch || "arm64");
  return format === "mlx" && !apple ? "mac" : fitOf(bytes);
}
export const NEEDS_MAC = "Needs an Apple silicon Mac";
const WHY = "An estimate from the model's size and this computer's memory.";
/** The label as a pill; nothing when the fit isn't known. `by`: the engine whose memory it was judged by, when not this computer's. */
export function fitPill(f, by = "") {
  if (f === "mac") return html`<span class="pill " title="MLX models run on Macs with an Apple chip.">${NEEDS_MAC}</span>`;
  const [label, cls] = f === "well" ? ["Runs well", "ok"] : f === "tight" ? ["Tight fit", "warn"] : f === "large" ? ["Too large", ""] : ["", ""];
  const why = by ? `An estimate from the model's size and the memory ${by} reports.` : WHY;
  return label ? html`<span class="pill ${cls}" title="${why}">${label}</span>` : "";
}

// ── what an engine says about its memory (18 Dec 2026) ──
// detect_engines_now › memory: what Exo (/state), ComfyUI (/system_stats) and Ollama (/api/ps) report,
// read for this screen only (nothing of it leaves the computer) and never a check of anything. When
// it clearly isn't this computer, "fits this computer" doesn't describe the engine's models: their fit
// is judged by the engine's memory, or not shown.
const GIB = 1073741824;
/** What the running engine labelled `label` says about memory; null when it says nothing. */
export function engineMemory(label) {
  const m = engines.find((e) => e.label === label)?.memory;
  return m && typeof m === "object" ? m : null;
}
const chipName = (c) => String(c || "").trim().replace(/\s+/g, " ").toLowerCase();
const appleChip = (c) => /^apple m\d/.test(chipName(c));
/**
 * Why what the engine `label` reports is clearly other hardware than this computer, or "" when it
 * isn't clear (then nothing is said, and fits are this computer's):
 * - "several": Exo reports more than one device (its cluster);
 * - "more": it reports more than 10 % and at least 1 GiB more memory than this computer has. Less is
 *   never taken as other hardware: a container's memory limit, WSL or a VM shows less on this very
 *   computer. 10 % is well above how two readings of one computer differ (both read the system's own
 *   total: hw.memsize on a Mac, MemTotal on Linux, the same Windows call) and below the smallest step
 *   between real memory sizes (32 → 36 GB, 12.5 %);
 * - "chip": one Exo device with an Apple chip other than this Mac's (the same names: system_profiler's
 *   "Chip" there, sysctl's brand string here); other chip names aren't compared;
 * - "card": ComfyUI on a Mac reports a graphics card (CUDA and the like): a Mac has none. Card sizes
 *   are never compared: this computer's reading of its card isn't reliable enough (Windows' adapter
 *   memory, integrated graphics, no nvidia-smi).
 */
export function elsewhere(label) {
  const m = engineMemory(label);
  if (!m) return "";
  const s = boot.system, here = +s?.ram_bytes || 0;
  const more = (b) => here > 0 && b > here * 1.1 && b - here >= GIB;
  const devs = Array.isArray(m.devices) ? m.devices : [];
  if (devs.length > 1) return "several";
  if (devs.length === 1) {
    if (more(+devs[0].ram_bytes || 0)) return "more";
    return appleChip(devs[0].chip) && appleChip(s?.cpu) && chipName(devs[0].chip) !== chipName(s.cpu) ? "chip" : "";
  }
  if (more(+m.ram_bytes || 0)) return "more";
  return s?.os === "macos" && (m.cards || []).length ? "card" : "";
}
/**
 * What an engine on other hardware can hold, from what it reports; null when that can't be told. Exo
 * reports no one machine's memory (`ram_bytes` 0: it splits a model across its devices), so none.
 */
function engineBudget(m) {
  const gpus = m.unified ? [{ unified: true }] : (m.cards || []).map((c) => ({ vram_bytes: +c.vram_bytes || 0 }));
  return budgetOf({ ram_bytes: +m.ram_bytes || 0, gpus });
}
/** [`fitOf`] for a model of the engine `label`: by the engine's own memory when it runs on other hardware ("" when that can't be told), else by this computer's. */
export function fitOfEngine(label, bytes) {
  return elsewhere(label) ? fitIn(engineBudget(engineMemory(label)), bytes) : fitOf(bytes);
}
/** The fit pill for a model of the engine `label` (called `name` on screen), of `bytes` on disk. */
export function engineFitPill(label, bytes, name) {
  return fitPill(fitOfEngine(label, bytes), elsewhere(label) ? name || label : "");
}
/** Size on disk of a model one of the running engines has, in bytes (0: its engine doesn't say). */
export function sizeOfModel(id) {
  for (const e of engines) { const v = e.sizes && Object.prototype.hasOwnProperty.call(e.sizes, id) ? +e.sizes[id] : 0; if (v > 0) return v; }
  return 0;
}
