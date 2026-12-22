// Live data: what the node, the sharing policy and the engines say now. This module reads the
// backend on a timer, keeps the answers in ../state.js (shared with the older modules), and offers
// the handful of derived facts every screen needs (is the network reachable, is this computer
// sharing, what does the local API listen on). Screens read these; they never poll themselves.
import { call } from "../bridge.js";
import { state, snap, engines, engineServices, deviceName, setState, setSnap, setEngines, setInstalledEngines, setEngineServices, setDeviceName, infraPeerIds } from "../state.js";
import { store } from "../storage.js";
import { noteSeen, netModels, isDecisionModel } from "../models.js";
import { accumulateStats, loadStats, totalServed, totalUsed, totalCreditsEarned, totalCreditsSpent } from "../stats.js";
import { emit, on } from "../bus.js";
import { S, UI, render, toast } from "./core.js";
import { untilWords, answers } from "./pause.js";

/** Things this module learned once at start. */
export const boot = { version: "", system: null, appimage: null, startedAt: Date.now(), policy: null };

// ── derived facts ──
/** The peer ids of this app's own two helpers (sharing and chat): never "other computers". */
export function ownPeerIds() {
  return new Set([state?.provider?.status?.peer_id, state?.gateway?.status?.peer_id, snap?.libp2p_peer_id].filter(Boolean));
}
/** The network as the status bar words it: starting | connecting | online | idle | offline. */
export function net() {
  // A link to this app's own other helper (an older helper may still list it) isn't the network.
  const own = ownPeerIds(), conns = (snap?.network?.peers || []).filter((p) => !own.has(p.peer_id)), infra = infraPeerIds();
  const peers = conns.filter((p) => !infra.has(p.peer_id)).length;
  const anyOn = !!(state?.provider?.status?.running || state?.gateway?.status?.running);
  const onNetwork = conns.length > 0;
  // A computer that only chats closes its connections after a few minutes without use and
  // reconnects on the next question: that is "idle", not a fault.
  const idle = !!snap?.network?.on_demand?.idle;
  let st = "starting";
  if (state) st = !anyOn ? "connecting" : onNetwork ? "online" : idle ? "idle" : "connecting";
  // Sharing has just started and the provider hasn't answered yet: "Starting…", as the title bar says.
  if (st === "connecting" && state?.provider?.status?.running && !snap?.gate) st = "starting";
  // No link for a while after start (or since the last one): say so, with Retry, instead of "Connecting…" for ever.
  if (st === "connecting" && Date.now() - (lastOnline || boot.startedAt) > 15000) st = "offline";
  return { state: st, peers, links: conns.length, models: netModels().length };
}
let lastOnline = 0;

/** What each rule that holds sharing is called: [title bar, "Sharing is paused …", when it starts again]. */
export const HOLDS = {
  battery: ["Paused on battery", "on battery", "It starts again when this device is plugged in."],
  in_use: ["Paused while in use", "while you use this device", "It starts once the keyboard and mouse have been quiet for a while."],
  hot: ["Paused: running hot", "while this device runs hot", "It starts again once this device has cooled down."],
  in_call: ["Paused during a call", "during a call", "It starts again when the camera and microphone are free."],
};
/** A pause made by hand that is still in force, from the app's own record of it: `{ until }` (unix ms; null: until resumed), or null. */
function keptPause() {
  const k = state?.settings?.share_paused_until_ms;
  if (k == null) return null;
  if (k === 0) return { until: null };
  return k > Date.now() ? { until: k } : null;
}

/** Is `m` kept to this computer, by the sharing choices last read? */
const onlyHere = (m) => { const p = boot.policy; return !!p && (p.scopes?.[m] || p.default_scope) === "device"; };
/**
 * Sharing as the title bar words it. state: off | on | warming | paused | held | scheduled_off |
 * stopping. `running`: the provider runs (in every state but off). `active`: answers being given
 * now (null: unknown). `pausedUntil`: unix ms a timed pause ends at (null: until resumed, or not
 * paused). `hold`: the rule holding sharing ("battery", "in_use", "hot", "in_call"; null: none).
 * The gate (`snap.gate`) is the provider's own word on all of this. A pause made by hand while a
 * rule holds is reported as "paused" (it is what the user can end), with the rule in `hold`.
 * Before the provider has answered at all, it is "warming": one "Starting…" everywhere.
 */
export function sharing() {
  const p = state?.provider?.status, sv = snap?.share, running = !!p?.running;
  // A decision model is never shared, and a model the sharing choices weren't read for yet isn't
  // counted either way: the title bar and Share › Overview count the same models (18 Dec 2026).
  const engineModels = new Set(engines.flatMap((e) => e.models).filter((m) => !isDecisionModel(m) && policyKnows(m)));
  const inUse = !sv ? null : sv.share_mode === "all" ? [...engineModels] : (sv.shared_models || []).filter((m) => engineModels.has(m));
  // A model kept to this computer isn't shared with anyone (Linux run 17 Dec 2026: "Sharing 6 models", two of them only here).
  const count = !inUse ? (p?.announced ?? 0) : inUse.filter((m) => !onlyHere(m)).length;
  const here = !!inUse?.length && !count;
  const g = running ? snap?.gate : null;
  const active = g ? g.in_flight || 0 : null;
  const hold = g?.state === "held" ? g.hold || "rule" : null;
  // Paused by hand under a rule: the gate reports the rule; the pause's end is in the gate (timed)
  // or in the app's record (until resumed).
  const kept = hold ? keptPause() : null;
  const handPaused = g?.state === "paused" || (!!hold && (!!g.paused_until_ms || !!kept));
  const pausedUntil = handPaused ? g.paused_until_ms || kept?.until || null : null;
  let st = !running ? "off" : p.stopping || g?.state === "stopping" ? "stopping"
    : !g ? "warming"
    : handPaused ? "paused"
    : { held: "held", off_by_schedule: "scheduled_off", warming: "warming" }[g.state] || "on";
  // Open, but the provider hasn't made its first announcement yet: its share view is still the
  // agent's empty default (the backend's `share_known` is false), so the count isn't known. Starting,
  // not "0 models" (12 Dec 2026, Linux runs 2 and 3: "You're sharing 0 models" for ~2 s after a start).
  if (st === "on" && snap?.share_known === false) st = "warming";
  // `label` is short (the title bar); `long` adds the rule under a pause, and the answers still finishing.
  const label = st === "off" ? "Not sharing"
    : st === "stopping" ? (active ? `Stopping · ${answers(active)} to finish` : "Stopping…")
    : st === "paused" ? (pausedUntil ? `Paused until ${untilWords(pausedUntil)}` : "Sharing paused")
    : st === "held" ? (HOLDS[hold]?.[0] || "Paused by a rule")
    : st === "scheduled_off" ? "Off by schedule"
    : st === "warming" ? "Starting up…"
    : g?.state === "limited" ? `Light sharing · ${count} model${count === 1 ? "" : "s"}`
    : g?.state === "private_only" ? "Sharing with your groups only"
    : count ? `Sharing ${count} model${count === 1 ? "" : "s"}` : here ? "On, for this device" : "0 models shared";
  const closed = st === "paused" || st === "held" || st === "scheduled_off";
  const under = st === "paused" && hold ? ` · also paused ${HOLDS[hold]?.[1] || "by a rule"}` : "";
  const why = running ? null : notStartedWhy(p?.engine_not_started);
  const lbl = why ? "Sharing couldn't start" : label;
  return { state: st, running, count, here, active, pausedUntil, hold, why, label: lbl, long: lbl + under + (closed && active ? ` · finishing ${answers(active)}` : "") };
}

// ── why sharing can't start: an engine installed as a system service (Linux, 12 Dec 2026) ──
// OpenHydra never starts a second copy of an engine beside its system service, so while that
// service is stopped (or still starting) sharing can't start, and the person has to act. The words
// are the backend's (agent/src/engine_service.rs), from either of two places: the helper's exit 78
// (`engine_not_started`), or `engine_services`, read with the engine list, which is the fresher.
const SERVICE_ENGINE = { ollama: "Ollama" };
/**
 * Why the engine `id`'s system service keeps it from sharing now: { reason: "service_stopped" |
 * "service_starting", engine, text, command }, or null (no service, or the engine answers).
 */
function serviceWhy(id) {
  const v = engineServices[id];
  if (!v?.text || engines.some((e) => e.label === id)) return null;
  const engine = SERVICE_ENGINE[id] || id;
  return v.state === "stopped" ? { reason: "service_stopped", engine, text: v.text, command: v.command || null }
    : { reason: "service_starting", engine, text: v.text, command: null };
}
/**
 * With no engine that has models, the first system service that keeps sharing from starting
 * (see serviceWhy), or null. Share says this instead of "No local models found" (12 Dec 2026).
 */
export function serviceBlocking() {
  if (engines.some((e) => e.models.length)) return null;
  for (const id of Object.keys(engineServices)) { const w = serviceWhy(id); if (w) return w; }
  return null;
}
/**
 * Why sharing (which is off) couldn't start, or null. `back` is the backend's engine_not_started
 * (the helper ended with exit 78): what engine_services says of that engine now goes first (it may
 * be starting by now), and once the engine answers the reason no longer holds. Without it: what
 * Share found when it was pressed (`S.shareBlocked`), for as long as it still holds.
 */
function notStartedWhy(back) {
  if (back?.text) {
    const id = String(back.engine || "").toLowerCase();
    if (engines.some((e) => e.label === id)) return null;
    return serviceWhy(id) || back;
  }
  return S.shareBlocked ? serviceBlocking() : null;
}

/**
 * "Resuming your shared models…" (S.resume) stays only while the resumed helper is on its way: it
 * goes once the helper has ended (it failed: the Share screen says why) or has answered (sharing is
 * confirmed), besides its timer (shell.js). Live test 12 Dec: it stayed 18 s above "Sharing couldn't start".
 */
function settleResume() {
  if (!S.resume) return;
  const p = state?.provider?.status;
  const ended = !p?.running && !!(p?.exited || p?.engine_not_started);
  const answered = !!p?.running && !!snap?.gate;
  if (ended || answered) S.resume = false;
}

export function gateway() {
  const port = state?.settings?.gateway_port || 16527;
  // `blocked`: another program holds a port the local API needs (the app's own sentence), or "".
  return { on: !!state?.gateway?.status?.running, port, url: state?.gateway_url || `http://127.0.0.1:${port}/v1`, blocked: state?.gateway?.status?.port_busy || "" };
}

export function device() {
  return { name: deviceName || "This device", peer: state?.provider?.status?.peer_id || state?.gateway?.status?.peer_id || "" };
}

/** Tokens and credits: served, used, the net of each, and whether this computer has ever shared. */
export function wallet() {
  const served = totalServed(), used = totalUsed();
  const credits = Math.round(totalCreditsEarned() - totalCreditsSpent());
  return { served, used, net: served - used, credits, everShared: served > 0 };
}

/** Is `settings.public_network` off (a private deployment)? */
export const privateDeployment = () => state?.settings?.public_network === false;
/**
 * What to check when the network can't be reached: the internet on the public network; in a private
 * deployment, the bootstrap servers it was given (live test 10 Dec: it said "Check your internet").
 */
export const cantReachWords = () => (privateDeployment() ? "Can't reach the bootstrap servers listed in Settings." : "Check your internet connection.");

// ── reads ──
export async function refreshState() {
  let st;
  try { st = await call("get_state"); setState(st); } catch { /* the backend isn't up yet */ }
  if (st?.share_policy_reset) toast("Your sharing preferences couldn't be read and were reset. Pick which models to share, or use “Share everything”.", { ms: 9000 });
  if (st?.schedule_reset) toast("The schedule file couldn't be read. It was set aside as schedule.json.bad, and the default schedule is in force.", { ms: 9000 });
  if (st?.resumed_on_launch && S.resume === undefined) S.resume = true;
  settleResume();
  emit("live", "state"); render();
}
export async function refreshStatus() {
  try { setSnap(await call("status_snapshot")); } catch { setSnap(null); }
  if (net().links) lastOnline = Date.now();
  noteSeen(); accumulateStats();
  // A pause's toast ("Sharing is paused until …  Resume") goes once sharing is no longer paused.
  if (sharing().state !== "paused" && S.toasts.some((t) => t.act === "shareResume")) S.toasts = S.toasts.filter((t) => t.act !== "shareResume");
  settleResume();
  emit("live", "status"); render();
}
export async function refreshEngines() {
  try { setEngines(await call("detect_engines_now")); } catch { setEngines([]); }
  try { setInstalledEngines(await call("installed_engines")); } catch { setInstalledEngines([]); }
  // Linux: an engine installed as a system service, which OpenHydra never starts itself (12 Dec).
  try { setEngineServices(await call("engine_services")); } catch { setEngineServices({}); }
  // A model this computer didn't have when the sharing choices were last read (a version LM Studio
  // renamed, say): its choice is read again now, not at the next save (live test 18 Dec 2026).
  if (boot.policy && !engineNames().every((m) => policyKnows(m))) await refreshPolicy();
  emit("live", "engines"); render();
}
export async function refreshPolicy() {
  try { boot.policy = await readSharePolicy(); } catch { /* keep the last one */ }
  emit("live", "policy"); render();
}

// ── what the sharing choices were read for ──
// The backend answers `read_share_policy` for the models its last engine detection found: a version
// LM Studio renamed by itself gets its model's reach written out (`versions`, and its entry in
// `scopes`). A model detected after that read has no such entry yet, so the default ("Everyone"
// under Share everything) isn't its choice: it isn't known until the next read.
const readFor = new WeakMap();   // a policy read -> the engine models there were when it was asked
const engineNames = () => [...new Set(engines.flatMap((e) => e.models || []))];
/** `read_share_policy`, remembering which of this computer's models it speaks for. */
export async function readSharePolicy() {
  const at = new Set(engineNames());
  const r = await call("read_share_policy");
  if (r && typeof r === "object") readFor.set(r, at);
  return r;
}
/** Does the read `r` (the last one by default) say how model `m` is shared? A read not made through readSharePolicy says it for every model. */
export function policyKnows(m, r = boot.policy) {
  const at = r && typeof r === "object" ? readFor.get(r) : null;
  return !at || at.has(m);
}
/** Start the local API if it isn't running, and wait until it answers. */
export async function ensureGateway() {
  if (state?.gateway?.status?.running) return true;
  try { await call("start_gateway"); } catch (e) { toast(`The local API failed to start: ${e}`, { err: true }); return false; }
  for (let i = 0; i < 24; i++) {
    await new Promise((r) => setTimeout(r, 300));
    try { if (await call("gateway_health")) break; } catch { /* not yet */ }
  }
  await refreshState();
  return true;
}
/** Try the network again now (the status bar's Retry). */
export async function retryNetwork() {
  lastOnline = Date.now();   // back to "Connecting…" for the next 15 s
  try { await call("refresh_models"); } catch { /* reported by the status read */ }
  await ensureGateway();
  await refreshStatus();
}

/** Start the reads. Returns once the first of each is in. */
/**
 * Start-up. The first state (saved settings, sharing) is asked for at once and never waits for
 * anything slow: on Windows the hardware probe (system_info) started PowerShell twice and held the
 * saved settings back for about 12 s (live test 10 Dec, C D10). Order now:
 *   1. get_state, at once (Settings leaves "Loading your settings…" as soon as it answers);
 *   2. alongside it, each on its own and redrawing when it answers: the hardware (system_info), the
 *      AppImage state, the kept counters (loadStats) and this computer's name (device_hostname);
 *   3. the app's version (quick, no probe), then the screens' start-up steps (UI.boot);
 *   4. the engines and the sharing choices, the local API warmed up, the status, then the timers.
 * A side read that fails or never answers blocks nothing.
 */
export async function startLive() {
  setDeviceName(store.get("oh_device", ""));
  const first = refreshState().then(render, () => {});
  const side = (p, done) => Promise.resolve().then(p).then((v) => { done(v); render(); }, () => {});
  side(() => call("system_info"), (v) => { boot.system = v; });
  side(() => call("appimage_status"), (v) => { boot.appimage = v; });
  side(() => loadStats(), () => {});
  if (!deviceName) {
    side(() => call("device_hostname"), (v) => {
      if (deviceName) return;
      setDeviceName(v || "This device");
      store.set("oh_device", deviceName);
    });
  }
  try { boot.version = (await call("app_version")) || ""; } catch { /* unknown */ }
  await first;
  for (const f of UI.boot || []) { try { await f(); } catch (e) { console.error("boot:", e); } }
  await refreshEngines(); await refreshPolicy();
  await ensureGateway();   // warm discovery, so the first question isn't a cold start
  await refreshStatus();
  // (unref: a test's process isn't kept alive by them; in the webview they are plain numbers.)
  for (const [f, ms] of [[refreshState, 2500], [refreshStatus, 2500], [refreshEngines, 10000]]) setInterval(f, ms)?.unref?.();
  // The older modules ask for a re-read through the bus; so may the new screens.
  on("refresh", refreshState);
  on("refresh-status", refreshStatus);
  on("refresh-engines", refreshEngines);
  on("refresh-policy", refreshPolicy);
}

// ── exporting the logs (Network › Logs and Settings › Help share it) ──
/** What an exported log file holds, for the text beside each Export. */
export const LOGS_HOLD = "The file holds the latest lines from sharing and chat (up to 500 each): peer ids, IP addresses (this device's public one too) and file paths that include your user name. It never holds keys or the text of your chats.";
/**
 * Ask where to save both logs, then say where they went, with a Show button. A cancelled Save
 * dialog says nothing. Finder is opened only when Show is pressed.
 */
export async function exportLogsFlow() {
  let path;
  try { path = await call("export_logs"); }
  catch (e) { if (String(e) !== "Cancelled") toast(`Couldn't save the logs: ${e}`, { err: true }); return; }
  if (!path) return;
  toast(`Logs saved to ${path}`, { act: "revealPath", arg: path, actLabel: "Show", ms: 10000 });
}
UI.acts.revealPath = (path) => { call("reveal_path", { path }).catch((e) => toast(`Couldn't show the file: ${e}`, { err: true })); return false; };
