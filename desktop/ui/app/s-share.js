// Share models: this computer answering for other people. Overview, the per-model switches and who
// can use each model, the first-share flow, pausing and stopping (answers being given finish
// first), the scheduler (hours of the week, rules, a memory cap), and (drawn but not built yet) some limits.
//
// The share policy is the file ~/.openhydra/share-policy.json (mode "all" | "list", the models, and
// for each model how far it reaches). The running provider reloads it by itself, so a switch applies
// without a restart. While sharing runs, `snap.share` is the provider's own view (mode, intended
// list, what is really announced); when it is stopped the file is read. Consent to list a model for
// everyone is asked in a native dialog by the backend command that makes it take effect.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { state, snap, engines, installedEngines, deviceName } from "../state.js";
import { store } from "../storage.js";
import { emit, on } from "../bus.js";
import { totalServed, totalUsed, totalCreditsEarned, totalCreditsSpent, lifetimeServed, statModels, statsSeries } from "../stats.js";
import { displayModelName, publicName, isDecisionModel } from "../models.js";
import { fmtUptime, fmtSigned, fmtGB, CREDITS_NOTE } from "../format.js";
import { swarmChoices } from "../swarmbinding.js";
import { S, UI, defaults, go, render, toast, failToast, confirmAsk } from "./core.js";
import { mname, ic, tech, code, planned, plannedInline, plannedScreen, plannedTag, pill, sw, swAct, chk, chkAct, opt, optAct, seg, tabs, stepper, sel, inp, setrow, fld, note, empty, more, moreLine, moreP, moreNote, mlogo, meter, barChart, lineChart, fmtN, tabItems, hidePlanned } from "./kit.js";
import { wallet, boot, privateDeployment, refreshState, refreshStatus, refreshEngines, sharing, serviceBlocking, HOLDS, readSharePolicy, policyKnows } from "./live.js";
import { everyoneText } from "./reach.js";
import { pauseChoices, pauseUntil, untilWords, atWords, answers } from "./pause.js";
import { DAYS, DAY_NAMES, MODES, PRESETS, presetOf, paint as paintWeek, paintRect, clockIn, whenIn, hoursByMode } from "./sched.js";
import { engineFitPill, sizeOfModel } from "./fit.js";
import { warnCardsStop } from "./cardwarn.js";
import { weightsMarks, weightsMark } from "./weights.js";
import { NOT_CHARGED, parseUsdc, fmtUsdc, priceWords, priceShort, PRICE_UNIT, isFree, ownPrices, ownPriceOf, setOwnPrice, loadOwnPrices } from "./prices.js";
import { channelsOn } from "./s-channels.js";

const flowStart = () => ({ step: 0, only: null, pick: null, reach: "", hostOk: false });
// The tabs, [id, label, planned?]: the tab row and the sidebar's sub-items both use this list.
export const SHARE_TABS = [["overview", "Overview"], ["models", "Models"], ["schedule", "Scheduler"], ["limits", "Limits"], ["earnings", "Earnings"]];
UI.sideTabs.share = { key: "shareTab", tabs: SHARE_TABS };
defaults({
  shareTab: "overview", range: "w", pastOpen: !store.get("oh_hidepast", false),
  gsMode: "all", gsPick: {}, pauseSel: "1 h", hostOk: false, schedBrush: "O",
  // Share was pressed and an engine's system service kept it from starting (live.js › serviceBlocking):
  // the Share screen says why for as long as that holds. Cleared by the next start.
  shareBlocked: false,
  // A start or stop of sharing is under way (setSharing): the Share buttons, the title bar's too, are disabled.
  shareBusy: false,
  // The price dialog's two fields (decimal text).
  priceForm: { in: "", out: "", err: "" },
  // The first-share dialog: step 1–5, the models it is limited to (Add model), the ticked models, who.
  sf: flowStart(),
  // Example values for the parts that aren't built (they are only ever drawn inside planned(…)).
  sched: { on: false, preset: "nights", brush: "O", grid: ["FFFFFFFFOOOOOOOOOOOLLLFF", "FFFFFFFFOOOOOOOOOOOLLLFF", "FFFFFFFFOOOOOOOOOOOLLLFF", "FFFFFFFFOOOOOOOOOOOLLLFF", "FFFFFFFFOOOOOOOOOOOLLLFF", "F".repeat(24), "F".repeat(24)], lslots: 2, ltok: "50000", lsmall: true },
  rules: { battery: true, inuse: true, idle: "10", hot: true, call: false },
  power: { battery: false, awake: true, locked: true, lid: false },
  limits: { slots: 8, mem: 11, perday: "0", warm: true, msgs: "0", chars: "0", out: "0", deny: "", attest: false, attested: false, paid: false },
});

// ── words ──
// Who can use a model: [icon, name, one line]. `link`: only people who hold a card that works as a key.
const REACH = {
  device: ["home", "This device only", "Only chats on this device can use it"],
  group: ["lock", "My private groups", "Only members of your private groups"],
  link: ["link", "Only people who hold a card", "Not listed. Only people you send a card to"],
  get public() { const e = everyoneText(); return ["globe", e.label === "Everyone on OpenHydra" ? "Everyone" : e.label, e.listed]; },
};
const SCOPE_OF = { device: "device", group: "private", link: "holder", public: "global" };   // the policy file's words
// The "no group" binding the backend keeps for a model only card holders can use (64 zeros): it is
// never a group, and is never shown as one.
export const NO_GROUP = "0".repeat(64);
/** A model's real groups: its binding without the "no group" mark. */
const realBound = (m) => (scope.swarms.get(m) || []).filter((k) => k !== NO_GROUP);
// The same, short, for the Models table's button (the menu and the button's hover use the long ones).
const REACH_SHORT = { device: "This device", group: "My groups", link: "Card holders", get public() { return everyoneText().short; } };
const RANGE = { d: ["24h", "last 24 hours"], w: ["7d", "last 7 days"], m: ["30d", "last 30 days"] };
const ENGINE_NAME = { ollama: "Ollama", "lm-studio": "LM Studio", "llama.cpp": "llama.cpp", "llama-cpp": "llama.cpp", vllm: "vLLM", sglang: "SGLang", exo: "Exo", comfyui: "ComfyUI" };
const engineName = (label) => ENGINE_NAME[label] || label || "—";
const NO_MODELS = "No local models found — start or install an engine to share";
/** An engine answers but has no model (installing one downloads none): its name, else "". */
const emptyEngine = () => { const e = !engines.some((x) => x.models.length) && engines[0]; return e ? engineName(e.label) : ""; };
const canDiscover = () => state?.settings?.public_network !== false;
/** Why there is nothing to share, as a toast. */
const noModels = () => { const e = emptyEngine(); return !e ? NO_MODELS : `${e} is running but has no model. ${canDiscover() ? "Find one in Models › Discover." : "Download one with it first."}`; };
/** The same, as the Share models tab's empty panel. */
function nothingHere() {
  const e = emptyEngine();
  if (!e) return empty("cpu", "No engine is answering", "Start Ollama, LM Studio, vLLM, SGLang, llama.cpp or Exo, then rescan.", html`<button class="btn sm out" data-act="go" data-arg="engines">Engines</button>`);
  return canDiscover() ? empty("cpu", "No model yet", `${e} is running but has no model. Find one in Models › Discover.`, html`<button class="btn sm out" data-act="go" data-arg="models|modelTab=discover">Find a model</button>`)
    : empty("cpu", "No model yet", html`${e} is running but has no model. Download one with it${e === "Ollama" ? html`, for example <span class="mono">ollama pull qwen2.5:7b</span>` : ""}, then rescan.`);
}
const PAUSE_NOTE = "Answers being written now will finish.";
const PAUSE_MORE = "Pausing never lowers your reputation: other peers are told you're closed and go elsewhere at once (older apps are told you're busy). Your own chats keep working, and a group you own stays reachable, so invitations and renewals keep working.";
const many = (n, one, more = one + "s") => `${n} ${n === 1 ? one : more}`;
/** A settings row like kit.js › setrow, with its More under its own key: a row's label can be on two
 *  views at once (the Limits tab under the first-share dialog, Settings over this screen). */
const srow = (key, label, desc, ctl, full, below = "") => setrow(label, desc, ctl, full, below, key);
// Room for the "Planned" tag, which sits in the top right corner of a planned block.
const TAGROOM = html`<span style="width:62px;flex:none"></span>`;
// Example rows for the parts that aren't built.
const EX_WEEK = ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"];
const EX_WANTED = [["llama3.3:70b", 212, 1, "big"], ["qwen3-coder:30b", 148, 2, "large"], ["flux.1-schnell", 96, 1, "big"], ["phi-4:14b", 61, 3, "tight"]];
const EX_LIVE = [["qwen3:8b", "12D3…9f04de", "Europe", 412, "width:62%"], ["qwen3:8b", "Asha · Family", "private group", 96, "width:18%"]];
// A model whose name says it is uncensored is shared with everyone only after the user agrees, once
// per model (the share policy's `uncensored_consent`). The same rule as the agent's
// `is_uncensored_name` (agent/src/share_policy.rs): the name contains one of these, in any case.
export const UNCENSORED_WORDS = ["abliterat", "uncensor", "decensor"];
export const isUncensoredName = (m) => UNCENSORED_WORDS.some((w) => String(m || "").toLowerCase().includes(w));
// Deleting a model from its engine: only Ollama has a delete call. Why the others can't, in the
// backend's own words (desktop/src-tauri/src/main.rs › engine_cannot_delete).
export const CANNOT_DELETE = {
  "lm-studio": "LM Studio has no way to delete a model from another app. Delete it in LM Studio, under My Models.",
  "llama.cpp": "llama.cpp serves the file it was started with. Stop it, then delete the file yourself.",
  vllm: "This engine serves the model it was started with and can't delete it. Its files are in your Hugging Face cache.",
  sglang: "This engine serves the model it was started with and can't delete it. Its files are in your Hugging Face cache.",
  exo: "OpenHydra can't delete a model from Exo. Remove it in Exo itself.",
  comfyui: "ComfyUI keeps its models as files in its models folder. Delete the file there.",
};
const cannotDelete = (label) => (label === "ollama" ? null : CANNOT_DELETE[label] || "This engine has no way to delete a model from here.");

// ── the share policy ──
const running = () => !!state?.provider?.status?.running;
const shareActiveModels = () => [...new Set(engines.flatMap((e) => e.models))];
// The models that can be shared: a decision model (its engine says it only decides, models.js ›
// isDecisionModel) is shown, but can't be shared yet: every way out of this computer is a chat.
const shareableModels = () => shareActiveModels().filter((m) => !isDecisionModel(m));
export const DECISION_WHY = "It answers yes or no, picks a label or gives a score, and doesn't chat, so it can't be shared yet.";
const engineFor = (m) => { for (const e of engines) if (e.models.includes(m)) return e.label; return null; };

let policy = null;                    // { mode: "all" | "list", models: Set } as intended
let policyLoading = false, savingPolicy = false;
// After a save the new policy stays in force here until the provider's own view shows it (or 10 s
// pass): otherwise a status read from before the save would flip the switch back for a moment.
let pendingSig = null, pendingSince = 0;
const RECONCILE_TIMEOUT_MS = 10000;
const policySig = (pol) => (pol ? `${pol.mode}|${[...pol.models].sort().join(",")}` : "");

// How far each shared model reaches. The provider's status carries none of this, so it is read from
// the file and every field is carried through each save unchanged: a save that left one out would
// read back as its default (consent gone: models silently unlisted; remote publishing: allowed again).
const blankScope = () => ({ read: null, def: "global", byModel: new Map(), consent: new Map(), defConsent: null, allowRemote: true, swarms: new Map(), teams: {}, uncensored: new Map(), versions: new Map(), uncensoredBy: new Set() });
let scope = blankScope();
let scopeLoaded = false, scopeLoadPromise = null;
function loadScope(r) {
  scope = {
    // The read itself: which of this computer's models it speaks for (live.js › policyKnows).
    read: r || null,
    def: r?.default_scope || "global",
    byModel: new Map(Object.entries(r?.scopes || {})),
    consent: new Map(Object.entries(r?.global_consent || {})),
    defConsent: r?.default_global_consent ?? null,
    allowRemote: r?.allow_remote_publish ?? true,
    // model -> the public keys of the groups it is limited to; no entry = every group you own.
    swarms: new Map(Object.entries(r?.swarms || {}).map(([k, v]) => [k, [...(v || [])]])),
    // model -> team names (set by hand in the file today): kept as they are.
    teams: Object.fromEntries(Object.entries(r?.teams || {}).map(([k, v]) => [k, [...(v || [])]])),
    // model -> when the user agreed to share it, named as uncensored, with everyone. Kept when the
    // model is switched off or made private, so it is asked once per model.
    uncensored: new Map(Object.entries(r?.uncensored_consent || {})),
    // Read only, the backend's (18 Dec 2026): a version LM Studio renamed -> the model it was
    // ("K@q4_k_m" -> "K"), which it reaches no more people than; models uncensored by their source's
    // repository name. Never sent back.
    versions: new Map(Object.entries(r?.versions || {}).filter(([k, v]) => typeof k === "string" && typeof v === "string")),
    uncensoredBy: new Set((Array.isArray(r?.uncensored_by_source) ? r.uncensored_by_source : []).filter((m) => typeof m === "string")),
  };
  scopeLoaded = true;
}
// Must be awaited by everything that changes the policy: saving before the file was read would
// write a policy without its reach and consent records.
function ensureScope() {
  if (scopeLoaded) return Promise.resolve();
  if (!scopeLoadPromise) scopeLoadPromise = readSharePolicy().then(loadScope).catch(() => { scopeLoaded = true; }).finally(() => render());
  return scopeLoadPromise;
}
// Read reach and consent again before changing them: the file can change outside this screen (a
// device with control of a group, Settings' reset), and saving an old copy would undo that.
async function reloadScope() {
  if (savingPolicy) return ensureScope();
  try { loadScope(await readSharePolicy()); } catch { await ensureScope(); }
}
function forgetPolicy() { policy = null; pendingSig = null; scopeLoaded = false; scopeLoadPromise = null; }
on("share-policy-reset", () => { forgetPolicy(); render(); });
// live.js read the file (at start, or because someone asked for "refresh-policy"): take it.
on("live", (what) => {
  if (what !== "policy" || !boot.policy || savingPolicy || awaitingConsent) return;
  loadScope(boot.policy);
  if (pendingSig === null || !running()) { pendingSig = null; policy = { mode: boot.policy.mode, models: new Set(boot.policy.models || []) }; }
});

// While a change to "Everyone" or to card holders waits for its native dialog, rows keep showing what they had.
let awaitingConsent = null;
const effectiveScope = (m) => { const s = awaitingConsent || scope; return s.byModel.get(m) || s.def; };
const isGlobal = (m) => effectiveScope(m) === "global";
/** Was model `m` there when the sharing choices were last read (so its reach as read is its own)? */
const choiceKnown = (m) => policyKnows(m, scope.read);
/** Named as uncensored, and the user hasn't agreed to share it with everyone (then it reaches nobody else). */
/** Uncensored by its name, or by its source's repository name (the backend's `uncensored_by_source`). */
export const isUncensoredModel = (m) => isUncensoredName(m) || !!scope.uncensoredBy?.has(m);
const needsHostOk = (m) => isUncensoredModel(m) && !scope.uncensored.has(m);
/** The model a version LM Studio renamed was, or "". */
const baseOf = (m) => scope.versions?.get(m) || "";
/** A shared model's reach in this screen's words; anything unrecognised reads as private groups. */
const reachOf = (m) => { const s = effectiveScope(m); return s === "global" ? "public" : s === "device" ? "device" : s === "holder" ? "link" : "group"; };
const reachWords = (k) => REACH[k][2];

function policyFromSnap() {
  const s = snap?.share;
  // Before its first announcement the provider's view is the agent's empty default (`share_known`
  // false), not its policy: the file is the policy until then (12 Dec 2026, Linux run 3).
  if (snap?.share_known === false) return null;
  return s?.share_mode ? { mode: s.share_mode, models: new Set(s.shared_models || []) } : null;
}
function ensurePolicy() {
  // Sharing off: there is no provider view to wait for, so a save just made is the file as it is;
  // the screen follows the file again at once (12 Dec 2026: an old copy kept here was written back).
  if (!running() && !savingPolicy && pendingSig !== null) pendingSig = null;
  if (running() && !savingPolicy) {
    const p = policyFromSnap();
    if (p) {
      if (pendingSig !== null) {
        if (policySig(p) === pendingSig || Date.now() - pendingSince > RECONCILE_TIMEOUT_MS) { pendingSig = null; policy = p; }
      } else policy = p;
      return;
    }
  }
  if (policy) return;
  const p2 = policyFromSnap(); if (p2) { policy = p2; return; }
  if (!policyLoading) {
    policyLoading = true;
    readSharePolicy()
      .then((r) => { policy = { mode: r.mode, models: new Set(r.models || []) }; loadScope(r); })
      .catch(() => { policy = { mode: "list", models: new Set() }; })
      .finally(() => { policyLoading = false; render(); });
  }
  if (!policy) policy = { mode: "list", models: new Set() };   // nothing shared, until the read lands
}
/** The policy as it is now, awaited: for decisions, not just for drawing. */
async function policyNow() {
  if (running() && policyFromSnap()) { ensurePolicy(); await reloadScope(); return policy; }
  try { const r = await readSharePolicy(); if (!savingPolicy) policy = { mode: r.mode, models: new Set(r.models || []) }; loadScope(r); }
  catch { ensurePolicy(); }
  return policy;
}
async function anythingShared() { const pol = await policyNow(); return pol.mode === "all" || pol.models.size > 0; }
function isModelShared(m) { ensurePolicy(); return policy.mode === "all" || policy.models.has(m); }
function forget(m) { scope.byModel.delete(m); scope.consent.delete(m); scope.swarms.delete(m); delete scope.teams[m]; }
function snapScope() {
  return { read: scope.read, def: scope.def, byModel: new Map(scope.byModel), consent: new Map(scope.consent), defConsent: scope.defConsent, allowRemote: scope.allowRemote,
    swarms: new Map([...scope.swarms].map(([k, v]) => [k, [...v]])), teams: Object.fromEntries(Object.entries(scope.teams).map(([k, v]) => [k, [...v]])), uncensored: new Map(scope.uncensored), versions: new Map(scope.versions || []), uncensoredBy: new Set(scope.uncensoredBy || []) };
}
/** Save mode and models with the reach state as it stands. False (and everything put back) when it fails or the native dialog was declined. */
/**
 * The share policy file for `mode`, `models` and the reach records `sc`: every field carried, teams
 * included. Not the models' sources: they aren't chosen here, and the backend always keeps the file's
 * (main.rs › page_policy; until 17 Dec 2026 a save from here deleted them).
 */
function policyPayload(mode, models, sc) {
  const payload = {
    version: 3, mode, models,
    default_scope: sc.def,
    scopes: Object.fromEntries(sc.byModel),
    global_consent: Object.fromEntries(sc.consent),
    default_global_consent: sc.defConsent,
    allow_remote_publish: sc.allowRemote ?? true,
    swarms: Object.fromEntries([...sc.swarms].filter(([, v]) => v.length)),
    uncensored_consent: Object.fromEntries(sc.uncensored || []),
  };
  const teams = Object.fromEntries(Object.entries(sc.teams || {}).filter(([, v]) => v.length));
  if (Object.keys(teams).length) payload.teams = teams;
  return payload;
}
/**
 * What the user chose in this action, sent with the save (12 Dec 2026): the backend refuses a save
 * that lets more people use a model than this names (`models`: model → scope), or than "Share
 * everything" (`all`). Narrowing and other changes need none.
 */
const chose = (models, to) => ({ models: Object.fromEntries(models.map((m) => [m, to])), all: false });
async function savePolicy(mode, models, scopeBefore = null, choice = null) {
  const prev = policy, prevScope = scopeBefore || snapScope();
  policy = { mode, models: new Set(models) };
  pendingSig = policySig(policy); pendingSince = Date.now();
  savingPolicy = true; render();
  const payload = policyPayload(mode, models, scope);
  let ok = true;
  try { await call("save_share_policy", choice ? { policy: payload, choice } : { policy: payload }); }
  catch (e) { ok = false; policy = prev; scope = prevScope; pendingSig = null; failToast("Save failed", e); }
  finally { savingPolicy = false; }
  emit("refresh-status"); emit("refresh-policy");
  render();
  return ok;
}

// ── starting and stopping ──
let sharingBusy = false;
// What the last stop said: `finishing` answers were being given, so sharing stops when they are done.
let lastStop = { finishing: 0 };
let pauseBusy = false;
/** Pause until `until` (unix ms; null: until resumed), or resume (`until === false`). */
async function setPaused(until) {
  if (pauseBusy) return false;
  pauseBusy = true; render();
  try {
    if (until === false) await call("resume_sharing");
    else await call("pause_sharing", { untilMs: until });
    await refreshState(); await refreshStatus();
    return true;
  } catch (e) { failToast(until === false ? "Resume failed" : "Pause failed", e); return false; }
  finally { pauseBusy = false; render(); }
}
/**
 * Start or stop sharing. `confirmed`: the caller is the share dialog, which just recorded the
 * choice; the backend then records that the user agreed only once its "Start sharing?" sheet is
 * accepted, so a Cancel there leaves the settings as they were. True when it took effect.
 */
async function setSharing(start, confirmed = false) {
  if (sharingBusy) return false;
  setBusy(true);
  try {
    if (start) {
      const anyModels = () => engines.some((e) => e.models.length);
      // The engine list (and `engine_services`) is read every 10 s: read it again on every press,
      // before deciding, so the decision is on what holds now. An engine (or its system service)
      // started a moment ago counts (Linux run 2: Try again just after `systemctl start` went to
      // Engines), and one stopped a moment ago isn't started for (Linux run 3: Share just after
      // `systemctl stop` started the helper for an exit 78). The read takes a few ms (≈5–12 ms on
      // the run's box); the Share buttons are disabled meanwhile (render first).
      render(); await refreshEngines();
      if (!anyModels()) {
        // Linux: the engine is a system service that is stopped or still starting. Say so here, with
        // what to do, rather than "No local models found" on Engines; the helper isn't started (it
        // would only end the same way, exit 78).
        if (serviceBlocking()) { S.shareBlocked = true; if (S.screen !== "share") go("share"); S.shareTab = "overview"; return false; }
        go("engines"); toast(noModels()); return false;
      }
      S.shareBlocked = false;
      // Ask what to share first when nothing is chosen, or when it was never confirmed in the dialog
      // (an older version may have left "share everything" behind).
      if (!confirmed && (!(await anythingShared()) || !state?.settings?.sharing_confirmed)) { setBusy(false); await openShareFlow(); return false; }
      await (confirmed ? call("start_provider", { confirmSharing: true }) : call("start_provider"));
      // Read the state before letting go of the buttons: until it says sharing runs, a press would
      // start a second time (the title bar's button is still "Share this computer").
      await refreshState();
    } else {
      lastStop = (await call("stop_provider")) || { finishing: 0 };
      emit("refresh");
    }
    emit("refresh-status");
    return true;
  } catch (e) { failToast(`${start ? "Start" : "Stop"} sharing failed`, e); return false; }
  finally { setBusy(false); render(); }
}
/** A start or stop is under way: this screen's buttons and the title bar's Share are disabled (`S.shareBusy`). */
function setBusy(on) { sharingBusy = on; S.shareBusy = on; }

async function toggleShareModel(m) {
  // Nothing to switch for a decision model (its row has no switch): its saved choice stays as it is.
  if (isDecisionModel(m)) { toast(`${displayModelName(m)} is a decision model. ${DECISION_WHY}`); return; }
  await policyNow(); await reloadScope();
  const wasShared = policy.mode === "all" || policy.models.has(m), wasRunning = running();
  let mode = policy.mode, models = new Set(policy.models);
  // Switching it off stops the cards sent for it: ask first when there are any.
  if (wasShared && !(await warnCardsStop(m, "off"))) return;
  const before = snapScope();
  if (wasShared) {
    // Off. From "everything", list what is here now minus this one, so the others stay shared. Not a
    // decision model: it is shared with nobody, so listing it would only name it in "Share with
    // everyone?" (live test 18 Dec 2026).
    if (mode === "all") { mode = "list"; models = new Set(shareableModels().filter((x) => x !== m)); }
    else models.delete(m);
    forget(m);
  } else if (mode === "list") {
    models.add(m);
    // Private first, until you choose wider: the switch never makes a model public, also when the
    // file still says "everyone" for it from before (12 Dec 2026).
    if (!scope.byModel.has(m) || scope.byModel.get(m) === "global") { scope.byModel.set(m, "private"); scope.consent.delete(m); }
  }
  if (!(await savePolicy(mode, [...models], before))) return;
  if (!wasRunning && !wasShared) await setSharing(true);
}
async function toggleShareAll() {
  await policyNow(); await reloadScope();
  const wasRunning = running();
  // Off: keep what is shared now as a list; nothing stops, but later models won't join by themselves.
  // (Decision models are left out, as when one model is switched off: they are shared with nobody.)
  if (policy.mode === "all") { await savePolicy("list", shareableModels()); return; }
  if (!state?.settings?.sharing_confirmed) { await openShareFlow(); return; }
  const before = snapScope();
  scope.def = "global"; scope.defConsent = Date.now();   // the native dialog asks when it takes effect
  if (!(await savePolicy("all", [], before, { models: {}, all: true }))) return;
  if (!wasRunning) await setSharing(true);
  // A model named as uncensored isn't shared with everyone by "Share everything" alone: ask.
  const ask = shareableModels().filter((m) => isGlobal(m) && needsHostOk(m));
  if (ask.length) openHostGate(ask, () => agreeUncensored(ask), "all");
}
/** Record the user's agreement to share these models (named as uncensored) with everyone; the backend asks once more in its own dialog. */
export async function agreeUncensored(models) {
  await policyNow(); await reloadScope();
  const before = snapScope(), now = Date.now();
  for (const m of models) {
    scope.uncensored.set(m, now);
    if (scope.byModel.has(m) || scope.def !== "global") { scope.byModel.set(m, "global"); scope.consent.set(m, now); }
  }
  awaitingConsent = before;
  try {
    if (!(await savePolicy(policy.mode, [...policy.models], before, chose(models, "global")))) return false;
  } finally { awaitingConsent = null; render(); }
  toast(models.length === 1 ? `${displayModelName(models[0])} is shared with everyone` : `${many(models.length, "model")} are shared with everyone`);
  return true;
}
/**
 * How model `m` is shared now, read from the file: `{ shared, scope, swarms, uncensoredOk }` (scope
 * "global", "private", "device" or another word; swarms: the groups it is limited to, empty for every
 * group you own; uncensoredOk: false for a model named as uncensored the user hasn't agreed to share).
 */
export async function shareStateOf(m) {
  await policyNow(); await reloadScope();
  return { shared: isModelShared(m), scope: effectiveScope(m), swarms: realBound(m), uncensoredOk: !needsHostOk(m) };
}
/**
 * Change a shared model's reach: "device", "private" or "global". With `swarm` (to "private"): a
 * model already limited to some groups is limited to that one too; an unlimited one stays unlimited.
 * False when nothing changed, the save failed, or its native dialog was declined (then nothing changed).
 * Share models and the card maker both change sharing through this and `applyShare`.
 */
export async function setModelScope(m, next, { swarm = "", agreeUncensored: agree = false } = {}) {
  await policyNow(); await reloadScope();
  const bound = realBound(m);
  const bind = next === "private" && !!swarm && bound.length > 0 && !bound.includes(swarm);
  if (next === effectiveScope(m) && !bind) return false;
  const before = snapScope();
  // Everyone and card holders are asked about in a native dialog first: until it is answered, the row
  // keeps showing what it had ("Card holders · Live" showed while the question was open, 18 Dec 2026).
  if (next === "global") { scope.byModel.set(m, "global"); scope.consent.set(m, Date.now()); awaitingConsent = before; }
  else { scope.byModel.set(m, next); scope.consent.delete(m); if (next === "holder") awaitingConsent = before; }
  if (bind) scope.swarms.set(m, [...bound, swarm]);
  // Card holders, like everyone, may use a model named as uncensored only with the user's agreement
  // (the backend asks once more in its own dialog).
  if (agree && (next === "holder" || next === "global") && isUncensoredModel(m) && !scope.uncensored.has(m)) scope.uncensored.set(m, Date.now());
  try { return await savePolicy(policy.mode, [...policy.models], before, chose([m], next)); }
  finally { if (awaitingConsent) { awaitingConsent = null; render(); } }
}
/**
 * Share `chosen` with one reach, recording that the user chose it here. With `only` the models are
 * added to what is shared; without, they become the whole selection. Starts sharing if it is off.
 */
export async function applyShare(chosen, reach, only, agreeUncensored = false) {
  await policyNow(); await reloadScope();
  const all = shareActiveModels(), wasRunning = running(), to = SCOPE_OF[reach];
  // Not sharing: the file must say what to share before start_provider can ask about it in the
  // native "Start sharing?" sheet, so it is written first and put back exactly as it was if the
  // sheet is declined (or sharing doesn't start). While sharing runs, the save itself asks first.
  let fileBefore = null;
  if (!wasRunning) { try { fileBefore = await call("read_share_policy"); } catch { fileBefore = null; } }
  const policyBefore = { mode: policy.mode, models: new Set(policy.models) };
  let mode = policy.mode;
  const models = new Set(policy.mode === "all" ? all : policy.models);
  const before = snapScope();
  if (!only) {
    mode = "list";
    for (const m of all) if (!chosen.includes(m)) { models.delete(m); forget(m); }
  }
  for (const m of chosen) {
    models.add(m); scope.byModel.set(m, to);
    if (to === "global") scope.consent.set(m, Date.now()); else scope.consent.delete(m);
    // Named as uncensored: shared with everyone only with the user's agreement (the box in the dialog).
    if ((to === "global" || to === "holder") && agreeUncensored && isUncensoredModel(m) && !scope.uncensored.has(m)) scope.uncensored.set(m, Date.now());
  }
  if (!(await savePolicy(mode, mode === "all" ? [] : [...models], before, chose(chosen, to)))) return false;
  // Not sharing: start_provider records the agreement itself, and only once its sheet is accepted.
  // Already sharing: the save above was the agreement (it asked first when it had to).
  if (wasRunning) await call("confirm_sharing").catch(() => {});
  else if (!(await setSharing(true, true))) { await restorePolicy(fileBefore, policyBefore, before); return false; }
  if (state?.settings) state.settings.sharing_confirmed = true;   // until the next read brings it
  const who = reach === "public" ? "everyone" : reach === "device" ? "this device only" : reach === "link" ? "people who hold a card" : "your private groups";
  if (!wasRunning) { await refreshState(); await refreshStatus(); }
  const hold = holdingRule();
  if (hold) toast(`${chosen.length === 1 ? displayModelName(chosen[0]) + " is" : many(chosen.length, "model") + " are"} set up to share with ${who}. ${holdWhen(hold)}`, hold === "in_use" ? { act: "shareInUseToo", actLabel: "Share while in use", ms: 9000 } : { ms: 7000 });
  else toast(`Sharing ${many(chosen.length, "model")} with ${who}`);
  return true;
}
/** The choice that lets `p` (the file as it was before this action) be written back as it was. */
function choiceToRestore(p) {
  const out = { models: {}, all: p?.mode === "all" };
  for (const m of new Set([...(p?.models || []), ...Object.keys(p?.scopes || {})])) {
    const s = (p?.scopes || {})[m] ?? (p?.default_scope === "holder" ? "device" : p?.default_scope || "global");
    out.models[m] = s;
  }
  return out;
}
/** Put the share policy back as it was before a share that didn't happen (the file, then this screen's copy). */
async function restorePolicy(fileBefore, policyBefore, scopeBefore) {
  savingPolicy = true;
  const back = fileBefore || policyPayload(policyBefore.mode, [...policyBefore.models], scopeBefore);
  // Putting back what the file said a moment ago is the user's own earlier choice: named as such.
  try { await call("save_share_policy", { policy: back, choice: choiceToRestore(back) }); }
  catch (e) { failToast("Couldn't put the sharing choices back", e); }
  finally { savingPolicy = false; }
  policy = policyBefore; scope = scopeBefore; pendingSig = null;
  emit("refresh-status"); emit("refresh-policy");
  render();
}
/**
 * The rule holding sharing now, or about to: the provider's gate says which; while it starts (no
 * word from it yet), "in use" when that rule is on, since whoever just pressed Share is at the computer.
 */
function holdingRule() {
  const sh = sharing();
  if (sh.state === "held" || (sh.state === "paused" && sh.hold)) return sh.hold;
  if (running() && !snap?.gate && sched?.schedule?.rules?.not_while_in_use) return "in_use";
  return null;
}
/** When a held share starts, in a sentence. */
function holdWhen(hold) {
  const q = sched?.schedule?.rules?.quiet_minutes;
  if (hold === "in_use" && q) return `It starts once this device has been quiet for ${q} minutes.`;
  return HOLDS[hold]?.[2] || "The rules that hold it are on the Scheduler tab.";
}

// ── the first-share dialog's state ──
function flowView() {
  const f = S.sf || flowStart(), all = shareableModels();
  const list = f.only ? f.only.filter((m) => all.includes(m)) : all;
  const pick = f.pick || Object.fromEntries(list.filter((m) => isModelShared(m)).map((m) => [m, true]));
  return { f, all, list, pick, chosen: list.filter((m) => pick[m]), step: f.step || 1 };
}
/** Open the dialog: for everything (first share), or to add `only` these models. */
async function openShareFlow(only) {
  if (S.modal?.name === "shareflow") return;
  const all = shareableModels();
  if (!all.length) { go("engines"); toast(noModels()); return; }
  await policyNow(); await reloadScope();
  const list = only ? only.filter((m) => all.includes(m)) : all;
  if (!list.length) { toast("That model isn't available from your engine right now"); return; }
  const shared = list.filter((m) => isModelShared(m));
  // Preselect a reach only when the user chose it in this version: an older build's "everything, to
  // everyone" must not arrive already ticked.
  // (Kept to this computer, as a model just added in Discover may be, isn't a choice of who.)
  const reaches = new Set(shared.map((m) => (isGlobal(m) ? "public" : reachOf(m) === "device" ? "" : "group")));
  const pre = state?.settings?.sharing_confirmed && only && shared.length === list.length && reaches.size === 1 ? [...reaches][0] : "";
  S.sf = { step: only ? (list.length === 1 ? 3 : 2) : state?.settings?.sharing_confirmed ? 2 : 1, only: only ? list : null, pick: Object.fromEntries((only ? list : shared).map((m) => [m, true])), reach: pre };
  S.modal = { name: "shareflow" }; S.pop = null;
  render();
}

// ── groups you own (for "limit to chosen groups") ──
// `provided`: groups this computer belongs to and may serve (it holds a provide credential). A
// private model bound to one is served to its members and listed to them (the agent's serve gate
// and swarm adverts); an unbound one is not (open only to groups you own).
let owned = [], provided = [], ownedAt = 0, seenAt = 0;
async function loadOwned() {
  try {
    const all = await call("list_swarms");
    owned = all.filter((s) => s.role === "owner");
    provided = all.filter((s) => s.role === "member" && s.member_can_provide);
  } catch { /* keep the last list */ }
  ownedAt = Date.now();
}
(UI.boot ||= []).push(loadOwned);

// The one-time question about older private models (open to every group you own) is asked by the
// app-level `upgrade` dialog (s-prefs.js), once, wherever the user is; not from this screen as well.

// ── settings this screen shows (saved as they change) ──
const pendingSettings = {};
const settingOn = (k, dflt = false) => { const v = { ...(state?.settings || {}), ...pendingSettings }[k]; return v == null ? dflt : !!v; };
async function saveSetting(k, dflt) {
  // Never before the first read: the payload would reset every other setting.
  if (!state?.settings) { toast("Still loading. Try again in a moment."); return; }
  const v = !settingOn(k, dflt);
  pendingSettings[k] = v; render();
  try {
    await call("save_settings", { settings: { ...state.settings, ...pendingSettings, device_name: deviceName } });
    if (k === "engine_autostart") toast("Saved · applies the next time sharing starts");
    else if (k === "authenticity_checks" && running()) toast("Saved · restart sharing to apply", { act: "shareRestart", actLabel: "Restart", ms: 7000 });
    else toast("Saved");
  } catch (e) { failToast("Save failed", e); }
  await refreshState();
  if (pendingSettings[k] === v) delete pendingSettings[k];
}

// ── overview ──
function shareHero() {
  const open_ = shareableModels().filter((m) => choiceKnown(m) && isModelShared(m)), others = open_.filter((m) => reachOf(m) !== "device");
  // Models kept to this computer aren't shared with anyone; with no other, that is what is said.
  // (The same models as the title bar's count, live.js › sharing: no decision model, none unread.)
  const sh = sharing(), live = sh.running, n = others.length, here = open_.length - n;
  const reaches = [...new Set(others.map((m) => REACH[reachOf(m)][1].toLowerCase()))];
  const giving = sh.active ? ` Giving ${answers(sh.active)} now.` : "";
  const open = live && sh.state === "on";
  const rule = (h) => HOLDS[h]?.[1] || "by a rule";
  const why = sh.why;
  const title = !live ? (why ? (why.reason === "service_starting" ? "Sharing couldn't start yet" : "Sharing couldn't start") : "You're not sharing")
    : sh.state === "stopping" ? "Sharing is stopping"
    : sh.state === "paused" ? (sh.pausedUntil ? `Sharing is paused until ${untilWords(sh.pausedUntil)}` : "Sharing is paused")
    : sh.state === "held" ? `Sharing is paused ${rule(sh.hold)}`
    : sh.state === "scheduled_off" ? "Sharing is off at this hour"
    : sh.state === "warming" ? "Sharing is starting"
    : !n && here ? "Sharing is on, for this device only" : `You're sharing ${many(n, "model")}`;
  const line = !live ? (why ? why.text : "")
    : sh.state === "stopping" ? (sh.active ? `No new requests are taken. It stops when ${sh.active === 1 ? "the answer being written is" : `the ${sh.active} answers being written are`} done.` : "No new requests are taken.")
    : sh.state === "paused" ? (sh.active ? `People who ask are told this device is closed. ${sh.active === 1 ? "1 answer is" : `${sh.active} answers are`} finishing.` : "People who ask are told this device is closed. Your own chats keep working.")
      + (sh.hold ? ` It is also paused ${rule(sh.hold)}: after you resume, ${holdWhen(sh.hold).replace(/^It /, "it ")}` : "")
    : sh.state === "held" ? `${n ? `${many(n, "model")} set up for ${reaches.join(", ")}. ` : ""}${holdWhen(sh.hold)}`
    : sh.state === "warming" ? "Getting the models ready, then listing them on the network."
    : n ? `Open to: ${reaches.join(", ")}.${here ? ` ${here === 1 ? "1 more is" : `${here} more are`} for this device only.` : ""}${giving}` : here ? `${here === 1 ? "The model you switched on works" : `The ${here} models you switched on work`} in your own chats. Nobody else can use ${here === 1 ? "it" : "them"}.` : "No model is switched on. Choose what to share on the Models tab.";
  const tone = open ? "background:var(--ok-soft);color:var(--ok)" : live ? "background:var(--warn-soft);color:var(--warn)" : "background:var(--hover);color:var(--ink2)";
  const box = "width:46px;height:46px;border-radius:13px;display:flex;align-items:center;justify-content:center;" + tone;
  const busy = sharingBusy || pauseBusy ? html`disabled` : "";
  const stop = html`<button class="btn gh sm bad" data-act="stopShare" ${busy}>Stop</button>`;
  const buttons = !live ? html`<button class="btn brand" data-act="shareStart" ${busy}>${ic("share")}${why ? "Try again" : "Share this device"}</button>`
    : sh.state === "stopping" ? html`<button class="btn out sm bad" data-act="stopShareNow" ${busy}>${ic("stop")}Stop now</button>`
    : sh.state === "paused" ? html`<button class="btn pri sm" data-act="shareResume" ${busy}>${ic("share")}Resume</button><button class="btn out sm" data-act="modal" data-arg="pauseuntil" ${busy}>Change…</button>${stop}`
    : html`${sh.state === "held" ? (sh.hold === "in_use" ? html`<button class="btn pri sm" data-act="shareInUseToo" title="Unticks “I'm using this device” on the Scheduler tab">${ic("share")}Share while I use it</button>` : html`<button class="btn gh sm" data-act="set" data-arg="shareTab=schedule">Rules…</button>`) : ""}<button class="btn out sm" data-act="sharePause" data-arg="1 h" ${busy}>${ic("pause")}Pause 1 h</button><button class="btn out sm" data-act="sharePause" data-arg="tomorrow" ${busy}>Until tomorrow</button><button class="btn out sm" data-act="modal" data-arg="pauseuntil" ${busy}>Until…</button>${stop}`;
  return html`<div class="panel pad row wide"><span class="ei" style="${box}">${ic(open ? "share" : live && sh.state !== "stopping" ? "pause" : "stop", "lg")}</span>
    <div class="grow" style="min-width:240px"><div style="font-family:var(--display);font-size:20px;font-weight:650;letter-spacing:-.012em">${title}</div><div class="sub">${line}</div>${!live && why?.command ? html`<div class="col tight" style="margin-top:8px"><span class="sm sub">${why.reason === "service_stopped" ? "Start the service with this command, then press Try again." : "Run this command, then press Try again."}</span>${code(why.command, true)}</div>` : !live && why?.reason === "service_starting" ? html`<div class="sm sub" style="margin-top:8px">Give it a few seconds, then press Try again.</div>` : ""}</div>
    <div class="row tight" style="flex-wrap:wrap;justify-content:flex-end">${buttons}</div></div>`;
}
const exampleFitPill = (f) => ({ well: pill("Runs well", "ok"), tight: pill("Tight fit", "warn"), large: pill("Too large for this device", "") })[f];
const wantedCard = () => planned(html`<div class="panel"><div class="phd"><h3 class="grow">Wanted on the network</h3><span class="sm sub">models people ask for that few peers serve</span>${TAGROOM}</div><div class="tw"><table><thead><tr><th>Model</th><th class="n">Asked for</th><th class="n">Peers</th><th>On this device</th><th></th></tr></thead><tbody>${EX_WANTED.map((r) => html`<tr><td class="mname">${r[0]}</td><td class="n">${r[1]}</td><td class="n">${r[2]}</td><td>${r[3] === "big" ? html`<span class="sm sub">Too large to run here</span>` : exampleFitPill(r[3])}</td><td class="act">${r[3] === "tight" ? html`<button class="btn sm out">Share it</button>` : ""}</td></tr>`)}</tbody></table></div></div>`, "The network doesn't report what people ask for yet");
/** Example memory figures for the planned parts, scaled to this computer when its memory is known. */
function memExample() {
  const ram = boot.system?.ram_bytes ? Math.round(boot.system.ram_bytes / 1073741824) : 16;
  return { ram, cap: Math.round(ram * 0.6875 * 2) / 2, used: (ram * 0.38).toFixed(1) };
}
function servedChart() {
  const r = RANGE[S.range] ? S.range : "w";
  const { slots } = statsSeries(RANGE[r][0]);
  const vol = {}; let anyUsed = false;
  for (const s of slots) for (const [id, v] of Object.entries(s.models)) { if (v.s) vol[id] = (vol[id] || 0) + v.s; if (v.u) anyUsed = true; }
  const top = Object.keys(vol).sort((a, b) => vol[b] - vol[a]), rest = top.slice(2);
  const series = [], colors = [], legend = [];
  const DOT = { c1: "", c2: "background:var(--c2)", c3: "background:var(--c3)", c4: "background:var(--c4)" };
  const add = (vals, color, label) => { series.push(vals); colors.push(color); legend.push(html`<span class="lgd"><i style="${DOT[color]}"></i>${label}</span>`); };
  top.slice(0, 2).forEach((id, i) => add(slots.map((s) => s.models[id]?.s || 0), i ? "c2" : "c1", `Served: ${displayModelName(id)}`));
  if (rest.length) add(slots.map((s) => rest.reduce((a, id) => a + (s.models[id]?.s || 0), 0)), "c4", `Served: ${many(rest.length, "other model")}`);
  if (anyUsed) add(slots.map((s) => Object.values(s.models).reduce((a, v) => a + (v.u || 0), 0)), "c3", "Used");
  const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const labels = slots.map((s) => { const d = new Date(s.end); return r === "d" ? d.getHours() + "h" : r === "w" ? DAYS[d.getDay()] : `${d.getMonth() + 1}/${d.getDate()}`; });
  return html`<div class="panel pad col"><div class="row"><h3 class="grow">Served and used · ${RANGE[r][1]}</h3>${legend}${seg("range", [["d", "24h"], ["w", "7d"], ["m", "30d"]])}</div>
    ${series.length ? barChart(series, labels, { h: 160, colors, unit: " tokens" }) : html`<div class="empty" style="padding:22px">Nothing served or used in the ${RANGE[r][1]} yet.</div>`}</div>`;
}
/** Served ÷ used, as Wallet words it: "—" when nothing was served or used (never "0.0×"), "∞" with nothing used. */
export const giveToGet = (served, used) => (used > 0 ? (served / used ? (served / used).toFixed(1) + "×" : "—") : served > 0 ? "∞" : "—");
// ── "Say hello" (owner, 13 Dec 2026): a short invitation for people sharing early. Public network
// only (a private deployment's people talk to its owner, not us); dismissed for good with ×.
const HELLO_KEY = "oh_hello_dismissed";
export const HELLO_WORDS = "Sharing on OpenHydra early? The people behind OpenHydra would love to hear from you: who you are, where you run it from, what you share. Say hello on Discord or in GitHub Discussions. Entirely up to you: the network never records where you are.";
// In view: the question and where to say hello; behind More: the rest, word for word.
const HELLO_LINE = "Sharing on OpenHydra early? Say hello on Discord or in GitHub Discussions.";
const HELLO_MORE = "The people behind OpenHydra would love to hear from you: who you are, where you run it from, what you share. Entirely up to you: the network never records where you are.";
export function helloNote() {
  if (privateDeployment() || store.get(HELLO_KEY, false)) return "";
  // The buttons sit under the words (they wrap there), so a narrow window doesn't squeeze the text.
  return note("info", "users", html`<div class="col tight"><div>${moreLine("share.hello", HELLO_LINE, HELLO_MORE, "saying hello")}</div><span class="row tight" style="flex-wrap:wrap"><button class="btn sm out" data-act="openLink" data-arg="discord">Discord</button><button class="btn sm out" data-act="openLink" data-arg="discussions">GitHub Discussions</button></span></div>`, html`<button class="btn sm gh" data-act="helloDismiss" aria-label="Don't show this again" title="Don't show this again">${ic("x")}</button>`);
}
UI.acts.helloDismiss = () => { store.set(HELLO_KEY, true); };

function shareOverview() {
  const live = running(), w = wallet();
  if (!live && !w.everShared) {
    return html`${shareHero()}
      <div class="g3">${[["share", "You choose what and who", "Pick a model and who can use it: one group, people you send a card to, or everyone.", ""], ["pause", "You stay in control", "Switch a model off, pause or stop sharing whenever you like; answers being written finish first.", "Set hours on the Scheduler tab, and rules such as “not on battery”."], ["wallet", "It counts what you give", "Each answer you give earns credits, more for a larger model.", "They count what you gave; they are not money and nothing is bought with them."]].map(([i, a, b, rest]) => html`<div class="panel pad col tight"><span style="width:34px;height:34px;border-radius:9px;background:var(--brand-soft);color:var(--brand-text);display:flex;align-items:center;justify-content:center">${ic(i)}</span><b>${a}</b>${rest ? html`<div class="sm sub">${moreLine("share.intro." + i, b, rest, a.toLowerCase())}</div>` : html`<span class="sm sub">${b}</span>`}</div>`)}</div>
      <div class="panel pad col"><h3>What sharing asks of this device</h3><dl class="kv"><dt>Memory</dt><dd>A model takes its size in memory while someone is using it.</dd><dt>Power</dt><dd>Answering uses the processor, so the fan may run.</dd><dt>Privacy</dt><dd>People who use your model send it their questions. Nobody can see your files, and nothing is uploaded: the model stays here.</dd><dt>Running</dt><dd>It works only while OpenHydra is open (it can sit in the ${S.os === "mac" ? "menu bar" : "system tray"}).</dd></dl></div>${wantedCard()}`;
  }
  const t = snap?.transfers, served = totalServed(), used = totalUsed(), earned = totalCreditsEarned();
  const reqs = t?.requests_served ?? 0, mem = memExample();
  const figs = [
    [live ? fmtN(reqs) : "—", "requests answered since sharing started", "", ""],
    [fmtN(served), "tokens served", `${fmtSigned(served - used)} after what you used`, ""],
    ["+" + fmtN(earned), "credits earned", `${fmtSigned(earned - totalCreditsSpent())} after what you spent`, CREDITS_NOTE],
    [giveToGet(served, used), "give-to-get", "served ÷ used", ""],
    ["—", "reputation", "kept by the peers you serve, not here", ""],
  ];
  const now = !live ? "Nothing is being answered while sharing is off."
    : reqs > 0 ? `${many(reqs, "request")} served · ${fmtN(t?.tokens_served ?? 0)} tokens since sharing started` : "Waiting for requests…";
  return html`${shareHero()}${helloNote()}
    <div class="figs">${figs.map((f) => html`<div class="panel fig" title="${f[3]}"><div class="v">${f[0]}</div><div class="l">${f[1]}</div>${f[2] ? html`<div class="d dim">${f[2]}</div>` : ""}</div>`)}</div>
    <div class="split">${hidePlanned() ? html`<div class="panel pad col"><h3>Being answered now</h3><span class="sm sub">${now}</span></div>` : html`<div class="panel">${planned(html`<div class="phd"><h3 class="grow">Being answered now</h3><span class="sm sub num exrow">e.g. 2 of 8 at once · 0 waiting</span>${meter(2, 8)}${TAGROOM}</div>
        <div class="tw"><table><tbody>${EX_LIVE.map((r) => html`<tr class="exrow"><td><span class="exv" title="An example of what this will show">Example</span> <span class="mname">${r[0]}</span></td><td>${r[1]}<div class="xs dim">${r[2]}</div></td><td class="n">${r[3]} tokens</td><td style="width:120px"><div class="prog"><i style="${r[4]}"></i></div></td></tr>`)}</tbody></table></div>`, "A row for each answer in progress isn't shown yet")}
      <div class="sm sub" style="padding:10px 14px;border-top:1px solid var(--line)">${now}</div></div>`}
     <div class="panel pad col"><h3>This device</h3>
      ${planned(html`<div class="col tight"><div class="row nw sm"><span class="grow">Memory in use by models</span><span class="num exrow">e.g. ${mem.used} of ${mem.cap} GB allowed</span>${TAGROOM}</div><div class="prog"><i style="width:55%"></i></div></div><dl class="kv sm" style="margin-top:10px"><dt>Power</dt><dd>Plugged in</dd><dt>Awake</dt><dd>Kept awake while sharing</dd></dl>`, "The app doesn't measure memory or power yet")}
      <dl class="kv sm"><dt>Engine</dt><dd>${engines.length ? engines.map((e) => engineName(e.label)).join(", ") + ", running" : "None running"}</dd><dt>Up for</dt><dd>${live && snap?.uptime_secs != null ? fmtUptime(snap.uptime_secs) : "—"}</dd></dl>
      <button class="lnk sm" style="align-self:flex-start" data-act="set" data-arg="shareTab=limits">Change limits</button></div></div>
    ${servedChart()}
    ${wantedCard()}`;
}

// ── models ──
let rescanning = false, announcing = false;
// ── prices ──
// What this computer asks for each model (prices.json, see ./prices.js). Stating a price charges
// nobody in this version; the screen says so beside every price.
function priceCell(m) {
  if (!ownPrices()) return html`<span class="sm dim">…</span>`;
  const p = ownPriceOf(m);
  // Short in the row ("0.20 in / 0.60 out", the heading gives the unit), spelled out on hover, so the row fits its panel.
  return html`<button class="mpick" data-act="modal" data-arg="${"price|" + m}" title="${(p ? priceWords(p) + ". " : "") + "What this device asks for it. " + NOT_CHARGED}">${p ? priceShort(p) : "Free"}${ic("chev", "sm")}</button>`;
}
function pricesPanel() {
  const priced = Object.keys(ownPrices()?.models || {}).length;
  return html`<div class="panel pad col"><div class="row"><h3 class="grow">Prices</h3>${pill("Charged only with payment channels", "")}</div>
    ${moreP("share.prices.intro", "A price is what this device asks for a model, in USDC for a million tokens.", `People see it on their Models page and on cards you make. ${NOT_CHARGED} ${priced ? "" : "Every model here is free now: choose “Free” beside a model to set a price."}`, { cls: "sm sub", name: "prices" })}
    ${srow("share.prices.paid", "How you are paid", "Paid in USDC on Solana, through payment channels.", html`<button class="btn sm out" data-act="go" data-arg="wallet|walletTab=channels">Open Payment channels</button>`, "Priced answers are paid in USDC on Solana, through payment channels, to the address under Wallet › Payment channels › “Pay out to”.", channelsOn() ? "" : html`<div>Payment channels are off now.</div>`)}</div>`;
}
let priceRef = null, priceBusy = false;
UI.modals.price = (m) => {
  if (!m) return null;
  const f = S.priceForm;
  if (S.modal && S.modal !== priceRef) {   // just opened
    priceRef = S.modal;
    const p = ownPriceOf(m);
    Object.assign(f, { in: p ? fmtUsdc(p.in) : "", out: p ? fmtUsdc(p.out) : "", err: "" });
  }
  const name = displayModelName(m), has = !!ownPriceOf(m);
  return {
    t: html`Price for ${name}`, label: "Price for a model",
    b: html`<p class="sub">What this device asks when someone else uses ${name}, in USDC for a million tokens. Leave both empty to keep it free.</p>
      <div class="g2">${fld("For the question (input)", inp("priceForm.in", "0.10", { enter: "priceSave", autofocus: true, filter: true }), "USDC for a million tokens read")}${fld("For the answer (output)", inp("priceForm.out", "0.30", { enter: "priceSave", filter: true }), "USDC for a million tokens written")}</div>
      ${f.err ? note("warn", "warn", f.err) : ""}
      <span class="sm sub">${priceExample(f)} Your own chats with your own models are never priced.</span>
      ${note("", "info", html`<b>Charged only with payment channels.</b>`, "", "People see this price on their Models page and on cards you make. With payment channels on (Wallet → Payment channels), people pay it in USDC after each answer; without them, use counts credits.", "share.price.charged")}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button>${has ? html`<button class="btn sm out" data-act="priceFree" data-arg="${m}" ${priceBusy ? html`disabled` : ""}>Make it free</button>` : ""}<span class="grow"></span><button class="btn sm pri" data-act="priceSave" data-arg="${m}" ${priceBusy ? html`disabled` : ""}>Save</button>`,
  };
};
/** What a 1,000-token question with a 500-token answer costs at the prices in the two fields (their placeholders when empty). */
function priceExample(f) {
  const text = (v, ph) => (String(v ?? "").trim() ? v : ph);
  const a = text(f.in, "0.10"), b = text(f.out, "0.30"), pin = parseUsdc(a), pout = parseUsdc(b);
  if (pin == null || pout == null) return "Type a price in each box to see what a question would cost.";
  const micro = pin / 1000 + pout / 2000;   // millionths of a dollar: 1,000 tokens in, 500 out
  const dollars = (micro / 1e6).toFixed(9).replace(/0+$/, "").replace(/\.$/, "");
  const cost = micro ? (/\.\d\d/.test(dollars) ? dollars : (+dollars).toFixed(2)) + " USDC" : "nothing";
  return `At ${priceWords({ in: pin, out: pout })}, a 1,000-token question with a 500-token answer comes to ${cost}.`;
}
async function savePrices(work, done) {
  if (priceBusy) return;
  priceBusy = true; render();
  try { await work(); S.modal = null; toast(done); }
  catch (e) { failToast("Couldn't save", e); await loadOwnPrices(); }
  finally { priceBusy = false; }
}

function shareModels() {
  const p = state?.provider?.status, live = running(), per = snap?.transfers?.per_model || {};
  const hasShareView = !!snap?.share, sv = snap?.share;
  const announced = new Set(sv?.announced_models || []);
  const announcedCount = hasShareView ? announced.size : live ? (p?.announced ?? 0) : 0;
  const inView = (m) => !hasShareView || sv.share_mode === "all" || (sv.shared_models || []).includes(m);
  const active = shareActiveModels();
  // A fixed order (lifetime tokens, then name), so rows don't jump under the pointer when one is switched.
  const list = [...active].sort((a, b) => (lifetimeServed(b) || 0) - (lifetimeServed(a) || 0) || a.localeCompare(b));
  const all = policy.mode === "all", some = list.some((m) => !isDecisionModel(m) && isModelShared(m));
  // "Matches the published file" marks, from what the app already knows (never a lookup from here).
  const wm = weightsMarks(list.map((m) => [engineFor(m), m]).filter(([e]) => e));
  // While sharing is paused, held, off for the hour, stopping or starting, no row is "Live".
  const sh = sharing();
  const closed = { paused: ["Paused", "Sharing is paused"], held: ["Paused", "Sharing is paused by a rule (Scheduler tab)"], scheduled_off: ["Off for now", "Off at this hour by the scheduler"], stopping: ["Stopping", "Sharing is stopping"], warming: ["Starting", "Sharing is starting"] }[sh.state];
  const rows = list.map((m) => {
    if (isDecisionModel(m)) return decisionRow(m);
    if (!choiceKnown(m)) return readingRow(m);
    const shared = isModelShared(m), k = shared ? reachOf(m) : "group", pm = per[m] || {};
    const bound = realBound(m);
    const status = !shared ? html`<span class="sm dim">Off</span>`
      : k === "public" && needsHostOk(m) ? html`<span title="Named as uncensored, so nobody else can use it until you agree. Choose “Everyone” under “Who can use it” to see what that means.">${pill("Needs OK", "warn")}</span>`
      : !live ? html`<span title="Shared as soon as sharing starts">${pill("Held", "warn")}</span>`
      : k === "device" ? pill("Local", "")
      : k === "group" && !owned.length && !bound.length ? html`<span title="You own no private group yet, so nobody else can use it. Create one in Private groups.">${pill("Nobody yet", "warn")}</span>`
      : closed ? html`<span title="${closed[1]}">${pill(closed[0], "warn")}</span>`
      : k === "public" ? (announced.has(m) || !hasShareView ? pill("Live", "ok") : pill("Announcing…", "warn"))
      : k === "link" ? html`<span title="Not listed. Only people you send a card to can use it.">${pill("Live", "ok")}</span>`
      : inView(m) ? html`<span title="Not announced publicly. Served to members of your private groups.">${pill("Live", "ok")}</span>` : pill("Announcing…", "warn");
    const pub = publicName(m), name = displayModelName(m);
    const tokens = lifetimeServed(m) || pm.tokens || 0;
    const base = baseOf(m);
    const marks = html`${scope.uncensoredBy?.has(m) && !isUncensoredName(m) ? html` · <span title="Its source's repository name says it is uncensored. You're asked before it is shared with everyone.">Uncensored (by its repository's name)</span>` : ""}${all && base ? html`<div class="xs sub">${moreLine("share.models.version." + m, `A version of ${displayModelName(base)}, which LM Studio renamed.`, `It reaches no more people than ${displayModelName(base)} did until you choose.`, "this version of " + displayModelName(base))}</div>` : ""}`;
    return html`<tr><td><div class="row nw tight">${mlogo(m, "sm")}${mname(m)}${weightsMark(wm(engineFor(m), m))}</div><div class="xs dim">${engineName(engineFor(m))}${pub !== m && pub !== name ? html` · <span title="Peers and connected tools use this name">on the network as ${pub}</span>` : ""}${marks}</div></td><td>${engineFitPill(engineFor(m), sizeOfModel(m), engineName(engineFor(m))) || html`<span class="sm dim" title="This model's engine doesn't report its size">—</span>`}</td>
      <td><button class="mpick" data-act="pop" data-arg="${"reach|" + m + "|320"}" title="${shared ? reachWords(k) : "Choose who can use it, and share it"}">${ic(REACH[k][0], "sm")}${REACH_SHORT[k]}${shared && k === "link" && bound.length ? html` <span class="dim">· and ${bound.length === 1 ? "a group" : bound.length + " groups"}</span>` : ""}${shared && k === "group" ? html` <span class="dim">· ${bound.length ? bound.length + " chosen" : "all"}</span>` : ""}${ic("chev", "sm")}</button></td>
      <td>${priceCell(m)}</td>
      <td class="n">${shared && pm.requests != null ? pm.requests : "—"}</td>${tech(html`<td class="n">${tokens ? fmtN(tokens) : "—"}</td><td class="n">${pm.avg_native_tps ? Math.round(pm.avg_native_tps) + " tok/s" : "—"}</td>`)}<td>${status}</td>
      <td>${swAct(shared, "shareToggle", m, "Share " + name)}</td>
      <td class="act">${shared && k !== "device" ? html`<button class="btn sm out" data-act="cardFor" data-arg="${m}" title="Make a card for this model" aria-label="Make a card for this model">${ic("ticket")}<span class="cardlbl">Card</span></button>` : ""}<button class="ib sm" data-act="pop" data-arg="${"lmodel|" + m + "|250"}" title="More">${ic("more", "sm")}</button></td></tr>`;
  });
  const past = statModels().filter((id) => lifetimeServed(id) > 0 && !active.includes(id)).sort((a, b) => lifetimeServed(b) - lifetimeServed(a));
  // In a list: a model that was shared and that LM Studio now lists under its versions' names.
  const renamed = all ? [] : [...new Set([...(scope.versions || new Map()).values()])].filter((k) => policy.models.has(k) && !active.includes(k)).map((k) => [k, [...scope.versions].filter(([v, b]) => b === k && active.includes(v)).map(([v]) => v)]).filter(([, vs]) => vs.length);
  const renamedNote = renamed.map(([k, vs]) => note("warn", "warn", html`<b>${displayModelName(k)} isn't shared any more</b><br>LM Studio now calls it ${vs.map(displayModelName).join(" or ")}. Choose which to share. Cards made for ${displayModelName(k)} stop working.`, html`${vs.filter((v) => !isModelShared(v)).map((v) => html`<button class="btn sm out" data-act="shareToggle" data-arg="${v}">Share ${displayModelName(v)}</button>`)}`));
  return html`<div class="panel"><div class="phd"><h3 class="grow">Models on this device</h3>
     <span title="${closed ? `${closed[1]}, so nothing is listed now. The models switched on stay on, and are listed again when sharing opens.` : "Listed for everyone on the network right now. A model for your private groups or for this device only is never listed."}">${pill(`${live && closed ? closed[0] + " · " : ""}${live ? announcedCount : 0} announced`, live && announcedCount && !closed ? "ok" : "")}</span>
     ${list.length ? html`<button class="chk" role="checkbox" aria-checked="${all ? "true" : some ? "mixed" : "false"}" data-act="shareAll" title="${all ? "Sharing every model, including ones you add later. Click to keep only what is shared now." : some ? "Sharing a selection, so a model added later stays off. Click to share every model, including ones you add later; a model you haven't set otherwise goes to everyone, and you're asked first." : "Share every model, including ones you add later; a model you haven't set otherwise goes to everyone, and you're asked first"}"><span class="cb" style="${some && !all ? "background:var(--brand);border-color:var(--brand)" : ""}">${all ? ic("check") : some ? html`<span style="width:8px;height:2px;background:var(--brand-ink)"></span>` : ""}</span>Share everything</button>` : ""}
     <button class="btn sm out" data-act="pop" data-arg="addmodel||280">${ic("plus")}Add model</button><button class="btn sm gh" data-act="shareRescan" ${rescanning ? html`disabled` : ""}>${ic("redo")}Rescan</button>
     <button class="btn sm gh" data-act="shareAnnounce" ${announcing || !live || closed ? html`disabled` : ""} title="${!live ? "Start sharing first" : closed ? `${closed[1]}, so nothing would be announced` : "Announce your models on the network now, instead of at the next re-announce (up to 2 minutes away)"}">Announce now</button></div>
    ${renamedNote}
    <div class="tw shtab"><table><thead><tr><th>Model</th><th title="An estimate from the model's size and this device's memory">Fit</th><th>Who can use it</th><th title="${"What this device asks for it, for the question (in) and the answer (out). " + NOT_CHARGED}">Price<div class="xs dim" style="font-weight:400">${PRICE_UNIT}</div></th><th class="n">Requests</th>${tech(html`<th class="n">Tokens</th><th class="n">Speed</th>`)}<th>Status</th><th>Shared</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>
    <div class="listnote">${moreNote("share.models.list-note", `${all ? "New models are shared as soon as they appear, because “Share everything” is on." : "New models appear here switched off."} Turning one off stops new requests at once and tells the network within seconds; an app that misses the notice may still try for up to 5 minutes. Nothing restarts.`, { name: "the Models list" })}</div></div>
    ${list.length ? pricesPanel() : ""}
    ${list.length ? "" : html`<div class="panel">${nothingHere()}</div>`}
    ${past.length ? html`<div class="panel"><div class="phd"><h3 class="grow">Models you've served before</h3><button class="btn sm gh" data-act="toggle" data-arg="pastOpen">${S.pastOpen ? "Hide" : "Show"}</button></div>${S.pastOpen ? html`<div class="tw"><table><tbody>${past.map((id) => html`<tr><td><span class="mname" title="${displayModelName(id)}">${displayModelName(id)}</span></td><td class="n">${fmtN(lifetimeServed(id))} tokens</td><td>${pill("not on this device", "")}</td>${hidePlanned() ? "" : html`<td class="act">${plannedInline(html`<button class="btn sm out">Get it again</button>`, "Getting a model in one step is planned")}</td>`}</tr>`)}</tbody></table></div><div style="padding:0 14px 10px">${moreNote("share.models.past-note", "No longer on this device (deleted from the engine, or the engine is off). Lifetime numbers are kept. Put the model back in its engine to share it again.", { name: "models you've served before" })}</div>` : ""}</div>` : ""}`;
}

/** A model the sharing choices weren't read for yet (just detected): nothing is claimed for it until they are, a moment later. */
function readingRow(m) {
  const name = displayModelName(m), why = "Reading how it is shared. A model that just appeared, such as a version LM Studio renamed, can follow another model's choice.";
  return html`<tr><td><div class="row nw tight">${mlogo(m, "sm")}${mname(m)}</div><div class="xs dim">${engineName(engineFor(m))}</div></td><td>${engineFitPill(engineFor(m), sizeOfModel(m), engineName(engineFor(m))) || html`<span class="sm dim">—</span>`}</td>
    <td><span class="sm dim" title="${why}">Checking…</span></td><td><span class="sm dim">—</span></td><td class="n">—</td>${tech(html`<td class="n">—</td><td class="n">—</td>`)}<td><span title="${why}">${pill("Checking…", "")}</span></td>
    <td>${swAct(false, "shareToggle", m, "Share " + name, true)}</td>
    <td class="act"><button class="ib sm" data-act="pop" data-arg="${"lmodel|" + m + "|250"}" title="More">${ic("more", "sm")}</button></td></tr>`;
}
/** A decision model's row on the Models tab: there, so nobody wonders where it went, but with nothing to switch. */
function decisionRow(m) {
  const name = displayModelName(m);
  return html`<tr class="decrow"><td><div class="row nw tight">${mlogo(m, "sm")}${mname(m)}</div><div class="xs dim">${engineName(engineFor(m))} · ${DECISION_WHY}</div></td><td>${engineFitPill(engineFor(m), sizeOfModel(m), engineName(engineFor(m))) || html`<span class="sm dim">—</span>`}</td>
    <td><span class="sm dim">Nobody</span></td><td><span class="sm dim">—</span></td><td class="n">—</td>${tech(html`<td class="n">—</td><td class="n">—</td>`)}<td><span title="${DECISION_WHY}">${pill("Decision model", "")}</span></td>
    <td><span class="sm dim" title="${DECISION_WHY}">Can't be shared yet</span></td>
    <td class="act"><button class="ib sm" data-act="pop" data-arg="${"lmodel|" + m + "|250"}" title="More">${ic("more", "sm")}</button></td></tr>`;
}

// ── scheduler ──
// The schedule is the file ~/.openhydra/schedule.json: whether the week is in force, its time zone,
// a letter for each hour of each day, and the rules. The running provider enforces it and re-reads
// it when it changes, so an edit applies within a second and keeps applying with the window closed.
// `sched` is what the backend read: { schedule, system_timezone, can_tell }.
let sched = null, schedError = "", schedSaving = 0;
async function loadSchedule() {
  try { sched = await call("read_schedule"); schedError = ""; } catch (e) { schedError = String(e); }
}
(UI.boot ||= []).push(loadSchedule);
/** Change the schedule with `edit(file)` and save it. The screen shows the change at once; a refused save puts the old one back. */
async function saveSchedule(edit) {
  if (!sched) { toast("Still loading. Try again in a moment."); return false; }
  const before = sched.schedule, next = JSON.parse(JSON.stringify(before));
  edit(next);
  if (JSON.stringify(next) === JSON.stringify(before)) return true;
  sched.schedule = next; schedSaving++; render();
  try { await call("save_schedule", { schedule: next }); return true; }
  catch (e) { if (sched.schedule === next) sched.schedule = before; failToast("Couldn't save the schedule", e); return false; }
  finally { schedSaving--; emit("refresh-status"); render(); }
}
// Painting by dragging across hours: the cells change as the pointer moves (their class is set by
// hand between paints), and the week is saved once, when the button is let go.
// A drag paints the rectangle between the hour it started on and the hour under the pointer (so a
// fast drag misses nothing, and dragging back un-paints what it passed).
let stroke = null;   // { base, from: [d, h], week } while a drag is in progress
function strokeTo(el) {
  const at = el?.dataset?.cell;
  if (!stroke || !at) return;
  const [d, h] = at.split(",").map(Number);
  const week = paintRect(stroke.base, stroke.from[0], stroke.from[1], d, h, S.schedBrush);
  if (JSON.stringify(week) === JSON.stringify(stroke.week)) return;
  stroke.week = week;
  for (const cell of document.querySelectorAll("#sched .cell[data-cell]")) {
    const [cd, ch] = cell.dataset.cell.split(",").map(Number);
    cell.className = "cell " + week[DAYS[cd]][ch] + (cell.classList.contains("now") ? " now" : "");
  }
}
function wirePainting() {
  if (typeof document === "undefined" || !document.addEventListener) return;
  const cellOf = (e) => (e.target && e.target.closest ? e.target.closest("#sched .cell[data-cell]") : null);
  document.addEventListener("pointerdown", (e) => {
    const el = cellOf(e);
    if (!el || e.button || !sched?.schedule.enabled) return;
    const [d, h] = el.dataset.cell.split(",").map(Number);
    stroke = { base: sched.schedule.week, from: [d, h], week: sched.schedule.week };
    strokeTo(el); e.preventDefault();
  });
  document.addEventListener("pointerover", (e) => { if (stroke) strokeTo(cellOf(e)); });
  const end = () => { if (!stroke) return; const week = stroke.week; stroke = null; saveSchedule((f) => { f.week = week; }); };
  document.addEventListener("pointerup", end);
  document.addEventListener("pointercancel", end);
}
(UI.boot ||= []).push(async () => wirePainting());

const HOLD_WORDS = { battery: "on battery", in_use: "while this device is in use", hot: "while this device runs hot", in_call: "during a call" };
/** The line under the switch: what the schedule is doing now, from the provider's own gate. */
function scheduleNow(f) {
  const g = running() ? snap?.gate : null;
  if (!running()) return f.enabled ? "The hours below apply once you start sharing." : "Off: sharing follows the switch only. Turn it on to put the hours below in force.";
  if (g?.schedule_error) return "";
  // Always the scheduler's own word: a rule holding sharing is said in the rules' panel.
  if (!f.enabled) return "Off: sharing follows the switch only. Turn it on to put the hours below in force.";
  const next = g?.next_change_ms ? ` Next: ${(MODES[{ full: "F", limited: "L", private_only: "P", off: "O" }[g.next_mode]] || [""])[0].toLowerCase()} at ${whenIn(f.timezone, g.next_change_ms)}.` : "";
  // Under a rule or a pause the gate's state is the rule or the pause; the hour's mode is still known.
  const mode = g?.state === "off_by_schedule" || g?.state === "limited" || g?.state === "private_only" ? g.state : { off: "off_by_schedule", limited: "limited", private_only: "private_only" }[g?.mode] || "full";
  const now = mode === "off_by_schedule" ? "Off at this hour." : mode === "limited" ? "Light sharing at this hour." : mode === "private_only" ? "Only your devices and groups at this hour." : "Sharing at this hour.";
  const also = g?.state === "paused" ? " Paused by you; the hours apply when you resume." : g?.state === "held" ? " A rule below is holding sharing now." : "";
  return now + also + next;
}
function shareSchedule() {
  if (!sched) return html`<div class="panel">${schedError ? empty("warn", "The schedule couldn't be read", schedError, html`<button class="btn sm out" data-act="schedReload">Try again</button>`) : empty("clock", "Reading the schedule…", "")}</div>`;
  const f = sched.schedule, on = !!f.enabled, can = sched.can_tell || {}, g = running() ? snap?.gate : null;
  const clock = clockIn(f.timezone), preset = presetOf(f.week);
  // Light sharing does nothing for an engine that answers one request at a time; "only my devices and
  // groups" is Off under another name for someone with no private group. Each is offered where it
  // has an effect, and stays in the list while the week uses it.
  const used = hoursByMode(f.week), oneAtATime = /mlx/i.test(state?.settings?.engine_kind || "");
  const brushes = ["F", ...(!oneAtATime || used.L ? ["L"] : []), ...(owned.length || used.P ? ["P"] : []), "O"];
  const brush = brushes.includes(S.schedBrush) ? S.schedBrush : "O";
  const otherZone = sched.system_timezone && sched.system_timezone !== f.timezone ? sched.system_timezone : "";
  const rule = (title, sub, key, able, why) => setrow(title, sub + (able ? "" : " " + why), able || f.rules[key]
    ? swAct(!!f.rules[key], "schedRule", key, title)
    : plannedInline(sw("rules." + key, title), why));
  const lightCtl = html`<span class="step"><button data-act="schedLight" data-arg="-1" aria-label="Fewer" ${f.light_requests <= 1 ? html`disabled` : ""}>−</button><span>${f.light_requests}</span><button data-act="schedLight" data-arg="1" aria-label="More" ${f.light_requests >= 8 ? html`disabled` : ""}>+</button></span>`;
  const quiet = f.rules.not_while_in_use ? html`<select class="inp auto" id="schedquiet" data-change="schedQuiet" aria-label="Quiet time before sharing resumes">${[2, 5, 10, 15, 30, 60].concat([2, 5, 10, 15, 30, 60].includes(f.rules.quiet_minutes) ? [] : [f.rules.quiet_minutes]).sort((x, y) => x - y).map((m) => html`<option value="${m}" ${m === f.rules.quiet_minutes ? html`selected` : ""}>after ${m} quiet min</option>`)}</select>` : "";
  return html`${g?.schedule_error ? note("bad", "warn", html`<b>The schedule file can't be used, so the last good one stays in force.</b> ${g.schedule_error}`) : ""}
    ${g?.in_use_unknown ? note("warn", "warn", html`<b>This device can't tell when it is being used</b>, so “I'm using this device” counts it as always in use and nothing is shared. Switch that rule off to share.`) : ""}
    <div class="panel pad col"><div class="setrow" style="padding:0 0 10px"><div class="sl"><b>Use the scheduler</b><div>${scheduleNow(f)}</div></div>${swAct(on, "schedToggle", "", "Use the scheduler")}</div>
    <div class="schedwrap ${on ? "" : "off"}" ${on ? "" : html`data-act="schedOffHint" title="Turn on “Use the scheduler” to change these hours"`}>
    <div class="row"><span class="sm sub">Start from</span>${Object.entries(PRESETS).map(([k, [l]]) => html`<button class="chip" data-act="schedPreset" data-arg="${k}" aria-pressed="${preset === k ? "true" : "false"}">${l}</button>`)}<span class="chip" aria-pressed="${preset === "custom" ? "true" : "false"}" title="Your own hours">Custom</span></div>
    <div class="row"><span class="sm sub">Paint with</span>${brushes.map((k) => html`<button class="chip" data-act="set" data-arg="${"schedBrush=" + k}" aria-pressed="${brush === k ? "true" : "false"}" title="${MODES[k][1]}"><span class="cell ${k}" style="width:12px;height:12px;display:inline-block"></span>${MODES[k][0]}</button>`)}<span class="grow"></span><span class="sm sub" title="The hours below are on this clock">${ic("clock", "sm")} ${f.timezone}${clock ? " · now " + clock.words : ""}</span></div>
    <div class="tw"><div class="sched" id="sched"><span></span>${Array.from({ length: 24 }, (_, h) => html`<span class="hl">${h % 3 === 0 ? String(h).padStart(2, "0") : ""}</span>`)}
     ${DAYS.map((day, d) => html`<span class="dl">${DAY_NAMES[d]}</span>${[...f.week[day]].map((c, h) => html`<button class="cell ${c} ${clock && clock.day === d && clock.hour === h ? "now" : ""}" data-cell="${d + "," + h}" data-act="schedCell" data-arg="${d + "," + h}" tabindex="-1" aria-label="${DAY_NAMES[d] + " " + h + ":00, " + MODES[c][0]}"></button>`)}`)}</div></div>
    <div class="row sm sub"><span class="grow">${on ? html`Click or drag across hours to paint. <b>${MODES[brush][0]}</b>: ${MODES[brush][1].toLowerCase()}.` : "These hours are kept but not in force."}</span></div></div>
    ${otherZone ? note("info", "clock", html`This device's clock is on <b>${otherZone}</b> time; the schedule runs on <b>${f.timezone}</b> time.`, html`<button class="btn sm out" data-act="schedZone" data-arg="${otherZone}">Use this device's time zone</button>`) : ""}</div>
    <div class="g2"><div class="panel pad col"><h3>Also hold sharing when…</h3>${moreP("share.sched.rules-note", "These apply with or without the scheduler, and to a model set to ignore it.", "The strictest wins; a manual Resume doesn't override them.", { cls: "sm sub", name: "these rules" })}
     ${g?.state === "held" ? note("warn", "pause", html`Sharing is held ${HOLD_WORDS[g.hold] || "by a rule"}.`) : ""}
     ${rule("On battery", "Never share on battery power.", "not_on_battery", true, "")}
     ${hidePlanned() && !can.in_use && !f.rules.not_while_in_use ? "" : setrow("I'm using this device", can.in_use ? "Share only after the keyboard and mouse have been quiet for a while." : "This device can't tell when it is being used: with this on, it would never share.", html`<span class="row tight nw">${quiet}${can.in_use || f.rules.not_while_in_use ? swAct(!!f.rules.not_while_in_use, "schedRule", "not_while_in_use", "I'm using this device") : plannedInline(sw("rules.inuse", "In use"), "Telling when this device is in use isn't possible on this system yet")}</span>`)}
     ${rule("It runs hot", "Hold while the processor is slowed down because of heat.", "not_when_hot", !!can.hot, "This device doesn't report it.")}
     ${rule("I'm in a call", "Hold while the camera or microphone is in use.", "not_in_a_call", !!can.in_call, "Telling isn't possible on this system yet.")}</div>
    <div class="panel pad col"><h3>Light sharing</h3>
     ${oneAtATime ? setrow("Requests at a time", "This engine answers one request at a time, so light sharing changes nothing for it.", lightCtl)
       : srow("share.sched.light", "Requests at a time", "In a light-sharing hour, answer this many at once.", lightCtl, "The rest are told “busy” and go elsewhere.")}
     ${setrow("Tokens each hour", "", plannedInline(html`<span class="sm sub">No limit</span>`, "A token budget would stall people asking while the model is still listed; it isn't planned as designed"))}
     ${(f.always_share || []).length ? html`<div class="sm sub">Ignoring the scheduler: ${f.always_share.map((m) => html`<span class="pill">${displayModelName(m)}</span> `)}</div>` : html`<div class="sm sub">A model can be set to ignore the scheduler from its ⋯ menu on the Models tab.</div>`}</div></div>
    <div class="panel pad col"><h3>How a change of hour behaves</h3>${moreLine("share.sched.hour-change", html`<span class="sm sub">Answers in progress always finish: sharing closes 5 minutes before an Off hour.</span>`, html`<dl class="kv sm"><dt>Answers in progress</dt><dd>They always finish. Sharing closes 5 minutes before an Off hour, so they are done by the hour.</dd><dt>Opening</dt><dd>The engine is warmed 2 minutes ahead, and the models are listed on the hour.</dd><dt>What others see</dt><dd>Your models leave the lists and come back. The timetable itself is never sent, though someone who watched for a week could work it out.</dd><dt>App closed</dt><dd>The scheduler still runs while OpenHydra sits in the ${S.os === "mac" ? "menu bar" : "tray"}. Quitting stops it.</dd><dt>Groups you own</dt><dd>Stay reachable in Off hours: invitations and renewals keep working. Only serving stops, and group members are told this device is closed.</dd><dt>Travel</dt><dd>The schedule keeps its time zone. If this device's changes, you are offered the new one here.</dd><dt>Clock changes</dt><dd>When clocks go forward the skipped hour never applies; when they go back the repeated hour applies twice.</dd></dl>`, "how a change of hour behaves")}</div>`;
}

// ── limits ──
/** "Memory for models": models larger than the cap aren't offered (the schedule file's memory_cap_gb). */
function memCapRow() {
  const ram = boot.system?.ram_bytes ? Math.round(boot.system.ram_bytes / 1073741824) : 0;
  if (!sched) return setrow("Memory for models", "Reading…", html`<span class="sm sub">…</span>`);
  const cap = sched.schedule.memory_cap_gb || 0;
  const steps = [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128].filter((g) => !ram || g <= ram);
  if (cap && !steps.includes(cap)) steps.push(cap);
  steps.sort((x, y) => x - y);
  const hidden = cap ? shareActiveModels().filter((m) => { const b = sizeOfModel(m); return b && b > cap * 1073741824; }) : [];
  const sub = "Models larger than this aren't offered to anyone" + (ram ? `; this device has ${ram} GB.` : ".");
  const now = hidden.length ? html`<div>Not offered now: ${hidden.map((m) => displayModelName(m)).join(", ")}.</div>` : "";
  return srow("share.limits.memcap", "Memory for models", sub, html`<select class="inp auto" id="memcap" data-change="schedMemCap" aria-label="Memory for models"><option value="" ${cap ? "" : html`selected`}>No cap</option>${steps.map((g) => html`<option value="${g}" ${g === cap ? html`selected` : ""}>Up to ${g} GB</option>`)}</select>`, "A model whose engine doesn't report its size is always offered.", now);
}
/** "Keep this computer awake while sharing": live where the app can do it (macOS today), with what it is doing now. */
// `where`: part of its More key, as the row is also in the first-share dialog, over the Limits tab.
function keepAwakeRow(live, where = "limits") {
  const ka = state?.keep_awake, on = settingOn("keep_awake", true);
  const L = "Keep this device awake while sharing", key = "share." + where + ".awake";
  const base = "Only while it is plugged in, never on battery.", rest = "Also while a group you own is reachable through this device, so members can join and renew.";
  if (ka && !ka.supported) return srow(key, L, base, plannedInline(sw("power.awake", "Awake"), "On Windows and Linux this is planned; it works on a Mac"), rest);
  const now = !ka || !on ? "" : ka.active ? "Keeping it awake now." : ka.on_battery ? "On battery now, so it may sleep." : "";
  return srow(key, L, base, live("keep_awake", L, true), rest, now ? html`<div>${now}</div>` : "");
}
function shareLimits() {
  const L = S.limits, mem = memExample(), loaded = !!state?.settings;
  const live = (key, label, dflt = false) => swAct(settingOn(key, dflt), "shareSetting", key, label, !loaded);
  return html`<div class="g2"><div class="panel pad col"><h3>How much it may use</h3>
     ${srow("share.limits.slots", "Answers at once", "More means more people served, each a little slower.", plannedInline(stepper("limits.slots", 1, 16), "Choosing how many answers run at once is planned"), "Currently it is 8, set when sharing starts; the built-in engine answers one at a time.")}
     ${tech(srow("share.limits.busy", "When every answer slot is taken", "The next person is told “busy” at once and tries another peer; nobody waits in a line here.", html`<span class="sm sub">Told “busy” at once</span>`, "Being busy never lowers your reputation."))}
     ${memCapRow()}
     ${setrow("Daily limit per person", "Stop answering one person after this many tokens a day.", plannedInline(sel("limits.perday", [["0", "No limit"], ["50000", "50,000"], ["200000", "200,000"]], { cls: "auto", label: "Daily limit per person" }), "A daily limit per person isn't available yet"))}
     ${note("", "info", html`<b>Fair use is automatic.</b>`, "", "Someone who takes far more than they give is slowed down, never blocked.", "share.limits.fair-use")}</div>
    <div class="panel pad col"><h3>While you're away</h3>
     ${keepAwakeRow(live)}
     ${setrow("Keep running when the screen is locked", "", plannedInline(sw("power.locked", "Locked"), "Planned"))}
     ${setrow("Keep running with the lid closed", "On a Mac this needs power and an external display, or it sleeps anyway.", plannedInline(sw("power.lid", "Lid"), "Planned"))}
     ${setrow("Resume sharing when OpenHydra opens", "Picks up the models you were sharing.", live("resume_on_launch", "Resume sharing when OpenHydra opens", true))}
     ${setrow("Start the engine if it is not running", "Starts Ollama or LM Studio when sharing starts and no engine is answering.", live("engine_autostart", "Start the engine if it is not running"))}
     ${setrow("Warm models up before offering them", "Loads each model once so the first person isn't kept waiting.", plannedInline(sw("limits.warm", "Warm up"), "A switch for warming models up is planned"))}</div></div>
    ${hidePlanned() ? "" : html`<div class="g2"><div class="panel pad col">${planned(html`<div class="col"><h3>What it will accept</h3><span class="sm sub">Your own floor, on top of the network's acceptable use policy. Requests outside it are refused.</span>
     ${setrow("Longest conversation", "", sel("limits.msgs", [["0", "No limit"], ["50", "50 messages"], ["200", "200 messages"]], { cls: "auto", label: "Longest conversation" }))}
     ${setrow("Largest question", "", sel("limits.chars", [["0", "No limit"], ["20000", "20,000 characters"], ["100000", "100,000 characters"]], { cls: "auto", label: "Largest question" }))}
     ${setrow("Longest answer", "", sel("limits.out", [["0", "No limit"], ["2048", "2,048 tokens"], ["8192", "8,192 tokens"]], { cls: "auto", label: "Longest answer" }))}
     ${fld("Refuse requests containing", html`<textarea class="ta" id="deny" rows="2" placeholder="One phrase per line" aria-label="Refuse requests containing"></textarea>`)}</div>`, "Your own limits on requests are planned. The network's acceptable use policy applies.")}</div>
    `}<div class="panel pad col"><h3>Trust and control</h3>
     ${srow("share.limits.checks", "Allow authenticity checks", "Lets other people's apps test that you run the model you say.", live("authenticity_checks", "Allow authenticity checks"), "It raises your trust level. Applies the next time sharing starts.")}
     ${srow("share.limits.attest", "Prove this device's hardware", "Signs what it runs with the secure chip.", plannedInline(sw("limits.attest", "Attest"), "Hardware proof isn't in the app yet"), "Earns the “Verified hardware” badge once networks can check it.")}
     ${srow("share.limits.attested", "Run as an attested provider", "Uses the built-in engine and a short list of models.", plannedInline(sw("limits.attested", "Attested"), "Planned"), "Earns more when the proof checks out.")}
     ${srow("share.limits.remote", "Let my other devices make a shared model public", "For a home rig you control from elsewhere: devices you gave control of a private group.", swAct(scope.allowRemote !== false, "shareRemote", "", "Let my other devices make a shared model public", !scopeLoaded), "They can always make a model more private. Turning this on asks here first.")}
     ${srow("share.limits.paid", "Take paid requests", "Be paid in USDC for answers, at the price you set for each model.", plannedInline(sw("limits.paid", "Paid"), "Paid requests are planned"), "Credits are a count, not money, and can't be cashed out.")}</div>${hidePlanned() ? "" : html`</div>`}`;
}

// ── earnings ──
function shareEarnings() {
  const t = snap?.transfers, per = t?.per_model || {}, live = running();
  const reqs = t?.requests_served ?? 0, errs = t?.serve_errors ?? 0;
  const rows = shareActiveModels().filter((m) => (!isDecisionModel(m) && isModelShared(m)) || lifetimeServed(m))
    .sort((a, b) => (lifetimeServed(b) || 0) - (lifetimeServed(a) || 0) || a.localeCompare(b));
  const fig = (v, l, title = "") => html`<div class="panel fig" title="${title}"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  return html`<div class="figs">${planned(html`<div class="panel fig exrow" title="An example: credits aren't counted by week yet"><div class="v"><span class="exv">e.g.</span> +21,288</div><div class="l">credits this week (example)</div></div>`, "Credits aren't counted by week yet")}${fig("+" + fmtN(totalCreditsEarned()), "credits all time", CREDITS_NOTE)}${fig("—", "reputation, 0 to 100", "Kept by the peers you serve; this device can't read it")}${fig(live && reqs ? Math.round(((reqs - errs) / reqs) * 100) + "%" : "—", "answers finished", "Since sharing started")}</div>
    ${planned(html`<div class="panel pad col"><div class="row"><h3 class="grow">Credits earned each day</h3></div>${lineChart([3, 5, 2, 7, 4, 6, 4], EX_WEEK, { h: 150 })}</div>`, "Credits aren't counted by day yet")}
    <div class="panel tw"><table><thead><tr><th>Model</th><th class="n">Requests</th><th class="n">Tokens</th><th class="n">Speed</th>${hidePlanned() ? "" : html`<th class="n">Credits ${plannedTag()}</th><th>Your trust level with others ${plannedTag()}</th>`}</tr></thead><tbody>${rows.length ? rows.map((m) => { const pm = per[m] || {}; return html`<tr><td class="mname">${displayModelName(m)}</td><td class="n">${pm.requests ?? "—"}</td><td class="n">${fmtN(lifetimeServed(m) || pm.tokens || 0)}</td><td class="n">${pm.avg_native_tps ? Math.round(pm.avg_native_tps) + " tok/s" : "—"}</td>${hidePlanned() ? "" : html`<td class="n">—</td><td><span class="sm dim">—</span></td>`}</tr>`; }) : html`<tr><td colspan="${hidePlanned() ? 4 : 6}"><div class="empty" style="padding:18px">Nothing served yet.</div></td></tr>`}</tbody></table></div>
    ${hidePlanned() ? note("", "shieldc", html`<b>How reputation is earned.</b>`, "", "Each person's app scores your device from its own experience: answers that finish, that agree with other peers, and that pass model checks. There is no global score.", "share.earnings.reputation") : html`<div class="g2">${note("", "shieldc", html`<b>How reputation is earned.</b>`, "", "Each person's app scores your device from its own experience: answers that finish, that agree with other peers, and that pass model checks. There is no global score.", "share.earnings.reputation")}${planned(note("br", "wallet", html`<b>Cash out.</b> Credits earned from paid requests can be paid out once they clear.`, html`<button class="btn sm out">Payouts</button>${TAGROOM}`), "Payouts are planned")}</div>`}`;
}

UI.screens.share = () => {
  ensurePolicy(); ensureScope();
  // Just opened: read the groups again.
  const now = Date.now();
  if (now - seenAt > 4000 && now - ownedAt > 5000) loadOwned().then(render);
  seenAt = now;
  // Decision models can't be shared: not counted in either number (live test 18 Dec 2026).
  const t = S.shareTab, all = shareableModels(), on = all.filter((m) => choiceKnown(m) && isModelShared(m)).length;
  return html`<div class="pg"><div class="ph"><div><h2>Share models</h2><p>Let other people use models this device already runs. You choose which and who.</p></div></div>
    ${tabs("shareTab", tabItems(SHARE_TABS, { models: html` <span class="pill" style="height:18px" title="${"Switched on for sharing: " + on + " of " + many(all.length, "model") + " on this device. Whether they are listed now is on the Models tab."}">${on} of ${all.length}</span>` }))}
    ${t === "overview" ? shareOverview() : t === "models" ? shareModels() : t === "schedule" ? shareSchedule() : t === "limits" ? shareLimits() : shareEarnings()}</div>`;
};

/** Card holders only, and no card that works as a key for it yet: say so, with a way to make one. */
async function holderNudge(m, k) {
  if (k !== "link") return;
  let list = [];
  try { list = (await call("made_cards"))?.cards || []; } catch { return; }
  const pubName = publicName(m);
  if (list.some((c) => c.kind === "holder" && (c.model === m || c.model === pubName) && c.access?.state === "active")) return;
  toast("Nobody can use it until you send a card.", { act: "cardForModel", arg: m, actLabel: "Make a card", ms: 8000 });
}
// ── popovers ──
UI.pops.reach = (m) => {
  if (!m) return html`<div class="sm sub" style="padding:8px">Choose a model first.</div>`;
  const shared = isModelShared(m), cur = shared ? reachOf(m) : "";
  const row = (k) => html`<button class="mi reach ${cur === k ? "sel" : ""}" data-act="setReach" data-arg="${k + ":" + m}">${ic(REACH[k][0])}<span class="col tight"><b style="font-weight:500">${REACH[k][1]}</b><span class="xs dim">${k === "group" && !owned.length ? (provided.length ? "Only members of the groups you choose" : "You own no private group yet, so nobody else can use it") : k === "public" && needsHostOk(m) ? "Named as uncensored: you're asked first" : reachWords(k)}</span></span></button>`;
  return html`<div class="gh">Who can use ${displayModelName(m)}</div>${row("device")}${row("group")}
    ${row("link")}
    ${row("public")}${cur === "group" ? html`<hr><button class="mi" data-act="groupScope" data-arg="${m}">${ic("users")}Choose which groups…</button>` : ""}`;
};
UI.pops.addmodel = () => {
  ensurePolicy();
  const all = shareableModels(), rest = all.filter((m) => !isModelShared(m));
  return html`${rest.length ? rest.map((m) => html`<button class="mi" data-act="shareAdd" data-arg="${m}">${mlogo(m, "sm")}${mname(m)}<small>${engineName(engineFor(m))}</small></button>`) : html`<div class="sm sub" style="padding:8px">${all.length ? "Every model on this device is already shared." : "No engine is answering. Start one, then rescan."}</div>`}<hr><button class="mi" data-act="go" data-arg="engines">${ic("dl")}Get another model…</button>${hidePlanned() ? "" : html`<button class="mi" data-act="go" data-arg="models|modelTab=wanted">${ic("flag")}See what's wanted</button>`}`;
};
UI.pops.lmodel = (m) => html`${m && sched ? html`<button class="mi" data-act="schedAlways" data-arg="${m}" title="Share this model whatever the scheduler's hours say. The rules (battery, in use) and a pause still apply.">${ic((sched.schedule.always_share || []).includes(m) ? "check" : "clock")}${(sched.schedule.always_share || []).includes(m) ? "Ignoring the scheduler" : "Ignore the scheduler"}</button>` : ""}${m ? html`<button class="mi" data-act="drawer" data-arg="${"model|" + publicName(m)}">${ic("info")}Model details</button>` : ""}<hr>${m ? deleteItem(m) : ""}`;
/** "Delete from this computer…": Ollama's models only; for another engine it stays, switched off, with the reason. */
function deleteItem(m) {
  const why = cannotDelete(engineFor(m));
  return why ? html`<button class="mi bad" disabled title="${why}">${ic("trash")}Delete from this device…</button>`
    : html`<button class="mi bad" data-act="delAsk" data-arg="${m}">${ic("trash")}Delete from this device…</button>`;
}

// ── dialogs ──
UI.modals.groupscope = (m) => {
  const bound = m ? realBound(m) : [];
  const servedBy = new Set(provided.map((g) => g.swarm_public_key));
  const rowsOf = swarmChoices([...owned, ...provided], [...new Set([...bound, ...Object.keys(S.gsPick || {}).filter((pk) => S.gsPick[pk] && !owned.some((s) => s.swarm_public_key === pk) && !servedBy.has(pk))])]);
  return {
    t: `Which groups can use ${m ? displayModelName(m) : "this model"}?`,
    b: html`<div role="radiogroup" class="col">${opt("gsMode", "all", owned.length ? "Every group I own, including ones I create later" : "Every group I own (you own none yet, so nobody else could use it)")}${opt("gsMode", "some", "Only these groups; members of any other group are refused")}</div>
      ${S.gsMode === "some" ? rowsOf.map((g) => chkAct(!!S.gsPick[g.swarm_public_key], "gsTick", g.swarm_public_key, html`${g.label || "Unnamed group"} <span class="mono dim xs">${g.fingerprint}</span>${servedBy.has(g.swarm_public_key) ? html` <span class="dim xs">· you're a member and may serve it</span>` : ""}${g.gone ? html` <span class="dim xs">· no longer exists: nobody can use the model through it</span>` : ""}`)) : ""}
      ${provided.length ? moreP("share.groupscope.note", "A group you belong to is listed when its owner let this device serve it.", "Its members reach the model once the group's own list of models has its name; if it doesn't yet, the owner sees it suggested.", { cls: "sm sub", name: "groups you belong to" }) : html`<p class="sm sub">A group you belong to is listed here once its owner lets this device serve it.</p>`}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="groupScopeSave" data-arg="${m || ""}" ${m && !savingPolicy ? "" : html`disabled`}>Save</button>`,
  };
};
let delBusy = false;
UI.modals.delmodel = (m) => {
  if (!m) return null;
  const name = displayModelName(m), eng = engineFor(m), size = sizeOfModel(m), why = cannotDelete(eng);
  ensurePolicy();
  const shared = isModelShared(m), all = policy.mode === "all";
  const stop = !eng ? `${name} isn't in an engine that is running now.` : why || (shared ? (all ? "“Share everything” is on, so this model is shared. Turn “Share everything” off and switch the model off first." : "This model is shared. Switch it off first, then delete it.") : "");
  return {
    t: `Delete ${name}?`, label: "Delete a model",
    b: html`<dl class="kv"><dt>Model</dt><dd class="mono">${m}</dd><dt>Engine</dt><dd>${engineName(eng)}</dd><dt>Size</dt><dd>${size ? fmtGB(size) : "Not reported by the engine"}</dd></dl>
      ${moreP("share.delete.numbers", html`Its files are removed from this device. <b>This can't be undone:</b> to use it again, you download it again.`, "What you served with it stays in your numbers.", { cls: "sub", name: "what is kept" })}
      ${stop ? note("warn", "warn", stop) : html`<span class="sm sub">Your device asks you to confirm once more.</span>`}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${shared && !all && !why ? html`<button class="btn sm out" data-act="shareToggle" data-arg="${m}">Switch it off</button>` : ""}<button class="btn sm badf" data-act="delModel" data-arg="${m}" ${stop || delBusy ? html`disabled` : ""}>Delete</button>`,
  };
};
UI.modals.pauseuntil = () => {
  const until = pauseUntil(S.pauseSel);
  return {
    t: "Pause sharing until…",
    b: html`<div role="radiogroup" class="col">${pauseChoices().map(([k, l]) => opt("pauseSel", k, l))}</div>
      ${moreP("share.pause-note", `${until ? `Sharing resumes by itself ${atWords(until)}.` : "Sharing stays paused until you resume it, also after the app restarts."} ${PAUSE_NOTE}`, PAUSE_MORE, { cls: "sm sub", name: "pausing" })}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="sharePause" data-arg="sel" ${pauseBusy || !running() ? html`disabled` : ""}>Pause</button>`,
  };
};
// The consent step before a model named as uncensored is shared with everyone. `then` does the
// share once the box is ticked; the backend asks once more in its own dialog and records the
// agreement in the share policy, so a page that skipped this step is still asked.
let hostThen = null;
/**
 * The app's own explanation before a model named as uncensored is opened to others. `why`: "all"
 * (Share everything), "holder" (card holders), or "" (everyone). `back`: the dialog to return to on Cancel.
 */
export function openHostGate(models, then, why = "", back = null) {
  hostThen = then; S.hostOk = false;
  S.modal = { name: "hostgate", arg: { models, why }, back }; S.pop = null;
  render();
}
UI.modals.hostgate = (a) => {
  const models = a?.models || [], one = models.length === 1;
  const names = models.map((m) => displayModelName(m)).join(", ");
  if (a?.why === "holder") return {
    t: `Before you let card holders use ${names}`, label: "Let card holders use an uncensored model",
    b: html`<p class="sub"><b>${names}</b> ${one ? "is" : "are"} named as uncensored or abliterated. Such a model has had its refusals removed, so it answers requests the original model declines.</p>
      <ul style="margin:0;padding-left:20px" class="col tight"><li><b>Anyone who holds a card for it can send it requests.</b> They run on your hardware and come from your internet address, and a card can be passed on.</li><li><b>You are responsible</b> for following the law where you live.</li><li>You can share it with your private groups or keep it on this device instead, from “Who can use it”.</li></ul>
      ${chk("hostOk", "I understand and want to let card holders use this model")}
      <span class="sm sub">You are asked once for each model. Your device asks you to confirm once more.</span>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="hostAgree" ${S.hostOk && hostThen ? "" : html`disabled`}>Allow card holders</button>`,
  };
  return {
    t: one ? `Before you share ${names} with everyone` : "Before you share these models with everyone", label: "Share an uncensored model",
    b: html`${a?.why === "all" ? html`<p class="sub">“Share everything” is on. ${one ? "This model is" : "These models are"} not shared with anyone else until you agree here.</p>` : ""}
      <p class="sub"><b>${names}</b> ${one ? "is" : "are"} named as uncensored or abliterated. Such a model has had its refusals removed, so it answers requests the original model declines.</p>
      <ul style="margin:0;padding-left:20px" class="col tight"><li><b>This device answers.</b> Strangers' requests run on your hardware and come from your internet address.</li><li><b>You are responsible</b> for following the law where you live.</li><li>You can share it with your private groups or keep it on this device instead, from “Who can use it”.</li></ul>
      ${chk("hostOk", one ? "I understand and want to share this model with everyone" : "I understand and want to share these models with everyone")}
      <span class="sm sub">You are asked once for each model. Your device asks you to confirm once more.</span>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="hostAgree" ${S.hostOk && hostThen ? "" : html`disabled`}>Share with everyone</button>`,
  };
};
let flowBusy = false;
UI.modals.shareflow = () => {
  ensurePolicy(); ensureScope();
  const v = flowView(), f = v.f, step = v.step, n = v.chosen.length, one = n === 1;
  const cancel = html`<button class="btn sm gh" data-act="close">${step === 1 ? "Not now" : "Cancel"}</button><span class="grow"></span>`;
  const back = (to) => html`<button class="btn sm out" data-act="flowStep" data-arg="${to}">Back</button>`;
  if (step === 1) {
    if (!v.all.length) {
      const ram = fmtGB(boot.system?.ram_bytes);
      return { t: "No AI engine yet", steps: [1, 5],
        b: html`<p class="sub">OpenHydra shares models through an engine on your device${ram === "—" ? "" : ` (it has ${ram} of memory)`}. Install or start one on the Engines screen, then come back.</p>
          ${planned(html`<div role="radiogroup" class="col">${[["Install Ollama with Qwen3 8B", "About 5.6 GB to download. A good all-round model.", true], ["Install Ollama with Llama 3.2 3B", "About 2.4 GB. Faster, for short tasks.", false], ["Use OpenHydra's built-in engine", "Nothing else to install. Allows the strongest checks of what ran.", false]].map(([l, d, rec]) => html`<button class="opt" role="radio" aria-checked="${rec ? "true" : "false"}"><span class="rb"></span><span class="ob"><b>${l} ${rec ? pill("Recommended", "br") : ""}</b><small>${d}</small></span></button>`)}</div><p class="sm sub">Downloads come from Ollama and the model's publisher. You'll be asked before anything is installed.</p>`, "Installing an engine with a model that fits, from here, is planned")}`,
        f: html`${cancel}<button class="btn sm brand" data-act="go" data-arg="engines">Go to Engines</button>` };
    }
    const idle = installedEngines.filter((l) => !engines.some((e) => e.label === l));
    const row = (label, right) => html`<div class="panel pad row nw"><span class="mlogo">${engineName(label).slice(0, 2).toUpperCase()}</span><b class="grow" style="font-weight:500">${engineName(label)}</b>${right}</div>`;
    return { t: "Finding your models", steps: [1, 5],
      b: html`<p class="sub">OpenHydra shares models from the engine you already use. Nothing is uploaded: the model stays on this device.</p><div class="col">${engines.map((e) => row(e.label, e.models.length ? pill(html`${ic("check", "sm")}Found · ${many(e.models.length, "model")}`, "ok") : html`<span class="sm dim">Running · no models</span>`))}${idle.map((l) => row(l, html`<span class="sm dim">Installed, not running</span>`))}</div><button class="lnk sm" style="align-self:flex-start" data-act="go" data-arg="engines">Don't see your engine? Check Engines</button>`,
      f: html`${cancel}<button class="btn sm brand" data-act="flowStep" data-arg="2">Continue</button>` };
  }
  if (step === 2) {
    return { t: f.only ? "Choose which to add" : "Choose what to share", steps: [2, 5],
      b: html`<p class="sub">Models found on this device.${f.only ? "" : " Anything you leave unticked stops being shared."}</p><div class="col tight">${v.list.map((m) => chkAct(!!v.pick[m], "flowPick", m, html`<span class="row tight nw">${mlogo(m, "sm")}${mname(m)}<span class="dim sm">${engineName(engineFor(m))}</span></span>`))}</div>
        <button class="lnk sm" style="align-self:flex-start" data-act="go" data-arg="engines">Don't see your model? Check Engines</button>`,
      f: html`${cancel}${f.only ? "" : back(1)}<button class="btn sm brand" data-act="flowStep" data-arg="3" ${n ? "" : html`disabled`}>Continue</button>` };
  }
  const what = one ? displayModelName(v.chosen[0]) : many(n, "model");
  if (step === 3) {
    return { t: `Who can use ${one ? what : "them"}?`, steps: [3, 5],
      b: html`<p class="sub">You can change this later, for each model.</p>
        <div role="radiogroup" class="col">${optAct(f.reach === "public", "flowReach", "public", everyoneText().label, `${privateDeployment() ? "Only peers on your private network see it: it isn't OpenHydra's public network. " : ""}Announced on the network, so anyone can find and use ${one ? "it" : "them"}, with or without your card. Your device serves the requests; your prompts, files and identity aren't shared.`)}${optAct(f.reach === "group", "flowReach", "group", "Only my private groups", `Not announced publicly. Only members of a group you own; everyone else is refused.${owned.length ? "" : " You own no group yet: create one in Private groups."}`)}${one ? optAct(f.reach === "link", "flowReach", "link", "Only people who hold a card", "Not listed. Only people you send a card to can use it; the card works as a key. You make the card next, and you can cancel it at any time.")
          : optAct(false, "flowReach", "link", "Only people who hold a card", "Choose this for one model at a time: each model gets its own card, made after it is shared.", true)}</div>
        <div class="panel pad sunk col tight"><span class="sm sub">It runs only while OpenHydra is open, and uses this device's memory while someone is using it. People who use it send it their questions, and this device processes them to answer. Nobody can see your files.${f.reach === "public" ? " Before anything is listed for everyone, your system asks you to confirm." : ""}</span></div>`,
      f: html`${cancel}${f.only && v.list.length === 1 ? "" : back(2)}<button class="btn sm brand" data-act="flowStep" data-arg="4" ${f.reach && n ? "" : html`disabled`}>Continue</button>` };
  }
  if (step === 4) {
    // Named as uncensored and going to everyone: the box below must be ticked first.
    const gate = f.reach === "public" || f.reach === "link" ? v.chosen.filter((m) => needsHostOk(m)) : [];
    return { t: "While you're away", steps: [4, 5],
      b: html`<div class="panel pad col">${keepAwakeRow((key, label, dflt = false) => swAct(settingOn(key, dflt), "shareSetting", key, label, !state?.settings), "flow")}
          ${sched ? html`<div class="row wide">${chkAct(!!sched.schedule.rules.not_on_battery, "schedRule", "not_on_battery", "Never share on battery")}${sched.can_tell?.in_use || sched.schedule.rules.not_while_in_use ? chkAct(!!sched.schedule.rules.not_while_in_use, "schedRule", "not_while_in_use", `Not while I'm using this device (resumes after ${sched.schedule.rules.quiet_minutes} quiet minutes)`) : ""}</div><span class="sm sub">Hours of the week are on the Scheduler tab.</span>` : ""}</div>
        ${note("info", "info", html`Sharing runs whenever OpenHydra is open and this device is awake; you can pause it at any time. <b>${what}</b> will be shared with <b>${flowWhom(f.reach)}</b>.${running() ? "" : " Next, your system asks you to confirm."}`)}
        ${gate.length ? html`<div class="panel pad col tight"><b>${gate.map((m) => displayModelName(m)).join(", ")} ${gate.length === 1 ? "is" : "are"} named as uncensored</b><span class="sm sub">Such a model has had its refusals removed, so it answers requests the original model declines. Strangers' requests run on this device and come from your internet address, and you are responsible for following the law where you live. You are asked once for each model.</span>${chkAct(!!f.hostOk, "flowHostOk", "", gate.length === 1 ? "I understand and want to share this model with everyone" : "I understand and want to share these models with everyone")}</div>` : ""}`,
      f: html`${cancel}${back(3)}<button class="btn sm brand" data-act="flowShare" ${flowBusy || !n || !f.reach || (gate.length && !f.hostOk) ? html`disabled` : ""}>${running() ? "Share" : "Continue"}</button>` };
  }
  // A rule may hold sharing at once (by default "not while I'm using this computer"): said so, with the way round it.
  const hold = holdingRule(), whom = flowWhom(f.reach);
  return { t: hold ? "Ready to share" : "You're sharing", steps: [5, 5],
    b: html`${hold ? note("warn", "pause", html`<b>${what}</b> ${one ? "is" : "are"} set up to share with ${whom}. Sharing is paused ${HOLDS[hold]?.[1] || "by a rule"} for now. ${holdWhen(hold)}`, hold === "in_use" ? html`<button class="btn sm out" data-act="shareInUseToo">Share while I use it</button>` : "")
      : note("ok", "check", html`<b>${what}</b> ${one ? "is" : "are"} shared with ${whom}.`)}
      <div class="panel pad row nw">${ic("ticket", "lg")}<div class="grow"><b>Your card</b><div class="sm sub">A card is a link and a file that point people to a model on this device.</div></div><button class="btn sm out" data-act="cardFor" data-arg="${v.chosen[0] || ""}">${ic("plus")}Make a card</button></div>`,
    f: html`<span class="sm sub">Change what you share any time on the Models tab.</span><span class="grow"></span><button class="btn sm brand" data-act="go" data-arg="share|shareTab=models">Done</button>` };
};

const flowWhom = (r) => (r === "public" ? everyoneText().whom : r === "link" ? "people who hold a card" : "your private groups");

// ── actions ──
Object.assign(UI.acts, {
  // Prices. Enter in a field passes the field's text, not the model: the open dialog names it.
  priceSave: (m) => {
    const model = S.modal?.name === "price" ? S.modal.arg : m;
    if (!model) return false;
    const f = S.priceForm, pin = parseUsdc(f.in), pout = parseUsdc(f.out);
    if (pin == null || pout == null) { f.err = "Type a price as plain decimals, such as 0.10: at most six places after the point, and at most 1,000."; return; }
    f.err = "";
    const price = { in: pin, out: pout };
    return savePrices(() => setOwnPrice(model, price), isFree(price) ? "It is free now" : `Price saved: ${priceWords(price)}`);
  },
  priceFree: (m) => savePrices(() => setOwnPrice(m, null), "It is free now"),
  /** "Share this computer": to Engines when there is nothing to share, the dialog on a first share, else start. */
  // Already sharing (a press that lands as the title bar changes): nothing to start.
  shareStart: () => (running() ? false : setSharing(true)),
  /** Stop sharing. A click asks first; a caller that already has the user's word (“Don't resume”) doesn't. */
  stopShare: async (_arg, e) => {
    if (e && running() && !(await confirmAsk({ title: "Stop sharing?", body: "Your models leave the network and your cards stop working until you share again. Answers being written now finish first.", yes: "Stop sharing", danger: true }))) return;
    if (!(await setSharing(false))) return;
    const n = lastStop.finishing || 0;
    if (n) toast(`Stopping. ${n === 1 ? "1 answer finishes" : `${n} answers finish`} first; no new requests are taken.`, { act: "stopShareNow", actLabel: "Stop now", ms: 9000 });
    else toast("Stopped. Your models are off the network.");
  },
  /** Stop without waiting for the answers being written. */
  stopShareNow: async () => {
    if (!(await confirmAsk({ title: "Stop now?", body: "Answers being written are cut off. The people waiting for them get an error.", yes: "Stop now", danger: true }))) return;
    try { await call("stop_provider_now"); toast("Stopped. Your models are off the network."); } catch (e) { failToast("Stop failed", e); }
    emit("refresh"); emit("refresh-status");
  },
  /** Pause: "1 h", "tomorrow", … (see PAUSE_CHOICES), or "sel" for the choice made in the dialog. */
  sharePause: async (choice) => {
    const key = choice === "sel" ? S.pauseSel : choice, until = pauseUntil(key);
    if (!(await setPaused(until))) return;
    if (choice === "sel") { S.modal = null; }
    toast(until ? `Sharing is paused until ${untilWords(until)}.` : "Sharing is paused until you resume it.", { act: "shareResume", actLabel: "Resume", ms: 7000 });
  },
  schedReload: async () => { await loadSchedule(); render(); },
  schedToggle: async () => {
    const on = !sched?.schedule.enabled;
    if (await saveSchedule((f) => { f.enabled = on; })) toast(on ? "The scheduler is on: sharing follows the hours below." : "The scheduler is off: sharing follows the switch only.");
  },
  schedOffHint: () => toast("Turn on “Use the scheduler” to change these hours."),
  schedPreset: (k) => saveSchedule((f) => { if (PRESETS[k]) f.week = { ...PRESETS[k][1] }; }),
  /** One hour, painted with the brush (a click, or the keyboard; dragging paints as it goes). */
  schedCell: (at) => { const [d, h] = String(at).split(",").map(Number); return sched?.schedule.enabled ? saveSchedule((f) => { f.week = paintWeek(f.week, d, h, S.schedBrush); }) : UI.acts.schedOffHint(); },
  schedRule: (key) => saveSchedule((f) => { f.rules[key] = !f.rules[key]; }),
  schedQuiet: (_arg, _e, el) => { const m = Number(el?.value); if (m >= 1 && m <= 240) return saveSchedule((f) => { f.rules.quiet_minutes = m; }); },
  schedLight: (d) => saveSchedule((f) => { f.light_requests = Math.min(8, Math.max(1, (f.light_requests || 1) + Number(d))); }),
  schedZone: async (tz) => { if (await saveSchedule((f) => { f.timezone = tz; })) toast(`The schedule now runs on ${tz} time.`); },
  /** A model that is shared whatever the week says (the rules and a pause still apply). */
  schedAlways: (m) => saveSchedule((f) => { const set = new Set(f.always_share || []); if (set.has(m)) set.delete(m); else set.add(m); f.always_share = [...set].sort(); }),
  /** The memory cap (Limits): models larger than this aren't offered. "" = no cap. */
  schedMemCap: (_arg, _e, el) => { const gb = Number(el?.value); return saveSchedule((f) => { if (gb > 0) f.memory_cap_gb = gb; else delete f.memory_cap_gb; }); },
  shareResume: async () => {
    if (!(await setPaused(false))) return;
    // The pause's own toast ("… paused until … · Resume") is over.
    S.toasts = S.toasts.filter((t) => t.act !== "shareResume");
    const hold = sharing().hold;
    toast(hold ? `Your pause is over. Sharing is still paused ${HOLDS[hold]?.[1] || "by a rule"}. ${holdWhen(hold)}` : "Sharing resumes once the models are ready.", hold ? { ms: 7000 } : {});
  },
  /** Untick "I'm using this computer", so sharing doesn't wait for the computer to be quiet. */
  shareInUseToo: async () => {
    if (!sched) await loadSchedule();
    if (!sched?.schedule?.rules?.not_while_in_use) { toast("Sharing doesn't wait for this device to be quiet."); return; }
    if (await saveSchedule((f) => { f.rules.not_while_in_use = false; })) {
      S.toasts = S.toasts.filter((t) => t.act !== "shareInUseToo");
      toast("Sharing while you use this device too. You can change it on the Scheduler tab.");
    }
  },
  shareRestart: async () => {
    if (!running()) { toast("Not sharing. Changes apply when you start sharing."); return; }
    try { await call("restart_provider"); toast("Sharing restarted"); } catch (e) { failToast("Restart failed", e); }
    emit("refresh");
  },
  shareToggle: (m) => toggleShareModel(m),
  /** The consent step's "Share with everyone": only with the box ticked. */
  hostAgree: async () => {
    if (!S.hostOk || !hostThen) return;
    const then = hostThen;
    hostThen = null; S.hostOk = false;
    if (S.modal?.name === "hostgate") S.modal = null;
    render();
    await then();
  },
  shareAll: () => toggleShareAll(),
  shareAdd: (m) => openShareFlow([m]),
  setReach: async (a) => {
    const i = a.indexOf(":"), k = a.slice(0, i), m = a.slice(i + 1);
    if (!SCOPE_OF[k] || !m) return;
    ensurePolicy();
    // Named as uncensored, for everyone: the consent step first (also when it is already set to
    // everyone and waits for the agreement).
    if (k === "public" && needsHostOk(m)) {
      S.pop = null;
      openHostGate([m], () => (isModelShared(m) ? agreeUncensored([m]) : applyShare([m], "public", true, true)));
      return;
    }
    // Card holders, for a model named as uncensored: the same explanation first, worded for card holders.
    if (k === "link" && needsHostOk(m)) {
      S.pop = null;
      openHostGate([m], async () => {
        const ok = isModelShared(m) ? await setModelScope(m, "holder", { agreeUncensored: true }) : await applyShare([m], "link", true, true);
        if (ok) { toast(`${displayModelName(m)}: ${REACH.link[1].toLowerCase()}`); holderNudge(m, "link"); }
      }, "holder");
      return;
    }
    // Not shared yet: choosing who can use it shares it (and records the choice, as the dialog does).
    if (!isModelShared(m)) { if (await applyShare([m], k, true, k === "link")) holderNudge(m, k); return; }
    // Narrower than now: cards already sent may stop. Ask first.
    await reloadScope();
    if (SCOPE_OF[k] !== effectiveScope(m) && !(await warnCardsStop(m, SCOPE_OF[k], realBound(m)))) return;
    if (await setModelScope(m, SCOPE_OF[k], { agreeUncensored: k === "link" })) { toast(`${displayModelName(m)}: ${REACH[k][1].toLowerCase()}`); holderNudge(m, k); }
  },
  groupScope: async (m) => {
    await policyNow(); await reloadScope(); await loadOwned();
    const bound = realBound(m);
    // A model still limited to a group that is gone gets the dialog too, so it can be freed.
    if (!owned.length && !provided.length && !bound.length) { toast("Create a private group first", { act: "go", arg: "groups", actLabel: "Private groups", ms: 6000 }); return; }
    S.gsMode = bound.length || !owned.length ? "some" : "all";
    S.gsPick = Object.fromEntries(bound.map((pk) => [pk, true]));
    S.modal = { name: "groupscope", arg: m }; S.pop = null;
  },
  gsTick: (pk) => { S.gsPick = { ...S.gsPick, [pk]: !S.gsPick[pk] }; S.gsMode = "some"; },
  groupScopeSave: async (m) => {
    if (!m) return;
    const picked = S.gsMode === "all" ? [] : Object.keys(S.gsPick).filter((pk) => S.gsPick[pk]);
    if (S.gsMode !== "all" && !picked.length) { toast("Tick at least one group, or choose every group you own"); return; }
    await policyNow(); await reloadScope();
    // Limiting a privately shared model to fewer groups stops the cards sent for the others: ask first.
    if (effectiveScope(m) === "private" && !(await warnCardsStop(m, "private", picked))) return;
    const before = snapScope();
    if (picked.length) scope.swarms.set(m, picked); else scope.swarms.delete(m);
    if (!(await savePolicy(policy.mode, [...policy.models], before))) return;
    if (S.modal?.name === "groupscope") S.modal = null;
    toast(picked.length ? `${displayModelName(m)}: ${many(picked.length, "group")}` : `${displayModelName(m)}: every group you own`);
  },
  /** "…" › Delete from this computer: the dialog that names it (Ollama's models only). */
  delAsk: (m) => { if (!m) return; S.pop = null; S.modal = { name: "delmodel", arg: m }; },
  delModel: async (m) => {
    if (!m || delBusy) return;
    delBusy = true; render();
    try {
      await call("delete_engine_model", { model: m });
      if (S.modal?.name === "delmodel") S.modal = null;
      toast(`${displayModelName(m)} was deleted from ${engineName(engineFor(m))}.`);
      await refreshEngines();
    } catch (e) { failToast("Couldn't delete it", e); }
    finally { delBusy = false; render(); }
  },
  shareRescan: async () => {
    if (rescanning) return;
    rescanning = true; render();
    try { await refreshEngines(); toast(`Looked again: ${many(shareActiveModels().length, "model")} in ${many(engines.length, "engine")}`); }
    finally { rescanning = false; }
  },
  // The provider announces at most once every 15 s: within that it answers "recent", and the toast
  // says when another can be asked for. Disabled while one is in flight, so clicks don't queue.
  shareAnnounce: async () => {
    if (announcing) return;
    announcing = true; render();
    try {
      const r = await call("announce_now");
      if (r?.announce === "recent") toast(`Your models were announced ${r.seconds_ago} s ago; you can announce again in ${r.retry_in} s`, { ms: 4000 });
      else toast("Announcing your models now");
    } catch (e) { failToast("Announce failed", e); }
    finally { announcing = false; }
  },
  shareSetting: (k) => saveSetting(k, k === "resume_on_launch"),
  shareRemote: async () => {
    await policyNow(); await reloadScope();
    const before = snapScope();
    scope.allowRemote = !(scope.allowRemote !== false);   // turning it on is confirmed in a native dialog
    if (await savePolicy(policy.mode, [...policy.models], before)) toast(scope.allowRemote ? "Your other devices can make shared models public" : "Only this device can make a model public");
  },
  /** The cards screen owns the dialog; it is told which model through its draft, as in the design. */
  cardFor: (m) => { if (m && S.cw && typeof S.cw === "object") S.cw.model = m; S.modal = { name: "cardnew" }; S.pop = null; S._focus = true; },
  flowStep: (n) => { const v = flowView(); S.sf = { ...v.f, pick: v.pick, step: +n || 1 }; },
  flowPick: (m) => { const v = flowView(); S.sf = { ...v.f, step: v.step, pick: { ...v.pick, [m]: !v.pick[m] } }; },
  flowReach: (k) => { const v = flowView(); S.sf = { ...v.f, step: v.step, pick: v.pick, reach: k }; },
  flowHostOk: () => { const v = flowView(); S.sf = { ...v.f, step: v.step, pick: v.pick, hostOk: !v.f.hostOk }; },
  flowShare: async () => {
    const v = flowView(), n = v.chosen.length;
    if (!n) { toast("Pick at least one model"); return; }
    if (v.f.reach !== "public" && v.f.reach !== "group" && !(v.f.reach === "link" && n === 1)) { toast(`Choose who can use ${n === 1 ? "it" : "them"}`); return; }
    if ((v.f.reach === "public" || v.f.reach === "link") && !v.f.hostOk && v.chosen.some((m) => needsHostOk(m))) { toast("Tick the box about the uncensored model first"); return; }
    if (flowBusy) return;
    flowBusy = true; render();
    try {
      // Declined in the native dialog, or failed: the dialog stays, on the question of who.
      if (!(await applyShare(v.chosen, v.f.reach, !!v.f.only, !!v.f.hostOk))) { if (S.modal?.name === "shareflow") S.sf = { ...v.f, pick: v.pick, step: 3 }; return; }
      if (S.modal?.name !== "shareflow") return;
      if (v.f.only) S.modal = null; else S.sf = { ...v.f, pick: v.pick, step: 5 };
    } finally { flowBusy = false; }
  },
});

// ── housekeeping ──
let pastSaved = S.pastOpen;
UI.after.push(() => {
  // The first-share dialog starts afresh each time it is opened.
  if (S.sf && (S.sf.step || S.sf.pick) && S.modal?.name !== "shareflow") S.sf = flowStart();
  if (S.pastOpen !== pastSaved) { pastSaved = S.pastOpen; store.set("oh_hidepast", !S.pastOpen); }
});
// The tray's Sharing item asks here when the user hasn't chosen what to share yet.
// The tray's "Share…": never over a dialog the person has open (a card that arrived by itself gives way).
try {
  window.__TAURI__?.event?.listen?.("open-share-dialog", () => {
    if (S.confirm || (S.modal && !(UI.yields && UI.yields(S.modal)))) { toast("Close the open dialog first, then choose Share again."); render(); return; }
    go("share"); render(); openShareFlow();
  });
} catch { /* not in the app's window */ }
