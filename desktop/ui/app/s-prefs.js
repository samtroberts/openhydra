// Settings, and the app-level dialogs: update, what's new, words used, welcome, feedback, the
// upgrade questions, remove my data.
//
//   Settings save as they change: switches and selects at once, text fields on Enter or when they
//   lose focus (Escape drops the edit). Every save sends the whole settings object to
//   `save_settings` (the backend asks "Change network settings?" itself when a change widens who
//   this computer talks to). `pending` keeps a new value on screen until its save lands, so the
//   2.5 s state read can't flip a control back. A setting that a running role reads only at start
//   leaves a "Restart needed" banner until that role is restarted.
//
//   Updates: checked 3 s after start and hourly when the backend's `updates.automatic` says so
//   (automatic checks on), by hand when `updates.manual` does (always), in a private deployment too
//   (owner, 11 Dec 2026), staged quietly on macOS and Linux, applied on restart. S.update = "ready" shows the
//   shell's sidebar card; the `update` dialog offers the restart. The outcome of a check by hand is
//   said under the row in Settings › General.
//
//   Open at sign-in is read back from the system (`login_item_status`) each time General is drawn
//   (at most every 10 s), never from a saved flag. "Keep running when I close the window" is the
//   `keep_running_on_close` setting (default on).
//
//   Not built (drawn as designed, inert): language, the switches for things the app always or never
//   does, identity backup and reset, notifications, chat export and removal, the welcome question,
//   the feedback form, the first upgrade question.
import { html } from "../html.js";
import { call, updater } from "../bridge.js";
import { state, snap, engines, deviceName, sessions, sessionOrder, usedTokens, setDeviceName } from "../state.js";
import { store } from "../storage.js";
import { emit, on } from "../bus.js";
import { tokenizerDownloadsOn, tokenizerDownloadsKey, networkRestartPending } from "../netmode.js";
import { REPO } from "../feedback.js";
import { SWARM_BINDING_ASKED, modelsToAskAbout, bindingsAfter } from "../swarmbinding.js";
import { displayModelName } from "../models.js";
import { S, UI, defaults, render, toast, errorToast, failToast, confirmAsk, isCancelled } from "./core.js";
import { ic, tech, planned, plannedInline, plannedScreen, plannedTag, pill, mod, swAct, opt, chk, seg, segAct, fld, setrow, moreLine, moreNote, note, copyBtn, copyIc, plural, hidePlanned } from "./kit.js";
import { boot, sharing, refreshState, refreshStatus, refreshPolicy, exportLogsFlow, LOGS_HOLD } from "./live.js";
import { hiddenLogos, ensureHiddenLogos } from "./logos.js";
import { channelSettingsNow, channelsLeaveWords, rpcHost } from "./s-channels.js";
import { hydraAvatar, avatarSeed, newAvatarSeed } from "./avatar.js";
import { keptNow, loadKept } from "./s-create.js";
import { blockedPeers } from "./s-network.js";

// Each setting shows one short line; its full explanation (the words of before 18 Dec 2026, kept
// as they were) is behind "More" on the row (kit.js setrow). What warns before a risk that no
// confirmation already states stays in view under the line (`warn`), as does what is so now (`said`).
const warn = (t) => html`<div class="said warn">${t}</div>`;
const said = (t, bad = false) => html`<div class="${bad ? "said bad" : "said"}">${t}</div>`;

defaults({ settingsOpen: false, prefTab: "general", prefq: "", prefDraft: {}, wel: "use", upg: "keep", upg2: "all", rmText: "", fb: { kind: "bug", text: "", logs: true, sys: true } });

// ── the settings as shown: saved, with changes still being saved on top ──
const pending = {};
const eff = () => ({ ...(state?.settings || {}), ...pending });
// When each setting takes effect (the same table the older interface used for its toasts).
const APPLIES = { gateway_port: "gateway", bootstraps: "both", audit_replay: "gateway", tokenizer_downloads: "gateway", private_tokenizer_downloads: "gateway", public_network: "both", min_authenticity: "gateway", authenticity_checks: "sharing", verbose_logs: "both", peer_relay: "both", engine_kind: "sharing", engine_endpoint: "sharing", engine_autostart: "start" };
// A role that was running when a setting it reads only at start was saved: its pid then.
const stale = { gateway: null, sharing: null };
const busy = { api: false, share: false, all: false, logs: false };

/** Save `patch`. Resolves true when saved. `onFail(e)` reports a refusal in place of the toast. */
async function saveSetting(patch, onFail = null) {
  // Never save before the first state read: the payload would reset every other setting.
  if (!state?.settings) { toast("Still loading. Try again in a moment"); return false; }
  Object.assign(pending, patch);
  // The device name is the one in use unless this save sets it (an empty one goes back to the default).
  const settings = { ...state.settings, ...pending, device_name: "device_name" in patch ? patch.device_name : deviceName };
  let ok = true;
  try {
    await call("save_settings", { settings });
    const when = new Set(Object.keys(patch).map((k) => APPLIES[k]).filter(Boolean));
    const g = state?.gateway?.status, p = state?.provider?.status;
    const parts = [];
    if (when.has("gateway") || when.has("both")) { parts.push("restart the local API"); if (g?.running) stale.gateway = g.pid ?? -1; }
    if ((when.has("sharing") || when.has("both")) && p?.running) { parts.push("restart sharing"); stale.sharing = p.pid ?? -1; }
    toast(when.has("start") ? "Saved · applies the next time sharing starts" : parts.length ? `Saved · ${parts.join(" and ")} to apply` : "Saved");
  } catch (e) { ok = false; if (onFail && !isCancelled(e)) onFail(e); else failToast("Save failed", e); }
  await refreshState();
  for (const k of Object.keys(patch)) if (pending[k] === patch[k]) delete pending[k];
  return ok;
}

/** What still runs with settings from before a change, or null. */
function restartNeeds() {
  const p = state; if (!p?.settings) return null;
  const s = eff(), pub = s.public_network !== false;
  const g = p.gateway?.status, v = p.provider?.status;
  if (stale.gateway != null && !(g?.running && (g.pid ?? -1) === stale.gateway)) stale.gateway = null;
  if (stale.sharing != null && !(v?.running && (v.pid ?? -1) === stale.sharing)) stale.sharing = null;
  const gwNet = !!g?.running && ((g.started_public_network != null && g.started_public_network !== pub) || (g.started_tokenizer_downloads != null && g.started_tokenizer_downloads !== tokenizerDownloadsOn(s)));
  const pvNet = !!v?.running && v.started_public_network != null && v.started_public_network !== pub;
  // What the backend compares itself: each helper's network flags against the saved settings.
  const nr = p.network_restart || {}, gwFlags = !!nr.gateway && !!g?.running, pvFlags = !!nr.sharing && !!v?.running;
  const gw = gwNet || gwFlags || stale.gateway != null, pv = pvNet || pvFlags || stale.sharing != null;
  if (!gw && !pv) return null;
  // The network sentence comes from ../netmode.js, which says "gateway" for the local API.
  const net = networkRestartPending(p, s).replace(/\bThe gateway\b/g, "The local API").replace(/\bthe gateway\b/g, "the local API");
  const other = (gw && !gwNet) || (pv && !pvNet);
  const generic = gw && pv ? "The local API and sharing are still running with the old settings." : gw ? "The local API is still running with the old settings." : "Sharing is still running with the old settings.";
  const text = net ? (other ? `${net} Other saved settings wait for a restart too.` : net) : generic;
  // A restart of the local API cuts off a chat in progress on this computer.
  return { gw, pv, net: gwFlags || pvFlags, text: gw ? `${text} Restarting the local API cuts off a chat in progress on this device.` : text, sig: `${gw}|${pv}|${net}|${gwFlags}|${pvFlags}` };
}
// The settings file couldn't be read at start (get_state.settings_unreadable, the backend's sentence):
// the app runs in its most private state and writes nothing by itself until the person saves.
(UI.banners ||= []).push(() => {
  const t = state?.settings_unreadable;
  if (!t || S.settingsOpen) return "";
  return html`<div class="banner">${ic("warn")}<span class="grow">${String(t)}</span><button class="btn sm out" data-act="go" data-arg="prefs">Open settings</button></div>`;
});
/** In Settings, above every tab while the file couldn't be read: what a save does. */
const unreadableNote = () => (state?.settings_unreadable
  ? note("warn", "warn", html`<b>Your settings file couldn't be read.</b> What you see are the most private settings, which OpenHydra is using now. Saving any setting replaces the unreadable file with these; a copy of it is kept beside it as <span class="mono">desktop.json.corrupt.bak</span>.`)
  : "");
let bannerHidden = "";
(UI.banners ||= []).push(() => {
  const n = restartNeeds();
  if (!n || bannerHidden === n.sig || (S.settingsOpen && tabNow() === "network")) return "";
  return html`<div class="banner">${ic("redo")}<span class="grow"><b>Restart needed.</b> ${n.text}${netAsk ? html` <b>${askWords()}</b>` : ""}</span>${restartNowBtn(n)}<button class="ib sm" data-act="restartLater" title="Dismiss">${ic("x", "sm")}</button></div>`;
});
// Network settings are applied by the backend (apply_network_settings), which restarts just the
// helpers that need it and refuses while sharing is giving answers: then the page asks first.
let netAsk = null;   // { finishing: n } while asking "restart anyway, or wait?"
const askWords = () => `Sharing is giving ${plural(netAsk.finishing, "answer")} now. Restarting cuts ${netAsk.finishing === 1 ? "it" : "them"} off. Wait until ${netAsk.finishing === 1 ? "it finishes" : "they finish"}, or restart anyway?`;
function restartNowBtn(n = restartNeeds()) {
  if (n && n.net) {
    if (netAsk) return html`<span class="row tight nw"><button class="btn sm pri" data-act="netApplyWait">Wait</button><button class="btn sm out bad" data-act="netApply" data-arg="force" ${busy.all ? html`disabled` : ""}>${busy.all ? "Restarting…" : "Restart anyway"}</button></span>`;
    return html`<button class="btn sm out" data-act="netApply" ${busy.all ? html`disabled` : ""}>${busy.all ? "Restarting…" : "Apply now"}</button>`;
  }
  return html`<button class="btn sm out" data-act="restartGateway" ${busy.all ? html`disabled` : ""}>${busy.all ? "Restarting…" : "Restart now"}</button>`;
}

// ── text fields ──
const ENGINES = [["auto", "Find automatically"], ["ollama", "Ollama"], ["vllm", "vLLM"], ["sglang", "SGLang"], ["lm-studio", "LM Studio"], ["llama-cpp", "llama.cpp"], ["exo", "Exo"], ["comfyui", "ComfyUI"]];
// Each engine's standard address: shown when no other one is saved, and never saved itself
// (saving it would pin the engine to it).
const ENGINE_ENDPOINTS = { ollama: "http://127.0.0.1:11434", vllm: "http://127.0.0.1:8000", sglang: "http://127.0.0.1:30000", "lm-studio": "http://127.0.0.1:1234", "llama-cpp": "http://127.0.0.1:8080", exo: "http://127.0.0.1:52415", comfyui: "http://127.0.0.1:8188" };
const engineKind = (s) => (ENGINES.some(([k]) => k === s.engine_kind) ? s.engine_kind : "auto");
const portOk = (v) => Number.isInteger(v) && v >= 1024 && v <= 65535;
// Each text setting: how the field's text becomes the value, the value saved now, and the text shown for it.
const TEXT = {
  gateway_port: { read: (v) => parseInt(v.trim(), 10), valid: portOk, msg: "the port must be a number from 1024 to 65535", show: (s) => String(s.gateway_port ?? 16527) },
  bootstraps: { read: (v) => v.split("\n").map((x) => x.trim()).filter(Boolean), cur: (s) => s.bootstraps || [], show: (s) => (s.bootstraps || []).join("\n"), check: bootstrapProblem, refused: bootstrapRefusal },
  engine_endpoint: { read: (v) => { v = v.trim(); return v === ENGINE_ENDPOINTS[engineKind(eff())] ? "" : v; }, skip: () => engineKind(eff()) === "auto", cur: (s) => (s.engine_endpoint || "").trim(), show: (s) => (s.engine_endpoint || "").trim() || ENGINE_ENDPOINTS[engineKind(s)] || "" },
  network_id: { read: (v) => v.trim(), cur: (s) => s.network_id || "", show: (s) => s.network_id || "", check: (v) => (v === "" || NET_ID.test(v) ? "" : NET_MSG.network_id()), refused: netRefusal },
  listen_extra: { read: (v) => v.split("\n").map((x) => x.trim()).filter(Boolean), cur: (s) => s.listen_extra || [], show: (s) => (s.listen_extra || []).join("\n"), check: listenProblem, refused: netRefusal },
  pcp_gateway: { read: (v) => v.trim(), cur: (s) => s.pcp_gateway || "", show: (s) => s.pcp_gateway || "", check: (v) => (v === "" || ipOk(v) ? "" : NET_MSG.pcp_gateway()), refused: netRefusal },
  reannounce_secs: { read: (v) => (/^\s*\d+\s*$/.test(v) ? parseInt(v, 10) : NaN), cur: (s) => s.reannounce_secs ?? 120, show: (s) => String(s.reannounce_secs ?? 120), check: (v) => (Number.isInteger(v) && v >= 30 && v <= 140 ? "" : NET_MSG.reannounce_secs()), refused: netRefusal },
  // Empty is allowed: it saves "" and the default name (the computer's own) is used again.
  device_name: { read: (v) => v.trim(), cur: () => deviceName, show: () => deviceName },
};
// ── network settings: checked here first, with the backend's own rules (its errors are mapped to the same words) ──
const NET_ID = /^(?!-)[A-Za-z0-9._-]{1,64}$/;
const IP4 = /^(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(\.(25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}$/;
const IP6 = /^[0-9A-Fa-f:.]+$/;
const ip4Ok = (v) => IP4.test(v);
const ip6Ok = (v) => v.includes(":") && IP6.test(v) && (v.match(/::/g) || []).length <= 1;
/** An IP address a router can have: not unspecified, not multicast. */
const ipOk = (v) => (ip4Ok(v) ? v !== "0.0.0.0" && !(+v.split(".")[0] >= 224 && +v.split(".")[0] <= 239) : ip6Ok(v) ? !/^:*$/.test(v) && !/^ff/i.test(v) : false);
const LISTEN = /^\/(ip4|ip6)\/([^/]+)\/(tcp\/(\d+)|udp\/(\d+)\/quic-v1)$/;
const ALWAYS = ["/ip4/0.0.0.0/tcp/4111", "/ip4/0.0.0.0/udp/4111/quic-v1"];
const NET_MSG = {
  network_id: () => "A network name is 1 to 64 letters, digits, dots, underscores or hyphens, and doesn't start with a hyphen. Nothing was saved.",
  listen_many: () => "At most 8 extra addresses can be listed. Nothing was saved.",
  listen_form: (x) => `“${clip(x)}” isn't an address this device can listen on. It looks like /ip4/0.0.0.0/tcp/4111 or /ip6/::/udp/4111/quic-v1. Nothing was saved.`,
  listen_port: (x) => `“${clip(x)}” uses a port the app can't give: choose 1024 to 65535, but not 4112, 9464, 9465 or the local API port (${eff().gateway_port ?? 16527}). Nothing was saved.`,
  listen_twice: (x) => `“${clip(x)}” is listed twice, or is one the app always uses. Nothing was saved.`,
  pcp_gateway: () => "The router's address must be an IP address, like 192.168.1.1 or fe80::1. Nothing was saved.",
  reannounce_secs: () => "Choose 30 to 140 seconds. Nothing was saved.",
};
/** Why the listen addresses can't be saved, in words, or "". */
function listenProblem(list) {
  if (list.length > 8) return NET_MSG.listen_many();
  const seen = new Set(), port = eff().gateway_port ?? 16527;
  for (const a of list) {
    const m = LISTEN.exec(a);
    if (!m || a.length > 128 || !(m[1] === "ip4" ? ip4Ok(m[2]) : ip6Ok(m[2]))) return NET_MSG.listen_form(a);
    const n = +(m[4] || m[5]);
    if (n < 1024 || n > 65535 || [4112, 9464, 9465, port].includes(n)) return NET_MSG.listen_port(a);
    if (seen.has(a) || ALWAYS.includes(a)) return NET_MSG.listen_twice(a);
    seen.add(a);
  }
  return "";
}
/** The backend's refusal of a network setting, in the same words as the checks above. */
function netRefusal(e) {
  const t = String(e?.message || e);
  const x = (t.match(/: (.*)$/s) || [])[1] || "";
  if (/^network name:/.test(t)) return NET_MSG.network_id();
  if (/^at most 8 extra listen/.test(t)) return NET_MSG.listen_many();
  if (/^listen address isn't like/.test(t)) return NET_MSG.listen_form(t.replace(/^listen address isn't like [^:]*: /, ""));
  if (/^listen address port must be/.test(t)) return NET_MSG.listen_port(t.slice(t.lastIndexOf("): ") + 3));
  if (/^listen address is listed twice/.test(t)) return NET_MSG.listen_twice(x);
  if (/^router address must be/.test(t)) return NET_MSG.pcp_gateway();
  if (/^re-announce interval/.test(t)) return NET_MSG.reannounce_secs();
  return `Not saved: ${t}`;
}

// ── bootstrap addresses: checked here first, so a mistake is explained next to the field ──
// What the node accepts: a multiaddr that names the server's peer id (/p2p/…).
const BOOT_ADDR = /^\/[a-z0-9-]+\/\S*\/p2p\/[1-9A-HJ-NP-Za-km-z]{20,}$/;
const BOOT_EXAMPLE = "/ip4/1.2.3.4/tcp/4001/p2p/12D3KooW…";
const clip = (t, n = 60) => (t.length > n ? t.slice(0, n) + "…" : t);
const notAnAddress = (line) => `“${clip(line)}” isn't a bootstrap server address. An address looks like ${BOOT_EXAMPLE}: it starts with /ip4/, /ip6/ or /dns4/ and ends with the server's id. Nothing was saved; fix the line or remove it.`;
/** Why the list can't be saved, in words, or "" (lines already saved are not judged again). */
function bootstrapProblem(list) {
  const had = new Set(eff().bootstraps || []);
  if (list.length > 32) return "At most 32 bootstrap servers can be listed. Nothing was saved.";
  const bad = list.find((l) => !had.has(l) && !BOOT_ADDR.test(l));
  return bad ? notAnAddress(bad) : "";
}
/** The backend's refusal, in words. */
function bootstrapRefusal(e) {
  const t = String(e?.message || e);
  const m = /bootstrap address isn't a multiaddr[^:]*:\s*(.*)$/s.exec(t);
  if (m) return notAnAddress(m[1].replace(/\\(.)/g, "$1").trim());
  if (/at most 32 bootstrap/i.test(t)) return "At most 32 bootstrap servers can be listed. Nothing was saved.";
  return `Not saved: ${t}`;
}
// A text field's own error, shown under it, with what was typed kept: key → message.
const fieldErr = {};
const fieldNote = (key) => (fieldErr[key] ? html`<div role="alert">${note("bad", "warn", fieldErr[key])}</div>` : "");
/** Run a file command (a native dialog in the backend); null is a cancelled dialog: nothing said. */
async function fileCmd(which, run, said, clearing = false) {
  if (fileBusy) return false;
  fileBusy = which; render();
  try {
    const r = await run();
    if (r !== null || clearing) toast(said(r || {}));
  } catch (e) { failToast(clearing ? "Couldn't stop using it" : "Not changed", e); }
  finally { fileBusy = ""; await refreshState(); wantFiles(true); }
}
/** The computer's own name, used when the device name is left empty. */
async function defaultDeviceName() {
  try { const h = String((await call("device_hostname")) || "").trim(); if (h) return h; } catch { /* use the generic one */ }
  return "This device";
}
let cancelled = null;   // the field whose edit Escape (or Enter, already saved) just ended
// True while the screen is being repainted. Replacing a field that has the focus makes the webview
// (Chromium) report it as changed and left, mid-typing: nothing is saved then. The repaint keeps
// what was typed and the focus.
let drawing = false;
/** What a field shows: what is being typed while it has the focus, otherwise the setting. */
function shown(key, id) {
  const ae = document.activeElement;
  // A refused edit stays in its field, under its error, until it is fixed or dropped (Escape).
  return S.prefDraft[key] != null && ((ae && ae.id === id) || fieldErr[key]) ? S.prefDraft[key] : TEXT[key].show(eff());
}
// `label`: what a screen reader calls the field (else its placeholder; never the setting's own name).
function textField(key, id, { ph = "", cls = "", max = 0, numeric = false, label = "" } = {}) {
  const name = label || ph;
  return html`<input class="inp ${cls}" type="text" id="${id}" data-bind="${"prefDraft." + key}" data-key="${key}" data-pref data-enter="prefText" value="${shown(key, id)}" placeholder="${ph}" ${name ? html`aria-label="${name}"` : ""} autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false" ${max ? html`maxlength="${max}"` : ""} ${numeric ? html`inputmode="numeric"` : ""}>`;
}
/** Put the setting's own text back in a field (a rejected or dropped edit, or a tidied value). */
function showIn(el, key) {
  const text = TEXT[key].show(eff());
  if (el && "value" in el && el.value !== text) el.value = text;
}
/** Save what a field holds, if it is valid and differs. Safe to call twice for one edit. */
function commitText(value, el) {
  const key = el?.dataset?.key, t = TEXT[key]; if (!t || drawing) return false;
  if (cancelled === key) { delete S.prefDraft[key]; return undefined; }
  if (t.skip && t.skip()) return false;
  const typed = String(value ?? ""), v = t.read(typed);
  delete S.prefDraft[key]; delete fieldErr[key];
  if (t.valid && !t.valid(v)) { toast("Not saved: " + t.msg); showIn(el, key); return undefined; }
  // Refused here: the text stays in the field and the reason shows under it.
  const problem = t.check ? t.check(v) : "";
  if (problem) { S.prefDraft[key] = typed; fieldErr[key] = problem; return undefined; }
  const s = eff(), cur = t.cur ? t.cur(s) : s[key];
  if (JSON.stringify(v) === JSON.stringify(cur)) { showIn(el, key); return undefined; }
  if (key === "device_name") return saveDeviceName(v, el);
  // Refused by the backend: the same, once its answer is in.
  const saving = saveSetting({ [key]: v }, t.refused ? (e) => { S.prefDraft[key] = typed; fieldErr[key] = t.refused(e); } : null);
  showIn(el, key);
  return saving;
}
/** Save the device name. Empty saves "" and shows the default (this computer's own name) again. */
async function saveDeviceName(v, el) {
  setDeviceName(v || (await defaultDeviceName()));
  // An empty stored name is worked out again at the next start, as on the first one.
  store.set("oh_device", v);
  saveDeviceWithChats(v);
  const saving = saveSetting({ device_name: v });
  showIn(el, "device_name");
  return saving;
}
if (typeof document !== "undefined" && document.addEventListener) {
  const isField = (t) => !!(t && t.dataset && t.dataset.pref != null && TEXT[t.dataset.key]);
  // Escape in a settings field drops the edit.
  document.addEventListener("keydown", (e) => {
    const t = e.target;
    if (e.key !== "Escape" || !isField(t)) return;
    const key = t.dataset.key;
    delete S.prefDraft[key]; delete fieldErr[key]; showIn(t, key);
    cancelled = key; if (t.blur) t.blur(); cancelled = null;
    render();
  });
  // Leaving a field saves it.
  document.addEventListener("focusout", (e) => {
    const t = e.target;
    if (!isField(t) || drawing) return;
    const r = commitText(t.value, t);
    if (r === false) return;
    render();
    if (r && typeof r.then === "function") r.then(render, render);
  });
}
// The device name is also kept in the chats file (the app reads it from there at start). Only the
// name is changed in what the file holds; a file that can't be read is left alone.
async function saveDeviceWithChats(name) {
  let d = null;
  try { const blob = await call("load_sessions"); d = blob ? JSON.parse(blob) : null; } catch { return; }
  if (!d || typeof d !== "object") { if (Array.isArray(sessions)) return; d = { sessions, order: sessionOrder, used: usedTokens }; }
  d.device = name;
  try { await call("save_sessions", { data: JSON.stringify(d) }); } catch { /* the settings file has it too */ }
}

// ── data only this screen needs ──
let ident = null, identAt = 0, identBusy = false;
async function loadIdent() {
  if (identBusy) return;
  identBusy = true;
  try { ident = await call("identity_info"); } catch { /* shown as unknown; read again later */ }
  identAt = Date.now(); identBusy = false;
}
let cli = null, cliAt = 0, cliBusy = false;
async function loadCli() {
  if (cliBusy) return;
  cliBusy = true;
  try { cli = await call("cli_status"); } catch { cli = { error: true }; }
  cliAt = Date.now(); cliBusy = false;
}

// ── updates ──
const upd = { handle: null, staged: false, version: "", notes: "", checking: false, busy: false, error: "", flight: null, downloading: "", said: null };
const RELEASES_URL = `${REPO}/releases`;
const AUTO_OFF = "Automatic checks are off. Use Check now to look for a new version.";
// Said wherever update checks are described in a private deployment (owner, 11 Dec 2026: they run there too).
const PRIVATE_UPDATES = "In a private deployment too: it asks dl.openhydra.co.";
/**
 * May the app look for updates: { automatic, manual, why } from the backend's `updates` (worked out
 * from the saved settings). A backend without it: the same rule here (the automatic check follows
 * its switch, Check now always works, in a private deployment too).
 */
export function updatesAllowed() {
  const u = state?.updates;
  if (u && typeof u === "object") return { automatic: !!u.automatic, manual: !!u.manual, why: u.why_not || "" };
  const auto = state?.settings?.auto_update_check !== false;
  return { automatic: auto, manual: true, why: auto ? "" : AUTO_OFF };
}
/** On Windows the update is the .msi, which installs for every user, so Windows asks for an
 * administrator's permission (UAC) before it installs. Only when the system is known to be Windows. */
export function updateAsksPermission() { return (boot.system?.os || "").toLowerCase() === "windows"; }
/** What the Windows update dialog adds (Windows run 11 Dec, D3). The updater (tauri-plugin-updater
 * 2.14.1, updater.rs `install_inner`) starts msiexec and ends the app at once, before Windows asks
 * for permission; refused, msiexec stops with nothing changed (1625) and the app stays closed. The
 * plugin has no way to wait for the installer or to reopen the app when it fails. */
export const UPDATE_PERMISSION_WORDS = "Windows then asks for permission to install it, as it installs for everyone on this device. If permission isn't given, nothing is changed and OpenHydra stays closed: open it again to go on with this version.";
/** The update a Windows "Restart now" went for, kept so the next start can tell whether it installed. */
export const UPDATE_TRIED = "oh_update_tried";
/** At start: the update a Windows "Restart now" went for didn't install (this is still the version
 * it started from): say so once. Returns the words said ("" when nothing). The mark is set only on
 * Windows, so this says nothing elsewhere. */
export function updateNotInstalled() {
  const t = store.get(UPDATE_TRIED, null);
  if (!t || !boot.version) return "";
  store.set(UPDATE_TRIED, null);
  if (t.from !== boot.version || !t.to) return "";   // it installed (or this is another version anyway)
  const words = `The update to version ${t.to} didn't install, so nothing was changed. Windows asks for permission to install it; without it, the update stops. It is offered again when OpenHydra next finds it.`;
  toast(words, { ms: 15000, act: "checkUpdate", actLabel: "Check now" });
  return words;
}
/** "staged", "found", "none" or "" (nothing checked). `manual`: the user asked. */
function checkUpdates(manual = false) {
  const u = updater(); if (!u?.check) return Promise.resolve("");
  if (upd.staged) return Promise.resolve("staged");   // downloaded this session; waiting for a restart
  // Automatic checks only when the backend allows them (the switch); before the settings have loaded
  // we don't know, so look again shortly. By hand only when allowed too.
  if (!manual) {
    if (!state?.settings) { setTimeout(() => checkUpdates(), 5000); return Promise.resolve(""); }
    if (!updatesAllowed().automatic) return Promise.resolve("");
  } else if (!updatesAllowed().manual) return Promise.resolve("refused");
  if (upd.flight) return upd.flight;   // one check (and one download) at a time
  upd.flight = (async () => {
    try {
      const up = await u.check();
      if (!up) return "none";
      upd.handle = up; upd.version = String(up.version || ""); upd.notes = typeof up.body === "string" ? up.body.trim() : ""; upd.error = "";
      // Quiet staging swaps the app in place on macOS and Linux; the running app and its agents
      // are untouched. On Windows the installer closes the app, so the user picks when. Only when
      // the system is known not to be Windows: an unknown one is treated as Windows.
      const canStage = !!boot.system && (boot.system.os || "").toLowerCase() !== "windows";
      if (canStage) {
        upd.downloading = upd.version || "A new version"; render();
        try { await up.downloadAndInstall(); upd.staged = true; }
        catch (e) { console.warn("update staging failed", e); }   // the restart button downloads it instead
        finally { upd.downloading = ""; }
      }
      S.update = "ready"; render();
      return "found";
    } catch (e) {
      // A release that wasn't built for this platform has no entry for it: nothing to update to yet.
      if (/found in the response `platforms` object/.test(String(e))) return "none";
      console.warn("update check", e);
      if (manual) throw e;
      return "";
    } finally { upd.flight = null; }
  })();
  return upd.flight;
}

// ── the one-time question about private models and groups (asked by the older Share screen) ──
// A private model shared before models could be limited to chosen groups is open to every group
// this computer owns, and to ones made later. Asked once: keep that, or limit to today's groups.
let upg = null, upgBusy = false, upgChecked = false, upgAuto = false;
async function upgradeRead() {
  const policy = await call("read_share_policy");
  const owned = ((await call("list_swarms")) || []).filter((s) => s.role === "owner");
  const shared = policy?.mode === "all" ? [...new Set(engines.flatMap((e) => e.models))] : [...(policy?.models || [])];
  const isPrivate = (m) => ((policy?.scopes || {})[m] || policy?.default_scope || "global") === "private";
  const bindings = new Map(Object.entries(policy?.swarms || {}));
  return { policy, owned, bindings, models: modelsToAskAbout({ shared, isPrivate, bindings, owned, asked: false }) };
}
async function upgradeCheck() {
  if (upgBusy) return;
  upgBusy = true;
  try { const r = await upgradeRead(); upg = { models: r.models, owned: r.owned }; upgChecked = true; }
  catch { upg = upg || { models: [], owned: [], failed: true }; }
  upgBusy = false;
}
on("live", (what) => {
  if (what !== "engines" || upgChecked || upgBusy || store.get(SWARM_BINDING_ASKED, false)) return;
  upgradeCheck().then(() => {
    if (!upgChecked || !upg.models.length || store.get(SWARM_BINDING_ASKED, false)) return;
    if (S.modal || S.confirm) { upgChecked = false; return; }   // something is open: ask at the next read
    S.modal = { name: "upgrade" }; upgAuto = true; render();
  });
});
// Closing the question without answering keeps things as they are, and counts as asked.
(UI.after ||= []).push(() => {
  if (upgAuto && !(S.modal && S.modal.name === "upgrade")) { upgAuto = false; store.set(SWARM_BINDING_ASKED, true); }
});

// ── start-up ──
(UI.boot ||= []).push(async () => {
  loadIdent().then(render); loadCli().then(render);
  // The version changed since the last start: say so, with the way to the release notes.
  if (boot.version) {
    const was = store.get("oh_last_version", null);
    store.set("oh_last_version", boot.version);
    if (was && was !== boot.version) toast(`Updated to version ${boot.version}`, { ms: 9000, act: "modal", arg: "whatsnew", actLabel: "What's new" });
    updateNotInstalled();
  }
  if (window.__TAURI__?.updater?.check) {
    setTimeout(() => checkUpdates(), 3000);
    setInterval(() => checkUpdates(), 60 * 60 * 1000);   // a running app stages a new release in the background
  }
});
UI.cmd.push(["dl", "Check for updates", "checkUpdate", ""], ["file", "Export logs", "exportLogs", ""], ["book", "Words used in this app", "modal", "glossary"]);

// ── pieces for things that aren't built (inert; the values are examples or the fixed behaviour) ──
const exSw = (on, label = "") => swAct(on, "noop", "", label);
const exSel = (items, cur) => html`<select class="sel auto" aria-label="Example">${items.map((l) => (l === cur ? html`<option selected>${l}</option>` : html`<option>${l}</option>`))}</select>`;
const exSeg = (items, cur) => html`<span class="seg">${items.map((l, i) => html`<button aria-selected="${i === cur ? "true" : "false"}">${l}</button>`)}</span>`;
const exInp = (ph, cls = "w-m") => html`<input class="inp ${cls}" placeholder="${ph}" aria-label="${ph}">`;
const option = (v, l, cur) => (v === cur ? html`<option value="${v}" selected>${l}</option>` : html`<option value="${v}">${l}</option>`);
const settingSw = (key, on, label) => swAct(on, "prefToggle", key, label);

// ── General ──
// ── open at sign-in: the system's own entry, read back ──
let login = null, loginAt = 0, loginBusy = false, loginErr = "", loginSetting = false;
function wantLogin() {
  if (loginBusy || loginSetting || Date.now() - loginAt < 10000) return;
  loginBusy = true;
  call("login_item_status").then((r) => { login = r || null; loginErr = ""; }, (e) => { loginErr = String(e); })
    .finally(() => { loginBusy = false; loginAt = Date.now(); render(); });
}
const SYSTEM_STARTUP = { mac: "System Settings › General › Login Items", win: "Task Manager's startup apps", linux: "your desktop's startup settings" };
function loginRow() {
  wantLogin();
  const l = login, place = S.os === "mac" ? "menu bar" : "system tray";
  const lines = [`Starts quietly in the ${place}, without its window.`];
  if (!l && loginErr) lines.push(`Couldn't read whether it is set: ${loginErr}`);
  if (l && !l.supported) lines.push(l.note || "This copy of OpenHydra can't be set to open when you sign in.");
  else if (l) {
    if (l.elsewhere) lines.push(`It is set to open another copy of OpenHydra, at ${l.elsewhere}. Turn it on to open this copy instead.`);
    if (l.disabled_by_system) lines.push(`It is switched off in ${SYSTEM_STARTUP[S.os] || SYSTEM_STARTUP.linux}. Turn it on here to switch it back on.`);
    if (l.note) lines.push(l.note);
    if (l.enabled && S.os === "mac") lines.push("It takes effect the next time you sign in.");
  }
  const ctl = !l && !loginErr ? html`<span class="sm sub"><span class="spin"></span>Reading…</span>`
    : swAct(!!l?.enabled, "loginItemSet", "", "Open OpenHydra when I sign in", !l?.supported || loginSetting);
  // The first line says what it does; the others say what is so now, and stay in view.
  return setrow("Open OpenHydra when I sign in", lines[0], ctl, "", html`${lines.slice(1).map((t) => said(t))}`);
}

// ── updates: the row and what a check by hand found ──
function updateWords(r) {
  if (r === "none") return { ok: true, text: `OpenHydra is up to date${boot.version ? ` (version ${boot.version})` : ""}.` };
  if (r === "") return { ok: false, text: "Updates can't be checked in this copy of OpenHydra." };
  if (r === "refused") return { ok: false, text: updatesAllowed().why || "Updates can't be checked now." };
  const v = upd.version ? `Version ${upd.version}` : "A new version";
  if (upd.staged) return { ok: true, text: `${v} is downloaded. Restart OpenHydra to use it.` };
  return { ok: true, text: `${v} is ready. Restart OpenHydra to download and install it.` };
}
function updateRow() {
  const a = updatesAllowed(), pub = eff().public_network !== false;
  const auto = eff().auto_update_check !== false;
  const how = S.os === "win" ? "An update is downloaded and installed when you choose to restart." : "Updates are downloaded quietly and applied when you restart.";
  const said = upd.downloading ? { ok: true, text: `${upd.downloading === "A new version" ? "A new version" : `Version ${upd.downloading}`} is downloading.` } : upd.said;
  const result = said ? html`<div class="${said.ok ? "said" : "said bad"}" role="status">${said.text}</div>` : "";
  // In a private deployment the check is a connection outside it: said in view.
  return setrow("Check for updates automatically", a.why || "Hourly while OpenHydra is open.",
    html`<span class="row tight nw"><button class="btn sm out" data-act="checkUpdate" title="${a.manual ? "" : a.why}" ${upd.checking || !a.manual ? html`disabled` : ""}>${upd.checking ? html`<span class="spin"></span>Checking…` : "Check now"}</button>${swAct(auto, "prefToggle", "auto_update_check", "Check for updates automatically")}</span>`,
    a.why ? "" : `Hourly while OpenHydra is open. ${how}`, html`${pub ? "" : warn(PRIVATE_UPDATES)}${result}`);
}

function prefGeneral() {
  const m = mod();
  const keep = eff().keep_running_on_close !== false;
  const keys = [[m + " K", "Search and actions"], [m + " N", "New chat"], [m + " ,", "Settings"], [m + " 1 … 9, 0", "Jump to a section, in the sidebar's order"], ["Enter", "Send"], ["Shift Enter", "New line"], ["Esc", "Close a dialog or menu"], ["↑ ↓", "Move in menus and lists"]];
  const keyRow = (k) => html`<div class="row nw"><span class="kbd">${k[0]}</span><span class="sub">${k[1]}</span></div>`;
  return html`<div class="panel pad">
    ${setrow("Device name", "Shown in this app and when you join a private group.", textField("device_name", "pf-device", { ph: "This device", cls: "w-m", max: 64 }), "Shown in this app, and offered as this device's name when you join a private group.")}
    ${setrow("Theme", "", segAct("theme", S.theme, "setTheme", [["system", "System"], ["light", "Light"], ["dark", "Dark"]]))}
    ${setrow("Show advanced details", "Adds technical detail across the app, such as peer ids and logs.", swAct(S.adv, "toggleAdv", "", "Advanced details"), "Adds technical detail across the app: peer ids, token counts, receipts, per-request controls, and the peers, directory and logs views. Off by default.")}
    ${setrow("Language", "The app's own text. Models answer in whatever language you write.", plannedInline(exSel(["English", "हिन्दी", "Español", "Deutsch", "日本語"], "English"), "The app is currently in English only"))}
    ${loginRow()}
    ${setrow("Keep running when I close the window", keep ? "Sharing and your tools keep working after the window closes." : "Closing the window quits OpenHydra and stops sharing.", settingSw("keep_running_on_close", keep, "Keep running when I close the window"), keep ? `Sharing and your tools keep working. Reopen from the ${S.os === "mac" ? "Dock or menu bar" : "tray"}.` : "Closing the window quits OpenHydra. Sharing stops until you open it again.")}
    ${updateRow()}
   </div>
   <div class="panel pad col"><h3>Keyboard</h3><div class="g2 sm">${keys.map(keyRow)}</div></div>`;
}

// ── Identity ──
function prefIdentity() {
  if (!ident && !identBusy && Date.now() - identAt > 5000) loadIdent().then(render);
  const row = (title, desc, v) => html`<div class="setrow"><div class="sl"><b>${title}</b><div>${desc}</div><div class="mono pfid">${v?.peer_id || (ident || !identBusy ? "—" : "Reading…")}</div><div class="xs dim mono">${v?.key_file || ""}</div></div>${v?.peer_id ? copyBtn(v.peer_id) : ""}</div>`;
  return html`<div class="panel pad col"><p class="sub">${moreLine("Your identity", "Your identity is a pair of keys on this device. No account.", "Your identity is a pair of keys on this device: one for sharing your models, one for chatting and joining groups. There is no account and nothing to sign in to.")}</p>
    ${setrow("Avatar", "Drawn from OpenHydra's logo. Only you see it.", html`<span class="row tight nw">${hydraAvatar(avatarSeed(), "lg")}<button class="btn sm out" data-act="avatarShuffle">Another one</button></span>`, "Drawn at random from OpenHydra's logo, for this app's sidebar. Only you see it; it isn't sent anywhere.")}
    ${row("Sharing identity", "The id other peers see when they use your models.", ident?.sharing)}
    ${row("Chat identity", "Used when you chat, and for private groups you join.", ident?.chat)}
    <div class="xs dim">${moreLine("Key files", "Two more key files sit beside them.", html`Two more files sit beside them: <span class="mono">gateway.key</span>, the key for the local API, and <span class="mono">desktop-control.key</span>, made the first time this app steers a rig from afar.`)}</div>
    ${setrow("Back up my identity", "Saves both keys in one file, protected by a passphrase.", plannedInline(html`<button class="btn sm out">Back up…</button><button class="btn sm gh">Restore…</button>`, "Backing up and restoring the keys is planned"), "Saves both keys in one file protected by a passphrase. Without it, a lost device means a new identity, and your reputation and group ownership start over.")}
    ${setrow("Hardware key", "A device badge signed by a Mac's secure chip. Command line only.", plannedInline(pill("Available", "ok"), "The app can't tell yet whether this device has one"), "On an Apple silicon Mac the secure chip can sign a device badge for this device. It is a badge of its own, not a trust level, and is switched on from the command line.")}
    ${setrow("Start over with a new identity", "You lose your reputation, credits and group ownership.", plannedInline(html`<button class="btn sm gh bad">Reset identity…</button>`, "Resetting the identity from the app is planned"), "You lose your reputation, your credits with each peer, and ownership of your groups.")}</div>`;
}

// ── Privacy: logos hidden with "Hide this logo" (as this app recorded them) ──
function hiddenLogosRow() {
  ensureHiddenLogos();   // the backend's list: logos hidden earlier or elsewhere are shown too
  const l = hiddenLogos();
  if (!l.length) return "";
  return html`<div class="col tight pfhidden"><b class="sm">Hidden logos</b><span class="xs dim">Two letters are shown instead of these organisations' logos.</span>${l.map((o) => html`<div class="row nw tight"><span class="grow sm">${o}</span><button class="btn sm gh" data-act="unhideLogo" data-arg="${o}">Show again</button></div>`)}</div>`;
}

// ── Network: the private deployment and experimental settings ──
const PUBLIC_OFF_WARNING = "This device is off OpenHydra's public network: it reaches only your own bootstrap servers and, if local discovery is on, peers on your local network. No OpenHydra relays or downloads. Update checks still go to dl.openhydra.co unless you turn off automatic checks (Settings › General). Public models disappear from this device's lists.";
// The chosen key and allow-list files, as the backend reads them now (network_files): never a path typed here.
let files = null, filesAt = 0, filesBusy = false, filesErr = "", fileBusy = "";
function wantFiles(force = false) {
  if (filesBusy || (!force && Date.now() - filesAt < 10000)) return;
  filesBusy = true;
  call("network_files").then((r) => { files = r || { network_key: null, allow_peers: null }; filesErr = ""; }, (e) => { filesErr = String(e); })
    .finally(() => { filesBusy = false; filesAt = Date.now(); render(); });
}
const usedOnly = (pub) => (pub ? " Kept, but not used while the public network is on." : "");
function keyLine(pub) {
  if (filesErr) return html`<div class="said bad">Couldn't read which files are chosen: ${filesErr}</div>`;
  if (!files) return html`<div class="said">Reading…</div>`;
  const k = files.network_key;
  if (!k) return html`<div class="said">No key: any peer using your bootstrap servers can connect.</div>`;
  if (k.error) return html`<div class="said bad">Can't use <span class="mono pfid">${k.path}</span>: ${k.error}. In a private deployment the local API and sharing won't start until you fix it or stop using it.</div>`;
  return html`<div class="said">Using <span class="mono pfid">${k.path}</span>${k.fingerprint ? html`, fingerprint <span class="mono">${k.fingerprint}</span>` : ""}. Peers on the same network show the same fingerprint.${usedOnly(pub)}</div>`;
}
function peersLine(pub) {
  if (filesErr || !files) return "";
  const a = files.allow_peers;
  if (!a) return html`<div class="said">No list: peers aren't limited this way.</div>`;
  if (a.error) return html`<div class="said bad">Can't use <span class="mono pfid">${a.path}</span>: ${a.error}. In a private deployment the local API and sharing won't start until you fix it or stop using it.</div>`;
  return html`<div class="said">${a.peers == null ? "A list" : plural(a.peers, "peer")} in <span class="mono pfid">${a.path}</span>.${usedOnly(pub)}</div>`;
}
function privatePanel(s, pub) {
  const k = files?.network_key, a = files?.allow_peers, fb = (w) => (fileBusy === w ? html`disabled` : "");
  return html`<div class="panel pad col pfprivate"><h3>Private deployment</h3>
    ${pub ? note("info", "info", html`<b>Applies only when the public network is off.</b>`, "", "On the public network these are kept but not used.", "prefs.private.applies-note") : note("warn", "lock", html`<b>In force now:</b> the public network is off.`)}
    <div>
    ${setrow("Network name", "Only peers with the same name and bootstrap servers count as yours.", html`<div class="col tight">${textField("network_id", "pf-netid", { ph: "for example acme-internal", cls: "w-m mono", max: 64 })}</div>`, "Only peers using the same name and the same bootstrap servers count as your network. Peers on your local network with another name are disconnected. On its own it doesn't take this device off the public network.", warn("On its own it doesn't take this device off the public network."))}
    ${fieldNote("network_id")}
    ${setrow("Network key", "Only peers holding the same key file can connect at all.",
      html`<span class="row tight nw"><button class="btn sm out" data-act="netKeyMake" ${fb("key")}>Make a key…</button><button class="btn sm gh" data-act="netKeyLoad" ${fb("key")}>Load…</button>${k ? html`<button class="btn sm gh bad" data-act="netFileClear" data-arg="network_key" ${fb("key")}>Stop using it…</button>` : ""}</span>`,
      "Only peers holding the same key file can connect at all. While a key is used, QUIC and local discovery are off and the network never contacts OpenHydra's servers. Update checks still go to dl.openhydra.co unless automatic checks are off. Every device of the deployment needs a copy of the same file; anyone who has it can join, and losing it loses access.",
      html`${warn("Anyone who has the file can join, and losing it loses access.")}${keyLine(pub)}`)}
    ${setrow("Only these peers may connect", "Every peer not in the file, except bootstrap servers, is refused.",
      html`<span class="row tight nw"><button class="btn sm out" data-act="netPeersLoad" ${fb("peers")}>Choose file…</button>${a ? html`<button class="btn sm gh bad" data-act="netFileClear" data-arg="allow_peers" ${fb("peers")}>Stop using it…</button>` : ""}</span>`,
      "A file of peer ids, one per line. Every peer not listed, except your bootstrap servers, is refused, in both directions, for sharing and for chat.", peersLine(pub))}
    ${setrow("Only peers in my groups may connect", "Only peers in your groups may connect; everyone else is refused.", settingSw("allow_swarm_peers", !!s.allow_swarm_peers, "Only peers in my groups may connect"), "Only peers in your groups may connect: members of groups you own, owners of groups you belong to, providers of cards you added, and this app's own other side (sharing and chat each connect on their own). Everyone else is refused, for sharing and for chat. On a device that only belongs to a group, other members can't connect to it: leave this off there.", warn("On a device that only belongs to a group, other members can't connect to it: leave this off there."))}
    </div></div>`;
}
function experimentalPanel(s) {
  return html`<div class="panel pad col"><h3>Experimental</h3>
    <div>
    ${setrow("Listen on", "Extra addresses for sharing, besides port 4111. One per line.", html`<textarea class="ta mono w-m" id="pf-listen" data-bind="prefDraft.listen_extra" data-key="listen_extra" data-pref rows="2" placeholder="/ip4/0.0.0.0/tcp/4200" aria-label="Listen on" autocapitalize="off" autocorrect="off" spellcheck="false" ${fieldErr.listen_extra ? html`aria-invalid="true"` : ""}>${shown("listen_extra", "pf-listen")}</textarea>`, "For sharing, in addition to port 4111. One address per line. An address on a public interface can be reached from the internet if your router lets it through.", warn("An address on a public interface can be reached from the internet if your router lets it through."))}
    ${fieldNote("listen_extra")}
    ${setrow("Ask the router to allow incoming IPv6", "Asks your router to open sharing ports to IPv6 connections from anyone.", textField("pcp_gateway", "pf-pcp", { ph: "Router address, e.g. 192.168.1.1", cls: "w-m mono", max: 45 }), "Asks your router (PCP) to open the sharing ports to incoming IPv6 connections from anyone. Leave it empty to not ask.")}
    ${fieldNote("pcp_gateway")}
    ${setrow("Connection reversal", "Dials a peer's public address directly when only a relay links you.", settingSw("connection_reversal", !!s.connection_reversal, "Connection reversal"), "Experimental. When only a relay links you to a peer that has a public address, dials that address directly.")}
    </div></div>`;
}

// ── Network: OpenHydra's relay servers, and checking the bootstrap servers ──
const PEER_RELAY_WHY = "Other peers can't find relays run by people yet, so turning this on would use your bandwidth without helping anyone.";
const RELAYS_OFF_WARNING = "Without OpenHydra's relays, a device behind a home router can only be reached directly: if your router doesn't open a port for it (UPnP), you have no reachable IPv6 address, or the other peer isn't on your local network, nobody outside can use the models you share, and invites to or renewals of your private groups from outside wait until a direct connection works. Chatting still reaches the network, but only peers that can be dialled directly can answer you (most peers at home can't): fewer models, or none, may be available. Your own relay servers, added as bootstrap servers, are still used.";
function relayRow(s, pub) {
  const on = s.openhydra_relays !== false;
  // Off: what that does now stays in view, shortened; the whole warning (also the confirmation's) is behind More.
  return setrow("OpenHydra's relay servers", !pub ? "Never used in a private deployment." : "Used only when a direct connection can't be made.",
    html`<select class="sel auto" id="pf-relays" data-change="prefRelays" aria-label="OpenHydra's relay servers" ${pub ? "" : html`disabled`}>${option("on", "Use them when needed", on ? "on" : "off")}${option("off", "Don't use", on ? "on" : "off")}</select>`,
    !pub ? "A private deployment never uses OpenHydra's relays, whatever is chosen here." : on ? "" : RELAYS_OFF_WARNING,
    pub && !on ? said("Off: people outside may not reach your models, and fewer models may answer you.", true) : "");
}
// The last check of the saved bootstrap servers (check_bootstraps): rows, or a plain reason it couldn't run.
const boots = { busy: false, rows: null, error: "" };
const BOOT_ERRORS = [
  [/took too long/i, "The check took too long and was stopped. Try again in a moment."],
  [/binary not found/i, "The check couldn't run: a program that comes with OpenHydra is missing. Reinstalling OpenHydra puts it back."],
  [/answer couldn't be read/i, "The check ran, but its answer couldn't be read."],
];
const bootsError = (e) => (BOOT_ERRORS.find(([rx]) => rx.test(String(e))) || [0, "The check couldn't run. Try again, or export the logs from Advanced to see why."])[1];
function bootRowWords(r) {
  if (r.status === "answered") return { ok: true, t: `Answered in ${(+r.ms || 0).toLocaleString("en-US")} ms` };
  if (r.status === "not_used") return { ok: true, t: "Not checked: a private deployment doesn't use it" };
  if (r.status === "unparsable") return { ok: false, t: "Not checked: this isn't an address the app can dial" };
  // The backend's reason is a few plain words now (settings-network contract); only something that
  // isn't one line of text is left out.
  const d = r.detail && r.detail.length <= 200 && !/[\n{}]/.test(r.detail) ? r.detail : "";
  return { ok: false, t: d ? `No answer: ${d.charAt(0).toLowerCase() + d.slice(1)}` : "No answer" };
}
function bootsResult() {
  if (boots.error) return html`<div class="said bad" role="status">${boots.error}</div>`;
  if (!boots.rows) return "";
  if (!boots.rows.length) return html`<div class="said" role="status">No bootstrap servers to check.</div>`;
  const good = boots.rows.filter((r) => r.status === "answered").length, tried = boots.rows.filter((r) => r.status !== "not_used").length;
  return html`<div class="col tight pfboots" role="status"><span class="sm sub">${good} of ${tried} answered.</span>${boots.rows.map((r) => { const w = bootRowWords(r); return html`<div class="row nw tight"><span class="dot ${w.ok ? (r.status === "answered" ? "live" : "") : "bad"}"></span><span class="mono xs pfid grow" title="${r.address}">${clip(r.address, 70)}</span>${r.built_in ? pill("built in") : ""}<span class="xs ${w.ok ? "sub" : "pfwarn"}">${w.t}</span></div>`; })}</div>`;
}

// ── Network ──
/** Which bootstrap servers the app starts its network side with (desktop main.rs: effective_bootstraps, public_relays_arg). */
function bootstrapWords(pub, builtin, own) {
  if (!pub) return "This is a private deployment: only the servers listed here are used (never OpenHydra's own), and peers on your local network.";
  if (builtin) return `On the public network these are added to OpenHydra's own (${plural(builtin, "address", "addresses")} built into this version).`;
  if (own) return "This version has no bootstrap server built in, so only the ones listed here are used, and peers on your local network.";
  return "This version has no bootstrap server built in and none is listed, so only peers on your local network are found: OpenHydra's public servers and relays aren't used. Add a server here to join a wider network.";
}
/** When the running network side uses bootstrap servers that the settings say it shouldn't (it started with another setup). */
function bootstrapsRunning(pub, builtin, own) {
  const n = snap?.network, ids = n?.bootstrap_ids || [];
  if (!n || !ids.length || (pub ? builtin + own : own)) return "";
  const connected = new Set((n.peers || []).map((p) => p.peer_id)), up = ids.filter((id) => connected.has(id)).length;
  const sharingOn = !!state?.provider?.status?.running;
  return note("warn", "info", html`<b>Right now this device still uses ${plural(ids.length, "bootstrap server")}</b> (${up} connected; Network, Health lists them). Restart the local API${sharingOn ? " and sharing" : ""} to apply the list above.`, restartNowBtn(), "Its network side was started with an earlier setup and keeps it until it restarts.", "prefs.network.boots-running");
}
function prefNetwork() {
  const s = eff(), pub = s.public_network !== false, n = restartNeeds(), lan = s.lan_discovery !== false;
  if (S.adv) wantFiles();
  const builtin = state?.builtin_bootstraps || 0, listed = state?.openhydra_bootstraps_listed || 0;
  const which = listed === 1 ? "One of these is an OpenHydra public bootstrap server" : `${listed} of these are OpenHydra public bootstrap servers`;
  const bootsText = shown("bootstraps", "pf-boots");
  const own = (s.bootstraps || []).filter((b) => String(b).trim()).length;
  return html`${n ? note("warn", "redo", html`<b>Restart needed.</b> ${n.text}${netAsk ? html` <b>${askWords()}</b>` : ""}`, restartNowBtn(n)) : ""}
   <div class="panel pad">
    ${setrow("Local API port", html`Where your tools reach OpenHydra on this device${tech(html`: <span class="mono">127.0.0.1:&lt;port&gt;/v1</span>`)}.`, textField("gateway_port", "pf-port", { cls: "w-s mono", max: 5, numeric: true, label: "Local API port" }), html`Where your tools reach OpenHydra on this device${tech(html`: <span class="mono">127.0.0.1:&lt;port&gt;/v1</span>`)}. Restart the local API (below) to apply a change.`)}
    ${setrow("Use OpenHydra's public network", "Off is for a private deployment: your own servers and local network only.", settingSw("public_network", pub, "Public network"),
      html`Off is for a private deployment: only your own bootstrap servers and peers on your local network, no OpenHydra relays, and no downloads from Hugging Face unless you allow them. Update checks still go to dl.openhydra.co unless automatic checks are off. A peer that is on both networks can still tell this device about public peers.${pub ? "" : html`<div class="said bad">${PUBLIC_OFF_WARNING}</div>`}`,
      html`${warn("A peer that is on both networks can still tell this device about public peers.")}${pub ? "" : said("Off now: only your own bootstrap servers and your local network are used.", true)}`)}
    ${setrow("Find peers on my local network", lan ? "Finds peers on the same Wi-Fi. They learn its peer id and addresses." : "Off: peers on the same Wi-Fi are found only through bootstrap servers.", settingSw("lan_discovery", lan, "Find peers on my local network"), lan ? "Connects at once to other OpenHydra peers on the same Wi-Fi. They learn this device's peer id and addresses." : "Off: peers on the same Wi-Fi are found only through the bootstrap servers.", lan ? "" : warn("On, they learn this device's peer id and addresses."))}
    ${setrow("Help other peers connect through this device", "Acts as a relay for people behind strict routers.", plannedInline(exSw(!!s.peer_relay, "Relay for others"), PEER_RELAY_WHY), `Acts as a temporary relay for people behind strict routers. Uses some bandwidth, never sees their chats. ${PEER_RELAY_WHY}`)}
    ${relayRow(s, pub)}
   </div>
   <div class="panel pad col"><div class="row"><h3 class="grow">Bootstrap servers</h3><button class="btn sm gh" data-act="checkBoots" title="Checks the saved list" ${boots.busy ? html`disabled` : ""}>${boots.busy ? html`<span class="spin"></span>Checking…` : "Check they answer"}</button></div>
    <span class="sm sub">${moreLine("Bootstrap servers", "The first servers this device talks to, to find the rest. One per line.", `The first servers this device talks to, to find the rest. One address per line. ${bootstrapWords(pub, builtin, own)}`)}</span>
    ${pub && !builtin && !own ? html`<span class="xs pfwarn">Only peers on your local network are found: add a server to join a wider network.</span>` : ""}
    ${bootstrapsRunning(pub, builtin, own)}
    <textarea class="ta mono" id="pf-boots" data-bind="prefDraft.bootstraps" data-key="bootstraps" data-pref rows="3" placeholder="/dns4/bootstrap-us.openhydra.co/tcp/4001/p2p/12D3KooW…" aria-label="Bootstrap servers" autocapitalize="off" autocorrect="off" spellcheck="false" ${fieldErr.bootstraps ? html`aria-invalid="true"` : ""}>${bootsText}</textarea>
    ${fieldNote("bootstraps")}
    ${bootsResult()}
    ${listed ? html`<span class="xs pfwarn">${!pub ? `${which}: a private deployment doesn't use ${listed === 1 ? "it" : "them"}.` : `${which}.`}</span>` : ""}
    <span class="xs dim">${moreLine("Adding a bootstrap server", "A wrong list can cut you off, or point you at someone else's network.", "Adding a server asks “Change network settings?” first, because a wrong list can cut you off or point you at someone else's network. Restart the local API and sharing to apply.")}</span></div>
   <div class="panel pad">${setrow("Restart the local API", "Applies network changes. Chats in progress are cut off.", html`<button class="btn sm out" data-act="restartApi" ${busy.api ? html`disabled` : ""}>${busy.api ? "Restarting…" : "Restart"}</button>`, "Applies the port, the bootstrap servers and the checks under Trust and safety. Chats in progress are cut off.")}</div>
   ${tech(html`${privatePanel(s, pub)}${experimentalPanel(s)}`)}`;
}

// ── Sharing and engine ──
function prefSharing() {
  const s = eff(), kind = engineKind(s), auto = kind === "auto";
  const found = engines.map((e) => `${e.label} ${e.url}`).join(" · ");
  const address = auto
    ? html`<input class="inp w-m mono" id="pf-engaddr" disabled value="${found || "detected automatically"}" aria-label="Engine address">`
    : textField("engine_endpoint", "pf-engaddr", { cls: "w-m mono", ph: ENGINE_ENDPOINTS[kind] || "http://127.0.0.1:…", label: "Engine address" });
  return html`<div class="panel pad">
    ${setrow("Engine", html`Which app OpenHydra shares models from. Set them up under <button class="lnk" data-act="go" data-arg="engines">Engines</button>.`,
      html`<select class="sel auto" id="pf-engine" data-change="prefEngine" aria-label="Engine">${ENGINES.map(([v, l]) => option(v, l, kind))}</select>`,
      html`Which app OpenHydra shares models from. The built-in Mac engine is not offered here yet. Install and start engines under <button class="lnk" data-act="go" data-arg="engines">Engines</button>.`)}
    ${setrow("Engine address", auto ? (found ? "Found automatically, for every running engine." : "Found automatically. No engine is running now.") : "Change it only if your engine runs on another port or device.", address,
      auto ? (found ? "Found automatically; every running engine is shared from its own address." : "") : "Leave it as is unless your engine runs on another port or device. A new address asks “Change network settings?” first.")}
    ${setrow("Start the engine if it is not running", "Starts Ollama or LM Studio when sharing starts and no engine is answering.", settingSw("engine_autostart", !!s.engine_autostart, "Autostart"), "Ollama and LM Studio can be started for you. Applies the next time sharing starts.")}
    ${setrow("Resume sharing when OpenHydra opens", "If you were sharing when you last quit, sharing starts again by itself.", settingSw("resume_on_launch", s.resume_on_launch !== false, "Resume"))}
    ${setrow("Allow authenticity checks", "Lets others test that your engine runs the model it claims.", settingSw("authenticity_checks", !!s.authenticity_checks, "Checks"), "Lets other people's apps test that your engine runs the model it claims, by scoring short test texts (at most 2 at once). Passing raises your trust level. Applies the next time you start sharing.")}
    ${tech(html`${setrow("Tell the network I'm here every", "How often it re-announces what it shares: 30 to 140 seconds.", html`<span class="row tight nw">${textField("reannounce_secs", "pf-reannounce", { cls: "w-s mono", max: 3, numeric: true, label: "How often to tell the network I'm here, in seconds" })}<span class="sm sub">seconds</span></span>`, "How often this device re-announces what it shares, in seconds: 30 to 140. The usual is 120.")}${fieldNote("reannounce_secs")}`)}
    ${setrow("Restart sharing", "Applies engine changes. Requests in progress are cut off.", html`<button class="btn sm out" data-act="restartSharing" ${busy.share ? html`disabled` : ""}>${busy.share ? "Restarting…" : "Restart"}</button>`, "Applies engine and authenticity-check changes. Requests in progress are cut off.")}
    ${setrow("Reset sharing choices", "Forgets which models you share and with whom.", html`<button class="btn sm gh bad" data-act="resetShare">Reset…</button>`, "Forgets which models you share and with whom. Nothing is deleted from the engine.")}
   </div>${note("", "share", html`Limits, schedule, staying awake and what requests to accept are under <b>Share models</b>.`, html`<button class="btn sm out" data-act="go" data-arg="share|shareTab=limits">Open limits</button>`)}`;
}

// ── Trust and safety ──
// The computers blocked here: the same list, and the same Unblock, as Network › Peers.
const blockShort = (p) => (p && p.length > 14 ? `${p.slice(0, 4)}…${p.slice(-6)}` : p || "—");
function blockedRow() {
  const list = blockedPeers();
  const rows = list.length ? html`<div class="col tight" style="margin-top:6px">${list.map((id) => html`<div class="row nw"><span class="mono grow" title="${id}">${blockShort(id)}</span><button class="btn sm out" data-act="peerUnblock" data-arg="${id}">Unblock</button></div>`)}</div>` : "";
  return setrow("Blocked peers", "Never used for your questions, and never answered.", list.length ? html`<span class="sm sub">${plural(list.length, "peer")}</span>` : html`<span class="sm sub">None</span>`, "They are never used for your questions and your device won't answer them. Block one from an answer's details in Chat, or from its row on Network › Peers (with advanced details on).", rows);
}
function prefTrust() {
  const s = eff(), floor = s.min_authenticity || "off", tok = tokenizerDownloadsOn(s);
  // A saved "A2" (offered by an unreleased build) is used as "Trusted": this app can't run the model checks it needs.
  const cur = floor === "A2" ? "A1" : floor;
  const axes = [["Authenticity", "Is it the model it claims?", ["Their word", "Reputation", "Model checked", "Hardware proof"]], ["Privacy", "Who can read my question?", ["The provider can", "Attested app", "Owner can't read"]], ["Payment", "Is the bill honest?", ["Credits only", "Receipts checked", "Settled on chain"]]];
  return html`<div class="panel pad">
    ${setrow("Only use trusted peers", "Skips peers with no track record with you. Fewer models at first.",
      html`<select class="sel auto" id="pf-floor" data-change="prefFloor" aria-label="Only use trusted peers">${option("off", "Off", cur)}${option("A1", "Trusted or better", cur)}${hidePlanned() ? "" : html`<option disabled>Verified model or better (later)</option>`}</select>`,
      "Skips peers your app has no track record with. Fewer models will be available at first; if no peer qualifies, a request fails and says so. Applies the next time the local API starts.")}
    ${floor === "A2" ? note("warn", "info", "“Trusted” is used in place of “Verified model” for now.", "", "“Verified model” needs model checks this app can't run for every model yet. Until it can, “Trusted” is used instead.", "prefs.trust.a2-note") : ""}
    ${tech(setrow("When a peer is below that level", "Currently always refused. “Use it, and tell me” is command-line only.", plannedInline(exSeg(["Refuse", "Use it, and tell me"], 0), "Command-line only")))}
    ${setrow("Check providers with my own requests", "Sometimes sends one of your questions to a second peer to compare.", settingSw("audit_replay", !!s.audit_replay, "Check providers with my own requests"), html`Now and then your app sends one of your questions to a second peer and compares the answers. <b>That second peer sees the question too.</b> Off uses made-up test questions instead. Only questions sent with temperature 0 to public models are used, never a private group's. Applies the next time the local API starts.`, warn(html`<b>That second peer sees the question too.</b>`))}
    ${setrow("Check billed token counts", "Recounts what a provider charges for, and corrects it.", settingSw("tokdl", tok, "Check billed token counts"), "Recounts what a provider charges for, and corrects it. The switch decides whether a model's word-list may be fetched from Hugging Face the first time, which tells Hugging Face that you use that model; off, only word-lists already here are used. In a private deployment it starts off. Applies the next time the local API starts.", warn("On, a model's word-list may be fetched from Hugging Face, which tells it you use that model."))}
    ${setrow("Ask peers to prove their hardware", "Shows a device badge beside peers that answer. Command line only.", plannedInline(exSw(false, "Hardware proof"), "Command-line only"), "Shows a device badge beside peers that answer. It is for your information: it changes neither which peer is chosen nor its trust level. Command-line only.")}
   </div>
   ${planned(html`<div class="panel pad col"><h3>How much is proven about an answer</h3><span class="sm sub">Three separate questions. Set the least you will accept for each; replies show what was reached.</span>
    ${axes.map((r) => html`<div class="setrow"><div class="sl"><b>${r[0]}</b><div>${r[1]}</div></div>${exSeg(r[2], 0)}</div>`)}
    <span class="xs dim">“Owner can't read” protects against the peer's owner and outsiders, not against a tampered build of the app. There is no hardware proof for image, audio or video models.</span></div>`, "Choosing a level for each isn't built yet")}
   <div class="panel pad">
    ${setrow("Show uncensored models", "They are listed by name and marked.", plannedInline(exSw(false, "Uncensored"), "Hiding and marking uncensored models is planned"))}
    ${blockedRow()}
    ${setrow("Acceptable use policy", "What the network may and may not be used for.", plannedInline(html`<button class="btn sm out">Read it ${ic("ext", "sm")}</button>`, "The policy page isn't published yet"))}</div>`;
}

// ── Privacy and data ──
// Each row of "What leaves this computer": [what, goes to, one short line, the whole of why (behind
// More; "" when the line is all of it), its control, what stays in view under the line].
/** Payment channels (owner, 11 Dec 2026): listed in both modes, active only while they are on, with the
 * host of the endpoint the user configured. Their switch lives in Wallet › Payment channels. */
function channelsRow(pub) {
  const c = channelSettingsNow() || {}, on = !!c.enabled;
  const why = on
    ? "To pay for priced answers and be paid for yours: the app, the local API and sharing read the Solana network and send channel transactions through this address. It learns this device's wallet address and its channels, never your questions." + (pub ? "" : " This connection goes outside your private deployment.")
    : "Only while payment channels are on (Wallet › Payment channels). Off now: nothing is sent.";
  return ["Payment channels", rpcHost(c.rpc || "https://api.devnet.solana.com"), on ? "It learns your wallet address and channels, never your questions." : "Only while payment channels are on. Off now: nothing is sent.", why, html`<span class="row tight nw">${on ? pill("On", "ok") : pill("Off")}<button class="btn sm gh" data-act="modal" data-arg="chset">Settings</button></span>`, on && !pub ? warn("This connection goes outside your private deployment.") : ""];
}
/** What Create keeps on this computer, in words: "3 results, 4.2 MB". */
function keptWords() {
  const k = keptNow();
  if (k.state === "failed") return "Couldn't read what is kept.";
  if (k.state !== "ok") return "Reading…";
  if (!k.n) return "Nothing is kept now.";
  const b = k.bytes, size = b >= 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`;
  return `${plural(k.n, "result")}, ${size}.`;
}
const KEEP_FULL = "Pictures, sound and clips you make in Create are kept in OpenHydra's own folder on this device, so they are still there after you quit. Nothing is sent anywhere. Off: nothing new is kept, and what is there stays until you delete it, one at a time in Create or all at once here. One result can be up to 48 MiB; all together up to 2 GB and 5,000 results.";
function prefPrivacy() {
  const s = eff(), pub = s.public_network !== false, tok = tokenizerDownloadsOn(s), keepOn = s.keep_created !== false;
  if (!keptNow().state) loadKept();
  const always = pill("Always");
  const rows = [
    ["Your questions", "The peer that answers", "So it can answer. It can read them.", "", always],
    ["Your network address and peer id", "Peers you connect to", "Bootstrap servers, relays and the peers you talk to see them.", "Needed to connect at all: bootstrap servers, relays and the peers you talk to see them. Over IPv6 the address can belong to this device alone rather than to your whole household, so the app announces only the temporary IPv6 address your system changes from time to time.", always],
    ["Model word-lists (tokenizers)", "huggingface.co", "To recount bills. It learns which models you use, never your questions.", "To recount what providers bill. It learns which models you use, never your questions.", swAct(tok, "prefToggle", "tokdl", "Model word-lists (tokenizers)")],
    ["Signed lists: OpenHydra's own servers, and model word-lists", "dl.openhydra.co", "A few times a day, never in a private deployment.", "So a new user has somewhere to start, and bills can be recounted. Fetched a few times a day, never in a private deployment.", plannedInline(exSw(pub, "Signed lists"), "Currently follows the public network switch")],
    // Owner, 11 Dec 2026: update checks run in a private deployment too, and this row says so (in view).
    ["Update checks", "dl.openhydra.co", "Hourly when automatic checks are on, and when you press Check now.", "To see if a new version exists: hourly when automatic checks are on (Settings › General), and when you press Check now." + (pub ? "" : " In a private deployment too: this is a connection outside it, to dl.openhydra.co. Turn off automatic checks to stop it; Check now then asks only when you press it."), swAct(s.auto_update_check !== false, "prefToggle", "auto_update_check", "Automatic update checks"), pub ? "" : warn("In a private deployment too: a connection outside it.")],
    ["Model logos", "huggingface.co, cdn-avatars.huggingface.co", pub ? "To show who made a model. Hugging Face learns whose models you see." : "Never fetched in a private deployment.", pub ? "To show who made or packaged a model. Logos come from Hugging Face: for models on this device, from the repository they were downloaded from; for models on other peers and on cards, from the source those peers state; in Models › Discover, from the organisation each listed repository is under. For those two, only organisations with at least 1,000 followers (Hugging Face is asked once for that number). huggingface.co learns which organisations' models you see, never your questions or your files. The coding tools' logos come with the app and contact nothing." : "To show which company made a model. Never fetched in a private deployment; logos already on this device are still shown. The coding tools' logos come with the app and contact nothing.", swAct(s.model_logos !== false, "prefToggle", "model_logos", "Model logos")],
    // "Matches the published file" (contract weights-match 5): on by default; never in a private deployment.
    ["Model file check", "huggingface.co, registry.ollama.ai", pub ? "Sends a model's public name, which tells them this device has it." : "Never in a private deployment.", pub ? "To see whether a model's file on this device is the one its publisher put out. Only the model's public name is sent, for example qwen2.5:0.5b, which tells them this device has that model. Done by itself for models you share with everyone; for any other model, only when you press Check now. Never your files or your questions." : "", swAct(pub && s.weights_lookup !== false, "prefToggle", "weights_lookup", "Check model files against where they were published", !pub)],
    // Pirate Face (contract pirateface §6): only on a click, never in a private deployment. No switch.
    ["Pirate Face lookups", "pirateface.co", pub ? "Only on a click. pirateface.co learns this device has those files." : "Never in a private deployment.", pub ? "Only when you press Look it up on Pirate Face or Check with Pirate Face in a model's details: the SHA-256 fingerprints of that model's files and, for a lookup, the names of the repositories Pirate Face lists them under. pirateface.co learns that this device has those files. Never your questions, your name or the files themselves. The seed and download commands the app shows contact nothing until you run them yourself." : "", pub ? pill("On a click") : pill("Off")],
    // Models › Discover (contract discover-contract §8; the popular list, 18 Dec 2026): the same switches as on the tab.
    ["Finding models on Hugging Face", "huggingface.co", pub ? "Opening Discover asks for popular models; a search sends your words." : "Never in a private deployment.", pub ? "When you open Models › Discover with nothing typed: a request for Hugging Face's most downloaded models, with no search words, and then the names of those models, to read their sizes; it sees your IP address. When you search there: your search words, and then the names of the models found, to read how large they are. When you choose a file you downloaded there (also with this off): the model's name, to compare the file's fingerprint with the published one. Never the file, your questions or your name." : "", swAct(pub && s.discover_hf !== false, "prefToggle", "discover_hf", "Search Hugging Face in Discover", !pub)],
    ["Finding models on Pirate Face", "pirateface.co", pub ? "Your search words, and a model's name when you check or open it." : "Never in a private deployment.", pub ? "When you search in Models › Discover: your search words. When you press Check, open a model, or open or copy its torrent link there: that model's name. Never your questions or your name. A torrent app you open a model in connects by itself to Pirate Face and to the people sharing the model, who see your IP address." : "", swAct(pub && s.discover_pf !== false, "prefToggle", "discover_pf", "Search Pirate Face in Discover", !pub)],
    ["Downloading models here", "huggingface.co, pirateface.co, the people sharing the model, BitTorrent's public network (DHT)", pub ? "Only when you press Download. In the swarm, others see your IP address." : "Never in a private deployment.", pub ? "Only when you press Download in Models › Discover: the model's name and the files wanted go to Hugging Face. When the tool takes the version from Pirate Face's swarm (one in several files that Pirate Face has, with “Share pieces while it downloads” on), it also joins BitTorrent's public network (DHT) to find the people sharing it: pirateface.co, those people and peers on the DHT can see your IP address and which model it is, you send pieces, and the tool asks your router to open a port for it (NAT-PMP; it can't be switched off). Otherwise only Hugging Face is asked, and no DHT is used. Your Pirate Face key and Hugging Face account are never used. Setting the tool up, once, fetches it from github.com and release-assets.githubusercontent.com (GitHub's download host), releases.astral.sh, pypi.org and files.pythonhosted.org." : "", pub ? pill("On a click") : pill("Off")],
    channelsRow(pub),
    ["City-level locations", "download.db-ip.com", pub ? "A 59 MB list of where addresses are, fetched monthly. None is sent." : "Never fetched in a private deployment: countries only.", pub ? "So the Network screen can say which city a connected peer is in. A list of where addresses are (about 59 MB) is fetched after install and once a month, and looked up on this device: no address is sent. Off: countries only." : "So the Network screen can say which city a connected peer is in. Never fetched in a private deployment: countries only, from a list inside the app.", swAct(s.city_locations !== false, "prefToggle", "city_locations", "City-level locations")],
    // Planned as a whole (nothing is sent for them): left out of a build without Planned parts.
    ...(hidePlanned() ? [] : [
    ["My city on the network map", "status.openhydra.co", "City only, never your address or chats. Not sent yet.", "", plannedInline(exSw(false, "City on the map"), "The network map is planned")],
    ["Anonymous usage counts", "OpenHydra", "Off. Nothing is collected.", "", plannedInline(exSw(false, "Usage counts"), "Nothing is collected")]]),
  ];
  return html`<div class="panel pad col"><h3>What leaves this device</h3><div class="tw"><table><thead><tr><th>What</th><th>Goes to</th><th>Why</th><th></th></tr></thead><tbody>
    ${rows.map((r) => html`<tr><td><b style="font-weight:500">${r[0]}</b></td><td class="mono sm">${r[1]}</td><td class="sm sub">${r[3] ? moreLine(r[0], r[2], r[3]) : r[2]}${r[5] || ""}</td><td class="act">${r[4]}</td></tr>`)}</tbody></table></div>
    ${hiddenLogosRow()}
    ${moreNote("prefs.privacy.table-note", "OpenHydra has no servers that see chats, no account and no advertising. While you share, the answers your device writes go to the people who asked.", { name: "what leaves this device" })}</div>
   <div class="panel pad">${setrow("Keep what I make in Create", "Kept only on this device. Nothing is sent anywhere.", html`<span class="row tight nw"><button class="btn sm gh bad" data-act="createClearAll" ${keptNow().n ? "" : html`disabled`}>Delete all…</button>${settingSw("keep_created", keepOn, "Keep what I make in Create")}</span>`, KEEP_FULL, html`<div class="said" role="status">${keptWords()}</div>`)}
    ${setrow("Chat history", "Kept only on this device.", plannedInline(html`<button class="btn sm out">Export all</button><button class="btn sm gh bad">Delete all…</button>`, "Exporting or deleting every chat at once is planned; delete a chat from its menu in the sidebar"))}
    ${setrow("Keep chats for", "", plannedInline(exSel(["Until I delete them", "90 days", "30 days"], "Until I delete them"), "Chats are kept until you delete them"))}
    ${setrow("Remove my data", "Deletes chats, keys, cards, group passes and settings from this device.", plannedInline(html`<button class="btn sm gh bad">Remove…</button>`, "Removing everything from the app is planned"))}</div>`;
}

// ── Notifications (not built) ──
function prefNotify() {
  const rows = [["A card I made is about to expire", "10 days and 2 days before.", true], ["Someone's place in my group is about to expire", "", true], ["Someone asks to join my group", "", true], ["My device answers its first question", "", true], ["A weekly note of what my device shared", "", true], ["My balance is low", "", true], ["An update is ready", "", true], ["My schedule turns sharing on or off", "", false], ["Sharing pauses because memory is nearly full", "", true], ["A model that fits my device is in demand", "", false]];
  return plannedScreen(html`<div class="panel pad"><h3 style="margin-bottom:4px">Tell me when…</h3>
    ${rows.map((r) => setrow(r[0], r[1], exSw(r[2], r[0])))}</div>
   <div class="panel pad">${setrow("Show them as", "", exSeg(["System and in-app", "In-app only", "None"], 0))}${setrow("Quiet hours", "No system notifications between these times.", html`<span class="row tight nw">${exSel(["22:00", "23:00", "00:00"], "22:00")}<span class="sub">to</span>${exSel(["07:00", "08:00", "09:00"], "08:00")}${exSw(false, "Quiet hours")}</span>`)}
    ${setrow("Try one", "", html`<button class="btn sm out">Show an example</button>`)}</div>`, "OpenHydra doesn't send notifications yet. The choices shown are examples.");
}

// ── Advanced ──
function prefAdvanced() {
  const s = eff();
  return html`<div class="panel pad">
    ${setrow("Detailed logs", "For troubleshooting. Never includes the text of your chats.", settingSw("verbose_logs", !!s.verbose_logs, "Detailed logs"), "For troubleshooting. Never includes the text of your chats. Restart the local API and sharing to apply.")}
    ${setrow("Send logs to the developers", "Saves recent logs to a file for you to send.", html`<button class="btn sm out" data-act="exportLogs" ${busy.logs ? html`disabled` : ""} title="${LOGS_HOLD}">Export logs</button>`, "Saves recent logs to a file in a place you choose, for you to send.", warn(LOGS_HOLD))}
    ${setrow("Model that Best available prefers", "Leave empty to let it choose. Set through an environment variable.", plannedInline(exInp("for example qwen3:8b", "w-m mono"), "Set with the OPENHYDRA_AUTO_MODEL environment variable"))}
    ${setrow("Give up on a provider after", "Each step currently gets 30 seconds. Set by an environment variable only.", plannedInline(exSel(["Automatic", "45 seconds", "90 seconds", "3 minutes"], "Automatic"), "An environment variable only"), "There is currently no single wait: each step gets 30 seconds, and a reply that stops arriving for 2 minutes is dropped; then the next peer is tried. A fixed wait is an environment variable only, for replies that are not streamed.")}
    ${setrow("Answer /model and /models inside connected tools", "Handled on this device at no cost. Currently always on.", plannedInline(exSw(true, "Slash commands"), "Currently always on"), "Handled on this device at no cost, along with /help. Currently always on.")}
    ${tech(html`${setrow("Status API", "Read-only addresses the app polls. Other programs can't read them.", html`<span class="mono sm">127.0.0.1:9464 · 9465</span> ${copyIc("http://127.0.0.1:9465/status")}`, "Read-only addresses the app itself polls: sharing on 9464, chat on 9465. Each needs a token made fresh at every launch, so other programs can't read them.")}${setrow("Model-check reference sets", "Used to check that a provider runs the model it claims.", plannedInline(html`<button class="btn sm out">Set up…</button>`, "Command-line only"), "Files or a registry address used to check that a provider runs the model it claims.")}`)}
    ${setrow("Set up again", "Runs the first-time steps: engine, model, tools.", plannedInline(html`<button class="btn sm out">Run setup</button>`, "The first-time setup isn't built yet"))}
   </div>`;
}

// ── Help and about ──
function osLabel() {
  const s = boot.system; if (!s) return "";
  const os = String(s.os || "").toLowerCase(), arch = String(s.arch || "");
  const arm = /aarch64|arm64/i.test(arch), x64 = /x86_64|amd64/i.test(arch);
  const name = os === "macos" ? "macOS" : os === "windows" ? "Windows" : os === "linux" ? "Linux" : String(s.os || "");
  const chip = os === "macos" ? (arm ? "Apple silicon" : x64 ? "Intel" : arch) : arm ? "ARM64" : x64 ? "x64" : arch;
  return [name, chip].filter(Boolean).join(", ");
}
function prefAbout() {
  if (!cliBusy && Date.now() - cliAt > 10000) loadCli().then(render);
  const mi = (icon, label, sub, act, arg) => html`<button class="mi" data-act="${act}" data-arg="${arg}">${ic(icon)}<span class="col tight" style="gap:0"><b style="font-weight:500">${label}</b>${sub ? html`<span class="xs dim">${sub}</span>` : ""}</span></button>`;
  const cliLine = !cli ? "" : cli.error ? "Couldn't check whether it is installed." : cli.on_path ? html`<span class="mono">${cli.resolved || "openhydra"}</span>` : cli.managed_broken ? "Installed but broken. Repair it under Connect tools." : "Not installed.";
  return html`<div class="panel pad row wide"><img src="/logo-mark.png" width="52" height="52" alt=""><div class="grow"><div style="font-family:var(--display);font-size:20px;font-weight:650">OpenHydra</div><div class="sub">${[boot.version ? "Version " + boot.version : "Version unknown", "Apache-2.0 licence", osLabel()].filter(Boolean).join(" · ")}</div></div><button class="btn sm out" data-act="modal" data-arg="whatsnew">What's new</button><button class="btn sm out" data-act="checkUpdate" title="${updatesAllowed().manual ? "" : updatesAllowed().why}" ${upd.checking || !updatesAllowed().manual ? html`disabled` : ""}>${upd.checking ? html`<span class="spin"></span>Checking…` : "Check for updates"}</button></div>
   <div class="g2"><div class="panel pad col"><h3>Help</h3>
     ${mi("book", "Take the tour", "Five short tips.", "startTour", "")}${mi("redo", "Show suggestions again", "The tips under answers that you put away come back.", "nudgesAgain", "")}${mi("info", "How OpenHydra works", "", "modal", "howitworks")}${mi("book", "Words used in this app", "Share, card, private group, credits, local API.", "modal", "glossary")}${mi("ext", "Read the docs", "The README on GitHub, in your browser.", "prefLink", "docs")}</div>
    <div class="panel pad col"><h3>Get in touch</h3>
     ${plannedInline(html`<button class="mi">${ic("chat")}<b style="font-weight:500">Send feedback…</b></button>`, "An in-app feedback form is planned")}
     ${mi("book", "Known issues", "", "openLink", "known")}${mi("users", "Ask on Discord", "", "openLink", "discord")}</div></div>
   <div class="panel pad row wide"><span style="width:38px;height:38px;border-radius:10px;display:flex;align-items:center;justify-content:center;background:var(--brand-soft);color:var(--brand-text)">${ic("heart")}</span><div class="grow"><b>Sponsor OpenHydra</b><div class="sm sub">${moreLine("prefs.about.sponsor", SPONSOR_LINE, SPONSOR_MORE, "sponsoring OpenHydra")}</div></div><button class="btn sm pri" data-act="openLink" data-arg="sponsor">${ic("heart")}Sponsor on GitHub</button></div>
   <div class="panel pad col pfcontrib"><h3>Contribute to OpenHydra</h3><span class="sm sub">Other ways to help, besides money.</span>
    <div class="pfgrid">${CONTRIBUTE.map(([icon, label, sub, act, arg]) => mi(icon, label, sub, act, arg))}${planned(mi("globe", "Translate the app", "Into your own language.", "noop", ""), "The app's text isn't ready for translators yet.")}</div></div>
   <div class="panel pad">${setrow("Command-line tool", cliLine, html`<button class="btn sm out" data-act="go" data-arg="connect|connectTab=more">Manage</button>`)}${setrow("Open-source licences", "The projects OpenHydra is built on.", plannedInline(html`<button class="btn sm gh">View</button>`, "A list of licences in the app is planned"))}</div>`;
}

// ── Help and about: sponsoring, and other ways to contribute ──
// The panel shows the first sentence; the second is behind More.
const SPONSOR_LINE = "OpenHydra is free and open source, built and maintained by Sam Terence Roberts.";
const SPONSOR_MORE = "Sponsoring on GitHub pays for the servers that introduce peers to each other, and for the work.";
export const SPONSOR_WORDS = `${SPONSOR_LINE} ${SPONSOR_MORE}`;
// [icon, label, what clicking does, action, argument]: only ways that exist today.
export const CONTRIBUTE = [
  ["bug", "Report a problem", "Opens a form on GitHub with your version filled in.", "openLink", "report"],
  ["chat", "Suggest an idea or ask a question", "Opens GitHub Discussions in your browser.", "prefLink", "discussions"],
  ["code", "Fix or build something", "Opens the guide for contributors on GitHub.", "prefLink", "contributing"],
  ["share", "Share a model", "Running a model for others helps too. Opens Share models.", "go", "share"],
];

// ── the screen ──
// [tab, icon, title, what is on it (for the search box); a name ending in * shows only with advanced details]
const TABS_ALL = [
  ["general", "gear", "General", ["Device name", "Theme", "Show advanced details", "Language", "Open OpenHydra when I sign in", "Keep running when I close the window", "Check for updates automatically", "Keyboard shortcuts"]],
  ["identity", "key", "Identity", ["Avatar", "Sharing identity", "Chat identity", "Peer id", "Back up my identity", "Hardware key", "Start over with a new identity"]],
  ["network", "globe", "Network", ["Local API port", "Use OpenHydra's public network", "Find peers on my local network", "Help other peers connect through this device", "OpenHydra's relay servers", "Bootstrap servers", "Restart the local API", "Private deployment*", "Network name*", "Network key*", "Only these peers may connect*", "Only peers in my groups may connect*", "Experimental*", "Listen on*", "Ask the router to allow incoming IPv6*", "Connection reversal*"]],
  ["sharing", "share", "Sharing and engine", ["Engine", "Engine address", "Start the engine if it is not running", "Resume sharing when OpenHydra opens", "Allow authenticity checks", "Tell the network I'm here every*", "Restart sharing", "Reset sharing choices"]],
  ["trust", "shield", "Trust and safety", ["Only use trusted peers", "Check providers with my own requests", "Check billed token counts", "Ask peers to prove their hardware", "How much is proven about an answer", "Show uncensored models", "Blocked peers", "Acceptable use policy"]],
  ["privacy", "lock", "Privacy and data", ["What leaves this device", "Model word-lists (tokenizers)", "Update checks", "Finding models on Hugging Face", "Keep what I make in Create", "Chat history", "Keep chats for", "Remove my data"]],
  ["notify", "bell", "Notifications", ["Tell me when…", "Show them as", "Quiet hours"]],
  ["advanced", "code", "Advanced", ["Detailed logs", "Send logs to the developers", "Export logs", "Model that Best available prefers", "Give up on a provider after", "Answer /model and /models inside connected tools", "Status API*", "Model-check reference sets*", "Set up again"]],
  ["about", "help", "Help and about", ["Version", "What's new", "Check for updates", "Take the tour", "Show suggestions again", "How OpenHydra works", "Words used in this app", "Read the docs", "Known issues", "Ask on Discord", "Sponsor OpenHydra", "Contribute to OpenHydra", "Report a problem", "Suggest an idea or ask a question", "Fix or build something", "Translate the app", "Command-line tool", "Open-source licences"]],
];
// What a build without Planned parts leaves out of the list above: the Notifications section, and the
// rows that are planned as a whole (their row is left out of the section too).
const PLANNED_SETTINGS = new Set(["Language", "Back up my identity", "Hardware key", "Start over with a new identity", "Help other peers connect through this device", "Ask peers to prove their hardware", "How much is proven about an answer", "Show uncensored models", "Acceptable use policy", "Chat history", "Keep chats for", "Remove my data", "Model that Best available prefers", "Give up on a provider after", "Answer /model and /models inside connected tools", "Set up again", "Translate the app", "Open-source licences"]);
const PLANNED_SECTIONS = new Set(["notify"]);
let tabsLive = null;
/** The sections, and what each holds for the search box, as this build shows them. */
const TABS = () => (!hidePlanned() ? TABS_ALL : (tabsLive ||= TABS_ALL.filter((x) => !PLANNED_SECTIONS.has(x[0])).map((x) => [x[0], x[1], x[2], x[3].filter((n) => !PLANNED_SETTINGS.has(n.replace(/\*$/, "")))])));
const DRAW = { general: prefGeneral, identity: prefIdentity, network: prefNetwork, sharing: prefSharing, trust: prefTrust, privacy: prefPrivacy, notify: prefNotify, advanced: prefAdvanced, about: prefAbout };
const tabNow = () => (DRAW[S.prefTab] && !(hidePlanned() && PLANNED_SECTIONS.has(S.prefTab)) ? S.prefTab : "general");

// Settings opens as a dialog over the screen you are on (go("prefs") opens it; see core.js). It
// keeps its two columns: the sections on the left, the chosen one on the right.
UI.settingsSheet = () => {
  drawing = true; queueMicrotask(() => { drawing = false; });
  // What was typed in a field that no longer has the focus is done with (saved or dropped).
  const fk = document.activeElement?.dataset?.key;
  for (const k of Object.keys(S.prefDraft)) if (k !== fk && !fieldErr[k]) delete S.prefDraft[k];
  const t = tabNow(), q = (S.prefq || "").trim().toLowerCase();
  const hits = (x) => (q ? x[3].filter((n) => S.adv || !n.endsWith("*")).map((n) => n.replace(/\*$/, "")).filter((n) => n.toLowerCase().includes(q)) : []);
  const list = TABS().map((x) => [x, hits(x)]).filter(([x, h]) => !q || h.length || x[2].toLowerCase().includes(q));
  return html`<div class="scrim" data-ek="scrim-settings" data-act="closeSettings"><div class="sheet settings" data-ek="settings" role="dialog" aria-label="Settings">
    <header><h2>Settings</h2><span class="grow"></span><button class="ib" data-act="closeSettings" title="Close">${ic("x")}</button></header>
    <div class="setgrid"><div class="col tight setnav" data-scroll="settings-nav"><div class="srch" style="margin-bottom:8px">${ic("search", "sm")}<input class="inp" id="prefq" data-bind="prefq" data-filter value="${S.prefq || ""}" placeholder="Find a setting" aria-label="Find a setting" autocomplete="off" spellcheck="false"></div>
     ${list.map(([x, h]) => html`<button class="nv" data-act="set" data-arg="${"prefTab=" + x[0]}" ${t === x[0] ? html`aria-current="page"` : ""}>${ic(x[1])}<span class="t">${x[2]}</span></button>${h.slice(0, 5).map((n) => html`<button class="nv prefhit" data-act="set" data-arg="${"prefTab=" + x[0]}" title="${n}"><span class="t">${n}</span></button>`)}`)}
     ${q && !list.length ? html`<div class="dim sm prefnone">No setting matches “${S.prefq}”.</div>` : ""}</div>
    <div class="pg narrow setbody" data-scroll="${"settings-" + t}"><div class="ph"><div><h2>${TABS().find((x) => x[0] === t)[2]}</h2><p class="sm">Changes save as you make them.</p></div></div>${settingsReady(t) ? html`${unreadableNote()}${DRAW[t]()}` : loadingSettings()}</div></div></div></div>`;
};

// Before the first real state arrives the saved settings aren't known: nothing is drawn from defaults
// (and nothing could save defaults over them). About and Identity don't show settings.
const settingsReady = (t) => !!state?.settings || t === "about" || t === "identity";
const loadingSettings = () => html`<div class="panel pad row tight pfloading" role="status"><span class="spin"></span><span class="sub">Loading your settings…</span></div>`;

// ── dialogs ──
UI.modals.update = () => {
  if (!upd.handle && S.update !== "ready") {
    const a = updatesAllowed();
    return { t: "No update is waiting", b: html`<p class="sub">${boot.version ? `You're on version ${boot.version}. ` : ""}${a.why || "OpenHydra looks for a new version every hour, and when you ask."}</p>${upd.said ? html`<p class="${upd.said.ok ? "sm said" : "sm said bad"}" role="status">${upd.said.text}</p>` : ""}`,
      f: html`<button class="btn sm gh" data-act="close">Close</button><span class="grow"></span><button class="btn sm pri" data-act="checkUpdate" ${upd.checking || !a.manual ? html`disabled` : ""}>${upd.checking ? "Checking…" : "Check now"}</button>` };
  }
  const sh = sharing(), resume = eff().resume_on_launch !== false;
  const body = upd.error
    ? note("bad", "warn", html`<b>Update failed:</b> ${upd.error} Your current version keeps working.`)
    : html`<div class="panel pad row">${ic("dl", "lg")}<div class="grow"><b>OpenHydra ${upd.version}</b><div class="sm sub">${upd.staged ? "Downloaded and checked. It installs when the app restarts, which takes a few seconds." : `Restart now downloads it, checks it and installs it; the app closes while it does.${updateAsksPermission() ? " " + UPDATE_PERMISSION_WORDS : ""}`}</div></div></div>
      ${(() => { const n = UI.cardsWaiting ? UI.cardsWaiting() : 0; return n ? note("warn", "ticket", `${n === 1 ? "A card is" : `${n} cards are`} waiting to be added. ${n === 1 ? "It isn't" : "They aren't"} kept across this restart: open ${n === 1 ? "its link" : "their links"} again afterwards.`) : ""; })()}
      ${sh.running ? note("info", "share", resume ? "Sharing stops for the restart and picks up by itself afterwards. Answers being written now are cut off." : "Sharing stops for the restart. “Resume sharing when OpenHydra opens” is off, so start it again afterwards.") : ""}
      ${upd.notes ? html`<details class="sm"><summary>What's new in ${upd.version}</summary><div class="sub pfnotes">${upd.notes}</div></details>` : html`<button class="lnk sm pfleft" data-act="prefLink" data-arg="releases">What's new in ${upd.version}: the release notes on GitHub</button>`}`;
  return { t: upd.error ? "The update didn't install" : "An update is ready", b: body,
    f: html`<button class="btn sm gh" data-act="close">Later</button><span class="grow"></span><button class="btn sm pri" data-act="relaunch" ${upd.busy ? html`disabled` : ""}>${upd.busy ? html`<span class="spin"></span>Restarting…` : upd.error ? "Try again" : "Restart now"}</button>` };
};
UI.modals.whatsnew = () => ({ t: "What's new",
  b: html`<p class="sub">${boot.version ? `You're on version ${boot.version}. ` : ""}What changed in each release is listed on GitHub.</p>
    <div class="row"><button class="btn sm out" data-act="prefLink" data-arg="releases">${ic("ext")}Open the release notes</button></div>
    ${planned(html`<div class="tl">${[["0.4.0", "Cards: make, send and add them in the app. Pause and schedule sharing."], ["0.3.25", "Codex and Claude Code connectors hardened. Clearer errors when a provider stops or is busy."], ["0.3.20", "Private groups: membership passes and private-only models."]].map((r) => html`<div class="ti"><span class="td"></span><div><b>${r[0]}</b><div class="sub">${r[1]}</div></div></div>`)}</div>`, "A list of changes inside the app is planned; these lines are examples")}`,
  f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">Close</button>` });
UI.modals.glossary = () => ({ t: "Words used in this app",
  b: html`<dl class="kv">${[["Peer", "Another computer on the OpenHydra network. Peers ask and answer questions for each other."], ["This device", "The computer this app runs on. “On this device” means here, not on a peer."], ["Share", "Let other people use a model that runs on this device."], ["Card", "A signed pointer to one model on one peer: a link or a .openhydra file. Most cards carry no secret. A card that works as a key is the exception: anyone who has it can use the model, so send it only to people you trust."], ["Private group", "People and devices you approved, who can use each other's private models. The command line calls it a swarm."], ["Credits", "A count of give and take, not money: earned when your device answers, counted when you ask. A token counts 2.5 credits, more for a larger model once your app trusts the peer that answers."], ["Tokens", "Pieces of words. Models read and write in tokens; about four make three words."], ["Local API", "An address on this device that tools use to reach the network."], ["Provider", "A peer that shares a model."], ["Engine", "The app that actually runs a model, such as Ollama."], ["Trust level", "How far your app has checked a provider: New, Trusted, Verified model, Verified hardware. The app currently reaches the first two."]].map((r) => html`<dt><b>${r[0]}</b></dt><dd class="sub">${r[1]}</dd>`)}</dl>`,
  f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">Close</button>` });
UI.planned.modals.add("welcome").add("feedback").add("removedata");
UI.modals.welcome = () => ({ t: "Welcome to OpenHydra", tag: plannedTag(),
  b: planned(html`<p class="sub">A network of people's own devices running AI models for each other. No account. What would you like to do first?</p><div role="radiogroup" class="col">${opt("wel", "use", "Chat with models people share", "Start asking straight away. No account. Free to use.")}${opt("wel", "share", "Share a model from this device", "In about a minute you'll have a card that lets friends, your team or anyone use it.")}${opt("wel", "tools", "Use it from my coding tools", "Claude Code, Codex and others, through one address on this device.")}${opt("wel", "both", "A bit of everything", "A short tour, then you choose.")}</div><p class="xs dim">This question is optional. The app also works if you close it and just type a question.</p>`, "The welcome question isn't built yet"),
  f: html`<button class="btn sm gh" data-act="close">Skip for now</button><span class="grow"></span>${plannedInline(html`<button class="btn sm brand">Continue</button>`, "The welcome question isn't built yet")}` });
UI.modals.feedback = () => ({ t: "Send feedback", tag: plannedTag(),
  b: html`<div class="row tight"><button class="btn sm out" data-act="openLink" data-arg="report">${ic("bug")}Report a problem on GitHub</button><button class="btn sm gh" data-act="openLink" data-arg="known">${ic("book")}Known issues</button><button class="btn sm gh" data-act="openLink" data-arg="discord">${ic("users")}Ask on Discord</button></div>
    ${planned(html`<div class="col">${fld("What is it about?", seg("fb.kind", [["bug", "A problem"], ["idea", "An idea"], ["other", "Something else"]]))}${fld("Your message", html`<textarea class="ta" rows="4" placeholder="What happened, and what did you expect?" aria-label="Your message"></textarea>`)}${chk("fb.logs", "Attach recent logs (no chat text is in them)")}${chk("fb.sys", "Attach system details: app version, operating system, engine")}<p class="sm sub">Nothing is sent from the app. This opens a GitHub issue or an email, filled in, for you to review and send.</p></div>`, "The form isn't built yet; the three links above work")}`,
  f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${plannedInline(html`<button class="btn sm out">Open as email</button><button class="btn sm pri">Open on GitHub</button>`, "The form isn't built yet")}` });
UI.modals.removedata = () => ({ t: "Remove my data from this device", tag: plannedTag(),
  b: planned(html`<p>This deletes, from this device only:</p><ul style="margin:0;padding-left:20px" class="sub"><li>All chats and generated media</li><li>Your identity keys, so your reputation and group ownership are lost</li><li>Cards you made and added, and your group passes</li><li>Settings, and the config entries in connected tools (your originals are restored)</li></ul><p class="sm sub">Models stay in your engine. Other people's records of receipts they hold are not affected.</p>${fld("Type REMOVE to confirm", exInp("REMOVE", "w-m mono"))}`, "Removing everything from the app isn't built yet"),
  f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span>${plannedInline(html`<button class="btn sm badf">Remove everything</button>`, "Removing everything from the app isn't built yet")}` });
UI.modals.upgrade = () => {
  if (!upg && !upgBusy) upgradeCheck().then(render);
  const models = upg?.models || [], owned = upg?.owned || [], n = models.length;
  const names = owned.map((s) => s.label || "Unnamed group").join(", ");
  const second = !upg ? html`<p class="sub"><span class="spin"></span> Reading what you share…</p>`
    : upg.failed ? note("warn", "warn", "Couldn't read your sharing choices or your groups. Close this and try again in a moment.")
    : !n ? note("", "check", "Nothing to decide: none of your private models is open to every group you own.")
    : html`<p>${n === 1 ? "1 private model is" : `${n} private models are`} open to every group you own (${names}), and to any group you create later.</p>
      <div class="row tight">${models.map((m) => html`<span class="pill"><span class="mname" style="font-size:11px">${displayModelName(m)}</span></span>`)}</div>
      <p class="sub sm">Keep that, or limit ${n === 1 ? "it" : "them"} to the groups you own now? You can change each model later under Share models.</p>
      <div role="radiogroup" class="col">${opt("upg2", "all", "Keep: every group I own")}${opt("upg2", "cur", "Limit to my current groups")}</div>`;
  return { t: "Which groups can use your private models?",
    b: html`${planned(html`<p><b>You now choose which models reach the public network.</b> You're currently sharing these with everyone:</p><div class="row tight">${["qwen3:8b", "gemma3:4b"].map((m) => html`<span class="pill"><span class="mname" style="font-size:11px">${m}</span></span>`)}</div><div role="radiogroup" class="col">${opt("upg", "keep", "Keep sharing them with everyone", "")}${opt("upg", "private", "Switch them to my private groups only", "")}</div>`, "This question isn't asked yet (the model names are examples). Who can use each model is set under Share models.")}
      ${hidePlanned() ? "" : html`<div class="hr"></div>`}<p><b>Which groups can use your private models?</b></p>${second}`,
    f: html`<span class="grow"></span>${n ? html`<button class="btn sm pri" data-act="upgradeSave">Save</button>` : html`<button class="btn sm pri" data-act="close">Close</button>`}` };
};
// "How OpenHydra works" is defined once, with the chat screen (s-chat.js), and opened from here by name.

// ── actions ──
const LINKS = { releases: RELEASES_URL, docs: `${REPO}#readme`, discussions: `${REPO}/discussions`, contributing: `${REPO}/blob/main/CONTRIBUTING.md` };
const SWITCHES = ["engine_autostart", "authenticity_checks", "audit_replay", "public_network", "resume_on_launch", "verbose_logs", "tokdl", "model_logos", "weights_lookup", "city_locations", "discover_hf", "discover_pf", "keep_running_on_close", "auto_update_check", "lan_discovery", "allow_swarm_peers", "connection_reversal", "keep_created"];
// Switches that are on unless saved off (the default matches what the app did before they existed).
const ON_BY_DEFAULT = ["public_network", "resume_on_launch", "model_logos", "weights_lookup", "city_locations", "discover_hf", "discover_pf", "keep_running_on_close", "auto_update_check", "lan_discovery", "keep_created"];
Object.assign(UI.acts, {
  // A switch: saved at once. "tokdl" is the word-list download setting of the mode saved (a
  // private deployment has its own, off unless turned on).
  /** A new avatar, drawn from a fresh seed. */
  avatarShuffle: () => { store.set("oh_avatar", newAvatarSeed()); },
  prefToggle: (key) => {
    if (!SWITCHES.includes(key)) return false;
    const s = eff();
    if (key === "tokdl") return saveSetting({ [tokenizerDownloadsKey(s)]: !tokenizerDownloadsOn(s) });
    const on = ON_BY_DEFAULT.includes(key) ? s[key] !== false : !!s[key];
    // Choices that can cut this computer off: asked here first, with what they do.
    if (key === "public_network" && on) return confirmAsk({ title: "Leave OpenHydra's public network?", body: [PUBLIC_OFF_WARNING, channelsLeaveWords()].filter(Boolean).join(" "), yes: "Leave it", danger: true }).then((ok) => (ok ? saveSetting({ public_network: false }) : false));
    if (key === "allow_swarm_peers" && !on) return confirmAsk({ title: "Only peers in your groups may connect?", body: "Every peer that isn't a member of a group you own, the owner of a group you belong to, a provider of a card you added, or this app's own other side is refused, for sharing and for chat. It applies while the public network is off.", yes: "Only my groups", danger: true }).then((ok) => (ok ? saveSetting({ allow_swarm_peers: true }) : false));
    if (key === "model_logos") return saveSetting({ [key]: !on }).then(() => emit("logos-changed"));
    return saveSetting({ [key]: !on });
  },
  // A text field, on Enter: save and leave the field (leaving it saves too; see the listeners above).
  prefText: (value, e, el) => {
    const r = commitText(value, el);
    if (el && el.blur) { cancelled = el.dataset.key; el.blur(); cancelled = null; }
    return r;
  },
  // A new engine starts from its own standard address.
  prefEngine: (v) => { delete S.prefDraft.engine_endpoint; return saveSetting({ engine_kind: ENGINES.some(([k]) => k === v) ? v : "auto", engine_endpoint: "" }); },
  prefFloor: (v) => saveSetting({ min_authenticity: v === "A1" ? "A1" : "off" }),
  prefLink: (a) => { const url = LINKS[a]; if (url) call("open_external", { url }).catch((e) => errorToast(`Couldn't open the link: ${e}`)); return false; },
  // Restart what still runs with the old settings (the banner's button).
  restartGateway: async () => {
    if (busy.all) return;
    busy.all = true;
    const n = restartNeeds() || { gw: true, pv: true };
    try {
      if (n.gw && state?.gateway?.status?.running) { await call("stop_gateway"); await call("start_gateway"); stale.gateway = null; }
      if (n.pv && state?.provider?.status?.running) { await call("restart_provider"); stale.sharing = null; }
      toast("Restarted with the new settings");
    } catch (e) { failToast("Restart failed", e); }
    finally { busy.all = false; await refreshState(); }
  },
  // OpenHydra's relay servers: off is asked here first (it can leave this computer unreachable);
  // back on, the backend asks "Change network settings?" itself.
  prefRelays: async (v) => {
    const off = v === "off";
    if (off === (eff().openhydra_relays === false)) return false;
    if (off && !(await confirmAsk({ title: "Stop using OpenHydra's relay servers?", body: RELAYS_OFF_WARNING, yes: "Don't use them", danger: true }))) { render(); return false; }
    return saveSetting({ openhydra_relays: !off });
  },
  // Check the saved bootstrap servers: each one dialled once, from a throwaway identity.
  checkBoots: async () => {
    if (boots.busy) return false;
    boots.busy = true; boots.error = ""; render();
    try { const r = await call("check_bootstraps"); boots.rows = Array.isArray(r) ? r : []; }
    catch (e) { boots.rows = null; boots.error = bootsError(e); }
    finally { boots.busy = false; }
  },
  // Apply network settings: the backend restarts what needs it, or says sharing is mid-answer.
  netApply: async (a) => {
    if (busy.all) return;
    busy.all = true; render();
    try {
      const r = await call("apply_network_settings", { force: a === "force" });
      if (r && r.finishing > 0) { netAsk = { finishing: r.finishing }; return; }
      netAsk = null;
      const done = [r?.gateway && "the local API", r?.sharing && "sharing"].filter(Boolean);
      toast(done.length ? `Restarted ${done.join(" and ")} with the new network settings` : "Nothing needed a restart");
    } catch (e) { netAsk = null; failToast("Restart failed", e); }
    finally { busy.all = false; await refreshState(); }
  },
  netApplyWait: () => { netAsk = null; toast("Not restarted. Apply the settings once sharing has finished its answers"); },
  // The network key and the allow-list: picked, made and cleared in native dialogs by the backend.
  netKeyMake: async () => {
    if (fileBusy) return false;
    if (!(await confirmAsk({ title: "Make a network key?", body: "Only peers holding a copy of the same file can then connect to this device while the public network is off. Every device of your deployment needs a copy; anyone who has the file can join, and losing it loses access.", yes: "Make a key…" }))) return false;
    return fileCmd("key", () => call("network_key_make"), (r) => `Network key made: ${r.path}`);
  },
  netKeyLoad: () => fileCmd("key", () => call("network_key_load"), (r) => `Using the network key ${r.path}`),
  netPeersLoad: () => fileCmd("peers", () => call("allow_peers_load"), (r) => `Only ${plural(r.peers, "peer")} in ${r.path} may connect`),
  netFileClear: (which) => fileCmd(which === "allow_peers" ? "peers" : "key", () => call("network_file_clear", { which: which === "allow_peers" ? "allow_peers" : "network_key" }), () => (which === "allow_peers" ? "Peers aren't limited by a list now" : "The network key isn't used now"), true),
  restartLater: () => { const n = restartNeeds(); bannerHidden = n ? n.sig : ""; },
  restartApi: async () => {
    if (busy.api) return;
    busy.api = true;
    try { await call("stop_gateway"); await call("start_gateway"); stale.gateway = null; toast("Local API restarted"); }
    catch (e) { failToast("Restart failed", e); }
    finally { busy.api = false; await refreshState(); }
  },
  restartSharing: async () => {
    if (busy.share) return;
    if (!state?.provider?.status?.running) { toast("Not sharing. Changes apply when you start sharing"); return; }
    busy.share = true;
    try { await call("restart_provider"); stale.sharing = null; toast("Sharing restarted"); }
    catch (e) { failToast("Restart failed", e); }
    finally { busy.share = false; await refreshState(); }
  },
  // Back to sharing nothing. The provider re-reads the choice by itself: no restart.
  resetShare: async () => {
    if (!(await confirmAsk({ title: "Reset sharing choices?", body: "Stops announcing every model. Nothing is shared until you choose again. Nothing is deleted from the engine.", yes: "Reset", danger: true }))) return;
    try {
      await call("reset_share_policy");
      emit("share-policy-reset");
      toast("Sharing choices reset. Nothing is shared until you choose.");
      await refreshPolicy(); await refreshStatus();
    } catch (e) { failToast("Reset failed", e); }
  },
  exportLogs: async () => {
    if (busy.logs) return;
    busy.logs = true;
    try {
      await exportLogsFlow();
    } finally { busy.logs = false; }
  },
  // Check by hand: says what it found under the Settings row and in a toast. Refused (with the
  // reason) only if the backend ever says checks by hand aren't allowed (it doesn't today).
  checkUpdate: async () => {
    if (upd.checking) return;
    const a = updatesAllowed();
    if (!a.manual) { upd.said = { ok: false, text: a.why || "Updates can't be checked now." }; toast(upd.said.text); return; }
    upd.checking = true; upd.said = null; render();
    try {
      upd.said = updateWords(await checkUpdates(true));
      if (upd.said.ok) toast(upd.said.text); else errorToast(upd.said.text);
    } catch (e) {
      upd.said = { ok: false, text: `Couldn't check for updates: ${e}` };
      errorToast(upd.said.text);
    } finally { upd.checking = false; }
  },
  // Open at sign-in, on or off: the system's entry is written or removed, then read back.
  loginItemSet: async () => {
    if (loginSetting || !login?.supported) return false;
    const want = !login.enabled;
    loginSetting = true; render();
    try {
      login = await call("set_login_item", { enabled: want }); loginAt = Date.now(); loginErr = "";
      if (want && !login?.enabled) errorToast(`OpenHydra still won't open when you sign in.${login?.note ? " " + login.note : ""}`);
      else toast(want ? "OpenHydra will open when you sign in" : "OpenHydra won't open when you sign in");
    } catch (e) { errorToast(String(e)); loginAt = 0; }
    finally { loginSetting = false; }
  },
  // Restart into the update. One that was staged just restarts; otherwise download and install first.
  relaunch: async () => {
    if (upd.busy) return;
    upd.busy = true; upd.error = ""; render();
    // Windows: the installer runs after the app has ended; remembered, so the next start can say
    // if it didn't install. Not kept when this fails here (the dialog says so).
    const tried = updateAsksPermission() && !upd.staged && upd.handle ? { from: boot.version, to: upd.version } : null;
    if (tried) store.set(UPDATE_TRIED, tried);
    try {
      if (!upd.staged && upd.handle) { await upd.handle.downloadAndInstall(); upd.staged = true; }
      const relaunch = window.__TAURI__?.process?.relaunch;
      if (!relaunch) { upd.busy = false; toast("Quit OpenHydra and open it again to finish"); return; }
      await relaunch();
    } catch (e) { if (tried) store.set(UPDATE_TRIED, null); upd.busy = false; upd.error = String(e); errorToast(`Update failed: ${e}`); }
  },
  upgradeSave: async () => {
    upgAuto = false;
    if (!upg || !upg.models.length) { S.modal = null; return; }
    if (S.upg2 !== "cur") { store.set(SWARM_BINDING_ASKED, true); S.modal = null; upg = null; return; }
    try {
      // Read again just before saving: the choices can change outside this dialog.
      const r = await upgradeRead();
      if (r.models.length) {
        const next = bindingsAfter("current", r.models, r.owned, r.bindings);
        const swarms = Object.fromEntries([...next].filter(([, v]) => v && v.length));
        await call("save_share_policy", { policy: { ...r.policy, swarms } });
        toast(`${plural(r.models.length, "private model")} limited to your current group${r.owned.length === 1 ? "" : "s"}`);
      }
      // Answered only once the answer took effect: a save that failed asks again next time.
      store.set(SWARM_BINDING_ASKED, true);
      S.modal = null; upg = null;
      emit("share-policy-reset");
      await refreshPolicy(); emit("refresh-status");
    } catch (e) { failToast("Save failed", e); }
  },
});
