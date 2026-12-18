// Sticky network-routable model list — smooths DHT/gossip flicker. DHT provider records expire
// (~300s TTL) and re-propagate on their own schedule, so the raw known_models snapshot blinks.
// Keep a model "sticky" for STICKY_MS after last seen; IDLE_MS..STICKY_MS shows it dimmed ("idle") —
// except one the network reports as just left (`recently_withdrawn`), which goes at once (sticky.js).
// Never exceeds the network's ~300s TTL, so the UI never claims a provider is alive longer than the
// network does; the real liveness gate stays request-time discovery. seenModels is module-local;
// seenCount is read by the Providers view.
import { $ } from "./dom";
import { state, snap, engines } from "./state";
import { AUTO_MODEL, pickerSelection, pickerLabel, looksLikeAuto } from "./picker.js";
import { noteSnapshot } from "./sticky.js";

const STICKY_MS = 180000;
const IDLE_MS = 130000;  // seen within this = "live"; IDLE_MS..STICKY_MS = "idle" (dimmed).
const seenModels = {};   // model -> last-seen ms
export const seenCount = Object.create(null);   // no prototype: a model may be named "constructor"    // model -> last-known provider count
export function noteSeen() {
  const now = Date.now();
  // Seen now; and a model the network says just left goes at once, not after the sticky timer.
  for (const m of noteSnapshot(seenModels, snap?.network?.known_models, snap?.network?.recently_withdrawn, now)) delete seenCount[m];
  // Other machines only: our own provider's advert can come back in the list, and the views add
  // "your machine" themselves (it was counted twice).
  const c = {}; for (const p of remoteProviders()) c[p.model_id] = (c[p.model_id] || 0) + 1;
  for (const m of Object.keys(c)) seenCount[m] = c[m];
  for (const p of snap?.network?.known_providers || []) seenCount[p.model_id] = c[p.model_id] || 0;
}
// Other machines' providers, one entry per (peer, model): the network's announced ones, plus the
// providers of imported cards the gateway can use (a private card's provider never announces), each
// counted once. Our own provider's advert is left out (the views show "your machine" themselves).
export function remoteProviders() {
  const own = state?.provider?.status?.peer_id;
  const out = [], seen = new Set();
  const add = (p, viaCard) => {
    const k = p.libp2p_peer_id + "\u0000" + p.model_id;
    if ((own && p.libp2p_peer_id === own) || seen.has(k)) return;
    seen.add(k); out.push(viaCard ? { ...p, via_card: true } : p);
  };
  for (const p of snap?.network?.known_providers || []) add(p, false);
  for (const p of snap?.card_providers || []) add(p, true);
  return out;
}
// The local engine's models that are actually SHARED on the network — NOT every model the engine
// has. A model toggled off in Share is neither announced NOR servable (the provider's serve gate
// rejects an un-shared model_ref), so it must not appear in the network/browse views as "yours".
// Gate on the real announced set (`snap.share.announced_models`, correct in both `all` and `list`
// modes). Falls back to all engine models only when the agent exposes no share view (pre-0.3.16).
// Returned as NETWORK names (what peers and the gateway use): a model whose engine id the network
// refuses (a vLLM directory path) is announced under a cleaned-up name (`share.public_ids`).
export function localSharedModels() {
  if (!state?.provider?.status?.running) return [];
  const all = engines.flatMap((e) => e.models);
  const sv = snap?.share;
  if (!sv) return all; // old agent without /status/share → legacy behavior
  const announced = new Set(sv.announced_models || []);
  return all.filter((m) => announced.has(m)).map(publicName);
}
// A model of this computer that its engine reports as a decision model only (18 Dec 2026): it answers
// yes or no, picks a label or gives a score, and doesn't chat. Shown on Share models, never shared
// or offered for chat. Only what the engine says (`engines[].decision`), never from the name. A
// model whose description the engine didn't give this time (`engines[].unread`) keeps what was
// known of it, as the provider does, so its row doesn't flicker.
const knownDecision = new Set();
let readFrom = null;
export function isDecisionModel(m) {
  if (readFrom !== engines) {
    readFrom = engines;
    for (const e of engines) for (const x of e.models || []) {
      if ((e.decision || []).includes(x)) knownDecision.add(x);
      else if (!(e.unread || []).includes(x)) knownDecision.delete(x);
    }
  }
  return knownDecision.has(m);
}
// The name the local provider announces engine model `m` under (the engine id unless renamed).
export function publicName(m) {
  const renamed = snap?.share?.public_ids;
  return (renamed && Object.prototype.hasOwnProperty.call(renamed, m)) ? renamed[m] : m;
}
// A model still listed only because of stickiness (seen, but not within the last IDLE_MS) — shown
// dimmed/"idle", an honest "unconfirmed this instant" signal. Locally-SHARED models are always live.
export function modelIdle(m) {
  if (localSharedModels().includes(m)) return false;
  const t = seenModels[m];
  return t != null && (Date.now() - t) > IDLE_MS;
}
export function netModels() {
  const now = Date.now();
  const net = Object.keys(seenModels).filter((m) => now - seenModels[m] < STICKY_MS);
  // Plus what our gateway can serve that the network doesn't announce: this machine's own Private and
  // Device models and imported cards' models (the gateway's `/v1/models`, in the snapshot).
  const viaGateway = Array.isArray(snap?.gateway_models) ? snap.gateway_models : [];
  const decision = decisionNames();
  return [...new Set([...net, ...localSharedModels(), ...viaGateway])].filter((m) => !looksLikeAuto(m) && !decision.has(m)).sort();
}
// The names of this computer's decision models (engine and network names): this computer's gateway
// refuses a chat naming one, wherever it is offered, so the pickers drop it as soon as the engine says
// so, not when the network's list catches up (live test 18 Dec 2026: 4.5 minutes).
function decisionNames() {
  const out = new Set();
  for (const e of engines) for (const m of e.models || []) if (isDecisionModel(m)) { out.add(m); out.add(publicName(m)); }
  return out;
}
// Human-readable model name. Path-addressed engines (llama.cpp) report the model as an absolute
// path (`/home/alice/models/Qwen3.5-9B-Q4_K_M.gguf`); show the GGUF file name so the operator's
// home dir / OS username never appears and the row stays readable. The `.gguf` stays: a peer's
// `x/qwen3:8b.gguf` must not show as the `qwen3:8b` everyone else serves. Ollama-style tags
// (`llama3.2:1b`) and other clean ids pass through untouched. Display-only — the raw id remains the
// routing key everywhere it matters (see `curModel`, which reads the stored value, not the label).
export function displayModelName(id) {
  if (!id) return id;
  // Only rewrite genuine filesystem paths — a GGUF file or an absolute/home/drive path. Namespaced
  // logical ids (`openhydra/auto`, HF-style `Qwen/Qwen2.5-7B`) contain a slash but are NOT paths and
  // must pass through unchanged.
  const isPath = /\.gguf$/i.test(id) || /^([/~]|[A-Za-z]:[/\\])/.test(id);
  if (isPath) {
    return id.split(/[/\\]/).pop() || id;
  }
  return id;
}
// The selected model to route on: the RAW id stored in the span's dataset, not the (prettified)
// label. Falls back to the label for safety before the first render sets the value.
export function curModel() { const sp = $("#modeldrop span"); const m = (sp && (sp.dataset.value || sp.textContent)) || ""; return m && m !== "—" && !/no models/i.test(m) ? m : ""; }
export { AUTO_MODEL };
export function renderModels() {
  const models = netModels();
  // "openhydra/auto" (the gateway picks a live model) heads the list once anything is live.
  const opts = (models.length ? [AUTO_MODEL, ...models] : []).join("|");
  $("#homedrop").dataset.opts = opts; $("#modeldrop").dataset.opts = opts;
  for (const d of ["#homedrop", "#modeldrop"]) {
    const sp = $(d + " span");
    // Raw current selection; nothing live → none; gone or never set → Best available (SL2: never the
    // alphabetically first model, which anyone can announce).
    const cur = pickerSelection(sp.dataset.value || "", models);
    sp.dataset.value = cur;                                  // keep the raw id for routing
    sp.textContent = cur ? pickerLabel(cur, displayModelName) : "— no models yet"; // show the clean name
  }
  $("#mcount").textContent = models.length; $("#homelive").textContent = models.length;
  $("#provcount") && ($("#provcount").textContent = models.length);
  $("#sbmodels").textContent = models.length + " models";
}
// Live network model ids for the selector (sticky-smoothed; may be empty before the first snapshot).
export function liveModels() {
  const decision = decisionNames();
  return [...new Set([...(snap?.network?.known_models || []), ...Object.keys(seenModels || {})])]
    .filter((m) => m && !decision.has(m)).sort();
}
