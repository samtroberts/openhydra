// Shared, reassignable app state — the cross-module core that was module-level `let`s in the IIFE.
// ES modules can't reassign an imported binding, so writers call the setters; readers import the
// live bindings (which reflect each reassignment on read). View-local ephemeral state (peerLimit,
// logTab, statsDB, the nav history, coachmark refs, …) stays inside its own module instead.
export let state = null;            // get_state(): provider/gateway/settings snapshot
export let snap = null;             // status_snapshot(): network/transfers/economy
export let engines = [];            // detect_engines_now(): running engines + their models
export let installedEngines = [];   // installed_engines(): engine labels present on disk
export let engineServices = {};     // engine_services(): { ollama: { state, text, command } } for one installed as a system service (Linux)
export let sessions = {};           // { id: { t, m } } chat sessions
export let sessionOrder = [];       // recents order — ids, newest first
export let curChat = null;          // active chat id
export let activeView = "home";     // current view key
export let deviceName = "";          // #9 friendly node name
export let usedTokens = 0;           // legacy in-app consumed-token counter

export const setState = (v) => { state = v; };
export const setSnap = (v) => { snap = v; };
export const setEngines = (v) => { engines = v; };
export const setInstalledEngines = (v) => { installedEngines = v; };
export const setEngineServices = (v) => { engineServices = v && typeof v === "object" ? v : {}; };
export const setSessions = (v) => { sessions = v; };
export const setSessionOrder = (v) => { sessionOrder = v; };
export const setCurChat = (v) => { curChat = v; };
export const setActiveView = (v) => { activeView = v; };
export const setDeviceName = (v) => { deviceName = v; };
export const setUsedTokens = (v) => { usedTokens = v; };

// libp2p ids of the infrastructure this node is connected to (bootstraps + circuit-relay hops).
// These aren't "peers" a user cares about, so BOTH the Diagnostics peer list and the status-bar
// peer count exclude them — keeping the two counts consistent. (They used to differ: the footer
// counted infra while the Diagnostics list filtered it, so a node connected to 3 bootstraps + 1
// real peer showed "4 peers" in the footer but "1 peer" in Diagnostics.)
export function infraPeerIds() {
  const s = new Set();
  (snap?.network?.relay_reservations || []).forEach((a) => { const m = a.match(/\/p2p\/([^/]+)\/p2p-circuit/); if (m) s.add(m[1]); });
  (state?.settings?.bootstraps || []).forEach((a) => { const m = a.match(/\/p2p\/([^/]+)/); if (m) s.add(m[1]); });
  // The bootstraps the node itself says it uses (a release build's built-in ones have no address in Settings).
  (snap?.network?.bootstrap_ids || []).forEach((id) => s.add(id));
  // A bootstrap or relay that also serves models (a private deployment's providers often are its
  // bootstraps) is a peer, not just infrastructure.
  for (const p of snap?.network?.known_providers || []) s.delete(p.libp2p_peer_id);
  for (const p of snap?.card_providers || []) s.delete(p.libp2p_peer_id);
  // OpenHydra's own servers (the built-in bootstraps and relays) are infrastructure always, whatever
  // Settings lists and whatever they announce. The node lists them only while it is on the public
  // network (a private deployment never uses them), and so does this.
  if (state?.settings?.public_network !== false) (snap?.network?.openhydra_servers || []).forEach((id) => s.add(id));
  return s;
}
