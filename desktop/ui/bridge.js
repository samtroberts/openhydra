// Tauri IPC bridge + browser-preview mock. call() routes to the real backend when running inside
// Tauri (window.__TAURI__), else to the in-page mock that renders demo data in a plain browser.
// The mock install bus (mockInstallCbs / mockEmitInstall) is shared with the installer UI.
const tauri = window.__TAURI__?.core;
export async function call(cmd, args) { if (tauri) return tauri.invoke(cmd, args); return mock(cmd, args); }

/** Tauri's updater in the app; in the browser preview a stand-in whose answer `__ohMock.updateCheck` sets. */
export const updater = () => (window.__TAURI__ ? window.__TAURI__.updater || null : mockUpdater);

/**
 * Listen for a backend event (`name`): the app's own events in Tauri; in the browser preview, the
 * mock's (mockEmit). `cb` gets the event's payload.
 */
const mockListeners = new Map();
export function listen(name, cb) {
  const ev = window.__TAURI__?.event;
  if (ev?.listen) { ev.listen(name, (e) => cb(e.payload)); return; }
  if (!mockListeners.has(name)) mockListeners.set(name, []);
  mockListeners.get(name).push(cb);
}
function mockEmit(name, payload) { for (const cb of (mockListeners.get(name) || []).slice()) { try { cb(payload); } catch (e) { console.error(e); } } }

export const mockInstallCbs = [];
export function mockEmitInstall(ev) { mockInstallCbs.slice().forEach((cb) => cb(ev)); }

  // Default mock policy = a realistic post-migration "share everything" node: v3, All mode, default
  // reach Global, WITH the policy-level consent the agent's share_all()/migration would have recorded.
  // (A raw v1 file would read as un-consented and show everything "pending" — the agent migrates it.)
  const mk = { provider: false, gateway: false, sharePolicy: { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1787000000000 } };
  // For trying states by hand in the preview: from the console (`__ohMock.inFlight = 2`), or kept
  // across reloads with `localStorage.oh_mock = '{"provider":true,"sharingConfirmed":true,"inFlight":2}'`.
  if (typeof window !== "undefined") {
    window.__ohMock = mk;
    try { Object.assign(mk, JSON.parse(localStorage.getItem("oh_mock") || "{}")); } catch { /* not JSON: ignored */ }
  }
  // Mock mirror of the agent's SharePolicy::announce_globally: a model is announced to the (mock) DHT
  // only when it is shared, its reach resolves to `global`, AND a consent record covers it — a per-model
  // `global_consent` entry for an explicit-Global model, or policy-level `default_global_consent` for a
  // default-Global one. Keeps the preview's announced set honest instead of "everything shared".
  function mockAnnouncedGlobally(m) {
    const pol = mk.sharePolicy || { mode: "all", models: [] };
    const scopes = pol.scopes || {}, gc = pol.global_consent || {};
    const isShared = pol.mode === "all" || (pol.models || []).includes(m);
    const scope = scopes[m] || pol.default_scope || "global";
    if (!isShared || scope !== "global") return false;
    // Named as uncensored: never announced without the user's agreement (agent: needs_uncensored_consent).
    if (/abliterat|uncensor|decensor/i.test(m) && (pol.uncensored_consent || {})[m] == null) return false;
    return Object.prototype.hasOwnProperty.call(scopes, m)
      ? gc[m] != null                                   // explicit Global → per-model consent
      : (pol.default_global_consent ?? null) != null;   // default Global → policy-level consent
  }
  // Mock mirror of the backend's guard (12 Dec 2026, "a model's audience never widens silently";
  // agent share_policy.rs › carry_unchanged_scopes / unchosen_widening). Returns the policy to write
  // (a still-shared model the page sent without a scope keeps the file's), or throws when it lets
  // more people use a model than `choice` names: { models: { m: scope }, all }.
  // ── a version LM Studio named by itself (agent/src/share_policy.rs, 17 Dec 2026) ──
  // `K@q4_k_m` with nothing chosen for itself, whose model `K` has a reach, groups or teams of its own,
  // reaches the stricter of the default and K's (SharePolicy::version_of / written_scope).
  const hasKey = (o, k) => !!o && Object.prototype.hasOwnProperty.call(o, k);
  const SCOPE_RANK = { global: 0, private: 1, holder: 2, device: 3 };
  function mockVersionOf(p, n) {
    const i = String(n).indexOf("@");
    if (i <= 0 || i === n.length - 1) return null;
    const base = n.slice(0, i), chosen = (m) => hasKey(p?.scopes, m) || hasKey(p?.swarms, m) || hasKey(p?.teams, m);
    const own = chosen(n) || (p?.models || []).includes(n) || hasKey(p?.global_consent, n) || hasKey(p?.uncensored_consent, n);
    const moved = Object.values(p?.renamed || {}).includes(n);
    return !own && !moved && chosen(base) ? base : null;
  }
  function mockWrittenScope(p, m) {
    const def = p?.default_scope || "global", base = mockVersionOf(p, m);
    if (base) { const d = def === "holder" ? "device" : def, b = mockWrittenScope(p, base); return (SCOPE_RANK[b] ?? 1) > (SCOPE_RANK[d] ?? 1) ? b : d; }
    const sc = hasKey(p?.scopes, m) ? p.scopes[m] : def;
    return sc === "holder" && !hasKey(p?.scopes, m) ? "device" : sc;
  }
  /** What with_versions_shown writes out for `n`: [scope or undefined, groups, teams], or null. */
  function mockShownVersion(p, n) {
    const base = mockVersionOf(p, n); if (!base) return null;
    const sc = mockWrittenScope(p, n), bound = sc === "private" || sc === "holder";
    return [sc !== (p?.default_scope || "global") ? sc : undefined, bound && hasKey(p?.swarms, base) ? p.swarms[base] : undefined, bound && hasKey(p?.teams, base) ? p.teams[base] : undefined];
  }
  /** As main.rs › read_share_policy (policy_view): the file with the versions among `here` (the models the last detection found) shown, `versions`, and the file's own `versions` (older previews set them by hand). */
  function mockPolicyView(p, here) {
    const out = JSON.parse(JSON.stringify(p)), versions = { ...(p.versions || {}) };
    for (const n of here) {
      const shown = mockShownVersion(p, n);
      if (shown) {
        if (shown[0]) out.scopes = { ...(out.scopes || {}), [n]: shown[0] };
        if (shown[1]) out.swarms = { ...(out.swarms || {}), [n]: shown[1] };
        if (shown[2]) out.teams = { ...(out.teams || {}), [n]: shown[2] };
      }
      const i = n.indexOf("@"), b = i > 0 ? n.slice(0, i) : "";
      const base = mockVersionOf(p, n) || (b && p.mode === "list" && (p.models || []).includes(b) && !(p.models || []).includes(n) && !hasKey(p.scopes, n) ? b : null);
      if (base) versions[n] = base;
    }
    if (Object.keys(versions).length) out.versions = versions; else delete out.versions;
    return out;
  }
  /** As SharePolicy::drop_shown_versions: what the page sent back unchanged of a shown version goes again. */
  function mockDropShown(next, prev) {
    for (const n of new Set([...Object.keys(next.scopes || {}), ...Object.keys(next.swarms || {}), ...Object.keys(next.teams || {})])) {
      const shown = mockShownVersion(prev, n); if (!shown) continue;
      const chosen = (next.mode === "list" && (next.models || []).includes(n)) || hasKey(next.global_consent, n) || hasKey(next.uncensored_consent, n);
      const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
      if (!chosen && same((next.scopes || {})[n], shown[0]) && same((next.swarms || {})[n], shown[1]) && same((next.teams || {})[n], shown[2])) {
        for (const k of ["scopes", "swarms", "teams"]) if (next[k]) { next[k] = { ...next[k] }; delete next[k][n]; }
      }
    }
    return next;
  }
  function mockGuardWidening(next, prev, choice) {
    const RANK = { global: 0, private: 1, holder: 2, device: 3 };
    const rank = (s) => RANK[s] ?? 1;
    const shared = (p, m) => p?.mode === "all" || (p?.models || []).includes(m);
    const written = (p, m) => { const sc = p?.scopes || {}; if (Object.prototype.hasOwnProperty.call(sc, m)) return sc[m]; if (mockVersionOf(p, m)) return mockWrittenScope(p, m); const d = p?.default_scope || "global"; return d === "holder" ? "device" : d; };
    const aud = (p, m) => (shared(p, m) ? written(p, m) : null);
    const widens = (b, a) => a != null && (b == null ? a === "global" : a !== b && (a === "global" || rank(a) < rank(b)));
    // As the backend (main.rs › page_policy, 17 Dec 2026): the sources are always the file's.
    const out = { ...next, sources: prev?.sources };
    if (!out.sources) delete out.sources;
    for (const [m, s] of Object.entries(prev?.scopes || {})) {
      if (Object.prototype.hasOwnProperty.call(out.scopes || {}, m) || !shared(prev, m) || !shared(out, m)) continue;
      out.scopes = { ...(out.scopes || {}), [m]: s };
      if (s === "global" && (prev.global_consent || {})[m] != null && (out.global_consent || {})[m] == null) out.global_consent = { ...(out.global_consent || {}), [m]: prev.global_consent[m] };
    }
    const named = new Set([...(prev?.models || []), ...(out.models || []), ...Object.keys(prev?.scopes || {}), ...Object.keys(out.scopes || {})]);
    const wider = [...named].filter((m) => widens(aud(prev, m), aud(out, m)) && (choice?.models || {})[m] !== aud(out, m));
    const rest = (p) => (p?.mode === "all" ? p?.default_scope || "global" : null);
    if (widens(rest(prev), rest(out)) && !choice?.all) wider.push("every model you share");
    if (wider.length) throw `Not saved: this would let more people use ${wider.slice(0, 4).join(", ")} than you chose. Nothing changed. Choose who can use it under “Who can use it”.`;
    return out;
  }
  // ── "Weights match the published file" (mock views, contract 7) ──
  const W_DIGEST = "sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515";
  const W_OTHER = "sha256:74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
  const W_ENGINE = { ollama: "Ollama", "llama.cpp": "llama.cpp", "lm-studio": "LM Studio", vllm: "vLLM", sglang: "SGLang", exo: "Exo", comfyui: "ComfyUI", moex: "moex" };
  function mockWeightsState(model) {
    if (mk.saved?.public_network === false) return "private_deployment";
    return mk.weightsStates?.[model] || mk.weightsState || (model === "tinyllama:latest" ? "matches" : "not_checked");
  }
  function mockWeightsView(engine, model, cacheOnly = false, force = "") {
    const k = String(engine) + "\u0000" + String(model), now = !force ? mk.weightsNow?.[k] : null;
    const state = force || now?.st || mockWeightsState(model);
    const [base, tag = "latest"] = String(model).split(":");
    const pub = "the Ollama library", Pub = "The Ollama library", name = String(model);
    const ollama = { kind: "ollama", host: "registry.ollama.ai", name: "library/" + base, revision: tag, file: null, guessed: false };
    const eng = W_ENGINE[engine] || engine;
    const v = { engine, model, state, label: "Can't be checked", line: "", mark: null, digest: W_DIGEST, source: ollama, source_text: `${name} in the Ollama library`, checked_at_ms: null, progress: null,
      files: [{ name: "weights", role: "weights", size: 397807936, local: W_DIGEST, published: null, same: null, id_kind: "sha256" }], note: "", can_check_now: false, host: "registry.ollama.ai" };
    const f = v.files[0], checked = Date.now() - 3600000;
    const day = new Date(checked), date = `${day.getDate()} ${["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][day.getMonth()]} ${day.getFullYear()}`;
    const set = (o) => Object.assign(v, o);
    switch (state) {
      case "matches": f.published = W_DIGEST; f.same = true; set({ label: "Matches the published file", line: `Same file as ${v.source_text}. Checked ${date}.`, mark: "match", checked_at_ms: checked, can_check_now: true }); break;
      case "differs": f.published = W_OTHER; f.same = false; set({ label: "Different from the published file", line: `This file isn't the one ${pub} lists for ${name} now. It may be an older version or a copy from somewhere else. To get the published file, download the model again.`, mark: "warn", checked_at_ms: checked, can_check_now: true }); break;
      case "damaged": f.local = W_OTHER; f.published = W_DIGEST; f.same = false; set({ label: "This device's copy is damaged", line: "The file no longer matches the fingerprint it was downloaded with, so part of it has changed. Download the model again.", mark: "warn", can_check_now: true }); break;
      case "not_listed": set({ source: { ...ollama, name: "library/" + base }, label: "Can't be checked: not listed", line: `${Pub} doesn't list ${name}. It may have been made on this device.`, can_check_now: true }); break;
      case "unknown_source": set({ source: null, source_text: "", host: "", digest: "", line: "Where this file came from isn't known." }); break;
      case "guess_unmatched": set({ source: { kind: "huggingface", host: "huggingface.co", name: "lmstudio-community/Qwen3-0.6B-MLX-4bit", revision: "main", file: null, guessed: true }, source_text: "lmstudio-community/Qwen3-0.6B-MLX-4bit on Hugging Face", host: "huggingface.co", line: "No published file matching it was found at lmstudio-community/Qwen3-0.6B-MLX-4bit.", can_check_now: true }); break;
      case "not_public": set({ source: null, source_text: "", host: "", line: "Where it came from isn't public." }); break;
      case "no_file": set({ source: null, source_text: "", host: "", digest: "", files: [], line: `${eng} doesn't say which file it runs.` }); break;
      // Linux, Ollama installed as a service (contract, Changed after the Linux and Windows runs).
      case "unreadable": set({ digest: "", line: mk.weightsUnreadableLine ?? "The model files belong to the Ollama service account, so this app can't read them. To let it check them, add your account to the ollama group (sudo usermod -aG ollama $USER), then sign out and back in." }); break;
      // Ollama's store belongs to its service account; Ollama's own record is compared (contract, Changed 11 Dec 2026).
      case "record_matches": f.published = W_DIGEST; f.same = true; f.size = 0; set({ label: "Published file, by Ollama's record", line: `Ollama's own record of this model lists the same fingerprints as ${v.source_text}. The model files belong to the Ollama service account, so this app didn't read the file itself: it relied on Ollama's record. Checked ${date}. To let it check the file itself, add your account to the ollama group (sudo usermod -aG ollama $USER), then sign out and back in.`, mark: null, checked_at_ms: checked, can_check_now: true }); break;
      case "record_differs": f.published = W_OTHER; f.same = false; f.size = 0; set({ label: "Different from the published file, by Ollama's record", line: `Ollama's own record of this model doesn't list the fingerprints ${pub} lists for ${name} now. The model files belong to the Ollama service account, so this app didn't read the file itself: it relied on Ollama's record. It may be an older version or a copy from somewhere else. To get the published file, download the model again.`, mark: "warn", checked_at_ms: checked, can_check_now: true }); break;
      case "engine_off": set({ source: null, source_text: "", host: "", digest: "", files: [], line: `${eng} isn't answering on this device.` }); break;
      case "not_checked": set({ label: "Not checked", line: `Asks registry.ollama.ai for the published fingerprint. registry.ollama.ai learns that this device has this model.`, can_check_now: true }); break;
      case "private_deployment": set({ label: "Not checked", line: "Never checked in a private deployment.", can_check_now: false }); break;
      case "hashing": { const done = now?.done ?? 159123174, total = 397807936; set({ label: `Checking this device's copy… ${Math.floor((done * 100) / total)}%`, progress: { done, total } }); break; }
      case "asking": set({ label: `Asking ${pub}…` }); break;
      case "unreachable": set({ label: `Couldn't reach ${pub}`, line: "Try again later.", can_check_now: true }); break;
      case "bad_answer": set({ label: "Couldn't check", line: `${Pub} sent an answer this app couldn't read.`, can_check_now: true }); break;
      // A folder model (contract, Changed 10 Dec): its settings file compared by its Git blob id.
      // "folder" matches; "folder_differs" differs by the settings file only; "folder_noconfig" and
      // "folder_bigconfig" weren't able to compare it (the weights still match).
      case "folder": case "folder_differs": case "folder_noconfig": case "folder_bigconfig": {
        const CFG = "c2ac6948d3c6a992c5ab3ba0c14e975cbfbc9813", OTHER_CFG = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391";
        const differs = state === "folder_differs", noCfg = state === "folder_noconfig", big = state === "folder_bigconfig";
        const cfgRow = noCfg ? [] : [{ name: "config.json", role: "config", size: big ? 400000 : 1234, local: big ? null : CFG, published: differs ? OTHER_CFG : CFG, same: big ? null : !differs, id_kind: "git_blob" }];
        set({ state: differs ? "differs" : "matches", source: { kind: "huggingface", host: "huggingface.co", name: "mlx-community/Qwen3-0.6B-4bit", revision: "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678", file: null, guessed: false }, source_text: "mlx-community/Qwen3-0.6B-4bit on Hugging Face (version a1b2c3d)", host: "huggingface.co",
          files: [...cfgRow, { name: "model.safetensors", role: "weights", size: 335000000, local: W_DIGEST, published: W_DIGEST, same: true, id_kind: "sha256" }],
          note: noCfg ? "The settings file (config.json) wasn't compared: it isn't on this device." : big ? "The settings file (config.json) wasn't compared: it is larger than a settings file should be." : "",
          label: differs ? "Different from the published file" : "Matches the published file",
          line: differs ? "This file isn't the one Hugging Face lists for mlx-community/Qwen3-0.6B-4bit now. It may be an older version or a copy from somewhere else. To get the published file, download the model again." : `Same file as mlx-community/Qwen3-0.6B-4bit on Hugging Face (version a1b2c3d). Checked ${date}.`,
          mark: differs ? "warn" : "match", checked_at_ms: checked, can_check_now: true });
        break;
      }
      default: break;
    }
    v.card_note = v.state === "differs" ? "This model's file is different from the published one. The card states its fingerprint, so anyone can see it isn't the published file."
      : v.state === "damaged" ? "This model's file is damaged: it no longer matches what was downloaded, so its answers may be wrong. Download the model again before you share it."
      : v.state === "record_differs" ? "By Ollama's record, this model's file is different from the published one. Download the model again to share the published file." : "";
    if (mk.saved?.public_network === false) v.can_check_now = false;
    // `mk.weightsMarkAs[model]`: a backend that sends this `mark` whatever the state (a regression the
    // page must not show as a tick; review 11 Dec 2026, finding 12).
    if (mk.weightsMarkAs && Object.prototype.hasOwnProperty.call(mk.weightsMarkAs, model)) v.mark = mk.weightsMarkAs[model];
    return v;
  }
  // ── Pirate Face (contract docs/plans-2026-12-11/pirateface-contract.md §7) ──
  // `mk.pfLookupState` / `mk.pfCheckState` choose the answers to a click; `mk.pfHostile` puts
  // markup-like strings in them (the page must show them as text); `mk.pfTerms` a licence to accept
  // first. `mk.pfLog` records the commands. The preview contacts nobody.
  const PF_LOOKUP = {
    not_looked: ["Not looked up", ""],
    no_fingerprint: ["No fingerprint yet", "This app hasn't worked out this model's file fingerprints yet, so there is nothing to look up."],
    listed: ["Listed on Pirate Face", "Pirate Face lists this model's file under 3 repositories. Looked up 11 Dec 2026."],
    not_listed: ["Not listed on Pirate Face", "Pirate Face doesn't list this model's file. It lists only some models, so this says nothing about the file. Looked up 11 Dec 2026."],
    unreachable: ["Couldn't reach Pirate Face", "Try again later."],
    bad_answer: ["Couldn't look it up", "Pirate Face sent an answer this app couldn't read."],
    private_deployment: ["Not looked up", "Pirate Face is never contacted in a private deployment."],
  };
  const PF_CHECK = {
    not_checked: ["Not checked with Pirate Face", ""],
    no_source: ["Can't be checked with Pirate Face", "Where this model came from on Hugging Face isn't known, so there is no repository to compare with."],
    no_file: ["Can't be checked with Pirate Face", "This app can't tell which file on this device is this model's."],
    unreadable: ["Can't be checked with Pirate Face", "This device's copy can't be read by the app, and this check needs the app's own reading of the file."],
    hashing: ["Checking this device's copy… 39%", ""],
    asking: ["Asking Pirate Face…", ""],
    pf_listed: ["Published file, by Pirate Face's record", "This device's copy has the same fingerprint as the file Pirate Face lists under Qwen/Qwen2.5-0.5B-Instruct-GGUF, this model's source. The app read the file itself. Pirate Face keeps its own record of the files published there, so this check works even when the publisher's own page is gone or can't be reached. Checked 11 Dec 2026."],
    pf_elsewhere: ["Listed on Pirate Face, not under this model's source", "Pirate Face lists this file under myxcoder/xcoder, not under Qwen/Qwen2.5-0.5B-Instruct-GGUF. It may be a copy or a re-upload; this doesn't show it is the file Qwen/Qwen2.5-0.5B-Instruct-GGUF published. Checked 11 Dec 2026."],
    pf_not_listed: ["Not listed on Pirate Face", "Pirate Face doesn't list this file's fingerprint under any repository. It lists only some models, so this says nothing for or against the file. Checked 11 Dec 2026."],
    unreachable: ["Couldn't reach Pirate Face", "Try again later."],
    bad_answer: ["Couldn't check", "Pirate Face sent an answer this app couldn't read."],
    private_deployment: ["Not checked with Pirate Face", "Pirate Face is never contacted in a private deployment."],
  };
  const pfPrivate = () => mk.saved?.public_network === false;
  function mockPfLookup(engine, model, state) {
    const st = pfPrivate() ? "private_deployment" : state;
    const [label, line] = PF_LOOKUP[st] || PF_LOOKUP.not_looked;
    const hostile = !!mk.pfHostile;
    const repos = st !== "listed" ? [] : [
      { repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", source: true, files: 1, seeders: 2, leechers: 0, terms: mk.pfTerms ?? (hostile ? "<img src=x onerror=boom()>" : null) },
      { repo: hostile ? "<b>evil</b>/x\" onclick=\"boom()" : "myxcoder/xcoder", source: false, files: 1, seeders: null, leechers: null, terms: null },
      { repo: "kayradk/pocketllm-models", source: false, files: 1, seeders: 1, leechers: 3, terms: null },
    ];
    return { engine, model, state: st, label, line: hostile && st === "listed" ? "<script>boom()</script>" : line, sent: st === "no_fingerprint" || st === "private_deployment" ? 0 : 1, repos, more: st === "listed" ? 12 : 0, checked_at_ms: st === "listed" || st === "not_listed" ? Date.now() : null, can_look: st !== "private_deployment" };
  }
  function mockPfCheck(engine, model, state) {
    const st = pfPrivate() ? "private_deployment" : state;
    const [label, line] = PF_CHECK[st] || PF_CHECK.not_checked;
    const can = !["private_deployment", "no_source", "no_file", "hashing", "asking"].includes(st);
    return { engine, model, state: st, label, line, source_repo: st === "no_source" ? null : "Qwen/Qwen2.5-0.5B-Instruct-GGUF", guessed: false,
      progress: st === "hashing" ? { done: 159123174, total: 397807936 } : null, others: st === "pf_elsewhere" || st === "pf_listed" ? [mk.pfHostile ? "<i>x</i>/y" : "myxcoder/xcoder"] : [], more: 0,
      checked_at_ms: st.startsWith("pf_") ? Date.now() : null, can_check: can };
  }
  /** model_source's answer for the mock's models (contract 16): tinyllama found on this computer, the rest not known. */
  function mockSourceOf(model) {
    const typed = mk.typedSources?.[model];
    const st = mk.modelSourceState || (typed ? "typed" : model === "tinyllama:latest" ? "local" : "none");
    if (st === "typed" && typed) return { link: typed.link, found: "typed", text: `From ${typed.words}. You added this source; others see it as your statement.` };
    if (st === "local") return { link: "ollama:library/tinyllama@latest", found: "local", text: "From tinyllama:latest in the Ollama library. Found on this device." };
    if (st === "guess") return { link: "hf:lmstudio-community/Llama-3.2-1B-Instruct-GGUF@main", found: "guess", text: "Probably from lmstudio-community/Llama-3.2-1B-Instruct-GGUF on Hugging Face (from the folder it is in)." };
    return { link: "", found: "none", text: "Not known. Where this file came from isn't recorded on this device." };
  }
  // The contract's test vector (network/src/card_summary.rs and the website's summary.js agree on it).
  const MOCK_SUMMARY = "AVADoQe_884Qvh1w3RjnS8CZZ-TWMJulDV8d3IZkElUxuAARIjNEVWZ3iJmqu8zd7v8AAAGi8phYAAAAAAAAAYagAAAAAAAEk-AMcXdlbjIuNTowLjViBFF3ZW55gB_hrSml0Wn_x4j6Ouuihk2tFstjZn4OEVej3ega3Jaymnz_-JuyCvFkfp4h4A_Om9-sLLXrR_BW0UAaMgsN";
  /** The mock Ollama's models (what the share policy is about). */
  const mockEngineModels = () => ["tinyllama:latest", "llama3.2:1b", ...(mk.extraOllama || [])];
  // This computer's own provider (its libp2p peer id, as the provider's status gives it).
  const MOCK_OWN_PEER = "12D3KooWQvXm4cAsusDEuXRH";
  // The computers that serve each model in the mock (items 3, 4 and 7), as known_providers lists them.
  const MOCK_SERVERS = [
    { model: "tinyllama:latest", id: "12D3KooWM2qsVg5WbR6Asusn2XN7", route: "direct" },
    { model: "tinyllama:latest", id: "12D3KooWSecondTiny99xyz", route: "relayed" },
    { model: "qwen2.5:7b", id: "12D3KooWEzegXr4qcjEW3WT", route: "relayed" },
  ];
  /** A kept answer's receipt as `answer_receipt` reports it: pending for its first 1.5 s. */
  function mockReceipt(r) {
    const settled = Date.now() - r.at_ms > (mk.receiptDelay ?? 1500);
    const st = !settled ? "pending" : r.charge ? "paid" : mk.receiptState || "co_signed";
    return { nonce: r.nonce, state: st, reason: st === "not_co_signed" ? "the peer that answered didn't sign it" : st === "payment_refused" ? mk.refusalReason || "that answer would cost 0.5002 USDC; one answer may cost at most 0.50 USDC" : null, provider: r.provider, model: r.model, tokens: r.tokens, credits: st === "co_signed" ? Math.floor(r.tokens * 2.5) : null, at_ms: r.at_ms, charge: st === "paid" ? r.charge : null };
  }
  // Made cards live in the preview's storage (a reload keeps them, as a restart keeps the real file).
  const MADE_KEY = "oh_mock_made_cards";
  const loadMockMade = () => { try { const v = JSON.parse(localStorage.getItem(MADE_KEY) || "[]"); return Array.isArray(v) ? v : []; } catch { return []; } };
  const saveMockMade = (list) => { try { localStorage.setItem(MADE_KEY, JSON.stringify(list)); } catch { /* no storage */ } };
  function mockMadeCards() {
    // `mk.madeCardsDamaged` / `mk.madeCardsNewer`: the list can't be read, or a newer app wrote it (left as it is).
    if (mk.madeCardsDamaged) return { state: "damaged", note: "Your list of cards can't be read, so cards that work as a key made on this device don't work until it is fixed. It was left as it is. Public and group cards still work.", skipped: 0, cards: [] };
    if (mk.madeCardsNewer) return { state: "newer", note: "Your list of cards was written by a newer version of OpenHydra. Update the app to see it. It was left as it is.", skipped: 0, cards: [] };
    const now = Date.now();
    const cards = loadMockMade().map((m) => {
      const c = m.card, left = c.expires_at - now;
      const holder = !!c.holder_key;
      // A holder card: no link here (card_link answers it), and its state from its status, its expiry
      // and whether its model is still shared with card holders (paused otherwise).
      const scope = ((mk.sharePolicy || {}).scopes || {})[c.model_id];
      const state = !holder ? null : m.access?.status === "cancelled" ? "cancelled" : left <= 0 ? "expired" : scope !== "holder" ? "paused" : "active";
      return { model: c.model_id, kind: holder ? "holder" : c.swarm_public_key ? "private" : "public", swarm: c.swarm_public_key || null, made_at_ms: m.made_at_ms, expires_at_ms: c.expires_at, status: left <= 0 ? "expired" : left < 2 * 86400000 ? "expiring" : "valid",
        magnet: holder ? "" : m.magnet, card: c, access: holder ? { card_id: c.holder_key.slice(0, 8), holder_key: c.holder_key, status: m.access?.status || "active", cancelled_at_ms: m.access?.cancelled_at_ms || null, state } : null,
        // `mk.madeOutOfDate[model] = { out_of_date: [...], now: {...} }`: the model changed since (11 Dec 2026).
        ...(left > 0 && state !== "cancelled" && mk.madeOutOfDate?.[c.model_id] ? mk.madeOutOfDate[c.model_id] : {}),
        // `mk.madeNotServing[model] = "engine_off" | "model_missing"`: this computer doesn't serve it now
        // and that has lasted (run 3, 11 Dec 2026); never on an expired or cancelled card.
        ...(left > 0 && state !== "cancelled" && mk.madeNotServing?.[c.model_id] ? { not_serving: mk.madeNotServing[c.model_id] } : {}) };
    });
    return { state: "ok", note: null, skipped: 0, cards };
  }
  // A plausible verified card for the browser mock (the real one is signed by the agent). A non-empty
  // `swarm` makes it a private (M4, schema 2) card.
  function mockCard(model, swarm) {
    return {
      schema_version: mk.cardToolCalling ? 3 : swarm ? 2 : 1,
      openhydra_peer_id: "oh_mockcard",
      libp2p_peer_id: "12D3KooWMockCardProvider99xyzABCDEF",
      public_key: "00".repeat(32),
      model_id: model,
      canonical_id: model.includes("/") ? model : model.replace(":", "/") + "/int4/mockhash1234",
      weight_hash: "",
      // `mk.cardToolCalling`: "supported" (the card then states it, schema 3); a card never says
      // "not_supported" (review finding 2, 11 Dec 2026).
      capability: { params: "3.0B", context_length: 8192, max_output_tokens: 2048, modalities: ["text"], ...(mk.cardToolCalling ? { tool_calling: mk.cardToolCalling } : {}) },
      pricing_mode: "reciprocal",
      rate_card: null,
      aup_flags: { uncensored: false, nsfw: false },
      region: "us",
      addr_hints: [],
      swarm_public_key: swarm || "",
      // Signed a day ago, good for 30 days (a fixed date went stale and every preview card read "expired").
      signed_at: Date.now() - 24 * 3600 * 1000,
      expires_at: Date.now() + 29 * 24 * 3600 * 1000,
      sig_alg: 1,
      signature: "mock-signature-base64url",
    };
  }
  // Private groups the preview starts with (`mk.demoGroups = false` starts with none, as the UI tests
  // do through localStorage.oh_mock; a test may also set `mk.swarms` itself):
  // - "Family", owned: automatic renewal off, a member asking to be renewed, one renewed by
  //   hand, one with limits, a device added by request code (two rows), and two requests waiting
  //   (one whose invite allows use only, so it is capped; one whose invite allows nothing it asks).
  // - "Studio rig", owned, being restored from a backup.
  // - "Acme lab", a member group in the state `mk.memberState` names (default "offline"; also
  //   "ok", "stranded", "after_backup", "expired", "expired_long", "refused", "behind", "lookup", "lookup_new").
  // - "Book club", a member group still waiting for its owner, with this device's code; its join
  //   ends as `mk.joinState` says ("refused", "expired", "reopen"; default "waiting").
  const MOCK_FAMILY = "5a1f".repeat(16), MOCK_RIG = "9c3e".repeat(16), MOCK_LAB = "e7d2".repeat(16), MOCK_CLUB = "b00c".repeat(16);
  const mockFpOf = (k) => String(k).slice(0, 16).toUpperCase().match(/.{1,4}/g).join(" ");
  /** A device code as the agent shows one (four groups of four), from a seed. */
  const mockCode = (seed) => mockFpOf(mockKeyOf("device:" + seed));
  /** A bundle's device code, as the backend makes it: over every key in it (never copied from the code). */
  // With the group's key: over the keys; without it, over each key AND its role (a relabelled role changes it).
  const mockDeviceCode = (keys, roles = null) => mockCode("dev:" + keys.map((k, i) => (roles ? `${roles[i]}=${k}` : k)).join(","));
  /** The backend's limits check (teams, models): one line of at most 128 characters each, at most 64. "" when fine. */
  function mockLimitsErr(a) {
    for (const [what, list] of [["team", a?.teams], ["model", a?.models]]) {
      if (!Array.isArray(list)) continue;
      const items = [...new Set(list.map((x) => String(x).trim()).filter(Boolean))];
      if (items.some((i) => /[\u0000-\u001f\u007f-\u009f]/.test(i) || [...i].length > 128)) return `a ${what} name must be one line of at most 128 characters`;
      if (items.length > 64) return `at most 64 ${what}s`;
    }
    return "";
  }
  /** A mock code's fields, as URL-safe text (any characters), and back (null: not one of the mock's). */
  const mockEnc = (o) => btoa(unescape(encodeURIComponent(JSON.stringify(o))));
  const mockDec = (t, prefix) => { try { return JSON.parse(decodeURIComponent(escape(atob(String(t).trim().slice(prefix.length))))); } catch { return null; } };
  /** A key's fingerprint as the agent (and the join dialog) shows it: SHA-256, first 8 bytes, in groups of four. */
  async function mockKeyFp(hex) {
    const d = new Uint8Array(await crypto.subtle.digest("SHA-256", new Uint8Array(hex.match(/.{2}/g).map((h) => parseInt(h, 16)))));
    return [...d.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0").toUpperCase()).join("").match(/.{4}/g).join(" ");
  }
  /** A stable 64-hex key from any text (a mock request's key, so a code always shows the same fingerprint). */
  function mockKeyOf(text) {
    let h = 2166136261 >>> 0, out = "";
    for (let round = 0; out.length < 64; round++) {
      for (const ch of String(text) + round) { h ^= ch.charCodeAt(0); h = Math.imul(h, 16777619) >>> 0; }
      out += h.toString(16).padStart(8, "0");
    }
    return out.slice(0, 64);
  }
  const MEMBER_STATES = {
    ok: {},
    offline: { owner_unreachable_since: -3 * 3600000 },
    stranded: { stranded: true },
    after_backup: { joined_after_backup: true, renew_declined: "not approved", renew_failing_since: -2 * 3600000 },
    expired: { credential_expires_at: -2 * 86400000, owner_unreachable_since: -3 * 86400000 },
    expired_long: { credential_expires_at: -12 * 86400000 },
    refused: { renew_declined: "the owner has turned off automatic renewal for this group; ask the owner to renew this device", renew_failing_since: -5 * 3600000 },
    behind: { secret_behind: 2 },
    lookup: { lookup_failing_since: -70 * 60000, secret_behind: 1 },   // after an hour the device also counts itself a step behind
    lookup_new: { lookup_failing_since: -60000 },   // just started: no warning yet
  };
  function mockGroups() {
    const now = Date.now(), day = 86400000;
    const member = (k, label, issued, more = {}) => ({ member_public_key: k, fingerprint: mockFpOf(k), device_code: mockCode(k), member_openhydra_peer_id: "oh_" + k.slice(0, 6), label, issued_at: now - issued * day, expires_at: now + (90 - issued) * day, renewable: true, keys: [k], grant: "member", teams: [], models: [], renew_asked_at: null, renew_allowed: false, ...more });
    const asha = "4b2a".repeat(16), dev = "71c0".repeat(16), mira = "c3d4".repeat(16), tab1 = "d1e2".repeat(16), tab2 = "f3a4".repeat(16);
    return [
      { swarm_public_key: MOCK_FAMILY, fingerprint: mockFpOf(MOCK_FAMILY), label: "Family", role: "owner", created_at: now - 40 * day, backed_up_at: now - 10 * day, backup_stale: false, restoring: false, auto_renew: false, device_code: null,
        members: [
          member(asha, "Asha's laptop", 30, { teams: ["research"], models: ["qwen2.5:7b"] }),
          member(dev, "Dev's desktop", 12, { renewable: false }),   // a guest: never asks to renew
          member("6e7f".repeat(16), "Lee's laptop", 86, { renew_asked_at: now - 2 * day }),
          // Renewed by hand: its request stays recorded until the device renews.
          member(mira, "Mira's phone", 80, { grant: "consume", renew_asked_at: now - 3 * day, renew_allowed: true }),
          // Added from a request code to use and serve: two keys, no device statement, two rows.
          member(tab1, "Studio tablet", 5, { grant: "consume", device_code: mockFpOf(tab1) }),
          member(tab2, "Studio tablet", 5, { grant: "provide", device_code: mockFpOf(tab2) }),
        ], member_count: 6,
        pending: [
          { member_public_key: "e5f6".repeat(16), fingerprint: mockFpOf("e5f6".repeat(16)), device_code: mockCode("pending-1"), label: "Ana's laptop", role: "consume + provide", received_at: now - 20 * 60000, keys: ["e5f6".repeat(16), "e5f7".repeat(16)], invite_allows: "consume", grants: "consume", existing: null },
          { member_public_key: "71c0".repeat(16), fingerprint: mockFpOf("71c0".repeat(16)), device_code: mockCode("71c0".repeat(16)), label: "Dev's desktop", role: "consume", received_at: now - 45 * 60000, keys: ["71c0".repeat(16)], invite_allows: "consume", grants: "consume", existing: "guest" },
          { member_public_key: "a9b8".repeat(16), fingerprint: mockFpOf("a9b8".repeat(16)), device_code: mockCode("pending-2"), label: "Old desktop", role: "provide", received_at: now - 3 * 3600000, keys: ["a9b8".repeat(16)], invite_allows: "consume", grants: "", existing: null },
        ],
        revoked_members: [], revoked_count: 0, catalogue: [{ name: "qwen2.5:7b" }, { name: "tinyllama:latest" }], catalogue_version: 3, proposed_models: [], advertised: [] },
      // Restoring: one of the two servers it waits for answered at the last attempt, 40 s ago.
      { swarm_public_key: MOCK_RIG, fingerprint: mockFpOf(MOCK_RIG), label: "Studio rig", role: "owner", created_at: now - 120 * day, backed_up_at: now - 2 * day, backup_stale: false, auto_renew: true, device_code: null,
        restoring: true, restore_heard: { bootstraps: 1, members: 1, at_ms: now - 40000 },
        members: [member("a0b1".repeat(16), "Render box", 20)], member_count: 1, pending: [], revoked_members: [], revoked_count: 0, catalogue: [], catalogue_version: 1, proposed_models: [], advertised: [] },
      { swarm_public_key: MOCK_LAB, fingerprint: mockFpOf(MOCK_LAB), label: "Acme lab", role: "member", created_at: now - 15 * day, credential_expires_at: now + 75 * day, member_can_provide: true, member_can_control: false, control_credential_expires_at: null,
        members: [], member_count: 0, pending: [], catalogue: [{ name: "llama3:latest" }], catalogue_version: 2, auto_renew: null, device_code: mockCode("me"), joined_after_backup: false, advertised: [] },
      { swarm_public_key: MOCK_CLUB, fingerprint: mockFpOf(MOCK_CLUB), label: "Book club", role: "member", created_at: now - day, credential_expires_at: null, member_can_provide: false, member_can_control: false, control_credential_expires_at: null,
        members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, joining: "waiting for the owner to approve", join_ended: false, auto_renew: null, device_code: mockCode("me"), joined_after_backup: false, advertised: [] },
    ];
  }
  /** The groups as `list_swarms` returns them now: what the provider advertises, and "Acme lab" in `mk.memberState`. */
  function mockGroupViews() {
    const now = Date.now();
    return (mk.swarms || []).map((s) => {
      const v = { ...s };
      // While sharing, this computer advertises to a group the models it shares privately with it
      // (Share › a model › "My groups"); `mk.advertised[pk]` overrides (e.g. [] for "not announced yet").
      const pol = mk.sharePolicy || {}, pk = s.swarm_public_key;
      const mine = ["tinyllama:latest", "llama3.2:1b", ...(mk.extraOllama || [])].filter((m) => (pol.mode === "all" || (pol.models || []).includes(m))
        && ((pol.scopes || {})[m] || pol.default_scope || "global") === "private"
        && ((pol.swarms || {})[m]?.length ? pol.swarms[m].includes(pk) : s.role === "owner"));
      v.advertised = mk.provider ? (mk.advertised?.[pk] ?? mine) : [];
      // "Book club"'s join in the state `mk.joinState` names: "waiting" (default), "refused", "expired",
      // "reopen" (ended), "clock", "queue" (still asking). `mk.noJoinEnded` leaves `join_ended` out, as an older backend would.
      if (s.swarm_public_key === MOCK_CLUB && mk.joinState && mk.joinState !== "waiting") {
        v.joining = { refused: "refused: this device isn't on the list for this group", expired: "this invite has expired; ask the owner for a new one", reopen: "open the invite again to join: this request was made by an older OpenHydra", clock: "this device's clock is more than 5 minutes off the owner's; check this device's clock", queue: "the owner has too many requests waiting; asking again later" }[mk.joinState] || v.joining;
        v.join_ended = !["clock", "queue"].includes(mk.joinState);   // those two fix themselves: the app keeps asking
        if (mk.noJoinEnded) delete v.join_ended;
      }
      if (s.swarm_public_key === MOCK_LAB) {
        const st = MEMBER_STATES[mk.memberState || "offline"] || {};
        for (const [k, val] of Object.entries(st)) v[k] = typeof val === "number" && val < 0 ? now + val : val;
      }
      return v;
    });
  }
  /** Fix plan G: the groups the mock local API is reading now, and the last such read (as `swarm_reconnect_state`). */
  const mockReconnect = () => ({ reconnecting: Object.keys(mk.reconnecting || {}), last: mk.lastReconnect || null });
  /** A chat for a model of a group whose list is over 5 minutes old reads the group first (up to 2 s), as the gateway does. */
  function mockReadStaleGroup(model) {
    const g = (mk.swarms || []).find((s) => (s.catalogue || []).some((e) => e.name === model));
    if (!g) return Promise.resolve();
    const pk = g.swarm_public_key, at = (mk.groupReadAt ||= {})[pk] || 0;
    if (Date.now() - at < 300000) return Promise.resolve();
    const started = Date.now();
    (mk.reconnecting ||= {})[pk] = started;
    return new Promise((r) => setTimeout(() => {
      delete mk.reconnecting[pk];
      mk.groupReadAt[pk] = Date.now();
      mk.lastReconnect = { swarm_public_key: pk, started_at_ms: started, ended_at_ms: Date.now(), ok: true };
      r();
    }, 1800));
  }
  function mockSchedule() {
    const day = "F".repeat(24);
    return (mk.schedule ||= { version: 1, enabled: false, timezone: "Asia/Kolkata", week: { mon: day, tue: day, wed: day, thu: day, fri: day, sat: day, sun: day }, rules: { not_on_battery: true, not_while_in_use: true, quiet_minutes: 10, not_when_hot: false, not_in_a_call: false }, light_requests: 1 });
  }
  /** The provider's serve gate, as its status reports it. `mk.hold` ("battery", "in_use", …) tries a rule's hold. */
  function mockGate() {
    if (mk.paused && mk.paused <= Date.now()) mk.paused = undefined;   // a timed pause that ran out
    const paused = mk.paused !== undefined, f = mockSchedule(), now = new Date();
    const letter = f.enabled ? f.week[["sun", "mon", "tue", "wed", "thu", "fri", "sat"][now.getDay()]][now.getHours()] : "F";
    const mode = { F: "full", L: "limited", P: "private_only", O: "off" }[letter];
    const state = mk.stopping ? "stopping" : mk.hold ? "held" : paused ? "paused" : { off: "off_by_schedule", limited: "limited", private_only: "private_only" }[mode] || "open";
    return { state, ...(paused && mk.paused ? { paused_until_ms: mk.paused } : {}), ...(mk.hold ? { hold: mk.hold } : {}), mode, limited_slots: f.light_requests || 1, in_flight: mk.inFlight || 0, schedule_on: !!f.enabled, in_use_unknown: false, timezone: f.timezone };
  }
  // ── App requests of 8 Dec (docs/plans-2026-12-07/app-requests-1208-contract.md) ──
  // Open at sign-in: the system's entry as `mk.loginItem` (default: none). Try others from the
  // console, e.g. `__ohMock.loginItem = { supported: true, enabled: false, elsewhere: "/Volumes/OpenHydra/OpenHydra.app", disabled_by_system: false, note: null }`;
  // `__ohMock.loginError = "permission denied"` makes a change fail.
  const mockLogin = () => ({ supported: true, enabled: false, elsewhere: null, disabled_by_system: false, note: null, ...(mk.loginItem || {}) });
  /** What get_state's `updates` says for these settings (the contract's table). */
  function mockUpdates(s) {
    // Owner, 11 Dec 2026: a private deployment checks too; only the switch decides the automatic check.
    const auto = s.auto_update_check !== false;
    return { automatic: auto, manual: true, why_not: auto ? null : "Automatic checks are off. Use Check now to look for a new version." };
  }
  // What Ollama on this computer reports for the mock's two models (shaped like its real replies to
  // /api/tags and /api/show); any other model isn't there. `mk.factsEngine = "unreachable"` (or
  // "not_supported") tries the other answers; `mk.factsDelay` (ms, default 300) how long it takes.
  const MOCK_FACTS = {
    "tinyllama:latest": { size_bytes: 637700138, parameters: "1B", parameter_count: 1100048384, quantization: "Q4_0", format: "gguf", family: "llama", context_max: 2048, abilities: ["completion"], licence: "Apache License" },
    "llama3.2:1b": { size_bytes: 1321098329, parameters: "1.2B", parameter_count: 1235814432, quantization: "Q8_0", format: "gguf", family: "llama", context_max: 131072, abilities: ["completion", "tools"], licence: "LLAMA 3.2 COMMUNITY LICENSE AGREEMENT", based_on: "Llama 3.2 1B", based_on_by: "Meta Llama", based_on_link: "https://huggingface.co/meta-llama/Llama-3.2-1B" },
  };
  /** The facts a model's name states: parameters ("7b", "0.5B") and a quantisation ("q4_K_M", "awq"). */
  function mockNameFacts(model) {
    const out = {}, p = /(?:^|[^a-z0-9.])(\d+(?:\.\d+)?)([bm])(?![a-z])/i.exec(model), q = /(q\d(?:_[a-z0-9]+)*|awq|gptq|fp8|[48]bit)/i.exec(model);
    if (p) out.parameters = { value: p[1] + p[2].toUpperCase(), source: "name" };
    if (q) out.quantization = { value: q[1].toUpperCase().replace("BIT", "bit"), source: "name" };
    return out;
  }
  function mockFacts(args) {
    const engine = String(args?.engine || ""), model = String(args?.model || "");
    const base = { engine, model, cached: false, detail: null };
    if (!engine) return { ...base, state: "not_local", detail: "Only other peers run this model.", facts: mockNameFacts(model) };
    if (engine !== "ollama" || mk.factsEngine === "not_supported") return { ...base, state: "not_supported", detail: `${engine} can't say anything about its models.`, facts: mockNameFacts(model) };
    if (mk.factsEngine === "unreachable") return { ...base, state: "engine_unreachable", detail: "Ollama didn't answer at http://127.0.0.1:11434.", facts: mockNameFacts(model) };
    const known = MOCK_FACTS[model];
    if (!known) return { ...base, state: "model_not_found", detail: `Ollama answered but doesn't have ${model}.`, facts: mockNameFacts(model) };
    return { ...base, state: "read", facts: Object.fromEntries(Object.entries(known).map(([k, v]) => [k, { value: v, source: "engine" }])) };
  }
  // "Check now" in the preview (Tauri's updater isn't there): `mk.updateCheck` = "none" (default:
  // up to date), "found" (a new version, downloaded in about two seconds) or "error".
  const mockWait = (ms) => new Promise((r) => setTimeout(r, ms));
  const mockUpdater = {
    async check() {
      await mockWait(mk.updateDelay ?? 700);
      if (mk.updateCheck === "error") throw "error sending request for url (https://dl.openhydra.co/updater/latest.json): the name dl.openhydra.co couldn't be looked up";
      if (mk.updateCheck !== "found") return null;
      return { version: "0.3.26", body: "Settings: open at sign-in, keep running when the window closes, and automatic update checks.", async downloadAndInstall() { await mockWait(mk.updateDelay ?? 2000); } };
    },
  };
  // ── Ollama as a system service (Linux, 12 Dec 2026, after the Linux run) ──
  // The backend's words (agent/src/engine_service.rs). `__ohMock.ollamaService = "stopped"` shows the
  // Engines card for a stopped service, "running" one that systemd is starting (Ollama doesn't answer
  // yet), "active" one that is up and answering (Ollama is found, as `systemctl start` then gives; the
  // backend still says "running" for it); `__ohMock.engineNotStarted = true` (with sharing off) is a
  // sharing helper that ended because the service is stopped. Flip it between two presses of Share:
  // Share reads the engines again at once (12 Dec 2026, after the second Linux run).
  const OLLAMA_STOPPED = "Ollama is installed on this device as a system service, and that service is stopped. OpenHydra doesn't start a second copy of Ollama beside it.";
  const mockOllamaService = (st) => (st === "stopped" ? { state: "stopped", text: OLLAMA_STOPPED, command: "sudo systemctl start ollama" }
    : { state: "running", text: "Ollama runs on this device as a system service, which is starting. It shows as running once it answers.", command: null });
  const MOCK_NOT_STARTED = { reason: "service_stopped", engine: "Ollama", text: OLLAMA_STOPPED, command: "sudo systemctl start ollama" };
  // ── Settings › Network (docs/plans-2026-12-09/settings-network-contract.md) ──
  // Try states from the console: `__ohMock.netRestart = { gateway: true, sharing: true }` forces the
  // restart banner; `__ohMock.inFlight = 2` makes "Apply now" ask first; `__ohMock.cancelDialog = true`
  // cancels the native file dialogs; `__ohMock.netFileError = "the file was moved"` breaks the chosen
  // files; `__ohMock.applyError = "…"` makes applying fail. Saving checks the contract's rules.
  const NET_KEYS = { gateway: ["public_network", "bootstraps", "lan_discovery", "network_id", "network_key_file", "allow_peers_file", "allow_swarm_peers", "connection_reversal", "openhydra_relays"], sharing: ["public_network", "bootstraps", "lan_discovery", "network_id", "network_key_file", "allow_peers_file", "allow_swarm_peers", "connection_reversal", "listen_extra", "pcp_gateway", "reannounce_secs", "openhydra_relays"] };
  const mockNetSig = (st, which) => JSON.stringify(NET_KEYS[which].map((k) => st[k] ?? null));
  mk.netRan = mk.netRan || {};
  /** get_state's network_restart: a running helper whose network settings differ from the ones it started with. */
  function mockNetRestart(st) {
    const out = {};
    for (const [which, on] of [["gateway", !!mk.gateway], ["sharing", !!mk.provider]]) {
      if (!on) { delete mk.netRan[which]; out[which] = false; continue; }
      if (mk.netRan[which] == null) mk.netRan[which] = mockNetSig(st, which);   // started with what is saved now
      out[which] = mk.netRan[which] !== mockNetSig(st, which);
    }
    return { ...out, ...(mk.netRestart || {}) };
  }
  /** save_settings' checks of the network settings: the contract's exact errors. */
  function mockNetCheck(st) {
    const cut = (x) => String(x).slice(0, 80);
    if (st.network_id && !/^(?!-)[A-Za-z0-9._-]{1,64}$/.test(st.network_id)) throw "network name: 1–64 letters, digits, '.', '_' or '-', not starting with '-'";
    const le = st.listen_extra || [];
    if (le.length > 8) throw "at most 8 extra listen addresses";
    const seen = new Set();
    for (const a of le) {
      const m = /^\/(ip4|ip6)\/([0-9A-Fa-f.:]+)\/(?:tcp\/(\d+)|udp\/(\d+)\/quic-v1)$/.exec(a);
      if (!m || a.length > 128) throw `listen address isn't like /ip4/0.0.0.0/tcp/4111 or /ip6/::/udp/4111/quic-v1: ${cut(a)}`;
      const port = +(m[3] || m[4]);
      if (port < 1024 || port > 65535 || [4112, 9464, 9465, st.gateway_port ?? 16527].includes(port)) throw `listen address port must be 1024–65535 and not one the app uses itself (4112, 9464, 9465, the local API port): ${cut(a)}`;
      if (seen.has(a) || a === "/ip4/0.0.0.0/tcp/4111" || a === "/ip4/0.0.0.0/udp/4111/quic-v1") throw `listen address is listed twice or is already used: ${cut(a)}`;
      seen.add(a);
    }
    if (st.pcp_gateway && (!/^[0-9A-Fa-f.:]+$/.test(st.pcp_gateway) || /^(0\.0\.0\.0|:*)$/.test(st.pcp_gateway) || /^(22[4-9]|23\d)\.|^ff/i.test(st.pcp_gateway))) throw "router address must be an IP address like 192.168.1.1 or fe80::1";
    const r = st.reannounce_secs ?? 120;
    if (!Number.isInteger(r) || r < 30 || r > 140) throw "re-announce interval must be 30–140 seconds";
  }
  function mockNetFiles() {
    const st = { ...(mk.saved || {}) }, err = mk.netFileError || null;
    return {
      network_key: st.network_key_file ? { path: st.network_key_file, fingerprint: err ? null : "QmNw7Z4pVt2xY8kRb3mLc9aHdF1sQe6uJ5oP0iTgW2rX", error: err } : null,
      allow_peers: st.allow_peers_file ? { path: st.allow_peers_file, peers: err ? null : 3, error: err } : null,
    };
  }
  function mockNetFile(key, path) { mk.saved = { ...(mk.saved || {}), [key]: path }; }
  // Card arrivals the console or a test can hand to the app, as the backend keeps them (card open flow,
  // as built): the page gets each one's check (an ArrivalView), never its text.
  const MOCK_REFUSED = {
    too_long: "Could not read this card. The link is longer than a card can be. Ask for it again, or use the file instead.",
    too_many: "Too many cards arrived at once, so some were ignored. Open the link again if you meant to.",
    queue_full: "5 cards are already waiting, so this one was ignored. Deal with the waiting cards, then open the link again.",
  };
  mk.refuseCard = (code, text) => { mk.refusedCount = { ...(mk.refusedCount || {}), [code]: ((mk.refusedCount || {})[code] || 0) + 1 }; mockEmit("card-refused", { code, text: text ?? (MOCK_REFUSED[code] || ""), count: mk.refusedCount[code] }); };
  /** The check the backend would answer for each kind of arrival. */
  function mockArrivalView(kind) {
    const base = { bytes: 1200, source: "link", check: "ok", message: null, expired_at: null, notes: [] };
    const card = (model = "granite4.1:3b", verdict = "public", more = {}) => ({ ...mockCard(model, verdict === "group" ? "f".repeat(64) : ""), verdict, text: "", ...more });
    const holder = () => card("granite4.1:3b", "holder", { holder_key: "ab12".repeat(16), schema_version: 3, source: "hf:ibm-granite/granite-4.1-3b-GGUF@main", text: "A card that works as a key. Anyone who has this link can use granite4.1:3b on the peer that made it. The owner can see how often this card is used." });
    const n = (code, text, at) => ({ code, text, ...(at ? { at } : {}) });
    const day = Date.now() - 3 * 86400000;
    switch (kind) {
      case "holder": return { ...base, card: holder() };
      case "nokey": return { ...base, card: card("granite4.1:3b", "nokey", { text: "This card is missing its key. Ask the person who sent it for the full link." }) };
      case "group": return { ...base, card: card("granite4.1:3b", "group"), notes: [n("not_member", "Private to a group you are not in. You are not a member, so this card gives you nothing yet. Ask its owner to invite you.")] };
      case "group_unknown": return { ...base, card: card("granite4.1:3b", "group"), notes: [n("group_unknown", "Private to a group. Only its members can use it. Your groups couldn't be read just now, so the app can't tell whether you are one.")] };
      case "held": return { ...base, card: card(), notes: [n("held", "You already have this card.")] };
      case "replaces": return { ...base, card: card(), notes: [n("replaces", "This replaces the card you added on 6 Dec 2026.", day)] };
      case "older": return { ...base, card: card(), notes: [n("older", "You already have a newer card from this peer for granite4.1:3b. Adding this one replaces it with this older one.", day)] };
      case "serves": return { ...base, card: card("tinyllama:latest"), notes: [n("serves", "This device shares tinyllama:latest itself, so it answers requests for tinyllama:latest first. Other peers are used only when it can't.")] };
      case "route_either": return { ...base, card: card(), notes: [n("route_either", "After adding, requests for granite4.1:3b can go to either this card's peer or your other card's peer.")] };
      case "route_key": return { ...base, card: holder(), notes: [n("route_key", "After adding, requests for granite4.1:3b go only to this card's peer. Your other card for granite4.1:3b stops being used.")] };
      case "route_group": return { ...base, card: card("granite4.1:3b", "group"), notes: [n("route_group", "After adding, requests for granite4.1:3b go only to the peers of your group cards for granite4.1:3b, this one included.")] };
      case "route_unused": return { ...base, card: card(), notes: [n("route_unused", "This card won't be used: requests for granite4.1:3b go only to the peer of your card that works as a key for granite4.1:3b, while you keep it.")] };
      case "runs_here": return { ...base, card: card("tinyllama:latest"), notes: [n("runs_here", "This device runs tinyllama:latest but doesn't share it, so OpenHydra doesn't send requests for tinyllama:latest to this device.")] };
      case "same_time": return { ...base, card: card(), notes: [n("same_time", "You already have a different card from this peer for granite4.1:3b, made at the same moment. Adding this one replaces it.", day)] };
      case "repair_key": return { ...base, card: holder(), notes: [n("repair_key", "You have this card, but its key isn't on this device any more, so granite4.1:3b can't be used with it. Add it again to put the key back.")] };
      case "own": return { ...base, card: card(), notes: [n("own", "This is your own model's card. You don't need to add it: your device already uses its own models first.")] };
      case "private_deployment": return { ...base, card: card(), notes: [n("private_deployment", "This app is set to your organisation's private network, so it can't reach this card's peer.")] };
      case "expired": return { ...base, check: "expired", expired_at: Date.now() - 86400000, card: null, message: "Genuine, but this card has expired. Ask the person who sent it for a new card." };
      case "newer": return { ...base, check: "newer", card: null, message: "This card was made by a newer version of OpenHydra. Update the app to add it." };
      case "tampered": return { ...base, check: "tampered", card: null, message: "Not a genuine card. Do not use it. The signature does not match the provider key inside it, so it was changed after it was made." };
      case "path": return { ...base, check: "path", card: null, message: "This card was refused. It names a file path or a username, which a card must never carry. Ask for one made again from the app." };
      case "malformed": return { ...base, check: "malformed", card: null, message: "Could not read this card. The link is damaged or cut short. Ask for it again, or use the file instead." };
      default: return { ...base, card: card() };   // "public": a new card, no notes
    }
  }
  mk.arriveCard = (kind = "public") => {
    const q = (mk.cardQueue ||= []);
    if (q.length >= 5) { mk.refuseCard("queue_full"); return null; }
    const id = Math.floor(Math.random() * 2 ** 53);   // as the backend: random, never a counter
    q.push({ id, view: { ...mockArrivalView(kind), id } });
    mockEmit("card-opened", { id, bytes: 1200 });
    return id;
  };
  // ── Models › Discover (contract docs/plans-2026-12-11/discover-contract.md) ──
  // Real results for "qwen2.5" of 16 Dec 2026; the preview contacts nobody. A state chooses an answer:
  //   mk.dcHf / mk.dcPf ("unreachable", "busy", "bad_answer"): a search's; mk.dcCheck[repo]: a Check's;
  //   mk.dcMagnet ("no_app", "terms", "failed"), mk.dcFile ("mismatch", "incomplete", "failed",
  //   "cancelled"), mk.dcAdd ("name_taken", "no_room", "not_answering", "failed", "already").
  //   mk.discoverTool: the in-app download (stage 2): unset = "unavailable", as on a computer its tool
  //   has no files for; "needs_setup" or "ready" shows its steps with a pretend download.
  //   mk.discoverAsks: Windows may ask about Python during the next swarm download.
  //   mk.dcSetup: why setting it up fails; mk.dcDownload: what pressing Download answers instead;
  //   mk.dcDownloads: the downloads of this run, for a page drawn anew. mk.dcChecked: the versions
  //   ("repo lowercase\u0000version") checked in this run, as the backend's `here`; take one out for a
  //   file that changed or went since.
  // mk.dcDelay (ms) an answer takes; mk.dcLog records [command, args]. mk.dcHostile: markup in names;
  // mk.dcMany: that many more models in a Hugging Face search.
  // States the review of 17 Dec 2026 found missing (18 Dec): mk.dcGated: Hugging Face hides the
  // model's fingerprints (a licence to accept there); "terms" also Pirate Face's own licence note.
  // mk.dcHfModel: what Hugging Face answers for the dialog ("not_listed", "unreachable"): the versions
  // are then Pirate Face's. mk.dcVision: a GGUF repository with an image part. mk.dcCancelLate (ms):
  // how long a cancelled download goes on telling "running" before "cancelled" (the tool's moment to
  // end). mk.dcSetupMs: how long set-up takes; cancelling it ("discover_cancel" with setup) stops it.
  // mk.dcUnchecked: Hugging Face can't be asked to check a download (kept unchecked: "Check again",
  // "Remove what was downloaded"); mk.dcKept: the versions so kept.
  // mk.dcPipe[repo]: another pipeline tag for a row (null: none given).
  // Rows carry Hugging Face's pipeline tag: search "flux" for an image model, "vl" for one that reads
  // images.
  const DC = [
    ["Qwen/Qwen2.5-1.5B-Instruct-GGUF", 1214640, "gguf", "apache-2.0", [["Q4_K_M", 1.12, 1], ["Q5_K_M", 1.29, 0], ["Q8_0", 1.89, 0]], 4],
    ["Qwen/Qwen2.5-0.5B-Instruct-GGUF", 814884, "gguf", "apache-2.0", [["Q4_K_M", 0.49, 1], ["Q5_K_M", 0.52, 1], ["Q8_0", 0.68, 1]], 1, "check"],
    ["Qwen/Qwen2.5-3B-Instruct-GGUF", 521788, "gguf", "other", [["Q4_K_M", 2.1, 0]], null],
    ["Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", 184815, "gguf", "apache-2.0", [["Q4_K_M", 1.12, 1], ["Q5_K_M", 1.29, 0], ["Q8_0", 1.89, 0]], 3],
    ["Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", 550759, "gguf", "apache-2.0", [["Q4_K_M", 4.68, 1], ["Q5_K_M", 5.44, 0], ["Q8_0", 8.1, 0]], 1, "check"],
    ["mlx-community/Qwen2.5-0.5B-Instruct-4bit", 15395, "mlx", "apache-2.0", [["All files", 0.29, 1]], 3],
    ["Qwen/Qwen2.5-7B-Instruct", 4829243, "safetensors", "apache-2.0", [["All files", 15.24, 1, 4]], 8],
    ["Qwen/Qwen2.5-0.5B-Instruct", 3487062, "safetensors", "apache-2.0", [["All files", 1.0, 1]], 8],
    ["Qwen/Qwen2.5-1.5B-Instruct", 3415995, "safetensors", "apache-2.0", [["All files", 3.1, 1]], 9],
    ["Qwen/Qwen2.5-VL-7B-Instruct", 2940192, "safetensors", "apache-2.0", [["All files", 16.6, 1, 5]], 4],
    ["Qwen/Qwen2.5-3B-Instruct", 2162354, "safetensors", "other", [["All files", 6.18, 0, 2]], null],
    ["unsloth/FLUX.2-klein-4B-GGUF", 547432, "gguf", "apache-2.0", [["Q4_K_M", 2.6, 1], ["Q8_0", 4.3, 0]], 2],
    ["adithya-balaji/FLUX.2-klein-4B-GGUF", 1893, "gguf", "apache-2.0", [["Q4_K_M", 2.6, 1]], 1],
    ["meta-llama/Llama-3.2-1B-Instruct", 1571083, "safetensors", "llama3.2", [["All files", 2.47, 1]], 4],
    // Decision models (real names and tags of 18 Dec 2026; search "decision").
    ["t-tech/T-Decision-1-4B-GGUF", 7684, "gguf", "apache-2.0", [["Q4_K_M", 2.5, 1]], 2],
    ["farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit", 194040, "gguf", "apache-2.0", [["Q4_K_M", 16.1, 1]], 3],
    ["listeningpost/LP-Decision-4B", 1200, "gguf", "apache-2.0", [["Q4_K_M", 2.4, 0]], null],
  ];
  // The repository tag `decision-model` (the rest: none); the pipeline tags below as Hugging Face gives them.
  const DC_DECISION = new Set(["t-tech/T-Decision-1-4B-GGUF", "farbodtavakkoli/OTel-2.0-Decision-26B-A4B-4bit"]);
  // Hugging Face's pipeline tag (real ones of 17 Dec 2026); every other row is text-generation.
  const DC_PIPE = { "unsloth/FLUX.2-klein-4B-GGUF": "image-to-image", "adithya-balaji/FLUX.2-klein-4B-GGUF": "text-to-image", "Qwen/Qwen2.5-VL-7B-Instruct": "image-text-to-text", "t-tech/T-Decision-1-4B-GGUF": null, "listeningpost/LP-Decision-4B": null };
  const dcPipe = (repo) => (Object.prototype.hasOwnProperty.call(mk.dcPipe || {}, repo) ? mk.dcPipe[repo] : Object.prototype.hasOwnProperty.call(DC_PIPE, repo) ? DC_PIPE[repo] : "text-generation");
  // Found only by Pirate Face's search (Windows run, 18 Dec 2026): Hugging Face's search for "flux"
  // didn't list it; Hugging Face tags it text-to-image. Listed only with `mk.dcPfOnly`.
  const DC_PF_ONLY = new Set(["adithya-balaji/FLUX.2-klein-4B-GGUF"]);
  const dcRunning = new Map();
  const KEPT_AT = (repo) => `/Users/you/.cache/huggingface/hub/models--${String(repo).replace("/", "--")}/snapshots/0123456789abcdef0123456789abcdef01234567`;
  let dcSetupStop = false;
  const dcFind = (repo) => DC.find((r) => r[0].toLowerCase() === String(repo).toLowerCase());
  const dcVersions = (r, asked) => r[4].map(([label, gb, onPf, parts = 1], i) => ({ id: label === "All files" ? "all" : label, label, size: Math.round(gb * 1e9), parts, on_pf: asked ? !!onPf : null, seeders: asked && onPf && i === 0 ? r[5] : null,
    // As the pinned tool does it: a torrent of one file (each GGUF version) comes from Hugging Face.
    swarm: asked && onPf && mk.dcMagnet !== "terms" ? r[2] !== "gguf" : null,
    // mk.dcHere[repo]: the versions on this computer from before.
    here: !!asked && (!!mk.dcHere?.[r[0]]?.includes(label) || !!mk.dcChecked?.has(r[0].toLowerCase() + "\u0000" + (label === "All files" ? "all" : label))),
    // Every file has Hugging Face's own fingerprint: only then is it downloaded in the app.
    checkable: !mk.dcGated && !mk.dcHfModel && mock("get_state").settings.discover_hf !== false }));
  function mockDiscover(cmd, args) {
    (mk.dcLog ||= []).push([cmd, args || {}]);
    const st = mock("get_state").settings, priv = st.public_network === false, hf = st.discover_hf !== false, pf = st.discover_pf !== false;
    const later = (v) => mockWait(mk.dcDelay ?? 250).then(() => v);
    const r = dcFind(args?.repo), key = String(args?.repo).toLowerCase() + "\u0000" + args?.version;
    const match = () => { const w = String(args?.query || "").toLowerCase().split(/\s+/).filter(Boolean); return DC.filter((x) => w.every((y) => x[0].toLowerCase().includes(y))); };
    const gate = (sw) => (priv ? "private_deployment" : !sw ? "off" : "");
    const cut = (total, emit, done, ms = 130, steps = 12) => new Promise((res) => {
      let i = 0; const job = { stop: false }; dcRunning.set(key, job);
      const tick = () => { if (job.stop) { dcRunning.delete(key); return res({ state: "cancelled", why: "", model: null }); } if (i > steps) { dcRunning.delete(key); return res(done()); } emit(Math.round((total * i) / steps)); i++; setTimeout(tick, mk.dcDelay === 0 ? 0 : ms); };
      tick();
    });
    switch (cmd) {
      case "discover_search_hf": { const no = gate(hf) || mk.dcHf; return later(no ? { state: no, rows: [] } : { state: "ok", rows: [...(mk.dcHostile ? [{ repo: "<img src=x>/evil", downloads: 1, license: "mit", format: "gguf", pipeline: "text-generation" }, { repo: "a/b", downloads: 5, license: "<b>boom</b>", format: "gguf", pipeline: "text-generation" }] : []), ...Array.from({ length: mk.dcMany || 0 }, (_, i) => ({ repo: `many/m${i}-GGUF`, downloads: 1000 - i, license: "mit", format: "gguf", pipeline: "text-generation" })), ...match().filter((x) => !DC_PF_ONLY.has(x[0])).map(([repo, downloads, format, license]) => ({ repo, downloads, license, format, pipeline: dcPipe(repo), decision: DC_DECISION.has(repo) }))] }); }
      // Hugging Face's most downloaded models the app can use, for the tab before anyone types (18 Dec
      // 2026): the search's shape, never Pirate Face's. The preview's list is the GGUF models above,
      // most downloaded first (not Hugging Face's real list); mk.dcPopular ("unreachable", "busy",
      // "bad_answer") answers a failure instead, mk.dcPopMany adds that many more rows.
      case "discover_popular": { const no = gate(hf) || mk.dcPopular; return later(no ? { state: no, rows: [] } : { state: "ok", rows: [...(mk.dcHostile ? [{ repo: "<img src=x>/evil", downloads: 1, license: "mit", format: "gguf", pipeline: "text-generation" }, { repo: "a/b", downloads: 5, license: "<b>boom</b>", format: "gguf", pipeline: "text-generation" }] : []), ...DC.filter((x) => x[2] === "gguf" && !DC_PF_ONLY.has(x[0])).sort((a, b) => b[1] - a[1]).map(([repo, downloads, format, license]) => ({ repo, downloads, license, format, pipeline: dcPipe(repo), decision: DC_DECISION.has(repo) })), ...Array.from({ length: mk.dcPopMany || 0 }, (_, i) => ({ repo: `popular/p${i}-GGUF`, downloads: 500 - i, license: "mit", format: "gguf", pipeline: "text-generation", decision: false }))] }); }
      case "discover_search_pf": { const no = gate(pf) || mk.dcPf; return later(no ? { state: no, rows: [] } : { state: "ok", rows: match().filter((x) => x[5] && x[6] !== "check" && (mk.dcPfOnly || !DC_PF_ONLY.has(x[0]))).map((x) => ({ repo: x[0], seeders: x[5], size: Math.round(x[4].reduce((a, v) => a + v[1], 0) * 1e9) })) }); }
      case "discover_files": { const no = gate(hf) || mk.dcFiles; return later(no || !r ? { repo: args?.repo, state: no || "not_listed", format: null, versions: [] } : { repo: r[0], state: "ok", format: r[2], versions: dcVersions(r, false) }); }
      case "discover_check": { const no = gate(pf) || mk.dcCheck?.[args?.repo]; return later(no ? { state: no, seeders: null } : r?.[5] ? { state: "ok", seeders: r[5] } : { state: "not_listed", seeders: null }); }
      case "discover_model": {
        if (priv || !r) return later({ repo: args?.repo, hf: priv ? "private_deployment" : "not_listed", pf: priv ? "private_deployment" : "not_listed", format: null, versions: [], terms: null, gated: false, vision: false });
        const hfSays = !hf ? "off" : mk.dcHfModel || "ok", sized = hfSays === "ok";
        // Without Hugging Face's list: the versions Pirate Face has, sizes not known.
        const vs = dcVersions(r, pf && !mk.dcPf).filter((v) => sized || v.on_pf).map((v) => (sized ? v : { ...v, size: null }));
        const terms = mk.dcMagnet === "terms" || mk.dcGated === "terms" ? (mk.dcGated ? "Llama 3.2 Community License" : "Gemma Terms of Use") : null;
        // What Hugging Face says the model is (the backend asks GET /api/models/<repo> when no search of
        // this run said it, 18 Dec 2026): only when it was asked and answered. `mk.dcKind = false`: its
        // answer didn't come; `mk.dcOldModel`: an older backend, without these fields.
        const kind = hfSays === "ok" && mk.dcKind !== false ? { pipeline: dcPipe(r[0]), decision: DC_DECISION.has(r[0]), kind_known: true } : { pipeline: null, decision: false, kind_known: false };
        return later({ repo: r[0], hf: hfSays, pf: !pf ? "off" : mk.dcPf || (r[5] ? "ok" : "not_listed"), format: r[2], versions: vs.map((v) => (terms ? { ...v, swarm: null } : v)), terms, gated: !!mk.dcGated, vision: !!mk.dcVision, ...(mk.dcOldModel ? {} : kind) });
      }
      case "discover_magnet": case "discover_open_magnet": {
        const open = cmd === "discover_open_magnet", v = r && dcVersions(r, true).find((x) => x.id === args?.version);
        const WHY = { no_app: "No app on this device opens torrent links.", terms: "Its licence, Gemma Terms of Use, must be accepted on Pirate Face first.", failed: "Couldn't reach Pirate Face. Try again later.", not_listed: "Pirate Face doesn't have this version.", private_deployment: "Pirate Face is never contacted in a private deployment." };
        const no = priv ? "private_deployment" : !v?.on_pf ? "not_listed" : mk.dcMagnet === "no_app" && !open ? "" : mk.dcMagnet || "";
        return later(no ? { state: no, magnet: null, why: WHY[no] || "" } : { state: open ? "opened" : "ok", magnet: open ? null : "magnet:?xt=urn:btih:0000000000000000000000000000000000000000&dn=preview", why: "" });
      }
      case "discover_choose_file": {
        const WHY = { mismatch: "This isn't the file Hugging Face publishes: its fingerprint is different, so it wasn't accepted. It may be damaged, changed or still downloading. Nothing was moved or deleted.", incomplete: "This file is smaller than the one Hugging Face publishes, so it wasn't accepted. It may still be downloading. Nothing was moved or deleted.", failed: "Couldn't reach Hugging Face to check the file. Try again.", private_deployment: "Nothing is checked with Hugging Face in a private deployment." };
        const no = priv ? "private_deployment" : mk.dcFile || "";
        if (no && no !== "mismatch") return later({ state: no, why: WHY[no] || "" });
        const total = dcVersions(r, true).find((x) => x.id === args?.version)?.size || 0;
        return cut(total, (done) => mockEmit("discover-file-changed", { repo: args.repo, version: args.version, state: "checking", done, total }), () => { if (!no) (mk.dcChecked ||= new Set()).add(key); else mk.dcChecked?.delete(key); return { state: no || "done", why: WHY[no] || "" }; });
      }
      case "discover_add": {
        const name = `hf.co/${r?.[0]}:${args?.version}`;
        const WHY = { name_taken: `Ollama already has a model named ${name} with a different file. Nothing was changed.`, no_room: "Ollama makes its own copy, which needs 2.2 GB free. This disk has 0.9 GB.", not_answering: "Ollama isn't answering on this device. Start it, then try again.", failed: "Ollama didn't add it: unsupported architecture." };
        if (mk.dcAdd && mk.dcAdd !== "already") return later({ state: mk.dcAdd, model: null, why: WHY[mk.dcAdd] || "" });
        // mk.dcAddName: Ollama had the name spelled otherwise (18 Dec 2026), said with mk.dcAddWhy.
        const named = mk.dcAddName || name;
        const total = dcVersions(r, true).find((x) => x.id === args?.version)?.size || 0;
        return cut(total, (done) => mockEmit("discover-add-changed", { repo: args.repo, version: args.version, state: "copying", done, total }), () => { mk.extraOllama = [...new Set([...(mk.extraOllama || []), named])]; return { state: mk.dcAdd || "done", model: named, why: mk.dcAddWhy || "" }; });
      }
      case "discover_download_status": return { state: mk.discoverTool || "unavailable", why: "", downloads: mk.dcDownloads || [], asks_python: !!mk.discoverAsks };
      case "discover_setup": {
        if (!mk.discoverTool) return { state: "unavailable" };
        if (mk.dcSetup) return later({ state: "needs_setup", why: mk.dcSetup });
        dcSetupStop = false;
        const step = () => mockWait(mk.dcSetupMs ?? 0);
        return later(0).then(() => { mockEmit("discover-setup-changed", { step: 1 }); return step(); }).then(() => { if (dcSetupStop) return { state: "needs_setup", why: "Stopped." }; mockEmit("discover-setup-changed", { step: 2 }); mk.discoverTool = "ready"; return later({ state: "ready" }); });
      }
      case "discover_download": {
        if (mk.discoverTool !== "ready") return { state: mk.discoverTool || "unavailable" };
        // mk.dcUnchecked: Hugging Face can't be asked to check what arrives (it is kept, unchecked);
        // a download kept so is checked first ("Check again" with check_only: only that).
        const kept = (mk.dcKept ||= new Set());
        if (kept.has(key) || args?.checkOnly) {
          const ev0 = (o) => mockEmit("discover-changed", { repo: args.repo, version: args.version, total: 1, done: 1, speed: null, eta: null, via: "", from_swarm: 0, from_hf: 1, had: 0, hf_why: null, why: "", kept: "", ...o });
          if (!kept.has(key)) { later(0).then(() => ev0({ state: "failed", why: "Nothing downloaded for this version is kept here any more. Press Download." })); return { state: "queued" }; }
          // `mk.dcRecheckWhy`: the check refuses a file (it isn't the one Hugging Face publishes; the backend removes it).
          if (mk.dcRecheckWhy) { later(0).then(() => { kept.delete(key); ev0({ state: "failed", why: mk.dcRecheckWhy }); }); return { state: "queued" }; }
          later(0).then(() => { if (mk.dcUnchecked) ev0({ state: "unchecked", why: "It is downloaded, but Hugging Face couldn't be asked to check it, so OpenHydra doesn't use it yet.", kept: KEPT_AT(args.repo) }); else { kept.delete(key); (mk.dcChecked ||= new Set()).add(key); ev0({ state: "done" }); } });
          return { state: "queued" };
        }
        if (mk.dcDownload) return mk.dcDownload;
        if (mk.dcHold) return { state: "queued" };   // a test sends the events itself (mk.dcEmit)
        const v = dcVersions(r, true).find((x) => x.id === args?.version), total = v?.size || 0, sw = v?.swarm === true && args?.share !== false, via = sw ? "swarm" : "hf";
        const ev = (o) => mockEmit("discover-changed", { repo: args.repo, version: args.version, total, done: null, speed: null, eta: null, via: "", from_swarm: 0, from_hf: 0, had: 0, hf_why: null, why: "", ...o });
        cut(total, (done) => ev({ state: done || !sw ? "running" : "finding", done, via, speed: done ? 9400000 : null, eta: done ? Math.round((total - done) / 9400000) : null }), () => {
          if (mk.dcUnchecked) { kept.add(key); ev({ state: "waiting_check", done: total, why: "Downloaded. Waiting for Hugging Face to check it…" }); ev({ state: "unchecked", done: total, why: "It is downloaded, but Hugging Face couldn't be asked to check it, so OpenHydra doesn't use it yet.", kept: KEPT_AT(args.repo) }); return; }
          (mk.dcChecked ||= new Set()).add(key); ev({ state: "done", done: total, from_swarm: sw ? v.parts : 0, from_hf: sw ? 0 : v.parts, hf_why: null });
        }, 400, 40).then((x) => {
          if (x?.state !== "cancelled") return;
          // The tool takes a moment to end: as the app's, it says nothing more until it has.
          if (mk.dcCancelLate) mockWait(mk.dcCancelLate).then(() => ev({ state: "cancelled" })); else ev({ state: "cancelled" });
        });
        return { state: "queued" };
      }
      // mk.dcRows: the engines' rows instead of those for mk.installedEngines; mk.dcLm: what adding to LM
      // Studio answers ("name_taken", "no_room", "only_copy", "no_server", "not_seen", "failed",
      // "already"); mk.dcLlama: what running llama.cpp answers ("foreign", "port_taken", "failed").
      case "discover_engines": {
        const has = (e) => (mk.installedEngines || []).includes(e), v = r && dcVersions(r, true).find((x) => x.id === args?.version);
        if (mk.dcRows) return mk.dcRows;
        return r?.[2] !== "gguf" ? [] : [...(has("lm-studio") && v?.parts === 1 ? [{ id: "lm-studio", how: "link", command: null }] : []), ...(has("llama.cpp") ? [{ id: "llama.cpp", how: "", command: null }] : [])];
      }
      case "discover_add_lmstudio": {
        const name = r?.[0].split("/")[1].toLowerCase().replace(/-gguf$/, "");
        const WHY = { name_taken: "LM Studio already has a different file under this name. Nothing was changed.", no_room: "LM Studio needs its own copy here, which takes 2.2 GB free. This disk has 0.9 GB.", only_copy: "LM Studio can't use this file where it is. It needs its own copy.", no_server: "LM Studio has it, but its server couldn't be started. Start it in LM Studio, under Developer, and the model appears here.", not_seen: "LM Studio has it, but its server doesn't list it yet. Load the model in LM Studio, and it appears here.", failed: "LM Studio said it was added, but the link it made doesn't lead to the file. It was taken away again." };
        const st = mk.dcLm === "only_copy" && args?.copy ? "done" : mk.dcLm || "done", there = ["done", "already", "no_server", "not_seen"].includes(st);
        // mk.dcLmWait: it waits for another addition first (one at a time); mk.dcLmWhy: a done with something to know.
        if (mk.dcLmWait) mockEmit("discover-add-changed", { repo: args.repo, version: args.version, state: "waiting", why: "Waiting for another model to be added to LM Studio first." });
        return cut(1, () => {}, () => { if (["done", "already"].includes(st)) { mk.runningEngines = [...new Set([...(mk.runningEngines || ["ollama"]), "lm-studio"])]; mk.otherModels = { ...mk.otherModels, "lm-studio": [...new Set([...(mk.otherModels?.["lm-studio"] || []), name])] }; } return { state: st, model: there ? name : null, why: WHY[st] || (st === "done" ? mk.dcLmWhy || "" : "") }; });
      }
      case "discover_run": {
        const file = r && `${r[0].split("/")[1].toLowerCase().replace(/-gguf$/, "")}-${String(args?.version).toLowerCase()}`, now = mk.run;
        if (mk.dcLlama) return later({ state: mk.dcLlama, model: mk.dcLlama === "foreign" ? "llama-3.1-8b-instruct-q4_k_m" : "", shared: false, why: { port_taken: "Port 8080, where OpenHydra looks for llama.cpp, is taken by another program.", failed: "This device doesn't have enough free memory for this model. Close other apps, or use a smaller version." }[mk.dcLlama] || "" });
        if (now && now.model !== file && !args.replace) return later({ state: "other", model: now.model, shared: mockOffered(now.model), why: "" });
        mockRun({ state: "starting", model: file, repo: r[0], version: args.version });
        return later(0).then(() => { if (!mk.run) return { state: "stopped", model: "", shared: false, why: "" }; mockRun({ ...mk.run, state: "running" }); return { state: "running", model: file, shared: false, why: "" }; });
      }
      case "discover_remove_download": { const had = mk.dcKept?.delete(key); return later(had ? { state: "removed", why: "" } : { state: "failed", why: "Nothing downloaded for this version is kept here." }); }
      case "discover_cancel": { if (args?.setup) dcSetupStop = true; const j = dcRunning.get(key); if (j) j.stop = true; return !!j || !!args?.setup; }
      default: return null;
    }
  }
  mk.dcEmit = (o) => mockEmit("discover-changed", o);
  // ── Create: what you make, kept on this computer (brief discover-create-settings, 18 Dec 2026) ──
  // The backend keeps the files and an index in ~/.openhydra/created/ (agent/src/created.rs); the
  // preview keeps them in this page only. `created_read` answers the file's raw bytes (an ArrayBuffer),
  // as the backend does. Limits as the backend's: one result up to mk.crMaxBytes (48 MiB), all
  // together up to mk.crFolderMax (2 GB) and 5,000 results; the prompt kept to 2,000 characters.
  // Switches: mk.crRefuse (a save refused with these words), mk.crFail (every created_ command fails
  // with these words: a request that didn't work), mk.crBroken (the next read finds the file gone:
  // refused, and the item left out of the list from then on, as the backend repairs it), mk.crMimeAs
  // (the list gives every item this type), mk.crReadAs (a read answers this instead of the bytes).
  // mk.crLog records [command, args without the bytes].
  const crKept = [];   // newest first: { id, kind, bytes, at_ms, prompt, model, mime, dataUrl }
  const CR_FOLDER = "/Users/you/.openhydra/created";
  const crPublic = ({ dataUrl, ...it }) => (mk.crMimeAs ? { ...it, mime: mk.crMimeAs } : it);
  const crBytes = (url) => { const b = atob(url.slice(url.indexOf(",") + 1)), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };
  const keepOn = () => mock("get_state").settings.keep_created !== false;
  function mockCreated(cmd, args) {
    (mk.crLog ||= []).push([cmd, args?.dataUrl ? { ...args, dataUrl: `<${String(args.dataUrl).length} chars>` } : args || {}]);
    if (mk.crFail) return mockWait(mk.crDelay ?? 0).then(() => { throw mk.crFail; });
    const total = () => crKept.reduce((a, x) => a + x.bytes, 0);
    const find = (id) => crKept.findIndex((x) => x.id === id);
    const idOk = (id) => typeof id === "string" && /^[a-z0-9]{8,40}$/.test(id);
    const run = () => {
      switch (cmd) {
        case "created_save": {
          const kind = args?.kind, url = String(args?.dataUrl || "");
          const m = /^data:((image|audio|video)\/[a-z0-9.+-]+);base64,([A-Za-z0-9+/]+=*)$/i.exec(url);
          if (!["image", "audio", "video"].includes(kind) || !m || m[2].toLowerCase() !== kind) throw "That isn't a picture, sound or clip OpenHydra shows, so it wasn't kept.";
          if (mk.crRefuse) throw mk.crRefuse;
          const bytes = Math.floor((m[3].length * 3) / 4) - (m[3].endsWith("==") ? 2 : m[3].endsWith("=") ? 1 : 0);
          if (!keepOn()) throw "Keep what I make in Create is off, so nothing new is kept.";
          if (bytes > (mk.crMaxBytes ?? 48 * 1048576)) throw `It is larger than ${Math.round((mk.crMaxBytes ?? 48 * 1048576) / 1048576)} MiB, so it wasn't kept.`;
          if (total() + bytes > (mk.crFolderMax ?? 2e9) || crKept.length >= 5000) throw "What you made isn't kept: the folder for Create is full. Delete some results in Create, or all of them in Settings › Privacy and data.";
          const it = { id: Array.from({ length: 20 }, () => "0123456789abcdef"[Math.floor(Math.random() * 16)]).join(""), kind, bytes, at_ms: Date.now(), prompt: String(args?.prompt || "").slice(0, 2000), model: String(args?.model || "").slice(0, 300), mime: m[1].toLowerCase(), dataUrl: url };
          crKept.unshift(it);
          return crPublic(it);
        }
        case "created_list": return { items: crKept.map(crPublic), bytes_total: total(), folder: CR_FOLDER };
        case "created_read": {
          if (!idOk(args?.id)) throw "No such result.";
          const i = find(args.id);
          if (i < 0) throw "This result isn't kept any more.";
          if (mk.crBroken) { mk.crBroken = false; crKept.splice(i, 1); throw "This result's file is missing, so it was taken off the list."; }
          if (mk.crReadAs !== undefined) return mk.crReadAs;   // a test: what a wrong answer would be
          return crBytes(crKept[i].dataUrl);
        }
        case "created_delete": { if (!idOk(args?.id)) throw "No such result."; const i = find(args.id); if (i >= 0) crKept.splice(i, 1); return i >= 0; }
        case "created_clear": { const n = crKept.length; crKept.length = 0; return n; }
        case "created_open_folder": mk.crOpened = (mk.crOpened || 0) + 1; return null;
        default: throw `unknown command ${cmd}`;
      }
    };
    return mockWait(mk.crDelay ?? 0).then(run);
  }
  mk.crForget = () => { crKept.length = 0; };
  // The llama.cpp the app started (mk.run; mk.runAnswers: the answers it is giving when stopped).
  const mockOffered = (m) => { const p = mk.sharePolicy; return !!mk.provider && !!p && (p.mode === "all" || (p.models || []).includes(m)) && (p.scopes?.[m] || p.default_scope) !== "device"; };
  function mockRun(v) {
    mk.run = v;
    const up = v?.state === "running" || v?.state === "finishing";
    mk.runningEngines = [...(mk.runningEngines || ["ollama"]).filter((e) => e !== "llama.cpp"), ...(up ? ["llama.cpp"] : [])];
    mk.otherModels = { ...mk.otherModels, "llama.cpp": up ? [v.model] : [] };
    mockEmit("engine-run-changed", { answers: 0, why: "", repo: "", version: "", model: "", ...(v || { state: "off" }) });
  }
  mk.runEmit = mockRun;
  function mockRunStop(now) {
    if (mk.run && mockOffered(mk.run.model)) {
      mk.sharePolicy = { ...mk.sharePolicy, scopes: { ...mk.sharePolicy.scopes, [mk.run.model]: "device" } };
      if (mk.runAnswers && !now) { mockRun({ ...mk.run, state: "finishing", answers: mk.runAnswers }); return mockWait(5).then(() => (mk.run && mk.runAnswers ? mockRunStop(false) : mk.run ? mockRunStop(true) : { state: "off" })); }
    } else if (mk.run?.state === "finishing" && mk.runAnswers && !now) return mockWait(5).then(() => mockRunStop(false));
    mockRun(null);
    return { state: "off" };
  }
  function mock(cmd, args) {
    // Every call the page made, its arguments as sent (the tests check where a card's key may go). The last 500.
    (mk.callLog ||= []).push([cmd, args === undefined ? "" : JSON.stringify(args, (k, v) => (typeof v === "function" ? undefined : v))]);
    if (mk.callLog.length > 500) mk.callLog.shift();
    if (cmd === "network_files") return mockNetFiles();
    // "Check they answer": the saved list as the helpers would use it. `mk.bootCheck` = a test's own
    // rows; `mk.bootCheckError` = the command's error (e.g. "The check took too long and was stopped").
    if (cmd === "check_bootstraps") {
      if (mk.bootCheckError) return mockWait(mk.bootCheckDelay ?? 0).then(() => { throw mk.bootCheckError; });
      if (mk.bootCheck) return mockWait(mk.bootCheckDelay ?? 0).then(() => mk.bootCheck);
      const st = mock("get_state").settings, pub = st.public_network !== false;
      const listed = (st.bootstraps || []).map((a) => ({ address: a, built_in: false }));
      const rows = listed.map(({ address }, i) => /^\/dns/.test(address)
        ? { address, status: "no_answer", ms: 2, detail: "this address needs a name looked up, which the check doesn't do: give its IP address", built_in: false }
        : { address, status: i % 2 ? "no_answer" : "answered", ms: i % 2 ? 5000 : 84 + i * 31, detail: i % 2 ? "no answer in time" : null, built_in: false });
      if (pub) rows.unshift({ address: "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wMockBootstrapUS", status: "answered", ms: 212, detail: null, built_in: true });
      return mockWait(mk.bootCheckDelay ?? 900).then(() => rows);
    }
    if (cmd === "network_key_make") { if (mk.cancelDialog) return null; if (mk.netKeyError) throw `Couldn't make the network key: ${mk.netKeyError}`; mockNetFile("network_key_file", "/Users/me/openhydra-network.key"); return { path: "/Users/me/openhydra-network.key", fingerprint: "QmNw7Z4pVt2xY8kRb3mLc9aHdF1sQe6uJ5oP0iTgW2rX" }; }
    if (cmd === "network_key_load") { if (mk.cancelDialog) return null; if (mk.netKeyError) throw `That file isn't a private network key: ${mk.netKeyError}`; mockNetFile("network_key_file", "/Volumes/Shared/openhydra-network.key"); return { path: "/Volumes/Shared/openhydra-network.key", fingerprint: "QmNw7Z4pVt2xY8kRb3mLc9aHdF1sQe6uJ5oP0iTgW2rX" }; }
    if (cmd === "allow_peers_load") { if (mk.cancelDialog) return null; if (mk.peersError) throw `That file isn't a list of peer ids: ${mk.peersError}`; mockNetFile("allow_peers_file", "/Users/me/allowed-peers.txt"); return { path: "/Users/me/allowed-peers.txt", peers: 3 }; }
    if (cmd === "network_file_clear") {
      const which = args?.which;
      if (which !== "network_key" && which !== "allow_peers") throw `unknown file: ${which}`;
      if (mk.declineNative) throw "Cancelled";
      mockNetFile(which === "network_key" ? "network_key_file" : "allow_peers_file", "");
      return null;
    }
    if (cmd === "apply_network_settings") {
      if (mk.applyError) throw mk.applyError;
      const st = mock("get_state").settings, need = mockNetRestart(st);
      if (need.sharing && (mk.inFlight || 0) > 0 && !args?.force) return { gateway: false, sharing: false, finishing: mk.inFlight };
      delete mk.netRestart;
      const out = { gateway: !!need.gateway && !!mk.gateway, sharing: !!need.sharing && !!mk.provider, finishing: 0 };
      if (out.gateway) mk.netRan.gateway = mockNetSig(st, "gateway");
      if (out.sharing) { mk.netRan.sharing = mockNetSig(st, "sharing"); mk.inFlight = 0; }
      return out;
    }
    if (cmd === "login_item_status") return mockLogin();
    if (cmd === "set_login_item") {
      const on = !!args?.enabled, l = mockLogin();
      if (mk.loginError) throw `Couldn't ${on ? "add OpenHydra to" : "remove OpenHydra from"} the apps that open when you sign in: ${mk.loginError}`;
      if (!l.supported) throw `Couldn't ${on ? "add OpenHydra to" : "remove OpenHydra from"} the apps that open when you sign in: ${l.note || "this copy of the app can't be added"}`;
      mk.loginItem = { ...l, enabled: on, elsewhere: null, disabled_by_system: false, note: null };
      return mockLogin();
    }
    if (cmd === "model_facts") return mockWait(mk.factsDelay ?? 300).then(() => mockFacts(args));
    // "Weights match the published file" (contract 7). `mk.weightsState` sets every model's state
    // (any state id; default: tinyllama:latest matches, every other model "not_checked"), or
    // `mk.weightsStates[model]` one model's; `mk.weightsDelay` (ms) how long an answer takes.
    // `mk.weightsAsked` records "Check now". Nothing here contacts anyone.
    if (cmd.startsWith("weights_")) (mk.weightsLog ||= []).push(cmd);
    if (cmd === "weights_check") return mockWait(mk.weightsDelay ?? 0).then(() => mockWeightsView(args?.engine, args?.model));
    if (cmd === "weights_checks") return mockWait(mk.weightsDelay ?? 0).then(() => (args?.models || []).slice(0, 256).map(([e, m]) => mockWeightsView(e, m, true)));
    if (cmd === "weights_check_now") {
      const e = args?.engine, m = args?.model;
      (mk.weightsAsked ||= []).push([e, m]);
      if (mk.saved?.public_network === false) return mockWeightsView(e, m, false, "private_deployment");
      const final = mockWeightsState(m) === "not_checked" ? "matches" : mockWeightsState(m);
      const k = e + "\u0000" + m, step = (st, extra = {}) => { (mk.weightsNow ||= {})[k] = { st, ...extra }; };
      step("asking");
      const d = mk.weightsDelay ?? 400;
      setTimeout(() => {
        step("hashing", { done: 0 });
        setTimeout(() => { step("hashing", { done: 159123174 }); setTimeout(() => { step(final); mockEmit("weights-check-changed", { engine: e, model: m }); }, d); }, d);
      }, d);
      return mockWeightsView(e, m);
    }
    if (cmd.startsWith("discover_")) return mockDiscover(cmd, args);
    if (cmd.startsWith("created_")) return mockCreated(cmd, args);
    // Chat with a model of this computer's: "ready" unless sharing is off; mk.chatHere: another answer.
    if (cmd === "chat_here") return { state: mk.chatHere || (mk.provider ? "ready" : "off"), model: null, why: "" };
    if (cmd === "engine_run_status") return mk.run || { state: "off" };
    if (cmd === "engine_run_stop") return mockRunStop(!!args?.now);
    // Pirate Face (contract §7): what a click would answer; nothing is contacted.
    if (cmd.startsWith("pirateface_")) (mk.pfLog ||= []).push(cmd);
    if (cmd === "pirateface_status") {
      const k = String(args?.engine) + "\u0000" + String(args?.model), done = (mk.pfDone ||= {})[k] || {};
      return { lookup: mockPfLookup(args?.engine, args?.model, done.lookup || "not_looked"), check: mockPfCheck(args?.engine, args?.model, done.check || mk.pfCheckBase || "not_checked") };
    }
    if (cmd === "pirateface_lookup") {
      const k = String(args?.engine) + "\u0000" + String(args?.model), st = mk.pfLookupState || "listed";
      if (!pfPrivate()) (mk.pfDone ||= {})[k] = { ...(mk.pfDone[k] || {}), lookup: st };
      return mockWait(mk.pfDelay ?? 0).then(() => mockPfLookup(args?.engine, args?.model, st));
    }
    if (cmd === "pirateface_check") {
      const e = args?.engine, m = args?.model, k = String(e) + "\u0000" + String(m), st = mk.pfCheckState || "pf_listed";
      if (pfPrivate()) return mockPfCheck(e, m, "private_deployment");
      (mk.pfDone ||= {})[k] = { ...(mk.pfDone[k] || {}), check: "hashing" };
      setTimeout(() => { mk.pfDone[k] = { ...mk.pfDone[k], check: st }; mockEmit("pirateface-changed", { engine: e, model: m }); }, mk.pfDelay ?? 300);
      return mockPfCheck(e, m, "hashing");
    }
    if (cmd === "identity_info") return { sharing: { key_file: "~/.openhydra/desktop-provider.key", peer_id: "12D3KooWMockProvider1111111111111111111111111" }, chat: { key_file: "~/.openhydra/desktop-consumer.key", peer_id: "12D3KooWMockConsumer2222222222222222222222222" } };
    if (cmd === "reveal_path") return null;
    if (cmd === "open_external") { window.open(args?.url, "_blank", "noopener"); return null; }
    if (cmd === "confirm_sharing") { mk.sharingConfirmed = true; return null; }
    if (cmd === "start_provider") {
      if (mk.stopping) throw "Sharing is finishing its last answers. Start it again once they are done, or stop it now first.";
      // `mk.declineStart`: the user presses Cancel in the native "Start sharing?" sheet.
      if (mk.declineStart) throw "Cancelled";
      // { confirmSharing: true }: the agreement is recorded only once the sheet is accepted.
      if (args?.confirmSharing) mk.sharingConfirmed = true;
      mk.provider = true; return null;
    }
    // The serve gate (sharing scheduler). `mk.inFlight` answers are being given (set it from the
    // console to try "finishing" states: __ohMock.inFlight = 2).
    if (cmd === "stop_provider") {
      mk.paused = undefined;
      if (mk.provider && mk.inFlight) { mk.stopping = true; setTimeout(() => { if (mk.stopping) { mk.stopping = false; mk.provider = false; mk.inFlight = 0; } }, 6000); return { finishing: mk.inFlight }; }
      mk.provider = false; return { finishing: 0 };
    }
    if (cmd === "stop_provider_now") { mk.provider = false; mk.stopping = false; mk.paused = undefined; mk.inFlight = 0; return null; }
    if (cmd === "pause_sharing") {
      if (!mk.provider || mk.stopping) throw "Start sharing first";
      mk.paused = args?.untilMs ?? 0; return mockGate();
    }
    // The sharing schedule (~/.openhydra/schedule.json). The mock keeps it in memory and works the
    // mode out from this computer's clock, hour by hour (no time zones, no early close).
    if (cmd === "read_schedule") return { schedule: JSON.parse(JSON.stringify(mockSchedule())), system_timezone: "Asia/Kolkata", can_tell: { battery: true, in_use: true, hot: true, in_call: true } };
    if (cmd === "save_schedule") {
      const f = args?.schedule, days = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
      if (!f || f.version !== 1 || !days.every((d) => /^[FOLP]{24}$/.test(f.week?.[d] || ""))) throw "the schedule isn't valid";
      if (!f.timezone) throw "the schedule has no time zone";
      mk.schedule = JSON.parse(JSON.stringify(f)); return null;
    }
    // The Network view. Places are made up here (the real lookup is a list bundled with the app):
    // an address's first number picks the country.
    if (cmd === "ip_places") {
      // `mk.cityList` is the city list's state ("ready" unless set: "fetching", "waiting", "failed", "off").
      const where = [["IN", "AS", "Bengaluru", "Karnataka", 12.97, 77.59], ["US", "NA", "Austin", "Texas", 30.27, -97.74], ["DE", "EU", "Frankfurt am Main", "Hesse", 50.11, 8.68], ["BR", "SA", "São Paulo", "São Paulo", -23.55, -46.63], ["AU", "OC", "Sydney", "New South Wales", -33.87, 151.21], ["NG", "AF", "Lagos", "Lagos", 6.52, 3.38], ["JP", "AS", "Tokyo", "Tokyo", 35.68, 139.69], ["GB", "EU", "London", "England", 51.51, -0.13]];
      const places = {}, cityState = mk.saved?.city_locations === false ? "off" : mk.cityList || "ready";
      // OpenHydra's servers where they really are (Dallas and Germany), so their marks are told apart.
      const servers = { "45.79.190.172": 1, "85.209.48.209": 2 };
      for (const ip of args?.ips || []) { const n = servers[ip] ?? Number(String(ip).split(/[.:]/)[0]); if (!Number.isNaN(n) && !/^(10|127|192)\./.test(ip)) { const [country, continent, city, region, lat, lon] = where[n % where.length]; places[ip] = cityState === "ready" ? { country, continent, city, region, lat, lon } : { country, continent }; } }
      // `mk.manyPeers`' computers (addresses ending .9.9) are spread over the world, a place each.
      for (const ip of Object.keys(places)) { const m = /^(\d+)\.(\d+)\.9\.9$/.exec(ip); if (m && places[ip].city) places[ip] = { ...places[ip], city: `Town ${m[1]}`, lat: -35 + ((+m[1] * 7) % 95), lon: -160 + ((+m[1] * 53 + +m[2]) % 320) }; }
      return { places, data_month: "2026-12", city: { state: cityState, month: cityState === "ready" ? "2026-12" : null, problem: cityState === "failed" ? "db-ip.com couldn't be reached" : null } };
    }
    // Company logos: the mock knows two companies and draws a 1-pixel picture for each.
    // "Hide this logo" / "Show again". `mk.hideLogoError` makes them fail with its sentence.
    if (cmd === "hide_logo" || cmd === "unhide_logo") {
      const org = String(args?.org || "");
      if (!/^(?!\.)[A-Za-z0-9._-]{1,96}$/.test(org)) throw "That isn't an organisation name.";
      if (mk.hideLogoError) throw mk.hideLogoError;
      const hidden = (mk.hiddenLogos ||= new Set());
      const low = org.toLowerCase();
      if (cmd === "hide_logo") { if (hidden.size >= 1000 && !hidden.has(low)) throw "Too many hidden logos. Show some again first."; hidden.add(low); } else { hidden.delete(low); hidden.delete(org); }
      return null;
    }
    // What is hidden, as the backend keeps it: lowercase organisation names, sorted.
    if (cmd === "hidden_logos") return [...(mk.hiddenLogos ||= new Set())].map((o) => o.toLowerCase()).sort();
    if (cmd === "model_logos") {
      if (mk.saved?.model_logos === false) return {};
      if (mk.modelLogos) return mk.modelLogos;   // a test's own answer
      const px = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
      const co = [[/qwen/i, "Qwen"], [/gemma/i, "google"], [/tinyllama/i, "TinyLlama"], [/llama/i, "meta-llama"]];
      // A local model with its own link (an Ollama "hf.co/<org>/…" name) gets its organisation's logo,
      // `from_link: true`: "unsloth" has a picture, "bartowski" (a personal account) none. As the
      // backend, at most 32 new links are found a call; the rest answer from the family list this time.
      mk.logoCalls = (mk.logoCalls || 0) + 1;
      (mk.logoAsks ||= []).push(args?.models || []);   // what each call asked, for tests
      if (mk.logoCallCap && mk.logoCalls > mk.logoCallCap) return new Promise(() => {});   // a test's stop: no answer past the cap
      const found = (mk.logoLinks ||= new Set());
      let budget = mk.logoLinkBudget ?? 32;   // a test sets 0: links never found
      // v2 (settings-network contract, "Added (third round, L5b)"): asks may be `{ name, source, origin }`.
      // `mk.hiddenLogos` (a Set) is what "Hide this logo" hid; `mk.logoFollowers` overrides followers.
      const hidden = (mk.hiddenLogos ||= new Set());
      const famOrg = (m) => (co.find(([rx]) => rx.test(m)) || [])[1] || "";
      const v2 = (org, logo, basis, stated, fromLink = false) => ({ company: org, org, logo, from_link: fromLink, basis, stated });
      const family = (m) => { const o = famOrg(m); return o ? v2(o, o === "meta-llama" || hidden.has(String(o).toLowerCase()) ? null : px, "family", false) : null; };
      const followers = { unsloth: 42773, tinylab: 0, Qwen: 9000, google: 30000, ...(mk.logoFollowers || {}) };
      const personal = new Set(["bartowski", ...(mk.logoPersonal || [])]);
      const ownLinks = new Set(["unsloth/gemma-3-4b-GGUF", ...(mk.ownLogoLinks || [])]);
      const fromLink = (m, src, origin) => {
        const hf = /^(hf|hf-ollama):([A-Za-z0-9][A-Za-z0-9._-]*)\/([A-Za-z0-9._-]+)(@[^\s]*)?$/.exec(src);
        const ol = /^ollama:(?:([a-z0-9._-]+)\/)?([a-z0-9._-]+)(:[^\s]*)?$/i.exec(src);
        if (!hf && !ol) return family(m);   // a link that doesn't parse is ignored
        const repo = hf ? hf[3] : ol[2];
        if (famOrg(m) && famOrg(m) !== famOrg(repo)) return family(m);   // T1: the link doesn't fit the name
        if (ol) return !ol[1] || ol[1] === "library" ? family(m) : v2(ol[1], null, "initials", true);
        const org = hf[2];
        if (hidden.has(String(org).toLowerCase()) || personal.has(org) || (followers[org] ?? 0) < 1000) return v2(org, null, "initials", true);
        return v2(org, px, "source", origin !== "here");
      };
      const picks = () => mock("get_state").model_sources || {};
      const out = {};
      for (const item of args?.models || []) {
        if (item && typeof item === "object") {
          const name = String(item.name || ""), src = String(item.source || ""), origin = item.origin || "";
          if (!name) continue;
          let a;
          if (src) a = fromLink(name, src, origin);
          else if (origin === "card" || origin === "network") {
            const p = Object.prototype.hasOwnProperty.call(picks(), name) ? picks()[name] : null;
            a = !p || p.disagree ? family(name) : p.link ? fromLink(name, p.link, origin) : p.org && !famOrg(name) ? fromLink(name, `hf:${p.org}/${name}`, origin) : family(name);
          } else a = family(name);
          if (a) out[src ? name + "\u0000" + src : name] = a;
          continue;
        }
        const m = item;
        const link = /^hf\.co\/([^/]+)\//i.exec(m) || (ownLinks.has(m) ? /^([^/]+)\//.exec(m) : null);
        if (link && !found.has(m) && budget > 0) { found.add(m); budget--; }
        const a = link && found.has(m) ? (personal.has(link[1]) || hidden.has(link[1].toLowerCase()) ? v2(link[1], null, "initials", false, true) : v2(link[1], px, "source", false, true)) : family(m);
        if (a) out[m] = a;
      }
      return mk.logoLinkBudget != null ? mockWait(1).then(() => out) : out;
    }
    // Coding tools' logos (contract of 9 Dec, last): they ship inside the app as small WebP pictures,
    // so they are answered whatever the "Model logos" setting says, in a private deployment too, and
    // nothing is fetched. An unknown kind is left out.
    if (cmd === "tool_logos") {
      if (mk.toolLogosError) { mk.toolLogosAsked = (mk.toolLogosAsked || 0) + 1; throw mk.toolLogosError; }   // a test's failed read
      const webp = "data:image/webp;base64,UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA";
      // The engines' logos ship the same way, asked for as `engine:<id>` (18 Dec 2026).
      const co = { claude: "Claude Code", codex: "Codex", continue: "Continue", opencode: "OpenCode", pi: "Pi", hermes: "Hermes", "engine:ollama": "Ollama", "engine:lm-studio": "LM Studio", "engine:llama.cpp": "llama.cpp", "engine:vllm": "vLLM", "engine:sglang": "SGLang", "engine:exo": "Exo", "engine:comfyui": "ComfyUI" };
      return Object.fromEntries((args?.kinds || []).filter((k) => Object.prototype.hasOwnProperty.call(co, k)).map((k) => [k, { company: co[k], logo: webp }]));
    }
    if (cmd === "blocked_peers") return [...(mk.blocked ||= [])];
    if (cmd === "block_peer") { if (!/^12D3KooW/.test(args?.peer || "")) throw "That isn't a peer id."; mk.blocked = [...new Set([...(mk.blocked || []), args.peer])].sort(); return [...mk.blocked]; }
    if (cmd === "unblock_peer") { mk.blocked = (mk.blocked || []).filter((p) => p !== args?.peer); return [...mk.blocked]; }
    if (cmd === "disconnect_peer") { if (!mk.provider && !mk.gateway) throw "This device isn't on the network."; mk.gone = [...(mk.gone || []), args?.peer]; return true; }
    if (cmd === "groups_with_peer") return args?.peer === "12D3KooWM2qsVg5WbR6Asusn2XN7" ? [{ label: "Family", fingerprint: "a1b2-c3d4", their_role: "member" }] : [];
    if (cmd === "internet_check") return mk.offline ? { tested: true, ok: false, detail: "The name openhydra.co couldn't be looked up: the internet, or its name service, isn't reachable.", ms: null } : { tested: true, ok: true, detail: "Connected to openhydra.co in 41 ms.", ms: 41 };
    if (cmd === "resume_sharing") {
      if (!mk.provider || mk.stopping) throw "Start sharing first";
      mk.paused = undefined; return mockGate();
    }
    if (cmd === "start_gateway") { mk.gateway = true; return null; }
    if (cmd === "stop_gateway") { mk.gateway = false; return null; }
    if (cmd === "save_settings") {
      if (mk.saveError) throw mk.saveError;
      if (args?.settings) {
        mockNetCheck(args.settings);
        mk.settingsUnreadable = false;   // a save replaces the unreadable file
        const kept = { network_key_file: mk.saved?.network_key_file || "", allow_peers_file: mk.saved?.allow_peers_file || "" };   // set by the file commands only
        mk.saved = { ...args.settings, ...kept }; delete mk.saved.sharing_enabled; delete mk.saved.shared_models; delete mk.saved.sharing_confirmed; delete mk.saved.search_url;
      }
      return null;
    }
    if (cmd === "save_share_policy") {
      // `mk.saveGate` (a promise): the save waits for it, as while a native question is open.
      if (mk.saveGate && !args?.__gated) return mk.saveGate.then(() => mock(cmd, { ...args, __gated: true }));
      // As the backend: a new agreement to share an uncensored model is asked about in a native
      // dialog first (`mk.declineNative`: the user says no there).
      mk.policyCalls = [...(mk.policyCalls || []), { policy: JSON.parse(JSON.stringify(args?.policy || null)), choice: args?.choice ?? null }];
      // As the backend's guard (12 Dec 2026, main.rs › guard_share_widening): a scope the page left
      // out keeps the file's, and a wider audience nobody chose in this action is refused.
      const next = mockGuardWidening(mockDropShown(JSON.parse(JSON.stringify(args?.policy || { version: 1, mode: "all", models: [] })), mk.sharePolicy || {}), mk.sharePolicy || {}, args?.choice || {}), had = mk.sharePolicy?.uncensored_consent || {};
      const asked = Object.keys(next.uncensored_consent || {}).filter((m) => !(m in had));
      if (asked.length) { mk.nativeAsked = [...(mk.nativeAsked || []), ...asked]; if (mk.declineNative) throw "Cancelled"; }
      // While sharing runs, a model newly shared with everyone is asked about in "Share with
      // everyone?" (confirm_global) first. `mk.declineGlobal`: the user says Cancel there.
      // As main.rs › global_exposure and exposure_beyond: the models the file names (in `models`, a
      // scope or a consent) that it announces to everyone, and whether "everything" is; a model new in
      // that list is asked about even when "everything" covered it before (live test 18 Dec 2026).
      if (mk.provider) {
        // (A model named as uncensored needs its own agreement too: SharePolicy::announce_globally.)
        const uncensoredOk = (p, m) => !["abliterat", "uncensor", "decensor"].some((w) => String(m).toLowerCase().includes(w)) || hasKey(p?.uncensored_consent, m);
        const announced = (p, m) => { const sc = p?.scopes || {}, gc = p?.global_consent || {}; return uncensoredOk(p, m) && (p?.mode === "all" || (p?.models || []).includes(m)) && (hasKey(sc, m) ? sc[m] : mockVersionOf(p, m) ? mockWrittenScope(p, m) : p?.default_scope || "global") === "global" && (hasKey(sc, m) ? gc[m] != null : p?.default_global_consent != null); };
        const exposure = (p) => ({ all: p?.mode === "all" && (p?.default_scope || "global") === "global" && p?.default_global_consent != null, models: [...new Set([...(p?.models || []), ...Object.keys(p?.scopes || {}), ...Object.keys(p?.global_consent || {})])].filter((m) => announced(p, m)) });
        const was = exposure(mk.sharePolicy), now = exposure(next), newly = now.models.filter((m) => !was.models.includes(m));
        if (newly.length || (now.all && !was.all)) { mk.globalAsked = [...(mk.globalAsked || []), ...newly]; if (mk.declineGlobal) throw "Cancelled"; }
      }
      // A model newly shared with card holders is asked about once ("Let card holders use <model>?").
      // `mk.declineHolder`: the user says Cancel there. Then, as the backend, the "no group" binding
      // is added for a holder model with no group and taken off every other model.
      const holderIn = (p) => Object.entries(p?.scopes || {}).filter(([, v]) => v === "holder").map(([m]) => m);
      const wasH = new Set(holderIn(mk.sharePolicy)), newH = holderIn(next).filter((m) => !wasH.has(m));
      if (newH.length) { mk.holderAsked = [...(mk.holderAsked || []), ...newH]; if (mk.declineHolder) throw "Cancelled"; }
      const NG = "0".repeat(64), sw = { ...(next.swarms || {}) };
      for (const m of Object.keys(sw)) sw[m] = (sw[m] || []).filter((k) => k !== NG);
      for (const m of holderIn(next)) if (!(sw[m] || []).length) sw[m] = [NG];
      for (const m of Object.keys(sw)) if (!sw[m].length) delete sw[m];
      mk.sharePolicy = Object.keys(sw).length || next.swarms ? { ...next, swarms: sw } : next; mk.policySaves = (mk.policySaves || 0) + 1; return null;
    }
    if (cmd === "delete_engine_model") {
      const p = mk.sharePolicy || {}, m = args?.model;
      if (p.mode === "all" || (p.models || []).includes(m)) throw "This model is shared. Switch it off first, then delete it.";
      if (mk.declineNative) throw "Cancelled";
      mk.deletedModels = [...(mk.deletedModels || []), m]; return null;
    }
    // `mk.policyReadsLeft = n`: n more reads answer, then reading fails (as when there is no file to read).
    if (cmd === "read_share_policy") {
      if (mk.policyReadsLeft != null && mk.policyReadsLeft-- <= 0) throw "No such file or directory (os error 2)";
      return mockPolicyView(mk.sharePolicy || { version: 1, mode: "all", models: [] }, mk.detected || []);
    }
    if (cmd === "reset_share_policy") { const sources = mk.sharePolicy?.sources; mk.sharePolicy = { version: 1, mode: "list", models: [], ...(sources ? { sources } : {}) }; return null; }
    // ── M2 `.openhydra` cards (mock) ──
    // While the list can't be read or was written by a newer app, what would change it is refused.
    const LIST_REFUSED = () => (mk.madeCardsNewer ? "Your list of cards was written by a newer version of OpenHydra, so this version can't change it. Update the app."
      : "Your list of cards can't be read, so it wasn't changed. Public and group cards you make still work, but aren't kept in My cards until the list is fixed or started over.");
    if ((mk.madeCardsDamaged || mk.madeCardsNewer) && ((cmd === "export_card" && args?.holder) || cmd === "cancel_made_card" || cmd === "forget_made_card")) return Promise.reject(LIST_REFUSED());
    if (cmd === "export_card") {
      mk.exportArgs = [...(mk.exportArgs || []), { ...args }];
      // As the agent: a card is only for a name an engine on this computer reports (item 10).
      if (args?.model && !mockEngineModels().includes(args.model)) return Promise.reject(`model "${args.model}" is not detected on any local engine — start the engine that serves it, then retry`);
      const model = args?.model || "qwen3:1.7b"; const sw = args?.swarm || ""; const card = mockCard(model, sw);
      // A found or typed source goes on the card by itself (schema 3); a guess only when ticked.
      const src = mockSourceOf(model);
      if (!args?.noSource && src.link && (src.found !== "guess" || args?.includeGuess)) { card.source = src.link; card.schema_version = 3; }
      if (args?.holder) {
        if (((mk.sharePolicy || {}).scopes || {})[model] !== "holder") return Promise.reject("This model isn't shared with card holders. Choose “Only people who hold the card” first.");
        // The public half of the card's key; the key itself never leaves card_link.
        card.holder_key = Array.from({ length: 64 }, () => "0123456789abcdef"[Math.floor(Math.random() * 16)]).join("");
        card.schema_version = 3;
        if (Number(args?.ttlSecs) > 0) card.expires_at = card.signed_at + Number(args.ttlSecs) * 1000;
        mk.exports = [...(mk.exports || []), { model, swarm: null, ttlSecs: args?.ttlSecs, holder: true }];
        saveMockMade([{ card, magnet: "", made_at_ms: Date.now(), access: { status: "active" } }, ...loadMockMade()].slice(0, 200));
        return { card, magnet: "", summary: mk.cardSummaryPlain ? undefined : MOCK_SUMMARY };
      }
      if (Number(args?.ttlSecs) > 0) card.expires_at = card.signed_at + Number(args.ttlSecs) * 1000;
      mk.exports = [...(mk.exports || []), { model, swarm: sw || null, ttlSecs: args?.ttlSecs }];
      // A price on the card: micro-USDC for a million tokens, and the card then says "paid".
      const mic = (t) => Math.round(Number(t || 0) * 1e6);
      if (mic(args?.rateIn) || mic(args?.rateOut)) { card.pricing_mode = "paid"; card.rate_card = { in_per_mtok: mic(args.rateIn), out_per_mtok: mic(args.rateOut), unit: "usdc_micros_per_mtok" }; }
      // As long as a real one (a real link is the signed card as base64 CBOR, about 800 to 1,200
      // characters): the card as base64 JSON. `mk.cardLinkPad` adds that many characters.
      const b64 = btoa(unescape(encodeURIComponent(JSON.stringify(card)))).replace(/\+/g, "-").replace(/\//g, "_");
      const magnet = "openhydra:card:" + (sw ? "priv." : "") + b64 + "A".repeat(Math.max(0, mk.cardLinkPad | 0));
      saveMockMade([{ card, magnet, made_at_ms: Date.now() }, ...loadMockMade()].slice(0, 200));
      return { card, magnet, summary: mk.cardSummaryPlain ? undefined : MOCK_SUMMARY };
    }
    // ── prices (mock): this computer's prices file, and what two made-up computers ask ──
    if (cmd === "read_prices") return JSON.parse(JSON.stringify(mk.prices ||= { version: 1, models: {} }));
    if (cmd === "save_prices") {
      const f = args?.prices || {}, models = {};
      const tidy = (t) => { const x = String(t ?? "").trim(); if (!/^(\d{1,4}(\.\d{0,6})?|\.\d{1,6})$/.test(x || "0")) throw `'${x}' isn't a price: use plain decimals such as 0.10`; return Number(x || 0); };
      // An old `pay_to` (an address on Base) is taken and dropped, as the backend does (prices.rs PriceFile).
      for (const [m, p] of Object.entries(f.models || {})) { const i = tidy(p.in_per_mtok), o = tidy(p.out_per_mtok); if (i || o) models[m] = { in_per_mtok: i.toFixed(6).replace(/0{1,4}$/, ""), out_per_mtok: o.toFixed(6).replace(/0{1,4}$/, "") }; }
      mk.prices = { version: 1, models };
      return JSON.parse(JSON.stringify(mk.prices));
    }
    // ── payment channels (mock): settings, a wallet, channels this computer pays from and is paid by ──
    if (cmd === "channel_settings") return JSON.parse(JSON.stringify(mk.channels ||= { enabled: false, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 }));
    if (cmd === "save_channel_settings") {
      const c = args?.channels || {};
      if (c.enabled && !/\.json$/.test(c.wallet || "")) throw "the wallet file: can't read the wallet file " + (c.wallet || "") + ": No such file or directory (os error 2)";
      if (c.enabled && !/^(https:\/\/|http:\/\/(127\.0\.0\.1|localhost))/.test(c.rpc || "")) throw "the Solana endpoint must be an https:// address (or a local one)";
      mk.channels = { ...c }; return JSON.parse(JSON.stringify(mk.channels));
    }
    // `open_rent_lamports`: what an open locks in rent on this network (the chain's figure; the agent
    // falls back to 1,743,275 when it can't ask). `mk.walletDelayMs`: the wallet read takes that long.
    if (cmd === "channel_wallet") {
      // `sol_to_leave_lamports`: what leaving a channel on one's own takes (B1); `limits`: the
      // Mainnet Beta's caps on mainnet, none on devnet (B4). `mk.walletLamports`: the SOL it holds.
      const mainnet = mk.channels?.network === "mainnet";
      const limits = mainnet ? { max_channel_deposit: 10_000_000, max_wallet_deposit: 25_000_000, max_answer_charge: 500_000, max_price_per_mtok: 50_000_000, max_grace_secs: 172_800 } : { max_channel_deposit: null, max_wallet_deposit: null, max_answer_charge: null, max_price_per_mtok: null, max_grace_secs: null };
      const w = mk.channels?.enabled ? { address: "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU", network: mk.channels.network, lamports: mk.walletLamports ?? 48_250_000, usdc_micros: mk.walletUsdc ?? 20_000_000, open_rent_lamports: mk.openRent ?? 1_743_275, open_rent_live: true, sol_to_leave_lamports: mk.solToLeave ?? 1_110_075, sol_to_leave_live: true, limits, error: null } : null;
      return mk.walletDelayMs ? new Promise((r) => setTimeout(() => r(w), mk.walletDelayMs)) : w;
    }
    // With `claimed`, what each provider has claimed on chain (`c.claimed`, 0 when unset), as the
    // gateway's `?claimed=1` reads it; never otherwise.
    if (cmd === "payment_channels") {
      if (!mk.gateway) return null;
      const rows = (mk.payChannels ||= []).map((c) => { const { claimed, ...rest } = c; return args?.claimed ? { ...rest, claimed: claimed ?? 0 } : rest; });
      // `mk.asideRecords`: records of another network the state file keeps (B3).
      const body = { channels: rows, other_network_records: mk.asideRecords || 0, sol_to_leave_lamports: args?.claimed ? mk.solToLeave ?? 1_110_075 : null, network: mk.channels?.network || "devnet" };
      return mk.channelsDelayMs ? new Promise((r) => setTimeout(() => r(body), mk.channelsDelayMs)) : body;
    }
    if (cmd === "open_payment_channel") {
      if (!mk.gateway) throw "the local API isn't running";
      // `mk.openArgs`: what the page sent, for the tests.
      mk.openArgs = JSON.parse(JSON.stringify(args || {}));
      const micros = Math.round(Number(args?.amount) * 1e6), ex = (mk.payChannels ||= []).find((c) => c.seller === args?.provider);
      // R9-2: an open names the prices its dialog showed (`shownPrices`); a price above them now (the
      // stand-in provider's `mk.qwenPrice`) is refused before signing, in the agent's words.
      const shown = args?.shownPrices?.["qwen2.5:7b"], now = { input_micros: mk.qwenPrice?.in ?? 150000, output_micros: mk.qwenPrice?.out ?? 600000 };
      if (!ex && shown && (now.input_micros > shown.input_micros || now.output_micros > shown.output_micros)) {
        const u = (m) => (m / 1e6).toFixed(2);
        return { refused: true, error: `that provider's price for qwen2.5:7b rose to ${u(now.input_micros)} in, ${u(now.output_micros)} out USDC per million tokens since it was shown (${u(shown.input_micros)} in, ${u(shown.output_micros)} out); nothing was signed: look at the new price and open the channel again`, code: "refused", paused: false, refusal: null, reason: "price_rose", min_amount: null };
      }
      // A refusal comes back as the gateway's body marked `refused` (N5), in the agent's own words
      // and codes: this device's own (400, `code` "refused") or the provider's (502).
      const usdcText = (m) => `${(m / 1e6).toFixed(2)} USDC`;
      if (!ex && micros < 1_000_000) return { refused: true, error: "that seller opens channels with at least 1.00 USDC", code: "refused", paused: false, refusal: null, reason: "below_min_deposit", min_amount: "1000000" };
      // `mk.depositRefusal`: the gateway's words for a refused deposit (the program pin, the signed
      // list, a provider's limit): this device's own when they start "New deposits are", else the
      // provider's ("the provider refused the deposit: …"); `mk.depositRefusalCode` the pause's code.
      if (mk.depositRefusal) {
        const t = mk.depositRefusal, own = /^New deposits are/.test(t), paused = own ? /^New deposits are paused: /.test(t) : /new deposits are paused at this provider: /.test(t);
        return { refused: true, error: t, code: own ? "refused" : "provider_refused", paused, refusal: paused ? (own ? mk.depositRefusalCode || "list_stale" : "deposits_paused") : null, reason: paused ? (own ? "paused" : "deposits_paused") : null, min_amount: null };
      }
      if (ex && mk.minTopUp && micros < mk.minTopUp) return { refused: true, error: `the provider refused the deposit: a top-up is at least ${usdcText(mk.minTopUp)}`, code: "provider_refused", paused: false, refusal: null, reason: "below_min_top_up", min_amount: String(mk.minTopUp) };
      if (micros > (mk.walletUsdc ?? 20_000_000)) throw `the wallet holds ${mk.walletUsdc ?? 20_000_000} of that token; the deposit is ${micros}`;
      mk.walletUsdc = (mk.walletUsdc ?? 20_000_000) - micros;
      // `mk.openPending`: the open was sent and isn't confirmed yet (the gateway's 202, B2).
      if (ex) { ex.deposit += micros; ex.remaining += micros; } else mk.payChannels.push({ seller: args.provider, channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", deposit: micros, spent: 0, remaining: micros, atRisk: 0, state: mk.openPending ? "opening" : "open", network: "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1", graceSecs: 86400, pinnedPrices: { "qwen2.5:7b": { input_micros: 150000, output_micros: 600000 } } });
      const ch = mk.payChannels.find((c) => c.seller === args.provider);
      // `mk.topUpPending`: a top-up the provider sent and couldn't confirm yet (N6): the gateway's 202 too.
      return (mk.openPending && !ex) || (mk.topUpPending && ex) ? { channel: ch, pending: true, note: "the deposit was sent but isn't confirmed yet: it is looked for on chain and listed as opening until it is" } : { channel: ch };
    }
    if (cmd === "close_payment_channel") {
      const c = (mk.payChannels || []).find((x) => x.seller === args?.provider);
      if (!c) throw "no channel with that seller";
      const done = () => { mk.walletUsdc = (mk.walletUsdc ?? 20_000_000) + c.remaining; mk.payChannels = mk.payChannels.filter((x) => x !== c); return { closed: true }; };
      // `mk.closeDelayMs`: the close takes that long (a transaction on the network).
      return mk.closeDelayMs ? new Promise((r) => setTimeout(() => r(done()), mk.closeDelayMs)) : done();
    }
    // Leaving on one's own (B1): `mk.leave[seller]` is where it stands ({ phase, ends_at, … }), made
    // on first read from the row; `mk.solShort`: the wallet lacks that much SOL.
    const leaveOf = (seller) => {
      const c = (mk.payChannels || []).find((x) => x.seller === seller);
      if (!c) return null;
      const now = Math.floor(Date.now() / 1000), short = mk.solShort || 0, need = mk.solToLeave ?? 1_110_075;
      const l = ((mk.leave ||= {})[seller] ||= { phase: c.state === "leaving" ? "waiting" : "open" });
      return { provider: seller, channel: c.channel, phase: l.phase, grace_secs: c.graceSecs ?? 86400, ...(l.ends_at ? { ends_at: l.ends_at, chain_now: now, seconds_left: Math.max(0, l.ends_at - now) } : {}), refund_at_least_micros: c.remaining - (c.atRisk || 0), sol_needed_lamports: need, sol_balance_lamports: need - short, sol_short_lamports: short, fees_lamports: 26_000, rent_lamports: 0, account_rent_lamports: 754_475, wallet_minimum_lamports: 329_600, token_account: mk.tokenAccount || "usable" };
    };
    if (cmd === "payment_channel_leave_state") {
      if (!mk.gateway) throw "the local API isn't running";
      const l = leaveOf(args?.provider);
      if (!l) throw "HTTP 404: no channel with that seller";
      return l;
    }
    if (cmd === "leave_payment_channel") {
      if (!mk.gateway) throw "the local API isn't running";
      const c = (mk.payChannels || []).find((x) => x.seller === args?.provider);
      if (!c) throw "no channel with that seller";
      if (mk.solShort) return { error: "leaving on your own needs a little SOL: …", code: "needs_sol", leaving: leaveOf(args.provider) };
      const now = Math.floor(Date.now() / 1000);
      mk.leave[args.provider] = { phase: "waiting", ends_at: now + (c.graceSecs ?? 86400) };
      c.state = "leaving"; c.leaveEndsAt = now + (c.graceSecs ?? 86400);
      return { leaving: leaveOf(args.provider) };
    }
    if (cmd === "finish_leaving_payment_channel") {
      const c = (mk.payChannels || []).find((x) => x.seller === args?.provider);
      if (!c) throw "no channel with that seller";
      const l = (mk.leave || {})[args.provider];
      if (!l || l.phase !== "ready") return { error: "the grace period ends in 3600 s", code: "grace_period", leaving: leaveOf(args.provider) };
      mk.walletUsdc = (mk.walletUsdc ?? 20_000_000) + c.remaining; mk.payChannels = mk.payChannels.filter((x) => x !== c); delete mk.leave[args.provider];
      return { closed: true };
    }
    // B6: accept a provider's price for a model, which must be its quote now (`mk.quoteNow`, else
    // the price list's); a different figure is the gateway's 409.
    if (cmd === "accept_channel_price") {
      const c = (mk.payChannels || []).find((x) => x.seller === args?.provider);
      if (!c) throw "no channel with that seller";
      const now = mk.quoteNow || mk.qwenPrice || { in: 150000, out: 600000 };
      if (args.inputMicros !== now.in || args.outputMicros !== now.out) { mk.qwenPrice = now; return { quote_changed: true, error: `the provider's price for ${args.model} is now ${(now.in / 1e6).toFixed(2)} in, ${(now.out / 1e6).toFixed(2)} out USDC per million tokens: accept that instead` }; }
      (c.pinnedPrices ||= {})[args.model] = { input_micros: args.inputMicros, output_micros: args.outputMicros };
      return { channel: c };
    }
    if (cmd === "seller_channels") return (mk.sellerChannels || []).map((c) => ({ ...c }));
    if (cmd === "model_prices") {
      if (!mk.gateway && !mk.provider) return null;
      // `grace_secs`: how long leaving on one's own takes (G7); `mk.offerGrace` sets it.
      const offer = (provider, i, o, ch) => ({ provider, input_usdc_per_mtok: (i / 1e6).toFixed(2), output_usdc_per_mtok: (o / 1e6).toFixed(2), input_micros: i, output_micros: o, pay_to: null, channels: ch ? { network: "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1", asset: "4zMMC9srt5Ri5X14GAgXhaHii3GnPAEERYPJgZJDncDU", min_deposit: "1000000", pay_to: "9xQeWvG816bUx9EPjHmaT23yvVM2ZWbrrpZb9PusVFin", grace_secs: mk.offerGrace ?? 86400 } : null });
      const entry = (offers) => ({ from: offers[0], offers, priced_providers: offers.length });
      // `mk.pricesLearning`: that many reads answer as a gateway that has just started with channels
      // on and hasn't heard from a provider yet (nothing, still refreshing).
      if (mk.pricesLearning > 0) { mk.pricesLearning--; return { unit: "usdc_per_mtok", asset: "USDC", network: null, settlement: "live", refreshing: true, models: {} }; }
      return { unit: "usdc_per_mtok", asset: "USDC", network: null, settlement: "not-live", refreshing: false, models: mk.noPrices ? {} : {
        // `mk.qwenPrice`: the provider's price now ({ in, out }), for a price raised since a channel opened.
        "qwen2.5:7b": entry([offer("12D3KooWEzegXr4qcjEW3WT", mk.qwenPrice?.in ?? 150000, mk.qwenPrice?.out ?? 600000, true)]),
        "tinyllama:latest": entry([offer("12D3KooWSecondTiny99xyz", 20000, 40000)]),
      } };
    }
    // A private-card magnet (from a private export) previews/imports as a swarm-bound card so the UI
    // shows the 🔒 badge; a plain magnet stays public.
    // "card:holder." previews as a card that works as a key; "card:nokey." as one whose key is missing.
    const mockRemoteCard = (t) => {
      const c = mockCard("granite4.1:3b", /card:priv\./.test(t || "") ? "f".repeat(64) : "");
      if (/card:(holder|nokey)\./.test(t || "")) { c.holder_key = "ab12".repeat(16); c.schema_version = 3; c.source = "hf:ibm-granite/granite-4.1-3b-GGUF@main"; }
      const verdict = /card:nokey\./.test(t || "") ? "nokey" : c.holder_key ? "holder" : c.swarm_public_key ? "group" : "public";
      const text = verdict === "holder" ? "A card that works as a key. Anyone who has this link can use granite4.1:3b on the peer that made it. The owner can see how often this card is used."
        : verdict === "nokey" ? "This card is missing its key. Ask the person who sent it for the full link." : "";
      return { ...c, verdict, text };
    };
    if (cmd === "preview_card") {
      const t = (args?.input || "").trim();
      if (!(t.startsWith("openhydra:card:") || t.startsWith("{"))) return Promise.reject("card crypto error: not an openhydra:card: string");
      return mockRemoteCard(t);
    }
    if (cmd === "import_card") {
      const c = mockRemoteCard((args?.input || ""));
      if (c.verdict === "nokey") return Promise.reject(c.text);
      mk.importedCards = (mk.importedCards || []).filter((x) => !(x.libp2p_peer_id === c.libp2p_peer_id && x.model_id === c.model_id));
      mk.importedCards.push(c);
      return c;
    }
    // Card open flow, as built (cards-holder contract): the arrivals queue (at most 5), its check, never its text.
    // From the console: `__ohMock.arriveCard("holder")` (see MOCK_ARRIVAL_KINDS), `__ohMock.refuseCard("too_long")`;
    // `__ohMock.coldKey = true`: the app was started with a key card's link (Windows and Linux).
    if (cmd === "peek_pending_card") {
      // `after`: the one waiting after that id ("Next"); after the last, null; an id no longer waiting: the first.
      const q = mk.cardQueue || []; if (!q.length) return null;
      const i = args?.after == null ? -1 : q.findIndex((x) => x.id === args.after);
      const it = args?.after == null || i < 0 ? q[0] : q[i + 1];
      return it ? { ...it.view, waiting: q.length } : null;
    }
    if (cmd === "import_pending_card") {
      const it = (mk.cardQueue || []).find((x) => x.id === args?.id);
      if (!it) throw "This card isn't waiting any more. Open the link again.";
      const c = it.view.card;
      if (it.view.check !== "ok" || !c) throw it.view.message || "Could not read this card.";
      if (c.verdict === "nokey") throw c.text;
      mk.importedCards = (mk.importedCards || []).filter((x) => !(x.libp2p_peer_id === c.libp2p_peer_id && x.model_id === c.model_id));
      mk.importedCards.push(c);
      return c;
    }
    if (cmd === "clear_pending_card") { mk.cardCleared = [...(mk.cardCleared || []), args?.id]; const had = (mk.cardQueue || []).some((x) => x.id === args?.id); mk.cardQueue = (mk.cardQueue || []).filter((x) => x.id !== args?.id); return had; }
    if (cmd === "pending_card_count") return (mk.cardQueue || []).length;
    if (cmd === "cold_launch_had_key") return !!(mk.coldKey || mk.keyInArgs);
    // `mk.restartOutcome`: "already" (one is under way) or "failed" (all or nothing: the app stays up, cards kept).
    if (cmd === "restart_app") {
      if (!mk.coldKey && !mk.keyInArgs) throw "OpenHydra doesn't need a restart: no card's key is in its start-up details.";
      if (mk.restartOutcome === "already") throw "OpenHydra is already restarting.";
      if (mk.restartOutcome === "failed") throw "Couldn't restart OpenHydra. It is still running, and the cards waiting are still here. Quit it and open it again instead.";
      mk.restarted = (mk.restarted || 0) + 1; return null;
    }
    if (cmd === "open_card_waiting_page") { window.open("https://openhydra.co/card#waiting", "_blank", "noopener"); return null; }
    if (cmd === "list_cards") return mk.importedCards || [];
    if (cmd === "remove_imported_card") {
      const before = (mk.importedCards || []).length;
      mk.importedCards = (mk.importedCards || []).filter((x) => !(x.libp2p_peer_id === args?.libp2pPeerId && x.model_id === args?.modelId));
      return before - (mk.importedCards || []).length;
    }
    // ── M3 swarms (mock) — enough state to exercise the full create/enroll/approve/accept flow in a
    // plain browser. Keys are fake hex; the real agent generates + signs them.
    const mockHex = (n) => Array.from({ length: n }, () => "0123456789abcdef"[Math.floor(Math.random() * 16)]).join("");
    const mockFp = (k) => (k || "").slice(0, 16).toUpperCase().match(/.{1,4}/g)?.join(" ") || "0000 0000 0000 0000";
    if (cmd === "list_swarms") { mk.swarms ||= mk.demoGroups === false ? [] : mockGroups(); return mockGroupViews(); }
    const findSwarm = () => (mk.swarms || []).find((x) => x.swarm_public_key === args?.swarmPublicKey);
    const lim = (v) => (Array.isArray(v) ? [...new Set(v.map((x) => String(x).trim()).filter(Boolean))] : null);
    if (cmd === "create_swarm") {
      // The backend's one rule for a group's name, making or renaming (swarms::checked_swarm_label).
      const label = String(args?.label ?? "").trim();
      if (!label) return Promise.reject("give the group a name");
      if ([...label].length > 64) return Promise.reject("a group's name is 64 characters at most");
      if (/[\u0000-\u001f\u007f-\u009f]/.test(label)) return Promise.reject("a group's name can't hold line breaks or control characters");
      const pk = mockHex(64);
      const v = { swarm_public_key: pk, fingerprint: mockFp(pk), label, role: "owner", members: [], member_count: 0, revoked_count: 0, credential_expires_at: null, created_at: Date.now(), auto_renew: true, device_code: null, advertised: [], pending: [], catalogue: [] };
      (mk.swarms || (mk.swarms = [])).push(v);
      return v;
    }
    // Request codes (H3): one signed code per key, and all of them in one bundle
    // (`openhydra:enroll-bundle:`); passes come back the same way (`openhydra:credential-bundle:`).
    // A mock code is its fields as base64 JSON; a request's key is derived from its code, so the
    // fingerprint read out is the one the owner sees. Naming the group's key makes it one device.
    if (cmd === "swarm_enroll_request") {
      const role = args?.role || "member";
      const want = { member: ["consume", "provide"], consume: ["consume"], control: ["control"], both: ["consume", "control"], all: ["consume", "provide", "control"] }[role];
      if (!want) return Promise.reject(`invalid role '${role}' (expected member|consume|control|both|all)`);
      const swarm = String(args?.swarm || "").trim().toLowerCase();
      if (swarm && !/^[0-9a-f]{64}$/.test(swarm)) return Promise.reject("that isn't a group key: it is 64 letters and digits (0–9, a–f)");
      // As the backend: a group key that isn't 64 hex characters is refused; `mk.enrollFails` tries another error.
      if (mk.enrollFails) return Promise.reject(mk.enrollFails);
      const at = Date.now();
      const mkReq = (key) => {
        const magnet = "openhydra:enroll:" + mockEnc({ role: key, label: args?.label || "", swarm, at });
        return { request: { schema_version: 1, swarm_public_key: swarm, member_openhydra_peer_id: "oh_" + key, member_public_key: mockKeyOf(magnet), label: args?.label || "device", requested_at: at, sig_alg: 1, signature: "mock" }, magnet };
      };
      const reqs = Object.fromEntries(["consume", "provide", "control"].map((k) => [k, want.includes(k) ? mkReq(k) : null]));
      // The device code is over every key in the bundle, with or without the group's key (which makes it one device).
      const device_code = mockDeviceCode(want.map((k) => reqs[k].request.member_public_key), swarm ? null : want);
      // Padded to a real bundle's size (about 1,850 characters: signatures and a device statement).
      const bundle = "openhydra:enroll-bundle:" + mockEnc({ version: 1, swarm, label: args?.label || "", requests: want.map((k) => ({ role: k, request: reqs[k].magnet })), statement: !!swarm, sig: "S".repeat(900) });
      return { ...reqs, bundle, device_code, ...(mk.enrollPatch || {}) };   // a test may set what comes back
    }
    /** Whether keys are already in a group this mock owns: "guest", "member", or null (`existing`). */
    function mockExisting(pk, keys) {
      const g = (mk.swarms || []).find((x) => x.role === "owner" && String(x.swarm_public_key).toLowerCase() === String(pk || "").toLowerCase());
      const m = g && (g.members || []).find((x) => (x.keys || [x.member_public_key]).some((k) => keys.includes(k)));
      return m ? (m.renewable === false ? "guest" : "member") : null;
    }
    const NO_STATEMENT = "malformed: request bundle: a request code that names its group must bind its keys together; ask them to make a new one";
    // What a request code holds (a bundle or a bare code). `mk.newerBundle` reads as a newer version.
    if (cmd === "preview_request_code") {
      const t = (args?.request || "").trim();
      if (t.startsWith("openhydra:enroll-bundle:") || t.startsWith("openhydra:enroll:")) return (async () => {
        const fps = new Map();
        for (const r of (mockDec(t, "openhydra:enroll-bundle:")?.requests || []).map((x) => x.request).concat([t])) fps.set(mockKeyOf(r), await mockKeyFp(mockKeyOf(r)));
        mk.lastPreviewArgs = { ...args };
        const r = mockPreviewCode(t, (k) => fps.get(k), args);
        return r && mk.previewPatch && typeof r.then !== "function" ? { ...r, ...mk.previewPatch } : r;   // a test may set what comes back
      })();
      return Promise.reject(t ? "that isn't a request code: it should start with openhydra:enroll-bundle: or openhydra:enroll:" : "nothing to read: paste their request code");
    }
    function mockPreviewCode(t, fp, mockArgs) {
      if (t.startsWith("openhydra:enroll-bundle:")) {
        const b = mockDec(t, "openhydra:enroll-bundle:");
        if (!b || !Array.isArray(b.requests) || !b.requests.length) return Promise.reject("this request code has been changed or damaged: its signatures don't check out");
        if (b.version !== 1 || mk.newerBundle) return Promise.reject(`this request code was made by a newer OpenHydra (version ${mk.newerBundle ? 2 : b.version}); update OpenHydra to read it`);
        if (b.swarm && (b.statement === false || mk.bundleRefuse === "nostatement")) return Promise.reject(NO_STATEMENT);
        const keys = b.requests.map((r) => { const k = mockKeyOf(r.request); return { role: r.role, member_public_key: k, fingerprint: fp(k), member_openhydra_peer_id: "oh_" + r.role }; });
        return { bundled: true, label: b.label, swarm_public_key: b.swarm || "", code: mockDeviceCode(keys.map((k) => k.member_public_key), b.swarm ? null : keys.map((k) => k.role)), existing: mockExisting(args?.swarmPublicKey || b.swarm, keys.map((k) => k.member_public_key)), one_device: !!b.swarm, roles: keys.map((k) => k.role), keys };
      }
      if (t.startsWith("openhydra:enroll:")) {
        const r = mockDec(t, "openhydra:enroll:") || {};
        const k = mockKeyOf(t);
        return { bundled: false, label: r.label || "Work laptop", swarm_public_key: r.swarm || "", code: fp(k), existing: mockExisting(mockArgs?.swarmPublicKey || r.swarm, [k]), one_device: false, roles: [""], keys: [{ role: "", member_public_key: k, fingerprint: fp(k), member_openhydra_peer_id: "oh_mockmember" }] };
      }
    }
    if (cmd === "preview_enroll_request") {
      const t = (args?.request || "").trim();
      if (!(t.startsWith("openhydra:enroll:") || t.startsWith("{"))) return Promise.reject("not an openhydra:enroll: string");
      const r = mockDec(t, "openhydra:enroll:") || {};
      return { schema_version: 1, swarm_public_key: r.swarm || "", member_openhydra_peer_id: "oh_mockmember", member_public_key: mockKeyOf(t), label: r.label || "Work laptop", requested_at: Date.now(), sig_alg: 1, signature: "mock" };
    }
    if (cmd === "swarm_approve_member") {
      const grant = args?.grant || "consume", req = String(args?.request || "").trim();
      const s = findSwarm(), exp = Date.now() + (args?.ttlSecs || 90 * 24 * 3600) * 1000;
      // Which roles the grant gives, and the requests it gives them to.
      const GIVES = { member: ["consume", "provide"], consume: ["consume"], provide: ["provide"], control: ["control"], both: ["consume", "control"], all: ["consume", "provide", "control"] };
      const bundled = req.startsWith("openhydra:enroll-bundle:");
      // As the backend: a bundle takes any of the six; bare codes four (request_grant).
      if (!GIVES[grant]) return Promise.reject(`invalid grant '${grant}' (expected member|consume|provide|control|both|all)`);
      if (!bundled && !["member", "consume", "control", "both"].includes(grant)) return Promise.reject(`invalid grant '${grant}' (expected member|consume|control|both)`);
      const limErr = mockLimitsErr(args);
      if (limErr) return Promise.reject(limErr);
      let entries, oneDevice = null, label = args?.memberLabel || "member";
      if (req.startsWith("openhydra:enroll-bundle:")) {
        const b = mockDec(req, "openhydra:enroll-bundle:");
        if (!b) return Promise.reject("this request code has been changed or damaged: its signatures don't check out");
        if (b.swarm && (b.statement === false || mk.bundleRefuse === "nostatement")) return Promise.reject(NO_STATEMENT);
        if (b.swarm && b.swarm !== String(args?.swarmPublicKey).toLowerCase()) return Promise.reject(`this request code is for another group (${b.swarm.slice(0, 12)}…)`);
        entries = b.requests.filter((r) => GIVES[grant].includes(r.role)).map((r) => [r.role, r.request]);
        oneDevice = b.swarm ? mockDeviceCode(b.requests.map((r) => mockKeyOf(r.request))) : null;   // one device only when it names the group
      } else {
        if (grant === "member" && !args?.provideRequest) return Promise.reject("this request code can't serve: it has no serving key. Ask them for a new request code, or choose Use only");
        if (grant === "both" && !args?.controlRequest) return Promise.reject("grant 'both' needs the member's control request too (control_request)");
        entries = [[grant === "control" ? "control" : "consume", req]];
        if (grant === "member") entries.push(["provide", args.provideRequest]);
        if (grant === "both") entries.push(["control", args.controlRequest]);
      }
      if (!entries.length) return Promise.reject("that choice grants none of the keys in this request code");
      mk.lastApproveMember = { ...args };
      if (mk.declineNative) return Promise.reject("Cancelled");
      // The backend's refusals for a bundle, after the dialog (`mk.bundleRefuse`): a key removed, turned down this week, too old.
      const REFUSE = { ahead: "this request code is dated ahead: check that device's clock", revoked: "a key of this device was removed from the group; it can't be approved again", denied: "you turned this device down this week; it can't be approved from a request code yet", old: "this request code is too old; ask them to make a new one" };
      if (REFUSE[mk.bundleRefuse]) return Promise.reject(REFUSE[mk.bundleRefuse]);   // bundles and bare codes alike
      const caps = { consume: 1, provide: 4, control: 2 }, kind = { consume: "use", provide: "serve", control: "control" };
      const out = { consume: null, provide: null, control: null };
      const keys = entries.map(([, r]) => mockKeyOf(r));
      const holds = (roles) => (roles.includes("consume") && roles.includes("provide") ? "member" : roles.includes("consume") ? "consume" : roles.includes("provide") ? "provide" : "");
      const row = (k, ks, roles, code) => ({ member_public_key: k, fingerprint: mockFp(k), device_code: code || mockFp(k), member_openhydra_peer_id: "oh_mockmember", label, issued_at: Date.now(), expires_at: exp, renewable: true, keys: ks, grant: holds(roles), teams: lim(args?.teams) || [], models: lim(args?.models) || [], renew_asked_at: null, renew_allowed: false });
      if (s) {
        // A bundle that named the group is one device, one row; otherwise one row per key.
        if (oneDevice) s.members.push(row(keys[0], keys, entries.map(([r]) => r), oneDevice));
        else entries.forEach(([r], i) => { const m = row(keys[i], [keys[i]], [r], null); s.members.push(m); mockKeyFp(keys[i]).then((f) => { m.device_code = m.fingerprint = f; }); });
        s.member_count = s.members.length;
      }
      entries.forEach(([r], i) => {
        out[r] = { credential: { schema_version: 2, swarm_public_key: args?.swarmPublicKey, member_public_key: keys[i], member_openhydra_peer_id: "oh_mockmember", swarm_label: s?.label || "swarm", capabilities: caps[r], issued_at: Date.now(), expires_at: exp, sig_alg: 1, signature: "mock" }, magnet: "openhydra:cred:" + btoa("mock-cred:" + kind[r] + ":" + keys[i].slice(0, 8) + ":" + (args?.swarmPublicKey || "")) };
      });
      const bundle = "openhydra:credential-bundle:" + mockEnc({ version: 1, swarm: args?.swarmPublicKey, label: s?.label || "swarm", passes: entries.map(([r]) => ({ role: r, swarm: args?.swarmPublicKey, credential: out[r].magnet })), keysets: "K".repeat(1500) });   // padded to a real pass bundle's size (about 2,400 characters)
      return { ...out, bundle };
    }
    if (cmd === "swarm_revoke_member") {
      const s = findSwarm();
      if (s) { s.members = s.members.filter((m) => m.member_public_key !== args?.memberPublicKey); s.member_count = s.members.length; s.revoked_count = (s.revoked_count || 0) + 1; }
      return null;
    }
    // A mock pass says what it grants in its own text ("mock-cred:use|serve|control:…").
    /** The group a mock pass is for (its last field; "" for an older mock pass). */
    const credSwarm = (t) => { try { return atob(String(t).slice("openhydra:cred:".length)).split(":")[3] || ""; } catch { return ""; } };
    const credKind = (t) => { try { return atob(t.slice("openhydra:cred:".length)).split(":")[1] || "use"; } catch { return "use"; } };
    if (cmd === "preview_swarm_credential") {
      const t = (args?.credential || "").trim();
      // A pass bundle: every pass checked; one that doesn't read is refused by its role, and passes
      // for different groups are refused.
      if (t.startsWith("openhydra:credential-bundle:")) {
        const b = mockDec(t, "openhydra:credential-bundle:");
        if (!b || !Array.isArray(b.passes) || !b.passes.length) return Promise.reject("this pass code has been changed or damaged: it can't be read");
        const passes = [];
        for (const p of b.passes) {
          const readable = (() => { try { return atob(String(p.credential).slice("openhydra:cred:".length)).startsWith("mock-cred:"); } catch { return false; } })();
          const kind = String(p.credential || "").startsWith("openhydra:cred:") && readable ? credKind(p.credential) : "";
          if (!{ use: 1, serve: 1, control: 1 }[kind]) return Promise.reject(`the ${p.role} pass: signature does not verify`);
          if ((p.swarm || b.swarm) !== b.swarm) return Promise.reject("these passes are for different groups");
          passes.push({ role: p.role, member_public_key: mockKeyOf(p.credential), capabilities: p.caps ?? { use: 1, serve: 4, control: 2 }[kind], issued_at: Date.now(), expires_at: Date.now() + 90 * 24 * 3600 * 1000 });
        }
        // As the backend: what the bundle grants is read from each pass's capabilities, not its role label.
        const roles = passes.map((p) => p.role), any = (bit) => passes.some((p) => (p.capabilities & bit) !== 0);
        const use = any(1), serve = any(4);
        return { bundled: true, swarm_public_key: b.swarm, swarm_label: b.label, fingerprint: mockFp(b.swarm || "0".repeat(16)), expires_at: Math.min(...passes.map((p) => p.expires_at)), grant: use && serve ? "member" : use ? "consume" : serve ? "provide" : "", capabilities: passes.reduce((x, p) => x | p.capabilities, 0), control: any(2), roles, passes };
      }
      if (!(t.startsWith("openhydra:cred:") || t.startsWith("{"))) return Promise.reject("not an openhydra:cred: string");
      const caps = { use: 1, serve: 4, control: 2 }[credKind(t)] || 1;
      return { schema_version: 2, swarm_public_key: credSwarm(t) || MOCK_LAB, member_public_key: mockKeyOf(t), member_openhydra_peer_id: "oh_me", swarm_label: "Home rig", capabilities: caps, issued_at: Date.now(), expires_at: Date.now() + 90 * 24 * 3600 * 1000, sig_alg: 1, signature: "mock" };
    }
    if (cmd === "swarm_accept_credential") {
      mk.lastAccept = { ...args };
      let all = [args?.credential, args?.controlCredential, args?.provideCredential].filter((x) => x && String(x).trim()).map((x) => String(x).trim());
      let label = args?.label || "Home rig", swarmOf = "";
      if (all[0] && all[0].startsWith("openhydra:credential-bundle:")) {
        const b = mockDec(all[0], "openhydra:credential-bundle:");
        if (!b || !Array.isArray(b.passes)) return Promise.reject("this pass code has been changed or damaged: its signatures don't check out");
        all = b.passes.map((p) => p.credential); label = args?.label || b.label || label; swarmOf = b.swarm || "";
      }
      const kinds = all.map((t) => credKind(t));
      const far = Date.now() + 90 * 24 * 3600 * 1000, canControl = kinds.includes("control");
      // As the backend: a pass for a group this computer already has goes into that record (a join
      // waiting for it, or a renewal); only a new group gets a new record.
      // (The preview plays both sides: a pass for a group this same mock owns starts a member record of its own.)
      const named = String(swarmOf || credSwarm(all[0]) || "").toLowerCase();
      const owned = (mk.swarms || []).some((x) => x.role === "owner" && String(x.swarm_public_key).toLowerCase() === named);
      const pk = named && !owned ? named : mockHex(64);
      const have = (mk.swarms || []).find((x) => x.role !== "owner" && String(x.swarm_public_key).toLowerCase() === pk);
      if (have) {
        if (kinds.some((k) => k !== "control")) have.credential_expires_at = far;
        if (kinds.includes("serve")) have.member_can_provide = true;
        if (canControl) { have.member_can_control = true; have.control_credential_expires_at = far; }
        have.joining = null; have.join_ended = false;
        return { ...have };
      }
      const v = { swarm_public_key: pk, fingerprint: mockFp(pk), label, role: "member", members: [], member_count: 0, revoked_count: 0, credential_expires_at: kinds.some((k) => k !== "control") ? far : null, member_can_control: canControl, member_can_provide: kinds.includes("serve"), control_credential_expires_at: canControl ? far : null, created_at: Date.now(), auto_renew: null, device_code: null, advertised: [], pending: [], catalogue: [] };
      (mk.swarms || (mk.swarms = [])).push(v);
      return v;
    }
    if (cmd === "forget_swarm") { mk.swarms = (mk.swarms || []).filter((x) => x.swarm_public_key !== args?.swarmPublicKey); return null; }
    // ── online enrollment (mock): an invite carries its signed "approves by itself" flag (H8) ──
    if (cmd === "swarm_create_invite") {
      if (args?.grant != null && !["member", "consume", "provide"].includes(args.grant)) return Promise.reject(`invalid grant '${args.grant}' (expected member|consume|provide)`);
      mk.lastInvite = { ...args };
      if (args?.autoApprove && mk.declineNative) return Promise.reject("Cancelled");   // the system dialog (H5)
      const grant = args?.grant === "consume" ? "consume" : args?.grant === "provide" ? "provide" : "member";
      return "openhydra:invite:" + btoa(["mock-invite", args?.swarmPublicKey || "", args?.autoApprove ? "auto" : "hand", grant].join(":"));
    }
    const inviteParts = (t) => { try { return atob(t.slice("openhydra:invite:".length)).split(":"); } catch { return []; } };
    if (cmd === "preview_swarm_invite") {
      const t = (args?.invite || "").trim();
      if (!t.startsWith("openhydra:invite:")) return Promise.reject("not an openhydra:invite: string");
      const parts = inviteParts(t);
      return { swarm_public_key: parts[1] || mockHex(64), swarm_label: "Acme lab", expires_at: Date.now() + 7 * 86400000, approves_by_itself: parts[2] === "auto" };
    }
    if (cmd === "swarm_join") {
      const parts = inviteParts((args?.invite || "").trim()), auto = parts[2] === "auto", allows = parts[3] || "member";
      // Holding an unexpired pass for that group already (`mk.alreadyIn` forces it).
      if (mk.alreadyIn || (mk.swarms || []).some((x) => x.role !== "owner" && x.swarm_public_key === parts[1] && Number(x.credential_expires_at) > Date.now())) return Promise.reject("You are already in this group");
      const pk = mockHex(64), code = mockCode("me");
      const v = { swarm_public_key: pk, fingerprint: mockFp(pk), label: "Acme lab", role: "member", members: [], member_count: 0, revoked_count: 0, credential_expires_at: auto ? Date.now() + 90 * 86400000 : null, member_can_control: false, control_credential_expires_at: null, pending: [], joining: auto ? null : "waiting for the owner to approve", join_ended: false, member_can_provide: auto && allows !== "consume", created_at: Date.now(), auto_renew: null, device_code: code, advertised: [], catalogue: [] };
      (mk.swarms || (mk.swarms = [])).push(v);
      // And, so the owner side shows something, a request on the first owned swarm.
      const own = (mk.swarms || []).find((x) => x.role === "owner");
      if (own && !auto) {
        const k = mockHex(64);
        (own.pending || (own.pending = [])).push({ member_public_key: k, fingerprint: mockFp(k), device_code: code, label: args?.label || "a device", role: "consume + provide", received_at: Date.now(), keys: [k], invite_allows: allows, grants: allows, existing: null });
      }
      return v;
    }
    // Automatic renewal (H17), renewing by hand, and a member's limits (H18).
    if (cmd === "swarm_set_auto_renew") { const s = findSwarm(); if (!s) return Promise.reject("no such group on this device");
      // The agent's words as the app rewords them.
      if (s.role !== "owner") return Promise.reject("only the group owner changes its renewals");
      if (args?.on && s.auto_renew === false && mk.declineNative) return Promise.reject("Cancelled");   // turning it on is asked
      s.auto_renew = !!args?.on; for (const m of s.members || []) { m.renew_asked_at = null; m.renew_allowed = false; } return null; }
    if (cmd === "swarm_renew_member") {
      const m = findSwarm()?.members.find((x) => (x.keys || [x.member_public_key]).includes(args?.memberPublicKey));
      if (!m) return Promise.reject("no such member");
      if (mk.declineNative) return Promise.reject("Cancelled");
      if (findSwarm()?.auto_renew !== false) return Promise.reject("automatic renewal is on: this device's pass renews by itself");   // re-checked after the dialog
      m.renew_allowed = true; return null;   // as the backend: the request stays recorded until the device renews
    }
    if (cmd === "swarm_set_member_claims") {
      const m = findSwarm()?.members.find((x) => (x.keys || [x.member_public_key]).includes(args?.memberPublicKey));
      if (!m) return Promise.reject("no such member");
      const limErr = mockLimitsErr(args);
      if (limErr) return Promise.reject(limErr);
      if (m.grant === "provide") return Promise.reject("this device only serves; limits apply to using the group");
      // Emptying a list that has items removes limits: asked in a system dialog.
      const clears = [["teams", m.teams], ["models", m.models]].some(([k, had]) => Array.isArray(args?.[k]) && !lim(args[k]).length && (had || []).length);
      if (clears && mk.declineNative) return Promise.reject("Cancelled");
      mk.lastClaims = { ...args };
      if (lim(args?.teams)) m.teams = lim(args.teams);
      if (lim(args?.models)) m.models = lim(args.models);
      return null;
    }
    if (cmd === "swarm_retry_now") return 0;
    if (cmd === "swarm_backup_export") return "/tmp/openhydra-swarm-backup.json";
    if (cmd === "swarm_backup_import") return null;
    if (cmd === "swarm_catalogue_change") return 1;
    if (cmd === "clock_skew") return { state: "ok", skew_ms: 0 };
    if (cmd === "swarm_reconnect_state") { mk.reconnectReads = (mk.reconnectReads || 0) + 1; return mk.gateway ? mockReconnect() : null; }
    if (cmd === "swarm_rotate_locator") return null;
    // Group changes added with the new interface (mirrors of the real commands).
    const mockSwarm = () => (mk.swarms || []).find((x) => x.swarm_public_key === args?.swarmPublicKey);
    if (cmd === "swarm_set_guest") {
      const m = mockSwarm()?.members.find((x) => x.member_public_key === args?.memberPublicKey);
      if (!m) return Promise.reject("no such member");
      if (!args?.guest && m.renewable === false && mk.declineNative) return Promise.reject("Cancelled");   // making a member again is asked
      m.renewable = !args?.guest;
      return null;
    }
    if (cmd === "swarm_rename") {
      const label = (args?.label || "").trim();
      if (!label) return Promise.reject("give the group a name");
      if ([...label].length > 64) return Promise.reject("a group's name is 64 characters at most");
      if (/[\u0000-\u001f\u007f-\u009f]/.test(label)) return Promise.reject("a group's name can't hold line breaks or control characters");
      const sw = mockSwarm(); if (!sw) return Promise.reject("no swarm on this node");
      sw.label = label;
      return null;
    }
    if (cmd === "swarm_rotate_secret") { const sw = mockSwarm(); if (sw) sw.secret_epoch = (sw.secret_epoch || 1) + 1; return sw?.secret_epoch || 2; }
    if (cmd === "swarm_rotate_root") return mockHex(64);
    if (cmd === "gateway_key_show") return mk.gatewayKey || (mk.gatewayKey = "oh-" + mockHex(64));
    if (cmd === "gateway_key_replace") { mk.gatewayKey = "oh-" + mockHex(64); return null; }
    if (cmd === "uninstall_cli") { mk.cliInstalled = false; return null; }
    if (cmd === "swarm_invite_ready" || cmd === "swarm_reachable") return mk.reach !== "none";
    // How others reach this computer: `mk.reach` = "relay" (default), "direct" or "none".
    if (cmd === "swarm_reach") return mk.reach === "none" ? { reachable: false, how: null } : { reachable: true, how: mk.reach === "direct" ? "direct" : "relay" };
    if (cmd === "swarm_approve_pending" || cmd === "swarm_deny_pending") {
      const s = (mk.swarms || []).find((x) => x.swarm_public_key === args?.swarmPublicKey);
      const p = s && (s.pending || []).find((x) => x.member_public_key === args?.memberPublicKey);
      if (!p) return Promise.reject("no such request waiting (it may have expired with its invite)");
      if (cmd === "swarm_approve_pending") {
        if (args?.grant != null && !["member", "consume", "provide"].includes(args.grant)) return Promise.reject(`invalid grant '${args.grant}' (expected member|consume|provide)`);
        const limErr = mockLimitsErr(args);
        if (limErr) return Promise.reject(limErr);
        mk.lastApprove = { ...args };
        // The invite caps what is granted (H7); nothing to grant: refused before any dialog.
        const narrow = { member: 3, consume: 1, provide: 2 }, word = { 3: "member", 1: "consume", 2: "provide" };
        const bits = (narrow[p.grants] || 0) & (args?.grant ? narrow[args.grant] || 0 : 3);
        if (!bits) return Promise.reject("this device's invite doesn't allow that");
        if (mk.declineNative) return Promise.reject("Cancelled");
        const clean = (v) => (Array.isArray(v) ? [...new Set(v.map((x) => String(x).trim()).filter(Boolean))] : []);
        // A device already in the group is renewed, not added again; a guest stays a guest.
        const had = s.members.find((m) => (m.keys || [m.member_public_key]).some((x) => (p.keys || [p.member_public_key]).includes(x)));
        if (had) { had.expires_at = Date.now() + 90 * 86400000; s.pending = s.pending.filter((x) => x !== p); return null; }
        s.members.push({ member_public_key: p.member_public_key, fingerprint: p.fingerprint, device_code: p.device_code, member_openhydra_peer_id: "oh_mock", label: p.label, issued_at: Date.now(), expires_at: Date.now() + 90 * 86400000, renewable: true, keys: p.keys || [p.member_public_key], grant: word[bits], teams: clean(args?.teams), models: clean(args?.models), renew_asked_at: null, renew_allowed: false });
        s.member_count = s.members.length;
      }
      s.pending = s.pending.filter((x) => x !== p);
      return null;
    }
    if (cmd === "gateway_health") return mk.gateway;
    if (cmd === "connector_status") {
      // `mk.toolOver = { pi: { installed: false } }` changes a row for a test or by hand.
      // The preview starts with a mix, so every line of Models' "Use ▾" menu can be seen: Claude Code
      // (one model) and OpenCode (several) connected, Codex and Pi installed but not connected,
      // Continue not installed, Hermes installed. `mk.demoTools = false` starts with nothing connected
      // and Hermes not installed (the UI tests do).
      const demo = mk.demoTools !== false;
      if (demo && !mk.connected) mk.connected = { claude: true, opencode: true };
      const demoOver = demo ? { hermes: { installed: true, detail: "/usr/local/bin/hermes" } } : {};
      // What Connect last wrote for a tool (`connector_apply`'s models), as its config would name them.
      const declared = (k) => (mk.declared && Object.prototype.hasOwnProperty.call(mk.declared, k) ? { declared_models: mk.declared[k] } : {});
      const c = (o) => ({ declared_models: [], ...o, ...declared(o.key), connected: !!(mk.connected && mk.connected[o.key]), ...(demoOver[o.key] || {}), ...((mk.toolOver || {})[o.key] || {}) });
      return [
        c({ key: "opencode", label: "OpenCode", kind: "opencode", installed: true, install_hint: "see https://opencode.ai", detail: "/usr/local/bin/opencode", surfaces: ["terminal", "app"], declares_models: true, has_gui: true, natural_verb: "launch", declared_models: ["qwen2.5:7b"] }),
        c({ key: "claude", label: "Claude Code", kind: "claude", installed: true, install_hint: "npm install -g @anthropic-ai/claude-code", detail: "/usr/local/bin/claude", surfaces: ["terminal", "editor"], declares_models: true, single_model: true, has_gui: true, natural_verb: "launch" }),
        c({ key: "continue", label: "Continue", kind: "continue", installed: false, install_hint: "", detail: null, surfaces: ["editor"], declares_models: true, has_gui: true, natural_verb: "connect" }),
        c({ key: "pi", label: "Pi", kind: "pi", installed: true, install_hint: "curl -fsSL https://pi.dev/install.sh | sh", detail: "~/.pi/agent", surfaces: ["terminal"], declares_models: true, has_gui: false, natural_verb: "launch" }),
        c({ key: "hermes", label: "Hermes", kind: "hermes", installed: false, install_hint: "see https://hermes-agent.nousresearch.com", detail: null, surfaces: ["terminal", "app"], declares_models: false, has_gui: true, natural_verb: "launch" }),
        c({ key: "codex", label: "Codex", kind: "codex", installed: true, install_hint: "npm install -g @openai/codex", detail: "/usr/local/bin/codex", surfaces: ["terminal"], declares_models: true, single_model: true, has_gui: false, natural_verb: "launch" }),
      ];
    }
    if (cmd === "connector_preview") {
      const key = args?.key;
      const paths = { opencode: "~/.config/opencode/opencode.json", claude: "~/.claude/settings.json", continue: "~/.continue/config.yaml", pi: "~/.pi/agent/models.json", hermes: "~/.hermes/config.yaml", codex: "~/.codex/config.toml" };
      const previews = {
        opencode: '{\n  "$schema": "https://opencode.ai/config.json",\n  "provider": {\n    "openhydra": {\n      "npm": "@ai-sdk/openai-compatible",\n      "name": "OpenHydra",\n      "options": { "baseURL": "http://127.0.0.1:16527/v1", "apiKey": "oh-local" },\n      "models": { "openhydra/auto": { "name": "OpenHydra Auto" } }\n    }\n  },\n  "model": "openhydra/openhydra/auto"\n}',
        claude: '{\n  "env": {\n    "ANTHROPIC_BASE_URL": "http://127.0.0.1:16527",\n    "ANTHROPIC_API_KEY": "oh-local"\n  }\n}',
        continue: "models:\n- name: OpenHydra\n  provider: openai\n  model: openhydra/auto\n  apiBase: http://127.0.0.1:16527/v1\n  apiKey: oh-local\n  roles:\n  - chat\n  - edit\n  - apply\n",
        pi: '{\n  "providers": {\n    "openhydra": {\n      "baseUrl": "http://127.0.0.1:16527/v1",\n      "apiKey": "oh-local",\n      "api": "openai-completions",\n      "models": [{ "id": "openhydra/auto", "name": "OpenHydra Auto" }]\n    }\n  }\n}',
        hermes: "model:\n  provider: custom\n  base_url: http://127.0.0.1:16527/v1\n  api_key: oh-local\n  name: openhydra/auto\n",
        codex: 'model_provider = "openhydra"\nmodel = "openhydra/auto"\n\n[model_providers.openhydra]\nname = "OpenHydra"\nbase_url = "http://127.0.0.1:16527/v1"\nwire_api = "responses"\nexperimental_bearer_token = "oh-local"\n',
      };
      return { key, kind: key, path: paths[key], action: "create", preview: previews[key] || "{}", warning: key === "continue" ? "Continue's config.yaml will be reformatted (comments/spacing are not preserved). The original is backed up." : (key === "hermes" ? "Hermes' config.yaml will be reformatted (comments/spacing are not preserved). The original is backed up." : null) };
    }
    // What Connect would write (contract 5): the preview with the local API key masked.
    if (cmd === "connector_plan") {
      if (mk.planFails) throw mk.planFails;   // set by hand or by a test
      const p = mock("connector_preview", args);
      if (!p.path) throw "unknown tool";
      return { path: p.path, action: mk.connected?.[args?.key] ? "update" : "create", warning: p.warning, content: String(p.preview).replace(/oh-local/g, "•".repeat(8)) };   // as the backend: each character of the key
    }
    if (cmd === "connector_apply") {
      if (mk.applyFails) return Promise.reject(mk.applyFails);   // "Cancelled" stands for the system dialog declined
      (mk.connected || (mk.connected = {}))[args?.key] = true;
      if (Array.isArray(args?.models) && args?.key !== "hermes") (mk.declared ||= {})[args.key] = args.models.filter((m) => m && m !== "openhydra/auto");
      return { key: args?.key, path: "~/(config)", backup: null, action: "added" };
    }
    if (cmd === "connector_disconnect") { if (mk.connected) mk.connected[args?.key] = false; if (mk.declared) delete mk.declared[args?.key]; return { key: args?.key, path: "~/(config)", action: "restored" }; }
    if (cmd === "open_gui") return null;
    if (cmd === "connector_test") return mk.gateway ? "granite4.1:3b" : Promise.reject("gateway unreachable on :16527 — is OpenHydra sharing/serving?");
    if (cmd === "get_state") return {
      provider: { status: { running: mk.provider, stopping: !!mk.stopping, pid: 42, peer_id: MOCK_OWN_PEER, engines: "ollama", announced: (() => { if (!mk.provider) return 0; if (mk.notListed) return null; return ["tinyllama:latest", "llama3.2:1b"].filter(mockAnnouncedGlobally).length; })(), relays: 2, exited: mk.provider || !mk.engineNotStarted ? null : "exited: exit status: 78", engine_not_started: mk.provider || !mk.engineNotStarted ? null : MOCK_NOT_STARTED }, logs: ["2026-12-07T09:41:05.123Z openhydra-agent: node up", "2026-12-07T09:41:06.480Z openhydra-agent: announced tinyllama:latest", "2026-12-07T09:41:06.512Z openhydra-agent: announced llama3.2:1b"] },
      gateway: { status: { running: mk.gateway, pid: 43, peer_id: "12D3KooWQvXm4cAsusDEuXRH", engines: null, announced: null, relays: 2, exited: null, port_busy: mk.portBusy || null }, logs: ["2026-12-07T09:41:04.902Z openhydra-agent: gateway listening 127.0.0.1:16527"] },
      settings: { bootstraps: ["/dns4/bootstrap-us.openhydra.co/tcp/4001"], gateway_port: 16527, engine_autostart: true, authenticity_checks: false, audit_replay: false, tokenizer_downloads: true, private_tokenizer_downloads: false, public_network: true, min_authenticity: "off", shared_models: mk.sharedModels || [], sharing_enabled: !!mk.provider, resume_on_launch: true, sharing_confirmed: !!mk.sharingConfirmed, peer_relay: !!mk.peerRelay, engine_kind: mk.engineKind || "auto", engine_endpoint: mk.engineEndpoint || "", keep_running_on_close: true, auto_update_check: true, lan_discovery: true, network_id: "", network_key_file: "", allow_peers_file: "", allow_swarm_peers: false, listen_extra: [], pcp_gateway: "", connection_reversal: false, reannounce_secs: 120, openhydra_relays: true, schema_version: 2, ...(mk.saved || {}), share_paused_until_ms: mk.provider && mk.paused !== undefined ? mk.paused : null },
      get updates() { return mockUpdates(this.settings); },
      // The card open flow (as built, after review 1): this run was started with a link carrying a key.
      card_key_in_args: !!mk.keyInArgs,
      // The settings file couldn't be read (`mk.settingsUnreadable = true`, or its own sentence): the
      // backend started in its most private state and writes nothing until a save, which clears it.
      settings_unreadable: mk.settingsUnreadable ? (typeof mk.settingsUnreadable === "string" ? mk.settingsUnreadable : "Your settings file couldn't be read, so OpenHydra started in its most private state: no public network, no automatic update checks, no logos, no source lookups, no word-list downloads, and sharing isn't resumed. The file hasn't been changed; a copy is kept beside it as desktop.json.corrupt.bak. Saving any setting replaces it.") : null,
      // Sources the gateway knows (contract 16): a card's, an agreed network one, a disagreement (`mk.modelSources` overrides).
      model_sources: mk.modelSources || {
        "granite4.1:3b": { link: "hf:ibm-granite/granite-4.1-3b-GGUF@main", org: "ibm-granite", basis: "card", stated: "", disagree: false },
        "qwen2.5:7b": { link: "hf:Qwen/Qwen2.5-7B-Instruct-GGUF@main", org: "Qwen", basis: "network", stated: "", disagree: false },
        "llama3:latest": { basis: "network", stated: ["hf:meta-llama/Meta-Llama-3-8B-Instruct@main", "hf:someone/llama3-copy@main"], disagree: true },
        "gemma-3-4b": { basis: "network", stated: ["hf:google/gemma-3-4b-it@main", "hf:unsloth/gemma-3-4b-it-GGUF@main"], disagree: true },
      },
      get network_restart() { return mockNetRestart(this.settings); },
      builtin_bootstraps: 0,
      keep_awake: { supported: true, active: mk.provider && !mk.stopping && mk.paused === undefined && mk.saved?.keep_awake !== false, on_battery: false },
      agent_found: true, gateway_url: "http://127.0.0.1:16527/v1", resumed_on_launch: !!mk.resumedOnLaunch,
      // One-shot reset flag: set localStorage oh_mock_policy_reset=1 to simulate a self-heal toast once.
      share_policy_reset: (() => { if (localStorage.getItem("oh_mock_policy_reset") === "1") { localStorage.removeItem("oh_mock_policy_reset"); return true; } return false; })(),
    };
    // The hardware probe can be slow (Windows: PowerShell): `mk.systemInfoHang` never answers, `mk.systemInfoFail` fails.
    if (cmd === "system_info" && mk.systemInfoHang) return new Promise(() => {});
    if (cmd === "system_info" && mk.systemInfoFail) throw "The hardware couldn't be read.";
    if (cmd === "system_info" && mk.systemInfo) return mk.systemInfo;   // a test's own (e.g. Windows' "Unknown CPU")
    if (cmd === "system_info") return { os: "macos", arch: "aarch64", cpu: "Apple M1", ram_bytes: 8589934592, gpus: [{ name: "Apple M1 (7-core GPU)", vram_bytes: 8589934592, unified: true }] };
    // `mk.otherModels`: { label: [models] } for an engine other than Ollama (none by default).
    // `mk.enginesDelay` (ms): the read takes that long (a press of Share waits for it).
    const mockEngines = () => [...new Set([...(mk.runningEngines || mk.installedEngines || ["ollama"]), ...(mk.ollamaService === "active" ? ["ollama"] : [])])].map((l) => ({ label: l, url: "http://127.0.0.1:11434", models: l === "ollama" ? ["tinyllama:latest", "llama3.2:1b", ...(mk.extraOllama || [])].filter((m) => !(mk.deletedModels || []).includes(m)) : [...(mk.otherModels?.[l] || [])], decision: [...(mk.decisionModels?.[l] || [])], unread: [...(mk.unreadModels?.[l] || [])], sizes: l === "ollama" ? { "tinyllama:latest": 637700138, "llama3.2:1b": 1321098329 } : { ...(mk.otherSizes?.[l] || {}) }, memory: mk.engineMemory?.[l] || null }));
    // memory (18 Dec 2026): what the engine says of memory, as the backend's EngineMemoryView ({ devices: [{ ram_bytes, chip }],
    // ram_bytes, cards: [{ kind, vram_bytes }], unified, partly_on_processor }); null when it says nothing. `mk.engineMemory[label]`.
    // The backend remembers what it found (LOCAL_MODELS): read_share_policy speaks for those models.
    const detected = (list) => { mk.detected = [...new Set(list.flatMap((e) => e.models))]; return list; };
    if (cmd === "detect_engines_now" && mk.enginesDelay) return mockWait(mk.enginesDelay).then(() => detected(mockEngines()));
    if (cmd === "detect_engines_now") return detected(mockEngines());
    if (cmd === "installed_engines") return mk.installedEngines || ["ollama"];
    // Engines installed as a system service (Linux; the backend's engine_services). `mk.ollamaService`:
    // "stopped", "running" (starting) or "active" (answering); unset = none (macOS, Windows, a Linux without the unit).
    if (cmd === "engine_services") return mk.ollamaService ? { ollama: mockOllamaService(mk.ollamaService) } : {};
    if (cmd === "run_engine") { mk.runningEngines = [...new Set([...(mk.runningEngines || ["ollama"]), args.engine])]; return null; }
    if (cmd === "install_plan") {
      if (mk.plans?.[args.engine]) return mk.plans[args.engine];   // a test's own plan
      const cli = args.variant === "cli";
      // vLLM on this mock host (macOS) = the community vllm-metal plugin (MLX, prebuilt wheels).
      if (args.engine === "vllm") return { engine: "vllm", supported: true, verified: false,
        already_installed: (mk.installedEngines || ["ollama"]).includes("vllm"), cli_available: false,
        summary: "Install vLLM for Apple Silicon via the community vllm-metal plugin (MLX backend, prebuilt wheels — no source compile). Runs install.sh into ~/.venv-vllm-metal.", blocker: null };
      // SGLang ships Linux wheels only, so this macOS mock host can't install it.
      if (args.engine === "sglang") return { engine: "sglang", supported: false, verified: false,
        already_installed: false, cli_available: false, summary: "",
        blocker: "SGLang has no macOS build — on a Mac, use vLLM (vllm-metal), Ollama or LM Studio." };
      const supported = ["ollama", "llama.cpp", "lm-studio", "comfyui", "exo"].includes(args.engine);
      const installed = (mk.installedEngines || ["ollama"]).includes(args.engine);
      const cliAvailable = ["comfyui", "exo"].includes(args.engine); // macOS: app default + CLI option
      const summaries = {
        "ollama": "Install Ollama via the official method → serves on :11434",
        "llama.cpp": "Install llama.cpp via Homebrew (brew install llama.cpp) — installs llama-server; then point it at a GGUF model to serve on :8080.",
        "lm-studio": "Download the official LM Studio installer (~570 MB .dmg, Apple Silicon) and install it to /Applications, then it auto-starts the local server on :1234.",
        "comfyui": cli
          ? "Headless CLI: install ComfyUI via comfy-cli (uv) → clones ComfyUI + the Metal PyTorch into ~/.openhydra/engines/comfyui. Run `comfy launch` (:8188)."
          : "Download the official ComfyUI desktop app (signed .dmg, ~170 MB) → /Applications, like LM Studio. Then launch it and add a checkpoint model.",
        "exo": cli
          ? "Headless CLI: install Exo from source: git clone → uv venv (Python 3.13) → uv pip install. Then run `exo`."
          : "Download the native EXO macOS app (signed .dmg) → /Applications, like LM Studio. Then launch EXO to serve + join the cluster.",
      };
      return { engine: args.engine, supported, verified: args.engine !== "llama.cpp", already_installed: installed, cli_available: cliAvailable,
        first_model: args.engine === "ollama" ? { name: "qwen2.5:7b", bytes: 4683087332 } : null,
        summary: supported ? summaries[args.engine] : "No Tier-1 installer for this engine yet — use a guided install.", blocker: null };
    }
    if (cmd === "install_engine") {
      const eng = args.engine;
      const steps = eng === "comfyui"
        ? [["phase", "running: uvx --from comfy-cli comfy --skip-prompt install"], ["log", "cloning ComfyUI…"], ["log", "detected Metal (Apple Silicon) → installing torch"], ["log", "installing ComfyUI-Manager"], ["done", "ComfyUI installed. Launch it (comfy launch, serves :8188) and add a checkpoint model; this card flips to running once it serves."]]
        : eng === "exo"
        ? [["phase", "running: git clone https://github.com/exo-explore/exo.git"], ["phase", "running: uv venv --python 3.12"], ["log", "installed Python 3.12"], ["phase", "running: uv pip install ."], ["log", "resolving dependencies…"], ["done", "Exo installed. Run exo to serve an OpenAI API + join the P2P cluster; this card flips to running once it serves."]]
        : eng === "lm-studio"
        ? [["phase", "downloading installer → ~/.openhydra/engines/lm-studio/LM-Studio.dmg (can take a minute)"], ["log", "downloaded 570 MB"], ["phase", "mounting the disk image"], ["phase", "copying LM Studio → /Applications"], ["log", "installed LM Studio to /Applications"], ["phase", "launching LM Studio"], ["done", "LM Studio installed to /Applications and launched. Enable Developer → Start Server (:1234); this card flips to running once it serves."]]
        : eng === "llama.cpp"
        ? [["phase", "running: brew install llama.cpp"], ["log", "==> Fetching llama.cpp"], ["log", "==> Pouring llama.cpp bottle"], ["phase", "confirming llama-server is installed"], ["done", "llama.cpp installed — ready to configure"]]
        : [["phase", "running: ollama installer"], ["log", "downloading ollama…"], ["log", "installing to /usr/local/bin"], ["phase", "health-check http://127.0.0.1:11434/api/version"],
          // Only when asked for (`withModel`). `mk.pullFails`: why the model doesn't arrive.
          ...(!args.withModel ? [["done", "Ollama is installed and running."]]
            : mk.pullFails ? [["phase", "pulling qwen2.5:7b (first time can take minutes)"], ["done", `Ollama is installed and running. qwen2.5:7b wasn't downloaded: ${mk.pullFails}.`]]
            : [["phase", "pulling qwen2.5:7b (first time can take minutes)"], ["log", "pulling manifest"], ["log", "verifying sha256 digest"], ["done", "Ollama is installed and running, with qwen2.5:7b."]])];
      let i = 0;
      const landed = () => {
        mk.installedEngines = [...new Set([...(mk.installedEngines || ["ollama"]), eng])];
        if (eng !== "ollama") return;
        // It runs at once, and holds only what was asked for.
        mk.runningEngines = [...new Set([...(mk.runningEngines || []), eng])];
        mk.deletedModels = ["tinyllama:latest", "llama3.2:1b"];
        if (args.withModel && !mk.pullFails) mk.extraOllama = ["qwen2.5:7b"];
      };
      const tick = () => { if (i >= steps.length) return; if (i === steps.length - 1) landed(); mockEmitInstall({ engine: eng, kind: steps[i][0], message: steps[i][1] }); i++; setTimeout(tick, 450); };
      setTimeout(tick, 300);
      return null;
    }
    if (cmd === "announce_now") {
      if (!mk.provider) return Promise.reject("Start sharing first");
      // As the provider answers: within 15 s of its last announce, "recent" instead of another.
      const ago = Math.floor((Date.now() - (mk.announcedAt ?? -Infinity)) / 1000);
      if (ago < 15) return { ok: true, announce: "recent", seconds_ago: ago, retry_in: 15 - ago };
      mk.announcedAt = Date.now();
      return { ok: true, announce: "queued" };
    }
    if (cmd === "refresh_models") return (mk.provider || mk.gateway) ? 6 : Promise.reject("Start the gateway or sharing first");
    if (cmd === "status_snapshot") {
      if (!mk.provider && !mk.gateway) return null;
      return {
        libp2p_peer_id: "12D3KooWQvXm4cAsusDEuXRH",
        uptime_secs: 8123,
        // The connection check's tests: what the gateway lists (`mk.gatewayModels`, its /v1/models) and
        // the imported cards' providers it can use (`mk.cardProviders`).
        ...(mk.gateway && Array.isArray(mk.gatewayModels) ? { gateway_models: mk.gatewayModels } : {}),
        ...(mk.gateway && Array.isArray(mk.cardProviders) ? { card_providers: mk.cardProviders } : {}),
        // Held cards whose computer now describes the model differently (`mk.cardDrift`, 11 Dec 2026).
        ...(mk.gateway && Array.isArray(mk.cardDrift) ? { card_drift: mk.cardDrift } : {}),
        // `mk.gateUnanswered`: a helper that runs but hasn't answered yet ("Starting…").
        ...(mk.provider && !mk.gateUnanswered ? { gate: mockGate() } : {}),
        network: {
          // `unreachable`: the address test's dial-back failed, the usual case behind a home router (the
          // agent's word since 20 Dec 2026; before, `symmetric`).
          nat: { nat_type: "unreachable", is_public: false }, autonat_private: true,
          // Hole punches (work item G's data, 20 Dec 2026), both helpers merged as the backend does. The
          // page shows kinds, reasons and states from it, never a peer's address (owner's decision 13):
          // those go to the exported log file only.
          punch: {
            reasons_version: 1, offers_total: 3, router: { udp_mapping: "unknown", tcp_mapping: "unknown" },
            offers: [
              { addr: "/ip4/49.36.1.2/tcp/4111", transport: "tcp", family: "v4", age_s: 360, live: "live", source: "bootstrap", socket: "listening:4111", observers: 1, confirmed: false, class: "tcp_v4_single", conn_open: true, side: "provider" },
              { addr: "/ip4/49.36.1.2/udp/38438/quic-v1", transport: "quic", family: "v4", age_s: 12, live: "live", source: "bootstrap", socket: "listening:4112", observers: 1, confirmed: false, class: "quic_v4_open", conn_open: true, side: "gateway" },
            ],
            peers: [{ peer_id: "12D3KooWEzegXr4qcjEW3WT", at_unix_ms: Date.now() - 20000, role: "answered", result: "relay", transport: null, reason: "timed_out", rounds: 3, took_ms: 8123, try: 2,
              offered_here: ["/ip4/49.36.1.2/tcp/4112"], offered_by_peer: ["/ip4/203.0.113.77/tcp/43303", "/ip4/203.0.113.77/udp/43853/quic-v1"],
              tried: [{ addr: "/ip4/203.0.113.77/udp/43853/quic-v1", result: "timed_out" }, { addr: "/ip4/203.0.113.77/tcp/43303", result: "refused" }], side: "gateway" },
              { peer_id: "12D3KooWM2qsVg5WbR6Asusn2XN7", at_unix_ms: Date.now() - 300000, role: "started", result: "direct", transport: "quic_v4", reason: null, rounds: 1, try: 1,
              offered_here: ["/ip4/49.36.1.2/udp/38438/quic-v1"], offered_by_peer: ["/ip4/49.36.7.9/udp/4111/quic-v1"], tried: [{ addr: "/ip4/49.36.7.9/udp/4111/quic-v1", result: "connected" }], side: "provider" }],
            counters: { ok: { quic_v4: 1, quic_v6: 0, tcp: 2, other: 0 }, failed: 1, by_reason: { timed_out: 1 }, started: 3, answered: 1 },
            switches: { legacy: false, address_book: true, fresh_quic: true, retry: true, tcp_repair: true, router_probe: true, ipv6: true, built: ["address_book", "fresh_quic", "retry", "tcp_repair", "router_probe", "ipv6"] },
            switches_by_side: { gateway: { legacy: false, address_book: true, fresh_quic: true, retry: true, tcp_repair: true, router_probe: true, ipv6: true, built: ["address_book", "fresh_quic", "retry", "tcp_repair", "router_probe", "ipv6"] } },
            fresh_quic_by_side: { gateway: { limits: { per_minute: 4, per_hour: 24 }, last_minute: 1, last_hour: 3, open: false, held: false,
              recent: [{ age_s: 20, trigger: "relayed_dial", peer_id: "12D3KooWEzegXr4qcjEW3WT", result: "dialled", why: "no_confirmed_quic_v4", progress: "closed", observed_after_ms: 31, open_ms: 2031 }],
              counters: { dialled: 3, skipped: 1, limited: 0, observed: 3, failed: 0, refused: 0, shed: 0, no_answer: 0, companions: 0 } } },
            retry_by_side: { gateway: { limits: { backoff_s: [15, 45, 120, 300, 600], then_every_s: 600, jitter_pct: 20, per_peer_hour: 8, node_minute: 30, min_gap_s: 10, stop_after_failed: 8, stop_for_s: 1800, pause_after_empty: 6, prepare_deadline_ms: 1500, due_use_s: 270, lockout_own_close_s: 33, lockout_in_use_s: 33, lockout_peer_closed_s: 125 },
              extras: { hold_relay_dial: false, retry_circuit: false },
              peers: [{ peer_id: "12D3KooWEzegXr4qcjEW3WT", side: "answers", state: "waiting", try: 2, why: "peer_starts", rounds_last_hour: 2, failed_last_hour: 2, last_use_s_ago: 20, relayed: 1, last_result: "failed" }],
              counters: { rounds_started: 4, rounds_direct: 3, rounds_failed: 1, rounds_abandoned: 0, extra_rounds: 0, stopped: 0, empty_paused: 0, empty_released: 0, router_stopped: 0, router_released: 0, not_started: {}, circuits: 0, held_dials: 0 } } },
            tcp_repair_by_side: { gateway: { listen_port_v4: 4112, home: { peer_id: "12D3KooWEL", listening: true, state: "ok" }, book_listening_tcp_v4: 1,
              counters: { restores_started: 1, restores_ok: 1, restores_failed: 0, duplicates_closed: 1, duplicates_kept: 0, reservations_moved: 0, lock_refusals: 0, gave_up: 0 },
              guard: { refused_already_connected: 0, refused_busy: 0, refused_locked: 0, refused_by_system: 0, own_dials: 1, ports_moved: 0 }, pairs: 1 } },
            ipv6_by_side: { gateway: { rule: "temporary_only", state: "announcing", announced: ["2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c"], withheld: 1 } },
          }, ipv6_capable: true, kad_server_mode: false, kad_routing_peers: 12, network_generation: 0,
          // `mk.noConfirmedAddr`: a computer behind a home router, with no confirmed public address.
          listen_addrs: ["/ip4/0.0.0.0/udp/4111/quic-v1"], external_addrs: mk.noConfirmedAddr ? [] : ["/ip4/49.36.1.2/udp/4111/quic-v1"], relay_reservations: ["/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL/p2p-circuit"],
          // Where the others say they see this computer (identify's observed address), for the map
          // only: as the node gives it, a server's report or two computers agreeing (`mk.observed`
          // replaces it; null: none).
          ...(mk.observed === null ? {} : { observed_addr: mk.observed || { ip: "49.36.1.2", servers: 1, peers: 0 } }),
          // OpenHydra's own servers, named by the node on the public network only (`mk.netcup: false`
          // leaves the netcup one unconnected).
          openhydra_servers: mk.saved?.public_network === false ? [] : ["12D3KooWEL", "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua"],
          peers: [
            // The netcup server: one of OpenHydra's, connected at its own address (counted as relayed).
            ...(mk.netcup === false || mk.saved?.public_network === false ? [] : [{ peer_id: "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua", quic_direct_v4: 0, quic_direct_v6: 0, tcp_direct: 0, tcp_relay: 1, failure_streak: 0, path: "relay", direct_ips: ["85.209.48.209"], rtt_ms: 141, sides: ["gateway"] }]),
            // `mk.manyPeers`: that many more computers connected directly, all over the world.
            ...Array.from({ length: mk.manyPeers || 0 }, (_, i) => ({ peer_id: "12D3KooWMany" + String(i).padStart(3, "0") + "xyz", quic_direct_v4: 1, quic_direct_v6: 0, tcp_direct: 0, tcp_relay: 0, failure_streak: 0, path: "direct", direct_ips: [`${11 + i}.${(i * 37) % 250}.9.9`], sides: ["gateway"] })),
            { peer_id: "12D3KooWEL", quic_direct_v4: 0, quic_direct_v6: 0, tcp_direct: 1, tcp_relay: 1, failure_streak: 0, path: "mixed", direct_ips: ["45.79.190.172"], rtt_ms: 212, sides: ["provider", "gateway"] }, // bootstrap → filtered out
            { peer_id: "12D3KooWM2qsVg5WbR6Asusn2XN7", quic_direct_v4: 1, quic_direct_v6: 0, tcp_direct: 0, tcp_relay: 0, failure_streak: 0, path: "direct", direct_ips: ["49.36.7.9"], rtt_ms: 38, addrs: ["/ip4/192.168.1.20/udp/4111/quic-v1", "/ip4/49.36.7.9/udp/4111/quic-v1"], sides: ["provider", "gateway"] },
            // Reached only through a relay: no address of its own, only the relay it comes through
            // (`mk.relayVia: false`: a status from before the node said which).
            { peer_id: "12D3KooWEzegXr4qcjEW3WT", quic_direct_v4: 0, quic_direct_v6: 0, tcp_direct: 0, tcp_relay: 1, failure_streak: 0, path: "relay", ...(mk.relayVia === false ? {} : { relayed_via: ["12D3KooWEL"] }), sides: ["gateway"] },
            ...Array.from({ length: 10 }, (_, i) => ({ peer_id: "12D3KooWPeer" + String(i).padStart(2, "0") + "abcd", quic_direct_v4: i % 2, quic_direct_v6: (i + 1) % 2, tcp_direct: 0, tcp_relay: i % 3 === 0 ? 1 : 0, failure_streak: 0, path: i % 3 === 0 ? "relay" : i % 3 === 1 ? "direct" : "mixed", ...(i % 3 === 0 ? (mk.relayVia === false ? {} : { relayed_via: [i === 9 ? "12D3KooWHNQ9nMedT3ZaMjj4xX7Mf4dxmTZ3cAX3tnJfyERV9Bua" : "12D3KooWEL"] }) : { direct_ips: [`${20 + i * 23}.4.5.6`], rtt_ms: 20 + i * 17, addrs: [`/ip4/${20 + i * 23}.4.5.6/udp/4001/quic-v1`] }), sides: mk.provider && i % 2 ? ["provider"] : ["gateway"] })),
          ].filter((p) => !(mk.gone || []).includes(p.peer_id) && !(mk.blocked || []).includes(p.peer_id)),
          // The connection check's tests: `mk.servers` ([{ model, id, route }]) replaces who serves what
          // (here and in chat_completion).
          ...(mk.servers ? { known_models: [...new Set(mk.servers.map((p) => p.model))], known_providers: mk.servers.map((p) => ({ model_id: p.model, openhydra_peer_id: "oh_" + p.id.slice(-6), libp2p_peer_id: p.id })) } : {}),
          ...(mk.servers ? {} : { known_models: ["tinyllama:latest", "llama3:latest", "qwen2.5:7b", "/home/user/models/Qwen3.5-9B-UD-Q4_K_XL.gguf"] }),
          ...(mk.servers ? {} : { known_providers: [
            { model_id: "tinyllama:latest", openhydra_peer_id: "oh_asus", libp2p_peer_id: "12D3KooWM2qsVg5WbR6Asusn2XN7", updated_unix_ms: Date.now() - 95000 },
            { model_id: "tinyllama:latest", openhydra_peer_id: "oh_mac2", libp2p_peer_id: "12D3KooWSecondTiny99xyz" },
            { model_id: "qwen2.5:7b", openhydra_peer_id: "oh_gpu3", libp2p_peer_id: "12D3KooWEzegXr4qcjEW3WT" },
            // A path-addressed (llama.cpp) provider, to verify the display normalisation strips the
            // path (and never leaks a home dir / username) while keeping the raw id for routing.
            { model_id: "/home/user/models/Qwen3.5-9B-UD-Q4_K_XL.gguf", openhydra_peer_id: "oh_llamacpp", libp2p_peer_id: "12D3KooWLlamaCppPathModel99" },
          ] }),
          counters: { dcutr_successes: 1, dcutr_failures: 0, reversal_dials: 0, reversal_successes: 0, tier_connect_success: { direct_quic_v4: 2, relay: 1 } },
        },
        transfers: {
          requests_served: 3, tokens_served: 1280, serve_errors: 0, aup_refusals: 0, receipts_ledgered: 3,
          credits_earned: 15360, requests_consumed: 2, tokens_consumed: 722, credits_spent: 8664,
          per_model: { "tinyllama:latest": { requests: 3, tokens: 1280, avg_native_tps: 73.2 } },
          // Fix plan J (J6): served to private groups' members, by the class on their pass. Only the
          // sharing helper meters it, so it is empty while sharing is off (`mk.groupUsage` overrides).
          swarm_usage: mk.groupUsage || (mk.provider && mk.demoGroups !== false ? [
            { swarm: MOCK_FAMILY, quota_class: "default", requests: 14, tokens: 5230 },
            { swarm: MOCK_FAMILY, quota_class: "research", requests: 3, tokens: 1840 },
            { swarm: MOCK_LAB, quota_class: "default", requests: 2, tokens: 310 },
          ] : []),
          consumed_per_model: { "qwen2.5:7b": { requests: 2, tokens: 722, avg_native_tps: 0 } },
          // Speed per computer as this app received its answers (item 7): the Asus's for tinyllama is
          // measured, the second tinyllama computer's isn't (it hasn't answered this app yet).
          provider_speeds: [
            { model: "tinyllama:latest", provider: "12D3KooWM2qsVg5WbR6Asusn2XN7", answers: 4, tps: 66.4, last_ms: Date.now() - 300000 },
            { model: "qwen2.5:7b", provider: "12D3KooWEzegXr4qcjEW3WT", answers: 2, tps: 23.9, last_ms: Date.now() - 840000 },
            ...(mk.extraSpeeds || []),
          ],
          answers: Object.values(mk.receipts || {}).map(mockReceipt).reverse(),
          recent: [
            ...(mk.paidRows || []),
            { ts_ms: Date.now() - 120000, kind: "served", model: "tinyllama:latest", counterparty: "12D3KooWEzegXr4qcjEW3WT", tokens: 128 },
            { ts_ms: Date.now() - 840000, kind: "used", model: "qwen2.5:7b", counterparty: "12D3KooWM2qsVg5WbR6Asusn2XN7", tokens: 512 },
            { ts_ms: Date.now() - 1860000, kind: "served", model: "tinyllama:latest", counterparty: "12D3KooWaBcSXB", tokens: 64 },
          ],
        },
        economy: {
          role: "consumer",
          // Every trust state the UI shows: A2 with a passed model check, A1, A0 with a failed check.
          reputation: [{ openhydra_peer_id: "oh_asus", model_id: "tinyllama:latest", score: 72.5, authenticity: "A2-logprob", logprob_check: "pass 0.97x" }, { openhydra_peer_id: "oh_mac2", model_id: "tinyllama:latest", score: 64.0, authenticity: "A1-reputation-redundant" }, { openhydra_peer_id: "oh_gpu3", model_id: "qwen2.5:7b", score: 58.0, authenticity: "A0-self-reported", logprob_check: "fail 1.62x" }],
          credit: [{ libp2p_peer_id: "12D3KooWM2qsVg5WbR6Asusn2XN7", balance: 5123.4, rate_cap: 1.0 }, { libp2p_peer_id: "12D3KooWEzegXr4qcjEW3WT", balance: 4880.1 }],
          avg_reputation: 65.3, total_credit: 10003.5,
        },
        // Whether the provider has made its first announcement pass, so `share` is its own (the
        // backend's `share_known`, sent while sharing runs). `mk.notListed`: started, not listed yet;
        // `share` is then the agent's empty default view, as the real one is until its first pass.
        ...(mk.provider ? { share_known: !mk.notListed } : {}),
        share: mk.provider && mk.notListed ? { share_mode: "list", shared_models: [], announced_models: [], served_models: [] } : (() => {
          const active = ["tinyllama:latest", "llama3.2:1b", ...(mk.extraOllama || [])]; // the mock ollama's detected models
          const pol = mk.sharePolicy || { mode: "all", models: [] };
          // announced_models mirrors the agent's announce_globally (scope==global + a consent record),
          // NOT just "is shared" — so the mock preview matches the real DHT-announce gating.
          return { share_mode: pol.mode, shared_models: pol.mode === "all" ? [] : (pol.models || []), announced_models: mk.provider ? active.filter(mockAnnouncedGlobally) : [] };
        })(),
      };
    }
    if (cmd === "chat_completion") {
      // Which computer answers (items 3 and 4): tinyllama:latest has two (the Asus, direct; a Mac
      // through a relay), qwen2.5:7b one; Best available answers with tinyllama. `avoid` leaves
      // computers out; with none left the gateway's own no_provider reply. `mk.noAnswerFacts`: an
      // answer from an older gateway, which says none of this.
      mk.lastChat = args;   // what the page asked, for the tests
      const asked = !args?.model || args.model === "openhydra/auto" ? "tinyllama:latest" : args.model;
      // This computer's own provider (`mk.hereServes`: the models it serves now) answers first, as the
      // gateway's does; a conversation held here (`here`) is answered by it or refused, never by
      // another computer (18 Dec 2026).
      // A request that avoids this computer's own provider (the page's "Ask another computer") is
      // never answered by it. `mk.strictRoute`: a model nobody serves gets the gateway's no_provider
      // reply, as the real one does (otherwise the stand-in answers any name, for the older previews).
      const avoid = args?.avoid || [];
      const ownServes = (mk.hereServes || []).includes(asked) && !avoid.includes(MOCK_OWN_PEER);
      if (args?.here && !ownServes) return Promise.reject(`gateway 503 not_here: ${asked} isn't available on this device now. Start the engine that has it, and make sure sharing is on, then try again. The chat wasn't sent anywhere else.`);
      if (ownServes) return new Promise((r) => setTimeout(() => r({
        choices: [{ message: { content: "Answered on this device.", role: "assistant" } }],
        usage: { completion_tokens: 5 }, openhydra: { engine: { native_tps: 40 }, served_on_text: "on your machine", route: "this_computer" }, model: asked,
      }), 20));
      if (avoid.length > 8 || avoid.some((a) => !/^12D3KooW/.test(String(a)))) return Promise.reject("avoid: at most 8 peer ids");
      // The connection check's tests: `mk.chatFail[model]` is the gateway's error for that model.
      if (mk.chatFail && Object.prototype.hasOwnProperty.call(mk.chatFail, asked)) return Promise.reject(mk.chatFail[asked]);
      const servers = (mk.servers || MOCK_SERVERS).filter((p) => p.model === asked);
      const left = servers.filter((p) => !avoid.includes(p.id));
      const ownHad = (mk.hereServes || []).includes(asked) && avoid.includes(MOCK_OWN_PEER);
      if ((servers.length || ownHad) && !left.length) return Promise.reject(`gateway 503 no_provider: no provider of '${asked}' other than the peer this request avoids is available right now`);
      if (mk.strictRoute && !servers.length) return Promise.reject(`gateway 503 no_provider: no provider found for model '${asked}'`);
      var answerFacts = mk.noAnswerFacts || !left.length ? {} : (() => {
        const nonce = Array.from({ length: 32 }, () => "0123456789abcdef"[Math.floor(Math.random() * 16)]).join("");
        (mk.receipts ||= {})[nonce] = { nonce, provider: left[0].id, model: asked, tokens: 42, at_ms: Date.now() };
        // `mk.paidAnswers`: answers are paid from a channel at 20 USDC a million tokens each way, the
        // input being the whole chat so far (about 13 tokens a message here), as the devnet test's were.
        let payment = null;
        if (mk.paidAnswers) {
          // `mk.outputLimit`: the peer cut the answer short at that many tokens (P4-1, fix round 9).
          const tin = 26 + 13 * (args?.messages?.length || 1), tout = mk.outputLimit || 42, usdc = (tin + tout) * 20;
          const charge = { input_tokens: tin, output_tokens: tout, charge_micros: usdc, in_per_mtok_micros: 20_000_000, out_per_mtok_micros: 20_000_000, provider: left[0].id, channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754" };
          mk.receipts[nonce].charge = charge;
          payment = mk.paidAnswers === "pending" ? { state: "pending", asset: "USDC" } : { state: "charged", asset: "USDC", charge_micros: usdc, input_tokens: tin, output_tokens: tout, price: { unit: "usdc_micros_per_mtok", input: 20_000_000, output: 20_000_000 }, provider: left[0].id, channel: charge.channel };
          (mk.paidRows ||= []).unshift({ ts_ms: Date.now(), kind: "paid", model: asked, counterparty: "oh_" + left[0].id.slice(-6), tokens: tout, credits: 0, input_tokens: tin, usdc_micros: usdc, network: mk.channels?.network === "mainnet" ? "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp" : "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1" });
          const ch = (mk.payChannels || []).find((c) => c.seller === left[0].id);
          if (ch) { ch.spent += usdc; ch.remaining -= usdc; }
        }
        return { provider: left[0].id, route: left[0].route, receipt: { nonce }, audit_copy: !!mk.auditCopy, measured_tps: 58.3, payment, ...(mk.outputLimit ? { output_limit: mk.outputLimit } : {}) };
      })();
      var mockModel = servers.length ? asked : "qwen3.5-4b-mlx";
      // vary by prompt so the reasoning-model render paths are testable in the browser mock:
      // "think" → inline <think> + answer, "empty" → empty content (thinking-mode strip)
      const q = (args?.messages?.slice(-1)[0]?.content || "").toLowerCase();
      let content = "The herd answers: reciprocity beats rent-seeking.\n\n```rust\nfn hi(){ println!(\"herd\"); }\n```";
      // "floor" / "busy" → the gateway's own error replies (as the Rust command passes them on).
      if (/floor/.test(q)) return Promise.reject("gateway 503 no_provider: no provider of 'qwen2.5:7b' is verified at A1-reputation-redundant or above (2 found below it)");
      if (/busy/.test(q)) return Promise.reject("gateway 503 upstream_overloaded: provider overloaded: stream shed at open");
      if (/empty/.test(q)) content = "";
      // A media model's reply, as Create reads it (`mk.mediaReply`: the markdown, with a data: URL).
      else if (mk.mediaReply != null) content = mk.mediaReply;
      else if (/think/.test(q)) content = "<think>\nThe user greeted me. I should respond warmly and briefly.\n</think>\nHey! How can I help?";
      else if (/markdown/.test(q)) content = "## Summary\n91 is **not** prime: $7 \\times 13$.\n\n- uses `s[::-1]`\n- see [the docs](https://openhydra.co)\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<script>alert(1)</script>";
      return mockReadStaleGroup(args?.model).then(() => new Promise((r) => setTimeout(() => r({
        choices: [{ message: { content, role: "assistant" }, finish_reason: mk.outputLimit ? "length" : "stop" }],
        usage: { completion_tokens: mk.outputLimit || 42 }, openhydra: { engine: { native_tps: 61 }, hops_ms: { network_rtt: 12 }, provider_authenticity: "A1-reputation-redundant", ...answerFacts }, model: mockModel,
      }), 400)));
    }
    // The streamed chat (fix round 12, P7-1; the page streams when the app gives it a Channel): the
    // stand-in's answer a piece at a time (`mk.streamPieces` of it, one each `mk.streamPieceMs`), an
    // answer paid from a channel (`mk.paidAnswers`) saying its receipt number first, as the gateway's
    // comment does. `chat_stop` ends it ("stopped", then "end"); the stopped answer is charged for the
    // pieces that came, on its receipt (pending for `mk.receiptDelay`), its prompt at the engine's count
    // or, with `mk.stoppedAtBound`, at its bound.
    if (cmd === "chat_completion_stream") {
      const send = (ev) => args?.onEvent?.onmessage?.(ev);
      const run = ((mk.streams ||= {})[args.streamId] = { stop: false });
      const paid = !!mk.paidAnswers, provider = "12D3KooWEzegXr4qcjEW3WT";
      const nonce = Array.from({ length: 32 }, () => "0123456789abcdef"[Math.floor(Math.random() * 16)]).join("");
      (mk.receipts ||= {})[nonce] = { nonce, provider, model: args.model, tokens: 0, at_ms: Date.now() };
      return (async () => {
        if (paid) send({ kind: "paid", nonce });
        const pieces = mk.streamPieces ?? 40;
        for (let i = 0; i < pieces; i++) {
          await mockWait(mk.streamPieceMs ?? 10);
          if (run.stop) {
            if (paid) {
              const tin = mk.stoppedAtBound ? 2_070 : 26 + 13 * (args?.messages?.length || 1), tout = i, usdc = (tin + tout) * 20;
              Object.assign(mk.receipts[nonce], { tokens: tout, at_ms: Date.now(), charge: { input_tokens: tin, output_tokens: tout, charge_micros: usdc, in_per_mtok_micros: 20_000_000, out_per_mtok_micros: 20_000_000, provider, channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", ...(mk.stoppedAtBound ? { input_at_bound: true } : {}) } });
            }
            send({ kind: "stopped" }); send({ kind: "end" });
            return;
          }
          send({ kind: "delta", text: "word ", model: args.model });
        }
        const tin = 26 + 13 * (args?.messages?.length || 1), usdc = (tin + pieces) * 20;
        const payment = paid ? { state: "charged", asset: "USDC", charge_micros: usdc, input_tokens: tin, output_tokens: pieces, price: { unit: "usdc_micros_per_mtok", input: 20_000_000, output: 20_000_000 }, provider } : null;
        send({ kind: "done", finish_reason: "stop", openhydra: { provider, route: "relayed", receipt: { nonce }, payment, engine: { native_tps: 40 } }, usage: { completion_tokens: pieces }, model: args.model });
        send({ kind: "end" });
      })();
    }
    if (cmd === "chat_stop") {
      const run = (mk.streams || {})[args?.streamId];
      if (run) run.stop = true;
      return Promise.resolve(null);
    }
    // An answer's receipt (item 3): pending for a moment, then co-signed (`mk.receiptState` tries another).
    if (cmd === "answer_receipt") {
      if (!/^[0-9a-f]{32}$/.test(String(args?.nonce || ""))) return Promise.reject("That isn't a receipt number.");
      const r = (mk.receipts || {})[args.nonce];
      return r ? mockReceipt(r) : null;
    }
    // Export a chat (item 6): the Save dialog's path, or null on Cancel (`mk.cancelExport`).
    if (cmd === "export_chat") {
      if (!["md", "json"].includes(args?.format)) return Promise.reject("Unknown export format.");
      if (String(args?.text || "").length > 16 * 1024 * 1024) return Promise.reject("The chat is too large to export (over 16 MB).");
      mk.exported = { text: args.text, fileName: args.fileName, format: args.format };
      if (mk.cancelExport) return null;
      let name = String(args?.fileName || "chat").replace(/[\/\\\u0000-\u001f]/g, "").replace(/^\.+/, "").slice(0, 120) || "chat";
      if (!name.toLowerCase().endsWith("." + args.format)) name += "." + args.format;
      return "/Users/me/Downloads/" + name;
    }
    // The cards made on this computer, kept across restarts (item 8): kept in the preview's own
    // storage, so a reload is a restart. `mk.madeCardsDamaged` tries the damaged file.
    if (cmd === "made_cards") return mockMadeCards();
    // Save the card's picture (contract 20): `mk.cancelSaveImage` is a Cancel, `mk.saveImageError` an error
    // sentence; anything that isn't a PNG is refused. Records the last arguments.
    if (cmd === "save_card_image") {
      mk.savedImage = { ...args };
      if (mk.saveImageError) return Promise.reject(mk.saveImageError);
      let head = "";
      try { head = atob(String(args?.pngBase64 || "").replace(/-/g, "+").replace(/_/g, "/")).slice(0, 8); } catch { return Promise.reject("The picture couldn't be read."); }
      if (head !== "\x89PNG\r\n\x1a\n") return Promise.reject("That isn't a PNG picture.");
      if (mk.cancelSaveImage) return null;
      return "~/Downloads/" + String(args?.model || "card").split(/[\\/]/).pop().replace(/[:\s]/g, "-") + " card.png";
    }
    // A made card's link-preview summary (contract 19). Parked (11 Dec 2026): "off", as the backend's
    // CARD_PREVIEW_LINKS = false, unless `mk.cardPreviewLinks` is set. Then `mk.cardSummaryPlain` =
    // "off", "turned_off", "not_made_here" or "cant_make" answers that instead; preview:false is
    // "turned_off"; a card not in the made list (one received) is "not_made_here".
    if (cmd === "card_summary") {
      const sig = String(args?.signature || "");
      const ours = loadMockMade().some((m) => m.card.signature === sig);
      const because = !mk.cardPreviewLinks ? "off" : mk.cardSummaryPlain || (args?.preview === false ? "turned_off" : !ours ? "not_made_here" : null);
      return because ? { summary: null, plain_because: because } : { summary: MOCK_SUMMARY, plain_because: null };
    }
    // start_new_made_cards: asks natively first (`mk.declineStartNew`: Cancel → "Cancelled").
    if (cmd === "start_new_made_cards") {
      if (mk.declineStartNew) return Promise.reject("Cancelled");
      mk.madeCardsDamaged = false; mk.madeCardsNewer = false; saveMockMade([]);
      return mockMadeCards();
    }
    // The native Save dialog for a card file: its path, or null (`mk.cancelExport`). Records what it got.
    if (cmd === "save_card_file") { mk.savedCardFile = { ...args }; return mk.cancelExport ? null : "/Users/me/Downloads/" + String(args?.model || "card").replace(/[^\w.-]/g, "-") + ".openhydra"; }
    // ── cards that work as keys (L7) ──
    // card_link: the only answer carrying a key. `mk.cardLinkLost`: the card-links key changed.
    if (cmd === "card_link") {
      mk.cardLinkCalls = (mk.cardLinkCalls || 0) + 1;
      const it = mockMadeCards().cards.find((c) => c.kind === "holder" && c.access.holder_key.startsWith(String(args?.id || "").toLowerCase()) && String(args?.id || "").length >= 8);
      if (!it) return Promise.reject("No card that works as a key has that id in your list.");
      if (it.access.state === "cancelled") return Promise.reject("This card was cancelled. Its link no longer works.");
      if (it.access.state === "expired") return Promise.reject("This card has expired. Make a new one.");
      if (mk.cardLinkLost) return Promise.reject("This card's link can't be shown again on this device (its card-links key changed). The card still works; to send it again, make a new card and cancel this one.");
      const secret = ("MOCKKEY" + it.access.card_id).padEnd(43, "Z");
      mk.lastLink = "openhydra:card:holder." + btoa(JSON.stringify({ ...it.card, holder_secret: secret })).replace(/\+/g, "-").replace(/\//g, "_");
      return mk.lastLink;
    }
    // cancel_made_card: asks natively first (`mk.declineCancel`: Keep it → "Cancelled").
    if (cmd === "cancel_made_card") {
      if (mk.declineCancel) return Promise.reject("Cancelled");
      saveMockMade(loadMockMade().map((m) => (m.card.holder_key && m.card.holder_key.startsWith(String(args?.id || "")) ? { ...m, access: { status: "cancelled", cancelled_at_ms: m.access?.cancelled_at_ms || Date.now() } } : m)));
      return mockMadeCards();
    }
    // card_uses: the first holder card a week of use, the second over a thousand devices (`mk.cardUses` overrides).
    if (cmd === "card_uses") {
      if (mk.cardUses) return mk.cardUses;
      const today = Math.floor(Date.now() / 86400000), out = {};
      mockMadeCards().cards.filter((c) => c.kind === "holder").forEach((c, i) => {
        out[c.access.holder_key] = i === 0
          ? { card_id: c.access.card_id, total: 41, week: 41, days: [0, 1, 2, 3, 4, 5, 6].map((d) => [today - d, [3, 9, 4, 8, 6, 7, 4][d]]), last_used_ms: Date.now() - 2 * 3600000, devices: 3, devices_over: false }
          : { card_id: c.access.card_id, total: 5200, week: 1800, days: [[today, 300]], last_used_ms: Date.now() - 60000, devices: 1000, devices_over: true };
      });
      return out;
    }
    // Where a model came from (model_source): `mk.modelSourceState` forces "typed", "local", "guess" or "none".
    if (cmd === "model_source") return mockSourceOf(args?.model);
    if (cmd === "set_model_source") {
      const t = String(args?.typed ?? "").trim(), m = args?.model;
      (mk.typedSources ||= {});
      if (!t) { delete mk.typedSources[m]; return { link: "", exists: null, file_in_repo: null, text: "" }; }
      const hf = /^(?:hf\.co\/)?([A-Za-z0-9][\w.-]*)\/([A-Za-z0-9][\w.-]*)(?::[\w.-]+)?$/.exec(t), ol = /^([a-z0-9][\w.-]*):([\w.-]+)$/i.exec(t);
      if (!hf && !ol) return Promise.reject("That isn't a source. Type a Hugging Face repository (org/repo) or an Ollama model name (name:tag).");
      if (/notfound/i.test(t)) return Promise.reject(`${t} wasn't found, or isn't public. Check the name and try again.`);
      const link = hf ? `hf:${hf[1]}/${hf[2]}@main` : `ollama:library/${ol[1]}@${ol[2]}`;
      mk.typedSources[m] = { link, words: hf ? `${hf[1]}/${hf[2]} on Hugging Face` : `${ol[1]}:${ol[2]} in the Ollama library` };
      if (mk.saved?.public_network === false) return { link, exists: null, file_in_repo: null, text: "Saved. This device isn't on the public network, so the source wasn't checked. Others see it as your statement." };
      const inRepo = /inrepo/i.test(t);
      return { link, exists: true, file_in_repo: inRepo, text: inRepo ? "Your file is in this repository." : "Your file isn't in this repository. It will be shown as your statement." };
    }
    if (cmd === "forget_made_card") {
      const it = mockMadeCards().cards.find((c) => c.card.model_id === args?.model && c.card.signed_at === args?.signedAt);
      if (it && it.kind === "holder" && it.access.state !== "cancelled" && it.access.state !== "expired") return Promise.reject("This card works as a key and is still active. Cancel it first.");
      saveMockMade(loadMockMade().filter((c) => !(c.card.model_id === args?.model && c.card.signed_at === args?.signedAt)));
      return mockMadeCards();
    }
    if (cmd === "load_sessions") return "";                       // #1 (mock: nothing persisted)
    if (cmd === "save_sessions") return null;                     // #1
    if (cmd === "load_stats") {                                   // #7/#10 seeded history for preview
      const now = Date.now(), HR = 3600000, hk = (ms) => Math.floor(ms / HR), models = {};
      const mk = (id, sDay, uDay, days) => {
        const m = { firstServed: now - days * 86400000, firstUsed: now - days * 86400000, servedTotal: 0, usedTotal: 0, lastServed: 0, lastUsed: 0, buckets: {} };
        for (let d = 0; d < days; d++) for (let h = 0; h < 24; h += 3) {
          const k = hk(now - d * 86400000 - h * HR);
          const s = Math.round(sDay / 8 * (0.4 + Math.random())), u = Math.round(uDay / 8 * (0.4 + Math.random()));
          const b = (m.buckets[k] ||= { s: 0, u: 0 }); b.s += s; b.u += u; m.servedTotal += s; m.usedTotal += u;
        }
        models[id] = m;
      };
      mk("tinyllama:latest", 1800, 150, 9); mk("llama3.2:1b", 900, 500, 6); mk("qwen2.5:7b", 0, 1300, 5);
      mk("phi3:mini", 600, 0, 12);   // previously served, no longer loaded → shows as "inactive"
      return JSON.stringify({ models });
    }
    if (cmd === "save_stats") return null;                        // #7
    if (cmd === "device_hostname") return "Work laptop";    // #9
    if (cmd === "app_version") return "0.3.10";                   // mock bundle version
    if (cmd === "appimage_status") return { is_appimage: localStorage.getItem("oh_mock_appimage") === "1", integrated: mk.integrated || false };
    if (cmd === "integrate_appimage") { mk.integrated = true; return null; }
    // The native Save dialog: the saved file's path, or null when it was cancelled (`mk.cancelExport`).
    if (cmd === "export_logs") return mk.cancelExport ? null : "/Users/me/Downloads/OpenHydra logs 2026-12-08 at 09.30.txt";
    if (cmd === "cli_status") return { on_path: !!mk.cliInstalled, resolved: mk.cliInstalled ? "/usr/local/bin/openhydra" : null, source: "/Applications/OpenHydra.app/Contents/MacOS/openhydra-agent", target: "/usr/local/bin/openhydra", managed_broken: false };
    if (cmd === "install_cli") { mk.cliInstalled = true; return { path: "/usr/local/bin/openhydra", method: "symlink", on_path: true, note: null }; }
    if (cmd === "uninstall_cli") { mk.cliInstalled = false; return null; }
    return null;
  }
