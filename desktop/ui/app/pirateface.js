// Pirate Face (pirateface.co): an unrelated index of open model files as torrents, with its own tool
// (`pf`) to download and seed them. Contract: docs/plans-2026-12-11/pirateface-contract.md.
//
//   pfRows(here)              Model details, a model on this computer: "Look it up on Pirate Face"
//                             and "Check with Pirate Face" (the backend asks, only on these clicks).
//   seedSection(link)         "Seed it on Pirate Face": the command to copy, what it needs, what to know
//                             (callers pass no link for a source that is only a guess).
//   runSection(link, fp, by)  "Run it yourself": the download command for a stated Hugging Face source.
//
// The page never asks anyone itself (its CSP allows no outside connection): the two commands do, in
// Rust. In a private deployment both buttons are disabled; the commands to copy stay, as showing a
// command contacts nothing. Everything here is put in the page as text (html`` escapes it).
import { html } from "../html.js";
import { call, listen } from "../bridge.js";
import { state } from "../state.js";
import { render, UI, S, failToast } from "./core.js";
import { code, ic, moreLine } from "./kit.js";

/** Pirate Face's tool, as their instructions run it. */
export const PF_TOOL = "uvx -p 3.13 --from pirateface@latest pf";
const PART = "[A-Za-z0-9][A-Za-z0-9._-]{0,95}";
const REPO_RX = new RegExp(`^${PART}/${PART}$`);
const TAG_RX = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
/** A Hugging Face repository name, by the source-link grammar. */
export const pfRepoOk = (r) => typeof r === "string" && REPO_RX.test(r) && !r.includes("..") && !r.includes("--");
/** The model's page on Pirate Face, for a valid repository; null otherwise. */
export const pfPage = (repo) => (pfRepoOk(repo) ? `https://pirateface.co/${repo}` : null);
/** `{ repo, tag }` of a Hugging Face source link (`hf:` or `hf-ollama:`, the tag for the latter), or null. */
export function hfRepoOf(link) {
  const m = /^(hf|hf-ollama):([^@]+)@([^@]+)$/.exec(String(link || ""));
  if (!m || !pfRepoOk(m[2]) || !TAG_RX.test(m[3])) return null;
  return { repo: m[2], tag: m[1] === "hf-ollama" ? m[3] : null };
}
export const pfSeedLine = (repo) => `${PF_TOOL} seed ${repo}`;
export const pfDownloadLine = (repo) => `${PF_TOOL} download ${repo}`;
const pub = () => state?.settings?.public_network !== false;

// ── what the backend knows, per (engine, model) ──
const key = (engine, model) => engine + "\u0000" + model;
const known = new Map();   // key -> { st: { lookup, check } | null, at, busy, looking }
const MOVING = new Set(["hashing", "asking"]);
function ask(engine, model) {
  const k = key(engine, model), e = known.get(k) || { st: null, at: 0, busy: false, looking: false };
  if (e.busy) return;
  e.busy = true; known.set(k, e);
  call("pirateface_status", { engine, model }).then((st) => { if (st && typeof st === "object") e.st = st; }, () => {}).finally(() => {
    e.busy = false; e.at = Date.now(); render();
    if (MOVING.has(e.st?.check?.state)) setTimeout(() => { if (known.get(k) === e) { e.at = 0; render(); } }, 1000);
  });
}
function statusOf(engine, model) {
  const e = known.get(key(engine, model));
  if (!e || (!e.busy && Date.now() - e.at > (MOVING.has(e.st?.check?.state) ? 950 : 30000))) ask(engine, model);
  return known.get(key(engine, model)) || null;
}
/** For tests: forget everything. */
export function forgetPirateFace() { known.clear(); }
listen("pirateface-changed", (p) => { const e = known.get(key(p?.engine, p?.model)); if (e) e.at = 0; render(); });

const LOOK_TIP = "Sends the SHA-256 fingerprints of this model's files to pirateface.co, which learns that this device has these files.";
const CHECK_TIP = "Reads this device's copy of the file, then sends its fingerprint to pirateface.co, which learns that this device has this file.";
const SEED_TIP = "Seeding: devices that have the whole model and send it to others.";
const PRIVATE = "Pirate Face is never contacted in a private deployment.";
// Seen 11 Dec 2026 on a Mac whose python.org Python 3.13 has no certificate list (its "Install
// Certificates" step never ran): `uvx -p 3.13` picks that Python, its HTTPS check fails, `pf seed` says
// "could not reach https://pirateface.co" and `pf download` quietly takes every file from Hugging Face
// ("not in the cached index"). Shown on a Mac only: whether it happens depends on which Python uvx finds.
const certLine = (what) => (S.os === "mac"
  ? html`<div class="xs dim">On a Mac, if ${what} while the site is up, the Python it runs on may be missing its list of certificates: put SSL_CERT_FILE=/etc/ssl/cert.pem in front of the command.</div>` : "");

function repoRow(r) {
  if (!r || !pfRepoOk(r.repo)) return "";
  const n = (x) => (Number.isFinite(x) && x >= 0 ? Math.floor(x) : null);
  const s = n(r.seeders), l = n(r.leechers);
  const counts = s != null || l != null ? html`<span title="${SEED_TIP}">${s ?? "?"} seeding</span> · ${l ?? "?"} downloading` : "";
  const notes = r.source && counts ? html`this model's source · ${counts}` : r.source ? "this model's source" : counts;
  const terms = typeof r.terms === "string" && r.terms
    ? html`<div class="xs pfterms">${moreLine("pf.terms." + r.repo, `Its licence, ${r.terms}, must be accepted on Pirate Face before Pirate Face gives out the download.`, "Open its page on Pirate Face to read the terms and accept them there.", "accepting its licence")}</div>` : "";
  return html`<li><span class="mono sm">${r.repo}</span>${notes ? html` <span class="xs dim">${notes}</span>` : ""} <button class="lnk sm" data-act="pfOpen" data-arg="${r.repo}" title="${"Opens " + pfPage(r.repo)}">Open on Pirate Face</button>${terms}</li>`;
}

/** Model details rows for a model on this computer (`here`: { engine, model }); `weights`: its published-file view. */
export function pfRows(here, weights = null) {
  if (!here || !here.engine) return "";
  const e = statusOf(here.engine, here.model), st = e?.st;
  const p = pub();
  const lk = !p ? { state: "private_deployment", label: "Not looked up", line: PRIVATE, repos: [], more: 0, can_look: false } : st?.lookup || null;
  const ck = !p ? { state: "private_deployment", label: "Not checked with Pirate Face", line: PRIVATE, can_check: false } : st?.check || null;
  const arg = here.engine + "|" + here.model;
  const looking = !!e?.looking;
  const lookBtn = html`<button class="btn sm out" data-act="pfLookup" data-arg="${arg}" title="${p ? LOOK_TIP : PRIVATE}" ${!p || looking || (lk && !lk.can_look) ? html`disabled` : ""}>${looking ? html`<span class="spin"></span>` : ""}Look it up on Pirate Face</button>`;
  const checkBtn = html`<button class="btn sm out" data-act="pfCheck" data-arg="${arg}" title="${p ? CHECK_TIP : PRIVATE}" ${!p || !ck || !ck.can_check ? html`disabled` : ""}>Check with Pirate Face</button>`;
  const lkLabel = looking ? "Asking Pirate Face…" : lk ? lk.label : "Reading…";
  const repos = lk && !looking && Array.isArray(lk.repos) && lk.repos.length ? html`<ul class="pfrepos">${lk.repos.slice(0, 8).map(repoRow)}</ul>${lk.more > 0 ? html`<div class="xs dim">and ${Math.floor(lk.more)} more repositories</div>` : ""}` : "";
  const noFp = lk?.state === "no_fingerprint" && !looking && weights?.can_check_now
    ? html`<div class="xs dim">Check now, under Published file, reads the file and works them out.</div>` : "";
  const pct = ck?.state === "hashing" && ck.progress?.total > 0 ? Math.max(0, Math.min(100, Math.floor((ck.progress.done * 100) / ck.progress.total))) : null;
  return html`<dl class="kv wpf"><dt>Pirate Face</dt><dd><div class="row tight"><span>${lkLabel}</span>${lookBtn}</div>${lk?.line && !looking ? html`<div class="xs dim">${lk.line}</div>` : ""}${noFp}${repos}</dd>
    <dt>By Pirate Face's record</dt><dd><div class="row tight"><span>${ck ? ck.label : "Reading…"}</span>${checkBtn}</div>${pct != null ? html`<div class="wbar" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><i style="${"width:" + pct + "%"}"></i></div>` : ""}${ck?.line ? html`<div class="xs dim">${ck.line}</div>` : ""}</dd></dl>`;
}

// ── commands to copy (contact nothing) ──
const open = (k) => !!(S.pfOpen && S.pfOpen[k]);
const toggle = (k, title) => html`<button class="lnk sm pftoggle" data-act="pfToggle" data-arg="${k}" aria-expanded="${open(k) ? "true" : "false"}">${ic("chev", "sm")}${title}</button>`;

/** "Seed it on Pirate Face" for a model this computer has, whose source `link` is a Hugging Face repository. */
export function seedSection(link, k = "seed") {
  const h = hfRepoOf(link); if (!h) return "";
  const id = "seed|" + k;
  const body = open(id) ? html`<div class="col tight sm pfbody">
    <p>Seeding means your device sends this model's files to other people who download it through Pirate Face, so it stays available even if its publisher takes it down. OpenHydra doesn't seed: Pirate Face's own tool does it when you run this command in a terminal:</p>
    ${code(pfSeedLine(h.repo), true)}
    <div>It needs:</div><ul class="pflist"><li>uv, which runs Pirate Face's tool (docs.astral.sh/uv)</li><li>A Pirate Face account key: the tool asks for it; OpenHydra never sees it</li><li>Transmission or qBittorrent running, with remote control turned on</li></ul>
    <div>Know before you start:</div><ul class="pflist"><li>Other people downloading the model see your device's IP address.</li><li>It uses your upload bandwidth while it seeds.</li></ul>
    <div class="xs dim">Before it seeds, the tool uses the model's files if they are in the Hugging Face download cache, and otherwise has your torrent program download what is missing, which can be many gigabytes. If Pirate Face doesn't list the model yet, the tool downloads it from Hugging Face and submits it to Pirate Face first.</div>
    ${certLine("the tool says it could not reach pirateface.co")}</div>` : "";
  return html`<div class="pfsec">${toggle(id, "Seed it on Pirate Face")}${body}</div>`;
}

/** "Run it yourself" for a stated Hugging Face source `link`; `fp`: a stated weights fingerprint; `by`: "card" or "network". */
export function runSection(link, fp = "", by = "card", k = "") {
  const h = hfRepoOf(link); if (!h) return "";
  const id = "run|" + (k || link);
  const stated = typeof fp === "string" && /^sha256:[0-9a-f]{64}$/.test(fp);
  const body = open(id) ? html`<div class="col tight sm pfbody">
    <p>Get the model from the Hugging Face repository ${by === "card" ? "the card states" : "the peers sharing it state"}, with Pirate Face's download tool. That repository is ${by === "card" ? "the card maker's" : "their"} statement: nobody has checked it. Most models need no account; for some, the licence must first be accepted on Pirate Face or Hugging Face.</p>
    ${code(pfDownloadLine(h.repo), true)}
    <div class="xs dim">It downloads every file in the repository${h.tag ? html`; this model is the ${h.tag} one` : ""}. It tries other people's devices first for the files Pirate Face has (currently not for a torrent that holds one file), and gets the others, and any file that stops arriving for a minute, from Hugging Face. For one file only, add --file and the file's name.</div>
    <div class="xs dim">While it downloads it also sends pieces to other downloaders, who see your IP address. With --no-upload it sends nothing, but then it can't use the swarm: files wait a minute, then come from Hugging Face. It needs uv (docs.astral.sh/uv).</div>
    <div class="xs dim">Then load it in an engine on this device and share it: the app then shows where it came from and can check its file.</div>
    ${stated ? html`<div class="xs dim">${by === "card" ? "The card states" : "The peers sharing it state"} a weights fingerprint. Once the model is on this device, Model details shows this device's own fingerprint (advanced details), so you can compare the two: if they differ, it isn't the same file.</div>` : ""}
    ${certLine(`every file comes "from Hugging Face (not in the cached index)" or the tool says it could not reach pirateface.co`)}</div>` : "";
  return html`<div class="pfsec">${toggle(id, "Run it yourself")}${body}</div>`;
}

Object.assign(UI.acts, {
  pfToggle: (k) => { S.pfOpen = { ...(S.pfOpen || {}), [k]: !open(k) }; },
  // Opens the model's page on Pirate Face in the browser, built here from a checked name.
  pfOpen: (repo) => { const url = pfPage(repo); if (url) call("open_external", { url }).catch((e) => failToast("Couldn't open it", e)); return false; },
  pfLookup: async (a) => {
    const i = String(a || "").indexOf("|"); if (i < 0 || !pub()) return false;
    const engine = a.slice(0, i), model = a.slice(i + 1), k = key(engine, model);
    const e = known.get(k) || { st: null, at: 0, busy: false, looking: false };
    if (e.looking) return false;
    e.looking = true; known.set(k, e); render();
    try {
      const v = await call("pirateface_lookup", { engine, model });
      if (v && typeof v === "object") e.st = { ...(e.st || {}), lookup: v };
    } catch { /* never fails; nothing to show */ } finally { e.looking = false; render(); }
  },
  pfCheck: async (a) => {
    const i = String(a || "").indexOf("|"); if (i < 0 || !pub()) return false;
    const engine = a.slice(0, i), model = a.slice(i + 1), k = key(engine, model);
    const e = known.get(k) || { st: null, at: 0, busy: false, looking: false };
    known.set(k, e);
    try {
      const v = await call("pirateface_check", { engine, model });
      if (v && typeof v === "object") { e.st = { ...(e.st || {}), check: v }; e.at = Date.now(); }
      if (MOVING.has(v?.state)) setTimeout(() => { if (known.get(k) === e) { e.at = 0; render(); } }, 1000);
    } catch { /* never fails */ } finally { render(); }
  },
});
