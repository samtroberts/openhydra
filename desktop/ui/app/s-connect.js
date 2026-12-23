// Connect tools: one-click tools, the local API, your own keys, and other ways in.
//
// Live: which coding tools are here and connected (connector_status), Connect / Disconnect / Test,
// the models a tool sees, the /model choices made inside tools (active_pins), the openhydra command
// (cli_status), and the local API's address, port and running state. Everything else is drawn as
// designed and marked Planned.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { liveModels, displayModelName } from "../models.js";
import { pinRows } from "../pins.js";
import { S, UI, defaults, render, toast, errorToast, failToast, confirmAsk, openByApp } from "./core.js";
import { emit } from "../bus.js";
import { mname, ic, pill, tabs, seg, code, copyBtn, note, tech, fld, inp, setrow, stepper, swAct, mlogo, planned, plannedInline, plannedScreen, tabItems, moreP, moreNote, hidePlanned, liveTab } from "./kit.js";
import { gateway, ensureGateway, refreshState } from "./live.js";

// The tabs, [id, label, planned?]: the tab row and the sidebar's sub-items both use this list.
// "Your own keys" isn't badged, but all of it is planned (the fourth element): a build without Planned parts leaves it out.
export const CONNECT_TABS = [["tools", "Tools"], ["api", "Local API"], ["keys", "Your own keys", false, true], ["more", "More ways in"]];
UI.sideTabs.connect = { key: "connectTab", tabs: CONNECT_TABS };
defaults({
  connectTab: "tools", toolTest: {}, apiLang: "curl", keyShown: false, apiTry: "", toolq: "", otel: "", connHow: false,
  byok: { anthropic: { on: false, key: "", models: "" }, gemini: { on: false, key: "", models: "" }, embed: { on: false, key: "", models: "" } },
  rl: { inflight: 0, rps: 0 },
  tools: {},   // per tool, what the user chose here: { cur: surface, models: [ids] }
});

const AUTO = "openhydra/auto";
// The mark and the name on each card (constants; a tool this build doesn't know shows its own label).
const BRAND = { claude: ["CC", "Claude Code"], codex: ["CX", "Codex"], opencode: ["OC", "OpenCode"], continue: ["VS", "VS Code · Continue"], pi: ["PI", "Pi"], hermes: ["HE", "Hermes"] };
const ORDER = ["claude", "codex", "opencode", "continue", "pi", "hermes"];
const SURF = { terminal: "Terminal", editor: "Editor", app: "App" };
const surfLabel = (s) => SURF[s] || "App";

// ── this screen's own reads ──
let tools = null;      // connector_status(), or null before the first answer
let toolsErr = "";
let cli = null;        // cli_status(), { error: true } when the check failed, null before the first answer
let pins = [];         // rows from pins.js
const at = { tools: 0, cli: 0, pins: 0 }, seq = { tools: 0, cli: 0, pins: 0 }, loading = { tools: false, cli: false, pins: false };
const busy = {};       // tool key -> a Connect or Disconnect is running (one at a time per card)
const pinBusy = {};    // client -> its "Back to automatic" is running
const testTimers = {}; // tool key -> the timer that takes a test result away
const wslLines = {};   // tool key -> what the last Connect here did inside WSL (Windows)
let cliBusy = "";      // "install" | "remove" while one runs
// The local API key, only while the user has asked to see it (the backend asks in a native dialog
// first). Kept here and nowhere else: never in S, never stored; dropped on leaving this screen.
let shownKey = "";
let keyBusy = "";      // "show" | "new" while one runs
UI.after.push(() => { if (shownKey && S.screen !== "connect") shownKey = ""; });
let gwBusy = "";       // "start" | "stop" | "restart" while one runs
let extras = null;     // { title, lines } for the OK-only box after a Connect or Disconnect
// The "See what changes" dialog: { arg, key, st: "loading" | "ok" | "err", plan, err }.
let pv = null;
let pvSeq = 0;

// Only the latest call of each kind is kept: an older answer arriving last would undo a newer one.
async function loadTools() {
  const n = ++seq.tools; loading.tools = true;
  try { const r = await call("connector_status"); if (n === seq.tools) { tools = Array.isArray(r) ? r : []; toolsErr = ""; } }
  catch (e) { if (n === seq.tools) { toolsErr = String(e); if (!tools) tools = []; } }
  if (n === seq.tools) { loading.tools = false; at.tools = Date.now(); }
}
async function loadCli() {
  const n = ++seq.cli; loading.cli = true;
  let r;
  try { r = (await call("cli_status")) || { error: true }; } catch { r = { error: true }; }
  if (n === seq.cli) { cli = r; loading.cli = false; at.cli = Date.now(); }
}
async function loadPins() {
  const n = ++seq.pins; loading.pins = true;
  let rows = [];
  try { rows = pinRows(await call("active_pins")); } catch { /* the local API isn't answering: no rows */ }
  if (n === seq.pins) { pins = rows; loading.pins = false; at.pins = Date.now(); }
}
/** While the screen shows, keep its reads current (the status poll repaints every few seconds). */
function freshen() {
  const now = Date.now();
  if (!loading.tools && now - at.tools > 2500) loadTools().then(render);
  if (!loading.pins && now - at.pins > 15000) loadPins().then(render);
  if (!loading.cli && now - at.cli > 30000) loadCli().then(render);
}
(UI.boot ||= []).push(async () => { await Promise.all([loadTools(), loadCli(), loadPins()]); });
(UI.badges ||= {}).connect = () => (tools || []).filter((t) => t.connected).length;

// ── small facts ──
export const origin = () => gateway().url.replace(/\/v1\/?$/, "");
const hostPort = () => origin().replace(/^https?:\/\//, "");
export const keyPath = () => (S.os === "win" ? "%USERPROFILE%\\.openhydra\\gateway.key" : "~/.openhydra/gateway.key");
const byKey = (k) => (tools || []).find((t) => t.key === k);
const brand = (st) => BRAND[st.key] || [String(st.label || st.key || "?").slice(0, 2).toUpperCase(), st.label || st.key];
/**
 * A tool's two-letter mark. It carries the tool's kind, and logos.js paints the tool's logo over it.
 * Those logos ship inside the app, so they show whatever the "model logos" setting says; the
 * tooltip then names the tool.
 */
export const toolMark = (st, cls = "") => html`<span class="mlogo ${cls}" data-tool="${st.kind || st.key}">${brand(st)[0]}</span>`;
/** The tool's name as the cards show it. */
export const toolName = (st) => brand(st)[1];
/** The tools in the order the cards show them; `ready` is false before the first answer. */
export function toolList() {
  const list = tools ? [...tools].sort((a, b) => (ORDER.indexOf(a.key) + 1 || 99) - (ORDER.indexOf(b.key) + 1 || 99)) : [];
  return { ready: !!tools, list, err: toolsErr, loading: loading.tools };
}
/** Keep the tool list current while a screen that shows it is open. */
export function freshTools() { if (!loading.tools && Date.now() - at.tools > 2500) loadTools().then(render); }
/** The command that starts a connected terminal tool, or "" for a tool with no terminal side. */
export const runCmd = (st) => (surfaces(st).includes("terminal") ? "openhydra " + (st.natural_verb || "launch") + " " + st.key : "");
/** A Connect or Disconnect is running for this tool. */
export const toolBusy = (k) => !!busy[k];
/** The models a connected tool's config names (the first is the one a single-model tool uses). */
export const toolModels = (st) => st.declared_models || [];
const ui = (k) => (S.tools[k] ||= {});
const surfaces = (st) => (Array.isArray(st.surfaces) && st.surfaces.length ? st.surfaces : ["terminal"]);
function surfOf(st) { const all = surfaces(st), cur = S.tools[st.key]?.cur; return all.includes(cur) ? cur : all[0]; }
/** The models to declare in the tool: what the user chose here, else what its config already declares. */
function chosen(st) { const m = S.tools[st.key]?.models; return Array.isArray(m) ? m : (st.declared_models || []); }
const sameSet = (a, b) => a.length === b.length && a.every((x) => b.includes(x));
/** "installed" | "broken" | "missing" | "error" | "" (not checked yet). */
function cliKind() { return !cli ? "" : cli.error ? "error" : cli.managed_broken ? "broken" : cli.on_path ? "ok" : "missing"; }

// POSIX single-quoting for the copy-to-terminal command (the same rule as the CLI's own): a model
// name from the network can't run anything when the line is pasted.
const shellQuote = (v) => "'" + String(v).replace(/'/g, "'\\''") + "'";
const oneLine = (v) => String(v).replace(/[\u0000-\u001f\u007f]/g, " ");

/** The Terminal surface shows the command to run; App and Editor a short note (there is no command). */
function snippet(st, surf) {
  const models = chosen(st);
  if (surf === "terminal") {
    const lines = [];
    if (models.length) lines.push("openhydra connect " + st.key + models.map((m) => " --model " + shellQuote(m)).join(""));
    lines.push("openhydra " + (st.natural_verb || "launch") + " " + st.key);
    return lines.join("\n");
  }
  const where = surf === "editor" ? "your editor" : "the app";
  const head = "# Connect writes " + brand(st)[1] + "'s config, then open " + where + ": it reads it.";
  if (st.single_model) return head + "\n# model: " + (models.length ? oneLine(models[0]) : AUTO);
  return head + (models.length ? "\n# models in its menu: " + oneLine(models.join(", ")) : "") + "\n# model: " + AUTO;
}

// ── the first call, with this computer's address and where the key is kept ──
const BODY = '{"model":"openhydra/auto","messages":[{"role":"user","content":"hello"}]}';
function firstCall(lang) {
  const o = origin();
  if (lang === "python") return [
    "from pathlib import Path", "from openai import OpenAI", "",
    'key = (Path.home() / ".openhydra" / "gateway.key").read_text().strip()',
    'client = OpenAI(base_url="' + o + '/v1", api_key=key)',
    "reply = client.chat.completions.create(", '    model="openhydra/auto",', '    messages=[{"role": "user", "content": "hello"}],', ")",
    "print(reply.choices[0].message.content)"].join("\n");
  if (lang === "js") return [
    'import OpenAI from "openai";', 'import { readFileSync } from "node:fs";', 'import { homedir } from "node:os";', 'import { join } from "node:path";', "",
    'const apiKey = readFileSync(join(homedir(), ".openhydra", "gateway.key"), "utf8").trim();',
    'const client = new OpenAI({ baseURL: "' + o + '/v1", apiKey });',
    "const reply = await client.chat.completions.create({", '  model: "openhydra/auto",', '  messages: [{ role: "user", content: "hello" }],', "});",
    "console.log(reply.choices[0].message.content);"].join("\n");
  if (lang === "anthropic") return [
    "from pathlib import Path", "import anthropic", "",
    'key = (Path.home() / ".openhydra" / "gateway.key").read_text().strip()',
    'client = anthropic.Anthropic(base_url="' + o + '", api_key=key)',
    "msg = client.messages.create(", '    model="openhydra/auto", max_tokens=512,', '    messages=[{"role": "user", "content": "hello"}],', ")",
    "print(msg.content[0].text)"].join("\n");
  if (S.os === "win") return [
    '$key = Get-Content "$HOME\\.openhydra\\gateway.key"',
    "Invoke-RestMethod " + o + "/v1/chat/completions -Method Post `",
    '  -Headers @{ Authorization = "Bearer $key" } -ContentType "application/json" `',
    "  -Body '" + BODY + "'"].join("\n");
  return [
    "curl " + o + "/v1/chat/completions \\",
    '  -H "Authorization: Bearer $(cat ~/.openhydra/gateway.key)" \\',
    '  -H "Content-Type: application/json" \\',
    "  -d '" + BODY + "'"].join("\n");
}
/** One line that proves the address and the key work: it lists the models. */
function oneCurl() {
  const o = origin();
  return S.os === "win"
    ? "curl.exe " + o + '/v1/models -H "Authorization: Bearer $(Get-Content $HOME\\.openhydra\\gateway.key)"'
    : "curl " + o + '/v1/models -H "Authorization: Bearer $(cat ~/.openhydra/gateway.key)"';
}

// ── the strip the screen opens with: address, key, one line to try ──
function quickStart() {
  const g = gateway(), o = origin(), kp = keyPath();
  const state = g.on ? pill("Running", "ok") : pill("Stopped", "bad");
  const start = g.on ? "" : html`<button class="btn sm out" data-act="gwToggle" ${gwBusy ? html`disabled` : ""}>${gwBusy === "start" ? "Starting…" : "Start"}</button>`;
  return html`<div class="panel pad col"><dl class="kv" style="align-items:center">
    <dt>Address</dt><dd class="row nw tight"><code class="code one grow">${o + "/v1"}</code>${copyBtn(o + "/v1")}${state}${start}</dd>
    <dt>Key</dt><dd class="row nw tight"><code class="code one grow">${kp}</code>${copyBtn(kp, "Copy path")}</dd>
    <dt>Try it</dt><dd>${code(oneCurl(), true)}</dd></dl>
    ${moreP("connect.key-note", "The key is kept in that file, readable only by your account.", "Tools you connect below are given it for you.", { cls: "sm sub", name: "the key" })}</div>`;
}

// ── Tools ──
function testLine(k) {
  const t = S.toolTest[k]; if (!t) return "";
  if (t.st === "run") return html`<div class="sm" style="color:var(--ink2)"><span class="spin"></span> Sending a 1-token test request through the local API… the first one can take up to 20 s while a provider loads the model.</div>`;
  if (t.st === "ok") return html`<div class="sm" style="color:var(--ok)">✓ Local API OK · answered by ${t.model} · ${t.secs} s <span class="sub">· this checks the local API, not the tool's own config</span></div>`;
  return html`<div class="sm" style="color:var(--bad)">✕ Test failed: ${t.err}</div>`;
}
function testBtn(k) {
  const running = S.toolTest[k]?.st === "run";
  return html`<button class="btn sm out" data-act="toolTest" data-arg="${k}" ${running ? html`disabled` : ""}>${running ? "Testing…" : "Test"}</button>`;
}
function modelRow(st) {
  if (!st.declares_models) return "";
  const k = st.key, models = chosen(st), popArg = "toolmodel|" + k + "|300";
  const pending = st.connected && !sameSet(models, st.declared_models || []);
  const apply = pending ? html`<div class="row tight sm"><span class="sub">Not written to its config yet.</span><button class="btn sm out" data-act="toolConnect" data-arg="${k}" ${busy[k] ? html`disabled` : ""}>Update</button></div>` : "";
  if (st.single_model) {
    const cur = models.length ? displayModelName(models[0]) : AUTO;
    return html`<div class="row tight sm"><span class="sub">Model</span><button class="mpick" style="height:25px" data-act="pop" data-arg="${popArg}" title="${models[0] || AUTO}">${cur}${ic("chev", "sm")}</button></div>${apply}`;
  }
  const chips = models.map((m) => html`<span class="pill" title="${m}">${displayModelName(m)}<button class="ib sm" style="width:14px;height:14px" data-act="toolRmModel" data-arg="${k + ":" + m}" title="Remove">${ic("x", "sm")}</button></span>`);
  return html`<div class="row tight sm" style="row-gap:4px"><span class="sub">Models</span><span class="pill br">openhydra/auto · always</span>${chips}<button class="chip" style="height:22px;padding:0 8px;font-size:11.5px" data-act="pop" data-arg="${popArg}">${ic("plus", "sm")}Add</button></div>${apply}`;
}
function toolCard(st) {
  const k = st.key, name = brand(st)[1], all = surfaces(st), surf = surfOf(st), term = surf === "terminal";
  if (st.config_error) {
    // Neither Connect nor Disconnect can work on a config that doesn't parse: say what is wrong and
    // where. They come back by themselves once the file reads.
    const showFile = plannedInline(html`<button class="btn sm out">${ic("folder")}Show file</button>`, "The app can only show files in its own folder");
    return html`<div class="panel pad col" style="border-color:var(--bad)"><div class="row nw">${toolMark(st)}<b class="grow">${name}</b>${pill("Can't read its config", "bad")}</div>
      <span class="sm sub">Fix <span class="mono">${st.config_path || "the file"}</span>, then Connect and Disconnect come back.</span><code class="code one">${st.config_error}</code>
      ${testLine(k)}<div class="row tight">${showFile}<button class="btn sm gh" data-act="toolFix" data-arg="${k}">Check again</button><span class="grow"></span>${testBtn(k)}</div></div>`;
  }
  const dis = busy[k] ? html`disabled` : "";
  const segs = all.map((s) => html`<button aria-selected="${surf === s ? "true" : "false"}" data-act="set" data-arg="${"tools." + k + ".cur=" + s}">${surfLabel(s)}</button>`);
  const head = all.length > 1 ? html`<span class="seg">${segs}</span>` : pill(surfLabel(all[0]), "");
  const status = st.connected ? html`<b style="font-weight:500">Connected</b><span class="sub">for all projects on this device</span>` : st.installed ? "Installed, not connected" : "Not found on this device";
  const wsl = S.os === "win" && st.connected ? (wslLines[k] || []).map((l) => html`<div class="xs dim">${ic("info", "sm")} WSL: ${l}</div>`) : "";
  const short = st.label || name;
  // A tool the app didn't find can still be connected (it may be installed where the app didn't look).
  const missing = st.installed ? "" : html`<div class="row tight sm"><span class="sub">Connect still works if ${short} is installed somewhere else.</span>${plannedInline(html`<button class="btn sm out">${ic("ext")}Get ${short}</button>`, "Installing a missing tool from here is planned")}<button class="btn sm gh" data-act="toolFound" data-arg="${k}">Check again</button></div>`;
  const open = term ? "" : html`<button class="btn sm pri" data-act="toolOpen" data-arg="${k}" ${dis}>Open</button>`;
  const acts = st.connected
    ? html`${open}<span class="grow"></span><button class="btn sm gh bad" data-act="toolDisconnect" data-arg="${k}" ${dis}>${busy[k] === "off" ? "Disconnecting…" : "Disconnect"}</button>`
    : html`<button class="lnk sm" data-act="toolPlan" data-arg="${k}">See what changes</button><span class="grow"></span><button class="btn sm out" data-act="toolConnect" data-arg="${k}" ${dis}>Connect</button><button class="btn sm pri" data-act="toolConnect" data-arg="${k + ":go"}" ${dis}>${term ? "Connect & copy command" : "Connect & open"}</button>`;
  return html`<div class="panel pad col"><div class="row nw">${toolMark(st)}<b class="grow">${name}</b>${head}</div>
    <div class="row tight sm"><span class="dot ${st.connected ? "" : st.installed ? "info" : "off"}"></span>${status}</div>
    ${code(snippet(st, surf))}${modelRow(st)}${missing}${wsl}${testLine(k)}
    <div class="row tight" style="margin-top:auto">${testBtn(k)}${acts}</div></div>`;
}
const HOW = [["1", "Connect", "Adds an OpenHydra entry to the tool's config file. Your original is backed up."], ["2", "Use the tool as usual", "It talks to the local API on this device, which finds a model on the network."], ["3", "Disconnect any time", "Removes only the OpenHydra entry. Edits you made since are kept."]];
const SNIPS = [
  ["NV", "Neovim · codecompanion", "Editor", (o) => 'adapter = "openai_compatible"\nurl = "' + o + '/v1"\nmodel = "openhydra/auto"'],
  ["EM", "Emacs · gptel", "Editor", (o, hp) => '(gptel-make-openai "OpenHydra"\n  :host "' + hp + '" :protocol "http"\n  :models \'("openhydra/auto"))'],
  ["CW", "OpenClaw", "Terminal", (o) => "openclaw config set model.baseUrl \\\n  " + o + "/v1\nopenclaw config set model.name openhydra/auto"],
];
function cliBanner() {
  const kind = cliKind();
  if (kind !== "missing" && kind !== "broken") return "";   // never on "couldn't check": the More ways in tab has the row
  const body = kind === "missing"
    ? html`<b>The <span class="mono">openhydra</span> command isn't installed yet.</b> The terminal commands below won't run until it is.`
    : html`<b>The <span class="mono">openhydra</span> command is installed but broken</b> (the app was moved). Repair it so the terminal commands run.`;
  const label = cliBusy === "install" ? "Installing…" : kind === "missing" ? "Install the command" : "Repair";
  return note("warn", "term", body, html`<button class="btn sm pri" data-act="cliInstall" ${cliBusy ? html`disabled` : ""}>${label}</button>`);
}
function pinPanel() {
  if (!pins.length) return "";
  const rows = pins.map((r) => html`<div class="row" style="padding:9px 16px;border-bottom:1px solid var(--line)"><span class="grow"><b style="font-weight:500">${r.tool}</b> uses ${mname(r.model)} instead of choosing automatically <span class="dim sm">· ${r.lapse}</span></span><button class="btn sm out" data-act="pinClear" data-arg="${r.client}" ${pinBusy[r.client] ? html`disabled` : ""}>Back to automatic</button></div>`);
  return html`<div class="panel"><div class="phd"><h3 class="grow">Models chosen inside a tool with <span class="mono">/model</span></h3></div>${rows}<div class="listnote">${moreNote("connect.pins-note", html`In the tool itself, <span class="mono">/model auto</span> does the same. <span class="mono">/models</span> lists what's available, and <span class="mono">/help</span> lists the commands.`, { name: "models chosen inside a tool" })}</div></div>`;
}
function connectTools() {
  const steps = HOW.map((r) => html`<div class="col tight"><span class="pill br" style="width:fit-content">${r[0]}</span><b>${r[1]}</b><span class="sm sub">${r[2]}</span></div>`);
  const list = toolList().list;
  const cards = !tools ? html`<div class="row tight sm sub"><span class="spin"></span> Looking for coding tools on this device…</div>`
    : list.length ? html`<div class="gauto" style="grid-template-columns:repeat(auto-fill,minmax(300px,1fr))">${list.map(toolCard)}</div>`
    : note("bad", "warn", html`<b>Couldn't look for your tools.</b> <span class="mono xs">${toolsErr || "No tools were reported."}</span>`, html`<button class="btn sm out" data-act="toolsReload">Try again</button>`);
  const o = origin(), hp = hostPort();
  const snips = SNIPS.map(([l, n, s, c]) => html`<div class="panel pad col"><div class="row nw"><span class="mlogo">${l}</span><b class="grow">${n}</b>${pill(s, "")}</div>${code(c(o, hp))}</div>`);
  return html`${cliBanner()}
    <details class="panel pad" ${S.connHow ? html`open` : ""}><summary data-act="toggle" data-arg="connHow"><b>How connecting works</b> <span class="sub sm">· it writes one block into the tool's own config, and backs yours up first</span></summary><div class="g3" style="margin-top:10px">${steps}</div>
      <div class="sm sub" style="margin-top:10px">From a terminal, <span class="mono">openhydra launch &lt;tool&gt;</span> connects a tool and starts it; <span class="mono">openhydra connect &lt;tool&gt;</span> only connects it. Inside a tool, <span class="mono">/models</span> lists what's available and <span class="mono">/model &lt;id&gt;</span> chooses one. Pi and OpenCode have a <span class="mono">/model</span> of their own, so give them the id with <span class="mono">--model &lt;id&gt;</span>.</div></details>
    ${pinPanel()}
    <div class="row"><h3 class="grow">One click</h3><span class="sm sub">Connect writes the config for you</span></div>
    ${cards}
    <div class="row"><h3 class="grow">Copy a snippet</h3><span class="sm sub">For tools OpenHydra doesn't write config for. Give each the key in <span class="mono">${keyPath()}</span> as its API key.</span></div>
    <div class="gauto" style="grid-template-columns:repeat(auto-fill,minmax(300px,1fr))">${snips}</div>`;
}

// ── Local API ──
// Example rows for the parts that aren't built (shown only inside planned()).
const EX_RECENT = [["21:25:02", "Claude Code", "claude-sonnet-4 → auto", "qwen3-coder:30b", 1840, "24.2 s", "200"], ["21:24:11", "curl", "openhydra/auto", "qwen3:8b", 212, "5.1 s", "200"], ["21:20:47", "Codex", "openhydra/auto", "—", 0, "60.0 s", "503 upstream_overloaded"], ["21:18:30", "OpenCode", "qwen3:8b", "qwen3:8b", 96, "2.3 s", "200"]];
const EX_ENDPOINTS = [["POST", "/v1/chat/completions", "OpenAI chat, streaming, tools"], ["POST", "/v1/messages", "Anthropic messages, streaming, tool use"], ["POST", "/v1/responses", "OpenAI Responses, for Codex"], ["GET", "/v1/models", "Ids; context, speed, price and trust planned"], ["POST", "/v1/embeddings", "With your own key only"], ["GET", "/health · /metrics", "Liveness; Prometheus numbers (metrics need the key)"], ["GET", "/v1/openhydra/pins", "Models chosen with /model, and when each choice ends"], ["POST", "/v1/openhydra/pins/clear", "Back to automatic for one tool"], ["POST", "/v1/images · /v1/audio", "Media currently comes back through chat"]];
const EX_ERRORS = [["400", "invalid_request_error · bad request, or larger than 2 MB"], ["401", "invalid_request_error · missing or invalid key"], ["402", "payment_required · the peer asks a price: open or top up a payment channel with it in Wallet › Payment channels"], ["403", "forbidden · sent by a web page, or not addressed to this device"], ["429", "rate_limit_exceeded · wait 1 s"], ["502", "upstream_error · the engine or the connection failed; also a conversation too long for the model"], ["503", "no_provider · nobody serves that model"], ["503", "upstream_overloaded · peers busy, safe to retry"], ["503", "server_overloaded · this device is at its own limit"], ["503", "card_provider_unavailable · your card's peer is offline, busy or refused"], ["504", "upstream_timeout · no answer in time"]];
const REF_WHY = "A reference the app can vouch for is planned";

function apiPanel() {
  const g = gateway(), o = origin(), kp = keyPath();
  const toggleLabel = gwBusy === "start" ? "Starting…" : gwBusy === "stop" ? "Stopping…" : g.on ? "Stop" : "Start";
  const dis = gwBusy ? html`disabled` : "";
  const kdis = keyBusy ? html`disabled` : "";
  const keyCtl = shownKey
    ? html`${copyBtn(shownKey, "Copy")}<button class="btn sm out" data-act="keyHide">${ic("eyeoff")}Hide</button>`
    : html`${copyBtn(kp, "Copy path")}<button class="btn sm out" data-act="keyShow" ${kdis}>${ic("eye")}${keyBusy === "show" ? "Asking…" : "Show"}</button>`;
  const keyNew = html`<button class="btn sm gh" data-act="keyNew" title="The current key stops working. Tools you connected here are updated." ${kdis}>${keyBusy === "new" ? "Making…" : "New key"}</button>`;
  return html`<div class="panel pad col"><div class="row"><h3 class="grow">Your local API</h3>${g.on ? pill("Running", "ok") : pill("Stopped", "bad")}<button class="btn sm out" data-act="gwToggle" ${dis}>${toggleLabel}</button><button class="btn sm gh" data-act="restartGateway" title="Applies a changed port. Chats in progress are cut off." ${dis}>${gwBusy === "restart" ? "Restarting…" : "Restart"}</button></div>
    <dl class="kv" style="align-items:center"><dt>OpenAI-style address</dt><dd class="row nw tight"><code class="code one grow">${o + "/v1"}</code>${copyBtn(o + "/v1")}</dd><dt>Anthropic-style address</dt><dd class="row nw tight"><code class="code one grow">${o}</code>${copyBtn(o)}</dd><dt>Key</dt><dd class="col tight"><code class="code keybox" style="white-space:pre-wrap;overflow-wrap:anywhere" title="${shownKey ? "The key itself: anything that has it can use the local API" : "The file the key is kept in"}">${shownKey || kp}</code><div class="row tight">${keyCtl}${keyNew}</div></dd></dl>
    ${moreP("connect.api-note", "Only programs on this device can reach it.", html`Web pages are refused. The key is kept in <span class="mono">${kp}</span>, readable only by your account. Showing it or making a new one asks you first.`, { cls: "sm sub", name: "who can reach the local API" })}
    <span class="sm sub">Anyone using this local API with one of its keys can also use the models of cards that work as keys held on this device.</span></div>`;
}
function connectApi() {
  const lang = ["curl", "python", "js", "anthropic"].includes(S.apiLang) ? S.apiLang : "curl";
  const first = html`<div class="panel pad col"><div class="row"><h3 class="grow">First call</h3>${seg("apiLang", [["curl", S.os === "win" ? "PowerShell" : "curl"], ["python", "Python"], ["js", "JavaScript"], ["anthropic", "Anthropic SDK"]])}</div>${code(firstCall(lang))}
    <div class="row tight">${plannedInline(html`<button class="btn sm pri">${ic("play")}Run it here</button>`, "Running a test call in the app is planned")}<span class="sm sub">It reads the key from the file, so the key isn't pasted into your script.</span></div></div>`;
  const recentRows = EX_RECENT.map((r) => html`<tr><td class="mono sm">${r[0]}</td><td>${r[1]}</td><td class="mono sm">${r[2]}</td><td class="mname">${r[3]}</td><td class="n">${r[4] || "—"}</td><td class="n">${r[5]}</td><td>${r[6] === "200" ? pill("200", "ok") : pill(r[6], "bad")}</td></tr>`);
  const recent = planned(html`<div class="panel"><div class="phd"><h3 class="grow">Recent requests</h3><span class="sm sub">from tools and scripts on this device</span></div><div class="tw"><table><thead><tr><th>When</th><th>From</th><th>Asked for</th><th>Answered by</th><th class="n">Tokens</th><th class="n">Time</th><th>Result</th></tr></thead><tbody>${recentRows}</tbody></table></div></div>`, "A list of recent requests is planned");
  const names = planned(html`<div class="panel pad col"><h3>Model names to send</h3><dl class="kv sm"><dt class="mono">openhydra/auto</dt><dd>Picks a trusted model for each request. Skips very small models when the request has tools.</dd><dt class="mono">auto:fast · :best · :cheap</dt><dd>State what you want it to favour.</dd><dt class="mono">qwen3:8b</dt><dd>Any id from <span class="mono">GET /v1/models</span>. If nobody serves it you get <span class="mono">no_provider</span>, not a different model.</dd><dt class="mono">claude-*</dt><dd>Treated as auto on the Anthropic address, so Claude Code works unchanged.</dd></dl></div>`, REF_WHY);
  const epRows = EX_ENDPOINTS.map((r) => html`<div class="row nw tight top"><span class="pill ${r[0] === "GET" ? "info" : "br"}" style="min-width:42px;justify-content:center">${r[0]}</span><span class="grow"><span class="mono">${r[1]}</span><div class="dim">${r[2]}</div></span></div>`);
  const endpoints = planned(html`<div class="panel pad col"><h3>Endpoints</h3><div class="col tight sm">${epRows}</div></div>`, REF_WHY);
  const errRows = EX_ERRORS.map((r) => html`<div class="row nw tight"><span class="mono" style="min-width:30px">${r[0]}</span><span class="mono dim">${r[1]}</span></div>`);
  const errors = planned(html`<div class="panel pad col"><h3>Errors you can rely on</h3><div class="col tight sm">${errRows}</div><span class="sm sub">Replies also carry <span class="mono">x-openhydra-model</span> and <span class="mono">x-openhydra-route</span>, so a script can see what answered and why. On the Anthropic address the same failures use Anthropic's names, such as <span class="mono">529 overloaded_error</span> and <span class="mono">api_error</span>. On <span class="mono">/v1/responses</span> a failed reply carries a code Codex acts on, such as <span class="mono">context_length_exceeded</span>.</span></div>`, "A table of error codes you can rely on is planned");
  const controls = planned(html`<div class="panel pad col"><h3>Per-request controls</h3><dl class="kv sm"><dt class="mono">x-openhydra-min-authenticity</dt><dd>A0, A1 or A2: the lowest trust level to accept. It can raise your setting, never lower it.</dd><dt class="mono">x-openhydra-fallback</dt><dd>ask, same-version or never: what to do when a card's peer is offline.</dd><dt class="mono">x-provider-api-key</dt><dd>Your own hosted-API key for one request.</dd><dt class="mono">think</dt><dd>true or false: reasoning on or off.</dd></dl></div>`, REF_WHY);
  const limits = planned(html`<div class="panel pad col"><h3>Limits on the local API</h3><span class="sm sub">0 means no limit, which is how the app currently runs.</span>${setrow("Requests at once", "", stepper("rl.inflight", 0, 512, 8))}${setrow("Requests a second", "", stepper("rl.rps", 0, 100, 1))}</div>`, "Setting these limits in the app isn't available yet");
  // Without the Planned reference panels the right-hand column would be empty: one column instead.
  if (hidePlanned()) return html`<div class="col wide">${apiPanel()}${first}</div>`;
  return html`<div class="split aside-col"><div class="col wide">${apiPanel()}${first}${recent}</div><div class="col wide">${names}${endpoints}${errors}${tech(html`${controls}${limits}`)}</div></div>`;
}

// ── Your own keys (the app has no setting for them yet) ──
function connectKeys() {
  const open = html`<div class="g2">${fld("Key", inp("byok.anthropic.key", "sk-ant-…", { cls: "mono", type: "password" }), "Never sent to the network. Currently it is read from a start-up setting or an environment variable; keeping it in the keychain is planned.")}${fld("Model names to send there", inp("byok.anthropic.models", "for example claude-opus-4", { cls: "mono" }), "Requests for these names skip the network.")}</div><div class="row tight"><button class="btn sm out">Test key</button><span class="sm sub">Replies are labelled “hosted API (your own key)”.</span></div>`;
  const row = (n, d, body) => html`<div class="panel pad col"><div class="row nw"><span class="mlogo">${n.slice(0, 2)}</span><div class="grow"><b>${n}</b><div class="sm sub">${d}</div></div>${swAct(!!body, "noop", "", n)}</div>${body}</div>`;
  return plannedScreen(html`<div class="col">${note("info", "key", html`<b>Bring your own keys.</b> Send some model names to a hosted service with your own account, through the same local address. The network is not involved and no credits are used.`)}
    ${row("Anthropic", "Claude models through your Anthropic account.", open)}${row("Google Gemini", "Gemini models through your Google account.", "")}${row("Embeddings", "Any OpenAI-compatible embeddings service. Embeddings aren't available on the network yet.", "")}</div>`,
  "Sending chosen model names to a hosted service with your own key can currently be set only when OpenHydra starts. The app has no setting for it yet; the values shown are examples.");
}

// ── More ways in ──
function cliCard() {
  const kind = cliKind();
  const state = kind === "ok" ? pill("Installed", "ok") : kind === "broken" ? pill("Broken", "bad") : kind === "missing" ? pill("Not installed", "") : kind === "error" ? pill("Couldn't check", "warn") : pill("Checking…", "");
  const where = kind === "ok" && cli.resolved ? html`<div class="sm mono dim">${cli.resolved}</div>` : kind === "missing" && cli.target ? html`<div class="sm dim">It will be added at <span class="mono">${cli.target}</span>.</div>` : "";
  const label = cliBusy === "install" ? "Installing…" : kind === "ok" ? "Reinstall" : kind === "broken" ? "Repair" : "Install";
  const dis = cliBusy ? html`disabled` : "";
  // The backend asks in a native dialog before it removes anything.
  const remove = kind === "ok" || kind === "broken" ? html`<button class="btn sm gh bad" data-act="cliRemove" ${dis}>${cliBusy === "remove" ? "Removing…" : "Remove"}</button>` : "";
  return html`<div class="panel pad col"><div class="row nw">${ic("term", "lg")}<div class="grow"><b>Command-line tool</b><div class="sm sub">The <span class="mono">openhydra</span> command: connect, launch, cards, groups.</div></div>${state}</div>${where}<div class="row tight"><button class="btn sm out" data-act="cliInstall" ${dis}>${label}</button>${remove}</div>
    ${code("openhydra launch claude          # connect, then start the tool\nopenhydra connect codex --dry-run # show what would change\nopenhydra card import --file a.openhydra\nopenhydra swarm list")}</div>`;
}
function connectMore() {
  const comfy = planned(html`<div class="panel pad col"><div class="row nw">${ic("image", "lg")}<div class="grow"><b>ComfyUI node pack</b><div class="sm sub">Use models from the network inside your ComfyUI workflows.</div></div></div><span class="sm sub">This is the other direction from sharing ComfyUI's models, which is on the Engines screen.</span><button class="btn sm out" style="align-self:flex-start">Install the nodes</button></div>`, "A ComfyUI node pack is planned");
  const agents = planned(html`<div class="panel pad col"><div class="row nw">${ic("bolt", "lg")}<div class="grow"><b>Agents that speak ACP or MCP</b><div class="sm sub">Zed, Goose and others can use the network as a model provider or as a tool.</div></div></div>${code("openhydra mcp   # exposes: ask, list_models, make_image", true)}</div>`, "ACP and MCP support is planned");
  const build = planned(html`<div class="panel pad col"><div class="row nw">${ic("book", "lg")}<div class="grow"><b>For people building on OpenHydra</b><div class="sm sub">A client library, and a setup guide written for coding agents to read.</div></div></div><div class="row tight"><button class="btn sm out">Read the docs ${ic("ext", "sm")}</button><button class="btn sm gh">Copy the agent guide link</button></div></div>`, "A client library and an agent guide are planned");
  const otel = planned(html`<div class="panel pad col"><div class="row nw">${ic("pulse", "lg")}<div class="grow"><b>Send traces to your own tools</b><div class="sm sub">OpenTelemetry export of request timings, for your own dashboards.</div></div></div>${fld("Collector address", inp("otel", "http://127.0.0.1:4318", { cls: "mono" }), "OTLP over HTTP. Only in builds made with trace export, and currently set through OTEL_EXPORTER_OTLP_ENDPOINT.")}</div>`, "The app has no setting for trace export yet");
  // Only the command-line tool is live: on its own, it takes the whole width.
  if (hidePlanned()) return cliCard();
  return html`<div class="g2 connmore">${cliCard()}${comfy}${agents}${build}${tech(otel)}</div>`;
}

UI.screens.connect = () => {
  freshen();
  const t = liveTab(CONNECT_TABS, S.connectTab), n = UI.badges.connect();
  const count = html` <span class="pill" style="height:18px">${n} connected</span>`;
  return html`<div class="pg"><div class="ph"><div><h2>Connect tools</h2>${moreP("connect.intro", "Use the network from coding tools and scripts.", "Anything that speaks the OpenAI or Anthropic API works, through one address on this device.", { name: "Connect tools" })}</div><span class="grow"></span><button class="btn out sm" data-act="copyEndpoint">${ic("copy")}Copy API address</button></div>
    ${quickStart()}
    ${tabs("connectTab", tabItems(CONNECT_TABS, { tools: count }))}
    ${t === "api" ? connectApi() : t === "keys" ? connectKeys() : t === "more" ? connectMore() : connectTools()}</div>`;
};

// ── choosing the models a tool sees ──
UI.pops.toolmodel = (k) => {
  const st = byKey(k);
  if (!st) return html`<div class="dim sm" style="padding:6px 9px">That tool isn't here any more.</div>`;
  const sel = chosen(st), q = (S.toolq || "").trim(), ql = q.toLowerCase(), all = liveModels();
  const list = [...new Set([...sel, ...all])].filter((m) => m !== AUTO && (!ql || m.toLowerCase().includes(ql)));
  const keep = st.single_model ? "" : html`data-keep`;   // several can be added without reopening the menu
  const mark = html`<small>${ic("check", "sm")}</small>`;
  const rows = list.map((m) => html`<button class="mi ${sel.includes(m) ? "sel" : ""}" data-act="toolModel" data-arg="${k + ":" + m}" title="${m}" ${keep}>${mlogo(m, "sm")}${mname(m)}${sel.includes(m) ? mark : ""}</button>`);
  const auto = st.single_model ? html`<button class="mi ${sel.length ? "" : "sel"}" data-act="toolModel" data-arg="${k + ":" + AUTO}">${ic("spark")}openhydra/auto<small>${sel.length ? "when none is chosen" : "in use"}</small></button>` : "";
  const none = list.length ? "" : html`<div class="dim sm" style="padding:6px 9px">${q ? "No matching models on the network" : "No models on the network right now. Type a model's id to add it."}</div>`;
  const typed = q && q !== AUTO && !sel.includes(q) && !all.some((m) => m.toLowerCase() === ql)
    ? html`<hr><button class="mi" data-act="toolModel" data-arg="${k + ":" + q}" ${keep}>${ic("plus")}Add “${q}”</button>` : "";
  return html`<div class="srch" style="margin:2px 2px 6px">${ic("search", "sm")}${inp("toolq", "add a model: scroll or type to filter…", { filter: true, enter: "toolModelTyped" })}</div>${auto}${rows}${none}${typed}`;
};
function pickModel(k, m) {
  const st = byKey(k); m = String(m || "").trim();
  if (!st || !m) return;
  const cur = chosen(st);
  if (st.single_model) ui(k).models = m === AUTO ? [] : [m];           // one model: a new choice replaces the old
  else if (m !== AUTO) ui(k).models = cur.includes(m) ? cur.filter((x) => x !== m) : [...cur, m];
  S.toolq = "";
}

// What else a Connect or Disconnect did (why Codex's model list wasn't added, what happened in each
// WSL distro): too much for a toast, so it stays on screen until OK.
function showExtras(title, rep) {
  const lines = [...(rep?.notes || []), ...(rep?.wsl || []).map((l) => "WSL " + l)];
  if (lines.length) { extras = { title, lines }; openByApp({ name: "connnote" }); }   // a result that may come late
}
// "See what changes": what Connect would write, as the backend works it out (connector_plan): the
// file, whether it is created or updated, any warning, and the new content with this computer's
// local API key masked. Connect itself does not open this first: it goes straight to the system's
// own confirmation, which names the file. (The backend's whole-file preview, connector_preview,
// stays out of the page's reach: it holds the real key.)
const KEY_RX = /oh-[0-9a-f]{16,}/gi;   // the local API key's shape: masked here too, whatever the backend sent
// The backend masks every character of the key, which is a long line of dots: eight say the same.
const maskKey = (t) => String(t).replace(KEY_RX, "oh-••••••••").replace(/•{9,}/g, "••••••••");
async function loadPlan(arg) {
  const [k] = String(arg).split(":"), st = byKey(k);
  if (!st) return;
  const n = ++pvSeq;
  pv = { arg: String(arg), key: k, st: "loading" };
  try {
    const r = await call("connector_plan", { key: k, models: chosen(st) });
    if (n !== pvSeq) return;
    if (!r || typeof r.path !== "string" || typeof r.content !== "string") throw "the answer was incomplete";
    pv = { ...pv, st: "ok", plan: { path: r.path, update: r.action === "update", warning: typeof r.warning === "string" && r.warning ? r.warning : "", content: maskKey(r.content) } };
  } catch (e) { if (n === pvSeq) pv = { ...pv, st: "err", err: String(e) }; }
}
UI.modals.connpreview = () => {
  const x = pv, st = x ? byKey(x.key) : null;
  if (!x || !st) return { t: "Connect", b: html`<p class="sub">That tool isn't here any more.</p>`, f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">OK</button>` };
  const label = st.label || brand(st)[1], p = x.plan, update = p ? p.update : !!st.connected;
  const wsl = S.os === "win" ? note("info", "info", `If ${label} is also installed inside WSL, its config there is set up too. Disconnect undoes it.`) : "";
  const body = x.st === "loading"
    ? html`<div class="row tight sm sub"><span class="spin"></span> Working out what Connect would write…</div>`
    : x.st === "err"
    ? note("bad", "warn", html`<b>Couldn't work out what Connect would write.</b> <span class="mono xs">${x.err}</span>`, html`<button class="btn sm out" data-act="toolPlan" data-arg="${x.arg}">Try again</button>`)
    : html`<dl class="kv"><dt>File</dt><dd class="mono" style="overflow-wrap:anywhere">${p.path}</dd>
        <dt>Change</dt><dd>${update ? "Updates this file. A copy of it is kept first, and Disconnect puts it back." : "Creates this file. Disconnect removes it."}</dd></dl>
      ${p.warning ? note("warn", "warn", p.warning) : ""}
      <span class="sm sub">OpenHydra's part of the file, as Connect writes it. Your local API key is hidden here; the file gets the real one.</span>
      <div class="codew"><code class="code" style="max-height:260px;overflow:auto" tabindex="0" aria-label="OpenHydra's part of the file">${p.content}</code></div>`;
  return {
    t: (update ? "Update " : "Connect ") + label + "?", label: "What Connect changes",
    b: html`<p class="sub">Nothing is written until you press ${update ? "Update" : "Connect"} and confirm.</p>${body}${wsl}
      <span class="sm sub">After you press ${update ? "Update" : "Connect"}, your system asks once more and names the file.</span>`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="toolConnectApply" data-arg="${x.arg}" ${busy[x.key] ? html`disabled` : ""}>${update ? "Update" : "Connect"}</button>`,
  };
};
UI.modals.connnote = () => {
  const x = extras || { title: "Connected", lines: [] };
  const items = x.lines.map((l) => html`<li>${l}</li>`);
  return {
    t: x.title,
    b: x.lines.length ? html`<p>${x.lines.length === 1 ? "One thing to know:" : "A few things to know:"}</p><ul style="margin:0;padding-left:20px" class="col tight">${items}</ul>` : html`<p>Nothing more to report.</p>`,
    f: html`<span class="grow"></span><button class="btn sm pri" data-act="close">OK</button>`,
  };
};

// ── "Use ▾" in Models: one model for one tool ──
// Both go through Connect (connector_apply), so the system asks first and names the file: nothing is
// written from here. `useFor` holds the model being added while that runs, for the words after it.
const useFor = {};
/** The models the tool's config will name: the one model (Claude Code, Codex), or what it names now plus this one. */
const withModel = (st, id) => (st.single_model ? [id] : [...new Set([...(st.declared_models || []), id])]);
/** The command that starts a terminal tool with what Connect wrote. Pi is told the model on its command line. */
export const startCmd = (st, id) => "openhydra launch " + st.key + (st.key === "pi" && id ? " --model " + shellQuote(id) : "");
function useToast(st, models, surf) {
  const label = st.label || brand(st)[1], id = useFor[st.key] || models[models.length - 1] || "", name = displayModelName(id);
  const was = st.connected ? "" : "Connected. ";
  const msg = st.single_model ? `${was}${label} now uses ${name}.` : `${was}Added ${name} to ${label}'s models. Choose it in ${label}'s model menu.`;
  const open = surf !== "terminal" && st.has_gui;
  toast(msg, open ? { act: "toolOpen", arg: st.key, actLabel: "Open", ms: 8000 } : { act: "copy", arg: startCmd(st, id), actLabel: "Copy start command", ms: 8000 });
}
/**
 * Make `id` a connected tool's model (Claude Code, Codex) or add it to its models (OpenCode, Pi,
 * Continue), through the Connect action. A tool not connected yet gets "See what changes" first.
 * If the write is cancelled or fails, the tool's card shows what it showed before.
 */
export async function useModelInTool(k, id) {
  const st = byKey(k);
  if (!st || !st.declares_models || !id || busy[k]) return false;
  if (!st.connected) return connectToolWith(k, id);
  const had = Object.prototype.hasOwnProperty.call(S.tools[k] || {}, "models"), prev = S.tools[k]?.models;
  const next = withModel(st, id);
  ui(k).models = next; useFor[k] = id;
  await UI.acts.toolConnectApply(k + ":use");
  if (S.tools[k] && S.tools[k].models === next) { if (had) S.tools[k].models = prev; else delete S.tools[k].models; }
  delete useFor[k];
}
/** A tool that isn't connected: the Connect dialog ("See what changes") with this model filled in. */
export function connectToolWith(k, id) {
  const st = byKey(k);
  if (!st || !st.declares_models || !id || busy[k]) return false;
  ui(k).models = withModel(st, id); useFor[k] = id;
  return UI.acts.toolPlan(k + ":use");
}

const DISCONNECTED = { restored: "Disconnected. Your original config is back.", stripped: "Disconnected. Removed the OpenHydra entry, kept your config.", removed: "Disconnected. Removed the config OpenHydra created.", "not-connected": "It wasn't connected: nothing to undo." };

Object.assign(UI.acts, {
  // Connect writes the tool's config (the system asks first, naming the file: the one confirmation),
  // declaring the models chosen here. "k:go" then starts it: a terminal tool gets its launch command
  // copied, an app or editor is opened. "See what changes" (toolPlan) shows the plan first.
  toolConnect: (a) => UI.acts.toolConnectApply(a),
  toolPlan: async (a) => {
    const [k] = String(a).split(":");
    if (!byKey(k)) return false;
    S.modal = { name: "connpreview" }; S.pop = null;
    const loaded = loadPlan(a);
    render();
    await loaded;
  },
  toolConnectApply: async (a) => {
    const [k, goOn] = String(a).split(":"), st = byKey(k);
    if (!st || busy[k]) return false;
    if (S.modal?.name === "connpreview") S.modal = null;
    pv = null;
    const models = chosen(st), surf = surfOf(st), label = st.label || k;
    busy[k] = "on";
    try {
      let rep;
      try { rep = await call("connector_apply", { key: k, models }); }
      catch (e) { failToast("Connect failed", e); return; }
      wslLines[k] = Array.isArray(rep?.wsl) ? rep.wsl : [];
      showExtras("Connected " + label, rep);
      if (goOn === "use") useToast(st, models, surf);
      else if (!goOn) toast(rep?.backup ? "Connected. Your original config is backed up." : "Connected.");
      else if (surf === "terminal") {
        const cmd = "openhydra launch " + k;
        try { await navigator.clipboard.writeText(cmd); toast("Connected. Copied “" + cmd + "”. Paste it in your terminal to start " + label + ".", { ms: 5000 }); }
        catch { toast("Connected. Run: " + cmd, { ms: 5000 }); }
      } else {
        try { await call("open_gui", { key: k }); toast("Connected. Opening " + label + "…"); }
        catch (e) { toast("Connected, but " + label + " couldn't be opened (" + e + "). Open it yourself: it reads the config.", { ms: 7000 }); }
      }
      await loadTools();
      delete ui(k).models;   // the config now declares them
    } finally { delete busy[k]; delete useFor[k]; }
  },
  toolOpen: async (k) => {
    const st = byKey(k); if (!st) return false;
    const label = st.label || k;
    try { await call("open_gui", { key: k }); toast("Opening " + label + "…"); }
    catch (e) { errorToast("Couldn't open " + label + " (" + e + "). Open it yourself: it reads the config."); }
  },
  toolDisconnect: async (k) => {
    const st = byKey(k);
    if (!st || busy[k]) return false;
    const label = st.label || k;
    if (!(await confirmAsk({ title: "Disconnect " + label + "?", body: "Restores " + label + "'s original config and removes the OpenHydra entry. Changes you made to the file since connecting are kept.", yes: "Disconnect" }))) return;
    if (busy[k]) return;
    busy[k] = "off"; render();
    ui(k).models = chosen(st);   // keep the choice on the card for a later Connect
    try {
      const rep = await call("connector_disconnect", { key: k });
      delete wslLines[k];
      toast(DISCONNECTED[rep?.action] || "Disconnected.");
      showExtras("Disconnected " + label, rep);
    } catch (e) { failToast("Disconnect failed", e); }
    finally { delete busy[k]; await loadTools(); }
  },
  // A 1-token request through the local API. The result stays on the card for 15 s.
  toolTest: async (k) => {
    if (S.toolTest[k]?.st === "run") return false;
    clearTimeout(testTimers[k]);   // an earlier result's timer must not take this one away
    S.toolTest[k] = { st: "run" };
    const t0 = Date.now();
    try { const model = await call("connector_test"); S.toolTest[k] = { st: "ok", model: String(model), secs: ((Date.now() - t0) / 1000).toFixed(1) }; }
    catch (e) { S.toolTest[k] = { st: "fail", err: String(e) }; }
    testTimers[k] = setTimeout(() => { delete S.toolTest[k]; render(); }, 15000);
  },
  toolModel: (a) => { const i = String(a).indexOf(":"); pickModel(a.slice(0, i), a.slice(i + 1)); },
  toolModelTyped: (v) => { const k = S.pop?.arg; if (!k) return false; pickModel(k, v); if (byKey(k)?.single_model) S.pop = null; },
  toolRmModel: (a) => { const i = String(a).indexOf(":"), st = byKey(a.slice(0, i)); if (st) ui(st.key).models = chosen(st).filter((m) => m !== a.slice(i + 1)); },
  toolFix: async (k) => { await loadTools(); const st = byKey(k); if (st) toast(st.config_error ? "Its config still can't be read." : "The config reads fine now."); },
  toolFound: async (k) => { await loadTools(); const st = byKey(k); if (st) toast(st.installed ? (st.label || k) + " found." : (st.label || k) + " still isn't found on this device."); },
  toolsReload: () => loadTools(),
  pinClear: async (client) => {
    client = client || "";
    if (pinBusy[client]) return false;
    pinBusy[client] = true;
    try { await call("clear_pin", { client }); toast("Back to automatic choice"); }
    catch (e) { failToast("Couldn't clear it", e); }
    finally { delete pinBusy[client]; await loadPins(); }
  },
  // Install, reinstall or repair the openhydra command. On a Mac the system asks for the password.
  keyShow: async () => {
    if (keyBusy) return false;
    keyBusy = "show"; render();
    try { shownKey = (await call("gateway_key_show")) || ""; }
    catch (e) { failToast("Couldn't show the key", e); }
    finally { keyBusy = ""; }
  },
  keyHide: () => { shownKey = ""; },
  keyNew: async () => {
    if (keyBusy) return false;
    keyBusy = "new"; render();
    try {
      await call("gateway_key_replace");
      shownKey = "";
      toast("New key made. Connected tools were updated; anything you set up by hand needs the new key.", { ms: 7000 });
      emit("refresh");
      await loadTools();
    } catch (e) { failToast("Couldn't make a new key", e); }
    finally { keyBusy = ""; }
  },
  cliRemove: async () => {
    if (cliBusy) return false;
    cliBusy = "remove"; render();
    try { await call("uninstall_cli"); toast("The openhydra command is removed."); }
    catch (e) { failToast("Couldn't remove it", e); }
    finally { cliBusy = ""; await loadCli(); }
  },
  cliInstall: async () => {
    if (cliBusy) return false;
    cliBusy = "install";
    try {
      const r = await call("install_cli");
      toast("The openhydra command is installed at " + (r?.path || "its usual place") + "." + (r?.note ? " " + r.note : ""), { ms: 6000 });
    } catch (e) { if (/cancel/i.test(String(e))) toast("Install cancelled"); else errorToast("Install failed: " + e); }
    finally { cliBusy = ""; await loadCli(); }
  },
  gwToggle: async () => {
    if (gwBusy) return false;
    if (!gateway().on) {
      gwBusy = "start";
      try { if (await ensureGateway()) toast("Local API started"); }
      finally { gwBusy = ""; }
      return;
    }
    if (!(await confirmAsk({ title: "Stop the local API?", body: "Connected tools, scripts and chats in this app can't reach the network until you start it again.", yes: "Stop", danger: true }))) return;
    if (gwBusy) return;
    gwBusy = "stop"; render();
    try { await call("stop_gateway"); toast("Local API stopped"); }
    catch (e) { failToast("Couldn't stop it", e); }
    finally { gwBusy = ""; await refreshState(); await loadPins(); }
  },
  restartGateway: async () => {
    if (gwBusy) return false;
    gwBusy = "restart";
    try { await call("stop_gateway"); await call("start_gateway"); toast("Local API restarted"); }
    catch (e) { errorToast("Restart failed: " + e); }
    finally { gwBusy = ""; await refreshState(); }
  },
});
