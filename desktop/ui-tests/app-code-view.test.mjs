// Home's Code view (the coding tools the app can connect, with one-click Connect), tool logos on
// the tool marks, and the "See what changes" plan dialog (left-over C7: Connect goes straight to
// the backend's own confirmation). Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-code-view.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { loadToolLogosNow, toolLogoOf, resetLogos } = await import("../ui/app/logos.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
const mk = globalThis.window.__ohMock;
const draw = (f, arg) => markupString(html`${f(arg)}`);
const settle = () => new Promise((r) => setTimeout(r, 0));
const modal = (name, arg) => { const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };
/** Each tool card on Home, by key. */
function cards(page) {
  const out = {};
  for (const part of page.split('data-tool-card="').slice(1)) out[part.slice(0, part.indexOf('"'))] = part;
  return out;
}
/** The markup outside the planned (inert) blocks. */
const outsidePlanned = (m) => m.replace(/<span class="planned inl"[\s\S]*?<span class="st planned"[^>]*>Planned<\/span><\/span>/g, "");
const home = () => { S.screen = "home"; return draw(UI.screens.home); };

test("the Code chip is live and selectable; the question box gives way to the tools", async () => {
  S.homeCode = false; S.mode = "chat";
  let page = home();
  assert.match(page, /Peer-to-peer models\. Free to use, no account\./);
  assert.doesNotMatch(page, /Free for small models/);
  assert.match(page, /<button class="chip" aria-pressed="false" data-act="setMode" data-arg="code">/);
  assert.doesNotMatch(page, /<span class="planned inl"[^>]*><button class="chip">[^]*?Code/, "Code is no longer a Planned chip");
  const model = S.model;
  UI.acts.setMode("code");
  assert.equal(S.homeCode, true);
  assert.equal(S.mode, "chat", "the composer's mode is untouched");
  assert.equal(S.model, model, "and so is the model");
  page = home();
  assert.match(page, /aria-pressed="true" data-act="setMode" data-arg="code"/);
  assert.match(page, /aria-pressed="false" data-act="setMode" data-arg="chat"/);
  assert.match(page, /Use OpenHydra from your coding tool/);
  assert.doesNotMatch(page, /id="ask-hp"/, "no question box");
  assert.doesNotMatch(page, /data-act="starter"/, "no suggestion chips");
  // The doors stay, and the footer points to the Connect screen with the address and key.
  assert.match(page, /Share this device/); assert.match(page, /Add a card/); assert.match(page, /Use it from my tools/);
  assert.match(page, /data-act="go" data-arg="connect">More options in Connect tools/);
  assert.match(page, /http:\/\/127\.0\.0\.1:16527\/v1/);
  assert.match(page, /The key is kept in <span class="mono">~\/\.openhydra\/gateway\.key<\/span>/);
});

test("every tool has a card in the Connect screen's order, with the right state and buttons", async () => {
  mk.connected = { claude: true };
  mk.toolOver = { pi: { installed: false }, claude: { declared_models: ["qwen2.5:7b"] } };
  await UI.acts.toolsReload();
  S.homeCode = true;
  const page = home(), c = cards(page);
  assert.deepEqual(Object.keys(c), ["claude", "codex", "opencode", "continue", "pi", "hermes"]);
  // Connected: the model it uses, Disconnect, and its run command with Copy.
  assert.match(c.claude, /<b style="font-weight:500">Connected<\/b>/);
  assert.match(c.claude, /uses <span class="mname mcut" title="qwen2\.5:7b">/);
  assert.match(c.claude, /data-act="toolDisconnect" data-arg="claude"/);
  assert.match(c.claude, /<code class="code one">openhydra launch claude<\/code><button class="ib sm" data-act="copy"/);
  assert.doesNotMatch(c.claude, /toolConnectApply/);
  // Installed, not connected: Connect (straight to apply) and the quiet "See what changes".
  for (const k of ["codex", "opencode"]) {
    assert.match(c[k], /Installed, not connected/);
    assert.match(c[k], new RegExp(`data-act="toolConnectApply" data-arg="${k}"[^>]*>Connect<`));
    assert.match(c[k], new RegExp(`class="lnk sm" data-act="toolPlan" data-arg="${k}">See what changes`));
    assert.doesNotMatch(c[k], /toolDisconnect/);
  }
  // Not installed, with an install command: the command with Copy, Check again, a Planned "Install for me".
  assert.match(c.pi, /Not installed/);
  assert.match(c.pi, /<code class="code one">curl -fsSL https:\/\/pi\.dev\/install\.sh \| sh<\/code>/);
  assert.match(c.pi, /data-act="toolFound" data-arg="pi">Check again/);
  assert.match(c.pi, /<span class="planned inl" inert aria-disabled="true" title="Installing other makers&#39; tools from inside the app isn&#39;t built yet"><button class="btn sm out">Install for me<\/button>/);
  assert.doesNotMatch(outsidePlanned(c.pi), /Install for me/, "Install for me is only ever drawn Planned");
  assert.doesNotMatch(c.pi, /toolConnectApply/);
  // A "see https://…" hint: a sentence with the address as text, never a link.
  assert.match(c.hermes, /Get it from <span class="mono"[^>]*>https:\/\/hermes-agent\.nousresearch\.com<\/span>, then check again\./);
  assert.doesNotMatch(c.hermes, /href=|open_external|data-act="openLink"/);
  // No hint at all: a plain sentence.
  assert.match(c.continue, /Install VS Code · Continue, then check again\./);
  delete mk.toolOver; mk.connected = {};
  await UI.acts.toolsReload();
});

test("Check again re-reads the tools; loading and a failed read are said", async () => {
  mk.toolOver = { pi: { installed: false } };
  await UI.acts.toolsReload();
  assert.match(cards(home()).pi, /Not installed/);
  delete mk.toolOver;
  await UI.acts.toolFound("pi");
  assert.match(cards(home()).pi, /Installed, not connected/, "found after Check again");
  // The Retry note shows when the read failed and nothing is known.
  const src = readFileSync(new URL("../ui/app/s-home.js", import.meta.url), "utf8");
  assert.match(src, /Looking for coding tools on this device…/);
  assert.match(src, /Couldn't look for your coding tools\.[^]*data-act="toolsReload">Retry/);
});

test("Connect calls apply without opening the plan dialog", async () => {
  S.modal = null; mk.connected = {};
  await UI.acts.toolsReload();
  await UI.acts.toolConnectApply("codex");
  assert.equal(mk.connected.codex, true);
  assert.equal(S.modal, null, "no in-app dialog first");
  // The Connect screen's own Connect button does the same.
  await UI.acts.toolConnect("opencode");
  assert.equal(mk.connected.opencode, true);
  assert.equal(S.modal, null);
  assert.match(cards(home()).codex, /Connected/);
  mk.connected = {};
  await UI.acts.toolsReload();
});

test("See what changes opens the plan: path, action, warning, masked content, Connect and Cancel", async () => {
  mk.connected = {};
  await UI.acts.toolsReload();
  await UI.acts.toolPlan("opencode");
  assert.equal(S.modal?.name, "connpreview");
  let dlg = modal("connpreview");
  assert.match(dlg, /Connect OpenCode\?/);
  assert.match(dlg, /~\/\.config\/opencode\/opencode\.json/);
  assert.match(dlg, /Creates this file/);
  assert.match(dlg, /&quot;apiKey&quot;: &quot;••••••••&quot;|"apiKey": "••••••••"/, "the key is masked, character for character");
  assert.doesNotMatch(dlg, /oh-local/);
  assert.match(dlg, /<code class="code" style="max-height:260px;overflow:auto"/, "a scrollable code box");
  assert.match(dlg, /data-act="close">Cancel/);
  assert.match(dlg, /data-act="toolConnectApply" data-arg="opencode"[^>]*>Connect</);
  assert.ok(!mk.connected.opencode, "nothing written by opening it");
  // A YAML tool's warning, and an update for a connected tool.
  await UI.acts.toolPlan("hermes");
  dlg = modal("connpreview");
  assert.match(dlg, /comments\/spacing are not preserved/);
  mk.connected = { claude: true }; await UI.acts.toolsReload();
  await UI.acts.toolPlan("claude");
  dlg = modal("connpreview");
  assert.match(dlg, /Update Claude Code\?/); assert.match(dlg, /Updates this file/);
  // Connect in the dialog applies and closes it.
  await UI.acts.toolPlan("opencode");
  await UI.acts.toolConnectApply("opencode");
  assert.equal(mk.connected.opencode, true);
  assert.equal(S.modal, null);
  mk.connected = {}; await UI.acts.toolsReload();
});

test("a plan that can't be read says so, with Try again, and Connect still works", async () => {
  mk.connected = {}; await UI.acts.toolsReload();
  mk.planFails = "the tool's settings folder can't be read";
  await UI.acts.toolPlan("codex");
  let dlg = modal("connpreview");
  assert.match(dlg, /Couldn&#39;t work out what Connect would write\.|Couldn't work out what Connect would write\./);
  assert.match(dlg, /settings folder can&#39;t be read|settings folder can't be read/);
  assert.match(dlg, /data-act="toolPlan" data-arg="codex">Try again/);
  assert.match(dlg, /data-act="toolConnectApply" data-arg="codex"/);
  delete mk.planFails;
  await UI.acts.toolPlan("codex");
  dlg = modal("connpreview");
  assert.match(dlg, /~\/\.codex\/config\.toml/, "Try again reads it");
  S.modal = null;
  // The key is masked in the page too, whatever the backend sent.
  const src = readFileSync(new URL("../ui/app/s-connect.js", import.meta.url), "utf8");
  assert.match(src, /oh-\[0-9a-f\]\{16,\}/);
});

test("tool marks carry data-tool and get their logo, which ships with the app, whatever the Model logos setting", async () => {
  S.homeCode = true;
  const page = home();
  for (const k of ["claude", "codex", "opencode", "continue", "pi", "hermes"]) assert.match(page, new RegExp(`<span class="mlogo " data-tool="${k}">`));
  S.screen = "connect"; S.connectTab = "tools";
  const conn = draw(UI.screens.connect);
  assert.match(conn, /<span class="mlogo " data-tool="claude">CC<\/span><b class="grow">Claude Code<\/b>/, "the name stays beside the mark");
  const marks = ["claude", "codex", "opencode", "pi"].map((tool) => ({ dataset: { tool }, style: {}, classList: { add(c) { this.has = c; }, remove() {} }, title: "" }));
  const root = { querySelectorAll: (sel) => (sel.includes("data-tool") ? marks : []) };
  resetLogos();
  await loadToolLogosNow(root);
  assert.deepEqual(toolLogoOf("claude")?.company, "Claude Code");
  assert.equal(toolLogoOf("opencode")?.company, "OpenCode");
  assert.equal(toolLogoOf("pi")?.company, "Pi");
  await loadToolLogosNow(root);
  assert.match(marks[0].style.backgroundImage, /^url\("data:image\/webp;base64,/);
  assert.equal(marks[0].title, "Claude Code", "the tooltip names the tool");
  assert.equal(marks[1].title, "Codex");
  assert.match(marks[2].style.backgroundImage, /^url\("data:image\/webp;base64,/, "OpenCode gets its own logo");
  assert.match(marks[3].style.backgroundImage, /^url\("data:image\/webp;base64,/, "Pi's is a WebP now");
  assert.equal(marks[3].title, "Pi");
  // The Model logos setting no longer touches them: they ship with the app.
  mk.saved = { ...(mk.saved || {}), model_logos: false };
  resetLogos();
  await loadToolLogosNow(root, ["claude"]);
  assert.equal(toolLogoOf("claude")?.company, "Claude Code");
  delete mk.saved.model_logos;
  resetLogos();
  S.screen = "home";
});

test("other modes still draw, and leaving Home or New chat leaves the Code view", async () => {
  S.homeCode = true;
  UI.acts.setMode("chat");
  assert.equal(S.homeCode, false);
  let page = home();
  assert.match(page, /id="ask-hp"/);
  assert.match(page, /data-act="starter"/);
  assert.match(page, /aria-pressed="true" data-act="setMode" data-arg="chat"/);
  assert.match(page, /aria-pressed="false" data-act="setMode" data-arg="code"/);
  for (const k of ["image", "audio", "video"]) {
    S.homeCode = true;
    UI.acts.setMode(k);
    assert.equal(S.homeCode, false);
    page = home();
    assert.match(page, /id="ask-hp"/, k + " draws the question box");
  }
  UI.acts.setMode("chat");
  // Leaving Home.
  S.homeCode = true; S.screen = "chat";
  for (const f of UI.after) { try { f(null); } catch { /* a hook that needs a real window */ } }
  assert.equal(S.homeCode, false);
  // New chat.
  S.screen = "home"; S.homeCode = true;
  UI.acts.newChat();
  assert.equal(S.homeCode, false);
  assert.match(home(), /id="ask-hp"/);
});

test("tool_logos is called by the page, so its grant is used", () => {
  const ui = new URL("../ui/", import.meta.url);
  const called = new Set();
  for (const f of [...readdirSync(ui).filter((n) => n.endsWith(".js") && n !== "bridge.js"), ...readdirSync(new URL("app/", ui)).filter((n) => n.endsWith(".js")).map((n) => "app/" + n)]) {
    for (const m of readFileSync(new URL(f, ui), "utf8").matchAll(/call\(\s*"([a-z_]+)"/g)) called.add(m[1]);
  }
  for (const c of ["tool_logos", "model_logos", "connector_plan"]) assert.ok(called.has(c), c);
  assert.ok(!called.has("connector_preview"), "the whole-file preview stays out of the page's reach");
});
