// Three decided changes (7 Dec): the Models list shows "Context" and "Credits a token" only with
// advanced details on; a chat never attaches a ".env" file; and Settings says where logos come
// from now that OpenCode's and Pi's own logos come from opencode.ai and pi.dev (Pi's is an SVG,
// painted only on a tool's mark). Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-decisions.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const { secretFileName, addFiles } = await import("../ui/app/s-chat.js");
const { chat } = await import("../ui/app/chats.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
const draw = (f, arg) => markupString(html`${f(arg)}`);

test("Models › Explore list: Credits a token only with advanced details on, and no Context column", () => {
  S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table";
  const head = (page) => page.split("<thead>")[1].split("</thead>")[0];
  const cells = (page) => (page.split("<tbody>")[1].split("</tr>")[0].match(/<td/g) || []).length;
  S.adv = false;
  let page = draw(UI.screens.models);
  assert.ok(page.includes("<thead>"), "the list is drawn");
  assert.doesNotMatch(head(page), /Context/);
  assert.doesNotMatch(head(page), /Credits a token/);
  assert.doesNotMatch(head(page), /Reputation/);
  const headsOff = (head(page).match(/<th/g) || []).length;
  assert.equal(cells(page), headsOff, "a row has a cell for each heading");
  // (9 Dec: the notes under the Models list were removed at the owner's request; app-partly-1-10.test.mjs R5.)
  assert.doesNotMatch(page, /Context is planned/);
  S.adv = true;
  page = draw(UI.screens.models);
  // Decided 8 Dec (wide-window layout): the list has no Context column until it has values (it is in a
  // model's details), and Reputation is a small line under Trust, so advanced details add one column.
  assert.doesNotMatch(head(page), /Context/);
  assert.match(head(page), />Credits a token<\/th>/);
  assert.doesNotMatch(head(page), />Reputation<\/th>/);
  assert.equal((head(page).match(/<th/g) || []).length, headsOff + 1);
  assert.equal(cells(page), headsOff + 1);
  assert.doesNotMatch(page, /Context is planned/);
  S.adv = false;
  // A model's details still show its credits with advanced details off.
  const id = page.match(/data-arg="model\|([^"]+)"/)?.[1];
  assert.ok(id, "a model is listed");
  S.drawer = { name: "model", arg: id };
  const dr = UI.drawers.model(id);
  assert.match(markupString(html`${dr.b ?? dr}`), /<dt>Credits<\/dt>/);
  S.drawer = null;
});

test(".env files are never attached to a chat; other files picked with them are", async () => {
  for (const n of [".env", ".ENV", ".env.local", ".env.production", ".Env.Test", "prod.env", "PROD.ENV", "dir/.env", "C:\\x\\.env.local"]) assert.equal(secretFileName(n), true, n);
  for (const n of ["env", "environment.md", "notes.txt", ".envrc", "env.txt", "dotenv.js", ".environment", "my.env.example"]) assert.equal(secretFileName(n), false, n);
  const file = (name, text = "hello") => ({ name, size: text.length, text: async () => text });
  chat.attachments.length = 0;
  S.toasts = [];
  await addFiles([file("notes.txt"), file(".env.local", "API_KEY=sk-123"), file("prod.env", "PASSWORD=x"), file("main.rs", "fn main() {}")]);
  assert.deepEqual(chat.attachments.map((a) => a.name), ["notes.txt", "main.rs"]);
  assert.ok(!chat.attachments.some((a) => a.text.includes("sk-123") || a.text.includes("PASSWORD")));
  const said = S.toasts.map((t) => t.msg);
  assert.deepEqual(said, [
    "“.env.local” wasn't attached: files like this usually hold passwords and keys, and an attachment is sent to the peer that answers.",
    "“prod.env” wasn't attached: files like this usually hold passwords and keys, and an attachment is sent to the peer that answers.",
  ]);
  chat.attachments.length = 0;
  // The picker no longer offers .env files, and goes through the same check.
  const src = readFileSync(new URL("../ui/app/s-chat.js", import.meta.url), "utf8");
  const accept = src.match(/fileInput\.accept = "([^"]+)"/)[1].split(",");
  assert.ok(!accept.includes(".env"));
  assert.match(src, /addEventListener\("change", async \(\) => \{\s*await addFiles\(fileInput\.files\);/);
});

test("Settings › Privacy says model logos come from huggingface.co only, and the tools' logos come with the app", () => {
  S.settingsOpen = true; S.prefTab = "privacy";
  const page = markupString(html`${UI.settingsSheet()}`);
  const row = page.split("Model logos</b>")[1].split("</tr>")[0];
  assert.match(row, /<td class="mono sm">huggingface\.co, cdn-avatars\.huggingface\.co<\/td>/, "the pictures come from its avatar host (live test 10 Dec)");
  assert.doesNotMatch(row, /github|opencode\.ai|pi\.dev|nousresearch|claude\.ai/i);
  const text = row.replace(/&#39;/g, "'");
  // (9 Dec, third round: logos follow a model's source link, also one stated by other computers.)
  assert.match(text, /Logos come from Hugging Face: for models on this device, from the repository they were downloaded from; for models on other peers and on cards, from the source those peers state/);
  assert.match(text, /never your questions/);
  assert.match(text, /The coding tools' logos come with the app and contact nothing\./);
  S.settingsOpen = false; S.prefTab = "general";
});

test("the stand-in backend answers every tool's bundled logo, with Model logos off too", async () => {
  const mk = globalThis.window.__ohMock;
  const got = await call("tool_logos", { kinds: ["opencode", "pi", "other"] });
  assert.deepEqual(Object.keys(got).sort(), ["opencode", "pi"]);
  assert.equal(got.opencode.company, "OpenCode");
  assert.equal(got.pi.company, "Pi");
  assert.match(got.pi.logo, /^data:image\/webp;base64,/);
  mk.saved = { ...(mk.saved || {}), model_logos: false };
  assert.deepEqual(Object.keys(await call("tool_logos", { kinds: ["opencode", "pi"] })).sort(), ["opencode", "pi"]);
  delete mk.saved.model_logos;
});

test("an SVG logo is painted on neither a tool's mark nor a model's; a tool's WebP is", async () => {
  const { loadLogosNow, loadToolLogosNow, resetLogos } = await import("../ui/app/logos.js");
  const mk = globalThis.window.__ohMock;
  const SVG = "data:image/svg+xml;base64," + Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2 2"><path d="M0 0h2v2H0z"/></svg>').toString("base64");
  const mark = (ds) => ({ dataset: ds, style: {}, classList: { add() {}, remove() {} }, title: "" });
  const tool = mark({ tool: "pi" }), model = mark({ m: "qwen2.5:7b" });
  const root = { querySelectorAll: (sel) => (sel.includes("data-tool") ? [tool] : sel.includes("data-m") ? [model] : []) };
  mk.modelLogos = { "qwen2.5:7b": { company: "Qwen", logo: SVG } };
  const keepInvoke = globalThis.window.__TAURI__;
  try {
    resetLogos();
    await loadToolLogosNow(root); await loadToolLogosNow(root);
    await loadLogosNow(root); await loadLogosNow(root);
    assert.match(tool.style.backgroundImage, /^url\("data:image\/webp;base64,/, "Pi's bundled WebP is drawn");
    assert.equal(tool.title, "Pi");
    assert.equal(model.style.backgroundImage, undefined, "a model's logo is never an SVG");
    // An SVG answered for a tool isn't drawn either (no tool logo is an SVG any more).
    const { readFileSync: rf } = await import("node:fs");
    const src = rf(new URL("../ui/app/logos.js", import.meta.url), "utf8");
    assert.doesNotMatch(src, /svg\\\+xml/);
    assert.match(src, /const SAFE_TOOL = SAFE;/);
  } finally {
    delete mk.modelLogos; void keepInvoke;
    resetLogos();
  }
});

test("Hermes shows its own logo, the Home lines about small models and privacy are gone, and Send sits at the right", async () => {
  const fs = await import("node:fs/promises");
  const got = await call("tool_logos", { kinds: ["hermes"] });
  assert.equal(got.hermes.company, "Hermes", "its own name, not its maker's");
  const home = await fs.readFile(new URL("../ui/app/s-home.js", import.meta.url), "utf8");
  assert.doesNotMatch(home, /small open models/);
  assert.doesNotMatch(home, /which can read it|How this works|class="privacy"/, "the Home privacy line is gone");
  const css = await fs.readFile(new URL("../ui/app/app.css", import.meta.url), "utf8");
  assert.match(css, /\.askrow>\.btn:last-child\{margin-left:auto\}/);
  const { askBox } = await import("../ui/app/s-chat.js");
  const row = markupString(html`${askBox("t1", "Ask anything…")}`).split('class="askrow"')[1];
  assert.match(row, /data-act="(send|stop)"[^>]*>[^<]*(Send|Generate|Stop)[\s\S]*<\/button>\s*<\/div><\/div>\s*$/, "Send is the row's last child");
});

test("Home shrinks with the window, keeps its three shortcut cards, and the smallest window stays 900 x 500", async () => {
  const fs = await import("node:fs/promises");
  const css = await fs.readFile(new URL("../ui/app/app.css", import.meta.url), "utf8");
  // Worked out at 900 wide with the offline banner showing: see the comment above these rules.
  assert.match(css, /@container main \(max-height:726px\)\{\.home\{[^}]*gap:12px\}\}/);
  // The cards get smaller (title on one line, no description) with the mark and the headline…
  assert.match(css, /@container main \(max-height:656px\)\{[^\n]*\.home \.door small\{display:none\}[^\n]*\.home \.door \.dic\{[^}]*width:24px/);
  assert.match(css, /@container main \(max-height:544px\)\{\.home \.starts\{display:none\}\}/);
  // …and are never taken away, at any size.
  assert.doesNotMatch(css, /\.doors\{display:none\}/);
  // A strip above Home takes room inside the main area: every step comes 42 px sooner.
  assert.match(css, /\.banner~\.home\{min-height:0\}/);
  assert.match(css, /@container main \(max-height:698px\)\{[^\n]*\.banner~\.home \.door small\{display:none\}/);
  assert.match(css, /\.main\{[^}]*container:main\/size\}/);
  const home = await fs.readFile(new URL("../ui/app/s-home.js", import.meta.url), "utf8");
  assert.match(home, /class="row starts"/, "the example questions carry the class the rule hides");
  const conf = JSON.parse(await fs.readFile(new URL("../src-tauri/tauri.conf.json", import.meta.url), "utf8")).app.windows[0];
  assert.deepEqual([conf.width, conf.height, conf.minWidth, conf.minHeight], [1100, 780, 900, 500]);
});
