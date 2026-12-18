// Review of the 7 and 8 Dec UI fixes (reports A and C, Home's Code view, the connect plan): what the
// review found and fixed, and the report-A defects that had no test yet. Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-review-1.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const state = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
const mk = globalThis.window.__ohMock;
const draw = (f, arg) => markupString(html`${f(arg)}`);
const home = () => { S.screen = "home"; return draw(UI.screens.home); };
const modal = (name, arg) => { const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };

test("Chat with it, from Home's Code view, brings back the question box it talks about", () => {
  state.setSnap({ ...(state.snap || {}), gateway_models: ["qwen2.5:7b"] });
  S.homeCode = true; S.modal = { name: "palette" };
  assert.doesNotMatch(home(), /id="ask-hp"/);
  UI.acts.useModel("qwen2.5:7b");     // the palette's "Chat with it", while Home shows the Code view
  assert.equal(S.homeCode, false);
  assert.equal(S.model, "qwen2.5:7b");
  assert.match(home(), /id="ask-hp"/, "the question box is back");
});

test("the tour, started while Home shows the Code view, has its question box to point at", () => {
  S.homeCode = true; S.modal = { name: "howitworks" };
  UI.acts.startTour();
  assert.equal(S.tour, 1);
  assert.equal(S.homeCode, false);
  assert.match(home(), /id="ask-hp"/);
  S.tour = 0;
});

test("A13: Add files offers text files only (no pictures)", () => {
  const made = [];
  const keep = document.createElement;
  document.createElement = (tag) => { const e = { tag, hidden: false, multiple: false, accept: "", type: "", clicked: 0, addEventListener() {}, click() { this.clicked++; } }; made.push(e); return e; };
  try {
    UI.acts.addAtt();
  } finally { document.createElement = keep; }
  const input = made.find((e) => e.type === "file");
  assert.ok(input, "a file input is made");
  assert.equal(input.clicked, 1, "and opened");
  const kinds = input.accept.split(",");
  assert.ok(kinds.includes("text/*") && kinds.includes(".md") && kinds.includes(".json"));
  assert.ok(!kinds.some((k) => /^image\/|^\.(png|jpe?g|gif|webp|heic|pdf)$/i.test(k)), input.accept);
});

test("Connect pressed twice while the first runs applies once; Home's card says it is working", async () => {
  mk.connected = {};
  await UI.acts.toolsReload();
  S.homeCode = true;
  const first = UI.acts.toolConnectApply("codex");    // busy is set before it waits on the backend
  const page = home();
  const card = page.split('data-tool-card="codex"')[1].split("data-tool-card=")[0];
  assert.match(card, /data-act="toolConnectApply" data-arg="codex" disabled>Connecting…</);
  assert.equal(await UI.acts.toolConnectApply("codex"), false, "the second press does nothing");
  await first;
  assert.equal(mk.connected.codex, true);
  mk.connected = {}; await UI.acts.toolsReload();
  S.homeCode = false;
});

test("a tool-logo read that fails leaves the letters and isn't asked again and again", async () => {
  const { loadToolLogosNow, toolLogoOf, resetLogos } = await import("../ui/app/logos.js");
  const marks = ["claude", "codex"].map((tool) => ({ dataset: { tool }, style: {}, classList: { add() {}, remove() {} }, title: "" }));
  const root = { querySelectorAll: (sel) => (sel.includes("data-tool") ? marks : []) };
  mk.toolLogosError = "the logos inside the app can't be read"; mk.toolLogosAsked = 0;
  try {
    resetLogos();
    await loadToolLogosNow(root);
    assert.equal(mk.toolLogosAsked, 1);
    assert.equal(toolLogoOf("claude"), null, "remembered as no logo");
    assert.equal(marks[0].style.backgroundImage, undefined, "the mark keeps its letters");
    await loadToolLogosNow(root);   // the next paints
    await loadToolLogosNow(root);
    assert.equal(mk.toolLogosAsked, 1, "not asked again until the setting changes");
  } finally {
    delete mk.toolLogosError; delete mk.toolLogosAsked;
    resetLogos();
  }
});

test("See what changes says it shows OpenHydra's part of the file, with the key hidden", async () => {
  mk.connected = { claude: true }; await UI.acts.toolsReload();
  await UI.acts.toolPlan("claude");
  const dlg = modal("connpreview");
  assert.match(dlg, /OpenHydra(&#39;|')s part of the file, as Connect writes it\./, "the plan is only our entry, not the whole file");
  assert.doesNotMatch(dlg, /What it will contain/);
  assert.doesNotMatch(dlg, /oh-local/, "the key itself never reaches the page");
  assert.match(dlg, /••••••••/);
  S.modal = null; mk.connected = {}; await UI.acts.toolsReload();
});

test("the plan shows a long masked key as eight dots, not a line of them", async () => {
  const src = await (await import("node:fs/promises")).readFile(new URL("../ui/app/s-connect.js", import.meta.url), "utf8");
  const m = /const maskKey = (.*);/.exec(src);
  assert.ok(m, "maskKey is defined");
  const KEY_RX = /oh-[0-9a-f]{16,}/gi;
  const maskKey = new Function("KEY_RX", "return " + m[1])(KEY_RX);
  assert.equal(maskKey('"ANTHROPIC_API_KEY": "' + "•".repeat(67) + '"'), '"ANTHROPIC_API_KEY": "••••••••"');
  assert.equal(maskKey('key = "oh-0123456789abcdef0123"'), 'key = "oh-••••••••"');
  assert.equal(maskKey("••••"), "••••");
});
