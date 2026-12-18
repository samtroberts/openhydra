// Wide windows and "Use ▾" (8 Dec 2026). The page grows with the window up to 1600 px and sits in the
// middle; long text keeps a reading width; charts keep their words near the designed size; the
// Models list has no Context column (Reputation is a line under Trust) and fits without sideways
// scrolling in a wide window; "Use" gets a menu that hands a model to a coding tool through Connect
// tools' own Connect action. The small-window rules stay as they were.
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-wide-layout.test.mjs`.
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
const state = await import("../ui/state.js");
const models = await import("../ui/app/s-models.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
const mk = globalThis.__ohMock;
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const read = (f) => readFileSync(new URL("../ui/app/" + f, import.meta.url), "utf8");
const css = read("app.css");
/** The rules inside `@container main (min-width:1180px){…}` in app.css. */
const wideBlock = () => { const i = css.indexOf("@container main (min-width:1180px){"); assert.ok(i >= 0, "the wide-window block"); return css.slice(i, css.indexOf("\n}", i) + 2); };

// ── the layout rules ──
test("a page grows to 1600 px and sits in the middle; Settings keeps its narrow page", () => {
  assert.match(css, /\.pg\{[^}]*max-width:1600px;margin-inline:auto\}/);
  assert.doesNotMatch(css, /\.pg\{[^}]*max-width:1080px/, "the old 1080 px cap is gone");
  assert.match(css, /\.pg\.narrow\{max-width:760px;margin-inline:0\}/);
  // Home and Chat keep their own columns.
  assert.match(css, /\.m\{max-width:720px;width:100%;margin:0 auto;min-width:0\}/);
  assert.match(read("s-home.css"), /\.home>\.note\{width:min\(720px,100%\)\}/);
});

test("long text keeps a reading width in a wide main area only; tables, cells and form rows aren't capped", () => {
  const w = wideBlock();
  assert.match(w, /\.pg>p,\.pg>\.row>p,\.pg \.note>\.nb,\.pg \.col>\.sub\{max-width:80ch\}/);
  assert.match(w, /\.pg \.panel>div\.sm\.sub:not\(\.row\)\{padding-right:max\(16px,calc\(100% - 80ch\)\) !important\}/);
  assert.match(w, /\.pg \.setrow\{max-width:900px\}/);
  assert.doesNotMatch(w, /\b(td|th|table|\.tw|\.fld|\.inp)\b[^{]*\{[^}]*max-width/, "no cap on tables or fields");
  // Outside the block nothing caps notes or page paragraphs (the default window is unchanged).
  assert.doesNotMatch(css.replace(w, ""), /\.note>\.nb\{|\.pg>p\{/);
});

test("charts stop at 800 px, in the middle, so their words stay near their designed size", () => {
  assert.match(css, /\.chart\{width:100%;height:auto;display:block;max-width:800px;margin-inline:auto\}/);
});

test("Local API and Network › Health get a side column with room; long ids in its labels may break", () => {
  assert.match(wideBlock(), /\.split\.aside-col\{grid-template-columns:minmax\(0,1\.3fr\) minmax\(380px,1fr\)\}/);
  assert.match(css, /\.split\.aside-col \.kv dt\{max-width:24ch;overflow-wrap:anywhere\}/);
  assert.match(css, /\.split\{display:grid;grid-template-columns:minmax\(0,1\.6fr\) minmax\(0,1fr\)/, "the plain split is unchanged");
  assert.match(read("s-connect.js"), /<div class="split aside-col"><div class="col wide">\$\{apiPanel\(\)\}/);
  assert.match(read("s-network.js"), /<div class="split aside-col"><div class="col wide">\$\{thisComputer\(f\)\}/);
});

test("Engines: roomier cards in a wide main area, the same cards as before below it", () => {
  const e = read("s-engines.css");
  assert.match(e, /\.gauto\.engrid\{grid-template-columns:repeat\(auto-fill,minmax\(290px,1fr\)\)\}/);
  assert.match(e, /@container main \(min-width:1180px\)\{\.gauto\.engrid\{grid-template-columns:repeat\(auto-fill,minmax\(340px,1fr\)\)\}\}/);
  assert.doesNotMatch(read("s-engines.js"), /engrid" style=/, "no inline size left to override the rule");
});

test("Share › Scheduler's hour grid stops at 1000 px; model names get more room in wide tables", () => {
  const sh = read("s-share.css");
  assert.match(sh, /\.sched\{max-width:1000px\}/);
  assert.match(css, /\.sched\{[^}]*min-width:560px\}/, "its smallest width is unchanged");
  assert.match(sh, /@container \(min-width:1100px\)\{\.tw\.shtab \.mname\{max-width:280px\}\}/);
  const mo = read("s-models.css");
  assert.match(mo, /@container \(min-width:1200px\)\{\.tw\.mlist \.mname\{max-width:340px\}\}/);
  assert.match(mo, /@container \(min-width:1400px\)\{\.tw\.mlist th:first-child\{width:100%\}/, "the name's column takes the spare room");
});

test("the small-window rules are untouched", () => {
  const mo = read("s-models.css"), sh = read("s-share.css"), gr = read("s-groups.css");
  assert.ok(mo.includes(`.tw.mlist{container-type:inline-size}
.tw.mlist .mname{display:inline-block;max-width:230px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;vertical-align:bottom}
@container (max-width:860px){
  .tw.mlist td,.tw.mlist th{padding-left:7px;padding-right:7px}
  .tw.mlist td:first-child,.tw.mlist th:first-child{padding-left:14px}
  .tw.mlist td:last-child,.tw.mlist th:last-child{padding-right:12px}
  .tw.mlist .mname{max-width:140px}`));
  assert.ok(sh.includes(`.tw.shtab{container-type:inline-size}`));
  assert.ok(sh.includes(`@container (max-width:860px){.tw.shtab .cardlbl{display:none}.tw.shtab .mname{max-width:140px}`));
  assert.ok(gr.includes(`@container (max-width:640px){.tw.memtab td,.tw.memtab th{padding-left:6px;padding-right:6px}`));
  assert.match(css, /\.main\{[^}]*container:main\/size\}/);
  assert.match(css, /@container main \(max-height:726px\)\{\.home\{/);
  const conf = JSON.parse(readFileSync(new URL("../src-tauri/tauri.conf.json", import.meta.url), "utf8")).app.windows[0];
  assert.deepEqual([conf.width, conf.height, conf.minWidth, conf.minHeight], [1100, 780, 900, 500]);
});

// ── the Models list ──
function listPage() { S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table"; return str(UI.screens.models()); }
const head = (page) => page.split("<thead>")[1].split("</thead>")[0];
const rowOf = (page, id) => { const r = page.split("</tr>").find((x) => x.includes(`data-arg="model|${id}"`)); assert.ok(r, "a row for " + id); return r; };

test("Models list: no Context column; Reputation is a line in the Trust cell with advanced details only", () => {
  S.adv = true;
  let page = listPage();
  assert.doesNotMatch(head(page), /Context/);
  assert.doesNotMatch(head(page), />Reputation</);
  const trustCell = (r) => r.split("<td>").find((c) => /class="trust|trusted<\/span>/.test(c));
  const row = rowOf(page, "tinyllama:latest");
  assert.match(trustCell(row), /<div class="xs dim num repl"[^>]*>reputation \d+<\/div><\/td>/, "under the trust badge, in the same cell");
  assert.doesNotMatch(page, /<td class="n dim">—<\/td>/, "no empty Context cell");
  S.adv = false;
  page = listPage();
  assert.doesNotMatch(page, /class="xs dim num repl"/);
});

test("Models list: what follows a name wraps, the price's second line may wrap, the words under it don't promise Context", () => {
  S.adv = true;
  const page = listPage();
  assert.match(page, /<div class="row tight mrow"><span class="row nw tight"><span class="mlogo/, "the mark and name stay together; the rest may wrap");
  assert.match(read("s-models.css"), /\.tw\.mlist \.mrow\{flex-wrap:wrap;row-gap:3px\}/);
  assert.doesNotMatch(read("s-models.js"), /<div class="xs dim" style="white-space:nowrap">or \$\{from\}/);
  assert.doesNotMatch(page, /Context is planned/);
  S.adv = false;
  // (9 Dec: the notes under the Models list were removed at the owner's request; app-partly-1-10.test.mjs R5.)
});

// ── "Use ▾" ──
async function tools(connected, over = {}, declared = {}) {
  mk.connected = connected; mk.toolOver = over; mk.declared = declared;
  await UI.acts.toolsReload();
}
const menu = (id) => plain(str(UI.pops.usein(id)));
const ID = "llama3:latest";

test("Use: the main part only chats; the arrow opens the menu; image models keep the plain button", async () => {
  await tools({});
  const row = rowOf(listPage(), ID);
  assert.match(row, /<span class="usebtn"><button class="btn sm out" data-act="useModel" data-arg="llama3:latest">Use<\/button><button class="btn sm out chev" data-act="pop" data-arg="usein\|llama3:latest\|340"/);
  S.screen = "models"; S.tools = {};
  UI.acts.useModel(ID);
  assert.equal(S.screen, "home"); assert.equal(S.model, ID);
  assert.deepEqual(mk.connected, {}, "no tool connected"); assert.deepEqual(mk.declared, {}, "no tool's settings written");
  assert.deepEqual(S.tools, {}, "no tool's choice touched");
  assert.equal(str(models.useButton("flux.1-schnell")), '<button class="btn sm out" data-act="useModel" data-arg="flux.1-schnell">Use</button>');
});

test("Use ▾ menu: one honest line per tool, by what connector_status says", async () => {
  await tools({ claude: true, opencode: true }, { hermes: { installed: true } });
  const m = menu(ID);
  assert.match(m, /data-act="useModel" data-arg="llama3:latest">.*Chat here/);
  assert.match(m, /data-act="useInTool" data-arg="claude\|llama3:latest">.*?Make it Claude Code's model<\/b><span class="xs dim">Saved in its settings\. Your system asks first\./);
  assert.match(m, /data-act="useInTool" data-arg="opencode\|llama3:latest">.*?Add to OpenCode's models<\/b><span class="xs dim">Then choose it in OpenCode's model menu\. Your system asks first\./);
  assert.match(m, /data-act="connectInTool" data-arg="codex\|llama3:latest">.*?Connect Codex with this model…<\/b><span class="xs dim">Shows what changes first\./);
  assert.match(m, /data-act="connectInTool" data-arg="pi\|llama3:latest">.*?Connect Pi with this model…/);
  assert.match(m, /<button class="mi useoff" disabled[^>]*>.*?Hermes always uses Best available/, "Hermes: shown, greyed, inert");
  assert.doesNotMatch(m, /data-arg="(continue|hermes)\|/, "no action for a tool that isn't here or can't take a model");
  assert.match(m, /Connect another tool…<\/b><span class="xs dim">Not found on this computer: Continue<\/span>/);
  assert.match(m, /Copy a command that starts Claude Code with it<\/b><span class="xs dim">It also saves it as Claude Code's model\.<\/span><span class="mono xs dim">openhydra launch claude --model 'llama3:latest'/);
  // Already done: said, not offered again.
  await tools({ claude: true, opencode: true }, {}, { claude: [ID], opencode: ["qwen2.5:7b", ID] });
  const m2 = menu(ID);
  assert.match(m2, /mi useoff" disabled[^>]*>.*?Claude Code already uses it/);
  assert.match(m2, /mi useoff" disabled[^>]*>.*?Already in OpenCode's models/);
  // Not installed: folded under "Connect another tool…".
  await tools({}, { claude: { installed: false }, codex: { installed: false } });
  const m3 = menu(ID);
  assert.doesNotMatch(m3, /data-arg="(claude|codex)\|/);
  assert.doesNotMatch(m3, /Copy a command that starts (Claude Code|Codex)/, "no start command for a tool that isn't installed");
  assert.match(m3, /Not found on this computer: Claude Code, Codex, Continue, Hermes/);
  await tools({});
});

test("a tool line goes through the Connect action; it never writes a tool's settings itself", async () => {
  await tools({ claude: true });
  const real = UI.acts.toolConnectApply, seen = [];
  UI.acts.toolConnectApply = async (a) => { seen.push([a, [...(S.tools.claude?.models || [])]]); };
  try { await UI.acts.useInTool("claude|" + ID); } finally { UI.acts.toolConnectApply = real; }
  assert.deepEqual(seen, [["claude:use", [ID]]], "Connect, with the model as the tool's one model");
  assert.deepEqual(mk.declared, {}, "nothing written by the menu itself");
  assert.equal(S.tools.claude?.models, undefined, "not written: the tool's card shows what it showed before");
  // Through the real Connect action: written, and the words say what happened.
  S.toasts = [];
  await UI.acts.useInTool("claude|" + ID);
  assert.deepEqual(mk.declared.claude, [ID]);
  const t = S.toasts.at(-1);
  assert.equal(t.msg, "Claude Code now uses llama3:latest.");
  assert.deepEqual([t.act, t.arg, t.actLabel], ["copy", "openhydra launch claude", "Copy start command"]);
  // The system dialog declined: nothing written, the card unchanged.
  mk.applyFails = "Cancelled";
  try { await UI.acts.useInTool("claude|qwen2.5:7b"); } finally { delete mk.applyFails; }
  assert.deepEqual(mk.declared.claude, [ID]);
  assert.equal(S.tools.claude?.models, undefined);
  await tools({});
});

test("a tool with several models gets this one added; Pi's start command names it", async () => {
  await tools({ opencode: true, pi: true }, {}, { opencode: ["qwen2.5:7b"] });
  S.toasts = [];
  await UI.acts.useInTool("opencode|" + ID);
  assert.deepEqual(mk.declared.opencode, ["qwen2.5:7b", ID]);
  assert.equal(S.toasts.at(-1).msg, "Added llama3:latest to OpenCode's models. Choose it in OpenCode's model menu.");
  await UI.acts.useInTool("pi|" + ID);
  assert.equal(S.toasts.at(-1).arg, "openhydra launch pi --model 'llama3:latest'");
  // A tool shown as an app opens instead.
  S.tools.opencode = { cur: "app" };
  await UI.acts.useInTool("opencode|tinyllama:latest");
  assert.deepEqual([S.toasts.at(-1).act, S.toasts.at(-1).actLabel], ["toolOpen", "Open"]);
  S.tools = {}; await tools({});
});

test("a tool that isn't connected: the Connect dialog with the model filled in, nothing written until Connect", async () => {
  await tools({});
  S.modal = null;
  await UI.acts.connectInTool("codex|" + ID);
  assert.equal(S.modal?.name, "connpreview");
  assert.deepEqual(S.tools.codex.models, [ID]);
  assert.ok(!mk.connected.codex, "nothing written yet");
  assert.match(plain(str(UI.modals.connpreview().f)), /data-act="toolConnectApply" data-arg="codex:use"/);
  S.toasts = [];
  await UI.acts.toolConnectApply("codex:use");
  assert.equal(mk.connected.codex, true);
  assert.deepEqual(mk.declared.codex, [ID]);
  assert.equal(S.toasts.at(-1).msg, "Connected. Codex now uses llama3:latest.");
  S.tools = {}; S.modal = null; await tools({});
});

test("refusals: a name dressed as Best available, and models a coding tool can't use", async () => {
  await tools({ claude: true });
  for (const id of ["Best available", "openhydra auto"]) {
    const m = menu(id);
    assert.match(m, /That model can't be chosen: its name looks like Best available\./);
    assert.doesNotMatch(m, /data-act="(useInTool|connectInTool|useModel)"/);
    S.toasts = [];
    await UI.acts.useInTool("claude|" + id);
    assert.match(S.toasts.at(-1).msg, /can't be chosen/);
  }
  const img = menu("flux.1-schnell");
  assert.doesNotMatch(img, /useInTool|connectInTool|Copy a command/, "no tool lines for an image model");
  await UI.acts.useInTool("claude|flux.1-schnell");
  await UI.acts.connectInTool("claude|flux.1-schnell");
  assert.deepEqual(mk.declared, {}, "nothing written");
  assert.equal(S.modal, null);
  await tools({});
});

test("a model only reached through a card or a private group says the tool loses it then", () => {
  const snap = state.snap, before = snap.card_providers;
  try {
    snap.card_providers = [{ model_id: "granite4.1:3b", libp2p_peer_id: "12D3KooWcard", openhydra_peer_id: "oh_card" }];
    assert.match(menu("granite4.1:3b"), /You have this model through a card\. A tool loses it when the card expires\./);
    snap.card_providers = [{ model_id: "granite4.1:3b", libp2p_peer_id: "12D3KooWcard", openhydra_peer_id: "oh_card", private: true }];
    assert.match(menu("granite4.1:3b"), /through a private group\. A tool loses it when you leave the group\./);
    assert.doesNotMatch(menu(ID), /A tool loses it/, "a model shared on the network: no such line");
  } finally { snap.card_providers = before; }
});

test("the model details' Use in a tool and the list's arrow open the same menu; Cards and groups use the same button", () => {
  S.drawer = { name: "model", arg: ID };
  const d = UI.drawers.model(ID);
  assert.match(str(d.b), /data-act="pop" data-arg="usein\|llama3:latest\|340"[^>]*>.*Use in a tool/);
  assert.match(rowOf(listPage(), ID), /data-act="pop" data-arg="usein\|llama3:latest\|340"/);
  assert.equal((read("s-models.js").match(/UI\.pops\.usein\s*=/g) || []).length, 1, "one menu");
  S.drawer = null;
  assert.match(read("s-cards.js"), /<td class="act">\$\{useButton\(c\.model_id, "Chat"\)\}<\/td>/);
  assert.match(read("s-groups.js"), /<td class="act">\$\{useButton\(e\.name, "Chat"\)\}/);
  assert.equal(str(models.useButton("qwen2.5:7b", "Chat")).match(/>Chat<\/button>/)?.length, 1);
});

test("the preview starts with a mix of tools, so every line of the menu can be seen", async () => {
  const keep = { connected: mk.connected, toolOver: mk.toolOver, declared: mk.declared };
  mk.demoTools = true; delete mk.connected; delete mk.toolOver; delete mk.declared;
  try {
    const r = Object.fromEntries((await call("connector_status")).map((t) => [t.key, t]));
    assert.ok(r.claude.connected && r.claude.single_model, "a connected tool with one model");
    assert.ok(r.opencode.connected && !r.opencode.single_model, "a connected tool with several");
    assert.ok(r.codex.installed && !r.codex.connected, "installed, not connected");
    assert.ok(!r.continue.installed, "not installed");
    assert.ok(r.hermes.installed && !r.hermes.declares_models, "Hermes");
  } finally { mk.demoTools = false; Object.assign(mk, keep); await UI.acts.toolsReload(); }
});

// ── class names: none of this task's classes may reuse one the app already styles ──
// (8 Dec: `split side` picked up the sidebar's `.side{display:flex;…}`, so the two columns stacked.)
const classesIn = (page) => [...page.matchAll(/class="([^"]*)"/g)].flatMap((m) => m[1].split(/\s+/).filter(Boolean));

test("Local API and Network › Health: no element in the page carries the sidebar's class", () => {
  S.screen = "connect"; S.connectTab = "api";
  const api = str(UI.screens.connect());
  assert.match(api, /class="split aside-col"/);
  S.screen = "network"; S.adv = true; S.netTab = "health";
  const health = str(UI.screens.network());
  assert.match(health, /class="split aside-col"/);
  for (const page of [api, health]) assert.ok(!classesIn(page).includes("side"), "the bare class side belongs to the sidebar alone");
  S.adv = false;
});

test("every class this task added has only the CSS rules this task added", () => {
  const files = ["app.css", "s-home.css", "s-chat.css", "s-create.css", "s-models.css", "s-cards.css", "s-connect.css", "s-groups.css", "s-engines.css", "s-share.css", "s-wallet.css", "s-network.css", "s-prefs.css"];
  const ours = {
    "aside-col": [["app.css", ".split.aside-col .kv dt"], ["app.css", ".split.aside-col"]],
    mrow: [["s-models.css", ".tw.mlist .mrow"]],
    usebtn: [["s-models.css", ".usebtn"], ["s-models.css", ".usebtn>.btn:first-child"], ["s-models.css", ".usebtn>.btn.chev"]],
    chev: [["s-models.css", ".usebtn>.btn.chev"]],
    usenote: [["s-models.css", ".pop .usenote"]],
    useoff: [["s-models.css", ".pop .mi.useoff"]],
    repl: [],
  };
  for (const [name, want] of Object.entries(ours)) {
    const found = [];
    for (const f of files) {
      // Each selector (the text before a "{", after the last "}" or "{"), split at its commas.
      for (const m of read(f).replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]+)\{/g)) {
        for (const sel of m[1].split(",").map((x) => x.trim())) if (new RegExp("\\." + name + "(?![\\w-])").test(sel)) found.push([f, sel]);
      }
    }
    assert.deepEqual(found, want, "." + name + ": only this task's rules");
    // And no markup outside this task's components uses the name.
    const users = ["s-models.js", "s-connect.js", "s-network.js", "s-cards.js", "s-groups.js", "s-home.js", "s-chat.js", "s-create.js", "s-share.js", "s-engines.js", "s-wallet.js", "s-prefs.js", "shell.js", "kit.js"]
      .filter((f) => new RegExp(`class="[^"]*\\b${name}(?![\\w-])`).test(read(f)));
    assert.deepEqual(users, name === "aside-col" ? ["s-connect.js", "s-network.js"] : ["s-models.js"], name + " in markup");
  }
});
