// The build switch OH_HIDE_PLANNED=1 (owner, 20 Dec 2026: "Rebuild the test app stripped of all the
// Planned features"): a build made with it shows none of the parts marked Planned, and nothing links
// to them; a default build is unchanged. ui/app/flags.js holds the switch; the tests turn it on and
// off with setHidePlannedForTests. Screens, tabs, dialogs and sections are read from the app's own
// registries (UI.screens, UI.sideTabs, UI.modals, UI.drawers, UI.pops, the Settings list), so a new
// one is covered without changing this file.
// Run with `node --test desktop/ui-tests/app-hide-planned.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const flags = await import("../ui/app/flags.js");
const defaultOn = flags.hidePlanned();
const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI, go } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const N = await import("../ui/app/nudges.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const { queryAll } = await import("./markup-query.mjs");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const mk = globalThis.window.__ohMock;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const str = (m) => markupString(html`${m}`);
const on = () => flags.setHidePlannedForTests(true);
const off = () => flags.setHidePlannedForTests(false);
const reset = () => { S.modal = null; S.drawer = null; S.pop = null; S.confirm = null; S.settingsOpen = false; S.tour = 0; S.flow = null; S.prefq = ""; S.palq = ""; };
/** The screen as the app draws it in the main area (where a planned tab falls back). */
const mainOf = (screen) => { S.screen = screen; return str(UI.parts.main()); };

// ── what may not be in a build without Planned parts ──
const BANNED = [
  [/class="[^"]*\bplanned\b/, "an element with the planned class"],
  [/planned/i, "the word Planned"],
  [/class="[^"]*\b(exv|exrow|plnote|ptag)\b/, "an example marker"],
  [/>\s*Example\s*</, "an Example badge"],
  [/\bEXAMPLE\b/, "EXAMPLE"],
  [/(values|choices) shown are examples/i, "the examples notice"],
  [/example values|\(example\)|example shown/i, "example values"],
  [/\binert\b/, "an inert (Planned) block"],
];
function assertClean(m, where) {
  for (const [re, what] of BANNED) {
    const hit = re.exec(m);
    assert.equal(hit, null, `${where}: ${what}: …${hit ? m.slice(Math.max(0, hit.index - 120), hit.index + 80) : ""}…`);
  }
}

// ── holes: a panel with nothing in it, or only its heading; a grid with one cell ──
const VOID = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr", "path", "circle", "line", "rect", "polyline", "polygon"]);
/** A tree of the markup with each element's text: { tag, cls, kids, text }. */
function tree(markup) {
  const root = { tag: "#root", cls: [], kids: [], text: "" }, stack = [root];
  const re = /<!--[\s\S]*?-->|<(\/?)([a-zA-Z][\w-]*)((?:\s+[^\s=>/]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>|([^<]+)/g;
  let m;
  while ((m = re.exec(markup))) {
    const top = stack[stack.length - 1];
    if (m[5] != null) { top.text += m[5]; continue; }
    if (!m[2]) continue;
    const tag = m[2].toLowerCase();
    if (m[1]) { const i = stack.map((e) => e.tag).lastIndexOf(tag); if (i > 0) stack.length = i; continue; }
    const cls = (/\sclass="([^"]*)"/.exec(m[3] || "") || [, ""])[1].split(/\s+/).filter(Boolean);
    const el = { tag, cls, kids: [], text: "", attrs: m[3] || "" };
    top.kids.push(el);
    if (!m[4] && !VOID.has(tag)) stack.push(el);
  }
  return root;
}
const textOf = (e) => (e.text + e.kids.map(textOf).join("")).trim();
const hasControl = (e) => e.kids.some((k) => ["input", "select", "textarea", "button", "svg", "table", "img", "code"].includes(k.tag) || hasControl(k));
function* each(e) { yield e; for (const k of e.kids) yield* each(k); }
function holes(markup) {
  const out = [];
  for (const e of each(tree(markup))) {
    if (e.attrs && /\shidden(\s|$|=)/.test(e.attrs)) continue;
    const grid = e.cls.some((c) => c === "g2" || c === "g3" || c === "split"), panel = e.cls.includes("panel");
    if (panel && !textOf(e) && !hasControl(e)) out.push("an empty panel");
    if (panel && e.kids.length === 1 && /^h[2-4]$/.test(e.kids[0].tag) && !e.text.trim()) out.push(`a panel with only its heading “${textOf(e)}”`);
    if (grid && e.kids.length === 1) out.push(`a ${e.cls.join(" ")} grid with one cell: “${textOf(e).slice(0, 60)}”`);
    if (grid && e.kids.length === 0) out.push(`an empty ${e.cls.join(" ")} grid`);
    if ((e.tag === "thead" || e.tag === "tbody") && e.kids.length === 0) out.push(`an empty ${e.tag}`);
  }
  return out;
}
const assertWhole = (m, where) => { assertClean(m, where); const h = holes(m); assert.deepEqual(h, [], `${where}: ${h.join("; ")}`); };

/** Every value of every tab key a screen offers: its registered list, and the tab rows it draws. */
function tabCases(name, first) {
  const cases = [];
  const t = UI.sideTabs[name];
  const keys = new Set(Object.keys(S).filter((k) => /Tab$/.test(k)));
  if (t?.key) keys.add(t.key);
  for (const k of keys) {
    const vals = new Set(t?.key === k ? t.tabs.map((x) => x[0]) : []);
    const esc = k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    for (const m of first.matchAll(new RegExp(`data-arg="${esc}=([^"|]+)"`, "g"))) vals.add(m[1]);
    for (const v of vals) cases.push([k, v]);
  }
  return cases;
}

// ── the switch ──
test("the switch is off by default, and the build maps OH_HIDE_PLANNED=1 to it", () => {
  assert.equal(defaultOn, false, "off unless the build says so");
  const cfg = readFileSync(new URL("../vite.config.ts", import.meta.url), "utf8");
  assert.match(cfg, /define:\s*\{[^}]*__OH_HIDE_PLANNED__:\s*JSON\.stringify\(process\.env\.OH_HIDE_PLANNED === "1"\)/);
  const src = readFileSync(new URL("../ui/app/flags.js", import.meta.url), "utf8");
  assert.match(src, /typeof __OH_HIDE_PLANNED__ !== "undefined" && __OH_HIDE_PLANNED__ === true/);
  // Read in one place: the other modules ask flags.js (directly, or through kit.js and core.js).
  for (const f of ["kit.js", "core.js", "shell.js", "s-wallet.js", "s-prefs.js"]) {
    assert.doesNotMatch(readFileSync(new URL("../ui/app/" + f, import.meta.url), "utf8"), /__OH_HIDE_PLANNED__/, f);
  }
  on(); assert.equal(flags.hidePlanned(), true);
  flags.setHidePlannedForTests(null); assert.equal(flags.hidePlanned(), false, "back to the build's own value");
});

// ── switch off: the Planned parts are there as before ──
test("switch off: Wallet's Buy credits, Models › Top and wanted and the title-bar pill are drawn and badged", () => {
  off(); reset();
  S.adv = false;
  S.walletTab = "buy";
  const w = mainOf("wallet");
  assert.match(w, /data-arg="walletTab=buy">Buy credits<span class="st planned"/);
  assert.match(w, /<b>Planned\.<\/b> Buying credits is not available yet/);
  assert.match(w, /class="planned" inert aria-disabled="true"/);
  assert.match(w, /Add credits<span class="st planned"/);
  S.modelTab = "wanted";
  const m = mainOf("models");
  assert.match(m, /data-arg="modelTab=wanted">Top and wanted<span class="st planned"/);
  assert.match(m, /Top on the network this week/);
  assert.match(m, /The values shown are examples\./);
  const t = str(UI.parts.tbar());
  assert.match(t, /<span data-tauri-drag-region="false"><span class="planned inl" inert aria-disabled="true" title="A notification centre is planned"><button class="ib" title="Notifications">/);
  S.walletTab = "summary"; S.modelTab = "explore";
});

// ── switch on ──
test("switch on: every screen and every tab, with and without advanced details, has nothing Planned and no holes", () => {
  on(); reset();
  try {
    for (const adv of [false, true]) {
      S.adv = adv;
      for (const name of Object.keys(UI.screens)) {
        const first = mainOf(name);
        assertWhole(first, `${name}${adv ? " (advanced)" : ""}`);
        for (const [k, v] of tabCases(name, first)) {
          const was = S[k];
          S[k] = v;
          assertWhole(mainOf(name), `${name} ${k}=${v}${adv ? " (advanced)" : ""}`);
          S[k] = was;
        }
      }
    }
  } finally { S.adv = false; }
});

test("switch on: a group's page, owner and member, every tab", async () => {
  on(); reset();
  const OWN = "1a2b".repeat(16), JOINED = "3c4d".repeat(16), day = 86400000;
  mk.swarms = [
    { swarm_public_key: OWN, fingerprint: "1A2B 1A2B 1A2B 1A2B", label: "Home rig", role: "owner", created_at: Date.now() - 9 * day, backed_up_at: Date.now() - day,
      members: [{ member_public_key: "77".repeat(32), fingerprint: "7777 7777 7777 7777", label: "Asha's laptop", issued_at: Date.now() - day, expires_at: Date.now() + 80 * day, renewable: true, keys: ["77".repeat(32)] }],
      member_count: 1, pending: [], revoked_members: [], catalogue: [{ name: "qwen2.5:7b" }], catalogue_version: 1, proposed_models: [] },
    { swarm_public_key: JOINED, fingerprint: "3C4D 3C4D 3C4D 3C4D", label: "Acme lab", role: "member", created_at: Date.now() - day, credential_expires_at: Date.now() + 60 * day,
      members: [], member_count: 0, pending: [], catalogue: [{ name: "llama3:latest" }] },
  ];
  try {
    for (const pk of [OWN, JOINED]) {
      UI.acts.groupShow(pk);
      await sleep(0); await sleep(0);
      for (const adv of [false, true]) {
        S.adv = adv;
        for (const tab of ["members", "models", "rigs", "org", "settings"]) {
          S.groupTab = tab;
          const m = mainOf("groups");
          assertWhole(m, `group ${pk === OWN ? "owned" : "joined"} ${tab}${adv ? " (advanced)" : ""}`);
          assert.doesNotMatch(m, /groupTab=org/, "no Organisation tab");
          if (tab === "org") assert.equal(S.groupTab, "members", "Organisation falls back to Members");
        }
      }
    }
  } finally { mk.swarms = []; S.groupId = null; S.groupTab = "members"; S.adv = false; for (const f of UI.boot || []) await f(); }
});

test("switch on: every dialog, drawer and popover that can be opened draws nothing Planned; the Planned ones can't be opened", () => {
  on(); reset();
  for (const kind of ["modals", "drawers", "pops"]) {
    for (const [name, f] of Object.entries(UI[kind])) {
      if (UI.planned[kind]?.has(name)) continue;
      const o = f(undefined);
      const m = o && typeof o === "object" && "t" in o ? [o.t, o.b, o.f || "", o.tag || "", o.h || ""].map(str).join("\n") : str(o);
      assertWhole(m, `${kind.slice(0, -1)} ${name}`);
    }
  }
  for (const name of UI.planned.modals) {
    assert.ok(UI.modals[name], `a registered planned dialog exists: ${name}`);
    reset();
    assert.equal(UI.acts.modal(name), false, `${name} doesn't open`);
    assert.equal(S.modal, null, name);
    S.modal = { name };   // even when put there some other way, it isn't drawn
    assert.doesNotMatch(str(UI.parts.over()), /role="dialog"/, name);
    assert.equal(core.openByApp({ name }), false, `${name}: not opened by the app either`);
  }
  for (const name of UI.planned.pops) {
    reset();
    assert.equal(UI.acts.pop(name + "||200", null, { dataset: {}, getBoundingClientRect: () => ({}) }), false, `${name} doesn't open`);
    S.pop = { name, l: 0, t: 0, w: 200 };
    assert.doesNotMatch(str(UI.parts.over()), /class="pop"/, name);
  }
  reset();
  // The dialogs the app opens with steps and arguments, at each step.
  S.cw.model = "qwen2.5:7b";
  for (const step of [1, 2, 3]) {
    for (const reach of ["public", "group", "holder"]) {
      S.cw.step = step; S.cw.reach = reach;
      const o = UI.modals.cardnew();
      assertWhole([o.t, o.b, o.f || ""].map(str).join("\n"), `cardnew step ${step} ${reach}`);
    }
  }
  S.cw.step = 1; S.cw.reach = ""; S.cw.model = "";
  for (const step of [1, 2, 3, 4, 5]) {
    S.sf.step = step;
    const o = UI.modals.shareflow();
    assertWhole([o.t, o.b, o.f || ""].map(str).join("\n"), `shareflow step ${step}`);
  }
  S.sf.step = 1;
});

test("switch on: sidebar, title bar, status bar, the ⌘K list, the tour and the guides", () => {
  on(); reset();
  S.sideOpen = Object.fromEntries(Object.keys(UI.sideTabs).map((k) => [k, true]));
  for (const adv of [false, true]) {
    S.adv = adv;
    for (const sc of Object.keys(UI.screens)) {
      S.screen = sc;
      const side = str(UI.parts.side());
      assertClean(side, `sidebar on ${sc}`);
      for (const [id, t] of Object.entries(UI.sideTabs)) {
        if (!t.tabs) continue;
        for (const x of t.tabs) if (x[2] || x[3]) assert.doesNotMatch(side, new RegExp(`data-arg="${id}\\|${t.key}=${x[0]}"`), `no sidebar row for ${id} › ${x[1]}`);
      }
    }
  }
  S.sideOpen = {}; S.adv = false; S.screen = "home";
  assertClean(str(UI.parts.tbar()), "title bar");
  assert.doesNotMatch(str(UI.parts.tbar()), /Notifications|data-tauri-drag-region="false"/, "no bell, and no empty wrapper for it");
  assertClean(str(UI.parts.sbar()), "status bar");
  // ⌘K: every query letter, and words that name hidden things.
  const plannedTabArgs = Object.entries(UI.sideTabs).flatMap(([id, t]) => (t.tabs || []).filter((x) => x[2] || x[3]).map((x) => `${t.key}=${x[0]}`));
  for (const q of ["", ..."abcdefghijklmnopqrstuvwxyz", "buy", "credits", "wanted", "feedback", "notif", "directory", "keys", "welcome"]) {
    S.palq = q;
    const m = str(UI.modals.palette());
    assertClean(m, `⌘K “${q}”`);
    for (const [act, arg] of UI.palItems) {
      if (act === "modal") assert.ok(!UI.planned.modals.has(String(arg).split("|")[0]), `⌘K opens ${arg}`);
      for (const a of plannedTabArgs) assert.ok(!String(arg).includes(a), `⌘K goes to ${arg}`);
    }
  }
  S.palq = "";
  for (let i = 1; i <= UI.tourSteps.length; i++) { S.tour = i; assertClean(str(UI.tourCard()), `tour step ${i}`); }
  S.tour = 0;
  for (const n of N.NUDGES) {
    assertClean([n.title, n.body, n.cta, n.arg || ""].join("\n"), `suggestion ${n.id}`);
    for (const st of n.flow || []) {
      assertClean([st.title, st.body, st.go || ""].join("\n"), `guide ${n.id}`);
      for (const a of plannedTabArgs) assert.ok(!String(st.go || "").includes(a), `guide ${n.id} goes to ${st.go}`);
    }
  }
});

test("switch on: a guide's step points at something that is still drawn", () => {
  const page = () => str(html`${UI.parts.tbar()}${UI.parts.side()}${UI.parts.main()}`);
  for (const n of N.NUDGES) {
    let screen = "home";
    for (const st of n.flow || []) {
      if (st.go) screen = st.go;
      const seen = (hide) => { flags.setHidePlannedForTests(hide); reset(); UI.acts.go(screen); return queryAll(page(), st.at).length > 0; };
      // What a default build draws for this step, a build without Planned parts draws too.
      if (seen(false)) assert.ok(seen(true), `${n.id}: “${st.title}” (${st.at}) is still there`);
    }
  }
  on(); reset(); go("home");
});

test("switch on: Settings, every section and its search list", () => {
  on(); reset();
  S.settingsOpen = true;
  try {
    for (const adv of [false, true]) {
      S.adv = adv;
      const nav = str(UI.settingsSheet());
      const ids = [...nav.matchAll(/data-arg="prefTab=([a-z]+)"/g)].map((m) => m[1]);
      assert.ok(ids.length >= 6 && !ids.includes("notify"), "no Notifications section");
      for (const t of new Set([...ids, "notify"])) {
        S.prefTab = t;
        const m = str(UI.settingsSheet());
        assertWhole(m, `Settings › ${t}${adv ? " (advanced)" : ""}`);
        if (t === "notify") assert.match(m, /<div class="ph"><div><h2>General<\/h2>/, "Notifications falls back to General");
      }
    }
    S.adv = true;
    for (const q of [..."abcdefghijklmnopqrstuvwxyz", "language", "back up", "hardware", "uncensored", "notif", "quiet", "licences", "translate", "set up again"]) {
      S.prefq = q;
      const m = str(UI.settingsSheet());
      assertClean(m, `Settings search “${q}”`);
      for (const gone of ["Language", "Back up my identity", "Hardware key", "Start over with a new identity", "Show uncensored models", "Acceptable use policy", "Notifications", "Tell me when…", "Quiet hours", "Translate the app", "Open-source licences", "Set up again", "Keep chats for", "Remove my data"]) {
        assert.doesNotMatch(m, new RegExp(`title="${gone.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}"|<span class="t">${gone.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}</span>`), `search “${q}” finds ${gone}`);
      }
    }
  } finally { S.adv = false; S.prefq = ""; S.prefTab = "general"; S.settingsOpen = false; }
});

test("switch on: a planned tab falls back to the screen's first live tab, and its tab row and sidebar agree", () => {
  on(); reset();
  let n = 0;
  for (const [id, t] of Object.entries(UI.sideTabs)) {
    if (!t.tabs) continue;
    const firstLive = t.tabs.find((x) => !x[2] && !x[3])[0];
    for (const x of t.tabs.filter((x) => x[2] || x[3])) {
      n++;
      go(id, { [t.key]: x[0] });
      const m = mainOf(id);
      assert.equal(S[t.key], firstLive, `${id} › ${x[1]} falls back to ${firstLive}`);
      assert.match(m, new RegExp(`aria-selected="true" data-act="set" data-arg="${t.key}=${firstLive}"`), `${id}: ${firstLive} is the selected tab`);
      assert.doesNotMatch(m, new RegExp(`${t.key}=${x[0]}"`), `${id}: no ${x[1]} tab, and nothing links to it`);
      // A link that sets the tab without going (the old "Buy credits" buttons did) lands on it too.
      UI.acts.set(`${t.key}=${x[0]}`);
      mainOf(id);
      assert.equal(S[t.key], firstLive);
    }
  }
  assert.ok(n >= 6, "Buy credits, Payouts, Top and wanted, Value for money, Directory, Your own keys");
  for (const [id, key] of [["wallet", "walletTab"], ["models", "modelTab"], ["cards", "cardTab"], ["connect", "connectTab"]]) go(id, { [key]: UI.sideTabs[id].tabs[0][0] });
});

test("switch on: a link to a screen that is Planned as a whole goes Home", () => {
  on(); reset();
  UI.screens.__wholePlanned = () => html`<div class="pg">A screen not built</div>`;
  UI.planned.screens.add("__wholePlanned");
  try {
    go("models");
    UI.acts.go("__wholePlanned|walletTab=buy");
    assert.equal(S.screen, "home");
    assert.notEqual(S.walletTab, "buy", "its link's other settings are dropped too");
    S.screen = "__wholePlanned";   // left there some other way: the main area draws Home
    mainOf("__wholePlanned");
    assert.equal(S.screen, "home");
    off();
    go("__wholePlanned");
    assert.equal(S.screen, "__wholePlanned", "a default build still opens it");
  } finally { delete UI.screens.__wholePlanned; UI.planned.screens.delete("__wholePlanned"); off(); go("home"); }
});

test("switch on: rows whose only control is planned leave with their label; live rows keep their place", async () => {
  on(); reset();
  const kit = await import("../ui/app/kit.js");
  assert.equal(str(kit.setrow("A", "b", kit.plannedInline(html`<button>x</button>`))), "");
  assert.equal(str(kit.fld("A", kit.plannedInline(html`<button>x</button>`))), "");
  assert.match(str(kit.setrow("A", "b", html`<span>${kit.plannedInline(html`<button>x</button>`)}</span>`)), /<b>A<\/b>/, "a row with a live part stays");
  // What leaves this device: a planned switch on a live row goes, the row stays; a row planned as a whole goes.
  S.settingsOpen = true; S.prefTab = "privacy";
  const p = str(UI.settingsSheet());
  assert.match(p, /Signed lists: OpenHydra&#39;s own servers, and model word-lists/);
  assert.doesNotMatch(p, /My city on the network map|Anonymous usage counts/);
  S.settingsOpen = false; S.prefTab = "general";
  // Share › Earnings has no column that only held planned values.
  S.shareTab = "earnings";
  const e = mainOf("share");
  assert.doesNotMatch(e, /Your trust level with others/);
  assert.equal([...e.matchAll(/<th\b/g)].length, 4, "Model, Requests, Tokens, Speed");
  S.shareTab = "overview";
  off();
  S.shareTab = "earnings";
  assert.equal([...mainOf("share").matchAll(/<th\b/g)].length, 6);
  S.shareTab = "overview";
});

test("switch on: kit helpers draw nothing, and switch off: the same helpers draw as before", async () => {
  const kit = await import("../ui/app/kit.js");
  on();
  for (const m of [kit.plannedTag(), kit.planned(html`<p>x</p>`), kit.plannedInline(html`<b>x</b>`), kit.plannedScreen(html`<p>x</p>`)]) {
    assert.equal(str(m), ""); assert.ok(kit.isHidden(m));
  }
  assert.deepEqual(kit.tabItems([["a", "A"], ["b", "B", true], ["c", "C", false, true]]).map((x) => x[0]), ["a"]);
  assert.equal(kit.liveTab([["a", "A"], ["b", "B", true]], "b"), "a");
  off();
  assert.match(str(kit.plannedTag()), /^<span class="st planned" title="[^"]+">Planned<\/span>$/);
  assert.match(str(kit.planned(html`<p>x</p>`)), /^<div class="planned" inert aria-disabled="true" title="Planned: not built yet"><span class="ptag">/);
  assert.deepEqual(kit.tabItems([["a", "A"], ["b", "B", true], ["c", "C", false, true]]).map((x) => x[0]), ["a", "b", "c"]);
  assert.equal(kit.liveTab([["a", "A"], ["b", "B", true]], "b"), "b", "off: the tab is left as it is");
  assert.equal(kit.liveTab([["a", "A"]], "zz"), "zz");
});
