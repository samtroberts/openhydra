// Items 2, 6 and part of 9 of the checks of 18 Dec 2026 (docs/live-test-2026-12-18/TO-FIX.md), on
// the Share screen: a version LM Studio renamed shows its real reach as soon as its row does (no save
// needed), and nothing is claimed for a model whose choice wasn't read yet; switching one model off
// under "Share everything" asks about nobody new and never names a decision model; the counts; the
// row while "Let card holders use …?" is open. Against the stand-in, whose read_share_policy now
// answers as the backend's (versions shown for the models its last detection found).
// Run with `node --test desktop/ui-tests/app-share-live-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const SH = await import("../ui/app/s-share.js");
const GR = await import("../ui/app/s-groups.js");
await import("../ui/app/s-cards.js");
const { call } = await import("../ui/bridge.js");
const { emit } = await import("../ui/bus.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const page = (tab = "models") => { S.screen = "share"; S.shareTab = tab; return plain(markupString(html`${UI.screens.share()}`)); };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const rowOf = (p, m) => (p.split("<tr").find((r) => r.includes(`title="${m}"`)) || "");
const K = "qwen2.5-0.5b-instruct", V2 = K + "@q2_k", V4 = K + "@q4_k_m";
const fresh = async (pol) => { mk.sharePolicy = JSON.parse(JSON.stringify(pol)); emit("share-policy-reset"); await reread(); await SH.reloadScope?.(); await wait(20); };

mk.sharingConfirmed = true; mk.provider = true;
mk.runningEngines = ["ollama", "lm-studio"];
await call("start_gateway");

test("a version LM Studio renamed: its real reach as soon as the row shows, with no save (item 2)", async () => {
  mk.otherModels = { "lm-studio": [K] };
  await fresh({ version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, scopes: { [K]: "device" } });
  page(); await wait(20);
  assert.match(rowOf(page(), K), /This computer/);
  const saves = mk.policySaves || 0;
  // LM Studio fetched another version and renamed both (`lms get …@q2_k`): the app's regular engine read.
  mk.otherModels = { "lm-studio": [V2, V4] };
  await live.refreshEngines(); page(); await wait(20);
  for (const v of [V2, V4]) {
    const row = rowOf(page(), v);
    assert.match(row, /This computer/, v);
    assert.doesNotMatch(row, /Everyone|Announcing/, v);
    assert.match(row, /A version of qwen2\.5-0\.5b-instruct, which LM Studio renamed/);
  }
  assert.equal(mk.policySaves || 0, saves, "nothing was saved");
});

test("until the choices are read again, nothing is claimed for a model that just appeared", async () => {
  mk.otherModels = { "lm-studio": [K] };
  await fresh({ version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, scopes: { [K]: "device" } });
  mk.policyReadsLeft = 0;   // the next read fails
  try {
    mk.otherModels = { "lm-studio": [V2] };
    await live.refreshEngines(); page(); await wait(20);
    const row = rowOf(page(), V2);
    assert.doesNotMatch(row, /Everyone|Announcing|aria-checked="true"/);
    assert.match(row, /Checking…/);
    assert.match(row, /role="switch" aria-checked="false"[^>]*disabled/);
    // Not counted, in the title bar, Overview or the tab, and not claimed for a group or a card.
    assert.equal(live.sharing().count, 2, "the two Ollama models only");
    assert.match(page("overview"), /You're sharing 2 models/);
    assert.match(page(), />2 of 3</);
    // The card maker: no reach said for it.
    Object.assign(S.cw, { step: 1, model: "", reach: "", group: "", consent: false, busy: false });
    S.modal = { name: "cardnew" };
    const opt = plain(markupString(html`${UI.modals.cardnew().b}`)).split('class="opt"').find((x) => x.includes(`data-arg="${V2}"`)) || "";
    S.modal = null;
    assert.match(opt, /Reading how it is shared…/);
    assert.doesNotMatch(opt, /Everyone|Public/);
  } finally { mk.policyReadsLeft = null; }
  // A group: with "My groups" the default, an unread version isn't said to be shared with it.
  mk.otherModels = { "lm-studio": [K] };
  await fresh({ version: 3, mode: "all", models: [], default_scope: "private", scopes: { [K]: "device" } });
  mk.policyReadsLeft = 0;
  try {
    mk.otherModels = { "lm-studio": [V2] };
    await live.refreshEngines();
    const mine = GR.sharedHere({ swarm_public_key: "ab".repeat(32), role: "owner" });
    assert.ok(mine.includes("tinyllama:latest") && !mine.includes(V2), String(mine));
  } finally { mk.policyReadsLeft = null; }
  await live.refreshEngines(); await live.refreshPolicy(); page(); await wait(20);
  assert.match(rowOf(page(), V2), /This computer/);
});

test("switching one model off under Share everything: asks about nobody new, names no decision model, gives nobody more (item 6)", async () => {
  const D = "laya:322m-multilingual-bf16", U = "qwen-abliterated:1b";
  mk.otherModels = { "lm-studio": [V2] }; mk.extraOllama = [D, U]; mk.decisionModels = { ollama: [D] };
  try {
    // As the Linux run's file: the ordinary models named in it, the decision model and the uncensored one not.
    const before = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, scopes: { "tinyllama:latest": "global", "llama3.2:1b": "global", [K]: "device" }, global_consent: { "tinyllama:latest": 1, "llama3.2:1b": 1 } };
    await fresh(before);
    mk.globalAsked = []; mk.policyCalls = [];
    await UI.acts.shareToggle("llama3.2:1b"); await wait(20);
    assert.deepEqual(mk.globalAsked, [], "nothing asked");
    const saved = mk.sharePolicy;
    assert.equal(saved.mode, "list");
    assert.ok(!saved.models.includes("llama3.2:1b"), "that one is off");
    assert.ok(!saved.models.includes(D), "a decision model isn't listed: it is shared with nobody");
    assert.ok(saved.models.includes("tinyllama:latest") && saved.models.includes(U) && saved.models.includes(V2), saved.models.join(","));
    // Nobody gets more: the version stays on this computer, the uncensored one has no agreement.
    assert.equal(saved.scopes[V2], "device");
    assert.equal(saved.scopes["tinyllama:latest"], "global");
    assert.deepEqual(saved.uncensored_consent || {}, {});
  } finally { mk.extraOllama = []; mk.decisionModels = {}; }
});

test("the title bar and Overview count the same models: no decision model, no model kept here (item 9)", async () => {
  const D = "laya:322m-multilingual-bf16";
  mk.otherModels = { "lm-studio": [] }; mk.extraOllama = [D]; mk.decisionModels = { ollama: [D] };
  try {
    await fresh({ version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, scopes: { "llama3.2:1b": "device" } });
    const sh = live.sharing();
    assert.equal(sh.label, "Sharing 1 model");
    const o = page("overview");
    assert.match(o, /You're sharing 1 model/);
    assert.match(o, /1 more is for this computer only/);
    assert.match(page(), />2 of 2</, "the tab: the two models that can be shared");
  } finally { mk.extraOllama = []; mk.decisionModels = {}; }
});

test("while “Let card holders use …?” is open, the row keeps what it had (item 9)", async () => {
  mk.otherModels = { "lm-studio": [] };
  await fresh({ version: 3, mode: "list", models: ["tinyllama:latest"], default_scope: "global", scopes: { "tinyllama:latest": "device" } });
  let release; mk.saveGate = new Promise((r) => { release = r; });
  try {
    const done = SH.setModelScope("tinyllama:latest", "holder");
    await wait(20);
    const row = rowOf(page(), "tinyllama:latest");
    assert.match(row, /This computer/);
    assert.doesNotMatch(row, /Card holders/);
    release(); await done; await wait(20);
    assert.match(rowOf(page(), "tinyllama:latest"), /Card holders/);
  } finally { mk.saveGate = null; }
});

test("names cut where versions stand side by side keep their end; the whole name is the tooltip; ordinary names as before", async () => {
  const kit = await import("../ui/app/kit.js");
  assert.deepEqual(kit.nameParts(V4), [K, "@q4_k_m"]);
  assert.deepEqual(kit.nameParts("hf.co/qwen/qwen2.5-0.5b-instruct-gguf:Q4_K_M"), ["hf.co/qwen/qwen2.5-0.5b-instruct-gguf", ":Q4_K_M"]);
  assert.deepEqual(kit.nameParts("Qwen3.5-9B-UD-Q4_K_XL.gguf"), ["Qwen3.5-9B-UD", "-Q4_K_XL.gguf"]);
  assert.deepEqual(kit.nameParts("openhydra/auto"), ["openhydra/auto", ""]);
  assert.equal(plain(markupString(kit.mname("phi4"))), '<span class="mname" title="phi4">phi4</span>', "no end: drawn as before");
  // Share › Models with LM Studio's two versions: each row's name keeps its own end, whole in the tooltip.
  mk.otherModels = { "lm-studio": [V2, V4] };
  await fresh({ version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, scopes: { [K]: "device" } });
  page(); await wait(20);
  for (const [v, t] of [[V2, "@q2_k"], [V4, "@q4_k_m"]]) {
    assert.match(rowOf(page(), v), new RegExp(`<span class="mname mcut" title="${v.replace(/\./g, "\\.")}"><span class="mn-h">qwen2\\.5-0\\.5b-instruct</span><span class="mn-t">${t}</span></span>`));
  }
  // The rule that cuts the head, not the end.
  const css = (await import("node:fs")).readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8");
  assert.match(css, /\.mname\.mcut\{display:inline-flex!important;min-width:0;[^}]*overflow:hidden\}/);
  assert.match(css, /\.mname\.mcut>\.mn-h\{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap\}/);
  assert.match(css, /\.mname\.mcut>\.mn-t\{flex:none;white-space:nowrap\}/);
  // No other rule for the class (".split" was taken: a grid with a 14 px gap).
  for (const f of ["app.css", "s-share.css", "s-models.css", "s-chat.css", "s-cards.css", "s-groups.css", "s-connect.css", "s-engines.css"]) {
    const t = (await import("node:fs")).readFileSync(new URL("../ui/app/" + f, import.meta.url), "utf8");
    const n = (rx) => (t.match(rx) || []).length;
    assert.equal(n(/\.mcut\b/g), n(/\.mname\.mcut\b/g), f);
    assert.equal(n(/\.mn-[ht]\b/g), n(/\.mcut>\.mn-[ht]\b/g), f);
  }
});
