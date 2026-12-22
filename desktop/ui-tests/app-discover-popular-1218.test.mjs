// Models › Discover shows Hugging Face's popular models before anyone types (brief
// discover-create-settings §1, 18 Dec 2026): one request when the tab is opened with the search box
// empty (`discover_popular`), never at app start or on another tab, never Pirate Face; the same rows,
// filters, sort and engine marks as a search; typing searches as before and clearing the box brings
// the list back; with Hugging Face off, the old empty state, reworded. Against the preview's stand-in.
// Run with `node --test desktop/ui-tests/app-discover-popular-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const dc = await import("../ui/app/s-discover.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
mk.dcLog = [];
for (const f of UI.boot || []) await f();
const atStart = mk.dcLog.filter((x) => x[0] === "discover_popular").length;
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
live.boot.system = await call("system_info");
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function reset() {
  for (const k of ["dcPopular", "dcPopMany", "dcHf", "dcPf", "dcDelay"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.saved = undefined;
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.screen = "models"; S.modelTab = "discover"; S.os = "mac";
  st.setInstalledEngines(["ollama"]); st.setEngines([]);
  await live.refreshState();
}
const page = () => plain(str(UI.screens.models()));
const log = (c) => mk.dcLog.filter((x) => x[0] === c);
async function quiet() { for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2); await wait(5); }
/** The tab drawn, and drawn again once what it asked for has answered. */
async function open() { page(); await quiet(); return page(); }
const names = () => [...page().matchAll(/<tr><td>(?:(?!<\/td>).)*?<span class="mname">([^<]*)/g)].map((m) => m[1]);
const row = (name) => page().split("<tr>").find((r) => r.includes(`<span class="mname">${name}</span>`)) || "";

test("opening the tab with nothing typed asks Hugging Face once for its popular models, and shows them under a heading", async () => {
  await reset();
  const p = await open();
  assert.deepEqual(mk.dcLog[0], ["discover_popular", {}], "the list first");
  assert.deepEqual([...new Set(mk.dcLog.map((x) => x[0]))].sort(), ["discover_files", "discover_popular"], "to Hugging Face only: the list, then its models' sizes; nothing to Pirate Face");
  assert.match(p, /<div class="dcpop"><h3>Popular on Hugging Face<\/h3><p class="sm sub">Most downloaded first\. Opening this tab asks huggingface\.co for this list, these models' sizes and, with Model logos on, their makers' logos: it sees your IP address, no search words\.<\/p><\/div>/);
  assert.deepEqual(names().slice(0, 3), ["Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-Coder-7B-Instruct-GGUF"]);
  assert.doesNotMatch(p, /Nothing is sent until you type/, "no longer true with Hugging Face on");
  // Drawn again, opened again: nothing more is asked (kept for the run).
  page(); S.modelTab = "explore"; page(); S.modelTab = "discover"; await open();
  assert.equal(log("discover_popular").length, 1);
  // Its models' sizes are read as a search's are (a few at a time, each once), so the list says what fits.
  const sizes = log("discover_files").length;
  assert.ok(sizes > 0 && sizes <= dc.SIZE_ASKS, String(sizes));
  assert.equal(new Set(log("discover_files").map((x) => x[1].repo.toLowerCase())).size, sizes, "each model once");
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /Runs well|Tight fit|Too large/, "so a row says whether it fits");
  page(); S.modelTab = "explore"; page(); S.modelTab = "discover"; await open();
  assert.equal(log("discover_files").length, sizes, "and not again");
});

test("the rows are a search's: engine marks, kinds, filters and sort; Pirate Face's column says Check", async () => {
  await reset(); await open();
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /aria-label="Runs on Ollama, LM Studio or llama\.cpp"/);
  assert.match(row("FLUX.2-klein-4B-GGUF"), />Image model</);
  assert.doesNotMatch(row("FLUX.2-klein-4B-GGUF"), /data-eng=/);
  assert.match(row("T-Decision-1-4B-GGUF"), />Decision model</);
  // Pirate Face's search didn't list these: the existing rule, a Check button (asks about that model only).
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /<button class="btn sm out" data-act="dcCheck" data-arg="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF"[^>]*>Check<\/button>/);
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /data-act="dcOpen" data-arg="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF"[^>]*>Details</);
  // Its size is read as a search's is, so the row says it and whether the model fits.
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /<td class="n">1\.1 GB<\/td>/);
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), />Runs well<\/span>/);
  // The engine filter and the kind filter work on it as on a search.
  UI.acts.dcEng("lm-studio");
  assert.ok(names().length > 0 && !names().includes("FLUX.2-klein-4B-GGUF"), "an image model runs on no engine");
  UI.acts.dcClear(); S.dc.fits = true;
  assert.ok(!names().includes("T-Decision-1-4B-GGUF"), "Fits this device leaves out models of another kind");
  S.dc.fits = false; S.dc.sort = "downloads";
  const dl = names(); assert.equal(dl[0], "Qwen2.5-1.5B-Instruct-GGUF");
  assert.equal(log("discover_popular").length, 1);
});

test("typing searches as before; clearing the box brings the list back without asking again", async () => {
  await reset(); await open();
  S.dc.q = "coder"; UI.acts.dcSearch(); await quiet();
  let p = page();
  assert.doesNotMatch(p, /Popular on Hugging Face/);
  assert.deepEqual(log("discover_search_hf").map((x) => x[1]), [{ query: "coder" }]);
  assert.deepEqual(log("discover_search_pf").map((x) => x[1]), [{ query: "coder" }]);
  assert.ok(names().every((n) => /Coder/.test(n)));
  S.dc.q = ""; UI.acts.dcType(""); p = await open();
  assert.match(p, /Popular on Hugging Face/);
  assert.ok(names().includes("FLUX.2-klein-4B-GGUF"));
  assert.equal(log("discover_popular").length, 1, "the list kept for the run");
  // One letter is nothing to search for: the list stays.
  S.dc.q = "q"; UI.acts.dcType("q"); assert.match(page(), /Popular on Hugging Face/);
});

test("kept for an hour: opened after that, it is asked for again", async () => {
  await reset(); await open();
  const now = Date.now, later = now() + dc.POPULAR_FOR + 1000;
  try {
    Date.now = () => now() + dc.POPULAR_FOR - 5000; await open();
    assert.equal(log("discover_popular").length, 1, "within the hour");
    Date.now = () => later; await open();
    assert.equal(log("discover_popular").length, 2, "after it");
  } finally { Date.now = now; }
});

test("never at app start, never while another tab of Models shows, never in a private deployment", async () => {
  assert.equal(atStart, 0, "the app's start-up asks nothing");
  await reset();
  for (const t of ["explore", "wanted", "value"]) { S.modelTab = t; page(); }
  S.screen = "home"; plain(str(UI.screens.home())); await wait(10);
  assert.deepEqual(log("discover_popular"), []);
  await reset(); mk.saved = { ...(await call("get_state")).settings, public_network: false }; await live.refreshState();
  const p = await open();
  assert.deepEqual(mk.dcLog, []);
  assert.match(p, /Not in a private deployment/);
  mk.saved = undefined; await live.refreshState();
});

test("Hugging Face switched off: nothing is asked; the old empty state, reworded; on again asks once", async () => {
  await reset();
  await UI.acts.dcSource("hf"); mk.dcLog = [];
  let p = await open();
  assert.deepEqual(log("discover_popular"), []);
  assert.doesNotMatch(p, /Popular on Hugging Face/);
  assert.match(p, /<b>Search for a model<\/b><p>Try a name such as llama, gemma or qwen\. <button class="lnk setmore" id="mb-discover-search-empty"[\s\S]*?<div class="setfull" id="more-discover-search-empty" hidden>Nothing is sent until you type\. Popular models show here when Hugging Face is on\.<\/div>/);
  await UI.acts.dcSource("hf"); p = await open();
  assert.equal(log("discover_popular").length, 1);
  assert.match(p, /Popular on Hugging Face/);
  // Both off: as before.
  await UI.acts.dcSource("hf"); await UI.acts.dcSource("pf"); mk.dcLog = [];
  assert.match(await open(), /<b>Nothing to search<\/b>/); assert.deepEqual(mk.dcLog, []);
  await UI.acts.dcSource("hf"); await UI.acts.dcSource("pf");
});

test("a list that didn't load says so, with Try again; it isn't asked again by itself", async () => {
  for (const [state, words] of [["unreachable", "Couldn't reach Hugging Face."], ["busy", "Hugging Face asked this app to slow down. Try again in a few minutes."], ["bad_answer", "Hugging Face sent an answer this app couldn't read."]]) {
    await reset(); mk.dcPopular = state;
    let p = await open(); page(); await quiet();
    assert.match(p, new RegExp(`<b>Popular models didn't load</b><p>${words.replace(/[.()]/g, "\\$&")} You can still search\\.</p><button class="btn sm out" data-act="dcPopular">Try again</button>`), state);
    assert.equal(log("discover_popular").length, 1, "not asked again on every draw");
    delete mk.dcPopular; UI.acts.dcPopular(); p = await open();
    assert.equal(log("discover_popular").length, 2);
    assert.match(p, /Qwen2\.5-1\.5B-Instruct-GGUF/);
  }
  // A request that fails outright reads as unreachable.
  await reset(); mk.dcPopular = "unreachable"; await open();
  assert.match(page(), /Couldn't reach Hugging Face\./);
});

test("an answer that arrives after the list was dropped (Hugging Face switched off meanwhile) changes nothing", async () => {
  await reset(); mk.dcDelay = 30;
  page(); await wait(5);
  await UI.acts.dcSource("hf"); mk.dcDelay = 0; await wait(60);
  assert.doesNotMatch(page(), /Qwen2\.5-1\.5B-Instruct-GGUF/);
  await UI.acts.dcSource("hf");
});

test("names from the answer are checked before use; markup in them is never markup", async () => {
  await reset(); mk.dcPopMany = 2; mk.dcHostile = true;
  try {
    await open();
    assert.ok(names().includes("p0-GGUF") && names().includes("p1-GGUF"));
    assert.ok(!names().some((n) => /img|evil/.test(n)), "a name that isn't a repository's is left out");
    assert.doesNotMatch(page(), /<img src=x>|<b>boom<\/b>/);
    assert.match(page(), /&lt;b&gt;boom&lt;\/b&gt;/, "a licence is text");
  } finally { delete mk.dcHostile; }
});

test("Settings › Privacy: finding models on Hugging Face says that opening the tab asks for the popular list", async () => {
  S.settingsOpen = true; S.prefTab = "privacy"; str(UI.settingsSheet()); await wait(10);
  const p = plain(str(UI.settingsSheet())).replace(/&rsaquo;/g, "›");
  assert.match(p, /Finding models on Hugging Face<\/b><\/td><td class="mono sm">huggingface\.co<\/td><td class="sm sub"><span class="setline">Opening Discover asks for popular models; a search sends your words\. <button/);
  assert.match(p, /<div class="setfull" id="[^"]+" hidden>When you open Models › Discover with nothing typed: a request for Hugging Face's most downloaded models, with no search words, and then the names of those models, to read their sizes; it sees your IP address\. When you search there: your search words/);
  S.settingsOpen = false;
});
