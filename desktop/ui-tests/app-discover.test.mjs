// Models › Discover (16 Dec 2026), built from docs/plans-2026-12-11/discover-contract.md, the
// tab's name and place, searching (one request a source, only when the person searches, late answers
// dropped), the columns, Check, the dialog, the torrent app, the file check, adding to Ollama, sharing
// only through the Share dialog, the private deployment and the privacy rows. Against the preview's
// stand-in backend, which contacts nobody. Run with `node --test desktop/ui-tests/app-discover.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
const shell = await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const dc = await import("../ui/app/s-discover.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
live.boot.system = await call("system_info");
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF", MODEL = `hf.co/${REPO}:Q4_K_M`;

const copied = [], opened = [];
navigator.clipboard.writeText = async (t) => { copied.push(t); };
globalThis.window.open = (u) => { opened.push(u); };

async function reset() {
  for (const k of ["dcChecked", "dcGated", "dcHfModel", "dcVision", "dcCancelLate", "dcSetupMs", "dcHf", "dcPf", "dcFiles", "dcCheck", "dcMagnet", "dcFile", "dcAdd", "discoverTool", "dcHold", "dcSetup", "dcDownload", "dcDownloads", "dcHostile", "dcMany", "extraOllama", "runningEngines"]) delete mk[k];
  mk.dcDelay = 0; mk.dcLog = []; mk.saved = undefined; mk.provider = false;
  mk.sharePolicy = { version: 3, mode: "list", models: [], default_scope: "private" };
  dc.forgetDiscover(); S.modal = null; S.toasts = []; S.sf = null; S.screen = "models"; S.modelTab = "discover";
  copied.length = 0; opened.length = 0;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy();
}
const page = () => plain(str(UI.screens.models()));
const log = (c) => mk.dcLog.filter((x) => !c || x[0] === c);
async function quiet() { for (let i = 0; i < 400 && !dc.discoverQuiet(); i++) await wait(2); await wait(5); }
async function search(q = "qwen2.5") { S.dc.q = q; UI.acts.dcSearch(); await quiet(); }
const sheet = () => { const o = UI.modals.discover(S.modal.arg); return plain(str(html`${o.t}|${o.b}|${o.f}`)); };
async function openModel(repo = REPO) { UI.acts.dcOpen(repo); await wait(15); return sheet(); }
/** One row of the table, by its repository's name. */
const row = (name) => page().split("<tr>").find((r) => r.includes(`<span class="mname">${name}</span>`)) || "";
const names = () => [...page().matchAll(/<tr><td>(?:(?!<\/td>).)*?<span class="mname">([^<]*)/g)].map((m) => m[1]);

// ── 1. the tab ──
test("Models has Shared now, then Discover, in the tab row and in the sidebar; nothing is called Explore", async () => {
  await reset();
  assert.match(page(), /data-arg="modelTab=explore">Shared now <span class="pill"[^>]*>\d+<\/span><\/button><button role="tab" aria-selected="true" data-act="set" data-arg="modelTab=discover">Discover<\/button><button role="tab" aria-selected="false" data-act="set" data-arg="modelTab=wanted">Top and wanted/);
  assert.deepEqual(shell.sideItems("models").map((i) => [i.label, i.cur, i.planned]), [["Shared now", false, false], ["Discover", true, false], ["Top and wanted", false, true], ["Value for money", false, true]]);
  S.modelTab = "explore";
  assert.doesNotMatch(page(), /Explore/);
  assert.doesNotMatch(plain(str(UI.pops.picker ? UI.pops.picker() : "")), /Explore/);
});
test("a kept tab from before the new name still opens the first tab", async () => {
  await reset();
  for (const kept of ["explore", "", "something-old"]) { S.modelTab = kept; assert.match(page(), /Every model people are sharing right now/); assert.doesNotMatch(page(), /id="dcq"/); }
  UI.acts.go("models|modelTab=explore");
  assert.equal(shell.sideItems("models").find((i) => i.cur).label, "Shared now");
});

// ── 2. searching ──
// Changed 18 Dec 2026 (brief discover-create-settings §1): opening the tab asks Hugging Face once for
// its popular models; drawing it again asks nothing more (the popular list's own tests:
// app-discover-popular-1218.test.mjs).
test("opening the tab asks Hugging Face once for its popular models; drawing it again sends nothing more", async () => {
  await reset();
  const p = page(); page(); await wait(20); page(); await wait(5);
  assert.deepEqual(mk.dcLog[0], ["discover_popular", {}]);
  assert.deepEqual([...new Set(mk.dcLog.map((x) => x[0]))].sort(), ["discover_files", "discover_popular"], "the list, then its models' sizes, to Hugging Face only");
  assert.match(p, /<b>Loading popular models…<\/b>/);
  assert.match(page(), /<h3>Popular on Hugging Face<\/h3><p class="sm sub">Most downloaded first\. Opening this tab asks huggingface\.co for this list, these models' sizes and, with Model logos on, their makers' logos: it sees your IP address, no search words\.<\/p>/);
  assert.match(p, /Your search words go to huggingface\.co and pirateface\.co\./);
});
test("a search is one request to each source, after the typing pauses; Enter doesn't send it twice", async () => {
  await reset();
  for (const q of ["q", "qw", "qwe", "qwen", "qwen2.5"]) { S.dc.q = q; UI.acts.dcType(q); await wait(5); }
  assert.deepEqual(log("discover_search_hf"), [], "still typing");
  await wait(dc.SEARCH_PAUSE + 30); await quiet();
  assert.deepEqual(log("discover_search_hf").map((x) => x[1]), [{ query: "qwen2.5" }]);
  assert.deepEqual(log("discover_search_pf").map((x) => x[1]), [{ query: "qwen2.5" }]);
  UI.acts.dcSearch(); page(); await quiet();
  assert.equal(log("discover_search_pf").length, 1, "the same words again ask nobody");
  // Too little to search for.
  S.dc.q = "a"; UI.acts.dcSearch(); await wait(5);
  assert.equal(log("discover_search_hf").length, 1);
  // The old results go: the popular list is back (18 Dec 2026), and nothing more was searched.
  assert.match(page(), /<h3>Popular on Hugging Face<\/h3>/, "and the old results go");
  assert.doesNotMatch(page(), /Qwen2\.5-7B-Instruct</, "a search result that isn't popular is gone");
});
test("an answer to older words, or from a source switched off meanwhile, is dropped", async () => {
  await reset(); mk.dcDelay = 40;
  S.dc.q = "coder"; UI.acts.dcSearch(); await wait(10);
  mk.dcDelay = 0; S.dc.q = "mlx"; UI.acts.dcSearch(); await wait(80); await quiet();
  assert.deepEqual(names(), ["Qwen2.5-0.5B-Instruct-4bit"], "the late answer to “coder” changed nothing");
  await reset(); mk.dcDelay = 40;
  S.dc.q = "qwen2.5"; UI.acts.dcSearch(); await wait(5);
  mk.dcDelay = 0; await UI.acts.dcSource("pf"); await wait(60); await quiet();
  assert.doesNotMatch(page(), /dcmag/);
});
test("both switches are kept in the settings; a source that is off isn't asked, its column and rows go", async () => {
  await reset(); await search();
  await UI.acts.dcSource("pf"); await quiet();
  assert.equal(mk.saved.discover_pf, false);
  let p = page();
  assert.match(p, /id="dc-pf" aria-checked="false"/);
  assert.doesNotMatch(p, /<th title="The number is how many people/);
  assert.match(p, /Your search words go to huggingface\.co\./);
  mk.dcLog = []; await search("coder");
  assert.equal(log("discover_search_pf").length, 0);
  assert.equal(log("discover_search_hf").length, 1);
  // On again: only it is asked, for the words there now.
  mk.dcLog = []; await UI.acts.dcSource("pf"); await quiet();
  assert.deepEqual(mk.dcLog.filter((x) => /search/.test(x[0])), [["discover_search_pf", { query: "coder" }]]);
  // Hugging Face off: Pirate Face's own rows, nothing asked of Hugging Face for their sizes.
  await reset(); await UI.acts.dcSource("hf"); mk.dcLog = []; await search("qwen2.5");
  assert.deepEqual([...new Set(mk.dcLog.map((x) => x[0]))], ["discover_search_pf"]);
  assert.match(row("Qwen2.5-7B-Instruct"), /<td class="n">15\.2 GB<\/td><td class="n">—<\/td>/);
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /<td class="n">—<\/td><td class="n">—<\/td>/, "its size there is for every version together");
  await UI.acts.dcSource("pf");
  assert.match(page(), /<b>Nothing to search<\/b>/);
  assert.match(page(), /Both sources are off, so nothing is searched\./);
});
test("a failed source is named and the other's results still show", async () => {
  await reset(); mk.dcPf = "unreachable"; await search();
  assert.match(page(), /Couldn't reach Pirate Face\. The results below are from Hugging Face\./);
  assert.equal(names().length, 11);
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), />Check<\/button>/, "not listed as missing: it can be asked about");
  mk.dcPf = undefined; mk.dcLog = []; UI.acts.dcSearch(); await quiet();
  assert.deepEqual(mk.dcLog.map((x) => x[0]), ["discover_search_pf"], "Try again asks only the one that failed");
  assert.doesNotMatch(page(), /Couldn't reach/);
  await reset(); mk.dcHf = "busy"; await search();
  assert.match(page(), /Hugging Face asked this app to slow down\. Try again in a few minutes\. The results below are from Pirate Face\./);
  await reset(); mk.dcHf = "bad_answer"; mk.dcPf = "unreachable"; await search();
  assert.match(page(), /Hugging Face sent an answer this app couldn't read\.</);
  assert.match(page(), /<b>The search didn't work<\/b>/);
});

// ── 3. columns, filters, sorts ──
test("the columns: fit, format, size of what would be downloaded, downloads, people sharing", async () => {
  await reset(); await search();
  const r = row("Qwen2.5-1.5B-Instruct-GGUF");
  assert.match(r, /<span class="org">Qwen · Apache 2\.0<\/span><\/div><\/div><\/td><td><span class="pill ok"[^>]*>Runs well<\/span><\/td><td>GGUF<span class="dcengs" role="img" aria-label="Runs on Ollama, LM Studio or llama\.cpp">.*?<\/span><\/span><\/td><td class="n">1\.1 GB<\/td><td class="n">1\.2M<\/td><td><button class="dcmag" data-act="dcOpen" data-arg="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF" title="On Pirate Face\. 4 people sharing it\."/);
  assert.match(row("Qwen2.5-7B-Instruct"), /Too large<\/span><\/td><td>Safetensors<span class="dcengs" role="img" aria-label="Runs on vLLM or SGLang">.*?<\/span><\/span><\/td><td class="n">15\.2 GB/);
  assert.match(row("Qwen2.5-0.5B-Instruct-4bit"), /<td>MLX<span class="dcengs" role="img" aria-label="Runs on LM Studio or Exo">.*?<\/span><\/span><\/td><td class="n">290 MB/);
  assert.match(row("Qwen2.5-3B-Instruct-GGUF"), /Qwen · Custom licence/);
  assert.match(page(), />11 models<\/span>/);
});
test("sizes: a few at a time, kept, at most forty a search; unknown is a dash", async () => {
  await reset(); mk.dcDelay = 10;
  let out = 0;
  S.dc.q = "qwen2.5"; UI.acts.dcSearch();
  const seen = () => { out = log("discover_files").length; };
  await wait(15); seen();
  assert.equal(out, 3, "three at once");
  await quiet();
  assert.equal(log("discover_files").length, 11);
  mk.dcLog = []; mk.dcDelay = 0; await search("coder"); await search("qwen2.5");
  assert.equal(log("discover_files").length, 0, "known already");
  await reset(); mk.dcMany = 60; await search();
  assert.equal(names().length, 71); assert.equal(log("discover_files").length, 40, "forty of them");
  // Asked to slow down: no more asks, and dashes.
  await reset(); mk.dcFiles = "busy"; await search();
  assert.ok(log("discover_files").length <= dc.SIZE_AT_ONCE, String(log("discover_files").length));
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /<span class="dim">—<\/span><\/td><td>GGUF<span class="dcengs" role="img" aria-label="Runs on Ollama, LM Studio or llama\.cpp">.*?<\/span><\/span><\/td><td class="n">—<\/td>/);
});
test("filters and sorts", async () => {
  await reset(); await search();
  const all = names();
  assert.deepEqual(all.slice(0, 4), ["Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-Coder-7B-Instruct-GGUF", "Qwen2.5-3B-Instruct-GGUF"], "best: runs well, GGUF, most downloaded");
  S.dc.fits = true; assert.ok(!names().includes("Qwen2.5-7B-Instruct") && names().includes("Qwen2.5-3B-Instruct"), "a tight fit stays");
  S.dc.fits = false; S.dc.eng = ["ollama"]; assert.deepEqual(names().filter((n) => !/GGUF/.test(n)), []);
  S.dc.eng = []; S.dc.sort = "downloads"; assert.equal(names()[0], "Qwen2.5-7B-Instruct");
  S.dc.sort = "seeders"; assert.equal(names()[0], "Qwen2.5-1.5B-Instruct");
  S.dc.sort = "size"; assert.equal(names()[0], "Qwen2.5-0.5B-Instruct-4bit");
  assert.equal(names().length, all.length);
});
test("names from a service are text, and one that isn't a repository is dropped", async () => {
  await reset(); mk.dcHostile = true; await search();
  const raw = str(UI.screens.models());
  assert.doesNotMatch(raw, /<img|<b>boom|evil/);
  assert.match(raw, /a · &lt;b&gt;boom&lt;\/b&gt;/);
  for (const bad of ["<img src=x>/evil", "../../x", "a b/c", "a/b?x", "javascript:alert(1)"]) { UI.acts.dcHf(bad); assert.equal(UI.acts.dcOpen(bad), false); await UI.acts.dcCheck(bad); }
  await wait(5);
  assert.deepEqual([opened, log("discover_check"), log("discover_model"), S.modal], [[], [], [], null]);
  UI.acts.dcHf(REPO); await wait(5);
  assert.deepEqual(opened, [`https://huggingface.co/${REPO}`]);
});

// ── Check ──
test("Check asks about that one model; only “not listed” says Not on Pirate Face", async () => {
  await reset(); await search(); mk.dcLog = [];
  const gone = "Qwen2.5-3B-Instruct-GGUF", there = "Qwen2.5-0.5B-Instruct-GGUF", down = "Qwen2.5-Coder-7B-Instruct-GGUF";
  mk.dcCheck = { ["Qwen/" + down]: "unreachable" };
  mk.dcDelay = 20; const p = UI.acts.dcCheck("Qwen/" + gone);
  assert.match(row(gone), /Checking…/);
  UI.acts.dcCheck("Qwen/" + gone);
  await p; mk.dcDelay = 0;
  assert.equal(log("discover_check").length, 1, "one request a click");
  assert.match(row(gone), /<span class="sm dim">Not on Pirate Face<\/span>/);
  await UI.acts.dcCheck("Qwen/" + there);
  assert.match(row(there), /title="On Pirate Face\. 1 person sharing it\."/);
  await UI.acts.dcCheck("Qwen/" + down);
  assert.match(row(down), /Couldn't ask<\/span> <button class="btn sm out" data-act="dcCheck"/);
  assert.doesNotMatch(row(down), /Not on Pirate Face/);
});

// ── 4. the dialog ──
test("the dialog: versions, facts, notes; no Download button while this version can't download", async () => {
  await reset(); await search(); mk.dcLog = [];
  let s = await openModel();
  assert.equal(log("discover_model").length, 1);
  assert.match(s, /Download with Pirate Face\|/);
  assert.match(s, /aria-checked="true" data-act="dcVer" data-arg="Q4_K_M"[^>]*><i><\/i><span class="mono">Q4_K_M<\/span><span class="sub">1\.1 GB<\/span><span class="sm sub">Good balance<\/span>/);
  assert.match(s, /<b>1\.1 GB<\/b><span>to download<\/span><\/div><div><b>4<\/b><span>people sharing it<\/span><\/div><div><b>Runs well<\/b><span>on this device/);
  assert.match(s, /If you open it in your torrent app, pirateface\.co and the people sharing or downloading this model can see your IP address\./);
  assert.doesNotMatch(s, /dcDownload|dcShareFlip/, "no button that can't work, nor a switch for it");
  assert.match(s, /<button class="btn brand" data-act="dcTorrent"[^>]*>[\s\S]*Open in your torrent app<\/button><button class="btn gh" data-act="dcMagnet"/);
  // A version Pirate Face doesn't have.
  UI.acts.dcVer("Q8_0"); s = sheet();
  // About Hugging Face only (live test 18 Dec 2026): no count of people, no torrent buttons.
  assert.doesNotMatch(s, /<b>None<\/b>|sharing this version|data-act="dcTorrent"|data-act="dcMagnet"/);
  assert.match(s, /Pirate Face doesn't have this version\. You can download it from its Hugging Face page\./);
  assert.match(s, /<button class="btn brand" data-act="dcHf" data-arg="Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF"[^>]*>/);
  // Too large for this computer.
  s = await openModel("Qwen/Qwen2.5-7B-Instruct");
  assert.match(s, /This device has 8 GB of memory, which isn't enough to run this version\./);
  assert.doesNotMatch(s, /dcvers/, "one version: no list");
});
test("the dialog says what it couldn't read, and a licence to accept first", async () => {
  await reset(); await search(); mk.dcPf = "unreachable";
  let s = await openModel();
  assert.match(s, /Couldn't reach Pirate Face\./); assert.match(s, /<b>—<\/b><span>couldn't ask Pirate Face/); assert.doesNotMatch(s, /data-act="dcTorrent"/);
  await reset(); await search(); mk.dcMagnet = "terms";
  s = await openModel();
  assert.match(s, /Its licence, Gemma Terms of Use, must be accepted on Pirate Face before Pirate Face gives out the download\.[\s\S]*data-act="pfOpen"/);
  assert.match(s, /data-act="dcTorrent"[^>]* disabled/);
});

// ── 5. the torrent app ──
test("Open in your torrent app names a repository and version, never a link, then says what to do next", async () => {
  await reset(); await search(); await openModel(); mk.dcLog = [];
  await UI.acts.dcTorrent();
  assert.deepEqual(mk.dcLog, [["discover_open_magnet", { repo: REPO, version: "Q4_K_M" }]]);
  assert.deepEqual(opened, [], "not through the web opener");
  const s = sheet();
  assert.match(s, /Finish in your torrent app\|/); assert.match(s, /OpenHydra can't see its progress/); assert.match(s, /Choose file…/);
  await UI.acts.dcMagnet();
  assert.equal(copied.length, 1); assert.match(copied[0], /^magnet:\?xt=urn:btih:/);
});
test("no torrent app: said, with Copy; another failure isn't called that", async () => {
  await reset(); await search(); await openModel(); mk.dcMagnet = "no_app";
  await UI.acts.dcTorrent();
  let s = sheet();
  assert.match(s, /<b>No torrent app<\/b><br>No app on this device opens torrent links\.[\s\S]*data-act="dcMagnet"[^>]*>Copy magnet link/);
  assert.doesNotMatch(s, /Sent to your torrent app/);
  mk.dcMagnet = "failed"; await UI.acts.dcTorrent(); s = sheet();
  assert.match(s, /Couldn't reach Pirate Face\. Try again later\./); assert.doesNotMatch(s, /No torrent app/);
});

// ── 6. the file ──
test("a file that isn't the published one is refused: no way on", async () => {
  await reset(); await search(); await openModel(); await UI.acts.dcTorrent(); mk.dcFile = "mismatch";
  const p = UI.acts.dcPick(); await wait(2);
  assert.match(sheet(), /data-act="dcPick"[^>]* disabled/);
  await p;
  const s = sheet();
  assert.match(s, /<b>Not accepted<\/b><br>This isn't the file Hugging Face publishes[\s\S]*Nothing was moved or deleted\./);
  assert.doesNotMatch(s, /dcAdd|Use it anyway|Continue/);
  assert.equal(S.dd.step, "sent");
  mk.dcFile = "incomplete"; await UI.acts.dcPick(); assert.match(sheet(), /<b>Not finished yet<\/b>/);
  mk.dcFile = "cancelled"; await UI.acts.dcPick(); assert.doesNotMatch(sheet(), /note bad/, "no file chosen: nothing said");
});
test("reading the file shows its progress and can be cancelled", async () => {
  await reset(); await search(); await openModel(); mk.dcDelay = 5;
  const p = UI.acts.dcPick(); await wait(160);
  assert.match(sheet(), /Checking the file… \d+%[\s\S]*data-act="dcCancel"[^>]*>Cancel/);
  await UI.acts.dcCancel(); await p;
  assert.deepEqual(log("discover_cancel").map((x) => x[1]), [{ repo: REPO, version: "Q4_K_M" }]);
  assert.equal(S.dd.step, "ask"); assert.doesNotMatch(sheet(), /Checking the file/);
});

// ── 7. Ollama, and sharing only when asked ──
test("a checked GGUF file can be added to Ollama, and nothing is shared by it", async () => {
  await reset(); await search(); await openModel(); await UI.acts.dcPick();
  let s = sheet();
  assert.match(s, /Ready to use\|/); assert.match(s, /<b>Checked<\/b><br>The file you chose matches the fingerprint Hugging Face publishes\./);
  assert.match(s, /data-act="dcAdd"[^>]*>Add<\/button>/); assert.match(s, /data-act="dcShare"[^>]* disabled/);
  mk.callLog = [];
  await UI.acts.dcAdd(); s = sheet();
  assert.match(s, /<b>In Ollama<\/b><small>To chat with it here, start sharing\./);
  const ran = mk.callLog.map((c) => c[0]);
  for (const c of ["save_share_policy", "start_provider", "confirm_sharing", "set_model_source"]) assert.ok(!ran.includes(c), c);
  assert.equal(S.modal.name, "discover", "and no dialog opened by itself");
  assert.deepEqual(mk.sharePolicy.models, []);
  // Share… opens the ordinary Share dialog for this model, asking who; still nothing is saved.
  await UI.acts.dcShare();
  assert.equal(S.modal.name, "shareflow");
  assert.deepEqual(S.sf.only, [MODEL]); assert.equal(S.sf.reach, "", "no choice made for the person");
  assert.match(plain(str(UI.modals.shareflow().f)), /data-arg="4" disabled/);
  assert.ok(!mk.callLog.some((c) => c[0] === "save_share_policy"));
});
test("with Share everything on, the new model stays on this computer and the Share dialog preselects nobody", async () => {
  await reset(); mk.extraOllama = [MODEL]; mk.sharingConfirmed = true;
  // What the backend leaves (main.rs keep_new_model_here).
  mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 5, scopes: { [MODEL]: "device" } };
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy();
  await UI.acts.shareAdd(MODEL);
  assert.equal(S.sf.reach, "");
  mk.sharingConfirmed = undefined;
});
test("why it wasn't added is said, and Add can be pressed again", async () => {
  for (const [st, rx] of [["name_taken", /Ollama already has a model named hf\.co\/Qwen\/Qwen2\.5-1\.5B-Instruct-GGUF:Q4_K_M with a different file\. Nothing was changed\./], ["no_room", /needs 2\.2 GB free/], ["not_answering", /Ollama isn't answering on this device[\s\S]*See engines/]]) {
    await reset(); await search(); await openModel(); await UI.acts.dcPick(); mk.dcAdd = st; await UI.acts.dcAdd();
    assert.match(sheet(), rx); assert.match(sheet(), /data-act="dcAdd"[^>]*>Add</); assert.match(sheet(), /data-act="dcShare"[^>]* disabled/);
  }
});
test("opened again, a checked model is where it was left, with a way to its other versions", async () => {
  await reset(); await search(); await openModel(); await UI.acts.dcPick(); S.modal = null;
  let s = await openModel();
  assert.match(s, /Ready to use\|[\s\S]*data-act="dcAdd"[^>]*>Add<[\s\S]*data-act="dcBack"[^>]*>Other versions/);
  UI.acts.dcBack(); assert.match(sheet(), /class="dcvers"/);
});
test("other formats point to the engines", async () => {
  await reset(); await search(); await openModel("mlx-community/Qwen2.5-0.5B-Instruct-4bit"); await UI.acts.dcPick();
  assert.match(sheet(), /<b>Load it in an engine<\/b><small>Ollama is running, but this is an MLX model\. See which engines run it\.<\/small><\/div><button class="btn sm out" data-act="go" data-arg="engines">See engines/);
  assert.doesNotMatch(sheet(), /dcAdd/);
});

// ── 8. privacy ──
test("a private deployment: the tab says why, and nothing at all is sent", async () => {
  await reset(); S.dc.q = "qwen2.5"; mk.saved = { public_network: false }; await live.refreshState();
  assert.match(page(), /<b>Not in a private deployment<\/b><p>Discover searches Hugging Face and Pirate Face\. <button class="lnk setmore" id="mb-discover-private"[\s\S]*?<div class="setfull" id="more-discover-private" hidden>It is off in a private deployment: nothing is searched, and nothing is sent to either from here\./);
  assert.doesNotMatch(page(), /id="dcq"/);
  UI.acts.dcSearch(); UI.acts.dcType("qwen2.5"); await UI.acts.dcCheck(REPO); UI.acts.dcOpen(REPO); await wait(dc.SEARCH_PAUSE + 30);
  assert.deepEqual(mk.dcLog, []); assert.equal(S.modal, null);
});
test("Settings › Privacy lists both searches with the same switches", async () => {
  await reset(); S.settingsOpen = true; S.prefTab = "privacy";
  let p = plain(str(UI.settingsSheet()));
  assert.match(p, /Finding models on Hugging Face<\/b><\/td><td class="mono sm">huggingface\.co<\/td>[\s\S]*?aria-checked="true" data-act="prefToggle" data-arg="discover_hf"/);
  assert.match(p, /Finding models on Pirate Face<\/b><\/td><td class="mono sm">pirateface\.co<\/td>[\s\S]*?aria-checked="true" data-act="prefToggle" data-arg="discover_pf"/);
  await UI.acts.prefToggle("discover_pf"); await live.refreshState();
  assert.equal(mk.saved.discover_pf, false);
  S.settingsOpen = false; assert.match(page(), /id="dc-pf" aria-checked="false"/);
  mk.saved = { public_network: false }; await live.refreshState(); S.settingsOpen = true;
  p = plain(str(UI.settingsSheet()));
  assert.match(p, /Finding models on Pirate Face<\/b><\/td><td class="mono sm">pirateface\.co<\/td><td class="sm sub">Never in a private deployment\.<\/td><td class="act"><button class="sw" role="switch" aria-checked="false"[^>]*disabled/);
  S.settingsOpen = false;
});

// ── 9. stage 2: downloading in the app, with Pirate Face's own tool ──
const MLX = "mlx-community/Qwen2.5-0.5B-Instruct-4bit";   // a torrent of several files: the tool uses its swarm
const emit = (repo, version, total = 1000) => (o) => mk.dcEmit({ repo, version, total, done: null, speed: null, eta: null, via: "", from_swarm: 0, from_hf: 0, had: 0, hf_why: null, why: "", ...o });

test("with an in-app download: Share pieces starts on and is remembered; setup, progress, done", async () => {
  await reset(); mk.discoverTool = "needs_setup"; mk.dcHold = true; await search();
  let s = await openModel(MLX);
  assert.match(s, /<b>Share pieces while it downloads<\/b><small>Helps others get the model\. Uses your upload\.<\/small><\/div><button class="sw" role="switch" aria-checked="true" data-act="dcShareFlip"/, "on by default");
  assert.match(s, /<button class="btn brand" data-act="dcDownload"[^>]*>[\s\S]*Download<\/button><button class="btn out" data-act="dcTorrent"/);
  assert.doesNotMatch(s, /currently gets/, "its swarm is used: no notice");
  await UI.acts.dcShareFlip();
  assert.equal(mk.saved.discover_share, false); s = sheet();
  assert.match(s, /<small>Off: it would come from Hugging Face\. Pirate Face's tool can't use the swarm without sending\.<\/small><\/div><button class="sw" role="switch" aria-checked="false" data-act="dcShareFlip"/);
  assert.match(s, /If you open it in your torrent app, pirateface\.co and the people sharing or downloading this model can see your IP address\./);
  await UI.acts.dcDownload(); s = sheet();
  assert.match(s, /One-time setup\|/);
  assert.match(s, /It downloads about 50 MB and keeps about 120 MB on this device, in OpenHydra's own folder\./);
  assert.equal(log("discover_setup").length, 0, "nothing is fetched before the click");
  await UI.acts.dcSetup();
  assert.deepEqual(log("discover_download").map((x) => x[1]), [{ repo: MLX, version: "all", share: false }]);
  const ev = emit(MLX, "all");
  assert.match(sheet(), /<b>Waiting its turn<\/b>/);
  ev({ state: "finding", done: 0, via: "swarm" }); s = sheet();
  assert.match(s, /Looking for people sharing it…/);
  ev({ state: "running", done: 500, via: "swarm", speed: 9400000, eta: 100 }); s = sheet();
  assert.match(s, /9\.4 MB\/s, about 2 min left/); assert.match(s, />50%<\/b>/); assert.match(s, /aria-valuenow="50"/);
  assert.match(s, /Coming through the Pirate Face swarm: from people sharing it, and from Hugging Face behind it\./);
  assert.doesNotMatch(s, /From people sharing it: |From Hugging Face: /, "no split is made up");
  S.modal = null; assert.match(row("Qwen2.5-0.5B-Instruct-4bit"), /50%<\/button>/);
  UI.acts.dcOpen(MLX); await wait(10); assert.match(sheet(), /Downloading\|/);
  ev({ state: "checking", done: 900 }); assert.match(sheet(), /Checking the file…<\/b>/);
  ev({ state: "done", done: 1000, from_swarm: 9 }); s = sheet();
  assert.match(s, /Ready to use\|/);
  assert.match(s, /Came through the Pirate Face swarm\. They are kept in this device's Hugging Face cache\. <button class="lnk setmore" id="mb-discover-done-from"[\s\S]*?<div class="setfull" id="more-discover-done-from" hidden>The swarm is people sharing the model, with Hugging Face behind them; the tool doesn't say how much came from each\./);
  S.modal = null; assert.match(row("Qwen2.5-0.5B-Instruct-4bit"), /Downloaded<\/button>/);
});
test("a version the tool gets from Hugging Face: said before the download and after it", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search();
  let s = await openModel();
  assert.match(s, /Pirate Face's tool currently gets single files like this one from Hugging Face, so Pirate Face isn't asked\. Your torrent app uses the swarm\./);
  // 18 Dec 2026: the tool doesn't join a swarm it wouldn't use, so the switch would change nothing.
  assert.doesNotMatch(s, /dcShareFlip/);
  assert.match(s, /If you open it in your torrent app, pirateface\.co and the people sharing or downloading this model can see your IP address\./);
  assert.doesNotMatch(s, /While it downloads, pirateface\.co/);
  assert.match(s, /<button class="btn brand" data-act="dcDownload"/);
  await UI.acts.dcDownload();
  const ev = emit(REPO, "Q4_K_M");
  ev({ state: "running", done: 0, via: "hf" }); s = sheet();
  assert.match(s, /<b>0 MB of 1 KB<\/b><small>Starting…/); assert.match(s, /<p class="sm sub">Coming from Hugging Face\.<\/p>/); assert.doesNotMatch(s, /Looking for people|swarm/);
  // How much has arrived can't be read: no number, no bar.
  ev({ state: "running", via: "hf" }); s = sheet();
  assert.match(s, /<b>Downloading…<\/b><small>How much has arrived isn't known until it finishes\./); assert.doesNotMatch(s, /%|progressbar/);
  S.modal = null; assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /Downloading<\/button>/);
  UI.acts.dcOpen(REPO); await wait(10);
  ev({ state: "done", done: 1000, from_hf: 1, hf_why: "not_in_torrent" }); s = sheet();
  assert.match(s, /Came from Hugging Face, not from the swarm\. It is kept in this device's Hugging Face cache\./);
  // The same next steps as for a chosen file; nothing is added or shared by itself.
  assert.match(s, /data-act="dcAdd"[^>]*>Add<\/button>/); assert.match(s, /data-act="dcShare"[^>]* disabled/);
  assert.equal(log("discover_add").length, 0);
});
test("where it came from: the swarm stopped, some of each, and here already", async () => {
  const f = (o) => dc.cameFrom({ from_swarm: 0, from_hf: 0, had: 0, hf_why: null, ...o });
  assert.equal(f({ from_hf: 2, hf_why: "stalled" }), "Came from Hugging Face, not from the swarm. The swarm stopped sending. They are kept in this device's Hugging Face cache.");
  assert.match(f({ from_hf: 1, hf_why: "no_answer" }), /Pirate Face or its swarm didn't answer\./);
  assert.match(f({ from_swarm: 7, from_hf: 2, hf_why: "stalled" }), /^7 files came through the Pirate Face swarm and 2 from Hugging Face\. The swarm stopped sending\. The swarm is people/);
  assert.match(f({ from_swarm: 1, from_hf: 1 }), /^1 file came through/);
  assert.equal(f({ had: 1 }), "The file was on this device already, in the Hugging Face cache. Nothing was downloaded.");
  for (const o of [{ from_swarm: 3 }, { from_swarm: 1, from_hf: 1 }]) assert.doesNotMatch(f(o), /from people\b/, "never all from people");
});
test("a version Pirate Face doesn't have, or that it couldn't be asked about, comes from Hugging Face, and says so", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search(); await openModel();
  UI.acts.dcVer("Q8_0"); let s = sheet();
  assert.match(s, /Pirate Face doesn't have this version, so it would come from Hugging Face\./);
  assert.match(s, /<button class="btn brand" data-act="dcDownload"[^>]*>/); assert.doesNotMatch(s, /data-act="dcTorrent"|data-act="dcMagnet"/);
  assert.doesNotMatch(s, /IP address|dcShareFlip|data-act="dcHf"/, "no swarm is joined");
  mk.dcPf = "unreachable"; dc.forgetDiscover(); await search(); s = await openModel();
  assert.match(s, /Pirate Face couldn't be asked about this version, so it would come from Hugging Face\./); assert.doesNotMatch(s, /IP address/);
  await reset(); mk.discoverTool = "ready"; mk.saved = { discover_pf: false }; await live.refreshState(); await search(); s = await openModel();
  // Pirate Face switched off: about Hugging Face only (owner, 18 Dec 2026).
  assert.match(s, /It downloads from Hugging Face\./);
  assert.match(s, /^<span class="dcmag0">[\s\S]*<\/span>Download\|/);
  assert.doesNotMatch(s, /Pirate Face|torrent|magnet|dcShareFlip|sharing it|IP address/i);
  await reset(); mk.discoverTool = "ready"; mk.dcMagnet = "terms"; await search(); s = await openModel();
  assert.match(s, /must be accepted on Pirate Face before Pirate Face gives out the download\. Downloading it here would get it from Hugging Face\./); assert.doesNotMatch(s, /IP address|dcShareFlip/);
});
test("a set-up that fails says why and can be tried again", async () => {
  await reset(); mk.discoverTool = "needs_setup"; mk.dcHold = true; mk.dcSetup = "The download didn't go through. Check the internet connection, then try again."; await search(); await openModel(MLX);
  await UI.acts.dcDownload(); await UI.acts.dcSetup();
  let s = sheet();
  assert.match(s, /One-time setup\|[\s\S]*The download didn't go through\.[\s\S]*data-act="dcSetup"[^>]*>Set it up/);
  assert.equal(log("discover_download").length, 0);
  mk.dcSetup = undefined; await UI.acts.dcSetup();
  assert.equal(log("discover_download").length, 1); assert.match(sheet(), /Downloading\|/);
});
test("cancelling a download; a late event doesn't bring it back; a failure says why and can be tried again", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search(); await openModel();
  await UI.acts.dcDownload();
  const ev = emit(REPO, "Q4_K_M");
  ev({ state: "failed", why: "This device's disk is full." }); assert.match(sheet(), /The download didn't finish\.<\/b> This device's disk is full\.[\s\S]*data-act="dcDownload"[^>]*>Try again/);
  await UI.acts.dcDownload(); ev({ state: "running", done: 100 });
  await UI.acts.dcCancel(); assert.equal(S.modal, null);
  assert.deepEqual(log("discover_cancel").map((x) => x[1]), [{ repo: REPO, version: "Q4_K_M" }]);
  ev({ state: "running", done: 200 });
  assert.match(row("Qwen2.5-1.5B-Instruct-GGUF"), /4 people sharing it/);
  // Refused before it began (the app is in a private deployment now).
  await openModel(); mk.dcDownload = { state: "failed", why: "Nothing is downloaded in a private deployment." }; await UI.acts.dcDownload();
  assert.match(sheet(), /The download didn't finish\.<\/b> Nothing is downloaded in a private deployment\./);
  // The tool is gone: back to setting it up.
  mk.dcDownload = { state: "needs_setup" }; await UI.acts.dcDownload(); assert.match(sheet(), /One-time setup\|/);
});
test("a page drawn anew shows the downloads of this run; opening the tab still asks nobody", async () => {
  await reset(); mk.discoverTool = "ready"; mk.dcHold = true; await search();
  const e = { repo: REPO, version: "Q4_K_M", state: "running", done: 600, total: 1000, via: "hf" };
  mk.dcDownloads = [e, { repo: "<b>/x", version: "y", state: "running" }, { ...e, repo: MLX, version: "all", state: "failed" }];
  const s = await openModel();
  assert.match(s, /Downloading\|[\s\S]*>60%</);
  S.modal = null; assert.match(row("Qwen2.5-0.5B-Instruct-4bit"), /3 people sharing it/, "one that failed isn't one");
  dc.forgetDiscover(); await search();
  assert.match(await openModel(MLX), /Download with Pirate Face\|/, "nor opened as one");
});
test("Settings › Privacy says what a download contacts", async () => {
  await reset(); S.settingsOpen = true; S.prefTab = "privacy";
  const p = plain(str(UI.settingsSheet()));
  assert.match(p, /Downloading models here<\/b><\/td><td class="mono sm">huggingface\.co, pirateface\.co, the people sharing the model, BitTorrent's public network \(DHT\)<\/td><td class="sm sub"><span class="setline">Only when you press Download\. In the swarm, others see your IP address\. <button[\s\S]*?<div class="setfull" id="[^"]+" hidden>Only when you press Download[\s\S]*?see your IP address[\s\S]*?github\.com and release-assets\.githubusercontent\.com \(GitHub's download host\), releases\.astral\.sh, pypi\.org and files\.pythonhosted\.org/);
  S.settingsOpen = false;
});
