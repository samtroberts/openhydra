// Pirate Face (11 Dec 2026), built from docs/plans-2026-12-11/pirateface-contract.md: Model details'
// "Look it up on Pirate Face" and "Check with Pirate Face", the licence note, "Seed it on Pirate Face",
// "Run it yourself" (network models and cards), the private deployment, hostile strings, and the
// Settings › Privacy row. Against the preview's stand-in backend, which contacts nobody.
// Run with `node --test desktop/ui-tests/app-pirateface.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const weights = await import("../ui/app/weights.js");
const pf = await import("../ui/app/pirateface.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
mk.weightsDelay = 0;
const TOOL = "uvx -p 3.13 --from pirateface@latest pf";

async function details(id) {
  S.screen = "models";
  UI.drawers.model(id); await wait(25);
  UI.drawers.model(id); await wait(10);
  return plain(str(UI.drawers.model(id).b));
}
const section = (d) => { const i = d.indexOf('<dl class="kv wpf">'); return i < 0 ? "" : d.slice(i, d.indexOf("</dd></dl>", i) + 10); };
function reset() {
  mk.pfLog = []; mk.pfDone = {}; mk.pfLookupState = undefined; mk.pfCheckState = undefined; mk.pfHostile = undefined; mk.pfTerms = undefined; mk.pfCheckBase = undefined; mk.pfDelay = 0;
  mk.typedSources = undefined; mk.modelSourceState = undefined; S.pfOpen = {};
  pf.forgetPirateFace(); weights.forgetWeights();
}

test("Model details: the two Pirate Face rows with their buttons; opening asks nobody", async () => {
  reset();
  const d = await details("tinyllama:latest");
  const s = section(d);
  assert.match(s, /<dt>Pirate Face<\/dt><dd><div class="row tight"><span>Not looked up<\/span><button class="btn sm out" data-act="pfLookup" data-arg="ollama\|tinyllama:latest" title="Sends the SHA-256 fingerprints of this model's files to pirateface\.co, which learns that this device has these files\.\s*" ?>Look it up on Pirate Face<\/button>/);
  assert.match(s, /<dt>By Pirate Face's record<\/dt><dd><div class="row tight"><span>Not checked with Pirate Face<\/span><button class="btn sm out" data-act="pfCheck" data-arg="ollama\|tinyllama:latest" title="Reads this device's copy of the file, then sends its fingerprint to pirateface\.co, which learns that this device has this file\.\s*" ?>Check with Pirate Face<\/button>/);
  assert.ok(mk.pfLog.length && mk.pfLog.every((c) => c === "pirateface_status"), "only the status, which asks nobody: " + mk.pfLog.join(","));
  // A model only other computers run: no rows.
  assert.equal(section(await details("qwen2.5:7b")), "");
});

test("Look it up: the repositories, this model's source, seeders and downloaders, a page link, and how many more", async () => {
  reset();
  await details("tinyllama:latest");
  await UI.acts.pfLookup("ollama|tinyllama:latest");
  assert.deepEqual(mk.pfLog.filter((c) => c !== "pirateface_status"), ["pirateface_lookup"]);
  const s = section(await details("tinyllama:latest"));
  assert.match(s, /<span>Listed on Pirate Face<\/span>/);
  assert.match(s, /<div class="xs dim">Pirate Face lists this model's file under 3 repositories\. Looked up 11 Dec 2026\.<\/div>/);
  assert.match(s, /<li><span class="mono sm">Qwen\/Qwen2\.5-0\.5B-Instruct-GGUF<\/span> <span class="xs dim">this model's source · <span title="Seeding: devices that have the whole model and send it to others\.">2 seeding<\/span> · 0 downloading<\/span> <button class="lnk sm" data-act="pfOpen" data-arg="Qwen\/Qwen2\.5-0\.5B-Instruct-GGUF" title="Opens https:\/\/pirateface\.co\/Qwen\/Qwen2\.5-0\.5B-Instruct-GGUF">Open on Pirate Face<\/button><\/li>/);
  assert.match(s, /<li><span class="mono sm">myxcoder\/xcoder<\/span> <button class="lnk sm" data-act="pfOpen"/, "counts not known: none shown");
  assert.match(s, /and 12 more repositories/);
  assert.doesNotMatch(s, /ic-check|data-act="pfCheck"[^>]*>[^<]*<svg/, "no tick");
});

test("Open on Pirate Face opens only pirateface.co pages built from a checked name", async () => {
  const opened = [];
  const real = globalThis.window.open;
  globalThis.window.open = (url) => { opened.push(url); };
  try {
    UI.acts.pfOpen("google/gemma-3-1b-it"); await wait(5);
    for (const bad of ["../../x", "a/b/c", "a b/c", "<b>/x", "a/b?x=1", "javascript:alert(1)", "a--b/c"]) { UI.acts.pfOpen(bad); await wait(1); }
    assert.deepEqual(opened, ["https://pirateface.co/google/gemma-3-1b-it"]);
  } finally { globalThis.window.open = real; }
  assert.equal(pf.pfPage("x/y"), "https://pirateface.co/x/y");
  assert.equal(pf.pfPage("x"), null);
});

test("a licence Pirate Face makes you accept first: said, with a link there, never accepted here", async () => {
  reset(); mk.pfTerms = "Gemma Terms of Use";
  await details("tinyllama:latest");
  await UI.acts.pfLookup("ollama|tinyllama:latest");
  const s = section(await details("tinyllama:latest"));
  assert.match(s, /<div class="xs pfterms"><span class="setline">Its licence, Gemma Terms of Use, must be accepted on Pirate Face before Pirate Face gives out the download\. <button class="lnk setmore" id="mb-pf-terms-[^"]*"[\s\S]*?<div class="setfull" id="more-pf-terms-[^"]*" hidden>Open its page on Pirate Face to read the terms and accept them there\.<\/div><\/div>/);
  assert.doesNotMatch(s, /accept_terms/, "nothing accepts the terms");
});

test("hostile strings from an answer are shown as text, and a repository that isn't one is dropped", async () => {
  reset(); mk.pfHostile = true; mk.pfCheckState = "pf_elsewhere";
  await details("tinyllama:latest");
  await UI.acts.pfLookup("ollama|tinyllama:latest");
  const raw = str(UI.drawers.model("tinyllama:latest").b);
  assert.doesNotMatch(raw, /<script>|<img |<b>evil|onclick="boom/);
  assert.match(raw, /&lt;script&gt;boom\(\)&lt;\/script&gt;/, "the line, as text");
  assert.match(raw, /Its licence, &lt;img src=x onerror=boom\(\)&gt;, must be accepted/, "the licence name, as text");
  assert.doesNotMatch(raw, /evil/, "not a repository: not shown at all");
});

test("Check with Pirate Face: reads first, then its own label; never a tick or 'Matches'", async () => {
  reset(); mk.pfDelay = 400;
  await details("tinyllama:latest");
  await UI.acts.pfCheck("ollama|tinyllama:latest");
  let s = section(plain(str(UI.drawers.model("tinyllama:latest").b)));
  assert.match(s, /<span>Checking this device's copy… 39%<\/span><button class="btn sm out" data-act="pfCheck"[^>]* disabled>/);
  assert.match(s, /<div class="wbar" role="progressbar" aria-valuenow="39"/);
  for (let i = 0; i < 60 && !/Published file, by Pirate Face's record/.test(s); i++) { await wait(20); s = section(await details("tinyllama:latest")); }
  assert.match(s, /<span>Published file, by Pirate Face's record<\/span>/);
  assert.match(s, /this check works even when the publisher's own page is gone or can't be reached/);
  assert.doesNotMatch(s, /Matches the published file/);
  const byRecord = s.slice(s.indexOf("<dt>By Pirate Face's record</dt>"));
  assert.doesNotMatch(byRecord, /<svg|class="wmark/, "no check icon");
  // The ordinary published-file row is unchanged by it.
  assert.deepEqual(mk.pfLog.filter((c) => c !== "pirateface_status"), ["pirateface_check"]);
});

test("no fingerprint yet: says so and points to the published-file check that works them out", async () => {
  reset(); mk.pfLookupState = "no_fingerprint"; mk.weightsState = "not_checked";
  await details("tinyllama:latest");
  await UI.acts.pfLookup("ollama|tinyllama:latest");
  const s = section(await details("tinyllama:latest"));
  assert.match(s, /<span>No fingerprint yet<\/span>[\s\S]*This app hasn't worked out this model's file fingerprints yet, so there is nothing to look up\.<\/div><div class="xs dim">Check now, under Published file, reads the file and works them out\.<\/div>/);
  mk.weightsState = undefined;
});

test("a private deployment: both buttons disabled with one sentence, nothing asked; the seed command stays", async () => {
  reset();
  mk.typedSources = { "llama3.2:1b": { link: "hf:bartowski/SmolLM2-135M-Instruct-GGUF@main", words: "bartowski/SmolLM2-135M-Instruct-GGUF on Hugging Face" } };
  mk.saved = { ...(mk.saved || {}), public_network: false }; await live.refreshState();
  try {
    const d = await details("llama3.2:1b");
    const s = section(d);
    assert.match(s, /data-act="pfLookup"[^>]*title="Pirate Face is never contacted in a private deployment\."[^>]*disabled/);
    assert.match(s, /data-act="pfCheck"[^>]*title="Pirate Face is never contacted in a private deployment\."[^>]*disabled/);
    assert.equal((s.match(/Pirate Face is never contacted in a private deployment\.<\/div>/g) || []).length, 2);
    await UI.acts.pfLookup("ollama|llama3.2:1b"); await UI.acts.pfCheck("ollama|llama3.2:1b");
    assert.ok(!mk.pfLog.includes("pirateface_lookup") && !mk.pfLog.includes("pirateface_check"), "a click does nothing");
    UI.acts.pfToggle("seed|llama3.2:1b");
    assert.match(plain(str(UI.drawers.model("llama3.2:1b").b)), new RegExp(`<code class="code one">${TOOL} seed bartowski/SmolLM2-135M-Instruct-GGUF</code>`));
  } finally { mk.saved.public_network = true; await live.refreshState(); }
});

test("Seed it on Pirate Face: the exact command, what it needs, what to know; none for an Ollama library model", async () => {
  reset();
  let d = await details("tinyllama:latest");
  assert.doesNotMatch(d, /Seed it on Pirate Face/, "ollama:library/tinyllama: not a Hugging Face repository");
  // llama3.2:1b: its typed source is a Hugging Face repository (set in the test above).
  d = await details("llama3.2:1b");
  S.pfOpen = {};
  d = plain(str(UI.drawers.model("llama3.2:1b").b));
  assert.match(d, /<button class="lnk sm pftoggle" data-act="pfToggle" data-arg="seed\|llama3\.2:1b" aria-expanded="false">[\s\S]*?Seed it on Pirate Face<\/button>/);
  assert.doesNotMatch(d, / pf seed /, "closed until opened");
  UI.acts.pfToggle("seed|llama3.2:1b");
  d = plain(str(UI.drawers.model("llama3.2:1b").b));
  assert.match(d, /Seeding means your device sends this model's files to other people who download it through Pirate Face, so it stays available even if its publisher takes it down\. OpenHydra doesn't seed: Pirate Face's own tool/);
  assert.match(d, new RegExp(`<code class="code one">${TOOL} seed bartowski/SmolLM2-135M-Instruct-GGUF</code><button class="ib sm" data-act="copy" data-arg="${TOOL} seed bartowski/SmolLM2-135M-Instruct-GGUF"`));
  assert.match(d, /<li>uv, which runs Pirate Face's tool \(docs\.astral\.sh\/uv\)<\/li><li>A Pirate Face account key: the tool asks for it; OpenHydra never sees it<\/li><li>Transmission or qBittorrent running, with remote control turned on<\/li>/);
  assert.match(d, /<li>Other people downloading the model see your device's IP address\.<\/li><li>It uses your upload bandwidth while it seeds\.<\/li>/);
  assert.doesNotMatch(d, /Run it for me/, "no button that runs it");
  // Review 11 Dec, finding 7: what their tool does before it seeds (pirateface.co/skill.md).
  assert.match(d, /Before it seeds, the tool uses the model's files if they are in the Hugging Face download cache, and otherwise has your torrent program download what is missing, which can be many gigabytes\. If Pirate Face doesn't list the model yet, the tool downloads it from Hugging Face and submits it to Pirate Face first\./);
});

test("Seed it on Pirate Face is not offered for a source the app only guessed from a folder name", async () => {
  reset();
  mk.extraOllama = ["smollm:guessed"]; await live.refreshEngines();
  mk.modelSourceState = "guess";
  try {
    let d = await details("smollm:guessed");
    for (let i = 0; i < 20 && !/Probably from lmstudio-community/.test(d); i++) { await wait(20); d = await details("smollm:guessed"); }
    assert.match(d, /Probably from lmstudio-community\/Llama-3\.2-1B-Instruct-GGUF on Hugging Face \(from the folder it is in\)/, "the guess itself is still said, as a guess");
    assert.doesNotMatch(d, /Seed it on Pirate Face| pf seed /, "no seed command for a guess");
    assert.match(d, /data-act="pfLookup"/, "the lookup rows stay");
  } finally { mk.modelSourceState = undefined; mk.extraOllama = undefined; await live.refreshEngines(); }
});

test("Run it yourself: a network model's stated Hugging Face source, and a card's, with the fingerprint note", async () => {
  reset();
  let d = await details("qwen2.5:7b");
  assert.match(d, /data-act="pfToggle" data-arg="run\|qwen2\.5:7b"[^>]*>[\s\S]*?Run it yourself<\/button>/);
  assert.doesNotMatch(d, /Getting a model in one step/, "the planned note gives way");
  UI.acts.pfToggle("run|qwen2.5:7b");
  d = await details("qwen2.5:7b");
  assert.match(d, new RegExp(`<code class="code one">${TOOL} download Qwen/Qwen2\\.5-7B-Instruct-GGUF</code>`));
  // Review 11 Dec, finding 6: not "this exact model"; the repository is the sharers' unchecked statement.
  assert.match(d, /<p>Get the model from the Hugging Face repository the peers sharing it state, with Pirate Face's download tool\. That repository is their statement: nobody has checked it\. Most models need no account; for some, the licence must first be accepted on Pirate Face or Hugging Face\.<\/p>/);
  assert.doesNotMatch(d, /exact model|No account is needed/);
  // 11 Dec re-test of pf 0.2.45 with working certificates: every file of the repository, the torrent's tried on the swarm first.
  assert.match(d, /<div class="xs dim">It downloads every file in the repository\. It tries other people's devices first for the files Pirate Face has \(currently not for a torrent that holds one file\), and gets the others, and any file that stops arriving for a minute, from Hugging Face\. For one file only, add --file and the file's name\.<\/div>/);
  assert.doesNotMatch(d, /The tool downloads from other people's computers and from Hugging Face\./);
  assert.match(d, /While it downloads it also sends pieces to other downloaders, who see your IP address\. With --no-upload it sends nothing, but then it can't use the swarm: files wait a minute, then come from Hugging Face\./);
  assert.match(d, /Then load it in an engine on this device and share it: the app then shows where it came from and can check its file\./);
  // Sources the sharers disagree on, or none: the planned note as before.
  assert.match(await details("llama3:latest"), /Getting a model in one step/);
  // A card: its source and its stated fingerprint.
  const card = (await call("export_card", { model: "tinyllama:latest" })).card;
  card.source = "hf-ollama:unsloth/gemma-3-4b-it-GGUF@Q4_K_M"; card.weight_hash = "sha256:" + "ab".repeat(32);
  mk.importedCards = [card];
  await UI.boot.find((f) => f.name === "loadCards")();
  const keyArg = /data-arg="(run\|cardin\|[^"]+)"/.exec(plain(str(UI.drawers.cardin(card.model_id).b)))?.[1];
  assert.ok(keyArg, "the card shows Run it yourself");
  UI.acts.pfToggle(keyArg);
  const c = plain(str(UI.drawers.cardin(card.model_id).b));
  assert.match(c, new RegExp(`<code class="code one">${TOOL} download unsloth/gemma-3-4b-it-GGUF</code>`));
  assert.match(c, /It downloads every file in the repository; this model is the Q4_K_M one\. It tries other people's devices first for the files Pirate Face has \(currently not for a torrent that holds one file\), and gets the others, and any file that stops arriving for a minute, from Hugging Face\. For one file only, add --file and the file's name\./);
  assert.match(c, /<p>Get the model from the Hugging Face repository the card states, with Pirate Face's download tool\. That repository is the card maker's statement: nobody has checked it\./);
  assert.match(c, /The card states a weights fingerprint\. Once the model is on this device, Model details shows this device's own fingerprint \(advanced details\), so you can compare the two: if they differ, it isn't the same file\./);
  // An Ollama library source: no Pirate Face command.
  card.source = "ollama:library/qwen2.5@0.5b"; mk.importedCards = [card];
  await UI.boot.find((f) => f.name === "loadCards")();
  assert.doesNotMatch(plain(str(UI.drawers.cardin(card.model_id).b)), /Run it yourself| pf download /);
  mk.importedCards = [];
});

test("hfRepoOf reads only Hugging Face links with valid names", () => {
  assert.deepEqual(pf.hfRepoOf("hf:a/b@main"), { repo: "a/b", tag: null });
  assert.deepEqual(pf.hfRepoOf("hf-ollama:a/b@Q4_K_M"), { repo: "a/b", tag: "Q4_K_M" });
  for (const bad of ["ollama:library/x@1", "hf:a@main", "hf:a/b/c@main", "hf:a/b", "hf:<a>/b@main", "hf:a/b@<x>", "hf:../b@main", "hf:a/b@main; rm -rf /", "hf:a b/c@main", "x:a/b@c"]) {
    assert.equal(pf.hfRepoOf(bad), null, bad);
  }
});

test("Settings › Privacy: the Pirate Face row, only on a click, never in a private deployment", async () => {
  S.settingsOpen = true; S.prefTab = "privacy";
  let p = plain(str(UI.settingsSheet()));
  assert.match(p, /<b style="font-weight:500">Pirate Face lookups<\/b><\/td><td class="mono sm">pirateface\.co<\/td><td class="sm sub"><span class="setline">Only on a click\. pirateface\.co learns this device has those files\. <button class="lnk setmore"[^>]*>More[\s\S]*?<\/button><\/span><div class="setfull" id="[^"]+" hidden>Only when you press Look it up on Pirate Face or Check with Pirate Face in a model's details: the SHA-256 fingerprints of that model's files and, for a lookup, the names of the repositories Pirate Face lists them under\. pirateface\.co learns that this device has those files\. Never your questions, your name or the files themselves\. The seed and download commands the app shows contact nothing until you run them yourself\.<\/div><\/td><td class="act"><span class="pill ">On a click<\/span>/);
  mk.saved = { ...mk.saved, public_network: false }; await live.refreshState();
  p = plain(str(UI.settingsSheet()));
  assert.match(p, /Pirate Face lookups<\/b><\/td><td class="mono sm">pirateface\.co<\/td><td class="sm sub">Never in a private deployment\.<\/td><td class="act"><span class="pill ">Off<\/span>/);
  mk.saved.public_network = true; await live.refreshState();
  S.settingsOpen = false;
});

test("on a Mac, one line about the certificate failure next to each command; none elsewhere", async () => {
  reset();
  const was = S.os;
  const CERT = "put SSL_CERT_FILE=/etc/ssl/cert.pem in front of the command.";
  try {
    S.os = "mac";
    mk.typedSources = { "llama3.2:1b": { link: "hf:bartowski/SmolLM2-135M-Instruct-GGUF@main", words: "bartowski/SmolLM2-135M-Instruct-GGUF on Hugging Face" } };
    await details("llama3.2:1b");
    UI.acts.pfToggle("seed|llama3.2:1b");
    let d = plain(str(UI.drawers.model("llama3.2:1b").b));
    assert.match(d, /<div class="xs dim">On a Mac, if the tool says it could not reach pirateface\.co while the site is up, the Python it runs on may be missing its list of certificates: put SSL_CERT_FILE=\/etc\/ssl\/cert\.pem in front of the command\.<\/div>/);
    UI.acts.pfToggle("run|qwen2.5:7b");
    d = await details("qwen2.5:7b");
    assert.match(d, /<div class="xs dim">On a Mac, if every file comes "from Hugging Face \(not in the cached index\)" or the tool says it could not reach pirateface\.co while the site is up, the Python it runs on may be missing its list of certificates: put SSL_CERT_FILE=\/etc\/ssl\/cert\.pem in front of the command\.<\/div>/);
    for (const os of ["win", "linux"]) {
      S.os = os;
      assert.ok(!plain(str(UI.drawers.model("llama3.2:1b").b)).includes(CERT), os + ": seed");
      assert.ok(!(await details("qwen2.5:7b")).includes(CERT), os + ": run");
    }
  } finally { S.os = was; mk.typedSources = undefined; }
});
