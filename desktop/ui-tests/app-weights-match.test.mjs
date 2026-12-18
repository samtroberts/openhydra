// "Weights match the published file" (9 Dec 2026): the label for models on this computer, built from
// docs/plans-2026-12-09/weights-match-contract.md. Model details (the row, Check now, progress, the
// advanced details), the marks in Share models and a group's Models tab, the card maker's note,
// Settings › Privacy, the event, and the receiving side's wording. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-weights-match.test.mjs`.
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
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
const OWN = "5a1f".repeat(16);
mk.swarms = [{ swarm_public_key: OWN, fingerprint: "5A1F", label: "Roberts family", role: "owner", created_at: 0, members: [], member_count: 0, pending: [], catalogue: [{ name: "tinyllama:latest" }, { name: "qwen2.5:7b" }], catalogue_version: 2, proposed_models: [], advertised: [] }];
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
mk.weightsDelay = 0;
/** Model details for `id`, after the label was read. */
async function details(id) {
  S.screen = "models";
  UI.drawers.model(id); await wait(20);
  const d = UI.drawers.model(id);
  return plain(str(d.b));
}
const row = (d) => { const i = d.indexOf("<dt>Published file</dt>"); return i < 0 ? "" : d.slice(i, d.indexOf("</dd></dl>", i)); };
function reset(state = undefined) { mk.weightsState = state; mk.weightsStates = undefined; mk.weightsNow = {}; weights.forgetWeights(); }

test("Model details: 'Published file' with the label and line for a model on this computer; nothing for one only others run", async () => {
  reset();
  let d = await details("tinyllama:latest");
  assert.match(row(d), /<dt>Published file<\/dt><dd><div class="row tight"><span>Matches the published file<\/span><button class="btn sm out" data-act="weightsNow" data-arg="ollama\|tinyllama:latest" title="Asks registry\.ollama\.ai for the published fingerprint\. registry\.ollama\.ai learns that this computer has this model\.">Check now<\/button><\/div><div class="xs dim">Same file as tinyllama:latest in the Ollama library\. Checked \d{1,2} [A-Z][a-z]{2} \d{4}\.<\/div>/);
  d = await details("qwen2.5:7b");
  assert.doesNotMatch(d, /Published file/, "not on this computer: no label, no lookup");
});

test("every state shows its label and line; Check now only where the contract allows; Not checked's line is the button's tooltip", async () => {
  const states = ["matches", "differs", "damaged", "not_listed", "unknown_source", "guess_unmatched", "not_public", "no_file", "unreadable", "engine_off", "not_checked", "hashing", "asking", "unreachable", "bad_answer"];
  for (const st of states) {
    reset(st);
    const v = await call("weights_check", { engine: "ollama", model: "tinyllama:latest" });
    const r = row(await details("tinyllama:latest"));
    assert.ok(r.includes(`<span>${v.label}</span>`), st + ": label");
    if (st === "not_checked") assert.doesNotMatch(r, /class="xs dim">Asks/, "the line is only the tooltip");
    else if (st === "unreadable") assert.ok(r.includes('<div class="xs dim">The model files belong to the Ollama service account, so this app can\'t read them. To let it check them, add your account to the ollama group (<code class="mono selall">sudo usermod -aG ollama $USER</code>), then sign out and back in.</div>'), st + ": line, its command as text to select");
    else if (v.line) assert.ok(r.includes(`<div class="xs dim">${v.line}</div>`), st + ": line");
    assert.equal(r.includes('data-act="weightsNow"'), v.can_check_now, st + ": Check now");
  }
  reset("hashing");
  const r = row(await details("tinyllama:latest"));
  // 159123174 of 397807936 is 39.99…%: rounded down, as the backend does (Changed, 9 Dec).
  assert.match(r, /Checking this computer's copy… 39%/);
  assert.match(r, /<div class="wbar" role="progressbar" aria-valuenow="39"[^>]*><i style="width:39%"><\/i><\/div>/);
  // A private deployment: never checked, no button.
  mk.saved = { ...(mk.saved || {}), public_network: false }; await live.refreshState(); reset();
  const p = row(await details("tinyllama:latest"));
  assert.match(p, /<span>Not checked<\/span><\/div><div class="xs dim">Never checked in a private deployment\.<\/div>/);
  assert.doesNotMatch(p, /Check now/);
  mk.saved.public_network = true; await live.refreshState(); reset();
});

test("advanced details: fingerprint, where it was published, when, the files with check marks, and the note", async () => {
  reset("folder");
  let d = await details("tinyllama:latest");
  assert.doesNotMatch(d, /<dt>Fingerprint<\/dt>/, "only with advanced details");
  S.adv = true;
  d = await details("tinyllama:latest");
  assert.match(d, /<dt>Fingerprint<\/dt><dd class="mono wfp">sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515<\/dd>/);
  assert.match(d, /<dt>Published as<\/dt><dd>mlx-community\/Qwen3-0\.6B-4bit on Hugging Face \(version a1b2c3d\)<\/dd><dt>Publisher asked<\/dt><dd>\d{1,2} [A-Z][a-z]{2} \d{4}<\/dd>/);
  assert.match(d, /<td class="mono sm" title="model\.safetensors">model\.safetensors<\/td><td class="sm">weights<\/td><td><span class="mono" title="sha256:c5396e[^"]*">c5396e06…<\/span><\/td><td><span class="mono"[^>]*>c5396e06…<\/span><\/td><td><span title="The same">/);
  // (10 Dec: the settings file is compared by its Git blob id; the note is empty when it was.)
  assert.match(d, /<td class="mono sm" title="config\.json">config\.json<\/td><td class="sm">settings<\/td><td><span class="mono" title="Git blob id c2ac6948d3c6a992c5ab3ba0c14e975cbfbc9813">c2ac6948…<\/span>/);
  assert.doesNotMatch(d, /wasn't compared/);
  reset("differs");
  d = await details("tinyllama:latest");
  assert.match(d, /<span title="Different">/);
  reset("guess_unmatched");
  assert.match(await details("tinyllama:latest"), /\(guessed from where the file is kept\)/);
  S.adv = false; reset();
});

test("Check now: asks, shows the steps as they come, and shows the result when the event arrives", async () => {
  reset("not_checked"); mk.weightsDelay = 15; mk.weightsAsked = [];
  await details("llama3.2:1b");
  UI.acts.weightsNow("ollama|llama3.2:1b");
  await wait(5);
  assert.deepEqual(mk.weightsAsked, [["ollama", "llama3.2:1b"]]);
  let r = row(await details("llama3.2:1b"));
  assert.match(r, /Asking the Ollama library…|Checking this computer's copy…/);
  // The event: read again, without waiting for the half-minute refresh.
  // (well before the once-a-second re-read: the result arrives within ~50 ms here, the next re-read after a second)
  for (let i = 0; i < 12 && !/Matches the published file/.test(r); i++) { await wait(25); r = row(await details("llama3.2:1b")); }
  assert.match(r, /Matches the published file/);
  mk.weightsDelay = 0; reset();
});

test("the label changes no trust: the details around it are the same whatever it says", async () => {
  const without = (d) => d.replace(/<dl class="kv wpub">[\s\S]*?<\/dd><\/dl>/, "");
  reset("matches"); const a = without(await details("tinyllama:latest"));
  reset("differs"); const b = without(await details("tinyllama:latest"));
  assert.equal(a, b);
  reset();
});

test("Share models › Models: a check for a match, a warning for a different or damaged file, nothing otherwise; from the cache only", async () => {
  reset(); mk.weightsStates = { "tinyllama:latest": "matches", "llama3.2:1b": "damaged" };
  S.screen = "share"; S.shareTab = "models"; mk.weightsLog = [];
  str(UI.screens.share()); await wait(20);
  assert.ok(mk.weightsLog.length && mk.weightsLog.every((c) => c === "weights_checks"), "only the cache-only command");
  const page = plain(str(UI.screens.share()));
  assert.match(page, /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><span class="wmark ok" title="Matches the published file">/);
  assert.match(page, /<span class="mname mcut" title="llama3\.2:1b"><span class="mn-h">llama3\.2<\/span><span class="mn-t">:1b<\/span><\/span><span class="wmark warn" title="This computer's copy is damaged">/);
  mk.weightsStates = { "tinyllama:latest": "not_checked", "llama3.2:1b": "unreachable" }; weights.forgetWeights();
  str(UI.screens.share()); await wait(20);
  assert.doesNotMatch(plain(str(UI.screens.share())), /class="wmark/, "no mark for anything else");
  reset();
});

test("a group's Models tab: the mark for this computer's own models only", async () => {
  reset(); mk.weightsStates = { "tinyllama:latest": "differs" };
  S.screen = "groups"; S.groupId = OWN; S.groupTab = "models";
  str(UI.screens.groups()); await wait(30); str(UI.screens.groups()); await wait(30);
  const page = plain(str(UI.screens.groups()));
  assert.match(page, /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><span class="wmark warn" title="Different from the published file">/);
  assert.match(page, /<span class="mname mcut" title="qwen2\.5:7b"><span class="mn-h">qwen2\.5<\/span><span class="mn-t">:7b<\/span><\/span><\/div>/, "another member's model: nothing");
  S.groupId = null; reset();
});

// Review 11 Dec 2026, finding 12: the group Models tab under the two record-based results, and the
// tick drawn only for a real match even if the backend's `mark` ever says "match" for another state.
test("a group's Models tab: no tick by Ollama's record or by Pirate Face's record; a tick only for a real match", async () => {
  const groupPage = async () => {
    S.screen = "groups"; S.groupId = OWN; S.groupTab = "models";
    str(UI.screens.groups()); await wait(30); str(UI.screens.groups()); await wait(30);
    return plain(str(UI.screens.groups()));
  };
  const TICK = /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><span class="wmark ok"/;
  try {
    reset(); mk.weightsStates = { "tinyllama:latest": "record_matches" };
    let page = await groupPage();
    assert.match(page, /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><\/div>/, "by Ollama's record: no mark");
    // Pirate Face's record is its own check (pirateface_check); the list mark never reads it.
    reset(); mk.weightsStates = { "tinyllama:latest": "not_checked" }; mk.pfCheckState = "pf_listed";
    page = await groupPage();
    assert.doesNotMatch(page, TICK, "by Pirate Face's record: no tick");
    // A backend that wrongly marks the weaker results "match": still no tick, here and in Share models.
    for (const st of ["record_matches", "not_checked"]) {
      reset(); mk.weightsStates = { "tinyllama:latest": st }; mk.weightsMarkAs = { "tinyllama:latest": "match" };
      assert.doesNotMatch(await groupPage(), TICK, st + " with mark match: no tick in the group");
      S.screen = "share"; S.shareTab = "models";
      str(UI.screens.share()); await wait(20);
      assert.doesNotMatch(plain(str(UI.screens.share())), /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><span class="wmark ok"/, st + " with mark match: no tick in Share models");
    }
    // A real match keeps its tick.
    reset(); mk.weightsMarkAs = undefined; mk.weightsStates = { "tinyllama:latest": "matches" };
    assert.match(await groupPage(), /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><span class="wmark ok" title="Matches the published file">/);
  } finally { mk.weightsMarkAs = undefined; mk.pfCheckState = undefined; S.groupId = null; reset(); }
});

test("card maker: the label above Create; a different or damaged file asks first, then Make it anyway makes the card as before", async () => {
  reset("differs");
  mk.exports = [];
  Object.assign(S.cw, { step: 3, model: "tinyllama:latest", reach: "public", consent: true, busy: false, pin: "", pout: "", pricedFor: "tinyllama:latest", ttl: "30", anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
  let o = UI.modals.cardnew(), b = plain(str(o.b));
  assert.match(b, /Published file:<\/span><span>Different from the published file<\/span>/);
  assert.match(b, /This model's file is different from the published one\. The card states its fingerprint, so anyone can see it isn't the published file\.[\s\S]*data-act="cwAnyway" data-arg="tinyllama:latest">Make it anyway</);
  assert.match(str(o.f), /data-act="cardCreate" disabled/);
  await UI.acts.cardCreate();
  assert.equal(mk.exports.length, 0, "Create alone makes nothing");
  await UI.acts.cwAnyway("tinyllama:latest");
  assert.equal(mk.exports.length, 1, "made, as before");
  // A damaged file: its own note (the backend's card_note), and the same Make it anyway.
  reset("damaged");
  Object.assign(S.cw, { step: 3, model: "tinyllama:latest", reach: "public", consent: true, busy: false, anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
  o = UI.modals.cardnew(); b = plain(str(o.b));
  assert.match(b, /This model's file is damaged: it no longer matches what was downloaded, so its answers may be wrong\. Download the model again before you share it\.[\s\S]*Make it anyway/);
  assert.doesNotMatch(b, /anyone can see it isn't the published file/);
  assert.match(str(o.f), /data-act="cardCreate" disabled/);
  // A file that matches: the label only.
  reset("matches");
  Object.assign(S.cw, { step: 3, model: "tinyllama:latest", reach: "public", consent: true, busy: false, anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
  o = UI.modals.cardnew(); b = plain(str(o.b));
  assert.match(b, /Published file:<\/span><span>Matches the published file<\/span>/);
  assert.doesNotMatch(b, /Make it anyway/);
  assert.doesNotMatch(str(o.f), /data-act="cardCreate" disabled/);
  S.modal = null; reset();
});

test("Settings › Privacy: the Model file check row, on by default, its hosts and words; off in a private deployment", async () => {
  S.settingsOpen = true; S.prefTab = "privacy";
  let p = plain(str(UI.settingsSheet()));
  assert.match(p, /<b style="font-weight:500">Model file check<\/b><\/td><td class="mono sm">huggingface\.co, registry\.ollama\.ai<\/td><td class="sm sub"><span class="setline">Sends a model's public name, which tells them this computer has it\. <button[\s\S]*?<div class="setfull" id="[^"]+" hidden>To see whether a model's file on this computer is the one its publisher put out\. Only the model's public name is sent, for example qwen2\.5:0\.5b, which tells them this computer has that model\. Done by itself for models you share with everyone; for any other model, only when you press Check now\. Never your files or your questions\.<\/div><\/td><td class="act"><button class="sw" role="switch" aria-checked="true" data-act="prefToggle" data-arg="weights_lookup" aria-label="Check model files against where they were published"/);
  await UI.acts.prefToggle("weights_lookup");
  assert.equal(mk.saved.weights_lookup, false, "saved off");
  await live.refreshState();
  assert.match(plain(str(UI.settingsSheet())), /aria-checked="false" data-act="prefToggle" data-arg="weights_lookup"/);
  await UI.acts.prefToggle("weights_lookup"); await live.refreshState();
  mk.saved = { ...mk.saved, public_network: false }; await live.refreshState();
  p = plain(str(UI.settingsSheet()));
  assert.match(p, /Model file check<\/b>[\s\S]*?<td class="sm sub">Never in a private deployment\.<\/td><td class="act"><button class="sw" role="switch" aria-checked="false" data-act="prefToggle" data-arg="weights_lookup" aria-label="Check model files against where they were published" disabled/);
  mk.saved.public_network = true; await live.refreshState();
  S.settingsOpen = false;
});

test("a card you added: the weights fingerprint is the sharer's own statement", async () => {
  const card = (await call("export_card", { model: "tinyllama:latest" })).card;
  card.weight_hash = "sha256:" + "ab".repeat(32);
  mk.importedCards = [card];
  await UI.boot.find((f) => f.name === "loadCards")();
  S.adv = true;
  const d = plain(str(UI.drawers.cardin(card.model_id).b));
  assert.match(d, /<dt>Weights fingerprint<\/dt><dd><span class="mono">sha256:abab[^<]*<\/span> — stated by whoever signed the card\. This app hasn't checked it\.<\/dd>/);
  assert.match(d, /The weights fingerprint is the sharer's own statement\. This app can't see which file their computer runs\./);
  S.adv = false; mk.importedCards = [];
});

// ── logos from a model's own link (settings-network contract, "Added (9 Dec, second round)") ──
const logos = await import("../ui/app/logos.js");
const docStub = (names) => ({ querySelectorAll: () => names.map((n) => ({ dataset: { m: n }, style: {}, classList: { add() {}, remove() {} }, removeAttribute() {}, title: "" })) });

test("a logo from a model's own link says where it comes from; a family logo names the maker as before", async () => {
  mk.extraOllama = ["hf.co/unsloth/gemma-3-4b-GGUF:Q4_K_M", "hf.co/bartowski/Qwen3-8B-GGUF:Q4_K_M"];
  await live.refreshEngines();
  logos.resetLogos(); mk.logoLinks = new Set();
  const els = docStub(["hf.co/unsloth/gemma-3-4b-GGUF:Q4_K_M", "qwen2.5:7b", "hf.co/bartowski/Qwen3-8B-GGUF:Q4_K_M"]);
  const list = els.querySelectorAll();
  const root = { querySelectorAll: () => list };
  await logos.loadLogosNow(root, ["hf.co/unsloth/gemma-3-4b-GGUF:Q4_K_M", "qwen2.5:7b", "hf.co/bartowski/Qwen3-8B-GGUF:Q4_K_M"]);
  logos.loadLogosNow(root, []);
  assert.equal(list[0].title, "unsloth on Hugging Face, from this computer's files");
  // qwen2.5:7b is only on other computers here, which state hf:Qwen/… (get_state.model_sources): third round.
  assert.equal(list[1].title, "Qwen on Hugging Face, as its computer states", "another computer's stated source");
  assert.equal(logos.logoOf("hf.co/bartowski/Qwen3-8B-GGUF:Q4_K_M").from_link, true);
  assert.equal(list[2].dataset.on, undefined, "a personal account: no picture, the two-letter mark stays");
  mk.extraOllama = []; await live.refreshEngines();
});

test("more than 32 new local models at once: the ones answered from the family list are asked again, once", async () => {
  const many = Array.from({ length: 40 }, (_, i) => `hf.co/unsloth/model-${i}-GGUF:Q4_K_M`);
  mk.extraOllama = many; await live.refreshEngines();
  logos.resetLogos(); mk.logoLinks = new Set(); mk.logoCalls = 0;
  await logos.loadLogosNow(null, many);
  assert.equal(mk.logoCalls, 2, "asked twice: the first answer, then once more for the rest");
  assert.ok(many.every((m) => logos.logoOf(m)?.from_link === true), "every one from its own link");
  // Asked again for the same names: nothing more (no loop), and nothing re-asked for a family answer.
  await logos.loadLogosNow(null, many);
  assert.equal(mk.logoCalls, 2);
  // Links that are never found: still asked again only once (the page doesn't keep asking).
  logos.resetLogos(); mk.logoLinks = new Set(); mk.logoCalls = 0; mk.logoLinkBudget = 0; mk.logoCallCap = 6;
  const done = logos.loadLogosNow(null, many);
  for (let i = 0; i < 5 && mk.logoCalls <= 2; i++) await new Promise((r) => setImmediate(r));
  assert.ok(mk.logoCalls <= 2, `asked ${mk.logoCalls} times`);
  await Promise.race([done, new Promise((r) => setTimeout(r, 100))]);
  assert.equal(mk.logoCalls, 2);
  mk.logoLinkBudget = undefined; mk.logoCallCap = undefined; mk.extraOllama = []; await live.refreshEngines();
});

// ── 10 Dec: the settings file compared (contract, Changed 10 Dec) ──
test("a folder model's settings file: its own row, labelled by its Git blob id, never as a fingerprint or beside 'weights'", async () => {
  reset("folder"); S.adv = true;
  const d = await details("tinyllama:latest");
  const row = d.slice(d.indexOf('<td class="mono sm" title="config.json">'), d.indexOf("</tr>", d.indexOf('<td class="mono sm" title="config.json">')));
  assert.match(row, /<td class="sm">settings<\/td>/);
  assert.match(row, /title="Git blob id c2ac6948d3c6a992c5ab3ba0c14e975cbfbc9813">c2ac6948…</);
  assert.doesNotMatch(row, /fingerprint|weights|sha256/i);
  // The top Fingerprint line is the weights' only.
  assert.match(d, /<dt>Fingerprint<\/dt><dd class="mono wfp">sha256:c5396e06/);
  assert.ok(!/Fingerprint[^<]*<\/dt><dd[^>]*>c2ac6948/.test(d));
  S.adv = false; reset();
});

test("the note says why the settings file wasn't compared, as the backend words it; empty when it was", async () => {
  S.adv = true;
  reset("folder_noconfig");
  assert.match(await details("tinyllama:latest"), /<span class="xs dim">The settings file \(config\.json\) wasn't compared: it isn't on this computer\.<\/span>/);
  reset("folder_bigconfig");
  assert.match(await details("tinyllama:latest"), /<span class="xs dim">The settings file \(config\.json\) wasn't compared: it is larger than a settings file should be\.<\/span>/);
  reset("folder");
  assert.doesNotMatch(await details("tinyllama:latest"), /wasn't compared/);
  S.adv = false; reset();
});

test("'Different' because of the settings file only reads as that: a cross on config.json, a check on the weights", async () => {
  reset("folder_differs"); S.adv = true;
  const d = await details("tinyllama:latest");
  assert.match(d, /<span>Different from the published file<\/span>/);
  const cfg = d.slice(d.indexOf('title="config.json"'), d.indexOf("</tr>", d.indexOf('title="config.json"')));
  const w = d.slice(d.indexOf('title="model.safetensors"'), d.indexOf("</tr>", d.indexOf('title="model.safetensors"')));
  assert.match(cfg, /title="Git blob id e69de29bb2d1d6434b8b29ae775ad8c2e48c5391">e69de29b…/);
  assert.match(cfg, /<span title="Different">/);
  assert.match(w, /<span title="The same">/);
  S.adv = false; reset();
});

// ── "Published file, by Ollama's record" (contract, Changed 11 Dec 2026, item 2) ──
test("by Ollama's record: its own label and line, never a check mark or 'Matches', the record's column named, no doubled words in the card maker", async () => {
  reset("record_matches");
  S.adv = true;
  const d = await details("tinyllama:latest");
  const r = row(d);
  assert.ok(r.includes("<span>Published file, by Ollama's record</span>"), r);
  assert.doesNotMatch(r, /Matches the published file/);
  assert.match(r, /Ollama's own record of this model lists the same fingerprints as tinyllama:latest in the Ollama library\. The model files belong to the Ollama service account, so this app didn't read the file itself: it relied on Ollama's record\. Checked \d{1,2} [A-Z][a-z]{2} \d{4}\. To let it check the file itself, add your account to the ollama group \(<code class="mono selall">sudo usermod -aG ollama \$USER<\/code>\), then sign out and back in\./);
  assert.match(r, /data-act="weightsNow"/, "Check now asks the publisher again");
  assert.match(d, /<th>File<\/th><th>Part<\/th><th>Ollama's record<\/th><th>Published<\/th>/, "the column says whose fingerprint it is");
  S.adv = false;
  // Share models: no mark at all (only a real match gets the check).
  mk.weightsStates = { "tinyllama:latest": "record_matches", "llama3.2:1b": "record_differs" }; weights.forgetWeights();
  S.screen = "share"; S.shareTab = "models";
  str(UI.screens.share()); await wait(20);
  const page = plain(str(UI.screens.share()));
  assert.doesNotMatch(page, /<span class="mname mcut" title="tinyllama:latest"><span class="mn-h">tinyllama<\/span><span class="mn-t">:latest<\/span><\/span><span class="wmark/, "no mark for the weaker result");
  assert.match(page, /<span class="mname mcut" title="llama3\.2:1b"><span class="mn-h">llama3\.2<\/span><span class="mn-t">:1b<\/span><\/span><span class="wmark warn" title="Different from the published file, by Ollama's record">/);
  // The card maker: the label once, no warning for the weaker match; a note for the mismatch.
  reset("record_matches");
  Object.assign(S.cw, { step: 3, model: "tinyllama:latest", reach: "public", consent: true, busy: false, pin: "", pout: "", pricedFor: "tinyllama:latest", ttl: "30", anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
  let o = UI.modals.cardnew(), b = plain(str(o.b));
  assert.match(b, /<div class="row tight sm"><span>Published file, by Ollama's record<\/span><\/div>/);
  assert.doesNotMatch(b, /Published file:<\/span>/, "not 'Published file: Published file, …'");
  assert.doesNotMatch(b, /Make it anyway/);
  reset("record_differs");
  Object.assign(S.cw, { step: 3, model: "tinyllama:latest", reach: "public", consent: true, busy: false, anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
  o = UI.modals.cardnew(); b = plain(str(o.b));
  assert.match(b, /Published file:<\/span><span>Different from the published file, by Ollama's record<\/span>/);
  assert.match(b, /By Ollama's record, this model's file is different from the published one\. Download the model again to share the published file\.[\s\S]*Make it anyway/);
  S.modal = null; reset();
});
