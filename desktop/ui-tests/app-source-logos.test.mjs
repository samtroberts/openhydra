// Logos that follow a model's source link, including links stated by other computers (settings-network
// contract, "Added (9 Dec, third round, step L5b)"): what the page asks, how answers are keyed, the
// tooltips and two-letter marks, "Hide this logo" and "Show again". Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-source-logos.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const logos = await import("../ui/app/logos.js");
const { mlogo } = await import("../ui/app/kit.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

/** A mark as the page draws it: its data attributes, text, style, title. */
function mark(name, link = "", origin = "") {
  const el = { dataset: { m: name }, style: {}, textContent: "Ge", title: "", classList: { has: new Set(), add(c) { this.has.add(c); }, remove(c) { this.has.delete(c); } }, removeAttribute(a) { if (a === "title") el.title = ""; } };
  if (link || origin) { el.dataset.link = link; el.dataset.origin = origin; }
  return el;
}
const rootOf = (marks) => ({ querySelectorAll: (sel) => (sel.includes("data-m") ? marks : []) });
async function paint(marks) {
  const root = rootOf(marks);
  await logos.loadLogosNow(root);
  await logos.loadLogosNow(root);   // the answers are painted
}

test("a mark carries its card's source and origin; a plain mark is as before", () => {
  assert.equal(str(mlogo("gemma-3-4b-it", "sm", { src: "hf:unsloth/gemma-3-4b-it-GGUF@main", origin: "card" })),
    '<span class="mlogo c-gemma sm" data-m="gemma-3-4b-it" data-link="hf:unsloth/gemma-3-4b-it-GGUF@main" data-origin="card">Ge</span>');
  assert.equal(str(mlogo("gemma-3-4b-it")), '<span class="mlogo c-gemma " data-m="gemma-3-4b-it">Ge</span>');
});

test("asks: a card's own source, the gateway's pick for a network model, a plain name for this computer's", async () => {
  logos.resetLogos(); mk.logoAsks = [];
  await paint([mark("gemma-3-4b-it", "hf:unsloth/gemma-3-4b-it-GGUF@main", "card"), mark("qwen2.5:7b"), mark("tinyllama:latest")]);
  const asked = mk.logoAsks.flat();
  assert.deepEqual(asked, [
    { name: "gemma-3-4b-it", source: "hf:unsloth/gemma-3-4b-it-GGUF@main", origin: "card" },
    { name: "qwen2.5:7b", source: "hf:Qwen/Qwen2.5-7B-Instruct-GGUF@main", origin: "network" },
    "tinyllama:latest",
  ]);
});

test("two cards for one name with different sources keep different logos", async () => {
  logos.resetLogos();
  const a = mark("gemma-3-4b", "hf:unsloth/gemma-3-4b-it-GGUF@main", "card"), b = mark("gemma-3-4b", "hf-ollama:bartowski/gemma-3-4b-GGUF@Q4_K_M", "card");
  await paint([a, b]);
  assert.match(a.style.backgroundImage, /^url\("data:image\/png;base64,/);
  assert.equal(a.title, "unsloth on Hugging Face, as its computer states");
  assert.equal(b.style.backgroundImage, undefined);
  assert.equal(b.textContent, "Ba", "a personal account: its own two letters");
  assert.equal(b.title, "bartowski on Hugging Face (stated by its computer)");
  assert.equal(logos.logoFor("gemma-3-4b", "hf:unsloth/gemma-3-4b-it-GGUF@main", "card").org, "unsloth");
  assert.equal(logos.logoFor("gemma-3-4b", "hf-ollama:bartowski/gemma-3-4b-GGUF@Q4_K_M", "card").basis, "initials");
});

test("the contract's six fixtures, painted with plain-word tooltips", async () => {
  logos.resetLogos();
  const m = {
    unsloth: mark("gemma-3-4b-it", "hf:unsloth/gemma-3-4b-it-GGUF@main", "network"),
    bart: mark("gemma-3-4b", "hf-ollama:bartowski/gemma-3-4b-GGUF@Q4_K_M", "card"),
    tiny: mark("zeta-9b", "hf:tinylab/zeta-9b@main", "network"),
    evil: mark("qwen2.5:0.5b", "hf:evilco/anything@main", "network"),
    disagree: mark("gemma-3-4b", "", "network"),
    own: mark("unsloth/gemma-3-4b-GGUF"),
  };
  await paint(Object.values(m));
  assert.equal(m.unsloth.title, "unsloth on Hugging Face, as its computer states");
  assert.equal(m.bart.title, "bartowski on Hugging Face (stated by its computer)");
  assert.equal(m.tiny.textContent, "Ti"); assert.equal(m.tiny.title, "tinylab on Hugging Face (stated by its computer)");
  assert.equal(m.evil.title, "Qwen (from the model's name)", "a link that doesn't fit the name is ignored");
  assert.equal(m.disagree.title, "google (from the model's name)", "computers disagree: the family");
  assert.equal(m.own.title, "unsloth on Hugging Face, from this computer's files");
  for (const el of Object.values(m)) assert.doesNotMatch(el.title, /verified|trusted|checked/i, "never worded as trust");
  // Back to the family letters when the answers are forgotten.
  const keepQsa = document.querySelectorAll;
  document.querySelectorAll = (sel) => (/mlogo/.test(sel) ? Object.values(m).filter((el) => el.dataset.sig != null) : []);
  try { logos.resetLogos(); } finally { document.querySelectorAll = keepQsa; }
  assert.equal(m.bart.textContent, "Ge"); assert.equal(m.bart.title, "");
});

test("a plain ask and a network ask for one name go in separate calls (the backend answers both by name)", async () => {
  logos.resetLogos(); mk.logoAsks = []; mk.logoCalls = 0;
  const a = mark("gemma-2-2b"), b = mark("gemma-2-2b", "", "network");
  await logos.loadLogosNow(rootOf([a, b]));
  await new Promise((r) => setTimeout(r, 5));
  assert.equal(mk.logoAsks.length, 2, JSON.stringify(mk.logoAsks));
  assert.deepEqual(mk.logoAsks.map((x) => x[0]), ["gemma-2-2b", { name: "gemma-2-2b", origin: "network" }]);
  assert.ok(logos.logoFor("gemma-2-2b", "", "network")); assert.ok(logos.logoOf("gemma-2-2b"));
});

test("Hide this logo: offered for another computer's link in the card viewer and Model details; hides; Show again in Privacy", async () => {
  logos.resetLogos();
  const card = (await call("export_card", { model: "tinyllama:latest" })).card;
  card.model_id = "gemma-3-4b-it"; card.source = "hf:unsloth/gemma-3-4b-it-GGUF@main";
  mk.importedCards = [card];
  await UI.boot.find((f) => f.name === "loadCards")();
  await logos.loadLogosNow(null, [{ name: "gemma-3-4b-it", source: card.source, origin: "card" }]);
  const d = plain(str(UI.drawers.cardin(card.model_id).b));
  assert.match(d, /<div class="xs dim row tight nw">Logo: unsloth on Hugging Face, as its computer states\.<button class="lnk xs" data-act="hideLogo" data-arg="unsloth"/);
  // Model details of a network model whose stated link chose its logo.
  await logos.loadLogosNow(null, ["qwen2.5:7b"]);
  assert.match(plain(str(UI.drawers.model("qwen2.5:7b").b)), /Logo: Qwen on Hugging Face, as its computer states\.<button class="lnk xs" data-act="hideLogo" data-arg="Qwen" title="Never show Qwen's logo on this computer">Hide this logo/);
  // Not offered for this computer's own model, nor a family logo.
  await logos.loadLogosNow(null, ["tinyllama:latest"]);
  assert.doesNotMatch(str(UI.drawers.model("tinyllama:latest").b), /hideLogo/);
  // Hide it: the backend is told, the mark shows two letters, the toast can undo.
  S.toasts = [];
  await UI.acts.hideLogo("unsloth");
  assert.ok(mk.hiddenLogos.has("unsloth"));
  assert.match(S.toasts.map((t) => t.msg).join("|"), /unsloth's logo is hidden\. Two letters are shown instead\./);
  assert.equal(S.toasts.at(-1).act, "unhideLogo");
  const m = mark("gemma-3-4b-it", card.source, "card");
  await paint([m]);
  assert.equal(m.textContent, "Un"); assert.equal(m.style.backgroundImage, undefined);
  assert.doesNotMatch(str(UI.drawers.cardin(card.model_id).b), /hideLogo/, "no second offer once hidden");
  // Privacy lists it with Show again.
  S.settingsOpen = true; S.prefTab = "privacy";
  let pg = plain(str(UI.settingsSheet()));
  assert.match(pg, /<b class="sm">Hidden logos<\/b><span class="xs dim">Two letters are shown instead of these organisations' logos\.<\/span><div class="row nw tight"><span class="grow sm">unsloth<\/span><button class="btn sm gh" data-act="unhideLogo" data-arg="unsloth">Show again<\/button>/);
  await UI.acts.unhideLogo("unsloth");
  assert.ok(!mk.hiddenLogos.has("unsloth"));
  pg = plain(str(UI.settingsSheet()));
  assert.doesNotMatch(pg, /Hidden logos/);
  // A refusal is said as the backend's plain sentence.
  S.toasts = [];
  await UI.acts.hideLogo("not an org!");
  assert.equal(S.toasts.at(-1).msg, "That isn't an organisation name."); assert.ok(S.toasts.at(-1).err);
  S.settingsOpen = false; mk.importedCards = []; S.toasts = [];
});
