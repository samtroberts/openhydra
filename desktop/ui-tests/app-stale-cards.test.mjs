// Items 7 and 8 (11 Dec 2026): stale cards on both sides, and tool-calling stated on cards. Built from
// docs/plans-2026-12-09/cards-holder-contract.md, "Changed 11 Dec 2026: stale cards and tool-calling":
// My cards marks a card out of date (made_cards' `out_of_date` / `now`), a card you added warns when
// its computer now describes the model differently (status_snapshot's `card_drift`), and every place
// that shows a card's capability says "Tool-calling: supported" or "not stated". After review (11 Dec
// 2026, finding 2): "not supported" names engines, so it is never on a card or in what another computer
// says; only the maker's own screen may say this computer now reports "not supported".
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-stale-cards.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
mk.provider = true;
mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const H1 = "sha256:" + "11".repeat(32), H2 = "sha256:" + "22".repeat(32);
const M = "tinyllama:latest";

async function madeOne() {
  localStorage.setItem("oh_mock_made_cards", "[]");
  const card = (await call("export_card", { model: M })).card;
  // The kept card states a digest and a source (as a real one would).
  const kept = JSON.parse(localStorage.getItem("oh_mock_made_cards") || "[]");
  if (!kept.length) localStorage.setItem("oh_mock_made_cards", JSON.stringify([{ card: { ...card, weight_hash: H1 }, magnet: "openhydra:card:x", made_at_ms: Date.now() }]));
  else { kept[0].card.weight_hash = H1; localStorage.setItem("oh_mock_made_cards", JSON.stringify(kept)); }
  await cards.loadMade();
  S.screen = "cards"; S.cardTab = "mine";
}

test("My cards: a card whose model's files changed says so, offers 'Make a new one', and its details list what differs", async () => {
  mk.madeOutOfDate = undefined;
  await madeOne();
  let page = plain(str(UI.screens.cards()));
  assert.doesNotMatch(page, /Out of date/, "nothing changed: no mark");
  assert.match(page, /Active · /);
  mk.madeOutOfDate = { [M]: { out_of_date: ["fingerprint", "source"], now: { weight_hash: H2, source: "hf:TinyLlama/TinyLlama-1.1B-Chat-v1.0@main" } } };
  await cards.loadMade();
  page = plain(str(UI.screens.cards()));
  assert.match(page, /data-ek="out-of-date" title="People who hold this card still reach the model, but the card describes it as it was\. Make a new one to describe it as it is now\.">Out of date: this model's files changed since the card was made<\/span>/);
  assert.match(page, /data-act="cardRenew" data-arg="tinyllama:latest"[^>]*>[\s\S]*?Make a new one<\/button><button class="btn sm out" data-act="modal" data-arg="cardshare\|tinyllama:latest">/, "Make a new one first, Share still there");
  const d = plain(str(UI.drawers.card(M).b));
  assert.match(d, /<b>Out of date: this model's files changed since the card was made\.<\/b>/);
  // Run 3 (11 Dec): a fingerprint is shortened (the whole value on hover); other values wrap.
  assert.match(d, new RegExp(`<b>Weights fingerprint:</b> the card says <span class="mono" style="overflow-wrap:anywhere" title="${H1}">11111111…</span>; this computer now says <span class="mono" style="overflow-wrap:anywhere" title="${H2}">22222222…</span>\\.`));
  assert.match(d, /<b>Source:<\/b> the card says <span class="mono"[^>]*>[^<]*<\/span>; this computer now says <span class="mono" style="overflow-wrap:anywhere" title="hf:TinyLlama\/TinyLlama-1\.1B-Chat-v1\.0@main">hf:TinyLlama\/TinyLlama-1\.1B-Chat-v1\.0@main<\/span>\./);
  assert.doesNotMatch(d, /<b>Description:/, "only the facts that differ");
});

// Review 11 Dec 2026, finding 11: "Make a new one" opens the card maker on the same model and the same
// kind (and group); for a key card still working it says the new card is a new link to send again.
test("Make a new one: the same model and kind preselected; a key card says the new one is a new link", async () => {
  const base = (await call("export_card", { model: M })).card;
  const keep = (over) => {
    const card = { ...base, ...over };
    localStorage.setItem("oh_mock_made_cards", JSON.stringify([{ card, magnet: over.holder_key ? "" : "openhydra:card:x", made_at_ms: Date.now() }]));
  };
  const NEW_LINK = "The new card is a new link: send it to the people who hold this one. This card keeps working until it expires or you cancel it.";
  const savedPolicy = mk.sharePolicy;
  mk.sharePolicy = { ...savedPolicy, scopes: { [M]: "holder" } };
  await live.refreshPolicy();
  mk.madeOutOfDate = { [M]: { out_of_date: ["fingerprint"], now: { weight_hash: H2 } } };
  try {
    // A key card, out of date and still working.
    keep({ schema_version: 3, holder_key: "ab".repeat(32), weight_hash: H1 });
    await cards.loadMade();
    S.screen = "cards"; S.cardTab = "mine";
    let page = plain(str(UI.screens.cards()));
    assert.match(page, /data-act="cardRenew" data-arg="tinyllama:latest"[^>]*>[\s\S]*?Make a new one<\/button>/);
    S.cw = { ...S.cw, model: "", reach: "", group: "" };
    UI.acts.cardRenew(M);
    assert.equal(S.modal?.name, "cardnew");
    assert.equal(S.cw.model, M); assert.equal(S.cw.reach, "holder"); assert.equal(S.cw.consent, false, "the licence box is still the user's to tick");
    let sheet = plain(str(UI.modals.cardnew().b));
    assert.ok(sheet.includes(NEW_LINK), "the key card's sentence");
    // The details' "Make a new one" does the same.
    assert.match(plain(str(UI.drawers.card(M).b)), /data-act="cardRenew" data-arg="tinyllama:latest"/);
    // A public card: kind public, no sentence.
    keep({ weight_hash: H1 });
    await cards.loadMade();
    UI.acts.cardRenew(M);
    assert.equal(S.cw.reach, "public");
    assert.ok(!plain(str(UI.modals.cardnew().b)).includes(NEW_LINK));
    // A group card: kind group, the same group.
    const G = "cd".repeat(32);
    keep({ schema_version: 2, swarm_public_key: G, weight_hash: H1 });
    await cards.loadMade();
    UI.acts.cardRenew(M);
    assert.equal(S.cw.reach, "group"); assert.equal(S.cw.group, G);
    // An expired key card no longer works: preselected, but no "keeps working".
    keep({ schema_version: 3, holder_key: "ab".repeat(32), signed_at: Date.now() - 40 * 86400000, expires_at: Date.now() - 86400000 });
    await cards.loadMade();
    UI.acts.cardRenew(M);
    assert.equal(S.cw.reach, "holder");
    assert.ok(!plain(str(UI.modals.cardnew().b)).includes(NEW_LINK));
  } finally {
    mk.sharePolicy = savedPolicy; mk.madeOutOfDate = undefined; S.modal = null; S.cw = { ...S.cw, model: "", reach: "", group: "", renewHolder: false };
    await live.refreshPolicy();
  }
});
test("My cards: tool-calling alone has its own wording; 'Not working now' wins over 'Out of date'", async () => {
  // Flagged only when the card says supported and this computer's engine now says not supported
  // (review finding 4); the maker's own screen may say "not supported", nobody else's does.
  mk.cardToolCalling = "supported";
  mk.madeOutOfDate = { [M]: { out_of_date: ["tool_calling"], now: { tool_calling: "not_supported" } } };
  await madeOne();
  mk.cardToolCalling = undefined;
  let page = plain(str(UI.screens.cards()));
  assert.match(page, />Out of date: tool-calling for this model changed since the card was made<\/span>/);
  const d = plain(str(UI.drawers.card(M).b));
  assert.match(d, /<b>Tool-calling:<\/b> the card says supported; this computer now says not supported\./);
  // The model isn't shared now: the card doesn't work, which is said instead.
  mk.sharePolicy = { ...mk.sharePolicy, mode: "list", models: [] };
  await live.refreshPolicy(); await live.refreshState();
  page = plain(str(UI.screens.cards()));
  assert.match(page, /Not working now: /);
  assert.doesNotMatch(page, /data-ek="out-of-date"/);
  mk.sharePolicy = { ...mk.sharePolicy, mode: "all" };
  await live.refreshPolicy(); await live.refreshState();
  // An expired card is never marked (the mock, like the backend, leaves it out).
  assert.equal(cards.outOfDateWords([]), "");
  assert.equal(cards.outOfDateWords(["description", "tool_calling"]), "Out of date: this model's files changed since the card was made");
  mk.madeOutOfDate = undefined;
});

test("A card you added: a warning when its computer now describes the model differently, with what differs; never blocked", async () => {
  mk.cardToolCalling = "supported";
  const card = (await call("export_card", { model: M })).card;
  card.weight_hash = H1;
  mk.importedCards = [card];
  mk.cardDrift = [];
  await live.refreshStatus();
  await UI.boot.find((f) => f.name === "loadCards")();
  S.screen = "cards"; S.cardTab = "received";
  let page = plain(str(UI.screens.cards()));
  assert.doesNotMatch(page, /Described differently now/);
  let d = plain(str(UI.drawers.cardin(card.model_id).b));
  assert.doesNotMatch(d, /describes this model differently/);
  // What another computer says never carries "not supported" (review finding 2), so tool-calling is
  // never among the differences a holder is shown.
  mk.cardDrift = [{ libp2p_peer_id: card.libp2p_peer_id, model_id: card.model_id, signed_at: card.signed_at, differs: ["fingerprint"], now: { weight_hash: H2 }, seen_at_ms: Date.now() }];
  await live.refreshStatus();
  page = plain(str(UI.screens.cards()));
  assert.match(page, /data-ek="drift" title="This computer now describes this model differently from the card you hold\.">Described differently now<\/span>/);
  d = plain(str(UI.drawers.cardin(card.model_id).b));
  assert.match(d, /<b>This computer now describes this model differently from the card you hold\.<\/b>/);
  assert.match(d, new RegExp(`<b>Weights fingerprint:</b> the card says <span class="mono" style="overflow-wrap:anywhere" title="${H1}">11111111…</span>; now <span class="mono" style="overflow-wrap:anywhere" title="${H2}">22222222…</span>\\.`));
  assert.doesNotMatch(d, /<b>Tool-calling:/, "only the facts that differ");
  assert.doesNotMatch(d, /not supported/);
  assert.match(d, /Both are the sharer's own statements\. Requests still go to it\./);
  assert.match(str(UI.drawers.cardin(card.model_id).f), /data-act="useModel"/, "Chat is still offered");
  // A warning for another card from that computer (another signed_at) isn't this card's.
  mk.cardDrift[0].signed_at = card.signed_at + 1;
  await live.refreshStatus();
  assert.doesNotMatch(plain(str(UI.drawers.cardin(card.model_id).b)), /describes this model differently/);
  mk.cardDrift = undefined; mk.importedCards = []; mk.cardToolCalling = undefined;
});

test("Tool-calling is shown wherever a card's capability is: supported, or not stated (never 'not supported')", async () => {
  // A card can't say anything else (the backend refuses one that does); the page never words it either.
  assert.equal(cards.toolWords({ capability: { tool_calling: "not_supported" } }), "not stated");
  assert.equal(cards.toolWords({ capability: { tool_calling: "not_reported" } }), "not stated");
  for (const [tc, words] of [["supported", "supported"], [undefined, "not stated"]]) {
    mk.cardToolCalling = tc;
    const card = (await call("export_card", { model: M })).card;
    assert.equal(cards.toolWords(card), words);
    mk.importedCards = [card];
    await UI.boot.find((f) => f.name === "loadCards")();
    const d = plain(str(UI.drawers.cardin(card.model_id).b));
    assert.match(d, new RegExp(`<dt>Tool-calling</dt><dd>${words}`), `added card: ${words}`);
    if (tc) assert.match(d, /<dt>Tool-calling<\/dt><dd>[^<]*<span class="dim">\(the sharer's own statement\)<\/span>/);
    // My cards' details.
    localStorage.setItem("oh_mock_made_cards", JSON.stringify([{ card, magnet: "openhydra:card:x", made_at_ms: Date.now() }]));
    await cards.loadMade();
    assert.match(plain(str(UI.drawers.card(M).b)), new RegExp(`<dt>Tool-calling</dt><dd>${words}`), `my card: ${words}`);
  }
  // The check of a card being added (Add a card, and the arrival dialog, draw the same facts).
  mk.cardToolCalling = "supported";
  S.ca = { src: "paste", text: "openhydra:card:pub.mock", stage: "", file: "", err: "", more: "", busy: false };
  S.modal = { name: "cardadd" };
  await UI.acts.cardVerify();
  const m = plain(str(UI.modals.cardadd().b));
  assert.match(m, /Signature valid/);
  assert.match(m, /<dt>Tool-calling<\/dt><dd>supported <span class="dim">\(the sharer's own statement\)<\/span>/);
  mk.cardToolCalling = undefined; mk.importedCards = []; S.modal = null;
  localStorage.setItem("oh_mock_made_cards", "[]");
});
