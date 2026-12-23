// Prices (x402 quotes; nothing is charged in this version): the price arithmetic the page shares
// with the agent, the Share screen's price editor and where it says you are paid, what the Models page says
// each computer asks (and the price cap), and a price on a card. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-prices.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const P = await import("../ui/app/prices.js");

test("a price is read and written as the agent does", () => {
  // agent/src/prices.rs parse_usdc / format_usdc: the same answers here.
  for (const [text, micros] of [["0.10", 100000], ["0.1", 100000], [".5", 500000], ["1", 1000000], ["2.", 2000000], ["0.000001", 1], ["1000", 1000000000], ["", 0], ["  0.30 ", 300000]]) {
    assert.equal(P.parseUsdc(text), micros, JSON.stringify(text));
  }
  for (const bad of ["-1", "1e3", "1,000", "0.0000001", "1000.000001", "1001", "abc", "1.2.3", "$1", "+1", "0x10", "."]) {
    assert.equal(P.parseUsdc(bad), null, JSON.stringify(bad));
  }
  for (const [micros, text] of [[100000, "0.10"], [300000, "0.30"], [1, "0.000001"], [1000000, "1.00"], [1250000, "1.25"], [0, "0.00"], [20000, "0.02"], [1000000000, "1000.00"]]) {
    assert.equal(P.fmtUsdc(micros), text);
    assert.equal(P.parseUsdc(text), micros, "and back");
  }
  // U3 (devnet test A5): USDC, per million tokens, input and output, never a dollar sign.
  assert.equal(P.priceWords({ in: 100000, out: 300000 }), "0.10 in / 0.30 out USDC per 1M tokens");
  assert.equal(P.priceWords({ in: 20000000, out: 20000000 }), "20.00 in / 20.00 out USDC per 1M tokens");
  assert.equal(P.priceShort({ in: 100000, out: 300000 }), "0.10 in / 0.30 out", "a table cell, under a heading that gives the unit");
  assert.equal(P.PRICE_UNIT, "USDC per 1M tokens");
  assert.equal(P.usd(840), "0.00084 USDC");
  // What a deposit buys, about: every token at the dearer side.
  assert.equal(P.tokensFor(1000000, { in: 20000000, out: 20000000 }), 50000);
  assert.equal(P.tokensFor(1000000, { in: 100000, out: 300000 }), 3333333);
  assert.equal(P.tokensFor(1000000, { in: 0, out: 0 }), null);
  assert.equal(P.aboutTokens(3333333), "about 3.3 million");
  assert.equal(P.aboutTokens(50000), "about 50,000");
  assert.equal(P.aboutTokens(1234), "about 1,234");
  assert.equal(P.dearest({ in: 100000, out: 300000 }), 300000);
  assert.ok(P.isFree(null) && P.isFree({ in: 0, out: 0 }) && !P.isFree({ in: 0, out: 1 }));
  // The page's rule is the agent's rule: the same pattern of digits, one point, six places.
  const rs = readFileSync(new URL("../../agent/src/prices.rs", import.meta.url), "utf8");
  assert.match(rs, /pub const MAX_PRICE_MICROS: u64 = 1_000 \* 1_000_000;/, "the same ceiling as MAX_MICROS");
  assert.equal(P.MAX_MICROS, 1000 * 1000000);
});

// The screens.
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
await reread();
const mk = globalThis.window.__ohMock;
const draw = (f, arg) => markupString(html`${f(arg)}`);
const settle = () => new Promise((r) => setTimeout(r, 0));
const modal = (name, arg) => { S.modal = { name, arg }; const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };
const MODEL = "tinyllama:latest";

test("Share › Models: a model's price is set, shown, and made free again", async () => {
  S.screen = "share"; S.shareTab = "models";
  let page = draw(UI.screens.share);
  assert.match(page, /<th title="[^"]*Nothing is charged unless payment channels are on[^"]*">Price<div class="xs dim"[^>]*>USDC per 1M tokens<\/div><\/th>/);
  assert.match(page, new RegExp(`data-act="modal" data-arg="price\\|${MODEL}"[^>]*>Free<`), "free until a price is set");
  assert.match(page, /Charged only with payment channels/);
  assert.match(page, /How you are paid/);

  let dlg = modal("price", MODEL);
  assert.match(dlg, /Charged only with payment channels\./, "the dialog says no money moves");
  assert.doesNotMatch(dlg, /Make it free/, "nothing to clear yet");
  // A slip is refused with a sentence, and nothing is saved.
  S.priceForm.in = "ten"; S.priceForm.out = "0.30";
  await UI.acts.priceSave(MODEL);
  assert.match(S.priceForm.err, /plain decimals/);
  assert.deepEqual(mk.prices.models, {});
  // A price saves to the prices file the provider reads.
  S.priceForm.in = "0.1"; S.priceForm.out = "0.30";
  await UI.acts.priceSave("0.30");   // Enter in a field passes the field's text: the open dialog names the model
  assert.deepEqual(mk.prices.models[MODEL], { in_per_mtok: "0.10", out_per_mtok: "0.30" });
  assert.equal(S.modal, null, "the dialog closes");
  assert.deepEqual(P.ownPriceOf(MODEL), { in: 100000, out: 300000 });
  page = draw(UI.screens.share);
  assert.match(page, />0\.10 in \/ 0\.30 out</, "in the row, under the heading's unit");
  assert.match(page, /title="0\.10 in \/ 0\.30 out USDC per 1M tokens\./, "spelled out on hover");
  // The dialog opens on the saved price, and can clear it.
  dlg = modal("price", MODEL);
  assert.equal(S.priceForm.in, "0.10");
  assert.match(dlg, /data-act="priceFree"/);
  await UI.acts.priceFree(MODEL);
  assert.deepEqual(mk.prices.models, {});
  assert.equal(P.ownPriceOf(MODEL), null);
});

// Owner, 19 Dec 2026: the Prices address on Base is gone. The panel points to Payment channels, whose
// "Pay out to" is where priced answers are paid, on Solana.
test("Prices asks for no address: it points to Wallet › Payment channels, on Solana", async () => {
  S.screen = "share"; S.shareTab = "models";
  let page = draw(UI.screens.share);
  assert.doesNotMatch(page, /Where you would be paid|Add an address|data-arg="payto"/);
  assert.doesNotMatch(page, /\bBase\b/);
  assert.match(page, /How you are paid/);
  // One line in view, and the state that must be acted on; the whole sentence behind its More (20 Dec 2026).
  assert.match(page, /<div class="setline">Paid in USDC on Solana, through payment channels\. <button class="lnk setmore" id="mb-share-prices-paid"[\s\S]*?<\/button><\/div><div>Payment channels are off now\.<\/div><div class="setfull" id="more-share-prices-paid" hidden>Priced answers are paid in USDC on Solana, through payment channels, to the address under Wallet › Payment channels › “Pay out to”\.<\/div>/);
  assert.match(page, /data-act="go" data-arg="wallet\|walletTab=channels">Open Payment channels</);
  assert.equal(UI.modals.payto, undefined, "no address dialog");
  assert.equal(UI.acts.paySave, undefined);
  assert.equal(UI.acts.payClear, undefined);
  // The button opens the tab.
  UI.acts.go("wallet|walletTab=channels");
  assert.equal(S.screen, "wallet");
  assert.equal(S.walletTab, "channels");
  // With channels on, the "off" words go.
  const ch = await import("../ui/app/s-channels.js");
  mk.channels = { ...(await call("channel_settings")), enabled: true, wallet: "/k.json" };
  await ch.load();
  S.screen = "share"; S.shareTab = "models";
  page = draw(UI.screens.share);
  assert.match(page, /Wallet › Payment channels › “Pay out to”\./);
  assert.doesNotMatch(page, /Payment channels are off now/);
  mk.channels = { ...mk.channels, enabled: false };
  await ch.load();
  // An address a file from an earlier build still holds is never sent back, and the next save drops it.
  mk.prices = { version: 1, pay_to: "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", models: {} };
  await P.loadOwnPrices();
  await P.setOwnPrice(MODEL, { in: 100000, out: 300000 });
  assert.equal("pay_to" in mk.prices, false);
  await P.setOwnPrice(MODEL, null);
});

test("Models: each model shows what its computers ask, and the cap marks the dear ones", async () => {
  P.resetPrices(); await P.loadOwnPrices();
  S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table"; S.mf.sort = "usdc";
  draw(UI.screens.models);            // the first draw asks the gateway for prices
  await settle(); await settle();
  let page = draw(UI.screens.models);
  assert.match(page, />Price<div class="xs dim"[^>]*>USDC per 1M tokens<\/div><\/th>/);
  assert.match(page, />0\.15 in \/ 0\.60 out</, "qwen2.5:7b: its one computer's price");
  assert.match(page, /0\.15 in \/ 0\.60 out USDC per 1M tokens/, "spelled out on hover");
  assert.doesNotMatch(page, /\$0\./, "no dollar sign");
  // tinyllama has two computers and one states a price: free, or the price from that one.
  assert.match(page, />Free<\/span><div class="xs dim"[^>]*>or <span[^>]*>0\.02 in \/ 0\.04 out<\/span> from 1 of 2</);
  assert.match(page, /Nothing is charged unless payment channels are on/);
  // (9 Dec: the notes under the Models list were removed at the owner's request; app-partly-1-10.test.mjs R5.)
  assert.doesNotMatch(page, /over your cap/);
  // Lowest price first: a model someone shares for nothing sorts before a priced one.
  assert.ok(page.indexOf("tinyllama") < page.indexOf("qwen2.5"), "sorted by lowest price");

  // A cap below qwen2.5:7b's dearer side marks it; tinyllama (free from one computer) is never marked.
  modal("pricecap");
  S.capText = "0.5x";
  await UI.acts.capSave();
  assert.match(S.capErr, /plain decimals/);
  S.capText = "0.50";
  await UI.acts.capSave();
  assert.equal(mk.saved.max_price_per_mtok, "0.50");
  assert.equal(P.capMicros(), 500000);
  page = draw(UI.screens.models);
  assert.equal((page.match(/over your cap/g) || []).length, 1, "only the model that can't be had under the cap");
  // The model's details: the price as a fact, and per computer.
  const d = UI.drawers.model("qwen2.5:7b");
  const details = markupString(html`${d.h}${d.b}`);
  assert.match(details, /<dt>Price<\/dt><dd><span class="num">0\.15 in \/ 0\.60 out USDC per 1M tokens<\/span>/);
  assert.match(details, /charged only with payment channels on/);
  assert.match(details, /<th class="n" title="[^"]*">Price<div class="xs dim"[^>]*>USDC per 1M tokens<\/div><\/th>/);
  assert.match(details, /over your cap/);
  // No ceiling again.
  modal("pricecap");
  await UI.acts.capSave("clear");
  assert.equal(mk.saved.max_price_per_mtok, "");
  assert.doesNotMatch(draw(UI.screens.models), /over your cap/);
  // With no prices known, every model reads Free.
  mk.noPrices = true; P.resetPrices(); await P.loadOwnPrices();
  draw(UI.screens.models); await settle(); await settle();
  page = draw(UI.screens.models);
  assert.doesNotMatch(page, /0\.15 in/);
  assert.match(page, />Free</);
  mk.noPrices = false; P.resetPrices(); await P.loadOwnPrices();
});

test("a card carries the price typed while making it, and shows a stated price", async () => {
  const cards = await import("../ui/app/s-cards.js");
  await call("start_provider"); await call("confirm_sharing", {}).catch(() => {});
  await reread();
  // The dialog's last step: the price fields are live, not inside the planned block.
  Object.assign(S.cw, { step: 3, model: MODEL, pricedFor: null, consent: true, reach: "public" });   // a public card needs the licence box
  let dlg = modal("cardnew");
  assert.match(dlg, /Price on the card/);
  const planned = dlg.slice(dlg.indexOf('class="planned'));
  assert.ok(dlg.indexOf("Price on the card") < dlg.indexOf('class="planned') || !/Price on the card/.test(planned), "the price isn't in the planned block");
  assert.match(dlg, /Nothing is charged unless payment channels are on/);
  // A slip is refused before anything is made.
  S.cw.pin = "0.2"; S.cw.pout = "lots";
  await UI.acts.cardCreate();
  assert.match(S.cw.perr, /plain decimals/);
  assert.equal(S.cw.step, 3);
  // A price: saved as what this computer asks, and signed into the card.
  S.cw.pout = "0.8";
  await UI.acts.cardCreate();
  assert.equal(S.cw.step, 4, "the card was made");
  assert.deepEqual(mk.prices.models[MODEL], { in_per_mtok: "0.20", out_per_mtok: "0.80" }, "the card's price is what this computer asks");
  const sheet = UI.modals.cardnew();   // drawn again as it stands (opening it afresh starts a new card)
  const shown = markupString(html`${sheet.t}${sheet.b}${sheet.f}`);
  assert.match(shown, /0\.20 in \/ 0\.80 out USDC per 1M tokens/, "the made card shows its price");
  // Cleared again: the next card for the model is free.
  await P.setOwnPrice(MODEL, null);
  assert.ok(cards);
});
