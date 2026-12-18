// Prices (x402 quotes; nothing is charged in this version): the price arithmetic the page shares
// with the agent, the Share screen's price editor and payout address, what the Models page says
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
  assert.equal(P.priceWords({ in: 100000, out: 300000 }), "$0.10 in · $0.30 out");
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
  assert.match(page, /<th title="[^"]*Nothing is charged yet[^"]*">Price<\/th>/);
  assert.match(page, new RegExp(`data-act="modal" data-arg="price\\|${MODEL}"[^>]*>Free<`), "free until a price is set");
  assert.match(page, /Nothing is charged yet/);
  assert.match(page, /Where you would be paid/);

  let dlg = modal("price", MODEL);
  assert.match(dlg, /Nothing is charged yet/, "the dialog says no money moves");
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
  assert.match(page, /\$0\.10 in · \$0\.30 out/);
  // The dialog opens on the saved price, and can clear it.
  dlg = modal("price", MODEL);
  assert.equal(S.priceForm.in, "0.10");
  assert.match(dlg, /data-act="priceFree"/);
  await UI.acts.priceFree(MODEL);
  assert.deepEqual(mk.prices.models, {});
  assert.equal(P.ownPriceOf(MODEL), null);
});

test("the payout address is an address on Base, or nothing", async () => {
  let dlg = modal("payto");
  assert.match(dlg, /never asks for a key or a recovery phrase/);
  S.payAddr = "0x1234";
  await UI.acts.paySave();
  assert.match(S.payErr, /isn't an address on Base/);
  assert.equal(mk.prices.pay_to, null);
  S.payAddr = " 0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913 ";
  await UI.acts.paySave();
  assert.equal(mk.prices.pay_to, "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913");
  S.screen = "share"; S.shareTab = "models";
  assert.match(draw(UI.screens.share), /0x833589…A02913/);
  dlg = modal("payto");
  assert.match(dlg, /data-act="payClear"/);
  await UI.acts.payClear();
  assert.equal(mk.prices.pay_to, null);
});

test("Models: each model shows what its computers ask, and the cap marks the dear ones", async () => {
  P.resetPrices(); await P.loadOwnPrices();
  S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table"; S.mf.sort = "usdc";
  draw(UI.screens.models);            // the first draw asks the gateway for prices
  await settle(); await settle();
  let page = draw(UI.screens.models);
  assert.match(page, />Price<\/th>/);
  assert.match(page, />\$0\.15 \/ \$0\.60</, "qwen2.5:7b: its one computer's price");
  assert.match(page, /\$0\.15 in · \$0\.60 out/, "spelled out on hover");
  // tinyllama has two computers and one states a price: free, or the price from that one.
  assert.match(page, />Free<\/span><div class="xs dim"[^>]*>or <span[^>]*>\$0\.02 \/ \$0\.04<\/span> from 1 of 2</);
  assert.match(page, /Nothing is charged yet/);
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
  assert.match(details, /<dt>Price<\/dt><dd><span class="num">\$0\.15 in · \$0\.60 out<\/span>/);
  assert.match(details, /nothing is charged yet/);
  assert.match(details, /<th class="n" title="[^"]*">Price<\/th>/);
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
  assert.doesNotMatch(page, /\$0\.15/);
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
  assert.match(dlg, /Nothing is charged yet/);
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
  assert.match(shown, /\$0\.20 in · \$0\.80 out/, "the made card shows its price");
  // Cleared again: the next card for the model is free.
  await P.setOwnPrice(MODEL, null);
  assert.ok(cards);
});
