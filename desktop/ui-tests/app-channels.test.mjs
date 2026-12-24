// Payment channels (Wallet › Payment channels): setting them up, opening, topping up and closing a
// channel, and what a computer that is paid through channels sees. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-channels.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const C = await import("../ui/app/s-channels.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState();
const mk = globalThis.window.__ohMock;
const draw = () => markupString(html`${UI.screens.wallet()}`);
const modal = (name, arg) => { S.modal = { name, arg }; const m = UI.modals[name](arg); return markupString(html`${m.t}${m.b}${m.f}`); };
const until = async (ok, ms = 2000) => { const end = Date.now() + ms; while (!ok()) { if (Date.now() > end) throw new Error("timed out"); await new Promise((r) => setTimeout(r, 5)); } };

test("the providers offering channels are read from the price list", () => {
  const prices = { models: {
    a: { offers: [{ provider: "p1", input_micros: 20000000, output_micros: 20000000, channels: { min_deposit: "1000000", network: "n" } }, { provider: "p2", channels: null }] },
    b: { offers: [{ provider: "p1", input_micros: 100000, output_micros: 300000, channels: { min_deposit: "1000000", network: "n" } }] },
  } };
  assert.deepEqual(C.channelOffers(prices), [{ provider: "p1", models: ["a", "b"], min: 1000000, network: "n", prices: { a: { in: 20000000, out: 20000000 }, b: { in: 100000, out: 300000 } } }]);
  assert.deepEqual(C.channelOffers(null), []);
});

test("the settings form is checked before it is saved", () => {
  const f = { enabled: true, network: "devnet", rpc: " https://x ", wallet: "", min_deposit: "1.00", claim_at: "0.10", grace_h: "24" };
  assert.equal(C.formToSettings(f), null);
  assert.match(f.err, /keypair file/);
  f.wallet = "/k.json"; f.min_deposit = "lots";
  assert.equal(C.formToSettings(f), null);
  assert.match(f.err, /plain USDC/);
  f.min_deposit = "1.00"; f.grace_h = "0.1";
  assert.equal(C.formToSettings(f), null);
  assert.match(f.err, /15 minutes to 30 days/);
  f.grace_h = "24";
  assert.deepEqual(C.formToSettings(f), { enabled: true, network: "devnet", rpc: "https://x", wallet: "/k.json", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 });
  assert.equal(C.formToSettings({ ...f, wallet: "" }, true).enabled, false, "switching off needs nothing else");
});

test("Wallet › Payment channels: set up, open, top up and close a channel", async () => {
  S.screen = "wallet"; S.walletTab = "channels";
  await C.load();
  let page = draw();
  assert.match(page, /Payment channels/);
  assert.match(page, /Set up payment channels/, "off until set up");
  assert.match(page, /Test network|devnet/);

  // Set up: the stand-in refuses a wallet that isn't a keypair file, then takes one.
  let dlg = modal("chset");
  assert.match(dlg, /Wallet keypair file/);
  S.chForm.wallet = "/Users/me/wallet.txt";
  await UI.acts.chSave();
  assert.match(S.chForm.err, /can't read the wallet file/);
  S.chForm.wallet = "/Users/me/.config/solana/id.json";
  await UI.acts.chSave();
  assert.equal(S.modal, null, "saved: the dialog closes");
  assert.equal(mk.channels.enabled, true);
  await C.load();
  page = draw();
  assert.match(page, /7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU/, "the wallet's address");
  assert.match(page, /20\.00 USDC/, "and what it holds");
  assert.match(page, /No channels yet/);
  assert.match(page, /1 provider you know of takes payment through channels/);

  // Open: too little is refused with the provider's minimum; then a channel with 5.00 in it.
  dlg = modal("chopen");
  assert.match(dlg, /Open a payment channel/);
  assert.match(dlg, /at least 1\.00 USDC/);
  S.chOpenForm.amount = "0.50";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, "This provider opens channels with at least 1.00 USDC.", "the provider's minimum, in USDC");
  S.chOpenForm.amount = "5";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, "", "opened");
  assert.equal(S.modal, null);
  await C.load();
  page = draw();
  assert.match(page, /5\.00 USDC/);
  assert.match(page, /Top up/);
  assert.equal(mk.walletUsdc, 15_000_000);

  // Top up the same channel.
  const seller = mk.payChannels[0].seller;
  dlg = modal("chopen", seller);
  assert.match(dlg, /Top up a channel/);
  S.chOpenForm.amount = "1";
  await UI.acts.chOpen();
  assert.equal(mk.payChannels[0].deposit, 6_000_000);
  await C.load();
  assert.match(draw(), /6\.00 USDC/);

  // Close: asked first (once the chain says what the provider has claimed); the rest comes back.
  const closing = UI.acts.chClose(seller);
  await until(() => S.confirm);
  assert.match(S.confirm.body, /6\.00 USDC comes back/);
  UI.acts.confirmYes();
  await closing;
  assert.deepEqual(mk.payChannels, []);
  assert.equal(mk.walletUsdc, 20_000_000);
});

test("a computer paid through channels sees what it earned and what is left to claim", async () => {
  mk.sellerChannels = [{ channel: "65yx5VXWX4ZC1jMkVxG1gC8dLgxmxYihX4d7SUAsmvtz", payer: "p", buyer: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", charged: 1_396_000, deposit: 100_000_000, claimed: 396_000, status: "open" }];
  await C.load();
  const page = draw();
  assert.match(page, /Being paid/);
  assert.match(page, /1\.396 USDC/, "earned");
  assert.match(page, /1\.00 USDC to claim/);
  assert.match(page, /Open/);
});

// ── UX batch, 23 Dec (devnet test A2, A3, A5–A8) ──

test("the open dialog states each model's rate in USDC per 1M tokens, in and out, and what the deposit buys", async () => {
  mk.payChannels = [];
  S.screen = "wallet"; S.walletTab = "channels";
  C.resetChannelPrices();
  await C.load();
  const dlg = modal("chopen");
  assert.match(dlg, /qwen2\.5:7b<\/span>: 0\.15 in \/ 0\.60 out USDC per 1M tokens/, "the rate, not “Its priced models”");
  assert.doesNotMatch(dlg, /\$/, "no dollar sign: it is USDC");
  // The deposit as typed (or the minimum): about how many tokens it buys at the dearer rate, said to be an estimate.
  assert.match(dlg, /1\.00 USDC buys about 1\.7 million tokens at this rate\. An estimate\./);
  S.chOpenForm.amount = "5";
  const again = UI.modals.chopen();   // the same dialog, redrawn as it is typed in
  assert.match(markupString(html`${again.b}`), /5\.00 USDC buys about 8\.3 million tokens at this rate/);
  // The provider pays the rent, which comes back.
  assert.match(dlg, /The provider pays the network fee and the channel's rent \(about 0\.0017 SOL\), which it gets back when the channel closes\./);
  // The estimate's arithmetic: every token at the dearer side; nothing to say with no rate.
  assert.equal(C.openEstimate({ prices: { m: { in: 20_000_000, out: 20_000_000 } } }, 1_000_000), "1.00 USDC buys about 50,000 tokens at this rate. An estimate.");
  assert.equal(C.openEstimate({ prices: { a: { in: 1_000_000, out: 2_000_000 }, b: { in: 20_000_000, out: 20_000_000 } } }, 1_000_000), "1.00 USDC buys about 50,000 tokens at its dearest rate. An estimate.");
  assert.equal(C.openEstimate({ prices: {} }, 1_000_000), "");
  assert.equal(C.openEstimate({ prices: { m: { in: 0, out: 0 } } }, 1_000_000), "");
});

test("the rent a channel locks is the chain's figure, said to come back, never the old 0.0047 SOL", async () => {
  await C.load();
  let dlg = modal("chset");
  assert.match(dlg, /You pay each channel(&#39;|')s rent, about 0\.0017 SOL\. It comes back when the channel closes\./);
  assert.doesNotMatch(dlg, /0\.0047/);
  mk.openRent = 2_000_000;   // another figure from the chain is shown as read
  await C.load();
  assert.match(modal("chset"), /about 0\.0020 SOL/);
  delete mk.openRent;
  assert.equal(C.OPEN_RENT_LAMPORTS, 988_800 + 754_475, "the fallback: today's devnet and mainnet rent for the two accounts");
  await C.load();
});

test("just after channels are switched on, the tab looks for providers instead of saying there are none", async () => {
  mk.payChannels = [];
  // The gateway has just started and heard from no provider: it answers `refreshing` with nothing.
  mk.pricesLearning = 1;
  C.resetChannelPrices();
  await C.load();
  let page = draw();
  assert.ok(C.lookingForProviders());
  assert.match(page, /Looking for providers/);
  assert.doesNotMatch(page, /No provider you know of/, "not the empty message while it is still asking");
  // Its next answer has the priced provider: the tab asks again by itself and offers to open.
  await until(() => !C.lookingForProviders(), 5000);
  page = draw();
  assert.match(page, /Open a channel/);
  assert.match(page, /1 provider you know of takes payment through channels/);
  // A finished check that found none says so.
  mk.noPrices = true;
  C.resetChannelPrices();
  await C.load();
  assert.match(draw(), /No provider you know of takes payment through channels yet/);
  delete mk.noPrices;
  C.resetChannelPrices();
  await C.load();
});

test("coming back to the tab keeps the last figures, marked as updating, until the new ones are read", async () => {
  mk.payChannels = [{ seller: "12D3KooWEzegXr4qcjEW3WT", channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", deposit: 1_000_000, spent: 0, remaining: 1_000_000, atRisk: 0 }];
  await C.load();
  mk.payChannels[0].spent = 4_100; mk.payChannels[0].remaining = 995_900;
  mk.channelsDelayMs = 40; mk.walletDelayMs = 80;
  const reading = C.load();
  await new Promise((r) => setTimeout(r, 10));
  let page = draw();
  assert.match(page, /Updating…/);
  assert.match(page, /1\.00 USDC<\/td><td class="n">—/, "the last figures stay");
  // The channels (from the local API) show before the wallet (from the Solana network) is read.
  await new Promise((r) => setTimeout(r, 50));
  page = draw();
  assert.match(page, /0\.0041 USDC/);
  const paying = page.slice(page.indexOf("<h3>Paying</h3>"));
  assert.doesNotMatch(paying.slice(0, paying.indexOf("</div>")), /Updating…/, "the channels are read");
  assert.match(page.slice(page.indexOf("<h3>Wallet</h3>"), page.indexOf("<h3>Paying</h3>")), /Updating…/, "the wallet is still being read");
  await reading;
  assert.doesNotMatch(draw(), /Updating…/);
  delete mk.channelsDelayMs; delete mk.walletDelayMs;
});

test("closing a channel shows Closing… with the row's buttons off, and the question says what was claimed", async () => {
  const seller = "12D3KooWEzegXr4qcjEW3WT";
  mk.payChannels = [{ seller, channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", deposit: 1_000_000, spent: 4_100, remaining: 995_900, atRisk: 0, claimed: 4_100 }];
  mk.walletUsdc = 18_994_500;
  await C.load();
  mk.closeDelayMs = 60;
  const closing = UI.acts.chClose(seller);
  await until(() => S.confirm);
  // The devnet test's case (A8): it had claimed a minute before, so it doesn't "still have to".
  assert.equal(S.confirm.body, "The provider has already claimed what you've spent (0.0041 USDC). 0.9959 USDC comes back to your wallet. You can open a new channel any time.");
  UI.acts.confirmYes();
  await until(() => /Closing…/.test(draw()));
  const page = draw();
  assert.match(page, /<button class="btn sm out" data-act="modal" data-arg="chopen\|12D3KooWEzegXr4qcjEW3WT" disabled>Top up<\/button>/);
  assert.match(page, /data-act="chClose" data-arg="12D3KooWEzegXr4qcjEW3WT" disabled><span class="spin"><\/span>Closing…/);
  assert.equal(UI.acts.chClose(seller) instanceof Promise ? await UI.acts.chClose(seller) : UI.acts.chClose(seller), false, "a second click does nothing");
  await closing;
  assert.doesNotMatch(draw(), /Closing…/);
  assert.deepEqual(mk.payChannels, []);
  delete mk.closeDelayMs;
});

test("the close question's first sentence follows what the chain says was claimed", () => {
  const c = (spent, claimed) => ({ spent, claimed, remaining: 1_000_000 - spent });
  assert.match(C.closeWords(c(4_100, 4_100)), /^The provider has already claimed what you've spent \(0\.0041 USDC\)\. 0\.9959 USDC comes back/);
  assert.match(C.closeWords(c(4_100, 0)), /^The provider will claim what you've spent \(0\.0041 USDC\) as the channel closes\./);
  assert.match(C.closeWords(c(4_100, 2_000)), /^The provider has claimed 0\.002 USDC of what you've spent \(0\.0041 USDC\), and will claim the rest as the channel closes\./);
  assert.match(C.closeWords(c(4_100, null)), /^The provider claims what you've spent \(0\.0041 USDC\), if it hasn't already\./, "the chain couldn't be read");
  assert.match(C.closeWords(c(0, 0)), /^Nothing has been spent from it\. 1\.00 USDC comes back to your wallet\./);
});
