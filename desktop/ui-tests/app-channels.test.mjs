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

test("the providers offering channels are read from the price list", () => {
  const prices = { models: {
    a: { offers: [{ provider: "p1", channels: { min_deposit: "1000000", network: "n" } }, { provider: "p2", channels: null }] },
    b: { offers: [{ provider: "p1", channels: { min_deposit: "1000000", network: "n" } }] },
  } };
  assert.deepEqual(C.channelOffers(prices), [{ provider: "p1", models: ["a", "b"], min: 1000000, network: "n" }]);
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
  assert.match(S.chOpenForm.err, /at least 1000000/);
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

  // Close: asked first; the rest comes back.
  const closing = UI.acts.chClose(seller);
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
