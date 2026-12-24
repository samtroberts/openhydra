// Payment channels, fix round 11 (R9-2, review 9, 24 Dec 2026): an open names the prices its dialog
// showed, so the agent refuses it (`price_rose`) when the provider's price is above them now, not only
// above the quote this device held at the click. Against the preview's stand-in backend. Run with
// `node --test desktop/ui-tests/app-channels-shown-price-1224.test.mjs`.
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
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const modal = (name, arg) => { S.modal = { name, arg }; const m = UI.modals[name](arg); return plain(markupString(html`${m.t}${m.b}${m.f}`)); };
const SELLER = "12D3KooWEzegXr4qcjEW3WT";

mk.channels = { enabled: true, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "/Users/me/.config/solana/id.json", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
S.screen = "wallet"; S.walletTab = "channels";
const fresh = async () => { C.resetChannelPrices(); C.resetPendingWatch(); await C.load(); C.resetPendingWatch(); };

test("an open sends the prices its dialog showed, and a price above them since is refused with the new one", async () => {
  mk.payChannels = []; delete mk.qwenPrice; delete mk.openArgs;
  await fresh();
  let dlg = modal("chopen", SELLER);
  assert.match(dlg, /qwen2\.5:7b<\/span>: 0\.15 in \/ 0\.60 out/, "the dialog shows 0.15 / 0.60");
  // The provider raises its price after the dialog was drawn, before the click.
  mk.qwenPrice = { in: 150_000, out: 900_000 };
  S.chOpenForm.amount = "2";
  await UI.acts.chOpen();
  assert.deepEqual(mk.openArgs, { provider: SELLER, amount: "2.00", shownPrices: { "qwen2.5:7b": { input_micros: 150_000, output_micros: 600_000 } } }, "what the dialog showed goes with the open");
  assert.equal(S.chOpenForm.err, "That provider's price for qwen2.5:7b rose to 0.15 in, 0.90 out USDC per million tokens since it was shown (0.15 in, 0.60 out); nothing was signed: look at the new price and open the channel again.");
  assert.deepEqual(mk.payChannels, [], "nothing opened");
  // The list is read again: the dialog now shows the new price, and an open at it goes through.
  await C.load();
  dlg = modal("chopen", SELLER);
  assert.match(dlg, /qwen2\.5:7b<\/span>: 0\.15 in \/ 0\.90 out/);
  S.chOpenForm.amount = "2";
  await UI.acts.chOpen();
  assert.deepEqual(mk.openArgs.shownPrices, { "qwen2.5:7b": { input_micros: 150_000, output_micros: 900_000 } });
  assert.equal(S.chOpenForm.err, "");
  assert.equal(mk.payChannels.length, 1, "opened");
  // A top-up pins no price, so it names none.
  await C.load();
  modal("chopen", SELLER);
  S.chOpenForm.amount = "1";
  await UI.acts.chOpen();
  assert.deepEqual(mk.openArgs, { provider: SELLER, amount: "1.00" }, "a top-up: no shown prices");
  assert.equal(mk.payChannels[0].deposit, 3_000_000);
  delete mk.qwenPrice;
});
