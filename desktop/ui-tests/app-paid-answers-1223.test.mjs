// Paid answers (devnet test of 23 Dec 2026, A1 and A4; mainnet audit U1 and U2): the line under an
// answer paid from a payment channel says what it cost and the tokens it was for each way (the input
// being the chat so far, which the output count alone hid); About this answer and the receipt say
// the same; Wallet › History lists each paid answer with its USDC. An answer that wasn't paid looks
// as it did. A refusal for want of payment (the gateway's 402) is listed for connectors. Against the
// preview's stand-in backend. Run with `node --test desktop/ui-tests/app-paid-answers-1223.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
const schat = await import("../ui/app/s-chat.js");
const state = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const last = () => { const m = state.sessions[state.curChat].m; return [m.length - 1, m[m.length - 1][2]]; };
const chatPage = () => plain(str(UI.screens.chat()));

test("the gateway's payment block is kept with the answer, and only a charge or a pending one counts", () => {
  assert.deepEqual(chats.payOf({ state: "charged", charge_micros: 840, input_tokens: 39, output_tokens: 3, price: { input: 20000000, output: 20000000 } }), { usdc: 840, tin: 39, tout: 3, pin: 20000000, pout: 20000000 });
  // A receipt's charge has the same figures under the agent's own names.
  assert.deepEqual(chats.payOf({ charge_micros: 840, input_tokens: 39, output_tokens: 3, in_per_mtok_micros: 20000000, out_per_mtok_micros: 20000000 }), { usdc: 840, tin: 39, tout: 3, pin: 20000000, pout: 20000000 });
  assert.deepEqual(chats.payOf({ state: "pending", asset: "USDC" }), { pending: true });
  for (const none of [null, undefined, {}, { state: "charged" }, { state: "refunded", charge_micros: 5 }, "840"]) assert.equal(chats.payOf(none), null, JSON.stringify(none));
  assert.equal(schat.payWords({ usdc: 840, tin: 39, tout: 3 }), "0.00084 USDC · 39 tokens in, 3 out");
  assert.equal(schat.payWords({ usdc: 4_100, tin: 1_204, tout: 60 }), "0.0041 USDC · 1,204 tokens in, 60 out");
  assert.match(schat.payTip({ usdc: 840, tin: 39, tout: 3, pin: 20000000, pout: 20000000 }), /^Paid from your payment channel with this peer, at 20\.00 in \/ 20\.00 out USDC per 1M tokens\. Tokens in are your question and the chat before it, which is sent again with each question\.$/);
});

test("an answer whose payment the peer hasn't taken yet isn't shown as paid (P3-1)", () => {
  assert.equal(schat.payWords({ unconfirmed: true, reason: "the provider didn't answer" }), "Payment not taken yet");
  assert.equal(schat.payTip({ unconfirmed: true, reason: "the provider didn't answer" }), "This device signed its payment for this answer, but the peer hasn't taken it yet: the provider didn't answer. This device sends it again until the peer has it.");
  assert.doesNotMatch(schat.payWords({ unconfirmed: true }), /USDC|Paid/);
});

test("under a paid answer: the exact USDC and the tokens each way; About this answer and its receipt agree", async () => {
  UI.acts.newChat(); S.model = "qwen2.5:7b"; mk.receiptDelay = 0;
  mk.payChannels = [{ seller: "12D3KooWEzegXr4qcjEW3WT", channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", deposit: 1_000_000, spent: 0, remaining: 1_000_000, atRisk: 0 }];
  mk.paidAnswers = true;
  await chats.doSend("What is the capital of France? One word.", true);
  let [i, meta] = last();
  // 1 message: 39 tokens in, 42 out, at 20 a million each way: 1,620 micro-USDC.
  assert.deepEqual(meta.pay, { usdc: 1_620, tin: 39, tout: 42, pin: 20_000_000, pout: 20_000_000 });
  S.screen = "chat"; S.adv = false;
  let page = chatPage();
  assert.match(page, /title="Paid from your payment channel with this peer, at 20\.00 in \/ 20\.00 out USDC per 1M tokens\. [^"]*">0\.00162 USDC · 39 tokens in, 42 out<\/span>/, "in view without advanced details");
  // The second question carries the first exchange: its input is larger, and the line says so.
  await chats.doSend("Name three primary colours.", false);
  [i, meta] = last();
  assert.equal(meta.pay.tin, 26 + 13 * 3);
  page = chatPage();
  assert.match(page, /0\.00214 USDC · 65 tokens in, 42 out/);
  // With advanced details the output count isn't said twice.
  S.adv = true;
  assert.doesNotMatch(chatPage(), /42 tokens · /);
  S.adv = false;
  // About this answer: what was paid, at what rate, and the tokens each way; its receipt the same.
  let d = plain(str(UI.drawers.answer(String(i)).b));
  assert.match(d, /<dt>Paid<\/dt><dd class="num">0\.00214 USDC <span class="dim sm">at 20\.00 in \/ 20\.00 out USDC per 1M tokens<\/span><\/dd><dt>Tokens<\/dt><dd class="num">65 in, 42 out<\/dd>/);
  await wait(20);
  d = plain(str(UI.drawers.answer(String(i)).b));
  assert.match(d, /Settled through a payment channel at the peer's price\./);
  assert.match(d, /<h4>Receipt<\/h4><div class="sm">[^<]*<\/div><dl class="kv"><dt>Paid<\/dt><dd class="num">0\.00214 USDC<\/dd><dt>Tokens<\/dt><dd class="num">65 in, 42 out<\/dd>/);
  mk.paidAnswers = false;
});

test("a paid answer whose cost is still being worked out takes it from its receipt", async () => {
  mk.paidAnswers = "pending"; mk.receiptDelay = 0; schat.forgetReceipts();
  await chats.doSend("What is 7 times 8?", false);
  const [i, meta] = last();
  assert.deepEqual(meta.pay, { pending: true });
  S.screen = "chat";
  chatPage();   // the first draw asks for the receipt
  await wait(20);
  assert.match(chatPage(), /0\.00\d+ USDC · \d+ tokens in, 42 out/, "the receipt's charge, once read");
  assert.match(plain(str(UI.drawers.answer(String(i)).b)), /<dt>Paid<\/dt><dd class="num">0\.00\d+ USDC/);
  mk.paidAnswers = false;
});

test("an answer that wasn't paid from a channel looks as it did", async () => {
  mk.paidAnswers = false;
  await chats.doSend("unpaid", false, { model: "tinyllama:latest" });
  const [i, meta] = last();
  assert.equal(meta.pay, undefined);
  S.screen = "chat";
  const page = chatPage();
  const line = page.slice(page.lastIndexOf('<div class="meta">'));
  assert.doesNotMatch(line.slice(0, line.indexOf("</div>")), /USDC/);
  assert.doesNotMatch(plain(str(UI.drawers.answer(String(i)).b)), /<dt>Paid<\/dt>/);
});

test("Wallet › History lists each paid answer with its USDC, its tokens in and out, and a filter", async () => {
  mk.paidRows = [{ ts_ms: Date.now() - 5000, kind: "paid", model: "qwen2.5:0.5b", counterparty: "oh_seller", tokens: 3, credits: 0, input_tokens: 39, usdc_micros: 840 }];
  await live.refreshStatus();
  S.screen = "wallet"; S.walletTab = "history"; S.lf = "all"; S.lq = "";
  let page = plain(str(UI.screens.wallet()));
  assert.match(page, /<th class="n" title="What answers paid from a payment channel cost">USDC<\/th>/);
  assert.match(page, /<span class="pill br" title="An answer paid in USDC from a payment channel, for its tokens in and out at the peer's price">Paid<\/span>/);
  // Its tokens are what it was charged for (39 in + 3 out); no credits; the USDC it cost.
  assert.match(page, /<td class="n" title="39 in, 3 out">42<\/td><td class="n sub">—<\/td><td class="n down">−0\.00084<\/td>/);
  // A credit row has no USDC.
  assert.match(page, /<td class="n sub">—<\/td><\/tr>/);
  // The Paid chip leaves only paid rows.
  S.lf = "paid";
  page = plain(str(UI.screens.wallet()));
  assert.equal((page.match(/<tr class="clk"/g) || []).length, 1);
  // Its details.
  const key = page.match(/data-arg="receipt\|([^"]+)"/)[1];
  const d = UI.drawers.receipt(key);
  const body = plain(str(d.b));
  assert.match(body, /<dt>Tokens<\/dt><dd class="num">39 in, 3 out<\/dd><dt>Paid<\/dt><dd class="num down">0\.00084 USDC<\/dd>/);
  assert.doesNotMatch(body, /recorded by an older version/, "a paid row has no credits by design");
  // The CSV has the USDC.
  let copied = "";
  globalThis.navigator.clipboard = { writeText: async (t) => { copied = t; } };
  await UI.acts.ledgerCsv();
  // A row from before the network was recorded: the network cell is empty, the rest as before.
  assert.match(copied, /^when,what,model,with,name,tokens,credits,usdc,network\n.*,paid,qwen2\.5:0\.5b,oh_seller,,42,,-0\.00084,$/);
  S.lf = "all"; mk.paidRows = [];
});

test("D7: a paid row from the test network reads Paid (test) in its pill, the search and its details, and the CSV names its network", async () => {
  const DEV = "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1", MAIN = "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp";
  mk.paidRows = [
    { ts_ms: Date.now() - 3000, kind: "paid", model: "qwen2.5:0.5b", counterparty: "oh_devnet", tokens: 3, credits: 0, input_tokens: 39, usdc_micros: 840, network: DEV },
    { ts_ms: Date.now() - 4000, kind: "paid", model: "qwen2.5:0.5b", counterparty: "oh_mainnet", tokens: 3, credits: 0, input_tokens: 39, usdc_micros: 840, network: MAIN },
    { ts_ms: Date.now() - 5000, kind: "paid", model: "qwen2.5:0.5b", counterparty: "oh_older", tokens: 3, credits: 0, input_tokens: 39, usdc_micros: 840 },
  ];
  await live.refreshStatus();
  S.screen = "wallet"; S.walletTab = "history"; S.lf = "paid"; S.lq = "";
  let page = plain(str(UI.screens.wallet()));
  assert.equal((page.match(/<tr class="clk"/g) || []).length, 3, "the Paid chip keeps all three");
  assert.equal((page.match(/<span class="pill br" title="An answer paid in test USDC from a payment channel on the test network, for its tokens in and out at the peer's price\. Test USDC isn't real money">Paid \(test\)<\/span>/g) || []).length, 1, "only the devnet row");
  assert.equal((page.match(/<span class="pill br" title="An answer paid in USDC from a payment channel, for its tokens in and out at the peer's price">Paid<\/span>/g) || []).length, 2, "mainnet and the older row read as before");
  // The search finds it by its label.
  S.lq = "test";
  page = plain(str(UI.screens.wallet()));
  assert.equal((page.match(/<tr class="clk"/g) || []).length, 1);
  assert.match(page, /oh_devnet/);
  // Its details: Paid (test) for what it is and for what it cost; the note says it isn't real money.
  const key = page.match(/data-arg="receipt\|([^"]+)"/)[1];
  const body = plain(str(UI.drawers.receipt(key).b));
  assert.match(body, /<dt>What<\/dt><dd><span class="pill br" [^>]*>Paid \(test\)<\/span><\/dd>/);
  assert.match(body, /<dt>Paid \(test\)<\/dt><dd class="num down">0\.00084 USDC<\/dd>/);
  assert.match(body, /An answer paid in test USDC from a payment channel on the test network, for its tokens in and out at the peer's price\. Test USDC isn't real money\./);
  assert.match(str(UI.drawers.receipt(key).f), /What: Paid \(test\)/);
  // A mainnet row's details read as before.
  S.lq = "oh_mainnet";
  const mkey = plain(str(UI.screens.wallet())).match(/data-arg="receipt\|([^"]+)"/)[1];
  assert.match(plain(str(UI.drawers.receipt(mkey).b)), /<dt>Paid<\/dt><dd class="num down">0\.00084 USDC<\/dd>/);
  // The CSV: a network column, devnet and mainnet by name, empty for the older row.
  S.lq = "";
  let copied = "";
  globalThis.navigator.clipboard = { writeText: async (t) => { copied = t; } };
  await UI.acts.ledgerCsv();
  const lines = copied.split("\n");
  assert.equal(lines[0], "when,what,model,with,name,tokens,credits,usdc,network");
  assert.match(lines[1], /,paid,qwen2\.5:0\.5b,oh_devnet,,42,,-0\.00084,devnet$/);
  assert.match(lines[2], /,paid,qwen2\.5:0\.5b,oh_mainnet,,42,,-0\.00084,mainnet$/);
  assert.match(lines[3], /,paid,qwen2\.5:0\.5b,oh_older,,42,,-0\.00084,$/);
  S.lf = "all"; mk.paidRows = [];
});

test("D7: a paid answer's History row records the network it was paid on", async () => {
  mk.paidRows = []; mk.paidAnswers = true;
  await chats.doSend("paid on devnet", false, { model: "tinyllama:latest" });
  assert.equal(mk.paidRows[0]?.network, "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1");
  mk.paidAnswers = false; mk.paidRows = [];
});

test("connectors are told what a 402 means", async () => {
  const { readFileSync } = await import("node:fs");
  assert.match(readFileSync(new URL("../ui/app/s-connect.js", import.meta.url), "utf8"), /\["402", "payment_required · the peer asks a price: open or top up a payment channel with it in Wallet › Payment channels"\]/);
});

test("an answer a peer cut short at the limit it lowered says so under it (P4-1, fix round 9)", async () => {
  assert.equal(chats.cutAt(947, "length"), 947);
  assert.equal(chats.cutAt(947, null), 947, "a reply that names no finish (an older shape) goes by the limit");
  for (const [l, f] of [[947, "stop"], [947, "tool_calls"], [null, "length"], [0, "length"], ["947", "length"], [9.5, "length"]]) assert.equal(chats.cutAt(l, f), null, `${l} ${f}`);
  assert.equal(schat.cutWords(1923), "Cut short at 1,923 tokens: the peer allows longer answers once this device has paid it more.");
  mk.paidAnswers = true; mk.receiptDelay = 0; mk.outputLimit = 947;
  try {
    await chats.doSend("Name a fruit.", false, { model: "tinyllama:latest" });
    let [, meta] = last();
    assert.equal(meta.cut, 947);
    assert.equal(meta.pay.tout, 947, "paid for the tokens it was cut at");
    S.screen = "chat"; S.adv = false;
    assert.match(chatPage(), /<div class="xs dim" style="margin-top:3px">Cut short at 947 tokens: the peer allows longer answers once this device has paid it more\.<\/div>/);
    // Not cut: no such line.
    mk.outputLimit = 0;
    await chats.doSend("Name another fruit.", false, { model: "tinyllama:latest" });
    [, meta] = last();
    assert.equal(meta.cut, undefined);
    const page = chatPage();
    assert.doesNotMatch(page.slice(page.lastIndexOf('<div class="meta">')), /Cut short/);
  } finally {
    mk.outputLimit = 0; mk.paidAnswers = false; mk.paidRows = [];
  }
});
