// P7-1 (devnet run, 24 Dec, part 7; fix round 12): a paid answer its person stops shows its charge,
// as a finished one does: cost, tokens in and out, read from its receipt (the gateway says the
// receipt's number ahead of the answer's text). When its prompt had to be charged at its most, the
// line says so. While a paid answer streams, Stop's tooltip says how a stopped answer is charged. An
// answer that isn't paid from a channel stops as before. Against the preview's stand-in backend, with
// the app's streamed chat (a Channel). Run with
// `node --test desktop/ui-tests/app-stopped-paid-1224.test.mjs`.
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
const { fmtUsdc } = await import("../ui/app/prices.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
// The app streams its chats through a Channel; the stand-in backend answers it a piece at a time.
globalThis.__TAURI__ = { core: { Channel: class { constructor() { this.onmessage = null; } } } };
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const last = () => { const m = state.sessions[state.curChat].m; return [m.length - 1, m[m.length - 1][2]]; };
const chatPage = () => plain(str(UI.screens.chat()));
/** The line under the last answer (its meta row). */
const lastLine = () => { const p = chatPage(); const at = p.lastIndexOf('<div class="meta">'); return p.slice(at, p.indexOf("</div>", at)); };

// `mk.receiptDelay` -1: a stopped answer's receipt is settled when first read (0 leaves it pending
// for the rest of its millisecond, and the page asks again 1.5 s later).
/** Ask, let `pieces` pieces of the answer come, then press Stop; the answer as kept. */
async function askAndStop(question, pieces) {
  const sending = chats.doSend(question, false);
  for (let i = 0; i < 200 && !/word( word){2,}/.test(chats.chat.live?.text || ""); i++) await wait(5);
  while ((chats.chat.live?.text.match(/word/g) || []).length < pieces) await wait(2);
  UI.acts.stop();
  await sending;
  return last();
}

test("a paid answer that is stopped shows its charge: cost, tokens in and out, from its receipt", async () => {
  UI.acts.newChat(); S.model = "qwen2.5:7b"; S.screen = "chat"; S.adv = false;
  mk.paidAnswers = true; mk.streamPieces = 400; mk.streamPieceMs = 4; mk.receiptDelay = -1; mk.stoppedAtBound = false;
  schat.forgetReceipts();
  const [i, meta] = await askAndStop("Count to 1000.", 5);
  assert.equal(meta.stopped, "stopped");
  assert.match(chatPage(), /<p class="dim sm">Stopped\.<\/p>/, "still says it was stopped");
  chatPage();   // the first draw asks for the receipt
  await wait(30);
  const n = state.sessions[state.curChat].m[i][1].match(/word/g).length;
  const tin = 26 + 13;   // the stand-in's engine count for one question
  const usdc = fmtUsdc((tin + meta.pay.tout) * 20);
  assert.ok(meta.pay.tout >= n && meta.pay.tout < 400, `charged for what came: ${JSON.stringify(meta.pay)}`);
  assert.match(lastLine(), new RegExp(`>${usdc.replace(".", "\\.")} USDC · ${tin} tokens in, ${meta.pay.tout} out</span>`), "the line a finished answer has");
  assert.doesNotMatch(lastLine(), /counted at its most/);
  // Kept with the answer, so it stays after the receipts are forgotten (a restart).
  assert.deepEqual(state.sessions[state.curChat].m[i][2].pay, { usdc: (tin + meta.pay.tout) * 20, tin, tout: meta.pay.tout, pin: 20_000_000, pout: 20_000_000 });
  schat.forgetReceipts();
  assert.match(lastLine(), / USDC · 39 tokens in, /);
  // About this answer says the same.
  assert.match(plain(str(UI.drawers.answer(String(i)).b)), new RegExp(`<dt>Paid</dt><dd class="num">${usdc.replace(".", "\\.")} USDC`));
});

test("a stopped answer whose prompt was charged at its most says so, briefly", async () => {
  mk.paidAnswers = true; mk.stoppedAtBound = true; mk.receiptDelay = -1; schat.forgetReceipts();
  const [, meta] = await askAndStop("Count to 2000.", 5);
  chatPage();
  await wait(30);
  const line = lastLine();
  assert.match(line, /USDC · 2,070 tokens in, \d+ out · prompt counted at its most<\/span>/, line);
  assert.match(line, /title="Paid from your payment channel with this peer, at 20\.00 in \/ 20\.00 out USDC per 1M tokens\. Tokens in are your question and the chat before it, which is sent again with each question\. The peer couldn't count the prompt this time, so it was charged at the most it could be\."/);
  assert.equal(meta.pay.atMost, true);
  mk.stoppedAtBound = false;
});

test("while a paid answer streams, Stop's tooltip says how a stopped answer is charged; otherwise it has none", async () => {
  mk.paidAnswers = true; mk.streamPieces = 400; mk.streamPieceMs = 4;
  const sending = chats.doSend("Count to 3000.", false);
  for (let i = 0; i < 200 && !/word/.test(chats.chat.live?.text || ""); i++) await wait(5);
  const box = plain(str(schat.askBox("chat", "")));
  UI.acts.stop(); await sending;
  assert.match(box, /<button class="btn sm badf" data-act="stop" title="A stopped answer is charged for what arrived\. If the peer can't count the prompt, it is charged at its most\."\s*>/);
  mk.paidAnswers = false;
  const free = chats.doSend("Count to 4000.", false);
  for (let i = 0; i < 200 && !/word/.test(chats.chat.live?.text || ""); i++) await wait(5);
  const freeBox = plain(str(schat.askBox("chat", "")));
  UI.acts.stop(); await free;
  assert.match(freeBox, /<button class="btn sm badf" data-act="stop" >/, "no tooltip for an answer that isn't paid");
});

test("an answer that isn't paid from a channel stops as before: no charge, no receipt asked", async () => {
  mk.paidAnswers = false; schat.forgetReceipts();
  const [, meta] = await askAndStop("Count to 5000.", 5);
  assert.equal(meta.pay, undefined);
  assert.equal(meta.receipt, undefined);
  assert.doesNotMatch(lastLine(), /USDC/);
  assert.match(chatPage(), /Stopped\./);
  delete mk.streamPieces; delete mk.streamPieceMs;
});
