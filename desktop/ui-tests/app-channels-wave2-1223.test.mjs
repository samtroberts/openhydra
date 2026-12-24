// Payment channels, Mainnet Beta wave 2 (23 Dec 2026): leaving on one's own (B1, G6), the open
// dialog's grace period, SOL to leave and caps (B4, G7, U8), an open the network hasn't confirmed yet
// (B2), a raised price to accept (B6), answers not paid in History, records of another network (B3),
// the endpoint list and its warnings (G3), deposits paused by the program pin or the signed list
// (WAVE2-T), and mainnet's labels. Against the preview's stand-in backend. Run with
// `node --test desktop/ui-tests/app-channels-wave2-1223.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const C = await import("../ui/app/s-channels.js");
const schat = await import("../ui/app/s-chat.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState();
const mk = globalThis.window.__ohMock;
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const draw = () => plain(markupString(html`${UI.screens.wallet()}`));
const modal = (name, arg) => { S.modal = { name, arg }; const m = UI.modals[name](arg); return plain(markupString(html`${m.t}${m.b}${m.f}`)); };
const redraw = (name, arg) => { const m = UI.modals[name](arg); return plain(markupString(html`${m.t}${m.b}${m.f}`)); };
const until = async (ok, ms = 2000) => { const end = Date.now() + ms; while (!ok()) { if (Date.now() > end) throw new Error("timed out"); await new Promise((r) => setTimeout(r, 5)); } };
const SELLER = "12D3KooWEzegXr4qcjEW3WT";
const row = (extra = {}) => ({ seller: SELLER, channel: "8RrKV2qr6rgyazJ3n2gSr3knPw5qdoEDXWZpdppee754", deposit: 1_000_000, spent: 4_100, remaining: 995_900, atRisk: 0, state: "open", network: "solana:EtWTRABZaYq6iMfeYKouRu166VU2xqa1", graceSecs: 86_400, pinnedPrices: { "qwen2.5:7b": { input_micros: 150_000, output_micros: 600_000 } }, ...extra });
const paying = (page) => page.slice(page.indexOf("<h3>Paying</h3>"), page.indexOf("<h3>Being paid</h3>"));

// Channels on, on devnet, with the gateway running.
mk.channels = { enabled: true, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "/Users/me/.config/solana/id.json", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
S.screen = "wallet"; S.walletTab = "channels";
const fresh = async () => { C.resetChannelPrices(); C.resetPendingWatch(); await C.load(); C.resetPendingWatch(); };

test("leaving on your own: the row offers it, the dialog says why and what it takes, then the countdown and the refund", async () => {
  mk.payChannels = [row()]; mk.leave = {}; delete mk.solShort; delete mk.tokenAccount;
  mk.walletUsdc = 19_000_000;
  await fresh();
  let page = paying(draw());
  assert.match(page, /data-act="modal" data-arg="chleave\|12D3KooWEzegXr4qcjEW3WT" title="Leave without the provider, for when it doesn't answer or won't close the channel" ?>Leave…<\/button>/);
  // The dialog: the fallback said plainly, then the figures read from the chain.
  let dlg = modal("chleave", SELLER);
  assert.match(dlg, /Leave on your own/);
  assert.match(dlg, /For when the provider doesn't answer or won't close the channel\. This device asks the Solana network to close it, waits out the channel's grace period, then takes what is left back to your wallet\./);
  await until(() => !redraw("chleave", SELLER).includes("Reading the channel"));
  dlg = redraw("chleave", SELLER);
  assert.match(dlg, /<dt>Grace period<\/dt><dd>24 hours<\/dd>/);
  assert.match(dlg, /<dt>Comes back<\/dt><dd class="num">at least 0\.9959 USDC<\/dd>/);
  assert.match(dlg, /<dt>SOL to leave<\/dt><dd class="num ">About 0\.0011 SOL\. This wallet holds 0\.0011 SOL\.<\/dd>/);
  assert.match(dlg, /The provider can still claim what you've signed for during the grace period\./);
  assert.match(dlg, /data-act="chLeave" data-arg="12D3KooWEzegXr4qcjEW3WT" ?>Leave the channel<\/button>/);

  // Leave: the chain is asked to close; the row is "Leaving" with the time left, its buttons gone.
  await UI.acts.chLeave(SELLER);
  await until(() => (mk.payChannels[0].state === "leaving"));
  await C.load();
  page = paying(draw());
  assert.match(page, /Leaving · about (24 hours|23 hours 59 minutes) left/);
  assert.match(page, /data-arg="chleave\|12D3KooWEzegXr4qcjEW3WT">Leaving…<\/button>/);
  assert.doesNotMatch(page, />Top up</, "a channel being left takes no top-up");
  assert.doesNotMatch(page, /data-act="chClose"/, "and isn't closed through the provider");
  dlg = modal("chleave", SELLER);
  await until(() => !redraw("chleave", SELLER).includes("Reading the channel"));
  dlg = redraw("chleave", SELLER);
  assert.match(dlg, /This device asked the Solana network to close the channel\. The rest comes back once the grace period is over; the app takes it back by itself while the local API runs\./);
  assert.match(dlg, /<dt>Back from<\/dt><dd>[^<]+ <span class="dim">· about (24 hours|23 hours 59 minutes) from now<\/span><\/dd>/, "the end on the chain's clock, and the time left");
  assert.doesNotMatch(dlg, /Take it back now/, "not before the grace period is over");

  // Finishing early is a state, not a failure; once the grace period is over the rest comes back.
  await UI.acts.chLeaveFinish(SELLER);
  assert.match(redraw("chleave", SELLER), /The grace period isn't over yet\./);
  mk.leave[SELLER].phase = "ready";
  dlg = modal("chleave", SELLER);
  await until(() => redraw("chleave", SELLER).includes("Take it back now"));
  dlg = redraw("chleave", SELLER);
  assert.match(dlg, /The grace period is over: the rest can be taken back now\./);
  await UI.acts.chLeaveFinish(SELLER);
  assert.equal(S.modal, null);
  assert.deepEqual(mk.payChannels, []);
  assert.equal(mk.walletUsdc, 19_995_900, "the rest is back in the wallet");
});

test("leaving needs a little SOL: the shortfall is said with what to do; a frozen USDC account is said too", async () => {
  mk.payChannels = [row()]; mk.leave = {}; mk.solShort = 300_000;
  await fresh();
  modal("chleave", SELLER);
  await until(() => !redraw("chleave", SELLER).includes("Reading the channel"));
  let dlg = redraw("chleave", SELLER);
  assert.match(dlg, /<dt>SOL to leave<\/dt><dd class="num down">About 0\.0011 SOL\. This wallet holds 0\.0008 SOL: 0\.0003 SOL short\.<\/dd>/);
  assert.match(dlg, /This wallet needs 0\.0003 SOL more to leave\. Add a little SOL to 7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU, then try again\./);
  await UI.acts.chLeave(SELLER);
  assert.equal(mk.payChannels[0].state, "open", "nothing was sent");
  delete mk.solShort; mk.tokenAccount = "frozen"; mk.leave = {};
  modal("chleave", SELLER);
  await until(() => redraw("chleave", SELLER).includes("frozen"));
  assert.match(redraw("chleave", SELLER), /Your wallet's USDC account can't take the refund \(it is frozen or isn't a plain USDC account\), so leaving now would send nothing\. Fix the account first\./);
  delete mk.tokenAccount;
  assert.equal(C.tokenAccountWords({ token_account: "missing", account_rent_lamports: 754_475 }), "Your wallet's USDC account is gone. It is made again as you leave, and its rent (about 0.0008 SOL) is in the SOL above.");
});

test("a close the provider doesn't do offers leaving on your own", async () => {
  mk.payChannels = [row()]; mk.leave = {};
  await fresh();
  const realClose = mk.closeDelayMs;
  // The stand-in refuses a close for a channel it doesn't know: make it so for this one.
  const saved = mk.payChannels;
  const closing = UI.acts.chClose(SELLER);
  await until(() => S.confirm);
  mk.payChannels = [];
  UI.acts.confirmYes();
  await closing;
  mk.payChannels = saved;
  await C.load();
  const page = paying(draw());
  assert.match(page, /The provider <span class="mono" title="12D3KooWEzegXr4qcjEW3WT">[^<]+<\/span> didn't close the channel: no channel with that seller\. You can leave on your own\./);
  assert.match(page, /data-arg="chleave\|12D3KooWEzegXr4qcjEW3WT">Leave on your own<\/button>/);
  assert.ok(S.toasts.some((t) => t.err && t.act === "modal" && t.arg === "chleave|" + SELLER && t.actLabel === "Leave on your own"), "the toast offers it too");
  mk.closeDelayMs = realClose;
});

test("the open dialog says the grace period and the SOL to leave; on mainnet the beta's caps, checked before asking", async () => {
  mk.payChannels = []; mk.leave = {};
  await fresh();
  let dlg = modal("chopen");
  assert.match(dlg, /If the provider stops answering, you can leave on your own: it takes the channel's grace period of 24 hours and about 0\.0011 SOL from this wallet \(SOL to leave\)\./);
  assert.match(dlg, /Leaving on your own is the fallback for when the provider doesn't answer or won't close the channel\./, "why, behind More");
  assert.doesNotMatch(dlg, /Limits: at most/, "devnet: no caps");
  mk.offerGrace = 172_800;
  await fresh();
  assert.match(modal("chopen"), /the channel's grace period of 48 hours/);
  delete mk.offerGrace;

  // Mainnet: the caps in view, and an open over them is refused before the deposit question.
  mk.channels.network = "mainnet";
  await fresh();
  dlg = modal("chopen");
  assert.match(dlg, /Limits: at most 10\.00 USDC in one channel, 25\.00 USDC across all your channels, and 0\.50 USDC for one answer\. A price may be at most 50\.00 USDC per 1M tokens, and a grace period may be at most 48 hours\./);
  S.chOpenForm.amount = "12";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, "A channel may hold at most 10.00 USDC on mainnet while payment channels are experimental.");
  assert.deepEqual(mk.payChannels, [], "nothing was asked");
  mk.payChannels = [row({ deposit: 8_000_000, remaining: 7_995_900 })];
  await fresh();
  modal("chopen", SELLER);
  S.chOpenForm.amount = "3";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, "A channel may hold at most 10.00 USDC on mainnet while payment channels are experimental. This one holds 8.00 USDC, so it takes at most 2.00 USDC more.");
  assert.equal(C.capRefusal("other", 7_000_000, C.MAINNET_LIMITS, [row({ deposit: 10_000_000 }), row({ seller: "b", deposit: 9_000_000 })]), "Your channels may hold at most 25.00 USDC together on mainnet while payment channels are experimental. They hold 19.00 USDC, so at most 6.00 USDC more fits.");
  assert.equal(C.capRefusal("other", 5_000_000, {}, [row({ deposit: 100_000_000 })]), "", "no caps on devnet");
  mk.channels.network = "devnet";
  await fresh();
});

test("a top-up under the provider's smallest is said in USDC, and the dialog says it from then on", async () => {
  mk.payChannels = [row()]; mk.minTopUp = 1_000_000;
  await fresh();
  modal("chopen", SELLER);
  S.chOpenForm.amount = "0.50";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, "This provider takes top-ups of at least 1.00 USDC.");
  const dlg = modal("chopen", SELLER);
  assert.match(dlg, /Added to what the channel holds\. This provider takes top-ups of at least 1\.00 USDC\./);
  delete mk.minTopUp;
  // A refusal the app has no words of its own for is shown as it came, as a sentence.
  assert.deepEqual(C.depositRefusal("the provider refused the deposit: this seller has 100 channels open, the most it takes now; try another provider or later"), { kind: "other", text: "The provider refused the deposit: this seller has 100 channels open, the most it takes now; try another provider or later." });
  // N5 (review 24 Dec): the smallest amounts come from the codes and `min_amount`, never read as
  // micro-units from the words (the agent writes "1.00 USDC").
  assert.deepEqual(C.depositRefusal({ refused: true, error: "the provider refused the deposit: a top-up is at least 2.50 USDC", code: "provider_refused", paused: false, refusal: null, reason: "below_min_top_up", min_amount: "2500000" }), { kind: "top_up", micros: 2_500_000, text: "This provider takes top-ups of at least 2.50 USDC." });
  assert.deepEqual(C.depositRefusal({ refused: true, error: "the provider refused the deposit: a channel opens with at least 1.00 USDC; the open's record is kept until the chain shows it never landed", code: "provider_refused", paused: false, refusal: null, reason: "below_min_deposit", min_amount: "1000000" }), { kind: "open", micros: 1_000_000, text: "This provider opens channels with at least 1.00 USDC." });
  assert.equal(C.depositRefusal("the provider refused the deposit: a top-up is at least 1.00 USDC").kind, "other", "words alone aren't read as an amount");
});

test("a top-up the provider sent and couldn't confirm yet is said as sent, not refused, and can't be sent twice (N6)", async () => {
  mk.payChannels = [row()]; mk.topUpPending = true;
  await fresh();
  modal("chopen", SELLER);
  S.chOpenForm.amount = "1";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, "", "not a refusal");
  assert.equal(S.modal, null);
  assert.ok(S.toasts.some((t) => t.msg === "Sent: the Solana network hasn't confirmed the top-up yet. The channel shows it once it does."), JSON.stringify(S.toasts));
  delete mk.topUpPending;
});

test("an open the network hasn't confirmed yet shows as Opening…, can't be sent twice, and settles", async () => {
  mk.payChannels = []; mk.openPending = true;
  await fresh();
  modal("chopen");
  S.chOpenForm.amount = "2";
  await UI.acts.chOpen();
  assert.equal(S.modal, null);
  assert.ok(S.toasts.some((t) => t.msg === "Sent: the Solana network hasn't confirmed the deposit yet. The channel shows as Opening… until it does."));
  await C.load(); C.resetPendingWatch();
  let page = paying(draw());
  assert.match(page, /<span class="pill info" title="The deposit was sent and the Solana network hasn't confirmed it yet\. This device checks by itself\."><span class="spin"><\/span>Opening…<\/span>/);
  assert.match(page, /<button class="btn sm out" disabled>Top up<\/button> <button class="btn sm gh" disabled>Close<\/button>/);
  // No second deposit while the first is pending: said in the dialog, and nothing is asked.
  const dlg = modal("chopen", SELLER);
  assert.match(dlg, /A deposit to this provider is still being confirmed by the Solana network\. It shows here once it is\./);
  assert.match(dlg, /data-act="chOpen" disabled>Top up<\/button>/);
  S.chOpenForm.amount = "1";
  await UI.acts.chOpen();
  assert.equal(mk.payChannels[0].deposit, 2_000_000, "not sent again");
  // The gateway's round settles it from the chain: the next read shows it open.
  mk.payChannels[0].state = "open";
  await fresh();
  page = paying(draw());
  assert.doesNotMatch(page, /Opening…/);
  assert.match(page, /data-act="chClose" data-arg="12D3KooWEzegXr4qcjEW3WT" >Close<\/button>/);
  delete mk.openPending;
});

test("a price raised since the channel opened: a banner with Accept; a quote that changed again is handled", async () => {
  mk.payChannels = [row()]; mk.qwenPrice = { in: 200_000, out: 800_000 }; delete mk.quoteNow;
  await fresh();
  assert.deepEqual(C.priceRaises().map((r) => [r.model, r.pin, r.now]), [["qwen2.5:7b", { in: 150_000, out: 600_000 }, { in: 200_000, out: 800_000 }]]);
  let page = paying(draw());
  assert.match(page, /<b class="mname">qwen2\.5:7b<\/b> at <span class="mono" title="12D3KooWEzegXr4qcjEW3WT">[^<]+<\/span> now asks 0\.20 in \/ 0\.80 out USDC per 1M tokens\. Your channel opened at 0\.15 in \/ 0\.60 out USDC per 1M tokens\. This device doesn't pay the new price until you accept it\./);
  assert.match(page, /data-act="chAcceptPrice" data-arg="0">Accept the new price<\/button>/);
  // The quote moves again before the accept lands: the gateway's 409, said, and the banner shows the new figure.
  mk.quoteNow = { in: 300_000, out: 900_000 };
  await UI.acts.chAcceptPrice("0");
  await C.load();
  page = paying(draw());
  assert.match(page, /now asks 0\.30 in \/ 0\.90 out USDC per 1M tokens/);
  assert.match(page, /The quote changed while you accepted it: the provider's price for qwen2\.5:7b is now 0\.30 in, 0\.90 out USDC per million tokens: accept that instead\. The figures here are its price now\./);
  assert.deepEqual(mk.payChannels[0].pinnedPrices["qwen2.5:7b"], { input_micros: 150_000, output_micros: 600_000 }, "nothing accepted");
  // Accepted at the price it is now: pinned, and the banner goes.
  await UI.acts.chAcceptPrice("0");
  assert.deepEqual(mk.payChannels[0].pinnedPrices["qwen2.5:7b"], { input_micros: 300_000, output_micros: 900_000 });
  assert.ok(S.toasts.some((t) => t.msg === "Accepted: your channel pays 0.30 in / 0.90 out USDC per 1M tokens for qwen2.5:7b"));
  await C.load();
  assert.doesNotMatch(paying(draw()), /Accept the new price/);
  // A lower price is paid as it is; a channel that isn't open, or has no pins, has nothing to accept.
  assert.deepEqual(C.priceRaises([row()], [{ provider: SELLER, prices: { "qwen2.5:7b": { in: 100_000, out: 100_000 } } }]), []);
  assert.deepEqual(C.priceRaises([row({ state: "leaving" })], [{ provider: SELLER, prices: { "qwen2.5:7b": { in: 900_000, out: 900_000 } } }]), []);
  assert.deepEqual(C.priceRaises([row({ pinnedPrices: {} })], [{ provider: SELLER, prices: { "qwen2.5:7b": { in: 900_000, out: 900_000 } } }]), []);
  assert.equal(C.priceRaises([row()], [{ provider: SELLER, prices: { other: { in: 1, out: 1 } } }])[0].pin, null, "a model with no price at open needs accepting too");
  delete mk.qwenPrice; delete mk.quoteNow;
});

test("deposits paused by the program pin or the signed list: one plain sentence, and the exits stay", async () => {
  // The agent's own sentences (pin.rs `Refusal`'s Display and `to_buyer`, bootstrap_list.rs
  // `ListRefusal`'s Display), as the gateway's body carries them (N5: by its codes).
  const list = "New deposits are paused: OpenHydra's signed network list was last checked 25 hours ago, and it must be checked at least once a day. Channels you already have can still be paid out, closed and left.";
  const own = (error, refusal) => ({ refused: true, error, code: "refused", paused: true, refusal, reason: "paused", min_amount: null });
  const at = (why, kept = "") => ({ refused: true, error: `the provider refused the deposit: new deposits are paused at this provider: ${why}. Channels you already have with it can still be paid out, closed and left.${kept}`, code: "provider_refused", paused: true, refusal: "deposits_paused", reason: "deposits_paused", min_amount: null });
  for (const [why, text] of [
    [own(list, "list_stale"), list],
    [own("New deposits are paused: this device doesn't fetch OpenHydra's signed network list (a private network never does), and new mainnet deposits need it. Channels you already have can still be paid out, closed and left.", "list_not_watched"), null],
    [own("New deposits are paused: OpenHydra's signed network list expired 3 days ago. Channels you already have can still be paid out, closed and left.", "list_expired"), null],
    [own("New deposits are paused: OpenHydra has switched new deposits off for now. Channels you already have can still be paid out, closed and left.", "deposits_stopped"), null],
    [own("New deposits are paused: the payment-channels program on Solana mainnet has changed since this version of OpenHydra was checked against it (the key that may change it is different). Channels you already have can still be paid out, closed and left.", "program_changed:authority"), null],
    // The provider's own pause, lowercase in its sentence (review N5 (b): the banner missed it).
    [at("OpenHydra has switched new deposits off for now"), "New deposits are paused at this provider: OpenHydra has switched new deposits off for now. Channels you already have with it can still be paid out, closed and left."],
    [at("the payment-channels program on Solana mainnet has changed since its version of OpenHydra was checked against it (it was redeployed)", "; the open's record is kept until the chain shows it never landed"), "New deposits are paused at this provider: the payment-channels program on Solana mainnet has changed since its version of OpenHydra was checked against it (it was redeployed). Channels you already have with it can still be paid out, closed and left."],
    // Words alone (an older gateway): the pause is still told apart, in either case.
    ["New deposits are refused: that isn't Solana mainnet or devnet.", null],
    ["the provider refused the deposit: new deposits are paused at this provider: OpenHydra has switched new deposits off for now. Channels you already have with it can still be paid out, closed and left.", "New deposits are paused at this provider: OpenHydra has switched new deposits off for now. Channels you already have with it can still be paid out, closed and left."],
  ]) {
    const r = C.depositRefusal(why);
    assert.equal(r.kind, "paused", JSON.stringify(why));
    assert.equal(r.text, text ?? (typeof why === "string" ? why : why.error));
  }
  mk.payChannels = [row()]; mk.depositRefusal = list;
  await fresh();
  modal("chopen", SELLER);
  S.chOpenForm.amount = "1";
  await UI.acts.chOpen();
  assert.equal(S.chOpenForm.err, list);
  await C.load();
  const page = paying(draw());
  assert.match(page, new RegExp(list.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));
  assert.match(page, /data-act="chClose" data-arg="12D3KooWEzegXr4qcjEW3WT" >Close<\/button>/, "closing still offered");
  assert.match(page, /title="Leave without the provider, for when it doesn't answer or won't close the channel" >Leave…<\/button>/, "and leaving");
  // A deposit that goes through clears it.
  delete mk.depositRefusal;
  modal("chopen", SELLER);
  S.chOpenForm.amount = "1";
  await UI.acts.chOpen();
  await C.load();
  assert.doesNotMatch(paying(draw()), /New deposits are paused/);
});

test("records of another network in this network's file: a quiet line, not a warning", async () => {
  mk.payChannels = [row()]; mk.asideRecords = 2;
  await fresh();
  const page = paying(draw());
  assert.match(page, /<p class="sm sub pad setp">This device's channel file also keeps 2 records of another network, or that it can't read\./);
  assert.doesNotMatch(page.slice(page.indexOf("also keeps") - 200, page.indexOf("also keeps")), /note warn/);
  mk.asideRecords = 0;
  await fresh();
  assert.doesNotMatch(paying(draw()), /also keeps/);
});

test("the endpoint setting takes a list; mainnet's public endpoint and a wallet low on SOL are warned about", async () => {
  assert.deepEqual(C.endpointList(" https://a.example, https://b.example  https://c.example "), ["https://a.example", "https://b.example", "https://c.example"]);
  assert.equal(C.usesPublicMainnet("mainnet", "https://my.rpc.example,https://api.mainnet-beta.solana.com"), true);
  assert.equal(C.usesPublicMainnet("devnet", "https://api.mainnet-beta.solana.com"), false);
  assert.equal(C.usesPublicMainnet("mainnet", "https://my.rpc.example"), false);
  await fresh();
  let dlg = modal("chset");
  assert.match(dlg, /<span class="lb">Solana endpoints<\/span>/);
  assert.match(dlg, /The address of a Solana node the app reads and sends through\. Several, separated by commas, are tried in turn\./);
  assert.doesNotMatch(dlg, /public Solana endpoint/);
  UI.acts.chFormNet("mainnet");
  dlg = redraw("chset");
  assert.equal(S.chForm.rpc, "https://api.mainnet-beta.solana.com", "no paid key ships: the public endpoint, warned about");
  assert.match(dlg, /The public Solana endpoint is shared and rate-limited, so channel transactions can fail or wait\. Put your own endpoint first: the others are tried in turn\./);
  assert.match(dlg, /Use a wallet kept for this, holding only what you mean to spend: its key is a plain file on this device\./);
  assert.match(dlg, /Solana mainnet: real USDC\. Limits: at most 10\.00 USDC in one channel, 25\.00 USDC across all your channels, and 0\.50 USDC for one answer\. A price may be at most 50\.00 USDC per 1M tokens, and a grace period may be at most 48 hours\./);
  assert.match(dlg, /At most 48 on mainnet while payment channels are experimental\./);
  S.chForm.grace_h = "72";
  assert.equal(C.formToSettings(S.chForm), null);
  assert.equal(S.chForm.err, "The grace period is at most 48 hours on mainnet while payment channels are experimental.");
  S.chForm.grace_h = "24"; S.chForm.rpc = " , ";
  assert.equal(C.formToSettings(S.chForm), null);
  assert.equal(S.chForm.err, "Give the address of a Solana endpoint.");
  S.modal = null;
  // On the Wallet panel: the public endpoint on mainnet, and a wallet that can't pay to leave.
  mk.channels = { ...mk.channels, network: "mainnet", rpc: "https://api.mainnet-beta.solana.com" };
  mk.walletLamports = 500_000;
  await fresh();
  const page = draw();
  const panel = page.slice(page.indexOf("<h3>Wallet</h3>"), page.indexOf("<h3>Paying</h3>"));
  assert.match(panel, /This wallet holds 0\.0005 SOL, less than leaving a channel on your own takes \(about 0\.0011 SOL\)\. Add a little SOL to it\./);
  assert.match(panel, /The public Solana endpoint is shared and rate-limited/);
  delete mk.walletLamports;
  mk.channels = { ...mk.channels, network: "devnet", rpc: "https://api.devnet.solana.com" };
  await fresh();
  assert.doesNotMatch(draw(), /less than leaving a channel/);
});

test("mainnet reads as real USDC, experimental and capped; devnet as the test network", async () => {
  mk.channels = { ...mk.channels, network: "mainnet", rpc: "https://my.rpc.example" };
  await fresh();
  let page = draw();
  assert.match(page, /<span class="pill warn" title="Solana mainnet\. Limits: at most 10\.00 USDC in one channel, 25\.00 USDC across all your channels, and 0\.50 USDC for one answer\. A price may be at most 50\.00 USDC per 1M tokens, and a grace period may be at most 48 hours\.">Real USDC · x402 on Solana · experimental<\/span>/);
  assert.match(modal("chset"), />Real USDC · x402 on Solana · experimental</);
  S.modal = null;
  mk.channels = { ...mk.channels, network: "devnet", rpc: "https://api.devnet.solana.com" };
  await fresh();
  page = draw();
  assert.match(page, /Test network: no real money/);
  assert.doesNotMatch(page, /Real USDC/);
  assert.equal(C.limitsWords({}), "");
  for (const [secs, words] of [[900, "15 minutes"], [3_600, "1 hour"], [86_400, "24 hours"], [172_800, "48 hours"], [259_200, "3 days"], [5_400, "1.5 hours"]]) assert.equal(C.graceWords(secs), words);
  for (const [secs, words] of [[30, "less than a minute"], [240, "4 minutes"], [83_400, "23 hours 10 minutes"], [172_800, "48 hours"], [190_800, "2 days 5 hours"]]) assert.equal(C.timeLeft(secs), words);
});

test("an answer this device refused to pay: “Not paid” under it, in its receipt, and in History (test on devnet)", async () => {
  // The receipt says payment_refused (B6: over the per-answer ceiling here).
  mk.receiptState = "payment_refused"; mk.receiptDelay = 0;
  const nonce = "ab".repeat(16);
  (mk.receipts ||= {})[nonce] = { nonce, provider: SELLER, model: "qwen2.5:7b", tokens: 42, at_ms: Date.now() - 1000 };
  await live.refreshStatus();
  assert.equal(schat.payWords({ refused: true }), "Not paid");
  assert.equal(schat.payTip({ refused: true, reason: "that answer would cost 0.5002 USDC; one answer may cost at most 0.50 USDC" }), "This device didn't pay for this answer: that answer would cost 0.5002 USDC; one answer may cost at most 0.50 USDC. It signed nothing for it, so the peer can't claim it.");
  S.walletTab = "history"; S.lf = "all"; S.lq = "";
  let page = draw();
  assert.match(page, /<span class="pill warn" title="That answer would cost 0\.5002 USDC; one answer may cost at most 0\.50 USDC\.">Not paid \(test\)<\/span>/);
  S.lf = "paid";
  assert.match(draw(), /Not paid \(test\)/, "listed with the paid rows");
  S.lf = "all";
  const det = UI.drawers.receipt("unpaid-" + nonce);
  const body = plain(markupString(html`${det.b}`));
  assert.match(body, /<dt>Why<\/dt><dd>That answer would cost 0\.5002 USDC; one answer may cost at most 0\.50 USDC\.<\/dd>/);
  assert.match(body, /This device signed nothing for this answer, so the peer can't claim it, and no credits were counted\./);
  // On mainnet it is "Not paid", without "(test)".
  mk.channels = { ...mk.channels, network: "mainnet" };
  await C.load();
  assert.match(draw(), />Not paid<\/span>/);
  mk.channels = { ...mk.channels, network: "devnet" };
  await C.load();
  // The CSV says it, with its network.
  let copied = "";
  globalThis.navigator.clipboard = { writeText: async (t) => { copied = t; } };
  await UI.acts.ledgerCsv();
  assert.match(copied, /,not paid,qwen2\.5:7b,12D3KooWEzegXr4qcjEW3WT,,42,,,devnet/);
  delete mk.receipts[nonce]; delete mk.receiptState;
  await live.refreshStatus();
  S.walletTab = "channels";
});
