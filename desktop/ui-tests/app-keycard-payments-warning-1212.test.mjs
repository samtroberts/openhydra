// Owner, 12 Dec 2026: cards that work as a key and payment channels are both allowed, with a warning.
// A key card is never announced or listed, but with payment channels on, paying through it is
// recorded on a public blockchain: the paying computer's network key signs the vouchers and is the
// channel's voucher signer, the payer's and the maker's wallets are the channel's two ends, and the
// deposit and the claimed total are on it. The model's name is not (cards-holder contract, "Changed
// 12 Dec 2026: key cards with payment channels on: a warning").
//
// Where the warning shows, only while this computer's payment channels are on, and only for key
// cards: the card maker's "Only people who hold the card", a key card's share sheet, Add a card's
// verdict (pasted and handed over from outside), Added by me and a received key card's drawer, and
// one line on Wallet › Payment channels when key cards are made or added. With channels off: nowhere.
// Against the preview's stand-in backend. Run with
// `node --test desktop/ui-tests/app-keycard-payments-warning-1212.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const C = await import("../ui/app/s-channels.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
cards.arrivalTiming.armMs = 0;
const OWN = "5a1f".repeat(16);
mk.swarms = [{ swarm_public_key: OWN, fingerprint: "5A1F", label: "Roberts family", role: "owner", created_at: 0, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] }];
mk.extraOllama = ["phi3:mini"];
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const settle = async (n = 30) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const WIN = { querySelectorAll: () => [], querySelector: () => null, contains: () => false };
const after = () => { for (const f of UI.after) try { f(WIN); } catch { /* none */ } };

// The two sentences, as the page must say them (each claim checked against agent/src/paychan/).
const MAKER = "Payment channels are on: if people pay for answers through this card, the payments are recorded on a public blockchain, where anyone can see which computers pay yours, and the running totals. The model's name isn't recorded.";
const HOLDER = "Payment channels are on: if you pay for answers through this card, the payments are recorded on a public blockchain, where anyone can see that this computer pays the one that made the card, and the running totals. The model's name isn't recorded.";
const LINE = /You have cards that work as a key \((\d+) made, (\d+) added\)\. Paying or being paid through them is recorded on a public blockchain like any other channel: anyone can see which computers deal with each other, and the running totals, but not the model's name\./;
const ANY = /recorded on a public blockchain/;
const count = (s, needle) => s.split(needle).length - 1;

async function channels(on) {
  mk.channels = { enabled: on, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: on ? "/Users/me/.config/solana/id.json" : "", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
  await C.load();
}
async function setPolicy(p) {
  mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, ...p };
  mk.provider = true;
  await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
}
/** Three made cards: a key card (tinyllama), a public one (llama3.2:1b), a group one (phi3:mini). */
async function madeThree() {
  localStorage.setItem("oh_mock_made_cards", "[]");
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "holder", "llama3.2:1b": "global", "phi3:mini": "private" }, swarms: { "phi3:mini": [OWN] }, global_consent: { "llama3.2:1b": 1 } });
  await call("export_card", { model: "tinyllama:latest", holder: true, ttlSecs: 30 * 86400 });
  await call("export_card", { model: "llama3.2:1b" });
  await call("export_card", { model: "phi3:mini", swarm: OWN });
  await cards.loadMade();
}
/** The card maker at step 2 for `model`, with `reach` chosen. */
async function makerAt(model, reach) {
  await setPolicy({ mode: "all", models: [] });
  Object.assign(S.cw, { step: 1, model, reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: model, ttl: "30" });
  S.modal = { name: "cardnew" }; UI.modals.cardnew();
  await UI.acts.cwNext();
  UI.acts.cwReach(reach);
  return plain(str(UI.modals.cardnew().b));
}
function shareSheetOf(key) {
  S.modal = { name: "cardshare", arg: key };
  const d = plain(str(UI.modals.cardshare(key).b));
  S.modal = null; after();
  return d;
}
async function pasted(text) {
  S.ca = { src: "paste", text, stage: "", file: "", err: "", more: "", busy: false };
  S.modal = { name: "cardadd" }; UI.modals.cardadd();
  await UI.acts.cardVerify();
  const d = plain(str(UI.modals.cardadd().b));
  S.modal = null;
  return d;
}
async function arrived(kind) {
  S.modal = null; S.confirm = null; S.settingsOpen = false;
  mk.cardQueue = []; mk.cardCleared = [];
  cards.forgetArrivals();
  mk.arriveCard(kind); await settle();
  assert.equal(S.modal?.name, "cardadd", `the ${kind} arrival is on screen`);
  const d = plain(str(UI.modals.cardadd().b));
  UI.acts.cardDecline(); await settle();
  S.modal = null;
  return d;
}
/** Added by me, and each received card's drawer, with one key card and one public card added. */
async function received() {
  mk.importedCards = [];
  await call("import_card", { input: "openhydra:card:plain.abc" });
  // The stand-in keeps one card per computer and model: the public one is moved to another of each.
  mk.importedCards[0] = { ...mk.importedCards[0], model_id: "tinyllama:latest", libp2p_peer_id: "12D3KooWOtherProvider11111111" };
  await call("import_card", { input: "openhydra:card:holder.abc" });
  await UI.boot.find((f) => f.name === "loadCards")();
  S.screen = "cards"; S.cardTab = "received";
  const tab = plain(str(UI.screens.cards()));
  const list = await call("list_cards"), id = (c) => c.libp2p_peer_id + "~" + encodeURIComponent(c.model_id);
  assert.equal(list.length, 2);
  const key = id(list.find((c) => c.holder_key)), pub = id(list.find((c) => !c.holder_key));
  const drawer = (k) => { const d = UI.drawers.cardin(k); return plain(str(html`${d.b}`)); };
  return { tab, keyDrawer: drawer(key), pubDrawer: drawer(pub) };
}
function channelsScreen() {
  S.screen = "wallet"; S.walletTab = "channels";
  return plain(str(UI.screens.wallet()));
}

test("payment channels off: no warning in the card maker, any share sheet, Add a card, an arrival, Added by me, a drawer, or Payment channels", async () => {
  await channels(false);
  assert.equal(C.channelSettingsNow()?.enabled, false);
  assert.doesNotMatch(await makerAt("tinyllama:latest", "holder"), ANY, "card maker, key card");
  await madeThree();
  for (const k of ["tinyllama:latest", "llama3.2:1b", "phi3:mini"]) assert.doesNotMatch(shareSheetOf(k), ANY, `share sheet ${k}`);
  assert.doesNotMatch(await pasted("openhydra:card:holder.abc"), ANY, "Add a card, key card");
  assert.doesNotMatch(await arrived("holder"), ANY, "arrival, key card");
  const r = await received();
  assert.doesNotMatch(r.tab, ANY, "Added by me");
  assert.doesNotMatch(r.keyDrawer, ANY, "a received key card's drawer");
  const w = channelsScreen();
  assert.match(w, /Set up payment channels/, "the channels tab as it is when off");
  assert.doesNotMatch(w, ANY);
  assert.doesNotMatch(w, /cards that work as a key/);
});

test("payment channels on: the card maker warns for 'Only people who hold the card', not for everyone or a group", async () => {
  await channels(true);
  const d = await makerAt("tinyllama:latest", "holder");
  assert.equal(count(d, MAKER), 1, "the maker's warning, once");
  assert.ok(d.indexOf(MAKER) > d.indexOf("Only people who hold the card"), "under the choices");
  assert.doesNotMatch(await makerAt("tinyllama:latest", "public"), ANY, "for everyone: none");
  assert.doesNotMatch(await makerAt("tinyllama:latest", "group"), ANY, "for a group: none");
  // Nothing is blocked: Continue is as it is without the warning (the licence box decides).
  await makerAt("tinyllama:latest", "holder"); S.cw.consent = true;
  assert.doesNotMatch(str(UI.modals.cardnew().f), /data-act="cwNext" disabled/);
  S.modal = null;
});

test("payment channels on: a key card's share sheet warns (also as 'Your card is ready'); public and group cards' don't", async () => {
  await channels(true);
  await madeThree();
  const k = shareSheetOf("tinyllama:latest");
  assert.equal(count(k, MAKER), 1);
  assert.ok(k.indexOf(MAKER) < k.indexOf(">WhatsApp<"), "before any share target");
  assert.doesNotMatch(shareSheetOf("llama3.2:1b"), ANY, "public card");
  assert.doesNotMatch(shareSheetOf("phi3:mini"), ANY, "group card");
  // Step 4 of the maker shows the same sheet.
  S.modal = { name: "cardnew" }; UI.modals.cardnew();   // opened: the maker starts afresh
  Object.assign(S.cw, { step: 4, model: "tinyllama:latest", reach: "holder" });
  const ready = UI.modals.cardnew();
  assert.match(plain(str(html`${ready.t}`)), /Your card for tinyllama:latest is ready/);
  assert.equal(count(plain(str(ready.b)), MAKER), 1);
  S.modal = null; after();
});

test("payment channels on: Add a card's verdict warns for a key card, pasted or handed over; not for a public or group card", async () => {
  await channels(true);
  const k = await pasted("openhydra:card:holder.abc");
  assert.equal(count(k, HOLDER), 1, "pasted key card");
  assert.ok(k.indexOf(HOLDER) > k.indexOf("A card that works as a key."), "after what the card is");
  assert.doesNotMatch(await pasted("openhydra:card:plain.abc"), ANY, "pasted public card");
  mk.swarms = [...mk.swarms, { swarm_public_key: "f".repeat(64), fingerprint: "FFFF", label: "Their group", role: "member", created_at: 0, credential_expires_at: Date.now() + 86400000, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] }];
  assert.doesNotMatch(await pasted("openhydra:card:priv.abc"), ANY, "pasted group card");
  mk.swarms = mk.swarms.slice(0, 1);
  assert.equal(count(await arrived("holder"), HOLDER), 1, "arrival, key card");
  assert.equal(count(await arrived("route_key"), HOLDER), 1, "arrival, key card with a routing note");
  assert.doesNotMatch(await arrived("public"), ANY, "arrival, public card");
  assert.doesNotMatch(await arrived("route_group"), ANY, "arrival, group card");
});

test("payment channels on: Added by me says it once when a key card is there, and a key card's drawer says it; a public card's doesn't", async () => {
  await channels(true);
  const r = await received();
  assert.equal(count(r.tab, HOLDER), 1, "once above the list, not on every row");
  assert.equal(count(r.keyDrawer, HOLDER), 1);
  assert.doesNotMatch(r.pubDrawer, ANY);
  // Only public cards added: nothing on the list.
  mk.importedCards = mk.importedCards.filter((c) => !c.holder_key);
  await UI.boot.find((f) => f.name === "loadCards")();
  assert.doesNotMatch(plain(str(UI.screens.cards())), ANY);
});

test("payment channels on: Wallet › Payment channels has one line when key cards are made or added, none without", async () => {
  await channels(true);
  // None made or added.
  localStorage.setItem("oh_mock_made_cards", "[]"); mk.importedCards = [];
  await UI.boot.find((f) => f.name === "loadCards")();
  let w = channelsScreen();
  assert.match(w, /Paying/, "the channels tab, on");
  assert.doesNotMatch(w, LINE);
  assert.doesNotMatch(w, ANY);
  // A public and a group card made only: still none.
  await madeThree();
  localStorage.setItem("oh_mock_made_cards", JSON.stringify(JSON.parse(localStorage.getItem("oh_mock_made_cards")).filter((m) => !m.card.holder_key)));
  await UI.boot.find((f) => f.name === "loadCards")();
  assert.doesNotMatch(channelsScreen(), LINE, "public and group cards only");
  // One key card made.
  await madeThree();
  w = channelsScreen();
  assert.equal(count(w, "cards that work as a key ("), 1, "one line");
  assert.deepEqual(LINE.exec(w).slice(1), ["1", "0"]);
  // And one added.
  await call("import_card", { input: "openhydra:card:holder.abc" });
  await UI.boot.find((f) => f.name === "loadCards")();
  assert.deepEqual(LINE.exec(channelsScreen()).slice(1), ["1", "1"]);
  // A cancelled key card no longer counts.
  localStorage.setItem("oh_mock_made_cards", JSON.stringify(JSON.parse(localStorage.getItem("oh_mock_made_cards")).map((m) => (m.card.holder_key ? { ...m, access: { status: "cancelled", cancelled_at_ms: Date.now() } } : m))));
  await UI.boot.find((f) => f.name === "loadCards")();
  assert.deepEqual(LINE.exec(channelsScreen()).slice(1), ["0", "1"]);
  // Off again: no line.
  await channels(false);
  assert.doesNotMatch(channelsScreen(), LINE);
});

test("the wording: who pays whom is said the right way round, and the model's name is said not to be recorded", () => {
  assert.equal(C.KEY_PAY_MAKER, MAKER);
  assert.equal(C.KEY_PAY_HOLDER, HOLDER);
  for (const s of [MAKER, HOLDER]) {
    assert.match(s, /^Payment channels are on: /);
    assert.match(s, /The model's name isn't recorded\.$/);
    assert.doesNotMatch(s, /holder scope|voucher|ledger|on-chain|x402|Solana/i, "no jargon");
  }
  assert.match(HOLDER, /this computer pays the one that made the card/, "the holder pays the maker");
  assert.match(MAKER, /which computers pay yours/, "the maker is paid");
});
