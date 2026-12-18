// 12 Dec 2026 (owner): the message sent with a card says where to get the app; a card that works as a
// key says it is one; and the share sheet no longer has "Copy magnet string" (it copied exactly what
// Copy link copies). Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-share-message-1212.test.mjs`.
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
const OWN = "5a1f".repeat(16);
mk.swarms = [{ swarm_public_key: OWN, fingerprint: "5A1F", label: "Roberts family", role: "owner", created_at: 0, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] }];
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const copied = []; navigator.clipboard.writeText = async (t) => { copied.push(t); };
const opened = []; globalThis.open = (u) => { opened.push(u); return null; };
async function setPolicy(p) { mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, ...p }; mk.provider = true; await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus(); }
async function answer(run, yes) { const p = run(); for (let i = 0; i < 60 && !S.confirm; i++) await wait(5); if (S.confirm) (yes ? UI.acts.confirmYes : UI.acts.confirmNo)(); await p; }
async function make(model, reach) {
  await setPolicy({ mode: "all", models: [] });
  Object.assign(S.cw, { step: 1, model, reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: model, ttl: "30", includeGuess: false, noSource: false, srcOpen: false, srcText: "", srcMsg: "", srcErr: "", anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew();
  await UI.acts.cwNext(); UI.acts.cwReach(reach); if (reach === "group") S.cw.group = OWN; S.cw.consent = true;
  await answer(() => UI.acts.cwNext(), true); UI.modals.cardnew(); await wait(20);
  await answer(() => UI.acts.cardCreate(), true); await wait(30);
  S.modal = { name: "cardshare", arg: model }; const sheet = str(UI.modals.cardshare(model).b); await wait(30);
  return sheet;
}
const GET = "New to OpenHydra? Get the app at https://openhydra.co/downloads";
const KEY = "This link works as a key: anyone who has it can use the model, so please don't pass it on.";
const TARGETS = cards.SHARE_TARGETS.map(([k]) => k);
/** Every message a share button produces for a card: the clipboard's, else the one in the web address. */
async function messages(model, holder) {
  const out = {};
  for (const t of TARGETS) {
    copied.length = 0; opened.length = 0;
    await answer(() => UI.acts.cardShareTo(t + "|" + model), true); await wait(5);
    if (copied.length) { out[t] = copied[0]; continue; }
    const u = new URL(opened[0]);
    out[t] = t === "telegram" ? u.searchParams.get("text") : u.protocol === "mailto:" ? new URLSearchParams(opened[0].split("?")[1]).get("body") : u.searchParams.get("text");
  }
  return out;
}

test("the message: the website's downloads page in every share, for every kind of card", async () => {
  mk.extraOllama = ["qwen2.5:0.5b"]; await live.refreshEngines();
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  assert.equal(cards.GET_APP, "https://openhydra.co/downloads");
  for (const [model, reach] of [["qwen2.5:0.5b", "public"], ["llama3.2:1b", "group"], ["tinyllama:latest", "holder"]]) {
    await make(model, reach);
    const m = await messages(model, reach === "holder");
    for (const t of TARGETS) assert.ok(m[t] && m[t].includes(GET), `${reach} ${t}: ${m[t]}`);
    S.modal = null;
  }
});

test("a card that works as a key says so, in every share; the others don't", async () => {
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  for (const [model, reach] of [["qwen2.5:0.5b", "public"], ["llama3.2:1b", "group"], ["tinyllama:latest", "holder"]]) {
    await make(model, reach);
    const m = await messages(model, reach === "holder");
    for (const t of TARGETS) assert.equal(m[t].includes(KEY), reach === "holder", `${reach} ${t}`);
    S.modal = null;
  }
  // The order: what it is, (the group), (the key line), where to get the app; the link after a blank line.
  assert.equal(cards.shareText("m"), "Here is a card for m on OpenHydra. To use the model, paste this link into Add a card in the OpenHydra app. " + GET);
  assert.equal(cards.shareText("m", "G"), "Here is a card for m on OpenHydra. To use the model, paste this link into Add a card in the OpenHydra app. It only works for members of the private group “G”. " + GET);
  assert.equal(cards.shareText("m", null, { holder: true }), "Here is a card for m on OpenHydra. To use the model, paste this link into Add a card in the OpenHydra app. " + KEY + " " + GET);
});

test("X still fits: the longer message stays under 280 for an ordinary group name, and a too-long one is still refused", () => {
  for (const group of [null, "Roberts family"]) assert.ok(cards.shareTarget("x", { name: "qwen2.5:0.5b", link: "https://openhydra.co/card#x", group }).url, String(group));
  assert.ok(cards.shareTarget("x", { name: "m", link: "L", group: "g".repeat(200) }).why);
});

test("no 'Copy magnet string' in any card's share sheet: Copy link copies the same; Copy JSON stays", async () => {
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  S.adv = true;   // the technical view, where Copy JSON (and the old button) live
  for (const [model, reach] of [["qwen2.5:0.5b", "public"], ["llama3.2:1b", "group"], ["tinyllama:latest", "holder"]]) {
    const sheet = await make(model, reach);
    assert.doesNotMatch(sheet, /Copy magnet string|data-arg="magnet\|/, reach);
    assert.match(sheet, /data-act="cardCopy" data-arg="json\|/, reach);
    assert.match(sheet, /data-act="cardCopy" data-arg="link\|/, reach);
    S.modal = null;
  }
  S.adv = false;
});
