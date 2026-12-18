// Card access design, step S1 (9 Dec 2026): who can use a model is chosen while making its card.
// One path for changing sharing (Share models' setModelScope / applyShare, exported), the card
// maker's steps 1 and 2 with real choices ("Only people who hold the card" still Planned), the
// warning about cards already sent (4.3), the real "Works for" of a card just made, and the share
// targets sending the card as a web address (6.1), so X takes it. Against the preview's stand-in
// backend. Run with `node --test desktop/ui-tests/app-card-scope.test.mjs`.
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
const share = await import("../ui/app/s-share.js");
const warn = await import("../ui/app/cardwarn.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
const OWN = "5a1f".repeat(16), OTHER = "9c3e".repeat(16);
const group = (pk, label, role = "owner") => ({ swarm_public_key: pk, fingerprint: pk.slice(0, 16), label, role, created_at: 0, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] });
mk.swarms = [group(OWN, "Roberts family"), group(OTHER, "Studio rig")];
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const dialog = () => { S.modal = S.modal?.name === "cardnew" ? S.modal : { name: "cardnew" }; return plain(str(UI.modals.cardnew().b)); };
const copied = [];
navigator.clipboard.writeText = async (t) => { copied.push(t); };

/** The share policy as the backend holds it, and the app reading it again. */
async function setPolicy(p, sharing = mk.provider) {
  mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, ...p };
  mk.provider = sharing;
  await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
}
function freshMaker(model) {
  Object.assign(S.cw, { step: 1, model, reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: model, ttl: "30" });
  S.modal = { name: "cardnew" };
  UI.modals.cardnew();   // drawn once: the dialog is open (a dialog first drawn on its last step starts again)
}
/** Run an action that may ask in the in-app confirm; answer it with `yes` (true/false), or none when null. */
async function withConfirm(run, yes) {
  const p = run();
  for (let i = 0; i < 50 && !S.confirm; i++) await wait(5);
  const asked = S.confirm ? { ...S.confirm } : null;
  if (asked && yes != null) (yes ? UI.acts.confirmYes : UI.acts.confirmNo)();
  await p;
  return asked;
}
const keptCards = (list) => localStorage.setItem("oh_mock_made_cards", JSON.stringify(list));
const keptCard = (model, swarm = "", days = 20) => ({ card: { model_id: model, swarm_public_key: swarm, signed_at: Date.now() - 86400000, expires_at: Date.now() + days * 86400000, libp2p_peer_id: "12D3KooWMockCardProvider99xyzABCDEF" }, magnet: "openhydra:card:x" + model + swarm, made_at_ms: Date.now() - 86400000 });

test("one path: Share models' setModelScope, applyShare and the rest are exported for the card maker", () => {
  for (const f of ["setModelScope", "applyShare", "agreeUncensored", "shareStateOf"]) assert.equal(typeof share[f], "function", f);
});

test("step 1: a model that isn't shared can be chosen, and says what comes next", async () => {
  await setPolicy({ mode: "list", models: [] }, false);
  freshMaker("");
  await cards.loadMade();
  const d = dialog();
  assert.match(d, /<button class="opt" role="radio" aria-checked="false" data-act="cwModel" data-arg="llama3\.2:1b">/, "enabled");
  assert.match(d, /Not shared yet\. You'll choose who can use it next\./);
  assert.doesNotMatch(d, /Switch it on in Share models first/);
});

test("step 2: two real choices, the current one preselected; card holders Planned with its reason; the group picker", async () => {
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" } }, false);
  freshMaker("tinyllama:latest");
  await UI.acts.cwNext();
  assert.equal(S.cw.step, 2); assert.equal(S.cw.reach, "group", "shared with groups now: preselected");
  let d = dialog();
  assert.match(d, /This also changes how the model is shared\./);
  assert.match(d, /<div role="radiogroup" aria-label="Who can use tinyllama:latest" class="col"><button class="opt" role="radio" aria-checked="false" data-act="cwReach" data-arg="public" ?><span class="rb"><\/span><span class="ob"><b>Everyone on OpenHydra<\/b><small>Listed on the network\. Anyone can find it and use it, with or without your card\.<\/small>/);
  assert.match(d, /aria-checked="true" data-act="cwReach" data-arg="group" ?><span class="rb"><\/span><span class="ob"><b>Only a private group<\/b><small>Not listed\. Only members of the group you choose\. Everyone else is refused\.<\/small>/);
  // (L7: the card-holder choice is real now; app-holder-cards.test.mjs)
  assert.match(d, /data-act="cwReach" data-arg="holder" ?><span class="rb"><\/span><span class="ob"><b>Only people who hold the card<\/b><small>Not listed\. Anyone you send the card to can use it, and so can anyone they pass it on to\. You can cancel the card at any time\./);
  assert.match(d, /Which group\?/, "two groups owned: a choice");
  assert.doesNotMatch(d, /I'm allowed to share this model/, "no licence box for a group card");
  // Everyone: the licence box, and Continue waits for it.
  UI.acts.cwReach("public");
  d = dialog();
  assert.match(d, /I'm allowed to share this model under its licence/);
  assert.match(str(UI.modals.cardnew().f), /data-act="cwNext" disabled/);
  // A model shared with everyone now: Everyone preselected.
  await setPolicy({ mode: "all", models: [] }, false);
  freshMaker("tinyllama:latest"); await UI.acts.cwNext();
  assert.equal(S.cw.reach, "public");
  // Owning no group: said, with a way to make one.
  const keep = mk.swarms; mk.swarms = [group("e7d2".repeat(16), "Acme lab", "member")];
  await cards.loadMade(); await UI.boot.find((f) => f.name === "loadCards")();
  freshMaker("tinyllama:latest"); await UI.acts.cwNext(); UI.acts.cwReach("group");
  d = dialog();
  assert.match(d, /You don't own a group yet\.[\s\S]*data-act="go" data-arg="groups">Create a group</);
  assert.match(str(UI.modals.cardnew().f), /data-act="cwNext" disabled/);
  mk.swarms = keep; await UI.boot.find((f) => f.name === "loadCards")();
});

test("Create: an unshared model chosen for everyone is shared (Share models' path, sharing started) and a public card is made", async () => {
  keptCards([]); await cards.loadMade();
  await setPolicy({ mode: "list", models: [] }, false);
  mk.exports = [];
  freshMaker("llama3.2:1b"); await UI.acts.cwNext();
  assert.equal(S.cw.reach, "", "not shared: nothing preselected");
  UI.acts.cwReach("public"); S.cw.consent = true;
  await UI.acts.cwNext();
  assert.equal(S.cw.step, 3);
  assert.equal(mk.exports.length, 0, "nothing changes before Create");
  await UI.acts.cardCreate();
  assert.equal(S.cw.step, 4);
  assert.ok(mk.sharePolicy.models.includes("llama3.2:1b"));
  assert.equal(mk.sharePolicy.scopes["llama3.2:1b"], "global");
  assert.ok(mk.sharePolicy.global_consent["llama3.2:1b"] > 0);
  assert.equal(mk.provider, true, "sharing was started (its own Start sharing? question)");
  assert.deepEqual(mk.exports.at(-1), { model: "llama3.2:1b", swarm: null, ttlSecs: 30 * 86400 });
});

test("Create: a group card limits the model to the group (bindings kept or extended) and is made for that group", async () => {
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "global" }, swarms: {} }, true);
  mk.exports = [];
  freshMaker("tinyllama:latest"); await UI.acts.cwNext();
  UI.acts.cwReach("group"); S.cw.group = OTHER;
  await UI.acts.cwNext();
  await UI.acts.cardCreate();
  assert.equal(S.cw.step, 4);
  assert.equal(mk.sharePolicy.scopes["tinyllama:latest"], "private");
  assert.equal(mk.sharePolicy.swarms["tinyllama:latest"], undefined, "unbound stays unbound");
  assert.deepEqual(mk.exports.at(-1), { model: "tinyllama:latest", swarm: OTHER, ttlSecs: 30 * 86400 });
  // Already limited to one group: the chosen group is added.
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" }, swarms: { "tinyllama:latest": [OWN] } }, true);
  freshMaker("tinyllama:latest"); await UI.acts.cwNext();
  assert.equal(S.cw.group, OWN, "the bound group is picked first");
  S.cw.group = OTHER; await UI.acts.cwNext();
  await UI.acts.cardCreate();
  assert.deepEqual(mk.sharePolicy.swarms["tinyllama:latest"], [OWN, OTHER]);
});

test("a declined system question leaves sharing and the card list as they were, quietly", async () => {
  keptCards([]); await cards.loadMade();
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" } }, true);
  const before = JSON.stringify(mk.sharePolicy);
  mk.exports = []; mk.declineGlobal = true; S.toasts = [];
  freshMaker("tinyllama:latest"); await UI.acts.cwNext();
  UI.acts.cwReach("public"); S.cw.consent = true; await UI.acts.cwNext();
  await UI.acts.cardCreate();
  mk.declineGlobal = false;
  assert.ok(mk.globalAsked.includes("tinyllama:latest"), "Share with everyone? was asked");
  assert.equal(S.cw.step, 3, "still on the last step");
  assert.equal(JSON.stringify(mk.sharePolicy), before, "sharing unchanged");
  assert.equal(mk.exports.length, 0, "no card made");
  assert.equal((await call("made_cards")).cards.length, 0, "the card list unchanged");
  assert.ok(!S.toasts.some((t) => t.err), "nothing alarming");
  // An unshared model whose Start sharing? is declined: put back as it was.
  await setPolicy({ mode: "list", models: [] }, false);
  const before2 = JSON.stringify(mk.sharePolicy);
  mk.declineStart = true;
  freshMaker("llama3.2:1b"); await UI.acts.cwNext(); UI.acts.cwReach("public"); S.cw.consent = true; await UI.acts.cwNext();
  await UI.acts.cardCreate();
  mk.declineStart = false;
  assert.equal(S.cw.step, 3); assert.equal(mk.exports.length, 0);
  assert.deepEqual(mk.sharePolicy.models, JSON.parse(before2).models, "the file put back");
  assert.equal(mk.provider, false);
});

test("the warning counts the cards that stop, by the design's table, in its words", () => {
  const c = (kind, swarm = null, days = 5) => ({ model: "qwen3:8b", kind, swarm, status: "valid", expires_at_ms: Date.now() + days * 86400000 });
  const list = [c("public"), c("private", OWN), c("private", OTHER), c("public", null, -1), { ...c("public"), model: "other:1b" }];
  assert.deepEqual(warn.cardsThatStop(list, "qwen3:8b", "global"), { public: 0, group: 0, holder: 0 }, "to everyone: nothing stops");
  assert.deepEqual(warn.cardsThatStop(list, "qwen3:8b", "private"), { public: 1, group: 0, holder: 0 }, "to every group: public cards stop");
  assert.deepEqual(warn.cardsThatStop(list, "qwen3:8b", "private", [OWN]), { public: 1, group: 1, holder: 0 }, "to one group: the other group's card stops");
  assert.deepEqual(warn.cardsThatStop(list, "qwen3:8b", "device"), { public: 1, group: 2, holder: 0 });
  assert.deepEqual(warn.cardsThatStop(list, "qwen3:8b", "off"), { public: 1, group: 2, holder: 0 }, "expired and other models' cards aren't counted");
  assert.equal(warn.stopWords("qwen3:8b", { public: 1, group: 1, holder: 0 }), "2 cards you sent for qwen3:8b will stop working: 1 public card and 1 group card. People who hold them will be told the model isn't available.");
  assert.equal(warn.stopWords("qwen3:8b", { public: 2, group: 0, holder: 0 }), "2 cards you sent for qwen3:8b will stop working: 2 public cards. People who hold them will be told the model isn't available.");
  assert.equal(warn.stopWords("qwen3:8b", { public: 0, group: 0, holder: 0 }), "");
});

test("Share models asks before a change that stops cards: Cancel keeps sharing as it was, Change anyway saves", async () => {
  keptCards([keptCard("tinyllama:latest"), keptCard("tinyllama:latest", OWN)]);
  await cards.loadMade();
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "global" } }, true);
  let saves = mk.policySaves || 0;
  const asked = await withConfirm(() => UI.acts.setReach("device:tinyllama:latest"), false);
  assert.equal(asked.title, "Change who can use tinyllama:latest?");
  assert.equal(asked.body, "2 cards you sent for tinyllama:latest will stop working: 1 public card and 1 group card. People who hold them will be told the model isn't available.");
  assert.equal(asked.yes, "Change anyway"); assert.equal(asked.no, "Cancel");
  assert.equal(mk.policySaves || 0, saves, "Cancel: nothing saved");
  await withConfirm(() => UI.acts.setReach("device:tinyllama:latest"), true);
  assert.equal(mk.sharePolicy.scopes["tinyllama:latest"], "device", "Change anyway: saved");
  // Switching it off asks too.
  await setPolicy({ mode: "list", models: ["tinyllama:latest"], scopes: { "tinyllama:latest": "global" } }, true);
  saves = mk.policySaves || 0;
  const off = await withConfirm(() => UI.acts.shareToggle("tinyllama:latest"), false);
  assert.match(off.body, /^2 cards you sent for tinyllama:latest will stop working/);
  assert.equal(mk.policySaves || 0, saves);
  // To every group: only the public card stops. To everyone: nothing to ask.
  const priv = await withConfirm(() => UI.acts.setReach("group:tinyllama:latest"), false);
  assert.match(priv.body, /^1 card you sent for tinyllama:latest will stop working: 1 public card\./);
  await setPolicy({ mode: "list", models: ["tinyllama:latest"], scopes: { "tinyllama:latest": "private" } }, false);
  const wide = await withConfirm(() => UI.acts.setReach("public:tinyllama:latest"), null);
  assert.equal(wide, null, "widening stops no card: no question");
  keptCards([]); await cards.loadMade();
});

test("the card maker shows the warning in step 2 and asks again before Create; Cancel makes nothing", async () => {
  keptCards([keptCard("tinyllama:latest")]); await cards.loadMade();
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "global" } }, true);
  mk.exports = [];
  freshMaker("tinyllama:latest"); await UI.acts.cwNext();
  UI.acts.cwReach("group"); S.cw.group = OWN;
  assert.match(dialog(), /1 card you sent for tinyllama:latest will stop working: 1 public card\. People who hold them will be told the model isn't available\./);
  await UI.acts.cwNext();
  const asked = await withConfirm(() => UI.acts.cardCreate(), false);
  assert.ok(asked, "asked before the save");
  assert.equal(mk.sharePolicy.scopes["tinyllama:latest"], "global"); assert.equal(mk.exports.length, 0);
  keptCards([]); await cards.loadMade();
});

test("the card just made says who it works for and until when; the lifetime chosen is the card's", async () => {
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" } }, true);
  freshMaker("tinyllama:latest"); await UI.acts.cwNext(); S.cw.group = OWN; await UI.acts.cwNext();
  S.cw.ttl = "7";
  assert.match(dialog(), /data-bind="cw\.ttl"[\s\S]*<option value="7" selected>7 days<\/option>/);
  assert.doesNotMatch(dialog(), /class="planned"[^>]*>[\s\S]*data-bind="cw\.ttl"/, "the lifetime isn't Planned");
  await UI.acts.cardCreate();
  assert.equal(mk.exports.at(-1).ttlSecs, 7 * 86400);
  let d = dialog();
  assert.match(d, /<dt>Works for<\/dt><dd>Members of Roberts family only<\/dd><dt>Until<\/dt><dd>[^<]+ \(7 days from when it was made\)<\/dd>/);
  assert.doesNotMatch(d, /It works for 30 days/);
  await setPolicy({ mode: "all", models: [] }, true);
  freshMaker("tinyllama:latest"); await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext();
  await UI.acts.cardCreate();
  d = dialog();
  assert.match(d, /<dt>Works for<\/dt><dd>Everyone on OpenHydra<\/dd>/);
});

test("share targets send the card as a web address; X takes it; Copy link stays the openhydra: link, Copy web link copies the address", async () => {
  const magnet = "openhydra:card:" + "A".repeat(1100);
  const web = cards.webLinkOf(magnet);
  assert.equal(web, "https://openhydra.co/card#" + magnet);
  for (const group of [null, "Roberts family"]) {
    const f = { name: "qwen3:8b", link: web, group };
    const x = cards.shareTarget("x", f);
    assert.ok(x.url, "X is on");
    const post = new URL(x.url).searchParams.get("text");
    assert.ok(post.endsWith("\n" + web));
    assert.ok([...cards.shareText("qwen3:8b", group)].length + 1 + 23 <= 280, "fits, counting the address as 23");
    for (const t of ["whatsapp", "reddit", "email"]) assert.ok(decodeURIComponent(cards.shareTarget(t, f).url).includes(web), t);
  }
  assert.match(cards.shareText("qwen3:8b"), /paste this link into Add a card in the OpenHydra app/);
  // A message too long even so (a very long group name) is refused, saying why.
  assert.ok(cards.shareTarget("x", { name: "m", link: web, group: "g".repeat(200) }).why);
  // In the sheet: X is a working button; the targets get the web address.
  await setPolicy({ mode: "all", models: [] }, true);
  freshMaker("tinyllama:latest"); await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext(); await UI.acts.cardCreate();
  dialog(); await wait(20);   // the link's form waits for card_summary
  const d = dialog();
  assert.match(d, /data-act="cardShareTo" data-arg="x\|tinyllama:latest"/);
  assert.doesNotMatch(d, /longer than X allows/);
  assert.match(d, /That page isn't online yet, so the message tells people to paste the link into Add a card in OpenHydra\./);
  copied.length = 0;
  UI.acts.cardCopy("link|tinyllama:latest"); UI.acts.cardCopy("web|tinyllama:latest"); await wait(5);
  assert.match(copied[0], /^openhydra:card:/);
  assert.match(copied[1], /^https:\/\/openhydra\.co\/card#openhydra:card:/, "the plain link (previews parked, 11 Dec 2026)");
  const opened = []; globalThis.open = (u) => opened.push(u);
  await UI.acts.cardShareTo("x|tinyllama:latest");
  assert.match(decodeURIComponent(opened[0]), /https:\/\/openhydra\.co\/card#openhydra:card:/);
  S.modal = null;
});

test("Telegram, Discord and Slack: Telegram's own share page; Discord and Slack copy the message and open their web app; the order; the group line everywhere", async () => {
  assert.deepEqual(cards.SHARE_TARGETS.map(([k]) => k), ["whatsapp", "telegram", "x", "reddit", "discord", "slack", "email"]);
  const web = cards.webLinkOf("openhydra:card:pGJ+b2/RlbF9=&?#x");
  for (const group of [null, "Roberts family"]) {
    const f = { name: "qwen3:8b", link: web, group }, text = cards.shareText("qwen3:8b", group);
    const tg = new URL(cards.shareTarget("telegram", f).url);
    assert.equal(tg.origin + tg.pathname, "https://t.me/share/url");
    assert.equal(tg.searchParams.get("url"), web, "the link, encoded");
    assert.equal(tg.searchParams.get("text"), text);
    assert.match(cards.shareTarget("telegram", f).url, /url=https%3A%2F%2Fopenhydra\.co%2Fcard%23openhydra%3Acard%3ApGJ%2Bb2%2FRlbF9%3D%26%3F%23x&text=/);
    for (const [k, url] of [["discord", "https://discord.com/channels/@me"], ["slack", "https://app.slack.com/client"]]) {
      const t = cards.shareTarget(k, f);
      assert.equal(t.url, url); assert.equal(t.copy, text + "\n\n" + web);
    }
    if (group) for (const k of ["whatsapp", "telegram", "x", "reddit", "discord", "slack", "email"]) {
      const t = cards.shareTarget(k, f);
      assert.match(decodeURIComponent(t.copy || t.url), /It only works for members of the private group “Roberts family”\./, k);
    }
  }
  // In the sheet: the buttons in order, the note; a click copies, then opens, then says so.
  await setPolicy({ mode: "all", models: [] }, true);
  freshMaker("tinyllama:latest"); await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext(); await UI.acts.cardCreate();
  dialog(); await wait(20);   // the link's form waits for card_summary
  const d = dialog();
  const order = [...d.matchAll(/data-act="cardShareTo" data-arg="(\w+)\|/g)].map((x) => x[1]);
  assert.deepEqual(order, ["whatsapp", "telegram", "x", "reddit", "discord", "slack", "email"]);
  assert.match(d, /Discord and Slack have no share page, so the message is copied for you to paste\./);
  for (const [k, label, url] of [["discord", "Discord", "https://discord.com/channels/@me"], ["slack", "Slack", "https://app.slack.com/client"]]) {
    copied.length = 0; const opened = []; globalThis.open = (u) => opened.push(u); S.toasts = [];
    await UI.acts.cardShareTo(k + "|tinyllama:latest");
    assert.equal(copied.length, 1);
    assert.match(copied[0], /^Here is a card for tinyllama:latest on OpenHydra\. To use the model, paste this link into Add a card in the OpenHydra app\. New to OpenHydra\? Get the app at https:\/\/openhydra\.co\/downloads\n\nhttps:\/\/openhydra\.co\/card#openhydra:card:/);
    assert.deepEqual(opened, [url]);
    assert.equal(S.toasts.at(-1).msg, `Message copied. Paste it into a ${label} chat.`);
  }
  const opened = []; globalThis.open = (u) => opened.push(u);
  await UI.acts.cardShareTo("telegram|tinyllama:latest");
  assert.match(opened[0], /^https:\/\/t\.me\/share\/url\?url=https%3A%2F%2Fopenhydra\.co%2Fcard%23openhydra%3Acard%3A/);
  S.modal = null;
});
