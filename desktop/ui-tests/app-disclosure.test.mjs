// Progressive disclosure (owner, 20 Dec 2026): "Move edge cases, multi-sentence caveats, and 'how it
// works' explanations behind More ⌄, a ? tooltip, or docs, never stack prose footnotes under tables."
// Checked here: no visible paragraph sits directly under a table or a card grid on the main list
// screens (the note is one "About this list ⌄" line, its text behind it); Settings search still finds
// the rows whose explanation is behind More (it searches setting names); and the warnings a person
// must see before deciding stay in view in their windows. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-disclosure.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const kit = await import("../ui/app/kit.js");
const cards = await import("../ui/app/s-cards.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
const day = 86400000, k = (h) => h.repeat(16), OWNED = "9a8b".repeat(16), MEMBER = "7c6d".repeat(16);
mk.swarms = [
  { swarm_public_key: OWNED, fingerprint: "9A8B 9A8B", label: "Family", role: "owner", created_at: Date.now() - 9 * day, backed_up_at: Date.now() - day, auto_renew: true, advertised: [], pending: [],
    members: [{ member_public_key: k("dd01"), fingerprint: "KEYF DD01", device_code: "MEM1 CODE 1111 2222", label: "Asha's laptop", issued_at: Date.now() - day, expires_at: Date.now() + 80 * day, renewable: true, keys: [k("dd01")], grant: "member", teams: [], models: [], renew_asked_at: null, renew_allowed: false }],
    member_count: 1, revoked_members: [{ member_public_key: k("ee01"), fingerprint: "KEYF EE01", device_code: "MEM2 CODE 3333 4444", label: "Old box", revoked_at: Date.now() - day }], catalogue: [{ name: "qwen2.5:7b" }], catalogue_version: 1, proposed_models: [] },
  { swarm_public_key: MEMBER, fingerprint: "7C6D 7C6D", label: "Lab", role: "member", created_at: Date.now() - day, credential_expires_at: Date.now() + 60 * day, member_can_provide: true, members: [], pending: [], catalogue: [], auto_renew: null, device_code: "MYDE VICE CODE 0001", advertised: [], joined_after_backup: false },
];
mk.provider = true; mk.sharingConfirmed = true;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/&rsaquo;/g, "›").replace(/&lt;/g, "<").replace(/&gt;/g, ">");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const draw = async (screen, set = {}) => { S.moreOpen = {}; Object.assign(S, set); S.screen = screen; str(UI.screens[screen]()); await wait(30); return plain(str(UI.screens[screen]())); };
const modal = async (name, arg) => { S.moreOpen = {}; S.modal = { name, arg }; str(html`${UI.modals[name](arg).b}`); await wait(20); const m = UI.modals[name](arg); return plain(str(html`${m.b}${m.f || ""}`)); };

/** The end of the element whose start tag begins at `at` (tags of the same name counted). */
function endOf(p, at) {
  const name = /^<([a-z0-9]+)/.exec(p.slice(at))[1], rx = new RegExp(`<${name}[\\s>]|</${name}>`, "g");
  rx.lastIndex = at; let depth = 0, m;
  while ((m = rx.exec(p))) { depth += m[0].startsWith("</") ? -1 : 1; if (!depth) return m.index + m[0].length; }
  return p.length;
}
/** What a person sees: the page without the explanations that are closed. */
function visible(p) {
  let out = p, at;
  while ((at = out.search(/<div class="setfull" id="[^"]+" hidden>/)) >= 0) out = out.slice(0, at) + out.slice(endOf(out, at));
  return out;
}
const text = (m) => m.replace(/<button class="lnk setmore"[\s\S]*?<\/button>/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
const sentences = (t) => (t.match(/[.!?](\s|$)/g) || []).length;
/**
 * For each table and card grid on a page: the first element after it (past the closing tags of its
 * wrappers), as [its start tag, its visible text]. A note there must be a "More" line, not prose.
 */
function afterLists(page) {
  const p = visible(page), out = [];
  for (const m of p.matchAll(/<table[\s>]|<div class="gauto"/g)) {
    let i = endOf(p, m.index);
    for (;;) { const s = /^\s*<\/[a-z0-9]+>/.exec(p.slice(i)); if (!s) break; i += s[0].length; }
    const rest = p.slice(i).replace(/^\s+/, "");
    if (!rest.startsWith("<")) { out.push(["(text)", text(rest.split("<")[0])]); continue; }
    const tag = /^<[^>]+>/.exec(rest)[0], start = p.indexOf(rest.slice(0, 40), i);
    out.push([tag, text(p.slice(start, endOf(p, start)))]);
  }
  return out;
}
/** A visible paragraph of prose: a text element (not a row of controls, a panel or a More line) with more than one sentence or a long line. */
const prose = ([tag, t]) => /^<(p|small|dl|span|div)\b/.test(tag) && !/class="[^"]*\b(listnote|morenote|row|panel|phd|tabs|gauto|tw)\b/.test(tag) && (sentences(t) >= 2 || t.length > 90);

const LISTS = [
  ["Models", "models", { modelTab: "shared" }, []],
  ["Cards › My cards", "cards", { cardTab: "mine" }, ["cards.mine.list-note"]],
  ["Share › Models", "share", { shareTab: "models" }, ["share.models.list-note"]],
  ["Network › Peers", "network", { netTab: "peers", adv: true }, ["network.peers-note"]],
  ["Wallet › How credits work", "wallet", { walletTab: "credits", adv: false }, ["wallet.credits-note"]],
  ["Wallet › History", "wallet", { walletTab: "history" }, ["wallet.history-note"]],
  ["Private groups › Members", "groups", { groupId: OWNED, groupTab: "members", grpRemoved: true }, ["groups.members-note", "groups.removed-note"]],
];

test("no visible paragraph sits directly under a table or a card grid on the main list screens", async () => {
  // The check itself: a stacked footnote is caught; a More line, a row of controls and a closed note aren't.
  const T = '<div class="panel tw"><table><tr><td>x</td></tr></table></div>';
  assert.ok(afterLists(T + '<span class="sm sub">Credits a token. For example, a chat counts.</span>').some(prose));
  assert.ok(afterLists('<div class="panel">' + T + '<p class="sub">' + "A long line of prose that goes on and on about how the list works underneath, at length".repeat(1) + ' and more.</p></div>').some(prose));
  assert.ok(!afterLists(T + str(kit.moreNote("t.n", "One. Two. Three."))).some(prose));
  assert.ok(!afterLists(T + '<div class="row"><span class="sm sub grow">2 peers. </span><button class="btn sm gh">Show more</button></div>').some(prose));
  const found = [], seen = [];
  for (const [label, screen, set, keys] of LISTS) {
    const p = await draw(screen, set);
    const after = afterLists(p);
    seen.push(`${label}: ${after.length}`);
    for (const a of after) if (prose(a)) found.push(`${label}: ${a[0]} “${a[1].slice(0, 120)}”`);
    // The note that was there is now one line, "About this list ⌄" (or its like), with the note behind it, closed.
    for (const key of keys) {
      const id = key.toLowerCase().replace(/[^a-z0-9]+/g, "-");
      assert.match(p, new RegExp(`<div class="morenote"><button class="lnk setmore" id="mb-${id}" aria-expanded="false" aria-controls="more-${id}" aria-label="More about [^"]+" data-act="moreToggle" data-arg="${key.replace(/\./g, "\\.")}">About [^<]+<svg`), `${label}: ${key}`);
      assert.match(p, new RegExp(`<div class="setfull" id="more-${id}" hidden>`), `${label}: ${key} is closed`);
    }
    S.adv = false;
  }
  assert.ok(LISTS.every(([label]) => seen.some((s) => s.startsWith(label + ": ") && !s.endsWith(": 0"))), "every screen drew its list: " + seen.join(", "));
  assert.deepEqual(found, []);
});

test("a note under a list keeps its whole text behind “About this list”; opening it shows it in place and saves nothing", async () => {
  let p = await draw("share", { shareTab: "models" });
  assert.match(p, /<div class="setfull" id="more-share-models-list-note" hidden>[^<]*Turning one off stops new requests at once/);
  const stored = localStorage.length;
  UI.acts.moreToggle("share.models.list-note");
  S.screen = "share"; p = plain(str(UI.screens.share()));
  assert.match(p, /id="mb-share-models-list-note" aria-expanded="true" aria-controls="more-share-models-list-note" aria-label="Less about [^"]+" data-act="moreToggle" data-arg="share\.models\.list-note">About this list<svg/, "the label stays; the chevron turns");
  assert.match(visible(p), /Turning one off stops new requests at once/, "open: in view");
  assert.equal(localStorage.length, stored, "nothing saved");
  S.moreOpen = {};
  // Wallet: the table's unit is in view above it; the example and the tally rules are behind the note.
  p = await draw("wallet", { walletTab: "credits" });
  assert.match(visible(p), /<span class="sm sub">Credits a token\.<\/span><div class="tw"><table>/);
  assert.doesNotMatch(visible(p), /A heavy taker waits a little before each answer/);
  assert.match(p, /<div class="setfull" id="more-wallet-credits-note" hidden>[\s\S]*A heavy taker waits a little before each answer, about 2 seconds at most\./);
});

test("the More keys on a screen are unique, so a repaint keeps focus on the button pressed", async () => {
  for (const [label, screen, set] of LISTS) {
    const ids = [...(await draw(screen, set)).matchAll(/ id="(m(?:b|ore)-[^"]*)"/g)].map((m) => m[1]);
    assert.equal(new Set(ids).size, ids.length, label);
    S.adv = false;
  }
  assert.equal(UI.acts.moreToggle(""), false);
});

// Settings search looks at setting NAMES (s-prefs.js TABS), never at descriptions, so a row whose
// explanation is behind More is found as before; the explanation is on its row, closed.
async function settings(tab, q = "") { S.moreOpen = {}; S.settingsOpen = true; S.prefTab = tab; S.prefq = q; str(UI.settingsSheet()); await wait(10); return plain(str(UI.settingsSheet())); }
test("Settings search still finds rows whose long text is now behind More", async () => {
  for (const [q, tab, name, hidden] of [
    ["trusted", "trust", "Only use trusted peers", /Fewer models will be available at first; if no peer qualifies, a request fails and says so\./],
    ["hugging", "privacy", "Finding models on Hugging Face", /When you open Models › Discover with nothing typed: a request for Hugging Face's most downloaded models/],
    ["bootstrap", "network", "Bootstrap servers", /The first servers this device talks to, to find the rest\. One address per line\./],
    ["awake", "sharing", "Resume sharing when OpenHydra opens", null],
  ]) {
    const found = await settings("general", q);
    if (hidden) {
      assert.match(found, new RegExp(`<button class="nv prefhit" data-act="set" data-arg="prefTab=${tab}" title="${name}"><span class="t">${name}</span></button>`), `“${q}” finds ${name}`);
      const p = await settings(tab);
      const at = p.indexOf(name);
      assert.ok(at > 0, name);
      assert.match(p, hidden, `${name}: its explanation is on the page`);
      assert.doesNotMatch(visible(p), hidden, `${name}: and behind More while closed`);
    } else {
      assert.match(found, /No setting matches “awake”\./, "descriptions are not searched (as before this pass)");
    }
  }
  S.settingsOpen = false; S.prefq = "";
});

test("warnings a person decides on stay in view in their windows and rows", async () => {
  // Delete a model: it can't be undone (Share models).
  const del = visible(await modal("delmodel", "tinyllama:latest"));
  assert.match(del, /<b>This can't be undone:<\/b> to use it again, you download it again\./);
  // A group's backup: the passphrase can't be recovered.
  assert.match(visible(await modal("groupbackup", OWNED)), /Anyone with both can run your group, so keep them apart\. <b>A lost passphrase can't be recovered\.<\/b>/);
  // Delete this group / Leave this group, on the group's Settings tab.
  let p = visible(await draw("groups", { groupId: OWNED, groupTab: "settings" }));
  assert.match(p, /<b>Delete this group<\/b><div class="setline">Destroys the group key on this device\. Nobody can be added or renewed, and this device serves the group nothing\./);
  p = visible(await draw("groups", { groupId: MEMBER, groupTab: "settings" }));
  assert.match(p, /<b>Leave this group<\/b><div[^>]*>You lose access/);
  // Payment channels: what moves and what comes back, said where the money is put in.
  S.chOpenForm = { provider: "12D3KooWpeer", amount: "", err: "" };
  const ch = visible(await modal("chopen", "12D3KooWpeer"));
  assert.match(ch, /It is spent only on this provider's answers; what's left comes back when the channel closes\. The provider pays the network fee and the channel's rent \(about 0\.0017 SOL\), which it gets back when the channel closes\./);
  // Remove my data: what is deleted is listed in the window.
  assert.match(visible(await modal("removedata")), /<p>This deletes, from this device only:<\/p>[\s\S]*Your identity keys, so your reputation and group ownership are lost/);
  // A card that works as a key: the warning is in view in its share sheet.
  localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade();
  mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, mode: "all", models: [] };
  await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
  Object.assign(S.cw, { step: 1, model: "tinyllama:latest", reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: "tinyllama:latest", ttl: "30", includeGuess: false, noSource: false, srcOpen: false, srcText: "", srcMsg: "", srcErr: "", anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await UI.acts.cwNext();
  UI.acts.cwReach("holder"); S.cw.consent = true; await UI.acts.cwNext();
  UI.modals.cardnew(); await wait(20); await UI.acts.cardCreate();
  const sh = visible(await modal("cardshare", "tinyllama:latest"));
  assert.match(sh, /This link is a key\. Anyone who has it can use [^<]+ until the card expires or you cancel it\. Send it only to people you trust\./);
  assert.match(sh, /The key is the part of the link after "#", so anyone who has the link has the key\./, "and in the line under the share buttons");
  S.modal = null;
});

test("the kit's disclosure pieces: one button and one panel, the same as a settings row's", () => {
  S.moreOpen = {};
  const p = plain(str(kit.moreP("x.intro", "One line.", "The rest.", { cls: "sub", name: "the intro" })));
  assert.equal(p.replace(/<svg[\s\S]*?<\/svg>/, "<svg/>"), '<p class="sub setp">One line. <button class="lnk setmore" id="mb-x-intro" aria-expanded="false" aria-controls="more-x-intro" aria-label="More about the intro" data-act="moreToggle" data-arg="x.intro">More<svg/></button></p><div class="setfull" id="more-x-intro" hidden>The rest.</div>');
  const n = plain(str(kit.moreNote("x.list-note", "A note.", { name: "the list" })));
  assert.match(n, /^<div class="morenote"><button class="lnk setmore" id="mb-x-list-note" [^>]*aria-label="More about the list" data-act="moreToggle" data-arg="x\.list-note">About this list<svg[\s\S]*<\/button><div class="setfull" id="more-x-list-note" hidden>A note\.<\/div><\/div>$/);
  const e = plain(str(kit.empty("search", "Nothing yet", "One line.", "", "Why.", "x.empty")));
  assert.match(e, /<p>One line\. <button class="lnk setmore" id="mb-x-empty"[\s\S]*<\/button><\/p><div class="setfull" id="more-x-empty" hidden>Why\.<\/div>/);
  assert.equal(str(kit.empty("search", "T", "B")), str(html`<div class="empty"><span class="ei">${kit.ic("search", "lg")}</span><b>T</b><p>B</p></div>`), "without `full`, as before");
  const r = plain(str(kit.setrow("Same name", "Line.", "", "Full.", "", "x.row-a")));
  assert.match(r, /id="mb-x-row-a"[^>]*aria-label="More about Same name" data-act="moreToggle" data-arg="x\.row-a"/, "a row can take its own key");
});
