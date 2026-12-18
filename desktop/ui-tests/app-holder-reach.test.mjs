// A model only card holders can use ("holder", with the all-zero "no group" mark in its group list)
// is worded as card holders on every screen that words a reach, never as a private group; one also
// bound to a real group says both. And Model details' heading counts read in the singular and plural.
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-holder-reach.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const reach = await import("../ui/app/reach.js");
const { emit } = await import("../ui/bus.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.window.__ohMock;
const OWN = "5a1f".repeat(16), NG = "0".repeat(64);
mk.swarms = [{ swarm_public_key: OWN, fingerprint: "5A1F", label: "Roberts family", role: "owner", created_at: 0, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] }];
for (const f of UI.boot || []) await f();
await call("start_gateway");
const reread = async () => { await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus(); };
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const M = "tinyllama:latest";
async function policy(scope, swarms) {
  mk.sharePolicy = { version: 3, mode: "list", models: [M], default_scope: "global", scopes: { [M]: scope }, global_consent: {}, default_global_consent: 1, swarms: { [M]: swarms } };
  mk.provider = true; emit("share-policy-reset"); await reread();
}
reach.groupWords([OWN]); await wait(20);   // the group names are read once

test("one wording for every reach: card holders is its own case, never a private group; with a real group it says both", () => {
  const h = reach.reachText("holder", []);
  assert.deepEqual(h.pill, ["Card holders only", "br"]);
  assert.equal(h.now, "Shared with people who hold a card now.");
  assert.equal(h.row, "shared with card holders only");
  assert.equal(h.note, "You are sharing it with people who hold a card. It isn't listed on the network.");
  const hg = reach.reachText("holder", [OWN]);
  assert.equal(hg.now, "Shared with people who hold a card and your group Roberts family now.");
  assert.equal(hg.row, "shared with card holders and your group Roberts family");
  for (const t of [h, hg]) for (const v of Object.values(t)) assert.doesNotMatch(String(v), /private group|groups only|^Private$/, "never worded as a private group");
  assert.deepEqual(reach.groupsIn({ swarms: { [M]: [NG] } }, M), [], "the 'no group' mark is never a group");
  assert.equal(reach.reachText("private", []).now, "Shared with a private group now.");
  assert.equal(reach.reachText("global", []).now, "Shared with everyone on OpenHydra now.");
});

test("card maker step 1: a card-holders-only model shows 'Card holders only' and says so", async () => {
  await policy("holder", [NG]);
  S.cw = { ...S.cw, step: 1, model: M };
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
  const b = plain(str(UI.modals.cardnew().b));
  const row = b.slice(b.indexOf(`data-arg="${M}"`), b.indexOf("</button>", b.indexOf(`data-arg="${M}"`)));
  assert.match(row, /<span class="pill br">Card holders only<\/span>/);
  assert.match(row, /<small>Shared with people who hold a card now\.<\/small>/);
  assert.doesNotMatch(row, /Private|private group/);
  await policy("holder", [NG, OWN]);
  S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);   // opened again: reads the policy
  const b2 = plain(str(UI.modals.cardnew().b));
  assert.match(b2, /Shared with people who hold a card and your group Roberts family now\./);
  S.modal = null;
});

test("Model details: this computer's row says card holders, not 'your groups only'", async () => {
  await policy("holder", [NG]);
  S.screen = "models";
  UI.drawers.model(M); await wait(20);
  const d = plain(str(UI.drawers.model(M).b));
  assert.match(d, /<b style="font-weight:500">This computer<\/b><div class="xs dim">shared with card holders only/);
  assert.match(d, /You are sharing it with people who hold a card\. It isn't listed on the network\./);
  assert.doesNotMatch(d, /groups only/);
});

test("Share models: the row says Card holders, and 'and a group' when it is also bound to one", async () => {
  await policy("holder", [NG]);
  S.screen = "share"; S.shareTab = "models";
  let p = plain(str(UI.screens.share()));
  assert.match(p, /Card holders(?! <span class="dim">· and)/);
  await policy("holder", [NG, OWN]);
  p = plain(str(UI.screens.share()));
  assert.match(p, /Card holders <span class="dim">· and a group<\/span>/);
  S.screen = "home";
});

test("Model details' heading: 'has' and 'shares' for one, 'have' and 'share' for several", async () => {
  await policy("holder", [NG]);   // on this computer, not announced: 1 computer has it, 0 share it now
  S.screen = "models";
  UI.drawers.model(M); await wait(20);
  const d = plain(str(UI.drawers.model(M).b));
  const h = (d.match(/<h4 class="grow">([^<]*)<\/h4>/) || [])[1] || "";
  assert.match(h, /^\d+ computers? (has|have) it · \d+ shares? it now$|^\d+ computers? shares? it$/, h);
  for (const [n, verb] of [...h.matchAll(/(\d+) computers? (has|have)/g)].map((x) => [+x[1], x[2]])) assert.equal(verb, n === 1 ? "has" : "have", h);
  for (const [n, verb] of [...h.matchAll(/(\d+) (?:computers? )?(shares|share) it/g)].map((x) => [+x[1], x[2]])) assert.equal(verb, n === 1 ? "shares" : "share", h);
  const src = (await import("node:fs")).readFileSync(new URL("../ui/app/s-models.js", import.meta.url), "utf8");
  assert.doesNotMatch(src, /\} have it ·/, "no fixed 'have'");
});

// ── the Privacy table names the hosts the app really contacts (confirmation runs, 10 Dec) ──
test("Settings › Privacy: each row's 'Goes to' is the host the runs saw contacted", () => {
  S.settingsOpen = true; S.prefTab = "privacy";
  const p = plain(str(UI.settingsSheet()));
  const goes = (what) => (p.match(new RegExp(`<b style="font-weight:500">${what}<\\/b><\\/td><td class="mono sm">([^<]*)<\\/td>`)) || [])[1];
  assert.equal(goes("Model logos"), "huggingface.co, cdn-avatars.huggingface.co");
  assert.equal(goes("Update checks"), "dl.openhydra.co");
  assert.equal(goes("Model file check"), "huggingface.co, registry.ollama.ai");
  assert.equal(goes("City-level locations"), "download.db-ip.com");
  S.settingsOpen = false; S.prefTab = "general";
});

// ── "everyone" in a private deployment is everyone on that private network ──
test("private deployment: 'everyone' is worded as everyone on your private network on every screen and on the card picture", async () => {
  const ci = await import("../ui/app/cardimage.js");
  mk.saved = { ...(mk.saved || {}), public_network: false };
  await policy("global", []);
  try {
    const e = reach.everyoneText();
    assert.equal(e.label, "Everyone on your private network");
    assert.match(e.line, /It isn't OpenHydra's public network\./);
    assert.equal(reach.reachText("global", []).now, "Shared with everyone on your private network now.");
    // Card maker step 1 and step 2.
    S.cw = { ...S.cw, step: 1, model: M }; S.modal = { name: "cardnew" }; UI.modals.cardnew(); await wait(20);
    let b = plain(str(UI.modals.cardnew().b));
    assert.match(b, /<span class="pill ">Private network<\/span><\/span><small>Shared with everyone on your private network now\.<\/small>/);
    S.cw.step = 2; b = plain(str(UI.modals.cardnew().b));
    assert.match(b, /<b>Everyone on your private network<\/b><small>Listed on your private network only: every computer on it can find and use it, with or without your card\. It isn't OpenHydra's public network\.<\/small>/);
    assert.doesNotMatch(b, /Everyone on OpenHydra/);
    // Share models: the row, the menu and the Share flow.
    S.modal = null; S.screen = "share"; S.shareTab = "models";
    const sh = plain(str(UI.screens.share()));
    assert.match(sh, /Private network/); assert.doesNotMatch(sh, />Everyone</);
    const pop = plain(str(UI.pops.reach(M)));
    assert.match(pop, /<b style="font-weight:500">Everyone on your private network<\/b><span class="xs dim">Listed on your private network only, not on OpenHydra's public network<\/span>/);
    S.sf = { step: 3, only: [M], pick: { [M]: true }, reach: "" }; S.modal = { name: "shareflow" };
    assert.match(plain(str(UI.modals.shareflow().b)), /<b>Everyone on your private network<\/b><small>Only computers on your private network see it: it isn't OpenHydra's public network\./);
    S.sf = { step: 4, only: [M], pick: { [M]: true }, reach: "public", hostOk: true };
    assert.match(plain(str(UI.modals.shareflow().b)), /will be shared with <b>everyone on your private network<\/b>/);
    S.modal = null;
    // The card picture of a card made here: its reach pill.
    const f = ci.cardFacts({ model_id: M, expires_at: Date.now() + 86400000 }, { name: M, privateNetwork: true });
    assert.equal(f.reach, "network");
    assert.match(ci.cardSvg(f, { img: {}, fonts: {} }).svg, /Private network only/, "the picture's pill");
    assert.equal(ci.cardFacts({ model_id: M }, { name: M }).reach, "public");
  } finally { mk.saved.public_network = true; await live.refreshState(); }
  assert.equal(reach.everyoneText().label, "Everyone on OpenHydra");
});
