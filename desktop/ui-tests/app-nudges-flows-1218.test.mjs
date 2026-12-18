// The suggestions' guides and asks (owner, 18 Dec 2026): a suggestion's button opens a short guide on
// the tour's own coach cards, each step pointing at a real control of the screen it is on; more
// suggestions for what the app does; three asks (GitHub, a post on X, Discord) with stricter rules;
// "Show suggestions again" in Settings. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-nudges-flows-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { store } = await import("../ui/storage.js");
const core = await import("../ui/app/core.js");
const { S, UI, wireEvents } = core;
const shell = await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const N = await import("../ui/app/nudges.js");
const chats = await import("../ui/app/chats.js");
const live = await import("../ui/app/live.js");
const state = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const { REPO, DISCORD_URL } = await import("../ui/feedback.js");
const { parseMarkup, query } = await import("./markup-query.mjs");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
// Models of every kind Create makes, reachable (the network's list, through the local API).
const MEDIA = ["qwen2.5:7b", "flux-dev", "ace-step-music", "wan2.1-t2v"];
const reachable = () => state.setSnap({ ...(state.snap || {}), gateway_models: MEDIA });
reachable();

const DAY = 86400000, T0 = Date.UTC(2026, 11, 18, 10);
const clear = () => { store.set("oh_nudges", null); store.set("oh_offer_done", false); };
const reset = () => { S.drawer = null; S.pop = null; S.modal = null; S.confirm = null; S.settingsOpen = false; S.tour = 0; shell.endFlow(); S.toasts = []; };
const PUB = { sharing: false, strong: false, pub: true };
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
/** The whole window as the app draws it: title bar, sidebar, the screen, and what lies over it. */
const page = () => markupString(html`<div id="win" class="win">${UI.parts.tbar()}${UI.parts.side()}${UI.parts.main()}${UI.parts.over()}</div>`);
/** Draw, then let what the screen started reading come in, as the app paints again when it does. */
const settle = async () => { reachable(); page(); await new Promise((r) => setTimeout(r, 80)); reachable(); return page(); };
const handlers = {};
wireEvents({ addEventListener: (type, f) => { handlers[type] = f; } });
const key = (k) => handlers.keydown({ key: k, metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, preventDefault() {}, target: { matches: () => false } });

/**
 * A window for placing the card, built from the drawn markup: querySelector finds what the page's
 * would; `sized(el)` says whether an element has a size on screen (false: drawn but hidden).
 */
function fakeWin(markup, sized = () => true) {
  const els = parseMarkup(markup), nodes = new Map();
  let scrolled = 0;
  const node = (e) => {
    if (!e) return null;
    if (!nodes.has(e)) {
      const dataset = Object.fromEntries([...e.attrs].filter(([k]) => k.startsWith("data-")).map(([k, v]) => [k.slice(5).replace(/-(\w)/g, (_, c) => c.toUpperCase()), v]));
      nodes.set(e, { dataset, style: {}, scrollIntoView() { scrolled++; },
        getBoundingClientRect: () => (sized(e) ? { left: 300, top: 200, right: 420, bottom: 232, width: 120, height: 32 } : { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }) });
    }
    return nodes.get(e);
  };
  return { querySelector: (sel) => node(query(els, sel)), getBoundingClientRect: () => ({ left: 0, top: 0, right: 1280, bottom: 860, width: 1280, height: 860 }), scrolled: () => scrolled };
}

test("every guide: two to four steps, each complete, in the suggestions' words", () => {
  for (const n of N.NUDGES.filter((x) => x.flow)) {
    assert.deepEqual(UI.flows["nudge:" + n.id], n.flow, `${n.id}: its guide is the runner's`);
    assert.ok(n.flow[0].go, `${n.id}: the first step says which screen`);
    for (const [i, s] of n.flow.entries()) {
      const at = `${n.id} step ${i + 1}`;
      assert.equal(typeof s.at, "string", at);
      for (const k of ["title", "body"]) { assert.equal(typeof s[k], "string", at); assert.doesNotMatch(s[k], /[<>—]|  /, `${at}.${k}`); }
      assert.ok(s.title.length <= 40 && s.body.length <= 120, at);
      assert.match(s.body, /[.?!]$/, at);
      assert.ok(!s.side || s.side === "below" || s.side === "right", at);
      assert.ok(!s.align || s.align === "right", at);
      if (s.go) assert.ok(UI.screens[s.go.split("|")[0]], `${at}: ${s.go} is a screen`);
      // A guide points; the person presses. No step runs an action of its own.
      assert.deepEqual(Object.keys(s).filter((k) => !["go", "at", "side", "align", "title", "body"].includes(k)), [], at);
    }
  }
});

test("every guide's every step points at a control drawn on the screen it is on", async () => {
  clear();
  const seen = new Set();
  for (const n of N.NUDGES.filter((x) => x.flow)) {
    reset(); S.screen = "chat";
    assert.equal(UI.startFlow("nudge:" + n.id), true, n.id);
    let screen = "";
    for (const [i, s] of n.flow.entries()) {
      const at = `${n.id} step ${i + 1}`;
      if (s.go) screen = s.go.split("|")[0];
      const m = await settle(), els = parseMarkup(m);
      assert.equal(S.screen, screen, `${at}: on ${screen}`);
      assert.ok(query(els, s.at), `${at}: ${s.at} is on the ${screen} screen`);
      const card = query(els, ".coach[data-flow]");
      assert.equal(card?.attrs.get("data-flow"), `nudge:${n.id}:${i}`, at);
      const cm = plain(m.slice(m.indexOf('<div class="coach flow"')));
      assert.ok(cm.includes(`<b>${s.title}</b><p>${s.body}</p>`), `${at}: its words`);
      assert.match(cm, new RegExp(`<span class="coachn">${i + 1} of ${n.flow.length}</span>`), at);
      assert.match(cm, /data-act="flowEnd">Close<\/button>/, `${at}: a Close at every step`);
      assert.equal(/data-act="flowBack"/.test(cm), i > 0, `${at}: Back after the first`);
      assert.match(cm, new RegExp(`data-act="flowNext">${i === n.flow.length - 1 ? "Done" : "Next"}</button>`), at);
      seen.add(s.at);
      UI.acts.flowNext();
    }
    assert.equal(S.flow, null, `${n.id}: Done on its last step ends it`);
  }
  assert.ok(seen.size >= 15);
  reset();
});

test("a guide ends on Escape, on Close, on its last step, and gives way to a dialog, Settings or the tour", () => {
  reset(); S.screen = "chat";
  // Escape.
  assert.ok(UI.startFlow("nudge:card")); assert.equal(S.screen, "cards");
  key("Escape"); assert.equal(S.flow, null, "Escape");
  // Escape closes a menu first, then the guide.
  assert.ok(UI.startFlow("nudge:card")); S.pop = { name: "feedback" };
  key("Escape"); assert.equal(S.pop, null); assert.ok(S.flow, "the menu went first");
  key("Escape"); assert.equal(S.flow, null);
  // Close, at any step.
  assert.ok(UI.startFlow("nudge:schedule")); UI.acts.flowNext(); assert.equal(S.flow.i, 1);
  UI.acts.flowEnd(); assert.equal(S.flow, null, "Close");
  // Back goes to the step before, on its screen.
  assert.ok(UI.startFlow("nudge:limits")); UI.acts.flowNext(); assert.equal(S.shareTab, "schedule");
  UI.acts.flowBack(); assert.equal(S.flow.i, 0); assert.equal(S.shareTab, "limits");
  UI.acts.flowNext(); UI.acts.flowNext(); assert.equal(S.flow, null, "the last step's Done");
  // Never over a dialog, Settings or the tour; nothing changes then.
  for (const [k, v] of [["modal", { name: "cardnew" }], ["confirm", { title: "x" }], ["settingsOpen", true], ["tour", 1]]) {
    reset(); S.screen = "chat"; S[k] = v;
    assert.equal(UI.startFlow("nudge:card"), false, k); assert.equal(S.flow, null); assert.equal(S.screen, "chat", `${k}: stays where it was`);
  }
  // One that opens during a guide: the guide gives way, for good.
  for (const [k, v] of [["modal", { name: "cardnew" }], ["settingsOpen", true], ["confirm", { title: "x" }]]) {
    reset(); assert.ok(UI.startFlow("nudge:card")); S[k] = v;
    assert.doesNotMatch(markupString(html`${UI.parts.over()}`), /coach/, k); assert.equal(S.flow, null, k);
  }
  // The tour, started during a guide, ends it.
  reset(); assert.ok(UI.startFlow("nudge:card")); UI.acts.startTour(); assert.equal(S.flow, null); assert.equal(S.tour, 1);
  reset();
});

test("a guide ends cleanly when what it points at isn't on screen, after a short wait", () => {
  // A private deployment has no Discover search box.
  reset(); const was = state.state.settings.public_network;
  state.state.settings.public_network = false;
  assert.ok(UI.startFlow("nudge:discover"));
  let m = page(); assert.ok(!query(m, "#dcq"), "no search box in a private deployment"); assert.match(m, /Not in a private deployment/);
  let win = fakeWin(m);
  shell.placeTour(win, T0);
  assert.equal(win.querySelector(".coach[data-flow]").style.visibility, "hidden", "the card waits, out of sight");
  shell.placeTour(win, T0 + 1000); assert.ok(S.flow, "a screen still reading gets its time");
  shell.placeTour(win, T0 + shell.FLOW_WAIT_MS);
  assert.equal(S.flow, null, "then it ends");
  assert.ok(S.toasts.some((t) => t.msg === "The guide stopped: what it points at isn't on this screen."));
  state.state.settings.public_network = was;
  // A narrow window: drawn, but with no size.
  reset(); assert.ok(UI.startFlow("nudge:groups"));
  m = page(); assert.ok(query(m, '.main .ph [data-arg="groupcreate"]'));
  win = fakeWin(m, (e) => e.attrs.get("data-arg") !== "groupcreate");
  shell.placeTour(win, T0); shell.placeTour(win, T0 + shell.FLOW_WAIT_MS);
  assert.equal(S.flow, null, "hidden is the same as missing");
  // One that appears in time stays, beside its target, scrolled into view once.
  reset(); assert.ok(UI.startFlow("nudge:groups"));
  m = page(); let shown = false;
  win = fakeWin(m, (e) => shown || e.attrs.get("data-arg") !== "groupcreate");
  shell.placeTour(win, T0); shown = true;
  shell.placeTour(win, T0 + 1000); shell.placeTour(win, T0 + 5000);
  assert.ok(S.flow, "found in time: no end");
  const card = win.querySelector(".coach[data-flow]");
  assert.equal(card.style.visibility, ""); assert.match(card.style.left, /^\d+px$/); assert.match(card.style.top, /^\d+px$/);
  assert.equal(win.scrolled(), 1, "scrolled into view once for the step");
  reset();
});

test("the suggestion's button: its guide, or its one action; never over a dialog", async () => {
  clear(); reset();
  const { sessions, setCurChat } = await import("../ui/state.js");
  const id = "c-flow"; sessions[id] = { t: "Tides", m: [["me", "How do tides work?"], ["ai", "The moon.", { model: "qwen2.5:7b", tier: "A0", provider: "12D3KooWx" }]] };
  setCurChat(id); S.screen = "chat"; S.offer = true; S.busy = false;
  chats.chat.offerAt[id] = 1; chats.chat.offerId[id] = "tools";
  // A dialog open: nothing starts, and the suggestion stays.
  S.modal = { name: "whatsnew" };
  await UI.acts.offerDo();
  assert.equal(S.flow, null); assert.deepEqual(N.nudgeState().done, []);
  assert.ok(S.toasts.some((t) => /Close what is open first/.test(t.msg)));
  S.modal = null;
  await UI.acts.offerDo();
  assert.deepEqual(S.flow, { name: "nudge:tools", i: 0 }); assert.equal(S.screen, "connect"); assert.deepEqual(N.nudgeState().done, ["tools"]);
  assert.equal(chats.nudgeOf(id), null, "put away once pressed");
  reset();
  // An ask opens its address through the app's open_external (the stand-in opens nothing for real).
  const opened = []; globalThis.open = (u) => { opened.push(u); };
  S.screen = "chat"; chats.chat.offerId[id] = "discord";
  await UI.acts.offerDo();
  assert.deepEqual(opened, [DISCORD_URL]); assert.ok(S.toasts.some((t) => t.msg === "Opened Discord in your browser."));
  assert.equal(S.flow, null, "no guide for a link");
  delete globalThis.open;
  delete sessions[id]; delete chats.chat.offerAt[id]; delete chats.chat.offerId[id]; clear(); reset();
});

test("the facts: Create only with a model of that kind, groups, engines, the check switch", () => {
  const fit = (c) => N.NUDGES.filter((n) => !n.ask && n.when({ ...PUB, ...c })).map((n) => n.id);
  const f = chats.nudgeFacts();
  assert.deepEqual(f.media, { image: true, audio: true, video: true }, "as Create lists them");
  assert.ok(["picture", "sound", "clip"].every((x) => fit(f).includes(x)));
  state.setSnap({ ...(state.snap || {}), gateway_models: ["qwen2.5:7b", "flux-dev"] });
  assert.deepEqual(chats.nudgeFacts().media, { image: true, audio: false, video: false });
  reachable();
  assert.deepEqual(fit({ media: { image: true, audio: false, video: false } }).filter((x) => ["picture", "sound", "clip"].includes(x)), ["picture"]);
  assert.ok(!fit({ media: null }).some((x) => ["picture", "sound", "clip"].includes(x)), "none when nothing of the kind is reachable");
  // Private groups: only for someone with none, and not while they aren't known.
  assert.ok(fit({ groups: 0 }).includes("groups")); assert.ok(!fit({ groups: 2 }).includes("groups")); assert.ok(!fit({ groups: null }).includes("groups"));
  // An engine: only when none is running. A card that works as a key: with a model here, on the public network.
  assert.ok(fit({ engine: false }).includes("engine")); assert.ok(!fit({ engine: true }).includes("engine"));
  assert.ok(fit({ local: true }).includes("keycard")); assert.ok(!fit({ local: true, pub: false }).includes("keycard"));
  // The check: while sharing with it off; not when on, nor unknown.
  assert.ok(fit({ sharing: true, checks: false }).includes("checks"));
  assert.ok(!fit({ sharing: true, checks: true }).includes("checks")); assert.ok(!fit({ sharing: true, checks: null }).includes("checks"));
  assert.ok(!fit({ sharing: false, checks: false }).includes("checks"));
  // As the page reads them.
  assert.equal(typeof f.engine, "boolean"); assert.equal(f.engine, state.engines.length > 0);
  assert.equal(f.checks, !!state.state.settings.authenticity_checks);
});

test("asks: only once earned, one in seven days, never two in a row, never in a private deployment", () => {
  const asks = N.NUDGES.filter((n) => n.ask).map((n) => n.id);
  assert.deepEqual(asks, ["github", "post", "discord"]);
  const others = N.NUDGES.filter((n) => !n.ask).map((n) => n.id);
  const only = (keep, extra = {}) => store.set("oh_nudges", { done: others.filter((x) => !keep.includes(x)), last: "", day: "", nos: 0, ...extra });
  // Not earned: nothing to ask, even with every other message put away.
  only([], { good: N.EARNED - 1 });
  assert.equal(N.nextNudge(PUB, T0), null, "not earned yet");
  N.nudgeGood();
  assert.equal(N.nudgeState().good, N.EARNED);
  assert.equal(N.nextNudge(PUB, T0 + DAY).id, "github", "earned: the first ask");
  // One in seven days, and never two in a row: "tools" in between.
  only(["tools"], { good: N.EARNED, last: "discover" });
  assert.equal(N.nextNudge(PUB, T0).id, "github"); N.nudgeDone("github");
  for (let d = 1; d < N.ASK_DAYS; d++) assert.equal(N.nextNudge(PUB, T0 + d * DAY).id, "tools", `day ${d}: no ask within seven days`);
  assert.equal(N.nextNudge(PUB, T0 + N.ASK_DAYS * DAY).id, "post", "seven days on: the next ask");
  assert.equal(N.nextNudge(PUB, T0 + (N.ASK_DAYS + 1) * DAY).id, "tools", "never two in a row");
  // Never two in a row, on its own: the last was an ask, long ago.
  only(["tools"], { good: N.EARNED, last: "github", askDay: "2026-01-01" });
  assert.equal(N.nextNudge(PUB, T0).id, "tools");
  only([], { good: N.EARNED, last: "github", askDay: "2026-01-01" });
  assert.equal(N.nextNudge(PUB, T0), null, "only asks left, and the last was one");
  // Never in a private deployment, earned or not.
  only([], { good: 500 });
  assert.equal(N.nextNudge({ ...PUB, pub: false }, T0), null);
  assert.ok(N.NUDGES.filter((n) => n.ask).every((n) => !n.when({ ...PUB, pub: false })));
  assert.equal(N.askAllowed({ ...PUB, pub: false }, N.nudgeState(), T0), false, "the ask rules say so too");
  assert.equal(N.askAllowed(PUB, N.nudgeState(), T0), true);
  // Not now on an ask counts double.
  clear(); assert.equal(N.nudgeNo("post"), false); assert.equal(N.nudgeState().nos, 2);
  assert.equal(N.nudgeNo("tools"), true, "an ask and one more: all off");
  clear(); N.nudgeNo("github"); assert.equal(N.nudgeNo("discord"), true, "two asks: all off");
  // Pressing an ask's button counts like any other.
  clear(); N.nudgeNo("post"); N.nudgeDone("github"); assert.equal(N.nudgeState().nos, 0);
  clear();
});

test("the earned signal: answers from other computers only, counted on this computer", () => {
  clear(); reset(); S.screen = "home";
  const { sessions } = state;
  const id = "c-earn"; sessions[id] = { t: "x", m: [["me", "q"], ["ai", "a", {}]] };
  chats.afterGoodAnswer(id, { model: "qwen2.5:7b", where: "on your machine" });
  assert.equal(N.nudgeState().good, 0, "an answer from this computer isn't counted");
  chats.afterGoodAnswer(id, { model: "qwen2.5:7b", tier: "A0" });
  chats.afterGoodAnswer(id, { model: "qwen2.5:7b", tier: "A1" });
  assert.equal(N.nudgeState().good, 2);
  // Kept in the page's own storage, under the suggestions' key, and nowhere else.
  assert.equal(store.get("oh_nudges", null).good, 2);
  // Read with care.
  store.set("oh_nudges", { good: -4, askDay: "soon" });
  assert.equal(N.nudgeState().good, 0); assert.equal(N.nudgeState().askDay, "");
  delete sessions[id]; delete chats.chat.offerAt[id]; delete chats.chat.offerId[id]; clear();
});

test("the asks' links: the app's own, and a post the person writes", () => {
  const by = (id) => N.nudgeById(id);
  assert.equal(by("github").arg, `${REPO}/discussions`);
  assert.equal(by("discord").arg, DISCORD_URL);
  const post = by("post").arg;
  assert.ok(post.startsWith("https://twitter.com/intent/tweet?text="), "X's page for writing a post, as a card's X button opens");
  const text = decodeURIComponent(post.split("text=")[1]);
  assert.equal(text, N.POST_TEXT);
  assert.ok(text.endsWith(" https://openhydra.co/downloads"));
  assert.doesNotMatch(text, /[#@]|\d+ (people|users|computers|models)/, "no hashtag, handle or count");
  // Its words are the app's own description of itself.
  assert.match(readFileSync(new URL("../ui/app/s-prefs.js", import.meta.url), "utf8"), /A network of people's own computers running AI models for each other\./);
  assert.ok(text.includes("a network of people's own computers running AI models for each other"));
  assert.ok([...text].length + 1 <= 280);
});

test("Settings › Help and about: Show suggestions again brings back what was put away", () => {
  reset(); S.settingsOpen = true; S.prefTab = "about";
  const m = plain(markupString(html`${UI.parts.over()}`));
  assert.match(m, /data-act="nudgesAgain" data-arg=""><svg[^]*?<b style="font-weight:500">Show suggestions again<\/b><span class="xs dim">The tips under answers that you put away come back\.<\/span>/);
  S.settingsOpen = false;
  store.set("oh_nudges", { done: ["share", "tools"], nos: 3, off: true, good: 12, askDay: "2026-12-10", last: "tools", day: "2026-12-17" });
  store.set("oh_offer_done", true); S.offer = false;
  UI.acts.nudgesAgain();
  const s = N.nudgeState();
  assert.deepEqual([s.done, s.nos, s.off], [[], 0, false]);
  assert.equal(S.offer, true);
  assert.equal(s.good, 12, "what was counted stays"); assert.equal(s.askDay, "2026-12-10", "and so do the ask rules");
  assert.ok(S.toasts.some((t) => /Suggestions will show again/.test(t.msg)));
  clear(); reset();
});

test("the 1-minute tour is drawn exactly as before", () => {
  // The tour's card as it was drawn before the guides shared it (shell.js, 17 Dec 2026).
  const before = () => {
    const t = UI.tourSteps[S.tour - 1]; if (!t) return "";
    return html`<div class="coach ${t[2]}" data-ek="${"tour-" + S.tour}" data-tour="${t[2]}"><b>${t[0]}</b><p>${t[1]}</p><div class="row nw"><span class="coachn">${S.tour} of ${UI.tourSteps.length}</span><span class="grow"></span>${S.tour > 1 ? html`<button class="btn sm out" data-act="inc" data-arg="tour:-1:1:9">Back</button>` : html`<button class="btn sm out" data-act="set" data-arg="tour=0">Skip</button>`}<button class="btn sm pri" data-act="tourNext">${S.tour === UI.tourSteps.length ? "Done" : "Next"}</button></div></div>`;
  };
  assert.equal(UI.tourSteps.length, 5);
  for (let i = 1; i <= 5; i++) { S.tour = i; assert.equal(markupString(html`${UI.tourCard()}`), markupString(html`${before()}`), `step ${i}`); }
  S.tour = 0; reset();
});
