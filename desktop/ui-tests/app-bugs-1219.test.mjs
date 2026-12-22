// The owner's twelve bug fixes of 19 Dec 2026 (B2–B12; B1 was stopped, see below): blocking a
// computer from Settings and from an answer (B4), one rule for a group's name (B10), plain
// screen-reader names (B12), one description of engine auto-start (B3), the switch named for what
// ON does (B7), and the other copy fixes. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-bugs-1219.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
const state = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const sheet = async (tab) => { S.settingsOpen = true; S.prefTab = tab; S.prefq = ""; str(UI.settingsSheet()); await wait(10); const s = plain(str(UI.settingsSheet())); S.settingsOpen = false; return s; };
const src = (f) => readFileSync(new URL(`../ui/app/${f}`, import.meta.url), "utf8");
const PEER = "12D3KooWM2qsVg5WbR6Asusn2XN7";

// ── B4 ──
test("B4: Settings › Trust and safety lists the blocked computers, live, with Unblock", async () => {
  mk.blocked = [];
  let t = await sheet("trust");
  const row = (s) => s.slice(s.indexOf("<b>Blocked peers</b>"), s.indexOf("<b>Acceptable use policy</b>"));
  assert.doesNotMatch(row(t), /class="(st )?planned|Blocking a computer is planned/, "not Planned any more");
  assert.match(row(t), /None/);
  // Blocked on Network › Peers (the same command and list), it shows here with Unblock.
  const p = UI.acts.peerBlock(PEER); UI.acts.confirmYes(); await p;
  assert.deepEqual(mk.blocked, [PEER]);
  t = await sheet("trust");
  assert.match(row(t), new RegExp(`title="${PEER}"`));
  assert.match(row(t), new RegExp(`data-act="peerUnblock" data-arg="${PEER}"[^>]*>Unblock<`));
  await UI.acts.peerUnblock(PEER);
  assert.deepEqual(mk.blocked, []);
  assert.match(row(await sheet("trust")), /None/);
});

test("B4: an answer's details block the computer that answered, not this one", async () => {
  mk.blocked = [];
  UI.acts.newChat(); S.model = "tinyllama:latest"; mk.receiptDelay = 0;
  await chats.doSend("who answered", true);
  const i = state.sessions[state.curChat].m.length - 1;
  assert.equal(state.sessions[state.curChat].m[i][2].provider, PEER);
  S.screen = "chat";
  let f = plain(str(UI.drawers.answer(String(i)).f));
  assert.doesNotMatch(f, /class="(st )?planned/);
  assert.match(f, new RegExp(`data-act="peerBlock" data-arg="${PEER}"[^>]*>.*Don't use this peer again<`));
  const p = UI.acts.peerBlock(PEER);
  assert.equal(S.confirm.title, "Block this peer?");
  assert.match(S.confirm.body, /You can unblock it in Settings › Trust and safety\./);
  UI.acts.confirmYes(); await p;
  assert.deepEqual(mk.blocked, [PEER], "the same block_peer as Network › Peers");
  f = plain(str(UI.drawers.answer(String(i)).f));
  assert.match(f, /disabled title="Unblock it in Settings › Trust and safety">.*Blocked</);
  await UI.acts.peerUnblock(PEER);
  // An answer from this computer has nobody to block.
  state.sessions[state.curChat].m[i][2].where = "on your machine";
  assert.doesNotMatch(plain(str(UI.drawers.answer(String(i)).f)), /peerBlock|Don't use this peer again/);
});

// ── B10 ──
test("B10: making and renaming a group take the same names: one line, up to 64 characters", async () => {
  S.gc = { name: "" };
  const m = UI.modals.groupcreate();
  assert.match(str(m.b), /id="gc-name"[^>]*maxlength="64"/);
  assert.match(str(m.b), /Up to 64 characters\./);
  assert.match(src("s-groups.js"), /id="grp-name"[^>]*maxlength="64"/);
  const refused = async (cmd, args) => { try { await call(cmd, args); return null; } catch (e) { return String(e); } };
  assert.equal(await refused("create_swarm", { label: "x".repeat(65) }), "a group's name is 64 characters at most");
  assert.equal(await refused("create_swarm", { label: "two\nlines" }), "a group's name can't hold line breaks or control characters");
  assert.equal(await refused("create_swarm", { label: "   " }), "give the group a name");
  const v = await call("create_swarm", { label: "  " + "y".repeat(64) + "  " });
  assert.equal(v.label, "y".repeat(64), "trimmed, as the backend does");
  mk.swarms = mk.swarms.filter((s) => s.swarm_public_key !== v.swarm_public_key);
});

// ── B12 ──
test("B12: no screen-reader name is a setting's or a field's internal name", async () => {
  const internal = /aria-label="(?:[a-z]+_[a-z_]+|[a-zA-Z]+\.[\w.]+)"/;
  for (const tab of ["general", "network", "sharing", "trust", "privacy", "advanced"]) {
    S.adv = true; const s = await sheet(tab); S.adv = false;
    assert.doesNotMatch(s, internal, tab);
  }
  assert.match(await sheet("network"), /id="pf-port"[^>]*aria-label="Local API port"/);
  for (const name of ["groupbackup", "grouprestore"]) {
    const m = UI.modals[name]?.("ab".repeat(32));
    if (m) assert.doesNotMatch(str(m.b), internal, name);
  }
  assert.match(src("s-groups.js"), /inp\("gb\.p2", "", \{[^}]*label: "The passphrase again" \}\)/);
  assert.doesNotMatch(src("s-chat.js"), /The chat helper no longer/);
  assert.doesNotMatch(src("s-prefs.js"), /your own other helper|helper program is missing/);
});

// ── B3, B7 ──
test("B3: every place says the engine is started when sharing starts, under one name", async () => {
  const H = "Starts Ollama or LM Studio when sharing starts and no engine is answering.";
  for (const f of ["s-prefs.js", "s-share.js", "s-engines.js"]) {
    const s = src(f);
    assert.ok(s.includes(`setrow("Start the engine if it is not running", "${H}"`), f);
    assert.doesNotMatch(s, /Start engines automatically|applies next launch|Starts Ollama or LM Studio when OpenHydra opens/, f);
  }
  const before = S.toasts.length;
  await UI.acts.prefToggle("engine_autostart");
  assert.equal(S.toasts.at(-1)?.msg, "Saved · applies the next time sharing starts");
  assert.ok(S.toasts.length > before);
  await UI.acts.prefToggle("engine_autostart");
});

test("B7: the group-members switch is named for what ON does, everywhere", async () => {
  const s = src("s-prefs.js");
  assert.ok(s.includes('setrow("Only peers in my groups may connect", "Only peers in your groups may connect; everyone else is refused.", settingSw("allow_swarm_peers", !!s.allow_swarm_peers, "Only peers in my groups may connect")'));
  assert.ok(s.includes('"Only peers in my groups may connect*"'), "the search index");
  assert.doesNotMatch(s, /Allow members of my groups automatically/);
});

// ── B2, B5, B6, B8, B9, B11 ──
test("B2, B5, B6, B8, B9, B11: the copy fixes", () => {
  const cardsSrc = src("s-cards.js");
  assert.doesNotMatch(cardsSrc, /never goes into a web address/);
  assert.match(cardsSrc, /anyone who has the link has the key/);
  assert.doesNotMatch(src("s-prefs.js"), /It carries no secret\./);
  assert.doesNotMatch(src("nudges.js"), /until you quit OpenHydra\./);
  for (const f of ["s-wallet.js", "s-models.js", "s-cards.js", "s-share.js"]) assert.doesNotMatch(src(f), /Nothing costs money today|nothing is charged yet|command-line setting|no wallet screen|When paying arrives/i, f);
  for (const f of ["s-groups.js", "s-cards.js", "s-share.js", "reach.js", "../bridge.js"]) assert.doesNotMatch(src(f), /Sam Roberts|codeeasylabs|Code Easy Labs|Roberts family|Sam's MacBook|Sam’s MacBook/, f);
  assert.equal((src("s-prefs.js").match(/UI\.modals\.howitworks =/g) || []).length, 0, "How OpenHydra works is defined once, in s-chat.js");
  assert.equal((src("s-chat.js").match(/UI\.modals\.howitworks =/g) || []).length, 1);
  assert.doesNotMatch(src("s-share.js"), /const SMODE/, "the scheduler's mode names live in sched.js only");
});
