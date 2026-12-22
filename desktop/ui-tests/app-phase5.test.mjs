// Private groups, fix plan phase 5 (8 Dec 2026): what the app shows of a group's state.
// G3 "Reconnecting to your group…" while an answer waits for a stale group to be read; I4 when a
// restore last tried; J3 what this computer served to a group's members, by class of member.
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-phase5.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const mk = globalThis.window.__ohMock;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

const OWN = "1a2b".repeat(16), JOINED = "3c4d".repeat(16), OTHER = "5e6f".repeat(16);
const day = 86400000;
function groupsWith(extra = {}) {
  return [
    { swarm_public_key: OWN, fingerprint: "1A2B 1A2B 1A2B 1A2B", label: "Home rig", role: "owner", created_at: Date.now() - 9 * day, backed_up_at: Date.now() - day,
      members: [{ member_public_key: "77".repeat(32), fingerprint: "7777 7777 7777 7777", label: "Asha's laptop", issued_at: Date.now() - day, expires_at: Date.now() + 80 * day, renewable: true, keys: ["77".repeat(32)] }],
      member_count: 1, pending: [], revoked_members: [], catalogue: [{ name: "qwen2.5:7b" }], catalogue_version: 1, proposed_models: [], ...extra },
    { swarm_public_key: JOINED, fingerprint: "3C4D 3C4D 3C4D 3C4D", label: "Acme lab", role: "member", created_at: Date.now() - day, credential_expires_at: Date.now() + 60 * day,
      members: [], member_count: 0, pending: [], catalogue: [{ name: "llama3:latest" }] },
  ];
}
/** Draw a group's page (after reading the groups again), as advanced details say. */
async function groupPage(pk, tab = "members") {
  UI.acts.groupShow(pk);
  await sleep(0); await sleep(0);
  S.groupTab = tab;
  return plain(str(UI.screens.groups()));
}

// ── G3 ──
const waitingView = () => ({ chat: "phase5", started: false, slow: false, note: "", text: "", reasoning: "" });
const liveText = (v) => plain(str(chats.liveMarkup(v)));

test("G3: a waiting answer says “Reconnecting to your group…” while a group that lists the model is read", async () => {
  mk.swarms = groupsWith(); mk.reconnecting = { [JOINED]: Date.now() };
  chats.RECONNECT_WATCH.everyMs = 15;
  const view = waitingView();
  chats.chat.live = view;
  const watching = chats.watchReconnect(view, "llama3:latest");
  await sleep(40);
  assert.match(liveText(view), /Reconnecting to your group…/);
  // The read ends: back to the ordinary wait.
  delete mk.reconnecting[JOINED];
  await sleep(40);
  assert.doesNotMatch(liveText(view), /Reconnecting/);
  assert.match(liveText(view), /Thinking…/);
  chats.chat.live = null; await watching;
});

test("G3: a model no group being read lists keeps the ordinary wait", async () => {
  mk.swarms = groupsWith(); mk.reconnecting = { [JOINED]: Date.now() };
  const view = waitingView();
  chats.chat.live = view;
  const watching = chats.watchReconnect(view, "qwen2.5:7b");   // in the other group, not being read
  await sleep(40);
  assert.doesNotMatch(liveText(view), /Reconnecting/);
  chats.chat.live = null; await watching;
  // Best available may route to any group: it says so too.
  const auto = waitingView();
  chats.chat.live = auto;
  const w2 = chats.watchReconnect(auto, chats.AUTO_MODEL);
  await sleep(40);
  assert.match(liveText(auto), /Reconnecting to your group…/);
  chats.chat.live = null; await w2;
  mk.reconnecting = {};
});

test("G3: the local API is asked only while an answer waits, and not after", async () => {
  mk.swarms = groupsWith(); mk.reconnecting = { [JOINED]: Date.now() };
  const view = waitingView();
  chats.chat.live = view;
  const before = mk.reconnectReads || 0;
  const watching = chats.watchReconnect(view, "llama3:latest");
  await sleep(60);
  assert.ok((mk.reconnectReads || 0) > before, "asked while waiting");
  // The first words arrive: it stops asking, and the line goes.
  view.started = true; view.text = "Hello";
  const stopped = await Promise.race([watching.then(() => true), sleep(400).then(() => false)]);
  assert.ok(stopped, "the watch ends when the answer starts");
  const after = mk.reconnectReads;
  await sleep(60);
  assert.equal(mk.reconnectReads, after, "no more reads once the answer has started");
  assert.equal(view.reconnecting, false);
  // An answer that isn't the one on screen (or none) is never watched.
  const idle = waitingView();
  chats.chat.live = null;
  await chats.watchReconnect(idle, "llama3:latest");
  assert.equal(mk.reconnectReads, after, "nothing waiting: nothing asked");
  // And no longer than RECONNECT_WATCH.forMs, even while waiting.
  const keep = chats.RECONNECT_WATCH.forMs;
  chats.RECONNECT_WATCH.forMs = 50;
  const slow = waitingView();
  chats.chat.live = slow;
  const ended = await Promise.race([chats.watchReconnect(slow, "llama3:latest").then(() => true), sleep(400).then(() => false)]);
  chats.chat.live = null;   // (ends a watch that didn't stop by itself)
  assert.ok(ended, "the watch ends after its time while the answer still waits");
  const done = mk.reconnectReads;
  await sleep(60);
  assert.equal(mk.reconnectReads, done, "stopped after its time");
  chats.RECONNECT_WATCH.forMs = keep; chats.chat.live = null; mk.reconnecting = {};
});

// ── I4 ──
test("I4: the Restoring line says when the last attempt was", async () => {
  mk.swarms = groupsWith({ restoring: true, restore_heard: { bootstraps: 1, members: 2, at_ms: Date.now() - 2 * 60000 } });
  const page = await groupPage(OWN);
  assert.match(page, /Restoring: catching up with the group/);
  assert.match(page, /1 of 2 of the network's servers answered so far, and 2 members\./);
  assert.match(page, /Last attempt 2 min ago\./);
  // Nothing heard yet: no time is made up.
  mk.swarms = groupsWith({ restoring: true });
  assert.doesNotMatch(await groupPage(OWN), /Last attempt/);
  mk.swarms = groupsWith();
});

// ── J3 ──
test("J3: the owner's page shows use by class of member, in advanced details, with a total", async () => {
  mk.swarms = groupsWith();
  mk.groupUsage = [
    { swarm: OWN, quota_class: "default", requests: 14, tokens: 5230 },
    { swarm: OWN.toUpperCase(), quota_class: "research", requests: 3, tokens: 1840 },
    { swarm: OWN, quota_class: "other", requests: 1, tokens: 12 },
    { swarm: OTHER, quota_class: "gold", requests: 99, tokens: 99999 },
  ];
  await call("start_provider"); await live.refreshState(); await live.refreshStatus();
  S.adv = true;
  const page = await groupPage(OWN);
  assert.match(page, /Use of this device's models/);
  assert.match(page, /18 requests · 7,082 tokens/, "the group's total");
  assert.match(page, /<td>No class set<\/td><td class="n">14<\/td><td class="n">5,230<\/td>/);
  assert.match(page, /<td><span class="mono">research<\/span><\/td><td class="n">3<\/td><td class="n">1,840<\/td>/);
  assert.match(page, /<td>Other classes<\/td>/);
  assert.doesNotMatch(page, /gold|99,999/, "another group's use isn't shown");
  // Advanced details only.
  S.adv = false;
  assert.doesNotMatch(await groupPage(OWN), /Use of this device's models/);
  // A member's page doesn't show it.
  S.adv = true;
  assert.doesNotMatch(await groupPage(JOINED), /Use of this device's models/);
});

test("J3: the use panel says plainly when there is nothing to show", async () => {
  mk.swarms = groupsWith(); S.adv = true;
  mk.groupUsage = [];
  await call("start_provider"); await live.refreshState(); await live.refreshStatus();
  assert.match(await groupPage(OWN), /Nothing served to this group yet/);
  await call("stop_provider_now"); await live.refreshState(); await live.refreshStatus();
  assert.match(await groupPage(OWN), /Not counted while sharing is off/);
  mk.groupUsage = undefined; S.adv = false;
});

// ════════ pass 2: approvals, codes, status, switches (to docs/plans-2026-12-07/phase5-contracts.md) ════════
const modal = (name, arg) => { const m = UI.modals[name](arg); return plain(str(html`${m.b}${m.f}`)); };
const lastToast = () => S.toasts[S.toasts.length - 1]?.msg || "";
const errToasts = () => S.toasts.filter((t) => t.err).length;
const OWNED = "9a8b".repeat(16);
const k = (h) => h.repeat(16);
function ownedGroup(extra = {}) {
  return {
    swarm_public_key: OWNED, fingerprint: "9A8B 9A8B 9A8B 9A8B", label: "Family", role: "owner", created_at: Date.now() - 9 * day, backed_up_at: Date.now() - day, auto_renew: true, advertised: [],
    pending: [
      { member_public_key: k("aa01"), fingerprint: "KEYF AA01", device_code: "DEV1 CODE AAAA BBBB", label: "Ana's laptop", role: "consume + provide", received_at: Date.now() - 60000, keys: [k("aa01"), k("aa02")], invite_allows: "member", grants: "member" },
      { member_public_key: k("bb01"), fingerprint: "KEYF BB01", device_code: "DEV2 CODE CCCC DDDD", label: "Ben's laptop", role: "consume + provide", received_at: Date.now() - 60000, keys: [k("bb01")], invite_allows: "consume", grants: "consume" },
      { member_public_key: k("cc01"), fingerprint: "KEYF CC01", device_code: "DEV3 CODE EEEE FFFF", label: "Old box", role: "provide", received_at: Date.now() - 60000, keys: [k("cc01")], invite_allows: "consume", grants: "" },
    ],
    members: [
      { member_public_key: k("dd01"), fingerprint: "KEYF DD01", device_code: "MEM1 CODE 1111 2222", label: "Asha's laptop", issued_at: Date.now() - day, expires_at: Date.now() + 80 * day, renewable: true, keys: [k("dd01")], grant: "member", teams: ["research"], models: ["qwen2.5:7b"], renew_asked_at: null, renew_allowed: false },
      { member_public_key: k("ee01"), fingerprint: "KEYF EE01", device_code: "MEM2 CODE 3333 4444", label: "Dev's desktop", issued_at: Date.now() - day, expires_at: Date.now() + 80 * day, renewable: true, keys: [k("ee01")], grant: "consume", teams: [], models: [], renew_asked_at: Date.now() - 2 * day, renew_allowed: false },
      { member_public_key: k("ff01"), fingerprint: "KEYF FF01", device_code: "KEYF FF01", label: "Tablet", issued_at: Date.now() - day, expires_at: Date.now() + 80 * day, renewable: true, keys: [k("ff01")], grant: "provide", teams: [], models: [], renew_asked_at: null, renew_allowed: false },
    ],
    member_count: 3, revoked_members: [], catalogue: [{ name: "qwen2.5:7b" }, { name: "tinyllama:latest" }], catalogue_version: 1, proposed_models: [], ...extra,
  };
}
const MEMBER = "7c6d".repeat(16);
function memberGroup(extra = {}) {
  return { swarm_public_key: MEMBER, fingerprint: "7C6D 7C6D 7C6D 7C6D", label: "Lab", role: "member", created_at: Date.now() - day, credential_expires_at: Date.now() + 60 * day, member_can_provide: true, members: [], pending: [], catalogue: [], auto_renew: null, device_code: "MYDE VICE CODE 0001", advertised: [], joined_after_backup: false, ...extra };
}
async function setGroups(list) { mk.swarms = list; await groupPage(list[0].swarm_public_key); }

test("H4/H6/H18: Approve opens a sheet with the device code and what it may do; no in-app “are you sure”", async () => {
  await setGroups([ownedGroup()]);
  const page = await groupPage(OWNED);
  assert.match(page, /DEV1 CODE AAAA BBBB/, "the pending row shows the device code");
  assert.doesNotMatch(page, /KEYF AA01/, "not the key's fingerprint");
  assert.match(page, /MEM1 CODE 1111 2222/, "member rows too");
  assert.match(page, /Ben's laptop[\s\S]*Their invite lets them use models only\./, "a capped request says so on its row");
  const arg = OWNED + ":" + k("aa01");
  UI.acts.groupApprove(arg);
  assert.equal(S.modal?.name, "groupapprove"); assert.equal(S.confirm ?? null, null);
  const sheet = modal("groupapprove", arg);
  assert.match(sheet, /DEV1 CODE AAAA BBBB/);
  assert.match(sheet, /Only approve if it matches what they read to you\./);
  assert.match(sheet, /it will be able to use and serve models in “Family”/);
  assert.match(sheet, /Limit what they can use/);
  assert.doesNotMatch(sheet, /id="gp-teams"/, "limits start collapsed");
  S.gp.lim = true;
  const open = modal("groupapprove", arg);
  assert.match(open, /id="gp-teams"/); assert.match(open, /id="gp-models"/);
  assert.match(open, /data-act="gpAddModel" data-arg="qwen2\.5:7b"/, "the group's models are offered");
  S.modal = null;
});

test("H7: a request its invite caps reads as use only; one with nothing to grant can only be denied", async () => {
  await setGroups([ownedGroup()]);
  const capped = modal("groupapprove", OWNED + ":" + k("bb01"));
  assert.match(capped, /it will be able to use models in “Family”[\s\S]*Their invite lets them use models only\./);
  assert.doesNotMatch(capped, /Use and serve/, "no wider choice than the invite");
  const none = modal("groupapprove", OWNED + ":" + k("cc01"));
  assert.match(none, /This device can't be approved\.<\/b> Its invite lets it use models only, and that isn't what it asks for\./);
  assert.match(none, /data-act="groupApproveDeny"/);
  assert.doesNotMatch(none, /data-act="groupApproveGo"/);
});

test("H4/H18: Approve calls the backend straight away, with limits only when given, and says what was granted", async () => {
  await setGroups([ownedGroup()]);
  let arg = OWNED + ":" + k("aa01");
  UI.acts.groupApprove(arg);
  await UI.acts.groupApproveGo(arg);
  assert.deepEqual(mk.lastApprove, { swarmPublicKey: OWNED, memberPublicKey: k("aa01"), grant: null, teams: null, models: null });
  assert.match(lastToast(), /Ana's laptop can now use and serve models in this group/);
  // Narrower, with limits.
  arg = OWNED + ":" + k("bb01");
  UI.acts.groupApprove(arg);
  S.gp.lim = true; S.gp.teams = " research,  design ,"; UI.acts.gpAddModel("qwen2.5:7b");
  await UI.acts.groupApproveGo(arg);
  assert.deepEqual(mk.lastApprove.teams, ["research", "design"]);
  assert.deepEqual(mk.lastApprove.models, ["qwen2.5:7b"]);
  assert.match(lastToast(), /Ben's laptop can now use this group's models/);
  // The owner narrows a use-and-serve request to use only.
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  arg = OWNED + ":" + k("aa01");
  UI.acts.groupApprove(arg); UI.acts.gpGrant("consume");
  assert.match(modal("groupapprove", arg), /it will be able to use models in/);
  await UI.acts.groupApproveGo(arg);
  assert.equal(mk.lastApprove.grant, "consume");
  // Cancel in the system dialog: quiet, and the sheet stays.
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  UI.acts.groupApprove(arg);
  const errs = errToasts();
  mk.declineNative = true;
  try { await UI.acts.groupApproveGo(arg); } finally { mk.declineNative = false; }
  assert.equal(errToasts(), errs, "Cancelled says nothing");
  assert.equal(S.modal?.name, "groupapprove");
  S.modal = null;
});

test("H8/H6: the join dialog tells the truth about the invite and shows this device's code", async () => {
  await setGroups([ownedGroup()]);
  for (const auto of [true, false]) {
    const link = await call("swarm_create_invite", { swarmPublicKey: OWNED, autoApprove: auto, grant: "member", ttlHours: 24, includeLan: false });
    S.gj.invite = link; S.gj.asked = null; S.gj.step = 1;
    await UI.acts.groupJoinInvite();
    const dlg = modal("groupjoin");
    if (auto) { assert.match(dlg, /This link lets the first device in directly\. If another device used it first, this one waits for the owner to approve\./); assert.doesNotMatch(dlg, /a few seconds/, "no promise beyond the first device"); }
    else { assert.match(dlg, /Waiting for the owner to approve/); assert.doesNotMatch(dlg, /lets the first device in directly/); }
    assert.match(dlg, /Your device code: <b class="mono">[0-9A-F]{4} [0-9A-F]{4}/);
    assert.match(dlg, /Read this code to the owner so they can check it is you\./);
  }
  // On the group's page while waiting.
  mk.swarms = [memberGroup({ joining: "waiting for the owner to approve", credential_expires_at: null })];
  const page = await groupPage(MEMBER);
  assert.match(page, /Asked to join: waiting for the owner to approve\.[\s\S]*Your device code: <b class="mono">MYDE VICE CODE 0001<\/b>\. Read this code to the owner/);
  S.modal = null; S.gj.asked = null;
});

const STATES = [
  [{ stranded: true }, /Cut off for too long/, false],
  [{ joined_after_backup: true, renew_declined: "not approved" }, /This group was restored from a backup made before this device joined\. Ask the owner for a new invite\./, false],
  [{ credential_expires_at: Date.now() - 2 * day, owner_unreachable_since: Date.now() - 3 * day }, /Your pass expired on .*The owner's device has been offline for 3 days\. It renews when the owner's device answers, until/, true],
  [{ credential_expires_at: Date.now() - 12 * day }, /too long ago to renew\. Ask the owner for a new invite\./, false],
  [{ renew_declined: "automatic renewal is off", renew_failing_since: Date.now() - 3600000 }, /The owner didn't renew this device: automatic renewal is off\. Your pass still works until .* It asks again every hour\./, true],
  [{ owner_unreachable_since: Date.now() - 2 * 3600000 }, /The owner's device has been offline for 2 h\. Your pass still works until .* and renews once the owner's device is back\./, true],
  [{ secret_behind: 3 }, /This device is 3 steps behind the group's secret/, true],
  [{ lookup_failing_since: Date.now() - 40 * 60000 }, /For 40 min, this device hasn't found a list of the group's models it can read\. It looks again about every minute\./, false],
];
test("H10/H14/I5: the member's status line names the most serious state, with Try now where asking again helps", async () => {
  for (const [state, text, tryNow] of STATES) {
    mk.swarms = [memberGroup(state)];
    const page = await groupPage(MEMBER);
    const line = /<div class="panel pad col tight">([\s\S]*?)<\/div><\/div>/.exec(page)?.[1] || "";
    assert.match(line, text, JSON.stringify(state));
    assert.equal(/data-act="groupTry"/.test(line), tryNow, `Try now for ${JSON.stringify(state)}`);
    assert.doesNotMatch(line, /class="dot bad"[^]*offline/, "offline isn't drawn as an error");
  }
  // The most serious wins: stranded over everything else.
  mk.swarms = [memberGroup({ stranded: true, owner_unreachable_since: Date.now() - 3600000, secret_behind: 2 })];
  const page = await groupPage(MEMBER);
  assert.match(page, /Cut off for too long/); assert.doesNotMatch(page, /has been offline/);
  // Owner offline is a quiet grey dot, not a warning.
  mk.swarms = [memberGroup({ owner_unreachable_since: Date.now() - 3600000 })];
  assert.match(await groupPage(MEMBER), /<span class="dot off"><\/span><span class="grow">The owner's device has been offline/);
});

test("H2: Devices says “Sharing now” only when something is announced to the group, and otherwise why not", async () => {
  const keepPolicy = mk.sharePolicy;
  try {
    mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "private" };
    await call("start_provider"); await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
    mk.advertised = undefined;
    mk.swarms = [ownedGroup()];
    let page = await groupPage(OWNED, "rigs");
    assert.match(page, /Sharing now<\/div><span class="xs sub mname">[^<]*tinyllama/);
    mk.advertised = { [OWNED]: [] };
    page = await groupPage(OWNED, "rigs");
    assert.doesNotMatch(page, /Sharing now/);
    assert.match(page, /Shared, but not announced to the group yet/);
    mk.sharePolicy = keepPolicy; await live.refreshPolicy();
    page = await groupPage(OWNED, "rigs");
    assert.match(page, /Not sharing: nothing is shared with this group/);
    await call("stop_provider_now"); await live.refreshState(); await live.refreshStatus();
    page = await groupPage(OWNED, "rigs");
    assert.match(page, /Not sharing: sharing is off on this device/);
  } finally { mk.sharePolicy = keepPolicy; mk.advertised = undefined; await live.refreshPolicy(); }
});

test("H17: the owner's Settings tab switches automatic renewal; a member's doesn't show it", async () => {
  mk.swarms = [ownedGroup(), memberGroup()];
  let page = await groupPage(OWNED, "settings");
  assert.match(page, /Renew members' passes automatically[\s\S]*When off, a member's pass isn't renewed when it asks; you renew each device by hand from its row\.[\s\S]*role="switch" aria-checked="true" data-act="groupAutoRenew"/);
  await UI.acts.groupAutoRenew(OWNED);
  assert.equal(mk.swarms[0].auto_renew, false);
  page = await groupPage(OWNED, "settings");
  assert.match(page, /role="switch" aria-checked="false" data-act="groupAutoRenew"/);
  assert.doesNotMatch(await groupPage(MEMBER, "settings"), /Renew members' passes automatically/);
});

test("H17: a member that asked to renew shows it, with Renew; renewed by hand, it waits for the device", async () => {
  mk.swarms = [ownedGroup({ auto_renew: false })];
  let page = await groupPage(OWNED);
  assert.match(page, /Asked to renew on [^<]+<\/div>/);
  const arg = OWNED + ":" + k("ee01");
  assert.match(page, new RegExp(`data-act="groupRenew" data-arg="${arg}"`));
  const errs = errToasts();
  mk.declineNative = true;
  try { await UI.acts.groupRenew(arg); } finally { mk.declineNative = false; }
  assert.equal(errToasts(), errs, "Cancelled says nothing");
  assert.equal(mk.swarms[0].members[1].renew_allowed, false);
  await UI.acts.groupRenew(arg);
  page = await groupPage(OWNED);
  assert.match(page, /Renewal allowed: waiting for the device to ask/);
  assert.doesNotMatch(page, /Asked to renew on/);
});

test("H18: a member's limits show on its row and are edited from it, from the next renewal", async () => {
  mk.swarms = [ownedGroup()];
  const page = await groupPage(OWNED);
  assert.match(page, /Teams: research · Models: qwen2\.5:7b/);
  assert.match(page, new RegExp(`data-act="pop" data-arg="membermenu\\|${OWNED}:${k("dd01")}\\|230"`), "each row has a menu");
  assert.match(str(UI.pops.membermenu(`${OWNED}:${k("dd01")}`)), new RegExp(`data-act="groupLimitsOpen" data-arg="${OWNED}:${k("dd01")}"[^>]*>.*Limits…`));
  assert.doesNotMatch(str(UI.pops.membermenu(`${OWNED}:${k("ff01")}`)), /groupLimitsOpen/, "a serving key isn't limited");
  const arg = OWNED + ":" + k("dd01");
  UI.acts.groupLimitsOpen(arg);
  assert.equal(S.modal?.name, "grouplimits");
  const sheet = modal("grouplimits", arg);
  assert.match(sheet, /value="research"/); assert.match(sheet, /value="qwen2\.5:7b"/);
  assert.match(sheet, /Applies from their next pass renewal\./);
  S.gl.teams = "research, ops"; S.gl.models = "";
  await UI.acts.groupLimitsSave(arg);
  assert.deepEqual(mk.lastClaims, { swarmPublicKey: OWNED, memberPublicKey: k("dd01"), teams: ["research", "ops"], models: [] }, "an emptied box clears that limit");
  assert.equal(S.modal, null);
});

test("H5: a cancelled self-approving invite shows no link and no error", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  S.modal = { name: "groupinvite", arg: OWNED }; UI.modals.groupinvite(OWNED);
  S.gi.ready = true; S.gi.auto = true;
  const errs = errToasts();
  mk.declineNative = true;
  try { await UI.acts.groupInviteMake(OWNED); } finally { mk.declineNative = false; }
  assert.equal(S.gi.link, ""); assert.equal(errToasts(), errs);
  assert.doesNotMatch(modal("groupinvite", OWNED), /openhydra:invite:/);
  await UI.acts.groupInviteMake(OWNED);
  assert.match(S.gi.link, /^openhydra:invite:/);
  S.modal = null;
});


// ════════ pass 3: request codes, one code each way (contract: "## Request bundles (H3)") ════════
const flush = async () => { for (let i = 0; i < 4; i++) await sleep(0); };
const groupsMod = await import("../ui/app/s-groups.js");
async function joinerRequest({ grant = "member", pin = "" } = {}) {
  S.gj = { ...groupsMod.freshJoin(), label: "Kim's tablet", pin, grant };
  await UI.acts.groupJoinRequest();
  return S.gj;
}
async function ownerPastes(text) {
  UI.acts.groupAddOpen(OWNED); UI.acts.groupAddAgain(OWNED);
  S.ga.req = text;
  await UI.acts.groupAddCheck();
  return S.ga;
}

test("H3: a new join dialog asks to use and serve, offers all five choices, and explains the group key", () => {
  S.gj = groupsMod.freshJoin();
  assert.equal(S.gj.grant, "member");
  const dlg = modal("groupjoin");
  for (const [v, l] of [["member", "Use and serve"], ["consume", "Use only"], ["control", "Control rig"], ["both", "Use and control"], ["all", "Use, serve and control"]]) assert.match(dlg, new RegExp(`aria-selected="${v === "member" ? "true" : "false"}" data-act="set" data-arg="gj\\.grant=${v}">${l}<`));
  assert.match(dlg, /There is a code to read out to the owner either way\. <button class="lnk setmore" id="mb-groups-join-key-help"[\s\S]*?<div class="setfull" id="more-groups-join-key-help" hidden>With the group's key, the owner sees this device as one device; without it, one line for each key it uses\.<\/div>/);
});

test("H3: the joiner gets ONE code to send, with the device code when the group's key is given", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ pin: OWNED });
  assert.match(j.bundle, /^openhydra:enroll-bundle:/);
  const dlg = modal("groupjoin");
  assert.equal((dlg.match(/data-act="copy"/g) || []).length, 1, "one Copy");
  assert.ok(dlg.includes(`data-act="copy" data-arg="${j.bundle}"`), "the bundle is what's copied");
  assert.doesNotMatch(dlg, /openhydra:enroll:/, "no separate codes shown");
  assert.match(dlg, /Your device code: <b class="mono">[0-9A-F ]+<\/b>\. Read this code to the owner so they can check it is you\./);
  assert.equal((dlg.match(/<textarea/g) || []).length, 1, "one box for the pass");
  // Without the group's key: still one device code to read out, never a list of keys.
  const j2 = await joinerRequest({});
  assert.match(j2.code, /^[0-9A-F]{4}( [0-9A-F]{4}){3}$/);
  const d2 = modal("groupjoin");
  assert.match(d2, /Your device code: <b class="mono">[0-9A-F ]+<\/b>\. Read this code to the owner/);
  assert.doesNotMatch(d2, /Codes to read out/);
  // A bad group key: said under the field, nothing made.
  S.gj = { ...groupsMod.freshJoin(), label: "Kim", pin: "not-a-key" };
  await UI.acts.groupJoinRequest();
  assert.equal(S.gj.step, 1); assert.equal(S.gj.bundle, "");
  assert.match(modal("groupjoin"), /aria-invalid="true"[\s\S]*That isn't a group key\. It is 64 letters and digits/);
  S.modal = null;
});

test("H3: the owner's preview drives what can be granted and the default; control is never the default beside use", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const all = await joinerRequest({ grant: "all", pin: OWNED });
  let a = await ownerPastes(all.bundle);
  assert.equal(a.stage, "ok");
  assert.deepEqual(a.choices, ["member", "consume", "all", "both", "control"]);
  assert.equal(a.grant, "member", "the widest of use and serve, without control");
  let dlg = modal("groupadd", OWNED);
  assert.match(dlg, /Asks to use the group's models, serve models to it and control your rigs\./);
  assert.match(dlg, /Their device code<\/span><b class="mono"[^>]*>[0-9A-F ]+<\/b><span class="sm">Only approve if it matches what they read to you\./);
  assert.match(dlg, /id="ga-teams"|Limit what they can use/);
  const useOnly = await joinerRequest({ grant: "consume" });
  a = await ownerPastes(useOnly.bundle);
  assert.deepEqual(a.choices, ["consume"]); assert.equal(a.grant, "consume");
  dlg = modal("groupadd", OWNED);
  assert.match(dlg, /They will be able to: <b[^>]*>Use only<\/b>/);
  assert.match(dlg, new RegExp(`Their device code</span><b class="mono"[^>]*>${useOnly.code}</b>`), "no group key: the same one code to check");
  assert.doesNotMatch(dlg, /Check each key's fingerprint/);
  const ctl = await joinerRequest({ grant: "both" });
  a = await ownerPastes(ctl.bundle);
  assert.deepEqual(a.choices, ["consume", "both", "control"]); assert.equal(a.grant, "consume");
  UI.acts.groupAddGrant("member");
  assert.equal(a.grant, "consume", "a grant the code can't satisfy isn't taken");
  S.modal = null;
});

test("H3: another group's code, a damaged one and a newer one are said plainly; Approve stays off", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const other = await joinerRequest({ pin: "ab".repeat(32) });
  let a = await ownerPastes(other.bundle);
  assert.equal(a.other, true);
  let dlg = modal("groupadd", OWNED);
  assert.match(dlg, /This request code is for another group, not “Family”\./);
  assert.match(dlg, /data-act="groupIssue"[^>]*disabled/);
  const before = mk.lastApproveMember;
  await UI.acts.groupIssue(OWNED);
  assert.equal(mk.lastApproveMember, before, "nothing approved");
  a = await ownerPastes("openhydra:enroll-bundle:%%%damaged");
  assert.equal(a.stage, "err");
  assert.match(modal("groupadd", OWNED), /That request code can't be used\.<\/b> this request code has been changed or damaged/);
  mk.newerBundle = true;
  try { a = await ownerPastes((await joinerRequest({})).bundle); } finally { mk.newerBundle = false; }
  assert.match(a.err, /made by a newer OpenHydra \(version 2\); update OpenHydra to read it/);
  S.modal = null;
});

test("H3: pasting reads the code once typing pauses", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ pin: OWNED });
  UI.acts.groupAddOpen(OWNED); UI.acts.groupAddAgain(OWNED);
  S.ga.req = j.bundle;
  assert.equal(UI.acts.groupAddPasted(), false, "no repaint per keystroke");
  assert.equal(S.ga.stage, "");
  await sleep(450); await flush();
  assert.equal(S.ga.stage, "ok");
  S.modal = null;
});

test("H3: approve sends the bundle in request and shows the ONE pass code; the joiner pastes it into ONE box", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ pin: OWNED });
  const a = await ownerPastes(j.bundle);
  a.lim = true; a.teams = "research"; a.models = "";
  await UI.acts.groupIssue(OWNED);
  const sent = mk.lastApproveMember;
  assert.equal(sent.request, j.bundle); assert.equal(sent.grant, "member");
  assert.equal(sent.provideRequest, null); assert.equal(sent.controlRequest, null);
  assert.deepEqual(sent.teams, ["research"]); assert.equal(sent.models, null);
  assert.equal(a.stage, "done");
  assert.match(a.out, /^openhydra:credential-bundle:/);
  const dlg = modal("groupadd", OWNED);
  assert.match(dlg, /Approved\.<\/b> Kim's tablet can now: Use and serve\./);
  assert.equal((dlg.match(/data-act="copy"/g) || []).length, 1);
  assert.match(dlg, /Their pass code: send this back to them/);
  // One device, one row, with the device code both sides see.
  const rows = mk.swarms[0].members.filter((m) => m.label === "Kim's tablet");
  assert.equal(rows.length, 1); assert.equal(rows[0].device_code, j.code); assert.equal(rows[0].keys.length, 2);
  // The joiner: one box; the pass bundle is checked and shown first, then added.
  S.gj.step = 2; S.gj.cred = a.out; S.gj.err = ""; mk.lastAccept = null;
  assert.match(modal("groupjoin"), /data-act="groupJoinCheck"[^>]*>Check the pass</);
  await UI.acts.groupJoinCheck();
  assert.equal(S.gj.step, 3, S.gj.err);
  assert.equal(mk.lastAccept, null, "nothing added before it is checked");
  const shown = modal("groupjoin");
  assert.match(shown, /Signature valid[\s\S]*Use and serve[\s\S]*<b>Family<\/b>/);
  await UI.acts.groupJoin();
  assert.deepEqual(mk.lastAccept, { credential: a.out, controlCredential: null, provideCredential: null, label: null });
  S.modal = null;
});

test("H3: without the group's key each key is its own row; a bare code keeps today's choices; Cancel is quiet", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({});
  await ownerPastes(j.bundle);
  await UI.acts.groupIssue(OWNED);
  assert.equal(mk.swarms[0].members.filter((m) => m.label === "Kim's tablet").length, 2, "one row per key");
  // A bare code (from the command line).
  const bare = j.consume ? j.consume.magnet : (await call("swarm_enroll_request", { swarm: null, label: "cli", role: "consume" })).consume.magnet;
  const a = await ownerPastes(bare);
  assert.deepEqual(a.choices, ["consume", "control"]); assert.equal(a.grant, "consume");
  assert.match(modal("groupadd", OWNED), /A single code doesn't say which key it is/);
  const errs = errToasts();
  mk.declineNative = true;
  try { await UI.acts.groupIssue(OWNED); } finally { mk.declineNative = false; }
  assert.equal(errToasts(), errs, "Cancelled says nothing");
  assert.equal(a.stage, "ok", "and the sheet waits for another try");
  await UI.acts.groupIssue(OWNED);
  assert.equal(mk.lastApproveMember.request, bare); assert.equal(mk.lastApproveMember.grant, "consume");
  // A bare pass is still checked before it is added.
  S.gj.step = 2; S.gj.cred = a.out ? (await call("swarm_approve_member", { swarmPublicKey: OWNED, request: bare, memberLabel: "x", grant: "consume" })).consume.magnet : "";
  await UI.acts.groupJoinCheck();
  assert.equal(S.gj.step, 3);
  S.modal = null;
});

test("layout: a member row keeps its name on one line, puts what it holds under it, and has three actions at most", async () => {
  mk.swarms = [ownedGroup({ auto_renew: false })];
  const page = await groupPage(OWNED);
  assert.match(page, /<div class="tw memtab"><table>/, "the members table's own column rules (s-groups.css)");
  assert.match(page, /<span class="memname"><b[^>]*>Asha's laptop<\/b><\/span><span class="xs dim">Uses and serves<\/span>/, "what it holds on its own short line");
  const row = /<tr><td>(?:(?!<\/tr>)[\s\S])*Dev's desktop[\s\S]*?<\/tr>/.exec(page)[0];
  const acts = row.match(/<td class="act">([\s\S]*?)<\/td>/)[1];
  assert.equal((acts.match(/<button/g) || []).length, 3, "Renew, the menu, Remove");
  const css = (await import("node:fs")).readFileSync(new URL("../ui/app/s-groups.css", import.meta.url), "utf8");
  assert.match(css, /\.tw\.memtab\{container-type:inline-size\}/);
  assert.match(css, /\.tw\.memtab \.memname\{white-space:nowrap\}/);
});

test("H3: a pass bundle with a damaged pass, or passes for different groups, is refused before anything is added", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ pin: OWNED });
  const a = await ownerPastes(j.bundle);
  await UI.acts.groupIssue(OWNED);
  const enc = (o) => "openhydra:credential-bundle:" + btoa(unescape(encodeURIComponent(JSON.stringify(o))));
  const body = JSON.parse(decodeURIComponent(escape(atob(a.out.slice("openhydra:credential-bundle:".length)))));
  mk.lastAccept = null;
  for (const [bad, why] of [
    [{ ...body, passes: body.passes.map((p) => (p.role === "provide" ? { ...p, credential: "openhydra:cred:%%" } : p)) }, /the provide pass: signature does not verify/],
    [{ ...body, passes: body.passes.map((p, i) => (i ? { ...p, swarm: "cd".repeat(32) } : p)) }, /these passes are for different groups/],
  ]) {
    S.gj.step = 2; S.gj.cred = enc(bad); S.gj.err = "";
    await UI.acts.groupJoinCheck();
    assert.equal(S.gj.step, 2);
    assert.match(modal("groupjoin"), new RegExp("That pass can't be used\\.</b> " + why.source));
  }
  assert.equal(mk.lastAccept, null, "nothing added");
  S.modal = null;
});

test("H5/H8: the invite dialog says a self-approving link lets in one device, and later ones wait", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  S.modal = { name: "groupinvite", arg: OWNED }; UI.modals.groupinvite(OWNED);
  S.gi.auto = true;
  const dlg = modal("groupinvite", OWNED);
  assert.match(dlg, /Approve by itself, for one device/);
  assert.match(dlg, /It lets in one device without asking you: the first one to use it\. Any device that uses it after that waits for your approval\./);
  assert.match(dlg, /The first device is let in without asking you[\s\S]*Any device after it waits for your approval/);
  S.gi.auto = false; S.modal = null;
});

test("H3: a pass bundle's preview says what it grants, rig control included", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ grant: "all", pin: OWNED });
  const a = await ownerPastes(j.bundle);
  UI.acts.groupAddGrant("all");
  await UI.acts.groupIssue(OWNED);
  S.gj.step = 2; S.gj.cred = a.out; S.gj.err = "";
  await UI.acts.groupJoinCheck();
  assert.equal(S.gj.step, 3, S.gj.err);
  assert.match(modal("groupjoin"), /<span class="pill ">Use, serve and control a rig<\/span>/);
  S.modal = null;
});

// ════════ pass 5: states the real backend has that the mock hid ════════
const statusOf = (page) => /<div class="panel pad col tight">([\s\S]*?)<\/div><\/div>/.exec(page)?.[1] || "";

test("H17: renewed by hand shows waiting for the device, never Renew again, while its request stays recorded", async () => {
  const g = ownedGroup({ auto_renew: false });
  g.members[1].renew_allowed = true;   // Dev's desktop: asked, then renewed by hand
  mk.swarms = [g];
  const page = await groupPage(OWNED);
  const row = /<tr><td>(?:(?!<\/tr>)[\s\S])*Dev's desktop[\s\S]*?<\/tr>/.exec(page)[0];
  assert.match(row, /Renewal allowed: waiting for the device to ask/);
  assert.doesNotMatch(row, /Asked to renew on|data-act="groupRenew"/);
  // The mock keeps the request recorded on renew, as the backend does.
  mk.swarms = [ownedGroup({ auto_renew: false })];
  await UI.acts.groupRenew(OWNED + ":" + k("ee01"));
  assert.ok(mk.swarms[0].members[1].renew_asked_at, "renew_asked_at stays until the device renews");
  assert.equal(mk.swarms[0].members[1].renew_allowed, true);
});

test("H17: a guest row never offers Renew, and no example guest has asked", async () => {
  const g = ownedGroup({ auto_renew: false });
  Object.assign(g.members[1], { renewable: false });   // a guest with the field set anyway
  mk.swarms = [g];
  const row = /<tr><td>(?:(?!<\/tr>)[\s\S])*Dev's desktop[\s\S]*?<\/tr>/.exec(await groupPage(OWNED))[0];
  assert.doesNotMatch(row, /data-act="groupRenew"|Asked to renew on/);
  mk.swarms = undefined; mk.demoGroups = true;
  try {
    const demo = await call("list_swarms");
    const guests = demo.flatMap((x) => x.members || []).filter((m) => m.renewable === false);
    assert.ok(guests.length && guests.every((m) => !m.renew_asked_at), "no guest asks to renew");
    assert.ok(demo.flatMap((x) => x.members || []).some((m) => m.renew_asked_at && !m.renew_allowed && m.renewable !== false), "a member that did ask is shown");
  } finally { mk.demoGroups = false; mk.swarms = []; }
});

test("join ended: refused or expired reads as ended, with a new invite and no Try now; open-again says so", async () => {
  const cases = [
    [{ joining: "refused: this device isn't on the list", join_ended: true }, /The owner didn't let this device in: this device isn't on the list\. Ask them for a new invitation/, "Join with a new invite"],
    [{ joining: "this invite has expired; ask the owner for a new one", join_ended: true }, /The invitation expired before the owner let you in\. Ask them for a new one\./, "Join with a new invite"],
    // An older backend without join_ended: read from the message.
    [{ joining: "refused: not approved" }, /The owner didn't let this device in: not approved\./, "Join with a new invite"],
    [{ joining: "this invite has expired; ask the owner for a new one" }, /The invitation expired before the owner let you in/, "Join with a new invite"],
    [{ joining: "open the invite again to join: this request was made by an older OpenHydra", join_ended: true }, /This request was made by an older OpenHydra\. Open the invitation again to join\./, "Open the invitation again"],
  ];
  for (const [state, text, button] of cases) {
    mk.swarms = [memberGroup({ credential_expires_at: null, ...state })];
    const page = await groupPage(MEMBER), line = statusOf(page);
    assert.match(line, text, JSON.stringify(state));
    assert.match(line, new RegExp(`data-act="modal" data-arg="groupjoin">${button}<`));
    assert.doesNotMatch(page, /data-act="groupTry"/, "no Try now anywhere on the page");
    assert.doesNotMatch(line, /Asked to join/);
    S.groupId = null;
    const list = plain(str(UI.screens.groups()));
    assert.match(list, button === "Open the invitation again" ? /Open the invitation again to join/ : /Not let in: ask for a new invitation/);
  }
  // join_ended, when present, wins over the message; still waiting keeps Try now.
  mk.swarms = [memberGroup({ credential_expires_at: null, joining: "refused: x", join_ended: false })];
  assert.match(statusOf(await groupPage(MEMBER)), /Asked to join: refused: x\.[\s\S]*data-act="groupTry"/);
  mk.swarms = [memberGroup({ credential_expires_at: null, joining: "waiting for the owner to approve", join_ended: false })];
  assert.match(statusOf(await groupPage(MEMBER)), /Asked to join: waiting for the owner to approve\.[\s\S]*data-act="groupTry"/);
  // The mock's switch shows each.
  mk.swarms = undefined; mk.demoGroups = true;
  try {
    for (const st of ["refused", "expired", "reopen"]) {
      mk.joinState = st;
      const club = (await call("list_swarms")).find((x) => x.label === "Book club");
      assert.equal(club.join_ended, true, st);
    }
  } finally { mk.joinState = undefined; mk.demoGroups = false; mk.swarms = []; }
});

test("removing a one-key row says only that row goes, and names the computer's other row", async () => {
  const g = ownedGroup();
  g.members.push(
    { member_public_key: k("1a01"), fingerprint: "AAAA 0001", device_code: "AAAA 0001", label: "Studio tablet", issued_at: Date.now(), expires_at: Date.now() + 80 * day, renewable: true, keys: [k("1a01")], grant: "consume", teams: [], models: [] },
    { member_public_key: k("1b01"), fingerprint: "AAAA 0002", device_code: "AAAA 0002", label: "Studio tablet", issued_at: Date.now(), expires_at: Date.now() + 80 * day, renewable: true, keys: [k("1b01")], grant: "provide", teams: [], models: [] },
    { member_public_key: k("2c01"), fingerprint: "BBBB 0001", device_code: "DEVC 0001", label: "Phone", issued_at: Date.now(), expires_at: Date.now() + 80 * day, renewable: true, keys: [k("2c01")], grant: "consume", teams: [], models: [] },
  );
  mk.swarms = [g]; await groupPage(OWNED);
  const ask = async (key) => { const p = UI.acts.groupRevoke(OWNED + ":" + key); await sleep(0); const body = plain(str(S.confirm.body)); UI.acts.confirmNo(); await p; return body; };
  const one = await ask(k("1a01"));
  assert.match(one, /Only this row is removed: it is a single key\. Another row is also named “Studio tablet”: if it is the same device's other key, remove that one too\./);
  assert.doesNotMatch(one, /is the same device's other key:/, "a name proves nothing: no claim that it is");
  assert.doesNotMatch(one, /All of the device's keys/);
  assert.match(await ask(k("dd01")), /All of the device's keys are removed together\./, "a device row (its code isn't its key's)");
  assert.match(await ask(k("2c01")), /All of the device's keys are removed together\./, "a device with one key is still a device");
});

test("lookups failing: the cause wins over “1 step behind”, and nothing shows for the first five minutes", async () => {
  mk.swarms = [memberGroup({ lookup_failing_since: Date.now() - 70 * 60000, secret_behind: 1 })];
  let line = statusOf(await groupPage(MEMBER));
  assert.match(line, /hasn't found a list of the group's models it can read/);
  assert.doesNotMatch(line, /step behind/);
  mk.swarms = [memberGroup({ lookup_failing_since: Date.now() - 60000 })];
  line = statusOf(await groupPage(MEMBER));
  assert.doesNotMatch(line, /hasn't found a list/);
  assert.match(line, /Your pass renews by itself/);
  mk.swarms = [memberGroup({ lookup_failing_since: Date.now() - 6 * 60000 })];
  assert.match(statusOf(await groupPage(MEMBER)), /For 6 min, this device hasn't found a list/);
});

test("a request that fails for another reason isn't blamed on the group key", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  mk.enrollFails = "load identity: the key file can't be read";
  try {
    S.gj = { ...groupsMod.freshJoin(), label: "Kim", pin: OWNED };
    await UI.acts.groupJoinRequest();
  } finally { mk.enrollFails = undefined; }
  assert.equal(S.gj.pinErr, "");
  const dlg = modal("groupjoin");
  assert.doesNotMatch(dlg, /aria-invalid="true"|That group key can't be used/);
  assert.match(dlg, /Couldn't make the request: load identity: the key file can't be read/);
  S.modal = null;
});

// ════════ pass 6: the contract's "Changes after review" ════════
test("review 1: each side shows the code its own command returned, in its place; a bare code its key's fingerprint", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  // Distinct values on purpose, so a mix-up (the other side's code, a key's fingerprint) shows.
  mk.enrollPatch = { device_code: "JJJJ 1111 2222 3333" }; mk.previewPatch = { code: "PPPP 4444 5555 6666" };
  try {
    const j = await joinerRequest({});   // no group key: two keys, still one code
    const join = modal("groupjoin");
    assert.match(join, /Your device code: <b class="mono">JJJJ 1111 2222 3333<\/b>\. Read this code to the owner/);
    const a = await ownerPastes(j.bundle);
    const dlg = modal("groupadd", OWNED);
    assert.match(dlg, /Their device code<\/span><b class="mono"[^>]*>PPPP 4444 5555 6666<\/b><span class="sm">Only approve if it matches what they read to you\.<\/span><span class="xs dim">They didn't name this group's key when they made the code, so each key will be its own row under Members\./);
    assert.doesNotMatch(dlg, /JJJJ 1111/, "not the joiner's own value");
    for (const key of a.preview.keys) assert.ok(!dlg.includes(key.fingerprint), "not a key's fingerprint");
    mk.previewPatch = { code: "PPPP 4444 5555 6666", one_device: true };
    await ownerPastes((await joinerRequest({ pin: OWNED })).bundle);
    assert.doesNotMatch(modal("groupadd", OWNED), /its own row/, "one device: no row note");
  } finally { mk.enrollPatch = undefined; mk.previewPatch = undefined; }
  const a = await ownerPastes((await call("swarm_enroll_request", { swarm: null, label: "cli", role: "consume" })).consume.magnet);
  assert.match(modal("groupadd", OWNED), new RegExp(`Check the key's fingerprint with them, in person or by voice:</span><b class="mono">${a.preview.keys[0].fingerprint}</b>`));
  S.modal = null;
});

test("review 2: the backend's refusal of a group key shows under the field, word for word", async () => {
  mk.enrollFails = "that isn't a group key: it is 64 letters and digits (0–9, a–f)";
  try { S.gj = { ...groupsMod.freshJoin(), label: "Kim", pin: OWNED }; await UI.acts.groupJoinRequest(); } finally { mk.enrollFails = undefined; }
  assert.equal(S.gj.pinErr, "that isn't a group key: it is 64 letters and digits (0–9, a–f)");
  assert.equal(S.gj.reqErr, "");
  assert.match(modal("groupjoin"), /id="gj-pin"[^>]*aria-invalid="true"/);
  S.modal = null;
});

test("review 4: no empty or unknown grant is ever sent", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ pin: OWNED });
  const a = await ownerPastes(j.bundle);
  a.grant = ""; mk.lastApproveMember = null;
  await UI.acts.groupIssue(OWNED);
  assert.equal(mk.lastApproveMember, null, "nothing sent with an empty grant");
  S.gj = { ...groupsMod.freshJoin(), label: "Kim", grant: "bogus" };
  await UI.acts.groupJoinRequest();
  assert.equal(S.gj.step, 2, S.gj.reqErr);
  // What the app sends for each choice it offers: only names the backend knows.
  for (const choice of ["serve", "use"]) {
    S.gi = { ...S.gi, pk: OWNED, grant: choice, ready: true, busy: false };
    await UI.acts.groupInviteMake(OWNED);
    assert.ok(["member", "consume"].includes(mk.lastInvite.grant), `invite: ${mk.lastInvite.grant}`);
  }
  for (const pick of ["member", "consume"]) {
    mk.swarms = [ownedGroup()]; await groupPage(OWNED);
    UI.acts.groupApprove(OWNED + ":" + k("aa01")); UI.acts.gpGrant(pick);
    await UI.acts.groupApproveGo(OWNED + ":" + k("aa01"));
    assert.ok([null, "consume"].includes(mk.lastApprove.grant), `approve: ${mk.lastApprove.grant}`);
  }
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  // A code that holds nothing grantable says so and can't be approved.
  UI.acts.groupAddOpen(OWNED); UI.acts.groupAddAgain(OWNED);
  S.ga.req = "openhydra:enroll-bundle:" + btoa(JSON.stringify({ version: 1, swarm: "", label: "x", requests: [{ role: "watch", request: "openhydra:enroll:" + btoa("{}") }], code: "AAAA" }));
  await UI.acts.groupAddCheck();
  assert.equal(S.ga.stage, "err"); assert.match(S.ga.err, /holds nothing this app can grant/);
  S.modal = null;
});

test("review 5: how this computer is reached is said plainly (directly, through a relay, or not)", async () => {
  try {
    for (const [how, text] of [["direct", /Reachable from outside, directly\. Members can join and renew/], [undefined, /Reachable from outside, through a relay\. Members can join/], ["none", /Not reachable from outside right now/]]) {
      mk.reach = how; mk.swarms = [ownedGroup()];
      assert.match(statusOf(await groupPage(OWNED)), text, String(how));
    }
    // The invite dialog asks how, once reachable.
    mk.reach = "direct"; mk.swarms = [ownedGroup()]; await groupPage(OWNED);
    S.gi = { ...S.gi, pk: "" }; S.modal = { name: "groupinvite", arg: OWNED }; UI.modals.groupinvite(OWNED);
    await sleep(20);
    assert.equal(S.gi.how, "direct");
    assert.match(modal("groupinvite", OWNED), /<span class="grow">Reachable from outside, directly\.<\/span>/);
  } finally { mk.reach = undefined; S.modal = null; }
});

test("review 6/7/8/9: open-again follows join_ended; the real refusal text; switching auto-renew clears requests; a member asking again is marked", async () => {
  mk.swarms = [memberGroup({ credential_expires_at: null, joining: "open the invite again to join: this request was made by an older OpenHydra", join_ended: false })];
  assert.match(statusOf(await groupPage(MEMBER)), /data-act="groupTry"/, "join_ended false: it can still go on");
  // 7
  mk.swarms = undefined; mk.demoGroups = true; mk.memberState = "refused";
  try {
    const lab = (await call("list_swarms")).find((x) => x.label === "Acme lab");
    assert.equal(lab.renew_declined, "the owner has turned off automatic renewal for this group; ask the owner to renew this device");
  } finally { mk.memberState = undefined; mk.demoGroups = false; mk.swarms = []; }
  // 8
  const g = ownedGroup({ auto_renew: false });
  g.members[1].renew_allowed = true;
  mk.swarms = [g];
  assert.match(await groupPage(OWNED, "settings"), /Changing this clears any requests to renew that are waiting\./);
  await UI.acts.groupAutoRenew(OWNED);
  assert.ok(mk.swarms[0].members.every((m) => !m.renew_asked_at && !m.renew_allowed), "requests cleared");
  // 9
  const again = ownedGroup();
  again.pending.push({ member_public_key: k("ee01"), fingerprint: "KEYF EE01", device_code: "MEM2 CODE 3333 4444", label: "Dev's desktop", role: "consume", received_at: Date.now(), keys: [k("ee01")], invite_allows: "consume", grants: "consume" });
  mk.swarms = [again];
  const page = await groupPage(OWNED);
  assert.match(page, /Dev's desktop[\s\S]*?Already a member: asking to join again/);
  assert.equal((page.match(/Already a member: asking to join again/g) || []).length, 1, "only the request that matches a member");
  assert.match(modal("groupapprove", OWNED + ":" + k("ee01")), /Already a member: asking to join again\./);
});

// ════════ pass 7: long codes stay in a box about five lines high ════════
test("long request and pass codes scroll inside a capped box, with Copy in view", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const j = await joinerRequest({ pin: OWNED });
  assert.ok(j.bundle.length >= 1800, `a request bundle as long as a real one (${j.bundle.length})`);
  assert.match(modal("groupjoin"), /Your request code: send this to the owner<\/span><div class="codew"><code class="code cap">openhydra:enroll-bundle:/);
  const a = await ownerPastes(j.bundle);
  await UI.acts.groupIssue(OWNED);
  assert.ok(a.out.length >= 2300, `a pass bundle as long as a real one (${a.out.length})`);
  assert.match(modal("groupadd", OWNED), /Their pass code: send this back to them<\/span><div class="codew"><code class="code cap">openhydra:credential-bundle:/);
  const css = (await import("node:fs")).readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8");
  assert.match(css, /\.codew>\.code\.cap\{max-height:calc\(1\.55em \* 5 \+ 20px\);overflow-y:auto;[^}]*word-break:break-all/);
  assert.match(css, /\.codew \.ib\{position:absolute;top:5px;right:5px/, "Copy sits on the box's frame, outside the scrolling text");
  S.modal = null;
});

// ════════ pass 8: second review ════════
test("review 8.4: a code's roles are the sender's claim unless it binds one device", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  await ownerPastes((await joinerRequest({})).bundle);
  let dlg = modal("groupadd", OWNED);
  assert.match(dlg, /They say it is for: using the group's models, serving models to it\. Nothing in the code proves that, so check with them\./);
  assert.doesNotMatch(dlg, /Asks to/);
  await ownerPastes((await joinerRequest({ pin: OWNED })).bundle);
  dlg = modal("groupadd", OWNED);
  assert.match(dlg, /Asks to use the group's models and serve models to it\./);
  assert.doesNotMatch(dlg, /They say it is for/);
  await ownerPastes((await call("swarm_enroll_request", { swarm: null, label: "cli", role: "consume" })).consume.magnet);
  assert.match(modal("groupadd", OWNED), /A single code: it doesn't say what they asked for\./);
  S.modal = null;
});

test("review 8.5: approved without the group's key, the result says the row shows the key's own fingerprint", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  await ownerPastes((await joinerRequest({ grant: "consume" })).bundle);
  await UI.acts.groupIssue(OWNED);
  assert.match(modal("groupadd", OWNED), /can now: Use only\. Their row under Members will show the key's own fingerprint, not the code you just checked\./);
  await ownerPastes((await joinerRequest({ grant: "consume", pin: OWNED })).bundle);
  await UI.acts.groupIssue(OWNED);
  assert.doesNotMatch(modal("groupadd", OWNED), /own fingerprint/, "one device: its row shows the code that was checked");
  await ownerPastes((await call("swarm_enroll_request", { swarm: null, label: "cli", role: "consume" })).consume.magnet);
  await UI.acts.groupIssue(OWNED);
  assert.doesNotMatch(modal("groupadd", OWNED), /own fingerprint/, "a bare code was checked by its fingerprint already");
  S.modal = null;
});

// ════════ pass 9: the contract's "Changes after the third review" ════════
test("review3 1: joining a group this computer is already in is said on the dialog, with the group to open", async () => {
  mk.swarms = [ownedGroup()]; await groupPage(OWNED);
  const link = await call("swarm_create_invite", { swarmPublicKey: OWNED, autoApprove: false, grant: "member", ttlHours: 24, includeLan: false });
  mk.alreadyIn = true;
  try {
    S.gj = { ...groupsMod.freshJoin(), invite: link, label: "Kim" };
    await UI.acts.groupJoinInvite();
  } finally { mk.alreadyIn = false; }
  assert.equal(S.gj.inviteErr, "", "not a bad-link error");
  const dlg = modal("groupjoin");
  assert.match(dlg, /<div class="note info">[\s\S]*You are already in this group \(“Acme lab”\)\.[\s\S]*data-act="groupShow" data-arg="9a8b/);
  assert.doesNotMatch(dlg, /aria-invalid="true"/);
  S.modal = null;
});

test("review3 2: `existing` is shown on pending rows, the approve sheet and the request-code panel; the preview names the group", async () => {
  const g = ownedGroup();
  g.pending[0].existing = "guest"; g.pending[1].existing = "member"; g.pending[2].existing = null;
  g.pending.push({ member_public_key: k("ee01"), fingerprint: "F", device_code: "D", label: "Shares a key", role: "consume", received_at: Date.now(), keys: [k("ee01")], invite_allows: "consume", grants: "consume", existing: null });
  mk.swarms = [g];
  const page = await groupPage(OWNED);
  assert.match(page, /Ana's laptop[\s\S]*?Already in the group as a guest\. Approving renews its pass; it stays a guest\./);
  assert.match(page, /Ben's laptop[\s\S]*?Already in the group\. Approving renews its pass\./);
  assert.doesNotMatch(page, /Already a member: asking to join again/, "the field wins over shared keys");
  assert.match(modal("groupapprove", OWNED + ":" + k("aa01")), /Already in the group as a guest\. Approving renews its pass; it stays a guest\./);
  mk.previewPatch = { existing: "member" };
  try { await ownerPastes((await joinerRequest({})).bundle); } finally { mk.previewPatch = undefined; }
  assert.equal(mk.lastPreviewArgs.swarmPublicKey, OWNED, "the group being approved into");
  assert.match(modal("groupadd", OWNED), /Already in the group\. Approving renews its pass\./);
  S.modal = null;
});

test("review3 3: a clock or busy-owner refusal is still a join, with what to do and Try now", async () => {
  for (const [msg, text, card] of [
    ["this device's clock is more than 5 minutes off the owner's; check this device's clock", /This device's clock is more than 5 minutes off the owner's\. Set the clock, then try again\./, /Joining: set this device's clock/],
    ["the owner has too many requests waiting; asking again later", /The owner has many requests waiting\. This app keeps asking\./, /Joining: the owner has many requests waiting/],
  ]) {
    mk.swarms = [memberGroup({ credential_expires_at: null, joining: msg, join_ended: false })];
    const line = statusOf(await groupPage(MEMBER));
    assert.match(line, text); assert.match(line, /data-act="groupTry"/);
    assert.doesNotMatch(line, /Join with a new invite|Asked to join:/);
    S.groupId = null;
    assert.match(plain(str(UI.screens.groups())), card);
  }
  // Only join_ended true ends a join.
  mk.swarms = [memberGroup({ credential_expires_at: null, joining: "this device's clock is more than 5 minutes off the owner's; check this device's clock", join_ended: true })];
  assert.match(statusOf(await groupPage(MEMBER)), /Join with a new invite/);
});

test("review3 4: the system dialog asks before auto-renew on, a guest made a member again, and limits removed; Cancel changes nothing", async () => {
  const errs = errToasts();
  mk.swarms = [ownedGroup({ auto_renew: false })];
  await groupPage(OWNED, "settings");
  mk.declineNative = true;
  try {
    await UI.acts.groupAutoRenew(OWNED);
    assert.equal(S.confirm ?? null, null, "no in-app question");
    assert.equal(mk.swarms[0].auto_renew, false);
    assert.match(await groupPage(OWNED, "settings"), /role="switch" aria-checked="false" data-act="groupAutoRenew"/, "the switch shows the real state");
    // A guest made a member again: no in-app question; Cancel keeps it a guest.
    mk.swarms[0].members[1].renewable = false;
    await groupPage(OWNED);
    await UI.acts.groupGuest(OWNED + ":" + k("ee01"));
    assert.equal(S.confirm ?? null, null);
    assert.equal(mk.swarms[0].members[1].renewable, false);
    assert.match(await groupPage(OWNED), /Dev's desktop<\/b> <span class="pill warn">Guest<\/span>/);
    // Removing limits: the sheet stays open with what was typed.
    UI.acts.groupLimitsOpen(OWNED + ":" + k("dd01"));
    S.gl.teams = ""; S.gl.models = "qwen2.5:7b";
    await UI.acts.groupLimitsSave(OWNED + ":" + k("dd01"));
    assert.equal(S.modal?.name, "grouplimits"); assert.equal(S.gl.teams, ""); assert.equal(S.gl.busy, false);
    assert.deepEqual(mk.swarms[0].members[0].teams, ["research"]);
  } finally { mk.declineNative = false; }
  assert.equal(errToasts(), errs, "Cancelled says nothing");
  // Making a guest still asks in the app.
  const asking = UI.acts.groupGuest(OWNED + ":" + k("dd01"));
  await sleep(0);
  assert.match(String(S.confirm?.title), /Make Asha's laptop a guest\?/);
  UI.acts.confirmNo(); await asking;
  S.modal = null;
});

test("review3 5: no Renew while automatic renewal is on; if the backend says so, it is a plain note", async () => {
  const g = ownedGroup({ auto_renew: true });   // Dev's desktop has renew_asked_at
  mk.swarms = [g];
  const row = /<tr><td>(?:(?!<\/tr>)[\s\S])*Dev's desktop[\s\S]*?<\/tr>/.exec(await groupPage(OWNED))[0];
  assert.doesNotMatch(row, /data-act="groupRenew"|Asked to renew on/);
  const errs = errToasts();
  await UI.acts.groupRenew(OWNED + ":" + k("ee01"));
  assert.equal(errToasts(), errs, "not an error");
  assert.match(lastToast(), /Automatic renewal is on: this device's pass renews by itself\./);
});
