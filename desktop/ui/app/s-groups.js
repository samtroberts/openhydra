// Private groups (the command line calls them swarms): sharing by signed membership passes. The
// owner's computer holds the group key and approves devices; a member holds a pass that expires and
// renews by itself. Everything exchanged is a public key or a signature.
//
// Live: the list and one group's page (members, models, devices and rigs, settings), creating,
// inviting by link, joining by link or by request code and pass, approving, denying and removing
// devices, the group's model list, backup and restore, the locator key, deleting or leaving, rig
// control, guests, renaming, a new secret or root key, the status line and the clock warning.
// Planned (drawn, inert): the pass-lifetime and serve defaults, organisation mode and
// the admin console preview.
import { html } from "../html.js";
import { weightsMarks, weightsMark, localOf } from "./weights.js";
import { call } from "../bridge.js";
import { engines, snap } from "../state.js";
import { displayModelName, isDecisionModel } from "../models.js";
import { S, UI, defaults, go, render, toast, failToast, confirmAsk, isCancelled } from "./core.js";
import { mname, ic, tech, planned, plannedInline, plannedScreen, plannedTag, pill, sw, swAct, chk, opt, seg, segAct, tabs, sel, inp, fld, setrow, copyIc, code, empty, note, mlogo, ava, barChart, plural, more, moreLine, moreP, moreNote, hidePlanned } from "./kit.js";
import { useButton } from "./s-models.js";
import { sharing, device, boot, policyKnows } from "./live.js";

// The lifetime of a pass the owner issues (the agent's default; said in the UI so it is honest).
const CRED_TTL_SECS = 90 * 24 * 3600;
const SOON_MS = 7 * 24 * 3600 * 1000;

const freshInvite = (pk = "") => ({ pk, grant: "serve", ttl: "7", auto: false, lan: false, link: "", madeFor: "", ready: null, how: null, busy: false });
// Adding from a request code (H3): what was pasted, what the preview says it holds, the choice.
const freshAdd = (pk = "") => ({ pk, grant: "", req: "", stage: "", label: "", preview: null, previewed: "", choices: [], other: false, lim: false, teams: "", models: "", err: "", out: null, granted: "" });
export const freshJoin = () => ({ step: 1, grant: "member", label: null, pin: "", pinErr: "", reqErr: "", already: null, invite: "", inviteErr: "", cred: "", bundle: "", code: "", preview: null, err: "", asked: null, busy: false });
// The approve sheet (H18) and the limits sheet (H18): which row, and what is typed.
const freshApprove = (key = "") => ({ key, grant: "", lim: false, teams: "", models: "", busy: false });
const freshLimits = (key = "", m = null) => ({ key, teams: ((m && m.teams) || []).join(", "), models: ((m && m.models) || []).join(", "), busy: false });
defaults({
  groupId: null, groupTab: "members", gc: { name: "", busy: false }, gi: freshInvite(), grMachine: "new", gr: { pass: "", busy: false }, gb: { p1: "", p2: "", busy: false },
  ga: freshAdd(), gj: freshJoin(), gp: freshApprove(), gl: freshLimits(), rig: { provider: "", model: "", scope: "private", sent: "", msg: "" }, rigResult: "", adminTab: "fleet",
  grpName: {}, grpBusy: false, grpTtl: "90", grpServe: true, grpRemoved: false,
});

// ── live data: this computer's groups (list_swarms), whether members can reach it, the clock ──
let groups = [];
let loaded = false, loadedAt = 0, loading = null, loadError = "";
let reach = null;   // swarm_reach: { reachable, how: "direct" | "relay" | null }, or null when not known
let skew = null;    // { state, skew_ms } as the gateway measured it, or null
let shownAt = 0;    // when the screen was last drawn (to tell "opened" from "still open")

const same = (a, b) => String(a ?? "").toLowerCase() === String(b ?? "").toLowerCase() && a != null && a !== "";
const G = (id) => (id == null || id === "" ? undefined : groups.find((g) => same(g.swarm_public_key, id)));
const isOwner = (g) => g.role === "owner";
const nameOf = (g) => g.label || "Unnamed group";
const removedCount = (g) => (g.revoked_members || []).length || g.revoked_count || 0;

async function load() {
  try { const list = await call("list_swarms"); groups = Array.isArray(list) ? list : []; loadError = ""; } catch (e) { loadError = String(e); }
  if (groups.some(isOwner)) { try { reach = await call("swarm_reach"); } catch { reach = null; } }
  try { skew = await call("clock_skew"); } catch { skew = null; }
  loaded = true; loadedAt = Date.now();
  if (S.groupId && !loadError && !G(S.groupId)) S.groupId = null;
}
/** Read the groups again (one read at a time), then repaint. */
function refresh() {
  if (!loading) loading = load().finally(() => { loading = null; render(); });
  return loading;
}
/** Called when the screen draws: a fresh read when the last is a few seconds old; and, on opening, ask the owners again now. */
function touch() {
  const now = Date.now();
  if (now - shownAt > 8000 && (!loaded || groups.some((g) => !isOwner(g)))) call("swarm_retry_now", { swarmPublicKey: null }).catch(() => {});
  shownAt = now;
  if (!loading && now - loadedAt > 4000) refresh();
}

// ── small helpers ──
function day(ms) {
  const d = new Date(Number(ms));
  if (!Number.isFinite(d.getTime())) return "—";
  return d.toLocaleDateString(undefined, d.getFullYear() === new Date().getFullYear() ? { day: "numeric", month: "short" } : { day: "numeric", month: "short", year: "numeric" });
}
/** How long ago `ms` was, roughly. */
function ago(ms) {
  const s = Math.max(0, (Date.now() - Number(ms)) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  const d = Math.round(s / 86400);
  return `${d} day${d === 1 ? "" : "s"} ago`;
}
/** How long since `ms`, as a span ("5 min", "2 h", "under a minute"). */
const forTime = (ms) => { const a = ago(ms); return a === "just now" ? "under a minute" : a.replace(/ ago$/, ""); };
const shortId = (p) => (p && p.length > 18 ? `${p.slice(0, 12)}…${p.slice(-4)}` : p || "—");
/** The short code of a public key, as the agent shows it (SHA-256, first 8 bytes, in groups of four). */
async function fingerprintOf(publicKeyHex) {
  try {
    if (!/^[0-9a-fA-F]+$/.test(publicKeyHex)) return "invalid key";
    const bytes = new Uint8Array(publicKeyHex.match(/.{1,2}/g).map((h) => parseInt(h, 16)));
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const hex = [...digest.slice(0, 8)].map((b) => b.toString(16).padStart(2, "0").toUpperCase()).join("");
    return hex.match(/.{1,4}/g).join(" ");
  } catch { return ""; }
}
/** "pk:rest" (a group's key is hex, so the first colon ends it; a model name may hold more). */
const splitArg = (a) => { const s = String(a || ""), i = s.indexOf(":"); return i < 0 ? [s, ""] : [s.slice(0, i), s.slice(i + 1)]; };
const dis = (on) => (on ? html`disabled` : "");
const closeBtn = (label = "Close", cls = "pri") => html`<button class="btn sm ${cls}" data-act="close">${label}</button>`;
const gone = (t) => ({ t, b: note("", "info", "That group isn't on this device."), f: html`<span class="grow"></span>${closeBtn()}` });
const dotRow = (kind, body, cta = "") => html`<div class="row sm nw" style="gap:10px" role="status">${kind === "spin" ? html`<span class="spin"></span>` : html`<span class="dot ${kind}"></span>`}<span class="grow">${body}</span>${cta}</div>`;

// What a pending request asks for (its keys' roles, as the agent joins them: "consume + provide").
const askedOf = (role) => { const r = String(role || ""); return { use: /consume/.test(r) || !/provide/.test(r), serve: /provide/.test(r) }; };
const asks = (role) => { const a = askedOf(role); return a.use && a.serve ? "to use and serve" : a.serve ? "to serve the group" : "to use the group"; };
/** A grant ("member", "consume", "provide") in words: what the device may do. */
const mayText = (grant) => (grant === "provide" ? "serve models in" : grant === "consume" ? "use models in" : "use and serve models in");
/** What a request asks for, as a grant ("member", "consume", "provide"). */
const askedGrant = (role) => { const a = askedOf(role); return a.use && a.serve ? "member" : a.serve ? "provide" : "consume"; };
const grantDone = (grant) => (grant === "provide" ? "serve models to this group" : grant === "consume" ? "use this group's models" : "use and serve models in this group");
const allowsText = (a) => (a === "provide" ? "serve models" : a === "consume" ? "use models" : "use and serve models");
/** What a member row's keys hold, briefly. */
const holdsText = (grant) => (grant === "provide" ? "Serves" : grant === "consume" ? "Uses" : grant === "member" ? "Uses and serves" : "");
// Asking by request code (H3): the joiner's choice, as the agent names it.
const JOIN_GRANTS = [["member", "Use and serve"], ["consume", "Use only"], ["control", "Control rig"], ["both", "Use and control"], ["all", "Use, serve and control"]];
const GRANT_WORDS = { member: "Use and serve", all: "Use, serve and control", both: "Use and control", consume: "Use only", provide: "Serve only", control: "Control rig" };
const ROLE_WORDS = { consume: "use the group's models", provide: "serve models to it", control: "control your rigs" };
// The same roles as the sender's own claim (unsigned unless the code binds one device).
const ROLE_CLAIM = { consume: "using the group's models", provide: "serving models to it", control: "controlling your rigs" };
const andList = (l) => l.join(", ").replace(/, ([^,]*)$/, " and $1");
/** What a previewed request code lets the owner grant, the default first: never control unless it's all there is. */
function codeChoices(p) {
  if (!p.bundled) return ["consume", "control"];   // a bare code doesn't say which key it is
  const r = new Set(p.roles), c = r.has("consume"), v = r.has("provide"), t = r.has("control");
  const out = [];
  if (c && v) out.push("member");
  if (c && !v) out.push("consume");
  if (!c && v) out.push("provide");
  if (c && v) out.push("consume");
  if (c && v && t) out.push("all");
  if (c && t) out.push("both");
  if (t) out.push("control");
  return out;
}
/** The backend's exact refusal of a group key (swarm_enroll_request). */
const BAD_GROUP_KEY = "that isn't a group key: it is 64 letters and digits (0–9, a–f)";
const isGroupKey = (t) => /^[0-9a-fA-F]{64}$/.test(String(t || "").trim());
/** What a pass bundle lets this device do, from its `grant` and `control`. */
const bundleMay = (c) => (c.control
  ? { member: "Use, serve and control a rig", consume: "Use and control a rig", provide: "Serve and control a rig" }[c.grant] || "Control a rig"
  : { member: "Use and serve", consume: "Use only", provide: "Serve only" }[c.grant] || "Nothing this app can use");
/** Comma-separated names as a list (blanks dropped). */
const listOf = (t) => String(t || "").split(",").map((x) => x.trim()).filter(Boolean);
/** What a pass allows, from its capability bits (1 use, 2 control a rig, 4 serve). */
function capsText(caps) {
  const c = Number(caps || 0), use = (c & 1) !== 0 || c === 0, control = (c & 2) !== 0, serve = (c & 4) !== 0;
  if (control && !(c & 1) && !serve) return "Control a rig";
  if (control) return serve ? "Use, serve and control" : "Use and control";
  if (serve) return use ? "Use and serve" : "Serve";
  return "Use only";
}

// ── the clock warning (joining and renewing need the clock within 5 minutes of the owner's) ──
function skewNote() {
  if (!skew || (skew.state !== "warn" && skew.state !== "error")) return "";
  const ms = Number(skew.skew_ms || 0), min = Math.round(Math.abs(ms) / 60000);
  return note("warn", "clock", html`<b>This device's clock is about ${min} min ${ms > 0 ? "ahead" : "behind"}.</b> Joining and renewing private groups need it within 5 minutes of the owner's: set the clock to update automatically.`);
}

// ── the list ──
// A join that has ended (the owner refused it, or its invite expired) or that needs the invite
// opened again. The view's `join_ended` says so when present; else the join's own message does.
// `join_ended` decides whether it can go on (no Try now); the message picks the wording ("open the
// invite again" has its own). Without the field (an older backend), the message decides both.
const endedFlag = (g) => (typeof g.join_ended === "boolean" ? g.join_ended : /^(refused:|this invite has expired|open the invite again)/i.test(String(g.joining)));
const joinReopen = (g) => !!g.joining && endedFlag(g) && /^open the invite again/i.test(String(g.joining));
const joinEnded = (g) => !!g.joining && endedFlag(g) && !joinReopen(g);
/** Why a join ended, in plain words. */
function joinEndedText(g) {
  const t = String(g.joining || ""), m = /^refused:\s*(.*)$/i.exec(t);
  if (m) return `The owner didn't let this device in${m[1] ? `: ${m[1].replace(/\.$/, "")}` : ""}. Ask them for a new invitation if they want you in.`;
  if (/^this invite has expired/i.test(t)) return "The invitation expired before the owner let you in. Ask them for a new one.";
  return `This request has ended: ${t.replace(/\.$/, "")}. Ask the owner for a new invitation.`;
}
/** Join refusals that fix themselves: the join goes on (Try now), with what the user can do. "" for any other message. */
function joinWaitText(g) {
  const t = String(g.joining || "");
  if (/^this (computer|device)'s clock is more than 5 minutes off/i.test(t)) return "This device's clock is more than 5 minutes off the owner's. Set the clock, then try again.";
  if (/^the owner has too many requests waiting/i.test(t)) return "The owner has many requests waiting. This app keeps asking.";
  return "";
}
const REOPEN_TEXT = "This request was made by an older OpenHydra. Open the invitation again to join.";
/** Members may look up a group a little before it can be read; a warning only after this long. */
const LOOKUP_WARN_MS = 5 * 60 * 1000;

function memberLine(g) {
  if (joinEnded(g)) return html`<span style="color:var(--warn)">Not let in: ask for a new invitation</span>`;
  if (joinReopen(g)) return html`<span style="color:var(--warn)">Open the invitation again to join</span>`;
  if (g.joining && joinWaitText(g)) return html`<span style="color:var(--warn)">${/clock/.test(joinWaitText(g)) ? "Joining: set this device's clock" : "Joining: the owner has many requests waiting"}</span>`;
  if (g.joining) return html`<span>Joining: ${g.joining}</span>`;
  if (g.stranded) return html`<span style="color:var(--warn)">Cut off: join again with a new invitation</span>`;
  if (g.joined_after_backup) return html`<span style="color:var(--warn)">Needs a new invitation</span>`;
  if (g.credential_expires_at) return Number(g.credential_expires_at) < Date.now() ? html`<span style="color:var(--warn)">Your pass expired on ${day(g.credential_expires_at)}</span>` : html`<span>Your place lasts until ${day(g.credential_expires_at)}</span>`;
  if (g.control_credential_expires_at) return html`<span>Rig control until ${day(g.control_credential_expires_at)}</span>`;
  return html`<span>No pass</span>`;
}
function groupCard(g) {
  const own = isOwner(g), pend = (g.pending || []).length, removed = removedCount(g);
  const names = (g.catalogue || []).map((e) => e.name);
  const bits = own ? [html`<span>${plural(g.member_count || 0, "member")}</span>`] : [memberLine(g)];
  if (own && removed) bits.push(html`<span>${plural(removed, "device")} removed</span>`);
  if (own && pend) bits.push(html`<span style="color:var(--warn)">${pend} waiting for you</span>`);
  if (own && g.restoring) bits.push(html`<span>restoring</span>`);
  return html`<button class="panel pad col" style="text-align:left" data-act="groupOpen" data-arg="${g.swarm_public_key}"><div class="row nw">${ava(nameOf(g), "lg")}<div class="col tight grow" style="gap:0"><b style="font-size:14.5px">${nameOf(g)}</b><span class="xs dim mono">${g.fingerprint}</span></div>${pill(own ? "Owner" : "Member", own ? "br" : "")}</div>
    <div class="row sm sub">${bits.map((b, i) => (i ? html`·${b}` : b))}</div>
    ${names.length ? html`<div class="row tight">${names.slice(0, 6).map((m) => html`<span class="pill">${mname(m, { style: "font-size:11px" })}</span>`)}${names.length > 6 ? html`<span class="xs dim">+${names.length - 6}</span>` : ""}</div>` : ""}
    ${g.member_can_control ? html`<div class="row tight sm">${ic("server", "sm")}<span class="sub">Includes a rig you control from here</span></div>` : ""}</button>`;
}
// [icon, title, line, the rest behind More ("" for none), More key]
const ABOUT = [
  ["lock", "Stays inside", "A private model is never announced publicly.", "If its peer is offline the request fails; it is not sent elsewhere.", "groups.about.stays-inside"],
  ["key", "No passwords", "Each member holds a signed pass that expires and renews by itself.", "Remove a device and it is cut off within minutes, for good.", "groups.about.no-passwords"],
  ["server", "Your own devices", "Add a home rig or a work device, use it from anywhere, and change what it shares from here.", "", ""],
];
function groupList() {
  const body = groups.length
    ? html`<div class="gauto" style="grid-template-columns:repeat(auto-fill,minmax(310px,1fr))">${groups.map(groupCard)}</div>`
    : loaded
      ? html`<div class="panel">${empty("users", "No private groups yet", "Create one to share with people you choose, or join someone else's with an invitation.", html`<div class="row tight"><button class="btn sm pri" data-act="modal" data-arg="groupcreate">Create group</button><button class="btn sm out" data-act="modal" data-arg="groupjoin">Join a group</button></div>`)}</div>`
      : html`<div class="panel pad row sm sub"><span class="spin"></span>Reading your private groups…</div>`;
  return html`<div class="pg"><div class="ph"><div><h2>Private groups</h2>${moreP("groups.intro", "Share only with people and devices you approve: a family, a team, your own devices.", html`No password is passed around.${tech(html` In the command line a group is called a <span class="mono">swarm</span>: the group's signing key never leaves its owner's device, and each member holds a signed pass.`)}`, { name: "private groups" })}</div><span class="grow"></span><div class="row" style="flex-wrap:nowrap"><button class="btn gh sm" data-act="modal" data-arg="grouprestore" title="Bring back a group you own from a backup file">Restore from backup</button><button class="btn out sm" data-act="modal" data-arg="groupjoin">Join a group</button><button class="btn pri sm" data-act="modal" data-arg="groupcreate">${ic("plus")}Create group</button></div></div>
    ${skewNote()}
    ${loadError ? note("bad", "warn", html`<b>Couldn't read your private groups.</b> <span class="mono xs">${loadError}</span>`) : ""}
    ${body}
    <div class="g3">${ABOUT.map(([i, a, b, full, key]) => html`<div class="panel pad col tight flat"><span style="color:var(--brand-text)">${ic(i)}</span><b>${a}</b>${full ? html`<div class="sm sub">${moreLine(key, b, full, a.toLowerCase())}</div>` : html`<span class="sm sub">${b}</span>`}</div>`)}</div></div>`;
}

/** How others reach this computer (swarm_reach's `how`), as a sentence. */
const reachWords = (how) => (how === "direct" ? "Reachable from outside, directly." : how === "relay" ? "Reachable from outside, through a relay." : "Reachable from outside.");
// ── one group: the status line under its name ──
const GRACE_MS = 7 * 24 * 3600 * 1000;   // an expired pass may still renew for this long
const tryNow = (pk) => html`<button class="btn sm out" data-act="groupTry" data-arg="${pk}" title="Ask the owner's device again now">Try now</button>`;
const joinAgain = (label = "Join again") => html`<button class="btn sm out" data-act="modal" data-arg="groupjoin">${label}</button>`;
/** This device's code, to read out to the owner (a member that joined by invite). */
const codeLine = (g) => (g.device_code ? html`<div class="sm">Your device code: <b class="mono">${g.device_code}</b>. Read this code to the owner so they can check it is you.</div>` : "");
/**
 * A member's one status line: the most serious state first (stranded, restored from an older
 * backup, joining, expired, renewal refused, owner offline, behind on the secret, lookups failing),
 * with what can be done. "Try now" wherever asking the owner again can help.
 */
function memberState(g) {
  const pk = g.swarm_public_key, exp = Number(g.credential_expires_at || 0), now = Date.now();
  const offline = g.owner_unreachable_since ? `for ${forTime(g.owner_unreachable_since)}` : "";
  if (g.stranded) return dotRow("bad", "Cut off for too long: join again with a new invitation. This device fell too far behind the group's secret to catch up by itself.", joinAgain());
  if (g.joined_after_backup) return dotRow("bad", "This group was restored from a backup made before this device joined. Ask the owner for a new invite.", joinAgain("Join with a new invite"));
  if (joinEnded(g)) return dotRow("bad", joinEndedText(g), joinAgain("Join with a new invite"));
  if (joinReopen(g)) return dotRow("warn", REOPEN_TEXT, joinAgain("Open the invitation again"));
  if (g.joining && joinWaitText(g)) return dotRow("warn", html`${joinWaitText(g)}${codeLine(g)}`, tryNow(pk));
  if (g.joining) {
    return dotRow(g.owner_unreachable_since ? "off" : "warn", html`${g.owner_unreachable_since
      ? `Asked to join. The owner's device has been offline ${offline}: you are let in once it is back and they approve.`
      : `Asked to join: ${g.joining}.`}${codeLine(g)}`, tryNow(pk));
  }
  if (exp && exp < now) {
    if (now - exp > GRACE_MS) return dotRow("bad", `Your pass expired on ${day(exp)}, too long ago to renew. Ask the owner for a new invite.`, joinAgain());
    const why = g.renew_declined ? html` The owner didn't renew this device: ${g.renew_declined}.` : g.owner_unreachable_since ? ` The owner's device has been offline ${offline}.` : "";
    return dotRow("warn", html`Your pass expired on ${day(exp)}.${why} It renews when the owner's device answers, until ${day(exp + GRACE_MS)}.`, tryNow(pk));
  }
  if (g.renew_failing_since || g.renew_declined) {
    return dotRow("warn", html`The owner didn't renew this device${g.renew_declined ? html`: ${g.renew_declined}` : ""}. ${exp ? `Your pass still works until ${day(exp)}. ` : ""}It asks again every hour.`, tryNow(pk));
  }
  if (g.owner_unreachable_since) {
    return dotRow("off", `The owner's device has been offline ${offline}. ${exp ? `Your pass still works until ${day(exp)} and renews` : "This device renews its pass"} once the owner's device is back.`, tryNow(pk));
  }
  // Failed lookups are the cause when both are set (after an hour of them the device also counts itself a step behind).
  if (g.lookup_failing_since && now - Number(g.lookup_failing_since) >= LOOKUP_WARN_MS) {
    return dotRow("warn", `For ${forTime(g.lookup_failing_since)}, this device hasn't found a list of the group's models it can read. It looks again about every minute. If this goes on, the owner may have removed this device: ask them.`);
  }
  if (g.secret_behind) {
    return dotRow("warn", `This device is ${plural(Number(g.secret_behind), "step")} behind the group's secret, so it may not see every model. It catches up when its pass renews.`, tryNow(pk));
  }
  if (exp) return dotRow("", html`Your pass renews by itself. ${g.member_can_provide ? "This device may serve models to the group." : "This device uses the group's models; it doesn't serve to it."}`);
  return g.control_credential_expires_at ? "" : dotRow("off", "This device holds no pass for this group.");
}
function statusLine(g) {
  const pk = g.swarm_public_key, rows = [];
  if (isOwner(g)) {
    const backup = html`<span class="sub">${g.backed_up_at ? "Backed up " + day(g.backed_up_at) : "Not backed up"}</span>`;
    const active = (g.member_count || 0) > 0 || (g.pending || []).length > 0;
    if (g.restoring) {
      const h = g.restore_heard;
      const last = h && Number(h.at_ms) > 0 ? html` <span class="sub">Last attempt ${ago(h.at_ms)}.</span>` : "";
      rows.push(dotRow("spin", html`Restoring: catching up with the group before signing anything (a minute or two, online).${h ? html` ${h.bootstraps} of 2 of the network's servers answered so far${h.members ? `, and ${plural(h.members, "member")}` : ""}.${last}` : ""}`, backup));
    } else if (active && reach) {
      rows.push(reach.reachable
        ? dotRow("", `${reachWords(reach.how)} Members can join and renew while this device is awake with OpenHydra open.`, backup)
        : dotRow("warn", "Not reachable from outside right now: invitations and renewals wait until it is. This app keeps trying.", backup));
    } else if (active) {
      rows.push(dotRow("off", "Members can join and renew while this device is awake with OpenHydra open.", backup));
    } else {
      rows.push(dotRow("off", "No members yet. This device makes itself reachable when you invite someone.", backup));
    }
    if (g.publish_problem) rows.push(dotRow("warn", g.publish_problem));
    if (g.backup_stale && !g.restoring) rows.push(dotRow("warn", "Your backup is out of date (the group's keys changed since): make a new one.", html`<button class="btn sm out" data-act="modal" data-arg="${"groupbackup|" + pk}">Back up…</button>`));
    const old = (g.needs_update || []).length;
    if (old) rows.push(dotRow("warn", `${plural(old, "member")} joined with an older OpenHydra and must update, then join again.`, S.groupTab === "members" ? "" : html`<button class="btn sm gh" data-act="set" data-arg="groupTab=members">Show</button>`));
  } else {
    rows.push(memberState(g));
    if (g.grant_note) rows.push(dotRow("info", html`The owner's answer: ${g.grant_note}.`));
    if (g.member_can_control) rows.push(dotRow("", `This device may change what the group's rigs share${g.control_credential_expires_at ? ", until " + day(g.control_credential_expires_at) : ""}.`));
  }
  return html`<div class="panel pad col tight">${rows}</div>`;
}

// ── one group: members ──
/** The member row a pending request shares a key with (an existing member asking again), if any. */
function existingMember(g, p) {
  const asked = (p.keys && p.keys.length ? p.keys : [p.member_public_key]).map((k) => String(k).toLowerCase());
  return (g.members || []).find((m) => (m.keys && m.keys.length ? m.keys : [m.member_public_key]).some((k) => asked.includes(String(k).toLowerCase())));
}
const AGAIN = "Already a member: asking to join again";
/** What the backend says about a request from a device already in the group (`existing`); an older backend: shared keys. */
function existingText(g, p) {
  if (p.existing === "guest") return "Already in the group as a guest. Approving renews its pass; it stays a guest.";
  if (p.existing === "member") return "Already in the group. Approving renews its pass.";
  if (p.existing === undefined && g && existingMember(g, p)) return AGAIN + ".";
  return "";
}
/** When the invite allows less than the device asks, in words ("" when it doesn't). */
function cappedNote(p) {
  const a = askedOf(p.role), inv = p.invite_allows;
  if (!inv || inv === "member") return "";
  if ((inv === "consume" && a.serve) || (inv === "provide" && a.use)) return `Their invite lets them ${allowsText(inv)} only.`;
  return "";
}
/** A note under a table in a panel: the "About this list" button, set off from the table as the old footnote was. */
const listNote = (m) => html`<div class="listnote">${m}</div>`;
/** The removed-devices line under the members table: the count in view, what happens next behind More. */
function removedRow(g, removed) {
  const m = more("groups.removed-line", "removed devices", `Other members stop accepting ${removed === 1 ? "it" : "them"} within minutes.`);
  return html`<div class="row sm sub" style="padding:9px 16px 0;border-top:1px solid var(--line)"><span class="grow">${plural(removed, "device")} removed. ${m.btn}</span>${(g.revoked_members || []).length ? html`<button class="lnk" data-act="toggle" data-arg="grpRemoved">${S.grpRemoved ? "Hide" : "Show"}</button>` : ""}</div><div class="sm sub" style="padding:0 16px 9px">${m.body}</div>`;
}
function membersTab(g) {
  const own = isOwner(g), pk = g.swarm_public_key;
  if (!own) {
    return html`<div class="panel"><div class="phd"><h3 class="grow">Members</h3></div>${joinEnded(g)
      ? empty("users", "Not in this group", joinEndedText(g), joinAgain("Join with a new invite"))
      : joinReopen(g) ? empty("link", "Open the invitation again", REOPEN_TEXT, joinAgain("Open the invitation again"))
      : g.joining
      ? empty("clock", "Waiting for the owner", html`${g.joining}. You are in as soon as the owner's device answers.${g.device_code ? html` Your device code is <b class="mono">${g.device_code}</b>: read it to the owner so they can check it is you.` : ""}`, html`<button class="btn sm out" data-act="groupTry" data-arg="${pk}">Try now</button>`)
      : empty("users", "You are a member here", "The owner sees the member list.", "You can use the group's models from your model menu.", "groups.member-empty")}</div>`;
  }
  const pending = g.pending || [], members = g.members || [], removed = removedCount(g), old = g.needs_update || [];
  const pend = pending.length ? html`<div class="panel" style="border-color:var(--warn)"><div class="phd"><h3 class="grow">Waiting for your approval</h3></div>${pending.map((p) => html`<div class="row" style="padding:10px 16px">${ava(p.label || "?", "n")}<div class="grow"><b style="font-weight:500">${p.label || "A device"}</b><div class="xs dim">Check this code matches what they see: <span class="mono">${p.device_code || p.fingerprint}</span></div><div class="xs dim">Asks ${asks(p.role)}${p.keys && p.keys.length > 1 ? " · one device" : ""} · asked ${ago(p.received_at)}</div>${existingText(g, p) ? html`<div class="xs">${existingText(g, p)}</div>` : ""}${cappedNote(p) ? html`<div class="xs" style="color:var(--warn)">${cappedNote(p)}</div>` : ""}</div><button class="btn sm gh" data-act="groupDeny" data-arg="${pk + ":" + p.member_public_key}">Deny</button><button class="btn sm pri" data-act="groupApprove" data-arg="${pk + ":" + p.member_public_key}">Approve…</button></div>`)}</div>` : "";
  const rows = members.map((m) => {
    const exp = Number(m.expires_at), left = exp - Date.now(), guest = m.renewable === false;
    const when = left <= 0
      ? html`<span style="color:var(--warn)">Expired ${day(exp)}</span><div class="xs dim">${guest ? "guest: not renewed" : "it can still renew for 7 days after that"}</div>`
      : left < SOON_MS
        ? html`<span style="color:var(--warn)">${day(exp)} · soon</span><div class="xs dim">${guest ? "guest: ends then" : "renews when their device is next online with yours"}</div>`
        : guest ? html`${day(exp)}<div class="xs dim">guest: ends then</div>` : day(exp);
    const lim = [(m.teams || []).length ? `Teams: ${m.teams.join(", ")}` : "", (m.models || []).length ? `Models: ${m.models.map(displayModelName).join(", ")}` : ""].filter(Boolean).join(" · ");
    // Renewed by hand: waiting for the device (its request stays recorded until it renews). A guest is never renewed.
    const askedRenew = !!m.renew_asked_at && !m.renew_allowed && !guest && g.auto_renew === false;
    const renew = m.renew_allowed ? html`<div class="xs dim">Renewal allowed: waiting for the device to ask</div>` : askedRenew ? html`<div class="xs" style="color:var(--warn)">Asked to renew on ${day(m.renew_asked_at)}</div>` : "";
    const arg = pk + ":" + m.member_public_key;
    // The name on its own line; what the device holds, its keys, its code and its limits on short lines under it.
    const sub = [holdsText(m.grant), m.keys && m.keys.length > 1 ? `${m.keys.length} keys, one device` : ""].filter(Boolean).join(" · ");
    return html`<tr><td><div class="row nw tight top">${ava(m.label || "?", "r n")}<div class="col tight memcell"><span class="memname"><b style="font-weight:500">${m.label || "Member"}</b>${guest ? html` ${pill("Guest", "warn")}` : ""}</span>${sub ? html`<span class="xs dim">${sub}</span>` : ""}<span class="xs dim mono">${m.device_code || m.fingerprint}</span>${lim ? html`<span class="xs dim">${lim}</span>` : ""}</div></div></td><td>${when}${renew}</td><td class="sub">${day(m.issued_at)}</td>
      <td class="act">${askedRenew ? html`<button class="btn sm out" data-act="groupRenew" data-arg="${arg}" title="Let this device's pass renew once">Renew…</button>` : ""}<button class="ib sm" data-act="pop" data-arg="${"membermenu|" + arg + "|230"}" title="More" aria-label="More for ${m.label || "this member"}">${ic("more", "sm")}</button><button class="btn sm gh bad" data-act="groupRevoke" data-arg="${arg}">Remove</button></td></tr>`;
  });
  // One Invite button: the page header's, or, while there are no members, the empty list's in its place.
  const list = html`<div class="panel"><div class="phd"><h3 class="grow">Members</h3><button class="btn sm out" data-act="groupAddOpen" data-arg="${pk}">Add from a request code</button></div>
    ${members.length ? html`<div class="tw memtab"><table><thead><tr><th>Member</th><th>Pass expires</th><th>Added</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>` : empty("users", "No members yet", "Invite someone with a link, or add them from a request code they send you.", html`<button class="btn sm pri" data-act="modal" data-arg="${"groupinvite|" + pk}">${ic("link")}Invite</button>`)}
    ${removed ? removedRow(g, removed) : ""}
    ${removed && S.grpRemoved ? html`<div class="col tight sm" style="padding:0 16px 10px">${(g.revoked_members || []).map((m) => html`<div class="row nw tight"><span class="grow">${m.label || "Member"} <span class="xs dim mono">${m.device_code || m.fingerprint}</span></span><span class="sub">${m.revoked_at ? "removed " + day(m.revoked_at) : "removed"}</span></div>`)}${moreNote("groups.removed-note", "A removed device stays refused for good. The person can join again from another device.", { label: "About removed devices", name: "removed devices" })}</div>` : ""}
    ${listNote(moreNote("groups.members-note", "A pass lasts 90 days and renews by itself while this device is awake with OpenHydra open. A guest's pass doesn't: it ends on its date. Several keys on one device count as one device: approved and removed together.", { name: "the Members list" }))}</div>`;
  const update = old.length ? html`<div class="panel"><div class="phd"><h3 class="grow">Need to update</h3></div>${old.map((o) => html`<div class="row" style="padding:10px 16px">${ava(o.label || "?", "n")}<div class="grow"><b style="font-weight:500">${o.label || "Member"}</b><div class="xs dim">Joined with an older OpenHydra, which private groups no longer accept. They update, then join again.</div></div><button class="btn sm out" data-act="modal" data-arg="${"groupinvite|" + pk}" title="Make an invitation link to send them">Invite again</button></div>`)}</div>` : "";
  return html`${pend}${list}${update}${tech(usagePanel(g))}`;
}

// ── one group: what this computer served to its members (fix plan J3; advanced details) ──
/** The sharing helper's metering of this group, by the class on each member's pass: [{ quota_class, requests, tokens }]. */
export function groupUsage(g) {
  const rows = snap?.transfers?.swarm_usage;
  return Array.isArray(rows) ? rows.filter((r) => r && same(r.swarm, g.swarm_public_key)) : [];
}
// The agent's two names of its own: a pass with no class, and the classes past the 256 rows it keeps.
const classLabel = (c) => (c === "default" ? "No class set" : c === "other" ? "Other classes" : c);
const n0 = (v) => Math.max(0, Math.round(Number(v) || 0)).toLocaleString();
function usagePanel(g) {
  const rows = groupUsage(g);
  const req = rows.reduce((a, r) => a + (Number(r.requests) || 0), 0), tok = rows.reduce((a, r) => a + (Number(r.tokens) || 0), 0);
  const body = rows.length
    ? html`<div class="tw"><table><thead><tr><th>Class of member</th><th class="n">Requests</th><th class="n">Tokens</th></tr></thead><tbody>${rows.map((r) => html`<tr><td>${r.quota_class === "default" || r.quota_class === "other" ? classLabel(r.quota_class) : html`<span class="mono">${r.quota_class}</span>`}</td><td class="n">${n0(r.requests)}</td><td class="n">${n0(r.tokens)}</td></tr>`)}<tr><td><b style="font-weight:500">All of this group</b></td><td class="n"><b style="font-weight:500">${n0(req)}</b></td><td class="n"><b style="font-weight:500">${n0(tok)}</b></td></tr></tbody></table></div>`
    : sharing().running
      ? empty("chart", "Nothing served to this group yet", "No member has used a model from this device since sharing last started.")
      : empty("chart", "Not counted while sharing is off", "Use by this group's members is counted while this device shares.");
  return html`<div class="panel"><div class="phd"><h3 class="grow">Use of this device's models</h3>${rows.length ? html`<span class="xs dim">${plural(req, "request")} · ${n0(tok)} tokens</span>` : ""}</div>${body}
    ${listNote(moreNote("groups.usage-note", "What this device served to the group's members since sharing last started, by the class on each member's pass. It is only counted: nothing is limited by it.", { name: "the use of this device's models" }))}</div>`;
}

// A member row's menu: its limits (not for a serving key, which isn't limited) and guest or member.
UI.pops.membermenu = (arg) => {
  const { m } = memberOf(arg);
  if (!m) return "";
  const guest = m.renewable === false;
  return html`${m.grant !== "provide" ? html`<button class="mi" data-act="groupLimitsOpen" data-arg="${arg}" title="Teams and models this device may use">${ic("sliders")}Limits…</button>` : ""}
    <button class="mi" data-act="groupGuest" data-arg="${arg}" title="A guest's pass ends on its date and doesn't renew">${ic("clock")}${guest ? "Make member again…" : "Make guest…"}</button>`;
};

// ── one group: models (the group's own list: the names it uses) ──
function modelsTab(g) {
  const own = isOwner(g), pk = g.swarm_public_key, list = g.catalogue || [], proposed = own ? g.proposed_models || [] : [];
  // This computer's own models get the "matches the published file" mark; other members' get nothing.
  const mine = list.map((e) => localOf(e.name)), wm = weightsMarks(mine.filter(Boolean));
  const rows = list.map((e, i) => html`<tr><td><div class="row nw tight">${mlogo(e.name, "sm")}${mname(e.name)}${mine[i] ? weightsMark(wm(mine[i][0], mine[i][1])) : ""}</div>${tech(e.canonical_id || e.digest ? html`<div class="xs dim mono">${e.canonical_id || ""}${e.canonical_id && e.digest ? " · " : ""}${e.digest ? shortId(e.digest) : ""}</div>` : "")}</td>
    <td class="act">${useButton(e.name, "Chat")}${own ? html`<button class="btn sm gh" data-act="groupCatRemove" data-arg="${pk + ":" + e.name}" title="Stop using this name in the group">Take off the list</button>` : ""}</td></tr>`);
  return html`<div class="panel"><div class="phd"><h3 class="grow">Models in this group</h3>${tech(html`<span class="xs dim">list version ${g.catalogue_version || 0}</span>`)}<button class="btn sm out" data-act="go" data-arg="share|shareTab=models">Share one of mine</button></div>
    ${list.length ? html`<div class="tw"><table><thead><tr><th>Model</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>` : (own ? empty("layers", "No models on the list yet", "Share a model with this group and it joins the list by itself.", "Models that members offer show up here to add.", "groups.models-empty") : empty("layers", "No models on the list yet", "The owner hasn't put a model on the group's list yet."))}
    ${proposed.map((n) => html`<div class="row sm" style="padding:9px 16px;border-top:1px solid var(--line)"><span class="grow">${mname(n)} <span class="sub">offered by a member, not on the group's list yet</span></span><button class="btn sm out" data-act="groupCatAdd" data-arg="${pk + ":" + n}">Add to the list</button><button class="btn sm gh" data-act="groupCatIgnore" data-arg="${pk + ":" + n}">Ignore</button></div>`)}
    ${listNote(moreNote("groups.models-note", "Members see every model on the group's list without adding cards, and a member allowed to serve can share one. Only names on the list are used; the owner keeps it, and models the owner's device shares join it by themselves.", { name: "the group's model list" }))}</div>
    ${note("", "lock", html`<b>Chats that use these models stay in the group.</b>`, "", "Best available never falls back to the public network for them.", "groups.models-stay")}`;
}

// ── one group: devices and rigs ──
/** The models this computer shares with the group (its Private models open to it), or null when the sharing choices aren't read yet. */
export function sharedHere(g) {
  const p = boot.policy; if (!p) return null;
  // Not a decision model: it isn't shared with anyone (18 Dec 2026). Not a model that appeared after
  // the sharing choices were read either: its reach isn't known until they are read again.
  const all = [...new Set(engines.flatMap((e) => (e.models || []).filter((m) => !isDecisionModel(m) && policyKnows(m, p))))];
  const shared = p.mode === "all" ? all : all.filter((m) => (p.models || []).includes(m));
  const pk = String(g.swarm_public_key).toLowerCase();
  return shared.filter((m) => {
    if (((p.scopes && p.scopes[m]) || p.default_scope || "global") !== "private") return false;
    const bound = ((p.swarms && p.swarms[m]) || []).map((k) => String(k).toLowerCase());
    // No list of groups on a model: open to every group this computer owns.
    return bound.length ? bound.includes(pk) : isOwner(g);
  });
}
function rigsTab(g) {
  const own = isOwner(g), pk = g.swarm_public_key, mine = sharedHere(g), on = sharing().running;
  const canServe = own || g.member_can_provide;
  const shares = !canServe ? html`<span class="sub">Uses the group's models; doesn't serve to it</span>`
    : mine === null ? html`<span class="sub">—</span>`
    : mine.length ? html`${mine.map((m, i) => html`${i ? ", " : ""}${mname(m)}`)}`
    : html`<span class="sub">Nothing yet</span>`;
  // "Sharing now" only when this computer's provider has announced something to the group (H2).
  const adv = Array.isArray(g.advertised) ? g.advertised : [];
  const off = (t) => html`<div class="row tight"><span class="dot off"></span>${t}</div>`;
  const state = !canServe ? off("Member")
    : adv.length ? html`<div class="col tight" style="gap:2px"><div class="row tight"><span class="dot"></span>Sharing now</div><span class="xs sub mname">${adv.map(displayModelName).join(", ")}</span></div>`
    : !on ? off("Not sharing: sharing is off on this device")
    : mine === null ? off("Not announced to the group right now")
    : !mine.length ? off("Not sharing: nothing is shared with this group")
    : off("Shared, but not announced to the group yet");
  const rig = g.member_can_control ? html`<tr><td><div class="row nw tight">${ic("server")}<b style="font-weight:500">The group's rigs</b></div></td><td class="sub">Change one from here</td><td><div class="row tight"><span class="dot"></span>${g.control_credential_expires_at ? "You may control them until " + day(g.control_credential_expires_at) : "You may control them"}</div></td><td class="act"><button class="btn sm out" data-act="modal" data-arg="${"rig|" + pk}">Control rig</button></td></tr>` : "";
  return html`<div class="panel"><div class="phd"><h3 class="grow">Devices and rigs</h3>${canServe ? html`<button class="btn sm out" data-act="go" data-arg="share|shareTab=models">Share one of mine</button>` : ""}</div><div class="tw"><table><thead><tr><th>Device</th><th>Shares with this group</th><th>Status</th><th></th></tr></thead><tbody>
    <tr><td><div class="row nw tight">${ic("home")}<b style="font-weight:500">${device().name}</b></div></td><td>${shares}</td><td>${state}</td><td class="act">This device</td></tr>${rig}</tbody></table></div>
    ${own ? listNote(moreNote("groups.rigs-note", "The other devices in this group are under Members. To change what this device shares from another of your devices, add that device from a request code with “Control rig”.", { name: "the Devices and rigs list" })) : g.member_can_control ? "" : listNote(moreNote("groups.rigs-note", "To change what a rig in this group shares from here, this device needs a pass to control it: under “Join a group”, ask for “Control rig”.", { name: "the Devices and rigs list" }))}</div>
    ${note("br", "server", html`<b>Use your rig from anywhere.</b>`, "", "A device at home with a big graphics card can serve this group. Your laptop reaches it through the network, and from here you can change what the rig shares.", "groups.rigs-anywhere")}`;
}

// ── one group: settings ──
function settingsTab(g) {
  const own = isOwner(g), pk = g.swarm_public_key;
  const ownerRows = own ? html`
    ${setrow("How long a member's pass lasts", "90 days. Passes renew by themselves while this device is on.", plannedInline(sel("grpTtl", [["30", "30 days"], ["90", "90 days"], ["365", "1 year"]], { cls: "auto", label: "How long a pass lasts" }), "Choosing the lifetime is planned: a pass lasts 90 days"))}
    ${setrow("Renew members' passes automatically", "When off, you renew each member's pass by hand from its row.", swAct(g.auto_renew !== false, "groupAutoRenew", pk, "Renew members' passes automatically"), "When off, a member's pass isn't renewed when it asks; you renew each device by hand from its row. Changing this clears any requests to renew that are waiting.")}
    ${setrow("New members may serve models", "Currently chosen for each invitation; this would set the starting choice.", plannedInline(sw("grpServe", "Members serve"), "A starting choice for new members is planned"))}
    ${setrow("Back up this group", "Its keys in one file, sealed with a passphrase you choose.", html`<button class="btn sm out" data-act="modal" data-arg="${"groupbackup|" + pk}">Back up…</button>`, "Without a backup, losing this device ends the group. Back up again after you remove someone.", html`<div>${g.backup_stale ? html`<b style="color:var(--warn)">Your backup is out of date: make a new one.</b>` : g.backed_up_at ? `Last backed up ${day(g.backed_up_at)}.` : "Not backed up yet."}</div>`)}
    ${setrow("Replace the group's keys", "If a device that held them may have been copied.", html`<span class="row tight nw"><button class="btn sm out" data-act="groupNewSecret" data-arg="${pk}" title="Members get the new secret when they next renew">New secret…</button><button class="btn sm out" data-act="groupNewRoot" data-arg="${pk}" title="Members follow the signed handover. Older backups can't restore the group afterwards.">New root key…</button></span>`, "Members pick up the change by themselves.")}
    ${setrow("New locator key", "Seals where this app says it is under a new key.", html`<button class="btn sm out" data-act="groupNewLocator" data-arg="${pk}">New locator key…</button>`, "Invitation links made before stop finding it (their addresses still work); members get the new key on their own.")}` : "";
  const draft = S.grpName[pk] ?? g.label ?? "", newName = String(draft).trim();
  const rename = html`<span class="row tight nw"><input class="inp w-m" id="grp-name" data-bind="${"grpName." + pk}" data-filter data-enter="groupRename" maxlength="64" value="${draft}" placeholder="Group name" aria-label="Group name" autocomplete="off" spellcheck="false"><button class="btn sm out" data-act="groupRename" ${dis(S.grpBusy || !newName || newName === (g.label || ""))}>Rename</button></span>`;
  return html`<div class="panel pad">${setrow("Group name", "This device's own name for the group, up to 64 characters.", rename, "Other members keep the name they have.")}
    ${setrow("Group code", "A short fingerprint of the group key. Members can check it matches.", html`<span><span class="mono">${g.fingerprint}</span> ${copyIc(g.fingerprint)}</span>`)}
    ${setrow("Group key", "The group's public key.", html`<span><span class="mono">${shortId(pk)}</span> ${copyIc(pk)}</span>`, html`Send it to someone who joins with a request code: with it, you see their device as one row with one code to check.${tech(html` In the command line it is the <span class="mono">swarm</span> key.`)}`)}
    ${ownerRows}
    ${setrow(own ? "Delete this group" : "Leave this group", own ? "Destroys the group key on this device. Nobody can be added or renewed, and this device serves the group nothing." : "You lose access to its models. The owner can invite you again.", html`<button class="btn sm gh bad" data-act="groupDelete" data-arg="${pk}">${own ? "Delete group…" : "Leave group…"}</button>`, own ? "Passes already issued keep working between other members until they expire." : "")}</div>`;
}

// ── organisation mode (planned: the design, with example values) ──
const ORG_WHY = "Organisation mode (company sign-in, approved models, allowances) isn't built yet. The values shown are examples.";
function orgTab() {
  return html`${plannedScreen(html`${note("info", "build", html`<b>Managed by your organisation.</b> Acme Labs set this app up through device management. Approved models only; the public network is switched off on this device.`)}
    <div class="g2"><div class="panel pad col"><h3>Your sign-in</h3><div class="row nw">${ava("Asha Rao", "r")}<div class="grow"><b style="font-weight:500">asha@acme.example</b><div class="sm sub">Signed in with the company's identity provider. Your pass renews by itself.</div></div><button class="btn sm out">Sign out</button></div></div>
    <div class="panel pad col"><h3>What your organisation set</h3><dl class="kv sm"><dt>Models</dt><dd>2 approved</dd><dt>Public network</dt><dd>Off</dd><dt>Your monthly allowance</dt><dd><div class="row nw tight"><div class="prog grow"><i style="width:38%"></i></div><span class="num">380k of 1M tokens</span></div></dd><dt>Chat text in audit</dt><dd>Not recorded</dd><dt>This laptop as a provider</dt><dd>Idle and plugged in only; you can opt out</dd></dl></div></div>`, ORG_WHY)}
    <div class="panel pad row">${ic("build", "lg")}<div class="grow"><b>Admin console</b> ${plannedTag()}<div class="sm sub">${moreLine("groups.org.console", "For administrators: fleet, models, policy, people, usage and audit.", "It is a web page, not part of this app.", "the admin console")}</div></div><button class="btn sm out" data-act="modal" data-arg="admin">Preview it</button></div>`;
}

function groupDetail(g) {
  // Organisation is planned as a whole: a build without Planned parts has no such tab, and shows Members in its place.
  if (hidePlanned() && S.groupTab === "org") S.groupTab = "members";
  const own = isOwner(g), pk = g.swarm_public_key, t = S.groupTab;
  const tb = [["members", "Members"], ["models", "Models"], ["rigs", "Devices and rigs"], ...(hidePlanned() ? [] : [["org", "Organisation", plannedTag()]]), ["settings", "Settings"]];
  const about = own ? `You created this group on ${day(g.created_at)}.`
    : g.joining ? "You have asked to join this group."
    : g.credential_expires_at ? `Your place lasts until ${day(g.credential_expires_at)}.`
    : g.control_credential_expires_at ? `You may control this group's rigs until ${day(g.control_credential_expires_at)}.`
    : "You hold no pass for this group.";
  const tab = t === "members" ? membersTab(g) : t === "models" ? modelsTab(g) : t === "rigs" ? rigsTab(g) : t === "org" ? orgTab() : settingsTab(g);
  return html`<div class="pg"><div class="ph"><div><div class="crumb"><button data-act="set" data-arg="groupId=null">Private groups</button>${ic("right", "sm")}<span>${nameOf(g)}</span></div><div class="row"><h2>${nameOf(g)}</h2>${pill(own ? "Owner" : "Member", own ? "br" : "")}${!own && g.stranded ? pill("Join again", "warn") : ""}</div><p class="sm">${about} ${tech(html`<span class="mono">swarm ${g.fingerprint}</span>`)}</p></div><span class="grow"></span>${own && !(t === "members" && !(g.members || []).length) ? html`<button class="btn pri sm" data-act="modal" data-arg="${"groupinvite|" + pk}">${ic("link")}Invite</button>` : ""}</div>
    ${tabs("groupTab", tb)}${skewNote()}${t === "org" ? "" : statusLine(g)}${tab}</div>`;
}

UI.screens.groups = () => { touch(); const g = G(S.groupId); return g ? groupDetail(g) : groupList(); };
UI.badges.groups = () => groups.length;
// For the suggestions (nudges.js): how many private groups this computer is in; null until read.
UI.facts.groups = () => (loaded && !loadError ? groups.length : null);
// The sidebar's Private groups row expands to the groups this computer has; each opens its page.
UI.sideTabs.groups = { list: () => groups.map((g) => [g.swarm_public_key, nameOf(g)]), act: "sideGroup", cur: (pk) => S.screen === "groups" && S.groupId === pk };
UI.boot.push(() => refresh());
UI.cmd.push(["users", "Create a private group…", "modal", "groupcreate"], ["link", "Join a private group…", "modal", "groupjoin"]);
// Passphrases are kept only while their dialog is open.
UI.after.push(() => { if (!S.modal && (S.gb.p1 || S.gb.p2 || S.gr.pass)) { S.gb.p1 = S.gb.p2 = ""; S.gr.pass = ""; } });

// ── dialogs ──
UI.modals.groupcreate = () => ({
  t: "Create a private group",
  b: html`${fld("Group name", html`<input class="inp" id="gc-name" data-bind="gc.name" data-enter="groupCreate" data-autofocus maxlength="64" value="${S.gc.name || ""}" placeholder="For example: Home rig" aria-label="Group name" autocomplete="off" spellcheck="false">`, "Members see this name. Up to 64 characters.")}${moreP("groups.create.about", "A key for the group is made on this device and never leaves it.", html`You are the owner: only you can add or remove members.${tech(html` In the command line this is <span class="mono">swarm create</span>.`)}`, { cls: "sm sub", name: "the group's key" })}`,
  f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="groupCreate" ${dis(S.gc.busy)}>Create</button>`,
});


// The invitation dialog asks this app to make itself reachable (a relay slot) and watches for it.
let watching = "", readyAt = 0;
let pasteTimer = 0;   // the request box is read once typing pauses
function watchInvite(pk) {
  if (watching === pk || (S.gi.ready && Date.now() - readyAt < 30000)) return;
  watching = pk;
  (async () => {
    await null;
    while (S.modal && S.modal.name === "groupinvite" && same(S.modal.arg, pk)) {
      let ok = false;
      try { ok = !!(await call("swarm_invite_ready", { swarmPublicKey: pk })); } catch { ok = false; }
      if (ok) { readyAt = Date.now(); try { S.gi.how = (await call("swarm_reach"))?.how || null; } catch { S.gi.how = null; } }
      if (S.gi.pk === pk && S.gi.ready !== ok) { S.gi.ready = ok; render(); }
      if (ok) break;
      await new Promise((r) => setTimeout(r, 2000));
    }
    if (watching === pk) watching = "";
  })();
}
const inviteKey = (d) => [d.grant, d.ttl, d.auto ? 1 : 0, d.lan ? 1 : 0].join("|");
UI.modals.groupinvite = (id) => {
  const g = G(id) || G(S.groupId);
  if (!g || !isOwner(g)) return gone("Invite to a private group");
  const pk = g.swarm_public_key;
  if (S.gi.pk !== pk) S.gi = freshInvite(pk);
  const d = S.gi;
  watchInvite(pk);
  const fresh = d.link && d.madeFor === inviteKey(d);
  const reachLine = d.ready ? html`<span class="dot"></span><span class="grow">${reachWords(d.how)}</span>`
    : d.ready === null ? html`<span class="spin"></span><span class="grow">Checking whether others can reach this device…</span>`
    : d.lan ? html`<span class="dot warn"></span><span class="grow">Not reachable from outside yet: a link made now works only for someone on this network.</span>`
    : html`<span class="spin"></span><span class="grow">Not reachable from outside yet: getting a relay slot (a few seconds)…</span>`;
  const steps = [["You send the link", "Now"], ["They paste it under “Join a group” and choose a device name", "Their app makes a request"], d.auto ? ["The first device is let in without asking you", "Any device after it waits for your approval"] : ["You approve, checking a short code", "Under Members, “Waiting for your approval”"], ["Their app receives a pass", "It works for 90 days and renews by itself"]];
  return {
    t: html`Invite to ${nameOf(g)}`, label: "Invite to a private group", w: "wide",
    b: html`<div class="row top wide" style="flex-wrap:nowrap"><div class="col grow">${moreP("groups.invite.about", "Send this link.", "The person pastes it under “Join a group”, you see their request here, and you approve it. Nothing is shared until you approve. It works while this device is awake with OpenHydra open.", { cls: "sub", name: "how an invitation works" })}
      <div class="g2">${fld("They may", sel("gi.grant", [["serve", "Use and serve models"], ["use", "Use models only"]], { label: "They may" }), "Control of a rig is granted from a request code.")}${fld("The invitation works for", sel("gi.ttl", [["1", "1 day"], ["7", "7 days"]], { label: "The invitation works for" }))}</div>
      ${chk("gi.auto", "Approve by itself, for one device")}${d.auto ? html`<p class="xs dim" style="margin:0">It lets in one device without asking you: the first one to use it. Any device that uses it after that waits for your approval. Only send it somewhere private.</p>` : moreP("groups.invite.by-hand-limits", "A link you approve by hand works for up to 10 people.", "Up to 8 requests wait at once; one you don't answer lapses after 7 days.", { cls: "xs dim", name: "a link you approve by hand" })}
      ${chk("gi.lan", "Also name this network's local addresses (for someone on the same Wi-Fi)")}
      <div class="row sm nw" style="gap:10px" role="status">${reachLine}</div>
      ${fresh ? html`<div class="row nw"><code class="code one grow">${d.link}</code><button class="btn pri sm" data-act="copy" data-arg="${d.link}">${ic("copy")}Copy link</button></div><p class="xs dim" style="margin:0">Anyone holding it can ask to join${d.auto ? "; the first one is let in at once, and anyone after waits for you" : ""}.</p>` : html`<div class="row"><button class="btn pri sm" data-act="groupInviteMake" data-arg="${pk}" ${dis(d.busy || !(d.ready || d.lan))}>${ic("link")}${d.link ? "Make a new link" : "Make the link"}</button>${d.link ? html`<span class="xs dim">The choices changed since the last link was made.</span>` : ""}</div>`}
      <div class="tl sm" style="margin-top:4px">${steps.map((r) => html`<div class="ti"><span class="td"></span><div><b style="font-weight:500">${r[0]}</b><div class="sub">${r[1]}</div></div></div>`)}</div></div></div>
      ${moreP("groups.invite.by-hand", html`<b style="font-weight:500">No link? Do it by hand with codes.</b>`, "They choose “Join a group” and send you their request code. You paste it under “Add from a request code” and send back the pass it gives you.", { cls: "sm sub", name: "adding someone by hand" })}`,
    f: html`<span class="grow"></span>${closeBtn("Done")}`,
  };
};

UI.modals.groupadd = (id) => {
  const g = G(id) || G(S.groupId);
  if (!g || !isOwner(g)) return gone("Add a member");
  const pk = g.swarm_public_key;
  if (S.ga.pk !== pk) S.ga = freshAdd(pk);
  const a = S.ga, done = a.stage === "done", p = a.preview, ready = !!p && (a.stage === "ok" || a.stage === "issuing");
  const box = done ? "" : html`${fld("Their request code", html`<textarea class="ta mono" id="ga-req" data-bind="ga.req" data-input="groupAddPasted" rows="3" placeholder="openhydra:enroll-bundle:…" aria-label="Their request code" spellcheck="false" ${a.stage === "err" ? html`aria-invalid="true"` : ""}>${a.req || ""}</textarea>`, "Paste the code they sent you.")}
    ${a.stage === "checking" ? html`<div class="row sm sub"><span class="spin"></span>Reading the code…</div>` : ""}
    ${a.stage === "err" ? html`<div role="alert">${note("bad", "warn", html`<b>That request code can't be used.</b> ${a.err}`)}</div>` : ""}`;
  let holds = "";
  if (ready) {
    const known = p.bundled ? p.roles.filter((r) => ROLE_WORDS[r]) : [];
    // A bundle always carries one code over all its keys; a bare code, its key's fingerprint.
    const check = p.bundled
      ? html`<div class="col tight"><span class="sm sub">Their device code</span><b class="mono" style="font-size:16px">${p.code}</b><span class="sm">Only approve if it matches what they read to you.</span>${!p.one_device && p.keys.length > 1 ? html`<span class="xs dim">They didn't name this group's key when they made the code, so each key will be its own row under Members.</span>` : ""}</div>`
      : html`<div class="col tight"><span class="sm">Check the key's fingerprint with them, in person or by voice:</span>${p.keys.map((k) => html`<b class="mono">${k.fingerprint}</b>`)}<span class="sm">Only approve if it matches what they read to you.</span></div>`;
    const choice = a.choices.length > 1 ? fld("What to grant", segAct("ga.grant", a.grant, "groupAddGrant", a.choices.map((c) => [c, GRANT_WORDS[c]])), p.bundled ? "Only what their code allows is offered." : "A single code doesn't say which key it is: choose what they asked for.") : html`<span class="sm">They will be able to: <b style="font-weight:500">${GRANT_WORDS[a.grant]}</b>.</span>`;
    const names = (g.catalogue || []).map((e) => e.name);
    const limits = a.lim ? html`<div class="col tight">${fld("Teams", inp("ga.teams", "For example: research, design", { id: "ga-teams" }))}${fld("Models", inp("ga.models", "Leave empty for every model", { id: "ga-models" }), "Comma-separated. Empty: no limit.")}${names.length ? html`<div class="row tight sm"><span class="sub">The group's models:</span>${names.map((n) => html`<button class="chip" data-act="gaAddModel" data-arg="${n}">${displayModelName(n)}</button>`)}</div>` : ""}</div>` : "";
    holds = a.other
      ? note("bad", "warn", html`<b>This request code is for another group, not “${nameOf(g)}”.</b> Open that group to add them, or ask them for a new code made with this group's key.`)
      : html`<div class="panel pad col tight"><div class="row tight">${pill(html`${ic("check", "sm")}Signed`, "ok")}<b style="font-weight:500">${p.label || "A device"}</b></div>
        ${!known.length ? html`<span class="sm">A single code: it doesn't say what they asked for.</span>`
          : p.one_device ? html`<span class="sm">Asks to ${andList(known.map((r) => ROLE_WORDS[r]))}.</span>`
          : html`<span class="sm">They say it is for: ${known.map((r) => ROLE_CLAIM[r]).join(", ")}. Nothing in the code proves that, so check with them.</span>`}
        ${existingText(null, p) ? html`<span class="sm"><b style="font-weight:500">${existingText(null, p)}</b></span>` : ""}
        ${check}${choice}
        <button class="lnk" data-act="toggle" data-arg="ga.lim" aria-expanded="${a.lim ? "true" : "false"}">${ic(a.lim ? "chev" : "right", "sm")}Limit what they can use</button>${limits}
        ${fld("Name for this member", inp("ga.label", "For example: Work laptop", { id: "ga-label" }))}</div>`;
  }
  const out = done && a.out ? html`${note("ok", "check", html`<b>Approved.</b> ${a.label || "They"} can now: ${GRANT_WORDS[a.granted] || a.granted}.${a.preview && a.preview.bundled && !a.preview.one_device ? ` Their ${a.preview.keys.length > 1 ? "rows" : "row"} under Members will show ${a.preview.keys.length > 1 ? "each key's own fingerprint" : "the key's own fingerprint"}, not the code you just checked.` : ""}`)}${fld("Their pass code: send this back to them", code(a.out, false, true))}${moreP("groups.add.pass-how", "They paste it under “Join a group” › “Paste the pass the owner sent back”.", "It works for 90 days and renews by itself. It is useless to anyone else.", { cls: "sm sub", name: "their pass code" })}` : "";
  return {
    t: html`Add a member to ${nameOf(g)}`, label: "Add a member",
    b: html`${box}${holds}${out}`,
    f: html`<button class="btn sm gh" data-act="close">${done ? "Done" : "Cancel"}</button><span class="grow"></span>${done ? html`<button class="btn sm out" data-act="groupAddAgain" data-arg="${pk}">Add another</button>` : html`<button class="btn sm pri" data-act="groupIssue" data-arg="${pk}" ${dis(!ready || a.other || a.stage === "issuing")}>Approve…</button>`}`,
  };
};

// Approving a request that came in with an invitation (H4, H6, H7, H18): the code to check, what the
// device will be able to do, and limits; the system dialog follows when Approve is pressed.
const pendingOf = (key) => { const [pk, member] = splitArg(key), g = G(pk); return { g, p: g && (g.pending || []).find((x) => same(x.member_public_key, member)) }; };
UI.modals.groupapprove = (key) => {
  const { g, p } = pendingOf(key);
  if (!g || !p) return gone("Approve a device");
  if (S.gp.key !== key) S.gp = freshApprove(key);
  const d = S.gp, grants = p.grants ?? "member", pk = g.swarm_public_key;
  const chosen = grants === "member" && d.grant === "consume" ? "consume" : grants;
  const cap = cappedNote(p);
  const names = (g.catalogue || []).map((e) => e.name);
  const codeBox = html`<div class="panel pad col tight"><span class="sm sub">Their device code</span><b class="mono" style="font-size:17px">${p.device_code || p.fingerprint}</b><span class="sm">Only approve if it matches what they read to you.</span></div>`;
  if (!grants) {
    return {
      t: "Approve a device", label: "Approve a device",
      b: html`<p><b>${p.label || "A device"}</b> asks to ${mayText(askedGrant(p.role))} “${nameOf(g)}”.</p>${note("bad", "warn", html`<b>This device can't be approved.</b> Its invite lets it ${allowsText(p.invite_allows)} only, and that isn't what it asks for. Deny the request, and send them a new invitation if they should get in.`)}`,
      f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm out bad" data-act="groupApproveDeny" data-arg="${key}">Deny</button>`,
    };
  }
  const limits = d.lim ? html`<div class="col tight">${fld("Teams", inp("gp.teams", "For example: research, design", { id: "gp-teams" }))}${fld("Models", inp("gp.models", "Leave empty for every model", { id: "gp-models" }), "Comma-separated. Empty: no limit. Limits apply to using the group's models, not to serving.")}${names.length ? html`<div class="row tight sm"><span class="sub">The group's models:</span>${names.map((n) => html`<button class="chip" data-act="gpAddModel" data-arg="${n}">${displayModelName(n)}</button>`)}</div>` : ""}</div>` : "";
  return {
    t: "Approve a device", label: "Approve a device",
    b: html`<p><b>${p.label || "A device"}</b> asks to ${mayText(askedGrant(p.role))} “${nameOf(g)}”.${existingText(g, p) ? html` <b style="font-weight:500">${existingText(g, p)}</b>` : ""}</p>${codeBox}
      ${grants === "member" ? fld("They may", segAct("gp.grant", chosen, "gpGrant", [["member", "Use and serve"], ["consume", "Use only"]])) : ""}
      <p>If you approve, it will be able to ${mayText(chosen)} “${nameOf(g)}”. The pass lasts 90 days and renews by itself.${cap ? html` <b style="font-weight:500">${cap}</b>` : ""}</p>
      <button class="lnk" data-act="toggle" data-arg="gp.lim" aria-expanded="${d.lim ? "true" : "false"}">${ic(d.lim ? "chev" : "right", "sm")}Limit what they can use</button>${limits}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm gh" data-act="groupApproveDeny" data-arg="${key}">Deny</button><button class="btn sm pri" data-act="groupApproveGo" data-arg="${key}" ${dis(d.busy)}>Approve…</button>`,
  };
};

// A member's limits (H18): teams and models, from its next pass.
const memberOf = (key) => { const [pk, member] = splitArg(key), g = G(pk); return { g, m: g && (g.members || []).find((x) => same(x.member_public_key, member)) }; };
UI.modals.grouplimits = (key) => {
  const { g, m } = memberOf(key);
  if (!g || !m) return gone("Limits");
  if (S.gl.key !== key) S.gl = freshLimits(key, m);
  const names = (g.catalogue || []).map((e) => e.name);
  return {
    t: html`Limits for ${m.label || "this member"}`, label: "Limits",
    b: html`<p class="sub">What this device may use in “${nameOf(g)}”. Leave a box empty for no limit.</p>
      ${fld("Teams", inp("gl.teams", "For example: research, design", { id: "gl-teams" }), "Comma-separated.")}
      ${fld("Models", inp("gl.models", "Leave empty for every model", { id: "gl-models" }), "Comma-separated.")}
      ${names.length ? html`<div class="row tight sm"><span class="sub">The group's models:</span>${names.map((n) => html`<button class="chip" data-act="glAddModel" data-arg="${n}">${displayModelName(n)}</button>`)}</div>` : ""}
      ${note("info", "clock", "Applies from their next pass renewal.")}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="groupLimitsSave" data-arg="${key}" ${dis(S.gl.busy)}>Save limits</button>`,
  };
};

const joinLabel = () => String(S.gj.label ?? device().name ?? "").trim();
/** Why an invitation link can't be used, in words ("" or nothing: it isn't a link at all). */
function inviteProblem(e) {
  const t = String(e?.message || e || "");
  if (/expired/i.test(t)) return "This invitation has expired. Ask the group's owner for a new link.";
  if (/needs update|schema/i.test(t)) return "This invitation needs a newer version of OpenHydra. Update the app, then try the link again.";
  if (/signature|untrusted|not trusted/i.test(t)) return "This invitation link has been changed or damaged, so it can't be trusted. Ask the group's owner to send it again.";
  if (!t || /not an openhydra:invite|cbor|base64|malformed|too large|crypto error/i.test(t)) return "That isn't an invitation link. A link starts with openhydra:invite: and is quite long: copy the whole of it from the owner's message and paste it here.";
  return `This invitation can't be used: ${t}`;
}
UI.modals.groupjoin = () => {
  const j = S.gj;
  let b;
  if (j.step === 1) {
    const grantMore = more("groups.join.grant-help", "these choices", "Control rig lets this device change what the owner's rigs share.");
    const keyMore = more("groups.join.key-help", "the group's key", "With the group's key, the owner sees this device as one device; without it, one line for each key it uses.");
    const asked = j.asked ? html`<b>Asked to join ${j.asked.name}.</b> ${j.asked.auto ? "This link lets the first device in directly. If another device used it first, this one waits for the owner to approve." : "Waiting for the owner to approve. The group's page shows when you are in."}${j.asked.code ? html`<br>Your device code: <b class="mono">${j.asked.code}</b>. Read this code to the owner so they can check it is you.` : ""}` : "";
    b = html`${j.already ? note("info", "info", html`<b>You are already in this group${j.already.name ? html` (“${j.already.name}”)` : ""}.</b> Nothing more to do with this link.`, j.already.pk ? html`<button class="btn sm out" data-act="groupShow" data-arg="${j.already.pk}">Open the group</button>` : "") : ""}${j.asked ? note("ok", "check", asked, j.asked.pk ? html`<button class="btn sm out" data-act="groupShow" data-arg="${j.asked.pk}">Open the group</button>` : "") : ""}
      ${fld("A name for this device", html`<input class="inp" id="gj-label" data-bind="gj.label" maxlength="128" value="${j.label ?? device().name}" placeholder="For example: Work laptop" aria-label="A name for this device" autocomplete="off" spellcheck="false">`, "The owner sees it.")}
      ${fld("Have an invitation link? Paste it here", html`<textarea class="ta mono" id="gj-invite" data-bind="gj.invite" rows="2" placeholder="openhydra:invite:…" aria-label="Invitation link" spellcheck="false" data-autofocus ${j.inviteErr ? html`aria-invalid="true"` : ""}>${j.invite || ""}</textarea>`, "Your app asks the owner's, and you are in once they approve.")}
      ${j.inviteErr ? html`<div role="alert">${note("bad", "warn", j.inviteErr)}</div>` : ""}
      <div class="row"><button class="btn sm pri" data-act="groupJoinInvite" ${dis(j.busy)}>Join with the invitation</button></div>
      <hr class="hr">
      <p class="sub">No invitation? Make a request and send it to the group's owner.</p>
      ${fld("What you want", seg("gj.grant", JOIN_GRANTS), html`Use and serve lets this device share its models with the group too. ${grantMore.btn}`)}${grantMore.body}
      ${fld("The group's key, if the owner gave it to you", html`<input class="inp mono" id="gj-pin" data-bind="gj.pin" value="${j.pin || ""}" placeholder="64 letters and digits" aria-label="The group's key" autocomplete="off" spellcheck="false" ${j.pinErr ? html`aria-invalid="true"` : ""}>`, html`There is a code to read out to the owner either way. ${keyMore.btn}`)}${keyMore.body}
      ${j.pinErr ? html`<div role="alert">${note("bad", "warn", j.pinErr)}</div>` : ""}
      ${j.reqErr ? html`<div role="alert">${note("bad", "warn", j.reqErr)}</div>` : ""}
      <p class="sm sub">Already sent a request? <button class="lnk" data-act="set" data-arg="gj.step=2">Paste the pass the owner sent back</button></p>`;
  } else if (j.step === 2) {
    b = html`${j.bundle ? fld("Your request code: send this to the owner", code(j.bundle, false, true)) : ""}
      ${j.code ? html`<p class="sm">Your device code: <b class="mono">${j.code}</b>. Read this code to the owner so they can check it is you.</p>` : ""}
      ${fld("Paste the pass the owner sends back", html`<textarea class="ta mono" id="gj-cred" data-bind="gj.cred" data-filter rows="3" placeholder="openhydra:credential-bundle:…" aria-label="The pass" spellcheck="false">${j.cred || ""}</textarea>`, "The pass code they send back: one code.")}
      ${j.err ? note("bad", "warn", html`<b>That pass can't be used.</b> ${j.err}`) : ""}`;
  } else {
    const cards = (j.preview && j.preview.cards) || [];
    b = html`${cards.map((c) => html`<div class="panel pad col tight"><div class="row tight">${pill(html`${ic("check", "sm")}Signature valid`, "ok")}${pill(c.may, "")}</div><dl class="kv sm"><dt>Group</dt><dd><b>${c.name}</b> <span class="mono dim">${c.fp}</span></dd><dt>Expires</dt><dd>${day(c.expires)}</dd></dl></div>`)}
      <p class="sm sub">Check the group's code with the owner if you can. The pass renews by itself.</p>`;
  }
  const next = j.step === 1 ? html`<button class="btn sm pri" data-act="groupJoinRequest" ${dis(j.busy)}>Make my request</button>`
    : j.step === 2 ? html`<button class="btn sm pri" data-act="groupJoinCheck" ${dis(j.busy)}>Check the pass</button>`
    : html`<button class="btn sm pri" data-act="groupJoin" ${dis(j.busy)}>Add group</button>`;
  return {
    t: "Join a private group", steps: [j.step, 3], b,
    f: html`<button class="btn sm gh" data-act="close">${j.asked && j.step === 1 ? "Done" : "Cancel"}</button><span class="grow"></span>${j.step > 1 ? html`<button class="btn sm out" data-act="inc" data-arg="gj.step:-1:1:3">Back</button>` : ""}${next}`,
  };
};

UI.modals.groupbackup = (id) => {
  const g = G(id) || G(S.groupId);
  if (!g || !isOwner(g)) return gone("Back up a private group");
  return {
    t: html`Back up “${nameOf(g)}”`, label: "Back up a private group",
    b: html`<p class="sub">The backup holds this group's keys, sealed with a passphrase. Anyone with both can run your group, so keep them apart. <b>A lost passphrase can't be recovered.</b></p>${fld("Passphrase", inp("gb.p1", "12 characters or more; a few unrelated words", { type: "password", id: "gb-p1", autofocus: true, label: "Passphrase" }))}${fld("The passphrase again", inp("gb.p2", "", { type: "password", id: "gb-p2", enter: "groupBackupEnter", label: "The passphrase again" }))}${moreP("groups.backup.more", "Invitations you have sent aren't kept in a backup.", "Make a new backup after you remove someone or replace the keys: the app tells you when yours is out of date.", { cls: "sm sub", name: "what a backup keeps" })}`,
    f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="groupBackupSave" data-arg="${g.swarm_public_key}" ${dis(S.gb.busy)}>Save backup…</button>`,
  };
};

UI.modals.grouprestore = () => ({
  t: "Restore a group from a backup",
  b: html`<p class="sub">Is this a new device, with the old one still yours, or is the old one lost?</p><div role="radiogroup" class="col">${opt("grMachine", "new", "A new device", "The old one is still mine")}${opt("grMachine", "lost", "The old device is lost or stolen", "Cut it off: its keys are removed and the group's root key replaced")}</div>${fld("The backup's passphrase", inp("gr.pass", "", { type: "password", id: "gr-pass", enter: "groupRestoreGo", label: "The backup's passphrase" }))}${note("", "info", html`<b>It signs nothing until it has caught up.</b>`, "", "The group is read from two of the network's servers, and from members who are online, so nothing newer is undone. That takes a minute or two.", "groups.restore.catch-up")}`,
  f: html`<button class="btn sm gh" data-act="close">Cancel</button><span class="grow"></span><button class="btn sm pri" data-act="groupRestoreGo" ${dis(S.gr.busy)}>Choose the backup file…</button>`,
});

const rigKey = (r, pk) => [pk, (r.provider || "").trim(), (r.model || "").trim(), r.scope].join("|");
UI.modals.rig = (id) => {
  const g = G(id) || G(S.groupId) || groups.find((x) => x.member_can_control);
  if (!g) return gone("Change what the rig shares");
  const r = S.rig, pk = g.swarm_public_key;
  if (!g.member_can_control) {
    return { t: "Change what the rig shares", b: note("", "info", html`<b>This device holds no pass to control a rig in “${nameOf(g)}”.</b> Under “Join a group”, ask for “Control rig” and send the request to the rig's owner.`), f: html`<span class="grow"></span>${closeBtn()}` };
  }
  const res = r.sent === rigKey(r, pk) ? S.rigResult : "";
  const result = res === "busy" ? html`<div class="row sm sub"><span class="spin"></span>${r.scope === "global" ? "Confirm in the dialog; then this reaches the rig and sends the change…" : "Reaching the rig and sending…"}</div>`
    : res === "ok" ? note("ok", "check", html`<b>Applied.</b> ${r.msg || "The rig now shares it as chosen."}`)
    : res === "bad" ? note("bad", "warn", html`<b>Refused.</b> ${r.msg} <span class="sub">If the rig doesn't allow publishing from other devices, its owner turns that on at the rig, in Share models.</span>`)
    : "";
  return {
    t: "Change what the rig shares",
    b: html`${moreP("groups.rig.about", html`Send a change to a rig in <b>${nameOf(g)}</b> from here.`, "It applies there within seconds. The rig checks this device's pass first.", { cls: "sub", name: "changing a rig" })}
      ${fld("The rig's peer ID", inp("rig.provider", "12D3KooW…", { cls: "mono", id: "rig-provider", autofocus: true }), "Copy it from OpenHydra on the rig.")}
      ${fld("Model on the rig", inp("rig.model", "For example: llama3.1:8b", { id: "rig-model", enter: "rigEnter" }))}
      <div role="radiogroup" class="col">${opt("rig.scope", "private", "Private", "Members of this group only")}${opt("rig.scope", "global", "Everyone", "Listed on the public network. The rig must allow remote publishing.")}${opt("rig.scope", "device", "The rig only", "Only chats on the rig itself")}</div>${result}`,
    f: html`<button class="btn sm gh" data-act="close">Close</button><span class="grow"></span><button class="btn sm pri" data-act="rigSend" data-arg="${pk}" ${dis(res === "busy")}>Send to rig</button>`,
  };
};

// The admin console is a planned web page: a preview with example values.
const ADMIN = {
  fleet: [["gpu-a1", "Engineering", "qwen3-coder:30b", 62, "Serving"], ["gpu-a2", "Engineering", "mistral-small:24b", 18, "Serving"], ["ws-design-04", "Workstations", "qwen3:8b", 0, "Idle, plugged in"], ["gpu-b1", "Batch", "llama3.3:70b", 91, "Draining"]],
  models: [["qwen3-coder:30b", "Approved", "Engineering", "Internal code"], ["mistral-small:24b", "Approved", "All", "General"], ["llama3.3:70b", "Pending review", "Batch", "—"], ["dolphin-mistral:7b-abliterated", "Blocked", "—", "—"]],
  people: [["Asha Rao", "Platform", 2, "380k"], ["Asha Menon", "Design", 1, "120k"], ["Dev Patel", "Engineering", 3, "910k"]],
  audit: [["21:25", "dev.patel", "qwen3-coder:30b", "gpu-a1", 1840], ["21:24", "asha.menon", "mistral-small:24b", "gpu-a2", 212]],
};
function adminBody(t) {
  if (t === "models") return html`<div class="tw"><table><thead><tr><th>Model</th><th>Approval</th><th>Pools</th><th>Data allowed</th></tr></thead><tbody>${ADMIN.models.map((r) => html`<tr><td class="mname">${r[0]}</td><td>${pill(r[1], r[1] === "Approved" ? "ok" : r[1] === "Blocked" ? "bad" : "warn")}</td><td>${r[2]}</td><td>${r[3]}</td></tr>`)}</tbody></table></div>`;
  if (t === "policy") return html`<dl class="kv"><dt>Public network</dt><dd>Off for all devices</dd><dt>Interactive ahead of batch</dt><dd>On</dd><dt>Monthly allowance</dt><dd>1M tokens a person; teams can pool</dd><dt>Workstations as providers</dt><dd>Idle, plugged in, not in a call; owner may opt out</dd><dt>Prompt text in audit</dt><dd>Off</dd></dl>`;
  if (t === "people") return html`<div class="tw"><table><thead><tr><th>Person</th><th>Team</th><th>Devices</th><th class="n">This month</th></tr></thead><tbody>${ADMIN.people.map((r) => html`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td><td class="n">${r[3]}</td></tr>`)}</tbody></table></div><p class="sm sub">People are synced from the identity provider.</p>`;
  if (t === "usage") return html`${barChart([[310, 420, 280, 510, 470, 120, 90], [90, 140, 60, 200, 150, 30, 10]], ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], { h: 150, stack: true, unit: "k" })}<div class="row"><span class="lgd"><i></i>Engineering</span><span class="lgd"><i style="background:var(--c2)"></i>Design</span></div>`;
  if (t === "audit") return html`<div class="row"><div class="srch grow">${ic("search", "sm")}<input class="inp" placeholder="Search by person, model, node or time" aria-label="Search the audit log"></div></div><div class="tw"><table><thead><tr><th>When</th><th>Who</th><th>Model</th><th>Node</th><th class="n">Tokens</th></tr></thead><tbody>${ADMIN.audit.map((r) => html`<tr><td>${r[0]}</td><td>${r[1]}</td><td class="mname">${r[2]}</td><td class="mono">${r[3]}</td><td class="n">${r[4]}</td></tr>`)}</tbody></table></div>`;
  return html`<div class="tw"><table><thead><tr><th>Node</th><th>Pool</th><th>Models</th><th class="n">Load</th><th>State</th><th></th></tr></thead><tbody>${ADMIN.fleet.map((r) => html`<tr><td class="mono">${r[0]}</td><td>${r[1]}</td><td class="mname">${r[2]}</td><td class="n"><div class="row nw tight"><div class="prog ${r[3] > 85 ? "warn" : ""}" style="width:60px"><i style="${"width:" + r[3] + "%"}"></i></div>${r[3]}%</div></td><td>${r[4]}</td><td class="act"><button class="btn sm out">Drain</button></td></tr>`)}</tbody></table></div>`;
}
UI.planned.modals.add("admin");
UI.modals.admin = () => ({
  t: "Admin console (web)", w: "xl", tag: plannedTag(),
  b: html`<p class="sub">A preview of the paid console an organisation's administrators use in a browser. It is separate from this app, and it isn't built yet: every value here is an example.</p>${seg("adminTab", [["fleet", "Fleet"], ["models", "Models"], ["policy", "Policy"], ["people", "People"], ["usage", "Usage"], ["audit", "Audit"]])}${planned(html`<div class="panel pad">${adminBody(S.adminTab)}</div><p class="xs dim">Licence: 40 of 50 seats in use. Going over warns the administrator; it never stops serving.</p>`, "The admin console is planned: a preview with example values")}`,
  f: html`<span class="grow"></span>${closeBtn()}`,
});

// ── actions ──
function openGroup(pk, tab = "members") { S.groupId = pk; S.groupTab = tab; S.grpRemoved = false; S._scrollTop = true; }
const modalIs = (name) => !!S.modal && S.modal.name === name;
async function catalogue(arg, change, done) {
  const [pk, name] = splitArg(arg);
  if (!name) return;
  try {
    await call("swarm_catalogue_change", { swarmPublicKey: pk, add: [], remove: [], ignore: [], [change]: [name] });
    toast(done);
    await refresh();
  } catch (e) { failToast("Couldn't change the group's list", e); }
}
Object.assign(UI.acts, {
  groupOpen: (pk) => { openGroup(pk); },
  /** Close the dialog and show a group's page. */
  // From the sidebar: go to Private groups (as its row does) and open this group.
  sideGroup: (pk) => { go("groups"); openGroup(pk); refresh(); },
  groupShow: (pk) => { S.modal = null; S.screen = "groups"; openGroup(pk); refresh(); },

  groupCreate: async () => {
    const c = S.gc, label = (c.name || "").trim();
    if (!label) { toast("Give the group a name"); return; }
    if (c.busy) return;
    c.busy = true;
    try {
      const v = await call("create_swarm", { label });
      c.name = "";
      toast(`Created “${label}”`);
      await refresh();
      if (v && v.swarm_public_key) { openGroup(v.swarm_public_key); if (modalIs("groupcreate")) S.modal = { name: "groupinvite", arg: v.swarm_public_key }; }
      else if (modalIs("groupcreate")) S.modal = null;
    } catch (e) { failToast("Couldn't create the group", e); }
    c.busy = false;
  },

  // Invitations.
  groupInviteMake: async (pk) => {
    const d = S.gi;
    if (d.busy || d.pk !== pk) return;
    d.busy = true;
    const key = inviteKey(d);
    try {
      d.link = await call("swarm_create_invite", { swarmPublicKey: pk, autoApprove: !!d.auto, grant: d.grant === "use" ? "consume" : "member", ttlHours: d.ttl === "1" ? 24 : 168, includeLan: !!d.lan });
      d.madeFor = key;
    } catch (e) { failToast("Couldn't make the invitation", e); }
    d.busy = false;
  },

  // Requests that came in with an invitation.
  /** Open the approve sheet for a pending request ("pk:member"). */
  groupApprove: (arg) => {
    const { p } = pendingOf(arg);
    if (!p) return;
    S.gp = freshApprove(arg);
    S.modal = { name: "groupapprove", arg }; S.pop = null; S._focus = true;
  },
  gpGrant: (v) => { S.gp.grant = v; },
  gpAddModel: (n) => { const l = listOf(S.gp.models); if (!l.includes(n)) S.gp.models = [...l, n].join(", "); },
  glAddModel: (n) => { const l = listOf(S.gl.models); if (!l.includes(n)) S.gl.models = [...l, n].join(", "); },
  groupApproveDeny: async (arg) => { await UI.acts.groupDeny(arg); if (modalIs("groupapprove")) S.modal = null; },
  // The system dialog asks next (who, what, the device code); Cancel there is quiet.
  groupApproveGo: async (arg) => {
    const { g, p } = pendingOf(arg), d = S.gp;
    if (!g || !p || d.busy || d.key !== arg) return;
    const grants = p.grants ?? "member", narrower = grants === "member" && d.grant === "consume";
    const teams = d.lim ? listOf(d.teams) : [], models = d.lim ? listOf(d.models) : [];
    d.busy = true;
    try {
      await call("swarm_approve_pending", { swarmPublicKey: g.swarm_public_key, memberPublicKey: p.member_public_key, grant: narrower ? "consume" : null, teams: teams.length ? teams : null, models: models.length ? models : null });
      toast(`${p.label || "The device"} can now ${grantDone(narrower ? "consume" : grants)}. Their app picks it up within a few seconds.`);
      if (modalIs("groupapprove")) S.modal = null;
      S.gp = freshApprove();
      await refresh();
    } catch (e) { failToast("Couldn't approve", e); }
    d.busy = false;
  },
  groupDeny: async (arg) => {
    const [pk, member] = splitArg(arg);
    try { await call("swarm_deny_pending", { swarmPublicKey: pk, memberPublicKey: member }); toast("Request denied"); await refresh(); } catch (e) { failToast("Couldn't deny the request", e); }
  },
  groupRevoke: async (arg) => {
    const [pk, member] = splitArg(arg), g = G(pk), m = g && (g.members || []).find((x) => same(x.member_public_key, member));
    if (!g || !m) return;
    const who = m.label || "this member";
    // A row without a device statement is one key (its code is the key's own fingerprint): removing
    // it leaves the same computer's other rows (added from a request code without the group's key).
    const oneKey = !!m.device_code && m.device_code === m.fingerprint && (m.keys || []).length <= 1;
    const twins = oneKey ? (g.members || []).filter((x) => x !== m && (x.label || "") === (m.label || "") && x.device_code === x.fingerprint).length : 0;
    const scope = !oneKey ? "All of the device's keys are removed together."
      : twins ? `Only this row is removed: it is a single key. ${twins === 1 ? "Another row is" : `${twins} other rows are`} also named “${who}”: if ${twins === 1 ? "it is" : "they are"} the same device's other ${twins === 1 ? "key, remove that one" : "keys, remove them"} too.`
      : "Only this row is removed: it is a single key.";
    const ok = await confirmAsk({
      title: `Remove ${who}?`,
      body: html`<p>This device refuses ${oneKey ? "this key" : "the device"} at once. Other members stop accepting it within minutes, once they are online.</p><p class="sm sub"><b>This is permanent for that ${oneKey ? "key" : "device"}.</b> It can't be approved again; the person can join from another device. ${scope}</p>`,
      yes: "Remove", danger: true,
    });
    if (!ok) return;
    try {
      await call("swarm_revoke_member", { swarmPublicKey: pk, memberPublicKey: member });
      toast(`${m.label || "The member"} was removed. Other members learn within minutes.`);
      await refresh();
    } catch (e) { failToast("Couldn't remove the member", e); }
  },

  // A guest's pass isn't renewed: it ends on its date.
  groupGuest: async (arg) => {
    const [pk, member] = splitArg(arg), g = G(pk), m = g && (g.members || []).find((x) => same(x.member_public_key, member));
    if (!g || !m) return;
    const who = m.label || "this member", guest = m.renewable !== false;   // what it becomes
    // Making a guest is asked here; making a member again is asked by the system dialog.
    if (guest) {
      const ok = await confirmAsk({ title: `Make ${who} a guest?`, body: html`<p>A guest's pass runs out on its expiry date, ${day(m.expires_at)}, and isn't renewed. Until then nothing changes for them.</p><p class="sm sub">You can make them a member again before the pass runs out.</p>`, yes: "Make guest" });
      if (!ok) return;
    }
    try {
      await call("swarm_set_guest", { swarmPublicKey: pk, memberPublicKey: member, guest });
      toast(guest ? `${m.label || "The member"} is a guest: the pass ends on ${day(m.expires_at)} and won't renew.` : `${m.label || "The member"}'s pass renews by itself again.`);
      await refresh();
    } catch (e) { failToast(guest ? "Couldn't make them a guest" : "Couldn't make them a member again", e); }
  },

  // Automatic renewal off: renew one device by hand (the system dialog asks first).
  groupRenew: async (arg) => {
    const { g, m } = memberOf(arg);
    if (!g || !m) return;
    try {
      await call("swarm_renew_member", { swarmPublicKey: g.swarm_public_key, memberPublicKey: m.member_public_key });
      toast(`${m.label || "The device"}'s pass renews the next time it asks: within the hour, or at once if they press Try now.`, { ms: 7000 });
      await refresh();
    } catch (e) {
      if (/^automatic renewal is on/i.test(String(e))) toast("Automatic renewal is on: this device's pass renews by itself. Nothing to do.");
      else failToast("Couldn't renew", e);
    }
  },
  groupAutoRenew: async (pk) => {
    const g = G(pk);
    if (!g || !isOwner(g)) return;
    const on = g.auto_renew === false;
    try {
      await call("swarm_set_auto_renew", { swarmPublicKey: g.swarm_public_key, on });
      toast(on ? "Members' passes renew by themselves again" : "Members' passes now wait for you to renew them");
      await refresh();
    } catch (e) { failToast("Couldn't change automatic renewal", e); }
  },
  groupLimitsOpen: (arg) => {
    const { m } = memberOf(arg);
    if (!m) return;
    S.gl = freshLimits(arg, m);
    S.modal = { name: "grouplimits", arg }; S.pop = null; S._focus = true;
  },
  groupLimitsSave: async (arg) => {
    const { g, m } = memberOf(arg), d = S.gl;
    if (!g || !m || d.busy || d.key !== arg) return;
    d.busy = true;
    try {
      await call("swarm_set_member_claims", { swarmPublicKey: g.swarm_public_key, memberPublicKey: m.member_public_key, teams: listOf(d.teams), models: listOf(d.models) });
      toast("Limits saved. They apply from their next pass renewal.", { ms: 6000 });
      if (modalIs("grouplimits")) S.modal = null;
      await refresh();
    } catch (e) { failToast("Couldn't save the limits", e); }
    d.busy = false;
  },

  // A member added from a request code they sent.
  groupAddOpen: (pk) => { if (S.ga.pk !== pk || S.ga.stage === "done") S.ga = freshAdd(pk); S.modal = { name: "groupadd", arg: pk }; S.pop = null; S._focus = true; },
  groupAddAgain: (pk) => { S.ga = freshAdd(pk); },
  groupAddGrant: (v) => { const a = S.ga; if (a.choices.includes(v)) a.grant = v; },
  gaAddModel: (n) => { const l = listOf(S.ga.models); if (!l.includes(n)) S.ga.models = [...l, n].join(", "); },
  /** Typed or pasted into the request box: read it once typing pauses. */
  groupAddPasted: () => {
    clearTimeout(pasteTimer);
    pasteTimer = setTimeout(() => { UI.acts.groupAddCheck().then(() => render()); }, 350);
    return false;
  },
  /** What the request code holds (preview_request_code): who, which keys, the code to check; the grants it allows. */
  groupAddCheck: async () => {
    const a = S.ga, req = (a.req || "").trim();
    if (!req) { Object.assign(a, { stage: "", preview: null, previewed: "", err: "" }); return; }
    if (req === a.previewed && a.stage !== "err") return;
    a.stage = "checking"; a.err = ""; a.previewed = req;
    try {
      const p = await call("preview_request_code", { request: req, swarmPublicKey: a.pk });
      if ((a.req || "").trim() !== req) return;   // changed while reading: the next read wins
      const choices = codeChoices(p);
      if (!choices.length) { Object.assign(a, { preview: null, err: "This code holds nothing this app can grant. Ask them for a new request code.", stage: "err" }); return; }
      Object.assign(a, { preview: p, choices, grant: choices[0], label: a.label || p.label || "", other: !!p.swarm_public_key && !same(p.swarm_public_key, a.pk), stage: "ok" });
    } catch (e) { if ((a.req || "").trim() === req) { a.preview = null; a.err = String(e?.message || e); a.stage = "err"; } }
  },
  groupIssue: async (pk) => {
    const a = S.ga, p = a.preview;
    if (!p || a.stage !== "ok" || a.other || !GRANT_WORDS[a.grant]) return;
    // Approve what was read: an edited code is read again first.
    if ((a.req || "").trim() !== a.previewed) { await UI.acts.groupAddCheck(); return; }
    const teams = a.lim ? listOf(a.teams) : [], models = a.lim ? listOf(a.models) : [];
    a.stage = "issuing";
    try {
      // The system dialog asks next (every role with its key, the device code, the limits).
      const r = await call("swarm_approve_member", { swarmPublicKey: pk, request: a.previewed, controlRequest: null, provideRequest: null, memberLabel: (a.label || "").trim(), ttlSecs: CRED_TTL_SECS, grant: a.grant, teams: teams.length ? teams : null, models: models.length ? models : null });
      a.out = (r && r.bundle) || ""; a.granted = a.grant; a.stage = "done";
      refresh();
    } catch (e) { a.stage = "ok"; failToast("Couldn't approve", e); }
  },

  // Joining.
  groupJoinInvite: async () => {
    const j = S.gj, invite = (j.invite || "").trim();
    if (!invite) { j.inviteErr = "Paste the invitation link first."; return; }
    if (j.busy) return;
    j.busy = true;
    j.inviteErr = ""; j.already = null;
    // Not a link at all: said next to the field, with what was pasted left in it.
    if (!invite.startsWith("openhydra:invite:")) { j.inviteErr = inviteProblem(""); j.busy = false; return; }
    let p = null;
    try { p = await call("preview_swarm_invite", { invite }); }
    catch (e) { j.inviteErr = inviteProblem(e); j.busy = false; return; }
    try {
      const v = await call("swarm_join", { invite, label: joinLabel() || "my device" });
      // The invite's signed flag says whether it lets a device in by itself (H8); the code is this device's (H6).
      j.asked = { name: (p && p.swarm_label) || "the group", auto: p?.approves_by_itself === true, pk: (v && v.swarm_public_key) || "", code: (v && v.device_code) || "" };
      j.invite = "";
      await refresh();
    } catch (e) {
      // Already in it: not a bad link. Said on the dialog, with the group to open when this app has it.
      if (String(e) === "You are already in this group") j.already = { pk: (p && G(p.swarm_public_key) && p.swarm_public_key) || "", name: (p && p.swarm_label) || "" };
      else if (!isCancelled(e)) j.inviteErr = `Couldn't ask to join: ${e}`;
    }
    j.busy = false;
  },
  groupJoinRequest: async () => {
    const j = S.gj, label = joinLabel(), pin = (j.pin || "").trim();
    if (!label) { toast("Name this device first"); return; }
    j.reqErr = "";
    j.pinErr = pin && !isGroupKey(pin) ? "That isn't a group key. It is 64 letters and digits (0 to 9 and a to f): the owner copies it from the group's Settings › Group key." : "";
    if (j.pinErr || j.busy) return;
    j.busy = true;
    try {
      const r = await call("swarm_enroll_request", { swarm: pin || null, label, role: JOIN_GRANTS.some(([v]) => v === j.grant) ? j.grant : "member" });
      j.bundle = (r && r.bundle) || ""; j.code = (r && r.device_code) || ""; j.preview = null; j.err = ""; j.step = 2;
    } catch (e) {
      // The backend's refusal of a group key goes under the field, word for word; anything else is the request's.
      if (String(e) === BAD_GROUP_KEY) j.pinErr = String(e);
      else if (!isCancelled(e)) j.reqErr = `Couldn't make the request: ${e}`;
    }
    j.busy = false;
  },
  groupJoinCheck: async () => {
    const j = S.gj, text = (j.cred || "").trim();
    if (!text) { toast("Paste the pass first"); return; }
    if (j.busy) return;
    j.busy = true; j.err = ""; j.preview = null;
    try {
      // A bare pass or a pass bundle (H3): each checked before it is added.
      const c = await call("preview_swarm_credential", { credential: text });
      const may = c.bundled === true ? bundleMay(c) : capsText(c.capabilities);
      j.preview = { cards: [{ name: c.swarm_label || "group", fp: c.bundled === true && c.fingerprint ? c.fingerprint : await fingerprintOf(c.swarm_public_key), expires: c.expires_at, may }], credential: text };
      j.step = 3;
    } catch (e) { j.err = String(e); }
    j.busy = false;
  },
  groupJoin: async () => {
    const j = S.gj, p = j.preview;
    if (!p || j.busy) return;
    j.busy = true;
    try {
      // Exactly the pass that was checked.
      const v = await call("swarm_accept_credential", { credential: p.credential, controlCredential: null, provideCredential: null, label: null });
      toast(`Joined “${(v && v.label) || "the group"}”. Its models are in your model menu.`);
      S.gj = freshJoin();
      if (modalIs("groupjoin")) S.modal = null;
      await refresh();
      if (v && v.swarm_public_key && S.screen === "groups") openGroup(v.swarm_public_key);
    } catch (e) { j.busy = false; if (isCancelled(e)) return; if (j.step === 2) j.err = String(e); else failToast("Couldn't join", e); }
  },
  groupTry: async (pk) => {
    try { await call("swarm_retry_now", { swarmPublicKey: pk }); toast("Asking the owner again"); } catch (e) { failToast("Couldn't ask again", e); }
  },

  // The group's own model list.
  groupCatAdd: (arg) => catalogue(arg, "add", "Added: members get it within minutes"),
  groupCatIgnore: (arg) => catalogue(arg, "ignore", "Ignored"),
  groupCatRemove: (arg) => catalogue(arg, "remove", "Removed from the list: no longer used in this group"),

  // Backup, restore, keys.
  groupBackupEnter: () => UI.acts.groupBackupSave(modalIs("groupbackup") ? S.modal.arg || S.groupId : S.groupId),
  groupBackupSave: async (pk) => {
    const b = S.gb, g = G(pk);
    if (!g || b.busy) return;
    if (b.p1 !== b.p2) { toast("The two passphrases differ"); return; }
    b.busy = true;
    try {
      // The app checks the passphrase, then asks where to save; no path: the user cancelled.
      const path = await call("swarm_backup_export", { swarmPublicKey: g.swarm_public_key, passphrase: b.p1 || "" });
      if (path) {
        b.p1 = b.p2 = "";
        toast(`Backup saved: ${path}. Keep the passphrase somewhere else.`, { ms: 7000 });
        if (modalIs("groupbackup")) S.modal = null;
        await refresh();
      }
    } catch (e) { failToast("Couldn't back up", e); }
    b.busy = false;
  },
  groupRestoreGo: async () => {
    const r = S.gr, lost = S.grMachine === "lost";
    if (r.busy) return;
    r.busy = true;
    try {
      // The app asks for the file; nothing back: the user cancelled.
      const v = await call("swarm_backup_import", { passphrase: r.pass || "", lostMachine: lost });
      if (v) {
        r.pass = "";
        toast(lost ? "Restoring: catching up with the group, then the lost device is cut off" : "Restoring: catching up with the group before signing anything", { ms: 6000 });
        if (modalIs("grouprestore")) S.modal = null;
        await refresh();
        if (v.swarm_public_key && S.screen === "groups") openGroup(v.swarm_public_key);
      }
    } catch (e) { failToast("Couldn't restore", e); }
    r.busy = false;
  },
  // This computer's own name for the group (owner or member).
  groupRename: async () => {
    const g = G(S.groupId);
    if (!g || S.grpBusy) return;
    const pk = g.swarm_public_key, label = String(S.grpName[pk] ?? "").trim();
    if (!label || label === (g.label || "")) return;
    S.grpBusy = true;
    try {
      await call("swarm_rename", { swarmPublicKey: pk, label });
      delete S.grpName[pk];
      toast(`Renamed to “${label}”`);
      await refresh();
    } catch (e) { failToast("Couldn't rename the group", e); }
    S.grpBusy = false;
  },
  // New keys: the app asks in a native dialog before either.
  groupNewSecret: async (pk) => {
    try { await call("swarm_rotate_secret", { swarmPublicKey: pk }); toast("New secret made. Members get it when they next renew."); await refresh(); } catch (e) { failToast("Couldn't make a new secret", e); }
  },
  groupNewRoot: async (pk) => {
    try { await call("swarm_rotate_root", { swarmPublicKey: pk }); toast("Root key replaced. Make a new backup now: older backups can't restore this group.", { ms: 8000 }); await refresh(); } catch (e) { failToast("Couldn't replace the root key", e); }
  },
  groupNewLocator: async (pk) => {
    const ok = await confirmAsk({ title: "New locator key?", body: "Invitation links made before stop finding this app (their addresses still work). Members get the new key on their own.", yes: "Use a new key" });
    if (!ok) return;
    try { await call("swarm_rotate_locator", { swarmPublicKey: pk }); toast("New locator key: members get it within a few minutes"); } catch (e) { failToast("Couldn't replace the locator key", e); }
  },
  // Deleting a group destroys its key, leaving drops a pass: the app asks in a native dialog.
  groupDelete: async (pk) => {
    const g = G(pk);
    if (!g) return;
    const own = isOwner(g);
    try {
      await call("forget_swarm", { swarmPublicKey: g.swarm_public_key });
      toast(own ? "Group deleted" : "You left the group");
      if (same(S.groupId, g.swarm_public_key)) S.groupId = null;
      await refresh();
    } catch (e) { failToast(own ? "Couldn't delete the group" : "Couldn't leave the group", e); }
  },

  // A rig's sharing, changed from this device (publishing to everyone asks first, in a native dialog).
  rigEnter: () => UI.acts.rigSend(modalIs("rig") ? S.modal.arg || S.groupId : S.groupId),
  rigSend: async (id) => {
    const g = G(id) || G(S.groupId) || groups.find((x) => x.member_can_control);
    const r = S.rig, provider = (r.provider || "").trim(), model = (r.model || "").trim();
    if (!g) return;
    if (!provider || !model) { toast("Enter the rig's peer ID and the model"); return; }
    if (S.rigResult === "busy") return;
    const pk = g.swarm_public_key, key = rigKey(r, pk);
    r.sent = key; r.msg = ""; S.rigResult = "busy";
    try {
      const ack = await call("swarm_remote_scope", { swarmPublicKey: pk, provider, model, scope: r.scope });
      r.msg = ack ? String(ack) : ""; S.rigResult = "ok";
      toast("Rig updated");
    } catch (e) {
      if (isCancelled(e)) { S.rigResult = ""; r.sent = ""; } else { r.msg = String(e); S.rigResult = "bad"; }
    }
  },
});
