// The shell: title bar, sidebar, status bar, banners and the overlays (dialogs, the detail drawer,
// popovers, the in-app confirm, toasts, the tour), plus search-and-actions (⌘K).
// Screens register themselves on UI (core.js); the shell only draws around them.
import { html } from "../html.js";
import { call } from "../bridge.js";
import { sessions, sessionOrder, curChat } from "../state.js";
import { store } from "../storage.js";
import { reportUrl, KNOWN_ISSUES_URL, DISCORD_URL, SPONSOR_URL, REPO } from "../feedback.js";
import { hydraAvatar, avatarSeed } from "./avatar.js";
import { netModels, displayModelName } from "../models.js";
import { S, UI, defaults, go, run, runAndRender, render, toast, errorToast, canBack, canForward, plannedOut } from "./core.js";
import { mname, ic, ava, kbd, mod, fmtN, tech, mlogo, plannedTag, plannedInline, hidePlanned, isHidden, liveTabs, liveTab } from "./kit.js";
import { net, sharing, gateway, device, wallet, privateDeployment, retryNetwork, ensureGateway, boot, cantReachWords } from "./live.js";

defaults({ sideOpen: {}, chatq: "", chatSearch: false, renaming: null, palq: "", palSel: 0, resume: undefined, appimageDismissed: store.get("oh_appimage_dismissed", false), update: null });
UI.badges = UI.badges || {};     // screen name -> () => number shown beside its sidebar row
UI.banners = UI.banners || [];   // () => markup for a banner above the screen, or ""
UI.boot = UI.boot || [];         // async start-up steps of the screens

// ── title bar ──
function titlebar() {
  const sh = sharing();
  // Sharing ended because its engine needs the person: the short reason, and the Share screen (which
  // says what to do) rather than starting again, which would only fail the same way.
  const shareBtn = sh.state === "off" && sh.why
    ? html`<button class="btn out sm" data-act="go" data-arg="share" title="${sh.why.text}"><span class="dot warn"></span>${sh.label}</button>`
    : sh.state === "off"
    // Disabled while a press is deciding (it reads the engines first): a second press starts nothing more.
    ? html`<button class="btn brand sm" data-act="shareStart" title="Let other people use models on this device" ${S.shareBusy ? html`disabled` : ""}>${ic("share")}Share this device</button>`
    : html`<button class="btn out sm" data-act="pop" data-arg="sharemenu||260"><span class="dot ${sh.state === "on" ? (sh.count ? "live" : "") : sh.state === "warming" ? "info" : "warn"}"></span>${sh.label}${ic("chev", "sm")}</button>`;
  // The bar is the window's drag handle, and a double-click on it maximises and restores the window
  // (zooms on macOS): Tauri's own script does both for a press on any part of it ("deep") that isn't
  // a control. Every control here is a button, which Tauri leaves alone. A Planned control is inert,
  // so a press on it would land on the bar: its wrapper opts out ("false"). On Linux the page does
  // both itself (wireTitlebarLinux, below): there Tauri's drag takes the pointer on the first press.
  return html`<div class="tbar" ${S.os === "linux" ? html`data-bar` : html`data-tauri-drag-region="deep"`}>
    <button class="ib" data-act="toggleRail" title="${S.rail ? "Expand sidebar" : "Collapse sidebar"}">${ic("side")}</button>
    <button class="ib" data-act="back" title="Back" ${canBack() ? "" : html`disabled`}>${ic("left")}</button><button class="ib tight" data-act="forward" title="Forward" ${canForward() ? "" : html`disabled`}>${ic("right")}</button>
    <button class="brandm" data-act="go" data-arg="home" title="Home"><img src="/logo-mark.png" alt="">OpenHydra</button>
    <button class="omni" data-act="palette">${ic("search")}<span class="grow">Search chats, models and actions</span>${kbd(mod() + " K")}</button>
    ${shareBtn}
    ${bell()}
  </div>`;
}

// The notification centre (Planned): its bell, in a wrapper that keeps it out of the drag handle.
function bell() {
  const b = plannedInline(html`<button class="ib" title="Notifications">${ic("bell")}</button>`, "A notification centre is planned");
  return isHidden(b) ? "" : html`<span data-tauri-drag-region="false">${b}</span>`;
}

// ── the title bar on Linux ──
// Tauri's script starts a window drag on the first press; on Linux the window manager then holds
// the pointer, so the second press of a double-click never reaches the page and the window doesn't
// maximise (live test 10 Dec, B6). There the bar has no drag region, and the page does both: a press
// on an empty part arms a drag that starts only once the pointer moves; a second press there within
// the double-click time maximises or restores the window.
const DBL_MS = 400, MOVE_PX = 4;
let barPress = null;
/** Is `t` an empty part of the title bar (not a control, nor inside one, nor opted out)? */
export function barIsEmpty(t) {
  for (let el = t; el && el.matches; el = el.parentElement) {
    if (el.matches(".tbar")) return true;
    if (el.matches('button, a, input, select, textarea, label, summary, [role="button"], [tabindex], [contenteditable], [data-tauri-drag-region="false"], .planned')) return false;
  }
  return false;
}
function windowDo(what) {
  const w = window.__TAURI__?.window?.getCurrentWindow?.();
  const f = w && w[what];
  if (typeof f === "function") Promise.resolve(f.call(w)).catch((err) => console.warn(`title bar: ${what}`, err));
}
/** Listen for presses on the title bar (Linux only; `target`: the document, or a test's stand-in). */
export function wireTitlebarLinux(target = document) {
  target.addEventListener("mousedown", (e) => {
    if (S.os !== "linux" || e.button !== 0 || !barIsEmpty(e.target)) return;
    const now = Date.now(), p = barPress;
    e.preventDefault?.();
    if (p && now - p.at <= DBL_MS && Math.abs(e.clientX - p.x) <= MOVE_PX && Math.abs(e.clientY - p.y) <= MOVE_PX) { barPress = null; windowDo("toggleMaximize"); return; }
    barPress = { at: now, x: e.clientX, y: e.clientY, armed: true };
  });
  target.addEventListener("mousemove", (e) => {
    const p = barPress;
    if (!p?.armed || !(e.buttons & 1)) return;
    if (Math.abs(e.clientX - p.x) > MOVE_PX || Math.abs(e.clientY - p.y) > MOVE_PX) { barPress = null; windowDo("startDragging"); }
  });
  target.addEventListener("mouseup", () => { if (barPress) barPress.armed = false; });
}

// The theme is chosen in Settings › General; the palette's "Switch theme" steps through the three and says which.
const THEME_WORDS = { system: "Theme: follows the system", light: "Theme: light", dark: "Theme: dark" };

// ── sidebar ──
/** The sidebar's sections in their on-screen order: ⌘ 1 … 9 and ⌘ 0 jump to them (Ctrl on Windows and Linux). */
export const SECTIONS = ["home", "create", "models", "cards", "connect", "share", "groups", "engines", "wallet", "network"];
/** The digit that jumps to section `i` (0-based): 1 … 9, then 0 for the tenth. */
export const sectionDigit = (i) => (i === 9 ? "0" : i >= 0 && i < 9 ? String(i + 1) : "");
/**
 * What section `id`'s row expands to: [{ arg, act, label, planned, cur }], or null when it has
 * nothing to expand (no tabs; Network without advanced details; Private groups with no groups).
 */
export function sideItems(id) {
  const t = UI.sideTabs[id];
  if (!t) return null;
  if (t.list) {
    const l = t.list();
    return l.length ? l.map(([arg, label]) => ({ act: t.act, arg, label, planned: false, cur: t.cur(arg) })) : null;
  }
  if (t.when && !t.when()) return null;
  const on = S.screen === id ? liveTab(t.tabs, S[t.key] ?? t.tabs[0][0]) : null;
  return liveTabs(t.tabs).map(([v, label, planned]) => ({ act: "go", arg: `${id}|${t.key}=${v}`, label, planned: !!planned, cur: on === v }));
}
function nv(id, icon, label, right = "") {
  const cur = S.screen === id || (id === "home" && S.screen === "chat");
  const d = sectionDigit(SECTIONS.indexOf(id));
  const row = html`<button class="nv" data-act="go" data-arg="${id}" ${cur ? html`aria-current="page"` : ""} title="${d ? `${label} (${mod()} ${d})` : label}" id="${"nv-" + id}">${ic(icon)}<span class="t">${label}</span>${right ? html`<span class="rt">${right}</span>` : ""}</button>`;
  const items = sideItems(id);
  if (!items) return row;
  const open = !!(S.sideOpen && S.sideOpen[id]);
  // The chevron is its own button: the row itself navigates as before and never expands. Both carry
  // an id, so the keyboard focus stays on them when the sidebar is redrawn. The sub-list has a key
  // (data-ek): it animates in once, when it first appears (motion.js), never on a redraw.
  return html`<div class="nvrow">${row}<button class="nvx" id="${"nvx-" + id}" data-act="sideExpand" data-arg="${id}" aria-expanded="${open ? "true" : "false"}" aria-label="${(open ? "Hide" : "Show") + (id === "groups" ? " your private groups" : " the tabs of " + label)}" title="${(open ? "Hide" : "Show") + (id === "groups" ? " your groups" : " its tabs")}">${ic("chev", "sm")}</button></div>${open ? html`<div class="subnav" data-ek="${"subnav-" + id}" role="group" aria-label="${id === "groups" ? "Your private groups" : "Tabs of " + label}">${items.map((it) => html`<button class="nv sub" data-act="${it.act}" data-arg="${it.arg}" ${it.cur ? html`aria-current="true"` : ""} title="${it.label}"><span class="t">${it.label}</span>${it.planned ? plannedTag() : ""}</button>`)}</div>` : ""}`;
}
// The sidebar's word for sharing when it isn't simply on.
const SIDE_WORD = { off: "Off", paused: "Paused", held: "Paused", scheduled_off: "Off for now", stopping: "Stopping", warming: "Starting" };
const badge = (name) => { const n = UI.badges[name] ? UI.badges[name]() : 0; return n ? html`<span class="num">${n}</span>` : ""; };
function sidebar() {
  const sh = sharing(), w = wallet(), d = device();
  const q = (S.chatq || "").toLowerCase();
  const chats = sessionOrder.map((id) => ({ id, title: sessions[id]?.t || "New chat" })).filter((c) => sessions[c.id] && (!q || c.title.toLowerCase().includes(q)));
  const models = net().models;
  // "New chat" stays at the top and this computer's row at the bottom; between them the sections,
  // any expanded ones, and the chats scroll together.
  return html`<nav class="side" aria-label="App">
    <button class="nv new" data-act="newChat" title="New chat">${ic("plus")}<span class="t">New chat</span><span class="rt">${kbd(mod() + " N")}</span></button>
    <div class="sscroll" data-scroll="side">
    <div class="sgrp dhead">Discover</div>
    ${nv("home", "chat", "Chat")}${nv("create", "image", "Create")}${nv("models", "compass", "Models", models ? html`<span class="num">${models}</span>` : "")}${nv("cards", "ticket", "Cards", badge("cards"))}${nv("connect", "plug", "Connect tools", badge("connect"))}
    <div class="sgrp">Sharing <span class="cnt ${sh.state === "on" ? "on" : ""}">${SIDE_WORD[sh.state] || sh.count + " live"}</span></div>
    ${nv("share", "share", "Share models")}${nv("groups", "users", "Private groups", badge("groups"))}${nv("engines", "cpu", "Engines")}
    <div class="sgrp">Network &amp; Usage</div>
    ${nv("wallet", "wallet", "Wallet and usage", w.everShared || w.used ? html`<span class="num">${(w.net >= 0 ? "+" : "−") + fmtN(Math.abs(w.net))}</span>` : "")}${nv("network", "pulse", "Network")}
    <div class="sgrp">Chats <button class="ib sm push" data-act="chatSearch" title="${S.chatSearch ? "Close the search" : "Search chats"}">${ic("search", "sm")}</button></div>
    <div class="chatlist col tight">
      ${S.chatSearch ? html`<div class="srch chatsrch">${ic("search", "sm")}<input class="inp" id="chatq" data-bind="chatq" data-filter value="${S.chatq || ""}" placeholder="Search chats" autocomplete="off"></div>` : ""}
      ${chats.length ? chats.map((c) => html`<button class="nv" data-act="openChat" data-arg="${c.id}" ${S.screen === "chat" && curChat === c.id ? html`aria-current="page"` : ""}>${ic("chat")}<span class="t">${S.renaming === c.id ? html`<input class="inp ren" id="ren" data-enter="renameDone" data-change="renameDone" value="${c.title}" data-autofocus>` : c.title}</span><span class="rt"><span class="ib sm" role="button" tabindex="0" data-act="pop" data-arg="${"chatmenu|" + c.id + "|180"}" title="Rename, export or delete">${ic("more", "sm")}</span></span></button>`) : html`<div class="dim sm chatempty">${q ? "No chats match." : "Your chats will appear here."}</div>`}
    </div>
    </div>
    <div class="foot">
      ${S.update === "ready" ? html`<button class="nv upd" data-act="modal" data-arg="update">${ic("dl")}<span class="t">Update ready · restart to apply</span></button>` : ""}
      ${boot.appimage?.is_appimage && !boot.appimage.integrated && !S.appimageDismissed ? html`<div class="panel pad sm col tight appimg"><b>Add to Applications</b><span class="sub">Show OpenHydra in your app menu.</span><div class="row tight"><button class="btn sm pri" data-act="appimageAdd">Add</button><button class="btn sm gh" data-act="appimageDismiss">Not now</button></div></div>` : ""}
      <button class="nv acct" data-act="go" data-arg="prefs" ${S.settingsOpen ? html`aria-current="page"` : ""} title="Settings">${hydraAvatar(avatarSeed())}<span class="t">${d.name}<small><span class="acctl" style="display:flex;min-width:0"><span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0">${sh.label}</span><span style="flex:none;white-space:pre"> · ${tech(html`<span class="mono">${shortId(d.peer)}</span>`) || "Settings"}</span></span></small></span><span class="rt">${ic("gear")}</span></button>
    </div></nav>`;
}
const shortId = (p) => (p && p.length > 14 ? `${p.slice(0, 4)}…${p.slice(-6)}` : p || "—");

// ── status bar ──
function statusbar() {
  const n = net(), w = wallet(), g = gateway();
  const conn = n.state === "online" ? html`<span class="dot"></span>Connected`
    : n.state === "connecting" ? html`<span class="dot warn"></span>Connecting to the network…`
    : n.state === "starting" ? html`<span class="dot warn"></span>Starting…`
    : n.state === "idle" ? html`<span class="dot"></span>Idle · reconnects on your next question`
    : html`<span class="dot bad"></span>Can't reach the network`;
  return html`<div class="sbar"><button data-act="go" data-arg="network" title="Network health">${conn}</button>
    ${n.state === "online" ? html`<span class="sep"></span><span>${n.peers} peer${n.peers === 1 ? "" : "s"}</span><span class="sep"></span><button data-act="go" data-arg="models|modelTab=explore" title="Open Models › Shared now">${n.models} model${n.models === 1 ? "" : "s"}</button>` : n.state === "offline" ? html`<button class="ul" data-act="netRetry">Retry</button>` : ""}
    ${tech(html`<span class="sep"></span><span title="Tokens served / tokens used">▲ ${fmtN(w.served)}  ▼ ${fmtN(w.used)}</span>`)}
    <span class="sep"></span><button data-act="go" data-arg="wallet" title="${w.everShared ? "Tokens this device served minus tokens it used. Credits, shown in Wallet, are a count, not money." : "No account to make. Chats cost no money unless you turn on payment channels in Wallet and use a peer that states a price. Chats count credits, which are a count, not money."}">${w.everShared ? `${(w.net >= 0 ? "+" : "−") + fmtN(Math.abs(w.net))} tokens net` : "No account. Free to use."}</button>
    ${privateDeployment() ? html`<span class="sep"></span><span class="pill info sbpill">${ic("lock", "sm")}Private deployment</span>` : ""}
    <span class="grow"></span>
    <button data-act="pop" data-arg="feedback||230">Feedback</button><span class="sep"></span>
    <button data-act="copyEndpoint" title="${g.on ? "Your local API. Click to copy." : "The local API is off. Click to start."}" class="mono">${ic("term", "sm")}${g.url.replace(/^https?:\/\//, "")}${g.on ? "" : " · off"}</button><span class="sep"></span><span>${boot.version ? "v" + boot.version : ""}</span></div>`;
}

// ── banners ──
function banners() {
  const out = [];
  if (S.resume) out.push(html`<div class="banner br"><span class="spin"></span><span class="grow">Resuming your shared models…</span><button class="btn sm gh" data-act="dontResume">Don't resume</button><button class="ib sm" data-act="set" data-arg="resume=false" title="Dismiss">${ic("x", "sm")}</button></div>`);
  if (net().state === "offline" && S.screen !== "home") out.push(html`<div class="banner bad">${ic("warn")}<span class="grow"><b>Can't reach the network.</b> ${cantReachWords()} Chats with models on this device still work.</span>${privateDeployment() ? html`<button class="btn sm out" data-act="go" data-arg="prefs|prefTab=network">Open settings</button>` : ""}<button class="btn sm out" data-act="netRetry">Retry</button></div>`);
  for (const f of UI.banners) { const m = f(); if (m) out.push(m); }
  return out;
}

// ── overlays ──
function sheetOf(m) {
  const f = UI.modals[m.name]; if (!f || plannedOut("modals", m.name)) return "";
  const o = f(m.arg); if (!o) return "";
  if (!("t" in o)) return o;   // a dialog that draws its own frame (the palette)
  return html`<div class="scrim" data-ek="scrim" data-act="close"><div class="sheet ${o.w || ""}" data-ek="${"modal-" + m.name}" role="dialog" aria-modal="true" aria-label="${o.label || (typeof o.t === "string" ? o.t : "Dialog")}" data-scroll="${"modal-" + m.name + (o.steps ? "-" + o.steps[0] : "")}">
    <header><h2>${o.t}</h2>${o.tag || ""}<span class="grow"></span>${o.steps ? html`<span class="steps">${Array.from({ length: o.steps[1] }, (_, i) => html`<i class="${i < o.steps[0] ? "on" : ""}"></i>`)}</span>` : ""}<button class="ib" data-act="close" id="${"close-" + m.name}" title="Close">${ic("x")}</button></header>
    <div class="sb">${o.b}</div>${o.f ? html`<footer>${o.f}</footer>` : html`<div class="sheetpad"></div>`}</div></div>`;
}
function drawer() {
  if (!S.drawer) return "";
  const f = UI.drawers[S.drawer.name]; const o = f ? f(S.drawer.arg) : null; if (!o) return "";
  return html`<aside class="drawer" data-ek="${"drawer-" + S.drawer.name + "-" + (S.drawer.arg || "")}" role="complementary" aria-label="${o.label || "Details"}"><header>${o.h || html`<h2>${o.t}</h2>`}<span class="grow"></span><button class="ib" data-act="drawer" data-arg="" title="Close">${ic("x")}</button></header><div class="db" data-scroll="${"drawer-" + S.drawer.name}">${o.b}</div>${o.f ? html`<footer>${o.f}</footer>` : ""}</aside>`;
}
function overlays() {
  const out = [];
  // Settings sits under the other dialogs, so one it opens (What's new, a confirmation) shows over it.
  if (S.settingsOpen && UI.settingsSheet) out.push(UI.settingsSheet());
  if (S.modal) out.push(sheetOf(S.modal));
  // A short line above an open dialog (a card that arrived while it is open): it never takes the focus.
  for (const f of UI.overLines || []) { const m = f(); if (m) out.push(m); }
  if (S.confirm) {
    const c = S.confirm;
    out.push(html`<div class="scrim cscrim" data-ek="cscrim"><div class="sheet csheet" data-ek="confirm" role="alertdialog" aria-label="${c.title}"><header><h2>${c.title}</h2></header><div class="sb">${typeof c.body === "string" ? html`<p>${c.body}</p>` : c.body}</div><footer><span class="grow"></span><button class="btn out sm" data-act="confirmNo">${c.no}</button><button class="btn sm ${c.danger ? "badf" : "pri"}" data-act="confirmYes" data-autofocus>${c.yes}</button></footer></div></div>`);
  }
  if (S.pop && UI.pops[S.pop.name] && !plannedOut("pops", S.pop.name)) {
    const p = S.pop;
    // Position is numeric (measured in openPop): the only inline style values here are numbers.
    const pos = `left:${+p.l}px;${p.up ? "bottom:" + +p.b : "top:" + +p.t}px;width:${+p.w}px`;
    out.push(html`<div class="pop" data-ek="${"pop-" + p.name + "-" + (p.arg || "")}" style="${pos}" data-scroll="pop">${UI.pops[p.name](p.arg)}</div>`);
  }
  if (S.tour && UI.tourCard) out.push(UI.tourCard());
  if (S.flow && UI.flowCard) out.push(UI.flowCard());
  if (S.toasts.length) out.push(html`<div class="toasts">${S.toasts.map((t) => html`<div class="toast ${t.err ? "err" : ""}" data-ek="${"toast-" + t.id}" role="status" data-act="dismissToast" data-arg="${t.id}"><span>${t.msg}</span>${t.act ? html`<button data-act="${t.act}" data-arg="${t.arg || ""}">${t.actLabel}</button>` : ""}</div>`)}</div>`);
  return out;
}

// With a dialog open, Tab goes round inside it: past its last control to its first, and back (18 Dec
// 2026: after a redraw the next Tab started behind the dialog, among the screen's own buttons).
UI.keys.push((e) => {
  if (e.key !== "Tab" || e.metaKey || e.ctrlKey || e.altKey) return false;
  const sheets = [...document.querySelectorAll(".scrim [role=dialog], .scrim [role=alertdialog]")];
  const sheet = sheets[sheets.length - 1];
  if (!sheet) return false;
  const all = [...sheet.querySelectorAll("button, [href], input, select, textarea, [tabindex]")].filter((el) => !el.disabled && el.getAttribute("tabindex") !== "-1" && !el.closest("[hidden]") && el.offsetParent !== null);
  if (!all.length) return false;
  const at = all.indexOf(document.activeElement);
  if (at < 0) { (e.shiftKey ? all[all.length - 1] : all[0]).focus(); return true; }
  if (!e.shiftKey && at === all.length - 1) { all[0].focus(); return true; }
  if (e.shiftKey && at === 0) { all[all.length - 1].focus(); return true; }
  return false;
});

UI.parts.tbar = titlebar;
UI.parts.side = sidebar;
UI.parts.main = () => { if (hidePlanned()) liveTabState(); return mainPart(); };
const mainPart = () => html`<main class="main" id="main" data-scroll="${"main-" + S.screen + "-" + (S.screen === "chat" ? curChat || "" : "")}" ${S.screen === "chat" ? html`data-bottom` : ""}>${banners()}${(UI.screens[S.screen] || UI.screens.home || missing)()}</main>`;
UI.parts.drawer = drawer;
UI.parts.sbar = statusbar;
UI.parts.over = overlays;
/** In a build without Planned parts: a screen's tab that points at a planned tab falls back to its first live one. */
function liveTabState() {
  for (const t of Object.values(UI.sideTabs)) if (t && t.key && Array.isArray(t.tabs) && S[t.key] != null) S[t.key] = liveTab(t.tabs, S[t.key]);
  if (plannedOut("screens", S.screen)) S.screen = "home";
}
const missing = () => html`<div class="ph"><h2>Not here yet</h2><p class="sub">This screen isn't available yet.</p></div>`;

// ── popovers that belong to the shell ──
UI.pops.sharemenu = () => {
  const sh = sharing();
  return html`<div class="gh">${sh.long}</div>
    ${sh.state === "stopping" ? ""
      : sh.state === "paused" ? html`<button class="mi" data-act="shareResume">${ic("share")}Resume sharing</button>`
      : html`<button class="mi" data-act="sharePause" data-arg="1 h">${ic("pause")}Pause for 1 hour</button>
    <button class="mi" data-act="sharePause" data-arg="tomorrow">${ic("moon")}Pause until tomorrow 8:00</button>
    <button class="mi" data-act="modal" data-arg="pauseuntil">${ic("clock")}Pause until…</button>`}
    <hr><button class="mi" data-act="go" data-arg="share">${ic("share")}Manage sharing</button><button class="mi" data-act="modal" data-arg="cardnew">${ic("ticket")}Make a card to send</button>${sh.state === "stopping"
      ? html`<button class="mi bad" data-act="stopShareNow">${ic("stop")}Stop now</button>`
      : html`<button class="mi bad" data-act="stopShare">${ic("stop")}Stop sharing</button>`}`;
};
UI.pops.feedback = () => html`
  <button class="mi" data-act="openLink" data-arg="report">${ic("bug")}Report a problem on GitHub<small>${ic("ext", "sm")}</small></button>
  <button class="mi" data-act="openLink" data-arg="known">${ic("book")}Known issues<small>${ic("ext", "sm")}</small></button>
  <button class="mi" data-act="openLink" data-arg="discord">${ic("users")}Ask on Discord<small>${ic("ext", "sm")}</small></button>
  <hr><button class="mi" data-act="openLink" data-arg="sponsor">${ic("heart")}Sponsor OpenHydra on GitHub<small>${ic("ext", "sm")}</small></button>
  ${plannedInline(html`<button class="mi">${ic("chat")}Send feedback…</button>`, "An in-app feedback form is planned")}`;
UI.pops.chatmenu = (id) => html`<button class="mi" data-act="renameChat" data-arg="${id}">${ic("edit")}Rename</button>
  <button class="mi" data-act="pop" data-arg="${"chatexport|" + id + "|260"}" data-keep>${ic("dl")}Export…</button>
  <button class="mi bad" data-act="deleteChat" data-arg="${id}">${ic("trash")}Delete</button>`;

// ── keyboard: Right and Left on a focused sidebar row expand and collapse it ──
UI.keys.push((e) => {
  if ((e.key !== "ArrowRight" && e.key !== "ArrowLeft") || e.metaKey || e.ctrlKey || e.altKey || e.shiftKey || S.rail) return false;
  const t = e.target;
  if (!t || typeof t.matches !== "function" || !t.matches(".side .nvrow > .nv")) return false;
  const id = t.dataset.arg;
  if (!sideItems(id)) return false;
  S.sideOpen = { ...(S.sideOpen || {}), [id]: e.key === "ArrowRight" };
  return true;
});

// ── keyboard: ⌘ 1 … 9 and ⌘ 0 jump to a section (Ctrl on Windows and Linux) ──
UI.keys.push((e) => {
  if (e.isComposing || e.shiftKey || e.altKey) return false;
  if (S.os === "mac" ? !e.metaKey || e.ctrlKey : !e.ctrlKey || e.metaKey) return false;
  if (!/^[0-9]$/.test(e.key || "")) return false;
  const id = SECTIONS[e.key === "0" ? 9 : +e.key - 1];
  if (!id) return false;
  go(id);
  return true;
});

// ── search and actions (⌘K) ──
// Themes by name: "dark", "light" or "system" finds the one that sets it directly.
const THEMES = [["sun", "Use the light theme", "setTheme", "light", "", "light mode appearance"], ["moon", "Use the dark theme", "setTheme", "dark", "", "dark mode night appearance"], ["monitor", "Match the system theme", "setTheme", "system", "", "system automatic appearance"]];
/** The palette's results, in the order shown: { h: heading, act, arg, m: the row's content }. */
function paletteItems() {
  const q = (S.palq || "").trim().toLowerCase(), m = mod(), sh = sharing();
  // [icon, label, action, argument, shortcut, more words it is found by]
  const navs = [["chat", "New chat", "newChat", "", m + " N"], ["compass", "Go to Models", "go", "models"], ["image", "Go to Create", "go", "create"], ["ticket", "Go to Cards", "go", "cards"], ["plug", "Go to Connect tools", "go", "connect"], ["share", "Go to Share models", "go", "share"], ["users", "Go to Private groups", "go", "groups"], ["cpu", "Go to Engines", "go", "engines"], ["wallet", "Go to Wallet and usage", "go", "wallet"], ["pulse", "Go to Network", "go", "network"], ["gear", "Go to Settings", "go", "prefs", m + " ,"]];
  const acts = [["copy", "Copy the API address", "copyEndpoint", ""], ["upl", "Add a card someone sent you…", "modal", "cardadd"], ["ticket", "Make a card to send…", "modal", "cardnew"],
    ...(sh.state === "off" ? [["share", "Share this device…", "shareStart", ""]]
      : sh.state === "stopping" ? [["stop", "Stop sharing now", "stopShareNow", ""]]
      : [sh.state === "paused" ? ["share", "Resume sharing", "shareResume", ""] : ["pause", "Pause sharing for 1 hour", "sharePause", "1 h"], ["stop", "Stop sharing", "stopShare", ""]]),
    ...(q ? THEMES : []), ["sun", "Switch theme", "theme", "", "", "dark light system mode appearance"], ["book", "Take the tour", "startTour", ""], ["layers", (S.adv ? "Hide" : "Show") + " advanced details", "toggleAdv", ""], ...UI.cmd];
  const hit = (a) => !q || (a[1] + " " + (a[5] || "")).toLowerCase().includes(q);
  const row = (a) => html`${ic(a[0])}${a[1]}${a[4] ? html`<small>${kbd(a[4])}</small>` : ""}`;
  const out = [];
  if (q) {
    for (const id of sessionOrder.filter((id) => sessions[id] && (sessions[id].t || "").toLowerCase().includes(q)).slice(0, 8)) out.push({ h: "Chats", act: "openChat", arg: id, m: html`${ic("chat")}${sessions[id].t}` });
    for (const id of netModels().filter((id) => id.toLowerCase().includes(q)).slice(0, 8)) out.push({ h: "Models", act: "useModel", arg: id, m: html`${mlogo(id, "sm")}${mname(id)}<small>Chat with it</small>` });
  }
  for (const a of acts.filter(hit)) out.push({ h: "Actions", act: a[2], arg: a[3] || "", m: row(a) });
  for (const a of navs.filter(hit)) out.push({ h: "Go to", act: a[2], arg: a[3] || "", m: row(a) });
  return out;
}
UI.modals.palette = () => {
  const items = paletteItems();
  // What Enter runs, and what a click on row i runs: the rows as drawn.
  UI.palItems = items.map((it) => [it.act, it.arg]);
  const sel = Math.max(0, Math.min(+S.palSel || 0, items.length - 1));
  return html`<div class="scrim palscrim" data-act="close"><div class="pal" data-ek="palette" role="dialog" aria-label="Search and actions" data-scroll="pal">
    <input id="palq" data-bind="palq" data-filter data-input="palInput" data-autofocus value="${S.palq || ""}" placeholder="Search chats, models and actions…" aria-label="Search" autocomplete="off" spellcheck="false">
    ${items.map((it, i) => html`${i === 0 || items[i - 1].h !== it.h ? html`<div class="palh">${it.h}</div>` : ""}<button class="mi ${i === sel ? "sel" : ""}" data-act="palRun" data-arg="${i}">${it.m}</button>`)}
    ${items.length ? "" : html`<div class="empty palempty">Nothing matches “${S.palq}”.</div>`}</div></div>`;
};
// Up and Down move the highlight; Enter runs it.
UI.keys.push((e) => {
  if (S.modal?.name !== "palette" || e.isComposing) return false;
  const n = (UI.palItems || []).length;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    if (n) { S.palSel = ((Math.min(+S.palSel || 0, n - 1)) + (e.key === "ArrowDown" ? 1 : -1) + n) % n; S._palScroll = true; }
    return true;
  }
  if (e.key === "Enter" && !e.shiftKey && e.target?.id === "palq") {
    if (n) runAndRender("palRun", String(Math.min(+S.palSel || 0, n - 1)));
    return true;
  }
  return false;
});
// The highlighted row stays in view as it moves.
UI.after.push((win) => {
  if (!S._palScroll) return;
  S._palScroll = false;
  const el = win.querySelector?.(".pal .mi.sel");
  if (el) try { el.scrollIntoView({ block: "nearest" }); } catch { /* no layout */ }
});

// ── the tour (shown after the first answer, never over the first question) ──
UI.tourSteps = [
  ["Ask anything", "Your question goes to a model on a device you have reason to trust: your own first, then cards you added, then peers with a good record. The line under each answer says which model answered and where.", "t1"],
  ["Choose a model yourself", "Open the model menu to pick one. Each row shows its size, speed and how far it has been checked.", "t2"],
  ["Cards bring models to you", "Someone can send you a card for their model: a link or a file. Add it and it shows up in your model list.", "t3"],
  ["Share when you like", "Your device can answer for others too. You choose the model and who can use it.", "t4"],
  ["Use it from your tools", "Claude Code, Codex and others can use the network through the local API. One click connects them.", "t5"],
];
/** A coach card: its title and one sentence, "n of total", and its buttons. The tour's and a guide's. */
function coachCard({ cls, ek, mark, title, body, n, total, left, next }) {
  return html`<div class="coach ${cls}" data-ek="${ek}" ${mark}><b>${title}</b><p>${body}</p><div class="row nw"><span class="coachn">${n} of ${total}</span><span class="grow"></span>${left}${next}</div></div>`;
}
UI.tourCard = () => {
  const t = UI.tourSteps[S.tour - 1]; if (!t) return "";
  return coachCard({ cls: t[2], ek: "tour-" + S.tour, mark: html`data-tour="${t[2]}"`, title: t[0], body: t[1], n: S.tour, total: UI.tourSteps.length,
    left: S.tour > 1 ? html`<button class="btn sm out" data-act="inc" data-arg="tour:-1:1:9">Back</button>` : html`<button class="btn sm out" data-act="set" data-arg="tour=0">Skip</button>`,
    next: html`<button class="btn sm pri" data-act="tourNext">${S.tour === UI.tourSteps.length ? "Done" : "Next"}</button>` });
};

// ── short guides (18 Dec 2026): the tour's cards, for a named flow of steps (UI.flows) ──
// S.flow = { name, i }: step i of UI.flows[name], each { go, at, side, align, title, body } (see
// nudges.js). A guide only points and says: the person does the pressing. It never starts over a
// dialog, Settings or the tour, and ends when one opens; it ends on Escape, Close, its last step,
// and when what its step points at isn't on screen (a tab a private deployment doesn't have, a
// control a narrow window hides), after a short wait for a screen that is still reading.
export const FLOW_WAIT_MS = 1500;
const flowNow = () => { const st = S.flow && UI.flows[S.flow.name]; return st && st[S.flow.i] ? st[S.flow.i] : null; };
/** Something a guide never shows over: a dialog, a confirmation, Settings, the tour. */
const flowBlocked = () => !!(S.modal || S.confirm || S.settingsOpen || S.tour);
let lostAt = 0, lostTimer = null, scrolledTo = "";
/** Go to the screen step `i` is on (the last one with a `go`, up to it), and look for its control afresh. */
function flowGo(i) {
  const st = UI.flows[S.flow.name];
  S.flow = { name: S.flow.name, i };
  for (let k = i; k >= 0; k--) if (st[k].go) { UI.acts.go(st[k].go); break; }
  lostAt = 0; scrolledTo = "";
}
/** Start the guide `name` at its first step. False (and nothing changes) over a dialog or the tour, or for one with no steps. */
export function startFlow(name) {
  const st = UI.flows[name];
  if (!Array.isArray(st) || !st.length || flowBlocked()) return false;
  S.pop = null; S.drawer = null; S.flow = { name, i: 0 };
  flowGo(0);
  return true;
}
UI.startFlow = startFlow;
/** The guide ends. `why` "lost": what it pointed at isn't on screen, and it says so. */
export function endFlow(why = "") {
  if (!S.flow) return;
  S.flow = null; lostAt = 0; scrolledTo = "";
  if (lostTimer) { clearTimeout(lostTimer); lostTimer = null; }
  if (why === "lost") toast("The guide stopped: what it points at isn't on this screen.");
}
UI.flowCard = () => {
  const t = flowNow(); if (!t) return "";
  // A dialog, Settings or the tour opened: the guide gives way, for good.
  if (flowBlocked()) { S.flow = null; return ""; }
  const n = S.flow.i + 1, total = UI.flows[S.flow.name].length;
  return coachCard({ cls: "flow", ek: "flow-" + S.flow.name + "-" + n, mark: html`data-flow="${S.flow.name + ":" + S.flow.i}" role="region" aria-label="${"Guide, step " + n + " of " + total}"`,
    title: t.title, body: t.body, n, total,
    left: html`<button class="btn sm out" data-act="flowEnd">Close</button>${n > 1 ? html`<button class="btn sm out" data-act="flowBack">Back</button>` : ""}`,
    next: html`<button class="btn sm pri" data-act="flowNext">${n === total ? "Done" : "Next"}</button>` });
};

// Each card sits beside what it describes, never over it, and inside the window. Measured after
// each paint (and on resize), since where things are depends on the screen and the window's size.
const TOUR_AT = {
  t1: { at: ".main .ask", side: "below" },
  t2: { at: ".main .ask .mpick", side: "below", below: ".main .ask" },
  t3: { at: '.side .nv[data-arg="cards"]', side: "right" },
  t4: { at: '.tbar [data-act="shareStart"], .tbar [data-arg^="sharemenu"]', side: "below", align: "right" },
  t5: { at: '.side .nv[data-arg="connect"]', side: "right" },
};
/**
 * Where a tour card goes: { left, top } in the window, for the card's size `card` { w, h }, the
 * window's size `win` { w, h }, the target's box `t` and, for a card placed under a larger box than
 * its target (the model button inside the question box), that box `y`. Boxes are
 * { left, top, right, bottom } relative to the window. Below (or above when there is no room) for
 * side "below"; to the right (or left) for side "right". Always inside the window.
 */
export function placeCoach(spec, t, y, card, win) {
  const M = 8, G = 12;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
  let left, top;
  if (!t) { left = (win.w - card.w) / 2; top = (win.h - card.h) / 2; }
  else if (spec.side === "right") {
    left = t.right + G;
    if (left + card.w > win.w - M && t.left - G - card.w >= M) left = t.left - G - card.w;
    top = (t.top + t.bottom) / 2 - card.h / 2;
  } else {
    const box = y || t;
    left = spec.align === "right" ? t.right - card.w : t.left;
    top = box.bottom + G;
    if (top + card.h > win.h - M && box.top - G - card.h >= M) top = box.top - G - card.h;
  }
  return { left: Math.round(clamp(left, M, Math.max(M, win.w - card.w - M))), top: Math.round(clamp(top, M, Math.max(M, win.h - card.h - M))) };
}
/**
 * Place the coach card that is showing beside what it points at. A guide's step whose control isn't
 * on screen (absent, or drawn with no size) hides its card and waits FLOW_WAIT_MS for it (a screen
 * still reading), then ends. Its control is scrolled into view once per step. `now` for tests.
 */
export function placeTour(win, now = Date.now()) {
  const el = win?.querySelector?.(".coach[data-tour], .coach[data-flow]"); if (!el) return;
  const flow = el.dataset.flow != null ? flowNow() : null;
  const spec = flow ? { side: flow.side || "below", align: flow.align, at: flow.at } : TOUR_AT[el.dataset.tour]; if (!spec) return;
  const w = win.getBoundingClientRect();
  const find = (sel) => {
    const n = sel && win.querySelector(sel); if (!n) return null;
    const r = n.getBoundingClientRect(); return !r.width && !r.height ? null : n;
  };
  const rel = (sel) => {
    const n = find(sel); if (!n) return null;
    const r = n.getBoundingClientRect();
    return { left: r.left - w.left, top: r.top - w.top, right: r.right - w.left, bottom: r.bottom - w.top };
  };
  if (flow) {
    const n = find(spec.at);
    if (!n) {
      el.style.visibility = "hidden";
      if (!lostAt) lostAt = now;
      if (now - lostAt >= FLOW_WAIT_MS) { endFlow("lost"); render(); return; }
      if (!lostTimer) lostTimer = setTimeout(() => { lostTimer = null; placeTour(document.getElementById("win")); }, FLOW_WAIT_MS - (now - lostAt) + 20);
      return;
    }
    lostAt = 0; el.style.visibility = "";
    const key = S.flow.name + ":" + S.flow.i;
    if (scrolledTo !== key) { scrolledTo = key; try { n.scrollIntoView({ block: "nearest" }); } catch { /* no layout */ } }
  }
  const c = el.getBoundingClientRect();
  const p = placeCoach(spec, rel(spec.at), rel(spec.below), { w: c.width || 300, h: c.height || 180 }, { w: w.width, h: w.height });
  Object.assign(el.style, { left: p.left + "px", top: p.top + "px", right: "auto", bottom: "auto" });
}
UI.after.push((win) => placeTour(win));
addEventListener("resize", () => placeTour(document.getElementById("win")));

// ── actions ──
const LINKS = { report: () => reportUrl(boot.version), known: () => KNOWN_ISSUES_URL, discord: () => DISCORD_URL, sponsor: () => SPONSOR_URL, discussions: () => `${REPO}/discussions` };
function applyTheme() {
  const r = document.documentElement;
  if (S.theme === "system") r.removeAttribute("data-theme"); else r.setAttribute("data-theme", S.theme);
}
Object.assign(UI.acts, {
  // A sidebar section's chevron: show or hide its tabs (or groups). Not kept across launches.
  sideExpand: (id) => { if (!sideItems(id)) return false; S.sideOpen = { ...(S.sideOpen || {}), [id]: !(S.sideOpen && S.sideOpen[id]) }; },
  toggleRail: () => { S.rail = !S.rail; store.set("oh_rail", S.rail); },
  toggleAdv: () => { S.adv = !S.adv; store.set("oh_adv", S.adv); },
  // System, then Light, then Dark.
  theme: () => { UI.acts.setTheme({ system: "light", light: "dark", dark: "system" }[S.theme] || "system"); toast(THEME_WORDS[S.theme]); },
  // The palette opens empty, with its first result highlighted.
  palette: () => { S.palq = ""; S.palSel = 0; S.modal = { name: "palette" }; S.pop = null; S._focus = true; },
  palInput: () => { S.palSel = 0; },
  // Run row i of the palette (a click or Enter): the palette closes first, then the action runs.
  palRun: (i) => {
    const it = (UI.palItems || [])[+i];
    S.palq = ""; S.palSel = 0;
    if (S.modal?.name === "palette") S.modal = null;
    if (!it) return;
    return run(it[0], it[1]);
  },
  // Closing the chat search clears it, so no hidden filter is left on the list.
  chatSearch: () => { S.chatSearch = !S.chatSearch; if (!S.chatSearch) S.chatq = ""; },
  setTheme: (a) => {
    S.theme = a === "light" || a === "dark" ? a : "system";
    store.set("oh_theme_choice", S.theme); store.set("oh_theme", S.theme === "system" ? null : S.theme);
    applyTheme();
  },
  // The tour points at the question box: Home's Code view (s-home.js) gives way to it.
  startTour: () => { S.modal = null; S.flow = null; go("home"); S.homeCode = false; S.tour = 1; },
  tourNext: () => { S.tour = S.tour >= UI.tourSteps.length ? 0 : S.tour + 1; if (!S.tour) store.set("oh_tour_done", true); },
  flowStart: (name) => (startFlow(name) ? undefined : false),
  flowNext: () => { if (!flowNow()) return false; if (S.flow.i + 1 >= UI.flows[S.flow.name].length) endFlow(); else flowGo(S.flow.i + 1); },
  flowBack: () => { if (!flowNow() || S.flow.i === 0) return false; flowGo(S.flow.i - 1); },
  flowEnd: () => { endFlow(); },
  dismissToast: (id) => { S.toasts = S.toasts.filter((t) => t.id !== +id); },
  openLink: (a) => { const url = LINKS[a] ? LINKS[a]() : null; if (url) call("open_external", { url }).catch((e) => errorToast(`Couldn't open the link: ${e}`)); },
  copyEndpoint: async () => {
    const g = gateway();
    if (!g.on) { if (await ensureGateway()) toast("Local API started"); return; }
    try { await navigator.clipboard.writeText(g.url); } catch { /* no clipboard */ }
    toast("Copied");
  },
  netRetry: async () => { toast("Trying the network again…"); await retryNetwork(); },
  dontResume: async () => { S.resume = false; if (UI.acts.stopShare) await UI.acts.stopShare(); },
  appimageAdd: async () => { try { await call("integrate_appimage"); toast("Added to Applications"); } catch (e) { errorToast(`Couldn't add: ${e}`); } S.appimageDismissed = true; },
  appimageDismiss: () => { S.appimageDismissed = true; store.set("oh_appimage_dismissed", true); },
});

/** Read the saved look-and-feel choices and apply them (called once at start). */
export function initShell() {
  S.os = /Mac/.test(navigator.platform) ? "mac" : /Win/.test(navigator.platform) ? "win" : "linux";
  if (S.os === "linux") wireTitlebarLinux();
  S.theme = store.get("oh_theme_choice", null) || store.get("oh_theme", null) || "system";
  S.adv = !!store.get("oh_adv", false);
  S.rail = !!store.get("oh_rail", false);
  applyTheme();
  const r = document.documentElement;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  const motion = () => r.setAttribute("data-motion", reduce.matches ? "off" : "on");
  motion(); reduce.addEventListener?.("change", motion);
  // The resume notice clears itself after a short while.
  setTimeout(() => { if (S.resume) { S.resume = false; render(); } }, 18000);
}
