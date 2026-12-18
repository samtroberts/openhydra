// Home: the first screen is a question box and nothing blocks it. A question typed before a model
// is reachable is kept and sent when one is (./chats.js); after about 15 s with no network the
// screen says so, with Retry.
//
// The Code chip shows, in place of the question box, a card for every coding tool the app can
// connect (the same list, order, state and actions as the Connect tools screen, from s-connect.js).
// It is kept apart from S.mode, which picks the model a question goes to: choosing Code changes
// neither the model nor the composer on the Chat screen, and the network coming and going (which
// can reset S.mode) never takes the Code view away.
import { html } from "../html.js";
import { localSharedModels, displayModelName } from "../models.js";
import { S, UI, defaults } from "./core.js";
import { mname, ic, note, hopMini, plannedInline, code, copyBtn } from "./kit.js";
import { net, privateDeployment, cantReachWords } from "./live.js";
import { currentModel, privateGroupOf } from "./chats.js";
import { askBox } from "./s-chat.js";
import { toolList, freshTools, toolMark, toolName, toolBusy, runCmd, toolModels, origin, keyPath } from "./s-connect.js";

const STARTS = ["Explain how tides work", "Draft a polite reply to a late invoice", "Write a Python script that renames photos by date", "Plan three days in Hampi"];

defaults({ homeCode: false });

// The mode chips run setMode (s-chat.js). Code is handled here; any other chip leaves the Code view
// and then does what it always did.
const baseSetMode = UI.acts.setMode;
UI.acts.setMode = (k, e, el) => {
  if (k === "code") { S.homeCode = true; return; }
  S.homeCode = false;
  return baseSetMode ? baseSetMode(k, e, el) : undefined;
};
// A new chat starts at the question box.
const baseNewChat = UI.acts.newChat;
if (baseNewChat) UI.acts.newChat = (...a) => { S.homeCode = false; return baseNewChat(...a); };
// So does "Chat with it" (a model's details, or the palette while Home shows the Code view): it
// says "Chatting with …", so the question box must be there.
const baseUseModel = UI.acts.useModel;
if (baseUseModel) UI.acts.useModel = (...a) => { S.homeCode = false; return baseUseModel(...a); };
// Leaving Home leaves the Code view: coming back (or New chat) shows the question box.
UI.after.push(() => { if (S.homeCode && S.screen !== "home") S.homeCode = false; });

const SEE = /^see\s+(https?:\/\/\S+?)[.,]?$/i;

/** One coding tool on Home: its mark, its name, its state in words, and what can be done now. */
function codeCard(st) {
  const k = st.key, name = toolName(st), dis = toolBusy(k) ? html`disabled` : "";
  const head = (dot, state) => html`<div class="row nw">${toolMark(st)}<b class="grow">${name}</b></div><div class="row tight sm"><span class="dot ${dot}"></span>${state}</div>`;
  if (st.config_error) {
    return html`<div class="panel pad col" data-tool-card="${k}">${head("bad", "Its settings file can't be read")}
      <span class="sm sub">Fix <span class="mono">${st.config_path || "the file"}</span>, then check again.</span>
      <div class="row tight" style="margin-top:auto"><button class="btn sm gh" data-act="toolFix" data-arg="${k}">Check again</button></div></div>`;
  }
  if (st.connected) {
    const models = toolModels(st);
    const uses = !models.length ? "" : st.single_model
      ? html` <span class="sub">· uses ${mname(models[0])}</span>`
      : html` <span class="sub">· models: ${models.map((m, i) => html`${i ? ", " : ""}${mname(m)}`)}</span>`;
    const cmd = runCmd(st);
    return html`<div class="panel pad col" data-tool-card="${k}">${head("", html`<b style="font-weight:500">Connected</b>${uses}`)}
      ${cmd ? html`<span class="sm sub">Start it from a terminal:</span>${code(cmd, true)}` : html`<span class="sm sub">Open ${name} as usual: it reads its settings.</span>`}
      <div class="row tight" style="margin-top:auto"><span class="grow"></span><button class="btn sm gh bad" data-act="toolDisconnect" data-arg="${k}" ${dis}>${toolBusy(k) ? "Working…" : "Disconnect"}</button></div></div>`;
  }
  if (st.installed) {
    return html`<div class="panel pad col" data-tool-card="${k}">${head("info", "Installed, not connected")}
      <div class="row tight" style="margin-top:auto"><button class="lnk sm" data-act="toolPlan" data-arg="${k}">See what changes</button><span class="grow"></span><button class="btn sm pri" data-act="toolConnectApply" data-arg="${k}" ${dis}>${toolBusy(k) ? "Connecting…" : "Connect"}</button></div></div>`;
  }
  // Not installed: how to get it, then Check again. The address of a "see https://…" hint is shown
  // as text (the app opens only the few addresses it knows).
  const hint = String(st.install_hint || "").trim(), see = SEE.exec(hint);
  const how = see ? html`<span class="sm">Get it from <span class="mono" style="overflow-wrap:anywhere">${see[1]}</span>, then check again.</span>`
    : hint ? html`<span class="sm sub">Install it with this command, then check again:</span>${code(hint, true)}`
    : html`<span class="sm">Install ${name}, then check again.</span>`;
  const forMe = plannedInline(html`<button class="btn sm out">Install for me</button>`, "Installing other makers' tools from inside the app isn't built yet");
  return html`<div class="panel pad col" data-tool-card="${k}">${head("off", "Not installed")}${how}
    <div class="row tight" style="margin-top:auto">${forMe}<span class="grow"></span><button class="btn sm out" data-act="toolFound" data-arg="${k}">Check again</button></div></div>`;
}

/** Home's Code view: what connecting does, a card per tool, and where the rest lives. */
function codeView() {
  freshTools();
  const t = toolList();
  const grid = !t.ready
    ? html`<div class="row tight sm sub"><span class="spin"></span> Looking for coding tools on this computer…</div>`
    : !t.list.length
    ? note("bad", "warn", html`<b>Couldn't look for your coding tools.</b> ${t.err ? html`<span class="mono xs">${t.err}</span>` : "No tools were reported."}`, html`<button class="btn sm out" data-act="toolsReload">Retry</button>`)
    : html`<div class="gauto" style="grid-template-columns:repeat(auto-fill,minmax(240px,1fr));width:min(820px,100%)">${t.list.map(codeCard)}</div>`;
  const addr = origin() + "/v1", kp = keyPath();
  return html`<div class="col tight" style="width:min(820px,100%);align-items:center;text-align:center"><h3>Use OpenHydra from your coding tool</h3>
      <span class="sm sub">Connecting adds an OpenHydra entry to the tool's settings, so the tool asks models on the network through this app. Disconnect takes it out again.</span></div>
    ${grid}
    <div class="col tight sm sub" style="width:min(820px,100%);align-items:center;text-align:center">
      <button class="lnk" data-act="go" data-arg="connect">More options in Connect tools</button>
      <span class="row tight" style="justify-content:center">Local address <code class="code one">${addr}</code>${copyBtn(addr)}</span>
      <span>The key is kept in <span class="mono">${kp}</span>, readable only by your account. Tools you connect here are given it for you.</span></div>`;
}

UI.screens.home = () => {
  const n = net().state, priv = privateDeployment(), codeOn = !!S.homeCode;
  const cancel = html`<button class="btn sm gh" data-act="set" data-arg="queued=null">Cancel</button>`;
  // Kept while the network comes up; sent by chats.js the moment a model is reachable.
  const wait = S.queued && n !== "offline"
    ? note("warn", "clock", html`<b>Kept. We'll send it the moment a model is reachable.</b><br><i class="sub">${S.queued}</i>`, cancel) : "";
  const off = n === "offline"
    ? note("bad", "warn", html`<b>Can't reach the network.</b><br>${cantReachWords()} ${S.queued ? html`Your question is kept: <i>${S.queued}</i> ` : ""}${localSharedModels().length ? "Models on this computer still work." : ""}`, html`${S.queued ? cancel : ""}${privateDeployment() ? html`<button class="btn sm out" data-act="go" data-arg="prefs|prefTab=network">Open settings</button>` : ""}<button class="btn sm out" data-act="netRetry">Retry</button>`) : "";
  const pressed = (k) => (k === "code" ? codeOn : !codeOn && S.mode === k);
  const mode = (k, i, l) => html`<button class="chip" aria-pressed="${pressed(k) ? "true" : "false"}" data-act="setMode" data-arg="${k}">${ic(i, "sm")}${l}</button>`;
  const group = privateGroupOf(currentModel());
  const who = group
    ? "Your question goes only to computers in your private groups. Their owners can read it."
    : priv
    ? "Your question is answered by another computer in your private deployment, which can read it."
    : "Your question is answered by another person’s computer, which can read it.";
  const ask = codeOn ? codeView() : html`${askBox("hp", "Ask anything…")}
    ${(n === "connecting" || n === "starting") && !S.queued ? html`<div class="row sm sub">${hopMini()}Connecting to the network. Models appear as computers are found…</div>` : ""}
    ${S.mode === "chat" ? html`<div class="row starts" style="justify-content:center;gap:8px;max-width:760px">${STARTS.map((s) => html`<button class="chip" data-act="starter" data-arg="${s}">${s}</button>`)}</div>` : ""}`;
  return html`<div class="home">
    <span class="logo-wrap ${n === "connecting" || n === "starting" ? "connecting" : ""}"><img src="/logo-mark.png" alt="" width="48" height="48"></span>
    <h2>${priv ? "Chat with your organisation’s models." : "Chat with AI models people share."}</h2>
    <p class="lede">${priv ? "Your questions stay inside your private deployment." : "No account. Free to use."}</p>
    ${wait}${off}
    <div class="modes">${mode("chat", "chat", "Chat")}${mode("code", "code", "Code")}${mode("image", "image", "Image")}${mode("audio", "music", "Audio")}${mode("video", "video", "Video")}</div>
    ${ask}
    <p class="privacy">${ic("lock")}<span>${who} <button class="lnk" data-act="modal" data-arg="howitworks">How this works</button></span></p>
    <div class="doors">
      <button class="door" data-act="shareStart"><span class="dic">${ic("share")}</span><b>Share this computer</b><small>Let others use a model you run. You get a card to send.</small></button>
      <button class="door" data-act="modal" data-arg="cardadd"><span class="dic">${ic("ticket")}</span><b>Add a card</b><small>Someone sent you a link or a file for their model.</small></button>
      <button class="door" data-act="go" data-arg="connect"><span class="dic">${ic("term")}</span><b>Use it from my tools</b><small>Claude Code, Codex, scripts. One address, one key.</small></button>
    </div></div>`;
};
