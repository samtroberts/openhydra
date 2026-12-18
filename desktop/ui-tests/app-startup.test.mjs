// Start-up asks for the first state at once: a slow or failing hardware probe (system_info; on
// Windows it started PowerShell twice) never holds back the saved settings. Against the preview's
// stand-in backend. Run with `node --test desktop/ui-tests/app-startup.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const st = await import("../ui/state.js");
const mk = globalThis.window.__ohMock;
const str = (m) => markupString(html`${m}`);
const settle = async (n = 20) => { for (let i = 0; i < n; i++) await new Promise((r) => setTimeout(r, 0)); };
const settings = () => { S.settingsOpen = true; S.prefTab = "general"; return str(UI.settingsSheet()); };

test("the first get_state is asked for at once, before a hardware probe that never answers; Settings shows the saved settings", async () => {
  assert.equal(st.state, null, "nothing read yet");
  assert.match(settings(), /Loading your settings…/);
  mk.systemInfoHang = true; mk.callLog = [];
  const run = live.startLive();
  await settle();
  const calls = mk.callLog.map(([c]) => c);
  assert.ok(calls.includes("system_info"), "the probe was asked for");
  assert.ok(calls.indexOf("get_state") > -1, "get_state was asked for although the probe hasn't answered");
  assert.equal(calls[0], "get_state", "and first");
  assert.ok(st.state?.settings, "the first state arrived");
  assert.doesNotMatch(settings(), /Loading your settings…/, "Settings shows the saved settings");
  assert.equal(live.boot.system ?? null, null, "the hardware is simply not known yet");
  await run;
  assert.ok(mk.callLog.some(([c]) => c === "detect_engines_now"), "the rest of start-up went on");
  S.settingsOpen = false; delete mk.systemInfoHang;
});

test("a failing hardware probe doesn't block or break start-up; one that answers later is drawn when it does", async () => {
  mk.systemInfoFail = true; mk.callLog = [];
  await live.startLive();
  assert.ok(mk.callLog.some(([c]) => c === "get_state"));
  assert.equal(live.boot.system ?? null, null);
  delete mk.systemInfoFail;
  mk.systemInfo = { os: "windows", arch: "x86_64", cpu: "AMD EPYC 7R13 Processor", ram_bytes: 17179869184, gpus: [] };
  await live.startLive(); await settle();
  assert.equal(live.boot.system?.cpu, "AMD EPYC 7R13 Processor");
  delete mk.systemInfo;
});
