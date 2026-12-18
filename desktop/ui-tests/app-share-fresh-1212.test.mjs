// 12 Dec 2026, after the third Linux run (docs/live-test-2026-12-11-run3/linux8-L8.md, findings 1 and 2;
// linux7-L7.md finding 4).
// 1. Share / Try again reads the engines (and `engine_services`) again on EVERY press before deciding,
//    not only when the page's 10 s-old list has no models: pressed just after the Ollama system
//    service is stopped, the old list still showed its model, so the helper was started (and the
//    native "Start sharing?" sheet could appear) for a start that could only fail with exit 78, and
//    "You're sharing 0 models" showed before "Sharing couldn't start". A press waits for one quick
//    read; the Share buttons are disabled meanwhile, the title bar's too, and a second press starts
//    nothing more.
// 2. After a successful start and before the helper's first announcement, the provider's share view
//    is the agent's empty default (nothing listed yet), so the Share screen said "You're sharing 0
//    models" and the title bar "0 models shared" for a few seconds. The backend now says whether the
//    view is the provider's own yet (`status_snapshot().share_known`); until it is, sharing reads as
//    starting ("Sharing is starting", "Starting up…"), never "0 models".
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-share-fresh-1212.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

const STOPPED = "Ollama is installed on this computer as a system service, and that service is stopped. OpenHydra doesn't start a second copy of Ollama beside it.";
const STARTING = "Ollama runs on this computer as a system service, which is starting. It shows as running once it answers.";
const LINUX = { os: "linux", arch: "x86_64", cpu: "AMD EPYC", ram_bytes: 34359738368, gpus: [] };
const MAC = { os: "macos", arch: "aarch64", cpu: "Apple M1", ram_bytes: 8589934592, gpus: [{ name: "Apple M1 (7-core GPU)", vram_bytes: 8589934592, unified: true }] };
// One model shared with everyone (consent recorded), so a listed provider says "1 model".
const ONE = { version: 3, mode: "list", models: ["tinyllama:latest"], default_scope: "global", default_global_consent: 1, global_consent: { "tinyllama:latest": 1 }, scopes: {}, swarms: {} };

/**
 * Sharing off, set up once (confirmed), Ollama answering with its models and the page's list read
 * then. `svc`: its system service as `engine_services` says ("active": up and answering; null: none).
 */
async function setup({ system = LINUX, svc = "active", screen = "share" } = {}) {
  mk.systemInfo = system; live.boot.system = system;
  mk.ollamaService = svc; mk.installedEngines = ["ollama"]; mk.runningEngines = svc ? [] : ["ollama"]; mk.deletedModels = [];
  mk.provider = false; mk.engineNotStarted = false; mk.sharingConfirmed = true; mk.sharePolicy = ONE;
  mk.notListed = false; mk.enginesDelay = 0; mk.otherModels = undefined;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
  S.screen = screen; S.shareTab = "overview"; S.toasts = []; S.modal = null; S.shareBlocked = false;
  assert.ok(live.sharing().state === "off");
  mk.callLog = [];
}
const sharePage = () => plain(str(UI.screens.share()));
const titleBar = () => plain(str(UI.parts.tbar()));
const calls = (cmd) => (mk.callLog || []).filter(([c]) => c === cmd).length;
const reread = async () => { await live.refreshState(); await live.refreshStatus(); };
async function stopSharing() { mk.provider = false; mk.notListed = false; mk.enginesDelay = 0; await reread(); }

test("stale list, service just stopped: Share says why, the helper isn't started and no sheet is asked for", async () => {
  for (const screen of ["share", "chat"]) {   // the Share screen's button, and the title bar's on another screen
    await setup({ screen });
    assert.ok(live.sharing().state === "off");
    // `systemctl stop ollama`: the page's list (read before) still shows Ollama's models.
    mk.ollamaService = "stopped";
    await UI.acts.shareStart();
    assert.equal(calls("start_provider"), 0, `${screen}: start_provider is never called (it could only end with exit 78)`);
    assert.equal(mk.provider, false);
    assert.equal(S.modal, null, "no share dialog");
    assert.equal(S.screen, "share", screen);
    assert.equal(calls("engine_services"), 1, "the service was read on the press");
    const page = sharePage();
    assert.ok(page.includes("Sharing couldn't start") && page.includes(STOPPED), page.slice(0, 3000));
    assert.ok(page.includes("Start the service with this command, then press Try again."));
    assert.ok(!/sharing 0 models|0 models shared/.test(page + titleBar()), "never “0 models”");
    // Try again, still stopped: the same, nothing started.
    await UI.acts.shareStart();
    assert.equal(calls("start_provider"), 0);
    assert.ok(sharePage().includes(STOPPED));
  }
});

test("stale list, service restarting: “Sharing couldn't start yet”, nothing started", async () => {
  await setup();
  mk.ollamaService = "running";   // systemd says running, Ollama doesn't answer yet; the list is from before
  await UI.acts.shareStart();
  assert.equal(calls("start_provider"), 0);
  const page = sharePage();
  assert.ok(page.includes("Sharing couldn't start yet") && page.includes(STARTING), page.slice(0, 3000));
});

test("models present: sharing starts as before, after one quick read of the engines (Linux and Mac)", async () => {
  for (const [system, svc] of [[LINUX, "active"], [MAC, null]]) {
    await setup({ system, svc });
    await UI.acts.shareStart();
    assert.equal(calls("start_provider"), 1, system.os);
    assert.equal(mk.provider, true, system.os);
    assert.equal(S.modal, null, "no share dialog: it was confirmed before");
    // One extra read, no more: the engines, the installed list and the services, once each.
    assert.equal(calls("detect_engines_now"), 1, system.os);
    assert.equal(calls("installed_engines"), 1, system.os);
    assert.equal(calls("engine_services"), 1, system.os);
    // The read came before the start.
    const order = mk.callLog.map(([c]) => c);
    assert.ok(order.indexOf("detect_engines_now") < order.indexOf("start_provider"), order.join(" "));
    await stopSharing();
  }
});

test("while a press reads the engines, the Share buttons are disabled; a second press (title bar) starts nothing more", async () => {
  for (const screen of ["share", "chat"]) {
    await setup({ system: MAC, svc: null, screen });
    mk.enginesDelay = 30;
    const first = UI.acts.shareStart();
    await new Promise((r) => setTimeout(r, 5));   // mid-read
    const bar = titleBar();
    assert.ok(/<button[^>]*data-act="shareStart"[^>]*disabled/.test(bar), `${screen}: title bar button disabled during the read: ${bar.slice(0, 1500)}`);
    if (screen === "share") assert.ok(/<button[^>]*data-act="shareStart"[^>]*disabled/.test(sharePage()), "the Share screen's button too");
    const second = UI.acts.shareStart();
    await Promise.all([first, second]);
    // Pressed again the moment the first press is done (the button may still be drawn).
    await UI.acts.shareStart();
    assert.equal(calls("start_provider"), 1, `${screen}: one start`);
    assert.equal(mk.provider, true);
    assert.ok(!/<button[^>]*data-act="shareStart"/.test(titleBar()), "the title bar shows sharing, not Share, once it started");
    await stopSharing();
  }
});

test("after the start and before the first announcement: “Sharing is starting”, never “0 models”", async () => {
  await setup({ system: MAC, svc: null });
  mk.notListed = true;   // the helper runs and its gate answers; its share view is still the empty default
  await UI.acts.shareStart();
  await reread();
  assert.equal(mk.provider, true);
  const sh = live.sharing();
  assert.equal(sh.state, "warming");
  assert.equal(sh.label, "Starting up…");
  const page = sharePage();
  assert.ok(page.includes("Sharing is starting") && page.includes("Getting the models ready, then listing them on the network."), page.slice(0, 2000));
  assert.ok(!/sharing 0 models|0 models shared|No model is switched on/.test(page + titleBar()), (page + titleBar()).slice(0, 3000));
  assert.ok(titleBar().includes("Starting up…"));
  // The Models tab doesn't read the empty view as "everything switched off".
  S.shareTab = "models";
  const row = str(UI.screens.share()).split("<tr>").find((r) => r.includes('data-arg="tinyllama:latest"')) || "";
  assert.ok(row && !row.includes('<span class="sm dim">Off</span>'), `the shared model isn't shown as Off: ${row.slice(0, 1500)}`);
  assert.ok(row.includes("Starting"), `it is shown as starting: ${row.slice(0, 1500)}`);
  S.shareTab = "overview";
  // The first announcement: the view is the provider's own.
  mk.notListed = false;
  await reread();
  assert.equal(live.sharing().state, "on");
  assert.ok(sharePage().includes("You're sharing 1 model"), sharePage().slice(0, 2000));
  assert.ok(titleBar().includes("Sharing 1 model"), titleBar().slice(0, 2000));
  await stopSharing();
  mk.systemInfo = null; mk.ollamaService = null; mk.installedEngines = undefined; mk.runningEngines = undefined; mk.sharePolicy = undefined;
});
