// 12 Dec 2026, after the second Linux run (docs/live-test-2026-12-11-run3/linux7-L7.md, findings 1–3).
// On Linux, where Ollama is installed as a system service, OpenHydra never starts a second Ollama.
// 1. "Share this computer" with the service stopped shows why on the Share screen ("Sharing couldn't
//    start", the reason, the command, Try again) instead of sending the person to Engines with "No
//    local models found". The reason comes from `engine_services` (the same words the helper's exit
//    78 gives); the helper isn't started, since it could only fail the same way.
// 2. Share / Try again reads the engines again at once before deciding (the list is otherwise read
//    every 10 s): a service that has just started is shared at once; one still starting is said to
//    be starting, on the Share screen.
// 3. "Resuming your shared models…" goes as soon as the helper has ended (or sharing is confirmed),
//    not only after its 18 s timer.
// No service (macOS, Windows, a Linux without the unit) and no engine at all: as before.
// Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-share-service-1212.test.mjs`.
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
const CMD = "sudo systemctl start ollama";
const NO_MODELS = "No local models found — start or install an engine to share";
const LINUX = { os: "linux", arch: "x86_64", cpu: "AMD EPYC", ram_bytes: 34359738368, gpus: [] };
const MAC = { os: "macos", arch: "aarch64", cpu: "Apple M1", ram_bytes: 8589934592, gpus: [{ name: "Apple M1 (7-core GPU)", vram_bytes: 8589934592, unified: true }] };
const ALL = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };

/** Sharing off, already set up once (confirmed, "share everything"), Ollama installed and not answering, its service `svc`. */
async function setup({ system = LINUX, svc = "stopped", notStarted = false, screen = "share" } = {}) {
  mk.systemInfo = system; live.boot.system = system;
  mk.ollamaService = svc; mk.installedEngines = ["ollama"]; mk.runningEngines = []; mk.deletedModels = [];
  mk.provider = false; mk.engineNotStarted = notStarted; mk.sharingConfirmed = true; mk.sharePolicy = ALL;
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
  S.screen = screen; S.shareTab = "overview"; S.toasts = []; S.modal = null;
}
const sharePage = () => plain(str(UI.screens.share()));
const toasts = () => S.toasts.map((t) => t.msg);

test("Share pressed with the service stopped: the reason on the Share screen, no jump to Engines", async () => {
  await setup();
  await UI.acts.shareStart();
  assert.equal(S.screen, "share", "stays on Share");
  assert.equal(mk.provider, false, "the helper isn't started: it could only fail the same way");
  assert.ok(!toasts().includes(NO_MODELS), toasts().join(" | "));
  const page = sharePage();
  assert.ok(page.includes("Sharing couldn't start"), page.slice(0, 3000));
  assert.ok(!page.includes("You're not sharing"));
  assert.ok(page.includes(STOPPED), page.slice(0, 3000));
  assert.ok(page.includes("Start the service with this command, then press Try again."));
  assert.ok(page.includes(`data-act="copy" data-arg="${CMD}"`), "the command can be copied");
  assert.ok(/data-act="shareStart"[^>]*>.*?Try again/.test(page), "Try again");
  const bar = plain(str(UI.parts.tbar()));
  assert.ok(bar.includes("Sharing couldn't start") && bar.includes(`title="${STOPPED}"`), bar);
  assert.equal(live.sharing().label, "Sharing couldn't start");
});

test("the title bar's Share, pressed on another screen with the service stopped, opens the Share screen with the reason", async () => {
  await setup({ screen: "chat" });
  await UI.acts.shareStart();
  assert.equal(S.screen, "share");
  assert.equal(S.shareTab, "overview");
  assert.ok(sharePage().includes(STOPPED));
});

test("before anyone presses Share, a stopped service doesn't make the Share screen say sharing failed", async () => {
  await setup();
  S.shareBlocked = false;   // as at start: nobody has pressed Share yet
  const page = sharePage();
  assert.ok(page.includes("You're not sharing") && !page.includes("Sharing couldn't start"), page.slice(0, 2000));
});

test("Try again right after the service starts: sharing starts without waiting for the 10 s read", async () => {
  await setup();
  await UI.acts.shareStart();
  assert.ok(sharePage().includes(STOPPED));
  // `systemctl start ollama`; Ollama answers. The page's list still says it isn't (no read since).
  mk.ollamaService = "active";
  assert.ok(!live.sharing().running);
  await UI.acts.shareStart();
  assert.equal(mk.provider, true, "start_provider was called on the first press after the start");
  assert.equal(S.screen, "share");
  await live.refreshState(); await live.refreshStatus();
  const page = sharePage();
  assert.ok(!page.includes("Sharing couldn't start") && !page.includes(STOPPED), page.slice(0, 2000));
  mk.provider = false;
});

test("the same after a helper that ended because the service was stopped (resumed at launch)", async () => {
  await setup({ notStarted: true });
  assert.ok(sharePage().includes(STOPPED), "the backend's reason");
  mk.ollamaService = "active";
  await UI.acts.shareStart();
  assert.equal(mk.provider, true, "Try again starts sharing");
  mk.provider = false; mk.engineNotStarted = false;
});

test("once the engine answers, an older “service is stopped” reason is no longer shown", async () => {
  await setup({ notStarted: true });
  assert.ok(sharePage().includes(STOPPED));
  mk.ollamaService = "active"; await live.refreshEngines();   // the regular read after `systemctl start`
  const page = sharePage();
  assert.ok(!page.includes(STOPPED) && !page.includes("Sharing couldn't start"), page.slice(0, 2000));
  assert.ok(page.includes("Share this computer"));
  mk.engineNotStarted = false;
});

test("Try again while the service is still starting: said plainly on the Share screen, no jump, nothing started", async () => {
  for (const notStarted of [false, true]) {
    await setup({ notStarted });
    await UI.acts.shareStart();
    mk.ollamaService = "running";   // `systemctl start` issued; Ollama doesn't answer yet
    await UI.acts.shareStart();
    assert.equal(S.screen, "share", `notStarted=${notStarted}`);
    assert.equal(mk.provider, false);
    assert.ok(!toasts().includes(NO_MODELS), toasts().join(" | "));
    const page = sharePage();
    assert.ok(page.includes("Sharing couldn't start yet"), page.slice(0, 3000));
    assert.ok(page.includes(STARTING), page.slice(0, 3000));
    assert.ok(page.includes("Give it a few seconds, then press Try again."), page.slice(0, 3000));
    assert.ok(!page.includes(STOPPED) && !page.includes(CMD), "no stale 'stopped' and no command");
    assert.ok(/data-act="shareStart"[^>]*>.*?Try again/.test(page));
    // Once it answers, the next press shares.
    mk.ollamaService = "active";
    await UI.acts.shareStart();
    assert.equal(mk.provider, true, `notStarted=${notStarted}`);
    mk.provider = false; mk.engineNotStarted = false;
  }
});

test("another engine with models: Ollama's stopped service doesn't stop sharing, and its reason goes", async () => {
  await setup();
  await UI.acts.shareStart();
  assert.ok(sharePage().includes(STOPPED));
  mk.runningEngines = ["lm-studio"]; mk.otherModels = { "lm-studio": ["qwen3-4b"] };
  await live.refreshEngines();
  assert.ok(!sharePage().includes(STOPPED) && !sharePage().includes("Sharing couldn't start"), "the reason no longer holds");
  await UI.acts.shareStart();
  assert.equal(mk.provider, true, "shared from the other engine");
  mk.provider = false; mk.otherModels = undefined;
});

test("the resume banner goes as soon as the resumed helper has ended, not after its timer", async () => {
  await setup({ svc: "stopped" });
  S.resume = undefined;
  mk.resumedOnLaunch = true; mk.engineNotStarted = true;   // resumed at launch, exited 78 at once
  await live.refreshState();
  assert.notEqual(S.resume, true, "no banner above “Sharing couldn't start”");
  assert.ok(!plain(str(UI.parts.main())).includes("Resuming your shared models"));
  mk.resumedOnLaunch = false; mk.engineNotStarted = false;
});

test("the resume banner stays while the resumed helper starts, and goes once sharing is confirmed", async () => {
  await setup({ svc: null });
  mk.runningEngines = ["ollama"]; await live.refreshEngines();
  S.resume = undefined;
  mk.resumedOnLaunch = true; mk.provider = true; mk.gateUnanswered = true;
  await live.refreshState(); await live.refreshStatus();
  assert.equal(S.resume, true, "still resuming: the helper hasn't answered");
  assert.ok(plain(str(UI.parts.main())).includes("Resuming your shared models"));
  mk.gateUnanswered = false;
  await live.refreshStatus();
  assert.equal(S.resume, false, "it answered: sharing is confirmed");
  mk.resumedOnLaunch = false; mk.provider = false;
  await live.refreshState(); await live.refreshStatus();
});

test("no engine at all (no service): to Engines with “No local models found”, as before", async () => {
  for (const system of [LINUX, MAC]) {
    await setup({ system, svc: null });
    mk.installedEngines = []; await live.refreshEngines();
    await UI.acts.shareStart();
    assert.equal(S.screen, "engines", system.os);
    assert.ok(toasts().includes(NO_MODELS), toasts().join(" | "));
    assert.equal(mk.provider, false);
  }
});

test("Ollama answering with no models, its service running: the genuine no-model case, said as such", async () => {
  await setup({ svc: "active" });
  mk.deletedModels = ["tinyllama:latest", "llama3.2:1b"]; await live.refreshEngines();
  await UI.acts.shareStart();
  assert.equal(S.screen, "engines");
  // Since 17 Dec 2026, when installing Ollama stopped downloading a model unasked: not "start or
  // install an engine", which it has.
  assert.ok(toasts().includes("Ollama is running but has no model. Find one in Models › Discover."), toasts().join(" | "));
  assert.ok(!sharePage().includes("Sharing couldn't start"));
  mk.deletedModels = [];
});

test("no service (macOS): an engine that has just started answering is shared on the first press", async () => {
  await setup({ system: MAC, svc: null });
  mk.runningEngines = ["ollama"];   // started; the page's list is from before
  await UI.acts.shareStart();
  assert.equal(mk.provider, true);
  mk.provider = false;
  mk.systemInfo = null; mk.ollamaService = null; mk.installedEngines = undefined; mk.runningEngines = undefined;
});
