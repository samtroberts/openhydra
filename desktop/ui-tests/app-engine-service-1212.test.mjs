// 12 Dec 2026, after the Linux run (docs/live-test-2026-12-11-run3/linux6-L6.md, findings 2 and 3).
// On Linux, where Ollama is installed as a system service, OpenHydra never starts a second Ollama.
// 1. The Engines card no longer says "can be started for you" beside a stopped service (Start then
//    refused): it says the service is stopped and shows the command, to copy; a service that is
//    starting is said to be starting. No service (macOS, Windows, a Linux without the unit): as before.
// 2. After sharing ended because the service is stopped, the Share screen and the title bar say why
//    and what to do (start the service, then Try again), instead of only "You're not sharing".
// Against the preview's stand-in backend (`engine_services`, `get_state().provider.status.engine_not_started`).
// Run with `node --test desktop/ui-tests/app-engine-service-1212.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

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
const LINUX = { os: "linux", arch: "x86_64", cpu: "AMD EPYC", ram_bytes: 34359738368, gpus: [] };
const MAC = { os: "macos", arch: "aarch64", cpu: "Apple M1", ram_bytes: 8589934592, gpus: [{ name: "Apple M1 (7-core GPU)", vram_bytes: 8589934592, unified: true }] };

/** The Ollama card on the Engines screen, with Ollama installed and not answering, on `system`, with the service `svc`. */
async function ollamaCard(system, svc, { running = false } = {}) {
  mk.systemInfo = system; mk.ollamaService = svc;
  mk.installedEngines = ["ollama"]; mk.runningEngines = running ? ["ollama"] : [];
  live.boot.system = await call("system_info");
  await live.refreshState(); await live.refreshEngines();
  S.screen = "engines";
  const page = plain(str(UI.screens.engines()));
  // The card is the panel that starts with Ollama's logo.
  const at = page.indexOf('<span class="mlogo" data-eng="ollama">OL</span>');
  assert.ok(at > 0, "the Ollama card is there");
  const start = page.lastIndexOf('<div class="panel pad col">', at);
  const end = page.indexOf('<div class="panel pad col">', at);
  return page.slice(start, end);
}

test("the stand-in backend says what the app's backend says (same words as the helper's log line)", () => {
  const rs = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "..", "agent", "src", "engine_service.rs"), "utf8");
  assert.ok(rs.includes("{label} is installed on this computer as a system service, and that service is stopped."));
  assert.ok(rs.includes("OpenHydra doesn't start a second copy of {label} beside it."));
  assert.ok(rs.includes("{label} runs on this computer as a system service, which is starting. It shows as running once it answers."));
  assert.ok(rs.includes('format!("sudo systemctl start {unit}")'));
});

test("Engines, Linux, service stopped: the card says so and shows the command to copy, and offers no Start", async () => {
  const card = await ollamaCard(LINUX, "stopped");
  assert.ok(card.includes(STOPPED), card);
  assert.ok(card.includes("Start the service with this command. Ollama shows as running once it answers."), card);
  assert.ok(card.includes(`<code class="code one">${CMD}</code>`), card);
  assert.ok(card.includes(`data-act="copy" data-arg="${CMD}"`), "the command can be copied");
  assert.ok(!card.includes("can be started for you"), card);
  assert.ok(!card.includes('data-act="engineRun"'), "no Start button: it would only refuse");
  assert.ok(card.includes("Installed, not running"), card);
});

test("Engines, Linux, service starting: said to be starting, no Start, no command", async () => {
  const card = await ollamaCard(LINUX, "running");
  assert.ok(card.includes(STARTING), card);
  assert.ok(!card.includes(CMD) && !card.includes("can be started for you") && !card.includes('data-act="engineRun"'), card);
});

test("Engines, no service (Linux without the unit, macOS): the card is as before", async () => {
  for (const system of [LINUX, MAC]) {
    const card = await ollamaCard(system, null);
    assert.ok(card.includes("can be started for you"), `${system.os}: ${card}`);
    assert.ok(card.includes('data-act="engineRun" data-arg="ollama"'), `${system.os}: Start is offered`);
    assert.ok(!card.includes("system service") && !card.includes(CMD), `${system.os}: ${card}`);
  }
});

test("Engines: an Ollama that answers is Running, whatever its service said a moment ago", async () => {
  const card = await ollamaCard(LINUX, "stopped", { running: true });
  assert.ok(card.includes("Running") && !card.includes(STOPPED) && !card.includes(CMD), card);
});

test("Share: after sharing ended because the service is stopped, the screen says why and what to do", async () => {
  mk.systemInfo = LINUX; mk.ollamaService = "stopped"; mk.installedEngines = ["ollama"]; mk.runningEngines = [];
  mk.provider = false; mk.engineNotStarted = true;
  await live.refreshState(); await live.refreshEngines(); await live.refreshStatus();
  S.screen = "share"; S.shareTab = "overview";
  const page = plain(str(UI.screens.share()));
  assert.ok(page.includes("Sharing couldn't start"), page.slice(0, 3000));
  assert.ok(!page.includes("You're not sharing"));
  assert.ok(page.includes(STOPPED));
  assert.ok(page.includes("Start the service with this command, then press Try again."), page.slice(0, 3000));
  assert.ok(page.includes(`data-act="copy" data-arg="${CMD}"`), "the command can be copied");
  assert.ok(/data-act="shareStart"[^>]*>.*?Try again/.test(page), "Try again starts sharing again");
  // The title bar: the short reason, and a press opens the Share screen (starting again would only fail).
  const bar = plain(str(UI.parts.tbar()));
  assert.ok(bar.includes("Sharing couldn't start"), bar);
  assert.ok(bar.includes('data-act="go" data-arg="share"'), bar);
  assert.ok(bar.includes(`title="${STOPPED}"`), bar);
  assert.equal(live.sharing().label, "Sharing couldn't start");
});

test("Share: Try again starts sharing again; once it runs, the reason is gone", async () => {
  mk.provider = false; mk.engineNotStarted = true; mk.sharingConfirmed = true; mk.ollamaService = null; mk.runningEngines = ["ollama"];
  mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
  await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
  await UI.acts.shareStart();
  assert.equal(mk.provider, true, "start_provider was called");
  await live.refreshState(); await live.refreshStatus();
  const page = plain(str(UI.screens.share()));
  assert.ok(!page.includes("Sharing couldn't start") && !page.includes(STOPPED), page.slice(0, 2000));
  mk.provider = false; mk.engineNotStarted = false;
});

test("Share: not sharing for no particular reason reads as before", async () => {
  mk.provider = false; mk.engineNotStarted = false;
  await live.refreshState(); await live.refreshStatus();
  const page = plain(str(UI.screens.share()));
  assert.ok(page.includes("You're not sharing") && page.includes("Share this computer"), page.slice(0, 2000));
  assert.ok(!page.includes("Sharing couldn't start") && !page.includes(STOPPED));
  const bar = plain(str(UI.parts.tbar()));
  assert.ok(bar.includes('data-act="shareStart"') && bar.includes("Share this computer"), bar);
  assert.equal(live.sharing().label, "Not sharing");
});
