// Windows run 11 Dec, D3: on Windows "Restart now" ends the app before Windows asks for permission
// to install the .msi (tauri-plugin-updater 2.14.1 starts msiexec, then exits); refused, nothing is
// changed and the app stays closed. The dialog says so before the button is pressed, and the next
// start says the update didn't install. Only on Windows (the other systems: app-update-other-1211).
// Against the preview's stand-in updater. Run with `node --test desktop/ui-tests/app-update-win-1211.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const prefs = await import("../ui/app/s-prefs.js");
const { store } = await import("../ui/storage.js");
const mk = globalThis.window.__ohMock;
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const WORDS = "Windows then asks for permission to install it, as it installs for everyone on this computer. If permission isn't given, nothing is changed and OpenHydra stays closed: open it again to go on with this version.";
const NOT_INSTALLED = "The update to version 0.3.26 didn't install, so nothing was changed. Windows asks for permission to install it; without it, the update stops. It is offered again when OpenHydra next finds it.";

test("Windows: the dialog says the app stays closed if permission isn't given; the next start says the update didn't install", async () => {
  live.boot.system = { os: "windows" }; live.boot.version = "0.3.25";
  mk.updateCheck = "found"; mk.updateDelay = 0;
  await UI.acts.checkUpdate();
  assert.equal(S.update, "ready");
  const b = plain(str(UI.modals.update().b));
  assert.ok(b.includes("Restart now downloads it, checks it and installs it; the app closes while it does. " + WORDS), b);

  // The download fails here (the app is still open, the dialog says so): no mark is kept.
  let reads = 0;
  Object.defineProperty(mk, "updateDelay", { configurable: true, get: () => { reads++; throw "the download was cut off"; } });
  await UI.acts.relaunch();
  delete mk.updateDelay; mk.updateDelay = 0;
  assert.ok(reads > 0, "it downloaded");
  assert.equal(store.get(prefs.UPDATE_TRIED, null), null, "a failure here isn't kept");
  assert.equal(plain(str(UI.modals.update().t)), "The update didn't install");

  // Restart now: the update it goes for is kept before the installer takes over (on Windows the
  // plugin ends the app; the stand-in returns instead).
  await UI.acts.relaunch();
  assert.deepEqual(store.get(prefs.UPDATE_TRIED, null), { from: "0.3.25", to: "0.3.26" });

  // Next start, still 0.3.25 (permission refused): said once, with Check now.
  S.toasts = [];
  assert.equal(prefs.updateNotInstalled(), NOT_INSTALLED);
  assert.equal(S.toasts.at(-1)?.msg, NOT_INSTALLED);
  assert.equal(S.toasts.at(-1)?.act, "checkUpdate");
  assert.equal(store.get(prefs.UPDATE_TRIED, null), null, "said once");
  assert.equal(prefs.updateNotInstalled(), "");

  // Next start on 0.3.26 (it installed): nothing said, the mark goes.
  store.set(prefs.UPDATE_TRIED, { from: "0.3.25", to: "0.3.26" });
  live.boot.version = "0.3.26"; S.toasts = [];
  assert.equal(prefs.updateNotInstalled(), "");
  assert.deepEqual(S.toasts, []);
  assert.equal(store.get(prefs.UPDATE_TRIED, null), null);
});
