// Windows run 11 Dec, D3, the other side: on macOS and Linux (and an unknown system) the update
// dialog never says Windows' sentence, and "Restart now" keeps no "update tried" mark (the next start
// has nothing to say). Its own file: the update state is the module's, one run per process.
// Run with `node --test desktop/ui-tests/app-update-other-1211.test.mjs`.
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

test("macOS: no Windows sentence and no mark, even when the restart has to download the update", async () => {
  live.boot.system = { os: "macos" }; live.boot.version = "0.3.25";
  mk.updateCheck = "found";
  // The check answers, the quiet download fails (so Restart now downloads it), then it works.
  let reads = 0;
  Object.defineProperty(mk, "updateDelay", { configurable: true, get: () => { reads++; if (reads === 2) throw "cut off"; return 0; } });
  await UI.acts.checkUpdate();
  assert.equal(S.update, "ready");
  for (const os of ["macos", "linux", null]) {
    live.boot.system = os ? { os } : null;
    const b = plain(str(UI.modals.update().b));
    assert.match(b, /Restart now downloads it, checks it and installs it; the app closes while it does\./);
    assert.doesNotMatch(b, /Windows|permission|stays closed/, String(os));
  }
  live.boot.system = { os: "macos" };
  await UI.acts.relaunch();
  delete mk.updateDelay; mk.updateDelay = 0;
  assert.equal(reads, 3, "Restart now downloaded it");
  assert.equal(store.get(prefs.UPDATE_TRIED, null), null, "no mark off Windows");
  S.toasts = [];
  assert.equal(prefs.updateNotInstalled(), "");
});
