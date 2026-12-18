// Every screen, dialog, drawer and popover of the app draws without throwing, against the browser
// preview's data (bridge.js's mock), in each of its tabs, with and without "Show advanced details".
// It checks that nothing crashes and that the markup is html`` markup; it can't see layout.
// Run with `node --test desktop/ui-tests/app-screens.test.mjs`; ONLY=share limits it to names
// containing "share".
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI, paint } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
// One read of everything, as at start (no timers left running).
for (const f of UI.boot || []) await f();
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();

const only = process.env.ONLY || "";
const draw = (f, arg) => markupString(html`${f(arg)}`);
// Tab-like state: every "xxxTab" key a screen declared, with the values its tab row offers.
function tabValues(markup, key) {
  const out = new Set();
  const esc = key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  for (const m of markup.matchAll(new RegExp(`data-arg="${esc}=([^"|]+)"`, "g"))) out.add(m[1]);
  return [...out];
}

for (const adv of [false, true]) {
  for (const [name, f] of Object.entries(UI.screens)) {
    if (only && !name.includes(only)) continue;
    test(`screen ${name}${adv ? " (advanced details)" : ""}`, () => {
      S.adv = adv; S.screen = name;
      const first = draw(f);
      assert.ok(first.length > 0, "drew nothing");
      const tabKeys = Object.keys(S).filter((k) => /Tab$/.test(k));
      for (const k of tabKeys) {
        const was = S[k];
        for (const v of tabValues(first, k)) { S[k] = v; draw(f); }
        S[k] = was;
      }
    });
  }
}
for (const kind of ["modals", "drawers", "pops"]) {
  for (const [name, f] of Object.entries(UI[kind])) {
    if (only && !name.includes(only)) continue;
    test(`${kind.slice(0, -1)} ${name}`, () => {
      const o = f(undefined);
      if (o && typeof o === "object" && "t" in o) { draw(() => o.t); draw(() => o.b); draw(() => o.f || ""); }
      else draw(() => o);
    });
  }
}
// Settings is a dialog over the current screen, not a screen: go("prefs") opens it and leaves the
// screen where it was; each of its sections draws, with and without advanced details.
test("settings opens as a dialog over the current screen, and every section draws", async () => {
  if (only && !"settings".includes(only)) return;
  const { go } = await import("../ui/app/core.js");
  assert.equal(UI.screens.prefs, undefined, "Settings is no longer a screen");
  S.screen = "models"; S.settingsOpen = false;
  go("prefs", { prefTab: "network" });
  assert.equal(S.screen, "models", "the screen underneath stays");
  assert.equal(S.settingsOpen, true);
  assert.equal(S.prefTab, "network");
  const first = draw(UI.settingsSheet);
  assert.match(first, /class="sheet settings"[^>]*role="dialog" aria-label="Settings"/);
  assert.match(first, /data-act="closeSettings"/);
  const sections = tabValues(first, "prefTab");
  assert.ok(sections.length >= 8, "its sections are listed: " + sections.join(", "));
  for (const adv of [false, true]) for (const t of sections) { S.adv = adv; S.prefTab = t; assert.ok(draw(UI.settingsSheet).length > 0, t); }
  // A dialog it opens shows over it, and closes first; then Settings closes.
  UI.acts.modal("glossary");
  assert.ok(S.modal && S.settingsOpen);
  UI.acts.close();
  assert.ok(!S.modal && S.settingsOpen, "the inner dialog closed, Settings stayed");
  UI.acts.close();
  assert.equal(S.settingsOpen, false);
  // Going to a screen from inside Settings closes it.
  go("prefs"); go("share");
  assert.equal(S.settingsOpen, false);
  assert.equal(S.screen, "share");
  S.adv = false; S.prefTab = "general";
});
test("the whole window paints", () => {
  if (only) return;
  for (const name of Object.keys(UI.screens)) { S.screen = name; paint(); }
});
