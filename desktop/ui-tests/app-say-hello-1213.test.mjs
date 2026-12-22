// 13 Dec 2026 (owner): a short "say hello" invitation on Share models › Overview for people who
// share, with Discord and GitHub Discussions; never in a private deployment; × hides it for good.
// Run with `node --test desktop/ui-tests/app-say-hello-1213.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const share = await import("../ui/app/s-share.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");

test("the hello note: public network, shown with Discord and GitHub Discussions; × hides it for good", () => {
  localStorage.removeItem("oh_hello_dismissed");
  const n = plain(str(share.helloNote()));
  assert.match(n, /The people behind OpenHydra would love to hear from you/);
  assert.match(n, /the network never records where you are/);
  assert.match(n, /data-act="openLink" data-arg="discord"/);
  assert.match(n, /data-act="openLink" data-arg="discussions"/);
  UI.acts.helloDismiss();
  assert.equal(str(share.helloNote()), "");
  localStorage.removeItem("oh_hello_dismissed");
});

test("the Discussions link opens the repository's discussions page", async () => {
  const opened = []; globalThis.open = (u) => { opened.push(u); return null; };
  UI.acts.openLink("discussions"); await new Promise((r) => setTimeout(r, 10));
  assert.deepEqual(opened, ["https://github.com/samtroberts/openhydra/discussions"]);
});

test("never in a private deployment", async () => {
  const { state } = await import("../ui/state.js");
  localStorage.removeItem("oh_hello_dismissed");
  const was = state.settings.public_network;
  state.settings.public_network = false;
  assert.equal(live.privateDeployment(), true);
  assert.equal(str(share.helloNote()), "");
  state.settings.public_network = was;
  assert.equal(live.privateDeployment(), false);
  assert.notEqual(str(share.helloNote()), "");
});
