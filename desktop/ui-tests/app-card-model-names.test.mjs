// Item 10 (Sam, 11 Dec 2026): the model name on a card is what the engine reports; the card maker
// gets no way to name the model. The card maker offers only the models the engines on this computer
// report (no text box for a name), a name that isn't one of them never reaches export_card, and the
// stand-in backend refuses such a name as the agent does ("is not detected on any local engine").
// Run with `node --test desktop/ui-tests/app-card-model-names.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
await import("../ui/app/s-cards.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const MADE_UP = "my-own-name:70b";
const reported = async () => (await call("detect_engines_now")).flatMap((e) => e.models || []);

function maker(model) {
  Object.assign(S.cw, { step: 1, model, reach: "", group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: model, ttl: "30", includeGuess: false, noSource: false, srcOpen: false, srcText: "", srcMsg: "", srcErr: "", anyway: undefined });
  S.modal = { name: "cardnew" };
}

test("the card maker offers only the models the engines report, and no box to type a name", async () => {
  maker("");
  const d = str(UI.modals.cardnew().b);
  const offered = [...d.matchAll(/data-act="cwModel" data-arg="([^"]*)"/g)].map((m) => m[1]);
  assert.deepEqual(offered.sort(), (await reported()).sort());
  assert.doesNotMatch(d, /<input|<textarea|contenteditable/, "nothing to type a model's name into");
});

test("a name no engine reports never reaches export_card, whichever way it is picked", async () => {
  mk.sharePolicy = { version: 3, mode: "all", models: [], default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {} };
  await live.refreshPolicy();
  const run = async (model) => {
    mk.exportArgs = [];
    maker(model);
    UI.acts.cwModel(model);
    UI.modals.cardnew();
    await UI.acts.cwNext();
    S.cw.consent = true;
    await UI.acts.cwNext();
    UI.modals.cardnew();
    await UI.acts.cardCreate();
    return (mk.exportArgs || []).map((a) => a.model);
  };
  // The control: the same steps make a card for a reported model.
  assert.deepEqual(await run("tinyllama:latest"), ["tinyllama:latest"]);
  const asked = await run(MADE_UP);
  const names = await reported();
  for (const m of asked) assert.ok(names.includes(m), `export_card was asked for ${m}`);
  assert.ok(!asked.includes(MADE_UP));
});

test("the backend refuses a card for a name no engine reports, as the agent does", async () => {
  await assert.rejects(call("export_card", { model: MADE_UP }), /is not detected on any local engine/);
  // A reported name still makes its card, under that name.
  const out = await call("export_card", { model: "tinyllama:latest" });
  assert.equal(out.card.model_id, "tinyllama:latest");
});
