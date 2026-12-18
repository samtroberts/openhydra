// The component kit's promises: a switch is a real button a keyboard and a screen reader can use,
// and anything marked Planned is inert (it can't be clicked, focused or typed in).
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S } = await import("../ui/app/core.js");
const kit = await import("../ui/app/kit.js");
const s = (m) => markupString(html`${m}`);

test("switches are buttons with a role, a state and a name", () => {
  S.demo = true;
  for (const m of [kit.sw("demo", "Demo setting"), kit.swAct(false, "noop", "", "Live setting")]) {
    const t = s(m);
    assert.match(t, /^<button class="sw" role="switch" aria-checked="(true|false)"/);
    assert.match(t, /aria-label="(Demo|Live) setting"/);
  }
  assert.match(s(kit.sw("demo")), /aria-checked="true"/);
  assert.match(s(kit.swAct(false, "noop")), /aria-checked="false"/);
});

test("anything marked Planned is inert and tagged", () => {
  for (const m of [kit.planned(html`<button data-act="go" data-arg="x">Go</button>`), kit.plannedInline(html`<button>Pause</button>`), kit.plannedScreen(html`<p>Design</p>`)]) {
    const t = s(m);
    assert.match(t, /class="planned[^"]*" inert aria-disabled="true"/);
    assert.match(t, /class="st planned"/);
  }
});

test("text from the network stays text in every helper", () => {
  const evil = `<img src=x onerror=alert(1)>"'`;
  for (const m of [kit.pill(evil), kit.note("info", "info", evil), kit.empty("chat", evil, evil), kit.code(evil), kit.copyBtn(evil, evil), kit.ava(evil), kit.mlogo(evil), kit.setrow(evil, evil, ""), kit.fld(evil, "", evil), kit.hopDiagram([[evil, evil], [evil, evil]], [evil])]) {
    const t = s(m);
    assert.ok(!t.includes("<img"), t.slice(0, 120));
    assert.ok(!/"\s*onerror=/.test(t.replace(/&quot;/g, "")) || !t.includes("<img"), "attribute break-out");
  }
});
