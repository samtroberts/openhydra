// Company logos beside model names: a model's mark carries its name, the backend is asked once for
// the names on the page, a logo it returns is kept (and only a checked image data: URL is ever
// used), and a model with no company keeps its coloured mark.
// Run with `node --test desktop/ui-tests/app-logos.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { mlogo } = await import("../ui/app/kit.js");
const calls = [];
globalThis.__TAURI__ = { core: { invoke: (cmd, args) => { calls.push([cmd, args]); return Promise.resolve(cmd === "model_logos" ? answer(args.models) : null); } } };
let answer = () => ({});
const { loadLogosNow, logoOf, resetLogos } = await import("../ui/app/logos.js");
const PX = "data:image/png;base64,iVBORw0KGgo=";

test("a model's mark carries its name; a bare family or Best available doesn't", () => {
  assert.match(markupString(html`${mlogo("qwen2.5:7b")}`), /^<span class="mlogo c-qwen " data-m="qwen2.5:7b">Qw<\/span>$/);
  assert.doesNotMatch(markupString(html`${mlogo("qwen")}`), /data-m/);
  assert.doesNotMatch(markupString(html`${mlogo("openhydra/auto")}`), /data-m/);
  assert.match(markupString(html`${mlogo('x" onload="alert(1)')}`), /data-m="x&quot; onload=&quot;alert\(1\)"/, "a hostile name stays inside the attribute");
});

test("the names on the page are asked about once, and what comes back is kept", async () => {
  const marks = ["qwen2.5:7b", "mystery-model", "evil-model"].map((m) => ({ dataset: { m }, style: {}, classList: { add(c) { this.has = c; } }, title: "" }));
  const root = { querySelectorAll: () => marks };
  answer = (models) => ({ "qwen2.5:7b": { company: "Qwen", logo: PX }, "evil-model": { company: "Evil", logo: "javascript:alert(1)" } });
  await loadLogosNow(root);
  assert.equal(calls.filter(([c]) => c === "model_logos").length, 1);
  assert.deepEqual(calls.at(-1)[1].models.sort(), ["evil-model", "mystery-model", "qwen2.5:7b"]);
  assert.deepEqual(logoOf("qwen2.5:7b"), { company: "Qwen", logo: PX });
  assert.equal(logoOf("mystery-model"), null, "no company: its coloured mark stays");
  // Painting: only the checked image is used.
  await loadLogosNow(root);
  assert.equal(marks[0].style.backgroundImage, `url("${PX}")`);
  assert.equal(marks[0].title, "Qwen");
  assert.equal(marks[0].classList.has, "img");
  assert.equal(marks[1].style.backgroundImage, undefined);
  assert.equal(marks[2].style.backgroundImage, undefined, "anything but an image data: URL is never painted");
  assert.equal(calls.filter(([c]) => c === "model_logos").length, 1, "known names aren't asked about again");
  // The setting changed: forgotten, and asked again.
  resetLogos();
  assert.equal(logoOf("qwen2.5:7b"), undefined);
  await loadLogosNow(root);
  assert.equal(calls.filter(([c]) => c === "model_logos").length, 2);
});
