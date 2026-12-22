// A model's letter badge stays until its logo picture has really loaded (22 Dec 2026): the picture is
// loaded in the background (`new Image()`), and only its `onload` draws it and sets the `img` class
// (which hides the letters). A slow or broken picture leaves the letters, never an empty box.
// Run with `node --test desktop/ui-tests/app-logo-load-1222.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

globalThis.__TAURI__ = { core: { invoke: (cmd, args) => Promise.resolve(cmd === "model_logos" ? answer(args.models) : null) } };
let answer = () => ({});
// The browser's picture loader, under the test's control: each load waits until the test says.
const loads = [];
globalThis.Image = class {
  constructor() { this.onload = null; this.onerror = null; loads.push(this); }
  set src(v) { this._src = v; }
  get src() { return this._src; }
};
const { loadLogosNow, resetLogos } = await import("../ui/app/logos.js");

const PX = "data:image/png;base64,iVBORw0KGgo=";
const PX2 = "data:image/webp;base64,UklGRg==";
const BAD = "data:image/png;base64,AAAA";
function mark(m) {
  const cls = new Set();
  return { dataset: { m }, style: {}, textContent: m.slice(0, 2), title: "", classList: { add: (c) => cls.add(c), remove: (c) => cls.delete(c), contains: (c) => cls.has(c) }, removeAttribute() {} };
}
const letters = (el) => !el.classList.contains("img") && !el.style.backgroundImage;

test("the letters stay while the picture loads, and the picture is drawn only once it has loaded", async () => {
  resetLogos(); loads.length = 0;
  const a = mark("qwen2.5:7b");
  const root = { querySelectorAll: () => [a] };
  answer = () => ({ "qwen2.5:7b": { company: "Qwen", logo: PX } });
  await loadLogosNow(root);
  await loadLogosNow(root);
  assert.equal(loads.length, 1, "one background load");
  assert.equal(loads[0].src, PX);
  assert.ok(letters(a), "still the letters while it loads");
  assert.equal(a.textContent, "qw");
  assert.equal(a.title, "Qwen", "the tooltip is there at once");
  loads[0].onload();
  assert.equal(a.style.backgroundImage, `url("${PX}")`);
  assert.ok(a.classList.contains("img"));
  assert.equal(a.dataset.on, "1");
  // A picture that loaded once is drawn at once on a new mark (a repaint), with no second load.
  const b = mark("qwen2.5:7b");
  await loadLogosNow({ querySelectorAll: () => [b] });
  assert.ok(b.classList.contains("img"));
  assert.equal(loads.length, 1);
});

test("a picture that fails to load leaves the letters for good", async () => {
  resetLogos(); loads.length = 0;
  const a = mark("broken-model");
  const root = { querySelectorAll: () => [a] };
  answer = () => ({ "broken-model": { company: "Broken", logo: BAD } });
  await loadLogosNow(root);
  await loadLogosNow(root);
  assert.equal(loads.length, 1);
  loads[0].onerror();
  assert.ok(letters(a), "the letters, never an empty box");
  await loadLogosNow(root);
  assert.ok(letters(a));
});

test("a slow picture never arrives: the letters stay; several marks share one load", async () => {
  resetLogos(); loads.length = 0;
  const a = mark("slow-model"), b = mark("slow-model");
  const root = { querySelectorAll: () => [a, b] };
  answer = () => ({ "slow-model": { company: "Slow", logo: PX2 } });
  await loadLogosNow(root);
  await loadLogosNow(root);
  assert.equal(loads.length, 1, "one load for both marks");
  assert.ok(letters(a) && letters(b));
  loads[0].onload();
  assert.ok(a.classList.contains("img") && b.classList.contains("img"));
});

test("a mark cleared while its picture loads is not drawn when the load ends", async () => {
  resetLogos(); loads.length = 0;
  const a = mark("late-model");
  const keep = document.querySelectorAll;
  answer = () => ({ "late-model": { company: "Late", logo: "data:image/gif;base64,R0lGODlh" } });
  await loadLogosNow({ querySelectorAll: () => [a] });
  await loadLogosNow({ querySelectorAll: () => [a] });
  assert.equal(loads.length, 1);
  // The setting is turned off: the mark is cleared before the picture arrives.
  document.querySelectorAll = (sel) => (/mlogo/.test(sel) ? [a] : []);
  try { resetLogos(); } finally { document.querySelectorAll = keep; }
  loads[0].onload();
  assert.ok(letters(a), "cleared marks stay letters");
});
