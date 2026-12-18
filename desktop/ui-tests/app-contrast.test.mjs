// Text in the app meets WCAG AA (4.5:1) in both themes, read from the colour tokens in
// ui/app/app.css (the one look the app ships: Obsidian and paper with the emerald accent).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const css = readFileSync(new URL("../ui/app/app.css", import.meta.url), "utf8");
// Every declaration block of a selector, merged in source order (later ones win, as in the cascade
// for these equal-or-rising specificities: base :root, then the palette, then its accent).
function tokens(selectors) {
  const out = {};
  for (const sel of selectors) {
    let i = 0;
    while ((i = css.indexOf(sel + "{", i)) !== -1) {
      const end = css.indexOf("}", i);
      for (const m of css.slice(i + sel.length + 1, end).matchAll(/--([a-z0-9-]+):\s*(#[0-9a-fA-F]{3,8})/g)) out[m[1]] = m[2];
      i = end;
    }
  }
  return out;
}
const THEMES = {
  light: tokens([":root", ':root[data-pal="a"]', ':root[data-pal="a"][data-accent="emerald"]']),
  dark: tokens([":root", ':root[data-pal="a"]', ':root[data-pal="a"][data-accent="emerald"]', ':root[data-theme="dark"]', ':root[data-pal="a"][data-theme="dark"]', ':root[data-pal="a"][data-accent="emerald"][data-theme="dark"]']),
};
const rgb = (h) => { h = h.slice(1); if (h.length === 3) h = [...h].map((c) => c + c).join(""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); };
const lum = (c) => { const [r, g, b] = c.map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4)); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const ratio = (a, b) => { const [hi, lo] = [lum(rgb(a)), lum(rgb(b))].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };

for (const [name, t] of Object.entries(THEMES)) {
  test(`${name} theme: text is at least 4.5:1`, () => {
    for (const k of ["win", "surface", "side", "sunk", "ink", "ink2", "ink3", "brand", "brand-text", "brand-soft", "ok", "ok-soft", "warn", "warn-soft", "bad", "bad-soft", "info", "info-soft"]) assert.ok(t[k], `token --${k} not found for ${name}`);
    const pairs = {
      "text on the window [body]": [t.ink, t.win],
      "text on a card [.panel]": [t.ink, t.surface],
      "secondary text [.sub]": [t.ink2, t.win],
      "secondary text in the sidebar [.nv]": [t.ink2, t.side],
      "secondary text on sunk areas [.code]": [t.ink2, t.sunk],
      "dim text [.dim, placeholders]": [t.ink3, t.win],
      "dim text on a card": [t.ink3, t.surface],
      "dim text in the sidebar [.sgrp]": [t.ink3, t.side],
      "primary button text [.btn.brand, .btn.pri: ink fill]": [t.win, t.ink],
      "accent links [.lnk]": [t["brand-text"], t.win],
      "accent links on a card": [t["brand-text"], t.surface],
      "accent text on its tint [.pill.br]": [t["brand-text"], t["brand-soft"]],
      "ok pill [.pill.ok]": [t.ok, t["ok-soft"]],
      "warning pill [.pill.warn]": [t.warn, t["warn-soft"]],
      "error pill [.pill.bad]": [t.bad, t["bad-soft"]],
      "info pill and the Planned tag [.st.planned]": [t.info, t["info-soft"]],
    };
    const low = Object.entries(pairs).map(([k, [f, b]]) => [k, ratio(f, b)]).filter(([, r]) => r < 4.5);
    assert.deepEqual(low.map(([k, r]) => `${k}: ${r.toFixed(2)}`), []);
  });
}
