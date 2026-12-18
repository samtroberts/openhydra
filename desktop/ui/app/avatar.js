// Avatars drawn from OpenHydra's logo: a few llama heads on long necks, the middle one tallest.
// Each is made from a seed (any string), so one seed always draws the same picture, and a new seed
// draws another. Nothing is fetched: the picture is a handful of shapes whose sizes, tilts and
// colours the seed picks. Only numbers and colours from the lists below ever reach the markup.
import { html } from "../html.js";
import { store } from "../storage.js";

// [background, coat, line] sets that read on both the light and the dark window.
const COATS = [
  ["#d7f2e6", "#ffffff", "#0b3d2e"], ["#ffe9c7", "#fffaf0", "#5a3a08"], ["#dfe7ff", "#ffffff", "#1d2b6b"], ["#ffdfe4", "#fff7f8", "#6b1d2b"],
  ["#e8defa", "#fbf8ff", "#3a1d6b"], ["#d6f0f7", "#ffffff", "#0b3a4a"], ["#eef0d2", "#fdfdf2", "#3d4208"], ["#e6e6ea", "#ffffff", "#24242c"],
  ["#0b3d2e", "#d7f2e6", "#06241b"], ["#1d2b6b", "#dfe7ff", "#0d1436"], ["#5a3a08", "#ffe9c7", "#2e1d04"], ["#24242c", "#e6e6ea", "#0c0c10"],
];

/** A 32-bit hash of a string (FNV-1a), then a small repeatable generator from it (mulberry32). */
function rng(seed) {
  let h = 0x811c9dc5;
  for (const c of String(seed)) { h ^= c.codePointAt(0); h = Math.imul(h, 0x01000193); }
  let a = h >>> 0;
  return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const r2 = (v) => Math.round(v * 100) / 100;

/** What a seed draws: the colours and each head's place and look. Kept apart from the markup so it can be checked. */
export function avatarPlan(seed) {
  const next = rng(seed || "openhydra");
  const pick = (list) => list[Math.floor(next() * list.length)];
  const [bg, coat, line] = pick(COATS);
  const n = pick([2, 3, 3, 3, 3, 4]);                 // the logo has three
  const eyes = pick(["dot", "dot", "dot", "wink", "sleepy"]);
  const tall = Math.floor(n / 2);                     // the middle head (the right-of-middle one of four) stands tallest
  const gap = n === 2 ? 13 : n === 3 ? 10.5 : 8.2, left = 20 - (gap * (n - 1)) / 2;
  const heads = Array.from({ length: n }, (_, i) => ({
    x: r2(left + gap * i + (next() - 0.5) * 0.8),
    y: r2((i === tall ? 11.5 : 17) + Math.abs(i - tall) * 1.2 + (next() - 0.5) * 2),
    // Drawn large: at sidebar size the heads, not the necks, are what is seen.
    scale: r2(i === tall ? 1.38 : 1.16),
    ear: Math.round(8 + next() * 20),                 // how far the ears lean out, in degrees
    tilt: Math.round((next() - 0.5) * 10),
    front: i === tall,
  }));
  return { bg, coat, line, eyes, heads };
}

function head(h, p) {
  const s = h.scale, e = 0.62 * s;
  const eye = (dx) => p.eyes === "sleepy" ? html`<path d="${`M${r2(dx - e)} 3.7h${r2(2 * e)}`}" stroke="${p.line}" stroke-width=".6" stroke-linecap="round"/>`
    : p.eyes === "wink" && dx > 0 ? html`<path d="${`M${r2(dx - e)} 3.5q${r2(e)} ${r2(e * 1.3)} ${r2(2 * e)} 0`}" fill="none" stroke="${p.line}" stroke-width=".6" stroke-linecap="round"/>`
    : html`<circle cx="${dx}" cy="3.6" r="${r2(e)}" fill="${p.line}"/>`;
  return html`<g transform="${`translate(${h.x} ${h.y}) rotate(${h.tilt}) scale(${s})`}">
    <path d="M-2.7 6.5V32h5.4V6.5z" fill="${p.coat}" stroke="${p.line}" stroke-width=".9" stroke-linejoin="round"/>
    <ellipse cx="-2.9" cy="-3.2" rx="1.25" ry="3.5" transform="${`rotate(${-h.ear} -2.9 0)`}" fill="${p.coat}" stroke="${p.line}" stroke-width=".9"/>
    <ellipse cx="2.9" cy="-3.2" rx="1.25" ry="3.5" transform="${`rotate(${h.ear} 2.9 0)`}" fill="${p.coat}" stroke="${p.line}" stroke-width=".9"/>
    <ellipse cx="0" cy="4" rx="4.3" ry="5.1" fill="${p.coat}" stroke="${p.line}" stroke-width=".9"/>
    ${eye(-1.7)}${eye(1.7)}
    <ellipse cx="0" cy="6.5" rx="1.9" ry="1.25" fill="${p.bg}" stroke="${p.line}" stroke-width=".55"/>
    <path d="M-.5 6.2h1" stroke="${p.line}" stroke-width=".55" stroke-linecap="round"/></g>`;
}

/** The avatar for `seed`, as an inline picture. `cls` adds to the "ava" box's classes ("lg", "r"). */
export function hydraAvatar(seed, cls = "") {
  const p = avatarPlan(seed);
  // The heads at the sides first, the tallest last, so it stands in front as in the logo.
  const order = [...p.heads].sort((a, b) => Number(a.front) - Number(b.front));
  return html`<span class="ava hy ${cls}" role="img" aria-label="Your avatar"><svg viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" fill="${p.bg}"/>${order.map((h) => head(h, p))}</svg></span>`;
}

/** A fresh seed, for "another one". */
export const newAvatarSeed = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

/** The seed of this user's avatar: made at random the first time, kept, and replaced by "Another one" in Settings. */
export function avatarSeed() {
  let seed = store.get("oh_avatar", "");
  if (!seed) { seed = newAvatarSeed(); store.set("oh_avatar", seed); }
  return seed;
}
