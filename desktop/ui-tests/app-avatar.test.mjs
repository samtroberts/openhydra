// The logo-inspired avatars: a seed always draws the same picture, different seeds draw different
// ones, every picture has the logo's heads within the frame, the seed is kept, and "Another one"
// changes it. Also that the Sponsors link is offered where planned.
// Run with `node --test desktop/ui-tests/app-avatar.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { avatarPlan, hydraAvatar, avatarSeed, newAvatarSeed } = await import("../ui/app/avatar.js");
const { store } = await import("../ui/storage.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const draw = (m) => markupString(html`${m}`);

test("a seed always draws the same avatar, and seeds differ", () => {
  assert.deepEqual(avatarPlan("sam"), avatarPlan("sam"));
  assert.equal(draw(hydraAvatar("sam")), draw(hydraAvatar("sam")));
  const pictures = new Set(Array.from({ length: 200 }, (_, i) => draw(hydraAvatar("seed-" + i))));
  assert.ok(pictures.size >= 195, `200 seeds drew ${pictures.size} different pictures`);
  assert.ok(avatarPlan("").heads.length >= 2, "an empty seed still draws");
});

test("every avatar has two to four heads inside the frame, the tallest in front", () => {
  const counts = {};
  for (let i = 0; i < 500; i++) {
    const p = avatarPlan("x" + i);
    counts[p.heads.length] = (counts[p.heads.length] || 0) + 1;
    assert.ok(p.heads.length >= 2 && p.heads.length <= 4);
    assert.equal(p.heads.filter((h) => h.front).length, 1);
    const front = p.heads.find((h) => h.front);
    for (const h of p.heads) {
      assert.ok(h.x > 5 && h.x < 35, `head at x=${h.x}`);
      assert.ok(h.y > 8 && h.y < 24, `head at y=${h.y}`);
      if (!h.front) assert.ok(h.y > front.y, "the side heads sit lower than the middle one");
    }
    for (const c of [p.bg, p.coat, p.line]) assert.match(c, /^#[0-9a-f]{6}$/);
  }
  assert.ok(counts[3] > counts[2] && counts[3] > (counts[4] || 0), "three heads, as in the logo, is the usual");
  const m = draw(hydraAvatar("sam", "lg"));
  assert.match(m, /^<span class="ava hy lg" role="img" aria-label="Your avatar"><svg viewBox="0 0 40 40"/);
  assert.doesNotMatch(m, /NaN|undefined/);
});

test("the avatar is kept, shown beside Settings, and replaced by Another one", () => {
  store.set("oh_avatar", "");
  const seed = avatarSeed();
  assert.ok(seed.length >= 8);
  assert.equal(avatarSeed(), seed, "kept once made");
  assert.notEqual(newAvatarSeed(), newAvatarSeed());
  const side = draw(UI.parts.side());
  assert.ok(side.includes(draw(hydraAvatar(seed))), "the sidebar's Settings button shows it");
  S.prefTab = "identity";
  assert.match(draw(UI.settingsSheet()), /data-act="avatarShuffle">Another one</);
  UI.acts.avatarShuffle();
  assert.notEqual(avatarSeed(), seed);
  assert.ok(!draw(UI.parts.side()).includes(draw(hydraAvatar(seed))));
  S.prefTab = "general";
});

test("the Sponsors link is in Settings and in the feedback menu", () => {
  S.prefTab = "about";
  const about = draw(UI.settingsSheet());
  assert.match(about, /data-act="openLink" data-arg="sponsor"[^>]*>.*Sponsor on GitHub/s);
  assert.match(draw(UI.pops.feedback()), /data-act="openLink" data-arg="sponsor"/);
  S.prefTab = "general";
});
