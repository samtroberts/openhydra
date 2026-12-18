// Credits (live test 7 Dec, report-D defect 3, Finding B): what the app says about credits is what
// the ledger counts. One rule in ../ui/format.js (creditRate, creditsFor, rateRange, rateNow); the
// Models list, a model's details, Wallet, Share, the status bar and the help all use it.
// Run with `node --test desktop/ui-tests/app-fixes-f.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";

const F = await import("../ui/format.js");

test("the arithmetic matches the five answers the live test saw, and a trusted computer", () => {
  // All from computers new to the app: ×1 whatever the model's size.
  for (const [tokens, credits] of [[175, 437], [368, 920], [642, 1605], [25, 62], [10, 25]]) {
    for (const id of ["tinyllama:latest", "qwen2.5:7b", "qwen3:8b"]) {
      const r = F.creditRate(id, null);
      assert.equal(r.level, "new", "no answer yet reads as new to your app");
      assert.equal(F.creditsFor(tokens, r.nowW), credits, `${tokens} tokens of ${id}`);
    }
    assert.equal(F.creditsFor(tokens, F.creditRate("qwen3:8b", "A0-self-reported").nowW), credits);
  }
  // The 642-token answer from a trusted computer of a ×4 model.
  const t = F.creditRate("qwen3:8b", "A1-reputation-redundant");
  assert.equal(t.level, "trusted");
  assert.equal(t.nowW, 4);
  assert.equal(F.creditsFor(642, t.nowW), 6420);
  // The ledger rounds the 2.5 first, then multiplies by the weight (protocol/src/weight.rs).
  assert.equal(F.creditsFor(175, 4), 1748);
  // Trusted is capped at ×12; a verified model counts its full size.
  assert.equal(F.creditRate("llama3.3:70b", "A1").nowW, 12);
  assert.equal(F.creditRate("llama3.3:70b", "A2-logprob").nowW, 30);
  assert.equal(F.creditRate("llama3.3:70b").trusted, 30);
  assert.equal(F.creditRate("llama3.3:70b").full, 75);
  // The rule's own numbers (protocol/src/weight.rs, trust.rs) are the ones here.
  const w = readFileSync(new URL("../../protocol/src/weight.rs", import.meta.url), "utf8");
  for (const [gb, , x] of F.SIZE_TIERS) {
    assert.match(w, new RegExp(`CostTier::\\w+ => ${x}\\.0,`), `weight ×${x}`);
    if (Number.isFinite(gb)) assert.match(w, new RegExp(`f if f <= ${gb}\\.0 =>`), `bucket up to ${gb} GB`);
  }
  assert.match(w, /total_tokens\.saturating_mul\(W_IN \+ W_OUT\) \/ 2/, "2.5 a token, rounded down before the weight");
  const tr = readFileSync(new URL("../../protocol/src/trust.rs", import.meta.url), "utf8");
  assert.match(tr, /AuthenticityTier::ReputationRedundant => CostTier::Medium,/, "trusted is capped at medium (×12)");
});

test("the words: a range that is always true, and per computer what it costs now", () => {
  assert.equal(F.rateRange("tinyllama:latest"), "2.5 credits a token");
  assert.equal(F.rateRange("qwen2.5:7b"), "2.5 to 10 credits a token");
  assert.equal(F.rateRange("llama3.3:70b"), "2.5 to 30 credits a token");
  assert.equal(F.rateNow("qwen2.5:7b", null), "2.5 now, 10 once trusted");
  assert.equal(F.rateNow("qwen2.5:7b", "A1-reputation-redundant"), "10");
  assert.equal(F.rateNow("tinyllama:latest", null), "2.5");
  assert.match(F.rateWhy("qwen2.5:7b"), /2\.5 credits while your app is still checking the computer that answers, and 10 once your app trusts it/);
  assert.match(F.rateWhy("llama3.3:70b"), /verified[^.]*up to 75/);
  assert.match(F.CREDITS_NOTE, /not money/);
  assert.doesNotMatch(F.CREDITS_NOTE, /4× a prompt|×4 on top/);
});

// The screens.
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const ST = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const draw = (f, arg) => markupString(html`${f(arg)}`);
const drawer = (name, arg) => { const d = UI.drawers[name](arg); return markupString(html`${d.h || ""}${d.b}${d.f || ""}`); };

test("Models: the list and tiles show the range, under a column named for it", () => {
  S.screen = "models"; S.modelTab = "explore"; S.mf.view = "table";
  S.adv = true;   // the list's column shows with advanced details on (decided 7 Dec)
  let page = draw(UI.screens.models);
  S.adv = false;
  assert.match(page, />Credits a token<\/th>/);
  assert.doesNotMatch(page, /Credit weight|credits ×/);
  assert.match(page, />2\.5 to 10<\/td>/, "qwen2.5:7b is ×4: 2.5 to 10");
  assert.match(page, /<th class="n" title="[^"]*still checking the computer that answers[^"]*once your app trusts it[^"]*">Credits a token/);
  assert.match(page, />Fewest credits</);
  S.mf.view = "tiles";
  page = draw(UI.screens.models);
  assert.match(page, /2\.5 to 10 credits a token/);
  assert.match(page, /2\.5 credits a token/, "a ×1 model: 2.5 either way");
  S.mf.view = "table";
  S.modelTab = "value";
  assert.doesNotMatch(draw(UI.screens.models), /credits ×/, "the planned design too");
  S.modelTab = "explore";
});

test("Model details: the range in Facts, and what each computer costs now from this app's trust in it", () => {
  // qwen2.5:7b: one computer, new to this app (A0).
  let d = drawer("model", "qwen2.5:7b");
  assert.doesNotMatch(d, /×4 on top|Credit weight/);
  assert.match(d, /<dt>Credits<\/dt><dd[^>]*>2\.5 credits a token while your app is still checking the computer that answers, up to 10 once your app trusts it, by the size its name states\.<\/dd>/);
  assert.match(d, />Credits a token: 2\.5 now, 10 once trusted</);
  // The same computer once trusted: 10.
  const rep = ST.snap.economy.reputation.find((r) => r.openhydra_peer_id === "oh_gpu3");
  const was = rep.authenticity;
  rep.authenticity = "A1-reputation-redundant";
  try {
    d = drawer("model", "qwen2.5:7b");
    assert.match(d, />Credits a token: 10</);
    assert.doesNotMatch(d, /once trusted</);
  } finally { rep.authenticity = was; }
  // A computer with no answer yet (no reputation row) reads as new to your app.
  const rows = ST.snap.economy.reputation;
  ST.snap.economy.reputation = rows.filter((r) => r.openhydra_peer_id !== "oh_gpu3");
  try { assert.match(drawer("model", "qwen2.5:7b"), /2\.5 now, 10 once trusted/); } finally { ST.snap.economy.reputation = rows; }
  // Still four columns.
  assert.equal((d.match(/<th[ >]/g) || []).length, 4);
  // A ×1 model: 2.5 whichever computer answers.
  assert.match(drawer("model", "tinyllama:latest"), /2\.5 credits a token, whichever computer answers/);
});

test("Wallet › How credits work: a true table and both worked examples", () => {
  S.screen = "wallet"; S.walletTab = "summary";
  const page = draw(UI.screens.wallet);
  assert.doesNotMatch(page, /16,000 credits|four times as much/);
  assert.match(page, /not money, and nothing is bought with them/);
  assert.match(page, /642 tokens with qwen3:8b counts 1,605 credits when a computer new to your app answers, and 6,420 when one your app trusts answers/);
  assert.match(page, /<th class="n" title="A computer new to your app">New<\/th><th class="n" title="A computer your app trusts">Trusted<\/th>/);
  assert.match(page, />Up to 12B<div class="xs dim mname">qwen3:8b<\/div><\/td><td class="n">2\.5<\/td><td class="n">10<\/td><td class="n">10<\/td>/);
  assert.match(page, />Up to 90B<div class="xs dim mname">llama3\.3:70b<\/div><\/td><td class="n">2\.5<\/td><td class="n">30<\/td><td class="n">75<\/td>/);
});

test("Status bar, Share and help say only what is true", () => {
  S.screen = "home";
  const bar = draw(UI.parts.sbar);
  // The mock has shared before: the net figure, with a true tooltip.
  assert.match(bar, /title="Tokens this computer served minus tokens it used\. Credits, shown in Wallet, are a count, not money\.">\+[\d,.k]+ tokens net<\/button>/);
  // Before sharing, the item reads "No account. Free to use." with a tooltip that says when money moves.
  const shell = readFileSync(new URL("../ui/app/shell.js", import.meta.url), "utf8");
  assert.match(shell, /"No account to make\. Chats cost no money unless you turn on payment channels in Wallet and use a computer that states a price\. [^"]*"\}">\$\{w\.everShared \? [^}]*\} tokens net` : "No account\. Free to use\."\}/);
  assert.doesNotMatch(bar, /Free for small models|weigh them by model size/);
  const share = readFileSync(new URL("../ui/app/s-share.js", import.meta.url), "utf8");
  assert.doesNotMatch(share, /which pay for larger models/);
  assert.match(share, /Each answer you give earns credits/);
  for (const f of ["s-chat.js", "s-prefs.js"]) {
    const src = readFileSync(new URL("../ui/app/" + f, import.meta.url), "utf8");
    assert.doesNotMatch(src, /larger models count for more|Larger models count for more/, f);
  }
});

test("no screen still says the old credit words (s-home.js is another builder's)", () => {
  const dir = new URL("../ui/app/", import.meta.url);
  const files = readdirSync(dir).filter((f) => f.endsWith(".js") && f !== "s-home.js").map((f) => new URL(f, dir));
  files.push(new URL("../ui/format.js", import.meta.url), new URL("../ui/econ.js", import.meta.url));
  for (const u of files) {
    const src = readFileSync(u, "utf8");
    for (const bad of ["credits ×", "×4 on top", "16,000 credits", "Free for small models"]) {
      assert.ok(!src.includes(bad), `${u.pathname.split("/").pop()} still says "${bad}"`);
    }
  }
});
