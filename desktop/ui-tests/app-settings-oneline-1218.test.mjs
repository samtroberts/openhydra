// Settings: one line each (brief discover-create-settings §3, 18 Dec 2026). Every setting shows its
// name and at most one short line; its whole explanation of before is kept word for word behind a
// small "More" on the row (a chevron that opens it in place, a button a keyboard and a screen reader
// can use, its state not saved). A warning a person must see before switching something on stays in
// view. Done in the row helper (kit.js setrow), so a new setting gets the same shape.
// Run with `node --test desktop/ui-tests/app-settings-oneline-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const kit = await import("../ui/app/kit.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/&rsaquo;/g, "›").replace(/&lt;/g, "<").replace(/&gt;/g, ">");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const TABS = ["general", "identity", "network", "sharing", "trust", "privacy", "notify", "advanced", "about"];
async function sheet(tab) { S.settingsOpen = true; S.prefTab = tab; S.prefq = ""; str(UI.settingsSheet()); await wait(10); return plain(str(UI.settingsSheet())); }
const text = (h) => h.replace(/<button class="lnk setmore"[\s\S]*?<\/button>/g, "").replace(/<[^>]+>/g, "").replace(/\s+/g, " ").trim();
/** What a person sees: the page without the explanations that are closed. */
const visible = (p) => p.replace(/<div class="setfull" id="[^"]+" hidden>[\s\S]*?<\/div>(?=<\/div>|<\/td>|<\/span>|<div)/g, "");
/** Every row's line, as [tab, name, line]. */
function lines(tab, p) {
  const out = [];
  for (const m of p.matchAll(/<div class="setrow"><div class="sl"><b>([^<]*)<\/b>(?:<div class="setline">([\s\S]*?) <button class="lnk setmore"|<div>([\s\S]*?)<\/div>)?/g)) out.push([tab, m[1], text(m[2] ?? m[3] ?? "")]);
  for (const m of p.matchAll(/<tr><td><b style="font-weight:500">([^<]*)<\/b><\/td><td class="mono sm">[^<]*<\/td><td class="sm sub">(?:<span class="setline">([\s\S]*?) <button|([^<]*))/g)) out.push([tab + " table", m[1], text(m[2] ?? m[3] ?? "")]);
  return out;
}
async function setup(saved) { mk.saved = undefined; await live.refreshState(); mk.saved = { ...(await call("get_state")).settings, ...saved }; await live.refreshState(); }

test("every setting shows at most one short line (about 70 characters), whatever the state", async () => {
  const long = [];
  for (const saved of [{}, { public_network: false, openhydra_relays: false, lan_discovery: false, keep_running_on_close: false, auto_update_check: false }]) {
    await setup(saved);
    for (const adv of [false, true]) {
      S.adv = adv;
      for (const t of TABS) for (const [tab, name, line] of lines(t, await sheet(t))) {
        // Lines that say what is so now (a computer's name, a path) aren't explanations.
        if (line.length > 76) long.push(`${tab} › ${name}: ${line.length} “${line}”`);
      }
    }
  }
  mk.saved = undefined; await live.refreshState(); S.adv = false;
  assert.deepEqual(long, []);
});

test("“More” opens the whole explanation in place; it is a button with its state said; nothing is saved", async () => {
  await setup({}); S.moreOpen = {};
  let p = await sheet("trust");
  const row = (pp) => pp.slice(pp.indexOf("<b>Only use trusted computers</b>"), pp.indexOf("</select>", pp.indexOf("<b>Only use trusted computers</b>")));
  assert.match(row(p), /<div class="setline">Skips computers with no track record with you\. Fewer models at first\. <button class="lnk setmore" id="mb-only-use-trusted-computers" aria-expanded="false" aria-controls="more-only-use-trusted-computers" aria-label="More about Only use trusted computers" data-act="moreToggle" data-arg="Only use trusted computers">More<svg[^>]*>[\s\S]*?<\/svg><\/button><\/div><div class="setfull" id="more-only-use-trusted-computers" hidden>Skips computers your app has no track record with\. Fewer models will be available at first; if no computer qualifies, a request fails and says so\. Applies the next time the local API starts\.<\/div>/);
  const stored = JSON.stringify(mk.saved), writes = [], setItem = globalThis.localStorage.setItem;
  globalThis.localStorage.setItem = (k, v) => { writes.push(k); return setItem(k, v); };
  try { UI.acts.moreToggle("Only use trusted computers"); } finally { globalThis.localStorage.setItem = setItem; }
  assert.deepEqual(writes, [], "nothing written to storage");
  p = await sheet("trust");
  assert.match(row(p), /aria-expanded="true" aria-controls="more-only-use-trusted-computers" aria-label="Less about Only use trusted computers" data-act="moreToggle" data-arg="Only use trusted computers">Less<svg/);
  assert.match(row(p), /<div class="setfull" id="more-only-use-trusted-computers" >Skips computers your app has no track record with\./, "open: not hidden");
  assert.equal(JSON.stringify(mk.saved), stored, "nor in the settings");
  UI.acts.moreToggle("Only use trusted computers");
  assert.match(row(await sheet("trust")), /aria-expanded="false"[\s\S]*hidden>/);
  // Ids are unique on each tab, so a repaint keeps the focus on the button pressed.
  for (const t of TABS) {
    const ids = [...(await sheet(t)).matchAll(/ id="(m[bo][^"]*)"/g)].map((m) => m[1]);
    assert.equal(new Set(ids).size, ids.length, t);
  }
  assert.equal(UI.acts.moreToggle(""), false); assert.equal(UI.acts.moreToggle(undefined), false);
});

test("the explanations of before are kept word for word behind “More”", async () => {
  await setup({}); S.adv = true;
  let all = ""; for (const t of TABS) all += (await sheet(t)) + "\n";
  const full = [...all.matchAll(/<div class="setfull" id="[^"]+" hidden>([\s\S]*?)<\/div>(?=<\/div>|<\/td>|<\/span>|<div)/g)].map((m) => text(m[1])).join("\n");
  for (const old of [
    "Shown in this app, and offered as this computer's name when you join a private group.",
    "Adds technical detail across the app: peer ids, token counts, receipts, per-request controls, and the peers, directory and logs views. Off by default.",
    "Drawn at random from OpenHydra's logo, for this app's sidebar. Only you see it; it isn't sent anywhere.",
    "Your identity is a pair of keys on this computer: one for sharing your models, one for chatting and joining groups. There is no account and nothing to sign in to.",
    "Saves both keys in one file protected by a passphrase. Without it, a lost computer means a new identity, and your reputation and group ownership start over.",
    "You lose your reputation, your credits with each computer, and ownership of your groups.",
    "Off is for a private deployment: only your own bootstrap servers and computers on your local network, no OpenHydra relays, and no downloads from Hugging Face unless you allow them. Update checks still go to dl.openhydra.co unless automatic checks are off. A computer that is on both networks can still tell yours about public ones.",
    "Connects at once to other OpenHydra computers on the same Wi-Fi. They learn this computer's peer id and addresses.",
    "Applies the port, the bootstrap servers and the checks under Trust and safety. Chats in progress are cut off.",
    "Adding a server asks “Change network settings?” first, because a wrong list can cut you off or point you at someone else's network. Restart the local API and sharing to apply.",
    "Only computers using the same name and the same bootstrap servers count as your network. Computers on your local network with another name are disconnected. On its own it doesn't take this computer off the public network.",
    "Asks your router (PCP) to open the sharing ports to incoming IPv6 connections from anyone. It only helps when sharing also listens on IPv6: add /ip6/::/tcp/4111 under Listen on. Leave it empty to not ask.",
    "Lets other people's apps test that your engine runs the model it claims, by scoring short test texts (at most 2 at once). Passing raises your trust level. Applies the next time you start sharing.",
    "Now and then your app sends one of your questions to a second computer and compares the answers. That second computer sees the question too. Off uses made-up test questions instead. Only questions sent with temperature 0 to public models are used, never a private group's. Applies the next time the local API starts.",
    "Recounts what a provider charges for, and corrects it. The switch decides whether a model's word-list may be fetched from Hugging Face the first time, which tells Hugging Face that you use that model; off, only word-lists already here are used. In a private deployment it starts off. Applies the next time the local API starts.",
    "There is no single wait today: each step gets 30 seconds, and a reply that stops arriving for 2 minutes is dropped; then the next computer is tried. A fixed wait is an environment variable only, for replies that are not streamed.",
    "Needed to connect at all: bootstrap servers, relays and the computers you talk to see them.",
  ]) assert.ok(full.includes(old), old);
  S.adv = false;
});

test("what warns before a risk stays in view, not behind “More”", async () => {
  await setup({}); S.adv = true;
  const seen = (p) => text(visible(p));
  const net = seen(await sheet("network")), trust = seen(await sheet("trust")), adv = seen(await sheet("advanced"));
  for (const w of [
    "A computer that is on both networks can still tell yours about public ones.",
    "On its own it doesn't take this computer off the public network.",
    "Anyone who has the file can join, and losing it loses access.",
    "Every computer not in the file, except bootstrap servers, is refused.",
    "On a computer that only belongs to a group, other members can't connect to it: leave this off there.",
    "An address on a public interface can be reached from the internet if your router lets it through.",
    "Asks your router to open sharing ports to IPv6 connections from anyone.",
    "A wrong list can cut you off, or point you at someone else's network.",
    "Applies network changes. Chats in progress are cut off.",
  ]) assert.ok(net.includes(w), w);
  assert.ok(trust.includes("That second computer sees the question too."), "audit");
  assert.ok(trust.includes("On, a model's word-list may be fetched from Hugging Face, which tells it you use that model."), "word-lists");
  assert.ok(adv.includes("It holds IP addresses and paths with your user name, never keys or chats."), "logs");
  // In a private deployment: the update check leaves it, said in General and in the privacy table.
  await setup({ public_network: false, openhydra_relays: false, lan_discovery: false });
  assert.ok(seen(await sheet("general")).includes("In a private deployment too: it asks dl.openhydra.co."), "general");
  assert.ok(seen(await sheet("privacy")).includes("In a private deployment too: a connection outside it."), "privacy");
  const off = seen(await sheet("network"));
  assert.ok(off.includes("Off now: only your own bootstrap servers and your local network are used."));
  assert.ok(off.includes("On, they learn this computer's peer id and addresses."), "local discovery off: what switching it on shows");
  // Relays off on the public network: what that does now, in view.
  await setup({ openhydra_relays: false });
  assert.ok(seen(await sheet("network")).includes("Off: people outside may not reach your models, and fewer models may answer you."));
  mk.saved = undefined; await live.refreshState(); S.adv = false;
});

test("the confirmations are not shortened", async () => {
  await setup({});
  const p = UI.acts.prefToggle("public_network"); await wait(2);
  assert.match(S.confirm.body, /^This computer is off OpenHydra's public network: it reaches only your own bootstrap servers and, if local discovery is on, computers on your local network\. No OpenHydra relays or downloads\. Update checks still go to dl\.openhydra\.co unless you turn off automatic checks \(Settings › General\)\. Public models disappear from this computer's lists\./);
  UI.acts.confirmNo(); await p;
  mk.saved = undefined; await live.refreshState();
});

test("the row helper: without an explanation a row is drawn as before (other screens are unchanged); with one, the same shape for every setting", () => {
  assert.equal(str(kit.setrow("Name", "A line.", html`<i>c</i>`)), '<div class="setrow"><div class="sl"><b>Name</b><div>A line.</div></div><i>c</i></div>');
  assert.equal(str(kit.setrow("Name", "", html`<i>c</i>`)), '<div class="setrow"><div class="sl"><b>Name</b></div><i>c</i></div>');
  S.moreOpen = {};
  const m = str(kit.setrow("A new one", "Short.", "", "The whole of it.", html`<div class="said warn">Mind this.</div>`));
  assert.match(m, /^<div class="setrow"><div class="sl"><b>A new one<\/b><div class="setline">Short\. <button class="lnk setmore" id="mb-a-new-one" aria-expanded="false" aria-controls="more-a-new-one"[^>]*>More<svg[\s\S]*?<\/button><\/div><div class="said warn">Mind this\.<\/div><div class="setfull" id="more-a-new-one" hidden>The whole of it\.<\/div><\/div><\/div>$/);
  // Text from anywhere stays text.
  assert.doesNotMatch(str(kit.setrow("<img>", "<i>", "", "<script>")), /<img>|<i>|<script>/);
});
