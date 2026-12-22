// Step L7 (9 Dec 2026): cards that work as keys, and a model's source link. Built from
// docs/plans-2026-12-09/cards-holder-contract.md §16: the card maker's third choice and its source
// row, the share sheet of a card that works as a key, My cards (state, use, cancel), Add a card's
// verdicts, the source in the card viewer and Model details, Share models' fourth choice and the
// "no group" binding, the chat error, the local API line. And where the key may go: only in the share
// sheet's link box, the clipboard, and save_card_file's `link`. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-holder-cards.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cards = await import("../ui/app/s-cards.js");
const share = await import("../ui/app/s-share.js");
const chats = await import("../ui/app/chats.js");
const warn = await import("../ui/app/cardwarn.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
const OWN = "5a1f".repeat(16), NG = "0".repeat(64);
mk.swarms = [{ swarm_public_key: OWN, fingerprint: "5A1F", label: "Family", role: "owner", created_at: 0, members: [], member_count: 0, pending: [], catalogue: [], catalogue_version: 0, proposed_models: [], advertised: [] }];
// Everything written to the console, to check a key never is.
const logged = [];
for (const k of ["log", "info", "warn", "error", "debug"]) { const f = console[k].bind(console); console[k] = (...a) => { logged.push(a.map(String).join(" ")); f(...a); }; }
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const copied = [];
navigator.clipboard.writeText = async (t) => { copied.push(t); };
const opened = [];
globalThis.open = (u) => { opened.push(u); return null; };
const dialog = () => plain(str(UI.modals.cardnew().b));
const WIN = { querySelectorAll: () => [], querySelector: () => null };

async function setPolicy(p, sharing = mk.provider) {
  mk.sharePolicy = { version: 3, default_scope: "global", default_global_consent: 1, global_consent: {}, scopes: {}, swarms: {}, ...p };
  mk.provider = sharing;
  await live.refreshState(); await live.refreshPolicy(); await live.refreshStatus();
}
function maker(model, reach = "") {
  Object.assign(S.cw, { step: 1, model, reach, group: "", consent: false, busy: false, pin: "", pout: "", pricedFor: model, ttl: "30", includeGuess: false, noSource: false, srcOpen: false, srcText: "", srcMsg: "", srcErr: "", anyway: undefined });
  S.modal = { name: "cardnew" }; UI.modals.cardnew();
}
async function holderCard(model = "tinyllama:latest") {
  await setPolicy({ mode: "all", models: [] }, true);
  maker(model); await UI.acts.cwNext();
  UI.acts.cwReach("holder"); S.cw.consent = true; await UI.acts.cwNext();
  UI.modals.cardnew(); await wait(20);
  await UI.acts.cardCreate();
}
/** Answer the in-app question an action asks, with yes or no. */
async function withConfirm(run, yes) {
  const p = run();
  for (let i = 0; i < 50 && !S.confirm; i++) await wait(5);
  const asked = S.confirm ? { ...S.confirm } : null;
  if (asked) (yes ? UI.acts.confirmYes : UI.acts.confirmNo)();
  await p;
  return asked;
}
const freshKept = async () => { localStorage.setItem("oh_mock_made_cards", "[]"); await cards.loadMade(); };

test("card maker: 'Only people who hold the card' is a real choice; it shares the model with card holders and makes a card that works as a key", async () => {
  await freshKept();
  await setPolicy({ mode: "list", models: [] }, true);
  mk.holderAsked = []; mk.exportArgs = [];
  maker("llama3.2:1b"); await UI.acts.cwNext();
  let d = dialog();
  assert.match(d, /data-act="cwReach" data-arg="holder" ?><span class="rb"><\/span><span class="ob"><b>Only people who hold the card<\/b>/);
  assert.doesNotMatch(d, /Being built: the card will carry a key/);
  UI.acts.cwReach("holder");
  assert.match(dialog(), /I'm allowed to share this model under its licence/, "the licence box, as for everyone");
  assert.match(str(UI.modals.cardnew().f), /data-act="cwNext" disabled/);
  S.cw.consent = true; await UI.acts.cwNext();
  await UI.acts.cardCreate();
  assert.equal(S.cw.step, 4);
  assert.equal(mk.sharePolicy.scopes["llama3.2:1b"], "holder", "shared with card holders");
  assert.deepEqual(mk.holderAsked, ["llama3.2:1b"], "the backend's own question was asked");
  const a = mk.exportArgs.at(-1);
  assert.equal(a.holder, true); assert.equal(a.swarm, null);
  assert.equal(mk.exports.at(-1).holder, true);
});

test("a declined 'Let card holders use…?' leaves sharing and the card list as they were, quietly", async () => {
  await freshKept();
  await setPolicy({ mode: "all", models: [] }, true);
  const before = JSON.stringify(mk.sharePolicy);
  mk.exportArgs = []; mk.declineHolder = true; S.toasts = [];
  maker("tinyllama:latest"); await UI.acts.cwNext(); UI.acts.cwReach("holder"); S.cw.consent = true; await UI.acts.cwNext();
  await UI.acts.cardCreate();
  mk.declineHolder = false;
  assert.equal(S.cw.step, 3);
  assert.equal(JSON.stringify(mk.sharePolicy), before);
  assert.equal(mk.exportArgs.length, 0);
  assert.equal((await call("made_cards")).cards.length, 0);
  assert.ok(!S.toasts.some((t) => t.err));
});

test("a model named as uncensored: the app's own explanation for card holders first, then the agreement; Cancel changes nothing", async () => {
  mk.extraOllama = ["llama3.2:1b-abliterated"]; await live.refreshEngines();
  await setPolicy({ mode: "all", models: [] }, true);
  const before = JSON.stringify(mk.sharePolicy);
  mk.nativeAsked = []; mk.exportArgs = [];
  maker("llama3.2:1b-abliterated"); await UI.acts.cwNext(); UI.acts.cwReach("holder"); S.cw.consent = true; await UI.acts.cwNext();
  const back = S.modal;
  await UI.acts.cardCreate();
  assert.equal(S.modal.name, "hostgate", "the explanation first");
  let g = UI.modals.hostgate(S.modal.arg), b = plain(str(g.b));
  assert.equal(plain(str(html`${g.t}`)), "Before you let card holders use llama3.2:1b-abliterated");
  assert.match(b, /Anyone who holds a card for it can send it requests\./);
  assert.match(str(g.f), />Allow card holders</);
  // Cancel: back to the card maker, nothing saved, nothing made.
  UI.acts.close();
  assert.equal(S.modal, back);
  assert.equal(JSON.stringify(mk.sharePolicy), before); assert.equal(mk.exportArgs.length, 0);
  // Agreed: the agreement goes with the change, the backend asks once more, the card is made.
  await UI.acts.cardCreate();
  S.hostOk = true; await UI.acts.hostAgree();
  assert.ok(mk.sharePolicy.uncensored_consent["llama3.2:1b-abliterated"] > 0);
  assert.equal(mk.sharePolicy.scopes["llama3.2:1b-abliterated"], "holder");
  assert.ok(mk.nativeAsked.includes("llama3.2:1b-abliterated"));
  assert.equal(mk.exportArgs.at(-1).holder, true);
  // Share models: the same explanation before card holders; then the change.
  await setPolicy({ mode: "list", models: [] }, false);
  await UI.acts.setReach("link:llama3.2:1b-abliterated");
  assert.equal(S.modal.name, "hostgate"); assert.equal(S.modal.arg.why, "holder");
  assert.equal(mk.sharePolicy.models.length, 0, "nothing yet");
  S.hostOk = true; await UI.acts.hostAgree();
  assert.equal(mk.sharePolicy.scopes["llama3.2:1b-abliterated"], "holder");
  assert.ok(mk.sharePolicy.uncensored_consent["llama3.2:1b-abliterated"] > 0, "agreement sent with the first share too");
  S.modal = null; mk.extraOllama = []; await live.refreshEngines();
});

test("where it came from: found, a guess to tick, not known with a field to add one; leave it off for older apps", async () => {
  await setPolicy({ mode: "all", models: [] }, false);
  mk.modelSourceState = undefined; mk.typedSources = {};
  maker("tinyllama:latest"); await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext();
  dialog(); await wait(20);
  let d = dialog();
  assert.match(d, /<h4>Where it came from<\/h4><span class="sm">From tinyllama:latest in the Ollama library\. Found on this device\.<\/span>/);
  assert.match(d, /<b>Leave the source off so older apps can open this card<\/b><div>A card that states a source needs a newer app than v0\.3\.25 to open it\.<\/div>/);
  mk.exportArgs = [];
  UI.acts.toggle("cw.noSource");
  await UI.acts.cardCreate();
  assert.equal(mk.exportArgs.at(-1).noSource, true, "left off");
  // A guess: off unless ticked.
  mk.modelSourceState = "guess";
  maker("llama3.2:1b"); await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext();
  dialog(); await wait(20);
  d = dialog();
  assert.match(d, /Probably from lmstudio-community\/Llama-3\.2-1B-Instruct-GGUF on Hugging Face \(from the folder it is in\)\./);
  assert.match(d, /data-arg="cw\.includeGuess"><span class="cb"><\/span><span>Put this on the card<\/span>/);
  // It may be wrong: the right one can be typed.
  assert.match(d, /data-act="cwSrcOpen">Not right\? Type the source…</);
  UI.acts.toggle("cw.includeGuess");
  mk.exportArgs = [];
  await UI.acts.cardCreate();
  assert.equal(mk.exportArgs.at(-1).includeGuess, true);
  // Not known: add one; each answer said in words.
  mk.modelSourceState = undefined;
  maker("llama3.2:1b"); await UI.acts.cwNext(); S.cw.consent = true; await UI.acts.cwNext();
  dialog(); await wait(20);
  d = dialog();
  assert.match(d, /Not known\. Where this file came from isn't recorded on this device\.[\s\S]*data-act="cwSrcOpen">Add a source…/);
  UI.acts.cwSrcOpen();
  assert.match(dialog(), /Save \(checks huggingface\.co\)/);
  S.cw.srcText = "not a source!"; await UI.acts.cwSrcSave();
  assert.match(dialog(), /That isn't a source\. Type a Hugging Face repository \(org\/repo\) or an Ollama model name \(name:tag\)\./);
  S.cw.srcText = "someone/notfound-GGUF"; await UI.acts.cwSrcSave();
  assert.match(dialog(), /someone\/notfound-GGUF wasn't found, or isn't public\./);
  S.cw.srcText = "unsloth/Llama-3.2-1B-Instruct-inrepo"; await UI.acts.cwSrcSave();
  assert.match(dialog(), /Your file is in this repository\./);
  dialog(); await wait(20);
  assert.match(dialog(), /You added this source; others see it as your statement\./);
  mk.saved = { ...(mk.saved || {}), public_network: false }; await live.refreshState();
  UI.acts.cwSrcOpen(); S.cw.srcText = "unsloth/other-GGUF"; await UI.acts.cwSrcSave();
  assert.match(dialog(), /Saved\. This device isn't on the public network, so the source wasn't checked\./);
  mk.saved.public_network = true; await live.refreshState(); mk.typedSources = {};
});

test("the share sheet of a card that works as a key: the warning, the link hidden until Show, and the key only in its box", async () => {
  await freshKept();
  mk.cardLinkCalls = 0;
  await holderCard();
  let d = dialog();
  assert.match(d, /This link is a key\. Anyone who has it can use tinyllama:latest until the card expires or you cancel it\. Send it only to people you trust\./);
  assert.ok(d.indexOf("This link is a key") < d.indexOf(">WhatsApp<"), "the warning comes before every share target");
  await wait(20); d = dialog();
  assert.equal(mk.cardLinkCalls, 1, "the link is asked for with card_link");
  const link = mk.lastLink;
  assert.ok(link && link.startsWith("openhydra:card:"));
  assert.match(d, /<code class="code one grow keybox">openhydra:card:… \(hidden\)<\/code>/);
  assert.ok(!d.includes(link), "hidden until Show");
  UI.acts.toggle("keyShown");
  d = dialog();
  const at = d.indexOf(link);
  assert.ok(at > 0 && d.lastIndexOf('<code class="code one grow keybox">', at) > d.lastIndexOf("</code>", at), "shown only in the link box");
  assert.equal(d.split(link).length, 2, "once");
  UI.acts.toggle("keyShown");
  // Closed: the link is forgotten; opened again, it is asked for again.
  S.modal = null; for (const f of UI.after) f(WIN);
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(20);
  assert.equal(mk.cardLinkCalls, 2);
  S.modal = null; for (const f of UI.after) f(WIN);
});

test("sharing a key: X and Reddit ask first; every target gets the message on the clipboard, never in a web address; Copy and Save", async () => {
  await freshKept(); await holderCard();
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(20);
  const link = mk.lastLink;
  copied.length = 0; opened.length = 0;
  let asked = await withConfirm(() => UI.acts.cardShareTo("x|tinyllama:latest"), false);
  assert.equal(asked.title, "Post a key publicly?");
  assert.equal(asked.body, "Everyone who sees the post will be able to use tinyllama:latest on this device. You can cancel the card later.");
  assert.equal(asked.yes, "Post anyway");
  assert.equal(opened.length, 0); assert.equal(copied.length, 0, "Cancel: nothing copied or opened");
  await withConfirm(() => UI.acts.cardShareTo("reddit|tinyllama:latest"), true);
  assert.deepEqual(opened, ["https://www.reddit.com/submit"]);
  // Plain links since 11 Dec (the preview function is parked): the key only after the #.
  assert.ok(copied[0].endsWith("https://openhydra.co/card#" + link) && !copied[0].includes("openhydra.co/c/"), "the plain link, the key only after the #");
  opened.length = 0; S.toasts = [];
  asked = await withConfirm(() => UI.acts.cardShareTo("whatsapp|tinyllama:latest"), true);
  assert.equal(asked, null, "WhatsApp opens without asking");
  assert.deepEqual(opened, ["https://web.whatsapp.com/"]);
  assert.equal(S.toasts.at(-1).msg, "Message copied. Paste it into WhatsApp.");
  copied.length = 0; S.toasts = [];
  await UI.acts.cardCopy("link|tinyllama:latest");
  assert.deepEqual(copied, [link]);
  assert.equal(S.toasts.at(-1).msg, "Copied. Anyone you paste it to can use the model.");
  await UI.acts.cardSave("tinyllama:latest");
  assert.equal(mk.savedCardFile.link, link, "the file carries its key");
  S.modal = null; for (const f of UI.after) f(WIN);
});

test("the key goes nowhere else: not in any other command, toast, console line, or screen", async () => {
  await freshKept(); mk.callLog = [];
  await holderCard();
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(20);
  await UI.acts.cardShareTo("whatsapp|tinyllama:latest"); await UI.acts.cardShareTo("email|tinyllama:latest");
  await UI.acts.cardCopy("web|tinyllama:latest"); await UI.acts.cardSave("tinyllama:latest");
  const link = mk.lastLink, secret = JSON.parse(atob(link.slice("openhydra:card:holder.".length).replace(/-/g, "+").replace(/_/g, "/"))).holder_secret;
  // Allowed: save_card_file's link. Never: every other command, save_card_image and card_summary included.
  const bad = mk.callLog.filter(([cmd, a]) => (a.includes(link) || a.includes(secret)) && cmd !== "save_card_file");
  assert.deepEqual(bad, [], "only save_card_file's link carries it");
  assert.ok(!mk.callLog.some(([cmd, a]) => (cmd === "save_card_image" || cmd === "card_summary") && (a.includes(link) || a.includes(secret))));
  assert.ok(mk.callLog.some(([cmd, a]) => cmd === "save_card_file" && JSON.parse(a).link === link));
  for (const t of S.toasts) assert.ok(!t.msg.includes(link) && !t.msg.includes(secret), "toast: " + t.msg);
  assert.ok(!logged.some((l) => l.includes(secret)), "console");
  S.modal = null; for (const f of UI.after) f(WIN);
  S.screen = "cards"; S.cardTab = "mine";
  const screens = [str(UI.screens.cards()), str(UI.drawers.card("tinyllama:latest").b), str(UI.pops.cardmenu("tinyllama:latest"))].join("");
  assert.ok(!screens.includes(link) && !screens.includes(secret), "My cards, its details and its menu");
});

test("My cards: a key card's state, its use, Cancel (asked natively), and Remove off while it is active", async () => {
  await freshKept();
  await holderCard();                 // active
  await holderCard("llama3.2:1b");   // the second: over a thousand devices in the mock
  await cards.loadMade();
  S.screen = "cards"; S.cardTab = "mine";
  let out = plain(str(UI.screens.cards()));
  assert.match(out, /Card holders only/);
  assert.match(out, /Active · \d+ days left/);
  assert.match(out, /\d+ requests? this week · last used [^·]+ · (3 devices|1,000\+ devices)/);
  assert.match(out, /1,000\+ devices/);
  assert.match(out, /Public and group cards carry no secret: to cut access, stop sharing the model, or remove the person from the group\. Cards for card holders can be cancelled one by one\./);
  const key = [...out.matchAll(/data-arg="cardmenu\|([^|"]+)\|220"/g)].map((x) => x[1]).find((k) => k.startsWith("tinyllama"));
  let menu = plain(str(UI.pops.cardmenu(key)));
  assert.match(menu, /data-act="cardCancel" data-arg="tinyllama:latest">[\s\S]*Cancel this card…/);
  assert.match(menu, /<button class="mi" disabled title="This card works as a key and is still active\. Cancel it first\.">[\s\S]*This card works as a key and is still active\. Cancel it first\./);
  // The details: the week's chart, the devices and the card id.
  const det = plain(str(UI.drawers.card(key).b));
  assert.match(det, /<svg class="chart"/); assert.match(det, /<dt>Card id<\/dt><dd class="mono">[0-9a-f]{8}<\/dd><dt>Devices<\/dt><dd>(3|1,000\+)<\/dd>/);
  // Keep it: nothing changes.
  mk.declineCancel = true; S.toasts = [];
  await UI.acts.cardCancel(key);
  mk.declineCancel = false;
  assert.ok(!S.toasts.length, "nothing said");
  assert.match(plain(str(UI.screens.cards())), /Active · \d+ days left/);
  await UI.acts.cardCancel(key);
  out = plain(str(UI.screens.cards()));
  assert.match(out, /class="pill bad">Cancelled [^<]+</);
  assert.match(plain(str(UI.pops.cardmenu(key))), /data-act="cardDelete"/, "a cancelled card can be removed");
  // Paused: its model is no longer shared with card holders.
  await setPolicy({ mode: "all", models: [], scopes: { "llama3.2:1b": "global" } }, true);
  await cards.loadMade();
  assert.match(plain(str(UI.screens.cards())), /Paused: llama3\.2:1b isn't shared with card holders now/);
  // A public card: not counted, with why.
  await call("export_card", { model: "tinyllama:latest" }); await cards.loadMade();
  assert.match(plain(str(UI.screens.cards())), /title="Requests for public and group cards don't say which card they came from, so they can't be counted per card\.">Not counted</);
});

test("Add a card: a card that works as a key says so and where its key is kept; one missing its key can't be added", async () => {
  S.ca = { src: "paste", text: "openhydra:card:holder.abc", stage: "", file: "", err: "", more: "", busy: false };
  S.modal = { name: "cardadd" }; UI.modals.cardadd();
  await UI.acts.cardVerify();
  let o = UI.modals.cardadd(), b = plain(str(o.b));
  assert.match(b, /A card that works as a key\.<\/b> Anyone who has this link can use granite4\.1:3b on the peer that made it\. <button class="lnk setmore" id="mb-cards-add-holder-note"[\s\S]*?<\/button><\/span><div class="setfull" id="more-cards-add-holder-note" hidden>The owner can see how often this card is used\./);
  assert.match(b, /its key is kept on this device in a file only your account can read\. Removing the card deletes the key\./);
  assert.match(b, /<dt>Source<\/dt><dd>ibm-granite\/granite-4\.1-3b-GGUF on Hugging Face <span class="dim sm"[^>]*>\(stated by the sharer\)<\/span>/);
  S.ca = { src: "paste", text: "openhydra:card:nokey.abc", stage: "", file: "", err: "", more: "", busy: false };
  await UI.acts.cardVerify();
  o = UI.modals.cardadd(); b = plain(str(o.b));
  assert.match(b, /This card is missing its key\.<\/b> Ask the person who sent it for the full link\./);
  assert.doesNotMatch(str(o.f), /cardAddDone/, "no Add");
  await assert.rejects(call("import_card", { input: "openhydra:card:nokey.abc" }));
  // Added, then removed: the key goes with it.
  S.ca = { src: "paste", text: "openhydra:card:holder.abc", stage: "", file: "", err: "", more: "", busy: false };
  await UI.acts.cardVerify(); await UI.acts.cardAddDone();
  const c = (await call("list_cards")).find((x) => x.holder_key);
  S.toasts = [];
  await UI.acts.cardRemove(c.libp2p_peer_id + "~" + encodeURIComponent(c.model_id));
  assert.equal(S.toasts.at(-1).msg, "Removed. The key was deleted from this device.");
  S.modal = null;
});

test("a source is the sharer's statement: shown as text, opened only on click, only for Hugging Face and Ollama", async () => {
  assert.deepEqual(cards.sourceWords("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main"), { words: "Qwen/Qwen2.5-0.5B-Instruct-GGUF on Hugging Face", url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF" });
  assert.deepEqual(cards.sourceWords("ollama:library/qwen2.5@0.5b"), { words: "qwen2.5:0.5b in the Ollama library", url: "https://ollama.com/library/qwen2.5" });
  assert.deepEqual(cards.sourceWords("ollama:someone/model@latest"), { words: "someone/model:latest in the Ollama library", url: "https://ollama.com/someone/model" });
  for (const bad of ["https://evil/x", "hf:../x@main", "hf:a..b/c@main", "hf:a/b", "hf:a--b/c@main", "civitai:123/456@1", "hf:a/<b>@main", ""]) assert.equal(cards.sourceWords(bad), null, bad);
  opened.length = 0;
  UI.acts.openSourceLink("hf:Qwen/Qwen2.5-0.5B-Instruct-GGUF@main"); UI.acts.openSourceLink("https://evil/x"); await wait(5);
  assert.deepEqual(opened, ["https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF"]);
  // Model details: what sharers state, a disagreement, and this computer's own record.
  S.screen = "models";
  UI.drawers.model("qwen2.5:7b"); await wait(20);
  assert.match(plain(str(UI.drawers.model("qwen2.5:7b").b)), /<dt>Source \(stated by the sharer\)<\/dt><dd>Qwen\/Qwen2\.5-7B-Instruct-GGUF on Hugging Face/);
  UI.drawers.model("llama3:latest"); await wait(20);
  assert.match(plain(str(UI.drawers.model("llama3:latest").b)), /Peers sharing this model state different sources \(meta-llama\/Meta-Llama-3-8B-Instruct on Hugging Face; someone\/llama3-copy on Hugging Face\)\./);
  mk.modelSourceState = undefined;
  UI.drawers.model("tinyllama:latest"); await wait(20);
  assert.match(plain(str(UI.drawers.model("tinyllama:latest").b)), /<dt>Where it came from<\/dt><dd>From tinyllama:latest in the Ollama library\. Found on this device\.<\/dd>/);
});

test("Share models: 'Only people who hold a card' is a real choice; with no card yet it says so; the 'no group' binding is never shown", async () => {
  await freshKept();
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" } }, true);
  const menu = plain(str(UI.pops.reach("tinyllama:latest")));
  assert.match(menu, /data-act="setReach" data-arg="link:tinyllama:latest">[\s\S]*Only people who hold a card<\/b><span class="xs dim">Not listed\. Only people you send a card to<\/span>/);
  assert.doesNotMatch(menu, /isn't possible|class="planned/);
  S.toasts = [];
  await UI.acts.setReach("link:tinyllama:latest");
  assert.equal(mk.sharePolicy.scopes["tinyllama:latest"], "holder");
  await wait(10);
  assert.ok(S.toasts.some((t) => t.msg === "Nobody can use it until you send a card." && t.act === "cardForModel"));
  assert.deepEqual(mk.sharePolicy.swarms["tinyllama:latest"], [NG], "the backend's 'no group' binding");
  await live.refreshPolicy();
  // Never shown as a group: the row, the groups dialog, the card maker.
  S.screen = "share"; S.shareTab = "models";
  const rows = plain(str(UI.screens.share()));
  assert.ok(!rows.includes(NG)); assert.match(rows, /Card holders/);
  assert.deepEqual((await share.shareStateOf("tinyllama:latest")).swarms, []);
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" }, swarms: { "tinyllama:latest": [NG] } }, true);
  S.modal = { name: "groupscope", arg: "tinyllama:latest" };
  const gs = UI.modals.groupscope ? plain(str(UI.modals.groupscope("tinyllama:latest").b)) : "";
  assert.ok(!gs.includes(NG) && !gs.includes("0000 0000"));
  maker("tinyllama:latest"); await UI.acts.cwNext(); UI.acts.cwReach("group");
  const d = dialog();
  assert.ok(!d.includes(NG)); assert.equal(S.cw.group, OWN);
  S.modal = null;
});

test("the warning: going to card holders stops public cards; leaving card holders pauses theirs", () => {
  const c = (kind, extra = {}) => ({ model: "m:1b", kind, swarm: null, status: "valid", expires_at_ms: Date.now() + 86400000, ...extra });
  const list = [c("public"), c("private", { swarm: OWN }), c("holder", { access: { status: "active" } }), c("holder", { access: { status: "cancelled" } })];
  assert.deepEqual(warn.cardsThatStop(list, "m:1b", "holder"), { public: 1, group: 0, holder: 0 });
  assert.deepEqual(warn.cardsThatStop(list, "m:1b", "private"), { public: 1, group: 0, holder: 1 }, "a cancelled one isn't counted");
  assert.deepEqual(warn.cardsThatStop(list, "m:1b", "global"), { public: 0, group: 0, holder: 0 });
});

test("chat: a key card's failure shows the gateway's sentence, and offers nothing but trying again", async () => {
  mk.importedCards = [{ model_id: "granite4.1:3b", holder_key: "ab12".repeat(16), libp2p_peer_id: "12D3KooWMockCardProvider99xyzABCDEF" }];
  for (const f of UI.boot) if (f.name === "readHolderModels") await f();
  const msg = "granite4.1:3b: the card's peer isn't taking requests with this card (it may have been cancelled, or the model is paused or not shared right now). A card that works as a key is used only with its own peer, so nothing else was tried.";
  const e = chats.explain(Object.assign(new String(msg), { details: { private: true, reason: "closed" } }), { secs: 1, model: "granite4.1:3b" });
  assert.equal(e.title, msg);
  assert.deepEqual(e.acts.map((a) => a[1]), ["retrySame"], "no other computer, no groups");
  mk.importedCards = [];
});

test("the local API says that its keys also reach key cards held here", () => {
  S.screen = "connect"; S.connectTab = "api";
  assert.match(plain(str(UI.screens.connect())), /Anyone using this local API with one of its keys can also use the models of cards that work as keys held on this device\./);
});

test("My cards when the list can't be read, or a newer app wrote it: said in place of the list; Start a new list asks first", async () => {
  await freshKept();
  S.screen = "cards"; S.cardTab = "mine";
  mk.madeCardsDamaged = true; await cards.loadMade();
  let out = plain(str(UI.screens.cards()));
  assert.match(out, /<b>Your list of cards can't be read\.<\/b> Cards that work as a key made on this device can't be accepted by this device until it is fixed\. The list was left as it is\./);
  assert.match(out, /data-act="cardsStartNew">Start a new list…/);
  assert.doesNotMatch(out, /still work/);
  // Refusals say the backend's sentence.
  S.toasts = [];
  await call("export_card", { model: "tinyllama:latest" }).catch(() => {});
  await assert.rejects(call("cancel_made_card", { model: "m", id: "abcdef12" }), /wasn't changed/);
  // Declined: nothing changes.
  mk.declineStartNew = true; await UI.acts.cardsStartNew(); mk.declineStartNew = false;
  assert.match(plain(str(UI.screens.cards())), /Your list of cards can't be read/);
  await UI.acts.cardsStartNew();
  assert.doesNotMatch(plain(str(UI.screens.cards())), /can't be read/);
  assert.equal(S.toasts.at(-1).msg, "Started a new list of cards.");
  mk.madeCardsNewer = true; await cards.loadMade();
  out = plain(str(UI.screens.cards()));
  assert.match(out, /<b>Your list of cards was written by a newer version of OpenHydra\.<\/b> It was left as it is\. Update the app to see it\./);
  assert.doesNotMatch(out, /Start a new list/);
  mk.madeCardsNewer = false; await cards.loadMade();
});

test("Settings › Privacy's hidden logos come from the backend's list, so ones hidden elsewhere show too", async () => {
  const logos = await import("../ui/app/logos.js");
  mk.hiddenLogos = new Set(["unsloth", "somebody"]);   // hidden earlier, not by this page
  await logos.loadHiddenLogos();
  S.settingsOpen = true; S.prefTab = "privacy";
  let p = plain(str(UI.settingsSheet()));
  assert.match(p, /Hidden logos[\s\S]*somebody[\s\S]*data-act="unhideLogo" data-arg="somebody">Show again[\s\S]*unsloth/);
  await UI.acts.unhideLogo("somebody");
  p = plain(str(UI.settingsSheet()));
  assert.doesNotMatch(p, /somebody/);
  assert.equal(localStorage.getItem("oh_hidden_logos"), null, "the page keeps no list of its own");
  S.settingsOpen = false; mk.hiddenLogos = new Set();
});

// ── link previews (contract 19) ──
const SUMMARY_LINK = /^https:\/\/openhydra\.co\/c\/([A-Za-z0-9_-]{100,500})#(openhydra:card:.+)$/;
async function webCopied(key) { copied.length = 0; await UI.acts.cardCopy("web|" + key); await wait(5); return copied[0]; }
async function sheetFor(key) { S.modal = { name: "cardshare", arg: key }; str(UI.modals.cardshare(key).b); await wait(20); return plain(str(UI.modals.cardshare(key).b)); }
/** The parked preview links, turned on in the page and the stand-in backend for the tests of their code. */
function previews(on) { cards.cardLinks.previews = on; mk.cardPreviewLinks = on; cards.forgetSummaries(); }

// Owner, 11 Dec 2026 (contract, "Changed 11 Dec 2026: plain card links only"): the preview function is
// parked, so every share path hands out the plain /card# link and the switch isn't shown.
test("plain card links: copy, every share target and a key card's message use /card#; no preview switch; card_summary never asked", async () => {
  assert.equal(cards.cardLinks.previews, false, "off by default");
  localStorage.removeItem("oh_card_previews"); cards.forgetSummaries(); mk.cardSummaryPlain = undefined;
  await freshKept();
  await setPolicy({ mode: "all", models: [] }, true);
  await call("export_card", { model: "tinyllama:latest" }); await cards.loadMade();
  mk.callLog = [];
  const d = await sheetFor("tinyllama:latest");
  assert.doesNotMatch(d, /link previews|cardPreviews/, "no switch, no stub");
  assert.match(d, /That page isn't online yet, so the message tells people to paste the link into Add a card in OpenHydra\./);
  assert.doesNotMatch(d, /card previews/);
  assert.match(d, /data-act="cardCopy" data-arg="web\|tinyllama:latest" title="https:\/\/openhydra\.co\/card#openhydra:card:…" >/, "Copy web link is ready at once");
  const w = await webCopied("tinyllama:latest");
  assert.match(w, /^https:\/\/openhydra\.co\/card#openhydra:card:/);
  for (const [k] of cards.SHARE_TARGETS) {
    assert.match(d, new RegExp(`data-act="cardShareTo" data-arg="${k}\\|tinyllama:latest"`), k + ": ready");
    const t = cards.shareTarget(k, { name: "tinyllama:latest", link: w });
    const all = decodeURIComponent((t.url || "") + (t.copy || ""));
    if (k !== "discord" && k !== "slack") assert.ok(all.includes("https://openhydra.co/card#openhydra:card:"), k);
    assert.ok(!all.includes("openhydra.co/c/"), k);
  }
  await UI.acts.cardShareTo("whatsapp|tinyllama:latest");
  const wa = mk.callLog.filter(([c]) => c === "open_external").map(([, a]) => JSON.parse(a).url).pop() || "";
  assert.ok(decodeURIComponent(wa).includes("https://openhydra.co/card#openhydra:card:"), wa.slice(0, 80));
  // A card that works as a key: the message's link is the plain form, the key after the #.
  await withConfirm(() => holderCard(), true);
  await sheetFor("tinyllama:latest");
  copied.length = 0;
  await UI.acts.cardShareTo("telegram|tinyllama:latest"); await wait(5);
  assert.ok(copied[0] && copied[0].endsWith("\n\nhttps://openhydra.co/card#" + mk.lastLink), (copied[0] || "").slice(-80));
  assert.equal(await webCopied("tinyllama:latest"), "https://openhydra.co/card#" + mk.lastLink);
  assert.ok(!mk.callLog.some(([c]) => c === "card_summary"), "the summary is never asked for");
  S.modal = null; for (const f of UI.after) f(WIN);
});

test("link previews (parked, 11 Dec): a made public, group or key card's web link carries its summary before the #; the key only after it", async () => {
  previews(true);
  localStorage.removeItem("oh_card_previews"); cards.forgetSummaries(); mk.cardSummaryPlain = undefined;
  await freshKept();
  await setPolicy({ mode: "all", models: [] }, true);
  await call("export_card", { model: "tinyllama:latest" }); await cards.loadMade();
  let d = await sheetFor("tinyllama:latest");
  assert.match(d, /<b>Show this card's details in link previews<\/b><div>With this on, the model's name, its maker, who can use it, its price and expiry are sent to openhydra\.co when someone opens or previews the link\. The card itself is not\.<\/div>/);
  assert.match(d, /aria-checked="true" data-act="cardPreviews"/, "on by default");
  let w = await webCopied("tinyllama:latest");
  let m = SUMMARY_LINK.exec(w);
  assert.ok(m, w.slice(0, 60));
  assert.ok(!m[1].includes("openhydra:card"), "the card isn't in the summary");
  // X still fits: it counts any web address as 23.
  assert.ok(cards.shareTarget("x", { name: "tinyllama:latest", link: w }).url);
  // A group card.
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" } }, true);
  await call("export_card", { model: "tinyllama:latest", swarm: OWN }); await cards.loadMade();
  assert.ok(SUMMARY_LINK.test(await webCopied("tinyllama:latest")));
  // A key card: the summary before the #, the link with its key after it, nowhere else. (Going to
  // card holders stops the public card above: its question is answered.)
  await withConfirm(() => holderCard(), true);
  await sheetFor("tinyllama:latest");
  w = await webCopied("tinyllama:latest");
  m = SUMMARY_LINK.exec(w);
  assert.ok(m && m[2] === mk.lastLink, "the key's link only after the #");
  assert.ok(!m[1].includes(mk.lastLink.slice(25, 60)));
  const sums = mk.callLog.filter(([c]) => c === "card_summary").map(([, a]) => a);
  assert.ok(sums.length && sums.every((a) => !a.includes(mk.lastLink.slice(22, 60))), "card_summary never gets the key");
  S.modal = null; for (const f of UI.after) f(WIN);
  previews(false);
});

test("link previews (parked, 11 Dec): each reason for a plain link, the switch off (sent as preview: false) and remembered", async () => {
  previews(true);
  await freshKept(); cards.forgetSummaries();
  await setPolicy({ mode: "all", models: [] }, true);
  await call("export_card", { model: "tinyllama:latest" }); await cards.loadMade();
  for (const [why, words] of [["off", /This version of OpenHydra sends plain links/], ["turned_off", null], ["not_made_here", /wasn't made with this device's key/], ["cant_make", /can't have its own preview/]]) {
    mk.cardSummaryPlain = why; cards.forgetSummaries();
    const d = await sheetFor("tinyllama:latest");
    if (words) assert.match(d, words, why);
    assert.match(await webCopied("tinyllama:latest"), /^https:\/\/openhydra\.co\/card#openhydra:card:/, why + ": the plain link");
  }
  mk.cardSummaryPlain = undefined; cards.forgetSummaries();
  await sheetFor("tinyllama:latest");
  mk.callLog = [];
  UI.acts.cardPreviews();
  let d = await sheetFor("tinyllama:latest");
  assert.match(d, /aria-checked="false" data-act="cardPreviews"/);
  assert.match(d, /With this off, links show a general OpenHydra picture\./);
  assert.ok(mk.callLog.some(([c, a]) => c === "card_summary" && JSON.parse(a).preview === false), "preview: false sent");
  assert.match(await webCopied("tinyllama:latest"), /^https:\/\/openhydra\.co\/card#/);
  assert.equal(localStorage.getItem("oh_card_previews"), "false", "remembered");
  UI.acts.cardPreviews(); cards.forgetSummaries();
  S.modal = null;
  previews(false);
});

test("Add a card takes a preview link and checks only the card after the #", async () => {
  mk.callLog = [];
  S.ca = { src: "paste", text: "https://openhydra.co/c/AVADoQe_884Qvh1w3RjnS8CZZ#openhydra:card:abc", stage: "", file: "", err: "", more: "", busy: false };
  S.modal = { name: "cardadd" }; UI.modals.cardadd();
  await UI.acts.cardVerify();
  const p = mk.callLog.find(([c]) => c === "preview_card");
  assert.equal(JSON.parse(p[1]).input, "openhydra:card:abc");
  S.modal = null;
});

// ── the card's picture, made on this computer (cardimage.js) ──
const ci = await import("../ui/app/cardimage.js");
const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
const FONTS = { sans: "data:font/woff2;base64,d09GMgABAAAAAA==", mono: "data:font/woff2;base64,d09GMgABAAAAAB==" };
const pic = (f) => ci.cardSvg(f, { img: { watermark: PNG }, fonts: FONTS }).svg;
const textsOf = (svg) => [...svg.matchAll(/<text[^>]*>([^<]*)<\/text>/g)].map((x) => x[1].replace(/&amp;/g, "&"));
/** Nothing in it loads from elsewhere: no web address but the SVG namespace, every url() an #id or data:. */
function selfContained(svg) {
  assert.doesNotMatch(svg.replace('xmlns="http://www.w3.org/2000/svg"', ""), /http|\/\//);
  for (const m of svg.matchAll(/url\(([^)]*)\)/g)) assert.match(m[1], /^(#[A-Za-z0-9]+|data:)/, m[0].slice(0, 40));
  for (const m of svg.matchAll(/href="([^"]*)"/g)) assert.match(m[1], /^data:image\/png;base64,/);
}
const JAN8 = Date.UTC(2027, 0, 8, 12);

test("the picture: a public priced card, with the owner's edits; self-contained; nothing it mustn't show", () => {
  const card = { model_id: "qwen2.5:0.5b", expires_at: JAN8, libp2p_peer_id: "12D3KooWSECRETPEER", openhydra_peer_id: "oh_secretid", addr_hints: ["/ip4/1.2.3.4"], region: "in", signature: "SIGNATURE" };
  const svg = pic(ci.cardFacts(card, { name: "qwen2.5:0.5b", priceWords: "$0.10 in · $0.30 out", logo: PNG, signed: true }));
  assert.deepEqual(textsOf(svg), ["qwen2.5:0.5b", "Public", "Signed card", "$0.10 in · $0.30 out", "expires Jan 8, 2027", "Use it on OpenHydra"]);
  assert.match(svg, /font-size="16\.5" font-weight="500" fill="#09090b" text-anchor="start">qwen2\.5:0\.5b</, "the name at 16.5 px");
  assert.match(svg, /<g opacity="0\.14"><image [^>]*href="data:image\/png;base64,/, "the watermark at 14%");
  assert.match(svg, /<style>@font-face\{font-family:"Geist";src:url\(data:font\/woff2;base64,[^)]+\) format\("woff2"\)/);
  for (const no of ["Made", "openhydra.co", "12D3KooW", "oh_secretid", "1.2.3.4", "SIGNATURE", "Active", ">in<"]) assert.ok(!svg.includes(no), no);
  selfContained(svg);
  // Each picture's ids are its own.
  const ids = (s) => [...s.matchAll(/id="([^"]+)"/g)].map((x) => x[1]);
  assert.ok(!ids(svg).some((i) => ids(pic(ci.cardFacts(card, { name: "x", signed: true }))).includes(i)));
});

test("the picture: free, members only (no price, no group name), works as a key, no expiry, unknown maker, a long name, uncensored", () => {
  const t = (card, extra) => textsOf(pic(ci.cardFacts(card, { signed: true, ...extra })));
  assert.deepEqual(t({ model_id: "Qwen3-14B", expires_at: JAN8 }, { name: "Qwen3-14B", priceWords: "Free" }).slice(2, 5), ["Public", "Signed card", "Free"]);   // after the mark and the name
  const members = pic(ci.cardFacts({ model_id: "flux.1-schnell", swarm_public_key: "5a1f".repeat(16), expires_at: JAN8 }, { name: "flux.1-schnell", priceWords: "$1.00 in · $2.00 out", signed: true }));
  assert.deepEqual(textsOf(members).slice(2, 4), ["Private: a group", "Signed card"]);
  assert.ok(!members.includes("$1.00") && !members.includes("5a1f") && !members.includes("Family"), "no price, no group key or name");
  assert.equal(ci.cardFacts({ model_id: "m", swarm_public_key: "5a1f".repeat(16) }, { priceWords: "$1.00 in · $2.00 out" }).priceWords, null, "a members-only card's facts carry no price");
  const key = pic(ci.cardFacts({ model_id: "qwen2.5-coder:7b", holder_key: "ab12".repeat(16), expires_at: JAN8 }, { name: "qwen2.5-coder:7b", priceWords: "$0.20 in · $0.60 out", signed: true }));
  assert.deepEqual(textsOf(key).slice(2, 5), ["Only with this card", "Signed card", "$0.20 in · $0.60 out"]);
  assert.ok(!key.includes("ab12"), "no part of the card's key");
  assert.ok(t({ model_id: "qwen2.5:7b" }, { name: "qwen2.5:7b", priceWords: "Free" }).includes("no expiry date"));
  const unknown = pic(ci.cardFacts({ model_id: "acme-support-8b", expires_at: JAN8 }, { name: "acme-support-8b", signed: true }));
  assert.match(unknown, /fill="#09090b"\/><text[^>]*>M<\/text>/, "the two-letter mark: M on ink");
  const long = pic(ci.cardFacts({ model_id: "x" }, { name: "Qwen3.5-9B-UD-Q4_K_XL.gguf", signed: true }));
  assert.match(long, />Qwen3\.5-9B-UD-Q4_K_XL</); assert.ok(!long.includes(".gguf"));
  const longer = pic(ci.cardFacts({ model_id: "x" }, { name: "hf.co/someone/a-really-very-long-model-name-for-a-card:Q4_K_XL", signed: true }));
  assert.match(longer, /font-size="12\.5" font-weight="500" fill="#09090b" text-anchor="start">[^<]*…</, "shrunk to 12.5 px, then cut with …");
  // Uncensored or adult: the general picture, as the website shows (no name, maker or price).
  const unc = pic(ci.cardFacts({ model_id: "llama-abliterated:8b", aup_flags: { uncensored: true } }, { name: "llama-abliterated:8b", priceWords: "Free", logo: PNG, signed: true }));
  assert.deepEqual(textsOf(unc), ["A shared model", "Model card", "open the link to check it", "Use it on OpenHydra"]);
  // Not checked by this app: no "Signed card".
  assert.ok(!t({ model_id: "m" }, { name: "m", signed: false }).includes("Signed card"));
  // Text is escaped; a logo that isn't a data: picture is left out.
  const odd = pic(ci.cardFacts({ model_id: "x" }, { name: "<b>x</b>&", logo: "https://evil/x.png", signed: true }));
  assert.ok(odd.includes("&lt;b&gt;x&lt;/b&gt;&amp;")); assert.ok(!odd.includes("evil"));
});

test("the 1200×630 version: openhydra.co under the card when chosen; the card-only version never has it", () => {
  const f = ci.cardFacts({ model_id: "qwen2.5:0.5b", expires_at: JAN8 }, { name: "qwen2.5:0.5b", priceWords: "Free", signed: true });
  const og = ci.ogSvg(f, { img: { watermark: PNG }, fonts: FONTS });
  assert.equal(og.width, 1200); assert.equal(og.height, 630);
  assert.ok(textsOf(og.svg).includes("openhydra.co"));
  assert.ok(!textsOf(ci.ogSvg(f, { img: { watermark: PNG }, domain: false }).svg).includes("openhydra.co"));
  assert.ok(!textsOf(pic(f)).includes("openhydra.co"));
  assert.equal(ci.SHOW_DOMAIN, true); assert.equal(ci.WATERMARK_OPACITY, 0.14);
  selfContained(og.svg);
});

test("the share sheet draws the picture on this computer (a stubbed canvas), offers Copy image, and a key card's picture has no key", async () => {
  const drawn = [];
  const realDeps = { ...ci.pngDeps };
  ci.pngDeps.assets = async () => ({ sans: FONTS.sans, mono: FONTS.mono, watermark: PNG });
  ci.pngDeps.image = () => ({ src: "", decode: async function () { drawn.push(Buffer.from(this.src.split(",")[1], "base64").toString()); } });
  ci.pngDeps.canvas = () => ({ width: 0, height: 0, getContext: () => ({ drawImage() {} }), toBlob(cb) { cb(new Blob(["png"], { type: "image/png" })); } });
  globalThis.ClipboardItem = class { constructor(o) { this.o = o; } };
  const wrote = []; navigator.clipboard.write = async (items) => { wrote.push(items); };
  ci.forgetAssets();
  S.modal = null; for (const f of UI.after) f(WIN);   // pictures drawn by earlier sheets are forgotten
  await freshKept(); await holderCard();
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(30);
  const d = plain(str(UI.modals.cardshare("tinyllama:latest").b));
  assert.match(d, /<img class="cardpic" data-cardpic="tinyllama:latest" alt="The card's picture: tinyllama:latest">/);
  assert.match(d, /data-act="cardPicCopy" data-arg="tinyllama:latest">[\s\S]*Copy image/);
  assert.match(d, /The picture is made on this device\. Nothing is sent anywhere\./);
  assert.match(d, /This link is a key\./, "the key card's warnings stay");
  const svg = drawn.at(-1);
  assert.match(svg, /Only with this card/);
  const link = mk.lastLink || "";
  for (const part of [link.slice(22, 60), "holder_secret", "MOCKKEY"]) assert.ok(!part || !svg.includes(part), "no part of the key: " + part);
  assert.ok(!svg.includes((await call("made_cards")).cards[0].card.holder_key));
  await UI.acts.cardPicCopy("tinyllama:latest");
  assert.equal(wrote.length, 1); assert.ok(wrote[0][0].o["image/png"] instanceof Blob);
  // A canvas that refuses: said plainly, no Copy.
  S.modal = null; for (const f of UI.after) f(WIN);
  ci.pngDeps.canvas = () => ({ getContext: () => ({ drawImage() { throw new Error("tainted"); } }), toBlob() {} });
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(30);
  const e = plain(str(UI.modals.cardshare("tinyllama:latest").b));
  assert.match(e, /The picture couldn't be drawn on this device\./);
  assert.doesNotMatch(e, /cardPicCopy/);
  S.modal = null; for (const f of UI.after) f(WIN);
  Object.assign(ci.pngDeps, realDeps); delete globalThis.ClipboardItem;
});

test("Save image…: offered even with no image clipboard; sends the PNG drawn as plain base64; Cancel says nothing; an error says the backend's sentence; no key in it", async () => {
  const realDeps = { ...ci.pngDeps };
  const PNGBYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82]);
  ci.pngDeps.assets = async () => ({ sans: FONTS.sans, mono: FONTS.mono, watermark: PNG });
  ci.pngDeps.image = () => ({ src: "", decode: async () => {} });
  ci.pngDeps.canvas = () => ({ width: 0, height: 0, getContext: () => ({ drawImage() {} }), toBlob(cb) { cb(new Blob([PNGBYTES], { type: "image/png" })); } });
  delete globalThis.ClipboardItem;   // no image clipboard here
  ci.forgetAssets();
  S.modal = null; for (const f of UI.after) f(WIN);
  await freshKept(); await holderCard(); mk.callLog = [];
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(30);
  const d = plain(str(UI.modals.cardshare("tinyllama:latest").b));
  assert.doesNotMatch(d, /cardPicCopy/, "no Copy without an image clipboard");
  assert.match(d, /data-act="cardPicSave" data-arg="tinyllama:latest">[\s\S]*Save image…/);
  S.toasts = [];
  await UI.acts.cardPicSave("tinyllama:latest");
  assert.equal(mk.savedImage.model, "tinyllama:latest");
  assert.equal(mk.savedImage.pngBase64, Buffer.from(PNGBYTES).toString("base64"), "the PNG drawn, as plain base64");
  assert.ok(!mk.savedImage.pngBase64.startsWith("data:"));
  assert.equal(S.toasts.at(-1).msg, "Picture saved: ~/Downloads/tinyllama-latest card.png");
  // Cancel: nothing said.
  mk.cancelSaveImage = true; S.toasts = [];
  await UI.acts.cardPicSave("tinyllama:latest");
  assert.equal(S.toasts.length, 0); mk.cancelSaveImage = false;
  // An error: the backend's own sentence.
  mk.saveImageError = "The picture is too large to save (over 3 MB)."; S.toasts = [];
  await UI.acts.cardPicSave("tinyllama:latest");
  assert.equal(S.toasts.at(-1).msg, "Couldn't save the picture: The picture is too large to save (over 3 MB).");
  mk.saveImageError = undefined;
  // A key card: nothing of its key in what was sent.
  await UI.acts.cardCopy("link|tinyllama:latest");
  const link = mk.lastLink, secret = JSON.parse(atob(link.slice("openhydra:card:holder.".length).replace(/-/g, "+").replace(/_/g, "/"))).holder_secret;
  const sent = mk.callLog.filter(([c]) => c === "save_card_image").map(([, a]) => a);
  assert.ok(sent.length >= 2 && sent.every((a) => !a.includes(link) && !a.includes(secret)));
  S.modal = null; for (const f of UI.after) f(WIN);
  Object.assign(ci.pngDeps, realDeps);
});

test("the picture's files are built into the app: nothing in the page fetches one of the app's own files (the content policy refuses it)", async () => {
  const { readFileSync, readdirSync } = await import("node:fs");
  const dir = new URL("../ui/", import.meta.url), files = [];
  const walk = (u, rel) => { for (const e of readdirSync(u, { withFileTypes: true })) { if (e.name === "dist" || e.name === "node_modules" || e.name === "public") continue; if (e.isDirectory()) walk(new URL(e.name + "/", u), rel + e.name + "/"); else if (e.name.endsWith(".js")) files.push([rel + e.name, readFileSync(new URL(e.name, u), "utf8")]); } };
  walk(dir, "");
  assert.ok(files.length > 30);
  const bad = files.filter(([, t]) => /\bfetch\(\s*(["'`])(\/|\.\.?\/)/.test(t)).map(([f]) => f);
  assert.deepEqual(bad, [], "connect-src has no 'self': a fetch of the app's own files is refused");
  const src = readFileSync(new URL("app/cardimage.js", dir), "utf8");
  assert.match(src, /import\("\.\/assets\/Geist-Variable\.woff2\?inline"\)/);
  assert.match(src, /import\("\.\/assets\/logo-ink\.png\?inline"\)/);
});

test("why a picture couldn't be drawn goes to the console with its stage; the person sees one plain sentence", async () => {
  const realDeps = { ...ci.pngDeps }, warned = [], realWarn = console.warn;
  console.warn = (...a) => { warned.push(a.join(" ")); };
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>';
  try {
    // The files didn't load, or came in a form this app doesn't take.
    ci.forgetAssets(); ci.pngDeps.assets = async () => { throw new Error("chunk failed"); };
    await assert.rejects(ci.loadAssets(), (e) => String(e) === "The picture couldn't be drawn on this device." && e.stage === "assets");
    ci.forgetAssets(); ci.pngDeps.assets = async () => ({ sans: "data:application/font-woff2;base64,AAAA", mono: FONTS.mono, watermark: PNG });
    await assert.rejects(ci.loadAssets(), (e) => e.stage === "assets");
    // The picture didn't decode.
    ci.pngDeps.canvas = () => ({ getContext: () => ({ drawImage() {} }), toBlob(cb) { cb(new Blob(["x"])); } });
    ci.pngDeps.image = () => ({ src: "", decode: async () => { throw new Error("EncodingError"); } });
    await assert.rejects(ci.renderPng(svg, 1, 1), (e) => e.stage === "decode");
    // The canvas refused to export.
    ci.pngDeps.image = () => ({ src: "", decode: async () => {} });
    ci.pngDeps.canvas = () => ({ getContext: () => ({ drawImage() {} }), toBlob() { throw new Error("SecurityError: tainted"); } });
    await assert.rejects(ci.renderPng(svg, 1, 1), (e) => e.stage === "export");
    assert.ok(warned.some((w) => w.startsWith("[card picture] assets: chunk failed")));
    assert.ok(warned.some((w) => w.startsWith("[card picture] decode: EncodingError")));
    assert.ok(warned.some((w) => w.startsWith("[card picture] export: SecurityError: tainted")));
    // On screen: the sentence only, never the reason.
    ci.forgetAssets(); ci.pngDeps.assets = async () => { throw new Error("chunk failed"); };
    S.modal = null; for (const f of UI.after) f(WIN);
    await setPolicy({ mode: "all", models: [] }, true); await freshKept();
    await call("export_card", { model: "tinyllama:latest" }); await cards.loadMade();
    S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b); await wait(30);
    const d = plain(str(UI.modals.cardshare("tinyllama:latest").b));
    assert.match(d, /The picture couldn't be drawn on this device\./);
    assert.doesNotMatch(d, /chunk failed|assets:/);
  } finally { console.warn = realWarn; Object.assign(ci.pngDeps, realDeps); ci.forgetAssets(); S.modal = null; for (const f of UI.after) f(WIN); }
});

// ── live run, 9 Dec: four fixes ──
test("the picture shows the same date as the app for that card, in a time zone ahead of and behind UTC, near midnight", async () => {
  const tz = process.env.TZ;
  const near = Date.UTC(2027, 0, 7, 20, 0);   // 8 Jan in Kiritimati (UTC+14), 7 Jan in Los Angeles (UTC−8)
  await setPolicy({ mode: "all", models: [] }, true); await freshKept();
  await call("export_card", { model: "tinyllama:latest" });
  const kept = JSON.parse(localStorage.getItem("oh_mock_made_cards")); kept[0].card.expires_at = near;
  localStorage.setItem("oh_mock_made_cards", JSON.stringify(kept)); await cards.loadMade();
  try {
    for (const [zone, day] of [["Pacific/Kiritimati", "Jan 8, 2027"], ["America/Los_Angeles", "Jan 7, 2027"]]) {
      process.env.TZ = zone;
      const m = (await call("made_cards")).cards[0];
      assert.equal(ci.cardFacts(m.card, { name: "tinyllama:latest", signed: true }).expiresWords, day, zone + ": the picture");
      S.screen = "cards"; S.cardTab = "mine";
      assert.match(plain(str(UI.screens.cards())), new RegExp(`expires ${day}`), zone + ": My cards");
      S.modal = { name: "cardshare", arg: "tinyllama:latest" };
      assert.match(plain(str(UI.modals.cardshare("tinyllama:latest").b)), new RegExp(`<dt>Until</dt><dd>${day} `), zone + ": the share sheet");
    }
  } finally { process.env.TZ = tz; if (tz === undefined) delete process.env.TZ; S.modal = null; }
});

test("a public or group card whose model isn't shared that way now says so in place of Active, and its share sheet says so first", async () => {
  await freshKept(); cards.forgetSummaries();
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "global" } }, true);
  await call("export_card", { model: "tinyllama:latest" }); await cards.loadMade();
  S.screen = "cards"; S.cardTab = "mine";
  assert.match(plain(str(UI.screens.cards())), /Active · \d+ days left/);
  // The model now goes to card holders: the public card stops.
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "holder" } }, true);
  let out = plain(str(UI.screens.cards()));
  assert.match(out, /Not working now: tinyllama:latest isn't shared with everyone/);
  assert.doesNotMatch(out, /Active · /);
  assert.match(out, /Cards for card holders can be cancelled one by one\./, "the footnote stays");
  const d = await sheetFor("tinyllama:latest");
  assert.ok(d.indexOf("This card doesn't work now.") >= 0 && d.indexOf("This card doesn't work now.") < d.indexOf(">WhatsApp<"), "said before any share target");
  assert.match(d, /Everyone on OpenHydra <span class="dim sm">\(not now\)<\/span>/);
  assert.match(d, /data-act="cardShareTo" data-arg="whatsapp\|tinyllama:latest"/, "sharing is still possible");
  // Shared with everyone again: Active again, by itself.
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "global" } }, true);
  assert.match(plain(str(UI.screens.cards())), /Active · \d+ days left/);
  // A group card when the model is limited to another group.
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" }, swarms: { "tinyllama:latest": ["9c3e".repeat(16)] } }, true);
  await freshKept(); await call("export_card", { model: "tinyllama:latest", swarm: OWN }); await cards.loadMade();
  assert.match(plain(str(UI.screens.cards())), /Not working now: tinyllama:latest isn't shared with that group/);
  // Limited to its own group too: it works.
  await setPolicy({ mode: "all", models: [], scopes: { "tinyllama:latest": "private" }, swarms: { "tinyllama:latest": ["9c3e".repeat(16), OWN] } }, true);
  assert.doesNotMatch(plain(str(UI.screens.cards())), /Not working now/);
  S.modal = null; for (const f of UI.after) f(WIN);
});

test("the card maker's 'What the card will carry': a key card carries its own key's public half, the source line, no 'public card', no 'swarm' in words; no directory switch for a key card", async () => {
  S.adv = true; mk.modelSourceState = undefined;
  await setPolicy({ mode: "all", models: [] }, false);
  maker("tinyllama:latest"); await UI.acts.cwNext(); UI.acts.cwReach("holder"); S.cw.consent = true; await UI.acts.cwNext();
  dialog(); await wait(20);
  let d = dialog();
  const carry = d.slice(d.indexOf("What the card will carry"), d.indexOf("</dl></div>", d.indexOf("What the card will carry")));
  assert.match(carry, /<dt>holder_key<\/dt><dd>A key made for this card alone\. The card carries only its public half; the link you send carries the key itself\.<\/dd>/);
  assert.match(carry, /<dt>source<\/dt><dd><span class="mono">ollama:library\/tinyllama@latest<\/span><\/dd>/);
  assert.doesNotMatch(carry, /public card/i);
  assert.doesNotMatch(carry.replace(/swarm_public_key/g, ""), /swarm/i);
  assert.match(d, /Cards that need no group can't be listed: the card itself is the key\./);
  // A public card with its source left off.
  UI.acts.cwReach("public"); S.cw.noSource = true;
  d = dialog();
  assert.match(d, /<dt>source<\/dt><dd>Left off, as you chose<\/dd>/);
  assert.match(d, /<dt>swarm_public_key<\/dt><dd>Empty: anyone on OpenHydra<\/dd>/);
  S.adv = false; S.modal = null;
});

test("Model details' file table fits the drawer: fixed columns, short fingerprints with the whole value on hover", async () => {
  const { readFileSync } = await import("node:fs");
  const css = readFileSync(new URL("../ui/app/s-models.css", import.meta.url), "utf8");
  assert.match(css, /\.wfiles\{table-layout:fixed;width:100%\}/);
  assert.match(css, /\.wfiles th,\.wfiles td\{padding:6px 6px/);
  const W = await import("../ui/app/weights.js");
  mk.weightsState = "folder"; W.forgetWeights(); S.adv = true; S.screen = "models";
  UI.drawers.model("tinyllama:latest"); await wait(20);
  const d = plain(str(UI.drawers.model("tinyllama:latest").b));
  assert.match(d, /<span class="mono" title="sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515">c5396e06…<\/span>/);
  S.adv = false; mk.weightsState = undefined; W.forgetWeights();
});
