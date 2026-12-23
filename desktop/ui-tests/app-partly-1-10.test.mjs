// The first ten "partly built" features, finished (8 Dec 2026, night): size and price in the model
// picker (1), About this answer's real facts (3), Try again on another computer (4), the answer
// styles (5), exporting a chat (6), the computers serving a model (7), My cards kept across restarts
// (8), the card's share targets (9). Then the owner's removals of 9 Dec (R1–R7): the web search
// switch, every QR code, other computers' engines, the notes under the Models list, the title bar's
// theme button; and "Use ▾" in Models' Tiles view. Against the preview's stand-in backend. Run with `node --test desktop/ui-tests/app-partly-1-10.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, existsSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const core = await import("../ui/app/core.js");
const { S, UI } = core;
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const chats = await import("../ui/app/chats.js");
const schat = await import("../ui/app/s-chat.js");
const cards = await import("../ui/app/s-cards.js");
const state = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
// The mock opens a share page with window.open: record it.
const opened = [];
globalThis.open = (u) => { opened.push(u); return null; };

// ════════════════════════ 9. the share sheet ════════════════════════
async function makeCardFor(model) {
  S.cw = { ...S.cw, step: 3, model, consent: true, reach: "public", pin: "", pout: "", pricedFor: model };
  await UI.acts.cardCreate();
  return S.cw.step;
}
test("9: the share sheet has the share targets in place of Planned, and no QR code", async () => {
  mk.cardLinkPad = 0;
  localStorage.removeItem("oh_mock_made_cards");
  await cards.loadMade();
  assert.equal(await makeCardFor("tinyllama:latest"), 4, "the card was made");
  S.modal = { name: "cardshare", arg: "tinyllama:latest" };
  str(UI.modals.cardshare("tinyllama:latest").b); await new Promise((r) => setTimeout(r, 20));   // the link waits for card_summary
  const out = plain(str(UI.modals.cardshare("tinyllama:latest").b));
  assert.doesNotMatch(out, /QR|<svg class="(c)?qr|Sending a card straight to WhatsApp/);
  assert.match(out, /data-act="cardCopy" data-arg="link\|tinyllama:latest" ?>[\s\S]*Copy link/);
  assert.match(out, /data-act="cardSave" data-arg="tinyllama:latest" ?>[\s\S]*Save file/);
  assert.match(out, /<div class="row tight"><span class="row tight"><button class="btn sm out" data-act="cardShareTo"/, "the targets aren't wrapped in Planned");
  for (const n of ["WhatsApp", "Reddit", "Email"]) assert.match(out, new RegExp(`data-act="cardShareTo" data-arg="${n.toLowerCase()}\\|tinyllama:latest"`));
  // (9 Dec: the card goes as a web address, which X counts as 23 characters, so X is on: app-card-scope.)
  assert.match(out, /data-act="cardShareTo" data-arg="x\|tinyllama:latest"/);
  S.modal = null;
});

test("9: share targets open the service's own share page only when clicked, with the text and link encoded", async () => {
  const link = "openhydra:card:pGJ+b2/RlbF9=&?#x";
  const f = { name: "qwen3:8b", link };
  const wa = cards.shareTarget("whatsapp", f).url;
  assert.ok(wa.startsWith("https://wa.me/?text="));
  assert.equal(decodeURIComponent(wa.slice("https://wa.me/?text=".length)), cards.shareText("qwen3:8b") + "\n\n" + link);
  const x = new URL(cards.shareTarget("x", f).url);
  assert.equal(x.origin + x.pathname, "https://twitter.com/intent/tweet");
  assert.equal(x.searchParams.get("text"), cards.shareText("qwen3:8b") + "\n" + link);
  const r = new URL(cards.shareTarget("reddit", f).url);
  assert.equal(r.origin + r.pathname, "https://www.reddit.com/submit");
  assert.equal(r.searchParams.get("title"), "A card for qwen3:8b on OpenHydra");
  assert.ok(r.searchParams.get("text").endsWith(link));
  const mail = cards.shareTarget("email", f).url;
  assert.match(mail, /^mailto:\?subject=A%20card%20for%20qwen3%3A8b%20on%20OpenHydra&body=/);
  assert.ok(decodeURIComponent(mail.split("&body=")[1]).endsWith("\r\n\r\n" + link));
  // A private group's card says who it works for.
  assert.match(cards.shareText("qwen3:8b", "Family"), /It only works for members of the private group “Family”\./);
  assert.doesNotMatch(cards.shareText("qwen3:8b", null), /only works/);
  // Nothing opens until the click; the click opens exactly that address.
  await makeCardFor("tinyllama:latest");
  opened.length = 0;
  S.modal = { name: "cardshare", arg: "tinyllama:latest" }; str(UI.modals.cardshare("tinyllama:latest").b);
  assert.equal(opened.length, 0);
  await UI.acts.cardShareTo("whatsapp|tinyllama:latest");
  assert.equal(opened.length, 1);
  assert.ok(opened[0].startsWith("https://wa.me/?text=Here%20is%20a%20card%20for%20tinyllama%3Alatest"));
  S.modal = null;
});

// ════════════════════════ 8. My cards kept ════════════════════════
test("8: cards made are kept across a restart, with their state; removing one takes it off the list only", async () => {
  localStorage.removeItem("oh_mock_made_cards");
  await cards.loadMade();
  await makeCardFor("tinyllama:latest");
  // A restart: the page's list is read again from the backend's file when Cards loads (its boot step).
  const kept0 = JSON.parse(localStorage.getItem("oh_mock_made_cards"));
  localStorage.setItem("oh_mock_made_cards", JSON.stringify([{ ...kept0[0], card: { ...kept0[0].card, model_id: "phi3:mini", signed_at: 3 }, made_at_ms: 3 }, ...kept0]));
  await UI.boot.find((f) => f.name === "loadCards")();
  assert.match(plain(str(UI.screens.cards())), /data-arg="cardshare\|phi3:mini"/, "a card kept by the backend is listed after a restart");
  localStorage.setItem("oh_mock_made_cards", JSON.stringify(kept0));
  await cards.loadMade();
  S.screen = "cards"; S.cardTab = "mine";
  let out = plain(str(UI.screens.cards()));
  assert.match(out, /<h4>Cards you made<\/h4>/);
  assert.match(out, /Active · 29 days left/);
  assert.doesNotMatch(out, /The app doesn't keep a list of the cards you make yet|Made since you opened the app/);
  // (L7: public cards read "Not counted", with why; holder cards are counted: app-holder-cards.)
  assert.match(out, /title="Requests for public and group cards don't say which card they came from, so they can't be counted per card\.">Not counted</, "public cards: not counted, with the reason");
  // An expiring and an expired card (edited in the kept file).
  const kept = JSON.parse(localStorage.getItem("oh_mock_made_cards"));
  kept.push({ ...kept[0], card: { ...kept[0].card, signed_at: 1, expires_at: Date.now() - 86400000 }, made_at_ms: 1 });
  kept.push({ ...kept[0], card: { ...kept[0].card, model_id: "llama3.2:1b", signed_at: 2, expires_at: Date.now() + 86400000 }, made_at_ms: 2 });
  localStorage.setItem("oh_mock_made_cards", JSON.stringify(kept));
  await cards.loadMade();
  out = plain(str(UI.screens.cards()));
  assert.match(out, /class="pill bad">Expired /);
  assert.match(out, /class="pill warn">Expires in 1 day/);
  assert.match(out, /data-arg="cardshare\|tinyllama:latest@1"|data-arg="card\|tinyllama:latest@1"/, "an older card of the same model has its own key");
  // A model this computer no longer shares.
  const pol = mk.sharePolicy; mk.sharePolicy = { version: 3, mode: "list", models: [] }; await live.refreshPolicy();
  out = plain(str(UI.screens.cards()));
  // (9 Dec, live run: said as "Not working now: … isn't shared", in place of "Active".)
  assert.match(out, /Not working now: tinyllama:latest isn't shared/);
  mk.sharePolicy = pol; await live.refreshPolicy();
  // Remove from the list.
  await UI.acts.cardDelete("llama3.2:1b");
  assert.ok(!JSON.parse(localStorage.getItem("oh_mock_made_cards")).some((c) => c.card.model_id === "llama3.2:1b"));
  // A damaged file is said plainly.
  mk.madeCardsDamaged = true; await cards.loadMade();
  // (9 Dec, review 1: the list is left as it is, and said so: app-holder-cards.)
  assert.match(plain(str(UI.screens.cards())), /Your list of cards can't be read\.<\/b>/);
  mk.madeCardsDamaged = false; await cards.loadMade();
});

// ════════════════════════ 1. the picker ════════════════════════
test("1: the model picker shows each model's size and price, on one line that can't widen it", async () => {
  // Read the prices (the picker asks for them as the Models list does).
  str(UI.pops.picker()); await wait(50);
  const out = plain(str(UI.pops.picker()));
  const row = (m) => out.slice(out.indexOf(`data-arg="${m}"`), out.indexOf("</button>", out.indexOf(`data-arg="${m}"`)));
  assert.match(row("qwen2.5:7b"), /class="xs dim pksub">[\s\S]*<span title="The size the model's name states">7B<\/span>[\s\S]*0\.15 in \/ 0\.60 out USDC per 1M tokens/);
  assert.match(row("tinyllama:latest"), /Free or 0\.02 in \/ 0\.04 out USDC per 1M tokens/, "one of its two computers asks nothing");
  assert.doesNotMatch(row("qwen2.5:7b"), /\$/, "USDC, not dollars (devnet test A5)");
  assert.match(row("llama3:latest"), />Free</);
  assert.match(out, /style="gap:0;min-width:0"/);
});

// ════════════════════════ 5. answer styles ════════════════════════
test("5: Precise, Balanced and Creative set the temperature sent; Balanced sends none; the slider makes it Custom", async () => {
  assert.deepEqual(schat.STYLES, { precise: 0, balanced: null, creative: 1.2 });
  S.screen = "home"; UI.acts.newChat();
  assert.equal(S.inf.temp, null, "a new chat starts Balanced");
  S.inf.open = true; S.screen = "chat";
  let pane = plain(str(UI.screens.chat()));
  assert.doesNotMatch(pane, /Answer styles are planned/);
  assert.match(pane, /data-k="inf.style"><button role="tab" aria-selected="false" data-act="infStyle" data-arg="precise">Precise<\/button><button role="tab" aria-selected="true" data-act="infStyle" data-arg="balanced">Balanced/);
  // Balanced: exactly today's request (no temperature).
  S.model = "tinyllama:latest";
  await chats.doSend("first", true);
  assert.equal(mk.lastChat.temperature, undefined);
  const a = state.curChat;
  UI.acts.infStyle("precise");
  await chats.doSend("second", false);
  assert.equal(mk.lastChat.temperature, 0);
  UI.acts.infStyle("creative");
  await chats.doSend("third", false);
  assert.equal(mk.lastChat.temperature, 1.2);
  // The slider leaves the styles: Custom.
  S.inf.temp = 0.7; UI.acts.infRange();
  assert.equal(schat.styleOf(S.inf.temp), "custom");
  pane = plain(str(UI.screens.chat()));
  assert.match(pane, /Custom: temperature 0\.7, set under advanced details/);
  // Kept per chat: another chat starts Balanced; coming back restores this chat's.
  UI.acts.newChat(); await chats.doSend("other chat", true);
  const b = state.curChat;
  assert.equal(mk.lastChat.temperature, undefined);
  UI.acts.openChat(a); assert.equal(S.inf.temp, 0.7);
  UI.acts.openChat(b); assert.equal(S.inf.temp, null);
  // The advanced view says what each style sets.
  S.adv = true; UI.acts.openChat(a);
  assert.match(plain(str(UI.screens.chat())), /Precise asks for temperature 0\. Balanced sends no temperature, so the model's own default applies\. Creative asks for 1\.2\. No other sampling value \(such as top-p\) is sent\./);
  S.adv = false; S.inf.open = false;
});

// ════════════════════════ 3. about this answer ════════════════════════
test("3: About this answer shows this answer's computer, route, region and receipt; an older answer says it doesn't know", async () => {
  UI.acts.newChat(); S.model = "tinyllama:latest"; mk.receiptDelay = 0;
  await chats.doSend("who answered", true);
  const i = state.sessions[state.curChat].m.length - 1, meta = state.sessions[state.curChat].m[i][2];
  assert.equal(meta.provider, "12D3KooWM2qsVg5WbR6Asusn2XN7"); assert.equal(meta.route, "direct"); assert.match(meta.receipt, /^[0-9a-f]{32}$/);
  S.screen = "chat";
  let d = plain(str(UI.drawers.answer(String(i)).b));
  const whoPart = d.slice(d.indexOf("<h4>Who could read it</h4>"), d.indexOf("<h4>Is it the model"));
  assert.doesNotMatch(whoPart, /Example shown|class="planned/);
  assert.doesNotMatch(d.slice(d.indexOf("<h4>How it got here</h4>"), d.indexOf("<h4>Numbers</h4>")), /Example shown|class="planned/);
  assert.match(d, /The peer that answered<\/b> \(<span class="mono" title="12D3KooWM2qsVg5WbR6Asusn2XN7">12D3KooWM2qs…2XN7<\/span>\) could read your question and its reply/);
  assert.match(d, /Nothing in between\.<\/b> It came over a direct connection, encrypted end to end\./);
  assert.match(d, /OpenHydra on the peer that answered keeps no chat text on disk, but its engine and its owner could\./);
  assert.match(d, /Reading the receipt…/);
  await wait(30);
  d = plain(str(UI.drawers.answer(String(i)).b));
  assert.match(d, /Both signatures check out: this device's and the answering peer's\./);
  assert.match(d, /<dt>Credits counted<\/dt><dd class="num">105<\/dd>/);
  assert.match(d, /Where it is: Austin, United States\./, "the region from the Network screen's place lookup");
  assert.match(d, /<dt>Received at<\/dt><dd class="num">58\.3 tokens a second<\/dd>/);
  // A relayed answer: the relay could not read it; no region.
  mk.receipts = {}; schat.forgetReceipts();
  await chats.doSend("again", false, { model: "qwen2.5:7b" });
  const j = state.sessions[state.curChat].m.length - 1;
  d = plain(str(UI.drawers.answer(String(j)).b));
  assert.match(d, /The relay in between<\/b> could not\./);
  assert.match(d, /region not known \(no address is seen through a relay\)/);
  // An answer from an older gateway says nothing it doesn't know.
  mk.noAnswerFacts = true;
  await chats.doSend("old", false);
  const k = state.sessions[state.curChat].m.length - 1;
  d = plain(str(UI.drawers.answer(String(k)).b));
  assert.match(d, /This answer doesn't say which peer gave it/);
  assert.match(d, /This answer doesn't carry a receipt number\./);
  mk.noAnswerFacts = false;
});

// ════════════════════════ 4. another computer ════════════════════════
test("4: Try on another computer asks the same model avoiding the one that answered; with no other computer it is off, and says why", async () => {
  UI.acts.newChat(); S.model = "tinyllama:latest";
  await chats.doSend("two computers", true);
  let i = state.sessions[state.curChat].m.length - 1;
  S.screen = "chat";
  let menu = plain(str(UI.pops.retry(String(i))));
  assert.match(menu, /data-act="retryOther" data-arg="\d+">/);
  assert.doesNotMatch(menu, /Asking a different computer on request is planned/);
  const first = state.sessions[state.curChat].m[i][2].provider;
  UI.acts.retryOther(String(i));
  while (S.busy) await wait(10);
  assert.deepEqual(mk.lastChat.avoid, [first]);
  assert.equal(mk.lastChat.model, "tinyllama:latest");
  i = state.sessions[state.curChat].m.length - 1;
  const second = state.sessions[state.curChat].m[i][2];
  assert.notEqual(second.provider, first);
  assert.equal(second.avoided, first);
  assert.match(plain(str(UI.drawers.answer(String(i)).b)), /Asked on a different peer than the answer before/);
  // One computer only: off, with the reason.
  UI.acts.newChat(); S.model = "qwen2.5:7b";
  await chats.doSend("one computer", true);
  i = state.sessions[state.curChat].m.length - 1;
  menu = plain(str(UI.pops.retry(String(i))));
  assert.match(menu, /<button class="mi" disabled title="No other peer shares qwen2\.5:7b right now\.">/);
  // The gateway's answer when every computer is avoided reads plainly.
  const e = chats.explain("gateway 503 no_provider: no provider of 'qwen2.5:7b' other than the peer this request avoids is available right now", { secs: 0, model: "qwen2.5:7b" });
  assert.equal(e.title, "No other peer is sharing qwen2.5:7b right now.");
});

// ════════════════════════ 6. export a chat ════════════════════════
test("6: a chat exports as Markdown (title, date, who said what, the model's name) or JSON; files are named, not included", async () => {
  const id = "cexport";
  state.sessions[id] = { t: "Primes", m: [["me", "--- file: secret.txt ---\nTOPSECRET\n\nis 91 prime", null, null, ["secret.txt"], "is 91 prime"], ["ai", "No: 7 × 13.", { model: "qwen2.5:7b", at: "9:25 PM" }, "thinking text"]] };
  const md = chats.chatExport(id, "md", new Date(Date.UTC(2026, 11, 8, 12)));
  assert.match(md, /^# Primes\n\nExported from OpenHydra on .+\.\n\n### You\n\nis 91 prime\n\nFiles sent with it \(not included here\): secret\.txt\n\n### qwen2\.5:7b \(9:25 PM\)\n\nNo: 7 × 13\.\n$/);
  assert.doesNotMatch(md, /TOPSECRET|thinking text/);
  const js = JSON.parse(chats.chatExport(id, "json", new Date(Date.UTC(2026, 11, 8, 12))));
  assert.deepEqual(js.messages, [{ role: "user", text: "is 91 prime", files: ["secret.txt"] }, { role: "assistant", model: "qwen2.5:7b", text: "No: 7 × 13.", at: "9:25 PM" }]);
  assert.equal(js.title, "Primes"); assert.equal(js.exported_at, "2026-12-08T12:00:00.000Z");
  // Through the Save dialog: a path says where it went, with Show; Cancel says nothing.
  S.toasts = [];
  await UI.acts.exportChat("md|" + id);
  assert.equal(mk.exported.format, "md"); assert.equal(mk.exported.fileName, "Primes");
  assert.equal(S.toasts.at(-1).msg, "Chat saved to /Users/me/Downloads/Primes.md");
  assert.equal(S.toasts.at(-1).act, "revealPath");
  mk.cancelExport = true; S.toasts = [];
  await UI.acts.exportChat("json|" + id);
  assert.equal(mk.exported.format, "json"); assert.equal(S.toasts.length, 0);
  mk.cancelExport = false;
  // The chat's menu and the chat's header offer it (no Planned).
  const menu = plain(str(UI.pops.chatmenu(id)));
  assert.match(menu, /data-act="pop" data-arg="chatexport\|cexport\|260" data-keep>/);
  assert.doesNotMatch(menu, /Exporting a chat is planned/);
  assert.match(plain(str(UI.pops.chatexport(id))), /data-act="exportChat" data-arg="md\|cexport">[\s\S]*Markdown[\s\S]*data-act="exportChat" data-arg="json\|cexport">/);
  delete state.sessions[id];
});

// ════════════════════════ 7. computers serving a model ════════════════════════
test("7: Model details lists each computer's region and the speed this app measured from it; unknowns say Not known", async () => {
  S.screen = "models";
  UI.drawers.model("tinyllama:latest"); await wait(30);
  const d = plain(str(UI.drawers.model("tinyllama:latest").b));
  const asus = d.slice(d.indexOf('title="12D3KooWM2qsVg5WbR6Asusn2XN7"'), d.indexOf("</tr>", d.indexOf('title="12D3KooWM2qsVg5WbR6Asusn2XN7"')));
  assert.match(asus, /Austin, United States/);
  assert.match(asus, /<td class="n"><span class="num" title="Measured by this app over 4 answers from this peer, since the app started">66<\/span><\/td>/);
  const other = d.slice(d.indexOf('title="12D3KooWSecondTiny99xyz"'), d.indexOf("</tr>", d.indexOf('title="12D3KooWSecondTiny99xyz"')));
  assert.match(other, /Region not known/);
  assert.match(other, />Not known<\/span><\/td>/);
  assert.doesNotMatch(d, /Region, engine and speed per computer are planned/);
  assert.doesNotMatch(d, /which engine they run|Engine per computer/, "R4: other computers' engines are never mentioned");
});

// ════════════════════════ the owner's changes of 9 Dec ════════════════════════
const uiDir = new URL("../ui/", import.meta.url);
const uiFiles = () => [...readdirSync(uiDir).filter((n) => n.endsWith(".js")), ...readdirSync(new URL("app/", uiDir)).filter((n) => /\.(js|css)$/.test(n)).map((n) => "app/" + n)];
const src = (f) => readFileSync(new URL(f, uiDir), "utf8");

test("R1: the web search switch is gone: no control, no line, no sources, no search sent; old answers with sources still load", async () => {
  for (const scr of ["home", "chat"]) {
    S.screen = scr;
    const box = plain(str(schat.askBox(scr === "home" ? "hp" : "cp", "Ask")));
    assert.doesNotMatch(box, /webToggle|Search the web|Web search|search service/i);
  }
  assert.equal(UI.pops.websearch, undefined);
  for (const a of ["webToggle", "goSearchSetting", "openSource"]) assert.equal(UI.acts[a], undefined, a);
  // A question goes as typed, with no results message, and nothing asks a search service.
  UI.acts.newChat(); S.model = "tinyllama:latest";
  await chats.doSend("is 91 prime", true);
  assert.deepEqual(mk.lastChat.messages.map((m) => m.role), ["user"]);
  // (bridge.js keeps the backend's settings shape, which still has search_url; s-prefs.js is another builder's.)
  for (const f of uiFiles()) if (f !== "bridge.js" && f !== "app/s-prefs.js") assert.doesNotMatch(src(f), /web_search|websearch|search_url/, f);
  assert.doesNotMatch(src("bridge.js"), /web_search|mk\.search\b/);
  // A chat saved while the switch existed: its answer's sources are ignored.
  state.sessions.cold = { t: "Old", m: [["me", "q"], ["ai", "a", { model: "qwen2.5:7b", at: "1:00 PM", web: { host: "search.example.org", hits: [{ title: "T", url: "https://e.org" }] } }]] };
  state.setCurChat("cold"); S.screen = "chat";
  const page = plain(str(UI.screens.chat()));
  assert.match(page, />a</); assert.doesNotMatch(page, /Sources|search\.example\.org/);
  assert.ok(UI.drawers.answer("1"));
  delete state.sessions.cold;
  // Settings › Privacy has no search service row.
  S.settingsOpen = true; S.prefTab = "privacy";
  assert.doesNotMatch(plain(str(UI.settingsSheet())), /Web search|search service/i);
  S.settingsOpen = false;
});

test("R2: no QR code anywhere: no encoder, no code or dialog for a card, no Planned QR, no wording about QR or scanning", async () => {
  assert.equal(existsSync(new URL("qr.js", uiDir)), false);
  for (const f of uiFiles()) {
    // icons.js: the icon set's unused "qr" drawing. s-prefs.js: another builder's file (its glossary's
    // "Card" line still says "a QR code": left for its owner).
    if (f === "icons.js" || f === "app/s-prefs.js") continue;
    assert.doesNotMatch(src(f), /QR|\bqr\(|\.qr\b|cardqr|cardQr|scan it/, f);
  }
  assert.equal(UI.modals.cardqr, undefined);
  // Add a card: paste or a file, nothing else.
  S.modal = { name: "cardadd", arg: "paste" };
  const add = plain(str(UI.modals.cardadd("paste").b));
  assert.match(add, /Paste a link[\s\S]*Open a file/); assert.doesNotMatch(add, /picture/i);
  S.modal = null;
  S.screen = "home";
  assert.match(plain(str(UI.screens.home())), /Someone sent you a link or a file for their model\./);
});

test("R5: the Models list and tiles have no notes under them (prices, trust levels, what the app knows)", () => {
  S.screen = "models";
  for (const view of ["table", "tiles"]) {
    S.mf.view = view;
    const out = plain(str(UI.screens.models()));
    assert.doesNotMatch(out, /are what each computer says it asks|Set the most you'd pay|<b>New<\/b>: not checked yet|Today the app knows each model's name/, view);
  }
  S.mf.view = "table";
});

test("R6: each tile has the same Use ▾ as a list row, and still opens the details", () => {
  S.screen = "models"; S.mf.view = "tiles";
  const out = plain(str(UI.screens.models()));
  const tile = (id) => { const i = out.indexOf(`<div class="panel pad col mtile" data-act="drawer" data-arg="model|${id}">`); assert.ok(i >= 0, id); return out.slice(i, out.indexOf('<div class="panel pad col mtile"', i + 10) >>> 0 || undefined); };
  const t = tile("tinyllama:latest");
  assert.match(t, /<button class="mtileb" data-act="drawer" data-arg="model\|tinyllama:latest"/);
  assert.match(t, /<span class="mtuse"><span class="usebtn"><button class="btn sm out" data-act="useModel" data-arg="tinyllama:latest">Use<\/button><button class="btn sm out chev" data-act="pop" data-arg="usein\|tinyllama:latest\|340"/);
  assert.doesNotMatch(out, /<button class="panel pad col"/, "no button around the tile (a button can't hold the Use buttons)");
  S.mf.view = "table";
});

test("R7: the title bar has no theme button; the palette can still switch the theme", () => {
  const bar = plain(str(UI.parts.tbar()));
  assert.doesNotMatch(bar, /data-act="theme"|Theme: /);
  const before = S.theme;
  UI.acts.theme();
  assert.notEqual(S.theme, before, "the palette's Switch theme still works");
  UI.acts.setTheme(before);
});
