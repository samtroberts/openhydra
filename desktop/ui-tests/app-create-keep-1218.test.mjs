// Create keeps what you make (brief discover-create-settings §2, 18 Dec 2026): each new result is
// saved on this computer when it arrives (`created_save`) while "Keep what I make in Create" is on;
// "Your image / audio / video results" shows what is kept, newest first, from this run and earlier
// ones, a picture read as it comes into view and a sound or clip only when asked for; each with its
// prompt and model, Save as…, Copy prompt and Delete (asks first); a refused save stays on screen and
// says why; Settings › Privacy and data has the switch, the size used and Delete all. The Planned
// "Earlier … results" block is gone. Against the preview's stand-in backend.
// Run with `node --test desktop/ui-tests/app-create-keep-1218.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const cr = await import("../ui/app/s-create.js");
const st = await import("../ui/state.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/&rsaquo;/g, "›");
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
const WAV = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";
const MP4 = "data:video/mp4;base64,AAAAGGZ0eXBtcDQyAAAAAG1wNDJpc29t";
const copied = [];
navigator.clipboard.writeText = async (t) => { copied.push(t); };

async function reset(keep = true) {
  for (const k of ["crRefuse", "crFail", "crBroken", "crFolderMax", "crMaxBytes", "mediaReply", "crOpened", "crReadAs", "crMimeAs"]) delete mk[k];
  mk.crForget(); mk.crLog = [];
  mk.saved = { ...(await call("get_state")).settings, keep_created: keep };
  await live.refreshState();
  st.setSnap({ ...(st.snap || {}), gateway_models: ["flux-schnell", "ace-step-v1", "wan2.1-t2v"] });
  S.createItems = []; S.genErr = null; S.genBusy = false; S.toasts = []; S.modal = null; S.confirm = null;
  S.screen = "create"; S.createTab = "image"; S.createPrompt = "";
  await cr.loadKept();
}
const page = () => plain(str(UI.screens.create()));
const log = (c) => mk.crLog.filter((x) => x[0] === c);
/** Make one result with the stand-in model's reply. */
async function make(kind, src, prompt) {
  S.createTab = kind; S.createPrompt = prompt; mk.mediaReply = `![made](${src})`;
  await UI.acts.generate(); await wait(5);
}
/** Run `f`, which asks first in the app, and answer yes or no; resolves to what was asked. */
async function confirm(f, yes) {
  const p = f(); await wait(2);
  const asked = S.confirm; assert.ok(asked, "it asked first");
  UI.acts[yes ? "confirmYes" : "confirmNo"](); await p; await wait(2);
  return asked;
}

test("a new result is kept on this computer as it arrives, with its prompt and model; the list says where", async () => {
  await reset();
  await make("image", PNG, "a kiln at dusk");
  const saves = log("created_save");
  assert.equal(saves.length, 1);
  // The model is the one that answered (the stand-in answers every model it doesn't know as qwen3.5-4b-mlx).
  assert.deepEqual({ ...saves[0][1], dataUrl: undefined }, { kind: "image", prompt: "a kiln at dusk", model: "qwen3.5-4b-mlx", dataUrl: undefined });
  assert.match(saves[0][1].dataUrl, /^<\d+ chars>$/, "the bytes went to the backend (the log keeps only their length)");
  const p = page();
  assert.match(p, /<div class="row cr-head"><h3>Your image results<\/h3><span class="sm sub">Kept only on this computer, in OpenHydra's own folder\.<\/span><button class="btn sm gh" data-act="createOpenFolder" title="[^"]*created"/);
  assert.equal((p.match(/data-arg="createview\|k-/g) || []).length, 1, "shown once, as the kept one");
  assert.match(p, /title="a kiln at dusk"/);
  assert.match(p, /qwen3\.5-4b-mlx · /);
  for (const a of ["createCopy", "createSaveAs", "createPrompt", "createRemove"]) assert.match(p, new RegExp(`data-act="${a}" data-arg="k-`), a);
  assert.match(p, /title="Save as…"/); assert.match(p, /title="Copy prompt"/); assert.match(p, /title="Delete"/);
  UI.acts.createOpenFolder(); await wait(2);
  assert.equal(mk.crOpened, 1);
});

test("the Planned “Earlier results” block and its example pictures are gone", async () => {
  await reset();
  for (const k of ["image", "audio", "video"]) {
    S.createTab = k; const p = page();
    assert.doesNotMatch(p, /Earlier (image|audio|video) results|until you quit OpenHydra|kiln poster|glaze test|0:04/, k);
  }
  const src = readFileSync(new URL("../ui/app/s-create.js", import.meta.url), "utf8");
  assert.doesNotMatch(src, /NO_KEEP|exampleGallery|EX_LABELS/);
});

test("what was kept before shows in a new run, newest first; this run's and earlier ones together", async () => {
  await reset();
  await call("created_save", { kind: "image", dataUrl: PNG, prompt: "older", model: "flux-schnell" }); await wait(3);
  await call("created_save", { kind: "image", dataUrl: PNG, prompt: "newer", model: "flux-schnell" });
  await call("created_save", { kind: "audio", dataUrl: WAV, prompt: "a loop", model: "ace-step-v1" });
  await cr.loadKept();
  const p = page();
  const order = [...p.matchAll(/<button class="thumb cr-thumb"[^>]*title="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(order, ["newer", "older"]);
  S.createTab = "audio"; assert.match(page(), /a loop/);
  await make("image", PNG, "newest");
  S.createTab = "image";
  assert.deepEqual([...page().matchAll(/<button class="thumb cr-thumb"[^>]*title="([^"]+)"/g)].map((m) => m[1]), ["newest", "newer", "older"]);
});

test("a picture's bytes are read as it comes into view, a few at a time; a sound's or clip's only when played", async () => {
  await reset();
  for (let i = 0; i < 5; i++) await call("created_save", { kind: "image", dataUrl: PNG, prompt: "p" + i, model: "flux-schnell" });
  await call("created_save", { kind: "video", dataUrl: MP4, prompt: "a clip", model: "wan2.1-t2v" });
  await call("created_save", { kind: "audio", dataUrl: WAV, prompt: "a loop", model: "ace-step-v1" });
  await cr.loadKept(); mk.crLog = [];
  let p = page();
  assert.equal(log("created_read").length, 0, "drawing reads nothing");
  assert.equal((p.match(/data-crwant="/g) || []).length, 5);
  // The paint's hook watches each tile; only the ones that come into view are read.
  const seen = [];
  globalThis.IntersectionObserver = class { constructor(cb) { this.cb = cb; } observe(el) { seen.push([this, el]); } unobserve() {} };
  try {
    const slots = [...p.matchAll(/data-crwant="([^"]+)"/g)].map((m) => ({ dataset: { crwant: m[1] } }));
    const win = { querySelectorAll: (q) => (q === "[data-crwant]" ? slots : []) };
    for (const f of UI.after) f(win);
    assert.equal(seen.length, 5); assert.equal(log("created_read").length, 0, "watched, not read");
    const [obs, el] = seen[1]; obs.cb([{ isIntersecting: true, target: el }]); await wait(5);
    assert.deepEqual(log("created_read").map((x) => x[1].id), [slots[1].dataset.crwant]);
    obs.cb(seen.map(([, e]) => ({ isIntersecting: true, target: e }))); await wait(10);
    assert.equal(log("created_read").length, 5, "each once");
  } finally { delete globalThis.IntersectionObserver; }
  p = page();
  assert.equal((p.match(/data-crwant="/g) || []).length, 0, "all here now");
  // A clip: a Play button, and its bytes read only when pressed.
  S.createTab = "video"; mk.crLog = [];
  p = page();
  assert.match(p, /<button class="btn sm out" data-act="createLoad" data-arg="k-[^"]+" >[\s\S]*?Play<\/button>/);
  assert.equal(log("created_read").length, 0);
  const id = /data-act="createLoad" data-arg="(k-[^"]+)"/.exec(p)[1];
  UI.acts.createLoad(id); await wait(5);
  assert.equal(log("created_read").length, 1);
  assert.match(page(), /data-crm="k-[^"]+:p"/, "its player's slot");
  S.createTab = "audio"; assert.match(page(), /data-act="createLoad"/); assert.equal(log("created_read").length, 1);
});

test("a save that is refused never loses the result: it stays on screen and says why", async () => {
  await reset(); mk.crRefuse = "It is larger than 64 MB, so it wasn't kept.";
  await make("image", PNG, "too big");
  let p = page();
  assert.match(p, /title="too big"/, "still on screen");
  assert.match(p, /<div class="xs cr-notkept" role="status">Not kept on this computer: It is larger than 64 MB, so it wasn't kept\.<\/div>/);
  assert.match(S.toasts.map((t) => t.msg).join("|"), /Not kept on this computer: It is larger than 64 MB/);
  // The folder full: words that say how to make room.
  delete mk.crRefuse; mk.crFolderMax = 10;
  await make("image", PNG, "no room");
  p = page();
  assert.match(p, /Not kept on this computer: What you made isn't kept: the folder for Create is full\. Delete some results in Create, or all of them in Settings › Privacy and data\./);
  assert.match(p, /title="no room"/);
  // A result that wasn't kept can still be copied and deleted (asks first, says it is gone for good).
  const id = /data-act="createRemove" data-arg="(g\d+)"/.exec(p)[1];
  const asked = await confirm(() => UI.acts.createRemove(id), false);
  assert.match(asked.body, /wasn't kept on this computer/);
  assert.match(page(), /title="no room"/, "No keeps it");
});

test("switched off, nothing new is kept; what is there stays, and the heading says so", async () => {
  await reset();
  await call("created_save", { kind: "image", dataUrl: PNG, prompt: "from before", model: "flux-schnell" });
  mk.saved = { ...mk.saved, keep_created: false }; await live.refreshState(); S.createItems = []; await cr.loadKept(); mk.crLog = [];
  await make("image", PNG, "not kept");
  assert.equal(log("created_save").length, 0);
  const p = page();
  assert.match(p, /<span class="sm sub">Not kept after you quit: “Keep what I make in Create” is off\.<\/span><button class="btn sm gh" data-act="go" data-arg="prefs\|prefTab=privacy">Settings<\/button>/);
  assert.match(p, /title="not kept"/); assert.match(p, /title="from before"/);
  assert.doesNotMatch(p, /cr-notkept/, "not a refusal");
});

test("Delete asks first; yes deletes it from this computer; Copy prompt copies the words", async () => {
  await reset();
  await make("image", PNG, "to delete");
  const id = /data-act="createRemove" data-arg="(k-[^"]+)"/.exec(page())[1];
  UI.acts.createPrompt(id); await wait(2);
  assert.equal(copied.at(-1), "to delete");
  let asked = await confirm(() => UI.acts.createRemove(id), false);
  assert.equal(asked.title, "Delete this result?");
  assert.equal(asked.body, "It is deleted from this computer. This can't be undone.");
  assert.equal(log("created_delete").length, 0);
  asked = await confirm(() => UI.acts.createRemove(id), true);
  assert.deepEqual(log("created_delete").map((x) => x[1]), [{ id: id.slice(2) }]);
  await wait(5);
  assert.doesNotMatch(page(), /title="to delete"/);
  assert.equal((await call("created_list")).items.length, 0);
});

test("a broken item: its read fails, it says so, and the repaired list leaves it out; a list that can't be read says so", async () => {
  await reset();
  await call("created_save", { kind: "audio", dataUrl: WAV, prompt: "gone", model: "ace-step-v1" });
  await cr.loadKept(); S.createTab = "audio";
  const id = /data-act="createLoad" data-arg="(k-[^"]+)"/.exec(page())[1];
  mk.crBroken = true; UI.acts.createLoad(id); await wait(10);
  assert.doesNotMatch(page(), /a loop|gone/, "the list, read again, leaves it out");
  // The whole list failing: this run's results still show, with what went wrong and Try again.
  await reset(); await make("image", PNG, "made now");
  mk.crFail = "The index couldn't be read."; await cr.loadKept();
  let p = page();
  assert.match(p, /Earlier results couldn't be read\. The index couldn't be read\.[\s\S]*?data-act="createReload">Try again/);
  assert.match(p, /title="made now"/);
  delete mk.crFail; UI.acts.createReload(); await wait(5);
  assert.doesNotMatch(page(), /couldn't be read/);
});

test("Save as… reads a clip's bytes first, then saves it under a name from its kind and date", async () => {
  await reset();
  await call("created_save", { kind: "video", dataUrl: MP4, prompt: "c", model: "wan2.1-t2v" }); await cr.loadKept(); mk.crLog = [];
  S.createTab = "video";
  const id = /data-act="createSaveAs" data-arg="(k-[^"]+)"/.exec(page())[1];
  const made = [];
  const was = document.createElement;
  document.createElement = (t) => { const e = { tag: t, click() { made.push({ href: this.href, download: this.download }); } }; return e; };
  try { await UI.acts.createSaveAs(id); } finally { document.createElement = was; }
  assert.equal(log("created_read").length, 1);
  assert.equal(made.length, 1);
  assert.match(made[0].href, /^blob:/, "the bytes, as a blob: URL made here");
  assert.equal(await (await fetch(made[0].href)).text(), await (await fetch(MP4)).text(), "the same bytes");
  assert.match(made[0].download, /^openhydra-video-\d{4}-\d\d-\d\d\.mp4$/);
});

test("only media of the kind it was kept as is ever drawn; an id that isn't one is never asked for", async () => {
  await reset();
  await call("created_save", { kind: "image", dataUrl: PNG, prompt: "x", model: "flux-schnell" }); await cr.loadKept();
  const [k] = (await call("created_list")).items;
  // Not bytes (an older answer's shape, a string), nothing, or a type of another kind in the list.
  for (const [readAs, mimeAs] of [[{ dataUrl: PNG }, undefined], ["data:image/png;base64,AAAA", undefined], [null, undefined], [new ArrayBuffer(0), undefined], [undefined, "text/html"], [undefined, "audio/wav"], [undefined, "image/svg+xml"]]) {
    await reset();
    await call("created_save", { kind: "image", dataUrl: PNG, prompt: "x", model: "flux-schnell" });
    if (mimeAs) mk.crMimeAs = mimeAs;
    await cr.loadKept();
    const [it] = (await call("created_list")).items;
    if (readAs !== undefined) mk.crReadAs = readAs;
    cr.wantSrc(it.id); await wait(5); delete mk.crReadAs; delete mk.crMimeAs;
    const other = JSON.stringify([readAs, mimeAs]);
    const p = page();
    assert.match(p, /Couldn't be read: It isn't the kind of file it was kept as\./, other);
    assert.doesNotMatch(p, /data-crm="k-/, "no slot for a media element");
  }
  mk.crLog = [];
  cr.wantSrc("not an id!"); cr.wantSrc("../../etc/passwd"); await wait(2);
  assert.equal(log("created_read").length, 0);
  void k;
});

test("Settings › Privacy and data: the switch, the size used, and Delete all (asks first)", async () => {
  await reset();
  const sheet = async () => { S.settingsOpen = true; S.prefTab = "privacy"; str(UI.settingsSheet()); await wait(10); return plain(str(UI.settingsSheet())); };
  let p = await sheet();
  assert.match(p, /<b>Keep what I make in Create<\/b><div class="setline">Kept only on this computer\. Nothing is sent anywhere\. <button class="lnk setmore"/);
  assert.match(p, /<div class="said" role="status">Nothing is kept now\.<\/div>/);
  assert.match(p, /data-act="createClearAll" disabled>Delete all…/);
  assert.match(p, /role="switch" aria-checked="true" data-act="prefToggle" data-arg="keep_created" aria-label="Keep what I make in Create"/);
  await make("image", PNG, "one"); await make("image", PNG, "two");
  p = await sheet();
  assert.match(p, /<div class="said" role="status">2 results, \d+ KB\.<\/div>/);
  assert.doesNotMatch(p, /data-act="createClearAll" disabled/);
  // No keeps them; yes deletes all.
  let asked = await confirm(() => UI.acts.createClearAll(), false);
  assert.equal(asked.title, "Delete everything you made?");
  assert.equal(asked.body, "All 2 results kept from Create are deleted from this computer. This can't be undone.");
  assert.equal(log("created_clear").length, 0);
  await confirm(() => UI.acts.createClearAll(), true);
  assert.equal(log("created_clear").length, 1);
  assert.match(S.toasts.map((t) => t.msg).join("|"), /Deleted 2 results/);
  assert.match(await sheet(), /Nothing is kept now\./);
  // The switch: saved off, and on again.
  await UI.acts.prefToggle("keep_created"); await wait(2);
  assert.equal(mk.saved.keep_created, false);
  await UI.acts.prefToggle("keep_created"); await wait(2);
  assert.equal(mk.saved.keep_created, true);
  S.settingsOpen = false;
});

test("a blob: URL made for a kept result is given back when it is deleted, and when it leaves the screen", async () => {
  const revoked = [], rv = URL.revokeObjectURL;
  URL.revokeObjectURL = (u) => { revoked.push(u); return rv(u); };
  try {
    await reset();
    await call("created_save", { kind: "audio", dataUrl: WAV, prompt: "one", model: "ace-step-v1" });
    await call("created_save", { kind: "audio", dataUrl: WAV, prompt: "two", model: "ace-step-v1" });
    await cr.loadKept(); S.createTab = "audio";
    const ids = [...page().matchAll(/data-act="createLoad" data-arg="(k-[^"]+)"/g)].map((m) => m[1]);
    UI.acts.createLoad(ids[0]); UI.acts.createLoad(ids[1]); await wait(10);
    const urls = [...page().matchAll(/data-crm="(k-[^"]+):a"/g)].map((m) => m[1]);
    assert.equal(urls.length, 2);
    await confirm(() => UI.acts.createRemove(ids[0]), true);
    assert.equal(revoked.length, 1, "deleted: its URL given back");
    const win = { querySelectorAll: () => [] };
    S.createTab = "image"; for (const f of UI.after) f(win);
    assert.equal(revoked.length, 2, "another tab: the sound's URL given back");
    S.createTab = "audio"; assert.match(page(), /data-act="createLoad"/, "read again when played again");
  } finally { URL.revokeObjectURL = rv; S.screen = "create"; }
});

test("the results heading keeps its own width, so it can't run over the note beside it", async () => {
  const { readFileSync } = await import("node:fs");
  const css = readFileSync(new URL("../ui/app/s-create.css", import.meta.url), "utf8");
  const js = readFileSync(new URL("../ui/app/s-create.js", import.meta.url), "utf8");
  // Seen in the real app (18 Dec 2026): a heading that may not wrap but may shrink spills its text
  // over what follows it. One line, never narrower than its words; the note takes what is left.
  assert.match(css, /\.cr-head h3\{white-space:nowrap;flex:none\}/);
  assert.match(css, /\.cr-head>\.sub\{flex:1 1 220px;min-width:0\}/);
  assert.match(css, /\.cr-head\{flex-wrap:wrap;/);
  assert.match(js, /<div class="row cr-head"><h3>Your \$\{kl\} results<\/h3>/, "the heading isn't told to grow or shrink");
});
