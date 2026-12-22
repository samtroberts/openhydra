// Settings › Network wired to the helpers (9 Dec): every real row bound and saved, the checks'
// words under each field, the warnings where a choice can cut this computer off, the key and
// allow-list files through native dialogs, and "Restart needed" applied by the backend. Against the
// preview's stand-in backend (docs/plans-2026-12-09/settings-network-contract.md).
// Run with `node --test desktop/ui-tests/app-settings-network.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const mk = globalThis.window.__ohMock;
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">");
const settle = (n = 5) => new Promise((r) => setTimeout(r, n));
/** Settings at `tab`, with advanced details on, after the reads it starts have answered. */
async function page(tab = "network") {
  S.adv = true; S.settingsOpen = true; S.prefTab = tab; S.prefq = ""; S.modal = null;
  str(UI.settingsSheet()); await settle();
  return plain(str(UI.settingsSheet()));
}
/** Type `value` into the field for `key` and press Enter (as prefText does). */
async function type(key, value) { await UI.acts.prefText(value, {}, { dataset: { key }, value, blur() {} }); await settle(); }
const banners = () => { S.settingsOpen = false; return bannersNow(); };
const bannersNow = () => plain((UI.banners || []).map((f) => str(f() || "")).join("\n"));
const toasts = () => S.toasts.map((t) => t.msg).join(" | ");
const rowOf = (pg, name) => { const i = pg.indexOf(`<b>${name}</b>`); assert.ok(i >= 0, name); return pg.slice(i, i + 2500); };

test("the rows the contract made real are real controls; the private ones apply only off the public network", async () => {
  const pg = await page();
  assert.match(rowOf(pg, "Find peers on my local network"), /role="switch" aria-checked="true" data-act="prefToggle" data-arg="lan_discovery"/);
  assert.doesNotMatch(rowOf(pg, "Find peers on my local network").split("</div>")[0], /planned/);
  const priv = pg.slice(pg.indexOf("<h3>Private deployment</h3>"), pg.indexOf("<h3>Experimental</h3>"));
  assert.match(priv, /Applies only when the public network is off\.<\/b> <button class="lnk setmore" id="mb-prefs-private-applies-note"[\s\S]*?<div class="setfull" id="more-prefs-private-applies-note" hidden>On the public network these are kept but not used\./);
  assert.match(priv, /<input class="inp w-m mono" type="text" id="pf-netid" data-bind="prefDraft.network_id" data-key="network_id"/);
  assert.match(priv, /data-act="netKeyMake"[^>]*>Make a key…<\/button><button class="btn sm gh" data-act="netKeyLoad"[^>]*>Load…<\/button>/);
  assert.match(priv, /data-act="netPeersLoad"[^>]*>Choose file…<\/button>/);
  assert.match(priv, /aria-checked="false" data-act="prefToggle" data-arg="allow_swarm_peers"/);
  assert.doesNotMatch(priv, /class="planned|Command-line only today/);
  assert.doesNotMatch(priv, /data-key="network_key_file"|data-key="allow_peers_file"/, "never a text field for a path");
  const exp = pg.slice(pg.indexOf("<h3>Experimental</h3>"));
  assert.match(exp, /<textarea class="ta mono w-m" id="pf-listen" data-bind="prefDraft.listen_extra" data-key="listen_extra"/);
  assert.match(exp, /id="pf-pcp" data-bind="prefDraft.pcp_gateway" data-key="pcp_gateway"/);
  assert.match(exp, /data-act="prefToggle" data-arg="connection_reversal"/);
  assert.doesNotMatch(exp.slice(0, exp.indexOf("</div></div>")), /class="planned/);
  // Advanced only, as before.
  S.adv = false; S.prefTab = "network";
  const basic = plain(str(UI.settingsSheet()));
  assert.doesNotMatch(basic, /Private deployment|Experimental/);
  // Sharing: the re-announce interval.
  const sh = await page("sharing");
  assert.match(rowOf(sh, "Tell the network I'm here every"), /id="pf-reannounce" data-bind="prefDraft.reannounce_secs" data-key="reannounce_secs" data-pref data-enter="prefText" value="120"/);
  assert.match(rowOf(sh, "Tell the network I'm here every"), /<span class="sm sub">seconds<\/span>/);
});

test("the contract's Planned rows keep their tag and their reason", async () => {
  const pg = await page();
  assert.match(rowOf(pg, "Help other peers connect through this device"), /class="planned inl" inert aria-disabled="true" title="Other peers can't find relays run by people yet/);
  // ("OpenHydra's relay servers" and "Check they answer" are real since the contract's 9 Dec addition: tested below.)
});

test("switches save at once: local discovery, connection reversal", async () => {
  await UI.acts.prefToggle("lan_discovery");
  assert.equal(mk.saved.lan_discovery, false);
  assert.match(rowOf(await page(), "Find peers on my local network"), /Off: peers on the same Wi-Fi are found only through the bootstrap servers\./);
  await UI.acts.prefToggle("lan_discovery");
  assert.equal(mk.saved.lan_discovery, true);
  assert.match(rowOf(await page(), "Find peers on my local network"), /They learn this device's peer id and addresses\./);
  await UI.acts.prefToggle("connection_reversal");
  assert.equal(mk.saved.connection_reversal, true);
  await UI.acts.prefToggle("connection_reversal");
  assert.equal(mk.saved.connection_reversal, false);
});

test("each field's check is said under it in plain words; good values save", async () => {
  const under = async (key, value, words) => {
    await type(key, value);
    const pg = await page(key === "reannounce_secs" ? "sharing" : "network");
    assert.ok(pg.includes(`<div role="alert"><div class="note bad">`) && pg.includes(words), `${key} = ${value}: ${words}`);
  };
  await under("network_id", "-bad", "A network name is 1 to 64 letters, digits, dots, underscores or hyphens, and doesn't start with a hyphen. Nothing was saved.");
  await type("network_id", "acme-internal");
  assert.equal(mk.saved.network_id, "acme-internal");
  assert.doesNotMatch(await page(), /A network name is 1 to 64/, "fixed: the words go");
  await under("listen_extra", "/ip4/0.0.0.0/tcp/80", "“/ip4/0.0.0.0/tcp/80” uses a port the app can't give: choose 1024 to 65535, but not 4112, 9464, 9465 or the local API port (16527). Nothing was saved.");
  await under("listen_extra", "/ip4/0.0.0.0/tcp/4112", "uses a port the app can't give");
  await under("listen_extra", "0.0.0.0:5000", "“0.0.0.0:5000” isn't an address this device can listen on. It looks like /ip4/0.0.0.0/tcp/4111 or /ip6/::/udp/4111/quic-v1. Nothing was saved.");
  await under("listen_extra", "/ip4/0.0.0.0/tcp/4111", "“/ip4/0.0.0.0/tcp/4111” is listed twice, or is one the app always uses. Nothing was saved.");
  await under("listen_extra", Array.from({ length: 9 }, (_, i) => `/ip4/0.0.0.0/tcp/${5000 + i}`).join("\n"), "At most 8 extra addresses can be listed. Nothing was saved.");
  await type("listen_extra", "/ip6/::/tcp/4111\n/ip4/10.0.0.2/udp/5001/quic-v1");
  assert.deepEqual(mk.saved.listen_extra, ["/ip6/::/tcp/4111", "/ip4/10.0.0.2/udp/5001/quic-v1"]);
  await under("pcp_gateway", "0.0.0.0", "The router's address must be an IP address, like 192.168.1.1 or fe80::1. Nothing was saved.");
  await under("pcp_gateway", "my-router", "The router's address must be an IP address");
  await type("pcp_gateway", "fe80::1");
  assert.equal(mk.saved.pcp_gateway, "fe80::1");
  await under("reannounce_secs", "20", "Choose 30 to 140 seconds. Nothing was saved.");
  await type("reannounce_secs", "60");
  assert.equal(mk.saved.reannounce_secs, 60);
  // The backend's own refusal is said in the same words.
  mk.saveError = "listen address port must be 1024–65535 and not one the app uses itself (4112, 9464, 9465, the local API port): /ip4/0.0.0.0/tcp/6000";
  await under("listen_extra", "/ip4/0.0.0.0/tcp/6000", "“/ip4/0.0.0.0/tcp/6000” uses a port the app can't give");
  mk.saveError = "network name: 1–64 letters, digits, '.', '_' or '-', not starting with '-'";
  await under("network_id", "other-net", "A network name is 1 to 64 letters");
  delete mk.saveError;
  for (const [k, v] of [["network_id", ""], ["listen_extra", ""], ["pcp_gateway", ""], ["reannounce_secs", "120"]]) await type(k, v);
  assert.equal(mk.saved.reannounce_secs, 120);
});

test("choices that can cut this computer off say so before and after", async () => {
  // Leaving the public network: asked first, with what it does; Cancel keeps it.
  let p = UI.acts.prefToggle("public_network");
  assert.equal(S.confirm.title, "Leave OpenHydra's public network?");
  assert.match(S.confirm.body, /^This device is off OpenHydra's public network: it reaches only your own bootstrap servers/);
  UI.acts.confirmNo(); await p;
  assert.notEqual(mk.saved.public_network, false);
  p = UI.acts.prefToggle("public_network"); UI.acts.confirmYes(); await p;
  assert.equal(mk.saved.public_network, false);
  const pg = await page();
  assert.match(rowOf(pg, "Use OpenHydra's public network"), /<div class="said bad">This device is off OpenHydra's public network/);
  assert.match(pg, /<b>In force now:<\/b> the public network is off\./);
  // Only group members: asked first too.
  p = UI.acts.prefToggle("allow_swarm_peers");
  assert.equal(S.confirm.title, "Only peers in your groups may connect?");
  UI.acts.confirmYes(); await p;
  assert.equal(mk.saved.allow_swarm_peers, true);
  await UI.acts.prefToggle("allow_swarm_peers");   // turning it off isn't asked here (the backend asks natively)
  assert.equal(mk.saved.allow_swarm_peers, false);
  // The warnings are in the rows themselves.
  assert.match(rowOf(pg, "Network key"), /Every device of the deployment needs a copy of the same file; anyone who has it can join, and losing it loses access\./);
  assert.match(rowOf(pg, "Only these peers may connect"), /Every peer not listed, except your bootstrap servers, is refused, in both directions, for sharing and for chat\./);
  assert.match(rowOf(pg, "Network name"), /Peers on your local network with another name are disconnected\./);
  // Work item G (owner, 21 Dec 2026): sharing listens on IPv6 by itself, so the hint to add an IPv6 listen address went.
  assert.match(rowOf(pg, "Ask the router to allow incoming IPv6"), /Asks your router \(PCP\) to open the sharing ports to incoming IPv6 connections from anyone\. Leave it empty to not ask\./);
  assert.doesNotMatch(rowOf(pg, "Ask the router to allow incoming IPv6"), /under Listen on/);
  await UI.acts.prefToggle("public_network");   // back on: not asked
  assert.equal(mk.saved.public_network, true);
});

test("the key and allow-list files go through the native dialogs; what they say is shown", async () => {
  const calls = [];
  const keepCall = globalThis.window.__TAURI__;
  let pg = await page();
  assert.match(rowOf(pg, "Network key"), /No key: any peer using your bootstrap servers can connect\./);
  // Make: asked in the app first, then the backend's Save dialog.
  let p = UI.acts.netKeyMake();
  assert.equal(S.confirm.title, "Make a network key?");
  UI.acts.confirmYes(); await p; await settle();
  assert.equal(mk.saved.network_key_file, "/Users/me/openhydra-network.key");
  assert.match(toasts(), /Network key made: \/Users\/me\/openhydra-network\.key/);
  pg = await page();
  assert.match(rowOf(pg, "Network key"), /Using <span class="mono pfid">\/Users\/me\/openhydra-network\.key<\/span>, fingerprint <span class="mono">QmNw7Z4p[^<]*<\/span>\. Peers on the same network show the same fingerprint\. Kept, but not used while the public network is on\./);
  assert.match(rowOf(pg, "Network key"), /data-act="netFileClear" data-arg="network_key"[^>]*>Stop using it…/);
  // Load the allow-list; a cancelled dialog changes nothing and says nothing.
  mk.cancelDialog = true; S.toasts = [];
  await UI.acts.netPeersLoad(); await settle();
  assert.equal(mk.saved.allow_peers_file || "", ""); assert.equal(toasts(), "");
  delete mk.cancelDialog;
  await UI.acts.netPeersLoad(); await settle();
  assert.equal(mk.saved.allow_peers_file, "/Users/me/allowed-peers.txt");
  assert.match(rowOf(await page(), "Only these peers may connect"), /3 peers in <span class="mono pfid">\/Users\/me\/allowed-peers\.txt<\/span>/);
  // A file the backend can't read any more.
  mk.netFileError = "the file was moved";
  await UI.acts.netKeyLoad(); await settle();
  assert.match(rowOf(await page(), "Network key"), /<div class="said bad">Can't use <span class="mono pfid">\/Volumes\/Shared\/openhydra-network\.key<\/span>: the file was moved\. In a private deployment the local API and sharing won't start until you fix it or stop using it\./);
  delete mk.netFileError;
  // Clearing asks natively; Cancel keeps it.
  mk.declineNative = true;
  await UI.acts.netFileClear("allow_peers"); await settle();
  assert.equal(mk.saved.allow_peers_file, "/Users/me/allowed-peers.txt");
  delete mk.declineNative;
  await UI.acts.netFileClear("allow_peers"); await UI.acts.netFileClear("network_key"); await settle();
  assert.equal(mk.saved.allow_peers_file, ""); assert.equal(mk.saved.network_key_file, "");
  assert.match(rowOf(await page(), "Network key"), /No key/);
  // A save never changes the paths (only the commands do).
  mk.saved.network_key_file = "/kept.key";
  await type("network_id", "x1"); await type("network_id", "");
  assert.equal(mk.saved.network_key_file, "/kept.key");
  mk.saved.network_key_file = "";
  globalThis.window.__TAURI__ = keepCall;
  void calls;
});

test("Restart needed: Apply now restarts what needs it; mid-answer it asks: Wait, or Restart anyway", async () => {
  await call("start_provider"); mk.inFlight = 0;
  await live.refreshState();
  // What earlier tests left waiting (the public network switch) restarted first.
  await UI.acts.restartGateway(); await UI.acts.netApply("force"); await live.refreshState();
  assert.equal(banners().includes("Restart needed"), false, "nothing to restart yet");
  // A network change while both run.
  await type("network_id", "acme");
  await live.refreshState();
  let b = banners();
  assert.match(b, /<b>Restart needed\.<\/b> The local API and sharing are still running with the old settings\. Restarting the local API cuts off a chat in progress on this device\./);
  assert.match(b, /data-act="netApply" >Apply now<\/button>/);
  assert.match(await page(), /<b>Restart needed\.<\/b>[\s\S]*data-act="netApply" >Apply now/, "and in the Network tab");
  // 1: nothing mid-answer: restarted, the banner goes.
  await UI.acts.netApply();
  assert.match(toasts(), /Restarted the local API and sharing with the new network settings/);
  assert.equal(banners().includes("Restart needed"), false);
  // 2: sharing is giving answers: asked; Wait keeps everything as it is.
  await type("network_id", "acme2"); await live.refreshState();
  mk.inFlight = 2;
  await UI.acts.netApply();
  b = banners();
  assert.match(b, /Sharing is giving 2 answers now\. Restarting cuts them off\. Wait until they finish, or restart anyway\?/);
  assert.match(b, /<button class="btn sm pri" data-act="netApplyWait">Wait<\/button><button class="btn sm out bad" data-act="netApply" data-arg="force" >Restart anyway<\/button>/);
  UI.acts.netApplyWait();
  b = banners();
  assert.match(b, /Restart needed/); assert.match(b, />Apply now</); assert.doesNotMatch(b, /Restart anyway/);
  // 3: Restart anyway: forced, done.
  await UI.acts.netApply();
  await UI.acts.netApply("force");
  assert.equal(banners().includes("Restart needed"), false);
  await type("network_id", ""); await UI.acts.netApply("force");
  mk.inFlight = 0;
});

test("leftovers: a card is a link or a file; nothing about web search remains", async () => {
  S.modal = { name: "glossary" };
  const g = plain(str(UI.modals.glossary().b));
  assert.match(g, /A signed pointer to one model on one peer: a link or a \.openhydra file\./);
  assert.doesNotMatch(g, /QR code/);
  const src = readFileSync(new URL("../ui/app/s-prefs.js", import.meta.url), "utf8");
  assert.doesNotMatch(src, /search_url|[Ww]eb search/);
  S.modal = null;
});

// ── Added (9 Dec, later): OpenHydra's relays, "Check they answer", the peer-relay reason; claude.ai logos ──
test("OpenHydra's relay servers: a real choice; off is asked first and warns; it needs a restart", async () => {
  await call("start_gateway"); await call("start_provider"); mk.inFlight = 0;
  await UI.acts.restartGateway(); await UI.acts.netApply("force"); await live.refreshState();
  let row = rowOf(await page(), "OpenHydra's relay servers");
  assert.match(row, /<select class="sel auto" id="pf-relays" data-change="prefRelays" aria-label="OpenHydra's relay servers" ><option value="on" selected>Use them when needed<\/option><option value="off">Don't use<\/option><\/select>/);
  assert.doesNotMatch(row.slice(0, row.indexOf("</select>")), /planned/);
  // Off: asked here first with what it costs; Cancel keeps them.
  let p = UI.acts.prefRelays("off");
  await settle();
  assert.equal(S.confirm.title, "Stop using OpenHydra's relay servers?");
  assert.match(S.confirm.body, /^Without OpenHydra's relays, a device behind a home router can only be reached directly/);
  UI.acts.confirmNo(); await p;
  assert.notEqual(mk.saved.openhydra_relays, false);
  p = UI.acts.prefRelays("off"); await settle(); UI.acts.confirmYes(); await p;
  assert.equal(mk.saved.openhydra_relays, false);
  row = rowOf(await page(), "OpenHydra's relay servers");
  // 18 Dec 2026: in view, what off does, shortened; the whole warning (the confirmation's) behind More.
  assert.match(row, /<div class="said bad">Off: people outside may not reach your models, and fewer models may answer you\.<\/div><div class="setfull" id="[^"]+" hidden>Without OpenHydra's relays[\s\S]*Your own relay servers, added as bootstrap servers, are still used\.<\/div>/);
  assert.match(row, /<option value="off" selected>Don't use/);
  await live.refreshState();
  assert.match(banners(), /<b>Restart needed\.<\/b> The local API and sharing are still running/);
  // Back on: no question here (the backend asks natively).
  S.confirm = null;
  await UI.acts.prefRelays("on");
  assert.equal(S.confirm, null); assert.equal(mk.saved.openhydra_relays, true);
  await UI.acts.netApply("force");
  // A private deployment: the choice is off, with why.
  mk.saved.public_network = false; await live.refreshState();
  row = rowOf(await page(), "OpenHydra's relay servers");
  assert.match(row, /A private deployment never uses OpenHydra's relays, whatever is chosen here\./);
  assert.match(row, /aria-label="OpenHydra's relay servers" disabled>/);
  mk.saved.public_network = true; await live.refreshState();
});

test("Check they answer: each saved server's answer in plain words; failures say why without the agent's text", async () => {
  let pg = await page();
  assert.match(pg, /<h3 class="grow">Bootstrap servers<\/h3><button class="btn sm gh" data-act="checkBoots" title="Checks the saved list" >Check they answer<\/button>/);
  mk.bootCheck = [
    { address: "/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWAAA", status: "answered", ms: 1212, detail: null, built_in: true },
    { address: "/ip4/10.0.0.9/tcp/4001/p2p/12D3KooWBBB", status: "no_answer", ms: 5000, detail: "Connection refused", built_in: false },
    { address: "/dns4/boot.example.org/tcp/4001/p2p/12D3KooWCCC", status: "no_answer", ms: 1, detail: "this address needs a name looked up, which the check doesn't do: give its IP address", built_in: false },
    { address: "/ip4/10.0.0.8/tcp/4001/p2p/12D3KooWDDD", status: "no_answer", ms: 3, detail: "Transport error: {inner: Custom { kind: Other, error: Right(Select(ProtocolError(IoError(Kind(UnexpectedEof))))) }}", built_in: false },
    { address: "garbage", status: "unparsable", ms: 0, detail: "isn't a multiaddr", built_in: false },
    { address: "/dns4/bootstrap-eu.openhydra.co/tcp/4001/p2p/12D3KooWEEE", status: "not_used", ms: 0, detail: "a private deployment doesn't use it", built_in: false },
  ];
  await UI.acts.checkBoots();
  pg = await page();
  const res = pg.slice(pg.indexOf('<div class="col tight pfboots"'));
  assert.match(res, /<span class="sm sub">1 of 5 answered\.<\/span>/);
  assert.match(res, /12D3KooWAAA<\/span><span class="pill ">built in<\/span><span class="xs sub">Answered in 1,212 ms<\/span>/);
  assert.match(res, /<span class="xs pfwarn">No answer: connection refused<\/span>/);
  assert.match(res, /No answer: this address needs a name looked up, which the check doesn't do: give its IP address/, "the backend's plain reason, as it comes (85 characters: no longer cut)");
  assert.match(res, /12D3KooWDDD<\/span><span class="xs pfwarn">No answer<\/span>/, "raw transport text isn't shown");
  assert.doesNotMatch(res, /Transport error|ProtocolError|Multiaddr is not supported/);
  assert.match(res, /Not checked: this isn't an address the app can dial/);
  assert.match(res, /Not checked: a private deployment doesn't use it/);
  // The command's failures, in plain words.
  delete mk.bootCheck;
  for (const [err, words] of [
    ["The check took too long and was stopped", "The check took too long and was stopped. Try again in a moment."],
    ["openhydra-agent binary not found (looked in /Applications/OpenHydra.app/Contents/MacOS)", "The check couldn't run: a program that comes with OpenHydra is missing. Reinstalling OpenHydra puts it back."],
    ["the check's answer couldn't be read: expected value at line 1 column 1", "The check ran, but its answer couldn't be read."],
    ["error: unrecognized subcommand 'check-bootstraps'\n\nUsage: openhydra-agent [OPTIONS] <COMMAND>", "The check couldn't run. Try again, or export the logs from Advanced to see why."],
  ]) {
    mk.bootCheckError = err;
    await UI.acts.checkBoots();
    pg = await page();
    assert.ok(pg.includes(`<div class="said bad" role="status">${words}</div>`), err);
    assert.doesNotMatch(pg, /unrecognized subcommand|expected value at line|looked in \/Applications/);
  }
  delete mk.bootCheckError;
  mk.bootCheck = [];
  await UI.acts.checkBoots();
  assert.match(await page(), /<div class="said" role="status">No bootstrap servers to check\.<\/div>/);
  delete mk.bootCheck;
});

test("Help other peers connect through this device stays Planned, with the contract's reason", async () => {
  const row = rowOf(await page(), "Help other peers connect through this device");
  const why = "Other peers can't find relays run by people yet, so turning this on would use your bandwidth without helping anyone.";
  assert.ok(row.includes(`never sees their chats. ${why}</div>`), "in the row's words");
  assert.ok(row.includes(`<span class="planned inl" inert aria-disabled="true" title="${why}">`), "and as the Planned tag's reason");
});

test("Privacy › Model logos contacts only huggingface.co; the tools' logos come with the app", async () => {
  let pg = await page("privacy");
  assert.match(pg, /<b style="font-weight:500">Model logos<\/b><\/td><td class="mono sm">huggingface\.co, cdn-avatars\.huggingface\.co<\/td><td class="sm sub"><span class="setline">To show who made a model\. Hugging Face learns whose models you see\. <button[\s\S]*?<div class="setfull" id="[^"]+" hidden>To show who made or packaged a model\. Logos come from Hugging Face: for models on this device, from the repository they were downloaded from; for models on other peers and on cards, from the source those peers state; in Models › Discover, from the organisation each listed repository is under\. For those two, only organisations with at least 1,000 followers \(Hugging Face is asked once for that number\)\. huggingface\.co learns which organisations' models you see, never your questions or your files\. The coding tools' logos come with the app and contact nothing\.<\/div><\/td>/);
  // (A host name on its own: "api.devnet.solana.com", the payment channels row of 11 Dec, isn't pi.dev.)
  assert.doesNotMatch(pg, /claude\.ai|opencode\.ai|(?<![\w.])pi\.dev|nousresearch/);
  mk.saved.public_network = false; await live.refreshState();
  pg = await page("privacy");
  assert.match(pg, /Never fetched in a private deployment; logos already on this device are still shown\. The coding tools' logos come with the app and contact nothing\./);
  mk.saved.public_network = true; await live.refreshState();
});
