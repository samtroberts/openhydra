// Hole-punch reliability plan, work item G (21 Dec 2026): what the app shows about direct connection
// attempts, in the words the owner approved (docs/plans-2026-12-20/hole-punch/PHASE5-G-BUILD-LOG.md and
// DECISIONS.md "Work item G"). Network › Peers: the Path tooltip and a "Connection" section in the row's
// More menu (why a peer isn't direct, what happens next, the rest behind More). Network › Health › This
// device: IPv6 (work item F's block), Direct-path addresses, TCP port, Hole punches with its More. Never
// a peer's address on a screen (owner's decision 13), and this device's offers by kind only. Plus the
// Settings copy fixes C1–C3. Against the preview's stand-in backend, with the status block changed per test.
// Run with `node --test desktop/ui-tests/app-punch-visibility-1221.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const flags = await import("../ui/app/flags.js");
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const { call } = await import("../ui/bridge.js");
const net = await import("../ui/app/s-network.js");
const state = await import("../ui/state.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState(); await live.refreshEngines(); await live.refreshPolicy(); await live.refreshStatus();
const settle = () => new Promise((r) => setTimeout(r, 0));
const str = (m) => markupString(html`${m}`);
const plain = (s) => s.replace(/<[^>]+>/g, " ").replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/\s+/g, " ").trim();

const RELAY = "12D3KooWEzegXr4qcjEW3WT", DIRECT = "12D3KooWM2qsVg5WbR6Asusn2XN7", MIXED = "12D3KooWPeer02abcd";
const clone = (v) => JSON.parse(JSON.stringify(v));

/** Run `f` with the status's `network` changed by `mut` (on a copy), then put it back. */
async function withNet(mut, f) {
  const saved = state.snap.network;
  const n = clone(saved);
  mut(n);
  state.snap.network = n;
  try { return await f(n); } finally { state.snap.network = saved; }
}
const withPunch = (mut, f) => withNet((n) => mut(n.punch), f);

async function page(tab) {
  S.adv = true; S.screen = "network"; S.netTab = tab;
  str(UI.screens.network());
  await settle();
  return str(UI.screens.network());
}
/** A Health row's markup (`<dd>` content). */
async function row(label) {
  const p = await page("health");
  const m = p.match(new RegExp(`<dt>${label.replace(/[()]/g, "\\$&")}</dt><dd>([\\s\\S]*?)</dd>(?=<dt>|</dl>)`));
  return m ? m[1] : null;
}
/** The line in view of a row with More, and the text behind its More. */
function split(dd) {
  const at = dd.indexOf('<div class="setfull"');
  const head = at < 0 ? dd : dd.slice(0, at);
  return { line: plain(head.replace(/<button[\s\S]*?<\/button>/g, "")), full: at < 0 ? "" : plain(dd.slice(at)) };
}
const menu = (id) => str(UI.pops.peermenu(id));
const menuText = (id) => plain(menu(id));

/** A relay record for RELAY on the chat side, and its procedure. */
function relayRecord(p, rec = {}, retry = null) {
  p.peers = [{ peer_id: RELAY, at_unix_ms: Date.now() - 20000, role: "answered", result: "relay", transport: null, reason: "timed_out", rounds: 3, try: 2,
    offered_here: ["/ip4/49.36.1.2/tcp/4112"], offered_by_peer: ["/ip4/203.0.113.77/tcp/43303", "/ip4/203.0.113.77/udp/43853/quic-v1"],
    tried: [{ addr: "/ip4/203.0.113.77/udp/43853/quic-v1", result: "timed_out" }, { addr: "/ip4/203.0.113.77/tcp/43303", result: "refused" }], side: "gateway", ...rec }];
  if (retry === undefined) return;
  const r = p.retry_by_side.gateway;
  r.peers = retry ? [{ peer_id: RELAY, side: "starts", state: "waiting", try: 2, why: "backoff", rounds_last_hour: 2, failed_last_hour: 2, relayed: 1, ...retry }] : [];
}

// ── Peers ──

test("the relay row's menu says why it isn't direct, for every reason, and the Path tooltip says the same", async () => {
  const WORDS = {
    no_live_addr_here: "This device had no fresh outside address to offer.",
    no_usable_addr_peer: "The peer offered no address this device can reach.",
    in_use: "An earlier connection still held this device's port.",
    timed_out: "No attempt got an answer in time.",
    refused: "The addresses the peer offered refused the connection.",
    own_router_per_destination: "This device's router gives each destination its own port, so a direct path can't form.",
    peer_router_per_destination: "The peer's router seems to give each destination its own port, so a direct path can't form.",
    udp_blocked: "This network blocks UDP, and the peer offered no TCP address that answered.",
    no_answer_to_request: "The peer didn't answer the request to connect directly.",
    relay_closed: "The relay connection closed during the attempt.",
    other: "The attempt failed. Logs › Export has the details.",
  };
  for (const [reason, words] of Object.entries(WORDS)) {
    await withPunch((p) => relayRecord(p, { reason }, {}), async () => {
      const t = menuText(RELAY);
      assert.ok(t.startsWith(`CONNECTION Through a relay. ${words}`) || t.startsWith(`Connection Through a relay. ${words}`), `${reason}: ${t.slice(0, 200)}`);
      const peers = await page("peers");
      assert.ok(peers.includes(`<span title="${words.replace(/'/g, "&#39;")}"><span class="pill warn">Relay</span></span>`), `${reason}: tooltip`);
    });
  }
  // No record of this peer: said so, never "not tried yet".
  await withPunch((p) => { p.peers = []; p.retry_by_side.gateway.peers = []; }, async () => {
    assert.match(menuText(RELAY), /Through a relay\. No attempt at a direct path is recorded\. No more tries: the relay stays\./);
    assert.ok((await page("peers")).includes('<span title="No attempt at a direct path is recorded."><span class="pill warn">Relay</span></span>'));
  });
  // While a try runs.
  for (const state of ["preparing", "exchanging"]) {
    await withPunch((p) => relayRecord(p, {}, { state, why: state }), async () => {
      const t = menuText(RELAY);
      assert.match(t, /Through a relay\. Trying now… /, state);
      assert.doesNotMatch(t, /Tries again|No more tries/, state);
    });
  }
});

test("what happens next, for every state of the retried procedure", async () => {
  const CASES = [
    [{ state: "waiting", why: "backoff", next_try_in_s: 45 }, "Tries again in 45 s."],
    [{ state: "waiting", why: "tcp_lockout", next_try_in_s: 33 }, "Tries again in 33 s, when the port is free."],
    [{ state: "waiting", why: "per_peer_hour", next_try_in_s: 1200 }, "Tries again in 20 min: at most 8 tries an hour with one peer."],
    [{ state: "waiting", why: "node_minute", next_try_in_s: 12 }, "Tries again in 12 s: at most 30 tries a minute on this device."],
    [{ state: "waiting", why: "min_gap", next_try_in_s: 8 }, "Tries again in 8 s."],
    [{ state: "waiting", why: "no_live_addr_here", next_try_in_s: 15 }, "Tries again in 15 s."],
    [{ state: "waiting", why: "exchange_running", next_try_in_s: 1 }, "Tries again in a moment."],
    [{ state: "waiting", why: "waiting_for_use", next_try_in_s: 0 }, "Tries again when this peer is next used."],
    [{ state: "waiting", why: "peer_starts", side: "answers" }, "The peer starts the next try."],
    [{ state: "waiting", why: "retry_circuit", side: "answers", next_try_in_s: 120 }, "Asks the peer to try again in 2 min."],
    [{ state: "paused", why: "empty_rounds", next_try_in_s: 1800 }, "Paused for 30 min."],
    [{ state: "stopped", why: "stopped", next_try_in_s: 1500 }, "Stopped for 25 min after 8 failed tries in an hour."],
    [{ state: "stopped", why: "router_kind", next_try_in_s: 1800 }, "Stopped for 30 min: this device's router can't make a direct path to this peer."],
    [{ state: "waiting", why: "idle" }, "Nothing more until this device is used again."],
    [{ state: "idle", why: "no_relayed_connection" }, "Tries again when the peer next connects through a relay."],
  ];
  for (const [retry, words] of CASES) {
    await withPunch((p) => relayRecord(p, {}, retry), async () => {
      assert.ok(menuText(RELAY).includes(`No attempt got an answer in time. ${words}`), `${retry.state}/${retry.why}: ${menuText(RELAY).slice(0, 240)}`);
    });
  }
  // The limits come from the status, not from the page.
  await withPunch((p) => { relayRecord(p, {}, { why: "per_peer_hour", next_try_in_s: 60 }); p.retry_by_side.gateway.limits.per_peer_hour = 5; }, async () => {
    assert.ok(menuText(RELAY).includes("Tries again in 60 s: at most 5 tries an hour with one peer."));
  });
  // Work item C off (or the kill switch): the record's own next try, else none.
  await withPunch((p) => { relayRecord(p, { next_try_in_s: 30, next_try_why: "backoff" }); delete p.retry_by_side; }, async () => {
    assert.ok(menuText(RELAY).includes("No attempt got an answer in time. Tries again in 30 s."), menuText(RELAY));
  });
  await withPunch((p) => { relayRecord(p); delete p.retry_by_side; }, async () => {
    assert.ok(menuText(RELAY).includes("No attempt got an answer in time. No more tries: the relay stays."), menuText(RELAY));
  });
  // Direct: no next line.
  await withPunch((p) => relayRecord(p, {}, { state: "direct", why: "direct" }), async () => {
    assert.doesNotMatch(menuText(RELAY), /Tries again|No more tries|Paused|Stopped/);
  });
});

test("direct and mixed rows say how, and a direct connection attempt only when one made it", async () => {
  await withPunch((p) => { p.peers = [{ peer_id: DIRECT, at_unix_ms: Date.now() - 300000, role: "started", result: "direct", transport: "quic_v4", reason: null, rounds: 1, try: 1, offered_here: [], offered_by_peer: [], tried: [{ addr: "/ip4/49.36.7.9/udp/4111/quic-v1", result: "connected" }], side: "provider" }]; }, async () => {
    const t = menuText(DIRECT);
    assert.match(t, /^CONNECTION Direct over QUIC v4\. Made by a direct connection attempt 5 min ago\. /i);
  });
  await withPunch((p) => { p.peers = []; }, async () => {
    const t = menuText(DIRECT);
    assert.match(t, /^CONNECTION Direct over QUIC v4\. Copy peer id/i, "no record: nothing is claimed about how it was made");
    assert.match(menuText(MIXED), /^CONNECTION Direct over QUIC v6\. A relayed connection is also open\. Copy peer id/i);
  });
  // The menu is wider, and the existing items stay as they were.
  assert.match(await page("peers"), new RegExp(`data-arg="peermenu\\|${DIRECT}\\|280"`));
  const t = menuText(DIRECT);
  for (const item of ["Copy peer id", "Groups in common", "Use as a bootstrap", "Disconnect", "Block this peer"]) assert.ok(t.includes(item), item);
});

test("behind the menu's More: the last try, the attempts by kind, and the lines that apply", async () => {
  await withPunch((p) => relayRecord(p, { tcp_lock_s: 40, at_unix_ms: Date.now() - 10000, fresh_quic: "limited:per_minute",
    tried: [{ addr: "/ip4/203.0.113.77/udp/43853/quic-v1", result: "timed_out" }, { addr: "/ip4/203.0.113.77/udp/43853/quic-v1", result: "timed_out" }, { addr: "/ip4/203.0.113.77/tcp/43303", result: "in_use" },
      { addr: "/ip6/2001:db8::7/tcp/4111", result: "wrong_peer" }, { addr: "/ip6/2001:db8::7/udp/4111/quic-v1", result: "unsupported" }, { addr: "/ip4/203.0.113.77/tcp/4111", result: "other" }, { addr: "/ip4/203.0.113.77/tcp/4112", result: "refused" }, { addr: "/ip4/203.0.113.77/tcp/4113", result: "connected" }] },
  { side: "answers", why: "peer_starts", rounds_last_hour: 3, failed_last_hour: 2 }), async () => {
    const m = menu(RELAY), t = plain(m);
    const at = new Date(Date.now() - 10000), pad = (v) => String(v).padStart(2, "0");
    assert.ok(t.includes(`Last tried at ${pad(at.getHours())}:${pad(at.getMinutes())}:${pad(at.getSeconds())} (try 2).`), t);
    assert.ok(t.includes("Attempts: QUIC v4 timed out (2) · TCP v4 port still in use (1) · TCP v6 reached a different device (1) · QUIC v6 not usable from this device (1) · TCP v4 failed (1) · TCP v4 refused (1) · TCP v4 connected (1)"), t);
    assert.ok(t.includes("Tries in the last hour: 3, 2 failed."));
    assert.ok(t.includes("This device answers; the peer starts each try."));
    assert.ok(t.includes("It went ahead without a fresh address: the limit of 4 fresh-address checks a minute was reached."));
    assert.ok(t.includes("This device's port is free again in 30 s."), t);
    // The More opens in place: its button keeps the pop-up open.
    assert.match(m, /<button class="lnk setmore" id="mb-network-peer-connection"[^>]*data-act="moreToggle" data-arg="network\.peer-connection" data-keep>More/);
    assert.match(m, /<div class="setfull" id="more-network-peer-connection" hidden>/);
  });
  const lines = async (rec, retry) => withPunch((p) => relayRecord(p, rec, retry), () => menuText(RELAY));
  assert.ok((await lines({ fresh_quic: "limited:per_hour" })).includes("It went ahead without a fresh address: the limit of 24 fresh-address checks an hour was reached."));
  assert.ok((await lines({ fresh_quic: "skipped:no_ipv4_quic_listener" })).includes("No fresh address: this device doesn't listen on QUIC over IPv4."));
  assert.ok((await lines({ fresh_quic: "skipped:no_bootstrap_quic_v4" })).includes("No fresh address: no connected bootstrap server offers QUIC over IPv4."));
  assert.doesNotMatch(await lines({ fresh_quic: "skipped:confirmed_quic_v4_held" }), /fresh address/i);
  assert.doesNotMatch(await lines({ tcp_lock_s: 5, at_unix_ms: Date.now() - 20000 }), /port is free again/, "a lock already over");
  assert.ok((await lines({}, { state: "paused", why: "empty_rounds", next_try_in_s: 600 })).includes("This device had no fresh address to offer 6 times in a row. It goes on as soon as it has one, or after a network change."));
  assert.ok((await lines({}, { state: "stopped", why: "router_kind", next_try_in_s: 600 })).includes("It tries again if the router type or the network changes."));
  assert.ok((await lines({}, { state: "stopped", why: "stopped", next_try_in_s: 600 })).includes("A network change or a new router type ends the stop early."));
  assert.ok((await lines({ try: undefined })).match(/Last tried at \d\d:\d\d:\d\d\. /), "no try number with work item C off");
});

test("no peer's address on any screen or menu, in any state; this device's offers by kind only", async () => {
  const states = [{}, { state: "paused", why: "empty_rounds", next_try_in_s: 60 }, { state: "stopped", why: "router_kind", next_try_in_s: 60 }, { state: "exchanging", why: "exchanging" }];
  for (const st of states) {
    await withPunch((p) => relayRecord(p, { tcp_lock_s: 60, fresh_quic: "limited:per_minute", tried: [...p.peers[0].tried, { addr: "/ip6/2001:db8::77/udp/4111/quic-v1", result: "wrong_peer" }] }, st), async (n) => {
      const punch = n.punch;
      const theirs = punch.peers.flatMap((e) => [...e.offered_by_peer, ...e.tried.map((t) => t.addr)]);
      const own = [...punch.offers.map((o) => o.addr), ...punch.peers.flatMap((e) => e.offered_here)];
      const shown = [];
      for (const tab of ["health", "peers", "dir", "logs", "doctor"]) shown.push(await page(tab));
      for (const p of n.peers) shown.push(menu(p.peer_id));
      const all = shown.join("\n");
      for (const a of [...theirs, ...own]) assert.ok(!all.includes(a), `${st.state || "waiting"} shows ${a}`);
      for (const ip of ["203.0.113.77", "2001:db8::77", "2001:db8::7"]) assert.ok(!all.includes(ip), `${st.state || "waiting"} shows ${ip}`);
      assert.ok(!all.includes("2001:4860:4860:9e97"), "this device's announced IPv6 address isn't shown either");
    });
  }
});

// ── Health › This device ──

test("Direct-path addresses: kinds on offer, none fresh, age unknown, and the More", async () => {
  let r = split(await row("Direct-path addresses"));
  assert.equal(r.line, "TCP v4, QUIC v4 on offer");
  assert.ok(r.full.startsWith("Before a direct connection attempt this device asks a bootstrap server which address it is seen at over QUIC (a fresh-address check)."), r.full);
  assert.ok(r.full.includes("TCP v4 · seen by a bootstrap server 6 min ago · connection open"), r.full);
  assert.ok(r.full.includes("QUIC v4 · seen by a bootstrap server 12 s ago · connection open"), r.full);
  assert.ok(r.full.includes("Fresh-address checks: 1 in the last minute, 3 in the last hour (at most 4 a minute and 24 an hour)."), r.full);
  assert.ok(r.full.includes("The last, 20 s ago, got the address."), r.full);
  assert.ok(r.full.includes("1 other address held back."), r.full);
  await withPunch((p) => {
    p.offers = [
      { addr: "/ip4/49.36.1.2/udp/4111/quic-v1", transport: "quic", family: "v4", age_s: 5, live: "live", source: "peers", observers: 3, conn_open: false, side: "provider" },
      { addr: "/ip6/2001:4860::1/tcp/4111", transport: "tcp", family: "v6", age_s: 90, live: "stale", source: "address_test", side: "provider" },
      { addr: "/ip4/49.36.1.2/tcp/4112", transport: "tcp", family: "v4", age_s: 30, live: "live", source: "port_mapping", side: "gateway" },
      { addr: "/ip4/127.0.0.1/tcp/4112", transport: "tcp", family: "v4", age_s: 1, live: "live", source: "this_device", side: "gateway" },
    ];
    p.offers_total = 4;
    p.switches_by_side.provider = p.switches_by_side.gateway;
  }, async () => {
    const r = split(await row("Direct-path addresses"));
    assert.equal(r.line, "QUIC v4, TCP v4 on offer");
    assert.ok(r.full.includes("Sharing side QUIC v4 · seen by 3 peers 5 s ago · connection closed TCP v6 · confirmed by the address test 2 min ago · may be out of date"), r.full);
    assert.ok(r.full.includes("Chat side TCP v4 · from a port mapping 30 s ago TCP v4 · this device's own 1 s ago"), r.full);
    assert.doesNotMatch(r.full, /held back/);
  });
  await withPunch((p) => { p.offers = []; p.offers_total = 0; }, async () => {
    assert.equal(split(await row("Direct-path addresses")).line, "None fresh now. One is fetched when a peer is reached through a relay.");
  });
  await withPunch((p) => { p.offers = []; p.offers_total = 0; delete p.fresh_quic_by_side; }, async () => {
    assert.equal(split(await row("Direct-path addresses")).line, "None fresh now.");
  });
  await withPunch((p) => { for (const o of p.offers) { o.live = "unknown"; o.age_s = null; o.source = "unknown"; delete o.conn_open; } }, async () => {
    assert.equal(split(await row("Direct-path addresses")).line, "2 on offer, age not known");
  });
  // Old status without the punch block: no row.
  await withNet((n) => { delete n.punch; }, async () => assert.equal(await row("Direct-path addresses"), null));
});

test("the fresh-address limit: in view while it holds, per minute and per hour, then gone", async () => {
  const limited = (why, next_allowed_in_s, age_s) => (p) => { p.fresh_quic_by_side.gateway.recent = [{ age_s, trigger: "relayed_dial", result: "limited", why, next_allowed_in_s }, ...p.fresh_quic_by_side.gateway.recent]; };
  await withPunch(limited("per_minute", 40, 10), async () => {
    const r = split(await row("Direct-path addresses"));
    assert.equal(r.line, "Fresh-address limit reached (4 a minute). Next allowed in 30 s.");
    assert.ok(r.full.includes("The last, 10 s ago, wasn't made: the limit was reached."), r.full);
    assert.ok(r.full.endsWith("Until then direct connection attempts go ahead with the addresses this device already has."), r.full);
  });
  await withPunch(limited("per_hour", 1500, 300), async () => {
    assert.equal(split(await row("Direct-path addresses")).line, "Fresh-address limit reached (24 an hour). Next allowed in 20 min.");
  });
  await withPunch(limited("per_minute", 40, 45), async () => {
    const r = split(await row("Direct-path addresses"));
    assert.equal(r.line, "TCP v4, QUIC v4 on offer", "the limit is over");
    assert.doesNotMatch(r.full, /Until then/);
  });
  // A companion dial is skipped when finding the latest decision.
  await withPunch((p) => { limited("per_minute", 40, 10)(p); p.fresh_quic_by_side.gateway.recent.unshift({ age_s: 1, result: "dialled", why: "router_companion", progress: "observed" }); }, async () => {
    assert.match(split(await row("Direct-path addresses")).line, /^Fresh-address limit reached \(4 a minute\)\./);
  });
  // Each outcome of the last check.
  const OUT = [
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "observed" }, "got the address"],
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "shed" }, "got the address"],
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "up" }, "is under way"],
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "dialling" }, "is under way"],
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "refused" }, "was turned away by the server"],
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "failed" }, "got no answer"],
    [{ result: "dialled", why: "no_confirmed_quic_v4", progress: "no_answer" }, "got no answer"],
    [{ result: "skipped", why: "confirmed_quic_v4_held" }, "wasn't needed: a confirmed address was open"],
    [{ result: "skipped", why: "no_ipv4_quic_listener" }, "wasn't made: this device doesn't listen on QUIC over IPv4"],
    [{ result: "skipped", why: "no_bootstrap_quic_v4" }, "wasn't made: no connected bootstrap server offers QUIC over IPv4"],
    [{ result: "skipped", why: "idle" }, "wasn't made: this device was resting"],
    [{ result: "skipped", why: "dial_not_started" }, "couldn't start"],
  ];
  for (const [e, words] of OUT) {
    await withPunch((p) => { p.fresh_quic_by_side.gateway.recent = [{ age_s: 3, trigger: "relayed_dial", ...e }]; }, async () => {
      assert.ok(split(await row("Direct-path addresses")).full.includes(`The last, 3 s ago, ${words}.`), `${e.result}:${e.why}:${e.progress}`);
    });
  }
  await withPunch((p) => { p.fresh_quic_by_side.gateway.recent = [{ age_s: 3, result: "skipped", why: "in_flight" }]; }, async () => {
    assert.doesNotMatch(split(await row("Direct-path addresses")).full, /The last,/, "a dial under way for another punch is not the last check");
  });
});

test("TCP port: every state in words, the More, and line 5 in the singular and the plural", async () => {
  const home = (h) => (p) => { p.tcp_repair_by_side.gateway.home = { peer_id: "12D3KooWEL", listening: false, ...h }; };
  const CASES = [
    [{ state: "ok", listening: true }, "Ready"],
    [{ state: "ok", listening: false }, "Not open to the bootstrap server now"],
    [{ state: "up", listening: true }, "Restored"],
    [{ state: "kept_duplicate", listening: true, restore_in_s: 240 }, "Ready. A second connection to the server closes in 4 min"],
    [{ state: "waiting_lock", why: "closed_here", restore_in_s: 28 }, "Locked after a close, back in 28 s"],
    [{ state: "dialling" }, "Restoring now…"],
    [{ state: "retrying", why: "lock_refused", restore_in_s: 10 }, "Still locked, tries again in 10 s"],
    [{ state: "retrying", why: "final_attempt", restore_in_s: 4 }, "Still locked, a last try in 4 s"],
    [{ state: "gave_up", why: "locked_310s_after_the_close", restore_in_s: 1790 }, "Still locked 5 minutes after the close. Tries again in 30 min or after a network change"],
    [{ state: "suspended", why: "idle" }, "Resting"],
    [{ state: "suspended", why: "home_moving" }, "Changing bootstrap server…"],
    [{ state: "suspended", why: "no_home" }, "No bootstrap server held"],
    [{ state: "suspended", why: "no_tcp_v4_listener" }, "Not listening on TCP over IPv4"],
    [{ state: "suspended", why: "no_home_tcp_v4_address" }, "The bootstrap server has no TCP address over IPv4"],
  ];
  for (const [h, words] of CASES) {
    await withPunch(home(h), async () => assert.equal(split(await row("TCP port")).line, words, `${h.state}/${h.why || ""}`));
  }
  await withPunch((p) => { delete p.tcp_repair_by_side.gateway.home; }, async () => assert.equal(split(await row("TCP port")).line, "No bootstrap server held"));
  const r = split(await row("TCP port"));
  assert.ok(r.full.startsWith("After this device closes a connection, the system holds its port for a while (about 30 s on macOS, 2 min on Windows). Until the connection from the port is back, direct connection attempts use QUIC."), r.full);
  assert.ok(r.full.includes("Restored 1 time since the app's network side last started."), r.full);
  // Line 5 (the owner's wording, 21 Dec): "try" at 1, "tries" otherwise, absent at 0.
  const guard = (g) => (p) => { Object.assign(p.tcp_repair_by_side.gateway.guard, { refused_already_connected: 0, refused_busy: 0, refused_locked: 0, refused_by_system: 0, ...g }); };
  assert.doesNotMatch(r.full, /held back to keep the port free/, "none held back: no line");
  await withPunch(guard({ refused_locked: 1 }), async () => assert.ok(split(await row("TCP port")).full.includes("1 connection try held back to keep the port free."), "singular"));
  await withPunch(guard({ refused_locked: 1, refused_busy: 1, refused_by_system: 1 }), async () => assert.ok(split(await row("TCP port")).full.includes("3 connection tries held back to keep the port free."), "plural"));
  await withPunch(guard({ refused_already_connected: 2 }), async () => assert.ok(split(await row("TCP port")).full.includes("2 connection tries held back to keep the port free.")));
  // Both sides: the worst state in view, each side behind More, counts summed.
  await withPunch((p) => {
    p.tcp_repair_by_side.provider = clone(p.tcp_repair_by_side.gateway);
    p.tcp_repair_by_side.provider.listen_port_v4 = 4111;
    p.tcp_repair_by_side.provider.home = { peer_id: "12D3KooWEL", listening: false, state: "waiting_lock", why: "closed_here", restore_in_s: 20 };
  }, async () => {
    const r = split(await row("TCP port"));
    assert.equal(r.line, "Locked after a close, back in 20 s");
    assert.ok(r.full.includes("Sharing side (port 4111): Locked after a close, back in 20 s."), r.full);
    assert.ok(r.full.includes("Chat side (port 4112): Ready."), r.full);
    assert.ok(r.full.includes("Restored 2 times since the app's network side last started."), r.full);
  });
  await withPunch((p) => { delete p.tcp_repair_by_side; }, async () => assert.equal(await row("TCP port"), null, "no TCP repair block: no row"));
});

test("IPv6: work item F's states in words, the More, and today's words without the block", async () => {
  const v6 = (v, extra = {}) => (n) => { n.punch.ipv6_by_side = { gateway: { rule: "temporary_only", announced: [], withheld: 0, ...v } }; Object.assign(n, extra); };
  const CASES = [
    [{ state: "announcing", withheld: 1 }, {}, "In use, with a temporary address"],
    [{ state: "announcing" }, { nat: { nat_type: "unreachable", is_public: false, external_ipv6: "2001:4860::1" } }, "In use, with a temporary address, and reachable from outside"],
    [{ state: "no_temporary_address" }, {}, "Not announced: temporary addresses are off on this device"],
    [{ state: "unreadable" }, {}, "Not announced: the system's address types can't be read"],
    [{ state: "not_listening" }, { ipv6_capable: true }, "Available, but the app isn't listening on it"],
    [{ state: "not_listening" }, { ipv6_capable: false }, "Not available"],
    [{ state: "no_global_address", rule: "global" }, {}, "Not available: no public IPv6 address"],
  ];
  for (const [v, extra, words] of CASES) {
    await withNet(v6(v, extra), async () => assert.equal(split(await row("IPv6")).line, words, v.state));
  }
  await withNet(v6({ state: "announcing", withheld: 2 }), async () => {
    assert.equal(split(await row("IPv6")).full, "The app announces only the temporary IPv6 address your system changes from time to time, never the fixed one, and none when temporary addresses are off. 2 fixed addresses held back.");
  });
  await withNet(v6({ state: "announcing", withheld: 1 }), async () => assert.ok(split(await row("IPv6")).full.endsWith(" 1 fixed address held back.")));
  await withNet(v6({ state: "announcing" }), async () => assert.equal(split(await row("IPv6")).full, "The app announces only the temporary IPv6 address your system changes from time to time, never the fixed one, and none when temporary addresses are off."));
  await withNet((n) => { n.punch.ipv6_by_side = { provider: { rule: "temporary_only", state: "not_listening", announced: [], withheld: 0 }, gateway: { rule: "temporary_only", state: "announcing", announced: ["2001:4860::1"], withheld: 0 } }; n.ipv6_capable = true; }, async () => {
    const r = split(await row("IPv6"));
    assert.equal(r.line, "Available, but the app isn't listening on it", "the base (sharing) side");
    assert.ok(r.full.endsWith("Sharing side: Available, but the app isn't listening on it. Chat side: In use, with a temporary address."), r.full);
  });
  for (const [cap, ext, words] of [[true, "2001:4860::1", "Available, and reachable from outside"], [true, undefined, "Available"], [false, undefined, "Not available"]]) {
    await withNet((n) => { delete n.punch.ipv6_by_side; n.ipv6_capable = cap; n.nat = { ...n.nat, external_ipv6: ext }; }, async () => assert.equal(await row("IPv6"), words));
  }
});

test("Hole punches: both sides' counts in the same form, and the More", async () => {
  const r = split(await row("Hole punches"));
  assert.equal(r.line, "3 worked, 1 failed");
  assert.match(plain(await page("health")), /Hole punches \d+ worked, \d+ failed/);
  assert.ok(r.full.startsWith("Direct: QUIC v4 1, QUIC v6 0, TCP 2. Stayed on a relay: timed out 1. Latest: "), r.full);
  assert.ok(r.full.includes(" · 12D3…jEW3WT · stayed on a relay: timed out "), r.full);
  assert.ok(r.full.includes(" · 12D3…sn2XN7 · direct over QUIC v4 "), r.full);
  assert.ok(r.full.includes("Tries: 4, 3 went direct."), r.full);
  assert.ok(r.full.includes("Now: 1 waiting for another try."), r.full);
  assert.ok(r.full.endsWith("Counted since the app's network side last started. A direct IPv6 path that forms before a direct connection attempt begins isn't counted."), r.full);
  await withPunch((p) => {
    p.counters = { ok: { quic_v4: 9, quic_v6: 1, tcp: 3, other: 2 }, failed: 5, by_reason: { timed_out: 2, in_use: 3, refused: 0 }, started: 10, answered: 10 };
    p.peers = Array.from({ length: 5 }, (_, i) => ({ peer_id: "12D3KooWLatest" + i + "abcdef", at_unix_ms: 1766245787000 + i * 1000, role: "started", result: i % 2 ? "relay" : "direct", transport: i % 2 ? null : "tcp", reason: i % 2 ? "in_use" : null, rounds: 1, offered_here: [], offered_by_peer: [], tried: [] }));
    p.retry_by_side.provider = clone(p.retry_by_side.gateway);
    p.retry_by_side.provider.counters.rounds_started = 6;
    p.retry_by_side.provider.peers = [{ peer_id: "12D3KooWLatest1abcdef", side: "starts", state: "paused", try: 6, why: "empty_rounds", rounds_last_hour: 0, failed_last_hour: 0, relayed: 1 }, { peer_id: "12D3KooWLatest3abcdef", side: "starts", state: "stopped", try: 8, why: "stopped", rounds_last_hour: 8, failed_last_hour: 8, relayed: 1 }];
  }, async () => {
    const r = split(await row("Hole punches"));
    assert.equal(r.line, "15 worked, 5 failed");
    assert.ok(r.full.startsWith("Direct: QUIC v4 9, QUIC v6 1, TCP 3. Another way: 2. Stayed on a relay: port still in use 3, timed out 2. Latest: "), r.full);
    const latest = [...r.full.matchAll(/\d\d:\d\d:\d\d · 12D3…[^ ]+ · [^·]+?(?=\d\d:\d\d:\d\d|Tries)/g)];
    assert.equal(latest.length, 3, r.full);
    assert.ok(r.full.includes("· 12D3…abcdef · direct over TCP"), r.full);
    assert.ok(r.full.includes("· 12D3…abcdef · stayed on a relay: port still in use"), r.full);
    assert.ok(r.full.includes("Tries: 10, 6 went direct."), r.full);
    assert.ok(r.full.includes("Now: 1 waiting for another try, 1 paused, 1 stopped."), r.full);
  });
  // No failures: no relay line; no retry block: no tries lines.
  await withPunch((p) => { p.counters.failed = 0; p.counters.by_reason = {}; delete p.retry_by_side; }, async () => {
    const r = split(await row("Hole punches"));
    assert.doesNotMatch(r.full, /Stayed on a relay:|Tries:|Now:/);
  });
  // A status without the punch counters: today's counters, no More.
  await withNet((n) => { delete n.punch; }, async () => assert.equal(await row("Hole punches"), "1 worked, 0 failed"));
});

// ── Settings: the copy fixes ──

test("Settings: the PCP hint, the Listen on example and the privacy row's More (C1–C3)", async () => {
  S.adv = true; S.settingsOpen = true; S.prefTab = "network";
  const netp = str(UI.settingsSheet());
  assert.ok(netp.includes("Asks your router (PCP) to open the sharing ports to incoming IPv6 connections from anyone. Leave it empty to not ask."));
  assert.doesNotMatch(netp, /add \/ip6\/::\/tcp\/4111 under Listen on/);
  assert.match(netp, /placeholder="\/ip4\/0\.0\.0\.0\/tcp\/4200" aria-label="Listen on"/);
  assert.ok(netp.includes("Asks your router to open sharing ports to IPv6 connections from anyone."), "the line in view is unchanged");
  S.prefTab = "privacy";
  const priv = plain(str(UI.settingsSheet()));
  assert.ok(priv.includes("Your network address and peer id Peers you connect to Bootstrap servers, relays and the peers you talk to see them."), "one row, its line unchanged");
  assert.ok(priv.includes("Needed to connect at all: bootstrap servers, relays and the peers you talk to see them. Over IPv6 the address can belong to this device alone rather than to your whole household, so the app announces only the temporary IPv6 address your system changes from time to time."));
  assert.doesNotMatch(priv, /Your IPv6 address/, "no separate row");
  S.settingsOpen = false; S.prefTab = "general";
});

// ── the copy rules, and the build without Planned parts ──

test("the new words follow the copy rules; 'hole punch' only in the Health row's label", async () => {
  await withPunch((p) => relayRecord(p, { fresh_quic: "limited:per_minute", tcp_lock_s: 60 }, { state: "paused", why: "empty_rounds", next_try_in_s: 60 }), async (n) => {
    // The new text only: each menu's Connection section, and the new and changed Health rows.
    const sections = n.peers.map((p) => menuText(p.peer_id).replace(/ Copy peer id[\s\S]*$/, ""));
    const rows = [];
    for (const l of ["IPv6", "Direct-path addresses", "TCP port", "Hole punches"]) rows.push(plain(await row(l)));
    const words = [...sections, ...rows].join("\n");
    assert.ok(words.includes("This device had no fresh address to offer 6 times in a row."), "the More text is in what is checked");
    assert.doesNotMatch(words, /\b(we|our|us)\b/i);
    assert.doesNotMatch(words.replace(/Planned|plannedTag/g, ""), /\b(for now|not built|coming soon|will)\b/i);
    const punches = words.match(/hole[ -]punch\w*/gi) || [];
    assert.deepEqual(punches, [], "none in the new text");
    assert.match(plain(await page("health")), /Hole punches \d+ worked/, "the row keeps its label");
  });
  for (const s of [...Object.values(net.REASON_LINE), ...Object.values(net.REASON_SHORT), ...Object.values(net.TRIED_WORD), net.NO_RECORD, net.TRYING_NOW]) {
    assert.doesNotMatch(s, /\b(we|our|us|will|planned)\b/i, s);
    assert.doesNotMatch(s, /hole punch/i, s);
  }
});

test("a build without Planned parts draws the same rows and menu", async () => {
  const before = [await page("health"), await page("peers"), menu(RELAY), menu(DIRECT)];
  flags.setHidePlannedForTests(true);
  try {
    const after = [await page("health"), await page("peers"), menu(RELAY), menu(DIRECT)];
    assert.deepEqual(after, before);
    for (const m of after) assert.doesNotMatch(m, /planned/i);
  } finally {
    flags.setHidePlannedForTests(null);
  }
});
