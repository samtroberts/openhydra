// Payment channels go live on mainnet as an experimental feature (owner, 25 Dec 2026): an
// "Experimental" pill on Wallet › Payment channels and in the open-a-channel dialog, on either
// network and in a build without Planned parts (OH_HIDE_PLANNED=1); mainnet's option and label read
// "Real USDC · x402 on Solana · experimental" with the caps in view; devnet stays the test network.
// Against the preview's stand-in backend. Run with
// `node --test desktop/ui-tests/app-channels-experimental-1225.test.mjs`.
import "./app-dom-stub.mjs";
import { test } from "node:test";
import assert from "node:assert/strict";

const flags = await import("../ui/app/flags.js");
const { html, markupString } = await import("../ui/html.js");
const { S, UI } = await import("../ui/app/core.js");
await import("../ui/app/shell.js");
await import("../ui/app/screens.js");
const live = await import("../ui/app/live.js");
const C = await import("../ui/app/s-channels.js");
const { call } = await import("../ui/bridge.js");
for (const f of UI.boot || []) await f();
await call("start_gateway");
await live.refreshState();
const mk = globalThis.window.__ohMock;
const plain = (s) => s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, "&");
const str = (m) => plain(markupString(html`${m}`));
/** The Wallet screen as the main area draws it (a hidden tab falls back there). */
const main = () => { S.screen = "wallet"; return str(UI.parts.main()); };
/** A dialog as the app frames it: its header (title and tag), body and footer. */
const sheet = (name, arg) => { S.modal = { name, arg }; return str(UI.parts.over()); };
const tabRow = (page) => page.slice(page.indexOf('<div class="tabs"'), page.indexOf("</div>", page.indexOf('<div class="tabs"')));
const PILL = '<span class="pill warn" style="height:18px" title="Payment channels are experimental.">Experimental</span>';
const CAPS = "Limits: at most 10.00 USDC in one channel, 25.00 USDC across all your channels, and 0.50 USDC for one answer. A price may be at most 50.00 USDC per 1M tokens, and a grace period may be at most 48 hours.";
const SET = { enabled: true, network: "devnet", rpc: "https://api.devnet.solana.com", wallet: "/Users/me/.config/solana/id.json", pay_to: "", min_deposit: "1.00", claim_at: "0.10", grace_secs: 86400 };
const on = async (network) => {
  mk.channels = { ...SET, network, rpc: network === "mainnet" ? "https://my.rpc.example" : SET.rpc };
  C.resetChannelPrices(); C.resetPendingWatch(); await C.load(); C.resetPendingWatch();
};
S.walletTab = "channels";

for (const hide of [false, true]) {
  const build = hide ? "a build without Planned parts" : "a default build";
  test(`the Payment channels tab carries the Experimental pill on devnet, mainnet and before set-up, in ${build}`, async () => {
    flags.setHidePlannedForTests(hide);
    try {
      for (const network of ["devnet", "mainnet"]) {
        await on(network);
        S.walletTab = "channels";
        const row = tabRow(main());
        assert.ok(row.includes(`>Payment channels ${PILL}</button>`), `${network}: ${row}`);
        assert.equal(row.split("Experimental").length - 1, 1, "on that tab only");
        assert.equal(/Buy credits/.test(row), !hide, "the planned tabs go in a hide-planned build; this one stays");
      }
      // Before payment channels are set up, the tab is still tagged.
      mk.channels = { ...SET, enabled: false };
      C.resetChannelPrices(); await C.load();
      const page = main();
      assert.match(page, /Pay for answers, and be paid for yours/);
      assert.ok(tabRow(page).includes(`>Payment channels ${PILL}</button>`));
      // On another Wallet tab too: it is the tab's own tag.
      S.walletTab = "history";
      assert.ok(tabRow(main()).includes(`>Payment channels ${PILL}</button>`));
      S.walletTab = "channels";
    } finally { flags.setHidePlannedForTests(null); S.modal = null; }
  });

  test(`the open-a-channel dialog carries the Experimental pill in its header, on either network, in ${build}`, async () => {
    flags.setHidePlannedForTests(hide);
    try {
      for (const network of ["devnet", "mainnet"]) {
        await on(network);
        const dlg = sheet("chopen");
        assert.ok(dlg.includes(`<header><h2>Open a payment channel</h2> ${PILL}<span class="grow"></span>`), `${network}: ${dlg.slice(0, 400)}`);
        assert.equal(dlg.includes(CAPS), network === "mainnet", "the caps in view on mainnet only");
      }
    } finally { flags.setHidePlannedForTests(null); S.modal = null; }
  });
}

test("mainnet: the label and the network option read as real, experimental USDC, with every cap in view", async () => {
  await on("mainnet");
  assert.equal(C.MAINNET_LABEL, "Real USDC · x402 on Solana · experimental");
  const page = main();
  const panel = page.slice(page.indexOf("<h3>Wallet</h3>"), page.indexOf("<h3>Paying</h3>"));
  assert.ok(panel.includes(`<span class="pill warn" title="Solana mainnet. ${CAPS}">Real USDC · x402 on Solana · experimental</span>`), panel);
  assert.ok(panel.includes(`<span class="sm sub">${CAPS}</span>`), "the caps written out under the label, not only on hover");
  assert.doesNotMatch(page, /Real USDC · beta|Test network: no real money/);
  // Settings: the option reads the same, and its hint gives the caps without a More.
  const set = sheet("chset");
  assert.match(set, />Real USDC · x402 on Solana · experimental</);
  assert.ok(set.includes(`Solana mainnet: real USDC. ${CAPS}`), set);
  assert.doesNotMatch(set, /Real USDC \(beta\)|in a beta with low limits/);
  assert.equal(C.limitsWords(C.MAINNET_LIMITS), CAPS);
  // Caps the wallet read doesn't give are left out, not guessed.
  assert.equal(C.limitsWords({ max_channel_deposit: 10_000_000, max_wallet_deposit: 25_000_000 }), "Limits: at most 10.00 USDC in one channel, 25.00 USDC across all your channels.");
  assert.equal(C.limitsWords({ ...C.MAINNET_LIMITS, max_price_per_mtok: null }), "Limits: at most 10.00 USDC in one channel, 25.00 USDC across all your channels, and 0.50 USDC for one answer. A grace period may be at most 48 hours.");
  S.modal = null;
});

test("devnet: still the test network, its label unchanged and without an Experimental pill of its own", async () => {
  await on("devnet");
  const page = main();
  const panel = page.slice(page.indexOf("<h3>Wallet</h3>"), page.indexOf("<h3>Paying</h3>"));
  assert.ok(panel.includes('<h3>Wallet</h3><span class="pill ok">Test network: no real money</span>'), panel);
  assert.doesNotMatch(panel, /Experimental|experimental|Limits: at most|Real USDC/);
  const set = sheet("chset");
  assert.match(set, />Test network</);
  assert.match(set, /Solana devnet: its USDC isn't real money\./);
  assert.match(set, />Real USDC · x402 on Solana · experimental</, "the other option, to pick");
  assert.doesNotMatch(set, /Solana mainnet: real USDC\./);
  S.modal = null;
});
