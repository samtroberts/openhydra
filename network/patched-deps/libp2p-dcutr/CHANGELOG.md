## OpenHydra patch (2026-12-21, TCP punch order)

- `Behaviour::oh_set_answer_dial_hook` (none by default): a hook called with the peer and the addresses
  of each punch dial of the side that ANSWERED an exchange (the "as dialer" arm), just before the dial
  is handed to the swarm. The node's TCP layer uses it to know which of its ordinary dials are punch
  dials (it decides there whether the TCP dial goes at once or after a short wait). Nothing dialled or
  sent changes in this crate. Test in `openhydra_patch_tests`.

## OpenHydra patch (2026-12-20, the router test's finding)

- A punch dial that ended with `DialError::WrongPeerId` or `LocalPeerId` (the address answered as
  another peer, or reached this node itself) now lists that address among the failed attempts
  ("Unexpected peer ID …"), so the outcome no longer says nothing was tried. Nothing dialled or sent
  changed. Test in `openhydra_patch_tests`.

## OpenHydra patch (2026-12-20, hole-punch plan work item C)

- External start (`Behaviour::oh_set_external_start`, off by default): an inbound relayed connection's
  handler is no longer told to start an exchange when the connection comes; the node starts each one
  with `Behaviour::start_exchange(peer, relayed)`, so it can wait for a fresh address first and try
  again later on the same relayed connection. Off, the crate starts one at once as upstream does.
- `start_exchange` refuses while an exchange with that peer runs (one at a time per peer, whichever of
  its relayed connections), for a connection that is not an open inbound relayed connection of that
  peer, and when a direct connection newer than the relayed one is up. Each exchange gets the full 3
  attempts: upstream counted them per relayed connection and never reset the count, so a later
  exchange on the same connection would have stopped after one dial.
- The exchange under way is forgotten at the punch's outcome and at the relayed connection's close
  (an exchange whose stream never opened reports nothing). `poll` keeps the waker, so a start made
  outside a poll is picked up.
- Nothing on the wire changed; the answering side is untouched. Tests in `openhydra_patch_tests`,
  feature-independent.

## OpenHydra patch (2026-12-20, hole-punch plan work item A)

- A candidate source (`CandidateSource`, `Behaviour::with_candidate_source`): the addresses of each
  hole-punch message are read from it when the message is built, on both sides: the side that starts
  the exchange when it builds its first CONNECT (the stream is up), the answering side after the other
  side's CONNECT arrived. Upstream copied its list into each relayed connection's handler when the
  connection was made, so an address learned later (a fresh observation, a new mapping) was never sent
  on that connection, and one that had gone stale meanwhile still was.
- With a source set the crate's own list is not fed (`FromSwarm::NewExternalAddrCandidate` is ignored
  here; the swarm still gives it to every other behaviour). Without one the crate behaves as before.
- The handler tells the behaviour what each message built from the source carried (`OhOffered`,
  before the exchange's result), so the outcome's `Detail::offered` is what was sent; an exchange that
  failed before anything was built reports what the source gives then.
- The answering side's `inbound::handshake` takes a closure read where upstream built its message, and
  both handshakes take any stream (the tests drive them over an in-memory pipe).
- Nothing on the wire changed: the same CONNECT/SYNC messages with `ObsAddrs`, the same timings, dials,
  retries and timeouts. The answer a source gives is its business (OpenHydra's never sends an empty
  list, which fails a released peer's handshake). Tests: `openhydra_patch_tests` (behaviour) and
  `openhydra_candidate_source_tests` (handler), feature-independent.

## OpenHydra patch (2026-12-20)

- The side that answered a hole-punch exchange (the dialling side of the relayed connection, usually
  the consumer) now reports the punch's outcome too. Upstream counted attempts only on the side that
  started the exchange, and `on_dial_failure` returned at once when the failed dial was not in that
  count, so a punch that failed on the answering side was never reported. Now each side follows the
  punch on each relayed connection and reports it once: a direct connection newer than the relayed one
  (its own dial's or the peer's) is the success; the failure is reported once as many of its dials
  have failed as the other side makes attempts (3), or when the relayed connection closes with the
  punch unfinished ("relay closed" while a dial was under way). A punch reports one outcome, however
  many of its dials connect.
- Every `Event` carries a `Detail` (read-only facts for logs and status): which side this node was
  (`Role`), how it ended (`Ended`), the rounds, how long it took, the addresses this node sent and the
  peer's last ones, each failed address with the I/O error kinds and text along its error chain (at
  most 16), and the direct connection's address. `Behaviour::oh_candidates()` gives the address
  candidates a punch would offer now.
- Nothing about what is sent or dialled changed: the same CONNECT/SYNC messages, addresses, dials,
  retries and timeouts. Covered by the library tests in `behaviour.rs` (`openhydra_patch_tests`),
  which build without the `openhydra-swarm` feature.


- A relayed connection is kept alive for hole punching only while a handshake is queued or under
  way. Upstream held it until 3 attempts were made, but only a failed direct dial starts another, so
  after a failed handshake (no candidate addresses, a timeout, a peer without DCUtR) or a punch whose
  direct connection later dropped, the relayed connection and its relay circuit stayed open for good.

## OpenHydra patch (2026-11-25)

- When our hole-punch dial fails but a direct connection to the peer already exists (the other
  side's dial, with longer limits, got through), the punch counts as a success on that connection:
  no retry (it only duplicated dials) and no failed punch beside a working direct connection.
  Only a direct connection opened after the relayed one counts (review 25 Nov): an older one is the
  stale link the peer came back by relay to replace.
- The retrying side's hole-punch dial gives each address 5 round trips of the CONNECT exchange,
  3-8 s (`DialOpts::with_attempt_timeout`, our patched libp2p-swarm; feature `openhydra-swarm`, on
  by default).

## 0.12.0 + OpenHydra patch (2026-10-29)

Vendored from crates.io `libp2p-dcutr` 0.12.0 (MIT, unchanged apart from this). One addition:

- When one of our listen addresses expires (`FromSwarm::ExpiredListenAddr`), the address candidates
  observed on the network it was on are forgotten: those on its IP once no listen address of ours
  is left on it, and every IPv4 candidate once the last real IPv4 interface address goes (behind
  NAT the candidates carry the NAT's public address, which can't be told apart per interface).
  Virtual interfaces (container bridges, Tailscale/CGNAT range, libvirt, macOS virtualization,
  link-local) neither trigger that nor count as still up; loopback and relayed addresses are
  ignored. Our listen addresses are counted from `FromSwarm::NewListenAddr`. Upstream forgets a
  candidate only when 20 newer ones push it out of the cache.

  Packaging: `Cargo.toml.orig` is upstream's manifest as published; the vendored `Cargo.toml` only
  adds an empty `[workspace]`.

  Why: after a node changed networks it kept offering peers the old network's addresses in hole
  punches (OpenHydra test C, 2026-10-29), where nothing listens any more; the punches to them time
  out and can use up the attempts.

## 0.12.0

<!-- Update to libp2p-swarm v0.45.0 -->

## 0.11.1
- Use `web-time` instead of `instant`.
  See [PR 5347](https://github.com/libp2p/rust-libp2p/pull/5347).

## 0.11.0

- Add `ConnectionId` to `Event::DirectConnectionUpgradeSucceeded` and `Event::DirectConnectionUpgradeFailed`.
  See [PR 4558](https://github.com/libp2p/rust-libp2p/pull/4558).
- Exchange address _candidates_ instead of external addresses in `CONNECT`.
  If hole-punching wasn't working properly for you until now, this might be the reason why.
  See [PR 4624](https://github.com/libp2p/rust-libp2p/pull/4624).
- Simplify public API.
  We now only emit a single event: whether the hole-punch was successful or not.
  See [PR 4749](https://github.com/libp2p/rust-libp2p/pull/4749).

## 0.10.0

- Raise MSRV to 1.65.
  See [PR 3715].
- Remove deprecated items. See [PR 3700].

- Keep connection alive while we are using it. See [PR 3960].

[PR 3715]: https://github.com/libp2p/rust-libp2p/pull/3715
[PR 3700]: https://github.com/libp2p/rust-libp2p/pull/3700
[PR 3960]: https://github.com/libp2p/rust-libp2p/pull/3960

## 0.9.1

- Migrate from `prost` to `quick-protobuf`. This removes `protoc` dependency. See [PR 3312].

[PR 3312]: https://github.com/libp2p/rust-libp2p/pull/3312

## 0.9.0

- Update to `libp2p-core` `v0.39.0`.

- Update to `libp2p-swarm` `v0.42.0`.

- Declare `InboundUpgradeError` and `OutboundUpgradeError` as type aliases instead of renames.
  This is a workaround for a missing feature in `cargo semver-checks`. See [PR 3213].

- Require the node's local `PeerId` to be passed into the constructor of `libp2p_dcutr::Behaviour`. See [PR 3153].

- Rename types in public API to follow naming conventions defined in [issue 2217]. See [PR 3214].

[PR 3213]: https://github.com/libp2p/rust-libp2p/pull/3213
[PR 3153]: https://github.com/libp2p/rust-libp2p/pull/3153
[issue 2217]: https://github.com/libp2p/rust-libp2p/issues/2217
[PR 3214]: https://github.com/libp2p/rust-libp2p/pull/3214

## 0.8.1

- Skip unparsable multiaddr in `InboundUpgrade::upgrade_inbound` and
  `OutboundUpgrade::upgrade_outbound`. See [PR 3300].

[PR 3300]: https://github.com/libp2p/rust-libp2p/pull/3300

## 0.8.0

- Update to `prost-codec` `v0.3.0`.

- Update to `libp2p-core` `v0.38.0`.

- Update to `libp2p-swarm` `v0.41.0`.

- Replace `Behaviour`'s `NetworkBehaviour` implemention `inject_*` methods with the new `on_*` methods.
  See [PR 3011].

- Replace `direct::Handler` and `relayed::Handler`'s `ConnectionHandler` implemention `inject_*`
  methods with the new `on_*` methods. See [PR 3085].

- Update `rust-version` to reflect the actual MSRV: 1.62.0. See [PR 3090].

[PR 3085]: https://github.com/libp2p/rust-libp2p/pull/3085
[PR 3011]: https://github.com/libp2p/rust-libp2p/pull/3011
[PR 3090]: https://github.com/libp2p/rust-libp2p/pull/3090

## 0.7.0

- Update to `libp2p-core` `v0.37.0`.

- Update to `libp2p-swarm` `v0.40.0`.

- Fix WASM compilation. See [PR 2991].

[PR 2991]: https://github.com/libp2p/rust-libp2p/pull/2991/

## 0.6.0

- Update to `libp2p-swarm` `v0.39.0`.

- Update to `libp2p-core` `v0.36.0`.

## 0.5.1

- Make default features of `libp2p-core` optional. See [PR 2836].

[PR 2836]: https://github.com/libp2p/rust-libp2p/pull/2836/

## 0.5.0

- Update prost requirement from 0.10 to 0.11 which no longer installs the protoc Protobuf compiler.
  Thus you will need protoc installed locally. See [PR 2788].

- Update to `libp2p-swarm` `v0.38.0`.

- Expose `PROTOCOL_NAME`. See [PR 2734].

- Update to `libp2p-core` `v0.35.0`.

[PR 2734]: https://github.com/libp2p/rust-libp2p/pull/2734/
[PR 2788]: https://github.com/libp2p/rust-libp2p/pull/2788

## 0.4.0

- Update to `libp2p-core` `v0.34.0`.

- Update to `libp2p-swarm` `v0.37.0`.

## 0.3.1

- Upgrade at most one inbound connect request.

## 0.3.0

- Update to `libp2p-core` `v0.33.0`.

- Update to `libp2p-swarm` `v0.36.0`.

## 0.2.0

- Expose `InboundUpgradeError` and `OutboundUpgradeError`. See [PR, 2586].

- Update to `libp2p-swarm` `v0.35.0`.

[PR 2586]: https://github.com/libp2p/rust-libp2p/pull/2586

## 0.1.0 [2022-02-22]

- Initial release.
