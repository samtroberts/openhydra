#!/usr/bin/env bash
# The payment-channel forced-exit chain tests on a mainnet-clone validator (plan item N8). Run by
# .github/workflows/paychan-chain.yml before each release, and by hand on any Ubuntu x86_64 machine.
#
#   ops/paychan-ci/chain.sh install   Agave (agave.env's pinned release), checked against its SHA-256
#   ops/paychan-ci/chain.sh prepare   this run's keys, and mainnet's accounts (read-only, with retries)
#   ops/paychan-ci/chain.sh start     solana-test-validator cloning mainnet; checks the clone is faithful
#   ops/paychan-ci/chain.sh test      the forced-exit tests (forced-exit-tests.txt), then the reconcile
#   ops/paychan-ci/chain.sh stop      stops this run's validator, by its PID
#   ops/paychan-ci/chain.sh all       all of it, stopping the validator however it ends
#
# The validator is the Phase 4 rig's (tools/paychan-rig/box, clone mode): mainnet's payment-channels
# program and programData, mainnet's SPL Token, Associated Token and Memo bytes, mainnet's feature set,
# USDC's mint with this run's key as mint and freeze authority, and the treasury's USDC account.
# Mainnet is only read (public RPC, no key); nothing is sent to it. The keys are made at `prepare`,
# kept in $PAYCHAN_CI_STATE/keys (mode 600), never printed, and are worth nothing off this local chain.
#
# Environment (all optional):
#   PAYCHAN_CI_STATE    working folder: Agave, keys, accounts, ledger, validator log
#                       (default $RUNNER_TEMP/paychan-ci, else <repo>/target/paychan-ci)
#   PAYCHAN_CI_OUT      the test run's output (default $PAYCHAN_CI_STATE/run)
#   PAYCHAN_CI_CACHE    where the Agave download is kept (default ~/.cache/paychan-ci)
#   PAYCHAN_CI_TARBALL  an Agave tarball already downloaded (checked like a download)
#   MAINNET_RPC         the mainnet RPC to clone from (default Solana's public endpoint)
#   PAYCHAN_CI_RPC_PORT 18899 (and the next port, the websocket)  PAYCHAN_CI_FAUCET_PORT 19900
#   PAYCHAN_CI_GOSSIP_PORT 18000   PAYCHAN_CI_DYNAMIC_PORTS 18001-18800
#   PAYCHAN_CI_TESTS    a comma list instead of forced-exit-tests.txt
#   PAYCHAN_CI_STAGGER  seconds between test starts (20)   PAYCHAN_CI_TEST_TIMEOUT per test (2400 s)
# Needs: bash, curl, python3, sha256sum, tar with bzip2, cargo (for `test`), gh (for `install`
# without PAYCHAN_CI_TARBALL; authenticated, GH_TOKEN in CI).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
. "$HERE/agave.env"
. "$HERE/ids.sh"
ST=${PAYCHAN_CI_STATE:-${RUNNER_TEMP:-$REPO/target}/paychan-ci}
OUT=${PAYCHAN_CI_OUT:-$ST/run}
CACHE=${PAYCHAN_CI_CACHE:-$HOME/.cache/paychan-ci}
export MAINNET_RPC=${MAINNET_RPC:-https://api.mainnet-beta.solana.com}
RPC_PORT=${PAYCHAN_CI_RPC_PORT:-18899}
FAUCET_PORT=${PAYCHAN_CI_FAUCET_PORT:-19900}
GOSSIP_PORT=${PAYCHAN_CI_GOSSIP_PORT:-18000}
DYN_PORTS=${PAYCHAN_CI_DYNAMIC_PORTS:-18001-18800}
STAGGER=${PAYCHAN_CI_STAGGER:-20}
TEST_TIMEOUT=${PAYCHAN_CI_TEST_TIMEOUT:-2400}
export PAYCHAN_CI_STATE=$ST PAYCHAN_CI_RPC=http://127.0.0.1:$RPC_PORT
BIN=$ST/agave/solana-release/bin
ACC=$ST/accounts
CLI=(-C "$ST/cli.yml") # the CLI's own config file: ~/.config/solana is never read or written
export PATH=$BIN:$PATH

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { echo "::error::$*" >&2; exit 1; }

# retry <tries> <command...>: again after 5, 10, 20, 40, 60, 60 … seconds (the public RPC limits by IP).
retry() {
  local n=$1 i=1 wait=5 what; shift
  what=$(echo "$*" | cut -c1-160)
  until "$@"; do
    [ "$i" -ge "$n" ] && { echo "failed $n times: $what" >&2; return 1; }
    echo "try $i of $n failed: $what; again in ${wait} s" >&2
    sleep "$wait"; i=$((i + 1)); wait=$((wait * 2 > 60 ? 60 : wait * 2))
  done
}

healthy() {
  curl -s -m 3 -X POST -H 'content-type: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"getHealth"}' \
    "$PAYCHAN_CI_RPC" 2>/dev/null | grep -q '"ok"'
}

cmd_install() {
  mkdir -p "$CACHE" "$ST"
  local tb=${PAYCHAN_CI_TARBALL:-$CACHE/$AGAVE_ASSET}
  if [ -z "${PAYCHAN_CI_TARBALL:-}" ] && ! { [ -s "$tb" ] && echo "$AGAVE_SHA256  $tb" | sha256sum -c --status; }; then
    command -v gh >/dev/null || die "gh is needed to download Agave (or set PAYCHAN_CI_TARBALL)"
    rm -f "$tb"
    log "downloading $AGAVE_ASSET of $AGAVE_REPO $AGAVE_VERSION"
    retry 4 gh release download "$AGAVE_VERSION" -R "$AGAVE_REPO" -p "$AGAVE_ASSET" -D "$CACHE" --clobber
  fi
  echo "$AGAVE_SHA256  $tb" | sha256sum -c - || die "$tb is not the pinned Agave $AGAVE_VERSION (agave.env's SHA-256)"
  rm -rf "$ST/agave"; mkdir -p "$ST/agave"
  tar -xjf "$tb" -C "$ST/agave"
  local v; v=$("$BIN/solana-test-validator" --version)
  case "$v" in "solana-test-validator ${AGAVE_VERSION#v} "*) log "installed: $v";; *) die "unexpected version: $v";; esac
}

cmd_prepare() {
  [ -x "$BIN/solana-test-validator" ] || die "run install first"
  mkdir -p "$ST/keys" "$ACC"; chmod 700 "$ST/keys"
  # This run's keys: the CLI's fee payer and the local USDC mint authority. New on every run.
  (umask 077
   solana-keygen new --no-bip39-passphrase --silent --force -o "$ST/keys/id.json" >/dev/null
   solana-keygen new --no-bip39-passphrase --silent --force -o "$ST/keys/usdc-authority.json" >/dev/null)
  # Every call names its --url (the ports can change after prepare); the config's own URL is the local
  # chain's, so a call that forgot one never goes to mainnet.
  solana config set "${CLI[@]}" --keypair "$ST/keys/id.json" --url "$PAYCHAN_CI_RPC" >/dev/null
  log "mainnet reads from $MAINNET_RPC"
  # USDC's mint as mainnet has it, then the same account with this run's key as mint + freeze authority.
  retry 6 solana "${CLI[@]}" account "$USDC" --url "$MAINNET_RPC" --output json --output-file "$ACC/usdc-mainnet.json" >/dev/null
  python3 -I "$HERE/patch_mint.py" "$ACC/usdc-mainnet.json" "$(solana-keygen pubkey "$ST/keys/usdc-authority.json")" "$ACC/usdc-mint.json"
  retry 6 solana "${CLI[@]}" account "$TREASURY_USDC" --url "$MAINNET_RPC" --output json --output-file "$ACC/treasury-usdc-mainnet.json" >/dev/null
  # The program's ELF (for the fidelity report) and the SPL programs it calls, as mainnet has them
  # (the validator's built-ins can differ).
  retry 6 solana "${CLI[@]}" program dump "$PROGRAM" "$ACC/chnl-mainnet.so" --url "$MAINNET_RPC" >/dev/null
  for p in "$TOKEN_PROGRAM" "$ATA_PROGRAM" "$MEMO_PROGRAM"; do
    retry 6 solana "${CLI[@]}" program dump "$p" "$ACC/mainnet-$p.so" --url "$MAINNET_RPC" >/dev/null
  done
  ls -l "$ACC" | sed 's/^/  /'
}

port_busy() { ss -Htlnu 2>/dev/null | awk '{print $5}' | grep -Eq "[:.]$1\$"; }

cmd_start() {
  [ -s "$ACC/usdc-mint.json" ] || die "run prepare first"
  local p
  for p in "$RPC_PORT" $((RPC_PORT + 1)) "$FAUCET_PORT" "$GOSSIP_PORT"; do
    port_busy "$p" && die "port $p is in use (another validator?); set PAYCHAN_CI_*_PORT"
  done
  [ -f "$ST/validator.pid" ] && kill -0 "$(cat "$ST/validator.pid")" 2>/dev/null && die "this run's validator is already running"
  # As many open files as allowed (the validator asks for 1,000,000 and warns when it gets less).
  ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
  local args=(--ledger "$ST/ledger" --reset --quiet --bind-address 127.0.0.1
              --rpc-port "$RPC_PORT" --faucet-port "$FAUCET_PORT" --gossip-port "$GOSSIP_PORT" --dynamic-port-range "$DYN_PORTS"
              --url "$MAINNET_RPC" --limit-ledger-size 5000000
              --account "$USDC" "$ACC/usdc-mint.json" --account "$TREASURY_USDC" "$ACC/treasury-usdc-mainnet.json"
              --clone-upgradeable-program "$PROGRAM" --clone-feature-set)
  for p in "$TOKEN_PROGRAM" "$ATA_PROGRAM" "$MEMO_PROGRAM"; do args+=(--bpf-program "$p" "$ACC/mainnet-$p.so"); done
  # The validator itself reads mainnet at start (the program, its programData, the feature set) and
  # stops if a read fails, so a failed start is tried again with a fresh ledger.
  local try pid ok=0 wait=15 t0=$SECONDS
  for try in 1 2 3 4 5; do
    rm -rf "$ST/ledger"
    echo "$(date -u +%FT%TZ) starting: solana-test-validator ${args[*]}" >> "$ST/validator.out"
    nohup "$BIN/solana-test-validator" "${args[@]}" >> "$ST/validator.out" 2>&1 < /dev/null &
    pid=$!; echo "$pid" > "$ST/validator.pid"
    for _ in $(seq 1 120); do
      healthy && { ok=1; break; }
      kill -0 "$pid" 2>/dev/null || break
      sleep 2
    done
    if [ $ok = 1 ]; then break; fi
    echo "start $try of 5 failed; the validator's last lines:" >&2
    tail -15 "$ST/validator.out" | sed 's/^/  /' >&2
    cmd_stop >/dev/null
    if [ "$try" -lt 5 ]; then echo "again in $wait s" >&2; sleep "$wait"; wait=$((wait * 2)); fi
  done
  [ $ok = 1 ] || die "the validator didn't start (see $ST/validator.out)"
  log "validator $pid answers on $PAYCHAN_CI_RPC after $((SECONDS - t0)) s"
  sleep 3
  retry 5 solana "${CLI[@]}" airdrop 1000 "$(solana-keygen pubkey "$ST/keys/usdc-authority.json")" --url "$PAYCHAN_CI_RPC" >/dev/null
  retry 5 solana "${CLI[@]}" airdrop 1000 "$(solana-keygen pubkey "$ST/keys/id.json")" --url "$PAYCHAN_CI_RPC" >/dev/null
  # Is it a faithful clone? facts.json holds the details (pubkeys and hashes only).
  python3 -I "$HERE/fidelity.py" --require "$(solana-keygen pubkey "$ST/keys/usdc-authority.json")" "$AGAVE_VERSION" > "$ST/facts.json" \
    || die "the local chain isn't a faithful mainnet clone (see the FAIL lines above and $ST/facts.json)"
  python3 -I - "$ST/facts.json" <<'PY'
import json, sys
f = json.load(open(sys.argv[1])); pd = f["programdata"]
print(f"  Agave {f['version'].get('solana-core')} (feature set {f['version'].get('feature-set')}), genesis {f['genesis_hash']}")
print(f"  program ELF sha256 (trailing zeros trimmed) {pd['local']['sha256_trimmed']}; mainnet's last deploy slot {pd['mainnet']['deploy_slot']}")
print(f"  local USDC supply {f['usdc_mint_local']['supply']}; treasury USDC {f['treasury_usdc_local']['amount']}")
PY
}

cmd_test() {
  healthy || die "no validator answers on $PAYCHAN_CI_RPC: run start first"
  command -v cargo >/dev/null || die "cargo is needed"
  mkdir -p "$OUT"
  local list
  list=${PAYCHAN_CI_TESTS:-$(grep -v -E '^\s*(#|$)' "$HERE/forced-exit-tests.txt" | paste -sd, -)}
  [ -n "$list" ] || die "no tests listed"
  python3 -I "$HERE/reconcile.py" snapshot "$OUT/start.json" > /dev/null
  cp "$ST/facts.json" "$OUT/" 2>/dev/null || true
  log "chain tests: $list"
  set +e
  python3 -I -u "$HERE/chain_tests.py" "$REPO" "$OUT" --only "$list" --stagger "$STAGGER" --timeout "$TEST_TIMEOUT" \
    --rpc "$PAYCHAN_CI_RPC" --usdc-authority "$ST/keys/usdc-authority.json" 2>&1 | tee "$OUT/runner.out"
  local trc=${PIPESTATUS[0]} rrc=1
  if [ -f "$OUT/tests.json" ]; then
    log "reconcile"
    python3 -I "$HERE/reconcile.py" check "$OUT/start.json" "$OUT/tests.json" "$OUT" --all 2>&1 | tee "$OUT/reconcile.out"
    rrc=${PIPESTATUS[0]}
  fi
  set -e
  # Nothing written for upload may hold a key file's contents.
  local k leaked=0
  for k in "$ST"/keys/*.json; do
    if grep -rlF -- "$(cat "$k")" "$OUT" >/dev/null 2>&1; then
      grep -rlF -- "$(cat "$k")" "$OUT" | xargs rm -f; leaked=1
    fi
  done
  [ $leaked = 0 ] || die "a key's contents were in the output; those files are deleted"
  {
    echo "chain tests exit $trc, reconcile exit $rrc"
    [ -f "$OUT/tests.json" ] && python3 -I - "$OUT/tests.json" <<'PY'
import json, sys
for t in json.load(open(sys.argv[1])):
    print(f"  {t.get('verdict', '?'):7} {t['path']}  {t.get('end', t['start']) - t['start']:.0f} s")
PY
    grep -E '^  (PASS|FAIL) ' "$OUT/reconcile.out" 2>/dev/null || echo "  no reconcile"
  } > "$OUT/SUMMARY.txt"
  cat "$OUT/SUMMARY.txt"
  [ "$trc" = 0 ] || die "a forced-exit chain test failed or didn't run (logs in $OUT)"
  [ "$rrc" = 0 ] || die "the reconcile failed ($OUT/reconcile.txt)"
  log "all forced-exit tests passed; the reconcile is clean"
}

cmd_stop() {
  local f=$ST/validator.pid pid
  [ -f "$f" ] || { echo "no validator of this run to stop"; return 0; }
  pid=$(cat "$f")
  # Only our own: the PID must still be a solana-test-validator (a PID can be reused).
  if kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q solana-test-validator; then
    kill "$pid"
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
    echo "validator $pid stopped"
  fi
  rm -f "$f"
}

case "${1:-}" in
  install) cmd_install;;
  prepare) cmd_prepare;;
  start) cmd_start;;
  test) cmd_test;;
  stop) cmd_stop;;
  all) cmd_install; cmd_prepare; trap cmd_stop EXIT; cmd_start; cmd_test;;
  *) sed -n '2,10p' "$0"; exit 2;;
esac
