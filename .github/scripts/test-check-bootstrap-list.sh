#!/usr/bin/env bash
# Offline test of check-bootstrap-list.sh: lists signed here with a throwaway key (OpenSSL 3), a
# pinning source naming that key, and the "published" list as a local file or `none`. No network, no
# secrets. usage: .github/scripts/test-check-bootstrap-list.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CHECK="$HERE/check-bootstrap-list.sh"
LIST_SRC="$ROOT/network/src/bootstrap_list.rs"
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT

keypin() { # $1: key file → the raw public key, hex
  openssl pkey -in "$1" -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n'
}
openssl genpkey -algorithm ed25519 -out "$W/key.pem" 2>/dev/null
openssl genpkey -algorithm ed25519 -out "$W/other.pem" 2>/dev/null
printf 'pub const PINNED_INDEX_KEY: &str = "%s";\n' "$(keypin "$W/key.pem")" > "$W/pin.rs"

NOW=$(python3 -I -c 'import time; print(int(time.time() * 1000))')
DAY=86400000
# The deposit fields nodes read since 23 Dec: issued now, an expiry 30 days on, no stop.
FRESH="\"issued_ms\":$NOW,\"stop_mainnet_deposits\":false,\"stop_devnet_deposits\":false,\"expires_ms\":$((NOW + 30 * DAY))"
sign() { # $1: sequence, $2: key file, $3: out, [$4: region], [$5: the issued_ms and deposit fields, JSON] → a signed list in the published form
  local pid=12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb
  printf '{"format":1,"sequence":%s,%s,"bootstraps":[{"peer_id":"%s","addrs":["/ip4/45.79.190.172/tcp/4001/p2p/%s"],"region":"%s","label":""}]}' \
    "$1" "${5:-$FRESH}" "$pid" "$pid" "${4:-us}" > "$W/body"
  printf 'openhydra/bootstrap-list/v1\0' | cat - "$W/body" > "$W/msg"
  openssl pkeyutl -sign -inkey "$2" -rawin -in "$W/msg" -out "$W/sig"
  python3 -I -c 'import base64,json,sys; print(json.dumps({"list": base64.b64encode(open(sys.argv[1],"rb").read()).decode(), "signature": open(sys.argv[2],"rb").read().hex(), "key": sys.argv[3]}, indent=2))' \
    "$W/body" "$W/sig" "$(keypin "$2")" > "$3"
}
sign 2 "$W/key.pem" "$W/two.json"
sign 3 "$W/key.pem" "$W/three.json"
sign 3 "$W/key.pem" "$W/three-eu.json" eu
sign 9 "$W/other.pem" "$W/theirs.json"
# The deposit fields.
sign 4 "$W/key.pem" "$W/stopped.json" us "\"issued_ms\":$NOW,\"stop_mainnet_deposits\":true,\"expires_ms\":$((NOW + 30 * DAY))"
sign 4 "$W/key.pem" "$W/no-expiry.json" us "\"issued_ms\":$NOW"
sign 4 "$W/key.pem" "$W/expired.json" us "\"issued_ms\":$((NOW - 31 * DAY)),\"expires_ms\":$((NOW - DAY))"
sign 4 "$W/key.pem" "$W/too-long.json" us "\"issued_ms\":$NOW,\"expires_ms\":$((NOW + 30 * DAY + 1))"
sign 4 "$W/key.pem" "$W/backwards.json" us "\"issued_ms\":$NOW,\"expires_ms\":$NOW"
sign 4 "$W/key.pem" "$W/future.json" us "\"issued_ms\":$((NOW + 2 * 3600000)),\"expires_ms\":$((NOW + 3 * DAY))"
sign 4 "$W/key.pem" "$W/flag-word.json" us "\"issued_ms\":$NOW,\"stop_mainnet_deposits\":\"yes\",\"expires_ms\":$((NOW + DAY))"
sign 4 "$W/key.pem" "$W/short.json" us "\"issued_ms\":$NOW,\"expires_ms\":$((NOW + 3 * DAY))"
# One changed byte in the signed list (its region), the signature kept.
python3 -I -c 'import base64,json,sys; e=json.load(open(sys.argv[1])); b=base64.b64decode(e["list"]).replace(b"\"us\"", b"\"eu\""); e["list"]=base64.b64encode(b).decode(); print(json.dumps(e))' \
  "$W/three.json" > "$W/tampered.json"

fails=0
expect() { # $1: pass|fail, $2: last line wanted (pass), $3: what; rest: check's args (env via FIRST_PUBLISH)
  local want=$1 line=$2 what=$3; shift 3
  local out rc=0
  out=$("$CHECK" "$@" 2>&1) || rc=$?
  local last; last=$(printf '%s\n' "$out" | tail -1)
  if { [ "$want" = pass ] && [ $rc -eq 0 ] && [ "$last" = "$line" ]; } || { [ "$want" = fail ] && [ $rc -ne 0 ]; }; then
    echo "ok   - $what ($want: $last)"
  else
    echo "FAIL - $what: wanted $want${line:+ $line}, got exit $rc:"; printf '       %s\n' "$out"; fails=$((fails + 1))
  fi
}
expect pass publish   "a newer list than the published one"        "$W/three.json" "$LIST_SRC" "$W/pin.rs" "$W/two.json"
expect pass unchanged "the published list itself, byte for byte"  "$W/three.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "the same sequence, other bytes"             "$W/three-eu.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "an older sequence than the published one"   "$W/two.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "a tampered list"                            "$W/tampered.json" "$LIST_SRC" "$W/pin.rs" "$W/two.json"
expect fail ""        "a list signed by another key"               "$W/theirs.json" "$LIST_SRC" "$W/pin.rs" "$W/two.json"
expect fail ""        "nothing published, no first-publish flag"   "$W/three.json" "$LIST_SRC" "$W/pin.rs" none
FIRST_PUBLISH=0 expect fail "" "nothing published, first_publish false" "$W/three.json" "$LIST_SRC" "$W/pin.rs" none
FIRST_PUBLISH=1 expect pass publish "nothing published, first publish" "$W/three.json" "$LIST_SRC" "$W/pin.rs" none
FIRST_PUBLISH=1 expect fail "" "first publish of a tampered list"  "$W/tampered.json" "$LIST_SRC" "$W/pin.rs" none
expect fail ""        "a published path that doesn't exist"        "$W/three.json" "$LIST_SRC" "$W/pin.rs" "$W/missing.json"
expect fail ""        "no published argument at all"               "$W/three.json" "$LIST_SRC" "$W/pin.rs"
expect pass publish   "the stop flag set (published as is)"        "$W/stopped.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect pass publish   "an expiry 3 days out (a warning only)"      "$W/short.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "a list with no expiry"                      "$W/no-expiry.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "a list already expired"                     "$W/expired.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "an expiry more than 30 days after issue"    "$W/too-long.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "an expiry not after issue"                  "$W/backwards.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "issued in the future"                       "$W/future.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
expect fail ""        "a stop flag that isn't true or false"       "$W/flag-word.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json"
out=$("$CHECK" "$W/stopped.json" "$LIST_SRC" "$W/pin.rs" "$W/three.json" 2>&1)
if printf '%s' "$out" | grep -q "new mainnet deposits STOPPED, new devnet deposits allowed"; then echo "ok   - the log says the deposits are stopped"
else echo "FAIL - the log doesn't say the deposits are stopped:"; printf '       %s\n' "$out"; fails=$((fails + 1)); fi
if [ $fails -ne 0 ]; then echo "$fails failed"; exit 1; fi
echo "all passed"
