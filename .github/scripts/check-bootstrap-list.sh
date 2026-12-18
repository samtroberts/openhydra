#!/usr/bin/env bash
# Check a signed bootstrap list before it is published (Phase 3): its signature against the key the source
# pins (with OpenSSL 3, as nodes check it: Ed25519 over the bootstrap-list domain prefix + the list
# bytes), and its sequence against the one published now (nodes only move forward).
#
# usage: check-bootstrap-list.sh LIST_JSON LIST_SOURCE PINNING_SOURCE PUBLISHED
#   PUBLISHED: a file holding the list published now, read straight from the bucket (the workflow does
#   that with its R2 credentials: through the CDN a copy up to 5 minutes old could come back, and a
#   revert merged in that window would publish an older list over a newer one), or the word `none`
#   when the bucket has no such object. `none` fails unless FIRST_PUBLISH=1 (set only by a manual run
#   that says this is the first publish): otherwise a wiped path or a misrouted bucket would let any
#   validly signed list, however old, replace the real one.
# Exit 0 and print "publish" or "unchanged" (already published, byte for byte) as the last line; else
# fail. Runs offline: .github/scripts/test-check-bootstrap-list.sh tests it with local files.
set -euo pipefail
[ $# -eq 4 ] || { echo "usage: $0 LIST_JSON LIST_SOURCE PINNING_SOURCE PUBLISHED_FILE|none" >&2; exit 2; }
LIST=$1; LIST_SRC=$2; PIN_SRC=$3; PUBLISHED=$4
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
python3 -I - "$LIST" "$LIST_SRC" "$PIN_SRC" "$W" <<'PY'
import base64, json, sys
list_path, list_src, pin_src, w = sys.argv[1:5]
env = json.load(open(list_path))
assert set(env) == {"list", "signature", "key"}, sorted(env)
pinned = open(pin_src).read().split('PINNED_INDEX_KEY: &str = "')[1][:64]
assert env["key"].lower() == pinned, "signed by a key this source doesn't pin"
domain = open(list_src).read().split('DOMAIN: &[u8] = b"')[1].split('"')[0].replace("\\0", "\0").encode()
body = base64.b64decode(env["list"], validate=True)
lst = json.loads(body)
assert lst["format"] == 1 and isinstance(lst["sequence"], int), "not a bootstrap list"
assert lst["bootstraps"], "names no bootstrap"
for b in lst["bootstraps"]:
    assert b["peer_id"].startswith("12D3KooW") and b["region"] and b["addrs"], b
    assert all(a.endswith("/p2p/" + b["peer_id"]) for a in b["addrs"]), b
open(f"{w}/msg", "wb").write(domain + body)
open(f"{w}/sig", "wb").write(bytes.fromhex(env["signature"]))
# Ed25519 SubjectPublicKeyInfo (DER): fixed header + the 32-byte key.
open(f"{w}/key.der", "wb").write(bytes.fromhex("302a300506032b6570032100" + pinned))
open(f"{w}/seq", "w").write(str(lst["sequence"]))
print(f"bootstrap list #{lst['sequence']}: {len(lst['bootstraps'])} bootstraps, key {pinned[:12]}…")
PY
openssl pkeyutl -verify -pubin -inkey "$W/key.der" -keyform DER -rawin -in "$W/msg" -sigfile "$W/sig" >/dev/null \
  || { echo "bad signature" >&2; exit 1; }
echo "signature OK"
SEQ=$(cat "$W/seq")
if [ "$PUBLISHED" = none ]; then
  if [ "${FIRST_PUBLISH:-}" = 1 ]; then echo "nothing published yet (first publish)"; echo "publish"; exit 0; fi
  echo "the bucket has no bootstraps/index.json: if this really is the first publish, run the workflow by hand with first_publish" >&2
  exit 1
fi
[ -f "$PUBLISHED" ] || { echo "no published list at $PUBLISHED" >&2; exit 1; }
PUB=$(python3 -I -c 'import base64,json,sys; s=json.loads(base64.b64decode(json.load(open(sys.argv[1]))["list"]))["sequence"]; assert isinstance(s, int); print(s)' "$PUBLISHED") \
  || { echo "couldn't read the published bootstrap list's sequence" >&2; exit 1; }
if [ "$SEQ" -gt "$PUB" ]; then echo "#$SEQ replaces published #$PUB"; echo "publish"
elif cmp -s "$LIST" "$PUBLISHED"; then echo "#$SEQ is already published"; echo "unchanged"
else echo "#$SEQ is not above published #$PUB: nodes would never take it" >&2; exit 1
fi
