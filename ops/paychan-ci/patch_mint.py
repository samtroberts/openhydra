"""Write a copy of a mainnet SPL mint account with a local key as mint and freeze authority.
usage: patch_mint.py <mainnet-account.json> <new-authority-base58> <out.json>"""
import base64, json, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from rpc import b58d
src, auth, dst = sys.argv[1:4]
acct = json.load(open(src))
data = bytearray(base64.b64decode(acct["account"]["data"][0]))
assert len(data) == 82, len(data)
key = b58d(auth); assert len(key) == 32
data[0:4] = (1).to_bytes(4, "little"); data[4:36] = key      # mint_authority = Some(key)
data[46:50] = (1).to_bytes(4, "little"); data[50:82] = key    # freeze_authority = Some(key)
acct["account"]["data"] = [base64.b64encode(bytes(data)).decode(), "base64"]
json.dump(acct, open(dst, "w"))
print(f"patched {acct['pubkey']}: supply {int.from_bytes(data[36:44], 'little')}, decimals {data[44]}, authorities -> {auth}")
