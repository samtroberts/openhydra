"""Tiny JSON-RPC + base58 helpers for the chain-test scripts (standard library only).

From the Phase 4 rig (tools/paychan-rig/box/rpc.py), with the local RPC and the state folder taken
from the environment (chain.sh sets them), and retries with backoff on transport errors and HTTP
429/5xx, for the public mainnet endpoint. A JSON-RPC error is never retried: it is an answer.
"""
import base64, hashlib, json, os, time, urllib.error, urllib.request

LOCAL = os.environ.get("PAYCHAN_CI_RPC", "http://127.0.0.1:18899")
STATE = os.environ.get("PAYCHAN_CI_STATE", "")
HERE = os.path.dirname(os.path.abspath(__file__))
MAINNET = os.environ.get("MAINNET_RPC", "https://api.mainnet-beta.solana.com")
A = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def ids():
    out = {}
    for line in open(os.path.join(HERE, "ids.sh")):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def b58d(s):
    n = 0
    for c in s:
        n = n * 58 + A.index(c)
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return b"\0" * (len(s) - len(s.lstrip("1"))) + raw


def b58e(b):
    n = int.from_bytes(b, "big"); out = ""
    while n:
        n, r = divmod(n, 58); out = A[r] + out
    return "1" * (len(b) - len(b.lstrip(b"\0"))) + out


def call(method, params=None, url=LOCAL, timeout=30, tries=6):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for i in range(tries):
        req = urllib.request.Request(url, body, {"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or i == tries - 1:
                raise
            wait = min(60, 5 * 2 ** i)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if i == tries - 1:
                raise
            wait = min(60, 5 * 2 ** i)
        print(f"rpc {method} at {url}: try {i + 1} of {tries} failed, again in {wait} s", flush=True)
        time.sleep(wait)
    if "error" in out:
        raise RuntimeError(f"{method}: {out['error']}")
    return out["result"]


def account(addr, url=LOCAL, commitment="confirmed"):
    v = call("getAccountInfo", [addr, {"encoding": "base64", "commitment": commitment}], url)["value"]
    if v is None:
        return None
    v["bytes"] = base64.b64decode(v["data"][0])
    return v


def sha(b):
    return hashlib.sha256(b).hexdigest()
