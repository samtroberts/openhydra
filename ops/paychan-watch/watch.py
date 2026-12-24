#!/usr/bin/env python3
# Copyright 2026 OpenHydra contributors
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file.
"""N7: watch the payment-channels program and the signed bootstrap list, from outside the app.

Run hourly by .github/workflows/paychan-watch.yml; runs anywhere with Python 3 (OpenSSL 3 for the
list's signature, optional). Read-only, public endpoints only, no secrets.

1. The program (G4). Reads the program account and its programData account from public mainnet RPC
   (finalized) and compares them with the pin in agent/src/paychan/pin.rs (read from the source, so a
   release that moves the pin moves the watch too): the loader owns both, the program names its
   programData, the header's state tag (3), last-deploy slot and upgrade authority, and the code hash
   by solana-verify's rule (SHA-256 of programData[45..], every trailing zero byte removed). Any
   difference fails the run, every run, so GitHub notifies.
2. The signed bootstrap list. Reads https://dl.openhydra.co/bootstraps/index.json. Nothing published
   (404) is said plainly and is not a failure. A published list is checked (signature against the key
   in agent/src/tokenizer_index.rs, when OpenSSL is there) and its expiry read: no expiry, or expired,
   fails every run; 2 days or less left fails once a day (the 09:00 UTC run, and any manual run) and
   warns otherwise; the stop flags are reported. (During the Mainnet Beta the lists are signed with
   `--valid-days 7`, so a reminder from 7 days would fail right after every sign: review L4.)

Exit 0: all well (or only warnings). Exit 1: something to act on; the reasons are printed as GitHub
annotations and in the job summary. Exit 2: bad usage or a source it can't read.

usage: python3 -I ops/paychan-watch/watch.py [--source REPO_ROOT] [--remind-now]
"""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

RPCS = ["https://api.mainnet-beta.solana.com", "https://solana-rpc.publicnode.com"]
LIST_URL = "https://dl.openhydra.co/bootstraps/index.json"
UA = "openhydra-paychan-watch/1"
HEADER_LEN = 45
REMIND_DAYS = 2
REMIND_HOUR_UTC = 9
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

errors, warnings, notes = [], [], []


def b58encode(b: bytes) -> str:
    n = int.from_bytes(b, "big")
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return "1" * (len(b) - len(b.lstrip(b"\0"))) + out


def code_hash(data: bytes) -> str:
    """solana-verify's program hash: programData after the header, trailing zeros removed."""
    return hashlib.sha256(data[HEADER_LEN:].rstrip(b"\0")).hexdigest()


def read_pin(root: str) -> dict:
    """The pin as the release source holds it (agent/src/paychan/pin.rs and svm.rs)."""
    pin_src = open(os.path.join(root, "agent/src/paychan/pin.rs")).read()
    svm_src = open(os.path.join(root, "agent/src/paychan/svm.rs")).read()

    def const(src, name, kind=r'"([^"]+)"'):
        m = re.search(rf"pub const {name}: [^=]+= {kind};", src)
        if not m:
            raise SystemExit(f"watch: {name} not found in the source")
        return m.group(1)

    return {
        "program": const(svm_src, "PROGRAM_ID"),
        "loader": const(pin_src, "UPGRADEABLE_LOADER"),
        "program_data": const(pin_src, "MAINNET_PROGRAM_DATA"),
        "slot": int(const(pin_src, "MAINNET_DEPLOY_SLOT", r"([0-9_]+)").replace("_", "")),
        "authority": const(pin_src, "MAINNET_AUTHORITY"),
        "hash": const(pin_src, "MAINNET_CODE_HASH"),
    }


def http(url: str, body: bytes = None, tries: int = 3):
    """(status, bytes); status 0 when nothing answered."""
    last = (0, b"")
    for i in range(tries):
        req = urllib.request.Request(url, data=body, headers={"User-Agent": UA, **({"Content-Type": "application/json"} if body else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read(16 << 20)
        except urllib.error.HTTPError as e:
            last = (e.code, e.read(1 << 16))
            if e.code == 404:
                return last
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = (0, str(e).encode())
        time.sleep(2 * (i + 1))
    return last


def account(address: str):
    """(owner, data) of a mainnet account, None when there is none. Tries each public RPC in turn."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "getAccountInfo", "params": [address, {"encoding": "base64", "commitment": "finalized"}]}).encode()
    failures = []
    for rpc in RPCS:
        status, text = http(rpc, body)
        if status == 0:
            failures.append(f"{rpc}: no answer ({text.decode(errors='replace')[:160]})")
            continue
        try:
            reply = json.loads(text)
            if "error" in reply:
                raise ValueError(reply["error"].get("message", "an error"))
            v = reply["result"]["value"]
        except (ValueError, KeyError, TypeError) as e:
            failures.append(f"{rpc}: HTTP {status}, {str(e)[:120]}")
            continue
        if v is None:
            return None
        return v["owner"], base64.b64decode(v["data"][0])
    raise RuntimeError("; ".join(failures))


def check_program(pin: dict):
    try:
        prog = account(pin["program"])
        pd = account(pin["program_data"])
    except RuntimeError as e:
        errors.append(f"couldn't read the program from public mainnet RPC ({e}); the check didn't run")
        return
    if prog is None:
        errors.append(f"PROGRAM CHANGED: the program account {pin['program']} is gone")
        return
    owner, data = prog
    if owner != pin["loader"] or len(data) < 36 or data[:4] != (2).to_bytes(4, "little"):
        errors.append(f"PROGRAM CHANGED: {pin['program']} is no longer an upgradeable program (owner {owner}, {len(data)} bytes)")
        return
    if b58encode(data[4:36]) != pin["program_data"]:
        errors.append(f"PROGRAM CHANGED: the program now names programData {b58encode(data[4:36])}, not {pin['program_data']}")
        return
    if pd is None:
        errors.append(f"PROGRAM CHANGED: the programData account {pin['program_data']} is gone")
        return
    owner, data = pd
    if owner != pin["loader"] or len(data) < HEADER_LEN or data[:4] != (3).to_bytes(4, "little"):
        errors.append(f"PROGRAM CHANGED: {pin['program_data']} is no longer programData (owner {owner}, {len(data)} bytes)")
        return
    slot = int.from_bytes(data[4:12], "little")
    authority = b58encode(data[13:45]) if data[12] == 1 else None
    digest = code_hash(data)
    print(f"program: programData {len(data)} bytes, deploy slot {slot:,}, authority {authority}, code hash {digest}")
    if slot != pin["slot"]:
        errors.append(f"PROGRAM CHANGED: the last-deploy slot is {slot:,}, the pin {pin['slot']:,} (the program was upgraded or extended)")
    if authority != pin["authority"]:
        errors.append(f"PROGRAM CHANGED: the upgrade authority is {authority}, the pin {pin['authority']}")
    if digest != pin["hash"]:
        errors.append(f"PROGRAM CHANGED: the code hash is {digest}, the pin {pin['hash']}")
    if slot == pin["slot"] and authority == pin["authority"] and digest == pin["hash"]:
        notes.append(f"program unchanged: slot {slot:,}, authority {authority}, code hash {digest[:16]}…")


def verify_signature(env: dict, root: str):
    """True / False, or None when it can't be checked here (no OpenSSL 3, or no source)."""
    try:
        pinned = open(os.path.join(root, "agent/src/tokenizer_index.rs")).read().split('PINNED_INDEX_KEY: &str = "')[1][:64]
        domain = open(os.path.join(root, "network/src/bootstrap_list.rs")).read().split('DOMAIN: &[u8] = b"')[1].split('"')[0].replace("\\0", "\0").encode()
    except (OSError, IndexError):
        return None
    if env.get("key", "").lower() != pinned:
        return False
    if not shutil.which("openssl"):
        return None
    with tempfile.TemporaryDirectory() as w:
        open(f"{w}/msg", "wb").write(domain + base64.b64decode(env["list"]))
        open(f"{w}/sig", "wb").write(bytes.fromhex(env["signature"]))
        open(f"{w}/key.der", "wb").write(bytes.fromhex("302a300506032b6570032100" + pinned))
        r = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", f"{w}/key.der", "-keyform", "DER", "-rawin", "-in", f"{w}/msg", "-sigfile", f"{w}/sig"], capture_output=True)
        return r.returncode == 0


def check_list(root: str, max_validity_ms: int, remind_now: bool, now_ms: int):
    status, body = http(LIST_URL)
    if status == 404:
        notes.append(f"nothing is published at {LIST_URL} yet: the stop switch isn't live, and a release with the deposit gate refuses new mainnet deposits until a signed list is published")
        return
    if status != 200:
        why = f"HTTP {status}" if status else f"no answer: {body.decode(errors='replace')[:160]}"
        errors.append(f"couldn't read {LIST_URL} ({why}): nodes that can't revalidate it for 24 hours refuse new mainnet deposits")
        return
    try:
        env = json.loads(body)
        lst = json.loads(base64.b64decode(env["list"], validate=True))
        issued = int(lst["issued_ms"])
        seq = int(lst["sequence"])
    except (ValueError, KeyError, TypeError) as e:
        errors.append(f"the published list at {LIST_URL} can't be read ({e})")
        return
    sig = verify_signature(env, root)
    if sig is False:
        errors.append("the published list's signature doesn't verify against the pinned key: nodes ignore it")
    elif sig is None:
        warnings.append("the published list's signature wasn't checked here (no OpenSSL 3 or no source)")
    stop_m, stop_d = bool(lst.get("stop_mainnet_deposits")), bool(lst.get("stop_devnet_deposits"))
    if stop_m or stop_d:
        warnings.append(f"list #{seq} has the stop switch on: new mainnet deposits {'STOPPED' if stop_m else 'allowed'}, new devnet deposits {'STOPPED' if stop_d else 'allowed'}")
    expires = lst.get("expires_ms")
    if not isinstance(expires, int) or isinstance(expires, bool):
        errors.append(f"published list #{seq} has no expiry: every node with the deposit gate refuses new mainnet deposits; re-sign it with `registry bootstraps sign`")
        return
    expiry = min(expires, issued + max_validity_ms)
    days = (expiry - now_ms) / 86_400_000
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(expiry / 1000))
    if days <= 0:
        errors.append(f"published list #{seq} EXPIRED on {when}: nodes refuse new mainnet deposits until a newer list is signed and published")
    elif days <= REMIND_DAYS:
        msg = f"published list #{seq} expires in {days:.1f} days ({when}): re-sign it (`registry bootstraps sign`) and publish it before then"
        (errors if remind_now or days <= 1 else warnings).append(msg)
    else:
        notes.append(f"published list #{seq}: good for deposits for {days:.1f} more days (until {when})")


def main(argv):
    root, remind_now = ".", False
    args = list(argv)
    while args:
        a = args.pop(0)
        if a == "--source" and args:
            root = args.pop(0)
        elif a == "--remind-now":
            remind_now = True
        else:
            print(__doc__.strip().splitlines()[-1], file=sys.stderr)
            return 2
    now = time.time()
    remind_now = remind_now or time.gmtime(now).tm_hour == REMIND_HOUR_UTC or os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    try:
        pin = read_pin(root)
        m = re.search(r"pub const MAX_VALIDITY_MS: u64 = ([0-9_ *]+);", open(os.path.join(root, "network/src/bootstrap_list.rs")).read())
        max_validity = 1
        for f in m.group(1).replace("_", "").split("*"):
            max_validity *= int(f)
    except (OSError, AttributeError) as e:
        print(f"watch: can't read the source under {root}: {e}", file=sys.stderr)
        return 2
    check_program(pin)
    check_list(root, max_validity, remind_now, int(now * 1000))
    gh = os.environ.get("GITHUB_ACTIONS") == "true"
    for kind, items in (("error", errors), ("warning", warnings), ("notice", notes)):
        for i in items:
            print(f"::{kind}::{i}" if gh else f"{kind.upper()}: {i}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("## Payment-channels watch\n\n" + "".join(f"- **{k}:** {i}\n" for k, items in (("Act on this", errors), ("Warning", warnings), ("OK", notes)) for i in items))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
