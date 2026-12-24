#!/usr/bin/env python3
# Copyright 2026 OpenHydra contributors
# Licensed under the Apache License, Version 2.0 (the "License"); see the LICENSE file.
"""Offline test of watch.py: the chain and the download bucket are stood in for; nothing is fetched.

usage: python3 -I ops/paychan-watch/test_watch.py   (from the repository root)
"""
import base64
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
spec = importlib.util.spec_from_file_location("watch", os.path.join(HERE, "watch.py"))
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)

PIN = watch.read_pin(ROOT)
LOADER = PIN["loader"]
B58 = watch.B58


def b58decode(s):
    n = 0
    for c in s:
        n = n * 58 + B58.index(c)
    return n.to_bytes(32, "big")


CODE = bytes((i % 251) | 1 for i in range(3000)) + b"\0" * 15


def program_data(slot=None, authority="pin", tag=3, code=CODE):
    a = PIN["authority"] if authority == "pin" else authority
    head = tag.to_bytes(4, "little") + (PIN["slot"] if slot is None else slot).to_bytes(8, "little")
    head += (b"\1" + b58decode(a)) if a else (b"\0" * 33)
    return head + code


def run(pd, list_reply, remind=False, now_ms=1_800_000_000_000, hash_of=None):
    pin = dict(PIN, hash=watch.code_hash(hash_of if hash_of is not None else program_data()))
    prog = (LOADER, (2).to_bytes(4, "little") + b58decode(PIN["program_data"]))
    watch.account = lambda addr: {PIN["program"]: prog, PIN["program_data"]: (LOADER, pd)}[addr]
    watch.http = lambda url, body=None, tries=3: list_reply
    watch.verify_signature = lambda env, root: True
    watch.errors.clear(), watch.warnings.clear(), watch.notes.clear()
    watch.check_program(pin)
    watch.check_list(ROOT, 30 * 86_400_000, remind, now_ms)
    return list(watch.errors), list(watch.warnings), list(watch.notes)


def published(**fields):
    body = {"format": 1, "sequence": 5, "issued_ms": 1_800_000_000_000, "bootstraps": [], **fields}
    return 200, json.dumps({"list": base64.b64encode(json.dumps(body).encode()).decode(), "signature": "00" * 64, "key": "00" * 32}).encode()


DAY = 86_400_000
fails = 0


def expect(what, cond):
    global fails
    print(("ok   - " if cond else "FAIL - ") + what)
    fails += 0 if cond else 1


none = (404, b"")
e, w, n = run(program_data(), none)
expect("an unchanged program and nothing published: no error, said plainly", not e and any("nothing is published" in x for x in n) and any("unchanged" in x for x in n))
e, _, _ = run(program_data(slot=PIN["slot"] + 1), none)
expect("a new deploy slot fails", any("last-deploy slot" in x for x in e))
e, _, _ = run(program_data(authority="11111111111111111111111111111111"), none)
expect("a new authority fails", any("upgrade authority" in x for x in e))
e, _, _ = run(program_data(authority=None), none)
expect("no authority (made immutable) fails", any("upgrade authority is None" in x for x in e))
e, _, _ = run(program_data(code=CODE[:-20] + b"\1" * 5 + b"\0" * 15), none)
expect("other code bytes fail", any("code hash" in x for x in e))
e, _, _ = run(program_data(code=CODE + b"\0" * 10240), none, hash_of=program_data())
expect("an extension's zeros alone don't change the hash", not any("code hash" in x for x in e))
e, _, _ = run(program_data(tag=2), none)
expect("a programData that isn't one fails", any("no longer programData" in x for x in e))
_, _, _ = run(program_data(), none)
plain = watch.hashlib.sha256(program_data()[45:]).hexdigest()
expect("the stripped hash isn't the plain one", watch.code_hash(program_data()) != plain)

now = 1_800_000_000_000
e, w, n = run(program_data(), published(expires_ms=now + 30 * DAY), now_ms=now)
expect("a list good for 30 days: fine", not e and not w and any("30.0 more days" in x for x in n))
# L4 (review 24 Dec): the beta's lists are signed for 7 days, so the reminder starts 2 days before
# the expiry, not 7 (it would fail right after every sign).
e, w, n = run(program_data(), published(expires_ms=now + 7 * DAY), remind=True, now_ms=now)
expect("a list just signed for 7 days: fine, even at the reminder hour", not e and not w and any("7.0 more days" in x for x in n))
e, w, n = run(program_data(), published(expires_ms=now + 3 * DAY), remind=True, now_ms=now)
expect("3 days left: no reminder yet", not e and not w and any("3.0 more days" in x for x in n))
e, w, _ = run(program_data(), published(expires_ms=now + 2 * DAY), now_ms=now)
expect("2 days left, not the reminder hour: a warning", not e and any("expires in 2.0 days" in x for x in w))
e, _, _ = run(program_data(), published(expires_ms=now + 2 * DAY), remind=True, now_ms=now)
expect("2 days left at the reminder hour: fails", any("expires in 2.0 days" in x for x in e))
e, _, _ = run(program_data(), published(expires_ms=now + DAY // 2), now_ms=now)
expect("under a day left: fails every run", any("expires in 0.5 days" in x for x in e))
e, _, _ = run(program_data(), published(expires_ms=now - 1), now_ms=now)
expect("expired: fails", any("EXPIRED" in x for x in e))
e, _, _ = run(program_data(), published(expires_ms=now + 90 * DAY), now_ms=now + 31 * DAY)
expect("an expiry past 30 days counts as 30", any("EXPIRED" in x for x in e))
e, _, _ = run(program_data(), published(), now_ms=now)
expect("no expiry: fails", any("has no expiry" in x for x in e))
e, w, _ = run(program_data(), published(expires_ms=now + 20 * DAY, stop_mainnet_deposits=True), now_ms=now)
expect("the stop flag: reported, not a failure", not e and any("mainnet deposits STOPPED" in x for x in w))
e, _, _ = run(program_data(), (503, b""), now_ms=now)
expect("the bucket not answering: fails", any("HTTP 503" in x for x in e))

if fails:
    print(f"{fails} failed")
    sys.exit(1)
print("all passed")
