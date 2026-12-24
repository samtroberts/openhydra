#!/usr/bin/env python3
"""Run the chain tests against a local validator (chain.sh test runs it with the release's list).

From the Phase 4 rig (tools/paychan-rig/runner/chain_tests.py). One change: with --only, every test
asked for must be in the build, or nothing runs and it exits 2 (a renamed test can't drop out of
the release's check unseen).

usage: chain_tests.py <repo src> <out dir> [--interop <runner>] [--stagger 20] [--only a,b] [--rpc URL]

It builds the agent's lib tests once (`cargo test --locked --no-run`), finds the chain tests by
their ignore text (any `#[ignore = "needs a test Solana node…"]` in agent/src, so tests the
Phase 1–3 builders add with that text are picked up with no change here), and runs each in its own
process, the longest first, `--stagger` seconds apart (the reconcile ties each test's token to it by
time). Each writes <out>/<test>.log; <out>/tests.json has the start, end, exit code and verdict.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("src"); p.add_argument("out")
p.add_argument("--interop", default=""); p.add_argument("--stagger", type=int, default=20)
p.add_argument("--only", default=""); p.add_argument("--rpc", default=os.environ.get("PAYCHAN_CI_RPC", "http://127.0.0.1:18899"))
p.add_argument("--timeout", type=int, default=2700)
p.add_argument("--usdc-authority", default=""); p.add_argument("--upgrade-authority", default="")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
lock_before = md5(os.path.join(a.src, "Cargo.lock"))
env = dict(os.environ, CARGO_INCREMENTAL="0")

# 1. Build once; find the lib test binary.
t0 = time.time()
with open(os.path.join(a.out, "build.log"), "w") as log:
    r = subprocess.run(["cargo", "test", "--locked", "-p", "openhydra-agent", "--lib", "--no-run", "--message-format=json"],
                       cwd=a.src, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
exe = None
for line in r.stdout.splitlines():
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") == "compiler-artifact" and m.get("target", {}).get("name") == "openhydra_agent" and m.get("profile", {}).get("test") and m.get("executable"):
        exe = m["executable"]
if r.returncode or not exe:
    print(f"BUILD FAILED (exit {r.returncode}); see {a.out}/build.log"); sys.exit(2)
print(f"built in {time.time() - t0:.0f} s: {exe}")

# 2. The chain tests, by their ignore text.
found = {}
for root, _, files in os.walk(os.path.join(a.src, "agent", "src")):
    for f in files:
        if not f.endswith(".rs"):
            continue
        text = open(os.path.join(root, f), encoding="utf-8").read()
        for m in re.finditer(r'#\[ignore\s*=\s*"(needs a test Solana node[^"]*)"\]\s*(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)', text):
            mins = re.search(r"about (\d+) minutes", m.group(1))
            found[m.group(2)] = {"reason": m.group(1), "minutes": int(mins.group(1)) if mins else 2}
listed = subprocess.run([exe, "--list", "--ignored", "--format", "terse"], capture_output=True, text=True).stdout
paths = [l.rsplit(": ", 1)[0] for l in listed.splitlines() if l.endswith(": test")]
tests = []
for path in paths:
    name = path.rsplit("::", 1)[-1]
    if name in found and (not a.only or name in a.only.split(",") or path in a.only.split(",")):
        tests.append({"path": path, **found[name]})
tests.sort(key=lambda t: -t["minutes"])
missing = sorted(set(found) - {t["path"].rsplit("::", 1)[-1] for t in tests}) if not a.only else []
print(f"{len(tests)} chain tests:", *[f"  {t['path']} (~{t['minutes']} min)" for t in tests], sep="\n")
if missing:
    print("in the source but not in the binary:", missing)
if a.only:
    asked = [x for x in a.only.split(",") if x]
    have = {t["path"] for t in tests} | {t["path"].rsplit("::", 1)[-1] for t in tests}
    absent = [x for x in asked if x not in have]
    if absent:
        print("NOT FOUND (asked for, but no ignored chain test of that name is in the build):", *absent, sep="\n  ")
        sys.exit(2)

# 3. Run them, staggered, in parallel.
run_env = dict(env, OPENHYDRA_SVM_TEST_RPC=a.rpc, RUST_BACKTRACE="1")
if a.interop:
    run_env["OPENHYDRA_INTEROP_RUN"] = os.path.abspath(a.interop)
# Local-chain keys only (the rig's own USDC mint authority; pin mode's upgrade authority), for tests
# that mint real-mint test USDC or change the program (PHASE4-TEST-PLAN §3.0, §3.12).
if a.usdc_authority:
    run_env["OPENHYDRA_SVM_TEST_USDC_AUTHORITY"] = os.path.abspath(a.usdc_authority)
if a.upgrade_authority:
    run_env["OPENHYDRA_SVM_TEST_UPGRADE_AUTHORITY"] = os.path.abspath(a.upgrade_authority)
procs = []
for i, t in enumerate(tests):
    if i:
        time.sleep(a.stagger)
    safe = t["path"].replace("::", "__")
    t["log"] = f"{safe}.log"
    t["start"] = time.time()
    procs.append((t, subprocess.Popen([exe, "--exact", t["path"], "--ignored", "--nocapture", "--test-threads", "1"],
                                      cwd=os.path.join(a.src, "agent"), env=run_env,
                                      stdout=open(os.path.join(a.out, t["log"]), "w"), stderr=subprocess.STDOUT)))
    print(f"started {t['path']}")
    json.dump([x for x, _ in procs], open(os.path.join(a.out, "tests.json"), "w"), indent=2)
pending = list(procs)
while pending:  # record each test's end when it ends, not when its turn to be waited for comes
    time.sleep(1)
    for t, pr in list(pending):
        rc = pr.poll()
        if rc is None and time.time() - t["start"] < a.timeout:
            continue
        if rc is None:
            pr.kill(); pr.wait(); t["timed_out"] = True
        pending.remove((t, pr))
        t["end"], t["rc"] = time.time(), pr.returncode
        log = open(os.path.join(a.out, t["log"]), encoding="utf-8", errors="replace").read()
        passed = re.search(r"test result: ok\. 1 passed", log) is not None
        t["verdict"] = "PASS" if passed and pr.returncode == 0 else "FAIL"
        # "isn't set: nothing run", or "isn't set (pin mode only): nothing run" (the pin test in clone
        # mode, counted PASS before 24 Dec's run 3).
        t["nothing_run"] = re.search(r"isn't set[^\n]*: nothing run", log) is not None
        if t["nothing_run"]:
            t["verdict"] = "NOT RUN"
        print(f"{t['verdict']:7} {t['path']} in {t['end'] - t['start']:.0f} s")
json.dump([x for x, _ in procs], open(os.path.join(a.out, "tests.json"), "w"), indent=2)
lock_after = md5(os.path.join(a.src, "Cargo.lock"))
open(os.path.join(a.out, "lock.txt"), "w").write(f"Cargo.lock md5 before {lock_before} after {lock_after}\n")
print(f"Cargo.lock md5 {lock_before} -> {lock_after}")
print("CHAIN_TESTS_DONE")
sys.exit(0 if all(t["verdict"] == "PASS" for t, _ in procs) else 1)
