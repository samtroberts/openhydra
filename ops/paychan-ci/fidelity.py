"""What the local chain holds against what mainnet holds (reads only). Prints JSON.

usage: fidelity.py [--require <usdc-authority-pubkey> <agave-version>]

From the Phase 4 rig (tools/paychan-rig/box/fidelity.py), clone mode only. With --require it exits 1
unless the local chain is a faithful clone: the program's ELF byte for byte mainnet's, the SPL Token,
Associated Token and Memo programs mainnet's, mainnet's feature set cloned, the USDC mint ours to
mint, the treasury's USDC account cloned, and the validator the pinned Agave version.
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rpc import account, b58e, call, ids, sha, LOCAL, MAINNET, STATE

I = ids()
PD_HEADER = 45
ACC = os.path.join(STATE, "accounts")


def header(b):
    slot = int.from_bytes(b[4:12], "little")
    auth = b58e(b[13:45]) if b[12] == 1 else None
    elf = b[PD_HEADER:]
    return {"len": len(b), "deploy_slot": slot, "upgrade_authority": auth,
            "sha256_after_header": sha(elf), "sha256_trimmed": sha(elf.rstrip(b"\0"))}


f = {"mode": "clone", "mainnet_rpc": MAINNET, "version": call("getVersion"), "genesis_hash": call("getGenesisHash"),
     "slot_at_start": call("getSlot")}
f["validator_args"] = next((l.strip() for l in open(os.path.join(STATE, "validator.out")) if "starting:" in l), "")
f["clone_feature_set"] = "--clone-feature-set" in f["validator_args"]
prog = account(I["PROGRAM"])
f["program"] = {"owner": prog["owner"], "executable": prog["executable"], "programdata": b58e(prog["bytes"][4:36])}
local_pd = account(I["PROGRAM_DATA"])["bytes"]
mainnet_pd = account(I["PROGRAM_DATA"], MAINNET)["bytes"]
f["programdata"] = {"local": header(local_pd), "mainnet": header(mainnet_pd)}
f["programdata"]["elf_bytes_identical"] = local_pd[PD_HEADER:] == mainnet_pd[PD_HEADER:]
# Clone mode writes the deploy slot as 0 (the program is usable from genesis), so the header differs
# in the slot only; the upgrade authority must be mainnet's.
f["programdata"]["authority_identical"] = header(local_pd)["upgrade_authority"] == header(mainnet_pd)["upgrade_authority"]
dump = os.path.join(ACC, "chnl-mainnet.so")
f["programdata"]["dumped_so_sha256"] = sha(open(dump, "rb").read()) if os.path.exists(dump) else None
spl = {}
for name in ("TOKEN_PROGRAM", "ATA_PROGRAM", "MEMO_PROGRAM"):
    p = I[name]; local_so = os.path.join(ACC, f"local-{p}.so")
    r = subprocess.run(["solana", "program", "dump", p, local_so, "--url", LOCAL], capture_output=True, text=True)
    m = os.path.join(ACC, f"mainnet-{p}.so")
    lh = sha(open(local_so, "rb").read()) if r.returncode == 0 else f"dump failed: {r.stderr.strip()[:120]}"
    mh = sha(open(m, "rb").read()) if os.path.exists(m) else "not dumped"
    spl[name] = {"address": p, "local_sha256": lh, "mainnet_sha256": mh, "same": lh == mh}
f["spl_programs"] = spl
mint = account(I["USDC"])["bytes"]
f["usdc_mint_local"] = {"supply": int.from_bytes(mint[36:44], "little"), "decimals": mint[44],
                        "mint_authority": b58e(mint[4:36]), "freeze_authority": b58e(mint[50:82])}
t = account(I["TREASURY_USDC"])
f["treasury_usdc_local"] = None if t is None else {
    "owner_field": b58e(t["bytes"][32:64]), "mint_field": b58e(t["bytes"][0:32]),
    "amount": int.from_bytes(t["bytes"][64:72], "little"), "lamports": t["lamports"]}
# Rent: the local genesis's rate against mainnet's today (the tests read rent from the chain).
f["rent_exempt_minimum"] = {n: {"local": call("getMinimumBalanceForRentExemption", [n]),
                                "mainnet": call("getMinimumBalanceForRentExemption", [n], MAINNET)} for n in (82, 165, 256)}
print(json.dumps(f, indent=2))

if len(sys.argv) > 1 and sys.argv[1] == "--require":
    authority, version = sys.argv[2], sys.argv[3].lstrip("v")
    checks = {
        "the validator is Agave " + version: f["version"].get("solana-core") == version,
        "the program is executable, owned by the upgradeable loader": prog["executable"] and prog["owner"] == "BPFLoaderUpgradeab1e11111111111111111111111",
        "the program's ELF is mainnet's, byte for byte": f["programdata"]["elf_bytes_identical"],
        "its upgrade authority is mainnet's": f["programdata"]["authority_identical"],
        "SPL Token, Associated Token and Memo are mainnet's": all(v["same"] for v in spl.values()),
        "mainnet's feature set is cloned": f["clone_feature_set"],
        "the USDC mint and freeze authority is this run's key": f["usdc_mint_local"]["mint_authority"] == authority == f["usdc_mint_local"]["freeze_authority"],
        "the treasury's USDC account is cloned (USDC, the treasury's)": t is not None and f["treasury_usdc_local"]["mint_field"] == I["USDC"] and f["treasury_usdc_local"]["owner_field"] == I["TREASURY_OWNER"],
    }
    for k, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} {k}", file=sys.stderr)
    sys.exit(0 if all(checks.values()) else 1)
