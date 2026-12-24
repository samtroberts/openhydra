"""Reconcile every balance the tests touched, from the validator's own ledger.

From the Phase 4 rig (tools/paychan-rig/box/reconcile.py); the local RPC comes from the environment
(PAYCHAN_CI_RPC, set by chain.sh), and `--all` makes every verdict gate the exit code.

usage:
  reconcile.py snapshot <start.json>                             before the tests
  reconcile.py check <start.json> <tests.json> <outdir> [--all]  after them

`check` reads every block from the snapshot's slot to now and, for every non-vote transaction:
  - lamports: sum(post) - sum(pre) == -fee, exactly;
  - tokens: per mint, sum(post) - sum(pre) is a mint (+) or burn (-), which is recorded.
Then, for every account any of them touched (except the validator's own identity and vote
accounts, which earn fees outside transactions):
  - its lamports now == its balance after the last transaction that touched it;
  - a token account's amount now == its amount after that transaction (or it is closed);
  - each mint's supply now == its supply at the start + what the transactions minted;
  - each mint's holders, summed, == its supply (every holder of a test's own token is seen);
  - the program's treasury USDC account is unchanged (no protocol fee);
  - what every channel account and its token account still holds.
Mints are tied to tests by time: a test makes its own token first thing, so its mint's creation
falls after that test's start and before the next one's (the runner staggers them).
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from rpc import account, b58e, call, ids as read_ids

ids = read_ids()
VOTE = "Vote111111111111111111111111111111111111111"
TOKEN = ids["TOKEN_PROGRAM"]
STATUS = {0: "Open", 1: "Sealed", 2: "Closing", 3: "Distributed"}


def known():
    return {"usdc_supply": int(call("getTokenSupply", [ids["USDC"]])["value"]["amount"]),
            "treasury_usdc": int(call("getTokenAccountBalance", [ids["TREASURY_USDC"]])["value"]["amount"]),
            "treasury_usdc_lamports": account(ids["TREASURY_USDC"])["lamports"]}


def snapshot(path):
    snap = {"slot": call("getSlot", [{"commitment": "confirmed"}]), "time": time.time(), **known()}
    json.dump(snap, open(path, "w"), indent=2)
    print(json.dumps(snap))


def block(slot):
    for attempt in range(5):
        try:
            return slot, call("getBlock", [slot, {"encoding": "json", "maxSupportedTransactionVersion": 0,
                                                  "transactionDetails": "full", "rewards": False, "commitment": "confirmed"}])
        except RuntimeError as e:
            if "skipped" in str(e).lower():
                return slot, None
            time.sleep(0.5)
    raise RuntimeError(f"block {slot} could not be read")


def multiple(addrs):
    out = {}
    for i in range(0, len(addrs), 100):
        chunk = addrs[i:i + 100]
        vals = call("getMultipleAccounts", [chunk, {"encoding": "base64", "commitment": "confirmed"}])["value"]
        for a, v in zip(chunk, vals):
            out[a] = v
    return out


def check(start_path, tests_path, outdir, gate_all=False):
    start = json.load(open(start_path))
    tests = sorted(json.load(open(tests_path)), key=lambda t: t["start"]) if os.path.exists(tests_path) else []
    end_slot = call("getSlot", [{"commitment": "confirmed"}])
    time.sleep(1)
    slots = call("getBlocks", [start["slot"] + 1, end_slot, {"commitment": "confirmed"}])
    with ThreadPoolExecutor(16) as pool:
        blocks = sorted((b for b in pool.map(block, slots) if b[1]), key=lambda b: b[0])
    identity = call("getIdentity")["identity"]
    votes = call("getVoteAccounts")
    excluded = {identity} | {v["votePubkey"] for v in votes["current"] + votes["delinquent"]}

    lamports = {}   # addr -> {"first": pre, "last": post, "txs": n}
    tokens = {}     # token account -> {"mint", "owner", "first", "last", "closed"}
    minted = {}     # mint -> net minted in the window
    created = {}    # account -> (slot, blockTime) of the tx where it first appeared with 0 lamports
    bad_tx, n_tx, n_failed, fees = [], 0, 0, 0
    tx_mints = []   # (fee, mints touched, failed)
    for slot, b in blocks:
        for t in b["transactions"]:
            m, meta = t["transaction"]["message"], t["meta"]
            keys = m["accountKeys"] + meta.get("loadedAddresses", {}).get("writable", []) + meta.get("loadedAddresses", {}).get("readonly", [])
            programs = {keys[ix["programIdIndex"]] for ix in m["instructions"]}
            if programs == {VOTE}:
                continue
            n_tx += 1; fees += meta["fee"]; n_failed += meta["err"] is not None
            sig = t["transaction"]["signatures"][0]
            pre, post = meta["preBalances"], meta["postBalances"]
            if sum(post) - sum(pre) != -meta["fee"]:
                bad_tx.append({"sig": sig, "slot": slot, "delta": sum(post) - sum(pre), "fee": meta["fee"]})
            for i, k in enumerate(keys):
                if k in excluded:
                    continue
                e = lamports.setdefault(k, {"first": pre[i], "last": pre[i], "txs": 0})
                if pre[i] != e["last"]:
                    bad_tx.append({"sig": sig, "slot": slot, "account": k, "pre": pre[i], "expected_pre": e["last"],
                                   "why": "the balance changed between transactions"})
                e["last"] = post[i]; e["txs"] += 1
                if pre[i] == 0 and post[i] > 0 and k not in created:
                    created[k] = (slot, b.get("blockTime"))
            tpre = {x["accountIndex"]: x for x in meta.get("preTokenBalances") or []}
            tpost = {x["accountIndex"]: x for x in meta.get("postTokenBalances") or []}
            per_mint = {}
            for i in set(tpre) | set(tpost):
                x = tpost.get(i) or tpre.get(i)
                mint, owner = x["mint"], x.get("owner")
                a, z = int(tpre[i]["uiTokenAmount"]["amount"]) if i in tpre else 0, int(tpost[i]["uiTokenAmount"]["amount"]) if i in tpost else 0
                per_mint[mint] = per_mint.get(mint, 0) + z - a
                e = tokens.setdefault(keys[i], {"mint": mint, "owner": owner, "first": a, "last": a, "closed": False})
                e["last"], e["closed"] = z, i in tpre and i not in tpost
            for mint, d in per_mint.items():
                if d:
                    minted[mint] = minted.get(mint, 0) + d
            tx_mints.append((meta["fee"], set(per_mint), meta["err"] is not None))

    # Final state against the ledger.
    now = multiple(sorted(lamports))
    bad_acct = []
    for k, e in lamports.items():
        v = now[k]
        have = v["lamports"] if v else 0
        if have != e["last"]:
            bad_acct.append({"account": k, "ledger": e["last"], "now": have})
    bad_tok = []
    for k, e in tokens.items():
        v = now.get(k)
        if v is None or v["owner"] != TOKEN:
            if not e["closed"] and e["last"] != 0:
                bad_tok.append({"account": k, "ledger": e["last"], "now": "closed"})
            continue
        import base64
        amount = int.from_bytes(base64.b64decode(v["data"][0])[64:72], "little")
        if amount != e["last"]:
            bad_tok.append({"account": k, "ledger": e["last"], "now": amount})

    # Mints: supply, holders, and which test each belongs to.
    def test_of(when):
        name = None
        for t in tests:
            if when is not None and t["start"] <= when + 2:
                name = t.get("path", t.get("name"))
        return name
    mints = {}
    for mint in sorted(set(e["mint"] for e in tokens.values()) | set(minted)):
        supply = int(call("getTokenSupply", [mint])["value"]["amount"])
        made = created.get(mint)
        before = start["usdc_supply"] if mint == ids["USDC"] else (0 if made else None)
        holders = {k: e["last"] for k, e in tokens.items() if e["mint"] == mint and not e["closed"]}
        mints[mint] = {"test": "local USDC" if mint == ids["USDC"] else test_of(made[1] if made else None),
                       "supply_start": before, "supply_now": supply, "minted_in_window": minted.get(mint, 0),
                       "supply_ok": before is not None and supply - before == minted.get(mint, 0),
                       "holders_sum": sum(holders.values()),
                       "holders_ok": mint == ids["USDC"] or sum(holders.values()) == supply,
                       "fees_lamports": sum(f for f, ms, _ in tx_mints if mint in ms),
                       "txs": sum(1 for _, ms, _ in tx_mints if mint in ms),
                       "holders": {k: {"owner": tokens[k]["owner"], "amount": v} for k, v in holders.items()}}

    # Channels and what they still hold.
    chans = []
    for a in call("getProgramAccounts", [ids["PROGRAM"], {"encoding": "base64", "commitment": "confirmed", "filters": [{"dataSize": 256}]}]):
        import base64
        d = base64.b64decode(a["account"]["data"][0])
        if d[0] != 1:
            continue
        u = lambda at: int.from_bytes(d[at:at + 8], "little")
        esc = call("getTokenAccountsByOwner", [a["pubkey"], {"programId": TOKEN}, {"encoding": "jsonParsed"}])["value"]
        held = sum(int(x["account"]["data"]["parsed"]["info"]["tokenAmount"]["amount"]) for x in esc)
        mint = b58e(d[184:216])
        chans.append({"channel": a["pubkey"], "status": STATUS.get(d[3], d[3]), "deposit": u(12), "settled": u(20),
                      "paid_out": u(28), "mint": mint, "test": mints.get(mint, {}).get("test"),
                      "escrow_held": held, "rent_lamports": a["account"]["lamports"], "rent_payer": b58e(d[216:248])})
    end = known()
    treasury_ok = (end["treasury_usdc"], end["treasury_usdc_lamports"]) == (start["treasury_usdc"], start["treasury_usdc_lamports"])
    usdc_in_channels = sum(c["escrow_held"] for c in chans if c["mint"] == ids["USDC"])
    tokens_in_channels = sum(c["escrow_held"] for c in chans)
    verdict = {
        "transactions_balance": not bad_tx, "accounts_match_ledger": not bad_acct, "token_accounts_match_ledger": not bad_tok,
        "supplies_match": all(m["supply_ok"] for m in mints.values()), "holders_match_supply": all(m["holders_ok"] for m in mints.values()),
        "treasury_unchanged": treasury_ok, "no_usdc_left_in_channels": usdc_in_channels == 0,
        "no_tokens_left_in_channels": tokens_in_channels == 0,
    }
    out = {"slots": [start["slot"], end_slot], "blocks": len(blocks), "transactions": n_tx, "failed_transactions": n_failed,
           "fees_lamports": fees, "accounts": len(lamports), "token_accounts": len(tokens), "verdict": verdict,
           "bad_transactions": bad_tx[:50], "bad_accounts": bad_acct[:50], "bad_token_accounts": bad_tok[:50],
           "mints": mints, "channels": chans, "treasury": {"start": start, "end": end}, "excluded": sorted(excluded)}
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(f"{outdir}/reconcile.json", "w"), indent=2)
    lines = [f"RECONCILE slots {start['slot']}..{end_slot}: {len(blocks)} blocks, {n_tx} transactions ({n_failed} failed), "
             f"{fees} lamports of fees, {len(lamports)} accounts, {len(tokens)} token accounts"]
    for k, v in verdict.items():
        lines.append(f"  {'PASS' if v else 'FAIL'} {k}")
    lines.append("  mints (test | supply start -> now | minted | holders sum | txs | fees):")
    for mint, m in mints.items():
        lines.append(f"    {mint} | {m['test']} | {m['supply_start']} -> {m['supply_now']} | {m['minted_in_window']} | {m['holders_sum']} | {m['txs']} | {m['fees_lamports']}")
        if mint != ids["USDC"]:
            lines.append("      holders: " + ", ".join(f"{h['owner'][:6]}… {h['amount']}" for h in sorted(m["holders"].values(), key=lambda h: -h["amount"]) if h["amount"]))
    lines.append(f"  channels left on chain: {len(chans)}")
    for c in chans:
        lines.append(f"    {c['channel']} | {c['test']} | {c['status']} | deposit {c['deposit']} settled {c['settled']} paid out {c['paid_out']} | escrow holds {c['escrow_held']} | rent {c['rent_lamports']}")
    lines.append(f"  treasury USDC {start['treasury_usdc']} -> {end['treasury_usdc']}; lamports {start['treasury_usdc_lamports']} -> {end['treasury_usdc_lamports']}")
    open(f"{outdir}/reconcile.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # The rig reports "no tokens left in channels" without gating on it (its x402 cross-test leaves
    # tokens by design); the release's forced-exit tests close every channel, so --all gates on it.
    return 0 if all(v for k, v in verdict.items() if gate_all or k != "no_tokens_left_in_channels") else 1


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot(sys.argv[2])
    elif sys.argv[1] == "check":
        sys.exit(check(*sys.argv[2:5], gate_all="--all" in sys.argv[5:]))
