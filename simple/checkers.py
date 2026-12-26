"""Registered checks (roadmap item 6, after the receipt format). A checker commits to a key and a
number of checks with a pull request that adds only checkers/KEY_FP.json. GitHub's merge time picks
the drand round, so the checker can't choose it, and the ledger lists every registered check,
reported or not.

  python simple/checkers.py register --key ~/.ovl/checker.key --anchor RUN/anchor.json --k 1 --m 3
  # open a pull request that adds only checkers/KEY_FP.json; once it is merged:
  python simple/checkers.py ledger --anchor RUN/anchor.json --rounds ROUNDS.json --receipts DIR \\
        [--independent KEY_FP ...]

The ledger prints each key's round R and, once R is in ROUNDS.json, the segments of each check j.
Sign check j with `receipt.py sign --round R --j J --k K`.

Rules:
- Time: GitHub's merged_at for the pull request merged as the commit that first added
  checkers/KEY_FP.json to the first-parent history of main. A later registration of the same key
  doesn't count.
- Round: R is the first drand round after merged_at + 60 s, so nobody could know it at merge time.
  Check j (1..m) draws k segments from R with receipt.seed_for(..., j).
- Deadline: 14 days after merged_at. A check without a valid receipt is PENDING before that and
  MISSING after it, listed with its segments.
- A receipt counts only if `receipt.py verify` finds it VALID, its key is registered for this
  release, and its round, j and k are the registered ones.
- Verdict: DISPUTED if a check is MISMATCH or CONFLICT; INCOMPLETE while a check of an independent
  key is open, a round is missing, or no such check matched; UNVERIFIED_BEACON if every one matched
  but a round's BLS signature was not checked (only with --allow-unverified-beacon, without py_ecc);
  otherwise CLEAN.
"""
import argparse
import base64
from datetime import datetime
from fractions import Fraction
import json
from math import comb
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

import beacon
import receipt
from receipt import Invalid

REG_TYPE = "application/vnd.ovllm.checker-registration.v0+json"
REG_SCHEMA = "ovllm.checker-registration/v0"
GITHUB_REPO = "AOSSIE-Org/OpenVerifiableLLM"
MARGIN = 60            # seconds from merged_at to the earliest time the drawn round may start
DEADLINE = 14 * 86400  # seconds from merged_at until a check without a receipt is MISSING
MAX_M = 100
REG_PATH = re.compile(r"checkers/([0-9a-f]{64})\.json")


def _check_km(body, release):
    k, m, n = body.get("k"), body.get("m"), release["chain_entries"] - 1
    if type(k) is not int or type(m) is not int or not 1 <= k <= n or not 1 <= m <= MAX_M:
        raise Invalid(f"bad k={k!r} or m={m!r} (k must be 1..{n}, m 1..{MAX_M})")


def register(key, anchor_path, k, m):
    """A signed registration: this key will do m checks of k segments each on this release."""
    release = receipt.release_of(anchor_path)
    pk_hex = receipt.public_hex(key)
    body = {"schema": REG_SCHEMA, "release": release, "k": k, "m": m,
            "checker": {"key_fp": receipt.fingerprint(pk_hex), "public_key": pk_hex}}
    _check_km(body, release)
    return receipt.seal(key, REG_TYPE, body)


def read_registration(env, key_fp, release):
    """The registration's body after checking its signature, or None if it is for another release."""
    try:
        pk_hex = json.loads(base64.b64decode(env["payload"], validate=True))["checker"]["public_key"]
    except Exception:
        raise Invalid("the registration names no public key") from None
    if receipt.fingerprint(pk_hex) != key_fp:
        raise Invalid("the file name is not the fingerprint of the registered key")
    body = receipt.open_envelope(env, REG_TYPE, pk_hex)
    if body.get("schema") != REG_SCHEMA or body.get("checker") != {"key_fp": key_fp, "public_key": pk_hex}:
        raise Invalid("not a checker registration")
    if body.get("release") != release:
        return None
    _check_km(body, release)
    return body


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True).stdout


def github_merge(sha, repo=GITHUB_REPO):
    """(number, merged_at) of the pull request GitHub merged into main as commit sha, from GitHub's API."""
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/commits/{sha}/pulls",
                                 headers={"Accept": "application/vnd.github+json"})
    if os.environ.get("GITHUB_TOKEN"):
        req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
    with urllib.request.urlopen(req, timeout=30) as f:
        answer = f.read()
    try:
        merged = [(pr["number"], int(datetime.fromisoformat(pr["merged_at"]).timestamp())) for pr in json.loads(answer)
                  if pr["merge_commit_sha"] == sha and pr["merged_at"] and pr["base"]["ref"] == "main"]
    except (ValueError, KeyError, TypeError) as e:  # an error page must not read as "not merged"
        raise OSError(f"unexpected answer from GitHub for commit {sha[:12]}: {e!r}") from e
    if not merged:
        raise Invalid(f"commit {sha[:12]} is not the merge of a pull request into main")
    return merged[0]


def registry(repo=".", ref="main", merge=github_merge):
    """(registrations, rejected): the first commit on ref's first-parent history that added each
    checkers/KEY_FP.json, with its pull request's merge time. Network errors are raised, never
    skipped, so a registration can't drop out of the ledger."""
    # Git before 2.31 lists no files for a merge commit. It doesn't know --diff-merges=first-parent, so it fails here.
    log = _git(repo, "log", "--first-parent", "--diff-merges=first-parent", "--no-renames", "--reverse",
               "--diff-filter=A", "--name-only", "--format=%x00%H", ref, "--", "checkers/").decode()
    regs, rejected, seen = [], [], set()
    for block in log.split("\0")[1:]:
        sha, *paths = block.split("\n")  # not split(): a folder name may contain a space
        for path in paths:
            fp = REG_PATH.fullmatch(path)
            if not fp or fp[1] in seen:
                continue
            seen.add(fp[1])
            try:
                if _git(repo, "diff", "--no-renames", "--name-only", f"{sha}^1", sha).decode() != path + "\n":
                    raise Invalid("the commit that added it also changes other files")
                pr, merged_at = merge(sha)
                regs.append({"key_fp": fp[1], "commit": sha, "pr": pr, "merged_at": merged_at,
                             "envelope": json.loads(_git(repo, "show", f"{sha}:{path}"))})
            except (Invalid, ValueError) as e:
                rejected.append({"registration": path, "commit": sha, "reason": str(e)})
    return regs, rejected


def round_for(merged_at):
    return beacon.next_round(merged_at + MARGIN)


def max_forged(n, ks, alpha=0.05):
    """The most forged segments out of n that checks drawing ks[i] distinct segments each would all
    miss with probability above alpha: miss(F) = prod C(n - F, k) / C(n, k), in exact fractions."""
    alpha = Fraction(str(alpha))
    if not 0 < alpha < 1:
        raise Invalid("alpha must be between 0 and 1")

    def miss(f):
        p = Fraction(1)
        for k in ks:
            p *= Fraction(comb(n - f, k), comb(n, k))
        return p
    return max(f for f in range(n + 1) if miss(f) > alpha)


def ledger(anchor_path, regs, receipts, rounds, now, independent=(), alpha=0.05, require_bls=True):
    """Every registered check of this release with its status, a verdict, and the bound from the
    MATCH checks of the keys you count as independent. receipts: (name, JSON bytes) pairs."""
    release = receipt.release_of(anchor_path)
    n, head = release["chain_entries"] - 1, release["chain_head_sha256"]
    keys, rejected, needed, bls = {}, [], set(), []
    for reg in regs:
        try:
            body = read_registration(reg["envelope"], reg["key_fp"], release)
        except Invalid as e:
            rejected.append({"registration": reg["commit"], "reason": str(e)})
            continue
        if body is None:
            continue
        r, rand = round_for(reg["merged_at"]), None
        if str(r) in rounds:
            rand, ok = beacon.verify_round(r, rounds[str(r)], require_bls)
            bls.append(ok)
        else:
            needed.add(r)
        keys[reg["key_fp"]] = {**reg, "k": body["k"], "m": body["m"], "round": r, "rand": rand, "got": {}}
    if unknown := set(independent) - keys.keys():  # a mistyped key would hide its missing checks
        raise Invalid(f"no registration for this release from the independent keys {sorted(unknown)}")

    for name, data in receipts:
        try:
            v = receipt.verify_receipt(json.loads(data), anchor_path, rounds)  # VALID only
            key = keys.get(v["checker_key_fp"])
            if key is None:
                raise Invalid("its key has no registration for this release")
            if v["round"] != key["round"] or len(v["results"]) != key["k"] or v["j"] > key["m"]:
                raise Invalid(f"its registration assigns round {key['round']}, k={key['k']} and j up to {key['m']}")
            key["got"].setdefault(v["j"], set()).add(tuple(x["outcome"] for x in v["results"]))
        except (Invalid, ValueError) as e:
            rejected.append({"receipt": name, "reason": str(e)})

    out, draws, open_independent, disputed = [], [], 0, False
    for fp, key in keys.items():
        checks = []
        for j in range(1, key["m"] + 1):
            got = key["got"].get(j, set())
            if len(got) > 1:
                status = "CONFLICT"
            elif got:
                status = "MISMATCH" if "MISMATCH" in next(iter(got)) else "MATCH"
            else:
                status = "PENDING" if now < key["merged_at"] + DEADLINE else "MISSING"
            segments = receipt.select(receipt.seed_for(key["rand"], head, fp, j), n, key["k"]) if key["rand"] else None
            checks.append({"j": j, "segments": segments, "status": status})
            disputed |= status in ("MISMATCH", "CONFLICT")
            if fp in independent and status == "MATCH":
                draws.append(key["k"])
            elif fp in independent and status in ("PENDING", "MISSING"):
                open_independent += 1
        out.append({"key_fp": fp, "pr": key["pr"], "commit": key["commit"], "merged_at": key["merged_at"],
                    "round": key["round"], "k": key["k"], "m": key["m"], "independent": fp in independent,
                    "checks": checks})
    verdict = ("DISPUTED" if disputed else "INCOMPLETE" if open_independent or needed or not draws
               else "UNVERIFIED_BEACON" if not all(bls) else "CLEAN")
    return {"release": release, "segments": n, "now": now, "verdict": verdict,
            "bound": {"alpha": alpha, "independent_match_checks": len(draws),
                      "open_independent_checks": open_independent, "max_forged_segments": max_forged(n, draws, alpha)},
            "beacon_bls_verified": bool(bls) and all(bls), "rounds_needed": sorted(needed),
            "keys": out, "rejected": rejected}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register", help="write checkers/KEY_FP.json")
    r.add_argument("--key", required=True); r.add_argument("--anchor", required=True)
    r.add_argument("--k", type=int, default=1); r.add_argument("--m", type=int, required=True)
    r.add_argument("--dir", default="checkers")
    g = sub.add_parser("ledger", help="every registered check of a release and its status")
    g.add_argument("--anchor", required=True)
    g.add_argument("--rounds", help='JSON {"round": "signature hex"}; see beacon.py ROUND')
    g.add_argument("--receipts", help="directory of receipt .json files")
    g.add_argument("--repo", default="."); g.add_argument("--ref", default="main")
    g.add_argument("--github", default=GITHUB_REPO, help="OWNER/NAME whose pull requests merged the registrations")
    g.add_argument("--independent", nargs="*", default=[], metavar="KEY_FP", help="keys you count for the bound")
    g.add_argument("--alpha", type=float, default=0.05); g.add_argument("--now", type=float)
    g.add_argument("--allow-unverified-beacon", action="store_true",
                   help="without py_ecc, list the checks anyway; the verdict is then UNVERIFIED_BEACON, never CLEAN")
    a = p.parse_args(argv)
    try:
        if a.cmd == "register":
            env = register(receipt.load_key(a.key), a.anchor, a.k, a.m)
            path = Path(a.dir) / f"{env['signatures'][0]['keyid']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "x", encoding="utf-8") as f:
                f.write(json.dumps(env, indent=2) + "\n")
            print(f"wrote {path}; open a pull request that adds only this file")
            return 0
        regs, rejected = registry(a.repo, a.ref, lambda sha: github_merge(sha, a.github))
        receipts = [(f.name, f.read_bytes()) for f in sorted(Path(a.receipts).glob("*.json"))] if a.receipts else []
        out = ledger(a.anchor, regs, receipts, receipt.load_rounds(a.rounds) if a.rounds else {},
                     time.time() if a.now is None else a.now, set(a.independent), a.alpha, not a.allow_unverified_beacon)
        out["rejected"] = rejected + out["rejected"]
        print(json.dumps(out, indent=1))
        return 0
    except (Invalid, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
