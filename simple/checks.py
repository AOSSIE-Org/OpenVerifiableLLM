"""Signed, countable segment checks.

A check result used to be a line anyone could write, so results could be faked in bulk or aimed
at segments the publisher knew were honest. This script makes a check countable:

  assign    The segments a checker recomputes come from the run's chain head, the checker's
            GitHub login and a drand quicknet round announced for the check window. The checker
            can't choose them, and the publisher, who announces the round before it happens,
            can't predict them.
  sign      After `ovl.py verify --data PREP --run RUN --segment ...`, the checker signs a result
            record with their SSH key (`ssh-keygen -Y sign`), the same key GitHub lists at
            https://github.com/LOGIN.keys. A MISMATCH is signed and counted the same way.
  validate  Anyone checks a set of results against an allowed_signers file: the signature, the
            chain head, the beacon and the assigned segments. One result per checker per round.
  signers   Print allowed_signers lines for GitHub logins, from https://github.com/LOGIN.keys.

  python simple/checks.py assign   --run RUN --checker LOGIN --round R [--count K]
  python simple/checks.py sign     --run RUN --checker LOGIN --round R --key ~/.ssh/id_ed25519 --out result.json
  python simple/checks.py validate --run RUN --round R --allowed-signers FILE result.json...
  python simple/checks.py signers  LOGIN... > allowed_signers

--beacon FILE uses a saved drand reply ({"round", "randomness", "signature"}) instead of fetching
it, for offline use and tests. See docs/verify.md (Signed check results) for the limits: the drand
BLS signature is not checked yet, and an identity is only as strong as the allowed_signers list.

No PyTorch: validating results works on any machine with Python and OpenSSH 8.2 or newer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stamp import entry_hash  # noqa: E402

SCHEMA = "ovl-check/1"
NAMESPACE = "ovl-check@openverifiablellm"  # ssh-keygen -n: a signature for anything else is refused
QUICKNET = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"  # drand quicknet chain hash
DRAND_RELAYS = ("https://api.drand.sh", "https://drand.cloudflare.com")
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX_BYTES = re.compile(r"(?:[0-9a-f]{2})+")
SIG_HEADER = b"-----BEGIN SSH SIGNATURE-----"
FIELDS = {"schema", "checker", "chain_entries", "chain_head_sha256", "beacon", "segments", "environment",
          "code_sha256", "report_time", "signature"}


class Rejected(Exception):
    """A result, report or beacon that must not be counted."""


def read_chain(run):
    """chain.jsonl with every link checked, the same rule as ovl.read_chain but without PyTorch."""
    path = Path(run) / "chain.jsonl"
    if not path.is_file():
        raise Rejected(f"{path} not found")
    chain, previous = [], None
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        try:
            e = json.loads(line)
        except json.JSONDecodeError as err:
            raise Rejected(f"{path}: line {i + 1} is not valid JSON ({err.msg})") from None
        if not isinstance(e, dict) or type(e.get("index")) is not int or e["index"] != i or e.get("previous") != previous:
            raise Rejected(f"chain link broken at entry {i}")
        previous = entry_hash(e)  # each entry is hashed once, in the same pass
        chain.append(e)
    if len(chain) < 2:
        raise Rejected(f"{path} has no segments to check")
    return chain


def checker_login(value):
    if not isinstance(value, str) or not LOGIN.fullmatch(value) or value.endswith("-") or "--" in value:
        raise Rejected(f"checker {value!r} is not a GitHub login")
    return value.lower()  # GitHub logins are case-insensitive


def assignment(chain_head, checker, randomness, segments, count=1):
    """The segments this checker must recompute: the first `count` distinct values of
    sha256(tag, chain head, login, beacon randomness, i) mod segments. Anyone can recompute it."""
    if segments <= 0:
        raise Rejected("the chain has no segments")
    count, chosen, i = min(count, segments), set(), 0
    prefix = "\0".join([SCHEMA, chain_head, checker, randomness, ""])
    while len(chosen) < count:
        h = hashlib.sha256(f"{prefix}{i}".encode()).digest()
        chosen.add(int.from_bytes(h, "big") % segments)  # the bias of a 256-bit value mod ~40 is negligible
        i += 1
    return sorted(chosen)


def parse_beacon(reply, round_):
    """A drand quicknet reply for `round_`. Quicknet is unchained, so randomness = sha256(signature).
    That is a consistency check only: it catches randomness that doesn't match the signature, not a
    fabricated reply whose two fields agree, because the BLS signature is not verified here. The
    relay or saved file is trusted for the randomness (see docs/verify.md)."""
    if not isinstance(reply, dict):
        raise Rejected("beacon reply is not a JSON object")
    r, rand, sig = reply.get("round"), reply.get("randomness"), reply.get("signature")
    if type(r) is not int or r != round_:
        raise Rejected(f"beacon reply is for round {r!r}, not {round_}")
    if not isinstance(rand, str) or not HEX64.fullmatch(rand):
        raise Rejected("beacon randomness is not 64 lowercase hex digits")
    if not isinstance(sig, str) or not HEX_BYTES.fullmatch(sig):
        raise Rejected("beacon signature is not hex")
    if hashlib.sha256(bytes.fromhex(sig)).hexdigest() != rand:
        raise Rejected(f"beacon round {round_}: randomness is not sha256(signature)")
    return {"network": "quicknet", "chain_hash": QUICKNET, "round": r, "randomness": rand, "signature": sig}


def beacon(round_, path=None):
    """The beacon for `round_`, from a saved reply or the first relay that serves it. A relay that
    serves a reply failing parse_beacon is not skipped: a relay making up randomness stops the run."""
    if path:
        try:
            reply = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as err:
            raise Rejected(f"could not read beacon file {path}: {err}") from None
        return parse_beacon(reply, round_)
    errors = []
    for relay in DRAND_RELAYS:
        try:
            with urllib.request.urlopen(f"{relay}/{QUICKNET}/public/{round_}", timeout=20) as r:
                return parse_beacon(json.loads(r.read()), round_)
        except (OSError, ValueError, RecursionError) as err:  # a future round, a relay down: try the next relay
            errors.append(f"{relay}: {err}")
    raise Rejected(f"could not fetch drand quicknet round {round_} (it may not have happened yet): " + "; ".join(errors))


def payload(record):
    """The exact bytes that are signed: the record without its signature, as canonical JSON."""
    body = {k: v for k, v in record.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def ssh_keygen(args, stdin=None):
    try:
        return subprocess.run(["ssh-keygen", *args], input=stdin, capture_output=True)
    except FileNotFoundError:
        raise Rejected("ssh-keygen not found; OpenSSH 8.2 or newer is needed to sign and check results") from None


def find_report(run, chain, segments):
    """The newest local verify report for this chain that recomputed exactly `segments` and checked
    the anchor. ovl.py verify exits before writing a report when the anchor doesn't match."""
    path, state = Path(run) / "local-verifications.jsonl", chain[-1].get("state")
    if not path.is_file():
        raise Rejected(f"{path} not found: run ovl.py verify --data PREP --run RUN --segment ... first")
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):  # newest report first
        try:
            report = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(report, dict) or report.get("chain_head") != state:
            continue
        checks = report.get("checks")
        if not isinstance(checks, list):
            continue
        done = [c for c in checks if isinstance(c, dict) and "segment" in c]
        if not all(isinstance(c["segment"], list) and len(c["segment"]) == 2 and type(c["segment"][0]) is int
                   and c["segment"][1] == c["segment"][0] + 1 for c in done):
            continue
        if sorted(c["segment"][0] for c in done) != segments:
            continue
        anchor = [c for c in checks if isinstance(c, dict) and c.get("anchor")]
        if not any(c.get("match") is True for c in anchor):
            raise Rejected("the matching verify report has no anchor check; run verify without --no-anchor")
        if any(c.get("timestamps") is None for c in anchor):
            raise Rejected("the matching verify report skipped the anchor's timestamps (--no-timestamps)")
        done.sort(key=lambda c: c["segment"][0])
        return report, [{"segment": c["segment"][0], "match": c["match"] is True} for c in done]
    raise Rejected(f"no verify report in {path} recomputed exactly segments {segments}; "
                   f"run: python simple/ovl.py verify --data PREP --run {run} --segment {' '.join(map(str, segments))}")


def cmd_assign(a):
    chain = read_chain(a.run)
    login = checker_login(a.checker)
    b = beacon(a.round, a.beacon)
    print(*assignment(entry_hash(chain[-1]), login, b["randomness"], len(chain) - 1, a.count))


def cmd_sign(a):
    out = Path(a.out)
    if out.exists():  # before any download or signing
        raise Rejected(f"{out} exists; pick another --out")
    chain = read_chain(a.run)
    login = checker_login(a.checker)
    b = beacon(a.round, a.beacon)
    head = entry_hash(chain[-1])
    want = assignment(head, login, b["randomness"], len(chain) - 1, a.count)
    report, segments = find_report(a.run, chain, want)
    code = Path(__file__).resolve().parent / "ovl.py"
    record = {"schema": SCHEMA, "checker": login, "chain_entries": len(chain), "chain_head_sha256": head,
              "beacon": b, "segments": segments, "environment": report.get("environment"),
              "code_sha256": hashlib.sha256(code.read_bytes()).hexdigest() if code.is_file() else None,
              "report_time": report.get("time")}
    # "-" signs stdin and writes the signature to stdout: no temporary files
    res = ssh_keygen(["-Y", "sign", "-f", str(a.key), "-n", NAMESPACE, "-"], stdin=payload(record))
    if res.returncode or not res.stdout.startswith(SIG_HEADER):
        raise Rejected(f"ssh-keygen could not sign with {a.key}: {res.stderr.decode(errors='replace').strip()}")
    record["signature"] = res.stdout.decode("ascii")
    try:
        with out.open("x", encoding="utf-8") as f:  # "x": never overwrite, even if --out appeared meanwhile
            f.write(json.dumps(record, sort_keys=True, indent=1) + "\n")
    except FileExistsError:
        raise Rejected(f"{out} exists; pick another --out") from None
    verdict = "MATCH" if all(s["match"] for s in segments) else "MISMATCH"
    print(f"signed {out}: {login}, round {b['round']}, segments {want}: {verdict}")


def check_result(record, chain_entries, head, b, segments, count, allowed_signers, sig_path):
    """Raise Rejected unless `record` is a well-formed, correctly signed result for this chain head,
    this beacon and the segments its checker was assigned. Returns (login, segments). The cheap
    checks run first, so a malformed result never costs an ssh-keygen call."""
    if not isinstance(record, dict) or record.keys() != FIELDS:
        raise Rejected("not an ovl-check/1 result (wrong fields)")
    if record["schema"] != SCHEMA:
        raise Rejected(f"schema {record['schema']!r} is not {SCHEMA}")
    login = checker_login(record["checker"])
    if record["checker"] != login:
        raise Rejected("checker login must be lowercase")
    if record["chain_entries"] != chain_entries or record["chain_head_sha256"] != head:
        raise Rejected("result is for a different chain head")
    if record["beacon"] != b:
        raise Rejected(f"result's beacon is not drand quicknet round {b['round']}")
    segs = record["segments"]
    if not isinstance(segs, list) or not all(
            isinstance(s, dict) and s.keys() == {"segment", "match"} and type(s["segment"]) is int
            and type(s["match"]) is bool for s in segs):
        raise Rejected("segments must be a list of {segment: int, match: bool}")
    got, want = [s["segment"] for s in segs], assignment(head, login, b["randomness"], segments, count)
    if got != want:
        raise Rejected(f"result checks segments {got}, but {login} was assigned {want}")
    sig = record["signature"]
    if not isinstance(sig, str) or not sig.startswith(SIG_HEADER.decode()):
        raise Rejected("signature is not an SSH signature")
    try:
        sig_path.write_text(sig, encoding="ascii")
    except UnicodeEncodeError:
        raise Rejected("signature is not an SSH signature (non-ASCII characters)") from None
    res = ssh_keygen(["-Y", "verify", "-f", str(allowed_signers), "-I", login, "-n", NAMESPACE,
                      "-s", str(sig_path)], stdin=payload(record))
    if res.returncode:
        raise Rejected(f"signature does not verify for {login} in {allowed_signers}")
    return login, segs


def cmd_validate(a):
    chain = read_chain(a.run)
    if not Path(a.allowed_signers).is_file():
        raise Rejected(f"allowed signers file {a.allowed_signers} not found")
    b = beacon(a.round, a.beacon)
    head, segments = entry_hash(chain[-1]), len(chain) - 1  # once, not per result
    seen, covered, mismatches, rejected = set(), set(), [], 0
    with tempfile.TemporaryDirectory() as d:  # one scratch file for every signature
        sig_path = Path(d) / "result.sig"
        for path in a.results:
            try:
                try:
                    record = json.loads(Path(path).read_text(encoding="utf-8"))
                except (OSError, ValueError, RecursionError) as err:  # RecursionError: absurdly nested JSON
                    raise Rejected(f"unreadable: {type(err).__name__}: {err}") from None
                try:
                    login, segs = check_result(record, len(chain), head, b, segments, a.count, a.allowed_signers, sig_path)
                except RecursionError:  # loads within the limit, but too deep to compare or re-encode
                    raise Rejected("unreadable: nested too deeply") from None
                # Duplicates are counted only after the signature verifies, so a forged result
                # can't use up a real checker's one result for the round.
                if login in seen:
                    raise Rejected(f"{login} already has a result for round {b['round']}")
            except Rejected as err:
                rejected += 1
                print(f"REJECT {path}: {err}")
                continue
            seen.add(login)
            covered.update(s["segment"] for s in segs)
            bad = [s["segment"] for s in segs if not s["match"]]
            mismatches += [(login, k) for k in bad]
            print(f"ACCEPT {path}: {login} segments {[s['segment'] for s in segs]}: {f'MISMATCH {bad}' if bad else 'MATCH'}")
    print(f"round {b['round']}: {len(seen)} accepted from {len(seen)} checkers, {rejected} rejected; "
          f"segments covered {len(covered)} of {segments}: {sorted(covered)}")
    if mismatches:
        print("MISMATCH reported by: " + ", ".join(f"{login} (segment {k})" for login, k in mismatches))
    sys.exit(1 if rejected else 2 if mismatches else 0)


def cmd_signers(a):
    logins = [checker_login(raw) for raw in a.logins]  # all logins checked before any download
    for login in logins:
        try:
            with urllib.request.urlopen(f"https://github.com/{login}.keys", timeout=20) as r:
                keys = [k.strip() for k in r.read().decode("ascii").splitlines() if k.strip()]
        except (OSError, UnicodeDecodeError) as err:
            raise Rejected(f"could not fetch https://github.com/{login}.keys: {err}") from None
        if not keys:
            raise Rejected(f"{login} has no public SSH keys on GitHub")
        for k in keys:
            print(f'{login} namespaces="{NAMESPACE}" {k}')


def positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--run", required=True, help="the run directory with chain.jsonl")
        sp.add_argument("--round", type=positive_int, required=True, help="the drand quicknet round announced for the check window")
        sp.add_argument("--count", type=positive_int, default=1, help="segments per checker (default 1)")
        sp.add_argument("--beacon", help="a saved drand reply for --round instead of fetching it")
    common(asg := s.add_parser("assign", help="print the segments a checker must recompute"))
    asg.add_argument("--checker", required=True, help="your GitHub login")
    common(sg := s.add_parser("sign", help="sign the result of your verify run"))
    sg.add_argument("--checker", required=True, help="your GitHub login")
    sg.add_argument("--key", required=True, help="your SSH private key, one listed at github.com/LOGIN.keys")
    sg.add_argument("--out", required=True, help="where to write the signed result")
    common(v := s.add_parser("validate", help="check signed results and count them"))
    v.add_argument("--allowed-signers", required=True, help="ssh-keygen allowed_signers file (see `signers`)")
    v.add_argument("results", nargs="+", help="signed result files")
    sn = s.add_parser("signers", help="allowed_signers lines from GitHub's public keys")
    sn.add_argument("logins", nargs="+")
    a = p.parse_args()
    try:
        {"assign": cmd_assign, "sign": cmd_sign, "validate": cmd_validate, "signers": cmd_signers}[a.cmd](a)
    except Rejected as err:  # every command fails the same way: the reason, exit status 1
        sys.exit(str(err))


if __name__ == "__main__":
    main()
