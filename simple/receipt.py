"""Signed check receipts (roadmap item 6): an in-toto Statement v1 in a DSSE envelope, signed with
the checker's Ed25519 key. The checked segments are derived from a drand round, the release, the
checker's key and j.

  python simple/receipt.py keygen --out ~/.ovl/checker.key
  python simple/receipt.py derive --anchor RUN/anchor.json --key-fp KEY_FP --round R --signature SIG_HEX
  python simple/receipt.py sign --key KEY --anchor RUN/anchor.json --round R --signature SIG_HEX --report REPORT.jsonl
  python simple/receipt.py verify RECEIPT.json --anchor RUN/anchor.json --rounds ROUNDS.json

A receipt is a result, so it is published with the release record on Hugging Face, next to
verifications.jsonl, not in this repository.

In a campaign (checkers.py), every registered check draws from one permutation instead, and a
receipt names its position in it: `--position P` with derive and sign.

VALID is about the receipt, not the release: a VALID receipt can report a MISMATCH. simple/README.md
shows both, and how to get ROUNDS.json from drand rather than from the receipt.

Limits of this first version:
- VALID means the round's signature equals the one in ROUNDS.json ({"round": "signature hex"}).
  verify does not check that file against drand.
- WELL_FORMED, only with --allow-unverified-beacon, means ROUNDS.json doesn't have the round, so nothing
  confirms the signature in the receipt. It exits with 0 like VALID; count only VALID as a check.
- The checker chooses the round and the key, and could try them until one draws the segment they
  want. `checkers.py ledger` counts only registered checks, whose round nobody can choose.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys

STATEMENT_TYPE = "application/vnd.in-toto+json"
RECEIPT_SCHEMA = "ovllm.check-receipt/v0"
PREDICATE_TYPE = "https://github.com/AOSSIE-Org/OpenVerifiableLLM/check-receipt/v0"
SELECTION = "ovllm-select-v0"
CAMPAIGN = "ovllm-campaign-v0"
BEACON_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"  # drand quicknet
OUTCOMES = ("MATCH", "MISMATCH")
HEX64 = re.compile(r"[0-9a-f]{64}")


class Invalid(Exception):
    """A receipt, key or input that fails validation."""


def _is_hex64(s):
    return isinstance(s, str) and bool(HEX64.fullmatch(s))


def _read_json(path, label):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as e:
        raise Invalid(f"cannot read {label} {path}: {e}") from None


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _pae(payload_type, payload):
    """DSSE pre-authentication encoding: the bytes the signature covers."""
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def load_key(path):
    """A raw 32-byte Ed25519 private key, as keygen writes it."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    try:
        raw = Path(path).expanduser().read_bytes()
    except OSError as e:
        raise Invalid(f"cannot read key {path}: {e.strerror}") from None
    if len(raw) != 32:
        raise Invalid(f"{path} is not a raw 32-byte Ed25519 key")
    return Ed25519PrivateKey.from_private_bytes(raw)


def public_hex(key):
    return key.public_key().public_bytes_raw().hex()


def fingerprint(public_key_hex):
    """SHA-256 of the raw 32-byte public key: the checker's identity in a receipt."""
    try:
        raw = bytes.fromhex(public_key_hex)
    except (TypeError, ValueError):
        raise Invalid("public key must be hex") from None
    if len(raw) != 32:
        raise Invalid("public key must be 32 bytes")
    return hashlib.sha256(raw).hexdigest()


def seal(key, payload_type, body):
    """A DSSE envelope with one Ed25519 signature over the canonical JSON of body."""
    payload = canonical(body)
    return {"payloadType": payload_type, "payload": base64.b64encode(payload).decode("ascii"),
            "signatures": [{"keyid": fingerprint(public_hex(key)),
                            "sig": base64.b64encode(key.sign(_pae(payload_type, payload))).decode("ascii")}]}


def open_envelope(env, payload_type, public_key_hex):
    """The payload of a one-signature DSSE envelope, after checking the signature."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        (sig,) = env["signatures"]
        if env["payloadType"] != payload_type or sig["keyid"] != fingerprint(public_key_hex):
            raise Invalid("envelope type or keyid does not match")
        payload = base64.b64decode(env["payload"], validate=True)
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex)).verify(
            base64.b64decode(sig["sig"], validate=True), _pae(payload_type, payload))
        body = json.loads(payload)
    except InvalidSignature:
        raise Invalid("signature verification failed") from None
    except (KeyError, TypeError, ValueError) as e:
        raise Invalid(f"not a valid DSSE envelope: {e}") from None
    if not isinstance(body, dict):
        raise Invalid("payload is not a JSON object")
    return body


def sig_randomness(signature_hex):
    """(normalised signature hex, randomness) of a drand round: randomness = SHA-256(signature)."""
    try:
        raw = bytes.fromhex(signature_hex)
    except (TypeError, ValueError):
        raise Invalid("drand signature must be hex") from None
    if len(raw) != 48:
        raise Invalid(f"drand signature is {len(raw)} bytes, expected 48")
    return raw.hex(), hashlib.sha256(raw).digest()


def seed_for(randomness, chain_head_hex, key_fp_hex, j):
    """The seed for this checker's j-th check of this release in this round."""
    return hashlib.sha256(b"OVLLM-check-seed-v0" + randomness + bytes.fromhex(chain_head_hex) +
                          bytes.fromhex(key_fp_hex) + j.to_bytes(8, "big")).digest()


def _draw(seed, n, k):
    """k distinct segments out of n, in draw order: a Fisher-Yates draw with rejection sampling, so no
    modulo bias."""
    pool, ctr, out = list(range(n)), 0, []
    for _ in range(k):
        limit = (1 << 64) - ((1 << 64) % len(pool))
        while True:
            x = int.from_bytes(hashlib.sha256(b"OVLLM-check-select-v0" + seed + ctr.to_bytes(4, "big")).digest()[:8], "big")
            ctr += 1
            if x < limit:
                out.append(pool.pop(x % len(pool)))
                break
    return out


def select(seed, n, k):
    """k distinct segments out of n for one checker's check."""
    return sorted(_draw(seed, n, k))


def campaign_segments(randomness, chain_head_hex, n, position, k):
    """Entries position .. position+k-1 (mod n) of a campaign's permutation of all n segments. A
    campaign holds n positions: 0..n-1 take every segment once, and position n wraps back to the start
    of the same order, so a check that reaches past n repeats segments an earlier position drew."""
    seed = hashlib.sha256(b"OVLLM-campaign-v0" + randomness + bytes.fromhex(chain_head_hex)).digest()
    order = _draw(seed, n, n)
    return sorted(order[(position + t) % n] for t in range(k))


def drawn(randomness, chain_head_hex, key_fp_hex, n, j, k, position=None):
    """The segments a check draws: its own draw, or its campaign position's."""
    if position is None:
        return select(seed_for(randomness, chain_head_hex, key_fp_hex, j), n, k)
    return campaign_segments(randomness, chain_head_hex, n, position, k)


def _check_bounds(rnd, j, k, n, position=None):
    if not all(type(x) is int for x in (rnd, j, k)) or not 1 <= rnd < 2**64 or not 1 <= j < 2**64 or not 1 <= k <= n:
        raise Invalid(f"bad round {rnd!r}, j={j!r} or k={k!r} (k must be 1..{n})")
    if position is not None and (type(position) is not int or not 0 <= position < 2**32):
        raise Invalid(f"bad campaign position {position!r}")


def release_of(anchor_path):
    """The release a receipt is about, from its timestamped anchor.json."""
    path = Path(anchor_path)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise Invalid(f"cannot read anchor {path}: {e.strerror}") from None
    try:
        a = json.loads(data)  # the bytes hashed below, not a second read of the path
    except ValueError as e:
        raise Invalid(f"cannot read anchor {path}: {e}") from None
    if not isinstance(a, dict) or type(a.get("chain_entries")) is not int or a["chain_entries"] < 2 \
            or not _is_hex64(a.get("chain_head_sha256")):
        raise Invalid(f"{path} is not an anchor file (chain_entries, chain_head_sha256)")
    return {"dataset": a.get("dataset"), "run_path": a.get("path"), "anchor_sha256": hashlib.sha256(data).hexdigest(),
            "chain_entries": a["chain_entries"], "chain_head_sha256": a["chain_head_sha256"]}


def subjects(release):
    return [{"name": "anchor.json", "digest": {"sha256": release["anchor_sha256"]}},
            {"name": "chain-head", "digest": {"sha256": release["chain_head_sha256"]}}]


def results_from_report(anchor_path, report_path, segments):
    """MATCH or MISMATCH for each drawn segment, from the last line of an `ovl.py verify` report
    (local-verifications.jsonl) on this release, and that line. The report must have checked the
    anchor and its timestamps."""
    try:
        line = [ln for ln in Path(report_path).read_text(encoding="utf-8").splitlines() if ln.strip()][-1]
        report = json.loads(line)
        got = {tuple(c["segment"]): c["match"] for c in report["checks"] if "segment" in c}
    except (OSError, UnicodeDecodeError, ValueError, IndexError, KeyError, TypeError) as e:
        raise Invalid(f"cannot read a verify report from {report_path}: {e}") from None
    final_state = _read_json(anchor_path, "anchor").get("final_state")
    if not _is_hex64(final_state) or report.get("chain_head") != final_state:
        raise Invalid("the report is not for this release: its chain_head is not the anchor's final_state")
    # verify records its anchor check: there is none with --no-anchor, and "timestamps" is null with --no-timestamps.
    anchor = [c for c in report["checks"] if isinstance(c, dict) and "anchor" in c]
    if not anchor or any(c.get("match") is not True for c in anchor):
        raise Invalid("the report has no passed anchor check: a receipt cannot cover verify --no-anchor")
    if any(not c.get("timestamps") for c in anchor):
        raise Invalid("the report did not check the anchor's timestamps: a receipt cannot cover verify --no-timestamps")
    if sorted(got) != [(s, s + 1) for s in segments] or not all(type(m) is bool for m in got.values()):
        raise Invalid(f"the report checked segments {sorted(s for s, _ in got)}, but the round drew {segments}")
    if report.get("result") != "PASS" and all(got.values()):
        raise Invalid("the report failed a check other than the drawn segments")
    return [{"segment": [s, s + 1], "outcome": "MATCH" if got[(s, s + 1)] else "MISMATCH"} for s in segments], line


def keygen(out_path):
    """Write a new Ed25519 key (raw 32 bytes, owner-only) to OUT and its public key to OUT.pub."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    out = Path(out_path).expanduser()
    pub = out.with_name(out.name + ".pub")
    if pub.exists():
        raise Invalid(f"{pub} already exists; refusing to overwrite")
    out.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    try:
        with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(key.private_bytes_raw())
    except FileExistsError:
        raise Invalid(f"{out} already exists; refusing to overwrite") from None
    pub.write_bytes(key.public_key().public_bytes_raw())
    return {"key_fp": fingerprint(public_hex(key)), "public_key": public_hex(key)}


def sign_receipt(key, anchor_path, round_num, signature_hex, report_path, j=1, k=1, position=None):
    """Derive this key's segments for the round (or its campaign position), take their outcomes
    from the report, and sign."""
    release = release_of(anchor_path)
    n = release["chain_entries"] - 1
    _check_bounds(round_num, j, k, n, position)
    pk_hex = public_hex(key)
    key_fp = fingerprint(pk_hex)
    sig_hex, rand = sig_randomness(signature_hex)
    segments = drawn(rand, release["chain_head_sha256"], key_fp, n, j, k, position)
    results, line = results_from_report(anchor_path, report_path, segments)
    challenge = {"beacon_chain_hash": BEACON_CHAIN_HASH, "round": round_num, "signature": sig_hex,
                 "selection": SELECTION if position is None else CAMPAIGN, "j": j, "k": k}
    if position is not None:
        challenge["position"] = position
    predicate = {"schema": RECEIPT_SCHEMA, "release": release, "results": results, "challenge": challenge,
                 "checker": {"key_fp": key_fp, "public_key": pk_hex},
                 "stack": json.loads(line).get("environment", {}),
                 "local_report_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest()}
    return seal(key, STATEMENT_TYPE, {"_type": "https://in-toto.io/Statement/v1", "subject": subjects(release),
                                      "predicateType": PREDICATE_TYPE, "predicate": predicate})


def load_rounds(path):
    """{round: signature hex} from a JSON object such as {"33803213": "96e8..."}."""
    data = _read_json(path, "rounds file")
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise Invalid(f"{path} must map each round to its signature hex")
    return data


def verify_receipt(envelope, anchor_path, rounds=None, allow_unverified_beacon=False):
    """A summary of a receipt for this anchor; raises Invalid on any defect."""
    try:
        pk_hex = json.loads(base64.b64decode(envelope["payload"], validate=True))["predicate"]["checker"]["public_key"]
    except Exception:
        raise Invalid("the envelope names no checker public key") from None
    st = open_envelope(envelope, STATEMENT_TYPE, pk_hex)  # everything below is covered by the signature
    release = release_of(anchor_path)
    n = release["chain_entries"] - 1
    key_fp = fingerprint(pk_hex)
    try:
        pred = st["predicate"]
        if (st["_type"], st["predicateType"], st["subject"], pred["schema"], pred["release"]) != \
                ("https://in-toto.io/Statement/v1", PREDICATE_TYPE, subjects(release), RECEIPT_SCHEMA, release):
            raise Invalid("the receipt is not a check receipt for this anchor")
        ch, results = pred["challenge"], pred["results"]
        if pred["checker"]["key_fp"] != key_fp or ch["beacon_chain_hash"] != BEACON_CHAIN_HASH or \
                (ch["selection"], "position" in ch) not in ((SELECTION, False), (CAMPAIGN, True)):
            raise Invalid("unknown key fingerprint, beacon or selection")
        rnd, j, k, position = ch["round"], ch["j"], ch["k"], ch.get("position")
        _check_bounds(rnd, j, k, n, position)
        sig_hex, rand = sig_randomness(ch["signature"])
        reported = [r["segment"][0] for r in results if r["segment"] == [r["segment"][0], r["segment"][0] + 1]
                    and all(type(x) is int for x in r["segment"]) and r["outcome"] in OUTCOMES]
    except (KeyError, TypeError, IndexError):
        raise Invalid("malformed receipt") from None
    if len(reported) != len(results) or reported != drawn(rand, release["chain_head_sha256"], key_fp, n, j, k, position):
        raise Invalid(f"the results are not MATCH or MISMATCH for the segments round {rnd} draws for this check")
    known = rounds is not None and str(rnd) in rounds
    if known and sig_randomness(rounds[str(rnd)])[0] != sig_hex:
        raise Invalid(f"the signature for round {rnd} differs from the rounds file")
    if not known and not allow_unverified_beacon:
        raise Invalid(f"round {rnd} is not in the rounds file (pass --rounds, or --allow-unverified-beacon)")
    return {"verdict": "VALID" if known else "WELL_FORMED", "checker_key_fp": key_fp, "round": rnd, "j": j,
            "selection": ch["selection"], "position": position, "results": results,
            "envelope_id": hashlib.sha256(canonical(envelope)).hexdigest()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen").add_argument("--out", required=True)
    for cmd in ("derive", "sign"):
        s = sub.add_parser(cmd)
        s.add_argument("--anchor", required=True); s.add_argument("--round", type=int, required=True)
        s.add_argument("--signature", required=True); s.add_argument("--j", type=int, default=1)
        s.add_argument("--k", type=int, default=1); s.add_argument("--key-fp" if cmd == "derive" else "--key", required=True)
        s.add_argument("--position", type=int, help="the check's position in a campaign (checkers.py ledger lists it)")
        if cmd == "sign":
            s.add_argument("--report", required=True); s.add_argument("--out")
    v = sub.add_parser("verify")
    v.add_argument("receipt"); v.add_argument("--anchor", required=True)
    v.add_argument("--rounds"); v.add_argument("--allow-unverified-beacon", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.cmd == "keygen":
            out = keygen(a.out)
        elif a.cmd == "derive":
            release = release_of(a.anchor)
            _check_bounds(a.round, a.j, a.k, release["chain_entries"] - 1, a.position)
            if not _is_hex64(a.key_fp):
                raise Invalid("--key-fp must be 64 lowercase hex digits")
            out = {"round": a.round, "j": a.j, "segments": drawn(sig_randomness(a.signature)[1], release["chain_head_sha256"],
                                                                a.key_fp, release["chain_entries"] - 1, a.j, a.k, a.position)}
        elif a.cmd == "sign":
            out = sign_receipt(load_key(a.key), a.anchor, a.round, a.signature, a.report, a.j, a.k, a.position)
            if a.out:
                Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
                return 0
        else:
            out = verify_receipt(_read_json(a.receipt, "receipt"), a.anchor,
                                 load_rounds(a.rounds) if a.rounds else None, a.allow_unverified_beacon)
        print(json.dumps(out, indent=2))
        return 0
    except (Invalid, OSError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
