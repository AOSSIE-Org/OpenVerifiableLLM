"""Signed check receipts with drand-selected segments (in-toto Statement v1 in DSSE).

  python simple/receipt.py keygen --out ~/.ovl/checker.key
  python simple/receipt.py derive --anchor RUN/anchor.json --key-fp KEY_FP --round R --signature SIG_HEX
  python simple/receipt.py sign --key KEY --anchor RUN/anchor.json --round R --signature SIG_HEX --report R.jsonl
  python simple/receipt.py verify receipt.json --anchor RUN/anchor.json --rounds ROUNDS.json
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

STATEMENT_TYPE = "application/vnd.in-toto+json"
RECEIPT_SCHEMA = "ovllm.check-receipt/v0"
PREDICATE_TYPE = "https://github.com/AOSSIE-Org/OpenVerifiableLLM/check-receipt/v0"
SELECTION = "ovllm-select-v0"
BEACON_CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
OUTCOMES = ("MATCH", "MISMATCH", "WRONG_STACK", "ERROR", "ABANDONED")
MAX_M = 64
HEX64 = re.compile(r"[0-9a-f]{64}")


class Invalid(Exception):
    """Raised when a receipt or key fails validation."""


def _is_hex64(s):
    return isinstance(s, str) and bool(HEX64.fullmatch(s))


def _check_bounds(rnd, j, m, k, n):
    if not (type(j) is int and type(m) is int and type(k) is int and type(rnd) is int):
        raise Invalid("round, j, m, k must be integers")
    if not 1 <= rnd < 2**64:
        raise Invalid(f"invalid round {rnd!r}")
    if not (1 <= k <= n and 1 <= m <= MAX_M and 1 <= j <= m):
        raise Invalid(f"invalid bounds: k={k} (1..{n}), m={m} (1..{MAX_M}), j={j} (1..{m})")


def _read_json(path, label):
    try:
        return json.loads(Path(path).read_bytes())
    except OSError as e:
        raise Invalid(f"cannot read {label} {path}: {e.strerror}") from None
    except ValueError as e:
        raise Invalid(f"{label} {path} is not valid JSON: {e}") from None


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _pae(payload_type, payload):
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def load_key(path):
    """Load a raw 32-byte Ed25519 private seed."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    try:
        raw = Path(path).expanduser().read_bytes()
    except OSError as e:
        raise Invalid(f"cannot read key {path}: {e.strerror}") from None
    if len(raw) != 32:
        raise Invalid(f"{path} is not a raw 32-byte Ed25519 key (length={len(raw)})")
    return Ed25519PrivateKey.from_private_bytes(raw)


def public_hex(key):
    return key.public_key().public_bytes_raw().hex()


def fingerprint(public_key_hex):
    """SHA-256 hex fingerprint of a 32-byte raw Ed25519 public key."""
    if not isinstance(public_key_hex, str):
        raise Invalid("public_key must be hex")
    try:
        raw = bytes.fromhex(public_key_hex)
    except ValueError:
        raise Invalid("public_key must be valid hex") from None
    if len(raw) != 32:
        raise Invalid("public_key must be 32 bytes")
    return hashlib.sha256(raw).hexdigest()


def seal(key, payload_type, body):
    """Produce a DSSE envelope with a single Ed25519 signature."""
    payload = canonical(body)
    return {
        "payloadType": payload_type,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [{
            "keyid": fingerprint(public_hex(key)),
            "sig": base64.b64encode(key.sign(_pae(payload_type, payload))).decode("ascii"),
        }],
    }


def open_envelope(env, payload_type, public_key_hex):
    """Verify a single-signature DSSE envelope and return its decoded payload dict."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not isinstance(env, dict) or set(env) != {"payloadType", "payload", "signatures"}:
        raise Invalid("not a DSSE envelope (missing required top-level fields)")
    if env["payloadType"] != payload_type:
        raise Invalid(f"payloadType is {env['payloadType']!r}, expected {payload_type!r}")
    sigs = env.get("signatures")
    if not isinstance(sigs, list) or len(sigs) != 1 or not isinstance(sigs[0], dict) or set(sigs[0]) != {"keyid", "sig"}:
        raise Invalid("expected exactly one signature entry with keyid and sig")
    want_keyid = fingerprint(public_key_hex)
    if sigs[0]["keyid"] != want_keyid:
        raise Invalid(f"signature keyid {sigs[0]['keyid']!r} does not match key fingerprint {want_keyid!r}")
    if not isinstance(env["payload"], str) or not isinstance(sigs[0]["sig"], str):
        raise Invalid("envelope payload and sig must be base64 strings")
    try:
        payload = base64.b64decode(env["payload"], validate=True)
        sig = base64.b64decode(sigs[0]["sig"], validate=True)
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex)).verify(sig, _pae(payload_type, payload))
    except (InvalidSignature, ValueError, TypeError) as e:
        raise Invalid(f"signature verification failed: {e or 'invalid signature'}") from None
    try:
        body = json.loads(payload)
    except ValueError:
        raise Invalid("payload is not valid JSON") from None
    if not isinstance(body, dict):
        raise Invalid("payload is not a JSON object")
    return body


def _parse_sig(signature_hex):
    if not isinstance(signature_hex, str):
        raise Invalid("drand signature must be a hex string")
    try:
        raw = bytes.fromhex(signature_hex.strip())
    except ValueError:
        raise Invalid(f"signature {signature_hex!r} is not valid hex") from None
    if len(raw) != 48:
        raise Invalid(f"signature length is {len(raw)} bytes, expected 48-byte BLS12-381 G1 signature")
    return raw.hex(), hashlib.sha256(raw).digest()


def parse_randomness(signature_hex):
    return _parse_sig(signature_hex)[1]


def seed_for(randomness, chain_head_hex, key_fp_hex, j):
    """Derive the deterministic seed for check j."""
    if not _is_hex64(chain_head_hex):
        raise Invalid(f"invalid chain_head_sha256 {chain_head_hex!r}")
    if not _is_hex64(key_fp_hex):
        raise Invalid(f"invalid key_fp {key_fp_hex!r}")
    if type(j) is not int or j < 1:
        raise Invalid(f"invalid check index j={j!r}")
    return hashlib.sha256(b"OVLLM-check-seed-v0" + randomness + bytes.fromhex(chain_head_hex) + bytes.fromhex(key_fp_hex) + j.to_bytes(8, "big")).digest()


def select(seed, n, k):
    """Pick k distinct segments out of n by rejection-sampled Fisher-Yates shuffle."""
    if not 1 <= k <= n:
        raise Invalid(f"cannot pick k={k} segments from n={n}")
    pool, ctr, out = list(range(n)), 0, []
    for _ in range(k):
        limit = (1 << 64) - ((1 << 64) % len(pool))
        while True:
            x = int.from_bytes(hashlib.sha256(b"OVLLM-check-select-v0" + seed + ctr.to_bytes(4, "big")).digest()[:8], "big")
            ctr += 1
            if x < limit:
                out.append(pool.pop(x % len(pool)))
                break
    return sorted(out)


def release_of(anchor_path):
    """Load release metadata and compute anchor_sha256."""
    path = Path(anchor_path)
    try:
        data = path.read_bytes()
        a = json.loads(data)
    except OSError as e:
        raise Invalid(f"cannot read anchor {path}: {e.strerror}") from None
    except ValueError:
        raise Invalid(f"anchor {path} is not valid JSON") from None
    if not isinstance(a, dict) or not {"chain_entries", "chain_head_sha256"} <= a.keys():
        raise Invalid(f"{path} is missing required anchor fields (chain_entries, chain_head_sha256)")
    if type(a["chain_entries"]) is not int or a["chain_entries"] < 2:
        raise Invalid(f"{path} has invalid chain_entries {a['chain_entries']!r}")
    if not _is_hex64(a["chain_head_sha256"]):
        raise Invalid(f"{path} has invalid chain_head_sha256 {a['chain_head_sha256']!r}")
    return {
        "dataset": a.get("dataset"),
        "run_path": a.get("path"),
        "anchor_sha256": hashlib.sha256(data).hexdigest(),
        "chain_entries": a["chain_entries"],
        "chain_head_sha256": a["chain_head_sha256"],
    }


def make_statement(release, challenge, results, checker_info, extra=None):
    """Construct an in-toto Statement v1 for an ovllm check receipt."""
    predicate = {"schema": RECEIPT_SCHEMA, "release": release, "challenge": challenge, "results": results, "checker": checker_info}
    if extra:
        predicate.update(extra)
    return {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {"name": "anchor.json", "digest": {"sha256": release["anchor_sha256"]}},
            {"name": "chain-head", "digest": {"sha256": release["chain_head_sha256"]}},
        ],
        "predicateType": PREDICATE_TYPE,
        "predicate": predicate,
    }


def _report_results(anchor_path, release, report_line, segments, outcome_override):
    ap = Path(anchor_path)
    heads = {release["chain_head_sha256"]}
    final_state = json.loads(ap.read_bytes()).get("final_state")
    if _is_hex64(final_state):
        heads.add(final_state)
    elif (ap.parent / "chain.jsonl").is_file():
        lines = [l for l in (ap.parent / "chain.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            last = json.loads(lines[-1])
            if hashlib.sha256(json.dumps(last, sort_keys=True).encode()).hexdigest() == release["chain_head_sha256"] and _is_hex64(last.get("state")):
                heads.add(last["state"])
    try:
        report = json.loads(report_line)
    except ValueError:
        raise Invalid("report line is not valid JSON") from None
    if not isinstance(report, dict):
        raise Invalid("report line must be a JSON object")
    if not isinstance(report.get("chain_head"), str) or report["chain_head"] not in heads:
        raise Invalid("report chain_head is missing or does not match release anchor")
    rep_result = report.get("result")
    if rep_result not in (None, "PASS", "FAIL"):
        raise Invalid(f"invalid report result {rep_result!r}")
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        raise Invalid("report checks field must be a list")
    got = {}
    for c in checks:
        if not isinstance(c, dict):
            raise Invalid("malformed check entry in report")
        if "segment" in c:
            seg = c["segment"]
            if not (isinstance(seg, list) and len(seg) == 2 and type(seg[0]) is int and type(seg[1]) is int):
                raise Invalid(f"malformed report segment entry {seg!r}")
            if type(c.get("match")) is not bool:
                raise Invalid(f"report segment {seg} must have boolean match, got {c.get('match')!r}")
            got[(seg[0], seg[1])] = c["match"]
        elif c.get("match", c.get("initialization", True)) is not True:
            raise Invalid(f"report has failing check: {c}")
    if set(got) != {(s, s + 1) for s in segments}:
        raise Invalid(f"report checked segments {sorted(s for s, _ in got)}, but drawn segments are {segments}")
    results = [{"segment": [s, s + 1], "outcome": outcome_override or ("MATCH" if got[(s, s + 1)] else "MISMATCH")} for s in segments]
    if rep_result == "FAIL" and all(r["outcome"] == "MATCH" for r in results):
        raise Invalid("cannot sign MATCH outcome from a report with result='FAIL'")
    return results, report


def keygen(out_path, allow_in_repo=False):
    """Generate an Ed25519 keypair and save as raw 32-byte seed and public key."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    out = Path(out_path).expanduser()
    pub = out.with_name(out.name + ".pub")
    if out.exists() or pub.exists():
        raise Invalid(f"{out if out.exists() else pub} already exists; refusing to overwrite")
    if not allow_in_repo:
        cur = out.resolve().parent
        while cur != cur.parent:
            if (cur / ".git").exists():
                raise Invalid(f"{out} is inside git repo at {cur}; use --allow-in-repo to override")
            cur = cur.parent
    out.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    raw_public = key.public_key().public_bytes_raw()
    fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(key.private_bytes_raw())
        pub.write_bytes(raw_public)
    except OSError as e:
        out.unlink(missing_ok=True)
        raise Invalid(f"failed writing keypair: {e}") from None
    pk_hex = raw_public.hex()
    return {"key_fp": fingerprint(pk_hex), "public_key": pk_hex}


def sign_receipt(key, anchor_path, round_num, signature_hex, segments=None, outcome=None,
                 j=1, m=1, k=1, code_commit="", stack=None, report_path=None):
    """Construct and sign a DSSE check receipt."""
    release = release_of(anchor_path)
    n = release["chain_entries"] - 1
    _check_bounds(round_num, j, m, k, n)
    if outcome is not None and outcome not in OUTCOMES:
        raise Invalid(f"unknown outcome {outcome!r}, expected one of {OUTCOMES}")
    pk_hex = public_hex(key)
    key_fp = fingerprint(pk_hex)
    sig_hex, rand_bytes = _parse_sig(signature_hex)
    derived = select(seed_for(rand_bytes, release["chain_head_sha256"], key_fp, j), n, k)
    if segments is None:
        segments = derived
    else:
        segs = [segments] if type(segments) is int else segments
        if not isinstance(segs, (list, tuple)) or not all(type(s) is int for s in segs):
            raise Invalid("segments must be an integer or list of integers")
        segments = sorted(segs)
        if segments != derived:
            raise Invalid(f"specified segments {segments} do not match derived segments {derived}")

    extra = {"code": {"repo": "AOSSIE-Org/OpenVerifiableLLM", "commit": code_commit}, "stack": stack or {},
             "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if report_path:
        try:
            lines = [l for l in Path(report_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        except (OSError, UnicodeDecodeError) as e:
            raise Invalid(f"cannot read report {report_path}: {e}") from None
        if not lines:
            raise Invalid(f"report {report_path} is empty")
        results, report = _report_results(anchor_path, release, lines[-1], segments, outcome)
        extra["stack"] = report.get("environment", extra["stack"])
        extra["local_report_sha256"] = hashlib.sha256(lines[-1].encode("utf-8")).hexdigest()
        t = report.get("time", time.time())
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise Invalid(f"invalid report timestamp {t!r}")
        try:
            extra["started"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
        except (TypeError, ValueError, OSError):
            raise Invalid(f"invalid report timestamp {t!r}") from None
    elif outcome is not None:
        results = [{"segment": [s, s + 1], "outcome": outcome} for s in segments]
    else:
        raise Invalid("must provide --report or an explicit --outcome")

    challenge = {"beacon_chain_hash": BEACON_CHAIN_HASH, "round": round_num, "signature": sig_hex,
                 "selection": SELECTION, "j": j, "m": m, "k": k, "previous_outcome": None}
    return seal(key, STATEMENT_TYPE, make_statement(release, challenge, results, {"key_fp": key_fp, "public_key": pk_hex}, extra))


def load_rounds(rounds_path):
    """Load a verified {round: signature_hex} mapping from JSON (supports beacon.py output)."""
    data = _read_json(rounds_path, "rounds file")
    if isinstance(data, dict) and "round" in data and "signature" in data and "rounds" not in data:
        data = [data]
    if isinstance(data, list):
        data = {str(x["round"]): x["signature"] for x in data if isinstance(x, dict) and "round" in x and "signature" in x}
    if isinstance(data, dict) and isinstance(data.get("rounds"), dict):
        data = data["rounds"]
    if not isinstance(data, dict):
        raise Invalid(f"rounds file {rounds_path} must be a JSON object")
    out = {}
    for k, v in data.items():
        sig = v.get("signature") if isinstance(v, dict) else v
        if isinstance(sig, str):
            out[str(k)] = "".join(sig.split()).lower()
    return out


def verify_receipt(envelope, anchor_path, rounds=None, allow_unverified_beacon=False):
    """Verify a check receipt envelope against an anchor file. Fails closed on any defect."""
    if not isinstance(envelope, dict) or not isinstance(envelope.get("payload"), str):
        raise Invalid("envelope has no payload field")
    try:
        claimed = json.loads(base64.b64decode(envelope["payload"], validate=True))
    except Exception as e:
        raise Invalid(f"cannot decode envelope payload: {e}") from None
    p = claimed.get("predicate") if isinstance(claimed, dict) else None
    checker = p.get("checker") if isinstance(p, dict) else None
    pk_hex = checker.get("public_key") if isinstance(checker, dict) else None
    if not _is_hex64(pk_hex):
        raise Invalid("receipt checker has no valid 32-byte public_key hex")

    st = open_envelope(envelope, STATEMENT_TYPE, pk_hex)
    if st.get("_type") != "https://in-toto.io/Statement/v1":
        raise Invalid(f"statement _type is {st.get('_type')!r}, expected in-toto Statement/v1")
    if st.get("predicateType") != PREDICATE_TYPE:
        raise Invalid(f"predicateType is {st.get('predicateType')!r}, expected {PREDICATE_TYPE!r}")
    pred = st.get("predicate")
    if not isinstance(pred, dict) or pred.get("schema") != RECEIPT_SCHEMA:
        raise Invalid("predicate schema is not ovllm.check-receipt/v0")
    release = release_of(anchor_path)
    if pred.get("release") != release:
        raise Invalid("receipt release metadata does not match the anchor file")
    expected_subjects = [{"name": "anchor.json", "digest": {"sha256": release["anchor_sha256"]}},
                         {"name": "chain-head", "digest": {"sha256": release["chain_head_sha256"]}}]
    if st.get("subject") != expected_subjects:
        raise Invalid(f"receipt subjects {st.get('subject')} do not match release digests {expected_subjects}")

    key_fp = fingerprint(pk_hex)
    if not isinstance(pred.get("checker"), dict) or pred["checker"].get("key_fp") != key_fp:
        raise Invalid("checker key_fp does not match public key fingerprint")
    ch = pred.get("challenge")
    if not isinstance(ch, dict):
        raise Invalid("challenge is not a JSON object")
    for field in ("round", "signature", "selection", "j", "m", "k"):
        if field not in ch:
            raise Invalid(f"challenge is missing required field {field!r}")
    if ch["selection"] != SELECTION:
        raise Invalid(f"selection algorithm is {ch['selection']!r}, expected {SELECTION!r}")
    if ch.get("beacon_chain_hash") != BEACON_CHAIN_HASH:
        raise Invalid(f"beacon_chain_hash is {ch.get('beacon_chain_hash')!r}, expected {BEACON_CHAIN_HASH!r}")

    n = release["chain_entries"] - 1
    j, m, k, rnd = ch["j"], ch["m"], ch["k"], ch["round"]
    _check_bounds(rnd, j, m, k, n)
    sig_norm, rand_bytes = _parse_sig(ch["signature"])
    beacon_verified = False
    if rounds is not None:
        if not isinstance(rounds, dict):
            raise Invalid("rounds must be a mapping of round -> signature hex")
        if str(rnd) in rounds:
            expected_sig = rounds[str(rnd)]
            if not isinstance(expected_sig, str) or "".join(expected_sig.split()).lower() != sig_norm:
                raise Invalid(f"drand signature for round {rnd} does not match verified beacon")
            beacon_verified = True
    if not beacon_verified and not allow_unverified_beacon:
        raise Invalid(f"beacon round {rnd} is not verified (supply --rounds or --allow-unverified-beacon)")

    expected_segments = select(seed_for(rand_bytes, release["chain_head_sha256"], key_fp, j), n, k)
    res = pred.get("results")
    if not isinstance(res, list) or len(res) != k:
        raise Invalid(f"receipt must report exactly k={k} results, got {len(res) if isinstance(res, list) else res}")
    reported = []
    for r in res:
        if not isinstance(r, dict) or "segment" not in r or "outcome" not in r:
            raise Invalid("malformed check result entry")
        seg = r["segment"]
        if not (isinstance(seg, list) and len(seg) == 2 and type(seg[0]) is int and type(seg[1]) is int and seg[1] == seg[0] + 1):
            raise Invalid(f"segment {seg} is not a valid [s, s+1] interval")
        reported.append(seg[0])
        if r["outcome"] not in OUTCOMES:
            raise Invalid(f"unknown outcome {r['outcome']!r}, expected one of {OUTCOMES}")
    if sorted(reported) != expected_segments:
        raise Invalid(f"reported segments {reported} do not match derived segments {expected_segments} for round {rnd}")

    return {"verdict": "VALID" if beacon_verified else "WELL_FORMED", "beacon_verified": beacon_verified,
            "envelope_id": hashlib.sha256(canonical(envelope)).hexdigest(), "checker_key_fp": key_fp,
            "round": rnd, "j": j, "m": m, "segments": reported, "results": res}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sk = sub.add_parser("keygen", help="Generate an Ed25519 keypair")
    sk.add_argument("--out", required=True); sk.add_argument("--allow-in-repo", action="store_true")
    for cmd, desc in (("derive", "Derive assigned segment(s)"), ("sign", "Sign check outcome into DSSE receipt")):
        s = sub.add_parser(cmd, help=desc)
        s.add_argument("--anchor", required=True); s.add_argument("--round", required=True, type=int)
        s.add_argument("--signature", required=True); s.add_argument("--j", type=int, default=1); s.add_argument("--k", type=int, default=1)
        if cmd == "derive":
            s.add_argument("--key-fp", required=True); s.add_argument("--quiet", action="store_true")
        else:
            s.add_argument("--key", required=True); s.add_argument("--segment", type=int, nargs="+")
            s.add_argument("--outcome", choices=OUTCOMES); s.add_argument("--report")
            s.add_argument("--m", type=int, default=1); s.add_argument("--code-commit", default=""); s.add_argument("--out")
    sv = sub.add_parser("verify", help="Verify a signed check receipt")
    sv.add_argument("receipt"); sv.add_argument("--anchor", required=True)
    sv.add_argument("--rounds"); sv.add_argument("--allow-unverified-beacon", action="store_true")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "keygen":
            print(json.dumps(keygen(a.out, a.allow_in_repo), indent=2))
        elif a.cmd == "derive":
            rel = release_of(a.anchor)
            _check_bounds(a.round, a.j, 1, a.k, rel["chain_entries"] - 1)
            segs = select(seed_for(parse_randomness(a.signature), rel["chain_head_sha256"], a.key_fp, a.j), rel["chain_entries"] - 1, a.k)
            print(" ".join(map(str, segs)) if a.quiet else json.dumps({"j": a.j, "round": a.round, "segments": segs}, indent=2))
        elif a.cmd == "sign":
            data = json.dumps(sign_receipt(load_key(a.key), a.anchor, a.round, a.signature, a.segment, a.outcome,
                                           a.j, a.m, a.k, a.code_commit, report_path=a.report), indent=2)
            if a.out:
                try: Path(a.out).write_text(data, encoding="utf-8")
                except OSError as e: raise Invalid(f"cannot write receipt {a.out}: {e}") from None
            else:
                print(data)
        elif a.cmd == "verify":
            if not Path(a.receipt).exists():
                raise Invalid(f"receipt file {a.receipt} not found")
            env = _read_json(a.receipt, "receipt")
            res = verify_receipt(env, a.anchor, rounds=load_rounds(a.rounds) if a.rounds else None,
                                 allow_unverified_beacon=a.allow_unverified_beacon)
            print(json.dumps(res, indent=2))
        return 0
    except Invalid as e:
        print(f"FAIL: {e}", file=sys.stderr); return 1


if __name__ == "__main__":
    sys.exit(main())
