"""CPU unit tests for signed check receipts (simple/receipt.py).

Tests key generation, DSSE sealing, in-toto statement verification,
and failure modes: wrong key, tampered fields, wrong segment for round,
mismatched release anchor, and malformed inputs.
"""
import base64
import json
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import receipt  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
MAIN_ANCHOR = FIXTURES / "simple-run-anchor.json"
FORK_ANCHOR = FIXTURES / "fork-anchor.json"
ROUNDS_FILE = FIXTURES / "drand_quicknet_rounds.json"

ROUNDS_DATA = json.loads(ROUNDS_FILE.read_text(encoding="utf-8"))
ROUNDS_MAP = {r: v["signature"] for r, v in ROUNDS_DATA["rounds"].items()}
SAMPLE_ROUND = 33803213
SAMPLE_SIG = ROUNDS_MAP[str(SAMPLE_ROUND)]


def make_key(path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    raw = key.private_bytes_raw()
    path.write_bytes(raw)
    path.with_name(path.name + ".pub").write_bytes(key.public_key().public_bytes_raw())
    return key


def test_keygen_creates_keys_and_refuses_overwrite(tmp_path):
    key_path = tmp_path / "test.key"
    res = receipt.main(["keygen", "--out", str(key_path), "--allow-in-repo"])
    assert res == 0
    assert key_path.exists()
    assert len(key_path.read_bytes()) == 32
    pub_path = tmp_path / "test.key.pub"
    assert pub_path.exists()
    assert len(pub_path.read_bytes()) == 32

    # Refuse overwrite via API and CLI
    with pytest.raises(receipt.Invalid, match="already exists"):
        receipt.keygen(str(key_path), allow_in_repo=True)
    assert receipt.main(["keygen", "--out", str(key_path), "--allow-in-repo"]) == 1


def test_keygen_refuses_inside_git_without_flag(tmp_path):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    key_path = tmp_path / "leak.key"
    with pytest.raises(receipt.Invalid, match="inside git repo"):
        receipt.keygen(str(key_path), allow_in_repo=False)
    assert receipt.main(["keygen", "--out", str(key_path)]) == 1


def test_sign_and_verify_valid_receipt(tmp_path):
    key_file = tmp_path / "checker.key"
    key = make_key(key_file)

    env = receipt.sign_receipt(
        key=key,
        anchor_path=MAIN_ANCHOR,
        round_num=SAMPLE_ROUND,
        signature_hex=SAMPLE_SIG,
        outcome="MATCH"
    )

    res = receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)
    assert res["verdict"] == "VALID"
    assert res["beacon_verified"] is True
    assert res["round"] == SAMPLE_ROUND
    assert res["results"][0]["outcome"] == "MATCH"
    assert len(res["segments"]) == 1


def test_verify_rejects_wrong_key(tmp_path):
    key_a = make_key(tmp_path / "a.key")
    key_b = make_key(tmp_path / "b.key")

    env = receipt.sign_receipt(
        key=key_a,
        anchor_path=MAIN_ANCHOR,
        round_num=SAMPLE_ROUND,
        signature_hex=SAMPLE_SIG,
        outcome="MATCH"
    )

    # Tamper: replace checker public_key with key_b, keeping key_a's signature
    payload = json.loads(base64.b64decode(env["payload"]))
    payload["predicate"]["checker"]["public_key"] = receipt.public_hex(key_b)
    payload["predicate"]["checker"]["key_fp"] = receipt.fingerprint(receipt.public_hex(key_b))
    tampered_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    env["payload"] = base64.b64encode(tampered_bytes).decode("ascii")
    env["signatures"][0]["keyid"] = receipt.fingerprint(receipt.public_hex(key_b))

    with pytest.raises(receipt.Invalid, match="signature verification failed"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_verify_rejects_changed_payload_field(tmp_path):
    key = make_key(tmp_path / "checker.key")
    env = receipt.sign_receipt(
        key=key,
        anchor_path=MAIN_ANCHOR,
        round_num=SAMPLE_ROUND,
        signature_hex=SAMPLE_SIG,
        outcome="MISMATCH"
    )

    # Tamper with payload: change outcome to MATCH without updating signature
    payload = json.loads(base64.b64decode(env["payload"]))
    payload["predicate"]["results"][0]["outcome"] = "MATCH"
    tampered_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    env["payload"] = base64.b64encode(tampered_bytes).decode("ascii")

    with pytest.raises(receipt.Invalid, match="signature verification failed"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_verify_rejects_wrong_segment_for_round(tmp_path):
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)

    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    rand_bytes = receipt.parse_randomness(SAMPLE_SIG)
    derived_segs = receipt.select(receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1), n, 1)

    # Deliberately sign for a different segment
    wrong_seg = (derived_segs[0] + 5) % n
    with pytest.raises(receipt.Invalid, match="do not match derived segments"):
        receipt.sign_receipt(
            key=key,
            anchor_path=MAIN_ANCHOR,
            round_num=SAMPLE_ROUND,
            signature_hex=SAMPLE_SIG,
            segments=[wrong_seg]
        )

    # Construct envelope with wrong segment directly, signed by key
    challenge = {
        "beacon_chain_hash": receipt.BEACON_CHAIN_HASH,
        "round": SAMPLE_ROUND,
        "signature": SAMPLE_SIG,
        "selection": receipt.SELECTION,
        "j": 1,
        "m": 1,
        "k": 1,
        "previous_outcome": None
    }
    stmt = receipt.make_statement(
        rel,
        challenge,
        [{"segment": [wrong_seg, wrong_seg + 1], "outcome": "MATCH"}],
        {"key_fp": key_fp, "public_key": pk_hex}
    )
    env = receipt.seal(key, receipt.STATEMENT_TYPE, stmt)

    with pytest.raises(receipt.Invalid, match="do not match derived segments"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_verify_rejects_mismatched_anchor(tmp_path):
    key = make_key(tmp_path / "checker.key")
    env = receipt.sign_receipt(
        key=key,
        anchor_path=MAIN_ANCHOR,
        round_num=SAMPLE_ROUND,
        signature_hex=SAMPLE_SIG,
        outcome="MATCH"
    )

    with pytest.raises(receipt.Invalid, match="receipt release metadata does not match"):
        receipt.verify_receipt(env, FORK_ANCHOR, rounds=ROUNDS_MAP)


def test_sign_rejects_invalid_bounds(tmp_path):
    key = make_key(tmp_path / "checker.key")
    with pytest.raises(receipt.Invalid, match="invalid bounds"):
        receipt.sign_receipt(
            key=key,
            anchor_path=MAIN_ANCHOR,
            round_num=SAMPLE_ROUND,
            signature_hex=SAMPLE_SIG,
            m=0
        )


def test_verify_rejects_unknown_outcome(tmp_path):
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    rand_bytes = receipt.parse_randomness(SAMPLE_SIG)
    seg = receipt.select(receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1), n, 1)[0]

    challenge = {
        "beacon_chain_hash": receipt.BEACON_CHAIN_HASH,
        "round": SAMPLE_ROUND,
        "signature": SAMPLE_SIG,
        "selection": receipt.SELECTION,
        "j": 1,
        "m": 1,
        "k": 1,
        "previous_outcome": None
    }
    stmt = receipt.make_statement(
        rel,
        challenge,
        [{"segment": [seg, seg + 1], "outcome": "BOGUS"}],
        {"key_fp": key_fp, "public_key": pk_hex}
    )
    env = receipt.seal(key, receipt.STATEMENT_TYPE, stmt)
    with pytest.raises(receipt.Invalid, match="unknown outcome"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_verify_rejects_bool_parameters(tmp_path):
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    rand_bytes = receipt.parse_randomness(SAMPLE_SIG)
    seg = receipt.select(receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1), n, 1)[0]

    challenge = {
        "beacon_chain_hash": receipt.BEACON_CHAIN_HASH,
        "round": SAMPLE_ROUND,
        "signature": SAMPLE_SIG,
        "selection": receipt.SELECTION,
        "j": True,
        "m": 1,
        "k": 1,
        "previous_outcome": None
    }
    stmt = receipt.make_statement(
        rel,
        challenge,
        [{"segment": [seg, seg + 1], "outcome": "MATCH"}],
        {"key_fp": key_fp, "public_key": pk_hex}
    )
    env = receipt.seal(key, receipt.STATEMENT_TYPE, stmt)
    with pytest.raises(receipt.Invalid, match="must be integers"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_verify_rejects_wrong_beacon_chain_hash(tmp_path):
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    rand_bytes = receipt.parse_randomness(SAMPLE_SIG)
    seg = receipt.select(receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1), n, 1)[0]

    challenge = {
        "beacon_chain_hash": "0" * 64,
        "round": SAMPLE_ROUND,
        "signature": SAMPLE_SIG,
        "selection": receipt.SELECTION,
        "j": 1,
        "m": 1,
        "k": 1,
        "previous_outcome": None
    }
    stmt = receipt.make_statement(
        rel,
        challenge,
        [{"segment": [seg, seg + 1], "outcome": "MATCH"}],
        {"key_fp": key_fp, "public_key": pk_hex}
    )
    env = receipt.seal(key, receipt.STATEMENT_TYPE, stmt)
    with pytest.raises(receipt.Invalid, match="beacon_chain_hash"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_verify_rejects_unverified_or_grinded_randomness(tmp_path):
    """Regression: grinding random 48-byte hex with round=1 to hit segment 5 must NOT return VALID."""
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1

    # Grind a fake 48-byte signature until it selects segment 5
    fake_sig = None
    for i in range(500):
        candidate = (i.to_bytes(48, "big")).hex()
        rand_bytes = receipt.parse_randomness(candidate)
        if receipt.select(receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1), n, 1) == [5]:
            fake_sig = candidate
            break
    assert fake_sig is not None

    env = receipt.sign_receipt(
        key=key,
        anchor_path=MAIN_ANCHOR,
        round_num=1,
        signature_hex=fake_sig,
        outcome="MATCH"
    )

    # Default verification fails closed when no verified round is provided
    with pytest.raises(receipt.Invalid, match="not verified"):
        receipt.verify_receipt(env, MAIN_ANCHOR)

    # Verification against real known rounds also fails closed
    with pytest.raises(receipt.Invalid, match="not verified"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)

    # Even if the round number exists in ROUNDS_MAP, mismatched signature fails
    env_real_round = receipt.sign_receipt(
        key=key,
        anchor_path=MAIN_ANCHOR,
        round_num=SAMPLE_ROUND,
        signature_hex=fake_sig,
        outcome="MATCH"
    )
    with pytest.raises(receipt.Invalid, match="does not match verified beacon"):
        receipt.verify_receipt(env_real_round, MAIN_ANCHOR, rounds=ROUNDS_MAP)

    # With allow_unverified_beacon=True, verdict is WELL_FORMED (never VALID)
    res = receipt.verify_receipt(env, MAIN_ANCHOR, allow_unverified_beacon=True)
    assert res["verdict"] == "WELL_FORMED"
    assert res["beacon_verified"] is False


def test_verify_rejects_arbitrary_32_byte_randomness(tmp_path):
    key = make_key(tmp_path / "checker.key")
    with pytest.raises(receipt.Invalid, match="expected 48-byte BLS12-381 G1 signature"):
        receipt.sign_receipt(
            key=key,
            anchor_path=MAIN_ANCHOR,
            round_num=SAMPLE_ROUND,
            signature_hex="aa" * 32,
            outcome="MATCH"
        )


def test_sign_requires_report_or_explicit_outcome(tmp_path):
    key = make_key(tmp_path / "checker.key")
    with pytest.raises(receipt.Invalid, match="must provide --report or an explicit --outcome"):
        receipt.sign_receipt(
            key=key,
            anchor_path=MAIN_ANCHOR,
            round_num=SAMPLE_ROUND,
            signature_hex=SAMPLE_SIG
        )


def test_sign_with_local_report(tmp_path):
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)

    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    rand_bytes = receipt.parse_randomness(SAMPLE_SIG)
    derived = receipt.select(receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1), n, 1)[0]

    report_file = tmp_path / "local-verifications.jsonl"
    report_entry = {
        "time": 1730000000,
        "environment": {"gpu": "NVIDIA GeForce RTX 5090", "torch": "2.8.0+cu128"},
        "chain_head": rel["chain_head_sha256"],
        "checks": [{"segment": [derived, derived + 1], "match": True}],
        "result": "PASS"
    }
    report_file.write_text(json.dumps(report_entry) + "\n", encoding="utf-8")

    env = receipt.sign_receipt(
        key=key,
        anchor_path=MAIN_ANCHOR,
        round_num=SAMPLE_ROUND,
        signature_hex=SAMPLE_SIG,
        report_path=report_file
    )

    verified = receipt.verify_receipt(env, MAIN_ANCHOR, rounds=ROUNDS_MAP)
    assert verified["verdict"] == "VALID"
    assert verified["beacon_verified"] is True
    assert verified["results"][0]["outcome"] == "MATCH"

    # Now verify with a mismatched check in report (same anchor chain_head, wrong segment)
    bad_report = tmp_path / "bad.jsonl"
    bad_report.write_text(json.dumps({
        "chain_head": rel["chain_head_sha256"],
        "checks": [{"segment": [derived + 1, derived + 2], "match": True}]
    }) + "\n", encoding="utf-8")
    with pytest.raises(receipt.Invalid, match="report checked segments"):
        receipt.sign_receipt(
            key=key,
            anchor_path=MAIN_ANCHOR,
            round_num=SAMPLE_ROUND,
            signature_hex=SAMPLE_SIG,
            report_path=bad_report
        )

    # Real ovl.py reports store anchor final_state in chain_head
    main_final_state = json.loads(MAIN_ANCHOR.read_text(encoding="utf-8"))["final_state"]
    state_report = tmp_path / "state_report.jsonl"
    state_report.write_text(json.dumps({
        "time": 1730000001,
        "chain_head": main_final_state,
        "checks": [{"segment": [derived, derived + 1], "match": True}],
    }) + "\n", encoding="utf-8")
    env_state = receipt.sign_receipt(
        key=key, anchor_path=MAIN_ANCHOR, round_num=SAMPLE_ROUND,
        signature_hex=SAMPLE_SIG, report_path=state_report,
    )
    assert receipt.verify_receipt(env_state, MAIN_ANCHOR, rounds=ROUNDS_MAP)["verdict"] == "VALID"

    # Missing or foreign-release chain_head in report must be rejected without importing results
    for label, foreign_head in (
        ("missing", None),
        ("fork", json.loads(FORK_ANCHOR.read_text(encoding="utf-8"))["chain_head_sha256"]),
    ):
        bad_id_report = tmp_path / f"bad_id_{label}.jsonl"
        payload = {"checks": [{"segment": [derived, derived + 1], "match": True}]}
        if foreign_head is not None:
            payload["chain_head"] = foreign_head
        bad_id_report.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        with pytest.raises(receipt.Invalid, match="report chain_head"):
            receipt.sign_receipt(
                key=key, anchor_path=MAIN_ANCHOR, round_num=SAMPLE_ROUND,
                signature_hex=SAMPLE_SIG, report_path=bad_id_report,
            )


def test_verify_rejects_malformed_checker_and_segment_endpoints(tmp_path):
    key = make_key(tmp_path / "checker.key")
    pk_hex = receipt.public_hex(key)
    key_fp = receipt.fingerprint(pk_hex)
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    seg = receipt.select(receipt.seed_for(receipt.parse_randomness(SAMPLE_SIG), rel["chain_head_sha256"], key_fp, 1), n, 1)[0]

    # Signed envelope with non-dict checker (e.g. "checker": null) must raise Invalid, not AttributeError
    null_checker_env = receipt.seal(
        key,
        receipt.STATEMENT_TYPE,
        {
            "_type": "https://in-toto.io/Statement/v1",
            "predicateType": receipt.PREDICATE_TYPE,
            "predicate": {"schema": receipt.RECEIPT_SCHEMA, "checker": None},
        },
    )
    with pytest.raises(receipt.Invalid, match="no valid 32-byte public_key"):
        receipt.verify_receipt(null_checker_env, MAIN_ANCHOR, rounds=ROUNDS_MAP)

    # Signed receipts with non-int segment endpoints (None / bool / str) must raise Invalid, not TypeError
    challenge = {
        "beacon_chain_hash": receipt.BEACON_CHAIN_HASH,
        "round": SAMPLE_ROUND,
        "signature": SAMPLE_SIG,
        "selection": receipt.SELECTION,
        "j": 1,
        "m": 1,
        "k": 1,
        "previous_outcome": None,
    }
    for bad_seg in ([None, 1], [False, True], [str(seg), str(seg + 1)]):
        stmt = receipt.make_statement(
            rel, challenge, [{"segment": bad_seg, "outcome": "MATCH"}],
            {"key_fp": key_fp, "public_key": pk_hex},
        )
        bad_env = receipt.seal(key, receipt.STATEMENT_TYPE, stmt)
        with pytest.raises(receipt.Invalid, match="not a valid"):
            receipt.verify_receipt(bad_env, MAIN_ANCHOR, rounds=ROUNDS_MAP)


def test_derive_deterministic():
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    rand_bytes = receipt.parse_randomness(SAMPLE_SIG)
    key_fp = "0" * 64

    # Independently computed fixed protocol vectors for ovllm-select-v0
    # (simple-run-anchor, drand quicknet round 33803213, key_fp=00..00, j=1)
    seed = receipt.seed_for(rand_bytes, rel["chain_head_sha256"], key_fp, 1)
    assert seed.hex() == "b2e6947dd028354e220d682846c40f84b87406a2b13c3c8fdf1ef2a9ea1fba25"
    assert receipt.select(seed, n, 1) == [2]
    assert receipt.select(seed, n, 3) == [2, 4, 27]


def test_cli_roundtrip(tmp_path):
    key_path = tmp_path / "cli.key"
    receipt_path = tmp_path / "receipt.json"

    # 1. keygen
    r1 = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "keygen", "--out", str(key_path), "--allow-in-repo"
    ], capture_output=True, text=True, check=True)
    key_info = json.loads(r1.stdout)
    assert "key_fp" in key_info

    # 2. derive
    r2 = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "derive", "--anchor", str(MAIN_ANCHOR),
        "--key-fp", key_info["key_fp"],
        "--round", str(SAMPLE_ROUND),
        "--signature", SAMPLE_SIG,
        "--quiet"
    ], capture_output=True, text=True, check=True)
    seg_str = r2.stdout.strip()
    assert seg_str.isdigit()

    # 3. sign
    subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "sign", "--key", str(key_path),
        "--anchor", str(MAIN_ANCHOR),
        "--round", str(SAMPLE_ROUND),
        "--signature", SAMPLE_SIG,
        "--outcome", "MATCH",
        "--out", str(receipt_path)
    ], capture_output=True, text=True, check=True)
    assert receipt_path.exists()

    # 4. verify with --rounds returns VALID
    r4 = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "verify", str(receipt_path),
        "--anchor", str(MAIN_ANCHOR),
        "--rounds", str(ROUNDS_FILE)
    ], capture_output=True, text=True, check=True)
    v_out = json.loads(r4.stdout)
    assert v_out["verdict"] == "VALID"
    assert v_out["beacon_verified"] is True
    assert v_out["checker_key_fp"] == key_info["key_fp"]

    # 4b. verify without --rounds fails closed by default
    r4_unverified = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "verify", str(receipt_path),
        "--anchor", str(MAIN_ANCHOR)
    ], capture_output=True, text=True)
    assert r4_unverified.returncode == 1
    assert "not verified" in r4_unverified.stderr

    # 4c. verify with --allow-unverified-beacon returns WELL_FORMED (not VALID)
    r4_well = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "verify", str(receipt_path),
        "--anchor", str(MAIN_ANCHOR),
        "--allow-unverified-beacon"
    ], capture_output=True, text=True, check=True)
    w_out = json.loads(r4_well.stdout)
    assert w_out["verdict"] == "WELL_FORMED"
    assert w_out["beacon_verified"] is False

    # 5. verify rejects corrupt JSON cleanly (exit 1, no traceback)
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("{not json", encoding="utf-8")
    r5 = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "verify", str(bad_file),
        "--anchor", str(MAIN_ANCHOR)
    ], capture_output=True, text=True)
    assert r5.returncode == 1
    assert "FAIL:" in r5.stderr
    assert "Traceback" not in r5.stderr

    # 6. derive rejects invalid key-fp cleanly
    r6 = subprocess.run([
        sys.executable, str(ROOT / "simple" / "receipt.py"),
        "derive", "--anchor", str(MAIN_ANCHOR),
        "--key-fp", "not-hex",
        "--round", str(SAMPLE_ROUND),
        "--signature", SAMPLE_SIG
    ], capture_output=True, text=True)
    assert r6.returncode == 1
    assert "FAIL:" in r6.stderr
    assert "Traceback" not in r6.stderr


def test_seal_and_canonical_handle_utf8_consistently(tmp_path):
    key_info = receipt.keygen(tmp_path / "k.key", allow_in_repo=True)
    key = receipt.load_key(tmp_path / "k.key")
    body = {"comment": "café", "key_fp": key_info["key_fp"]}
    env = receipt.seal(key, receipt.STATEMENT_TYPE, body)
    assert receipt.open_envelope(env, receipt.STATEMENT_TYPE, key_info["public_key"]) == body
    assert receipt.canonical(body) == receipt.json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_sign_rejects_bool_or_non_int_segments(tmp_path):
    key = receipt.load_key(tmp_path / "k.key") if (tmp_path / "k.key").exists() else None
    if key is None:
        receipt.keygen(tmp_path / "k.key", allow_in_repo=True)
        key = receipt.load_key(tmp_path / "k.key")
    for bad in ([True], "1", [1.5]):
        with pytest.raises(receipt.Invalid, match="segments"):
            receipt.sign_receipt(
                key, MAIN_ANCHOR, SAMPLE_ROUND, SAMPLE_SIG,
                segments=bad, outcome="MATCH",
            )


def test_verify_normalizes_drand_signature_case(tmp_path):
    receipt.keygen(tmp_path / "k.key", allow_in_repo=True)
    key = receipt.load_key(tmp_path / "k.key")
    env = receipt.sign_receipt(key, MAIN_ANCHOR, SAMPLE_ROUND, SAMPLE_SIG.upper(), outcome="MATCH")
    res = receipt.verify_receipt(env, MAIN_ANCHOR, rounds={str(SAMPLE_ROUND): SAMPLE_SIG.lower()})
    assert res["verdict"] == "VALID"
    with pytest.raises(receipt.Invalid, match="not verified"):
        receipt.verify_receipt(env, MAIN_ANCHOR, rounds={})


def test_hardened_report_beacon_round_and_keygen(tmp_path):
    info = receipt.keygen(tmp_path / "k.key", allow_in_repo=True)
    key = receipt.load_key(tmp_path / "k.key")
    rel = receipt.release_of(MAIN_ANCHOR)
    n = rel["chain_entries"] - 1
    seg = receipt.select(receipt.seed_for(receipt.parse_randomness(SAMPLE_SIG), rel["chain_head_sha256"], info["key_fp"], 1), n, 1)[0]

    # Fail closed on FAIL report or failed non-segment checks when signing MATCH
    for bad in (
        {"chain_head": rel["chain_head_sha256"], "checks": [{"initialization": False}, {"segment": [seg, seg + 1], "match": True}], "result": "FAIL"},
        {"chain_head": rel["chain_head_sha256"], "checks": [{"segment": [seg, seg + 1], "match": True}], "result": "FAIL"},
        {"chain_head": rel["chain_head_sha256"], "checks": [{"segment": [seg, seg + 1], "match": None}], "result": "FAIL"},
    ):
        p = tmp_path / "bad_rep.jsonl"
        p.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with pytest.raises(receipt.Invalid):
            receipt.sign_receipt(key, MAIN_ANCHOR, SAMPLE_ROUND, SAMPLE_SIG, report_path=p)

    # Genuine MISMATCH report still signs MISMATCH cleanly
    mis_p = tmp_path / "mis.jsonl"
    mis_p.write_text(json.dumps({"chain_head": rel["chain_head_sha256"], "checks": [{"segment": [seg, seg + 1], "match": False}], "result": "FAIL"}) + "\n", encoding="utf-8")
    env_mis = receipt.sign_receipt(key, MAIN_ANCHOR, SAMPLE_ROUND, SAMPLE_SIG, report_path=mis_p)
    assert receipt.verify_receipt(env_mis, MAIN_ANCHOR, rounds=ROUNDS_MAP)["results"][0]["outcome"] == "MISMATCH"

    # Single-round beacon.py format and spaced hex in rounds.json work
    spaced = " ".join(SAMPLE_SIG[i:i + 2] for i in range(0, len(SAMPLE_SIG), 2))
    b_file = tmp_path / "beacon_round.json"
    b_file.write_text(json.dumps({"round": SAMPLE_ROUND, "signature": spaced}), encoding="utf-8")
    env_ok = receipt.sign_receipt(key, MAIN_ANCHOR, SAMPLE_ROUND, SAMPLE_SIG, outcome="MATCH")
    assert receipt.verify_receipt(env_ok, MAIN_ANCHOR, rounds=receipt.load_rounds(b_file))["verdict"] == "VALID"

    # derive rejects round <= 0 cleanly via exit 1
    assert receipt.main(["derive", "--anchor", str(MAIN_ANCHOR), "--key-fp", info["key_fp"], "--round", "0", "--signature", SAMPLE_SIG]) == 1

    # keygen refuses if .pub already exists
    (tmp_path / "k2.key.pub").write_bytes(b"existing")
    with pytest.raises(receipt.Invalid, match="already exists"):
        receipt.keygen(tmp_path / "k2.key", allow_in_repo=True)
    assert not (tmp_path / "k2.key").exists()
