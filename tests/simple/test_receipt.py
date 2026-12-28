"""CPU tests for simple/receipt.py: sign and verify check receipts for the released run's anchor."""
import base64
import hashlib
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import receipt  # noqa: E402

ANCHOR = Path(__file__).resolve().parent / "fixtures" / "simple-run-anchor.json"
ROUND = 33803213
SIG = "96e8f240423fbf4413bc2b4307c21997415c54fcd4a41e7bb0737725f983677179567037f503ddea716ada317e63a845"
SIG_NEXT_ROUND = "8cde408717873190727ec905e584cadeaf2e80cf93805d5e3b9cc6878ccef4c57ebcb0a320bf907b8f554d5589bd543a"
ROUNDS = {str(ROUND): SIG}


def drawn(key):
    head = receipt.release_of(ANCHOR)["chain_head_sha256"]
    fp = receipt.fingerprint(receipt.public_hex(key))
    return receipt.select(receipt.seed_for(hashlib.sha256(bytes.fromhex(SIG)).digest(), head, fp, 1), 37, 1)


def report(tmp_path, segments, match=True, chain_head=None, anchor=True, timestamps=True):
    """The last line `ovl.py verify` appends to local-verifications.jsonl. anchor=False is a report made
    with --no-anchor, which has no anchor check; timestamps=False is one made with --no-timestamps."""
    when = "Oct 20 14:38:43 2026 GMT"
    checked = [{"anchor": "RUN/anchor.json", "match": True,
                "timestamps": {"freetsa": when, "digicert": when} if timestamps else None}] if anchor else []
    line = {"time": 0, "environment": {"gpu": "NVIDIA GeForce RTX 5090"}, "result": "PASS" if match else "FAIL",
            "chain_head": chain_head or json.loads(ANCHOR.read_text())["final_state"],
            "checks": checked + [{"initialization": True}] + [{"segment": [s, s + 1], "match": match} for s in segments]}
    path = tmp_path / "local-verifications.jsonl"
    path.write_text(json.dumps(line) + "\n")
    return path


def statement(env):
    return json.loads(base64.b64decode(env["payload"]))


@pytest.fixture
def key():
    return Ed25519PrivateKey.generate()


def test_selection_is_pinned():
    head = receipt.release_of(ANCHOR)["chain_head_sha256"]
    seed = receipt.seed_for(hashlib.sha256(bytes.fromhex(SIG)).digest(), head, "00" * 32, 1)
    assert receipt.select(seed, 37, 3) == [2, 4, 27]


def test_signed_receipt_verifies(key, tmp_path):
    env = receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key)))
    got = receipt.verify_receipt(env, ANCHOR, rounds=ROUNDS)
    assert (got["verdict"], got["results"]) == ("VALID", [{"segment": [drawn(key)[0], drawn(key)[0] + 1], "outcome": "MATCH"}])
    assert receipt.verify_receipt(env, ANCHOR, allow_unverified_beacon=True)["verdict"] == "WELL_FORMED"
    with pytest.raises(receipt.Invalid, match="not in the rounds file"):
        receipt.verify_receipt(env, ANCHOR)
    env = receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key), match=False))
    assert receipt.verify_receipt(env, ANCHOR, rounds=ROUNDS)["results"][0]["outcome"] == "MISMATCH"


def test_receipt_signed_by_another_key_fails(key, tmp_path):
    env = receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key)))
    forged = receipt.seal(Ed25519PrivateKey.generate(), receipt.STATEMENT_TYPE, statement(env))
    with pytest.raises(receipt.Invalid, match="keyid"):
        receipt.verify_receipt(forged, ANCHOR, rounds=ROUNDS)


def test_changed_field_fails(key, tmp_path):
    env = receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key), match=False))
    st = statement(env)
    st["predicate"]["results"][0]["outcome"] = "MATCH"
    env["payload"] = base64.b64encode(receipt.canonical(st)).decode()
    with pytest.raises(receipt.Invalid, match="signature verification failed"):
        receipt.verify_receipt(env, ANCHOR, rounds=ROUNDS)


def test_segment_the_round_did_not_draw_fails(key, tmp_path):
    st = statement(receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key))))
    s = (drawn(key)[0] + 1) % 37
    st["predicate"]["results"] = [{"segment": [s, s + 1], "outcome": "MATCH"}]
    with pytest.raises(receipt.Invalid, match="for the segments round"):
        receipt.verify_receipt(receipt.seal(key, receipt.STATEMENT_TYPE, st), ANCHOR, rounds=ROUNDS)


@pytest.mark.parametrize("change, why", [
    (lambda st, p: st.update(_type="x"), "not a check receipt for this anchor"),
    (lambda st, p: st.update(predicateType="x"), "not a check receipt for this anchor"),
    (lambda st, p: st.update(subject=[]), "not a check receipt for this anchor"),
    (lambda st, p: p.update(schema="x"), "not a check receipt for this anchor"),
    (lambda st, p: p["release"].update(anchor_sha256="0" * 64), "not a check receipt for this anchor"),
    (lambda st, p: p["checker"].update(key_fp="0" * 64), "unknown key fingerprint"),
    (lambda st, p: p["challenge"].update(beacon_chain_hash="0" * 64), "unknown key fingerprint, beacon"),
    (lambda st, p: p["challenge"].update(selection="x"), "unknown key fingerprint, beacon or selection"),
    (lambda st, p: p["challenge"].update(j=0), "bad round"),
    (lambda st, p: p["challenge"].update(j=2**64), "bad round"),  # seed_for packs j in 8 bytes
    (lambda st, p: p["challenge"].update(j=True), "bad round"),
    (lambda st, p: p["challenge"].update(round=2**64), "bad round"),
    (lambda st, p: p["challenge"].update(signature=SIG[:-2]), "47 bytes"),
    (lambda st, p: p["challenge"].pop("k"), "malformed"),
    (lambda st, p: p["results"][0].update(outcome="PASS"), "for the segments round"),
    (lambda st, p: p["results"][0].update(segment=[float(x) for x in p["results"][0]["segment"]]), "for the segments round"),
    (lambda st, p: p["results"].append({"segment": [0, 1], "outcome": "SKIPPED"}), "for the segments round"),
])
def test_a_wrong_field_fails_even_if_the_signature_is_right(key, tmp_path, change, why):
    st = statement(receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key))))
    change(st, st["predicate"])
    with pytest.raises(receipt.Invalid, match=why):
        receipt.verify_receipt(receipt.seal(key, receipt.STATEMENT_TYPE, st), ANCHOR, rounds=ROUNDS)


def test_rounds_file_with_another_signature_fails(key, tmp_path):
    env = receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key)))
    with pytest.raises(receipt.Invalid, match="differs from the rounds file"):
        receipt.verify_receipt(env, ANCHOR, rounds={str(ROUND): SIG_NEXT_ROUND})


def test_sign_refuses_a_report_for_another_run_or_segment(key, tmp_path):
    with pytest.raises(receipt.Invalid, match="not for this release"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key), chain_head="0" * 64))
    with pytest.raises(receipt.Invalid, match="but the round drew"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, [(drawn(key)[0] + 1) % 37]))
    with pytest.raises(receipt.Invalid, match="but the round drew"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key), match="yes"))
    failed_elsewhere = report(tmp_path, drawn(key))
    failed_elsewhere.write_text(failed_elsewhere.read_text().replace('"PASS"', '"FAIL"'))
    with pytest.raises(receipt.Invalid, match="other than the drawn segments"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, failed_elsewhere)


def test_sign_refuses_a_report_that_skipped_the_anchor_or_its_timestamps(key, tmp_path):
    with pytest.raises(receipt.Invalid, match="cannot cover verify --no-anchor"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key), anchor=False))
    with pytest.raises(receipt.Invalid, match="cannot cover verify --no-timestamps"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, drawn(key), timestamps=False))


def test_cli_keygen_derive_sign_verify(tmp_path, capsys):
    assert receipt.main(["keygen", "--out", str(tmp_path / "checker.key")]) == 0
    fp = json.loads(capsys.readouterr().out)["key_fp"]
    args = ["--anchor", str(ANCHOR), "--round", str(ROUND), "--signature", SIG]
    assert receipt.main(["derive", "--key-fp", fp, *args]) == 0
    segments = json.loads(capsys.readouterr().out)["segments"]
    rounds, out = tmp_path / "rounds.json", tmp_path / "receipt.json"
    rounds.write_text(json.dumps(ROUNDS))
    sign = ["sign", "--key", str(tmp_path / "checker.key"), "--report", str(report(tmp_path, segments)), *args, "--out"]
    assert receipt.main([*sign, str(tmp_path / "no folder" / "receipt.json")]) == 1
    assert receipt.main([*sign, str(out)]) == 0
    assert receipt.main(["verify", str(out), "--anchor", str(ANCHOR), "--rounds", str(rounds)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "VALID"
    # A valid receipt can report a failed replay: verify still says VALID and exits 0, as simple/README.md shows.
    failed = tmp_path / "receipt-mismatch.json"
    assert receipt.main(["sign", "--key", str(tmp_path / "checker.key"),
                         "--report", str(report(tmp_path, segments, match=False)), *args, "--out", str(failed)]) == 0
    assert receipt.main(["verify", str(failed), "--anchor", str(ANCHOR), "--rounds", str(rounds)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert (got["verdict"], [r["outcome"] for r in got["results"]]) == ("VALID", ["MISMATCH"])
    # The four rows of the table in simple/README.md: only a round in the rounds file gives VALID.
    missing, other = tmp_path / "missing.json", tmp_path / "other.json"
    missing.write_text(json.dumps({str(ROUND + 1): SIG}))
    other.write_text(json.dumps({str(ROUND): "11" * 48}))
    allow = ["--allow-unverified-beacon"]
    for extra, code, says in ((["--rounds", str(rounds), *allow], 0, "VALID"),
                              ([], 1, "is not in the rounds file"),
                              (["--rounds", str(missing)], 1, "is not in the rounds file"),
                              (allow, 0, "WELL_FORMED"),
                              (["--rounds", str(missing), *allow], 0, "WELL_FORMED"),
                              (["--rounds", str(other)], 1, "differs from the rounds file"),
                              (["--rounds", str(other), *allow], 1, "differs from the rounds file")):
        assert receipt.main(["verify", str(out), "--anchor", str(ANCHOR), *extra]) == code
        got = capsys.readouterr()
        assert json.loads(got.out)["verdict"] == says if code == 0 else says in got.err
    for name in ("checker.key", "checker.key.pub"):  # keygen never overwrites a key, even if its other half is gone
        assert receipt.main(["keygen", "--out", str(tmp_path / "checker.key")]) == 1
        (tmp_path / name).rename(tmp_path / f"{name}.moved")
        assert receipt.main(["keygen", "--out", str(tmp_path / "checker.key")]) == 1
        (tmp_path / f"{name}.moved").rename(tmp_path / name)


def test_campaign_positions_cover_every_segment_once():
    rand = hashlib.sha256(bytes.fromhex(SIG)).digest()
    head = receipt.release_of(ANCHOR)["chain_head_sha256"]
    one = [receipt.campaign_segments(rand, head, 37, p, 1)[0] for p in range(37)]
    assert sorted(one) == list(range(37))
    assert receipt.campaign_segments(rand, head, 37, 37, 1) == receipt.campaign_segments(rand, head, 37, 0, 1)
    assert len({s for p in range(0, 36, 3) for s in receipt.campaign_segments(rand, head, 37, p, 3)}) == 36


def test_campaign_receipt_names_its_position(key, tmp_path):
    rand = hashlib.sha256(bytes.fromhex(SIG)).digest()
    head = receipt.release_of(ANCHOR)["chain_head_sha256"]
    segs = receipt.campaign_segments(rand, head, 37, 5, 1)
    env = receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, segs), position=5)
    got = receipt.verify_receipt(env, ANCHOR, rounds=ROUNDS)
    assert (got["verdict"], got["selection"], got["position"]) == ("VALID", receipt.CAMPAIGN, 5)
    with pytest.raises(receipt.Invalid, match="but the round drew"):
        receipt.sign_receipt(key, ANCHOR, ROUND, SIG, report(tmp_path, segs), position=6)
    body = statement(env)
    body["predicate"]["challenge"]["position"] = 6
    env["payload"] = base64.b64encode(receipt.canonical(body)).decode()
    with pytest.raises(receipt.Invalid, match="signature verification failed"):
        receipt.verify_receipt(env, ANCHOR, rounds=ROUNDS)
