"""CPU tests for simple/beacon.py."""
import io
import json
from pathlib import Path
import sys
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import beacon  # noqa: E402

ROUND = 33803213  # starts 2026-11-09T08:30:00Z
SIG = "96e8f240423fbf4413bc2b4307c21997415c54fcd4a41e7bb0737725f983677179567037f503ddea716ada317e63a845"
RAND = "ce27d409775ab44017ed9fa32c58d7a6df41958a1489ab3c43b16c64f3ae652e"
# SIG plus a point of order 3: still on the curve, but outside the prime-order subgroup.
FORGED = "b86f846b78d17a5fcacadeca2192d45a0698d30773b6be5bdb458c7261acdefe9ea0c90995dd233b80607821482a65ff"
SIG_NEXT_ROUND = "8cde408717873190727ec905e584cadeaf2e80cf93805d5e3b9cc6878ccef4c57ebcb0a320bf907b8f554d5589bd543a"


def test_round_timing():
    assert (beacon.round_at(beacon.GENESIS - 1), beacon.round_at(beacon.GENESIS)) == (0, 1)
    assert beacon.round_time(2) == beacon.GENESIS + beacon.PERIOD
    assert beacon.next_round(1794213000) == ROUND
    for bad in (0, 2**64, True, 1.0):
        with pytest.raises(ValueError, match="bad round"):
            beacon.round_time(bad)


def test_randomness_is_the_sha256_of_the_signature():
    assert beacon.verify_round(ROUND, SIG)[0].hex() == RAND


def test_fetch_skips_a_relay_that_answers_another_round_or_a_bad_signature():
    def urlopen(url, timeout):
        if "//api.drand.sh" in url:
            return io.BytesIO(json.dumps({"round": ROUND + 1, "signature": SIG}).encode())
        if "//api2.drand.sh" in url:
            return io.BytesIO(json.dumps({"round": ROUND, "signature": SIG[:-2]}).encode())  # 47 bytes
        return io.BytesIO(json.dumps({"round": ROUND, "signature": SIG}).encode())

    with mock.patch("urllib.request.urlopen", urlopen):
        got = beacon.fetch_round(ROUND)
    assert (got["signature"], got["randomness"]) == (SIG, RAND)


def test_without_py_ecc_a_round_is_refused_unless_unverified_is_allowed(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "py_ecc.bls.hash_to_curve", None)  # makes the import fail
    with pytest.raises(RuntimeError, match="py_ecc is needed"):
        beacon.verify_round(ROUND, SIG)
    assert beacon.verify_round(ROUND, SIG, require_bls=False) == (bytes.fromhex(RAND), False)
    answer = json.dumps({"round": ROUND, "signature": SIG}).encode()
    with mock.patch("urllib.request.urlopen", lambda url, timeout: io.BytesIO(answer)):
        assert beacon.main([str(ROUND)]) == 1
        assert "py_ecc is needed" in capsys.readouterr().err
        assert beacon.main([str(ROUND), "--allow-unverified"]) == 0
        assert json.loads(capsys.readouterr().out)["bls_verified"] is False


def test_bls_accepts_the_real_signature_and_rejects_one_outside_the_subgroup():
    assert beacon.verify_round(ROUND, SIG) == (bytes.fromhex(RAND), True)
    with pytest.raises(ValueError, match="subgroup"):
        beacon.verify_round(ROUND, FORGED)
    with pytest.raises(ValueError, match="does not verify"):  # a real signature, for the next round
        beacon.verify_round(ROUND, SIG_NEXT_ROUND)
