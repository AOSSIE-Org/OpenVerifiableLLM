"""CPU tests for simple/beacon.py (drand quicknet timing, relay agreement, optional BLS)."""
import io
import json
from pathlib import Path
import sys
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import beacon  # noqa: E402

FIXTURES_ROUNDS = {
    "33803213": {
        "signature": "96e8f240423fbf4413bc2b4307c21997415c54fcd4a41e7bb0737725f983677179567037f503ddea716ada317e63a845",
        "randomness": "ce27d409775ab44017ed9fa32c58d7a6df41958a1489ab3c43b16c64f3ae652e",
    },
    "33803214": {
        "signature": "8cde408717873190727ec905e584cadeaf2e80cf93805d5e3b9cc6878ccef4c57ebcb0a320bf907b8f554d5589bd543a",
        "randomness": "ab575e9ef309d1aa0932d9f958686641ce87c4ad7aab1eb9e851c0412aab80f1",
    },
}


def test_round_timing_matches_quicknet_constants():
    assert beacon.round_at(beacon.GENESIS - 1) == 0
    assert beacon.round_at(beacon.GENESIS) == 1
    assert beacon.next_round(beacon.GENESIS) == 2
    assert beacon.round_time(1) == beacon.GENESIS
    assert beacon.round_time(2) == beacon.GENESIS + beacon.PERIOD
    # Quicknet round 33803213 corresponds to 2026-11-09T08:30:00Z
    r0 = beacon.next_round(1794213000)
    assert r0 == 33803213


def test_verify_round_matches_fixture_randomness():
    for r_str, entry in FIXTURES_ROUNDS.items():
        r = int(r_str)
        rand, bls_ok = beacon.verify_round(r, entry["signature"])
        assert rand.hex() == entry["randomness"]
        assert isinstance(bls_ok, bool)


def test_parse_signature_rejects_bad_lengths_and_hex():
    with pytest.raises(ValueError, match="48-byte"):
        beacon.parse_signature("aa" * 32)
    with pytest.raises(ValueError, match="not valid hex"):
        beacon.parse_signature("zzzz")


def test_fetch_round_fallback_and_agreement():
    r = 33803213
    good_sig = FIXTURES_ROUNDS[str(r)]["signature"]
    good_rand = FIXTURES_ROUNDS[str(r)]["randomness"]
    alt_sig = FIXTURES_ROUNDS["33803214"]["signature"]

    def make_resp(sig, rand=None, rnd=r):
        body = {"round": rnd, "signature": sig}
        if rand is not None:
            body["randomness"] = rand
        resp = io.BytesIO(json.dumps(body).encode("utf-8"))
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda s, *a: None
        return resp

    # Single-relay fallback when only one relay responds
    def fake_open_fallback(url, timeout=20):
        if "cloudflare" not in url:
            raise OSError("timeout")
        return make_resp(good_sig, good_rand)

    with mock.patch("urllib.request.urlopen", side_effect=fake_open_fallback):
        got = beacon.fetch_round(r)
        assert got["signature"] == good_sig
        assert got["randomness"] == good_rand

        # require_agreement fails when only 1 relay responds
        with pytest.raises(OSError, match="need >= 2 agreeing relays"):
            beacon.fetch_round(r, require_agreement=True)

    # Disagreement across two relays fails loudly
    def fake_open_disagree(url, timeout=20):
        return make_resp(good_sig if "api.drand.sh" in url else alt_sig)

    with mock.patch("urllib.request.urlopen", side_effect=fake_open_disagree):
        with pytest.raises(ValueError, match="disagreed"):
            beacon.fetch_round(r, require_agreement=True)

    # Agreeing relays pass
    def fake_open_agree(url, timeout=20):
        return make_resp(good_sig, good_rand)

    with mock.patch("urllib.request.urlopen", side_effect=fake_open_agree):
        got = beacon.fetch_round(r, require_agreement=True)
        assert got["signature"] == good_sig
        assert got["randomness"] == good_rand


def test_cli_at_and_fetch(capsys):
    assert beacon.main(["--at", str(beacon.GENESIS)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["round_at"] == 1
    assert out["next_round"] == 2
    assert len(beacon.RELAYS) >= 3
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="bad unix timestamp"):
            beacon.round_at(bad)
    assert beacon.main(["--at", "nan"]) == 1
    for bad_r in (0, 2**64):
        with pytest.raises(ValueError, match="bad round"):
            beacon.round_time(bad_r)
        with pytest.raises(ValueError, match="bad round"):
            beacon.verify_round(bad_r, FIXTURES_ROUNDS["33803213"]["signature"])


def test_fetch_round_rejects_bool_round_dup_relay_and_normalizes_hex():
    sig = FIXTURES_ROUNDS["33803213"]["signature"]
    spaced = " ".join(sig[i:i + 2].upper() for i in range(0, len(sig), 2))
    r_bool = io.BytesIO(json.dumps({"round": True, "signature": sig}).encode())
    r_bool.__enter__ = lambda s: s
    r_bool.__exit__ = lambda s, *a: None
    with mock.patch("urllib.request.urlopen", return_value=r_bool):
        with pytest.raises(OSError, match="expected 1"):
            beacon.fetch_round(1)
    r_sp = io.BytesIO(json.dumps({"round": 1, "signature": spaced}).encode())
    r_sp.__enter__ = lambda s: s
    r_sp.__exit__ = lambda s, *a: None
    with mock.patch("urllib.request.urlopen", return_value=r_sp):
        got = beacon.fetch_round(1, relays=("https://a", "https://b"))
        assert got["signature"] == sig
        with pytest.raises(OSError, match="need >= 2 agreeing relays"):
            beacon.fetch_round(1, relays=("https://a", "https://a"), require_agreement=True)
