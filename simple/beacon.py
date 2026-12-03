"""Public randomness from the drand quicknet beacon.

A check's segment must come from randomness nobody chose. drand quicknet publishes an unchained
threshold BLS12-381 G1 signature every 3 seconds; the round's randomness is SHA-256 of that
signature.

  python simple/beacon.py ROUND [--agree]   # fetch ROUND, optionally require relay agreement
  python simple/beacon.py --at UNIX_T       # print current round and first round strictly after t

Rounds are pinned to CHAIN_HASH. Optional full BLS12-381 pairing verification runs automatically
when `py_ecc` is installed, without adding heavy dependencies to requirements/preparation.lock.
"""
import argparse
import functools
import hashlib
import json
import math
import sys
import urllib.request

CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
PUBLIC_KEY = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c"
    "8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb"
    "5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
)
GENESIS = 1692803367
PERIOD = 3
DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"  # bls-unchained-g1-rfc9380
RELAYS = (
    "https://api.drand.sh",
    "https://api2.drand.sh",
    "https://api3.drand.sh",
    "https://drand.cloudflare.com",
)


def round_at(t):
    """Return the quicknet round active at unix time t (0 before genesis)."""
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        raise ValueError(f"bad unix timestamp {t!r}")
    return 0 if t < GENESIS else int((t - GENESIS) // PERIOD) + 1


def next_round(t):
    """Return the first quicknet round starting strictly after unix time t."""
    return round_at(t) + 1


def round_time(r):
    """Return unix start time of round r."""
    if type(r) is not int or not 1 <= r < 2**64:
        raise ValueError(f"bad round {r!r}")
    return GENESIS + (r - 1) * PERIOD


def parse_signature(signature_hex):
    """Validate 48-byte compressed G1 signature hex and return its 32-byte randomness."""
    if not isinstance(signature_hex, str):
        raise ValueError("signature must be a hex string")
    try:
        sig = bytes.fromhex(signature_hex.strip())
    except ValueError:
        raise ValueError("signature is not valid hex") from None
    if len(sig) != 48:
        raise ValueError(f"signature is {len(sig)} bytes, expected 48-byte compressed G1 point")
    return sig, hashlib.sha256(sig).digest()


@functools.lru_cache(maxsize=256)
def verify_round(r, signature_hex, require_bls=False):
    """Verify round r signature if py_ecc is available.

    Returns (randomness_bytes, bls_verified). Raises ValueError on bad signature/round, or
    RuntimeError if require_bls=True and py_ecc is not installed.
    """
    if type(r) is not int or not 1 <= r < 2**64:
        raise ValueError(f"bad round {r!r}")
    sig, rand = parse_signature(signature_hex)
    try:
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.bls.point_compression import decompress_G1, decompress_G2
        from py_ecc.optimized_bls12_381 import G2, is_inf, pairing
    except ImportError as e:
        if require_bls:
            raise RuntimeError("py_ecc is required for offline BLS pairing verification") from e
        return rand, False

    pk = bytes.fromhex(PUBLIC_KEY)
    try:
        s = decompress_G1(int.from_bytes(sig, "big"))
        p = decompress_G2((int.from_bytes(pk[:48], "big"), int.from_bytes(pk[48:], "big")))
    except Exception as e:
        raise ValueError(f"signature is not a valid G1 point: {e}") from None
    if is_inf(s):
        raise ValueError("signature is the point at infinity")
    h = hash_to_G1(hashlib.sha256(r.to_bytes(8, "big")).digest(), DST, hashlib.sha256)
    if pairing(G2, s) != pairing(p, h):
        raise ValueError(f"BLS signature does not verify for round {r}")
    return rand, True


def _fetch_one(relay, r, timeout):
    with urllib.request.urlopen(f"{relay}/{CHAIN_HASH}/public/{r}", timeout=timeout) as f:
        body = json.loads(f.read())
    if not isinstance(body, dict):
        raise ValueError("relay response is not a JSON object")
    if type(body.get("round")) is not int or body["round"] != r:
        raise ValueError(f"relay answered round {body.get('round')!r}, expected {r}")
    sig = body.get("signature", "")
    raw_sig, rand = parse_signature(sig)
    if "randomness" in body and body["randomness"] != rand.hex():
        raise ValueError("relay randomness does not equal SHA-256(signature)")
    return raw_sig.hex(), rand.hex()


def fetch_round(r, relays=RELAYS, timeout=20, require_agreement=False):
    """Fetch round r from quicknet relays.

    With require_agreement=False, returns the first valid answer.
    With require_agreement=True, requires at least two relays to return identical signatures.
    """
    if type(r) is not int or not 1 <= r < 2**64:
        raise ValueError(f"bad round {r!r}")
    errors, seen = [], []
    for relay in dict.fromkeys(relays):
        try:
            sig, rand_hex = _fetch_one(relay, r, timeout)
            if not require_agreement:
                return {"round": r, "signature": sig, "randomness": rand_hex}
            seen.append((relay, sig, rand_hex))
        except Exception as e:
            errors.append(f"{relay}: {e}")

    if not require_agreement:
        raise OSError(f"could not fetch drand round {r}: " + "; ".join(errors))
    if len(seen) < 2:
        raise OSError(f"need >= 2 agreeing relays for round {r}, got {len(seen)}: " + "; ".join(errors))
    sigs = {sig for _, sig, _ in seen}
    if len(sigs) != 1:
        raise ValueError(f"drand relays disagreed on round {r}: {[relay for relay, _, _ in seen]}")
    _, sig, rand_hex = seen[0]
    return {"round": r, "signature": sig, "randomness": rand_hex}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("round", nargs="?", type=int)
    p.add_argument("--at", type=float, help="unix timestamp")
    p.add_argument("--agree", action="store_true", help="require agreement across >= 2 relays")
    p.add_argument("--require-bls", action="store_true", help="require py_ecc BLS pairing check")
    a = p.parse_args(argv)

    if a.at is not None:
        try:
            print(json.dumps({"round_at": round_at(a.at), "next_round": next_round(a.at),
                              "next_round_time": round_time(next_round(a.at))}))
        except ValueError as e:
            print(f"INVALID ({e})", file=sys.stderr)
            return 1
        return 0
    if a.round is None:
        p.error("give a ROUND or --at")
    try:
        got = fetch_round(a.round, require_agreement=a.agree)
        rand, bls_ok = verify_round(a.round, got["signature"], require_bls=a.require_bls)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"round {a.round}: INVALID ({e})", file=sys.stderr)
        return 1
    print(json.dumps({
        "round": a.round,
        "signature": got["signature"],
        "randomness": rand.hex(),
        "bls_verified": bls_ok,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
