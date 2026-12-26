"""Public randomness from the drand quicknet beacon. A round's randomness is the SHA-256 of its BLS
signature, which can be checked offline against the network's public key (needs py_ecc).

  python simple/beacon.py ROUND [--allow-unverified]
  python simple/beacon.py --at UNIX_TIME

A round that assigns a check must have its signature verified, so without py_ecc a round is refused
unless the caller allows an unverified one, which is only for looking at a round.
"""
import argparse
import hashlib
import json
import sys
import urllib.request

CHAIN_HASH = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
PUBLIC_KEY = (
    "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c"
    "8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb"
    "5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
)
GENESIS, PERIOD = 1692803367, 3
DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"
RELAYS = ("https://api.drand.sh", "https://api2.drand.sh", "https://api3.drand.sh", "https://drand.cloudflare.com")


def round_at(t):
    """The round current at unix time t (0 before genesis)."""
    return 0 if t < GENESIS else int((t - GENESIS) // PERIOD) + 1


def next_round(t):
    """The first round that starts after unix time t."""
    return round_at(t) + 1


def round_time(r):
    """Unix time at which round r starts."""
    if type(r) is not int or not 1 <= r < 2**64:
        raise ValueError(f"bad round {r!r}")
    return GENESIS + (r - 1) * PERIOD


def verify_round(r, signature_hex, require_bls=True):
    """(randomness, bls_verified) for round r. Without py_ecc the signature can't be checked: this
    raises RuntimeError, or returns bls_verified False if require_bls=False."""
    round_time(r)
    sig = bytes.fromhex(signature_hex)
    if len(sig) != 48:
        raise ValueError(f"signature is {len(sig)} bytes, expected a 48-byte compressed G1 point")
    rand = hashlib.sha256(sig).digest()
    try:
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.bls.point_compression import decompress_G1, decompress_G2
        from py_ecc.optimized_bls12_381 import G2, curve_order, is_inf, multiply, pairing
    except ImportError:
        if require_bls:
            raise RuntimeError("py_ecc is needed to check the BLS signature") from None
        return rand, False
    try:
        s = decompress_G1(int.from_bytes(sig, "big"))
    except Exception as e:
        raise ValueError(f"signature is not a G1 point: {e}") from None
    # decompress_G1 also accepts points outside the prime-order subgroup. Adding one of those to a
    # real signature still passes the pairing check but gives different randomness.
    if is_inf(s) or not is_inf(multiply(s, curve_order)):
        raise ValueError("signature is not in the G1 prime-order subgroup")
    pk = bytes.fromhex(PUBLIC_KEY)
    p = decompress_G2((int.from_bytes(pk[:48], "big"), int.from_bytes(pk[48:], "big")))
    h = hash_to_G1(hashlib.sha256(r.to_bytes(8, "big")).digest(), DST, hashlib.sha256)
    if pairing(G2, s) != pairing(p, h):
        raise ValueError(f"BLS signature does not verify for round {r}")
    return rand, True


def fetch_round(r, relays=RELAYS, timeout=20, require_bls=True):
    """Round r from the first relay whose answer passes verify_round; a relay that answers another
    round or a signature that fails the check is skipped."""
    round_time(r)
    errors = []
    for relay in relays:
        try:
            with urllib.request.urlopen(f"{relay}/{CHAIN_HASH}/public/{r}", timeout=timeout) as f:
                body = json.loads(f.read())
            if body.get("round") != r:
                raise ValueError(f"answered round {body.get('round')!r}")
            sig = body["signature"]
            rand, bls_ok = verify_round(r, sig, require_bls)
        except RuntimeError:  # py_ecc is missing: no relay can do better
            raise
        except Exception as e:
            errors.append(f"{relay}: {e}")
            continue
        return {"round": r, "signature": bytes.fromhex(sig).hex(), "randomness": rand.hex(), "bls_verified": bls_ok}
    raise OSError(f"could not fetch drand round {r}: " + "; ".join(errors))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("round", nargs="?", type=int)
    p.add_argument("--at", type=float, help="print the round current at this unix time instead")
    p.add_argument("--allow-unverified", action="store_true",
                   help="without py_ecc, print the round with bls_verified false instead of failing; never assign a check with it")
    a = p.parse_args(argv)
    if a.at is not None:
        print(json.dumps({"round_at": round_at(a.at), "next_round": next_round(a.at)}))
        return 0
    if a.round is None:
        p.error("give a ROUND or --at")
    try:
        got = fetch_round(a.round, require_bls=not a.allow_unverified)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"round {a.round}: INVALID ({e})", file=sys.stderr)
        return 1
    print(json.dumps(got))
    return 0


if __name__ == "__main__":
    sys.exit(main())
