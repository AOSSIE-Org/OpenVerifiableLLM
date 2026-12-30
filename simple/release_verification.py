"""Shared chain, release-anchor, and timestamp verification helpers."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import stamp


def fail(error_type, message):
    raise error_type(message)


def chain_head_sha256(chain):
    """Return the SHA-256 digest of the final chain entry."""
    return hashlib.sha256(
        json.dumps(chain[-1], sort_keys=True).encode()
    ).hexdigest()


def read_chain_file(path, error_type=RuntimeError, segment_messages=False):
    """Load a JSONL chain and validate its hash links."""
    path = Path(path)

    if not path.is_file():
        fail(error_type, f"{path} not found")

    chain = []
    line_numbers = []

    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as err:
            if segment_messages:
                message = (
                    f"Invalid JSON in chain.jsonl at line {number}: {err.msg}"
                )
            else:
                message = (
                    f"{path}: line {number} is not valid JSON "
                    f"({err.msg}); the file is cut off or damaged"
                )
            fail(error_type, message)

        if not isinstance(entry, dict):
            if segment_messages:
                fail(
                    error_type,
                    f"Invalid chain entry at line {number}: "
                    "expected a JSON object.",
                )
            fail(
                error_type,
                f"{path}: line {number} is not a chain entry: "
                "it must be a JSON object with index and previous",
            )

        if not segment_messages and not {"index", "previous"} <= entry.keys():
            fail(
                error_type,
                f"{path}: line {number} is not a chain entry: "
                "it must be a JSON object with index and previous",
            )
        chain.append(entry)
        line_numbers.append(number)

    if not chain:
        message = (
            "chain.jsonl contains no entries."
            if segment_messages
            else f"{path} has no chain entries"
        )
        fail(error_type, message)

    for index, entry in enumerate(chain):
        expected = (
            hashlib.sha256(
                json.dumps(chain[index - 1], sort_keys=True).encode()
            ).hexdigest()
            if index
            else None
        )

        if type(entry.get("index")) is not int:
            message = (
                f"Invalid chain index at entry {index}."
                if segment_messages
                else (
                    f"{path}: line {line_numbers[index]} "
                    "index must be an integer"
                )
            )
            fail(error_type, message)

        if entry["index"] != index:
            message = (
                f"Invalid chain index at entry {index}."
                if segment_messages
                else f"chain link broken at entry {index}"
            )
            fail(error_type, message)

        if entry.get("previous") != expected:
            message = (
                f"Chain link broken at entry {index}."
                if segment_messages
                else f"chain link broken at entry {index}"
            )
            fail(error_type, message)

    return chain


def validate_anchor(chain, anchor, error_type=RuntimeError,
                    segment_messages=False, check_chain_head=True,
                    anchor_path=None):
    """Validate anchor fields and compare its count and head with the chain."""
    if not isinstance(anchor, dict) or not {
        "chain_entries",
        "chain_head_sha256",
    } <= anchor.keys():
        message = (
            f"{anchor_path} is not an anchor file: it needs "
            "chain_entries and chain_head_sha256"
            if anchor_path is not None
            else "anchor must contain chain_entries and chain_head_sha256"
        )
        fail(error_type, message)

    count = anchor["chain_entries"]
    digest = anchor["chain_head_sha256"]

    if segment_messages:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            fail(error_type, "Invalid chain_entries in release anchor.")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            fail(error_type, "Invalid chain_head_sha256 in release anchor.")

    if not check_chain_head:
        return count, digest

    head = chain_head_sha256(chain)

    if (len(chain), head) != (count, digest):
        if anchor_path is not None:
            message = (
                f"chain head differs from {anchor_path}: "
                f"{len(chain)} entries, head {head}"
            )
        else:
            message = (
                "Chain head differs from the published release anchor."
                if segment_messages
                else "chain head differs from the release anchor"
            )
        fail(error_type, message)

    return head


def verify_anchor_timestamps(
    anchor_path,
    anchor_bytes,
    out=None,
    allow_certifi=False,
    error_type=RuntimeError,
    segment_messages=False,
):
    """Verify timestamp proofs against an immutable anchor snapshot."""
    anchor_path = Path(anchor_path)
    original_system_ca = stamp.system_ca
    stamped = {}

    try:
        if not stamp.system_ca():
            if not allow_certifi:
                fail(
                    error_type,
                    "no system CA bundle found for the DigiCert timestamp; "
                    "pass --no-timestamps to skip it",
                )

            try:
                import certifi
            except ImportError:
                fail(
                    error_type,
                    "No system CA bundle found; install certifi to verify "
                    "the DigiCert timestamp.",
                )

            stamp.system_ca = certifi.where

        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / "anchor.json"
            snapshot.write_bytes(anchor_bytes)

            try:
                certs = stamp.freetsa_certs(temp_dir)
            except OSError as err:
                fail(
                    error_type,
                    f"could not download the FreeTSA certificates ({err}); "
                    "pass --no-timestamps to skip the check",
                )

            for name in stamp.TSA:
                tsr = anchor_path.with_name(
                    f"{anchor_path.stem}.{name}.tsr"
                )

                if not tsr.is_file():
                    message = (
                        f"Missing release timestamp proof: {tsr}"
                        if segment_messages
                        else (
                            f"timestamp {tsr} not found; pass "
                            "--no-timestamps only to check an unstamped anchor"
                        )
                    )
                    fail(error_type, message)

                try:
                    ok, when = stamp.verify_reply(
                        tsr,
                        name,
                        ["-data", str(snapshot)],
                        certs,
                    )
                except FileNotFoundError:
                    fail(
                        error_type,
                        "openssl not found; it is needed to check "
                        "the anchor's timestamps",
                    )
                except OSError as err:
                    fail(
                        error_type,
                        f"could not run openssl ({err}); check OVL_OPENSSL",
                    )

                if not ok:
                    imprint = stamp.reply_imprint(tsr)
                    expected_imprint = hashlib.sha256(anchor_bytes).hexdigest()

                    if imprint is not None and imprint != expected_imprint:
                        fail(
                            error_type,
                            f"timestamp {tsr} does not verify for {anchor_path}: "
                            "the anchor was changed after it was stamped",
                        )

                    detail = stamp.verify_failure_detail(
                        tsr,
                        name,
                        ["-data", str(snapshot)],
                        certs,
                    )
                    message = (
                        f"timestamp {tsr} does not verify for {anchor_path}: "
                        f"{detail}"
                    )
                    if (
                        name == "digicert"
                        and imprint == expected_imprint
                        and stamp.is_libressl()
                    ):
                        message += (
                            "; LibreSSL cannot verify this DigiCert chain; "
                            "set OVL_OPENSSL to a compatible OpenSSL executable"
                        )
                    fail(error_type, message)

                label = "Release timestamp" if segment_messages else "anchor timestamp"
                print(
                    f"{label} {name}: OK ({when})",
                    file=out or sys.stdout,
                    flush=True,
                )
                stamped[name] = when

    finally:
        stamp.system_ca = original_system_ca

    return stamped