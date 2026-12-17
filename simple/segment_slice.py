#!/usr/bin/env python3
"""CPU-only verification of a prepared OpenVerifiableLLM Wikipedia segment slice."""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import stamp

CONTEXT, BATCH_SIZE = 512, 32
PAD, BOS, EOS = 0, 1, 2

def check(ok, message):
    if not ok:
        raise RuntimeError(message)



def require_object(value, context):
    check(isinstance(value, dict), f"Invalid {context}: expected a JSON object.")
    return value


def require_nonnegative_int(value, context):
    check(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"Invalid {context}: expected a non-negative integer.",
    )
    return value


def load_trusted_anchor_sha256(evidence_path):
    # Load the expected anchor digest from repository-held release evidence.
    check(evidence_path.is_file(), f"Missing trusted evidence file: {evidence_path}")
    try:
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise RuntimeError(f"Invalid trusted evidence file {evidence_path}: {err}") from err

    source_hashes = evidence.get("sourceHashes") if isinstance(evidence, dict) else None
    check(isinstance(source_hashes, dict), "Trusted evidence is missing sourceHashes.")
    digest = source_hashes.get("release/simple-run/anchor.json")
    check(
        isinstance(digest, str)
        and len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest),
        "Trusted evidence contains an invalid release anchor SHA-256.",
    )
    return digest


def verify_release_anchor(chain, anchor_path, trusted_anchor_sha256, verify_timestamps=True):
    """Authenticate the published chain head before trusting a segment replay."""
    check(anchor_path.is_file(), f"Missing required release anchor: {anchor_path}")

    anchor_bytes = anchor_path.read_bytes()
    check(
        isinstance(trusted_anchor_sha256, str) and len(trusted_anchor_sha256) == 64
        and all(c in '0123456789abcdef' for c in trusted_anchor_sha256),
        'Trusted release anchor SHA-256 must be 64 lowercase hexadecimal characters.',
    )
    actual_anchor_sha256 = hashlib.sha256(anchor_bytes).hexdigest()
    check(
        actual_anchor_sha256 == trusted_anchor_sha256,
        'Release anchor SHA-256 does not match the trusted published digest.',
    )
    try:
        anchor = json.loads(anchor_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise RuntimeError(f"Invalid release anchor {anchor_path}: {err}") from err

    required = {"chain_entries", "chain_head_sha256"}
    check(
        isinstance(anchor, dict) and required <= anchor.keys(),
        "Release anchor must contain chain_entries and chain_head_sha256.",
    )
    check(
        isinstance(anchor["chain_entries"], int)
        and not isinstance(anchor["chain_entries"], bool)
        and anchor["chain_entries"] > 0,
        "Release anchor has an invalid chain_entries value.",
    )
    check(
        isinstance(anchor["chain_head_sha256"], str)
        and len(anchor["chain_head_sha256"]) == 64
        and all(c in "0123456789abcdef" for c in anchor["chain_head_sha256"]),
        "Release anchor has an invalid chain_head_sha256 value.",
    )

    if verify_timestamps:
        if not stamp.system_ca():
            try:
                import certifi
            except ImportError as err:
                raise RuntimeError(
                    "No system CA bundle found; install certifi to verify the "
                    "DigiCert timestamp."
                ) from err
            stamp.system_ca = lambda: certifi.where()

        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / "anchor.json"
            snapshot.write_bytes(anchor_bytes)

            local_certs = anchor_path.parent / "freetsa-certs"
            ca_file = local_certs / "cacert.pem"
            tsa_file = local_certs / "tsa.crt"
            if ca_file.is_file() and tsa_file.is_file():
                certs = (ca_file, tsa_file)
            else:
                try:
                    certs = stamp.freetsa_certs(temp_dir)
                except OSError as err:
                    raise RuntimeError(
                        f"Could not obtain FreeTSA verification certificates: {err}"
                    ) from err

            for name in stamp.TSA:
                tsr = anchor_path.with_name(f"{anchor_path.stem}.{name}.tsr")
                check(tsr.is_file(), f"Missing release timestamp proof: {tsr}")
                try:
                    ok, when = stamp.verify_reply(
                        tsr, name, ["-data", str(snapshot)], certs
                    )
                except FileNotFoundError as err:
                    raise RuntimeError(
                        "OpenSSL was not found; it is required to verify release timestamps."
                    ) from err
                check(
                    ok,
                    f"Release timestamp {tsr} does not verify against the exact anchor bytes.",
                )
                print(f"Release timestamp {name}: OK ({when})")

    head = hashlib.sha256(
        json.dumps(chain[-1], sort_keys=True).encode()
    ).hexdigest()

    check(
        len(chain) == anchor["chain_entries"]
        and head == anchor["chain_head_sha256"],
        "Chain head differs from the published release anchor.",
    )
    print(f"Release anchor: chain head MATCH ({len(chain)} entries)")


def make_inputs(windows, tok, mask):
    cols = np.arange(CONTEXT, dtype=np.int64)
    a, n, base, prev = (np.array(c, dtype=np.int64) for c in zip(*windows, strict=True))
    inside = cols < n[:, None]
    idx = np.where(inside, a[:, None] + cols, a[:, None])
    y = np.where(inside, tok[idx].astype(np.int64), PAD)
    valid = inside & (mask[idx] != 0)
    x = np.empty_like(y)
    x[:, 0] = prev
    x[:, 1:] = y[:, :-1]
    x = np.where(inside, x, PAD)
    ids = np.where(valid, base[:, None] + np.cumsum(valid, axis=1) - 1, -1)
    return np.ascontiguousarray(x), np.ascontiguousarray(ids)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify a prepared Wikipedia segment against the published chain."
    )
    parser.add_argument("--start", type=int, required=True, help="Starting chain entry")
    parser.add_argument("--end", type=int, required=True, help="Ending chain entry")
    parser.add_argument(
        "--data", type=Path, required=True,
        help="Directory containing chain.jsonl and segment slice files",
    )
    parser.add_argument(
        "--anchor",
        type=Path,
        help="Published release anchor JSON (defaults to data/release/simple-run/anchor.json).",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        help="Trusted evidence JSON obtained independently of --data (defaults to repository evidence).",
    )
    parser.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Skip RFC 3161 timestamp checks; intended only for synthetic tests.",
    )
    args = parser.parse_args(argv)

    check(args.start >= 0, "--start must be non-negative.")
    check(args.end == args.start + 1, "--end must immediately follow --start.")

    data_dir = args.data.resolve()
    docs = data_dir / f"segment-{args.start}-{args.end}-documents.jsonl"
    tokens = data_dir / f"segment-{args.start}-{args.end}-tokens.u16"
    mask_file = data_dir / f"segment-{args.start}-{args.end}-mask.u8"
    chain_path = data_dir / "chain.jsonl"
    stream_path = data_dir / "source" / "wikipedia-stream.json"

    for p in (docs, tokens, mask_file, chain_path, stream_path):
        check(p.is_file(), f"Missing required file: {p}")
    check(sys.byteorder == "little", "Expected little-endian host.")

    chain = []
    for line_number, line in enumerate(
        chain_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        try:
            parsed = json.loads(line)
            chain.append(require_object(parsed, f"chain entry at line {line_number}"))
        except json.JSONDecodeError as err:
            raise RuntimeError(
                f"Invalid JSON in chain.jsonl at line {line_number}: {err.msg}"
            ) from err

    check(bool(chain), "chain.jsonl contains no entries.")

    # Validate the complete hash-linked chain using the production rule.
    for i, entry in enumerate(chain):
        expected_previous = (
            hashlib.sha256(
                json.dumps(chain[i - 1], sort_keys=True).encode()
            ).hexdigest()
            if i > 0 else None
        )
        check(entry.get("index") == i, f"Invalid chain index at entry {i}.")
        check(
            entry.get("previous") == expected_previous,
            f"Chain link broken at entry {i}.",
        )

    check(args.end < len(chain), f"Chain has no entry {args.end}.")

    anchor_path = args.anchor or (
        data_dir / "release" / "simple-run" / "anchor.json"
    )
    evidence_path = args.evidence or (
        Path(__file__).resolve().parents[1]
        / "frontend" / "public" / "data" / "evidence.json"
    )
    trusted_anchor_sha256 = load_trusted_anchor_sha256(evidence_path)

    verify_release_anchor(
        chain,
        anchor_path,
        trusted_anchor_sha256,
        verify_timestamps=not args.no_timestamps,
    )

    manifest_bytes = stream_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    initial_data = chain[0].get("data")
    expected_manifest_hash = (
        initial_data.get("wikipedia") if isinstance(initial_data, dict) else None
    )
    check(
        manifest_hash == expected_manifest_hash,
        "Wikipedia stream manifest hash does not match chain[0].data.wikipedia.",
    )
    try:
        meta = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise RuntimeError(f"Invalid Wikipedia stream manifest: {err}") from err
    require_object(meta, "Wikipedia stream manifest")
    manifest_files = meta.get("files")
    check(isinstance(manifest_files, list) and bool(manifest_files), "Invalid Wikipedia stream manifest: files must be a non-empty list.")
    full_bytes = 0
    for file_index, file_entry in enumerate(manifest_files):
        require_object(file_entry, f"manifest files entry {file_index}")
        full_bytes += require_nonnegative_int(file_entry.get("bytes"), f"manifest files entry {file_index} bytes")

    start_entry = chain[args.start]
    end_entry = chain[args.end]
    start = require_object(start_entry.get("control"), f"chain entry {args.start} control")
    end = require_object(end_entry.get("control"), f"chain entry {args.end} control")

    for label, control in (("start", start), ("end", end)):
        pos = control.get("pos")
        check(isinstance(pos, list) and len(pos) == 2, f"Invalid {label} control pos: expected two integers.")
        for value in pos:
            require_nonnegative_int(value, f"{label} control pos")
        require_nonnegative_int(control.get("cursor"), f"{label} control cursor")
        require_nonnegative_int(control.get("global_step"), f"{label} control global_step")
        check(isinstance(control.get("phase"), str), f"Invalid {label} control phase: expected a string.")
        batches_hash = control.get("batches")
        check(isinstance(batches_hash, str) and len(batches_hash) == 64 and all(c in "0123456789abcdef" for c in batches_hash), f"Invalid {label} control batches hash.")

    doc_start, first = start["pos"]
    doc_end, end_window = end["pos"]
    token_start, token_end = start["cursor"], end["cursor"]

    check(start["phase"] == end["phase"] == "wikipedia", "Wrong chain phase.")
    check(first == 0 and end_window == 0, "Expected document-window boundary positions.")
    check(token_end > token_start, "Segment has no token range.")
    check(doc_end > doc_start, "Segment has no document range.")
    check(
        docs.stat().st_size == doc_end - doc_start,
        "Document slice byte size mismatch.",
    )

    tok = np.memmap(tokens, dtype="<u2", mode="r")
    mask = np.memmap(mask_file, dtype=np.uint8, mode="r")
    expected_tokens = token_end - token_start
    check(len(tok) == expected_tokens, "Token slice length mismatch.")
    check(len(mask) == expected_tokens, "mask slice length mismatch.")

    running = start["batches"]
    cursor = token_start
    batches = documents = mask_targets = 0
    expected_offset = expected_target = token_start
    pending = []
    last_after = [0, 0]

    def consume():
        nonlocal running, cursor, batches, pending
        inputs, ids = make_inputs(pending, tok, mask)
        selected = ids[ids != -1]
        check(selected.size > 0, f"Batch {batches + 1} is empty.")
        check(int(selected[0]) == cursor, f"Batch {batches + 1}: first target ID mismatch.")
        check(int(selected[-1]) == cursor + selected.size - 1,
              f"Batch {batches + 1}: last target ID mismatch.")
        check(np.all(np.diff(selected) == 1), f"Batch {batches + 1}: target IDs are not contiguous.")
        bh = hashlib.sha256(inputs.tobytes(order="C")).digest()
        running = hashlib.sha256(bytes.fromhex(running) + bh).hexdigest()
        cursor += int(selected.size)
        batches += 1
        pending = []

    with docs.open("rb") as f:
        first_window = first
        while True:
            row = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                d = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as err:
                raise RuntimeError(f"Invalid document row {documents}: malformed JSON: {err}") from err
            require_object(d, f"document row {documents}")
            n_tok = require_nonnegative_int(d.get("tokens"), f"document row {documents} tokens")
            targets = require_nonnegative_int(d.get("targets"), f"document row {documents} targets")
            source_offset = require_nonnegative_int(d.get("offset"), f"document row {documents} offset")
            target_start = require_nonnegative_int(d.get("target_start"), f"document row {documents} target_start")
            check(n_tok > 0, f"Empty document row {documents}.")
            check(source_offset == expected_offset, f"Token offset gap at row {documents}.")
            check(target_start == expected_target, f"Target cursor gap at row {documents}.")
            check(targets == n_tok, f"Wikipedia targets != tokens at row {documents}.")

            local = source_offset - token_start
            check(local >= 0 and local + n_tok <= len(tok), f"Row {documents} outside token slice.")
            rm = mask[local:local + n_tok]
            check(not np.any((rm != 0) & (rm != 1)), f"Non-binary mask at row {documents}.")
            count = int(np.count_nonzero(rm))
            check(count == targets, f"mask target count mismatch at row {documents}.")
            check(int(tok[local + n_tok - 1]) == EOS, f"EOS missing at row {documents}.")
            mask_targets += count

            starts = np.arange(0, n_tok, CONTEXT, dtype=np.int64)
            counts = np.add.reduceat(rm != 0, starts, dtype=np.int64)
            bases = target_start + np.concatenate(
                (np.array([0], dtype=np.int64), np.cumsum(counts)[:-1])
            )
            for s, c, base in zip(starts.tolist(), counts.tolist(), bases.tolist(), strict=True):
                if s < first_window or c == 0:
                    continue
                absolute = local + s
                previous = BOS if s == 0 else int(tok[absolute - 1])
                pending.append((absolute, min(CONTEXT, n_tok - s), int(base), previous))
                if len(pending) == BATCH_SIZE:
                    last_after = [row, s + CONTEXT] if s + CONTEXT < n_tok else [f.tell(), 0]
                    consume()
            first_window = 0
            expected_offset += n_tok
            expected_target += targets
            documents += 1

    if pending:
        consume()
        last_after = [docs.stat().st_size, 0]
    check(documents > 0, "No document rows processed.")
    computed_pos = [doc_start + int(last_after[0]), int(last_after[1])]
    check(expected_offset == token_end, f"Document token range does not end at chain[{args.end}].")
    check(expected_target == token_end and cursor == token_end, f"Target cursor does not end at chain[{args.end}].")
    check(computed_pos == [doc_end, end_window], f"Final position mismatch: {computed_pos}.")
    expected_batches = int(end["global_step"]) - int(start["global_step"])
    check(batches == expected_batches, f"Batch count {batches} != chain delta {expected_batches}.")
    check(running == end["batches"], f"ROLLING BATCH HASH DOES NOT MATCH chain[{args.end}].")

    slice_bytes = docs.stat().st_size + tokens.stat().st_size + mask_file.stat().st_size

    print("REAL SEGMENT CPU REPLAY: PASS")
    print(f"Segment: {args.start} -> {args.end} ({start['phase']})")
    print(f"Documents: {documents:,}")
    print(f"Targets covered: {cursor - token_start:,}")
    print(f"Batches reproduced: {batches:,}")
    print(f"Final cursor: {cursor:,} (expected {token_end:,})")
    print(f"Final position: {computed_pos}")
    print(f"Computed batches hash: {running}")
    print(f"Expected batches hash: {end['batches']}")
    print()
    print("DOCUMENT / mask VALIDATION: PASS")
    print(f"mask targets: {mask_targets:,}")
    print(f"All mask bytes are 1: {bool(np.all(mask == 1))}")
    print("Every row: contiguous offsets, mask count matches targets, EOS present")
    print()
    print("SLICE SIZE")
    print(f"documents.jsonl: {docs.stat().st_size:,} bytes")
    print(f"tokens.u16:      {tokens.stat().st_size:,} bytes")
    print(f"mask.u8:         {mask_file.stat().st_size:,} bytes")
    print(f"Total slice:     {slice_bytes:,} bytes ({slice_bytes / 2**20:,.2f} MiB)")
    print(f"Full Wikipedia prepared stream: {full_bytes:,} bytes ({full_bytes / 1e9:,.3f} GB)")
    print(f"Slice fraction: {100 * slice_bytes / full_bytes:.2f}%")
    print(f"Download reduction: {100 * (1 - slice_bytes / full_bytes):.2f}%")
    print()
    print("All checks passed. No model, optimizer, or GPU was used.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, KeyError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
