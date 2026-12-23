"""Extract and CPU-verify document-aligned Wikipedia segment slices matching segment_slice.py.

Usage:
    python simple/slice_prep.py --data PREP --run RUN --segment 30 --out SLICES/
    python simple/slice_prep.py --data PREP --run RUN --all --out SLICES/
    python simple/slice_prep.py --verify SLICES/ --segment 30
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ovl import check_anchor, read_chain

CHUNK_SIZE = 4 * 1024 * 1024
CONTEXT, BATCH_SIZE = 512, 32
PAD, BOS, EOS = 0, 1, 2


def resolve_data_paths(data_dir, phase="wikipedia"):
    base = Path(data_dir)
    target = base / phase if (base / phase).is_dir() else base
    paths = {
        "tokens": target / "tokens.u16",
        "mask": target / "mask.u8",
        "documents": target / "documents.jsonl",
        "stream": target / "stream.json",
    }
    for path in paths.values():
        if not path.is_file():
            sys.exit(f"Missing required dataset file: {path}")
    return paths


def _require_nonneg_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid {label}: expected a non-negative integer, got {value!r}")
    return value


def validate_stream_manifest(stream_path, chain):
    stream_bytes = Path(stream_path).read_bytes()
    stream_hash = hashlib.sha256(stream_bytes).hexdigest()
    expected_hash = chain[0].get("data", {}).get("wikipedia")
    if stream_hash != expected_hash:
        raise ValueError(
            f"Wikipedia stream manifest hash {stream_hash} differs from chain[0].data.wikipedia {expected_hash}"
        )
    try:
        meta = json.loads(stream_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"Invalid Wikipedia stream manifest: {err}") from err
    if not isinstance(meta, dict):
        raise ValueError("Invalid Wikipedia stream manifest: expected a JSON object")
    files = meta.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Invalid Wikipedia stream manifest: files must be a non-empty list")
    total_bytes = 0
    for idx, entry in enumerate(files):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid stream files entry {idx}: expected a JSON object")
        total_bytes += _require_nonneg_int(entry.get("bytes"), f"stream files[{idx}].bytes")
    return stream_hash, total_bytes


def _validate_aligned_wikipedia_segment(chain, k):
    if not (0 <= k < len(chain) - 1):
        sys.exit(f"Segment index {k} out of bounds for chain length {len(chain)}")

    start_ctl = chain[k].get("control", {})
    end_ctl = chain[k + 1].get("control", {})
    if not isinstance(start_ctl, dict) or not isinstance(end_ctl, dict):
        sys.exit(f"Segment {k}->{k + 1} missing boundary control dictionaries")

    start_phase = start_ctl.get("phase")
    end_phase = end_ctl.get("phase")
    if start_phase != "wikipedia" or end_phase != "wikipedia":
        sys.exit(
            f"Unsupported phase for segment {k}->{k + 1}: {start_phase!r} -> {end_phase!r} "
            "(v1 supports only wikipedia -> wikipedia)"
        )

    pos_start = start_ctl.get("pos")
    pos_end = end_ctl.get("pos")
    for label, pos in (("start", pos_start), ("end", pos_end)):
        if (
            not isinstance(pos, (list, tuple))
            or len(pos) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in pos)
        ):
            sys.exit(f"Invalid {label} control pos for segment {k}->{k + 1}: {pos!r}")

    if pos_start[1] != 0 or pos_end[1] != 0:
        sys.exit(
            f"Unsupported mid-document boundary for segment {k}->{k + 1}: "
            f"pos_start={pos_start}, pos_end={pos_end} (v1 requires document-aligned boundaries with pos[1] == 0)"
        )

    cur_start = start_ctl.get("cursor")
    cur_end = end_ctl.get("cursor")
    try:
        cur_start = _require_nonneg_int(cur_start, "start cursor")
        cur_end = _require_nonneg_int(cur_end, "end cursor")
    except ValueError as err:
        sys.exit(str(err))

    doc_byte_start, doc_byte_end = pos_start[0], pos_end[0]
    if doc_byte_end <= doc_byte_start:
        sys.exit(f"Invalid document byte interval [{doc_byte_start}, {doc_byte_end}] for segment {k}->{k + 1}")
    if cur_end <= cur_start:
        sys.exit(f"Invalid token cursor interval [{cur_start}, {cur_end}] for segment {k}->{k + 1}")

    return start_ctl, end_ctl, doc_byte_start, doc_byte_end, cur_start, cur_end


def _validate_document_rows(doc_bytes, cur_start, cur_end):
    expected_offset = expected_target = cur_start
    doc_count = 0
    for row_idx, raw in enumerate(doc_bytes.splitlines(), start=1):
        if not raw.strip():
            raise ValueError(f"Empty line in document slice at row {row_idx}")
        d = json.loads(raw.decode("utf-8"))
        if not isinstance(d, dict):
            raise ValueError(f"Document row {row_idx} is not a JSON object")
        n_tok = _require_nonneg_int(d.get("tokens"), f"row {row_idx} tokens")
        targets = _require_nonneg_int(d.get("targets"), f"row {row_idx} targets")
        offset = _require_nonneg_int(d.get("offset"), f"row {row_idx} offset")
        target_start = _require_nonneg_int(d.get("target_start"), f"row {row_idx} target_start")
        if n_tok == 0 or targets != n_tok:
            raise ValueError(f"Document row {row_idx} has unsupported tokens={n_tok}, targets={targets}")
        if offset != expected_offset or target_start != expected_target:
            raise ValueError(
                f"Document row {row_idx} is not aligned to segment cursor "
                f"(expected {expected_offset}, got offset={offset}, target_start={target_start})"
            )
        expected_offset += n_tok
        expected_target += targets
        doc_count += 1
    if doc_count == 0 or expected_offset != cur_end:
        raise ValueError(
            f"Document slice ends at token offset {expected_offset}, expected {cur_end}"
        )
    return doc_count


def _read_byte_range(src_path, start_byte, num_bytes):
    with Path(src_path).open("rb") as src:
        src.seek(start_byte)
        data = src.read(num_bytes)
    if len(data) != num_bytes:
        sys.exit(
            f"Unexpected EOF while reading {src_path}: expected {num_bytes} bytes, got {len(data)}"
        )
    return data


def copy_byte_range(src_path, dst_path, start_byte, num_bytes):
    h = hashlib.sha256()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(src_path).open("rb") as src, Path(dst_path).open("wb") as dst:
        src.seek(start_byte)
        remaining = num_bytes
        while remaining > 0:
            chunk = src.read(min(CHUNK_SIZE, remaining))
            if not chunk:
                break
            dst.write(chunk)
            h.update(chunk)
            remaining -= len(chunk)
        if remaining > 0:
            sys.exit(
                f"Unexpected EOF while reading {src_path}: expected {num_bytes} bytes, got {num_bytes - remaining}"
            )
    return h.hexdigest(), num_bytes


def extract_segment_slice(data_paths, chain, k, out_dir):
    start_ctl, end_ctl, doc_byte_start, doc_byte_end, cur_start, cur_end = (
        _validate_aligned_wikipedia_segment(chain, k)
    )
    try:
        stream_hash, _ = validate_stream_manifest(data_paths["stream"], chain)
    except ValueError as err:
        sys.exit(str(err))

    doc_bytes = _read_byte_range(data_paths["documents"], doc_byte_start, doc_byte_end - doc_byte_start)
    try:
        doc_count = _validate_document_rows(doc_bytes, cur_start, cur_end)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as err:
        sys.exit(f"Invalid document range for segment {k}->{k + 1}: {err}")

    tok_bytes_len = (cur_end - cur_start) * 2
    mask_bytes_len = cur_end - cur_start
    if Path(data_paths["tokens"]).stat().st_size < cur_start * 2 + tok_bytes_len:
        sys.exit(f"Token stream too small for segment {k}->{k + 1} [{cur_start}, {cur_end})")
    if Path(data_paths["mask"]).stat().st_size < cur_start + mask_bytes_len:
        sys.exit(f"Mask stream too small for segment {k}->{k + 1} [{cur_start}, {cur_end})")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prefix = f"segment-{k}-{k + 1}"
    doc_file = out_path / f"{prefix}-documents.jsonl"
    tok_file = out_path / f"{prefix}-tokens.u16"
    mask_file = out_path / f"{prefix}-mask.u8"

    doc_file.write_bytes(doc_bytes)
    tok_hash, tok_size = copy_byte_range(data_paths["tokens"], tok_file, cur_start * 2, tok_bytes_len)
    mask_hash, mask_size = copy_byte_range(data_paths["mask"], mask_file, cur_start, mask_bytes_len)

    return {
        "segment": [k, k + 1],
        "phase": "wikipedia",
        "documents": doc_count,
        "token_range": [cur_start, cur_end],
        "token_count": cur_end - cur_start,
        "doc_byte_range": [doc_byte_start, doc_byte_end],
        "doc_byte_count": len(doc_bytes),
        "stream_hash": stream_hash,
        "files": {
            "documents": {"filename": doc_file.name, "sha256": hashlib.sha256(doc_bytes).hexdigest(), "bytes": len(doc_bytes)},
            "tokens": {"filename": tok_file.name, "sha256": tok_hash, "bytes": tok_size},
            "mask": {"filename": mask_file.name, "sha256": mask_hash, "bytes": mask_size},
        },
        "chain_commitments": {
            "start_batches": start_ctl.get("batches"),
            "end_batches": end_ctl.get("batches"),
        },
    }


def _copy_if_different(src_path, dst_path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)


def stage_shared_files(data_paths, run_dir, out_dir):
    """Copy chain.jsonl, stream manifest, and anchor proofs once into the shared #375 layout."""
    out_path = Path(out_dir)
    run_path = Path(run_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    _copy_if_different(run_path / "chain.jsonl", out_path / "chain.jsonl")
    _copy_if_different(data_paths["stream"], out_path / "source" / "wikipedia-stream.json")

    for fname in ("anchor.json", "anchor.digicert.tsr", "anchor.freetsa.tsr"):
        src = run_path / fname
        if src.is_file():
            _copy_if_different(src, out_path / "release" / "simple-run" / fname)


def _make_batch_inputs(windows, tok, mask, context):
    cols = np.arange(context, dtype=np.int64)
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


def verify_segment_slice(
    slice_dir,
    k,
    anchor=None,
    no_anchor=False,
    no_timestamps=False,
    context=CONTEXT,
    batch_size=BATCH_SIZE,
):
    """Verify a segment slice laid out in the shared #375 directory structure."""
    slice_path = Path(slice_dir)
    chain_path = slice_path / "chain.jsonl"
    if not chain_path.is_file():
        return False, f"Missing chain.jsonl in {slice_path}"
    try:
        chain = read_chain(slice_path)
    except SystemExit as err:
        return False, str(err)

    default_anchor = slice_path / "release" / "simple-run" / "anchor.json"
    use_anchor = anchor if anchor is not None else (str(default_anchor) if default_anchor.is_file() else None)
    try:
        check_anchor(slice_path, chain, use_anchor, no_anchor=no_anchor, no_timestamps=no_timestamps, out=sys.stderr)
    except SystemExit as err:
        return False, str(err)

    stream_path = slice_path / "source" / "wikipedia-stream.json"
    if not stream_path.is_file():
        return False, f"Missing required file: {stream_path}"
    try:
        validate_stream_manifest(stream_path, chain)
    except ValueError as err:
        return False, str(err)

    try:
        start_ctl, end_ctl, doc_start, doc_end, token_start, token_end = (
            _validate_aligned_wikipedia_segment(chain, k)
        )
    except SystemExit as err:
        return False, str(err)

    prefix = f"segment-{k}-{k + 1}"
    docs_file = slice_path / f"{prefix}-documents.jsonl"
    tok_file = slice_path / f"{prefix}-tokens.u16"
    mask_file = slice_path / f"{prefix}-mask.u8"
    for p in (docs_file, tok_file, mask_file):
        if not p.is_file():
            return False, f"Missing required slice file: {p}"

    if docs_file.stat().st_size != doc_end - doc_start:
        return False, f"Document slice byte size {docs_file.stat().st_size} != expected {doc_end - doc_start}"
    expected_tokens = token_end - token_start
    if tok_file.stat().st_size != expected_tokens * 2:
        return False, f"Token slice size {tok_file.stat().st_size} != expected {expected_tokens * 2}"
    if mask_file.stat().st_size != expected_tokens:
        return False, f"Mask slice size {mask_file.stat().st_size} != expected {expected_tokens}"

    running = start_ctl.get("batches")
    if not isinstance(running, str) or len(running) != 64:
        return False, f"Invalid start batches hash in chain[{k}]"

    tok = np.memmap(tok_file, dtype="<u2", mode="r")
    mask = np.memmap(mask_file, dtype=np.uint8, mode="r")
    batches = 0
    cursor = token_start
    pending = []
    try:
        expected_offset = expected_target = token_start
        for row_idx, raw in enumerate(docs_file.read_text(encoding="utf-8").splitlines(), start=1):
            d = json.loads(raw)
            n_tok = _require_nonneg_int(d.get("tokens"), f"row {row_idx} tokens")
            targets = _require_nonneg_int(d.get("targets"), f"row {row_idx} targets")
            offset = _require_nonneg_int(d.get("offset"), f"row {row_idx} offset")
            target_start = _require_nonneg_int(d.get("target_start"), f"row {row_idx} target_start")
            if n_tok == 0 or targets != n_tok or offset != expected_offset or target_start != expected_target:
                return False, f"Document alignment error at row {row_idx}"

            local = offset - token_start
            rm = mask[local:local + n_tok]
            if np.any((rm != 0) & (rm != 1)):
                return False, f"Non-binary mask at row {row_idx}"
            if int(np.count_nonzero(rm)) != targets or int(tok[local + n_tok - 1]) != EOS:
                return False, f"Mask/EOS mismatch at row {row_idx}"

            starts = np.arange(0, n_tok, context, dtype=np.int64)
            counts = np.add.reduceat(rm != 0, starts, dtype=np.int64)
            bases = target_start + np.concatenate((np.array([0], dtype=np.int64), np.cumsum(counts)[:-1]))
            for s, c, base in zip(starts.tolist(), counts.tolist(), bases.tolist(), strict=True):
                if c == 0:
                    continue
                absolute = local + s
                previous = BOS if s == 0 else int(tok[absolute - 1])
                pending.append((absolute, min(context, n_tok - s), int(base), previous))
                if len(pending) == batch_size:
                    inputs, ids = _make_batch_inputs(pending, tok, mask, context)
                    bh = hashlib.sha256(inputs.tobytes(order="C")).digest()
                    running = hashlib.sha256(bytes.fromhex(running) + bh).hexdigest()
                    cursor += int(np.count_nonzero(ids >= 0))
                    batches += 1
                    pending = []
            expected_offset += n_tok
            expected_target += targets

        if pending:
            inputs, ids = _make_batch_inputs(pending, tok, mask, context)
            bh = hashlib.sha256(inputs.tobytes(order="C")).digest()
            running = hashlib.sha256(bytes.fromhex(running) + bh).hexdigest()
            cursor += int(np.count_nonzero(ids >= 0))
            batches += 1
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as err:
        return False, str(err)
    finally:
        for arr in (tok, mask):
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                mm.close()

    if expected_offset != token_end or cursor != token_end:
        return False, f"Document/cursor mismatch: ended at {cursor}, expected {token_end}"
    if running != end_ctl.get("batches"):
        return False, f"Rolling batch hash {running} differs from chain[{k + 1}].control.batches {end_ctl.get('batches')}"
    expected_batches = end_ctl.get("global_step", 0) - start_ctl.get("global_step", 0)
    if batches != expected_batches:
        return False, f"Batch count {batches} differs from chain delta {expected_batches}"

    return True, f"segment {k}->{k + 1} verified ({batches} batches)"


def main():
    p = argparse.ArgumentParser(
        description="Extract and verify document-aligned Wikipedia segment slices"
    )
    p.add_argument("--data", help="Prepared dataset directory (containing wikipedia/)")
    p.add_argument("--run", help="Run directory containing chain.jsonl (required for extraction)")
    p.add_argument("--segment", help="Segment index k to slice or verify (comma-separated for extraction)")
    p.add_argument("--all", action="store_true", help="Slice all document-aligned Wikipedia segments")
    p.add_argument("--out", help="Output slice directory in the shared #375 layout")
    p.add_argument("--verify", help="Verify an extracted slice directory (with --segment k)")
    anchored = p.add_mutually_exclusive_group()
    anchored.add_argument("--anchor", help="Anchor file to compare the slice chain against")
    anchored.add_argument("--no-anchor", action="store_true", help="Allow verifying a slice with no anchor yet")
    p.add_argument("--no-timestamps", action="store_true", help="Skip anchor RFC 3161 timestamp checks")
    a = p.parse_args()

    if a.verify:
        if a.segment is None:
            sys.exit("--segment k is required with --verify")
        try:
            k = int(str(a.segment).strip())
        except ValueError:
            sys.exit(f"Invalid --segment value: {a.segment!r}")
        ok, msg = verify_segment_slice(
            a.verify,
            k,
            anchor=a.anchor,
            no_anchor=a.no_anchor,
            no_timestamps=a.no_timestamps,
        )
        if ok:
            print(f"slice PASS: {msg}")
            return
        sys.exit(f"slice FAIL: {msg}")

    if not a.run:
        sys.exit("--run RUN is required when extracting segment slices")
    if not a.data:
        sys.exit("--data PREP is required when extracting segment slices")
    if not a.out:
        sys.exit("--out OUT_DIR is required when extracting segment slices")

    chain = read_chain(a.run)
    data_paths = resolve_data_paths(a.data)

    if a.all:
        segments = [
            i for i in range(len(chain) - 1)
            if chain[i].get("control", {}).get("phase") == "wikipedia"
            and chain[i + 1].get("control", {}).get("phase") == "wikipedia"
            and chain[i].get("control", {}).get("pos", [0, 0])[1] == 0
            and chain[i + 1].get("control", {}).get("pos", [0, 0])[1] == 0
        ]
        if not segments:
            sys.exit("No document-aligned Wikipedia segments found in chain")
    elif a.segment is not None:
        segments = [int(s.strip()) for s in str(a.segment).split(",") if s.strip()]
    else:
        sys.exit("Provide --segment <k> or --all to specify which segments to slice")

    results = [extract_segment_slice(data_paths, chain, k, a.out) for k in segments]
    stage_shared_files(data_paths, a.run, a.out)

    for info in results:
        seg = info["segment"]
        print(
            f"Extracted segment {seg[0]}->{seg[1]}: "
            f"{info['token_count']} tokens, {info['doc_byte_count']} doc bytes -> {a.out}"
        )


if __name__ == "__main__":
    main()
