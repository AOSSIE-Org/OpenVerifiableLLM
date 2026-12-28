"""Extract document-aligned Wikipedia segment slices in the shared #375 layout.

Supports Wikipedia-phase segments (`wikipedia -> wikipedia`) with
document-aligned boundaries (`pos[1] == 0`) only; mid-document boundaries and
non-Wikipedia phases are rejected by `--segment` and skipped by `--all`.

Usage:
    python simple/slice_prep.py --data PREP --run RUN --segment 30 --out SLICES/
    python simple/slice_prep.py --data PREP --run RUN --all --out SLICES/
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ovl import read_chain

CHUNK_SIZE = 4 * 1024 * 1024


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

    try:
        cur_start = _require_nonneg_int(start_ctl.get("cursor"), "start cursor")
        cur_end = _require_nonneg_int(end_ctl.get("cursor"), "end cursor")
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
            raise ValueError(f"Document row {row_idx} is empty")
        d = json.loads(raw.decode("utf-8"))
        if not isinstance(d, dict):
            raise ValueError(f"Document row {row_idx} is not a JSON object")
        n_tok = _require_nonneg_int(d.get("tokens"), f"document row {row_idx} tokens")
        targets = _require_nonneg_int(d.get("targets"), f"document row {row_idx} targets")
        offset = _require_nonneg_int(d.get("offset"), f"document row {row_idx} offset")
        target_start = _require_nonneg_int(d.get("target_start"), f"document row {row_idx} target_start")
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


def main():
    p = argparse.ArgumentParser(
        description="Extract document-aligned Wikipedia segment slices in the shared #375 layout"
    )
    p.add_argument("--data", required=True, help="Prepared dataset directory (containing wikipedia/)")
    p.add_argument("--run", required=True, help="Run directory containing chain.jsonl")
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--segment", help="Segment index k to slice (comma-separated for multiple)")
    selection.add_argument("--all", action="store_true", help="Slice all document-aligned Wikipedia segments")
    p.add_argument("--out", required=True, help="New or empty output slice directory")
    a = p.parse_args()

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
    else:
        parts = [part.strip() for part in a.segment.split(",")]
        if any(not part.isascii() or not part.isdigit() for part in parts):
            p.error("--segment requires one or more comma-separated segment indices")
        segments = [int(part) for part in parts]

    output = Path(a.out)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        p.error("--out must be a new or empty directory")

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
