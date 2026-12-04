"""Extract per-segment prepared dataset slices from chain boundary commitments.

Usage:
    python simple/slice_prep.py --data PREP --run RUN --segment 0 --out SLICES/
    python simple/slice_prep.py --data PREP --run RUN --all --out SLICES/
    python simple/slice_prep.py --verify SLICES/segment-0-1-manifest.json --run RUN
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


def copy_byte_range(src_path, dst_path, start_byte, num_bytes):
    h = hashlib.sha256()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with src_path.open("rb") as src, dst_path.open("wb") as dst:
        src.seek(start_byte)
        remaining = num_bytes
        while remaining > 0:
            to_read = min(CHUNK_SIZE, remaining)
            chunk = src.read(to_read)
            if not chunk:
                break
            dst.write(chunk)
            h.update(chunk)
            remaining -= len(chunk)
        if remaining > 0:
            sys.exit(
                f"Unexpected EOF while reading {src_path}: expected {num_bytes} bytes, "
                f"got {num_bytes - remaining}"
            )
    return h.hexdigest(), num_bytes


def extract_segment_slice(data_paths, chain, k, out_dir):
    if not (0 <= k < len(chain) - 1):
        sys.exit(f"Segment index {k} out of bounds for chain length {len(chain)}")

    start_entry = chain[k]
    end_entry = chain[k + 1]

    phase = start_entry.get("control", {}).get("phase", "wikipedia")
    end_phase = end_entry.get("control", {}).get("phase", phase)
    if phase != end_phase:
        sys.exit(f"Cannot slice across different phases: {phase} -> {end_phase}")

    pos_start = start_entry.get("control", {}).get("pos", [0, 0])
    pos_end = end_entry.get("control", {}).get("pos", [0, 0])
    cur_start = start_entry.get("control", {}).get("cursor", 0)
    cur_end = end_entry.get("control", {}).get("cursor", 0)

    doc_byte_start = int(pos_start[0])
    doc_byte_end = int(pos_end[0])
    if doc_byte_end <= doc_byte_start:
        sys.exit(
            f"Invalid document byte interval [{doc_byte_start}, {doc_byte_end}] "
            f"for segment {k} -> {k + 1}"
        )

    if cur_end <= cur_start:
        sys.exit(
            f"Invalid token cursor interval [{cur_start}, {cur_end}] "
            f"for segment {k} -> {k + 1}"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prefix = f"segment-{k}-{k + 1}"
    doc_file = out_path / f"{prefix}-documents.jsonl"
    tok_file = out_path / f"{prefix}-tokens.u16"
    mask_file = out_path / f"{prefix}-mask.u8"
    manifest_file = out_path / f"{prefix}-manifest.json"

    doc_hash, doc_size = copy_byte_range(
        data_paths["documents"],
        doc_file,
        doc_byte_start,
        doc_byte_end - doc_byte_start,
    )

    tok_start_byte = cur_start * 2
    tok_byte_count = (cur_end - cur_start) * 2
    tok_hash, tok_size = copy_byte_range(
        data_paths["tokens"],
        tok_file,
        tok_start_byte,
        tok_byte_count,
    )

    mask_start_byte = cur_start
    mask_byte_count = cur_end - cur_start
    mask_hash, mask_size = copy_byte_range(
        data_paths["mask"],
        mask_file,
        mask_start_byte,
        mask_byte_count,
    )

    genesis_data = chain[0].get("data", {})
    manifest = {
        "format": "ovl-segment-slice-v1",
        "segment": [k, k + 1],
        "phase": phase,
        "token_range": [cur_start, cur_end],
        "token_count": cur_end - cur_start,
        "doc_byte_range": [doc_byte_start, doc_byte_end],
        "doc_byte_count": doc_size,
        "files": {
            "documents": {
                "filename": doc_file.name,
                "sha256": doc_hash,
                "bytes": doc_size,
            },
            "tokens": {
                "filename": tok_file.name,
                "sha256": tok_hash,
                "bytes": tok_size,
            },
            "mask": {
                "filename": mask_file.name,
                "sha256": mask_hash,
                "bytes": mask_size,
            },
        },
        "chain_commitments": {
            "start_state": start_entry.get("state"),
            "end_state": end_entry.get("state"),
            "start_batches": start_entry.get("control", {}).get("batches"),
            "end_batches": end_entry.get("control", {}).get("batches"),
            "genesis_data_hash": genesis_data.get(phase),
        },
    }

    manifest_file.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _copy_if_different(src_path, dst_path):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() != dst_path.resolve():
        shutil.copy2(src_path, dst_path)


def stage_shared_files(data_paths, run_dir, out_dir):
    """Copy chain.jsonl, stream manifest, and anchor proofs once into the slice root."""
    out_path = Path(out_dir)
    run_path = Path(run_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    _copy_if_different(run_path / "chain.jsonl", out_path / "chain.jsonl")
    _copy_if_different(data_paths["stream"], out_path / "source" / "wikipedia-stream.json")

    anchor_files = ("anchor.json", "anchor.digicert.tsr", "anchor.freetsa.tsr")
    for fname in anchor_files:
        src = run_path / fname
        if src.is_file():
            _copy_if_different(src, out_path / "release" / "simple-run" / fname)


def verify_slice_manifest(manifest, slice_dir, chain):
    if manifest.get("format") != "ovl-segment-slice-v1":
        return False, f"Unknown slice format: {manifest.get('format')}"

    seg = manifest.get("segment")
    if not seg or len(seg) != 2:
        return False, "Invalid segment indices in manifest"
    k_start, k_end = seg[0], seg[1]
    if k_end != k_start + 1:
        return False, f"Segment interval [{k_start}, {k_end}] must be adjacent"
    if not (0 <= k_start < len(chain) - 1):
        return False, f"Segment {k_start} out of bounds for chain length {len(chain)}"

    start_entry = chain[k_start]
    end_entry = chain[k_end]

    token_range = manifest.get("token_range")
    if token_range != [start_entry["control"]["cursor"], end_entry["control"]["cursor"]]:
        return False, "Manifest token range differs from chain boundary cursors"

    doc_byte_range = manifest.get("doc_byte_range")
    expected_doc_range = [start_entry["control"]["pos"][0], end_entry["control"]["pos"][0]]
    if doc_byte_range != expected_doc_range:
        return False, "Manifest doc byte range differs from chain boundary positions"

    comm = manifest.get("chain_commitments", {})
    if comm.get("start_state") != start_entry.get("state"):
        return False, "Manifest start state differs from chain entry"
    if comm.get("end_state") != end_entry.get("state"):
        return False, "Manifest end state differs from chain entry"
    if comm.get("start_batches") != start_entry.get("control", {}).get("batches"):
        return False, "Manifest start batches differ from chain entry"
    if comm.get("end_batches") != end_entry.get("control", {}).get("batches"):
        return False, "Manifest end batches differ from chain entry"

    slice_path = Path(slice_dir)
    for name, f_info in manifest.get("files", {}).items():
        fname = f_info.get("filename")
        if not fname:
            return False, f"File entry {name} missing filename"
        fpath = slice_path / fname
        if not fpath.is_file():
            return False, f"Missing slice file on disk: {fpath}"
        actual_size = fpath.stat().st_size
        if actual_size != f_info.get("bytes"):
            return False, f"File {fname} size {actual_size} differs from expected {f_info.get('bytes')}"
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_hash != f_info.get("sha256"):
            return False, f"File {fname} hash {actual_hash} differs from expected {f_info.get('sha256')}"

    return True, f"segment {k_start}->{k_end} slice verified"


def main():
    p = argparse.ArgumentParser(
        description="Extract and verify per-segment prepared dataset slices"
    )
    p.add_argument("--data", help="Prepared dataset directory (containing wikipedia/)")
    p.add_argument("--run", required=True, help="Run directory (containing chain.jsonl)")
    p.add_argument("--segment", help="Segment index k to slice (e.g. 0, or comma-separated list)")
    p.add_argument("--all", action="store_true", help="Slice all valid segments in the phase")
    p.add_argument("--out", help="Output directory to write extracted slices")
    p.add_argument("--verify", help="Path to a slice manifest JSON to verify against the chain")
    a = p.parse_args()

    chain = read_chain(a.run)

    if a.verify:
        vpath = Path(a.verify)
        if not vpath.is_file():
            sys.exit(f"Manifest file {vpath} not found")
        try:
            manifest = json.loads(vpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            sys.exit(f"Invalid JSON in manifest {vpath}: {err}")
        ok, msg = verify_slice_manifest(manifest, vpath.parent, chain)
        if ok:
            print(f"slice PASS: {msg}")
            return
        sys.exit(f"slice FAIL: {msg}")

    if not a.data:
        sys.exit("--data PREP is required when extracting segment slices")
    if not a.out:
        sys.exit("--out OUT_DIR is required when extracting segment slices")

    data_paths = resolve_data_paths(a.data)

    if a.all:
        segments = [
            i for i in range(len(chain) - 1)
            if chain[i].get("control", {}).get("phase") == "wikipedia"
            and chain[i + 1].get("control", {}).get("phase") == "wikipedia"
        ]
    elif a.segment:
        segments = [int(s.strip()) for s in a.segment.split(",") if s.strip()]
    else:
        sys.exit("Provide --segment <k> or --all to specify which segments to slice")

    stage_shared_files(data_paths, a.run, a.out)

    for k in segments:
        manifest = extract_segment_slice(data_paths, chain, k, a.out)
        print(
            f"Extracted segment {k}->{k + 1}: "
            f"{manifest['token_count']} tokens, "
            f"{manifest['doc_byte_count']} doc bytes -> {a.out}"
        )


if __name__ == "__main__":
    main()
