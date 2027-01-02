"""Per-article membership proofs against OpenVerifiableLLM chain.jsonl.

Given a Wikipedia article page ID, proves which training segment
trained on it, or proves that an exclusion fork never saw it, tied to the
cryptographic chain commitments.

Usage:
    python simple/proof.py --data PREP --run RUN --article 12 > proof-12.json
    python simple/proof.py --data PREP --run RUN --article 12 --anchor ANCHOR.json
    python simple/proof.py --data PREP --run RUN --article 12 --no-anchor   # run with no anchor yet

Before proving anything, the chain is compared with RUN/anchor.json (or --anchor) and the
anchor's RFC 3161 timestamps, the same check as `ovl.py verify`. The proof JSON goes to stdout and
the progress lines to stderr, so stdout can be redirected to a file.

--no-anchor only allows a run that has no anchor.json yet: the proof's "anchor" is then null and a
warning is printed. If RUN/anchor.json exists, it is still checked, as in verify, so --no-anchor
cannot be used to skip a mismatching anchor. --no-timestamps skips only the timestamp check, and
the proof's "anchor.timestamps" is then null. See docs/verify.md for an example proof.
"""

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ovl import check_anchor, read_chain


def _match_article_row(line, target_id):
    """Return parsed row dict if line is a JSON object matching target_id, else None."""
    stripped = line.strip()
    if not stripped:
        return None
    try:
        d = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    # documents.jsonl identity format: [source_sha256, page_id, revision_id]
    ident = d.get("identity")
    if isinstance(ident, list) and len(ident) >= 2 and str(ident[1]) == target_id:
        return d
    return None


def find_article(data_dir, article_id):
    """Find article by Wikipedia page_id in documents.jsonl."""
    if article_id is None or not str(article_id).strip():
        return None
    target_id = str(article_id).strip()
    path = Path(data_dir) / "wikipedia" / "documents.jsonl"
    if not path.is_file():
        sys.exit(f"{path} not found")
    with path.open("rb") as f:
        for line in f:
            d = _match_article_row(line, target_id)
            if d is not None:
                return d
    return None


def _verify_data_and_select(data_dir, chain_entry_0, article_id=None):
    """Verify stream.json and documents.jsonl in one binary pass; optionally select article_id."""
    if chain_entry_0.get("kind") != "initial":
        return False, "chain genesis entry kind is not 'initial'", None
    stream_path = Path(data_dir) / "wikipedia" / "stream.json"
    if not stream_path.is_file():
        return False, "stream.json not found", None
    stream_bytes = stream_path.read_bytes()
    stream_hash = hashlib.sha256(stream_bytes).hexdigest()
    data_field = chain_entry_0.get("data")
    expected = data_field.get("wikipedia") if isinstance(data_field, dict) else None
    if not expected:
        return False, "chain genesis entry has no wikipedia data commitment", None
    if stream_hash != expected:
        return (
            False,
            f"stream.json hash {stream_hash} differs from chain genesis {expected}",
            None,
        )

    # Verify documents.jsonl matches the hash listed in stream.json
    try:
        stream_meta = json.loads(stream_bytes.decode("utf-8"))
        doc_files = [
            f
            for f in stream_meta.get("files", [])
            if isinstance(f, dict) and (f.get("path") == "documents.jsonl" or f.get("name") == "documents.jsonl")
        ]
        if len(doc_files) != 1 or "sha256" not in doc_files[0]:
            return False, "expected one documents.jsonl entry with a sha256 digest in stream.json files table", None
        expected_doc_hash = doc_files[0]["sha256"]

        target_id = str(article_id).strip() if article_id is not None and str(article_id).strip() else None
        selected = None

        # Hash and select from the same opened stream so documents.jsonl cannot be swapped between check and lookup.
        doc_file_path = Path(data_dir) / "wikipedia" / "documents.jsonl"
        h = hashlib.sha256()
        with doc_file_path.open("rb") as f:
            if article_id is None:
                while chunk := f.read(65536):
                    h.update(chunk)
            else:
                # Match ovl_pipeline rows()/parse_json() 16 MiB line bound.
                while line := f.readline((1 << 24) + 1):
                    if len(line) > 1 << 24:
                        raise ValueError("document index row exceeds 16 MiB")
                    h.update(line)
                    if target_id is not None and selected is None:
                        selected = _match_article_row(line, target_id)
        actual_doc_hash = h.hexdigest()

        if actual_doc_hash != expected_doc_hash:
            return (
                False,
                f"documents.jsonl hash {actual_doc_hash} differs from stream.json {expected_doc_hash}",
                None,
            )
    except Exception as e:
        return False, f"failed checking stream.json file table: {e}", None

    return True, stream_hash, selected


def verify_data_commitment(data_dir, chain_entry_0):
    """Check that stream.json matches genesis commitment in chain.jsonl entry 0."""
    bound, info, _ = _verify_data_and_select(data_dir, chain_entry_0)
    return bound, info

def _require_int_field(doc, field):
    if field not in doc:
        raise ValueError(f"document is missing required '{field}' field")
    val = doc[field]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"document '{field}' must be an int, got {type(val).__name__}"
        )
    return val


def build_membership_proof(doc, chain, data_bound, data_hash, verify_flags=""):
    target_start = _require_int_field(doc, "target_start")
    target_count = _require_int_field(doc, "targets")
    if target_start < 0:
        raise ValueError(
            f"document 'target_start' must be non-negative, got {target_start}"
        )
    if target_count < 0:
        raise ValueError(f"document 'targets' must be non-negative, got {target_count}")
    target_end = target_start + target_count

    # documents.jsonl identity format: [source_sha256, page_id, revision_id]
    ident = doc.get("identity", [])
    source_sha256 = str(ident[0]) if len(ident) > 0 else None
    page_id = str(ident[1]) if len(ident) > 1 else None
    revision_id = str(ident[2]) if len(ident) > 2 else None

    # Find the Wikipedia phase boundaries
    segments = []
    is_excluded = False
    exclusion_detail = None

    # Scan every entry for exclusions (including if the fork entry is the last entry)
    for k, entry in enumerate(chain):
        control = entry.get("control", {})
        exclude_ranges = control.get("exclude", {}).get("wikipedia", [])
        for ex_start, ex_len in exclude_ranges:
            if (
                not is_excluded
                and ex_start <= target_start
                and (ex_start + ex_len) >= target_end
            ):
                # An exclusion only shows the run never saw the article if it was in force
                # before the run reached it. `fork` refuses a document trained before the
                # fork and `verify` checks every excluded range starts at or after the fork
                # entry's cursor, so do not report "excluded" for a chain that breaks that.
                cursor = control.get("cursor")
                if cursor is None:
                    sys.exit(
                        f"chain entry {k} excludes targets [{ex_start}, {ex_start + ex_len}) "
                        "but has no cursor, so the chain does not show the exclusion came "
                        "before the run reached that range"
                    )
                # Not isinstance: bool is a subclass of int.
                if type(cursor) is not int:
                    sys.exit(
                        f"chain entry {k} excludes targets [{ex_start}, {ex_start + ex_len}) "
                        f"but its cursor {cursor!r} is not an integer"
                    )
                if ex_start < cursor:
                    sys.exit(
                        f"chain entry {k} excludes targets [{ex_start}, {ex_start + ex_len}) "
                        f"but its cursor {cursor} is already past the start of that range, "
                        "so the run had trained on part of the article before the exclusion"
                    )
                # The entry's own cursor is not enough: an earlier entry may already have
                # trained past ex_start. Conversation cursors restart at 0, so skip them.
                for j, prior in enumerate(chain[:k]):
                    prior_control = prior.get("control", {})
                    reached = prior_control.get("cursor")
                    if (
                        prior_control.get("phase") == "wikipedia"
                        and type(reached) is int
                        and reached > ex_start
                    ):
                        sys.exit(
                            f"chain entry {k} excludes targets "
                            f"[{ex_start}, {ex_start + ex_len}) but chain entry {j} had "
                            f"already reached cursor {reached}, so the run had trained on "
                            "part of the article before the exclusion"
                        )
                is_excluded = True
                exclusion_detail = {
                    "at_boundary": k,
                    "excluded_range": [ex_start, ex_start + ex_len],
                    "fork_entry_state": entry.get("state"),
                }

    for k in range(len(chain) - 1):
        c_k = chain[k].get("control", {})
        c_next = chain[k + 1].get("control", {})

        if c_k.get("phase") != "wikipedia":
            continue

        cur_start = c_k.get("cursor", 0)
        cur_end = c_next.get("cursor", cur_start)

        # Check interval overlap
        overlap_start = max(target_start, cur_start)
        overlap_end = min(target_end, cur_end)
        if overlap_start < overlap_end:
            segments.append(
                {
                    "segment": k,
                    "boundary_start": k,
                    "boundary_end": k + 1,
                    "cursor_interval": [cur_start, cur_end],
                    "article_overlap_targets": [overlap_start, overlap_end],
                    "boundary_start_state": chain[k].get("state"),
                    "boundary_end_state": chain[k + 1].get("state"),
                    "verify_cmd": f"python simple/ovl.py verify --data PREP --run RUN --segment {k}{verify_flags}",
                }
            )

    status = "excluded" if is_excluded else ("trained" if segments else "unreached")

    proof = {
        "article": {
            "page_id": page_id,
            "revision_id": revision_id,
            "source_sha256": source_sha256,
            "targets": {
                "start": target_start,
                "end": target_end,
                "count": target_count,
            },
            "tokens": doc.get("tokens"),
        },
        "membership_status": status,
        "data_provenance": {
            "bound_to_chain": data_bound,
            "stream_genesis_hash": data_hash,
        },
        "segments": [] if is_excluded else [s["segment"] for s in segments],
        "segment_details": [] if is_excluded else segments,
    }

    if is_excluded:
        proof["exclusion_proof"] = exclusion_detail

    return proof


def main():
    p = argparse.ArgumentParser(
        description="Prove Wikipedia article membership in OpenVerifiableLLM training"
    )
    p.add_argument(
        "--data",
        required=True,
        help="Prepared data directory (containing wikipedia/documents.jsonl)",
    )
    p.add_argument(
        "--run", required=True, help="Run directory (containing chain.jsonl)"
    )
    p.add_argument(
        "--article", required=True, help="Wikipedia page ID (e.g. 12)"
    )
    anchored = p.add_mutually_exclusive_group()
    anchored.add_argument(
        "--anchor", help="Anchor file to compare the chain with (default: RUN/anchor.json)"
    )
    anchored.add_argument(
        "--no-anchor",
        action="store_true",
        help="Allow a run with no anchor.json yet (an existing RUN/anchor.json is still checked)",
    )
    p.add_argument(
        "--no-timestamps",
        action="store_true",
        help="Skip the anchor's RFC 3161 timestamp check",
    )
    a = p.parse_args()

    chain = read_chain(a.run)
    # The links in chain.jsonl only show that the entries follow each other. Anyone can rewrite
    # them, so tie the chain to its timestamped anchor before proving anything from it, as verify does.
    # Progress lines go to stderr so stdout stays the proof JSON.
    anchor = check_anchor(
        a.run, chain, a.anchor, a.no_anchor, a.no_timestamps, out=sys.stderr
    )
    bound, data_hash, doc = _verify_data_and_select(a.data, chain[0], a.article)
    if not bound:
        sys.exit(f"data commitment check failed: {data_hash}")
    if not doc:
        sys.exit(
            f"Article page ID '{a.article}' not found in {Path(a.data) / 'wikipedia' / 'documents.jsonl'}"
        )
    # Each segment's verify command checks the anchor the same way as this proof did.
    # --anchor=FILE, not --anchor FILE, so that a file name starting with "-" is not read as an option.
    verify_flags = f" --anchor={shlex.quote(a.anchor)}" if a.anchor else " --no-anchor" if anchor is None else ""
    if a.no_timestamps and anchor is not None:  # with no anchor there are no timestamps to skip
        verify_flags += " --no-timestamps"
    try:
        proof = build_membership_proof(doc, chain, bound, data_hash, verify_flags)
    except ValueError as err:
        sys.exit(f"invalid proof input: {err}")
    # What the proof is tied to: the anchored chain head, or null with --no-anchor.
    proof["anchor"] = None
    if anchor:
        proof["anchor"] = {
            "path": anchor["anchor"],
            "chain_entries": len(chain),
            "chain_head_sha256": hashlib.sha256(
                json.dumps(chain[-1], sort_keys=True).encode()
            ).hexdigest(),
            "timestamps": anchor["timestamps"],
        }

    print(json.dumps(proof, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
