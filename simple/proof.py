"""Per-article membership proofs against OpenVerifiableLLM chain.jsonl.

Given a Wikipedia article page ID, proves which training segment
trained on it, or proves that an exclusion fork never saw it (or skipped part
of it), tied to the cryptographic chain commitments.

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
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            # documents.jsonl identity format: [source_sha256, page_id, revision_id]
            ident = d.get("identity")
            if (
                isinstance(ident, list)
                and len(ident) >= 2
                and str(ident[1]) == target_id
            ):
                return d
    return None


def verify_data_commitment(data_dir, chain_entry_0):
    """Check that stream.json matches genesis commitment in chain.jsonl entry 0."""
    if chain_entry_0.get("kind") != "initial":
        return False, "chain genesis entry kind is not 'initial'"
    stream_path = Path(data_dir) / "wikipedia" / "stream.json"
    if not stream_path.is_file():
        return False, "stream.json not found"
    stream_bytes = stream_path.read_bytes()
    stream_hash = hashlib.sha256(stream_bytes).hexdigest()
    expected = chain_entry_0.get("data", {}).get("wikipedia")
    if not expected:
        return False, "chain genesis entry has no wikipedia data commitment"
    if stream_hash != expected:
        return (
            False,
            f"stream.json hash {stream_hash} differs from chain genesis {expected}",
        )

    # Verify documents.jsonl matches the hash listed in stream.json
    try:
        stream_meta = json.loads(stream_bytes.decode("utf-8"))
        doc_files = [
            f
            for f in stream_meta.get("files", [])
            if f.get("path") == "documents.jsonl" or f.get("name") == "documents.jsonl"
        ]
        if not doc_files:
            return False, "documents.jsonl not listed in stream.json files table"
        expected_doc_hash = doc_files[0]["sha256"]

        # Chunked stream hashing to avoid loading large documents.jsonl into memory
        doc_file_path = Path(data_dir) / "wikipedia" / "documents.jsonl"
        h = hashlib.sha256()
        with doc_file_path.open("rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        actual_doc_hash = h.hexdigest()

        if actual_doc_hash != expected_doc_hash:
            return (
                False,
                f"documents.jsonl hash {actual_doc_hash} differs from stream.json {expected_doc_hash}",
            )
    except Exception as e:
        return False, f"failed checking stream.json file table: {e}"

    return True, stream_hash

def _require_int_field(doc, field):
    if field not in doc:
        raise ValueError(f"document is missing required '{field}' field")
    val = doc[field]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"document '{field}' must be an int, got {type(val).__name__}"
        )
    return val


def _inside(start, end, ranges):
    """The parts of [start, end) that lie in some [s, s + n) of ranges, merged and in order."""
    parts = []
    for s, n in sorted(ranges):
        a, b = max(start, s), min(end, s + n)
        if a < b:
            if parts and a <= parts[-1][1]:
                parts[-1][1] = max(parts[-1][1], b)
            else:
                parts.append([a, b])
    return parts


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
    touching = []  # recorded exclusion ranges [start, count] that cover some of the article
    first_at = None  # (index, state) of the first entry that records one of them

    # Scan every entry for exclusions (including if the fork entry is the last entry)
    for k, entry in enumerate(chain):
        control = entry.get("control", {})
        exclude_ranges = control.get("exclude", {}).get("wikipedia", [])
        for ex_start, ex_len in exclude_ranges:
            covers = ex_start <= target_start and (ex_start + ex_len) >= target_end
            overlaps = ex_start < target_end and target_start < ex_start + ex_len
            if [ex_start, ex_len] not in touching and (covers or overlaps):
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
                touching.append([ex_start, ex_len])
                if first_at is None:
                    first_at = (k, entry.get("state"))

    # One range can exclude the whole document, or several can together. Ranges from
    # `fork --exclude-ranges` can also skip only part of it: that is "partly_excluded".
    excluded_targets = _inside(target_start, target_end, touching)
    covered_by_one = next(
        ([s, s + n] for s, n in touching if s <= target_start and s + n >= target_end), None
    )
    is_excluded = covered_by_one is not None or excluded_targets == [[target_start, target_end]]
    exclusion_detail = None
    if touching:
        exclusion_detail = {"at_boundary": first_at[0]}
        if covered_by_one is not None:
            exclusion_detail["excluded_range"] = covered_by_one
        else:
            exclusion_detail["excluded_ranges"] = [[s, s + n] for s, n in sorted(touching)]
            exclusion_detail["excluded_targets"] = excluded_targets
        exclusion_detail["fork_entry_state"] = first_at[1]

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
            # Targets in a range excluded at entry k were skipped in this segment, not trained.
            skipped = _inside(overlap_start, overlap_end, c_k.get("exclude", {}).get("wikipedia", []))
            if skipped == [[overlap_start, overlap_end]]:
                continue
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
            if skipped:
                segments[-1]["excluded_targets"] = skipped

    if is_excluded:
        status = "excluded"
    elif excluded_targets:
        status = "partly_excluded"
    else:
        status = "trained" if segments else "unreached"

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

    if exclusion_detail:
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
    doc = find_article(a.data, a.article)
    if not doc:
        sys.exit(
            f"Article page ID '{a.article}' not found in {Path(a.data) / 'wikipedia' / 'documents.jsonl'}"
        )

    bound, data_hash = verify_data_commitment(a.data, chain[0])
    if not bound:
        sys.exit(f"data commitment check failed: {data_hash}")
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
