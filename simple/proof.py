"""Per-article membership proofs against OpenVerifiableLLM chain.jsonl.

Given a Wikipedia article page ID, proves which training segment
trained on it, or proves that an exclusion fork never saw it, tied to the
cryptographic chain commitments.

Usage:
    python simple/proof.py --data PREP --run RUN --article 12 > proof-12.json
    python simple/proof.py --data PREP --run RUN --article 12,39 --out proofs.json
    python simple/proof.py --data PREP --run RUN --article 12 --anchor ANCHOR.json
    python simple/proof.py --data PREP --run RUN --article 12 --no-anchor   # run with no anchor yet
    python simple/proof.py --verify proofs.json --run RUN [--data PREP]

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
from stamp import entry_hash


def parse_article_args(raw_articles):
    """Flatten comma-separated or repeated --article values while preserving order."""
    article_ids = []
    for arg in raw_articles:
        for item in str(arg).split(","):
            item = item.strip()
            if item and item not in article_ids:
                article_ids.append(item)
    return article_ids


def find_articles(data_dir, article_ids):
    """Find articles by Wikipedia page_id set in documents.jsonl in a single pass."""
    targets = {str(i).strip() for i in article_ids if str(i).strip()}
    if not targets:
        return {}
    path = Path(data_dir) / "wikipedia" / "documents.jsonl"
    if not path.is_file():
        sys.exit(f"{path} not found")
    found = {}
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
                and str(ident[1]) in targets
            ):
                target_id = str(ident[1])
                found.setdefault(target_id, d)
                if len(found) == len(targets):
                    break
    return found


def find_article(data_dir, article_id):
    """Find article by Wikipedia page_id in documents.jsonl."""
    if article_id is None or not str(article_id).strip():
        return None
    res = find_articles(data_dir, {article_id})
    return res.get(str(article_id).strip())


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


def _matching_wikipedia_segments(chain, target_start, target_end, verify_flags=""):
    segments = []
    for k in range(len(chain) - 1):
        c_k = chain[k].get("control", {})
        c_next = chain[k + 1].get("control", {})

        if c_k.get("phase") != "wikipedia":
            continue

        cur_start = c_k.get("cursor", 0)
        cur_end = c_next.get("cursor", cur_start)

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
    return segments


def _exclusion_cursor(control, index):
    """Require a valid target position before accepting an exclusion."""
    label = f"chain entry {index}"
    cursor = control.get("cursor")
    if cursor is None:
        sys.exit(f"{label} has no cursor, so the chain cannot establish when training reached the range")
    # JSON booleans are not target positions, even though bool subclasses int.
    if type(cursor) is not int:
        sys.exit(f"{label}: cursor {cursor!r} is not an integer")
    if cursor < 0:
        sys.exit(f"{label}: cursor {cursor} is negative")
    return cursor


def _exclusion_proof(chain, target_start, target_end):
    """Check the first covering exclusion, before later entries carry it forward."""
    for k, entry in enumerate(chain):
        exclude = entry.get("control", {}).get("exclude", {})
        if not isinstance(exclude, dict) or not isinstance(exclude.get("wikipedia", []), list):
            sys.exit(f"malformed exclusion at chain entry {k}")
        exclude_ranges = exclude.get("wikipedia", [])
        for item in exclude_ranges:
            if (not isinstance(item, (list, tuple)) or len(item) != 2
                    or any(type(v) is not int for v in item) or item[0] < 0 or item[1] <= 0):
                sys.exit(f"malformed exclusion at chain entry {k}")
    for k, entry in enumerate(chain):
        control = entry.get("control", {})
        for ex_start, ex_len in control.get("exclude", {}).get("wikipedia", []):
            if ex_start > target_start or ex_start + ex_len < target_end:
                continue
            if entry.get("kind") != "fork":
                sys.exit(f"exclusion at chain entry {k} must originate at a fork")
            label = f"chain entry {k} excludes targets [{ex_start}, {ex_start + ex_len})"
            cursor = _exclusion_cursor(control, k)
            if ex_start < cursor:
                sys.exit(
                    f"{label} but its cursor {cursor} is already past the start of that range, "
                    "so the run had trained on part of the article before the exclusion"
                )
            # The entry's own cursor is not enough: an earlier entry may already have
            # trained past ex_start. Conversation cursors restart at 0, so skip them.
            for j, prior in enumerate(chain[:k]):
                prior_control = prior.get("control", {})
                if prior_control.get("phase") != "wikipedia":
                    continue
                reached = _exclusion_cursor(prior_control, j)
                if reached > ex_start:
                    sys.exit(
                        f"{label} but chain entry {j} had "
                        f"already reached cursor {reached}, so the run had trained on "
                        "part of the article before the exclusion"
                    )
            return {
                "at_boundary": k,
                "excluded_range": [ex_start, ex_start + ex_len],
                "fork_entry_state": entry.get("state"),
            }
    return None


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

    ident = doc.get("identity", [])
    source_sha256 = str(ident[0]) if len(ident) > 0 else None
    page_id = str(ident[1]) if len(ident) > 1 else None
    revision_id = str(ident[2]) if len(ident) > 2 else None

    exclusion_detail = _exclusion_proof(chain, target_start, target_end)
    is_excluded = exclusion_detail is not None

    segments = _matching_wikipedia_segments(chain, target_start, target_end, verify_flags)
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


def verify_proof(proof, chain, anchor=None, docs=None):
    """Offline verification of a membership proof against trusted chain, anchor, and optional docs."""
    if not isinstance(proof, dict):
        return False, "proof must be a JSON object"
    if not chain:
        return False, "chain is empty"

    article_info = proof.get("article")
    if not isinstance(article_info, dict):
        return False, "proof missing article metadata"
    page_id = article_info.get("page_id")
    target_info = article_info.get("targets")
    if not isinstance(target_info, dict):
        return False, "proof missing article target start/end boundaries"
    target_start = target_info.get("start")
    target_end = target_info.get("end")
    target_count = target_info.get("count")
    if target_start is None or target_end is None:
        return False, "proof missing article target start/end boundaries"
    if type(target_start) is not int or type(target_end) is not int or target_start < 0 or target_end < target_start:
        return False, f"invalid article target boundaries [{target_start!r}, {target_end!r})"
    if target_count is not None and (type(target_count) is not int or target_end - target_start != target_count):
        return False, f"article target count {target_count!r} does not match range [{target_start}, {target_end})"

    if docs is not None:
        pid = None if page_id is None else str(page_id).strip()
        if not pid or pid not in docs:
            return False, f"article page_id {page_id!r} not found in committed documents.jsonl"
        doc = docs[pid]
        doc_start = doc.get("target_start")
        doc_targets = doc.get("targets")
        if doc_start != target_start or (doc_start + doc_targets) != target_end:
            return False, (
                f"article {pid} target range [{target_start}, {target_end}) differs from "
                f"documents.jsonl range [{doc_start}, {doc_start + doc_targets})"
            )
        ident = doc.get("identity", [])
        if len(ident) > 0 and article_info.get("source_sha256") != str(ident[0]):
            return False, f"article {pid} source_sha256 differs from documents.jsonl"
        if len(ident) > 2 and article_info.get("revision_id") != str(ident[2]):
            return False, f"article {pid} revision_id differs from documents.jsonl"

    data_prov = proof.get("data_provenance")
    if not isinstance(data_prov, dict):
        return False, "proof missing data_provenance"
    expected_data_hash = chain[0].get("data", {}).get("wikipedia")
    if not isinstance(expected_data_hash, str) or not expected_data_hash:
        return False, "chain missing Wikipedia genesis commitment"
    if data_prov.get("stream_genesis_hash") != expected_data_hash:
        return False, (
            f"proof genesis hash {data_prov.get('stream_genesis_hash')} differs from "
            f"chain genesis {expected_data_hash}"
        )

    try:
        valid_excl = _exclusion_proof(chain, target_start, target_end)
    except SystemExit as err:
        return False, str(err)
    is_excluded = valid_excl is not None
    expected_segments = _matching_wikipedia_segments(chain, target_start, target_end)
    expected_seg_ids = [s["segment"] for s in expected_segments]

    status = proof.get("membership_status")
    if status == "trained":
        if is_excluded:
            return False, "proof claims 'trained' but chain records an exclusion covering this article"
        if not expected_segments:
            return False, "proof claims 'trained' but no Wikipedia segment overlaps article targets"
        seg_details = proof.get("segment_details")
        if not isinstance(seg_details, list) or not seg_details:
            return False, "trained proof contains no segment_details"
        if proof.get("segments") != expected_seg_ids:
            return False, f"proof segments {proof.get('segments')} do not match expected chain segments {expected_seg_ids}"
        if len(seg_details) != len(expected_segments):
            return False, (
                f"trained proof segment_details length ({len(seg_details)}) does not match "
                f"complete chain overlap count ({len(expected_segments)})"
            )
        checked_fields = (
            "segment",
            "boundary_start",
            "boundary_end",
            "cursor_interval",
            "article_overlap_targets",
            "boundary_start_state",
            "boundary_end_state",
        )
        for s, want in zip(seg_details, expected_segments, strict=True):
            if not isinstance(s, dict):
                return False, "segment_details entries must be JSON objects"
            k = want["segment"]
            if s.get("segment") != k:
                return False, f"segment_details mismatch: expected segment {k}, got {s.get('segment')}"
            if s.get("boundary_start") != k or s.get("boundary_end") != k + 1:
                return False, f"segment {k} boundary indices do not match ({k}, {k + 1})"
            if chain[k].get("state") != s.get("boundary_start_state"):
                return False, f"segment {k} start state differs from chain entry {k}"
            if chain[k + 1].get("state") != s.get("boundary_end_state"):
                return False, f"segment {k} end state differs from chain entry {k + 1}"
            if s.get("cursor_interval") != want["cursor_interval"]:
                return False, f"segment {k} cursor interval differs from chain entries"
            if s.get("article_overlap_targets") != want["article_overlap_targets"]:
                return False, f"segment {k} overlap targets mismatch"
            for field in checked_fields:
                if field not in s:
                    return False, f"segment {k} missing required field '{field}'"

    elif status == "excluded":
        if proof.get("segments", []) != [] or proof.get("segment_details", []) != []:
            return False, "excluded proof must have empty segments and segment_details"
        ex_proof = proof.get("exclusion_proof")
        if not isinstance(ex_proof, dict) or not ex_proof:
            return False, "excluded proof missing exclusion_proof detail"
        k = ex_proof.get("at_boundary")
        if type(k) is not int or not (0 <= k < len(chain)):
            return False, f"exclusion boundary {k} out of bounds"
        if chain[k].get("state") != ex_proof.get("fork_entry_state"):
            return False, f"exclusion boundary {k} state differs from chain"
        ex_range = ex_proof.get("excluded_range")
        if not isinstance(ex_range, list) or len(ex_range) != 2 or any(type(x) is not int for x in ex_range):
            return False, "invalid excluded_range in exclusion proof"
        expected_item = [ex_range[0], ex_range[1] - ex_range[0]]
        recorded = chain[k].get("control", {}).get("exclude", {}).get("wikipedia", [])
        if expected_item not in recorded:
            return False, f"range {expected_item} not recorded in chain entry {k} exclusions"
        if not (ex_range[0] <= target_start and ex_range[1] >= target_end):
            return False, f"article range [{target_start}, {target_end}] not within excluded range {ex_range}"
        if not is_excluded or valid_excl != ex_proof:
            return False, "exclusion_proof does not match valid chain exclusion"

    elif status == "unreached":
        if proof.get("segments", []) != [] or proof.get("segment_details", []) != []:
            return False, "unreached proof must have empty segments and segment_details"
        if is_excluded:
            return False, "proof claims 'unreached' but chain records an exclusion covering this article"
        if expected_segments:
            return False, f"proof claims 'unreached' but chain overlaps segments {expected_seg_ids}"
    else:
        return False, f"unknown membership_status: '{status}'"

    claimed = proof.get("anchor")
    if claimed is not None:
        if not isinstance(claimed, dict) or not anchor:
            return False, "proof anchor requires a loaded anchor"
        for field in ("chain_entries", "chain_head_sha256"):
            if field not in anchor or claimed.get(field) != anchor[field]:
                return False, f"proof anchor {field} differs from loaded anchor"
    if anchor is not None:
        if not isinstance(anchor, dict):
            return False, "invalid anchor"
        expected_entries = anchor.get("chain_entries")
        if type(expected_entries) is not int or len(chain) != expected_entries:
            return False, f"chain length {len(chain)} differs from anchor {expected_entries}"
        actual_head = entry_hash(chain[-1])
        if actual_head != anchor.get("chain_head_sha256"):
            return False, f"chain head {actual_head} differs from anchor"

    if docs is None:
        return True, "checked chain links and segment entries"
    return True, f"article {page_id} ({status}) verified"


def main():
    p = argparse.ArgumentParser(
        description="Prove Wikipedia article membership in OpenVerifiableLLM training"
    )
    p.add_argument(
        "--data",
        help="Prepared data directory (containing wikipedia/documents.jsonl)",
    )
    p.add_argument(
        "--run", required=True, help="Run directory (containing chain.jsonl and optionally anchor.json)"
    )
    p.add_argument(
        "--article",
        action="append",
        help="Wikipedia page ID (e.g. 12, or comma-separated list like 12,39)",
    )
    p.add_argument(
        "--verify",
        help="Path to proof JSON file to verify offline against the chain",
    )
    p.add_argument(
        "--out",
        help="Output file to write generated proof(s) JSON",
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
    if a.verify is not None and a.out is not None:
        p.error("--out is only available when generating proofs")

    chain = read_chain(a.run)
    anchor = check_anchor(
        a.run, chain, a.anchor, a.no_anchor, a.no_timestamps, out=sys.stderr
    )
    anchor_data = None
    if anchor:
        anchor_path = Path(anchor["anchor"])
        if anchor_path.is_file():
            anchor_data = json.loads(anchor_path.read_text(encoding="utf-8"))

    if a.verify:
        vpath = Path(a.verify)
        if not vpath.is_file():
            sys.exit(f"Proof file {vpath} not found")
        try:
            data = json.loads(vpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            sys.exit(f"Proof file {vpath} is not valid JSON: {err}")

        proof_list = data if isinstance(data, list) else [data]
        if not proof_list:
            sys.exit("proof list is empty")
        docs = None
        if a.data:
            bound, data_hash = verify_data_commitment(a.data, chain[0])
            if not bound:
                sys.exit(f"data commitment check failed: {data_hash}")
            pids = {
                str(item["article"]["page_id"]).strip()
                for item in proof_list
                if isinstance(item, dict) and isinstance(item.get("article"), dict)
                and item["article"].get("page_id") is not None
            }
            docs = find_articles(a.data, pids)

        if anchor is None:
            trust_note = "supplied chain only (--no-anchor)"
        elif a.no_timestamps:
            trust_note = f"release anchor {anchor['anchor']} (timestamps skipped)"
        else:
            trust_note = f"release anchor {anchor['anchor']} (timestamps verified)"
        data_note = "page_id bound to --data" if a.data else "page_id->targets unchecked without --data"

        all_ok = True
        for p_item in proof_list:
            ok, msg = verify_proof(p_item, chain, anchor_data, docs=docs)
            if ok:
                label = "proof PASS: " if a.data else ""
                print(f"{label}{msg} [{trust_note}; {data_note}]")
            else:
                print(f"proof FAIL: {msg} [{trust_note}; {data_note}]", file=sys.stderr)
                all_ok = False
        if not all_ok:
            sys.exit(1)
        return

    if not a.article:
        sys.exit("Provide --article <page_id> to prove membership, or --verify <proof.json> to verify")
    if not a.data:
        sys.exit("--data PREP is required when generating membership proofs")

    article_ids = parse_article_args(a.article)
    if not article_ids:
        sys.exit("--article requires at least one page ID")

    docs = find_articles(a.data, set(article_ids))
    missing = [aid for aid in article_ids if aid not in docs]
    if missing:
        sys.exit(
            f"Article page ID(s) {missing} not found in "
            f"{Path(a.data) / 'wikipedia' / 'documents.jsonl'}"
        )

    bound, data_hash = verify_data_commitment(a.data, chain[0])
    if not bound:
        sys.exit(f"data commitment check failed: {data_hash}")

    verify_flags = f" --anchor={shlex.quote(a.anchor)}" if a.anchor else " --no-anchor" if anchor is None else ""
    if a.no_timestamps and anchor is not None:
        verify_flags += " --no-timestamps"

    anchor_meta = None
    if anchor:
        anchor_meta = {
            "path": anchor["anchor"],
            "chain_entries": len(chain),
            "chain_head_sha256": entry_hash(chain[-1]),
            "timestamps": anchor["timestamps"],
        }

    proofs = []
    for aid in article_ids:
        try:
            proof = build_membership_proof(docs[aid], chain, bound, data_hash, verify_flags)
        except ValueError as err:
            sys.exit(f"invalid proof input: {err}")
        proof["anchor"] = anchor_meta
        proofs.append(proof)

    output_obj = proofs[0] if len(proofs) == 1 else proofs
    formatted = json.dumps(output_obj, indent=2, ensure_ascii=False)

    if a.out:
        Path(a.out).write_text(formatted + "\n", encoding="utf-8")
    else:
        print(formatted)


if __name__ == "__main__":
    main()
