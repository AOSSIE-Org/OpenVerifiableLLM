"""Per-article membership proofs against OpenVerifiableLLM chain.jsonl.

Given a Wikipedia article page ID, proves which training segment
trained on it, or proves that an exclusion fork never saw it, tied to the
cryptographic chain commitments.

Usage:
    python simple/proof.py --data PREP --run RUN --article 12
    python simple/proof.py --data PREP --run RUN --article 12,39 --out proofs.json
    python simple/proof.py --verify proofs.json --run RUN
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ovl import read_chain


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
                found[target_id] = d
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


def build_membership_proof(doc, chain, data_bound, data_hash):
    target_start = doc["target_start"]
    target_count = doc["targets"]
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
        exclude_ranges = (
            entry.get("control", {}).get("exclude", {}).get("wikipedia", [])
        )
        for ex_start, ex_len in exclude_ranges:
            if (
                not is_excluded
                and ex_start <= target_start
                and (ex_start + ex_len) >= target_end
            ):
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
                    "verify_cmd": f"python simple/ovl.py verify --data PREP --run RUN --segment {k}",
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


def verify_proof(proof, chain, anchor=None):
    """Offline cryptographic verification of a membership proof against chain and anchor."""
    if not isinstance(proof, dict):
        return False, "proof must be a JSON object"

    article_info = proof.get("article", {})
    page_id = article_info.get("page_id")
    target_info = article_info.get("targets", {})
    target_start = target_info.get("start")
    target_end = target_info.get("end")
    if target_start is None or target_end is None:
        return False, "proof missing article target start/end boundaries"

    data_prov = proof.get("data_provenance", {})
    expected_data_hash = chain[0].get("data", {}).get("wikipedia")
    if data_prov.get("stream_genesis_hash") != expected_data_hash:
        return False, (
            f"proof genesis hash {data_prov.get('stream_genesis_hash')} differs from "
            f"chain genesis {expected_data_hash}"
        )

    status = proof.get("membership_status")
    if status == "trained":
        seg_details = proof.get("segment_details", [])
        if not seg_details:
            return False, "trained proof contains no segment_details"
        for s in seg_details:
            k = s.get("segment")
            if k is None or not (0 <= k < len(chain) - 1):
                return False, f"segment {k} out of bounds [0, {len(chain) - 1})"
            if chain[k].get("state") != s.get("boundary_start_state"):
                return False, f"segment {k} start state differs from chain entry {k}"
            if chain[k + 1].get("state") != s.get("boundary_end_state"):
                return False, f"segment {k} end state differs from chain entry {k + 1}"
            cur_start = chain[k].get("control", {}).get("cursor", 0)
            cur_end = chain[k + 1].get("control", {}).get("cursor", cur_start)
            if s.get("cursor_interval") != [cur_start, cur_end]:
                return False, f"segment {k} cursor interval differs from chain entries"
            overlap = [max(target_start, cur_start), min(target_end, cur_end)]
            if s.get("article_overlap_targets") != overlap:
                return False, f"segment {k} overlap targets mismatch"

    elif status == "excluded":
        ex_proof = proof.get("exclusion_proof")
        if not ex_proof:
            return False, "excluded proof missing exclusion_proof detail"
        k = ex_proof.get("at_boundary")
        if k is None or not (0 <= k < len(chain)):
            return False, f"exclusion boundary {k} out of bounds"
        if chain[k].get("state") != ex_proof.get("fork_entry_state"):
            return False, f"exclusion boundary {k} state differs from chain"
        ex_range = ex_proof.get("excluded_range")
        if not ex_range or len(ex_range) != 2:
            return False, "invalid excluded_range in exclusion proof"
        expected_item = [ex_range[0], ex_range[1] - ex_range[0]]
        recorded = chain[k].get("control", {}).get("exclude", {}).get("wikipedia", [])
        if expected_item not in recorded:
            return False, f"range {expected_item} not recorded in chain entry {k} exclusions"
        if not (ex_range[0] <= target_start and ex_range[1] >= target_end):
            return False, f"article range [{target_start}, {target_end}] not within excluded range {ex_range}"

    elif status == "unreached":
        pass
    else:
        return False, f"unknown membership_status: '{status}'"

    if anchor:
        expected_entries = anchor.get("chain_entries")
        if expected_entries is not None and len(chain) != expected_entries:
            return False, f"chain length {len(chain)} differs from anchor {expected_entries}"
        expected_head = anchor.get("chain_head_sha256")
        if expected_head:
            head_bytes = json.dumps(chain[-1], sort_keys=True).encode()
            actual_head = hashlib.sha256(head_bytes).hexdigest()
            if actual_head != expected_head:
                return False, f"chain head {actual_head} differs from anchor {expected_head}"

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
    a = p.parse_args()

    chain = read_chain(a.run)
    anchor = None
    anchor_file = Path(a.run) / "anchor.json"
    if anchor_file.is_file():
        try:
            anchor = json.loads(anchor_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    if a.verify:
        vpath = Path(a.verify)
        if not vpath.is_file():
            sys.exit(f"Proof file {vpath} not found")
        try:
            data = json.loads(vpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as err:
            sys.exit(f"Proof file {vpath} is not valid JSON: {err}")

        proof_list = data if isinstance(data, list) else [data]
        all_ok = True
        for p_item in proof_list:
            ok, msg = verify_proof(p_item, chain, anchor)
            if ok:
                print(f"proof PASS: {msg}")
            else:
                print(f"proof FAIL: {msg}", file=sys.stderr)
                all_ok = False
        if not all_ok:
            sys.exit(1)
        return

    if not a.article:
        sys.exit("Provide --article <page_id> to prove membership, or --verify <proof.json> to verify")
    if not a.data:
        sys.exit("--data PREP is required when generating membership proofs")

    article_ids = []
    for arg in a.article:
        for item in str(arg).split(","):
            item = item.strip()
            if item and item not in article_ids:
                article_ids.append(item)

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

    proofs = [
        build_membership_proof(docs[aid], chain, bound, data_hash)
        for aid in article_ids
    ]
    output_obj = proofs[0] if len(proofs) == 1 else proofs
    formatted = json.dumps(output_obj, indent=2, ensure_ascii=False)

    if a.out:
        Path(a.out).write_text(formatted + "\n", encoding="utf-8")
    else:
        print(formatted)


if __name__ == "__main__":
    main()
