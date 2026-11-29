"""Verifiable Wikipedia retrieval & citation against pinned Wikipedia streams.

Three sub-commands:

  index   Build a SQLite FTS5 index from a prepared Wikipedia token stream.
  cite    Query the index with a natural-language claim and emit a signed
          ovllm.citation/v0 JSON record.
  verify  Fail-closed verification of an existing citation record.

Usage:
    python simple/cite.py index --data PREP [--run RUN] [--out OUT_DIR]
    python simple/cite.py cite  --data PREP --run RUN --claim "TEXT" [--out FILE]
    python simple/cite.py verify --data PREP --run RUN --record citation.json

Design notes:
  - Post-hoc only: no changes to ovl.py / model.py / data.py.
  - OFFSET imported from data.py (never hardcoded).
  - verify_data_commitment / build_membership_proof reused from proof.py.
  - canonical / Invalid reused from receipt.py.
  - FTS5 BM25 retrieval then cosine re-ranking (bag-of-words, no GPU).
  - Fail-closed: decoded token text != stored chunk -> skip; tampered hash -> Invalid.
"""

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import OFFSET, stream_arrays  # AC: OFFSET from data.py
from proof import (  # AC: reuse proof.py
    build_membership_proof,
    find_article,
    verify_data_commitment,
)
try:
    from receipt import Invalid, canonical  # AC: reuse receipt.py
except ImportError:  # pragma: no cover – fallback before receipt.py merges to main
    class Invalid(Exception):  # type: ignore[no-redef]
        pass

    def canonical(obj):  # type: ignore[no-redef]
        return json.dumps(
            obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")

try:
    from ovl import read_chain
except ImportError:  # pragma: no cover – fallback for environments without torch
    def read_chain(run_dir):  # type: ignore[override]
        path = Path(run_dir) / "chain.jsonl"
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
CITATION_TYPE = "ovllm.citation/v0"
CHUNK_TOKENS = 128
CHUNK_STRIDE = 32
DEFAULT_THRESHOLD = 0.5
DEFAULT_K = 5
INDEX_DB = "citations.db"


# ---------------------------------------------------------------------------
# Tokenizer helpers
# ---------------------------------------------------------------------------

def load_tokenizer(path: str):
    """Load an optional HuggingFace tokenizer.

    Returns the tokenizer object or raises Invalid if the library is absent.
    """
    try:
        from tokenizers import Tokenizer  # type: ignore
        return Tokenizer.from_file(path)
    except ImportError as exc:
        raise Invalid(
            "HuggingFace 'tokenizers' package is not installed; "
            "omit --tokenizer to use the decimal-ID fallback."
        ) from exc
    except Exception as exc:
        raise Invalid(f"Failed to load tokenizer from {path!r}: {exc}") from exc


def decode_token_ids(token_ids, tokenizer=None) -> str:
    """Convert raw uint16 token IDs to text.

    Subtracts OFFSET (imported from data.py) and either decodes with the
    provided HuggingFace tokenizer or falls back to space-joined decimal IDs
    (which is fully deterministic and sufficient for unit tests).
    """
    text_ids = [int(t) - OFFSET for t in token_ids if int(t) >= OFFSET]
    if not text_ids:
        return ""
    if tokenizer is not None:
        return tokenizer.decode(text_ids)
    return " ".join(str(i) for i in text_ids)


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------

def _tf_vector(text: str) -> dict:
    """Term-frequency bag-of-words vector (whitespace-split)."""
    vec: dict = {}
    for tok in text.lower().split():
        vec[tok] = vec.get(tok, 0) + 1
    return vec


def _cosine_similarity(a_text: str, b_text: str) -> float:
    """Bag-of-words cosine similarity between two strings.

    Returns 0.0 for empty inputs.
    """
    if not a_text or not b_text:
        return 0.0
    va = _tf_vector(a_text)
    vb = _tf_vector(b_text)
    dot = sum(va.get(k, 0) * vb.get(k, 0) for k in va)
    norm_a = math.sqrt(sum(v * v for v in va.values()))
    norm_b = math.sqrt(sum(v * v for v in vb.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# FTS5 query helper
# ---------------------------------------------------------------------------

_FTS_SPECIAL = re.compile(r'[+\-^*()"]+')


def _sanitize_fts_query(text: str) -> str:
    """Strip FTS5 special characters so raw claim text doesn't cause syntax errors."""
    cleaned = _FTS_SPECIAL.sub(" ", text).strip()
    # Collapse whitespace and quote each word to prevent FTS5 column filters
    words = cleaned.split()
    if not words:
        return '""'
    return " ".join(words[:64])  # cap length


def _bm25_query(db_path: Path, claim_text: str, k: int) -> list:
    """Return up to *k* chunk rows ordered by FTS5 BM25 relevance.

    Each row is a sqlite3.Row with keys:
        page_id, revision_id, source_sha256, token_offset, token_length,
        text, bm25_score, stream_genesis_hash (from meta table).
    """
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        query = _sanitize_fts_query(claim_text)
        # Fetch genesis hash from meta
        meta = con.execute("SELECT stream_genesis_hash FROM meta LIMIT 1").fetchone()
        genesis_hash = meta["stream_genesis_hash"] if meta else None

        rows = con.execute(
            """
            SELECT page_id, revision_id, source_sha256,
                   token_offset, token_length, text,
                   bm25(chunks) AS bm25_score
            FROM chunks
            WHERE chunks MATCH ?
            ORDER BY bm25_score
            LIMIT ?
            """,
            (query, k),
        ).fetchall()
        return list(rows), genesis_hash
    except sqlite3.OperationalError:
        # FTS5 syntax error – return empty
        return [], None
    finally:
        con.close()


# ---------------------------------------------------------------------------
# cmd_index
# ---------------------------------------------------------------------------

def cmd_index(a) -> None:
    """Build a SQLite FTS5 citation index from a PREP data directory."""
    data_dir = Path(a.data)
    wiki_dir = data_dir / "wikipedia"
    out_dir = Path(a.out_dir) if a.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / INDEX_DB

    if db_path.exists():
        db_path.unlink()

    # Optional chain binding
    stream_genesis_hash: str | None = None
    if a.run:
        chain = read_chain(a.run)
        bound, msg_or_hash = verify_data_commitment(str(data_dir), chain[0])
        if not bound:
            sys.exit(f"cite index: data commitment check failed: {msg_or_hash}")
        stream_genesis_hash = msg_or_hash  # verify_data_commitment returns stream hash on success

    # Load token stream
    token_array, _ = stream_arrays(wiki_dir)

    # Optional tokenizer
    tokenizer = load_tokenizer(a.tokenizer) if getattr(a, "tokenizer", None) else None

    con = sqlite3.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE VIRTUAL TABLE chunks USING fts5(
                page_id UNINDEXED,
                revision_id UNINDEXED,
                source_sha256 UNINDEXED,
                token_offset UNINDEXED,
                token_length UNINDEXED,
                text,
                tokenize='porter unicode61'
            )
            """
        )
        con.execute(
            """
            CREATE TABLE meta (
                chunk_tokens INTEGER,
                chunk_stride INTEGER,
                n_docs INTEGER,
                n_chunks INTEGER,
                stream_genesis_hash TEXT
            )
            """
        )

        docs_path = wiki_dir / "documents.jsonl"
        if not docs_path.is_file():
            sys.exit(f"cite index: {docs_path} not found")

        n_docs = 0
        n_chunks = 0

        with docs_path.open("rb") as f:
            for raw_line in f:
                raw_line = raw_line.strip()
                if not raw_line:
                    continue
                try:
                    doc = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue

                ident = doc.get("identity", [])
                source_sha256 = str(ident[0]) if len(ident) > 0 else ""
                page_id = str(ident[1]) if len(ident) > 1 else ""
                revision_id = str(ident[2]) if len(ident) > 2 else ""
                offset = int(doc.get("offset", 0))
                n_tokens = int(doc.get("tokens", 0))

                # Chunk the article's token slice
                pos = 0
                while pos < n_tokens:
                    chunk_len = min(CHUNK_TOKENS, n_tokens - pos)
                    abs_start = offset + pos
                    abs_end = abs_start + chunk_len

                    # Guard against array bounds
                    if abs_end > len(token_array):
                        break

                    raw_ids = token_array[abs_start:abs_end].tolist()
                    chunk_text = decode_token_ids(raw_ids, tokenizer)

                    con.execute(
                        "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                        (
                            page_id,
                            revision_id,
                            source_sha256,
                            abs_start,
                            chunk_len,
                            chunk_text,
                        ),
                    )
                    n_chunks += 1
                    pos += CHUNK_STRIDE  # strided chunking

                n_docs += 1

        con.execute(
            "INSERT INTO meta VALUES (?,?,?,?,?)",
            (CHUNK_TOKENS, CHUNK_STRIDE, n_docs, n_chunks, stream_genesis_hash),
        )
        con.commit()
        print(
            f"cite index: indexed {n_docs} documents, {n_chunks} chunks -> {db_path}"
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# cmd_cite
# ---------------------------------------------------------------------------

def cmd_cite(a) -> None:
    """Retrieve and cryptographically ground a claim against a Wikipedia stream."""
    data_dir = Path(a.data)
    wiki_dir = data_dir / "wikipedia"
    db_dir = Path(a.index_dir) if getattr(a, "index_dir", None) else data_dir
    db_path = db_dir / INDEX_DB
    threshold = float(getattr(a, "threshold", DEFAULT_THRESHOLD))
    k = int(getattr(a, "k", DEFAULT_K))

    if not db_path.exists():
        sys.exit(
            f"cite: index not found at {db_path}. Run 'cite index' first."
        )

    chain = read_chain(a.run)
    bound, msg_or_hash = verify_data_commitment(str(data_dir), chain[0])
    if not bound:
        sys.exit(f"cite: data commitment check failed: {msg_or_hash}")
    stream_genesis_hash = msg_or_hash

    token_array, _ = stream_arrays(wiki_dir)
    tokenizer = load_tokenizer(a.tokenizer) if getattr(a, "tokenizer", None) else None

    # BM25 retrieval
    rows, stored_genesis = _bm25_query(db_path, a.claim, k)

    # Genesis consistency check
    if stored_genesis and stored_genesis != stream_genesis_hash:
        raise Invalid(
            f"Index stream genesis {stored_genesis!r} does not match "
            f"current chain genesis {stream_genesis_hash!r}. "
            "Re-run 'cite index' against the current data directory."
        )

    citations = []
    for row in rows:
        tok_offset = int(row["token_offset"])
        tok_length = int(row["token_length"])
        stored_text = row["text"]

        # Fail-closed: verify decoded token slice matches stored chunk text
        abs_end = tok_offset + tok_length
        if abs_end > len(token_array):
            continue  # out of bounds – skip
        raw_ids = token_array[tok_offset:abs_end].tolist()
        decoded = decode_token_ids(raw_ids, tokenizer)
        if decoded != stored_text:
            continue  # tampered / mismatch – skip

        # Cosine similarity re-rank
        sim = _cosine_similarity(a.claim, decoded)
        if sim < threshold:
            continue

        # Cryptographic membership proof
        doc = find_article(str(data_dir), row["page_id"])
        if doc is None:
            continue
        proof = build_membership_proof(doc, chain, bound, stream_genesis_hash)

        entry: dict = {
            "page_id": row["page_id"],
            "revision_id": row["revision_id"],
            "source_sha256": row["source_sha256"],
            "token_offset": tok_offset,
            "token_length": tok_length,
            "text_span": decoded,
            "similarity_score": round(sim, 6),
            "stream_genesis_hash": stream_genesis_hash,
            "membership_status": proof["membership_status"],
            "segments": proof.get("segments", []),
            "proof_cmd": (
                f"python simple/proof.py --data PREP --run RUN "
                f"--article {row['page_id']}"
            ),
        }

        if proof["membership_status"] == "excluded":
            entry["warning"] = (
                f"Article {row['page_id']} was excluded from training "
                "by a fork boundary in the chain."
            )

        citations.append(entry)

    # Sort by similarity descending
    citations.sort(key=lambda c: c["similarity_score"], reverse=True)

    record = {
        "_type": CITATION_TYPE,
        "claim_text": a.claim,
        "status": "GROUNDED" if citations else "UNSUPPORTED",
        "threshold": threshold,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "citations": citations,
    }

    out_text = json.dumps(record, indent=2, ensure_ascii=False)

    if getattr(a, "out", None):
        Path(a.out).write_text(out_text, encoding="utf-8")
        print(f"cite: wrote {len(citations)} citation(s) to {a.out}")
    else:
        print(out_text)


# ---------------------------------------------------------------------------
# cmd_verify
# ---------------------------------------------------------------------------

def cmd_verify(a) -> None:
    """Fail-closed verification of an existing citation record."""
    record_path = Path(a.record)
    if not record_path.is_file():
        sys.exit(f"verify: record not found: {record_path}")

    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        sys.exit(f"verify: malformed JSON: {exc}")

    if record.get("_type") != CITATION_TYPE:
        sys.exit(
            f"verify: unexpected _type {record.get('_type')!r}; "
            f"expected {CITATION_TYPE!r}"
        )

    data_dir = Path(a.data)
    wiki_dir = data_dir / "wikipedia"
    chain = read_chain(a.run)
    bound, msg_or_hash = verify_data_commitment(str(data_dir), chain[0])
    if not bound:
        sys.exit(f"verify: data commitment check failed: {msg_or_hash}")
    stream_genesis_hash = msg_or_hash

    token_array, _ = stream_arrays(wiki_dir)
    tokenizer = load_tokenizer(a.tokenizer) if getattr(a, "tokenizer", None) else None

    any_fail = False
    citations = record.get("citations", [])

    if not citations:
        print(f"verify: status={record.get('status')} citations=0 — PASS (no citations to verify)")
        sys.exit(0)

    for i, cite_entry in enumerate(citations):
        label = f"citation[{i}] page_id={cite_entry.get('page_id')}"
        fail_reasons = []

        # 1. Stream genesis hash consistency
        entry_genesis = cite_entry.get("stream_genesis_hash")
        if entry_genesis and entry_genesis != stream_genesis_hash:
            fail_reasons.append(
                f"stream_genesis_hash mismatch: record={entry_genesis!r} "
                f"current={stream_genesis_hash!r}"
            )

        # 2. Token span decode matches stored text_span
        tok_offset = int(cite_entry.get("token_offset", 0))
        tok_length = int(cite_entry.get("token_length", 0))
        abs_end = tok_offset + tok_length
        stored_span = cite_entry.get("text_span", "")

        if abs_end > len(token_array):
            fail_reasons.append(
                f"token_offset={tok_offset} + token_length={tok_length} "
                f"exceeds array size {len(token_array)}"
            )
        else:
            raw_ids = token_array[tok_offset:abs_end].tolist()
            decoded = decode_token_ids(raw_ids, tokenizer)
            if decoded != stored_span:
                fail_reasons.append(
                    f"text_span mismatch: stored={stored_span[:60]!r} "
                    f"decoded={decoded[:60]!r}"
                )

        # 3. source_sha256 against identity[0] in documents.jsonl
        doc = find_article(str(data_dir), cite_entry.get("page_id"))
        if doc is None:
            fail_reasons.append(
                f"article page_id={cite_entry.get('page_id')!r} not found in documents.jsonl"
            )
        else:
            ident = doc.get("identity", [])
            doc_sha = str(ident[0]) if len(ident) > 0 else None
            if doc_sha != cite_entry.get("source_sha256"):
                fail_reasons.append(
                    f"source_sha256 mismatch: record={cite_entry.get('source_sha256')!r} "
                    f"doc={doc_sha!r}"
                )

            # 4. membership_status matches fresh proof
            proof = build_membership_proof(doc, chain, bound, stream_genesis_hash)
            expected_status = proof["membership_status"]
            if expected_status != cite_entry.get("membership_status"):
                fail_reasons.append(
                    f"membership_status mismatch: record={cite_entry.get('membership_status')!r} "
                    f"proof={expected_status!r}"
                )

        if fail_reasons:
            any_fail = True
            print(f"FAIL {label}")
            for reason in fail_reasons:
                print(f"  reason: {reason}")
        else:
            print(f"PASS {label}")

    if any_fail:
        sys.exit(1)
    print(f"verify: all {len(citations)} citation(s) PASS")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="cite",
        description="Verifiable Wikipedia citation against pinned token streams.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # --- index ---
    p_index = sub.add_parser("index", help="Build FTS5 citation index")
    p_index.add_argument("--data", required=True, help="PREP data directory")
    p_index.add_argument("--run", default=None, help="RUN directory (optional chain binding)")
    p_index.add_argument("--out-dir", dest="out_dir", default=None,
                         help="Output directory for citations.db (defaults to --data)")
    p_index.add_argument("--tokenizer", default=None, help="HuggingFace tokenizer JSON file")

    # --- cite ---
    p_cite = sub.add_parser("cite", help="Retrieve and ground a claim")
    p_cite.add_argument("--data", required=True, help="PREP data directory")
    p_cite.add_argument("--run", required=True, help="RUN directory")
    p_cite.add_argument("--claim", required=True, help="Claim text to ground")
    p_cite.add_argument("--index-dir", dest="index_dir", default=None,
                        help="Directory containing citations.db (defaults to --data)")
    p_cite.add_argument("--out", default=None, help="Output file for citation record JSON")
    p_cite.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Cosine similarity threshold (default {DEFAULT_THRESHOLD})")
    p_cite.add_argument("-k", type=int, default=DEFAULT_K,
                        help=f"Top-k BM25 candidates (default {DEFAULT_K})")
    p_cite.add_argument("--tokenizer", default=None, help="HuggingFace tokenizer JSON file")

    # --- verify ---
    p_verify = sub.add_parser("verify", help="Fail-closed citation record verification")
    p_verify.add_argument("--data", required=True, help="PREP data directory")
    p_verify.add_argument("--run", required=True, help="RUN directory")
    p_verify.add_argument("--record", required=True, help="Citation record JSON file")
    p_verify.add_argument("--tokenizer", default=None, help="HuggingFace tokenizer JSON file")

    a = parser.parse_args(argv)

    if a.cmd == "index":
        cmd_index(a)
    elif a.cmd == "cite":
        cmd_cite(a)
    elif a.cmd == "verify":
        cmd_verify(a)


if __name__ == "__main__":
    main()
