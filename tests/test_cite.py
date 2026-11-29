"""11 offline CPU tests for simple/cite.py.

Fixture layout:
  PREP/wikipedia/tokens.u16   -- 180 uint16 LE tokens [OFFSET .. OFFSET+179]
  PREP/wikipedia/mask.u8      -- 180 bytes of 1
  PREP/wikipedia/documents.jsonl -- 3 articles
  PREP/wikipedia/stream.json  -- file table with sha256 of documents.jsonl
  RUN/chain.jsonl             -- 3 entries: genesis + 2 controls

Article layout (target_start is a *target* index == token offset here):
  page_id="1"  offset=0   tokens=100  target_start=0   targets=100  -> TRAINED
  page_id="2"  offset=100 tokens=50   target_start=100 targets=50   -> EXCLUDED
  page_id="3"  offset=150 tokens=30   target_start=150 targets=30   -> UNREACHED

Chain (hash-linked, as required by ovl.read_chain):
  entry 0: index=0 previous=None  kind=initial   data.wikipedia = sha256(stream.json)
  entry 1: index=1 previous=sha256(entry0)  control phase=wikipedia cursor=0 exclude=[[100,50]]
  entry 2: index=2 previous=sha256(entry1)  control phase=wikipedia cursor=100

cursor interval [0, 100) covers article 1 (TRAINED).
article 2 is in the exclude range [100, 100+50=150) (EXCLUDED).
cursor stops at 100; article 3 starts at 150 (UNREACHED).

NOTE: ovl.read_chain validates that every entry has "index" == i and
"previous" == sha256(json.dumps(chain[i-1], sort_keys=True)) for i>0,
or None for i==0.  The fixture must satisfy these invariants.
"""

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "simple"))

import data as data_mod  # noqa: E402
import cite  # noqa: E402
from data import OFFSET  # noqa: E402

# ---------------------------------------------------------------------------
# Constants matching the fixture
# ---------------------------------------------------------------------------
ARTICLE_1_TOKENS = 100   # trained
ARTICLE_2_TOKENS = 50    # excluded
ARTICLE_3_TOKENS = 30    # unreached
TOTAL_TOKENS = ARTICLE_1_TOKENS + ARTICLE_2_TOKENS + ARTICLE_3_TOKENS  # 180


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _build_documents_bytes(source_sha256: str) -> bytes:
    """Build the documents.jsonl bytes for 3 synthetic articles."""
    docs = [
        {
            "identity": [source_sha256, "1", "rev1"],
            "offset": 0,
            "tokens": ARTICLE_1_TOKENS,
            "target_start": 0,
            "targets": ARTICLE_1_TOKENS,
        },
        {
            "identity": [source_sha256, "2", "rev2"],
            "offset": ARTICLE_1_TOKENS,
            "tokens": ARTICLE_2_TOKENS,
            "target_start": ARTICLE_1_TOKENS,
            "targets": ARTICLE_2_TOKENS,
        },
        {
            "identity": [source_sha256, "3", "rev3"],
            "offset": ARTICLE_1_TOKENS + ARTICLE_2_TOKENS,
            "tokens": ARTICLE_3_TOKENS,
            "target_start": ARTICLE_1_TOKENS + ARTICLE_2_TOKENS,
            "targets": ARTICLE_3_TOKENS,
        },
    ]
    lines = [json.dumps(d, separators=(",", ":")) for d in docs]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _chain_entries(stream_sha256: str) -> list:
    """Build 3 hash-linked chain entries satisfying ovl.read_chain invariants.

    ovl.read_chain requires:
      entry[0]["previous"] == None
      entry[i]["previous"] == sha256(json.dumps(entry[i-1], sort_keys=True))
    """
    import hashlib

    def _prev_hash(entry: dict) -> str:
        return hashlib.sha256(
            json.dumps(entry, sort_keys=True).encode()
        ).hexdigest()

    e0 = {
        "kind": "initial",
        "index": 0,
        "previous": None,
        "state": "s0",
        "data": {"wikipedia": stream_sha256},
    }
    e1 = {
        "index": 1,
        "previous": _prev_hash(e0),
        "state": "s1",
        "control": {
            "phase": "wikipedia",
            "cursor": 0,
            "exclude": {"wikipedia": [[ARTICLE_1_TOKENS, ARTICLE_2_TOKENS]]},
        },
    }
    e2 = {
        "index": 2,
        "previous": _prev_hash(e1),
        "state": "s2",
        "control": {
            "phase": "wikipedia",
            "cursor": ARTICLE_1_TOKENS,
        },
    }
    return [e0, e1, e2]


@pytest.fixture(scope="module")
def prep_fixture(tmp_path_factory):
    """Return (data_dir, wiki_dir, run_dir) for a fully synthetic PREP fixture."""
    base = tmp_path_factory.mktemp("prep")
    data_dir = base / "data"
    wiki_dir = data_dir / "wikipedia"
    run_dir = base / "run"
    wiki_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)

    # 1. tokens.u16 — TOTAL_TOKENS uint16 values [OFFSET .. OFFSET+TOTAL_TOKENS-1]
    token_values = list(range(OFFSET, OFFSET + TOTAL_TOKENS))
    tokens_bytes = struct.pack(f"<{TOTAL_TOKENS}H", *token_values)
    (wiki_dir / "tokens.u16").write_bytes(tokens_bytes)

    # 2. mask.u8 — all ones
    (wiki_dir / "mask.u8").write_bytes(bytes([1] * TOTAL_TOKENS))

    # 3. documents.jsonl — placeholder source_sha256 (hash of tokens bytes)
    source_sha256 = hashlib.sha256(tokens_bytes).hexdigest()
    docs_bytes = _build_documents_bytes(source_sha256)
    (wiki_dir / "documents.jsonl").write_bytes(docs_bytes)

    # 4. stream.json — file table
    docs_sha256 = hashlib.sha256(docs_bytes).hexdigest()
    stream_obj = {
        "files": [
            {"path": "documents.jsonl", "sha256": docs_sha256}
        ]
    }
    stream_bytes = json.dumps(stream_obj, separators=(",", ":")).encode("utf-8")
    (wiki_dir / "stream.json").write_bytes(stream_bytes)

    # 5. chain.jsonl — 3 entries
    stream_sha256 = hashlib.sha256(stream_bytes).hexdigest()
    chain = _chain_entries(stream_sha256)
    chain_lines = "\n".join(json.dumps(e, separators=(",", ":")) for e in chain) + "\n"
    (run_dir / "chain.jsonl").write_text(chain_lines, encoding="utf-8")

    return data_dir, wiki_dir, run_dir


def _make_index(prep_fixture):
    """Build the FTS5 index (or reuse existing) and return db_path."""
    data_dir, wiki_dir, run_dir = prep_fixture
    db_path = data_dir / cite.INDEX_DB
    if not db_path.exists():
        args = argparse.Namespace(
            data=str(data_dir),
            run=str(run_dir),
            out_dir=str(data_dir),
            tokenizer=None,
        )
        cite.cmd_index(args)
    return db_path


def _make_cite_record(prep_fixture, claim: str, threshold: float = 0.0, k: int = 10) -> dict:
    """Run cmd_cite and return parsed record dict."""
    data_dir, wiki_dir, run_dir = prep_fixture
    out_path = data_dir / "tmp_citation.json"
    _make_index(prep_fixture)
    args = argparse.Namespace(
        data=str(data_dir),
        run=str(run_dir),
        claim=claim,
        index_dir=str(data_dir),
        out=str(out_path),
        threshold=threshold,
        k=k,
        tokenizer=None,
    )
    cite.cmd_cite(args)
    return json.loads(out_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# CLAIM HELPERS
# The decimal-ID fallback encodes token IDs as space-separated integers.
# OFFSET=5, so token_array[0] = 5 -> decoded "0", token_array[1] = 6 -> "1" etc.
# Article 1 covers decoded IDs 0..99; first chunk is "0 1 2 ... 127" (CHUNK_TOKENS=128)
# but article 1 only has 100 tokens, so first (and only full) chunk within article 1
# is IDs 0..99 (100 tokens, chunk_len = min(128, 100) = 100).
# ---------------------------------------------------------------------------
CLAIM_ARTICLE1 = " ".join(str(i) for i in range(0, ARTICLE_1_TOKENS))   # "0 1 ... 99"
CLAIM_ARTICLE2 = " ".join(str(i) for i in range(ARTICLE_1_TOKENS, ARTICLE_1_TOKENS + ARTICLE_2_TOKENS))  # "100 ... 149"
CLAIM_UNSUPPORTED = "zzz yyy xxx qqq"


# ---------------------------------------------------------------------------
# Tests (11 total)
# ---------------------------------------------------------------------------

class TestCiteUnit:
    """Unit tests for cite.py helper functions."""

    def test_offset_imported_from_data(self):
        """AC: OFFSET must be the same object as data.OFFSET (not hardcoded)."""
        assert cite.OFFSET is data_mod.OFFSET, (
            f"cite.OFFSET={cite.OFFSET} is not data.OFFSET={data_mod.OFFSET}"
        )

    def test_schema_no_collision(self):
        """Citation schema must be distinct from check-receipt schema."""
        assert cite.CITATION_TYPE == "ovllm.citation/v0"
        assert "check-receipt" not in cite.CITATION_TYPE

    def test_decode_token_ids_offset(self):
        """decode_token_ids subtracts OFFSET; IDs below OFFSET are filtered."""
        ids = [OFFSET, OFFSET + 1, OFFSET + 2, 0, 1]  # 0 and 1 below OFFSET
        result = cite.decode_token_ids(ids)
        assert result == "0 1 2"

    def test_cosine_similarity_exact(self):
        """Identical strings should have similarity 1.0."""
        assert abs(cite._cosine_similarity("hello world", "hello world") - 1.0) < 1e-9

    def test_cosine_similarity_disjoint(self):
        """Disjoint vocabulary should return 0.0."""
        assert cite._cosine_similarity("aaa bbb", "ccc ddd") == 0.0

    def test_cosine_similarity_empty(self):
        """Empty input should return 0.0 without error."""
        assert cite._cosine_similarity("", "foo bar") == 0.0
        assert cite._cosine_similarity("foo bar", "") == 0.0


class TestCiteIntegration:
    """Integration tests using the synthetic PREP fixture."""

    def test_index_build_bounded(self, prep_fixture):
        """Index must be built with chain binding within 60 s."""
        data_dir, wiki_dir, run_dir = prep_fixture
        db_path = data_dir / cite.INDEX_DB
        if db_path.exists():
            db_path.unlink()

        t0 = time.monotonic()
        args = argparse.Namespace(
            data=str(data_dir),
            run=str(run_dir),
            out_dir=str(data_dir),
            tokenizer=None,
        )
        cite.cmd_index(args)
        elapsed = time.monotonic() - t0

        assert db_path.exists(), "citations.db not created"
        assert elapsed < 60, f"index took {elapsed:.1f}s (limit 60s)"

        import sqlite3
        con = sqlite3.connect(str(db_path))
        meta = con.execute("SELECT n_docs, n_chunks FROM meta").fetchone()
        con.close()
        assert meta is not None
        n_docs, n_chunks = meta
        assert n_docs == 3, f"Expected 3 docs, got {n_docs}"
        assert n_chunks > 0, "No chunks indexed"

    def test_cite_grounded_exact_match(self, prep_fixture):
        """Exact first-chunk claim must yield GROUNDED with page_id=1 at token_offset=0."""
        record = _make_cite_record(prep_fixture, CLAIM_ARTICLE1, threshold=0.0)
        assert record["_type"] == "ovllm.citation/v0"
        assert record["status"] == "GROUNDED", f"Expected GROUNDED; got {record['status']}"
        assert record["citations"], "No citations returned"
        top = record["citations"][0]
        assert top["page_id"] == "1", f"Expected page_id=1, got {top['page_id']}"
        assert top["token_offset"] == 0, f"Expected token_offset=0, got {top['token_offset']}"

    def test_cite_unsupported(self, prep_fixture):
        """Non-matching claim must yield UNSUPPORTED with empty citations."""
        record = _make_cite_record(prep_fixture, CLAIM_UNSUPPORTED, threshold=0.0)
        assert record["status"] == "UNSUPPORTED"
        assert record["citations"] == []

    def test_excluded_article_annotated(self, prep_fixture):
        """Excluded article must surface with membership_status=excluded and warning key."""
        record = _make_cite_record(prep_fixture, CLAIM_ARTICLE2, threshold=0.0)
        assert record["status"] == "GROUNDED", (
            f"Expected GROUNDED for excluded article claim; got {record['status']}"
        )
        assert record["citations"], "No citations for excluded article"
        top = record["citations"][0]
        assert top["membership_status"] == "excluded", (
            f"Expected excluded, got {top['membership_status']}"
        )
        assert "warning" in top, "Missing 'warning' key for excluded article"

    def test_verify_pass_grounded(self, prep_fixture):
        """A correctly generated citation record must pass cmd_verify (exit 0)."""
        data_dir, wiki_dir, run_dir = prep_fixture
        record = _make_cite_record(prep_fixture, CLAIM_ARTICLE1, threshold=0.0)
        record_path = data_dir / "verify_pass.json"
        record_path.write_text(json.dumps(record), encoding="utf-8")

        args = argparse.Namespace(
            data=str(data_dir),
            run=str(run_dir),
            record=str(record_path),
            tokenizer=None,
        )
        # Should not raise SystemExit
        cite.cmd_verify(args)

    def test_verify_tampered_hash_fails_closed(self, prep_fixture):
        """Tampered source_sha256 must cause cmd_verify to exit(1)."""
        data_dir, wiki_dir, run_dir = prep_fixture
        record = _make_cite_record(prep_fixture, CLAIM_ARTICLE1, threshold=0.0)
        assert record["citations"], "Need at least one citation to tamper"
        record["citations"][0]["source_sha256"] = "deadbeef" * 8

        record_path = data_dir / "tampered.json"
        record_path.write_text(json.dumps(record), encoding="utf-8")

        args = argparse.Namespace(
            data=str(data_dir),
            run=str(run_dir),
            record=str(record_path),
            tokenizer=None,
        )
        with pytest.raises(SystemExit) as exc_info:
            cite.cmd_verify(args)
        assert exc_info.value.code == 1

    def test_verify_out_of_bounds_offset_fails(self, prep_fixture):
        """A citation with token_offset beyond array size must fail verification."""
        data_dir, wiki_dir, run_dir = prep_fixture
        record = _make_cite_record(prep_fixture, CLAIM_ARTICLE1, threshold=0.0)
        assert record["citations"]
        record["citations"][0]["token_offset"] = TOTAL_TOKENS + 999
        record["citations"][0]["token_length"] = 10

        record_path = data_dir / "oob.json"
        record_path.write_text(json.dumps(record), encoding="utf-8")

        args = argparse.Namespace(
            data=str(data_dir),
            run=str(run_dir),
            record=str(record_path),
            tokenizer=None,
        )
        with pytest.raises(SystemExit) as exc_info:
            cite.cmd_verify(args)
        assert exc_info.value.code == 1

    def test_unsupported_has_no_citations(self, prep_fixture):
        """An UNSUPPORTED record must carry an empty citations list."""
        record = _make_cite_record(prep_fixture, CLAIM_UNSUPPORTED, threshold=0.0)
        assert record["status"] == "UNSUPPORTED"
        assert isinstance(record["citations"], list)
        assert len(record["citations"]) == 0

    def test_cpu_benchmark(self, prep_fixture):
        """Index build + 3 cite queries must complete within 60 s on CPU."""
        data_dir, wiki_dir, run_dir = prep_fixture
        # Ensure index exists
        _make_index(prep_fixture)

        claims = [CLAIM_ARTICLE1, CLAIM_ARTICLE2, CLAIM_UNSUPPORTED]
        t0 = time.monotonic()
        for claim in claims:
            _make_cite_record(prep_fixture, claim, threshold=0.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 60, f"3 cite queries took {elapsed:.1f}s (limit 60s)"
