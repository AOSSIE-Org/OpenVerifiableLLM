"""Offline CPU tests for simple/cite.py."""
from contextlib import closing
import hashlib
import json
import sqlite3
import struct
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import cite  # noqa: E402
import data as data_mod  # noqa: E402
from data import OFFSET  # noqa: E402

CLAIM_1 = " ".join(str(i) for i in range(0, 100))
CLAIM_2 = " ".join(str(i) for i in range(100, 150))
TOTAL = 180


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    base = tmp_path_factory.mktemp("prep")
    data_dir, run_dir = base / "data", base / "run"
    wiki = data_dir / "wikipedia"; wiki.mkdir(parents=True); run_dir.mkdir(parents=True)
    tok_bytes = struct.pack(f"<{TOTAL}H", *range(OFFSET, OFFSET + TOTAL))
    mask_bytes = b"\x01" * TOTAL
    (wiki / "tokens.u16").write_bytes(tok_bytes)
    (wiki / "mask.u8").write_bytes(mask_bytes)
    sha = hashlib.sha256(tok_bytes).hexdigest()
    docs = [{"identity": [sha, str(i + 1), f"rev{i + 1}"], "offset": off, "tokens": n, "target_start": off, "targets": n}
            for i, (off, n) in enumerate([(0, 100), (100, 50), (150, 30)])]
    docs_bytes = ("\n".join(json.dumps(d) for d in docs) + "\n").encode("utf-8")
    (wiki / "documents.jsonl").write_bytes(docs_bytes)
    s_bytes = json.dumps({"files": [
        {"path": "documents.jsonl", "sha256": hashlib.sha256(docs_bytes).hexdigest()},
        {"path": "tokens.u16", "sha256": sha},
        {"path": "mask.u8", "sha256": hashlib.sha256(mask_bytes).hexdigest()},
    ]}).encode()
    (wiki / "stream.json").write_bytes(s_bytes)
    chain = [{"kind": "initial", "index": 0, "previous": None, "data": {"wikipedia": hashlib.sha256(s_bytes).hexdigest()}},
             {"index": 1, "previous": None, "control": {"phase": "wikipedia", "cursor": 0, "exclude": {"wikipedia": [[100, 50]]}}},
             {"index": 2, "previous": None, "control": {"phase": "wikipedia", "cursor": 100}}]
    for i in range(1, len(chain)):
        chain[i]["previous"] = hashlib.sha256(json.dumps(chain[i - 1], sort_keys=True).encode()).hexdigest()
    (run_dir / "chain.jsonl").write_text("\n".join(json.dumps(e) for e in chain) + "\n", encoding="utf-8")
    return data_dir, run_dir


def _cite(prep, claim, threshold=0.0):
    data_dir, run_dir = prep
    if not (data_dir / cite.INDEX_DB).exists(): cite.main(["index", "--data", str(data_dir), "--run", str(run_dir)])
    out = data_dir / "out.json"
    cite.main(["cite", "--data", str(data_dir), "--run", str(run_dir), "--claim", claim, "--threshold", str(threshold), "--out", str(out)])
    return json.loads(out.read_text(encoding="utf-8"))


def _verify(prep, record, name="rec.json"):
    data_dir, run_dir = prep; path = data_dir / name
    path.write_text(json.dumps(record), encoding="utf-8")
    cite.main(["verify", "--data", str(data_dir), "--run", str(run_dir), "--record", str(path)])


def test_unit_helpers():
    assert cite.OFFSET is data_mod.OFFSET
    assert cite.CITATION_TYPE == "ovllm.citation/v0" and "check-receipt" not in cite.CITATION_TYPE
    assert cite.decode_token_ids([OFFSET, OFFSET + 1, 0, 1]) == "0 1"
    assert cite._cosine_similarity("hello, world!", "hello world") == pytest.approx(1.0)
    assert cite._cosine_similarity("a b", "c d") == 0.0 and cite._cosine_similarity("", "a") == 0.0


def test_index_and_benchmark(prep):
    data_dir, run_dir = prep; db = data_dir / cite.INDEX_DB; db.unlink(missing_ok=True)
    t0 = time.monotonic()
    cite.main(["index", "--data", str(data_dir), "--run", str(run_dir)])
    for claim in (CLAIM_1, CLAIM_2, "zzz yyy"): _cite(prep, claim)
    assert time.monotonic() - t0 < 60 and db.exists()
    with closing(sqlite3.connect(str(db))) as con:
        n_docs, n_chunks = con.execute("SELECT n_docs, n_chunks FROM meta").fetchone()
    assert n_docs == 3 and n_chunks > 0


def test_cite_grounded_excluded_and_unsupported(prep):
    r1 = _cite(prep, CLAIM_1)
    assert r1["status"] == "GROUNDED" and r1["citations"][0]["page_id"] == "1" and r1["citations"][0]["token_offset"] == 0
    _verify(prep, r1, "ok1.json")
    r2 = _cite(prep, CLAIM_2)
    assert r2["status"] == "EXCLUDED" and r2["citations"][0]["membership_status"] == "excluded" and "warning" in r2["citations"][0]
    _verify(prep, r2, "ok2.json")
    assert _cite(prep, CLAIM_1, threshold=1.0)["status"] == "GROUNDED"
    for bad_q in ("zzz yyy", "AND OR: / - *"):
        ru = _cite(prep, bad_q)
        assert ru["status"] == "UNSUPPORTED" and ru["citations"] == []
        _verify(prep, ru, "oku.json")


@pytest.mark.parametrize("patch", [
    {"source_sha256": "deadbeef" * 8},
    {"revision_id": "rev999"},
    {"token_offset": TOTAL + 99, "token_length": 10},
    {"token_offset": 100, "token_length": 50, "text_span": CLAIM_2},
    {"_drop": "stream_genesis_hash"},
    {"membership_status": "excluded"},
    {"segments": [999]},
])
def test_verify_tampered_fails_closed(prep, patch):
    rec = _cite(prep, CLAIM_1); c = rec["citations"][0]
    c.pop(patch["_drop"], None) if "_drop" in patch else c.update(patch)
    with pytest.raises(SystemExit) as exc: _verify(prep, rec, "tamper.json")
    assert exc.value.code == 1


def test_verify_inconsistent_status_fails_closed(prep):
    rec = _cite(prep, "zzz yyy"); rec["status"] = "GROUNDED"
    with pytest.raises(SystemExit): _verify(prep, rec, "empty_grounded.json")


def test_cli_edge_errors_fail_cleanly(prep, tmp_path):
    data_dir, run_dir = prep
    for args in (
        ["cite", "--data", str(data_dir), "--run", str(run_dir), "--claim", "hello", "--threshold", "nan"],
        ["cite", "--data", str(data_dir), "--run", str(run_dir), "--claim", "hello", "--tokenizer", str(tmp_path / "missing.json")],
    ):
        with pytest.raises(SystemExit): cite.main(args)
    with closing(sqlite3.connect(str(data_dir / cite.INDEX_DB))) as con, con:
        con.execute("UPDATE meta SET stream_genesis_hash = ?", ("0" * 64,))
    try:
        with pytest.raises(SystemExit):
            cite.main(["cite", "--data", str(data_dir), "--run", str(run_dir), "--claim", "0"])
    finally:
        (data_dir / cite.INDEX_DB).unlink(missing_ok=True)


def test_hardened_mask_verify_semantics_and_index_genesis(prep, tmp_path):
    data_dir, run_dir = prep
    # Index without --run still records stream_genesis_hash in meta
    idx = tmp_path / "idx"
    cite.main(["index", "--data", str(data_dir), "--out-dir", str(idx)])
    with closing(sqlite3.connect(str(idx / cite.INDEX_DB))) as con:
        assert con.execute("SELECT stream_genesis_hash FROM meta").fetchone()[0] is not None

    rec = _cite(prep, "0 1")
    # Tampered claim_text, threshold, or similarity_score fails verify
    for field, val in (("claim_text", "unrelated mars text"), ("threshold", 0.99)):
        bad = {**rec, field: val}
        with pytest.raises(SystemExit):
            _verify(prep, bad, "bad_rec.json")
    bad_sim = {**rec, "citations": [{**rec["citations"][0], "similarity_score": 0.99}]}
    with pytest.raises(SystemExit):
        _verify(prep, bad_sim, "bad_sim.json")
    # GROUNDED status with only excluded citations fails verify
    excl_rec = _cite(prep, CLAIM_2)
    with pytest.raises(SystemExit):
        _verify(prep, {**excl_rec, "status": "GROUNDED"}, "bad_grounded.json")
    # Mask == 0 spans cannot be cited as trained
    import shutil
    m_data = tmp_path / "mdata"
    m_run = tmp_path / "mrun"
    shutil.copytree(data_dir, m_data)
    shutil.copytree(run_dir, m_run)
    (m_data / cite.INDEX_DB).unlink(missing_ok=True)
    m_path = m_data / "wikipedia" / "mask.u8"
    s_path = m_data / "wikipedia" / "stream.json"
    masked = b"\x00" * 100 + m_path.read_bytes()[100:]
    m_path.write_bytes(masked)
    sm = json.loads(s_path.read_bytes())
    for f in sm["files"]:
        if f["path"] == "mask.u8":
            f["sha256"] = hashlib.sha256(masked).hexdigest()
    new_sb = json.dumps(sm).encode()
    s_path.write_bytes(new_sb)
    ch_path = m_run / "chain.jsonl"
    ch = [json.loads(l) for l in ch_path.read_text(encoding="utf-8").splitlines()]
    ch[0]["data"]["wikipedia"] = hashlib.sha256(new_sb).hexdigest()
    for i in range(1, len(ch)):
        ch[i]["previous"] = hashlib.sha256(json.dumps(ch[i - 1], sort_keys=True).encode()).hexdigest()
    ch_path.write_text("\n".join(json.dumps(e) for e in ch) + "\n", encoding="utf-8")
    res_m = _cite((m_data, m_run), CLAIM_1)
    assert res_m["citations"] == [] and res_m["status"] == "UNSUPPORTED"
