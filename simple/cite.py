"""Verifiable Wikipedia retrieval and citation against pinned token streams.

    python simple/cite.py index --data PREP [--run RUN] [--out-dir DIR]
    python simple/cite.py cite --data PREP --run RUN --claim "TEXT" [--out FILE]
    python simple/cite.py verify --data PREP --run RUN --record FILE
"""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import OFFSET, stream_arrays  # noqa: E402
from ovl import read_chain  # noqa: E402
from proof import build_membership_proof, find_article  # noqa: E402

try:
    from receipt import canonical  # noqa: E402
except ImportError:
    def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

CITATION_TYPE, INDEX_DB = "ovllm.citation/v0", "citations.db"
SUPPORTED_STATUSES = ("GROUNDED", "EXCLUDED", "UNSUPPORTED")
CHUNK_TOKENS, CHUNK_STRIDE, DEFAULT_THRESHOLD, DEFAULT_K = 128, 32, 0.5, 5


def decode_token_ids(token_ids, tokenizer=None, mask_vals=None):
    if mask_vals is not None:
        token_ids = [t for t, m in zip(token_ids, mask_vals, strict=True) if m]
    ids = [int(t) - OFFSET for t in token_ids if int(t) >= OFFSET]
    return "" if not ids else (tokenizer.decode(ids) if tokenizer is not None else " ".join(str(i) for i in ids))


def _cosine_similarity(a_text, b_text):
    va, vb = Counter(re.findall(r"\w+", a_text.lower())), Counter(re.findall(r"\w+", b_text.lower()))
    dot = sum(va[k] * vb[k] for k in va if k in vb)
    denom = math.sqrt(sum(v * v for v in va.values())) * math.sqrt(sum(v * v for v in vb.values()))
    return dot / denom if denom else 0.0


def _verify_stream(data_dir, chain0=None):
    """Hash stream.json (against chain[0] if supplied) and every file in stream.json['files']."""
    wiki = data_dir / "wikipedia"
    sp = wiki / "stream.json"
    if not sp.is_file():
        return False, "stream.json not found"
    sb = sp.read_bytes()
    sh = hashlib.sha256(sb).hexdigest()
    if chain0 is not None:
        if chain0.get("kind") != "initial":
            return False, "chain genesis entry kind is not 'initial'"
        exp = chain0.get("data", {}).get("wikipedia") if isinstance(chain0.get("data"), dict) else None
        if sh != exp:
            return False, f"stream.json hash {sh} differs from chain genesis {exp}"
    try:
        meta = json.loads(sb.decode("utf-8"))
        entries = meta.get("files", [])
        seen = set()
        for entry in entries:
            name = entry.get("path") or entry.get("name")
            fp = wiki / str(name)
            if not fp.is_file():
                return False, f"missing stream file {name!r}"
            h = hashlib.sha256()
            with fp.open("rb") as fh:
                while chunk := fh.read(65536):
                    h.update(chunk)
            if h.hexdigest() != entry.get("sha256"):
                return False, f"{name} hash {h.hexdigest()} differs from stream.json"
            seen.add(name)
        if not {"documents.jsonl", "tokens.u16", "mask.u8"} <= seen:
            return False, "stream.json files table must cover documents.jsonl, tokens.u16, mask.u8"
    except Exception as exc:
        return False, f"failed checking stream.json: {exc}"
    return True, sh


def _open_ctx(a, need_run=True):
    data_dir, chain = Path(a.data), None
    if need_run or a.run:
        chain = read_chain(a.run)
        if not chain: sys.exit("cite: empty chain.jsonl")
    ok, res = _verify_stream(data_dir, chain[0] if chain else None)
    if not ok: sys.exit(f"cite: data commitment failed: {res}")
    tok = None
    if a.tokenizer:
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(a.tokenizer)
        except Exception as exc:
            sys.exit(f"cite: failed to load tokenizer {a.tokenizer!r}: {exc}")
    toks, mask = stream_arrays(data_dir / "wikipedia")
    return data_dir, chain, res, toks, mask, tok


def _verify_citation(c, data_dir, chain, genesis, tokens, mask, tok, claim_text, threshold):
    if not isinstance(c, dict): return ["citation entry is not an object"]
    reasons = [] if c.get("stream_genesis_hash") == genesis else ["stream_genesis_hash mismatch"]
    doc = find_article(str(data_dir), c.get("page_id"))
    if doc is None: return reasons + [f"article page_id={c.get('page_id')!r} not found"]
    ident = doc.get("identity", [])
    if (str(ident[0]) if ident else None) != c.get("source_sha256"): reasons.append("source_sha256 mismatch")
    if len(ident) > 2 and str(ident[2]) != str(c.get("revision_id")): reasons.append("revision_id mismatch")
    off, n = c.get("token_offset"), c.get("token_length")
    d0, d1 = int(doc.get("offset", 0)), int(doc.get("offset", 0)) + int(doc.get("tokens", 0))
    ok_span = all(isinstance(v, int) and not isinstance(v, bool) for v in (off, n)) and n > 0 and d0 <= off and off + n <= min(d1, len(tokens), len(mask))
    if not ok_span: reasons.append("token span out of article/stream bounds")
    else:
        msk = mask[off:off + n].tolist()
        if not any(msk):
            reasons.append("token span contains no trained (mask!=0) tokens")
        span = decode_token_ids(tokens[off:off + n].tolist(), tok, msk)
        if span != c.get("text_span"): reasons.append("text_span mismatch")
        sim = _cosine_similarity(claim_text, span)
        score = c.get("similarity_score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or abs(round(sim, 6) - score) > 1e-4:
            reasons.append("similarity_score mismatch")
        if sim + 1e-12 < threshold:
            reasons.append("similarity_score below threshold")
    pr = build_membership_proof(doc, chain, True, genesis)
    if pr["membership_status"] != c.get("membership_status") or pr.get("segments", []) != c.get("segments"):
        reasons.append("membership proof mismatch")
    return reasons


def cmd_index(a):
    data_dir, _, genesis, tokens, mask, tok = _open_ctx(a, need_run=False)
    docs_path = data_dir / "wikipedia" / "documents.jsonl"
    if not docs_path.is_file(): sys.exit(f"cite index: {docs_path} not found")
    db_path = Path(a.out_dir or data_dir) / INDEX_DB
    db_path.parent.mkdir(parents=True, exist_ok=True); db_path.unlink(missing_ok=True)
    with closing(sqlite3.connect(str(db_path))) as con, con:
        con.execute("CREATE VIRTUAL TABLE chunks USING fts5(page_id UNINDEXED, revision_id UNINDEXED, "
                    "source_sha256 UNINDEXED, token_offset UNINDEXED, token_length UNINDEXED, text, tokenize='porter unicode61')")
        con.execute("CREATE TABLE meta (n_docs INTEGER, n_chunks INTEGER, stream_genesis_hash TEXT)")
        n_docs = n_chunks = 0
        with docs_path.open("rb") as f:
            for line in f:
                if not line.strip(): continue
                try: doc = json.loads(line)
                except json.JSONDecodeError: continue
                ident = doc.get("identity", [])
                sha, pid, rev = (str(ident[i]) if len(ident) > i else "" for i in range(3))
                off, n_tok = doc.get("offset", 0), doc.get("tokens", 0)
                if not isinstance(off, int) or not isinstance(n_tok, int) or isinstance(off, bool) or isinstance(n_tok, bool) or off < 0 or n_tok < 0:
                    continue
                for pos in range(0, n_tok, CHUNK_STRIDE):
                    clen = min(CHUNK_TOKENS, n_tok - pos)
                    if off + pos + clen > min(len(tokens), len(mask)): break
                    msk = mask[off + pos:off + pos + clen].tolist()
                    if any(msk):
                        span = decode_token_ids(tokens[off + pos:off + pos + clen].tolist(), tok, msk)
                        con.execute("INSERT INTO chunks VALUES (?,?,?,?,?,?)", (pid, rev, sha, off + pos, clen, span))
                        n_chunks += 1
                    if pos + clen >= n_tok: break
                n_docs += 1
        con.execute("INSERT INTO meta VALUES (?,?,?)", (n_docs, n_chunks, genesis))
    print(f"cite index: indexed {n_docs} documents, {n_chunks} chunks -> {db_path}")


def cmd_cite(a):
    if a.k <= 0: sys.exit("cite: -k must be positive")
    if not math.isfinite(a.threshold) or not 0.0 <= a.threshold <= 1.0:
        sys.exit("cite: --threshold must be finite and in [0, 1]")
    data_dir, chain, genesis, tokens, mask, tok = _open_ctx(a)
    db_path = Path(a.index_dir or data_dir) / INDEX_DB
    if not db_path.exists(): sys.exit(f"cite: index not found at {db_path}")
    words, rows = re.findall(r"\w+", a.claim)[:64], []
    if words:
        with closing(sqlite3.connect(str(db_path))) as con:
            con.row_factory = sqlite3.Row
            meta = con.execute("SELECT stream_genesis_hash FROM meta LIMIT 1").fetchone()
            if not meta or meta["stream_genesis_hash"] != genesis:
                sys.exit("cite: index stream genesis mismatch; re-run 'cite index'")
            rows = con.execute("SELECT *, bm25(chunks) AS s FROM chunks WHERE chunks MATCH ? ORDER BY s LIMIT ?",
                               (" ".join(f'"{w}"' for w in words), a.k)).fetchall()
    citations = []
    for r in rows:
        off, n = int(r["token_offset"]), int(r["token_length"])
        if off < 0 or n <= 0 or off + n > min(len(tokens), len(mask)): continue
        msk = mask[off:off + n].tolist()
        if not any(msk): continue
        decoded = decode_token_ids(tokens[off:off + n].tolist(), tok, msk)
        sim = _cosine_similarity(a.claim, decoded)
        if decoded != r["text"] or sim + 1e-12 < a.threshold: continue
        doc = find_article(str(data_dir), r["page_id"])
        if doc is None: continue
        d0, d1 = int(doc.get("offset", 0)), int(doc.get("offset", 0)) + int(doc.get("tokens", 0))
        if off < d0 or off + n > d1: continue
        pr = build_membership_proof(doc, chain, True, genesis)
        entry = {"page_id": r["page_id"], "revision_id": r["revision_id"], "source_sha256": r["source_sha256"],
                 "token_offset": off, "token_length": n, "text_span": decoded, "similarity_score": round(sim, 6),
                 "stream_genesis_hash": genesis, "membership_status": pr["membership_status"],
                 "segments": pr.get("segments", []), "proof_cmd": f"python simple/proof.py --data PREP --run RUN --article {r['page_id']}"}
        if pr["membership_status"] == "excluded":
            entry["warning"] = f"Article {r['page_id']} was excluded from training by a fork boundary in the chain."
        citations.append(entry)
    citations.sort(key=lambda c: c["similarity_score"], reverse=True)
    status = ("GROUNDED" if any(c["membership_status"] == "trained" for c in citations) else "EXCLUDED") if citations else "UNSUPPORTED"
    record = {"_type": CITATION_TYPE, "claim_text": a.claim, "status": status,
              "threshold": a.threshold, "generated_at": datetime.now(timezone.utc).isoformat(), "citations": citations}
    out = canonical(record).decode("utf-8")
    if a.out: Path(a.out).write_text(out + "\n", encoding="utf-8"); print(f"cite: wrote {len(citations)} citation(s) to {a.out}")
    else: print(out)


def cmd_verify(a):
    path = Path(a.record)
    if not path.is_file(): sys.exit(f"verify: record not found: {path}")
    try: rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc: sys.exit(f"verify: malformed record: {exc}")
    cites, status = (rec.get("citations"), rec.get("status")) if isinstance(rec, dict) else (None, None)
    claim, thresh = (rec.get("claim_text"), rec.get("threshold")) if isinstance(rec, dict) else (None, None)
    valid_meta = isinstance(claim, str) and not isinstance(thresh, bool) and isinstance(thresh, (int, float)) and math.isfinite(thresh) and 0.0 <= thresh <= 1.0
    if not isinstance(rec, dict) or rec.get("_type") != CITATION_TYPE or not isinstance(cites, list) or status not in SUPPORTED_STATUSES or not valid_meta or (status == "UNSUPPORTED") == bool(cites):
        sys.exit(f"verify: invalid citation record (status={status!r})")
    data_dir, chain, genesis, tokens, mask, tok = _open_ctx(a)
    if not cites: print("verify: status=UNSUPPORTED citations=0 - PASS"); return
    bad = False
    for i, c in enumerate(cites):
        reasons = _verify_citation(c, data_dir, chain, genesis, tokens, mask, tok, claim, thresh)
        print(f"{'FAIL' if reasons else 'PASS'} citation[{i}] page_id={c.get('page_id') if isinstance(c, dict) else None}")
        for r in reasons: print(f"  reason: {r}")
        bad = bad or bool(reasons)
    if status == "GROUNDED" and not any(isinstance(c, dict) and c.get("membership_status") == "trained" for c in cites):
        print("FAIL status: GROUNDED record contains no trained citations"); bad = True
    if bad: sys.exit(1)
    print(f"verify: all {len(cites)} citation(s) PASS")


def main(argv=None):
    p = argparse.ArgumentParser(prog="cite"); sub = p.add_subparsers(dest="cmd", required=True)
    cmds = {"index": (cmd_index, ["--data!", "--run", "--out-dir", "--tokenizer"]),
            "cite": (cmd_cite, ["--data!", "--run!", "--claim!", "--index-dir", "--out", "--tokenizer"]),
            "verify": (cmd_verify, ["--data!", "--run!", "--record!", "--tokenizer"])}
    for name, (fn, opts) in cmds.items():
        sp = sub.add_parser(name); sp.set_defaults(fn=fn)
        for opt in opts: sp.add_argument(opt.rstrip("!"), required=opt.endswith("!"))
        if name == "cite":
            sp.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
            sp.add_argument("-k", type=int, default=DEFAULT_K)
    a = p.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
