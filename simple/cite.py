"""Cite a quote from the Wikipedia training data: its place in the token stream and the segments that
trained on it, tied to the run's chain.

  python simple/cite.py --data PREP --run RUN --article PAGE_ID --quote "TEXT" > citation.json
  python simple/cite.py --data PREP --run RUN --check citation.json

The quote has to match the article's extracted text exactly; its first place in the article is cited.
A citation shows that the run trained on this text, not that the text is true or that the model
learned it. Every file is checked against entry 0 of the chain first, which reads 15.5 GB for the release.
"""
import argparse
import hashlib
import json
import sys
from bisect import bisect_left, bisect_right
from itertools import accumulate
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import OFFSET  # noqa: E402
from ovl import read_chain  # noqa: E402
from proof import build_membership_proof, find_article, verify_data_commitment  # noqa: E402


def quote_span(ids, tokenizer, quote):
    """[first, end) of the tokens that hold the first occurrence of quote, or None."""
    ids = [i - OFFSET for i in ids]  # below 0: a control token, which has no text
    # Byte-level BPE: the name of a token has one character for each byte of its text.
    ends = list(accumulate(len(tokenizer.id_to_token(i)) if i >= 0 else 0 for i in ids))
    quote = quote.encode()
    at = tokenizer.decode([i for i in ids if i >= 0]).encode().find(quote)
    if not quote or at < 0:
        return None
    return bisect_right(ends, at), bisect_left(ends, at + len(quote)) + 1


def cite(data, chain, page_id, quote):
    """The citation record of a quote. Exits if a file isn't the one the chain trained on."""
    from tokenizers import Tokenizer
    wiki, tokenizer = Path(data) / "wikipedia", Path(data) / "tokenizer" / "tokenizer.json"
    bound, stream_hash = verify_data_commitment(data, chain[0])  # stream.json and documents.jsonl
    if not bound:
        sys.exit(f"data commitment check failed: {stream_hash}")
    stream = json.loads((wiki / "stream.json").read_bytes())
    tokens_hash = next(f["sha256"] for f in stream["files"] if f["path"] == "tokens.u16")
    for path, want in ((wiki / "tokens.u16", tokens_hash), (tokenizer, stream["tokenizer_sha256"])):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                sys.exit(f"{path} differs from the hash in stream.json")
    doc = find_article(data, page_id)
    if doc is None:
        sys.exit(f"the training data has no article with page ID {page_id}")
    if doc["targets"] != doc["tokens"]:  # never in Wikipedia, so a token's position gives its target
        sys.exit(f"some tokens of article {page_id} are not training targets")
    ids = np.fromfile(wiki / "tokens.u16", "<u2", doc["tokens"], offset=2 * doc["offset"]).tolist()
    span = quote_span(ids, Tokenizer.from_file(str(tokenizer)), quote)
    if span is None:
        sys.exit(f"article {page_id} doesn't contain this text")
    proof = build_membership_proof({**doc, "target_start": doc["target_start"] + span[0], "targets": span[1] - span[0]},
                                   chain, True, stream_hash)
    return {"schema": "ovl.citation.v1", "quote": quote,
            "article": {k: proof["article"][k] for k in ("page_id", "revision_id", "source_sha256")},
            "tokens": [doc["offset"] + i for i in span],
            "membership_status": proof["membership_status"], "segments": proof["segments"],
            "stream_sha256": stream_hash,
            "chain_head_sha256": hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="prepared data directory")
    p.add_argument("--run", required=True, help="run directory with chain.jsonl")
    p.add_argument("--article", metavar="PAGE_ID", help="Wikipedia page ID, for example 12")
    p.add_argument("--quote", metavar="TEXT")
    p.add_argument("--check", metavar="FILE", help="recompute the citation in FILE and compare")
    a = p.parse_args()
    if bool(a.check) == bool(a.article and a.quote):
        p.error("give --article and --quote, or --check")
    chain = read_chain(a.run)
    if not a.check:
        print(json.dumps(cite(a.data, chain, a.article, a.quote), indent=2))
        return
    try:
        want = json.loads(Path(a.check).read_bytes())
        page_id, quote = want["article"]["page_id"], want["quote"]
        quote.encode()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        sys.exit(f"{a.check} is not a citation: {type(e).__name__}: {e}")
    got = cite(a.data, chain, page_id, quote)
    if got != want:
        sys.exit("FAIL: wrong " + ", ".join(sorted(k for k in got | want if got.get(k) != want.get(k))))
    print(f"PASS: article {page_id}, tokens {got['tokens']}, {got['membership_status']}, segments {got['segments']}")


if __name__ == "__main__":
    main()
