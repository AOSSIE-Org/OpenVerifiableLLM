"""cite.py on two short articles, with a real byte-level tokenizer."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import cite  # noqa: E402
from data import EOS, OFFSET  # noqa: E402

ARTICLES = {"12": "Anarchism is a political philosophy. It is old. It is a movement.",
            "39": "Albedo is \u201creflected\u201d light \u2014 na\u00efve \U0001f30d. It is old."}


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def release(tmp_path):
    """(PREP, RUN, tokens, tokenizer). Segment 0 stops inside article 12, segment 1 at its end; article 39 is excluded."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.train_from_iterator(ARTICLES.values(), trainers.BpeTrainer(
        vocab_size=290, show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    wiki, run = tmp_path / "prep" / "wikipedia", tmp_path / "run"
    for d in (wiki, tmp_path / "prep" / "tokenizer", run):
        d.mkdir(parents=True)
    tok.save(str(tmp_path / "prep" / "tokenizer" / "tokenizer.json"))
    tokens, rows = [], []
    for page, text in ARTICLES.items():
        ids = [i + OFFSET for i in tok.encode(text).ids] + [EOS]
        rows.append({"identity": ["ab" * 32, page, f"9{page}"], "offset": len(tokens), "tokens": len(ids),
                     "target_start": len(tokens), "targets": len(ids)})
        tokens += ids
    (wiki / "tokens.u16").write_bytes(np.array(tokens, "<u2").tobytes())
    (wiki / "documents.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    (wiki / "stream.json").write_text(json.dumps({
        "files": [{"path": n, "sha256": sha((wiki / n).read_bytes())} for n in ("documents.jsonl", "tokens.u16")],
        "tokenizer_sha256": sha((tmp_path / "prep" / "tokenizer" / "tokenizer.json").read_bytes())}))
    first, second = rows
    chain = []
    for i, cursor in enumerate((0, 10, first["tokens"])):
        chain.append({"index": i, "kind": "initial" if i == 0 else "boundary", "state": f"{i}" * 64,
                      "previous": sha(json.dumps(chain[-1], sort_keys=True).encode()) if chain else None,
                      "control": {"phase": "wikipedia", "cursor": cursor}})
        if i == 0:
            chain[0]["data"] = {"wikipedia": sha((wiki / "stream.json").read_bytes())}
        if i == 2:
            chain[2]["control"]["exclude"] = {"wikipedia": [[second["target_start"], second["targets"]]]}
    (run / "chain.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
    return tmp_path / "prep", run, tokens, tok


def text(tok, ids):
    return tok.decode([i - OFFSET for i in ids if i >= OFFSET])


def run_cli(monkeypatch, capsys, release, *args):
    monkeypatch.setattr(sys, "argv", ["cite.py", "--data", str(release[0]), "--run", str(release[1]), *args])
    cite.main()
    return capsys.readouterr().out


def test_every_quote_gets_the_fewest_tokens_that_hold_it(release):
    _, _, tokens, tok = release
    end = tokens.index(EOS) + 1
    for ids, article in ((tokens[:end], ARTICLES["12"]), (tokens[end:], ARTICLES["39"])):
        assert text(tok, ids) == article
        for start in range(len(article)):
            for stop in range(start + 1, len(article) + 1):
                quote = article[start:stop]
                a, b = cite.quote_span(ids, tok, quote)
                assert quote in text(tok, ids[a:b])
                assert quote not in text(tok, ids[a + 1:b]) and quote not in text(tok, ids[:b - 1])
    assert cite.quote_span(tokens[:end], tok, "") is None


def test_citation_names_the_segments_that_trained_on_the_quote(release, monkeypatch, capsys):
    def segments(page, quote):
        out = json.loads(run_cli(monkeypatch, capsys, release, "--article", page, "--quote", quote))
        assert quote in text(release[3], release[2][slice(*out["tokens"])])
        return out["membership_status"], out["segments"]
    assert segments("12", "Anarch") == ("trained", [0])
    assert segments("12", "a movement.") == ("trained", [1])
    assert segments("12", ARTICLES["12"]) == ("trained", [0, 1])
    assert segments("39", "na\u00efve \U0001f30d") == ("excluded", [])
    for page, quote, why in (("12", "anarchism", "doesn't contain"), ("13", "It is old.", "no article")):
        with pytest.raises(SystemExit, match=why):
            run_cli(monkeypatch, capsys, release, "--article", page, "--quote", quote)


def test_check_accepts_the_citation_and_nothing_else(release, monkeypatch, capsys, tmp_path):
    record = tmp_path / "citation.json"
    good = json.loads(run_cli(monkeypatch, capsys, release, "--article", "39", "--quote", "\u201creflected\u201d"))
    record.write_text(json.dumps(good), encoding="utf-16")  # what `>` writes in Windows PowerShell
    assert run_cli(monkeypatch, capsys, release, "--check", str(record)).startswith("PASS")
    changes = [{k: "x"} for k in good if k not in ("quote", "article")]
    changes += [{"article": {**good["article"], "revision_id": "1"}}, {"note": "reviewed by AOSSIE"}]
    for change in changes:
        record.write_text(json.dumps({**good, **change}))
        with pytest.raises(SystemExit, match=f"FAIL: wrong {next(iter(change))}"):
            run_cli(monkeypatch, capsys, release, "--check", str(record))
    for malformed in ("", "[]", "{}", '{"article": {"page_id": "39"}, "quote": 5}'):
        record.write_text(malformed)
        with pytest.raises(SystemExit, match="is not a citation"):
            run_cli(monkeypatch, capsys, release, "--check", str(record))
    record.write_text(json.dumps(good))  # a citation is for one run: the same chain with one more entry is another
    lines = (release[1] / "chain.jsonl").read_text().splitlines()
    last = json.loads(lines[-1])
    lines.append(json.dumps({**last, "index": 3, "previous": sha(json.dumps(last, sort_keys=True).encode())}))
    (release[1] / "chain.jsonl").write_text("\n".join(lines))
    with pytest.raises(SystemExit, match="FAIL: wrong chain_head_sha256$"):
        run_cli(monkeypatch, capsys, release, "--check", str(record))


@pytest.mark.parametrize("name", ["wikipedia/stream.json", "wikipedia/documents.jsonl", "wikipedia/tokens.u16",
                                  "tokenizer/tokenizer.json"])
def test_a_changed_file_is_refused(release, monkeypatch, capsys, name):
    path = release[0] / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="differs from"):
        run_cli(monkeypatch, capsys, release, "--article", "12", "--quote", "Anarchism")
