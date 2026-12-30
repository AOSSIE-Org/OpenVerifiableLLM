"""Control selection through the CLI, using real CPU training and exclusion forks."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
spec = importlib.util.spec_from_file_location("loo_scope_tested", ROOT / "simple" / "loo_eval.py")
loo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loo)


@pytest.fixture
def training(tmp_path, monkeypatch, request, capsys):
    settings = getattr(request, "param", {})
    monkeypatch.setenv("OVL_LOADER", settings.get("loader", "fast"))
    monkeypatch.setenv("OVL_THREADS", "1")
    recipe = {**loo.ovl.RECIPE, "context": 64, "batch_size": 4,
              "boundary_every": settings.get("boundary", 48), "conversation_epochs": 1,
              "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                        "max_seq_len": 64, "dropout": 0, "attn_impl": "manual"}}
    monkeypatch.setattr(loo.ovl, "RECIPE", recipe)
    prep, original, fork = (tmp_path / name for name in ("prep", "original", "fork"))
    tokenizer = prep / "tokenizer"
    tokenizer.mkdir(parents=True)
    Tokenizer(WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]")).save(str(tokenizer / "tokenizer.json"))
    wiki = None
    for phase, lengths in (("wikipedia", settings.get("lengths", [3072] * 12)), ("conversation", [8])):
        directory = prep / phase
        directory.mkdir()
        docs, tokens, masks = [], [], []
        target = offset = 0
        for i, n in enumerate(lengths):
            page = 6 if settings.get("duplicate") and i == 7 else i
            identity = [hashlib.sha256(phase.encode()).hexdigest(), str(page), str(page + 100)]
            # Wikipedia targets include EOS; chat role/input tokens have zero loss mask.
            body = [6] * (n - 1) + [2]
            ids = body if phase == "wikipedia" else [3, 6, 2, 4] + body
            mask = [1] * n if phase == "wikipedia" else [0] * 4 + [1] * n
            docs.append({"identity": identity, "offset": offset, "tokens": len(ids),
                         "target_start": target, "targets": n})
            tokens.extend(ids); masks.extend(mask)
            offset += len(ids); target += n
        np.array(tokens, dtype="<u2").tofile(directory / "tokens.u16")
        np.array(masks, dtype="u1").tofile(directory / "mask.u8")
        (directory / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        files = [{"path": name, "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
                 for name in ("tokens.u16", "mask.u8", "documents.jsonl")]
        (directory / "stream.json").write_text(json.dumps({"targets": target, "files": files}))
        if phase == "wikipedia":
            wiki = docs
    loo.ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(original)))
    removed = [str(i) for i in settings.get("removed", [5])]
    loo.ovl.cmd_fork(argparse.Namespace(data=str(prep), run=str(original), out=str(fork),
                                       at=settings.get("at", 1), exclude_page=removed))
    loo.ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(fork)))
    capsys.readouterr()
    args = ["loo_eval.py", "--data", str(prep), "--original", str(original), "--fork", str(fork),
            "--prompt", "--chat-prompt", "word"]
    return args, wiki, original, fork, removed


def evaluate(training, monkeypatch, capsys, scope=None, count=3):
    args, _, _, _, removed = training
    calls = []
    real_loss = loo.doc_loss

    def observe(model, tok, mask, document):
        value = real_loss(model, tok, mask, document)
        calls.append((document["identity"][1], value))
        return value

    with monkeypatch.context() as patch:
        patch.setattr(loo, "doc_loss", observe)
        patch.setattr(sys, "argv", args + ["--controls", str(count)] +
                      ([] if scope is None else ["--control-scope", scope]))
        loo.main()
    result = json.loads(capsys.readouterr().out)
    selected = [page for page, _ in calls[len(removed):len(removed) + count]]
    assert [page for page, _ in calls[len(removed) + count:]] == removed + selected
    return result, selected, calls


def reject(training, monkeypatch, capsys, message, count=3):
    monkeypatch.setattr(sys, "argv", training[0] + ["--control-scope", "same-segment", "--controls", str(count)])

    def unexpected(*args):
        raise AssertionError("loss computed before rejection")

    monkeypatch.setattr(loo, "doc_loss", unexpected)
    with pytest.raises(SystemExit) as error:
        loo.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_default_and_explicit_post_fork_match(training, monkeypatch, capsys):
    implicit = evaluate(training, monkeypatch, capsys)
    explicit = evaluate(training, monkeypatch, capsys, "post-fork")
    assert implicit == explicit
    assert implicit[0]["control_scope"] == "post-fork"
    assert implicit[1] == random.Random(1234).sample(["4", "6", "7", "8", "9", "10", "11"], 3)


@pytest.mark.parametrize("training", [{"loader": "fast"}, {"loader": "reference"}], indirect=True)
def test_same_segment_selection_and_repeat(training, monkeypatch, capsys):
    original, fork = training[2:4]
    before = [(run / "base-model.pt").read_bytes() for run in (original, fork)]
    first = evaluate(training, monkeypatch, capsys, "same-segment")
    assert first == evaluate(training, monkeypatch, capsys, "same-segment")
    assert first[0]["control_scope"] == "same-segment"
    assert first[1] == random.Random(1234).sample(["4", "6", "7"], 3)
    assert "5" not in first[1]
    assert before == [(run / "base-model.pt").read_bytes() for run in (original, fork)]
    # Original boundaries differ from fork boundaries after exclusions.
    for run in (original, fork):
        chain = loo.ovl.read_chain(run)
        start = 0 if run == original else next(e["index"] for e in chain if e["kind"] == "fork")
        for k in range(start, len(chain) - 1):
            assert loo.ovl.verify_segment(Path(training[0][2]), run, chain, k)
    capsys.readouterr()


@pytest.mark.parametrize("training", [{"removed": [4]}, {"removed": [7]}], indirect=True)
def test_boundary_aligned_removed_document(training, monkeypatch, capsys):
    selected = evaluate(training, monkeypatch, capsys, "same-segment")[1]
    assert set(selected) == {"4", "5", "6", "7"} - set(training[4])


@pytest.mark.parametrize("training", [{"boundary": 47, "at": 0}], indirect=True)
def test_boundary_spanning_controls_are_not_eligible(training, monkeypatch, capsys):
    selected = evaluate(training, monkeypatch, capsys, "same-segment", count=2)[1]
    assert set(selected) == {"4", "6"}  # documents 3 and 7 cross original boundaries


@pytest.mark.parametrize("training", [{"boundary": 47, "at": 0, "removed": [3]}], indirect=True)
def test_spanning_removed_document_keeps_post_fork_supported(training, monkeypatch, capsys):
    evaluate(training, monkeypatch, capsys, "post-fork")
    reject(training, monkeypatch, capsys, "entirely within one original Wikipedia segment")


@pytest.mark.parametrize("training", [{"removed": [4, 5]}, {"removed": [5, 9]}], indirect=True)
def test_multiple_removals_keep_post_fork_supported(training, monkeypatch, capsys):
    evaluate(training, monkeypatch, capsys, "post-fork")
    reject(training, monkeypatch, capsys, "requires exactly one removed document")


def test_insufficient_same_segment_pool(training, monkeypatch, capsys):
    reject(training, monkeypatch, capsys, "requested 4, but only 3 eligible control documents", count=4)


@pytest.mark.parametrize("training", [{"lengths": [3072, 2999, 3000, 15000, 15001, 3072],
                                      "boundary": 1000, "at": 0, "removed": [0]}], indirect=True)
def test_length_limits_are_unchanged(training, monkeypatch, capsys):
    for scope in ("post-fork", "same-segment"):
        assert set(evaluate(training, monkeypatch, capsys, scope)[1]) == {"2", "3", "5"}


@pytest.mark.parametrize("training", [{"duplicate": True}], indirect=True)
def test_same_segment_requires_unique_identities(training, monkeypatch, capsys):
    reject(training, monkeypatch, capsys, "requires unique document identities")


@pytest.mark.parametrize("cursor", [True, "24576"])
def test_intermediate_segment_cursor_is_validated(training, monkeypatch, capsys, cursor):
    chain = loo.ovl.read_chain(training[2])
    chain[2]["control"]["cursor"] = cursor
    for k, entry in enumerate(chain):
        entry["previous"] = hashlib.sha256(json.dumps(chain[k - 1], sort_keys=True).encode()).hexdigest() if k else None
    (training[2] / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain))
    monkeypatch.setattr(sys, "argv", training[0] + ["--control-scope", "same-segment", "--controls", "3"])
    with pytest.raises(SystemExit, match=r"original run: chain entry 2 control.cursor"):
        loo.main()


def test_invalid_scope_fails_before_reading_runs(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["loo_eval.py", "--data", "absent", "--original", "absent", "--fork", "absent",
                                    "--control-scope", "unknown"])
    with pytest.raises(SystemExit) as error:
        loo.main()
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
