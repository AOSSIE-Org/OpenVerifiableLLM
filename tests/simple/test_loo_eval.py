"""Small CPU fixtures for evaluation input validation, not released-model replay."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
spec = importlib.util.spec_from_file_location("loo_eval_tested", ROOT / "simple" / "loo_eval.py")
loo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loo)


def link(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def read_entries(run):
    return [json.loads(line) for line in (Path(run) / "chain.jsonl").read_text(encoding="utf-8").splitlines()]


def write_chain(run, chain):
    (Path(run) / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain))


def rewrite_chain(run, mutate):
    chain = read_entries(run)
    mutate(chain)
    for i, entry in enumerate(chain):
        entry["index"] = i
        entry["previous"] = link(chain[i - 1]) if i else None
    write_chain(run, chain)
    return chain


def tokenizer_hash(prep):
    return hashlib.sha256((prep / "tokenizer/tokenizer.json").read_bytes()).hexdigest()


def write_stream(prep):
    """Write wikipedia/stream.json with the sha256 of each Wikipedia file now on disk."""
    files = [{"path": name, "sha256": hashlib.sha256((prep / "wikipedia" / name).read_bytes()).hexdigest()}
             for name in loo.WIKIPEDIA_FILES]
    (prep / "wikipedia/stream.json").write_text(json.dumps({"files": files, "tokenizer_sha256": tokenizer_hash(prep)}))


def reseal(prep, *runs):
    """After changing a Wikipedia file, record the new stream.json hash in entry 0 of each run."""
    write_stream(prep)
    digest = hashlib.sha256((prep / "wikipedia/stream.json").read_bytes()).hexdigest()
    for run in runs:
        rewrite_chain(run, lambda chain: chain[0]["data"].__setitem__("wikipedia", digest))


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    prep, fork, original = (tmp_path / n for n in ("prep", "fork", "original"))
    for p in (prep / "wikipedia", prep / "conversation", prep / "tokenizer", original):
        p.mkdir(parents=True)
    Tokenizer(WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]")).save(str(prep / "tokenizer/tokenizer.json"))
    docs = [{"identity": ["wikipedia", str(i)], "tokens": 3000, "offset": i * 3000,
             "targets": 3000, "target_start": i * 3000} for i in range(3)]
    (prep / "wikipedia/documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
    np.full(9000, 5, dtype="<u2").tofile(prep / "wikipedia/tokens.u16")
    np.ones(9000, dtype="u1").tofile(prep / "wikipedia/mask.u8")
    write_stream(prep)
    (prep / "conversation/stream.json").write_text(json.dumps({"files": [], "tokenizer_sha256": tokenizer_hash(prep)}))
    recipe = {**loo.ovl.RECIPE, "context": 64,
              "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                        "max_seq_len": 64, "dropout": 0, "attn_impl": "manual"}}
    monkeypatch.setattr(loo.ovl, "RECIPE", recipe)
    data = {phase: hashlib.sha256((prep / phase / "stream.json").read_bytes()).hexdigest()
            for phase in ("wikipedia", "conversation")}
    recipe_digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    model, opt = loo.ovl.fresh()
    state = model.state_dict()
    digest = loo.ovl.model_digest(state)
    initial = {"index": 0, "previous": None, "kind": "initial", "control": loo.ovl.initial_control(),
               "state": loo.ovl.state_digest(model, opt), "model": digest, "time": 0, "data": data, "recipe": recipe_digest}
    base = {"index": 1, "previous": link(initial), "kind": "base",
            "control": {**loo.ovl.initial_control(), "cursor": 9000},
            "state": "1" * 64, "model": digest, "time": 0}
    write_chain(original, [initial, base])
    (original / "recipe.json").write_text("{}")
    torch.save({"control": initial["control"], "model": state, "opt": opt.state_dict()}, original / "ckpt-00000.pt")
    loo.ovl.cmd_fork(argparse.Namespace(run=str(original), out=str(fork), at=0, data=str(prep), exclude_page=["0"]))
    fork_chain = read_entries(fork)
    fork_entry = fork_chain[-1]
    fork_base = {"index": len(fork_chain), "previous": link(fork_entry), "kind": "base",
                 "control": {**fork_entry["control"], "phase": "wikipedia", "cursor": 9000},
                 "state": "2" * 64, "model": digest, "time": 0}
    write_chain(fork, fork_chain + [fork_base])
    for run in (original, fork):
        torch.save(state, run / "base-model.pt")
    args = ["loo_eval.py", "--data", str(prep), "--original", str(original), "--fork", str(fork), "--prompt"]
    monkeypatch.setattr(sys, "argv", args)
    return prep, fork, original, args


@pytest.fixture
def no_loss(monkeypatch):
    calls = []

    def observe(*args, **kwargs):
        calls.append(args)
        raise AssertionError("doc_loss was called")

    monkeypatch.setattr(loo, "doc_loss", observe)
    return calls


def expect_failure(monkeypatch, args, match, controls=1):
    monkeypatch.setattr(sys, "argv", args + ["--controls", str(controls)])
    with pytest.raises(SystemExit, match=match):
        loo.main()


@pytest.mark.parametrize("count", [0, -1, -100])
def test_nonpositive_counts_fail_before_reading_inputs(tmp_path, monkeypatch, capsys, count):
    missing = str(tmp_path / "missing")
    monkeypatch.setattr(sys, "argv", ["loo_eval.py", "--data", missing, "--original", missing,
                                    "--fork", missing, "--controls", str(count)])
    with pytest.raises(SystemExit) as error:
        loo.main()
    assert error.value.code == 2
    assert "--controls must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("count", [3, 50])
def test_insufficient_pool_reports_requested_and_available_before_model_load(evaluation, monkeypatch, capsys, count):
    _, fork, original, args = evaluation
    for run in (original, fork):
        (run / "base-model.pt").unlink()
    monkeypatch.setattr(sys, "argv", args + ["--controls", str(count)])
    with pytest.raises(SystemExit) as error:
        loo.main()
    assert error.value.code == 2
    assert f"--controls requested {count}, but only 2 eligible" in capsys.readouterr().err


def test_empty_pool_is_reported_before_model_load(evaluation, monkeypatch, capsys):
    prep, fork, original, args = evaluation
    documents = prep / "wikipedia/documents.jsonl"
    documents.write_text(documents.read_text().splitlines(keepends=True)[0])  # only the removed document
    reseal(prep, original, fork)
    for run in (original, fork):
        (run / "base-model.pt").unlink()
    monkeypatch.setattr(sys, "argv", args + ["--controls", "1"])
    with pytest.raises(SystemExit) as error:
        loo.main()
    assert error.value.code == 2
    assert "--controls requested 1, but only 0 eligible" in capsys.readouterr().err


def test_valid_original_and_fork_pair(evaluation, monkeypatch, capsys):
    _, _, _, args = evaluation
    monkeypatch.setattr(sys, "argv", args + ["--controls", "2"])
    loo.main()
    result = json.loads(capsys.readouterr().out)
    assert result["removed_documents"] == [["wikipedia", "0"]]
    assert result["base_weight_relative_distance"] == 0
    assert "original_base" in result and "fork_base" in result


@pytest.mark.parametrize("count", [1, 2])
def test_valid_count_keeps_seeded_sampling_and_produces_evaluation(evaluation, monkeypatch, capsys, count):
    _, _, _, args = evaluation
    calls = []
    real_loss = loo.doc_loss

    def observe_loss(model, tok, mask, document):
        calls.append(document["identity"][1])
        return real_loss(model, tok, mask, document)

    monkeypatch.setattr(loo, "doc_loss", observe_loss)
    monkeypatch.setattr(sys, "argv", args + ["--controls", str(count)])
    loo.main()
    result = json.loads(capsys.readouterr().out)
    assert result["control_documents"] == count
    assert result["base_weight_relative_distance"] == 0
    expected = loo.random.Random(1234).sample(["1", "2"], count)
    assert calls == (["0"] + expected) * 2


@pytest.mark.parametrize("label", ["original", "fork"])
def test_dataset_mismatch_names_the_run(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    rewrite_chain(run, lambda chain: chain[0]["data"].__setitem__("wikipedia", "0" * 64))
    expect_failure(monkeypatch, args, f"{label} run: prepared data differs")
    assert not no_loss


def test_changed_stream_file_on_disk_is_rejected(evaluation, no_loss, monkeypatch):
    prep, _, _, args = evaluation
    (prep / "wikipedia/stream.json").write_bytes(b"changed")
    expect_failure(monkeypatch, args, "original run: prepared data differs")
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
def test_recipe_mismatch_names_the_run(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    rewrite_chain(run, lambda chain: chain[0].__setitem__("recipe", "0" * 64))
    expect_failure(monkeypatch, args, f"{label} run: this ovl.py's RECIPE differs")
    assert not no_loss


def test_wrong_original_differs_inside_inherited_prefix(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation
    rewrite_chain(original, lambda chain: chain[0].__setitem__("time", 123))
    expect_failure(monkeypatch, args, "original run: chain differs from the fork")
    assert not no_loss


def test_unrelated_original_is_rejected(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation

    def mutate(chain):
        chain[0]["control"] = {**chain[0]["control"], "global_step": 999}
        chain[0]["state"] = "f" * 64

    rewrite_chain(original, mutate)
    expect_failure(monkeypatch, args, "original run: chain differs from the fork")
    assert not no_loss


def test_original_shorter_than_fork_prefix_is_rejected(evaluation, no_loss):
    with pytest.raises(SystemExit, match="original run: chain has 0 entries, fewer than the 2 entries"):
        loo.check_origin([], [{"index": 0}, {"index": 1}], 1)
    assert not no_loss


def test_modified_inherited_entry_is_caught_by_origin_comparison(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation
    rewrite_chain(fork, lambda chain: chain[0].__setitem__("time", 123))
    expect_failure(monkeypatch, args, "original run: chain differs from the fork")
    assert not no_loss


@pytest.mark.parametrize("field", ["state", "model"])
def test_tampered_fork_entry_state_or_model(evaluation, no_loss, monkeypatch, field):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")[field] = "f" * 64

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, f"fork run: fork entry 1 {field} differs from entry 0")
    assert not no_loss


def test_fork_excluded_start_before_cursor(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["control"]["exclude"]["wikipedia"] = [[-1, 3000]]

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "fork run: fork entry 1 excludes a document at -1, before the cursor 0")
    assert not no_loss


@pytest.mark.parametrize("ranges, match", [
    ([[0, 2999]], r"fork run: fork entry 1 excludes \[0, 2999\], but the document at 0 has 3000 targets"),
    ([[0, 3000], [100, 5]], "fork run: fork entry 1 excludes a range at 100, but no document in wikipedia/documents.jsonl starts there"),
    ([[0, 3000], [0, 3000]], "fork run: fork entry 1 control.exclude.wikipedia lists a start more than once"),
    ([], "fork run: fork entry 1 control.exclude must be a non-empty wikipedia list"),
    ([[0, 0]], r"fork run: fork entry 1 control.exclude.wikipedia must be a list of \[start, count\] pairs"),
], ids=["wrong-count", "no-document", "duplicate-start", "empty", "zero-count"])
def test_fork_exclusion_must_match_whole_documents(evaluation, no_loss, monkeypatch, ranges, match):
    _, fork, _, args = evaluation

    def mutate(chain):
        for e in chain:
            if e["kind"] in ("fork", "base"):  # the base carries the fork's exclusions forward
                e["control"]["exclude"]["wikipedia"] = ranges

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, match)
    assert not no_loss


def test_two_fork_entries(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "base")["kind"] = "fork"

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, r'fork run: chain must have exactly one kind "fork" entry, found 2')
    assert not no_loss


def test_fork_exclusion_outside_wikipedia_is_rejected(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["control"]["exclude"]["conversation"] = [[0, 10]]

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "fork run: fork entry 1 control.exclude must be a non-empty wikipedia list")
    assert not no_loss


def test_sibling_fork_as_original_is_rejected(evaluation, no_loss, monkeypatch):
    # A second fork of the same run shares the fork's inherited prefix but never trained page 1,
    # which the real fork kept, so page 1 would otherwise be scored as a control document.
    prep, fork, original, args = evaluation
    sibling = original.parent / "sibling"
    loo.ovl.cmd_fork(argparse.Namespace(run=str(original), out=str(sibling), at=0, data=str(prep), exclude_page=["1"]))
    chain = read_entries(sibling)
    fork_base = next(e for e in read_entries(fork) if e["kind"] == "base")
    base = {"index": len(chain), "previous": link(chain[-1]), "kind": "base",
            "control": {**chain[-1]["control"], "cursor": 9000}, "state": "3" * 64,
            "model": fork_base["model"], "time": 0}
    write_chain(sibling, chain + [base])
    (sibling / "base-model.pt").write_bytes((fork / "base-model.pt").read_bytes())
    args = [str(sibling) if a == str(original) else a for a in args]
    expect_failure(monkeypatch, args, "original run: chain entry 1 excludes documents; the original must be a run that was not forked")
    assert not no_loss


def test_original_with_recorded_exclusions_is_rejected(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation

    def mutate(chain):
        chain[-1]["control"]["exclude"] = {"wikipedia": [[3000, 3000]]}

    rewrite_chain(original, mutate)
    expect_failure(monkeypatch, args, "original run: chain entry 1 excludes documents")
    assert not no_loss


@pytest.mark.parametrize("exclude", [{"wikipedia": [[0, 3000], [3000, 3000]]}, None], ids=["extra-range", "dropped"])
def test_fork_base_must_keep_the_fork_exclusions(evaluation, no_loss, monkeypatch, exclude):
    _, fork, _, args = evaluation

    def mutate(chain):
        control = next(e for e in chain if e["kind"] == "base")["control"]
        control.pop("exclude")
        if exclude is not None:
            control["exclude"] = exclude

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "fork run: base entry excludes different documents than fork entry 1")
    assert not no_loss


def test_inherited_value_with_a_different_json_form_is_rejected(evaluation, no_loss, monkeypatch):
    # false == 0 in Python but not in the JSON the links hash, so the records are different.
    _, fork, _, args = evaluation

    def mutate(chain):
        for entry in chain[:2]:
            entry["control"]["global_step"] = False

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "original run: chain differs from the fork in entries 0..0")
    assert not no_loss


def test_fork_control_value_with_a_different_json_form_is_rejected(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["control"]["global_step"] = False

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "fork run: fork entry 1 control differs from entry 0 plus the exclude")
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
def test_wrong_base_model_hash(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    state = torch.load(run / "base-model.pt", map_location="cpu", weights_only=True)
    first = next(iter(state))
    state[first] = state[first] + 1
    torch.save(state, run / "base-model.pt")
    expect_failure(monkeypatch, args, f"{label} run: .*base-model.pt weights differ from the chain's base entry model")
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
def test_missing_base_model(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    (run / "base-model.pt").unlink()
    expect_failure(monkeypatch, args, f"{label} run: .*base-model.pt not found")
    assert not no_loss


def test_corrupt_base_model_file(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation
    (original / "base-model.pt").write_bytes(b"not a checkpoint")
    expect_failure(monkeypatch, args, "original run: cannot read")
    assert not no_loss


def test_conversation_model_present_with_wrong_hash(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation

    def mutate(chain):
        chain.append({"index": len(chain), "previous": None, "kind": "final",
                      "control": {**chain[-1]["control"], "phase": "conversation", "cursor": 10},
                      "state": "f" * 64, "model": "0" * 64, "time": 0})

    rewrite_chain(original, mutate)
    state = torch.load(original / "base-model.pt", map_location="cpu", weights_only=True)
    torch.save(state, original / "conversation-model.pt")
    expect_failure(monkeypatch, args, "original run: .*conversation-model.pt weights differ from the chain's final entry model")
    assert not no_loss


def test_conversation_model_present_without_final_entry(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation
    state = torch.load(original / "base-model.pt", map_location="cpu", weights_only=True)
    torch.save(state, original / "conversation-model.pt")
    expect_failure(monkeypatch, args, "original run: .*conversation-model.pt exists but the chain has no final entry")
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
def test_missing_chain(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    (run / "chain.jsonl").unlink()
    expect_failure(monkeypatch, args, f"{label} run: .*not found")
    assert not no_loss


def test_invalid_json_line(evaluation, no_loss, monkeypatch):
    _, _, original, args = evaluation
    with (original / "chain.jsonl").open("a", encoding="utf-8") as f:
        f.write("{not json\n")
    expect_failure(monkeypatch, args, r"original run: .*not valid JSON")
    assert not no_loss


@pytest.mark.parametrize("field", ["index", "previous"])
def test_entry_missing_index_or_previous(evaluation, no_loss, monkeypatch, field):
    _, _, original, args = evaluation
    chain = read_entries(original)
    del chain[0][field]
    write_chain(original, chain)
    expect_failure(monkeypatch, args, r"original run: .*line 1 is not a chain entry")
    assert not no_loss


def test_no_fork_entry(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["kind"] = "progress"

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, r'fork run: chain must have exactly one kind "fork" entry, found 0')
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
def test_no_base_entry(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    rewrite_chain(run, lambda chain: chain.__setitem__(slice(None), [e for e in chain if e["kind"] != "base"]))
    expect_failure(monkeypatch, args, f'{label} run: chain must have exactly one kind "base" entry, found 0')
    assert not no_loss


def test_fork_missing_from_entry(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["fork"].pop("from_entry")

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "fork run: fork entry 1 is missing fork.from_entry")
    assert not no_loss


@pytest.mark.parametrize("value,message", [("0", "must be an integer"), (99, "out of range"), (-1, "out of range")])
def test_fork_invalid_from_entry(evaluation, no_loss, monkeypatch, value, message):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["fork"]["from_entry"] = value

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, f"fork run: .*{message}")
    assert not no_loss


def test_fork_control_missing_exclude(evaluation, no_loss, monkeypatch):
    _, fork, _, args = evaluation

    def mutate(chain):
        next(e for e in chain if e["kind"] == "fork")["control"].pop("exclude")

    rewrite_chain(fork, mutate)
    expect_failure(monkeypatch, args, "fork run: fork entry 1 control is missing exclude")
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
def test_entry_0_missing_data(evaluation, no_loss, monkeypatch, label):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    rewrite_chain(run, lambda chain: chain[0].pop("data"))
    expect_failure(monkeypatch, args, f"{label} run: chain entry 0 is missing its data mapping")
    assert not no_loss


@pytest.mark.parametrize("label", ["original", "fork"])
@pytest.mark.parametrize("mutate", [lambda chain: chain[0].pop("recipe"),
                                    lambda chain: chain[0].__setitem__("recipe", None)],
                         ids=["missing", "none"])
def test_entry_0_missing_or_invalid_recipe(evaluation, no_loss, monkeypatch, label, mutate):
    _, fork, original, args = evaluation
    run = original if label == "original" else fork
    rewrite_chain(run, mutate)
    expect_failure(monkeypatch, args, f"{label} run: chain entry 0 is missing its recipe digest")
    assert not no_loss


@pytest.mark.parametrize("phase", ["wikipedia", "conversation"])
def test_missing_stream_file(evaluation, no_loss, monkeypatch, phase):
    prep, _, _, args = evaluation
    (prep / phase / "stream.json").unlink()
    expect_failure(monkeypatch, args, r"original run: .*stream.json not found")
    assert not no_loss


@pytest.mark.parametrize("name", loo.WIKIPEDIA_FILES)
def test_changed_wikipedia_file_is_rejected(evaluation, no_loss, monkeypatch, name):
    prep, _, _, args = evaluation
    path = prep / "wikipedia" / name
    path.write_bytes(path.read_bytes() + b"\0")
    expect_failure(monkeypatch, args, f"prepared data: wikipedia/{name} differs from the sha256")
    assert not no_loss


@pytest.mark.parametrize("name", loo.WIKIPEDIA_FILES)
def test_wikipedia_file_missing_from_stream_table(evaluation, no_loss, monkeypatch, name):
    prep, fork, original, args = evaluation
    stream = prep / "wikipedia/stream.json"
    table = json.loads(stream.read_text())
    table["files"] = [f for f in table["files"] if f["path"] != name]
    stream.write_text(json.dumps(table))
    digest = hashlib.sha256(stream.read_bytes()).hexdigest()
    for run in (original, fork):
        rewrite_chain(run, lambda chain: chain[0]["data"].__setitem__("wikipedia", digest))
    expect_failure(monkeypatch, args, f"prepared data: wikipedia/stream.json does not list {name}")
    assert not no_loss


def test_output_states_the_provenance_scope(evaluation, monkeypatch, capsys):
    _, _, _, args = evaluation
    monkeypatch.setattr(sys, "argv", args + ["--controls", "1"])
    loo.main()
    provenance = json.loads(capsys.readouterr().out)["provenance"]
    assert "wikipedia/documents.jsonl, tokens.u16, mask.u8 against wikipedia/stream.json" in provenance["checked"]
    assert "tokenizer/tokenizer.json against tokenizer_sha256 in both stream.json files" in provenance["checked"]
    assert not any("tokenizer" in item for item in provenance["not_checked"])


def test_changed_tokenizer_fails_before_any_loss(evaluation, no_loss, monkeypatch):
    prep, _, _, args = evaluation
    Tokenizer(WordLevel({"[UNK]": 0, "b": 1}, unk_token="[UNK]")).save(str(prep / "tokenizer/tokenizer.json"))
    expect_failure(monkeypatch, args, "differs from tokenizer_sha256")
    assert not no_loss


@pytest.mark.parametrize("extra, question", [([], "What is 3I/ATLAS?"),
                                             (["--chat-prompt", "Who wrote Hamlet?"], "Who wrote Hamlet?")])
def test_conversation_models_are_asked_the_chat_prompt(evaluation, monkeypatch, capsys, extra, question):
    _, fork, original, args = evaluation
    states = {}
    for seed, (label, run) in enumerate((("original", original), ("fork", fork)), start=1):
        torch.manual_seed(seed)
        states[label] = loo.ovl.TinyGPT(**loo.ovl.RECIPE["model"]).state_dict()
        torch.save(states[label], run / "conversation-model.pt")
        digest = loo.ovl.model_digest(states[label])
        rewrite_chain(run, lambda chain, digest=digest: chain.append(
            {"kind": "final", "control": {**chain[-1]["control"], "phase": "conversation"},
             "state": "e" * 64, "model": digest, "time": 0}))
    assert not torch.equal(*(s["transformer.wte.weight"] for s in states.values()))
    asked = []

    def observe_complete(model, tokenizer, prompt, chat, tokens=40):
        weights, key = model.state_dict(), "transformer.wte.weight"
        label = next(name for name, state in states.items() if torch.equal(weights[key], state[key]))
        asked.append((label, prompt, chat))
        return f"{label} answer"

    monkeypatch.setattr(loo, "complete", observe_complete)
    monkeypatch.setattr(sys, "argv", args + ["--controls", "1"] + extra)
    loo.main()
    result = json.loads(capsys.readouterr().out)
    assert asked == [("original", question, True), ("fork", question, True)]
    assert result["original_conversation"] == {"completions": {"chat": "original answer"}}
    assert result["fork_conversation"] == {"completions": {"chat": "fork answer"}}


def test_weight_distance_counts_the_tied_embedding_once(evaluation, monkeypatch, capsys):
    _, fork, original, args = evaluation
    recipe = {**loo.ovl.RECIPE, "context": 64,
              "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                        "max_seq_len": 64, "dropout": 0, "attn_impl": "manual"}}
    monkeypatch.setattr(loo.ovl, "RECIPE", recipe)
    torch.manual_seed(0)
    model = loo.ovl.TinyGPT(**recipe["model"])
    model.lm_head.weight = model.transformer["wte"].weight  # tied, as in training
    torch.save(model.state_dict(), original / "base-model.pt")
    with torch.no_grad():
        model.transformer["wte"].weight.add_(0.01)  # the fork differs only in the embedding
    torch.save(model.state_dict(), fork / "base-model.pt")
    for run in (original, fork):  # record the new weights in each base entry, as training would
        digest = loo.ovl.model_digest(torch.load(run / "base-model.pt", weights_only=True))
        rewrite_chain(run, lambda chain, digest=digest: chain[-1].__setitem__("model", digest))
    ob = torch.load(original / "base-model.pt", weights_only=True)
    once = [k for k in ob if k != "lm_head.weight"]
    expected = 0.01 * ob["transformer.wte.weight"].numel() ** 0.5 / sum(float(ob[k].norm() ** 2) for k in once) ** 0.5
    monkeypatch.setattr(sys, "argv", args + ["--controls", "1"])
    loo.main()
    assert json.loads(capsys.readouterr().out)["base_weight_relative_distance"] == round(expected, 6)
