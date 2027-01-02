"""CPU train/fork/resume/replay checks with real tiny prepared streams."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
spec = importlib.util.spec_from_file_location("ovl_fork_completion_tested", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovl)


@pytest.fixture(params=["fast", "reference"])
def training(tmp_path, monkeypatch, request):
    monkeypatch.setenv("OVL_LOADER", request.param)
    monkeypatch.setenv("OVL_THREADS", "1")
    recipe = {**ovl.RECIPE, "context": 4, "batch_size": 1, "boundary_every": 1,
              "conversation_epochs": 1,
              "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                        "max_seq_len": 4, "dropout": 0, "attn_impl": "manual"}}
    monkeypatch.setattr(ovl, "RECIPE", recipe)
    prep, original = tmp_path / "prep", tmp_path / "original"
    for phase, pages in (("wikipedia", ["1", "2"]), ("conversation", ["3"])):
        directory = prep / phase
        directory.mkdir(parents=True)
        np.full(4 * len(pages), 6, dtype="<u2").tofile(directory / "tokens.u16")
        np.ones(4 * len(pages), dtype="u1").tofile(directory / "mask.u8")
        docs = [{"identity": [phase, page], "offset": 4 * i, "tokens": 4,
                 "target_start": 4 * i, "targets": 4} for i, page in enumerate(pages)]
        (directory / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        files = [{"path": name, "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
                 for name in ("tokens.u16", "mask.u8", "documents.jsonl")]
        (directory / "stream.json").write_text(json.dumps({"targets": 4 * len(pages), "files": files}))
    ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(original)))
    return prep, original, tmp_path / "fork"


def make_fork(training, at, pages):
    prep, original, fork = training
    ovl.cmd_fork(argparse.Namespace(run=str(original), data=str(prep), out=str(fork),
                                    at=at, exclude_page=pages))
    return prep, fork


@pytest.mark.parametrize(("at", "pages"), [(0, ["1", "2"]), (1, ["2"]), (0, ["2"])])
def test_fork_writes_one_base_model_and_replays(training, at, pages):
    prep, fork = make_fork(training, at, pages)
    fork_entry = ovl.read_chain(fork)[-1]
    ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(fork)))
    chain = ovl.read_chain(fork)
    bases = [e for e in chain if e["kind"] == "base"]
    assert len(bases) == 1
    base = bases[0]
    weights = torch.load(fork / "base-model.pt", weights_only=True)
    assert ovl.model_digest(weights) == base["model"]
    assert (fork / "conversation-model.pt").is_file()
    assert chain[-1]["kind"] == "final"
    if at == 1 or len(pages) == 2:  # completing exclusions must not perform an optimizer update
        assert base["control"] == fork_entry["control"]
        assert base["state"] == fork_entry["state"]
        assert base["model"] == fork_entry["model"]
    # Inherited checkpoints are deliberately not copied by fork; replay the new segments only.
    args = argparse.Namespace(run=str(fork), data=str(prep), weights=str(fork / "base-model.pt"),
                              segment=list(range(fork_entry["index"], len(chain) - 1)), random=0,
                              all=False, anchor=None, no_anchor=True, no_timestamps=True)
    ovl.cmd_verify(args)
    report = json.loads((fork / "local-verifications.jsonl").read_text().splitlines()[-1])
    assert report["result"] == "PASS"
    # The added boundary must retain the existing checkpoint integrity checks.
    checkpoint = fork / f"ckpt-{base['index']:05d}.pt"
    damaged = torch.load(checkpoint, weights_only=True)
    damaged["model"]["transformer.wte.weight"][0, 0] += 1
    torch.save(damaged, checkpoint)
    with pytest.raises(SystemExit, match="weights differ from the chain"):
        ovl.verify_segment(prep, fork, chain, base["index"])


@pytest.mark.parametrize(("at", "pages"), [(1, ["2"]), (0, ["2"])])
def test_resume_from_base_does_not_write_another_base(training, monkeypatch, at, pages):
    prep, fork = make_fork(training, at, pages)
    real_run = ovl.run_phases

    def stop_after_base(data, model, opt, on_boundary, *args, **kwargs):
        def boundary(kind, control, optimizer):
            on_boundary(kind, control, optimizer)
            return ovl.STOP if kind == "base" else None
        return real_run(data, model, opt, boundary, *args, **kwargs)

    with monkeypatch.context() as stopping:
        stopping.setattr(ovl, "run_phases", stop_after_base)
        ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(fork)))
    before = ovl.read_chain(fork)
    assert before[-1]["kind"] == "base"
    saved_weights = (fork / "base-model.pt").read_bytes()
    ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(fork)))
    after = ovl.read_chain(fork)
    assert after[:len(before)] == before
    assert sum(e["kind"] == "base" for e in after) == 1
    assert after[len(before)]["kind"] == "transition"
    assert after[-1]["kind"] == "final"
    assert (fork / "base-model.pt").read_bytes() == saved_weights


@pytest.mark.parametrize(("at", "pages"), [(0, ["1", "2"]), (1, ["2"])])
def test_legacy_fork_transition_still_replays(training, monkeypatch, at, pages):
    prep, fork = make_fork(training, at, pages)
    fork_index = ovl.read_chain(fork)[-1]["index"]
    real_run = ovl.run_phases

    def legacy_run(data, model, opt, on_boundary, start=None, start_kind=None):
        # Before the fix the loop had no starting-kind argument and emitted no empty base.
        return real_run(data, model, opt, on_boundary, start)

    with monkeypatch.context() as legacy:
        legacy.setattr(ovl, "run_phases", legacy_run)
        ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(fork)))
    chain = ovl.read_chain(fork)
    assert chain[fork_index + 1]["kind"] == "transition"
    assert not any(e["kind"] == "base" for e in chain)
    assert not (fork / "base-model.pt").exists()
    for k in range(fork_index, len(chain) - 1):
        assert ovl.verify_segment(prep, fork, chain, k)
    # Selecting the historical boundary must still compare its complete recorded result.
    for field in ("control", "state", "model"):
        damaged = copy.deepcopy(chain)
        transition = damaged[fork_index + 1]
        if field == "control":
            transition[field]["global_step"] += 1
        else:
            transition[field] = "0" * 64
        assert not ovl.verify_segment(prep, fork, damaged, fork_index)

def test_empty_suffix_fork_clears_optimizer_after_base(training, monkeypatch):
    prep, fork = make_fork(training, 1, ["2"])
    fork_entry = ovl.read_chain(fork)[-1]
    real_run = ovl.run_phases
    observed = {}

    def track_boundaries(data, model, opt, on_boundary, *args, **kwargs):
        observed["old_opt"] = opt
        assert len(opt.state) > 0

        def boundary(kind, ctl, current_opt):
            if kind == "base":
                assert current_opt is opt
                assert len(current_opt.state) > 0
                observed["base_state"] = ovl.state_digest(model, current_opt)
            elif kind == "transition":
                assert not opt.state
                assert not current_opt.state
                observed["transition"] = True
            return on_boundary(kind, ctl, current_opt)

        return real_run(data, model, opt, boundary, *args, **kwargs)

    monkeypatch.setattr(ovl, "run_phases", track_boundaries)
    ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(fork)))

    chain = ovl.read_chain(fork)
    base = next(e for e in chain if e["kind"] == "base")
    assert base["state"] == fork_entry["state"] == observed["base_state"]
    assert base["control"] == fork_entry["control"]
    assert base["model"] == fork_entry["model"]
    assert observed["transition"]
    assert not observed["old_opt"].state

    checkpoint = torch.load(
        fork / f"ckpt-{base['index']:05d}.pt", weights_only=True
    )
    assert checkpoint["opt"]["state"]
