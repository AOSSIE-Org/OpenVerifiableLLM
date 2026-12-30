"""CPU checks that one bad checkpoint fails its own segment and does not end the whole verify (#588)."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import torch

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
spec = importlib.util.spec_from_file_location("ovl_bad_checkpoint_tested", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovl)
SEGMENTS = 5


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One tiny real run, trained once; each test damages its own copy."""
    root = tmp_path_factory.mktemp("trained")
    recipe = {**ovl.RECIPE, "context": 4, "batch_size": 1, "boundary_every": 1, "conversation_epochs": 1,
              "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                        "max_seq_len": 4, "dropout": 0, "attn_impl": "manual"}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("OVL_THREADS", "1")
        patch.setattr(ovl, "RECIPE", recipe)
        for phase, pages in (("wikipedia", ["1", "2", "3"]), ("conversation", ["4"])):
            directory = root / "prep" / phase
            directory.mkdir(parents=True)
            np.full(4 * len(pages), 6, dtype="<u2").tofile(directory / "tokens.u16")
            np.ones(4 * len(pages), dtype="u1").tofile(directory / "mask.u8")
            docs = [{"identity": [phase, page], "offset": 4 * i, "tokens": 4,
                     "target_start": 4 * i, "targets": 4} for i, page in enumerate(pages)]
            (directory / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
            (directory / "stream.json").write_text(json.dumps({"targets": 4 * len(pages), "files": []}))
        ovl.cmd_train(argparse.Namespace(data=str(root / "prep"), out=str(root / "run")))
        assert len(ovl.read_chain(root / "run")) == SEGMENTS + 1
        yield root


@pytest.fixture
def run(trained, tmp_path):
    return Path(shutil.copytree(trained / "run", tmp_path / "run"))


def verify(trained, run, **chosen):
    options = {"segment": None, "all": False, **chosen}
    ovl.cmd_verify(argparse.Namespace(data=str(trained / "prep"), run=str(run), weights=None, random=None,
                                      anchor=None, no_anchor=True, no_timestamps=True, **options))


def last_report(run):
    return json.loads((run / "local-verifications.jsonl").read_text(encoding="utf-8").splitlines()[-1])


def alter(path):
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["model"]["transformer.wte.weight"][0, 0] += 1
    torch.save(checkpoint, path)


def truncate(path):
    path.write_bytes(path.read_bytes()[:500])


DAMAGE = [pytest.param(alter, "checkpoint 3 weights differ from the chain", id="altered"),
          pytest.param(Path.unlink, "could not be loaded", id="missing"),
          pytest.param(truncate, "could not be loaded", id="truncated")]


def test_honest_run_passes_every_segment(trained, run, capsys):
    verify(trained, run, all=True)
    report = last_report(run)
    assert report["result"] == "PASS"
    assert [c for c in report["checks"] if "segment" in c] == [
        {"segment": [k, k + 1], "match": True} for k in range(SEGMENTS)]
    assert "verify PASS: 6 checks; 5 of 5 segments" in capsys.readouterr().out


@pytest.mark.parametrize(("damage", "reason"), DAMAGE)
def test_bad_checkpoint_fails_only_its_segment(trained, run, capsys, damage, reason):
    damage(run / "ckpt-00003.pt")
    with pytest.raises(SystemExit) as stopped:
        verify(trained, run, all=True)
    assert stopped.value.code == 1
    report = last_report(run)
    assert report["result"] == "FAIL"
    checks = {c["segment"][0]: c for c in report["checks"] if "segment" in c}
    assert {k: c["match"] for k, c in checks.items()} == {0: True, 1: True, 2: True, 3: False, 4: True}
    assert reason in checks[3]["error"]
    assert not any("error" in checks[k] for k in (0, 1, 2, 4))
    out = capsys.readouterr().out
    assert "segment 3->4: FAIL (" in out
    # A segment that could not be replayed is a failed check, not a recomputed segment.
    assert "verify FAIL: 6 checks; 4 of 5 segments" in out


def test_only_bad_segment_requested_still_writes_a_fail_report(trained, run, capsys):
    alter(run / "ckpt-00003.pt")
    with pytest.raises(SystemExit) as stopped:
        verify(trained, run, segment=[3])
    assert stopped.value.code == 1
    assert last_report(run)["result"] == "FAIL"
    assert "verify FAIL: 2 checks; 0 of 5 segments" in capsys.readouterr().out


@pytest.mark.parametrize("error", [torch.OutOfMemoryError, MemoryError])
def test_out_of_memory_is_not_recorded_as_a_bad_checkpoint(trained, run, monkeypatch, error):
    def no_memory(*args, **kwargs):
        raise error("out of memory")

    monkeypatch.setattr(ovl.torch, "load", no_memory)
    with pytest.raises(SystemExit, match="out of memory") as stopped:
        verify(trained, run, all=True)
    assert not isinstance(stopped.value, ovl.CheckpointError)
    assert not (run / "local-verifications.jsonl").exists()


@pytest.mark.parametrize(("damage", "reason"), DAMAGE)
def test_train_still_refuses_to_resume_from_a_bad_checkpoint(trained, run, damage, reason):
    chain = (run / "chain.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (run / "chain.jsonl").write_text("".join(chain[:4]), encoding="utf-8")  # stopped after boundary 3
    before = (run / "chain.jsonl").read_bytes()
    damage(run / "ckpt-00003.pt")
    with pytest.raises(SystemExit, match=reason):
        ovl.cmd_train(argparse.Namespace(data=str(trained / "prep"), out=str(run)))
    assert (run / "chain.jsonl").read_bytes() == before
