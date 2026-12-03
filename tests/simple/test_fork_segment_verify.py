"""Regression tests for verify_segment() fork exclusion validation."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import ovl  # noqa: E402
ovl.DEV = "cpu"


def _make_fork_chain(tmp_path, exclude_obj, phase="wikipedia"):
    model, opt = ovl.fresh()
    sd = model.state_dict()
    opt_sd = opt.state_dict()
    m_dig = ovl.model_digest(sd)
    s_dig = ovl.state_digest(model, opt)

    ctl0 = {**ovl.initial_control(), "phase": phase, "cursor": 100}
    e0 = {
        "index": 0,
        "kind": "initial",
        "control": ctl0,
        "state": s_dig,
        "model": m_dig,
        "previous": None,
    }
    h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()

    ctl1 = {**ctl0, "exclude": exclude_obj}
    e1 = {
        "index": 1,
        "kind": "fork",
        "control": ctl1,
        "state": s_dig,
        "model": m_dig,
        "previous": h0,
    }
    torch.save({"control": ctl0, "model": sd, "opt": opt_sd}, tmp_path / "ckpt-00000.pt")
    torch.save({"control": ctl1, "model": sd, "opt": opt_sd}, tmp_path / "ckpt-00001.pt")
    return [e0, e1]


def test_verify_segment_fork_accepts_valid_exclusion(tmp_path):
    chain = _make_fork_chain(tmp_path, {"wikipedia": [[150, 25]]})
    assert ovl.verify_segment(None, tmp_path, chain, 0) is True


@pytest.mark.parametrize("bad_exclude", [
    {},
    {"wikipedia": []},
    {"wikipedia": None},
    {"wikipedia": "bad"},
    {"conversation": [[150, 25]]},
    {"wikipedia": [[150, 25]], "conversation": [[0, 10]]},
    {"wikipedia": [[150]]},
    {"wikipedia": [[True, 25]]},
    {"wikipedia": [[150, 0]]},
    {"wikipedia": [[150, -5]]},
    {"wikipedia": [[150, True]]},
    {"wikipedia": [[50, 25]]},
])
def test_verify_segment_fork_rejects_invalid_exclusion(tmp_path, bad_exclude):
    chain = _make_fork_chain(tmp_path, bad_exclude)
    assert ovl.verify_segment(None, tmp_path, chain, 0) is False


@pytest.mark.parametrize("bad_phase", ["conversation", "", None])
def test_verify_segment_fork_rejects_non_wikipedia_phase(tmp_path, bad_phase):
    chain = _make_fork_chain(tmp_path, {bad_phase: [[150, 25]]}, phase=bad_phase)
    assert ovl.verify_segment(None, tmp_path, chain, 0) is False


def _setup_fork_source(tmp_path):
    src, data = tmp_path / "src", tmp_path / "data"
    src.mkdir()
    (data / "wikipedia").mkdir(parents=True)
    e0, _ = _make_fork_chain(src, {"wikipedia": [[150, 25]]})
    (src / "chain.jsonl").write_text(json.dumps(e0) + "\n", encoding="utf-8")
    (src / "recipe.json").write_text("{}", encoding="utf-8")
    docs = [
        {"identity": ["h0", "zero", "r0"], "offset": 0, "tokens": 1, "target_start": 100, "targets": 0},
        {"identity": ["h1", "real", "r1"], "offset": 1, "tokens": 10, "target_start": 100, "targets": 9},
    ]
    (data / "wikipedia" / "documents.jsonl").write_text(
        "\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8"
    )
    return src, data


def test_cmd_fork_omits_zero_target_page_and_verifies(tmp_path):
    src, data = _setup_fork_source(tmp_path)
    out = tmp_path / "fork"
    ovl.cmd_fork(SimpleNamespace(run=str(src), data=str(data), out=str(out), at=0, exclude_page=["zero", "real"]))
    chain = ovl.read_chain(out)
    assert chain[1]["control"]["exclude"] == {"wikipedia": [[100, 9]]}
    assert ovl.verify_segment(None, out, chain, 0) is True


def test_cmd_fork_rejects_all_zero_target_pages(tmp_path):
    src, data = _setup_fork_source(tmp_path)
    out = tmp_path / "fork"
    with pytest.raises(SystemExit, match="zero"):
        ovl.cmd_fork(SimpleNamespace(run=str(src), data=str(data), out=str(out), at=0, exclude_page=["zero"]))
    assert not out.exists()
