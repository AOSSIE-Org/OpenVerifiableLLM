"""Regression tests for ovl.py chat --temperature finite validation."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("bad_temp", ["nan", "inf", "-inf", "-0.5"])
def test_chat_rejects_nonfinite_or_negative_temperature(tmp_path, bad_temp):
    env = {**os.environ, "OVL_DEVICE": "cpu", "OVL_TIMESTAMP": "0"}
    res = subprocess.run(
        [sys.executable, str(ROOT / "simple" / "ovl.py"), "chat",
         "--run", str(tmp_path), "--tokenizer", str(tmp_path / "tok.json"),
         f"--temperature={bad_temp}", "hello"],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert res.returncode != 0
    assert "--temperature must be non-negative and finite" in res.stderr
    assert "Traceback" not in res.stderr


def test_chat_accepts_positive_finite_temperature(tmp_path, monkeypatch, capsys):
    import argparse
    import torch
    from tokenizers import Tokenizer, models

    monkeypatch.setenv("OVL_DEVICE", "cpu")
    monkeypatch.setenv("OVL_TIMESTAMP", "0")
    sys.path.insert(0, str(ROOT / "simple"))
    import ovl  # noqa: E402

    tiny = {**ovl.RECIPE, "context": 8,
            "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                      "max_seq_len": 8, "dropout": 0, "attn_impl": "manual"}}
    monkeypatch.setattr(ovl, "RECIPE", tiny)
    monkeypatch.setattr(ovl, "DEV", "cpu")
    tok_path = tmp_path / "tok.json"
    Tokenizer(models.BPE()).save(str(tok_path))
    model = ovl.TinyGPT(**tiny["model"])
    torch.save(model.state_dict(), tmp_path / "conversation-model.pt")

    ovl.cmd_chat(argparse.Namespace(
        run=str(tmp_path), tokenizer=str(tok_path), prompt="hello",
        model="conversation", tokens=2, temperature=0.8, seed=0,
    ))
    capsys.readouterr()
