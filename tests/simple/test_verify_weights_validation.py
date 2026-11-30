"""Regression tests for ovl.py verify --weights state-dict validation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

ROOT = Path(__file__).resolve().parents[2]


def _make_run(tmp_path):
    e0 = {"index": 0, "kind": "initial", "state": "0" * 64, "model": "0" * 64, "previous": None}
    h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
    e1 = {"index": 1, "kind": "final", "state": "1" * 64, "model": "1" * 64, "previous": h0}
    (tmp_path / "chain.jsonl").write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n", encoding="utf-8")


def test_verify_weights_rejects_checkpoint_dict_cleanly(tmp_path):
    _make_run(tmp_path)
    ckpt = tmp_path / "ckpt-00001.pt"
    torch.save({"control": {"phase": "wikipedia"}, "model": {"w": torch.zeros(2)}, "opt": {}}, ckpt)

    env = {**os.environ, "OVL_DEVICE": "cpu", "OVL_TIMESTAMP": "0"}
    res = subprocess.run(
        [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify",
         "--run", str(tmp_path), "--no-anchor", "--weights", str(ckpt)],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert res.returncode != 0
    assert "is not a model state dict" in res.stderr
    assert "Traceback" not in res.stderr


def test_verify_weights_rejects_empty_dict_cleanly(tmp_path):
    _make_run(tmp_path)
    empty = tmp_path / "empty.pt"
    torch.save({}, empty)

    env = {**os.environ, "OVL_DEVICE": "cpu", "OVL_TIMESTAMP": "0"}
    res = subprocess.run(
        [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify",
         "--run", str(tmp_path), "--no-anchor", "--weights", str(empty)],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert res.returncode != 0
    assert "is not a model state dict" in res.stderr
    assert "Traceback" not in res.stderr


def test_verify_weights_accepts_valid_state_dict_and_rejects_tampered(tmp_path):
    """Valid state dict matching released final entry passes; tampered fails closed."""
    sys.path.insert(0, str(ROOT / "simple"))
    import ovl  # noqa: E402
    ovl.DEV = "cpu"

    sd = {"w": torch.ones(2, 2)}
    digest = ovl.model_digest(sd)
    e0 = {"index": 0, "kind": "initial", "state": "0" * 64, "model": "0" * 64, "previous": None}
    h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
    e1 = {"index": 1, "kind": "final", "state": "1" * 64, "model": digest, "previous": h0}
    (tmp_path / "chain.jsonl").write_text(
        json.dumps(e0) + "\n" + json.dumps(e1) + "\n", encoding="utf-8"
    )

    weights = tmp_path / "weights.pt"
    torch.save(sd, weights)

    env = {**os.environ, "OVL_DEVICE": "cpu", "OVL_TIMESTAMP": "0"}
    res = subprocess.run(
        [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify",
         "--run", str(tmp_path), "--no-anchor", "--weights", str(weights)],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert "MATCH" in res.stdout

    # Tampered state dict must fail closed
    tampered = tmp_path / "tampered.pt"
    torch.save({"w": torch.zeros(2, 2)}, tampered)
    res_bad = subprocess.run(
        [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify",
         "--run", str(tmp_path), "--no-anchor", "--weights", str(tampered)],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert res_bad.returncode != 0
    assert "NOT in the chain" in res_bad.stdout


def test_verify_weights_rejects_non_dict_and_corrupt_files_cleanly(tmp_path):
    _make_run(tmp_path)
    list_pt = tmp_path / "list.pt"
    torch.save([1, 2, 3], list_pt)
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not valid torch bytes")
    env = {**os.environ, "OVL_DEVICE": "cpu", "OVL_TIMESTAMP": "0"}
    for bad, needle in ((list_pt, "is not a model state dict"), (corrupt, "is not a valid weights file")):
        res = subprocess.run(
            [sys.executable, str(ROOT / "simple" / "ovl.py"), "verify",
             "--run", str(tmp_path), "--no-anchor", "--weights", str(bad)],
            capture_output=True, text=True, env=env, timeout=30,
        )
        assert res.returncode != 0
        assert needle in res.stderr
        assert "Traceback" not in res.stderr
