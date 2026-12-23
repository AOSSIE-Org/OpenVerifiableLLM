"""Small, offline runs for the verification CLI tests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

SIMPLE = Path(__file__).resolve().parents[2] / "simple"


def _link(entry):
    # Compute the expected format independently of the implementation under test.
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def setup_run(dest, *, anchored=False, model_digest="1" * 64):
    initial = {"index": 0, "kind": "initial", "state": "0" * 64, "model": "0" * 64, "previous": None}
    final = {"index": 1, "kind": "final", "state": "1" * 64, "model": model_digest}
    if anchored:
        initial["control"] = {"global_step": 0}
        final["control"] = {"global_step": 1}
    final["previous"] = _link(initial)
    (dest / "chain.jsonl").write_text(json.dumps(initial) + "\n" + json.dumps(final) + "\n")
    if anchored:
        anchor = {"chain_entries": 2, "chain_head_index": 1, "chain_head_sha256": _link(final)}
        (dest / "anchor.json").write_text(json.dumps(anchor))


def setup_run_with_weights(dest):
    import torch
    if str(SIMPLE) not in sys.path:
        sys.path.insert(0, str(SIMPLE))
    from ovl import model_digest

    weights = dest / "weights.pt"
    state = {"linear.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    torch.save(state, weights)
    setup_run(dest, model_digest=model_digest(state))
    return weights


def run_verify(run_dir, extra_args=(), *, anchored=False):
    flags = ["--anchor", str(run_dir / "anchor.json"), "--no-timestamps"] if anchored else ["--no-anchor"]
    cmd = [sys.executable, str(SIMPLE / "ovl.py"), "verify", "--run", str(run_dir), *flags, *extra_args]
    env = {**os.environ, "PYTHONPATH": str(SIMPLE), "OVL_DEVICE": "cpu"}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return res.returncode, res.stdout, res.stderr
