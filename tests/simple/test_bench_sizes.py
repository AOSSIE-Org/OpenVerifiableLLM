"""CPU benchmark timing and training-trajectory checks."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import bench_sizes  # noqa: E402
import ovl  # noqa: E402


@pytest.mark.parametrize("batches", [70, 30, 5])
def test_times_on_cpu_and_stops_cleanly_on_a_short_stream(tmp_path, monkeypatch, capsys, batches):
    n = batches * ovl.RECIPE["batch_size"] * ovl.RECIPE["context"]
    (tmp_path / "wikipedia").mkdir()
    np.full(n, 5, dtype="<u2").tofile(tmp_path / "wikipedia" / "tokens.u16")
    np.ones(n, dtype=np.uint8).tofile(tmp_path / "wikipedia" / "mask.u8")
    doc = {"tokens": n, "offset": 0, "target_start": 0, "targets": n}
    (tmp_path / "wikipedia" / "documents.jsonl").write_text(json.dumps(doc) + "\n")
    monkeypatch.setattr(ovl, "DEV", "cpu")
    monkeypatch.setattr(ovl, "RECIPE", {**ovl.RECIPE, "model": dict(ovl.RECIPE["model"])})
    monkeypatch.setattr(ovl, "step", lambda model, opt, b, ctl: (None, ctl["cursor"] + 1, 0))
    monkeypatch.setattr(bench_sizes, "SIZES", [(64, 1)])
    monkeypatch.setattr(sys, "argv", ["bench_sizes.py", "--data", str(tmp_path), "--seconds", "0"])
    if batches > 30:
        bench_sizes.main()
        assert json.loads(capsys.readouterr().out)["embed_dim"] == 64
    else:
        with pytest.raises(SystemExit, match=f"ended after {batches} updates"):
            bench_sizes.main()


@pytest.mark.parametrize("loader", ["fast", "reference"])
@pytest.mark.parametrize("benchmark", ["cmd_bench", "bench_sizes"])
def test_benchmark_updates_match_training(tmp_path, monkeypatch, capsys, loader, benchmark):
    monkeypatch.setenv("OVL_LOADER", loader)
    monkeypatch.setenv("OVL_THREADS", "1")
    monkeypatch.setattr(ovl, "RECIPE", {**ovl.RECIPE, "batch_size": 2, "context": 8,
        "boundary_every": 1, "conversation_epochs": 0,
        "model": {"vocab_size": 32, "embed_dim": 64, "num_heads": 1, "num_layers": 1,
                  "max_seq_len": 8, "dropout": 0, "attn_impl": "manual"}})
    updates, targets_per_update = 51, 16
    directory = tmp_path / "wikipedia"
    directory.mkdir()
    n = (updates + 1) * targets_per_update  # leave an unused batch to test the timing stop
    (np.arange(n) % 26 + 6).astype("<u2").tofile(directory / "tokens.u16")
    np.ones(n, dtype="u1").tofile(directory / "mask.u8")
    doc = {"identity": ["wikipedia", "1"], "tokens": n, "offset": 0, "target_start": 0, "targets": n}
    (directory / "documents.jsonl").write_text(json.dumps(doc) + "\n")
    (directory / "stream.json").write_text(json.dumps({"targets": n}))
    real_step, seen = ovl.step, []

    def record_step(model, opt, batch, ctl):
        control = {k: ctl[k] for k in ("phase", "global_step", "phase_step", "cursor")}
        loss, cursor, batch_hash = real_step(model, opt, batch, ctl)
        optimizer = [(f"opt.{i}.{k}", v) for i, p in enumerate(model.parameters())
                     for k, v in sorted(opt.state[p].items())]
        tensors = [(f"model.{k}", v) for k, v in model.state_dict().items()] + optimizer
        assert torch.isfinite(loss)
        assert all(bool(torch.isfinite(v).all()) for _, v in tensors)
        seen.append(({"control": control, "cursor": cursor, "lr": opt.param_groups[0]["lr"],
                      "loss": loss.item(), "batch_hash": batch_hash,
                      "target_ids": batch["target_ids"][batch["mask"]].tolist(),
                      "model": ovl.model_digest(model.state_dict()), "optimizer": ovl._digest(optimizer),
                      "state": ovl.state_digest(model, opt),
                      "optimizer_steps": [int(opt.state[p]["step"].item()) for p in model.parameters()]},
                     {k: v.detach().clone() for k, v in tensors}))
        return loss, cursor, batch_hash

    monkeypatch.setattr(ovl, "step", record_step)
    sizes = [(64, 1)] if benchmark == "cmd_bench" else [(64, 1), (64, 2)]
    expected = []
    for dim, layers in sizes:
        ovl.RECIPE["model"].update(embed_dim=dim, num_layers=layers, num_heads=dim // 64)
        model, opt = ovl.fresh()
        ctl = ovl.run_phases(tmp_path, model, opt,
                             lambda kind, ctl, opt: ovl.STOP if ctl["global_step"] == updates else None)
        assert ctl["global_step"] == ctl["phase_step"] == updates
        assert ctl["cursor"] == updates * targets_per_update
        expected.extend(seen)
        seen = []

    # Only the timing clock is synthetic; all model and optimizer arithmetic is real.
    clock = itertools.count(100.0)
    monkeypatch.setattr(ovl.time, "time", lambda: next(clock))
    warmup = 50 if benchmark == "cmd_bench" else 30
    seconds = updates - warmup
    if benchmark == "cmd_bench":
        ovl.cmd_bench(argparse.Namespace(data=str(tmp_path), seconds=seconds))
        reports = [json.loads(capsys.readouterr().out)]
        assert reports[0]["updates_timed"] == updates - warmup
        keys = set(ovl.environment()) | {"ms_per_update", "updates_timed", "loss", "projected_train_hours",
                                         "segments", "minutes_per_segment"}
    else:
        monkeypatch.setattr(bench_sizes, "SIZES", sizes)
        monkeypatch.setattr(sys, "argv", ["bench_sizes.py", "--data", str(tmp_path),
                                         "--seconds", str(seconds), "--price", "0"])
        bench_sizes.main()
        reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [row["layers"] for row in reports] == [1, 2]
        assert all(row["train_plus_full_check_usd"] == 0 for row in reports)
        keys = {"embed_dim", "layers", "params_m", "ms_per_update", "train_hours", "train_plus_full_check_usd",
                "checkpoint_gb", "all_checkpoints_gb", "peak_mem_gb"}
    assert all(set(row) == keys for row in reports)
    assert len(seen) == len(expected) == updates * len(sizes)
    for i, ((actual, tensors), (want, wanted_tensors)) in enumerate(zip(seen, expected, strict=True)):
        update = i % updates
        assert actual["control"]["global_step"] == actual["control"]["phase_step"] == update
        assert actual["optimizer_steps"] == [update + 1] * len(actual["optimizer_steps"])
        assert actual["cursor"] == (update + 1) * targets_per_update
        assert actual == want, f"{benchmark} update {update + 1}"
        assert tensors.keys() == wanted_tensors.keys()
        for name in tensors:
            assert torch.equal(tensors[name], wanted_tensors[name]), f"update {update + 1}: {name}"
