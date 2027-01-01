"""bench_sizes.py on CPU, and on a stream too short to time (#379)."""
import json
import itertools
import os
from pathlib import Path
import sys
import weakref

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


@pytest.fixture
def sweep(monkeypatch):
    state = {"attempted": [], "refs": [], "cuda": [], "peak": 0}
    monkeypatch.setattr(ovl, "DEV", "cuda")
    monkeypatch.setattr(ovl, "RECIPE", {**ovl.RECIPE, "model": dict(ovl.RECIPE["model"])})
    monkeypatch.setattr(bench_sizes, "SIZES", [(64, 1), (128, 1), (192, 1)])

    def fresh():
        dim = ovl.RECIPE["model"]["embed_dim"]
        state["attempted"].append(dim)
        state["peak"] = max(state["peak"], dim / 64 * 1e9)
        model = torch.nn.Linear(1, 1, device="cpu")
        opt = torch.optim.AdamW(model.parameters())
        opt.state[model.weight]["exp_avg"] = torch.ones_like(model.weight)
        state["refs"].extend(weakref.ref(x) for x in (model, opt, opt.state[model.weight]["exp_avg"]))
        return model, opt

    def reset_peak():
        state["cuda"].append("reset")
        state["peak"] = 0

    monkeypatch.setattr(ovl, "fresh", fresh)
    monkeypatch.setattr(ovl, "prefetch", lambda *args: iter((i, None) for i in range(31)))
    monkeypatch.setattr(ovl, "step", lambda model, opt, batch, ctl: (None, ctl["cursor"] + 1, None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: state["cuda"].append("sync"))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: state["peak"])
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: state["cuda"].append("empty"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", reset_peak)
    clock = itertools.count(100.0)
    monkeypatch.setattr(bench_sizes.time, "time", lambda: next(clock))
    monkeypatch.setattr(sys, "argv", ["bench_sizes.py", "--data", "unused", "--seconds", "1"])
    return state


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_successful_sweep_preserves_reports(sweep, monkeypatch, capsys, device):
    monkeypatch.setattr(ovl, "DEV", device)
    bench_sizes.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sweep["attempted"] == [64, 128, 192] == [r["embed_dim"] for r in rows]
    keys = {"embed_dim", "layers", "params_m", "ms_per_update", "train_hours",
            "train_plus_full_check_usd", "checkpoint_gb", "all_checkpoints_gb", "peak_mem_gb"}
    assert all(set(row) == keys and row["ms_per_update"] == 2000.0 for row in rows)
    assert [r["peak_mem_gb"] for r in rows] == ([1.0, 2.0, 3.0] if device == "cuda" else [None] * 3)
    if device == "cpu":
        assert sweep["cuda"] == []


@pytest.mark.parametrize("update", [0, 30], ids=["warmup", "timed"])
def test_update_oom_records_error_and_releases_state(sweep, monkeypatch, capsys, update):
    fresh, step = ovl.fresh, ovl.step

    def checked_fresh():
        assert all(ref() is None for ref in sweep["refs"])
        return fresh()

    def failing_step(model, opt, batch, ctl):
        if ovl.RECIPE["model"]["embed_dim"] == 128 and batch == update:
            temporary = torch.ones(1)
            sweep["refs"].append(weakref.ref(temporary))
            raise torch.cuda.OutOfMemoryError("injected update OOM")
        return step(model, opt, batch, ctl)

    def empty_cache():
        # A retained traceback would keep the failed step's tensors alive here.
        assert all(ref() is None for ref in sweep["refs"])
        sweep["cuda"].append("empty")

    monkeypatch.setattr(ovl, "fresh", checked_fresh)
    monkeypatch.setattr(ovl, "step", failing_step)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    bench_sizes.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sweep["attempted"] == [64, 128, 192]
    assert rows[1] == {"embed_dim": 128, "layers": 1, "error": "injected update OOM"}
    assert [rows[i]["embed_dim"] for i in (0, 2)] == [64, 192]
    assert all("ms_per_update" in rows[i] for i in (0, 2))
    assert sweep["cuda"].count("empty") == sweep["cuda"].count("reset") == 3


@pytest.mark.parametrize("sync_at", [1, 2], ids=["warmup-sync", "final-sync"])
def test_synchronization_oom_continues_sweep(sweep, monkeypatch, capsys, sync_at):
    calls = 0

    def synchronize():
        nonlocal calls
        if ovl.RECIPE["model"]["embed_dim"] == 128:
            calls += 1
            if calls == sync_at:
                raise torch.cuda.OutOfMemoryError("injected synchronization OOM")

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    bench_sizes.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sweep["attempted"] == [64, 128, 192] == [r["embed_dim"] for r in rows]
    assert rows[1] == {"embed_dim": 128, "layers": 1, "error": "injected synchronization OOM"}


def test_initialization_failure_does_not_pollute_next_peak(sweep, monkeypatch, capsys):
    fresh = ovl.fresh

    def failing_fresh():
        model, opt = fresh()
        if ovl.RECIPE["model"]["embed_dim"] == 128:
            sweep["peak"] = 7e9
            raise torch.cuda.OutOfMemoryError("injected initialization OOM")
        assert all(ref() is None for ref in sweep["refs"][:-3])
        return model, opt

    monkeypatch.setattr(ovl, "fresh", failing_fresh)
    bench_sizes.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[1] == {"embed_dim": 128, "layers": 1, "error": "injected initialization OOM"}
    assert rows[2]["peak_mem_gb"] == 3.0
    assert sweep["cuda"].count("empty") == sweep["cuda"].count("reset") == 3


def test_unrelated_training_error_propagates(sweep, monkeypatch, capsys):
    step = ovl.step

    def failing_step(model, opt, batch, ctl):
        if ovl.RECIPE["model"]["embed_dim"] == 128:
            raise RuntimeError("unrelated training error")
        return step(model, opt, batch, ctl)

    monkeypatch.setattr(ovl, "step", failing_step)
    with pytest.raises(RuntimeError, match="unrelated training error"):
        bench_sizes.main()
    assert sweep["attempted"] == [64, 128]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 1 and rows[0]["embed_dim"] == 64
