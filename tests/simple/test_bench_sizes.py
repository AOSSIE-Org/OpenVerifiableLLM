"""bench_sizes.py on CPU, and on a stream too short to time (#379)."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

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


def test_indexed_cuda_device_uses_cuda_benchmark_operations(monkeypatch, capsys):
    class FakeParameter:
        def numel(self):
            return 100

    class FakeModel:
        def parameters(self):
            return [FakeParameter()]

    monkeypatch.setattr(ovl, "DEV", "cuda:0")
    monkeypatch.setattr(ovl, "RECIPE", {
        **ovl.RECIPE,
        "model": dict(ovl.RECIPE["model"]),
        "schedule": dict(ovl.RECIPE["schedule"]),
    })
    monkeypatch.setattr(bench_sizes, "SIZES", [(64, 1)])
    monkeypatch.setattr(ovl, "fresh", lambda: (FakeModel(), object()))
    monkeypatch.setattr(ovl, "initial_control", lambda: {"cursor": 0})
    monkeypatch.setattr(
        ovl, "step",
        lambda model, opt, batch, ctl: (None, ctl["cursor"] + 1, None),
    )
    monkeypatch.setattr(
        ovl, "prefetch",
        lambda *args: iter([(None, None) for _ in range(31)]),
    )
    monkeypatch.setattr(sys, "argv", [
        "bench_sizes.py", "--data", "unused", "--seconds", "0",
    ])

    sync_calls = []
    memory_calls = []
    reset_calls = []
    cache_calls = []

    monkeypatch.setattr(
        bench_sizes.torch.cuda, "synchronize",
        lambda device: sync_calls.append(device),
    )
    monkeypatch.setattr(
        bench_sizes.torch.cuda, "max_memory_allocated",
        lambda device: memory_calls.append(device) or 2_000_000_000,
    )
    monkeypatch.setattr(
        bench_sizes.torch.cuda, "empty_cache",
        lambda: cache_calls.append(True),
    )
    monkeypatch.setattr(
        bench_sizes.torch.cuda, "reset_peak_memory_stats",
        lambda device: reset_calls.append(device),
    )

    bench_sizes.main()

    report = json.loads(capsys.readouterr().out)

    assert sync_calls == ["cuda:0", "cuda:0"]
    assert memory_calls == ["cuda:0"]
    assert reset_calls == ["cuda:0"]
    assert cache_calls == [True]
    assert report["peak_mem_gb"] == 2.0
