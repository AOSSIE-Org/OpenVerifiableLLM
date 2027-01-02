"""bench_sizes.py on CPU, and on a stream too short to time (#379)."""
import itertools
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
    clock = itertools.count(100.0, 2.0)
    monkeypatch.setattr(bench_sizes.time, "time", lambda: next(clock))
    monkeypatch.setattr(sys, "argv", ["bench_sizes.py", "--data", str(tmp_path), "--seconds", "1", "--price", "0"])
    if batches > 30:
        bench_sizes.main()
        row = json.loads(capsys.readouterr().out)
        assert row["embed_dim"] == 64
        assert row["train_plus_full_check_usd"] == 0.0
    else:
        with pytest.raises(SystemExit, match=f"ended after {batches} updates"):
            bench_sizes.main()


@pytest.mark.parametrize(
    "cli_args,msg",
    [
        (["--seconds", "0"], "--seconds must be positive"),
        (["--seconds", "-5"], "--seconds must be positive"),
        (["--price", "-1"], "--price must be a finite, non-negative number"),
        (["--price", "nan"], "--price must be a finite, non-negative number"),
        (["--price", "inf"], "--price must be a finite, non-negative number"),
        (["--price=-inf"], "--price must be a finite, non-negative number"),
    ],
)
def test_rejects_invalid_seconds_and_price_before_loading(tmp_path, monkeypatch, capsys, cli_args, msg):
    def fail(*args, **kwargs):
        raise AssertionError("should not load model or read stream")

    monkeypatch.setattr(ovl, "fresh", fail)
    monkeypatch.setattr(ovl, "prefetch", fail)
    monkeypatch.setattr(sys, "argv", ["bench_sizes.py", "--data", str(tmp_path), *cli_args])
    with pytest.raises(SystemExit) as exc:
        bench_sizes.main()
    assert exc.value.code == 2
    assert msg in capsys.readouterr().err
