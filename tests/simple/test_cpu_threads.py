import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))

import ovl


def test_cpu_threads_clamps_env_and_handles_zero_period(monkeypatch):
    monkeypatch.setenv("OVL_THREADS", "0")
    assert ovl.cpu_threads() == 1

    monkeypatch.setenv("OVL_THREADS", "-3")
    assert ovl.cpu_threads() == 1

    monkeypatch.delenv("OVL_THREADS", raising=False)
    monkeypatch.setattr(ovl.Path, "read_text", lambda self: "100000 0")
    assert 1 <= ovl.cpu_threads() <= 4