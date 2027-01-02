"""CPU unit tests for scripts/research/measure_mps_cpu_drift.py helpers."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
import measure_mps_cpu_drift as drift  # noqa: E402


def test_summarize_trace_all_zero():
    probes = [
        ("wte", 0.0, True),
        ("wpe", 0.0, True),
        ("Embed sum", 0.0, True),
        ("Layer 0 ln_1", 0.0, True),
    ]
    lines, first = drift.summarize_trace(probes)
    assert first is None
    assert all("FIRST DIFFERENCE" not in line for line in lines)
    assert any("None (no divergence observed)" in line for line in lines)


def test_summarize_trace_earlier_embedding_difference():
    probes = [
        ("wte", 1e-6, False),
        ("wpe", 0.0, True),
        ("Embed sum", 1e-6, False),
        ("Layer 0 ln_1", 7e-7, False),
    ]
    lines, first = drift.summarize_trace(probes)
    assert first == "wte"
    assert "FIRST DIFFERENCE" in lines[0]
    assert "FIRST DIFFERENCE" not in lines[3]
    assert "bit-exact" not in lines[0]


def test_summarize_trace_first_difference_at_layernorm():
    probes = [
        ("wte", 0.0, True),
        ("wpe", 0.0, True),
        ("Embed sum", 0.0, True),
        ("Layer 0 ln_1", 7.15e-7, False),
    ]
    lines, first = drift.summarize_trace(probes)
    assert first == "Layer 0 ln_1"
    assert "bit-exact" in lines[0]
    assert "FIRST DIFFERENCE" in lines[3]
    assert "First differing probe: Layer 0 ln_1" in lines[-1]


def test_summarize_trace_detects_signed_zero_bit_difference():
    a = torch.tensor([0.0], dtype=torch.float32)
    b = torch.tensor([-0.0], dtype=torch.float32)
    max_abs, bit_exact = drift.compare_tensors(a, b)
    assert max_abs == 0.0
    assert bit_exact is False

    lines, first = drift.summarize_trace([("wte", max_abs, bit_exact)])
    assert first == "wte"
    assert "bits differ" in lines[0]
    assert "FIRST DIFFERENCE" in lines[0]


def test_check_optimizer_configs_returns_matching_cfg():
    base = {"lr": 6e-4, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "foreach": True, "fused": False}
    cfg = drift.check_optimizer_configs(SimpleNamespace(defaults=base), SimpleNamespace(defaults=dict(base)))
    assert cfg == base


def test_check_optimizer_configs_raises_on_mismatch():
    base = {"lr": 6e-4, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "foreach": True, "fused": False}
    other = {**base, "foreach": False}
    with pytest.raises(RuntimeError, match="Optimizer mismatch"):
        drift.check_optimizer_configs(SimpleNamespace(defaults=base), SimpleNamespace(defaults=other))


def test_compare_parameters_reports_mismatch_and_match():
    m1 = torch.nn.Linear(4, 2)
    m2 = torch.nn.Linear(4, 2)
    m2.load_state_dict(m1.state_dict())
    max_abs, max_rel, exact = drift.compare_parameters(m1, m2)
    assert max_abs == 0.0
    assert max_rel == 0.0
    assert exact is True

    with torch.no_grad():
        m2.weight[0, 0] += 1e-5
    max_abs, max_rel, exact = drift.compare_parameters(m1, m2)
    assert max_abs > 0.0
    assert max_rel > 0.0
    assert exact is False


def test_compare_parameters_propagates_nan():
    m1 = torch.nn.Linear(4, 2)
    m2 = torch.nn.Linear(4, 2)
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        m1.weight[0, 0] = float("nan")
    max_abs, max_rel, exact = drift.compare_parameters(m1, m2)
    assert math.isnan(max_abs)
    assert math.isnan(max_rel)
    assert exact is False
