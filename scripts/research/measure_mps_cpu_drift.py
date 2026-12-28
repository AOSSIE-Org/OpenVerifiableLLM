"""Measure numerical drift between Apple Silicon (MPS) and CPU on OpenVerifiableLLM 23M architecture.

Addresses Roadmap Open Research Question 1:
'Checking across GPU architectures. Bits currently match only on the training architecture.'

Usage:
  OVL_DEVICE=cpu python scripts/research/measure_mps_cpu_drift.py
"""
import math
import sys
import platform
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import ovl
from model import TinyGPT


def _bits_equal(a_cpu, b_cpu):
    """Compare dtype, shape, and raw tensor bytes (including -0.0 vs 0.0)."""
    return (
        a_cpu.dtype == b_cpu.dtype
        and a_cpu.shape == b_cpu.shape
        and torch.equal(a_cpu.view(torch.uint8), b_cpu.view(torch.uint8))
    )


def compare_tensors(a, b):
    """Return (max_abs_diff, bit_exact) between two tensors on CPU."""
    a_cpu = a.detach().cpu().contiguous()
    b_cpu = b.detach().cpu().contiguous()
    max_abs = (a_cpu - b_cpu).abs().max().item()
    return max_abs, _bits_equal(a_cpu, b_cpu)


def compare_parameters(cpu_model, mps_model):
    """Single-pass parameter comparison returning (max_abs, max_rel_l2, bit_exact)."""
    max_abs = 0.0
    max_rel = 0.0
    all_bit_exact = True
    for p1, p2 in zip(cpu_model.parameters(), mps_model.parameters(), strict=True):
        p1_cpu = p1.detach().cpu().contiguous()
        p2_cpu = p2.detach().cpu().contiguous()
        if all_bit_exact and not _bits_equal(p1_cpu, p2_cpu):
            all_bit_exact = False
        diff = p1_cpu - p2_cpu
        d_abs = diff.abs().max().item()
        if math.isnan(d_abs) or d_abs > max_abs:
            max_abs = d_abs
        denom = p1_cpu.norm().item()
        if math.isnan(denom) or denom > 0.0:
            d_rel = diff.norm().item() / denom
            if math.isnan(d_rel) or d_rel > max_rel:
                max_rel = d_rel
    return max_abs, max_rel, all_bit_exact


def check_optimizer_configs(cpu_opt, mps_opt):
    """Verify both optimizers share identical settings even under python -O."""
    opt_keys = ("lr", "weight_decay", "betas", "eps", "foreach", "fused")
    cpu_cfg = {k: cpu_opt.defaults[k] for k in opt_keys}
    mps_cfg = {k: mps_opt.defaults[k] for k in opt_keys}
    if cpu_cfg != mps_cfg:
        raise RuntimeError(f"Optimizer mismatch: {cpu_cfg} vs {mps_cfg}")
    return cpu_cfg


def summarize_trace(probes):
    """Format trace probe results and identify the first differing probe.

    Each entry in `probes` is `(name, max_abs_diff, bit_exact)`.
    """
    first = None
    lines = []
    for name, diff, bit_exact in probes:
        if bit_exact and diff == 0.0:
            label = "(bit-exact)"
        elif diff == 0.0:
            label = "(max_abs=0, bits differ)"
            if first is None:
                first = name
                label += " <-- FIRST DIFFERENCE"
        elif first is None:
            first = name
            label = "<-- FIRST DIFFERENCE"
        else:
            label = "(differs)"
        lines.append(f"{name + ' max diff:':<21} {diff:.10e} {label}")
    if first is None:
        lines.append("First differing probe: None (no divergence observed)")
    else:
        lines.append(f"First differing probe: {first}")
    return lines, first


def main():
    print("=" * 60)
    print("OpenVerifiableLLM: MPS vs CPU Numerical Drift Trace (23M Architecture)")
    print("=" * 60)
    print(f"Platform:       {platform.platform()}")
    print(f"Machine:        {platform.machine()}")
    print(f"Python:         {platform.python_version()}")
    print(f"PyTorch:        {torch.__version__}")
    print(f"MPS Available:  {torch.backends.mps.is_available()}")
    print("-" * 60)

    if not torch.backends.mps.is_available():
        sys.exit("Error: Apple Silicon MPS backend is not available on this machine.")

    # 1. Initialize identical seeded models via canonical ovl.fresh()
    ovl.configure(1234)
    cpu_model, cpu_opt = ovl.fresh()
    cpu_model = cpu_model.to("cpu")

    mps_model, _ = ovl.fresh()
    mps_model.load_state_dict(cpu_model.state_dict())
    mps_model = mps_model.to("mps")
    mps_model.lm_head.weight = mps_model.transformer["wte"].weight
    mps_opt = ovl.optimizer(mps_model)

    cpu_cfg = check_optimizer_configs(cpu_opt, mps_opt)
    print(f"Optimizer cfg:  {cpu_cfg}")

    # Verify bit-identical initialization
    init_diff, _, init_bit_exact = compare_parameters(cpu_model, mps_model)
    if not init_bit_exact or init_diff != 0.0:
        sys.exit(
            f"Error: initial state mismatch at step 0 "
            f"(max_abs={init_diff:.10e}, bit_exact={init_bit_exact})."
        )
    print(f"Init state diff: {init_diff:.10e} (bit-exact match at step 0)\n")

    # 2. Step 1 Forward pass primitive trace
    B, T = 4, 128
    torch.manual_seed(42)
    inputs = torch.randint(0, 32000, (B, T), dtype=torch.long)
    targets = torch.randint(0, 32000, (B, T), dtype=torch.long)

    x_cpu = inputs.to("cpu")
    x_mps = inputs.to("mps")

    # Embedding checks
    wte_cpu = cpu_model.transformer["wte"](x_cpu)
    wte_mps = mps_model.transformer["wte"](x_mps)

    pos = torch.arange(0, T, dtype=torch.long)
    wpe_cpu = cpu_model.transformer["wpe"](pos)
    wpe_mps = mps_model.transformer["wpe"](pos.to("mps"))

    h_cpu = wte_cpu + wpe_cpu
    h_mps = wte_mps + wpe_mps

    # Layer 0 LayerNorm check
    ln1_cpu = cpu_model.transformer["h"][0].ln_1(h_cpu)
    ln1_mps = mps_model.transformer["h"][0].ln_1(h_mps)

    probes = [
        ("wte", *compare_tensors(wte_cpu, wte_mps)),
        ("wpe", *compare_tensors(wpe_cpu, wpe_mps)),
        ("Embed sum", *compare_tensors(h_cpu, h_mps)),
        ("Layer 0 ln_1", *compare_tensors(ln1_cpu, ln1_mps)),
    ]
    trace_lines, _ = summarize_trace(probes)
    for line in trace_lines:
        print(line)

    # Output logits and Step 1 loss
    logits_cpu = cpu_model(x_cpu)
    logits_mps_dev = mps_model(x_mps)
    diff_logits, logits_bit_exact = compare_tensors(logits_cpu, logits_mps_dev)
    logits_label = "(bit-exact)" if logits_bit_exact and diff_logits == 0.0 else "(differs)"
    print(f"Logits max diff:     {diff_logits:.10e} {logits_label}")

    l1_cpu = F.cross_entropy(logits_cpu.flatten(0, 1), targets.flatten())
    l1_mps = F.cross_entropy(logits_mps_dev.flatten(0, 1), targets.to("mps").flatten())
    expected_uniform = torch.log(torch.tensor(32000.0)).item()
    print(f"Step 1 Loss (CPU):   {l1_cpu.item():.7f} (Uniform prior ln(32000) ~ {expected_uniform:.4f})")
    print(f"Step 1 Loss (MPS):   {l1_mps.item():.7f}")
    print(f"Step 1 Loss diff:    {abs(l1_cpu.item() - l1_mps.item()):.10e}")

    # Backward pass & Step 1 optimizer update
    l1_cpu.backward()
    l1_mps.backward()
    cpu_opt.step()
    mps_opt.step()
    cpu_opt.zero_grad()
    mps_opt.zero_grad()

    # 3. Compounding drift across steps 2 to 5
    print("\n--- Compounding Drift Across Steps 2 to 5 ---")
    for step in range(2, 6):
        x = torch.randint(0, 32000, (B, T), dtype=torch.long)
        y = torch.randint(0, 32000, (B, T), dtype=torch.long)
        l_c = F.cross_entropy(cpu_model(x).flatten(0, 1), y.flatten())
        l_m = F.cross_entropy(mps_model(x.to("mps")).flatten(0, 1), y.to("mps").flatten())
        l_c.backward()
        l_m.backward()
        cpu_opt.step()
        mps_opt.step()
        cpu_opt.zero_grad()
        mps_opt.zero_grad()

        w_diff, w_rel, w_exact = compare_parameters(cpu_model, mps_model)
        print(
            f"Step {step} | Loss diff: {abs(l_c.item() - l_m.item()):.8e} | "
            f"Weight max_abs: {w_diff:.8e} | Weight rel_L2: {w_rel:.8e} | bit_exact: {w_exact}"
        )


if __name__ == "__main__":
    main()
