"""Cross-platform hardware reproducibility probe and hardware-map.jsonl validator.

Recomputes a segment from a published or local OpenVerifiableLLM run on the local
device (CPU, CUDA, or MPS), reports MATCH or MISMATCH alongside environment metadata,
and emits structured records compatible with hardware-map.jsonl.

Usage:
    python simple/hwmap.py --data PREP --run RUN [--segment 32] [--out hardware-map.jsonl]
    python simple/hwmap.py --check hardware-map.jsonl
"""

import argparse
import contextlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ovl  # noqa: E402


def resolve_device(requested="auto"):
    """Select and validate target PyTorch device."""
    choice = requested
    if choice == "auto":
        env_dev = os.environ.get("OVL_DEVICE")
        if env_dev and env_dev != "auto":
            choice = env_dev
        elif torch.cuda.is_available():
            choice = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            choice = "mps"
        else:
            choice = "cpu"

    if choice == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA device requested, but torch.cuda.is_available() is False")
    if choice == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        sys.exit("MPS device requested, but torch.backends.mps.is_available() is False")
    if choice not in ("cpu", "cuda", "mps"):
        sys.exit(f"Unsupported device '{choice}'; expected auto, cpu, cuda, or mps")
    return choice


def detect_driver(device):
    """Query GPU driver version on CUDA hosts, returning 'none' otherwise."""
    if device != "cuda":
        return "none"
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                val = line.strip()
                if val:
                    return val
    except (OSError, subprocess.SubprocessError):
        pass
    return "none"


def detect_hardware():
    """Detect accelerator hardware on the host independent of the selected device."""
    arch = platform.machine() or "unknown"
    if torch.cuda.is_available():
        return torch.cuda.get_device_name()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return f"Apple Silicon MPS ({arch})"
    return f"{arch} CPU"


def hardware_info(device):
    """Collect hardware, driver, and PyTorch stack metadata for the active device."""
    arch = platform.machine() or "unknown"
    if device == "cuda":
        hw_name = torch.cuda.get_device_name()
    elif device == "mps":
        hw_name = f"Apple Silicon MPS ({arch})"
    else:
        hw_name = f"{arch} CPU"

    return {
        "device": device,
        "hardware": hw_name,
        "detected_hardware": detect_hardware(),
        "driver": detect_driver(device),
        "software": f"torch {torch.__version__}",
        "platform": f"{platform.system()} {arch}",
    }


def compute_weight_diff(model, ref_ckpt_path):
    """Compute max absolute and relative L2 weight drift against a reference checkpoint."""
    ck = torch.load(ref_ckpt_path, map_location="cpu", weights_only=True)
    ref_sd = ck.get("model") if isinstance(ck, dict) and "model" in ck else ck
    if not isinstance(ref_sd, dict):
        return None

    cand_sd = model.state_dict()
    max_abs = 0.0
    sq_diff = 0.0
    sq_ref = 0.0
    compared = 0

    for name, ref_t in ref_sd.items():
        if name not in cand_sd or not torch.is_tensor(ref_t):
            continue
        r = ref_t.detach().float().cpu()
        c = cand_sd[name].detach().float().cpu()
        if r.shape != c.shape:
            continue
        diff = c - r
        max_abs = max(max_abs, float(diff.abs().max().item()))
        sq_diff += float((diff * diff).sum().item())
        sq_ref += float((r * r).sum().item())
        compared += 1

    if compared == 0:
        return None
    rel_l2 = (sq_diff ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return {
        "max_abs_diff": max_abs if math.isfinite(max_abs) else None,
        "rel_l2_diff": rel_l2 if math.isfinite(rel_l2) else None,
    }


def run_probe(data_dir, run_dir, segment=None, device="auto", note=None):
    """Replay one segment on the target device and return a hardware-map record."""
    run_path = Path(run_dir)
    chain = ovl.read_chain(run_path)
    if len(chain) < 2:
        sys.exit(f"Chain in {run_path} has {len(chain)} entry; at least 2 required to probe")

    k = (32 if len(chain) > 33 else 0) if segment is None else segment
    if not (0 <= k < len(chain) - 1):
        sys.exit(f"Segment {k} out of range 0..{len(chain) - 2}")

    ovl.check_recipe_and_data(chain, data_dir)

    target_device = resolve_device(device)
    old_device = ovl.DEV
    ovl.DEV = target_device
    info = hardware_info(target_device)

    want = chain[k + 1]
    t0 = time.monotonic()
    try:
        match, actual_state, actual_model, model = ovl.replay_segment(data_dir, run_path, chain, k)
    finally:
        ovl.DEV = old_device

    elapsed = time.monotonic() - t0
    default_note = "exact bit match" if match else "numerical or state divergence"

    record = {
        "segment": k,
        "result": "MATCH" if match else "MISMATCH",
        "hardware": info["hardware"],
        "detected_hardware": info["detected_hardware"],
        "driver": info["driver"],
        "software": info["software"],
        "note": note if note is not None else default_note,
        "device": info["device"],
        "platform": info["platform"],
        "elapsed_s": round(elapsed, 3),
        "expected_state": want["state"],
        "actual_state": actual_state,
        "expected_model": want["model"],
        "actual_model": actual_model,
    }

    if not match and want["kind"] != "fork":
        end_ckpt = run_path / f"ckpt-{k + 1:05d}.pt"
        if end_ckpt.is_file():
            try:
                drift = compute_weight_diff(model, end_ckpt)
            except Exception as exc:
                record["weight_diff_error"] = f"{type(exc).__name__}: {exc}"
            else:
                if drift is not None:
                    record["weight_diff"] = drift

    return record


def validate_hardware_map(path, segment_count=37):
    """Validate hardware-map.jsonl rows against the evidence schema."""
    map_path = Path(path)
    if not map_path.is_file():
        sys.exit(f"Hardware map file not found: {map_path}")

    rows = []
    for line_no, raw in enumerate(
        map_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            sys.exit(f"{map_path}:{line_no}: invalid JSON ({err.msg})")

        if not isinstance(row, dict):
            sys.exit(f"{map_path}:{line_no}: row must be a JSON object")

        seg = row.get("segment")
        valid_index = type(seg) is int and 0 <= seg < segment_count
        if not valid_index and seg != f"all {segment_count}":
            sys.exit(f"{map_path}:{line_no}: invalid segment '{seg}' for {segment_count} segments")
        if not isinstance(row.get("note"), str):
            sys.exit(f"{map_path}:{line_no}: note must be a string")

        result = row.get("result")
        if result not in ("MATCH", "MISMATCH"):
            sys.exit(f"{map_path}:{line_no}: invalid result '{result}'")

        for key in ("hardware", "driver", "software"):
            val = row.get(key)
            if not isinstance(val, str) or not val.strip():
                sys.exit(f"{map_path}:{line_no}: missing or empty '{key}'")

        device = row.get("device")
        if device is not None:
            if device not in ("cpu", "cuda", "mps"):
                sys.exit(f"{map_path}:{line_no}: invalid device '{device}'")
            if device == "cpu":
                if row["driver"] != "none":
                    sys.exit(f"{map_path}:{line_no}: cpu device cannot report GPU driver '{row['driver']}'")
                hw_lower = row["hardware"].lower()
                if any(tok in hw_lower for tok in ("nvidia", "geforce", "rtx", "gtx", "tesla", "quadro", "cuda", "mps", "apple silicon")):
                    sys.exit(f"{map_path}:{line_no}: cpu device cannot report accelerator hardware '{row['hardware']}'")

        detected_hw = row.get("detected_hardware")
        if detected_hw is not None and (not isinstance(detected_hw, str) or not detected_hw.strip()):
            sys.exit(f"{map_path}:{line_no}: invalid 'detected_hardware'")

        rows.append(row)

    if not rows:
        sys.exit(f"{map_path}: contains no hardware probe entries")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Run a cross-platform hardware reproducibility probe or validate hardware-map.jsonl"
    )
    p.add_argument("--data", help="Prepared data directory")
    p.add_argument("--run", help="Run directory containing chain.jsonl and checkpoints")
    p.add_argument("--segment", type=int, help="Segment index k to probe (default: 32 if available, else 0)")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Target PyTorch device (default: auto)",
    )
    p.add_argument("--note", help="Optional note to include in the probe record")
    p.add_argument("--out", help="Append probe JSON record as one line to this JSONL file")
    p.add_argument("--json", action="store_true", help="Print compact single-line JSON output")
    p.add_argument("--strict", action="store_true", help="Exit 1 when the probe reports MISMATCH")
    p.add_argument("--check", help="Validate a hardware map for the 37-segment release or the supplied --run")
    a = p.parse_args(argv)

    if a.check:
        rows = (validate_hardware_map(a.check, len(ovl.read_chain(a.run)) - 1)
                if a.run else validate_hardware_map(a.check))
        print(f"hardware-map PASS: {len(rows)} probe entry(ies) validated in {a.check}")
        return

    if not a.data or not a.run:
        sys.exit("--data PREP and --run RUN are required when running a probe (or pass --check FILE)")

    ctx = contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()
    with ctx:
        record = run_probe(
            a.data,
            a.run,
            segment=a.segment,
            device=a.device,
            note=a.note,
        )

    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    if a.json:
        print(json.dumps(record, sort_keys=True, allow_nan=False))
    else:
        print(
            f"probe: segment {record['segment']}->{record['segment'] + 1} "
            f"{record['result']} | device {record['device']} | {record['hardware']} | "
            f"driver {record['driver']} | {record['software']} | {record['elapsed_s']}s"
        )
        print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False))

    if a.strict and record["result"] != "MATCH":
        sys.exit(1)


if __name__ == "__main__":
    main()
