"""Decoded-content review of training checkpoints before publication.

For every ckpt-XXXXX.pt in RUN: exact sha256, zip member names, restricted load
(weights_only=True), exact structure (control/model/opt), every string in the decoded
object against an allowlist of field names, and the binding to chain.jsonl (control and
state digest equal the committed entry). Prints one JSON line per file; exit 1 on any
finding, or when there was nothing to review.
    OVL_DEVICE=cpu python simple/review_ckpt.py RUN
"""
import hashlib
import json
import math
import pickletools
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ovl  # noqa: E402
import torch  # noqa: E402

HEX64 = re.compile(r"^[0-9a-f]{64}$")
CONTROL = {"phase": str, "epoch": int, "global_step": int, "phase_step": int, "cursor": int, "pos": list, "batches": str}
ADAM_STATE = {"step", "exp_avg", "exp_avg_sq"}
ADAM_GROUP = {"lr", "betas", "eps", "weight_decay", "amsgrad", "foreach", "maximize", "capturable",
              "differentiable", "fused", "params", "decoupled_weight_decay"}
ADAM_FLOATS = {"lr", "eps", "weight_decay"}
GLOBALS = {"collections OrderedDict", "torch FloatStorage", "torch._utils _rebuild_tensor_v2"}
MODULES = set()
allowed_fields = set()
MEMBER = re.compile(r"^[A-Za-z0-9_.\-]+/(data\.pkl|data/\d+|version|byteorder|\.data/serialization_id|\.format_version|\.storage_alignment)$")


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _valid_group(g):
    if not isinstance(g, dict) or not set(g) <= ADAM_GROUP:
        return False
    for k, v in g.items():
        if k == "params" and not (isinstance(v, list) and all(type(i) is int for i in v)):
            return False
        elif k == "betas" and not (isinstance(v, (list, tuple)) and len(v) == 2 and all(_is_num(x) for x in v)):
            return False
        elif k in ADAM_FLOATS and not _is_num(v):
            return False
        elif k not in ("params", "betas") and k not in ADAM_FLOATS and not (v is None or isinstance(v, bool)):
            return False
    return True


def strings(obj, out):
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, (bytes, bytearray)):
        out.add(f"<bytes:{len(obj)}>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            strings(k, out); strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            strings(v, out)
    return out


def _inspect_zip_and_pickle(path, raw_ok, extra_ok=frozenset()):
    problems = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            problems.append("duplicate zip members")
        bad_members = [n for n in names if not MEMBER.match(n)]
        if bad_members:
            problems.append(f"unexpected zip members {bad_members[:5]}")
        prefixes = sorted({n.split("/", 1)[0] for n in names})
        if len(prefixes) != 1:
            problems.append(f"expected 1 zip prefix, got {prefixes[:5]}")
        pkl_name = next((n for n in names if n.endswith("/data.pkl")), None)
        if pkl_name is None:
            return problems + ["missing data.pkl"], names, prefixes
        pkl = z.read(pkl_name)
    recent_strs = []
    for op, arg, _ in pickletools.genops(pkl):
        if op.name == "GLOBAL" and arg not in GLOBALS:
            problems.append(f"pickle global {arg}")
        elif op.name == "STACK_GLOBAL":
            g = " ".join(recent_strs[-2:]) if len(recent_strs) >= 2 else "?"
            if g not in GLOBALS:
                problems.append(f"pickle global {g}")
        elif isinstance(arg, (bytes, bytearray)):
            problems.append(f"raw pickle bytes ({len(arg)}B)")
            break
        elif isinstance(arg, str):
            recent_strs.append(arg)
            if op.name != "GLOBAL" and arg not in raw_ok and arg not in extra_ok and not HEX64.match(arg) and not arg.isdigit():
                problems.append(f"raw pickle string {arg[:40]!r}")
                break
    return problems, names, prefixes


def review(path, entry, model_keys):
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    raw_ok = set(model_keys) | MODULES | {"_metadata", "version", "storage", "cpu", "cuda:0"}
    try:
        problems, names, prefixes = _inspect_zip_and_pickle(path, raw_ok, allowed_fields)
    except zipfile.BadZipFile:
        return {"file": path.name, "sha256": sha, "bytes": len(data), "problems": ["not a zip file"], "result": "FAIL"}
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return {"file": path.name, "sha256": sha, "bytes": len(data), "zip_prefixes": prefixes, "zip_members": len(names),
                "chain_entry": entry["index"], "chain_kind": entry["kind"], "result": "FAIL", "problems": problems + [f"unreadable checkpoint: {exc}"]}
    if not isinstance(ck, dict) or set(ck) != {"control", "model", "opt"}:
        problems.append(f"top-level keys {sorted(ck) if isinstance(ck, dict) else type(ck).__name__}")
        return {"file": path.name, "sha256": sha, "bytes": len(data), "zip_prefixes": prefixes, "zip_members": len(names),
                "chain_entry": entry["index"], "chain_kind": entry["kind"], "result": "FAIL", "problems": problems}
    ctl = ck.get("control")
    excl = ctl.get("exclude") if isinstance(ctl, dict) else None  # recorded by a fork: {phase: [[target_start, count], ...]}
    if excl is not None and not (isinstance(excl, dict) and set(excl) <= {"wikipedia", "conversation"} and all(
            isinstance(r, list) and len(r) == 2 and all(type(v) is int for v in r) for rs in excl.values() for r in rs)):
        problems.append("exclude field")
    if not isinstance(ctl, dict) or set(ctl) - {"exclude"} != set(CONTROL) or any(type(ctl[k]) is not t for k, t in CONTROL.items()):
        problems.append("control fields")
    elif ctl["phase"] not in ("wikipedia", "conversation") or not HEX64.match(ctl["batches"]) \
            or len(ctl["pos"]) != 2 or not all(type(v) is int for v in ctl["pos"]):
        problems.append("control values")
    model = ck.get("model")
    if not isinstance(model, dict) or sorted(model) != sorted(model_keys) or not all(torch.is_tensor(v) for v in model.values()):
        problems.append("model state names/types")
    opt = ck.get("opt")
    if not isinstance(opt, dict) or set(opt) != {"state", "param_groups"} or not isinstance(opt["state"], dict) or not isinstance(opt["param_groups"], list):
        problems.append("optimizer keys")
    else:
        for s in opt["state"].values():
            if not isinstance(s, dict) or set(s) != ADAM_STATE or not all(torch.is_tensor(v) for v in s.values()):
                problems.append("optimizer state")
                break
        for g in opt["param_groups"]:
            if not _valid_group(g):
                bad = sorted(set(g) - ADAM_GROUP) if isinstance(g, dict) else type(g).__name__
                problems.append(f"optimizer group invalid ({bad})" if not isinstance(g, dict) or bad else "optimizer group values")
                break
    allowed = allowed_fields | set(model_keys)
    found = strings(ck, set())
    extra = sorted(s for s in found if s not in allowed and not HEX64.match(s))
    if extra:
        problems.append(f"unexpected strings {extra[:5]}")
    if ctl != entry["control"]:
        problems.append("control differs from chain")
    elif not problems:
        m, _ = ovl.fresh()
        opt_obj = ovl.load_checkpoint(path.parent, entry, m)  # exits on a state-digest mismatch
        del opt_obj
    return {"file": path.name, "sha256": sha, "bytes": len(data), "zip_prefixes": prefixes, "zip_members": len(names),
            "tensors": (len(model) if isinstance(model, dict) else 0) + (sum(len(s) for s in opt.get("state", {}).values() if isinstance(s, dict)) if isinstance(opt, dict) else 0),
            "strings_outside_allowlist": extra, "chain_entry": entry["index"], "chain_kind": entry["kind"],
            "global_step": ctl.get("global_step") if isinstance(ctl, dict) else None, "result": "PASS" if not problems else "FAIL", "problems": problems}


def review_model(path, entry, model_keys):
    """base-model.pt / conversation-model.pt: a bare state_dict equal to the committed model."""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    raw_ok = set(model_keys) | MODULES | {"_metadata", "version", "storage", "cpu", "cuda:0"}
    try:
        problems, names, prefixes = _inspect_zip_and_pickle(path, raw_ok)
    except zipfile.BadZipFile:
        return {"file": path.name, "sha256": sha, "bytes": len(data), "problems": ["not a zip file"], "result": "FAIL"}
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return {"file": path.name, "sha256": sha, "bytes": len(data), "zip_prefixes": prefixes, "zip_members": len(names),
                "chain_entry": entry["index"], "chain_kind": entry["kind"], "result": "FAIL", "problems": problems + [f"unreadable model: {exc}"]}
    if not isinstance(sd, dict) or sorted(sd) != sorted(model_keys) or not all(torch.is_tensor(v) for v in sd.values()):
        problems.append("state names/types")
    elif ovl.model_digest(sd) != entry["model"]:
        problems.append("weights differ from the committed chain entry")
    return {"file": path.name, "sha256": sha, "bytes": len(data), "zip_prefixes": prefixes, "zip_members": len(names),
            "tensors": len(sd) if isinstance(sd, dict) else 0, "chain_entry": entry["index"], "chain_kind": entry["kind"],
            "global_step": entry["control"]["global_step"], "strings_outside_allowlist": [],
            "result": "PASS" if not problems else "FAIL", "problems": problems}


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python simple/review_ckpt.py RUN")
    run = Path(sys.argv[1])
    chain = ovl.read_chain(run)
    probe = ovl.TinyGPT(**ovl.RECIPE["model"])
    model_keys = list(probe.state_dict())
    MODULES.update(name for name, _ in probe.named_modules())
    allowed_fields.update(set(CONTROL) | ADAM_STATE | ADAM_GROUP | {"control", "model", "opt", "state", "param_groups",
                                                                   "wikipedia", "conversation", "exclude"})
    failed, reviewed = False, 0
    for entry in chain:
        path = run / f"ckpt-{entry['index']:05d}.pt"
        if not path.exists():
            continue
        r = review(path, entry, model_keys)
        reviewed += 1; failed |= r["result"] != "PASS"
        print(json.dumps(r, sort_keys=True), flush=True)
    for name, kind in (("base-model.pt", "base"), ("conversation-model.pt", "final")):
        entry = next((e for e in chain if e["kind"] == kind), None)
        if entry and (run / name).exists():
            r = review_model(run / name, entry, model_keys)
            reviewed += 1; failed |= r["result"] != "PASS"
            print(json.dumps(r, sort_keys=True), flush=True)
    if not reviewed:
        sys.exit(f"nothing to review in {run}: no ckpt-*.pt, base-model.pt or conversation-model.pt matches an entry in chain.jsonl")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
