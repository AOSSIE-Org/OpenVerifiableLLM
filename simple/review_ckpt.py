"""Decoded-content review of training checkpoints before publication.

For every ckpt-XXXXX.pt in RUN: exact sha256, zip member names, restricted load
(weights_only=True), exact structure (control/model/opt), every string in the decoded
object against an allowlist of field names, and the binding to chain.jsonl (control and
state digest equal the committed entry). Fails closed on any .pt or leftover .pt.tmp /
ckpt.tmp file that no chain entry covers, and on leftover recipe.json.tmp. Prints one JSON
line per file; exit 1 on any finding, or when there was nothing to review.
    OVL_DEVICE=cpu python simple/review_ckpt.py RUN
"""
import hashlib
import io
import json
import math
import pickletools
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ovl  # noqa: E402
import torch

HEX64 = re.compile(r"^[0-9a-f]{64}$")
CONTROL = {"phase": str, "epoch": int, "global_step": int, "phase_step": int, "cursor": int, "pos": list, "batches": str}
ADAM_STATE = {"step", "exp_avg", "exp_avg_sq"}
ADAM_GROUP = {"lr", "betas", "eps", "weight_decay", "amsgrad", "foreach", "maximize", "capturable",
              "differentiable", "fused", "params", "decoupled_weight_decay"}
GLOBALS = {"collections OrderedDict", "torch FloatStorage", "torch._utils _rebuild_tensor_v2"}
MODULES = set()
allowed_fields = set()
MEMBER = re.compile(r"^[A-Za-z0-9_.\-]+/(data\.pkl|data/\d+|version|byteorder|\.data/serialization_id|\.format_version|\.storage_alignment)$")


def strings(obj, out):
    if isinstance(obj, str):
        out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            strings(k, out)
            strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            strings(v, out)
    return out

def inspect_zip(data):
    """Validate ZIP structure from the exact checkpoint byte snapshot."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()

        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member names")

        prefixes = {n.split("/", 1)[0] for n in names}
        if len(prefixes) != 1:
            raise ValueError("ZIP must contain exactly one prefix")

        bad_members = [n for n in names if not MEMBER.fullmatch(n)]
        if bad_members:
            raise ValueError(f"Unexpected ZIP members: {bad_members[:5]}")

        pkl_names = [n for n in names if n.endswith("/data.pkl")]
        if len(pkl_names) != 1:
            raise ValueError("ZIP must contain exactly one data.pkl")

        pkl = z.read(pkl_names[0])

    return names, prefixes, pkl
def inspect_pickle(pkl, raw_ok, allowed):
    """Reject unsupported globals and raw byte payloads."""
    byte_opcodes = {
        "BINBYTES",
        "SHORT_BINBYTES",
        "BINBYTES8",
        "BYTEARRAY8",
    }

    for op, arg, _ in pickletools.genops(pkl):

        if op.name in byte_opcodes:
            raise ValueError(
                f"Raw bytes/bytearray opcode: {op.name}"
            )

        if op.name == "STACK_GLOBAL":
            raise ValueError("Unsupported STACK_GLOBAL opcode")

        if op.name == "GLOBAL" and arg not in GLOBALS:
            raise ValueError(f"Unauthorized pickle global: {arg}")

        if isinstance(arg, (str, bytes, bytearray)):
            if isinstance(arg, (bytes, bytearray)):
                raise ValueError("Raw bytes/bytearray pickle argument")

            if op.name != "GLOBAL" and arg not in raw_ok \
                    and arg not in allowed \
                    and not HEX64.fullmatch(arg) \
                    and not arg.isdigit():
                raise ValueError(
                    f"Unexpected raw pickle string: {arg[:40]!r}"
                )

def review(path, entry, model_keys):
    problems = []
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    names, prefixes, pkl = inspect_zip(data)
    ck = torch.load(
        io.BytesIO(data),
        map_location="cpu",
        weights_only=True,
   )

    if not isinstance(ck, dict):
        problems.append("checkpoint must be a dictionary")
        return {
            "file": path.name,
            "sha256": sha,
            "bytes": len(data),
            "result": "FAIL",
            "problems": problems,
        }

    if set(ck) != {"control", "model", "opt"}:
        problems.append(f"top-level keys {sorted(map(repr, ck))}")

    # Validate control before accessing its fields.
    ctl = ck.get("control")
    control_ok = isinstance(ctl, dict)

    if not control_ok:
        problems.append("control must be a dictionary")
        ctl = {}

    excl = ctl.get("exclude")
    if excl is not None:
        excl_ok = (
            isinstance(excl, dict)
            and set(excl) <= {"wikipedia", "conversation"}
            and all(
                isinstance(rs, list)
                and all(
                    isinstance(r, list)
                    and len(r) == 2
                    and all(type(v) is int for v in r)
                    for r in rs
                )
                for rs in excl.values()
            )
        )
        if not excl_ok:
            problems.append("exclude field")
            control_ok = False

    control_fields_ok = (
        set(ctl) - {"exclude"} == set(CONTROL)
        and all(is_valid_type(ctl[k], t) for k, t in CONTROL.items())
    )

    if not control_fields_ok:
        problems.append("control fields")
        control_ok = False
    elif (
        ctl["phase"] not in ("wikipedia", "conversation")
        or not HEX64.fullmatch(ctl["batches"])
        or len(ctl["pos"]) != 2
        or not all(type(v) is int for v in ctl["pos"])
    ):
        problems.append("control values")
        control_ok = False

    # Validate model state without assuming it is a dictionary.
    model = ck.get("model")
    model_ok = (
        isinstance(model, dict)
        and set(model) == set(model_keys)
        and all(torch.is_tensor(v) for v in model.values())
    )

    if not model_ok:
        problems.append("model state names/types")
        model = {}

    opt = ck.get("opt")
    opt_ok = isinstance(opt, dict) and set(opt) == {"state", "param_groups"}
    optimizer_state_count = 0

    if not opt_ok:
        problems.append("optimizer keys")
        opt = {}
    else:
        state = opt["state"]
        groups = opt["param_groups"]

        if not isinstance(state, dict):
            problems.append("optimizer state must be a dictionary")
            opt_ok = False

        if not isinstance(groups, list) or len(groups) != 1:
            problems.append("optimizer must contain exactly one parameter group")
            opt_ok = False

        if opt_ok:
            try:
                validation_model, expected_optimizer = ovl.fresh()
                parameters = list(validation_model.parameters())
                expected_group = expected_optimizer.state_dict()["param_groups"][0]
                group = groups[0]

                expected_ids = list(range(len(parameters)))

                if (
                    not isinstance(group, dict)
                    or set(group) != ADAM_GROUP
                ):
                    problems.append("optimizer group keys")
                    opt_ok = False

                else:
                    if (
                        not isinstance(group["params"], list)
                        or any(type(pid) is not int for pid in group["params"])
                        or group["params"] != expected_ids
                    ):
                        problems.append("optimizer parameter IDs")
                        opt_ok = False

                    lr = group["lr"]
                    if (
                        isinstance(lr, bool)
                        or not isinstance(lr, (int, float))
                        or not math.isfinite(lr)
                        or lr <= 0
                    ):
                        problems.append("optimizer learning rate")
                        opt_ok = False

                    for key, expected in expected_group.items():
                        if key in ("lr", "params"):
                            continue

                        actual = group[key]
                        if type(actual) is not type(expected) or actual != expected:
                            problems.append(f"optimizer configuration: {key}")
                            opt_ok = False

                if opt_ok:
                    valid_ids = set(expected_ids)

                    for pid, entry_state in state.items():
                        if type(pid) is not int or pid not in valid_ids:
                            problems.append("unknown optimizer parameter ID")
                            opt_ok = False
                            break

                        if (
                            not isinstance(entry_state, dict)
                            or set(entry_state) != ADAM_STATE
                        ):
                            problems.append("optimizer state fields")
                            opt_ok = False
                            break

                        parameter = parameters[pid]
                        step = entry_state["step"]
                        exp_avg = entry_state["exp_avg"]
                        exp_avg_sq = entry_state["exp_avg_sq"]

                        if (
                            not torch.is_tensor(step)
                            or step.ndim != 0
                            or step.dtype != torch.float32
                            or not torch.isfinite(step).all().item()
                            or step.item() < 0
                        ):
                            problems.append("optimizer step tensor")
                            opt_ok = False
                            break

                        for name, tensor in (
                            ("exp_avg", exp_avg),
                            ("exp_avg_sq", exp_avg_sq),
                        ):
                            if (
                                not torch.is_tensor(tensor)
                                or tensor.shape != parameter.shape
                                or tensor.dtype != parameter.dtype
                                or not torch.isfinite(tensor).all().item()
                            ):
                                problems.append(f"optimizer {name} tensor")
                                opt_ok = False
                                break

                        if not opt_ok:
                            break

                        if torch.any(exp_avg_sq < 0).item():
                            problems.append("negative optimizer variance")
                            opt_ok = False
                            break

                        optimizer_state_count += len(entry_state)

            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                problems.append(
                    f"optimizer validation failed: {type(exc).__name__}: {exc}"
                )
                opt_ok = False

    raw_ok = set(model_keys) | MODULES | {"_metadata", "version", "storage", "cpu", "cuda:0"}
    try:
        inspect_pickle(pkl, raw_ok, allowed_fields)
    except ValueError as exc:
        problems.append(str(exc))
    allowed = allowed_fields | set(model_keys)
    found = strings(ck, set())
    extra = sorted(s for s in found if s not in allowed and not HEX64.match(s))
    if extra:
        problems.append(f"unexpected strings {extra[:5]}")
    # Bind the already-loaded checkpoint to the committed chain entry.
    if ctl != entry["control"]:
        problems.append("control differs from chain")
    elif control_ok and model_ok and opt_ok:
        try:
            m, _ = ovl.fresh()

            if ovl.model_digest(model) != entry["model"]:
                problems.append("model differs from chain")
            else:
                m.load_state_dict(model)
                m.lm_head.weight = m.transformer["wte"].weight

                if ovl.model_digest(m.state_dict()) != entry["model"]:
                    problems.append("loaded model differs from chain")
                else:
                    opt_obj = ovl.optimizer(m)
                    opt_obj.load_state_dict(opt)

                    if ovl.state_digest(m, opt_obj) != entry["state"]:
                        problems.append("optimizer/model state differs from chain")

        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            problems.append(f"chain binding failed: {type(exc).__name__}: {exc}")
    return {"file": path.name, "sha256": sha, "bytes": len(data), "zip_prefixes": sorted(prefixes),
            "zip_members": len(names), "tensors": len(model) + optimizer_state_count,
            "strings_outside_allowlist": extra, "chain_entry": entry["index"], "chain_kind": entry["kind"],
           "global_step": (
               ctl.get("global_step")
               if type(ctl.get("global_step")) is int
               else None
            ),
            "result": "PASS" if not problems else "FAIL",
            "problems": problems,
           }

def review_model(path, entry, model_keys):
    """base-model.pt / conversation-model.pt: a bare state_dict equal to the committed model."""
    problems = []
    data = path.read_bytes()
    names, prefixes, pkl = inspect_zip(data)
    sd = torch.load(
        io.BytesIO(data),
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(sd, dict):
        return {
            "file": path.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "result": "FAIL",
            "problems": ["model checkpoint must be a dictionary"],
        }
    state_ok = (
        all(isinstance(k, str) for k in sd)
        and sorted(sd) == sorted(model_keys)
        and all(torch.is_tensor(v) for v in sd.values())
    )
    if not state_ok:
        problems.append("state names/types")
    raw_ok = set(model_keys) | MODULES | {"_metadata", "version", "storage", "cpu", "cuda:0"}
    try:
        inspect_pickle(pkl, raw_ok, set())
    except ValueError as exc:
        problems.append(str(exc))
    if state_ok and ovl.model_digest(sd) != entry["model"]:
        problems.append("weights differ from the committed chain entry")
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
            "zip_prefixes": sorted({n.split("/", 1)[0] for n in names}), "zip_members": len(names),
            "tensors": len(sd), "chain_entry": entry["index"], "chain_kind": entry["kind"],
            "global_step": entry["control"]["global_step"], "strings_outside_allowlist": [],
            "result": "PASS" if not problems else "FAIL", "problems": problems}

def is_valid_type(value, expected_type):
    if expected_type is int:
        return type(value) is int

    return isinstance(value, expected_type)

def uncovered_problem(path, covered_names):
    """Return the failure reason for an uncovered checkpoint or leftover temp file in RUN, or None."""
    if not path.is_file() or path.name in covered_names:
        return None
    if path.suffix == ".pt" or path.name.endswith(".pt.tmp") or path.name == "ckpt.tmp":
        return "file not covered by any chain entry"
    if path.name == "recipe.json.tmp":
        return "leftover temporary file"
    return None


def main():
    run = Path(sys.argv[1])
    chain = ovl.read_chain(run)
    probe = ovl.TinyGPT(**ovl.RECIPE["model"])
    model_keys = list(probe.state_dict())
    MODULES.update(name for name, _ in probe.named_modules())
    allowed_fields.update(set(CONTROL) | ADAM_STATE | ADAM_GROUP | {"control", "model", "opt", "state", "param_groups",
                                                                   "wikipedia", "conversation", "exclude"})
    failed = False
    reviewed = 0
    covered_names = {f"ckpt-{e['index']:05d}.pt" for e in chain}
    if any(e["kind"] == "base" for e in chain):
        covered_names.add("base-model.pt")
    if any(e["kind"] == "final" for e in chain):
        covered_names.add("conversation-model.pt")
    for path in sorted(run.iterdir()):
        problem = uncovered_problem(path, covered_names)
        if problem is None:
            continue
        with path.open("rb") as fh:
            sha = hashlib.file_digest(fh, "sha256").hexdigest()
        r = {"file": path.name, "sha256": sha, "bytes": path.stat().st_size,
             "result": "FAIL", "problems": [problem]}
        reviewed += 1
        failed = True
        print(json.dumps(r, sort_keys=True), flush=True)
    for entry in chain:
        path = run / f"ckpt-{entry['index']:05d}.pt"
        if not path.exists():
            continue
        try:
            r = review(path, entry, model_keys)
        except Exception as exc:
            r = {
                "file": path.name,
                "result": "FAIL",
                "problems": [f"review error: {type(exc).__name__}: {exc}"],
            }
        reviewed += 1
        failed |= r["result"] != "PASS"
        print(json.dumps(r, sort_keys=True), flush=True)
    for name, kind in (("base-model.pt", "base"), ("conversation-model.pt", "final")):
        entry = next((e for e in chain if e["kind"] == kind), None)
        if entry and (run / name).exists():
            try:
                r = review_model(run / name, entry, model_keys)
            except Exception as exc:
                r = {
                    "file": name,
                    "result": "FAIL",
                    "problems": [f"review error: {type(exc).__name__}: {exc}"],
                }
            reviewed += 1
            failed |= r["result"] != "PASS"
            print(json.dumps(r, sort_keys=True), flush=True)
    if not reviewed:
        sys.exit(f"nothing to review in {run}: no ckpt-*.pt, base-model.pt or conversation-model.pt "
                 "matches an entry in chain.jsonl")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
