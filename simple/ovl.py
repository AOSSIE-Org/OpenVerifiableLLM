"""OpenVerifiableLLM: train a model so that anyone can recompute its training bit for bit.

How a run is built:
  start          a seeded random initialization; `verify --data` regenerates it
  one pass       every Wikipedia token is trained on exactly once, in a fixed order
  the record     chain.jsonl: at each boundary, a hash of the full model and optimizer state,
                 linked to the previous entry. Every boundary checkpoint is kept
  conversation   the same loop on the conversation data, with a fresh optimizer
  segments       the training between two boundaries. Each one can be recomputed on its own,
                 from its starting checkpoint, and compared with the record bit for bit

On any computer, no GPU needed:
  python simple/ovl.py verify --run RUN --weights RUN/conversation-model.pt   # release vs. record
  python simple/ovl.py chat   --run RUN --tokenizer PREP/tokenizer/tokenizer.json "What is Wikipedia?"

On an RTX 5090 (bit-exact results need the training GPU type):
  python simple/ovl.py train  --data PREP --out RUN
  python simple/ovl.py verify --data PREP --run RUN --random 2        # spot check
  python simple/ovl.py verify --data PREP --run RUN --segment 7 8     # chosen segments
  python simple/ovl.py verify --data PREP --run RUN --all             # full replay
  python simple/ovl.py bench  --data PREP --seconds 600

RUN is a run directory (chain.jsonl, anchor.json, models, checkpoints); PREP is the prepared data.

Each new chain entry is also timestamped by two RFC 3161 authorities while training runs
(simple/stamp.py; OVL_TIMESTAMP=0 turns it off), so the record shows when each boundary existed.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
from collections import Counter
import errno
try:
    import fcntl
except ImportError:
    fcntl = None  # Native Windows has no fcntl; concurrent train locking is not enforced there.
import hashlib
import json
import math
from pathlib import Path
import queue
import secrets
import shutil
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from data import PAD, BOS, EOS, USER, ASSISTANT, OFFSET, _collate, stream_arrays, configure
from model import TinyGPT
import stamp

RECIPE = {"batch_size": 32, "boundary_every": 18080, "context": 512, "init": "normal-0.02-tied-v1",
          "seed": 1234, "weight_decay": "0.01", "conversation_epochs": 3,
          # Learning rate is a pure function of the step, so a segment started from any
          # checkpoint uses exactly the rates the original run used.
          "schedule": {"peak": "0.0006", "floor": "0.00006", "warmup": 2000, "wikipedia_updates": 560177,
                       "conversation": "0.0001"},
          "model": {"attn_impl": "manual", "dropout": 0, "embed_dim": 384, "max_seq_len": 512,
                    "num_heads": 6, "num_layers": 6, "vocab_size": 32000}}
# The GPU when there is one. Training and segment checks need it (see require_gpu); checking
# a release's weights and record works on a CPU.
DEV = os.environ.get("OVL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
if os.environ.get("OVL_BOUNDARY_EVERY"):  # smoke tests only
    RECIPE["boundary_every"] = int(os.environ["OVL_BOUNDARY_EVERY"])
    RECIPE["schedule"].update(warmup=2, wikipedia_updates=4)
STOP = "stop"
TIMESTAMP = os.environ.get("OVL_TIMESTAMP", "1") != "0"


def require_gpu(what):
    """Stop before work that only reproduces the published bits on the training GPU type, unless
    OVL_DEVICE=cpu asks for a CPU run on purpose (tests and smoke runs)."""
    if DEV == "cpu" and os.environ.get("OVL_DEVICE") != "cpu":
        sys.exit(f"{what} needs an NVIDIA GPU, and none was found. The release reproduces bit for bit only "
                 "on an RTX 5090 (see docs/verify.md). To run on the CPU anyway, for a test, set OVL_DEVICE=cpu.")


def stages():
    return [("wikipedia", 0)] + [("conversation", e) for e in range(RECIPE["conversation_epochs"])]


def deterministic():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def cpu_threads():
    """CPU threads for the loader after the single-threaded init. GPU pods are CPU-quota
    limited (cgroup cpu.max) but see every host core; a pool sized to all of them gets the
    whole container throttled and starves the GPU. Only integer/indexing work and byte
    copies run on the CPU after init, so this never changes a computed bit."""
    if os.environ.get("OVL_THREADS"):
        return max(1, int(os.environ["OVL_THREADS"]))
    n = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, int(int(quota) / int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, min(n, 4))


def environment():
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name() if DEV == "cuda" else "cpu",
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def learning_rate(ctl):
    s = RECIPE["schedule"]
    if ctl["phase"] == "conversation":
        return float(s["conversation"])
    peak, floor, warm, n = float(s["peak"]), float(s["floor"]), s["warmup"], s["wikipedia_updates"]
    step = ctl["global_step"]  # index of the update about to run
    if step < warm:
        return peak * (step + 1) / warm
    progress = min(1.0, (step - warm) / max(1, n - warm))
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=float(RECIPE["schedule"]["peak"]),
                             weight_decay=float(RECIPE["weight_decay"]), betas=(0.9, 0.999), eps=1e-8,
                             foreach=True, fused=False)


def fresh():
    """Seeded CPU init exactly as the project defines it, then moved to the GPU."""
    deterministic()
    # Same arithmetic as ovl_pipeline.training.initialize (commit 3f882ad), minus its CPU-size gate.
    configure(RECIPE["seed"])
    model = TinyGPT(**RECIPE["model"])
    model.lm_head.weight = model.transformer["wte"].weight
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            torch.nn.init.normal_(p, mean=0.0, std=0.02)
        elif name.endswith("weight"):
            torch.nn.init.ones_(p)
        else:
            torch.nn.init.zeros_(p)
    model.train()
    torch.set_num_threads(cpu_threads())
    model.to(DEV)
    model.lm_head.weight = model.transformer["wte"].weight
    return model, optimizer(model)


def _digest(tensors):
    h = hashlib.sha256()
    for name, t in tensors:
        t = t.detach().reshape(-1).contiguous().cpu()
        h.update(f"{name}|{t.dtype}|{t.numel()}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def model_digest(state_dict):
    return _digest(sorted(state_dict.items()))


def state_digest(model, opt):
    tensors = [(f"model.{k}", v) for k, v in model.state_dict().items()]
    for i, p in enumerate(model.parameters()):
        for k, v in sorted(opt.state.get(p, {}).items()):
            tensors.append((f"opt.{i}.{k}", v if torch.is_tensor(v) else torch.tensor(v)))
    return _digest(tensors)


def stream_batches(directory, pos, skip=frozenset()):
    """ovl_pipeline.data.batches (commit 3f882ad), but able to start at a recorded position.

    pos = [byte offset of a documents.jsonl row, first window start in that row]. Each
    yielded batch comes with the position just after it. The order and contents are
    identical to batches(); the running batch hash in the chain catches any difference.
    """
    context, batch_size = RECIPE["context"], RECIPE["batch_size"]
    tok, mask = stream_arrays(directory)
    path = directory / "documents.jsonl"
    end = path.stat().st_size
    pending = []
    with path.open("rb") as f:
        f.seek(pos[0])
        first = pos[1]
        while True:
            row = f.tell()
            line = f.readline()
            if not line:
                break
            d = json.loads(line)
            if d["target_start"] in skip:  # removed by a recorded fork
                first = 0
                continue
            target = d["target_start"]
            for start in range(0, d["tokens"], context):
                n = min(context, d["tokens"] - start)
                absolute = d["offset"] + start
                valid = torch.from_numpy(mask[absolute:absolute + n].astype(bool))
                count = int(valid.sum())
                if start < first:  # consumed before the recorded position
                    target += count
                    continue
                y = torch.from_numpy(tok[absolute:absolute + n].astype("int64"))
                ids = torch.full((n,), -1, dtype=torch.int64)
                ids[valid] = torch.arange(target, target + count)
                target += count
                if not count:
                    continue
                previous = BOS if start == 0 else int(tok[absolute - 1])
                x = torch.cat((torch.tensor([previous]), y[:-1]))
                pending.append((x.numpy(), y.numpy(), valid.numpy(), ids.numpy()))
                if len(pending) == batch_size:
                    after = [row, start + context] if start + context < d["tokens"] else [f.tell(), 0]
                    yield _collate(pending, context), after
                    pending = []
            first = 0
    if pending:
        yield _collate(pending, context), [end, 0]


def fast_batches(directory, pos, skip=frozenset()):
    """stream_batches with the per-window work vectorized: one mask read and reduceat per
    document, one gather per batch, pinned host memory. Same batches, same positions; the
    running batch hash in the chain and segment verification catch any difference."""
    import numpy as np
    context, batch_size = RECIPE["context"], RECIPE["batch_size"]
    tok, mask = stream_arrays(directory)
    path = directory / "documents.jsonl"
    end = path.stat().st_size
    cols = np.arange(context)
    pending = []  # (absolute, length, first target id, previous token)

    def collate(w):
        a, n, base, prev = (np.array(c, dtype=np.int64) for c in zip(*w))
        inside = cols < n[:, None]
        idx = np.where(inside, a[:, None] + cols, a[:, None])
        y = np.where(inside, tok[idx].astype(np.int64), PAD)
        valid = inside & (mask[idx] != 0)
        x = np.empty_like(y)
        x[:, 0] = prev
        x[:, 1:] = y[:, :-1]
        x = np.where(inside, x, PAD)
        ids = np.where(valid, base[:, None] + np.cumsum(valid, axis=1) - 1, -1)
        out = {"inputs": x, "targets": y, "mask": valid, "target_ids": ids}
        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}
        return {k: v.pin_memory() for k, v in out.items()} if DEV == "cuda" else out

    with path.open("rb") as f:
        f.seek(pos[0])
        first = pos[1]
        while True:
            row = f.tell()
            line = f.readline()
            if not line:
                break
            d = json.loads(line)
            n_tok, offset = d["tokens"], d["offset"]
            if not n_tok or d["target_start"] in skip:  # empty, or removed by a recorded fork
                first = 0
                continue
            starts = np.arange(0, n_tok, context)
            counts = np.add.reduceat(mask[offset:offset + n_tok] != 0, starts, dtype=np.int64)
            bases = d["target_start"] + np.concatenate(([0], np.cumsum(counts)[:-1]))
            for start, count, base in zip(starts.tolist(), counts.tolist(), bases.tolist()):
                if start < first or not count:  # consumed before the recorded position, or no targets
                    continue
                absolute = offset + start
                previous = BOS if start == 0 else int(tok[absolute - 1])
                pending.append((absolute, min(context, n_tok - start), base, previous))
                if len(pending) == batch_size:
                    after = [row, start + context] if start + context < n_tok else [f.tell(), 0]
                    yield collate(pending), after
                    pending = []
            first = 0
    if pending:
        yield collate(pending), [end, 0]


def prefetch(data, phase, pos, skip=frozenset()):
    """Batches on a background thread (vectorized loader; OVL_LOADER=reference for the original)."""
    q = queue.Queue(maxsize=64)
    stopped = threading.Event()
    load = stream_batches if os.environ.get("OVL_LOADER") == "reference" else fast_batches

    def put(item):
        while not stopped.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            batches = load(Path(data) / phase, pos, skip)
            try:
                for item in batches:
                    if not put(item):
                        return
            finally:
                batches.close()
        except BaseException as e:  # surface loader errors in the main thread
            put(e)
        finally:
            put(None)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    try:
        while (item := q.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stopped.set()
        worker.join(timeout=1)  # a loader blocked in external I/O cannot be forcibly interrupted


def excluded(ctl):
    """Target-id ranges [start, count] that a recorded fork removed from this phase."""
    return sorted(tuple(r) for r in ctl.get("exclude", {}).get(ctl["phase"], []))


def next_target(cursor, ranges):
    """The first target id at or after cursor that is not in an excluded range."""
    for s, n in ranges:
        if s <= cursor < s + n:
            cursor = s + n
    return cursor


def step(model, opt, b, ctl):
    ids = b["target_ids"][b["mask"]]
    ranges = excluded(ctl)
    n = ids.numel()
    if n == 0:
        raise SystemExit(f"coverage error at cursor {ctl['cursor']}")  # gap, repeat or reorder
    if not ranges:
        expected = torch.arange(ctl["cursor"], ctl["cursor"] + n, dtype=ids.dtype, device=ids.device)
        if not torch.equal(ids, expected):
            raise SystemExit(f"coverage error at cursor {ctl['cursor']}")  # gap, repeat or reorder
        last = ctl["cursor"] + n - 1
    else:
        expected, cursor = [], ctl["cursor"]
        for _ in range(n):  # the exact id sequence: consecutive, skipping each excluded range
            cursor = next_target(cursor, ranges)
            expected.append(cursor)
            cursor += 1
        if ids.tolist() != expected:
            raise SystemExit(f"coverage error at cursor {ctl['cursor']}")  # gap, repeat or reorder
        last = expected[-1]
    for g in opt.param_groups:
        g["lr"] = learning_rate(ctl)
    x, y, m = (b[k].to(DEV, non_blocking=True) for k in ("inputs", "targets", "mask"))
    with torch.autocast(DEV, dtype=torch.bfloat16, cache_enabled=False):
        logits = model(x)
        losses = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none")
        m = m.flatten()
        loss = losses[m].sum() / m.sum()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss, last + 1, hashlib.sha256(b["inputs"].numpy().tobytes()).digest()


def targets(data, phase):
    return json.loads((Path(data) / phase / "stream.json").read_text(encoding="utf-8"))["targets"]


def initial_control():
    return {"phase": "wikipedia", "epoch": 0, "global_step": 0, "phase_step": 0, "cursor": 0, "pos": [0, 0],
            "batches": hashlib.sha256(b"ovl.simple.batches.v2").hexdigest()}


def run_phases(data, model, opt, on_boundary, start=None, start_kind=None):
    """Drive every stage from `start`; call on_boundary(kind, control, opt) at each boundary.
    on_boundary may return STOP to end early (segment verification)."""
    ctl = start or initial_control()
    if start is None and on_boundary("initial", ctl, opt) == STOP:
        return ctl
    plan = stages()
    for phase, epoch in plan[plan.index((ctl["phase"], ctl["epoch"])):]:
        if (phase, epoch) != (ctl["phase"], ctl["epoch"]):
            if phase != ctl["phase"]:
                opt.state.clear()
                opt = optimizer(model)
            ctl = {**ctl, "phase": phase, "epoch": epoch, "phase_step": 0, "cursor": 0, "pos": [0, 0]}
            if on_boundary("transition", ctl, opt) == STOP:
                return ctl
        total, t0, loss = targets(data, phase), time.time(), None
        ranges = excluded(ctl)
        # A fork can exclude the whole remaining Wikipedia suffix. Record its base even
        # without an update; the starting kind avoids repeating an already saved base.
        if start_kind == "fork" and phase == "wikipedia" and ctl["cursor"] < total \
                and next_target(ctl["cursor"], ranges) == total:
            if on_boundary("base", ctl, opt) == STOP:
                return ctl
        for b, after in prefetch(data, phase, ctl["pos"], frozenset(s for s, _ in ranges)):
            loss, cursor, bh = step(model, opt, b, ctl)
            ctl = {**ctl, "global_step": ctl["global_step"] + 1, "phase_step": ctl["phase_step"] + 1,
                   "cursor": cursor, "pos": after,
                   "batches": hashlib.sha256(bytes.fromhex(ctl["batches"]) + bh).hexdigest()}
            if ctl["phase_step"] % 1000 == 0:
                lv = loss.item()
                if not math.isfinite(lv):
                    raise SystemExit(f"nonfinite loss at step {ctl['global_step']}")
                rate = ctl["phase_step"] / (time.time() - t0)
                print(f"{phase} step {ctl['phase_step']} loss {lv:.4f} {1000 / rate:.1f} ms/update", flush=True)
            end = next_target(ctl["cursor"], ranges) == total
            if end or ctl["phase_step"] % RECIPE["boundary_every"] == 0:
                kind = ("final" if (phase, epoch) == plan[-1] else "base" if phase == "wikipedia" else "epoch") \
                    if end else "progress"
                if on_boundary(kind, ctl, opt) == STOP:
                    return ctl
        if next_target(ctl["cursor"], ranges) != total:
            raise SystemExit(f"{phase}: covered {ctl['cursor']} of {total} targets")
    return ctl


def read_chain(run):
    path = Path(run) / "chain.jsonl"
    if not path.is_file():
        sys.exit(f"{path} not found")
    chain = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as err:
            sys.exit(f"{path}: line {n} is not valid JSON ({err.msg}); the file is cut off or damaged")
        if not isinstance(entry, dict) or not {"index", "previous"} <= entry.keys():
            sys.exit(f"{path}: line {n} is not a chain entry: it must be a JSON object with index and previous")
        if type(entry["index"]) is not int:
            sys.exit(f"{path}: line {n} index must be an integer")
        chain.append(entry)
    if not chain:
        sys.exit(f"{path} has no chain entries")
    for i, e in enumerate(chain):
        want = hashlib.sha256(json.dumps(chain[i - 1], sort_keys=True).encode()).hexdigest() if i else None
        if e["index"] != i or e["previous"] != want:
            sys.exit(f"chain link broken at entry {i}")
    return chain


def _atomic_replace(path, write_fn, tmp_name=None):
    tmp = path.with_name(tmp_name or f"{path.name}.tmp")
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(path, text):
    _atomic_replace(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def _atomic_torch_save(obj, path, tmp_name=None):
    _atomic_replace(path, lambda tmp: torch.save(obj, tmp), tmp_name=tmp_name)


def recipe_digest():
    """The digest entry 0 records for the RECIPE a run was trained with."""
    return hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()


def check_recipe_and_data(chain, data):
    """Stop unless this ovl.py's RECIPE and the prepared data are the ones entry 0 recorded."""
    if chain[0].get("recipe") not in (None, recipe_digest()):
        sys.exit("this ovl.py's RECIPE differs from the one the chain was trained with; use ovl.py from the release's tag")
    return _committed_stream_manifests(chain, data)


def _verify_checkpoint(ckpt_path, entry, model, map_location=DEV):
    """Load and validate a boundary checkpoint against its chain entry."""
    try:
        ck = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except Exception as err:
        sys.exit(f"checkpoint {ckpt_path} could not be loaded: {err}")
    if not isinstance(ck, dict) or not {"control", "model", "opt"} <= ck.keys():
        sys.exit(f"checkpoint {ckpt_path} is malformed")
    if ck["control"] != entry["control"]:
        sys.exit(f"checkpoint {entry['index']} control differs from the chain")
    if not isinstance(ck["model"], dict) or not all(torch.is_tensor(v) for v in ck["model"].values()):
        sys.exit(f"checkpoint {ckpt_path} is malformed")
    if model_digest(ck["model"]) != entry["model"]:
        sys.exit(f"checkpoint {entry['index']} weights differ from the chain")
    try:
        model.load_state_dict(ck["model"])
        model.lm_head.weight = model.transformer["wte"].weight
    except Exception as err:
        sys.exit(f"checkpoint {ckpt_path} is malformed: {err}")
    if model_digest(model.state_dict()) != entry["model"]:  # load_state_dict casts, e.g. float64 to float32
        sys.exit(f"loaded checkpoint {entry['index']} weights differ from the chain")
    opt = optimizer(model)
    if not isinstance(ck["opt"], dict):
        sys.exit(f"checkpoint {ckpt_path} is malformed")
    try:
        opt.load_state_dict(ck["opt"])
    except Exception as err:
        sys.exit(f"checkpoint {ckpt_path} is malformed: {err}")
    if state_digest(model, opt) != entry["state"]:
        sys.exit(f"checkpoint {entry['index']} state differs from the chain")
    return ck, opt


def load_checkpoint(run, entry, model):
    """Load boundary checkpoint `entry` and prove it is the state the chain committed to."""
    ckpt_path = Path(run) / f"ckpt-{entry['index']:05d}.pt"
    _, opt = _verify_checkpoint(ckpt_path, entry, model)
    return opt


def cmd_train(a):
    require_gpu("Training")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # Lock the output directory for the whole training run on POSIX.
    # On platforms without fcntl (native Windows), no lock is enforced and .train.lock is only a marker file.
    lock = (out / ".train.lock").open("a+")
    try:
        if fcntl:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    sys.exit(f"another train is using {out}")
                raise
        _run_train(a, out)
    finally:
        lock.close()


def _run_train(a, out):
    # A crash right after the file was opened can leave it empty: that is a run with no entries yet.
    chain_file = out / "chain.jsonl"
    chain = read_chain(out) if chain_file.exists() and chain_file.stat().st_size else []
    model, opt = fresh()
    start = None
    if chain:
        if chain[-1]["kind"] == "final":
            sys.exit("run already complete")
        check_recipe_and_data(chain, a.data)  # resuming on other data or another recipe would break the chain
        opt = load_checkpoint(out, chain[-1], model)
        start = chain[-1]["control"]
        print(f"resuming at {start['phase']} epoch {start['epoch']} step {start['phase_step']}", flush=True)
    else:
        _atomic_write_text(out / "recipe.json", json.dumps(RECIPE, sort_keys=True, indent=1))
    stamping = []

    def boundary(kind, ctl, o):
        entry = {"index": len(chain), "kind": kind, "control": ctl, "state": state_digest(model, o),
                 "model": model_digest(model.state_dict()),
                 "previous": hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest() if chain else None,
                 "time": time.time()}
        if kind == "initial":
            entry["environment"] = environment()
            entry["recipe"] = recipe_digest()
            entry["data"] = {p: hashlib.sha256((Path(a.data) / p / "stream.json").read_bytes()).hexdigest()
                             for p in ("wikipedia", "conversation")}
        # Every boundary checkpoint is kept: each one is the start of a verifiable segment.
        # Checkpoint first, then the chain entry, so a crash between them is harmless.
        _atomic_torch_save(
            {"control": ctl, "model": model.state_dict(), "opt": o.state_dict()},
            out / f"ckpt-{entry['index']:05d}.pt",
            tmp_name="ckpt.tmp",
        )
        if kind in ("base", "final"):
            _atomic_torch_save(model.state_dict(), out / f"{'base' if kind == 'base' else 'conversation'}-model.pt")
        chain.append(entry)
        with (out / "chain.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(f"boundary {entry['index']} {kind} step {ctl['global_step']} state {entry['state'][:16]}", flush=True)
        if TIMESTAMP:
            stamping.append(stamp.stamp_async(out, entry))

    run_phases(a.data, model, opt, boundary, start, chain[-1]["kind"] if start is not None else None)
    for t in stamping:
        t.join(timeout=120)
    print("training complete", flush=True)


def cmd_fork(a):
    """Fork a published run at boundary K without some Wikipedia documents it had not reached.

    Entries 0..K are copied unchanged, so the fork provably shares that history. Entry K+1
    (kind "fork") keeps the same state and records the removed documents' target ranges in
    the control; `train --out FORK` then continues, skipping exactly those documents."""
    src, out, k = Path(a.run), Path(a.out), a.at
    chain = read_chain(src)
    if not 0 <= k < len(chain):
        sys.exit(f"--at {k} is outside the boundary range 0..{len(chain) - 1}")
    start = chain[k]["control"]
    if start["phase"] != "wikipedia" or "exclude" in start:
        sys.exit("fork from an unforked Wikipedia boundary")
    ckpt_path = src / f"ckpt-{k:05d}.pt"
    if not ckpt_path.is_file():
        sys.exit(f"checkpoint {ckpt_path} not found")
    if not (src / "recipe.json").is_file():
        sys.exit(f"recipe {src / 'recipe.json'} not found")
    check_recipe_and_data(chain, a.data)
    model, _ = fresh()
    ck, _ = _verify_checkpoint(ckpt_path, chain[k], model, map_location="cpu")
    wikipedia = Path(a.data) / "wikipedia"
    try:
        manifest = (wikipedia / "stream.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != chain[0]["data"]["wikipedia"]:
            raise ValueError("manifest differs from entry 0")
        files = json.loads(manifest)["files"]
        if not isinstance(files, list):
            raise ValueError("files must be an array")
        entries = [f for f in files if isinstance(f, dict) and f.get("path") == "documents.jsonl"]
        if len(entries) != 1 or "sha256" not in entries[0]:
            raise ValueError("expected one documents.jsonl entry with a sha256 digest")
        expected = entries[0]["sha256"]
    except (OSError, KeyError, TypeError, ValueError) as e:
        sys.exit(f"invalid wikipedia/stream.json for documents.jsonl: {e}")
    pages, ranges, docs = set(a.exclude_page), [], []
    digest = hashlib.sha256()
    try:
        with (wikipedia / "documents.jsonl").open("rb") as f:
            # Hash selection bytes once. Preparation's rows()/parse_json() cap the whole line, including '\n'.
            while line := f.readline((1 << 24) + 1):
                if len(line) > 1 << 24:
                    raise ValueError("document index row exceeds 16 MiB")
                digest.update(line)
                d = json.loads(line)
                if str(d["identity"][1]) in pages:
                    ranges.append([d["target_start"], d["targets"]])
                    docs.append(d["identity"])
    except (OSError, KeyError, IndexError, TypeError, ValueError, RecursionError) as e:
        sys.exit(f"cannot read wikipedia/documents.jsonl: {e}")
    if digest.hexdigest() != expected:
        sys.exit("wikipedia/documents.jsonl sha256 mismatch against wikipedia/stream.json")
    for identity, (target_start, _) in zip(docs, ranges):
        if target_start < start["cursor"]:
            sys.exit(f"page {identity[1]} was already trained before boundary {k}")
    if len(docs) != len(pages):
        sys.exit("not every requested page is in the Wikipedia stream")
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        sys.exit(f"fork output directory {out} already exists")
    (out / "recipe.json").write_bytes((src / "recipe.json").read_bytes())
    lines = (src / "chain.jsonl").read_text(encoding="utf-8").splitlines()[:k + 1]
    torch.save(ck, out / f"ckpt-{k:05d}.pt")
    ctl = {**start, "exclude": {"wikipedia": sorted(ranges)}}
    torch.save({**ck, "control": ctl}, out / f"ckpt-{k + 1:05d}.pt")
    entry = {"index": k + 1, "kind": "fork", "control": ctl, "state": chain[k]["state"], "model": chain[k]["model"],
             "previous": hashlib.sha256(json.dumps(chain[k], sort_keys=True).encode()).hexdigest(),
             "time": time.time(), "fork": {"from_entry": k, "documents": sorted(docs)}}
    (out / "chain.jsonl").write_text("\n".join(lines + [json.dumps(entry, sort_keys=True)]) + "\n", encoding="utf-8")

    # Preserve the original timestamp evidence for inherited entries.
    source_timestamps = src / "timestamps"
    if source_timestamps.is_dir():
        for i in range(k + 1):
            for name in stamp.TSA:
                receipt = source_timestamps / f"entry-{i:05d}.{name}.tsr"
                if receipt.is_file():
                    target_dir = out / "timestamps"
                    target_dir.mkdir(exist_ok=True)
                    shutil.copyfile(receipt, target_dir / receipt.name)

    read_chain(out)
    if TIMESTAMP:
        stamp.stamp_entry(out, entry)
    print(f"fork at boundary {k}: {len(docs)} document(s), {sum(n for _, n in ranges)} targets removed", flush=True)


def verify_segment(data, run, chain, k):
    """Recompute boundary k -> k+1 from checkpoint k; True if it matches bit for bit."""
    want = chain[k + 1]
    if want["kind"] == "fork":  # same state; the control only adds the recorded exclusion
        model, _ = fresh()
        load_checkpoint(run, chain[k], model)
        load_checkpoint(run, want, model)
        added = {key: v for key, v in want["control"].items() if key != "exclude"}
        excl = want["control"].get("exclude")
        cursor = chain[k]["control"].get("cursor")
        ranges = excl.get("wikipedia") if isinstance(excl, dict) and set(excl) == {"wikipedia"} else None
        ok_ranges = (
            type(cursor) is int and isinstance(ranges, list) and bool(ranges)
            and all(
                isinstance(r, (list, tuple)) and len(r) == 2
                and type(r[0]) is int and type(r[1]) is int
                and r[0] >= cursor and r[1] > 0
                for r in ranges
            )
        )
        ok = (want["state"] == chain[k]["state"] and want["model"] == chain[k]["model"] and
              added == chain[k]["control"] and "exclude" not in chain[k]["control"] and
              chain[k]["control"].get("phase") == "wikipedia" and ok_ranges)
        print(f"segment {k}->{k + 1} (fork): {'MATCH' if ok else 'MISMATCH'}", flush=True)
        return ok
    model, _ = fresh()
    opt = load_checkpoint(run, chain[k], model)
    seen = {}

    def compare(kind, ctl, o):
        want = chain[k + 1]
        seen["ok"] = (want["kind"] == kind and want["control"] == ctl and want["state"] == state_digest(model, o)
                      and want["model"] == model_digest(model.state_dict()))  # the weights `--weights` checks
        return STOP
    start_kind = chain[k]["kind"]
    if start_kind == "fork" and want["kind"] == "transition":
        # Older suffix-exclusion forks recorded the transition without an empty base.
        start_kind = None
    t0 = time.time()
    run_phases(data, model, opt, compare, chain[k]["control"], start_kind)
    ok = seen.get("ok", False)
    print(f"segment {k}->{k + 1} ({chain[k + 1]['kind']}): {'MATCH' if ok else 'MISMATCH'} "
          f"in {time.time() - t0:.0f} s", flush=True)
    return ok


def weights_verdict(chain, hit, ok):
    """Console message for a weights check: a match on a non-released entry is not 'not in the chain'."""
    if ok:
        return f"MATCH chain entry {released(chain, hit)}"
    if hit:
        return f"chain entry {hit[-1]} ({chain[hit[-1]]['kind']}), not a released model (expected base or final)"
    return "NOT in the chain"


def require_state_dict(sd, path):
    """A released model is a non-empty dict of string keys to tensors. load_weights and export_safetensors
    both refuse anything else, so a file that is not a model never becomes one (nor gets the digest of
    nothing). safetensors needs string keys, so a non-string key is refused here rather than at save time."""
    if (not isinstance(sd, dict) or not sd or not all(isinstance(k, str) for k in sd)
            or not all(torch.is_tensor(v) for v in sd.values())):
        sys.exit(f"{path} is not a model state dict")
    return sd


def load_weights(path, chain=None):
    """A released model as a state dict, from a .pt file or a .safetensors file (see export_safetensors.py).
    With the chain it is checked against, the model's tensors must also have the shapes this ovl.py's
    RECIPE builds, when entry 0 records that RECIPE (as the release does)."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = require_state_dict(load_file(path), path)
    else:
        sd = require_state_dict(torch.load(path, map_location="cpu", weights_only=True), path)
    # model_digest hashes each tensor's name, dtype, element count and bytes, but not its shape, and the
    # released digests can't change. A tensor reshaped to the same element count hashes the same, so check
    # the shapes when the chain was trained with this RECIPE. Other tensor names already change the digest.
    if chain is not None:
        skipped = shape_check_skipped(chain)
        if skipped:
            print(f"WARNING: {path}: tensor shapes not checked ({skipped}); only the digest is compared", flush=True)
            return sd
        with torch.device("meta"):
            shapes = {k: v.shape for k, v in TinyGPT(**RECIPE["model"]).state_dict().items()}
        for k, v in sd.items():
            if k in shapes and v.shape != shapes[k]:
                sys.exit(f"{path}: {k} has shape {tuple(v.shape)}, but the model's {k} is {tuple(shapes[k])}")
    return sd


def shape_check_skipped(chain):
    """Why load_weights can't check a weights file's shapes for this chain, or None when it can. The
    shapes come from this ovl.py's RECIPE, so they are only known when entry 0 records that RECIPE."""
    recorded = chain[0].get("recipe")
    if recorded is None:
        return "entry 0 records no recipe"
    if recorded != recipe_digest():
        return "entry 0 records a different recipe from this ovl.py's RECIPE"
    return None


def is_gguf(path):
    """True for .gguf files and extensionless GGUF files (e.g. Ollama model blobs)."""
    p = Path(path)
    if p.suffix.lower() == ".gguf":
        return True
    try:
        with p.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def resolve_model_config(run, chain):
    """Return the model configuration committed by entry 0."""
    expected_digest = chain[0].get("recipe")
    if expected_digest is None:
        sys.exit("chain entry 0 is missing the recipe hash required for GGUF verification")
    recipe_path = Path(run) / "recipe.json"
    if recipe_path.is_file():
        try:
            recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            sys.exit(f"recipe {recipe_path} is invalid: {exc}")
        source = f"recipe {recipe_path}"
    else:
        recipe = RECIPE
        source = "this ovl.py's RECIPE"
    cfg = recipe.get("model") if isinstance(recipe, dict) else None
    if not isinstance(cfg, dict):
        sys.exit(f"{source} has no model section")
    for field in ("vocab_size", "max_seq_len", "embed_dim", "num_layers", "num_heads"):
        val = cfg.get(field)
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            sys.exit(f"{source}: model.{field} must be a positive integer, got {val!r}")
    if cfg["embed_dim"] % cfg["num_heads"] != 0:
        sys.exit(f"{source}: model.embed_dim ({cfg['embed_dim']}) must be divisible by model.num_heads ({cfg['num_heads']})")
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if expected_digest != digest:
        sys.exit(f"{source} differs from the recipe recorded in chain entry 0")
    return cfg


def _committed_stream_manifests(chain, data):
    """Return the stream manifest bytes committed by entry 0."""
    manifests = {}
    for phase in ("wikipedia", "conversation"):
        manifest = Path(data) / phase / "stream.json"
        if not manifest.is_file():
            sys.exit(f"{data} is not a prepared data directory: {phase}/stream.json not found")
        try:
            manifests[phase] = manifest.read_bytes()
        except OSError as exc:
            sys.exit(f"cannot read {manifest}: {exc}")
    if chain[0].get("data") != {phase: hashlib.sha256(raw).hexdigest() for phase, raw in manifests.items()}:
        sys.exit("prepared data differs from the data the chain trained on (the stream.json hashes in entry 0)")
    return manifests


def _committed_tokenizer_hash(manifests):
    """Read the common tokenizer hash from the already verified manifest bytes."""
    digests = set()
    for phase, raw in manifests.items():
        try:
            stream = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            sys.exit(f"invalid {phase}/stream.json: {exc}")
        digest = stream.get("tokenizer_sha256") if isinstance(stream, dict) else None
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            sys.exit(f"{phase}/stream.json must contain a valid tokenizer_sha256")
        digests.add(digest)
    if len(digests) != 1:
        sys.exit("prepared stream manifests disagree on tokenizer_sha256")
    return digests.pop()


def released(chain, hit):
    """The last base or final entry among the matches. A transition entry repeats the base model's
    digest, because the phase change doesn't touch the weights, so the base match isn't the last one."""
    return next((i for i in reversed(hit) if chain[i]["kind"] in ("base", "final")), None)


def check_anchor_timestamps(anchor, data, out=None):
    """Both RFC 3161 replies must cover anchor.json's exact bytes. Without them, anyone who can edit
    the download can rewrite chain.jsonl and anchor.json together, and the anchor check still passes.
    data is the bytes the chain head was compared with; openssl checks a private copy of them, so the
    file can't be swapped between the two checks."""
    if not stamp.system_ca():
        sys.exit("no system CA bundle found for the DigiCert timestamp; pass --no-timestamps to skip it")
    digest = hashlib.sha256(data).hexdigest()
    stamped = {}
    with tempfile.TemporaryDirectory() as d:
        snapshot = Path(d) / "anchor.json"
        snapshot.write_bytes(data)
        try:
            certs = stamp.freetsa_certs(d)
        except OSError as e:
            sys.exit(f"could not download the FreeTSA certificates ({e}); pass --no-timestamps to skip the check")
        for name in stamp.TSA:
            tsr = anchor.with_name(f"{anchor.stem}.{name}.tsr")
            if not tsr.exists():
                sys.exit(f"timestamp {tsr} not found; pass --no-timestamps only to check an unstamped anchor")
            try:
                ok, when = stamp.verify_reply(tsr, name, ["-data", str(snapshot)], certs)
            except FileNotFoundError:
                sys.exit("openssl not found; it is needed to check the anchor's timestamps")
            except OSError as e:
                sys.exit(f"could not run openssl ({e}); check OVL_OPENSSL")
            if not ok:
                # Only blame the anchor when the reply's imprint really differs from these bytes.
                # Otherwise openssl failed for its own reason (e.g. LibreSSL cannot build the
                # DigiCert chain on macOS); say so, and still fail closed.
                imprint = stamp.reply_imprint(tsr)
                if imprint is not None and imprint != digest:
                    reason = "the anchor was changed after it was stamped"
                else:
                    detail = stamp.verify_failure_detail(tsr, name, ["-data", str(snapshot)], certs)
                    reason = f"openssl could not verify the timestamp: {detail}"
                    if imprint is not None and name == "digicert" and stamp.is_libressl():
                        reason += ("; LibreSSL cannot verify this DigiCert chain, install openssl@3 "
                                   "and set OVL_OPENSSL to its path")
                sys.exit(f"timestamp {tsr} does not verify for {anchor}: {reason}")
            print(f"anchor timestamp {name}: OK ({when})", file=out or sys.stdout, flush=True)
            stamped[name] = when
    return stamped


def first_own_segment(chain):
    """0, or K for a fork made at boundary K: it has entries 0..K of its source run but only the
    checkpoints from K on, so it can replay segments K and later. The chain links fix the fork
    entry's position; nothing checks its from_entry, so it is not used."""
    return next((e["index"] - 1 for e in chain[1:] if e.get("kind") == "fork"), 0)


def _write_verification_report(run, chain, report):
    with (run / "local-verifications.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(report, sort_keys=True) + "\n")
    replayed = sum("segment" in c for c in report["checks"])
    if report["result"] == "PASS" and not replayed:
        print("No training was recomputed. See docs/verify.md to check a segment on an RTX 5090.", flush=True)
    n, first = len(chain) - 1, first_own_segment(chain)
    own = f"; {replayed} of {n - first} replayable here ({first}..{n - 1}), 0..{first - 1} need the source run" if first else ""
    print(f"verify {report['result']}: {len(report['checks'])} checks; {replayed} of {n} segments{own}", flush=True)


def _fail_missing_data(run):
    chain = read_chain(run)
    report = {"time": time.time(), "environment": environment(), "chain_head": chain[-1]["state"],
              "checks": [], "result": "FAIL"}
    _write_verification_report(run, chain, report)
    sys.exit("--segment, --all and --random replay training and need --data")


def check_anchor(run, chain, anchor=None, no_anchor=False, no_timestamps=False, out=None):
    """Compare the chain with its timestamped anchor, the same way for verify and proof.py.
    Exits if the anchor is missing (unless no_anchor), is not an anchor file, does not match the chain
    head, or its timestamps don't verify (unless no_timestamps). Returns the check, or None with no_anchor.
    out is where progress lines go (stdout by default); proof.py sends them to stderr to keep its JSON clean."""
    out = out or sys.stdout
    path = Path(anchor) if anchor else Path(run) / "anchor.json"
    if path.exists():
        data = path.read_bytes()
        try:
            want = json.loads(data)
        except ValueError:
            want = None
        if not isinstance(want, dict) or not {"chain_entries", "chain_head_sha256"} <= want.keys():
            sys.exit(f"{path} is not an anchor file: it needs chain_entries and chain_head_sha256")
        head = hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest()
        if (len(chain), head) != (want["chain_entries"], want["chain_head_sha256"]):
            sys.exit(f"chain head differs from {path}: {len(chain)} entries, head {head}")
        print(f"anchor {path}: chain head MATCH ({len(chain)} entries)", file=out, flush=True)
        if no_timestamps:
            print("WARNING: --no-timestamps: the anchor itself is not checked against its timestamps",
                  file=out, flush=True)
        return {"anchor": str(path), "match": True,
                "timestamps": None if no_timestamps else check_anchor_timestamps(path, data, out)}
    if anchor or not no_anchor:
        sys.exit(f"anchor {path} not found" + ("" if anchor else
                 "; pass --no-anchor only to check a run that has no anchor yet"))
    print("WARNING: --no-anchor: the chain is not compared with a timestamped anchor", file=out, flush=True)
    return None


def _write_gguf_failure(run, chain, report, weights, error):
    report["checks"].append({"weights": str(weights), "format": "gguf", "match": False, "error": str(error)})
    report["result"] = "FAIL"
    _write_verification_report(run, chain, report)


def cmd_verify(a):
    random_count = 0 if a.random is None else a.random
    if random_count < 0:
        sys.exit("--random must not be negative")
    run = Path(a.run)
    if (a.segment is not None or a.all or random_count > 0) and not a.data:
        _fail_missing_data(run)
    if a.segment is not None and not a.segment:
        sys.exit("--segment requires at least one segment index")
    if a.data and (a.all or a.segment or random_count):
        require_gpu("Recomputing a segment")
    if a.weights is not None and not Path(a.weights).is_file():
        sys.exit(f"weights file {a.weights} not found")
    tok = getattr(a, "tokenizer", None)
    tokenizer_data = getattr(a, "tokenizer_data", None)
    stream_manifests = None
    gguf_weights = a.weights and is_gguf(a.weights)
    if (tok is not None or tokenizer_data is not None) and not gguf_weights:
        option = "--tokenizer-data" if tokenizer_data is not None else "--tokenizer"
        sys.exit(f"{option} can only be used when verifying a GGUF file with --weights")
    chain = read_chain(run)
    n = len(chain) - 1  # segment k replays entry k to entry k + 1
    if any(not 0 <= k < n for k in a.segment or []):
        sys.exit(f"--segment out of range: valid segments are 0..{n - 1}" if n else
                 "--segment out of range: this chain has no segments")
    first = first_own_segment(chain)
    if first:
        source = f"segments 0..{first - 1} are the source run's and the fork has no checkpoints for them; verify them in that run"
        if any(k < first for k in a.segment or []):
            sys.exit(source)
        if a.all or random_count:
            print(f"WARNING: {source}", flush=True)
    report = {"time": time.time(), "environment": environment(), "chain_head": chain[-1]["state"], "checks": []}
    try:
        # An empty shell expansion must not silently skip a requested check or select a fallback.
        for option, path in (("--tokenizer-data", tokenizer_data), ("--tokenizer", tok), ("--data", a.data)):
            if path == "":
                sys.exit(f"{option} requires a non-empty path")
        if a.data:
            stream_manifests = check_recipe_and_data(chain, a.data)  # before the anchor's network checks
    except SystemExit as exc:
        if gguf_weights:
            _write_gguf_failure(run, chain, report, a.weights, exc.code)
        raise
    # getattr: callers that build their own Namespace may leave out flags that only matter with an anchor.
    checked = check_anchor(run, chain, a.anchor, a.no_anchor, getattr(a, "no_timestamps", False))
    if checked is not None:
        report["checks"].append(checked)
    env = chain[0].get("environment", {})
    if a.data and env and env != report["environment"]:
        print(f"WARNING: environment differs from training: {env} vs {report['environment']}", flush=True)
    if a.weights:
        tokenizer_sha256 = None
        try:
            if gguf_weights:
                cfg = resolve_model_config(run, chain)
                eff_tok = tok
                if tokenizer_data is not None:
                    stream_manifests = _committed_stream_manifests(chain, tokenizer_data)
                if stream_manifests is not None and eff_tok is None:
                    eff_tok = Path(tokenizer_data or a.data) / "tokenizer" / "tokenizer.json"
                if eff_tok is not None and not Path(eff_tok).is_file():
                    sys.exit(f"tokenizer {eff_tok} not found")
                if stream_manifests is not None:
                    tokenizer_sha256 = _committed_tokenizer_hash(stream_manifests)
                import export_gguf
                try:
                    sd, gguf_meta = export_gguf.load_gguf(a.weights, cfg, tokenizer_path=eff_tok,
                                                         tokenizer_sha256=tokenizer_sha256)
                except (OSError, ValueError) as exc:
                    sys.exit(f"{a.weights}: {exc}")
            else:
                sd, gguf_meta, eff_tok = load_weights(a.weights, chain), None, None
            digest = model_digest(sd)  # hash once, not once per chain entry
            hit = [e["index"] for e in chain if e["model"] == digest]
            entry_idx = released(chain, hit)
            ok = entry_idx is not None
            bos_source = None
            if ok and gguf_meta is not None:
                try:
                    bos_source = export_gguf.validate_gguf_release_kind(gguf_meta, chain[entry_idx]["kind"])
                except ValueError as exc:
                    sys.exit(f"{a.weights}: {exc}")
        except SystemExit as exc:
            if gguf_weights:
                _write_gguf_failure(run, chain, report, a.weights, exc.code)
            raise
        if bos_source == "none":
            print("WARNING: the published v1.1.0 GGUF chat template omits BOS. "
                  "Current conversation exports include it.", flush=True)
        print(f"weights {a.weights}: {weights_verdict(chain, hit, ok)}", flush=True)
        if gguf_meta is not None and eff_tok is None:
            print("WARNING: GGUF tokenizer vocabulary and merges were not verified; pass --tokenizer to check them",
                  flush=True)
        elif gguf_meta is not None and tokenizer_sha256 is None:
            print("GGUF tokenizer vocabulary and merges match the supplied reference. "
                  "Use --tokenizer-data to verify tokenizer provenance.", flush=True)
        elif gguf_meta is not None:
            print("GGUF tokenizer vocabulary and merges match the tokenizer committed by the stream manifests.",
                  flush=True)
        entry = entry_idx if ok else hit[-1] if hit else None
        # GGUF always checks shapes against the committed recipe, even when it differs from RECIPE.
        check_entry = {"weights": str(a.weights), "chain_entry": entry, "match": ok,
                       "shapes_checked": gguf_weights or shape_check_skipped(chain) is None}
        if gguf_meta is not None:
            check_entry.update({"format": "gguf", "metadata_verified": bos_source is not None, "bos_source": bos_source,
                                "tokenizer_matches_reference": eff_tok is not None,
                                "tokenizer_verified": tokenizer_sha256 is not None})
        report["checks"].append(check_entry)
    if a.data:
        model, opt = fresh()  # regenerate the seeded initialization
        ok = (chain[0].get("kind") == "initial" and chain[0].get("control") == initial_control()
              and chain[0].get("model") == model_digest(model.state_dict())
              and state_digest(model, opt) == chain[0]["state"])
        print(f"initialization: {'MATCH' if ok else 'MISMATCH'}", flush=True)
        report["checks"].append({"initialization": ok})
        own = range(first, n)  # the segments this folder has checkpoints for; all of them unless it is a fork
        # One Counter pass gives both the unique indices and how often each was named, so a
        # segment named twice (`--segment 7 7`) is replayed once and counted once. Everything
        # here is drawn from own, so a fork never opens a segment it has no checkpoints for.
        named = Counter(a.segment or [])
        segments = set(own) if a.all else set(named)
        if not a.all:
            for k, times in sorted(named.items()):
                if times > 1:
                    print(f"segment {k} given {times} times; checking it once", flush=True)
        if random_count:
            pool = [k for k in own if k not in segments]
            segments |= {pool.pop(secrets.randbelow(len(pool))) for _ in range(min(random_count, len(pool)))}
        for k in sorted(segments):
            report["checks"].append({"segment": [k, k + 1], "match": verify_segment(a.data, run, chain, k)})
    report["result"] = "PASS" if report["checks"] and all(c.get("match", c.get("initialization")) for c in report["checks"]) else "FAIL"
    _write_verification_report(run, chain, report)
    if report["result"] != "PASS":
        sys.exit(1)


def cmd_bench(a):
    if a.seconds < 0:
        sys.exit("--seconds must be non-negative")
    require_gpu("bench")
    model, opt = fresh()
    ctl, n, t0 = initial_control(), 0, None
    for b, _ in prefetch(a.data, "wikipedia", [0, 0]):
        loss, ctl["cursor"], _ = step(model, opt, b, ctl)
        n += 1
        if n == 50:
            if DEV == "cuda": torch.cuda.synchronize()
            t0 = time.time()
        elif t0 and time.time() - t0 >= a.seconds:
            break
    if n < 51:
        sys.exit(f"stream ended after {n} updates; need at least 51 to time after 50 warm-up steps")
    if DEV == "cuda": torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / (n - 50)
    total = RECIPE["schedule"]["wikipedia_updates"]
    print(json.dumps({"ms_per_update": round(ms, 2), "updates_timed": n - 50, "loss": loss.item(),
                      **environment(), "projected_train_hours": round(total * ms / 3.6e6, 2),
                      "segments": math.ceil(total / RECIPE["boundary_every"]),
                      "minutes_per_segment": round(RECIPE["boundary_every"] * ms / 6e4, 1)}))


def _positive_int(value, label, recipe_file):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        sys.exit(f"{recipe_file} has an invalid {label}: {value}")
    return value


def _chat_config(run_dir):
    """Load model config and context length from RUN/recipe.json when present."""
    recipe_file = run_dir / "recipe.json"
    if not recipe_file.is_file():
        return RECIPE["model"], RECIPE["context"]
    try:
        data = json.loads(recipe_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as err:
        sys.exit(f"{recipe_file} is not valid JSON: {err}")
    if not isinstance(data, dict) or not isinstance(data.get("model"), dict):
        sys.exit(f"{recipe_file} is missing a valid 'model' configuration")
    model_cfg = data["model"]
    vocab_size = _positive_int(model_cfg.get("vocab_size"), "vocab_size", recipe_file)
    if vocab_size < OFFSET:
        sys.exit(f"{recipe_file} has an invalid vocab_size: {vocab_size} (must be at least {OFFSET})")
    max_seq = _positive_int(model_cfg.get("max_seq_len", 256), "max_seq_len", recipe_file)
    embed_dim = _positive_int(model_cfg.get("embed_dim", 384), "embed_dim", recipe_file)
    num_heads = _positive_int(model_cfg.get("num_heads", 6), "num_heads", recipe_file)
    _positive_int(model_cfg.get("num_layers", 6), "num_layers", recipe_file)
    dropout = model_cfg.get("dropout", 0.1)
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1 or not math.isfinite(dropout):
        sys.exit(f"{recipe_file} has an invalid dropout: {dropout}")
    if embed_dim % num_heads != 0:
        sys.exit(
            f"{recipe_file} requires embed_dim ({embed_dim}) to be divisible by num_heads ({num_heads})"
        )
    context = _positive_int(data.get("context", max_seq), "context length", recipe_file)
    if context > max_seq:
        sys.exit(f"{recipe_file} context {context} exceeds model max_seq_len {max_seq}")
    return model_cfg, context


def _chat_reply(model, tok, tok_path, prompt, model_kind, context, tokens, temperature, generator):
    """Generate a single independent reply for `prompt` without carrying prior turn history.

    Callers in `--interactive` mode pass the same `generator` across turns, so `--seed`
    reproduces the one-shot output on the first turn while advancing the generator for later turns.
    """
    ids = [i + OFFSET for i in tok.encode(prompt, add_special_tokens=False).ids]
    vocab_size = model.transformer["wte"].num_embeddings
    for token in ids:
        if not 0 <= token < vocab_size:
            sys.exit(f"tokenizer {tok_path}: input model token ID {token} is outside embedding vocabulary of size {vocab_size}")
    ids = ([BOS, USER] + ids + [EOS, ASSISTANT]) if model_kind == "conversation" else ([BOS] + ids)
    out = []
    for _ in range(tokens):
        x = torch.tensor([ids[-context:]], device=DEV)
        logits = model(x)[0, -1].float()
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            nxt = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator))
        if nxt == EOS:
            break
        if nxt >= OFFSET and tok.id_to_token(nxt - OFFSET) is None:
            sys.exit(f"generated model token ID {nxt} has no corresponding tokenizer ID {nxt - OFFSET} in {tok_path}")
        ids.append(nxt)
        out.append(nxt)
    return tok.decode([i - OFFSET for i in out if i >= OFFSET])


@torch.no_grad()
def cmd_chat(a):
    interactive = getattr(a, "interactive", False)
    prompt = getattr(a, "prompt", None)
    if not math.isfinite(a.temperature) or a.temperature < 0:
        sys.exit("--temperature must be non-negative and finite")
    if a.tokens <= 0:
        sys.exit("--tokens must be positive")
    if not -(1 << 63) <= a.seed <= (1 << 64) - 1:
        sys.exit(
            "--seed must be between "
            "-9223372036854775808 and 18446744073709551615"
        )
    run_dir = Path(a.run)
    tok_path = Path(a.tokenizer)
    if not tok_path.is_file():
        sys.exit(f"tokenizer {tok_path} not found")
    weights_path = run_dir / f"{a.model}-model.pt"
    if not weights_path.is_file():
        sys.exit(f"weights {weights_path} not found")

    model_cfg, context = _chat_config(run_dir)
    from tokenizers import Tokenizer
    try:
        tok = Tokenizer.from_file(str(tok_path))
    except Exception as err:
        sys.exit(f"tokenizer {tok_path} could not be loaded: {err}")

    try:
        model = TinyGPT(**model_cfg)
    except (TypeError, ValueError, RuntimeError) as err:
        sys.exit(f"invalid model configuration in recipe: {err}")
    try:
        model = model.to(DEV)
    except RuntimeError as err:
        sys.exit(f"could not initialize model on {DEV}: {err}")

    try:
        sd = torch.load(weights_path, map_location=DEV, weights_only=True)
    except Exception as err:
        sys.exit(f"weights {weights_path} could not be loaded: {err}")
    if not isinstance(sd, dict) or not sd or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in sd.items()):
        sys.exit(f"weights {weights_path} is not a state dict")
    try:
        model.load_state_dict(sd)
    except RuntimeError as err:
        sys.exit(f"weights {weights_path} do not match the model configuration: {err}")

    model.lm_head.weight = model.transformer["wte"].weight
    model.eval()
    g = torch.Generator(device=DEV).manual_seed(a.seed)
    if not interactive:
        if prompt is None:
            sys.exit("prompt is required unless --interactive is set")
        print(_chat_reply(model, tok, tok_path, prompt, a.model, context, a.tokens, a.temperature, g))
        return
    if prompt is not None:
        print(_chat_reply(model, tok, tok_path, prompt, a.model, context, a.tokens, a.temperature, g), flush=True)
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if line.strip() in ("/exit", "/quit"):
            break
        if not line.strip():
            continue
        print(_chat_reply(model, tok, tok_path, line, a.model, context, a.tokens, a.temperature, g), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    t = s.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    v = s.add_parser("verify", help="check a run or a release against its record")
    v.add_argument("--run", required=True, help="the run directory: chain.jsonl, anchor.json, models")
    v.add_argument("--data", help="the prepared data directory; needed to recompute segments")
    v.add_argument("--segment", type=int, nargs="*", help="recompute these segments (k means boundary k to k+1)")
    v.add_argument("--random", type=int, default=None, help="also recompute this many randomly chosen segments (on a fork, from its own)")
    v.add_argument("--all", action="store_true", help="recompute every segment; on a fork, every segment after the fork point")
    v.add_argument("--weights", help="check that this model file (.pt, .safetensors or FP32 GGUF) is in the record")
    v.add_argument("--tokenizer", help="compare the GGUF tokenizer with tokenizer.json")
    v.add_argument("--tokenizer-data", help="prepared directory with stream manifests for GGUF tokenizer provenance")
    anchored = v.add_mutually_exclusive_group()
    anchored.add_argument("--anchor", help="the timestamped anchor to compare with (default: RUN/anchor.json)")
    anchored.add_argument("--no-anchor", action="store_true", help="only for a run that has no anchor yet")
    v.add_argument("--no-timestamps", action="store_true", help="skip the anchor's RFC 3161 timestamp check")
    fk = s.add_parser("fork", help="fork a run at a boundary without excluded documents")
    fk.add_argument("--run", required=True, help="the source run directory: chain.jsonl and checkpoints")
    fk.add_argument("--data", required=True, help="the prepared data directory the run was trained on")
    fk.add_argument("--at", type=int, required=True, help="the boundary index to fork from")
    fk.add_argument("--exclude-page", nargs="+", required=True,
                    help="Wikipedia page IDs to exclude from later training")
    fk.add_argument("--out", required=True, help="new directory for the fork")
    b = s.add_parser("bench", help="time training updates on this GPU")
    b.add_argument("--data", required=True, help="the prepared data directory")
    b.add_argument("--seconds", type=int, default=600,
                   help="seconds to time after 50 warm-up updates (default: 600)")
    c = s.add_parser("chat", help="generate a completion from a released model")
    c.add_argument("--run", required=True, help="run directory with recipe.json and the *-model.pt files")
    c.add_argument("--tokenizer", required=True, help="tokenizer JSON file (tokenizer.json)")
    c.add_argument("prompt", nargs="?", help="prompt text to continue (optional with --interactive)")
    c.add_argument("-i", "--interactive", action="store_true",
                   help="keep reading prompts from stdin until EOF or /exit")
    c.add_argument("--model", default="conversation", choices=["base", "conversation"],
                   help="model to load (default: conversation)")
    c.add_argument("--tokens", type=int, default=200, help="maximum new tokens to generate (default: 200)")
    c.add_argument("--temperature", type=float, default=0.8,
                   help="sampling temperature; 0 means greedy (default: 0.8)")
    c.add_argument("--seed", type=int, default=0, help="random seed for sampling (default: 0)")
    a = p.parse_args()
    if a.cmd == "chat" and not a.interactive and a.prompt is None:
        p.error("prompt is required unless --interactive is set")
    if a.cmd == "verify" and a.random is not None:
        if a.random < 0:
            sys.exit("--random must not be negative")
        if not a.data:
            _fail_missing_data(Path(a.run))
    {"train": cmd_train, "fork": cmd_fork, "verify": cmd_verify, "bench": cmd_bench, "chat": cmd_chat}[a.cmd](a)


if __name__ == "__main__":
    main()
