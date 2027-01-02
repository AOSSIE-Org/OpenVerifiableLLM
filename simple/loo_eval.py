"""Leave-one-out comparison of an original run and a fork that removed Wikipedia documents.

Loss on the removed documents' own text (every window, exactly as training would see it) versus
control documents from the shared post-fork interval (or one original segment), the weight distance, and
greedy completions for a few prompts. Prints one JSON object.
    python simple/loo_eval.py --data PREP --original RUN --fork FORK [--prompt "3I/ATLAS is"] [--chat-prompt "What is 3I/ATLAS?"]
"""
import argparse
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ovl  # noqa: E402
from data import BOS, EOS, USER, ASSISTANT, OFFSET, stream_arrays  # noqa: E402


def fail(label, message):
    sys.exit(f"{label} run: {message}")


def canonical(value):
    """The JSON form the chain links hash. Python equality treats 0, 0.0 and false as equal; this does not."""
    return json.dumps(value, sort_keys=True)


def read_chain(label, run):
    try:
        chain = ovl.read_chain(run)
    except SystemExit as err:
        fail(label, str(err))
    for i, entry in enumerate(chain):
        if not isinstance(entry, dict):
            fail(label, f"chain entry {i} is not an object")
        for key in ("index", "previous", "kind", "control", "state", "model"):
            if key not in entry:
                fail(label, f"chain entry {i} is missing {key}")
        if not isinstance(entry["kind"], str):
            fail(label, f"chain entry {i} kind is not a string")
        if not isinstance(entry["control"], dict):
            fail(label, f"chain entry {i} control is not an object")
        if not isinstance(entry["state"], str) or not isinstance(entry["model"], str):
            fail(label, f"chain entry {i} state and model must be strings")
    return chain


def check_control(label, index, control):
    if not isinstance(control.get("phase"), str):
        fail(label, f"chain entry {index} control.phase is missing or not a string")
    if not isinstance(control.get("cursor"), int) or isinstance(control.get("cursor"), bool):
        fail(label, f"chain entry {index} control.cursor is missing or not an integer")


def check_data(label, chain, data):
    data = Path(data)
    for phase in ("wikipedia", "conversation"):
        path = data / phase / "stream.json"
        if not path.is_file():
            fail(label, f"{path} not found")
    if not isinstance(chain[0].get("data"), dict):
        fail(label, "chain entry 0 is missing its data mapping")
    recipe = chain[0].get("recipe")
    if not isinstance(recipe, str) or not recipe:
        fail(label, "chain entry 0 is missing its recipe digest")
    try:
        ovl.check_recipe_and_data(chain, data)
    except SystemExit as err:
        fail(label, str(err))


WIKIPEDIA_FILES = ("documents.jsonl", "tokens.u16", "mask.u8")


def check_files(data):
    """Hash the Wikipedia files this script reads against the sha256 table in their stream.json.

    The chain records only the stream.json hashes, so this is what ties the local documents,
    tokens and mask to the chain (the same check as check_prep in fetch.sh)."""
    directory = Path(data) / "wikipedia"
    try:
        files = json.loads((directory / "stream.json").read_text(encoding="utf-8"))["files"]
        table = {f["path"]: f["sha256"] for f in files}
    except (ValueError, KeyError, TypeError) as err:
        sys.exit(f"prepared data: wikipedia/stream.json has no valid files table ({err})")
    for name in WIKIPEDIA_FILES:
        if name not in table:
            sys.exit(f"prepared data: wikipedia/stream.json does not list {name}")
        path = directory / name
        if not path.is_file():
            sys.exit(f"prepared data: {path} not found")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != table[name]:
                sys.exit(f"prepared data: wikipedia/{name} differs from the sha256 in wikipedia/stream.json")


def check_base(label, chain, after=None):
    bases = [(i, e) for i, e in enumerate(chain) if e["kind"] == "base"]
    if len(bases) != 1:
        fail(label, f'chain must have exactly one kind "base" entry, found {len(bases)}')
    index, entry = bases[0]
    check_control(label, index, entry["control"])
    if after is not None and index <= after:
        fail(label, f"base entry {index} must come after the fork entry {after}")
    return entry


def check_unforked(label, chain):
    """The original is the baseline for the control documents, so it must have trained every document."""
    for i, entry in enumerate(chain):
        if entry["kind"] == "fork" or "exclude" in entry["control"]:
            fail(label, f"chain entry {i} excludes documents; the original must be a run that was not forked")


def check_fork(chain):
    label = "fork"
    forks = [(i, e) for i, e in enumerate(chain) if e["kind"] == "fork"]
    if len(forks) != 1:
        fail(label, f'chain must have exactly one kind "fork" entry, found {len(forks)}')
    index, entry = forks[0]
    fork = entry.get("fork")
    if not isinstance(fork, dict) or "from_entry" not in fork:
        fail(label, f"fork entry {index} is missing fork.from_entry")
    k = fork["from_entry"]
    if not isinstance(k, int) or isinstance(k, bool):
        fail(label, f"fork entry {index} fork.from_entry must be an integer")
    if not 0 <= k < len(chain) - 1:
        fail(label, f"fork entry {index} fork.from_entry {k} is out of range for a chain of {len(chain)} entries")
    if index != k + 1:
        fail(label, f"fork entry {index} must be at index {k + 1} for from_entry {k}")
    parent = chain[k]
    control = entry["control"]
    check_control(label, index, control)
    check_control(label, k, parent["control"])
    parent_control = parent["control"]
    if parent_control.get("phase") != "wikipedia":
        fail(label, f"fork entry {index} was not made from a wikipedia boundary")
    if "exclude" in parent_control:
        fail(label, f"fork entry {index} was made from a boundary that already excludes documents")
    if entry["state"] != parent["state"]:
        fail(label, f"fork entry {index} state differs from entry {k}")
    if entry["model"] != parent["model"]:
        fail(label, f"fork entry {index} model differs from entry {k}")
    if "exclude" not in control:
        fail(label, f"fork entry {index} control is missing exclude")
    exclude = control["exclude"]
    if (not isinstance(exclude, dict) or set(exclude) != {"wikipedia"} or
            not isinstance(exclude["wikipedia"], list) or not exclude["wikipedia"]):
        fail(label, f"fork entry {index} control.exclude must be a non-empty wikipedia list of [start, count] pairs")
    for pair in exclude["wikipedia"]:
        if (not isinstance(pair, list) or len(pair) != 2 or
                not all(isinstance(v, int) and not isinstance(v, bool) for v in pair) or pair[1] <= 0):
            fail(label, f"fork entry {index} control.exclude.wikipedia must be a list of [start, count] pairs")
    if len({start for start, _ in exclude["wikipedia"]}) != len(exclude["wikipedia"]):
        fail(label, f"fork entry {index} control.exclude.wikipedia lists a start more than once")
    if canonical(control) != canonical({**parent_control, "exclude": exclude}):
        fail(label, f"fork entry {index} control differs from entry {k} plus the exclude")
    for start, _ in exclude["wikipedia"]:
        if start < parent_control["cursor"]:
            fail(label, f"fork entry {index} excludes a document at {start}, before the cursor {parent_control['cursor']}")
    return k, index, entry


def check_origin(original, fork, k):
    if len(original) < k + 1:
        fail("original", f"chain has {len(original)} entries, fewer than the {k + 1} entries inherited by the fork")
    if [canonical(e) for e in fork[:k + 1]] != [canonical(e) for e in original[:k + 1]]:
        fail("original", f"chain differs from the fork in entries 0..{k} (the fork was not made from this run)")


def load_state(path, label):
    path = Path(path)
    try:
        state = ovl.load_weights(path)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as err:
        fail(label, f"cannot read {path}: {err}")
    if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
        fail(label, f"{path} is not a dictionary of tensors")
    return state


def verified_state(path, entry, label, kind):
    path = Path(path)
    if not path.is_file():
        fail(label, f"{path} not found")
    state = load_state(path, label)
    if ovl.model_digest(state) != entry["model"]:
        fail(label, f"{path} weights differ from the chain's {kind} entry model")
    return state


def build_model(state):
    model = ovl.TinyGPT(**ovl.RECIPE["model"]).to(ovl.DEV)
    model.load_state_dict(state)
    model.lm_head.weight = model.transformer["wte"].weight
    return model.eval()


@torch.no_grad()
def doc_loss(model, tok, mask, d):
    """Mean next-token loss over one document's targets, using the training windows."""
    ctx, total, count = ovl.RECIPE["context"], 0.0, 0
    for start in range(0, d["tokens"], ctx):
        n = min(ctx, d["tokens"] - start)
        a = d["offset"] + start
        y = torch.from_numpy(tok[a:a + n].astype("int64")).to(ovl.DEV)
        prev = BOS if start == 0 else int(tok[a - 1])
        x = torch.cat((torch.tensor([prev], device=ovl.DEV), y[:-1]))[None]
        m = torch.from_numpy(mask[a:a + n] != 0).to(ovl.DEV)
        with torch.autocast(ovl.DEV, dtype=torch.bfloat16, cache_enabled=False):
            losses = F.cross_entropy(model(x)[0].float(), y, reduction="none")
        total += losses[m].sum().item()
        count += int(m.sum())
    return total / max(1, count), count


@torch.no_grad()
def complete(model, tokenizer, prompt, chat, tokens=40):
    ids = [i + OFFSET for i in tokenizer.encode(prompt, add_special_tokens=False).ids]
    ids = ([BOS,USER] + ids + [EOS, ASSISTANT]) if chat else ([BOS] + ids)
    out = []
    for _ in range(tokens):
        x = torch.tensor([ids[-ovl.RECIPE["context"]:]], device=ovl.DEV)
        nxt = int(model(x)[0, -1].float().argmax())  # greedy: deterministic, comparable
        if nxt == EOS:
            break
        ids.append(nxt)
        out.append(nxt)
    return tokenizer.decode([i - OFFSET for i in out if i >= OFFSET])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--original", required=True); p.add_argument("--fork", required=True)
    p.add_argument("--controls", type=int, default=50)
    p.add_argument("--control-scope", choices=("post-fork", "same-segment"), default="post-fork",
                   help="control pool: shared post-fork interval (default), or one removed document's original segment")
    p.add_argument("--prompt", nargs="*", default=["3I/ATLAS is", "The interstellar comet 3I/ATLAS",
                                                   "Oumuamua was the first interstellar object"])
    p.add_argument("--chat-prompt", default="What is 3I/ATLAS?",
                   help="the question asked to the conversation models")
    a = p.parse_args()
    if a.controls <= 0:
        p.error("--controls must be positive")
    original_chain = read_chain("original", a.original)
    fork_chain = read_chain("fork", a.fork)
    check_data("original", original_chain, a.data)
    check_data("fork", fork_chain, a.data)
    k, fork_index, entry = check_fork(fork_chain)
    check_unforked("original", original_chain)
    original_base = check_base("original", original_chain)
    fork_base = check_base("fork", fork_chain, after=fork_index)
    if canonical(fork_base["control"].get("exclude")) != canonical(entry["control"]["exclude"]):
        fail("fork", f"base entry excludes different documents than fork entry {fork_index}")
    check_origin(original_chain, fork_chain, k)
    check_files(a.data)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(a.data) / "tokenizer" / "tokenizer.json"))
    removed = dict(entry["control"]["exclude"]["wikipedia"])
    lo = entry["control"]["cursor"]
    hi = min(original_base["control"]["cursor"], fork_base["control"]["cursor"])  # controls trained by both
    tok, mask = stream_arrays(Path(a.data) / "wikipedia")
    gone, pool = [], []
    with (Path(a.data) / "wikipedia" / "documents.jsonl").open("rb") as f:
        for line in f:
            d = json.loads(line)
            if d["target_start"] in removed:
                # cmd_fork records each removed document as [target_start, targets], and the replay skips that range
                if removed[d["target_start"]] != d["targets"]:
                    fail("fork", f"fork entry {fork_index} excludes [{d['target_start']}, {removed[d['target_start']]}], "
                                 f"but the document at {d['target_start']} has {d['targets']} targets")
                gone.append(d)
            elif lo <= d["target_start"] and d["target_start"] + d["targets"] <= hi and 3000 <= d["targets"] <= 15000:
                pool.append(d)
    unmatched = sorted(removed.keys() - {d["target_start"] for d in gone})
    if unmatched:
        fail("fork", f"fork entry {fork_index} excludes a range at {unmatched[0]}, "
                     "but no document in wikipedia/documents.jsonl starts there")
    if a.control_scope == "same-segment":
        if len(gone) != 1:
            p.error("--control-scope same-segment requires exactly one removed document")
        start, end = gone[0]["target_start"], gone[0]["target_start"] + gone[0]["targets"]
        segments = []
        for i, (left, right) in enumerate(zip(original_chain, original_chain[1:], strict=False)):
            left, right = left["control"], right["control"]
            if left.get("phase") != "wikipedia" or right.get("phase") != "wikipedia":
                continue
            check_control("original", i, left)
            check_control("original", i + 1, right)
            if left["cursor"] <= start < end <= right["cursor"]:
                segments.append((left["cursor"], right["cursor"]))
        if len(segments) != 1:
            p.error("--control-scope same-segment requires the removed document to lie entirely within one original Wikipedia segment")
        lo, hi = segments[0]
        pool = [d for d in pool if lo <= d["target_start"] and d["target_start"] + d["targets"] <= hi]
        if len({canonical(d["identity"]) for d in gone + pool}) != len(gone) + len(pool):
            p.error("--control-scope same-segment requires unique document identities")
    if a.controls > len(pool):
        p.error(f"--controls requested {a.controls}, but only {len(pool)} eligible control documents are available")
    controls = random.Random(1234).sample(pool, a.controls)
    runs = {"original": (Path(a.original), original_chain), "fork": (Path(a.fork), fork_chain)}
    base_entry = {"original": original_base, "fork": fork_base}
    base_states, conversation_states = {}, {}
    for label, (run, chain) in runs.items():
        base_states[label] = verified_state(run / "base-model.pt", base_entry[label], label, "base")
        conversation = run / "conversation-model.pt"
        if conversation.exists():
            finals = [e for e in chain if e["kind"] == "final"]
            if not finals:
                fail(label, f"{conversation} exists but the chain has no final entry")
            conversation_states[label] = verified_state(conversation, finals[-1], label, "final")
    result = {"removed_documents": [d["identity"] for d in gone], "control_documents": len(controls),
              "control_scope": a.control_scope}
    result["provenance"] = {
        "checked": ["original and fork chain.jsonl links",
                    "recipe digest in entry 0 of both chains",
                    "wikipedia/stream.json and conversation/stream.json against entry 0 of both chains",
                    "wikipedia/" + ", ".join(WIKIPEDIA_FILES) + " against wikipedia/stream.json",
                    f"fork entries 0..{k} equal the original's",
                    "original has no fork entry or exclusions",
                    "fork base entry keeps the fork entry's exclusions",
                    "base-model.pt of both runs against their base entries"]
                   + [f"{label} conversation-model.pt against its final entry" for label in conversation_states],
        "not_checked": ["tokenizer/tokenizer.json (recorded in neither the chain nor stream.json)",
                        "anchor.json and timestamps, and the training steps themselves (use ovl.py verify)"]}
    for name, label in (("original_base", "original"), ("fork_base", "fork")):
        model = build_model(base_states[label])
        result[name] = {"removed_loss": [round(doc_loss(model, tok, mask, d)[0], 4) for d in gone],
                        "control_loss_mean": round(sum(doc_loss(model, tok, mask, d)[0] for d in controls) / len(controls), 4),
                        "completions": {q: complete(model, tokenizer, q, chat=False) for q in a.prompt}}
        del model
    for name, label in (("original_conversation", "original"), ("fork_conversation", "fork")):
        if label in conversation_states:
            model = build_model(conversation_states[label])
            result[name] = {"completions": {"chat": complete(model, tokenizer, a.chat_prompt, chat=True)}}
            del model
    ob, fb = base_states["original"], base_states["fork"]
    # Both state dicts are assumed tied: training ties lm_head.weight to transformer.wte.weight and load()
    # above does the same, so each file stores the embedding twice. Skip lm_head.weight so the embedding
    # counts once in both norms. Outputs from before this change counted it twice (see simple/README.md).
    keys = [k for k in ob if k != "lm_head.weight"]
    diff = sum(float((ob[k].float() - fb[k].float()).norm() ** 2) for k in keys) ** 0.5
    norm = sum(float(ob[k].float().norm() ** 2) for k in keys) ** 0.5
    result["base_weight_relative_distance"] = round(diff / norm, 6)
    for name in ("original_base", "fork_base"):
        result[name]["removed_minus_control"] = [round(x - result[name]["control_loss_mean"], 4) for x in result[name]["removed_loss"]]
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
