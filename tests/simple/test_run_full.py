"""Real run_full.sh completion/recovery decisions with tiny CPU training."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest
from tokenizers import Tokenizer, models

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "simple/run_full.sh"
pytestmark = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="needs POSIX Bash")


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("run-full")
    prep, binary = root / "prep", root / "bin"
    (prep / "tokenizer").mkdir(parents=True)
    # Cover the tiny model's 32 vocabulary entries minus its 5 control tokens.
    vocab = {"[UNK]": 0, "word": 1, **{f"word{i}": i for i in range(2, 32 - 5)}}
    Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")).save(
        str(prep / "tokenizer/tokenizer.json"))
    for name in ("preparation.json", "tokenizer/tokenizer-manifest.json"):
        (prep / name).write_text('{"synthetic_fixture": true}')
    for phase in ("wikipedia", "conversation"):
        directory = prep / phase
        directory.mkdir()
        ids = [6, 7, 8, 9, 10, 6, 8, 2] if phase == "wikipedia" else [3, 11, 2, 4, 6, 7, 8, 2]
        mask = [1] * 8 if phase == "wikipedia" else [0] * 4 + [1] * 4
        np.array(ids * 3, dtype="<u2").tofile(directory / "tokens.u16")
        np.array(mask * 3, dtype="u1").tofile(directory / "mask.u8")
        source = hashlib.sha256(b"synthetic run_full regression").hexdigest()
        docs = [{"identity": [source, str(i + 1), "1"], "offset": 8 * i, "tokens": 8,
                 "target_start": sum(mask) * i, "targets": sum(mask)} for i in range(3)]
        (directory / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        files = [{"path": name, "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest()}
                 for name in ("documents.jsonl", "tokens.u16", "mask.u8")]
        (directory / "stream.json").write_text(json.dumps({"targets": sum(mask) * 3, "files": files,
                        "tokenizer_sha256": hashlib.sha256((prep / "tokenizer/tokenizer.json").read_bytes()).hexdigest()}))
    binary.mkdir()
    # Route only the recipe/hardware environment. The CLI, reader, training, writer,
    # verifier and chat handlers all execute the checkout's production code.
    worker = root / "python.py"
    worker.write_text('''import hashlib, json, os, sys
from pathlib import Path
args = sys.argv[1:]
if args[0] == "--hash":
    for name in args[1:]:
        with open(name, "rb") as f:
            print(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {name}")
elif args[0] == "simple/ovl.py":
    with open(os.environ["OVL_TEST_LOG"], "a") as f:
        f.write(json.dumps(args) + "\\n")
    sys.path.insert(0, str(Path(os.environ["OVL_TEST_REPO"]) / "simple"))
    import ovl
    ovl.RECIPE.update(context=4, batch_size=1, boundary_every=2, conversation_epochs=2,
        model=dict(vocab_size=32, embed_dim=8, num_heads=2, num_layers=1,
                   max_seq_len=4, dropout=0, attn_impl="manual"))
    sys.argv = args
    ovl.main()
else:
    os.execv(sys.executable, [sys.executable, *args])
''')
    for name in ("python", "python3", "sha256sum"):
        suffix = " --hash" if name == "sha256sum" else ""
        path = binary / name
        path.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(worker))}{suffix} \"$@\"\n")
        path.chmod(0o755)
    for name, body in (("pip", "exit 0"), ("aria2c", "exit 99"), ("nvidia-smi", "echo 'CPU fixture'")):
        path = binary / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    env = {**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"],
           "OVL_TEST_REPO": str(ROOT), "OVL_TEST_LOG": str(root / "baseline.log"),
           "OVL_DEVICE": "cpu", "OVL_TIMESTAMP": "0", "OVL_THREADS": "1", "OVL_LOADER": "fast"}
    env.pop("OVL_BOUNDARY_EVERY", None)
    baseline = root / "baseline"
    subprocess.run([str(binary / "python"), "simple/ovl.py", "train", "--data", str(prep),
                    "--out", str(baseline)], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    return prep, baseline, env


def run_shell(tmp_path, fixture, state):
    prep, baseline, env = fixture
    work, run = tmp_path, tmp_path / "run"
    if state in ("new", "empty"):
        run.mkdir()
        if state == "empty":
            (run / "chain.jsonl").touch()
    else:
        shutil.copytree(baseline, run)
    (run / "keep.txt").write_text("existing run artifact\n")
    chain = run / "chain.jsonl"
    if state in ("incomplete", "orphan"):
        chain.write_bytes(b"".join(chain.read_bytes().splitlines(keepends=True)[:-1]))
        if state == "incomplete":
            (run / "conversation-model.pt").unlink()
            (run / "ckpt-00009.pt").unlink()
    elif state == "missing-model":
        (run / "conversation-model.pt").unlink()
    elif state == "malformed":
        chain.write_text('{"index":')
    elif state == "broken-link":
        rows = [json.loads(line) for line in chain.read_text().splitlines()]
        rows[-1]["previous"] = "0" * 64
        chain.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif state == "invalid-entry":
        chain.write_text('[]\n')
    elif state == "bad-weights":
        # A valid model that matches only an initial/progress state fails released-weight verification.
        import torch
        ck = torch.load(run / "ckpt-00001.pt", weights_only=True)
        torch.save(ck["model"], run / "conversation-model.pt")
    elif state == "bad-checkpoint":
        chain.write_bytes(b"".join(chain.read_bytes().splitlines(keepends=True)[:-1]))
        (run / "conversation-model.pt").unlink()
        (run / "ckpt-00008.pt").write_bytes(b"damaged checkpoint")
    old = {p.name: p.read_bytes() for p in run.iterdir() if p.is_file()}
    prefix = chain.read_bytes() if chain.exists() else b""
    if state == "unreadable":
        chain.chmod(0)
    prep_id = re.search(r"^PREP_ID=(\w+)$", SCRIPT.read_text(), re.M)[1]
    shutil.copytree(prep, work / "hf/prepared" / prep_id)
    (work / "bench.json").write_text('{"fixture": true}')
    log = work / "calls.jsonl"
    try:
        result = subprocess.run([shutil.which("bash"), "-x", str(SCRIPT)], cwd=ROOT,
                                env={**env, "WORK": str(work), "OVL_TEST_LOG": str(log)},
                                capture_output=True, text=True, timeout=60)
    finally:
        if state == "unreadable":
            chain.chmod(0o600)
    calls = [json.loads(line)[1] for line in log.read_text().splitlines()] if log.exists() else []
    return result, calls, run, old, prefix


@pytest.mark.parametrize(("state", "train", "verify", "success"), [
    ("new", True, True, True), ("empty", True, True, True),
    ("incomplete", True, True, True), ("orphan", True, True, True),
    ("complete", False, True, True), ("missing-model", False, True, False),
    ("malformed", False, False, False), ("broken-link", False, False, False),
    ("invalid-entry", False, False, False), ("bad-weights", False, True, False),
    ("bad-checkpoint", True, False, False),
])
def test_completion_and_failure_propagation(tmp_path, fixture, state, train, verify, success):
    result, calls, run, old, prefix = run_shell(tmp_path, fixture, state)
    assert ("train" in calls) == train, result.stdout + result.stderr
    assert ("verify" in calls) == verify, result.stdout + result.stderr
    assert (result.returncode == 0) == success, result.stdout + result.stderr
    assert ("done:" in result.stdout) == success
    for name, data in old.items():
        if success and state in ("new", "empty", "incomplete", "orphan") and name in (
                "chain.jsonl", "ckpt-00009.pt", "conversation-model.pt"):
            continue  # only the uncommitted tail may be replaced/appended during recovery
        assert (run / name).read_bytes() == data, name
    if success:
        assert (run / "chain.jsonl").read_bytes().startswith(prefix)
        rows = [json.loads(line) for line in (run / "chain.jsonl").read_text().splitlines()]
        assert len(rows) == 10 and rows[-1]["control"]["global_step"] == 12
        assert sum(row["kind"] == "final" for row in rows) == 1
        assert "verify PASS" in result.stdout
    if state == "missing-model":
        assert "weights file" in result.stdout and "not found" in result.stdout


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs enforced POSIX file permissions")
def test_unreadable_chain_fails_before_training_or_verification(tmp_path, fixture):
    result, calls, run, old, _ = run_shell(tmp_path, fixture, "unreadable")
    assert result.returncode != 0
    assert "train" not in calls and "verify" not in calls
    assert "Permission denied" in result.stderr
    assert all((run / name).read_bytes() == data for name, data in old.items())
