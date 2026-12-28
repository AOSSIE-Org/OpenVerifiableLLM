"""Fork selection must use the document index committed by the source run."""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import pytest

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
spec = importlib.util.spec_from_file_location("ovl_document_index_tested", ROOT / "simple/ovl.py")
ovl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovl)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def commit_manifest(prep, run):
    chain = ovl.read_chain(run)
    chain[0]["data"]["wikipedia"] = file_hash(prep / "wikipedia/stream.json")
    for i in range(1, len(chain)):
        chain[i]["previous"] = hashlib.sha256(json.dumps(chain[i - 1], sort_keys=True).encode()).hexdigest()
    (run / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain))
    return chain


@pytest.fixture
def fork_case(tmp_path, monkeypatch):
    monkeypatch.setenv("OVL_THREADS", "1")
    monkeypatch.setattr(ovl, "RECIPE", {**ovl.RECIPE, "context": 4, "batch_size": 1,
        "boundary_every": 1, "conversation_epochs": 1,
        "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                  "max_seq_len": 4, "dropout": 0, "attn_impl": "manual"}})
    prep, run = tmp_path / "prep", tmp_path / "original"
    for phase, pages in (("wikipedia", ["101", "202"]), ("conversation", ["303"])):
        directory = prep / phase
        directory.mkdir(parents=True)
        np.tile(np.array([6, 7, 8, 2], dtype="<u2"), len(pages)).tofile(directory / "tokens.u16")
        np.ones(4 * len(pages), dtype="u1").tofile(directory / "mask.u8")
        docs = [{"identity": [phase, page], "offset": 4 * i, "tokens": 4,
                 "target_start": 4 * i, "targets": 4} for i, page in enumerate(pages)]
        (directory / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        files = [{"path": name, "sha256": file_hash(directory / name)}
                 for name in ("documents.jsonl", "tokens.u16", "mask.u8")]
        (directory / "stream.json").write_text(json.dumps({"targets": 4 * len(pages), "files": files}))
    ovl.cmd_train(argparse.Namespace(data=str(prep), out=str(run)))
    chain = ovl.read_chain(run)
    model, _ = ovl.fresh()
    ovl.load_checkpoint(run, chain[0], model)
    args = argparse.Namespace(data=str(prep), run=str(run), out=str(tmp_path / "fork"), at=0,
                              exclude_page=["101"])
    return prep, run, args


def reject_without_output(args, message):
    with (mock.patch.object(ovl, "TIMESTAMP", True),
          mock.patch.object(ovl.stamp, "stamp_entry") as stamp,
          mock.patch.object(ovl.torch, "save", wraps=ovl.torch.save) as save):
        with pytest.raises(SystemExit, match=message):
            ovl.cmd_fork(args)
        stamp.assert_not_called()
        save.assert_not_called()
    out = Path(args.out)
    assert not out.exists()
    assert not (out / "chain.jsonl").exists()
    assert not list(out.glob("ckpt-*.pt"))


@pytest.mark.parametrize(("at", "pages", "ranges"), [
    (0, ["101"], [[0, 4]]),
    (0, ["101", "202"], [[0, 4], [4, 4]]),
    (1, ["202"], [[4, 4]]),
])
def test_valid_committed_index_records_requested_documents(fork_case, at, pages, ranges):
    _, _, args = fork_case
    args.at, args.exclude_page = at, pages
    ovl.cmd_fork(args)
    entry = ovl.read_chain(args.out)[-1]
    assert entry["control"]["exclude"] == {"wikipedia": ranges}
    assert entry["fork"]["documents"] == [["wikipedia", page] for page in pages]


def test_exchanged_identities_fail_before_any_output(fork_case):
    prep, run, args = fork_case
    index = prep / "wikipedia/documents.jsonl"
    frozen = {p: file_hash(p) for p in [*run.glob("*"), *(prep / "wikipedia").iterdir()] if p.is_file()}
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    before = copy.deepcopy(rows)
    rows[0]["identity"], rows[1]["identity"] = rows[1]["identity"], rows[0]["identity"]
    assert [{k: v for k, v in row.items() if k != "identity"} for row in rows] == [
        {k: v for k, v in row.items() if k != "identity"} for row in before]
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ovl.check_recipe_and_data(ovl.read_chain(run), prep)
    reject_without_output(args, r"wikipedia/documents.jsonl.*sha256")
    assert {p: file_hash(p) for p in frozen if p != index} == {p: h for p, h in frozen.items() if p != index}


def test_missing_index_fails_cleanly_before_output(fork_case):
    prep, _, args = fork_case
    (prep / "wikipedia/documents.jsonl").unlink()
    reject_without_output(args, r"wikipedia/documents.jsonl")


def test_deeply_nested_index_fails_cleanly_before_output(fork_case):
    prep, _, args = fork_case
    depth = 10_000
    (prep / "wikipedia/documents.jsonl").write_bytes(b"[" * depth + b"0" + b"]" * depth + b"\n")
    reject_without_output(args, r"^cannot read wikipedia/documents\.jsonl:")


def test_selection_manifest_is_still_committed(fork_case, monkeypatch):
    prep, _, args = fork_case
    check = ovl.check_recipe_and_data

    def replace_after_check(chain, data):
        check(chain, data)
        index = prep / "wikipedia/documents.jsonl"
        rows = [json.loads(line) for line in index.read_text().splitlines()]
        rows[0]["identity"], rows[1]["identity"] = rows[1]["identity"], rows[0]["identity"]
        index.write_text("".join(json.dumps(row) + "\n" for row in rows))
        path = prep / "wikipedia/stream.json"
        manifest = json.loads(path.read_text())
        manifest["files"][0]["sha256"] = file_hash(index)
        path.write_text(json.dumps(manifest))

    monkeypatch.setattr(ovl, "check_recipe_and_data", replace_after_check)
    reject_without_output(args, r"wikipedia/stream.json.*entry 0")


@pytest.mark.parametrize("case", ["unlisted", "missing", "null", "malformed", "nonhex", "uppercase",
                                  "duplicate", "conflicting-duplicate", "name-only"])
def test_invalid_committed_index_metadata_is_rejected(fork_case, case):
    prep, run, args = fork_case
    path = prep / "wikipedia/stream.json"
    manifest = json.loads(path.read_text())
    entry = manifest["files"][0]
    if case == "unlisted":
        manifest["files"].remove(entry)
    elif case == "missing":
        del entry["sha256"]
    elif case in ("duplicate", "conflicting-duplicate"):
        manifest["files"].append({**entry, "sha256": entry["sha256"] if case == "duplicate" else "0" * 64})
    elif case == "name-only":
        entry["name"] = entry.pop("path")
    else:
        entry["sha256"] = {"null": None, "malformed": "invalid", "nonhex": "g" * 64,
                           "uppercase": entry["sha256"].upper()}[case]
    path.write_text(json.dumps(manifest))
    # This source commits to the malformed metadata, so the manifest commitment itself passes.
    chain = commit_manifest(prep, run)
    ovl.check_recipe_and_data(chain, prep)
    if case in ("null", "malformed", "nonhex", "uppercase"):
        reject_without_output(args, r"wikipedia/documents.jsonl sha256 mismatch")
    else:
        reject_without_output(args, r"wikipedia/stream.json.*documents.jsonl")


def test_already_encountered_document_is_still_rejected(fork_case):
    _, _, args = fork_case
    args.at = 1
    reject_without_output(args, "page 101 was already trained")


def test_index_mismatch_precedes_already_trained_decision(fork_case):
    prep, _, args = fork_case
    args.at = 1
    index = prep / "wikipedia/documents.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[-1]["identity"][1] = "999"
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    reject_without_output(args, r"wikipedia/documents.jsonl sha256 mismatch")


@pytest.mark.parametrize("size", [(1 << 24) - 1, 1 << 24, (1 << 24) + 1])
def test_complete_row_size_matches_pinned_preparation(fork_case, size):
    prep, run, args = fork_case
    index = prep / "wikipedia/documents.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[0]["identity"].append("")
    rows[0]["identity"][-1] = "a" * (size - len(json.dumps(rows[0]).encode()) - 1)
    content = json.dumps(rows[0]).encode() + b"\n"
    assert len(content) == size
    index.write_bytes(content + json.dumps(rows[1]).encode() + b"\n")
    path = prep / "wikipedia/stream.json"
    manifest = json.loads(path.read_text())
    manifest["files"][0]["sha256"] = file_hash(index)
    path.write_text(json.dumps(manifest))
    commit_manifest(prep, run)
    if size > 1 << 24:
        reject_without_output(args, "document index row exceeds 16 MiB")
    else:
        ovl.cmd_fork(args)
        assert ovl.read_chain(args.out)[-1]["control"]["exclude"] == {"wikipedia": [[0, 4]]}


def test_selection_uses_the_bytes_that_were_hashed(fork_case):
    prep, _, args = fork_case
    index = prep / "wikipedia/documents.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[0]["identity"], rows[1]["identity"] = rows[1]["identity"], rows[0]["identity"]
    changed = "".join(json.dumps(row) + "\n" for row in rows).encode()
    real_open = Path.open
    reads = 0

    @contextmanager
    def change_after_read(path, *args, **kwargs):
        nonlocal reads
        with real_open(path, *args, **kwargs) as f:
            yield f
        if path == index and args == ("rb",):
            reads += 1
            if reads == 1:
                with real_open(index, "wb") as f:
                    f.write(changed)

    with mock.patch.object(Path, "open", change_after_read):
        ovl.cmd_fork(args)
    entry = ovl.read_chain(args.out)[-1]
    assert entry["control"]["exclude"] == {"wikipedia": [[0, 4]]}
