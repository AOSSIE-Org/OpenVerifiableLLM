"""CPU-only checks of simple/review_ckpt.py using tiny fake runs (no prepared data, no GPU)."""
import contextlib
import hashlib
import io
import json
import os
import pickletools
import zipfile
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "simple"), str(Path(__file__).resolve().parent)]

import torch  # noqa: E402
import review_ckpt  # noqa: E402
from test_ovl import fake_chain, tiny_state, write_chain  # noqa: E402

ovl = review_ckpt.ovl


def run_main(run):
    """Run review_ckpt.main() on RUN and return (exit code, stdout)."""
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["review_ckpt.py", str(run)]), contextlib.redirect_stdout(out):
        try:
            review_ckpt.main()
        except SystemExit as e:
            return e.code, out.getvalue()
    raise AssertionError("main() returned without exiting")


class NothingToReviewTests(unittest.TestCase):
    def test_valid_chain_but_no_files_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_chain(tmp, fake_chain([("initial", tiny_state(0)), ("progress", tiny_state(1)),
                                         ("base", tiny_state(2)), ("final", tiny_state(3))]))
            code, out = run_main(tmp)
        self.assertEqual(out, "")
        self.assertNotIn(code, (0, None))
        self.assertIn("nothing to review", str(code))


def _rewrite_storage_tag(path, device):
    """Rewrite serialized CPU storage tags without changing other pickle data."""
    with zipfile.ZipFile(path, "r") as source:
        members = [(info, source.read(info.filename)) for info in source.infolist()]

    rewritten = 0
    for index, (info, contents) in enumerate(members):
        if info.filename.endswith("/data.pkl"):
            data = bytearray(contents)
            positions = [
                pos for op, arg, pos in pickletools.genops(contents)
                if op.name == "BINUNICODE" and arg == "cpu"
            ]
            replacement = device.encode("utf-8")
            for pos in reversed(positions):
                if data[pos] != ord("X"):
                    raise AssertionError("Unexpected pickle opcode for storage tag")
                data[pos + 1:pos + 5] = len(replacement).to_bytes(4, "little")
                data[pos + 5:pos + 8] = replacement
            rewritten = len(positions)
            members[index] = (info, bytes(data))
            break

    if not rewritten:
        raise AssertionError("No serialized CPU storage tags found")

    temporary = path.with_name(path.name + ".rewrite")
    with zipfile.ZipFile(temporary, "w") as target:
        for info, contents in members:
            target.writestr(info, contents)
    temporary.replace(path)


class CheckpointReviewTests(unittest.TestCase):
    """A real (seeded, untrained) boundary checkpoint: honest input passes, tampered input fails."""

    @classmethod
    def setUpClass(cls):
        model, opt = ovl.fresh()
        cls.ctl = ovl.initial_control()
        cls.entry = {"index": 0, "kind": "initial", "control": cls.ctl, "state": ovl.state_digest(model, opt),
                     "model": ovl.model_digest(model.state_dict()), "previous": None, "time": 0}
        cls.ck = {"control": cls.ctl, "model": model.state_dict(), "opt": opt.state_dict()}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def review(self, ck=None, entry=None):
        torch.save(ck or self.ck, self.run / "ckpt-00000.pt")
        write_chain(self.run, [entry or self.entry])
        code, out = run_main(self.run)
        return code, json.loads(out)

    def test_honest_checkpoint_passes(self):
        code, result = self.review()
        self.assertEqual((code, result["result"], result["problems"]), (0, "PASS", []))

    def test_indexed_cuda_storage_tag_passes_checkpoint_review(self):
        path = self.run / "ckpt-00000.pt"
        torch.save(self.ck, path)
        _rewrite_storage_tag(path, "cuda:1")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        result = json.loads(out)
        self.assertEqual((code, result["result"], result["problems"]), (0, "PASS", []))

    def test_indexed_cuda_storage_tag_passes_model_review(self):
        path = self.run / "base-model.pt"
        torch.save(self.ck["model"], path)
        _rewrite_storage_tag(path, "cuda:12")
        write_chain(self.run, [{**self.entry, "kind": "base"}])
        code, out = run_main(self.run)
        result = json.loads(out)
        self.assertEqual((code, result["result"], result["problems"]), (0, "PASS", []))

    def test_noncanonical_cuda_storage_tag_fails_checkpoint_review(self):
        path = self.run / "ckpt-00000.pt"
        torch.save(self.ck, path)
        _rewrite_storage_tag(path, "cuda:01")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        result = json.loads(out)
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertTrue(any("raw pickle string" in p for p in result["problems"]))

    def test_model_file_alone_is_reviewed_and_passes(self):
        torch.save(self.ck["model"], self.run / "base-model.pt")
        write_chain(self.run, [{**self.entry, "kind": "base"}])
        code, out = run_main(self.run)
        self.assertEqual(code, 0)
        self.assertEqual([json.loads(line)["result"] for line in out.splitlines()], ["PASS"])

    def test_model_file_with_altered_weights_fails(self):
        sd = {k: v.clone() for k, v in self.ck["model"].items()}
        sd[next(iter(sd))].add_(1.0)
        torch.save(sd, self.run / "base-model.pt")
        write_chain(self.run, [{**self.entry, "kind": "base"}])
        code, out = run_main(self.run)
        result = json.loads(out)
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertIn("weights differ from the committed chain entry", result["problems"])

    def test_extra_top_level_key_fails(self):
        code, result = self.review(ck={**self.ck, "extra": torch.zeros(1)})
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertTrue(any(p.startswith("top-level keys") for p in result["problems"]))

    def test_control_that_differs_from_the_chain_fails(self):
        entry = {**self.entry, "control": {**self.ctl, "global_step": 1}}
        code, result = self.review(entry=entry)
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertIn("control differs from chain", result["problems"])

    def test_uncovered_checkpoint_fails(self):
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        torch.save(self.ck, self.run / "ckpt-00001.pt")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        uncovered = next((l for l in lines if l["file"] == "ckpt-00001.pt"), None)
        self.assertIsNotNone(uncovered)
        self.assertEqual(uncovered["result"], "FAIL")
        self.assertIn("file not covered by any chain entry", uncovered["problems"])

    def test_leftover_ckpt_tmp_fails(self):
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        (self.run / "ckpt.tmp").write_bytes(b"leftover temporary data")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        uncovered = next((l for l in lines if l["file"] == "ckpt.tmp"), None)
        self.assertIsNotNone(uncovered)
        self.assertEqual(uncovered["result"], "FAIL")
        self.assertIn("file not covered by any chain entry", uncovered["problems"])

    def test_uncovered_base_model_fails(self):
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        torch.save(self.ck["model"], self.run / "base-model.pt")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        uncovered = next((l for l in lines if l["file"] == "base-model.pt"), None)
        self.assertIsNotNone(uncovered)
        self.assertEqual(uncovered["result"], "FAIL")
        self.assertIn("file not covered by any chain entry", uncovered["problems"])

    def test_uncovered_conversation_model_fails(self):
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        torch.save(self.ck["model"], self.run / "conversation-model.pt")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        uncovered = next((l for l in lines if l["file"] == "conversation-model.pt"), None)
        self.assertIsNotNone(uncovered)
        self.assertEqual(uncovered["result"], "FAIL")
        self.assertIn("file not covered by any chain entry", uncovered["problems"])

    def test_uncovered_arbitrary_pt_file_fails(self):
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        (self.run / "arbitrary.pt").write_bytes(b"not a valid checkpoint")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        uncovered = next((l for l in lines if l["file"] == "arbitrary.pt"), None)
        self.assertIsNotNone(uncovered)
        self.assertEqual(uncovered["result"], "FAIL")
        self.assertIn("file not covered by any chain entry", uncovered["problems"])

    def test_uncovered_file_reported_even_if_checkpoint_validation_fails(self):
        bad_ck = {**self.ck, "model": {k: v.clone() for k, v in self.ck["model"].items()}}
        bad_ck["model"][next(iter(bad_ck["model"]))].add_(1.0)
        torch.save(bad_ck, self.run / "ckpt-00000.pt")
        (self.run / "arbitrary.pt").write_bytes(b"extra")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertNotIn(code, (0, None))
        self.assertIn("weights differ from the chain", str(code))
        uncovered = next((l for l in lines if l["file"] == "arbitrary.pt"), None)
        self.assertIsNotNone(uncovered)
        self.assertEqual(uncovered["result"], "FAIL")

    def test_directory_with_valid_and_uncovered_files(self):
        base_entry = {
            **self.entry,
            "index": 1,
            "kind": "base",
            "previous": hashlib.sha256(json.dumps(self.entry, sort_keys=True).encode()).hexdigest(),
        }
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        torch.save(self.ck["model"], self.run / "base-model.pt")
        uncovered_ckpt = self.run / "ckpt-00002.pt"
        torch.save(self.ck, uncovered_ckpt)
        tmp_bytes = b"leftover temporary data"
        (self.run / "ckpt.tmp").write_bytes(tmp_bytes)
        write_chain(self.run, [self.entry, base_entry])

        code, out = run_main(self.run)
        lines = [json.loads(line) for line in out.splitlines()]
        by_file = {r["file"]: r for r in lines}

        self.assertEqual(code, 1)
        self.assertEqual(len(lines), 4)
        self.assertEqual(set(by_file), {"ckpt-00000.pt", "base-model.pt", "ckpt-00002.pt", "ckpt.tmp"})
        for valid_name in ("ckpt-00000.pt", "base-model.pt"):
            self.assertEqual((by_file[valid_name]["result"], by_file[valid_name]["problems"]), ("PASS", []))

        with uncovered_ckpt.open("rb") as fh:
            ckpt_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        self.assertEqual(by_file["ckpt-00002.pt"]["bytes"], uncovered_ckpt.stat().st_size)
        self.assertEqual(by_file["ckpt-00002.pt"]["sha256"], ckpt_sha)
        self.assertEqual(by_file["ckpt.tmp"]["bytes"], len(tmp_bytes))
        self.assertEqual(by_file["ckpt.tmp"]["sha256"], hashlib.sha256(tmp_bytes).hexdigest())
        for name in ("ckpt-00002.pt", "ckpt.tmp"):
            self.assertEqual(by_file[name]["result"], "FAIL")
            self.assertIn("file not covered by any chain entry", by_file[name]["problems"])

    def test_leftover_model_tmp_files_fail(self):
        for kind, model_name, tmp_name in (
            ("base", "base-model.pt", "base-model.pt.tmp"),
            ("final", "conversation-model.pt", "conversation-model.pt.tmp"),
        ):
            with self.subTest(tmp_name=tmp_name):
                run = self.run / kind
                run.mkdir()
                entry = {**self.entry, "kind": kind}
                torch.save(self.ck["model"], run / model_name)
                tmp_bytes = b"interrupted model write"
                (run / tmp_name).write_bytes(tmp_bytes)
                write_chain(run, [entry])
                code, out = run_main(run)
                by_file = {r["file"]: r for r in (json.loads(line) for line in out.splitlines())}
                self.assertEqual(code, 1)
                self.assertEqual(set(by_file), {model_name, tmp_name})
                self.assertEqual((by_file[model_name]["result"], by_file[model_name]["problems"]), ("PASS", []))
                self.assertEqual(by_file[tmp_name]["result"], "FAIL")
                self.assertEqual(by_file[tmp_name]["problems"], ["file not covered by any chain entry"])
                self.assertEqual(by_file[tmp_name]["bytes"], len(tmp_bytes))
                self.assertEqual(by_file[tmp_name]["sha256"], hashlib.sha256(tmp_bytes).hexdigest())

    def test_recipe_json_passes_and_leftover_recipe_json_tmp_fails(self):
        torch.save(self.ck, self.run / "ckpt-00000.pt")
        (self.run / "recipe.json").write_text("{}", encoding="utf-8")
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        self.assertEqual(code, 0)
        self.assertEqual([json.loads(line)["file"] for line in out.splitlines()], ["ckpt-00000.pt"])

        tmp_bytes = b'{"partial": true'
        (self.run / "recipe.json.tmp").write_bytes(tmp_bytes)
        code, out = run_main(self.run)
        by_file = {r["file"]: r for r in (json.loads(line) for line in out.splitlines())}
        self.assertEqual(code, 1)
        self.assertEqual(set(by_file), {"ckpt-00000.pt", "recipe.json.tmp"})
        self.assertEqual((by_file["ckpt-00000.pt"]["result"], by_file["ckpt-00000.pt"]["problems"]), ("PASS", []))
        self.assertEqual(by_file["recipe.json.tmp"]["result"], "FAIL")
        self.assertEqual(by_file["recipe.json.tmp"]["problems"], ["leftover temporary file"])
        self.assertEqual(by_file["recipe.json.tmp"]["bytes"], len(tmp_bytes))
        self.assertEqual(by_file["recipe.json.tmp"]["sha256"], hashlib.sha256(tmp_bytes).hexdigest())


if __name__ == "__main__":
    unittest.main()
