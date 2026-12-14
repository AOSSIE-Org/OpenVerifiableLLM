"""CPU-only checks of simple/review_ckpt.py using tiny fake runs (no prepared data, no GPU)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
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

    def test_malformed_checkpoints_get_a_fail_line(self):
        ck, ctl, opt = self.ck, self.ctl, self.ck["opt"]
        for bad in (["control", "model", "opt"], {**ck, 1: 2}, {**ck, "control": []}, {**ck, "model": []},
                    {**ck, "opt": []}, {**ck, "opt": {**opt, "param_groups": [{}]}},
                    {**ck, "control": {**ctl, "global_step": torch.zeros(1)}},
                    {**ck, "control": {**ctl, "exclude": {"wikipedia": 5}}}):
            code, result = self.review(ck=bad)
            self.assertEqual((code, result["result"]), (1, "FAIL"))

    def test_false_where_the_chain_has_0_fails(self):  # they are equal, so only the type check sees it
        for field, good, bad, problem in (("epoch", 0, False, "control fields"), ("pos", [0, 0], [False, 0], "control values"),
                                          ("exclude", {"wikipedia": [[0, 1]]}, {"wikipedia": [[False, 1]]}, "exclude field")):
            entry = {**self.entry, "control": {**self.ctl, field: good}}
            code, result = self.review(ck={**self.ck, "control": {**self.ctl, field: bad}}, entry=entry)
            self.assertEqual((code, result["result"], result["problems"]), (1, "FAIL", [problem]))

    def test_an_unreadable_file_does_not_stop_the_review(self):
        torch.save(self.ck["model"], self.run / "base-model.pt")
        write_chain(self.run, [{**self.entry, "kind": "base"}])
        for data in (b"", b"not a zip", (self.run / "base-model.pt").read_bytes()[:-1000]):
            (self.run / "ckpt-00000.pt").write_bytes(data)
            code, out = run_main(self.run)
            self.assertEqual((code, [json.loads(line)["result"] for line in out.splitlines()]), (1, ["FAIL", "PASS"]))

    def test_repeated_zip_member_fails(self):
        for file, obj, kind in (("ckpt-00000.pt", self.ck, "initial"), ("base-model.pt", self.ck["model"], "base")):
            path = self.run / file
            torch.save(obj, path)
            with zipfile.ZipFile(path, "a") as z:
                name = next(n for n in z.namelist() if n.endswith("/data.pkl"))
                data = z.read(name)
                with self.assertWarns(UserWarning):  # zipfile: "Duplicate name"
                    z.writestr(name, data)
            write_chain(self.run, [{**self.entry, "kind": kind}])
            code, out = run_main(self.run)
            self.assertEqual(code, 1)
            self.assertTrue(json.loads(out)["problems"][0].startswith("unexpected zip members"))
            path.unlink()

    def test_extra_top_level_key_fails(self):
        code, result = self.review(ck={**self.ck, "extra": torch.zeros(1)})
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertTrue(any(p.startswith("top-level keys") for p in result["problems"]))

    def test_control_that_differs_from_the_chain_fails(self):
        entry = {**self.entry, "control": {**self.ctl, "global_step": 1}}
        code, result = self.review(entry=entry)
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertIn("control differs from chain", result["problems"])


if __name__ == "__main__":
    unittest.main()
