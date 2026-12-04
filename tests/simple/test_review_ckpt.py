"""CPU-only checks of simple/review_ckpt.py using tiny fake runs (no prepared data, no GPU)."""
import contextlib
import io
import json
import os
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

    def test_extra_top_level_key_fails(self):
        code, result = self.review(ck={**self.ck, "extra": torch.zeros(1)})
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertTrue(any(p.startswith("top-level keys") for p in result["problems"]))

    def test_control_that_differs_from_the_chain_fails(self):
        entry = {**self.entry, "control": {**self.ctl, "global_step": 1}}
        code, result = self.review(entry=entry)
        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertIn("control differs from chain", result["problems"])

    def test_duplicate_zip_data_pkl_bytes_param_groups_bool_and_nondict_fail(self):
        import copy
        import zipfile
        p = self.run / "ckpt-00000.pt"
        torch.save(self.ck, p)
        with zipfile.ZipFile(p, "r") as zr:
            pkl_name = next(n for n in zr.namelist() if n.endswith("/data.pkl"))
            clean_pkl = zr.read(pkl_name)
        ck_dirty = copy.deepcopy(self.ck)
        ck_dirty["opt"]["param_groups"][0]["lr"] = 999.0
        ck_dirty["opt"]["param_groups"][0]["decoupled_weight_decay"] = b"SECRET_BYTES"
        torch.save(ck_dirty, p)
        with zipfile.ZipFile(p, "a") as za:
            za.writestr(pkl_name, clean_pkl)
        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        res = json.loads(out)
        self.assertEqual((code, res["result"]), (1, "FAIL"))
        self.assertIn("duplicate zip members", res["problems"])

        # Raw bytes in param_groups even without duplicate ZIP fail cleanly
        code_g, res_g = self.review(ck=ck_dirty)
        self.assertEqual((code_g, res_g["result"]), (1, "FAIL"))

        # Bool values in CONTROL / exclude fail
        ck_bool = {**self.ck, "control": {**self.ctl, "epoch": False}}
        code_b, res_b = self.review(ck=ck_bool)
        self.assertEqual((code_b, res_b["result"]), (1, "FAIL"))

        # Non-dict .pt fails cleanly instead of AttributeError
        torch.save(["control", "model", "opt"], p)
        code_n, out_n = run_main(self.run)
        self.assertEqual((code_n, json.loads(out_n)["result"]), (1, "FAIL"))


if __name__ == "__main__":
    unittest.main()
