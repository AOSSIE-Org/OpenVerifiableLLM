"""CPU-only checks of simple/review_ckpt.py using tiny fake runs (no prepared data, no GPU)."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "simple"), str(Path(__file__).resolve().parent)]

import torch  # noqa: E402
import review_ckpt  # noqa: E402
from test_ovl import fake_chain, link, tiny_state, write_chain  # noqa: E402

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

    def test_duplicate_zip_members_fail(self):
        path = self.run / "ckpt-00000.pt"
        torch.save(self.ck, path)

        # Append an existing member name to create a duplicate ZIP entry.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "a") as archive:
                member = archive.namelist()[0]
                archive.writestr(member, archive.read(member))

        write_chain(self.run, [self.entry])
        code, out = run_main(self.run)
        result = json.loads(out)

        self.assertEqual((code, result["result"]), (1, "FAIL"))
        self.assertTrue(
            any("Duplicate ZIP member names" in p for p in result["problems"])
        )

    def test_nonfinite_optimizer_learning_rates_fail(self):
        for lr in (float("nan"), float("inf")):
            with self.subTest(lr=lr):
                opt = {
                    **self.ck["opt"],
                    "param_groups": [
                        {
                            **self.ck["opt"]["param_groups"][0],
                            "lr": lr,
                        }
                    ],
                }
                ck = {**self.ck, "opt": opt}

                code, result = self.review(ck=ck)

                self.assertEqual((code, result["result"]), (1, "FAIL"))
                self.assertIn("optimizer learning rate", result["problems"])

    def test_malformed_checkpoint_does_not_prevent_later_review(self):
        # Create a second, correctly linked chain entry.
        control = {**self.ctl, "global_step": 1}
        second_entry = {
            **self.entry,
            "index": 1,
            "control": control,
            "previous": link(self.entry),
        }

        # First checkpoint is malformed; second is valid.
        (self.run / "ckpt-00000.pt").write_bytes(b"not a valid checkpoint")
        torch.save(
            {**self.ck, "control": control},
            self.run / "ckpt-00001.pt",
        )
        write_chain(self.run, [self.entry, second_entry])

        code, out = run_main(self.run)
        results = [json.loads(line) for line in out.splitlines()]

        self.assertEqual(code, 1)
        self.assertEqual(len(results), 2)
        self.assertEqual(
            [result["file"] for result in results],
            ["ckpt-00000.pt", "ckpt-00001.pt"],
        )
        self.assertEqual(
            [result["result"] for result in results],
            ["FAIL", "PASS"],
        )


if __name__ == "__main__":
    unittest.main()
