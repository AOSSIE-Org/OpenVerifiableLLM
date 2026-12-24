"""Regression tests for simple/ovl.py zero-check verification vulnerability.

Tests that:
1. An invocation of `simple/ovl.py verify` with no check options (zero checks performed)
   does not report PASS, exits nonzero, and records result: FAIL in local-verifications.jsonl.
2. Invoking with `--all` or `--segment` without `--data` does not report PASS and exits nonzero.
3. Legitimate verification paths (e.g. valid matching weights) still pass and exit 0.
4. Mismatched weights fail and exit nonzero.
"""

import json
from pathlib import Path
import tempfile
import unittest

from verify_helpers import run_verify, setup_run, setup_run_with_weights


class SimpleVerifyZeroCheckTests(unittest.TestCase):
    def test_zero_checks_fails_closed(self):
        """Zero checks invocation must not report PASS, must exit nonzero, and must record FAIL in report."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)
            code, out, err = run_verify(d)

            # 1. Must not report PASS
            self.assertNotIn("verify PASS", out, "Zero-check invocation must not report 'verify PASS'")
            self.assertIn("verify FAIL", out, "Zero-check invocation should report 'verify FAIL'")

            # 2. Must exit nonzero
            self.assertNotEqual(code, 0, "Zero-check invocation must exit with a nonzero code")

            # 3. Records a failure accurately in verification report
            verif_file = d / "local-verifications.jsonl"
            self.assertTrue(verif_file.exists(), "local-verifications.jsonl must exist")
            lines = verif_file.read_text().splitlines()
            self.assertTrue(len(lines) > 0, "local-verifications.jsonl must contain records")
            last_record = json.loads(lines[-1])
            self.assertEqual(last_record.get("result"), "FAIL", "Verification record result must be FAIL")
            self.assertEqual(len(last_record.get("checks", [])), 0, "Checks array must be empty")

    def test_all_flag_without_data_fails_closed(self):
        """Invoking --all without --data records FAIL and exits nonzero before replay."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)
            code, out, err = run_verify(d, ["--all"])

            self.assertNotIn("verify PASS", out, "--all without --data must not report PASS")
            self.assertIn("verify FAIL", out, "--all without --data must report FAIL")
            self.assertNotEqual(code, 0, "--all without --data must exit nonzero")
            self.assertIn("need --data", err)

            verif_file = d / "local-verifications.jsonl"
            last_record = json.loads(verif_file.read_text().splitlines()[-1])
            self.assertEqual(last_record.get("result"), "FAIL")
            self.assertEqual(last_record.get("checks"), [])

    def test_segment_flag_without_data_fails_closed(self):
        """Invoking --segment without --data records FAIL and exits nonzero before replay."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)
            code, out, err = run_verify(d, ["--segment", "0"])

            self.assertNotEqual(code, 0, "--segment without --data must exit nonzero")
            self.assertNotIn("verify PASS", out)
            self.assertIn("verify FAIL", out)
            self.assertIn("need --data", err)

            verif_file = d / "local-verifications.jsonl"
            last_record = json.loads(verif_file.read_text().splitlines()[-1])
            self.assertEqual(last_record.get("result"), "FAIL")
            self.assertEqual(last_record.get("checks"), [])

    def test_legitimate_weights_verification_passes(self):
        """Legitimate verification with matching weights passes and exits 0."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            weights_file = setup_run_with_weights(d)
            code, out, err = run_verify(d, ["--weights", str(weights_file)])
            self.assertEqual(code, 0, f"Matching weights should pass. out: {out}, err: {err}")
            self.assertIn("verify PASS: 1 checks", out)

            verif_file = d / "local-verifications.jsonl"
            last_record = json.loads(verif_file.read_text().splitlines()[-1])
            self.assertEqual(last_record.get("result"), "PASS")
            self.assertEqual(len(last_record.get("checks")), 1)
            self.assertTrue(last_record["checks"][0].get("match"))

    def test_legitimate_weights_mismatch_fails(self):
        """Weights verification with mismatched weights fails and exits nonzero."""
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)

            sd = {"mismatch.weight": torch.randn(2, 2)}
            weights_file = d / "wrong_weights.pt"
            torch.save(sd, weights_file)

            code, out, err = run_verify(d, ["--weights", str(weights_file)])
            self.assertNotEqual(code, 0, "Mismatched weights must exit nonzero")
            self.assertIn("verify FAIL", out)

            verif_file = d / "local-verifications.jsonl"
            last_record = json.loads(verif_file.read_text().splitlines()[-1])
            self.assertEqual(last_record.get("result"), "FAIL")
            self.assertEqual(len(last_record.get("checks")), 1)
            self.assertFalse(last_record["checks"][0].get("match"))


    def test_anchored_verify_passes_without_segment_selectors(self):
        """Anchor-only verification without segment flags remains valid and passes."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d, anchored=True)
            code, out, err = run_verify(d, anchored=True)
            self.assertEqual(code, 0, f"Anchor-only verify should pass. out: {out}, err: {err}")
            self.assertIn("verify PASS: 1 checks", out)

    def test_anchored_segment_selectors_without_data_fail_closed(self):
        """Requesting --segment, --all, or --random without --data records FAIL before anchor/replay checks."""
        for flags in (["--segment", "0"], ["--segment"], ["--all"], ["--random", "0"], ["--random", "1"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                setup_run(d, anchored=True)
                code, out, err = run_verify(d, flags, anchored=True)
                self.assertNotEqual(code, 0, f"{flags} without --data must exit nonzero")
                self.assertNotIn("verify PASS", out, f"{flags} without --data must not report PASS")
                self.assertNotIn("chain head MATCH", out, f"{flags} without --data must fail before anchor checks")
                self.assertIn("verify FAIL", out, f"{flags} without --data must report FAIL")
                self.assertIn("need --data", err, f"{flags} should explain that --data is required")
                verif_file = d / "local-verifications.jsonl"
                last_record = json.loads(verif_file.read_text().splitlines()[-1])
                self.assertEqual(last_record.get("result"), "FAIL")
                self.assertEqual(last_record.get("checks"), [])

    def test_negative_random_fails(self):
        """A negative --random count fails cleanly with the #381 message."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)
            code, out, err = run_verify(d, ["--random", "-1"])
            self.assertNotEqual(code, 0)
            self.assertIn("--random must not be negative", err)


if __name__ == "__main__":
    unittest.main()
