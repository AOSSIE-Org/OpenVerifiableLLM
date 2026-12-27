"""Regression tests for simple/ovl.py zero-check verification vulnerability.

Tests that:
1. An invocation of `simple/ovl.py verify` with no check options (zero checks performed)
   does not report PASS, exits nonzero, and records result: FAIL in local-verifications.jsonl.
2. Invoking with `--all` or `--segment` without `--data` does not report PASS and exits nonzero.
3. Legitimate verification paths (e.g. valid matching weights) still pass and exit 0.
4. Mismatched weights fail and exit nonzero.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "simple-run"
PYTHON = sys.executable


class SimpleVerifyZeroCheckTests(unittest.TestCase):
    def _setup_run_dir(self, dest):
        if FIXTURE_DIR.exists() and (FIXTURE_DIR / "chain.jsonl").exists():
            shutil.copytree(FIXTURE_DIR, dest, dirs_exist_ok=True)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            e0 = {"index": 0, "kind": "initial", "state": "0" * 64, "model": "0" * 64, "previous": None}
            h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
            e1 = {"index": 1, "kind": "final", "state": "1" * 64, "model": "1" * 64, "previous": h0}
            (dest / "chain.jsonl").write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n")

    def _run_verify(self, run_dir, extra_args=None):
        cmd = [PYTHON, str(ROOT / "simple" / "ovl.py"), "verify", "--run", str(run_dir), "--no-anchor"]
        if extra_args:
            cmd.extend(extra_args)
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{ROOT / 'simple'}"
        env["OVL_DEVICE"] = "cpu"
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return res.returncode, res.stdout, res.stderr

    def test_zero_checks_fails_closed(self):
        """Zero checks invocation must not report PASS, must exit nonzero, and must record FAIL in report."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._setup_run_dir(d)
            code, out, err = self._run_verify(d)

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
            self._setup_run_dir(d)
            code, out, err = self._run_verify(d, ["--all"])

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
            self._setup_run_dir(d)
            code, out, err = self._run_verify(d, ["--segment", "0"])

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
        import torch
        sys.path.insert(0, str(ROOT / "simple"))
        from ovl import model_digest

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._setup_run_dir(d)

            # Create weights matching the terminal entry in chain.jsonl
            sd = {"linear.weight": torch.randn(4, 4)}
            weights_file = d / "weights.pt"
            torch.save(sd, weights_file)
            digest = model_digest(sd)

            chain_lines = (d / "chain.jsonl").read_text().splitlines()
            last_entry = json.loads(chain_lines[-1])
            last_entry["model"] = digest
            chain_lines[-1] = json.dumps(last_entry)
            (d / "chain.jsonl").write_text("\n".join(chain_lines) + "\n")

            code, out, err = self._run_verify(d, ["--weights", str(weights_file)])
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
            self._setup_run_dir(d)

            sd = {"mismatch.weight": torch.randn(2, 2)}
            weights_file = d / "wrong_weights.pt"
            torch.save(sd, weights_file)

            code, out, err = self._run_verify(d, ["--weights", str(weights_file)])
            self.assertNotEqual(code, 0, "Mismatched weights must exit nonzero")
            self.assertIn("verify FAIL", out)

            verif_file = d / "local-verifications.jsonl"
            last_record = json.loads(verif_file.read_text().splitlines()[-1])
            self.assertEqual(last_record.get("result"), "FAIL")
            self.assertEqual(len(last_record.get("checks")), 1)
            self.assertFalse(last_record["checks"][0].get("match"))


    def _setup_anchored_run_dir(self, dest):
        dest.mkdir(parents=True, exist_ok=True)
        e0 = {"index": 0, "kind": "initial", "control": {"global_step": 0},
              "state": "0" * 64, "model": "0" * 64, "previous": None}
        h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
        e1 = {"index": 1, "kind": "final", "control": {"global_step": 1},
              "state": "1" * 64, "model": "1" * 64, "previous": h0}
        h1 = hashlib.sha256(json.dumps(e1, sort_keys=True).encode()).hexdigest()
        (dest / "chain.jsonl").write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n")
        (dest / "anchor.json").write_text(json.dumps({
            "chain_entries": 2, "chain_head_index": 1, "chain_head_sha256": h1,
        }))

    def _run_anchored_verify(self, run_dir, extra_args=None):
        cmd = [
            PYTHON, str(ROOT / "simple" / "ovl.py"), "verify",
            "--run", str(run_dir), "--anchor", str(run_dir / "anchor.json"), "--no-timestamps",
        ]
        if extra_args:
            cmd.extend(extra_args)
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{ROOT / 'simple'}"
        env["OVL_DEVICE"] = "cpu"
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        return res.returncode, res.stdout, res.stderr

    def test_anchored_verify_passes_without_segment_selectors(self):
        """Anchor-only verification without segment flags remains valid and passes."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._setup_anchored_run_dir(d)
            code, out, err = self._run_anchored_verify(d)
            self.assertEqual(code, 0, f"Anchor-only verify should pass. out: {out}, err: {err}")
            self.assertIn("verify PASS: 1 checks", out)

    def test_anchored_segment_selectors_without_data_fail_closed(self):
        """Requesting --segment, --all, or --random without --data records FAIL before anchor/replay checks."""
        for flags in (["--segment", "0"], ["--segment"], ["--all"], ["--random", "0"], ["--random", "1"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                self._setup_anchored_run_dir(d)
                code, out, err = self._run_anchored_verify(d, flags)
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
            self._setup_run_dir(d)
            code, out, err = self._run_verify(d, ["--random", "-1"])
            self.assertNotEqual(code, 0)
            self.assertIn("--random must not be negative", err)

    def _setup_weights_run(self, run_dir):
        import torch
        sys.path.insert(0, str(ROOT / "simple"))
        from ovl import model_digest

        self._setup_run_dir(run_dir)
        sd = {"linear.weight": torch.randn(4, 4)}
        weights_file = run_dir / "weights.pt"
        wrong_weights = run_dir / "wrong.pt"
        torch.save(sd, weights_file)
        torch.save({"linear.weight": sd["linear.weight"] + 1.0}, wrong_weights)
        chain_lines = (run_dir / "chain.jsonl").read_text().splitlines()
        last_entry = json.loads(chain_lines[-1])
        last_entry["model"] = model_digest(sd)
        chain_lines[-1] = json.dumps(last_entry)
        (run_dir / "chain.jsonl").write_text("\n".join(chain_lines) + "\n")
        return weights_file, wrong_weights

    def test_report_flag_writes_to_custom_file_for_pass_and_fail(self):
        """--report writes PASS and FAIL reports to the specified path without modifying RUN."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "run"
            weights_file, wrong_weights = self._setup_weights_run(d)
            custom_report = root / "reports" / "custom.jsonl"
            custom_report.parent.mkdir()

            for path, want_code, verdict in ((weights_file, 0, "PASS"), (wrong_weights, 1, "FAIL")):
                code, out, err = self._run_verify(d, ["--weights", str(path), "--report", str(custom_report)])
                self.assertEqual(code, want_code, f"out={out!r} err={err!r}")
                self.assertIn(f"verify {verdict}: 1 checks", out)
                self.assertFalse((d / "local-verifications.jsonl").exists())

            records = [json.loads(line) for line in custom_report.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["result"] for r in records], ["PASS", "FAIL"])

    def test_unwritable_report_path_via_cli_prints_verdict_and_json_report(self):
        """An OSError when writing the report must still print the verdict and report JSON."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "run"
            weights_file, wrong_weights = self._setup_weights_run(d)
            unwritable = root / "report_dir"
            unwritable.mkdir()

            cases = (
                (["--weights", str(weights_file)], 0, "verify PASS: 1 checks", "PASS", ""),
                (["--weights", str(wrong_weights)], 1, "verify FAIL: 1 checks", "FAIL", ""),
                (["--segment", "0"], 1, "verify FAIL: 0 checks", "FAIL", "need --data"),
                (["--random", "0"], 1, "verify FAIL: 0 checks", "FAIL", "need --data"),
            )
            for extra, want_code, verdict_line, verdict, err_sub in cases:
                with self.subTest(extra=extra):
                    code, out, err = self._run_verify(d, [*extra, "--report", str(unwritable)])
                    self.assertEqual(code, want_code, f"out={out!r} err={err!r}")
                    self.assertIn(verdict_line, out)
                    self.assertIn("WARNING: could not record the result in", out)
                    self.assertEqual(json.loads(out.splitlines()[-1])["result"], verdict)
                    if err_sub:
                        self.assertIn(err_sub, err)


if __name__ == "__main__":
    unittest.main()
