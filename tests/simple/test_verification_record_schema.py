"""Regression for AOSSIE-Org/OpenVerifiableLLM#211.

Published release entries in verifications.jsonl use:
  {checker, code, driver, gpu, result: MATCH|MISMATCH, segment: int}

cmd_verify used to append a different local report shape
  {time, environment, chain_head, checks[], result: PASS|FAIL}
to that same file, mixing incompatible schemas.

Expected: verify leaves the published file alone and writes local results to
local-verifications.jsonl.
"""

import json
from pathlib import Path
import tempfile
import unittest

from verify_helpers import run_verify, setup_run, setup_run_with_weights


PUBLISHED = {
    "checker": "project second pod",
    "code": "ovl.py 202ac6ce",
    "driver": "595.91.07",
    "gpu": "NVIDIA GeForce RTX 5090",
    "result": "MATCH",
    "segment": 0,
}


class VerificationRecordSchemaTests(unittest.TestCase):
    def test_verify_does_not_append_local_report_to_published_verifications(self):
        """Published verifications.jsonl must stay in the release schema after verify."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)
            published_line = json.dumps(PUBLISHED, sort_keys=True) + "\n"
            (d / "verifications.jsonl").write_text(published_line)

            code, out, err = run_verify(d)
            self.assertNotEqual(code, 0, "zero-check verify should still fail closed")
            self.assertIn("verify FAIL", out)

            after = (d / "verifications.jsonl").read_text()
            self.assertEqual(
                after,
                published_line,
                "verify must not append a local report into published verifications.jsonl",
            )
            lines = [json.loads(l) for l in after.splitlines() if l.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["result"], "MATCH")
            self.assertEqual(lines[0]["segment"], 0)
            self.assertNotIn("checks", lines[0])
            self.assertNotIn("environment", lines[0])

    def test_verify_writes_local_report_to_local_verifications_jsonl(self):
        """Local PASS/FAIL reports belong in local-verifications.jsonl."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            setup_run(d)
            (d / "verifications.jsonl").write_text(json.dumps(PUBLISHED, sort_keys=True) + "\n")

            code, out, err = run_verify(d)
            self.assertNotEqual(code, 0)

            local = d / "local-verifications.jsonl"
            self.assertTrue(local.exists(), "local-verifications.jsonl must be created")
            record = json.loads(local.read_text().splitlines()[-1])
            self.assertEqual(record["result"], "FAIL")
            self.assertIn("checks", record)
            self.assertIn("environment", record)
            self.assertIn("chain_head", record)
            self.assertIn("time", record)
            self.assertNotIn("segment", record)  # published field; local nests under checks
            self.assertNotEqual(record["result"], "MATCH")
            self.assertNotEqual(record["result"], "MISMATCH")

    def test_weights_pass_still_records_only_in_local_file(self):
        """A successful local verify must not touch published verifications.jsonl."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            weights_file = setup_run_with_weights(d)
            published_line = json.dumps(PUBLISHED, sort_keys=True) + "\n"
            (d / "verifications.jsonl").write_text(published_line)

            code, out, err = run_verify(d, ["--weights", str(weights_file)])
            self.assertEqual(code, 0, f"expected PASS; out={out!r} err={err!r}")
            self.assertIn("verify PASS", out)

            self.assertEqual((d / "verifications.jsonl").read_text(), published_line)
            record = json.loads((d / "local-verifications.jsonl").read_text().splitlines()[-1])
            self.assertEqual(record["result"], "PASS")
            self.assertEqual(len(record["checks"]), 1)
            self.assertTrue(record["checks"][0].get("match"))


if __name__ == "__main__":
    unittest.main()
