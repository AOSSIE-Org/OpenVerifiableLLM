"""Unit tests for simple/stamp.py."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable


class StampMainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_stamp(self, args):
        cmd = [PYTHON, str(ROOT / "simple" / "stamp.py"), str(self.run)] + args
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode, res.stdout, res.stderr

    def test_missing_chain_file_fails(self):
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("not found", err)

    def test_empty_chain_fails_closed(self):
        (self.run / "chain.jsonl").write_text("")
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("has no chain entries", err)

    def test_whitespace_only_chain_fails_closed(self):
        (self.run / "chain.jsonl").write_text("   \n\n  \n")
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("has no chain entries", err)

    def test_malformed_json_fails_with_line_number(self):
        valid = json.dumps({"index": 0, "kind": "initial"})
        (self.run / "chain.jsonl").write_text(f"{valid}\n{{bad json\n")
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("line 2 is not valid JSON", err)

    def test_broken_chain_link_granted_der_and_empty_tsr(self):
        from unittest import mock
        sys.path.insert(0, str(ROOT / "simple"))
        import stamp
        e0 = {"index": 0, "kind": "initial", "previous": None}
        e1 = {"index": 1, "kind": "progress", "previous": "f" * 64}
        (self.run / "chain.jsonl").write_text(json.dumps(e0) + "\n" + json.dumps(e1) + "\n")
        code, _, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("chain link broken at entry 1", err)

        self.assertFalse(stamp.granted(b""))
        self.assertFalse(stamp.granted(b"\xff\x00\x30\x03\x02\x01\x00"))
        self.assertTrue(stamp.granted(b"\x30\x07\x30\x81\x03\x02\x01\x00"))

        ts_dir = self.run / "timestamps"
        ts_dir.mkdir()
        for name in stamp.TSA:
            (ts_dir / f"entry-00000.{name}.tsr").write_bytes(b"")
        with tempfile.TemporaryDirectory() as ca_dir:
            ca = Path(ca_dir) / "ca.pem"
            ca.write_text("dummy")
            with mock.patch.object(stamp, "system_ca", return_value=str(ca)), \
                 mock.patch.object(stamp, "freetsa_certs", return_value=(ca, ca)):
                self.assertFalse(stamp.check(self.run, [e0]))


if __name__ == "__main__":
    unittest.main()
