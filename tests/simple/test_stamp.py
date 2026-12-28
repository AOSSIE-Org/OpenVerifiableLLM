"""Unit tests for simple/stamp.py."""
import contextlib
import http.client
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
sys.path.insert(0, str(ROOT / "simple"))
import stamp  # noqa: E402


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


class StampCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.entry = {"index": 0, "kind": "initial", "previous": None}
        self.chain = [self.entry]
        ts_dir = self.run / "timestamps"
        ts_dir.mkdir()
        for name in stamp.TSA:
            (ts_dir / f"entry-00000.{name}.tsr").write_bytes(b"reply")

    def tearDown(self):
        self.tmp.cleanup()

    def _run_check(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            ok = stamp.check(self.run, self.chain)
        return ok, out.getvalue(), err.getvalue()

    def test_check_passes_with_valid_timestamps(self):
        with mock.patch.object(stamp, "freetsa_certs", return_value=("ca", "tsa")), \
             mock.patch.object(stamp, "verify_reply", return_value=(True, "Oct 20 14:38:43 2026 GMT")):
            ok, out, err = self._run_check()
        self.assertTrue(ok)
        self.assertEqual(err, "")
        for name in stamp.TSA:
            self.assertIn(f"entry 0 {name}: OK", out)

    def test_check_fails_when_one_timestamp_is_rejected(self):
        with mock.patch.object(stamp, "freetsa_certs", return_value=("ca", "tsa")), \
             mock.patch.object(stamp, "verify_reply",
                               side_effect=[(True, "Oct 20 14:38:43 2026 GMT"), (False, "bad stamp")]):
            ok, out, err = self._run_check()
        self.assertFalse(ok)
        self.assertEqual(err, "")
        self.assertIn("entry 0 freetsa: OK", out)
        self.assertIn("entry 0 digicert: FAIL bad stamp", out)

    def test_check_fails_when_freetsa_certs_raises_incomplete_read(self):
        with mock.patch.object(stamp, "freetsa_certs", side_effect=http.client.IncompleteRead(b"partial")):
            ok, out, err = self._run_check()
        self.assertFalse(ok)
        self.assertIn("could not download the FreeTSA certificates", err)

    def test_check_fails_when_freetsa_certs_raises_oserror(self):
        with mock.patch.object(stamp, "freetsa_certs", side_effect=OSError("disk error")):
            ok, out, err = self._run_check()
        self.assertFalse(ok)
        self.assertIn("could not download the FreeTSA certificates", err)
        self.assertIn("disk error", err)

    def test_check_fails_when_freetsa_certs_raises_urlerror(self):
        with mock.patch.object(stamp, "freetsa_certs", side_effect=URLError("offline")):
            ok, out, err = self._run_check()
        self.assertFalse(ok)
        self.assertIn("could not download the FreeTSA certificates", err)
        self.assertIn("offline", err)

    def test_check_fails_when_openssl_is_missing(self):
        with mock.patch.object(stamp, "freetsa_certs", return_value=("ca", "tsa")), \
             mock.patch.object(stamp, "verify_reply", side_effect=FileNotFoundError("openssl")):
            ok, out, err = self._run_check()
        self.assertFalse(ok)
        self.assertIn("openssl not found", err)

    def test_check_fails_when_openssl_raises_oserror(self):
        with mock.patch.object(stamp, "freetsa_certs", return_value=("ca", "tsa")), \
             mock.patch.object(stamp, "verify_reply", side_effect=OSError("permission denied")):
            ok, out, err = self._run_check()
        self.assertFalse(ok)
        self.assertIn("could not run openssl", err)
        self.assertIn("OVL_OPENSSL", err)


if __name__ == "__main__":
    unittest.main()
