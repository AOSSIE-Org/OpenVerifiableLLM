"""stamp.py exits non-zero when an entry still has no timestamp after stamping."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("stamp_simple_exit", ROOT / "simple" / "stamp.py")
stamp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stamp)

GRANTED = b"\x30\x0a\x30\x03\x02\x01\x00\x30\x03\x02\x01\x03"  # TimeStampResp: PKIStatus 0 (granted), then a token


def fake_urlopen(down=()):
    def urlopen(req, timeout=None):
        if any(name in req.full_url for name in down):
            raise OSError("connection refused")
        return io.BytesIO(GRANTED)
    return urlopen


class StampExitStatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        entry = {"index": 0, "kind": "initial", "previous": None}
        (self.run / "chain.jsonl").write_text(json.dumps(entry) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def stamp_main(self, down=()):
        with mock.patch.object(sys, "argv", ["stamp.py", str(self.run)]), \
                mock.patch.object(stamp.urllib.request, "urlopen", fake_urlopen(down)), \
                mock.patch.object(stamp.time, "sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            stamp.main()

    def test_all_requests_failing_exits_nonzero(self):
        with self.assertRaises(SystemExit) as cm:
            self.stamp_main(down=("freetsa", "digicert"))
        self.assertIn("missing timestamps", str(cm.exception.code))
        self.assertIn("entry 0 freetsa", str(cm.exception.code))
        self.assertIn("entry 0 digicert", str(cm.exception.code))

    def test_one_authority_failing_exits_nonzero(self):
        with self.assertRaises(SystemExit) as cm:
            self.stamp_main(down=("digicert",))
        self.assertIn("entry 0 digicert", str(cm.exception.code))
        self.assertNotIn("freetsa", str(cm.exception.code))
        self.assertTrue((self.run / "timestamps" / "entry-00000.freetsa.tsr").exists())

    def test_all_stamped_exits_normally(self):
        self.stamp_main()
        for name in ("freetsa", "digicert"):
            self.assertTrue((self.run / "timestamps" / f"entry-00000.{name}.tsr").exists())

    def tsr(self, name):
        return self.run / "timestamps" / f"entry-00000.{name}.tsr"

    def test_empty_response_file_is_retried_and_replaced(self):
        (self.run / "timestamps").mkdir()
        self.tsr("freetsa").write_bytes(b"")
        self.tsr("digicert").write_bytes(b"")
        self.stamp_main()
        for name in ("freetsa", "digicert"):
            self.assertGreater(self.tsr(name).stat().st_size, 0)

    def test_empty_file_still_reported_and_good_file_preserved(self):
        (self.run / "timestamps").mkdir()
        self.tsr("freetsa").write_bytes(b"good-reply")
        self.tsr("digicert").write_bytes(b"")
        with self.assertRaises(SystemExit) as cm:
            self.stamp_main(down=("digicert",))
        self.assertIn("entry 0 digicert", str(cm.exception.code))
        self.assertNotIn("freetsa", str(cm.exception.code))
        self.assertEqual(self.tsr("freetsa").read_bytes(), b"good-reply")
        self.assertEqual(self.tsr("digicert").read_bytes(), b"")

    def test_directory_at_reply_path_is_reported_missing(self):
        self.tsr("digicert").mkdir(parents=True)
        (self.tsr("digicert") / "keep").write_bytes(b"x")
        with self.assertRaises(SystemExit) as cm:
            self.stamp_main()
        self.assertIn("entry 0 digicert", str(cm.exception.code))
        self.assertNotIn("freetsa", str(cm.exception.code))
        self.assertTrue(self.tsr("digicert").is_dir())
