"""Tests for simple/verify_segment.sh selector and pre-fetch validation."""

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
VERIFY_SH = ROOT / "simple" / "verify_segment.sh"


def _extract_python_blocks():
    text = VERIFY_SH.read_text(encoding="utf-8")
    blocks = re.findall(r'<<\'PY\'\r?\n(.*?)\r?\nPY', text, re.DOTALL)
    if len(blocks) < 2:
        raise AssertionError("expected two Python blocks in simple/verify_segment.sh")
    return blocks[0], blocks[1]


def _exec_block(code, argv):
    buf = io.StringIO()
    ns = {"__name__": "__main__"}
    with mock.patch.object(sys, "argv", ["verify_segment.py", *argv]), contextlib.redirect_stdout(buf):
        try:
            exec(compile(code, str(VERIFY_SH), "exec"), ns)
            return 0, buf.getvalue()
        except SystemExit as exc:
            msg = exc.code if isinstance(exc.code, str) else ""
            rc = exc.code if isinstance(exc.code, int) else 1
            return rc, msg


class VerifySegmentScriptTests(unittest.TestCase):
    def setUp(self):
        self.precheck, self.selector = _extract_python_blocks()
        self.tmp = tempfile.TemporaryDirectory()
        self.chain_path = Path(self.tmp.name) / "chain.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_precheck_rejects_invalid_k_and_segments(self):
        for segs, k in (("", "0"), ("", "-2"), ("", "abc"), ("   ", "1"), ("-1", "1"), ("1 foo", "1")):
            rc, msg = _exec_block(self.precheck, [segs, k])
            self.assertNotEqual(rc, 0, f"expected failure for segs={segs!r}, k={k!r}")
            self.assertTrue(msg)

        for segs, k in (("", "1"), ("", "3"), ("0 2", "1")):
            rc, _ = _exec_block(self.precheck, [segs, k])
            self.assertEqual(rc, 0)

    def test_selector_ignores_blank_lines_and_deduplicates_segments(self):
        entries = [{"index": i} for i in range(4)]
        self.chain_path.write_text(
            "\n".join(json.dumps(e) for e in entries) + "\n\n\n",
            encoding="utf-8",
        )
        rc, out = _exec_block(self.selector, [str(self.chain_path), "2 0 2", "1"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), "0 2")

        rc_rand, out_rand = _exec_block(self.selector, [str(self.chain_path), "", "5"])
        self.assertEqual(rc_rand, 0)
        self.assertEqual(out_rand.strip(), "0 1 2")

    def test_selector_rejects_out_of_range_and_short_chain(self):
        entries = [{"index": i} for i in range(3)]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

        rc, msg = _exec_block(self.selector, [str(self.chain_path), "2", "1"])
        self.assertNotEqual(rc, 0)
        self.assertIn("out of range", msg)

        self.chain_path.write_text(json.dumps({"index": 0}) + "\n", encoding="utf-8")
        rc_short, msg_short = _exec_block(self.selector, [str(self.chain_path), "", "1"])
        self.assertNotEqual(rc_short, 0)
        self.assertIn("need at least 2", msg_short)

    def test_fetches_chain_before_prepared_data(self):
        text = VERIFY_SH.read_text(encoding="utf-8")
        self.assertLess(text.index('fetch "$RUN_PATH/chain.jsonl"'), text.index("$PREP_FILES"))

    def test_shell_syntax_on_posix(self):
        bash = shutil.which("bash")
        if os.name == "nt" or not bash:
            self.skipTest("POSIX bash required")
        res = subprocess.run([bash, "-n", str(VERIFY_SH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
