"""Tests for simple/follow.sh chain mirroring and weights verification."""

import contextlib
import hashlib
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
FOLLOW_SH = ROOT / "simple" / "follow.sh"


def _extract_chain_sync_script():
    text = FOLLOW_SH.read_text(encoding="utf-8")
    m = re.search(
        r'python3 - "\$MIRROR" <<\'PY\'\r?\n(.*?)\r?\nPY',
        text,
        re.DOTALL,
    )
    if not m:
        raise AssertionError("could not locate chain sync block in simple/follow.sh")
    return m.group(1)


def _make_chain(n):
    chain = []
    for i in range(n):
        prev = hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest() if chain else None
        chain.append({
            "index": i,
            "kind": "initial" if i == 0 else "final" if i == n - 1 else "progress",
            "control": {"phase": "wikipedia", "cursor": i * 10},
            "state": f"{i:064x}",
            "model": f"{i + 1:064x}",
            "previous": prev,
        })
    return chain


class FollowScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mirror = Path(self.tmp.name)
        self.script = _extract_chain_sync_script()

    def tearDown(self):
        self.tmp.cleanup()

    def _run_sync(self):
        buf = io.StringIO()
        ns = {"__name__": "__main__"}
        with mock.patch.object(sys, "argv", ["sync.py", str(self.mirror)]), contextlib.redirect_stdout(buf):
            exec(compile(self.script, str(FOLLOW_SH), "exec"), ns)
        return buf.getvalue()

    def test_extends_valid_chain_and_ignores_partial_trailing_line(self):
        chain = _make_chain(3)
        (self.mirror / "chain.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain[:2]),
            encoding="utf-8",
        )
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain) + '{"index": 3',
            encoding="utf-8",
        )
        self._run_sync()
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def test_truncated_tmp_does_not_overwrite_longer_local_chain(self):
        chain = _make_chain(3)
        original = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain)
        (self.mirror / "chain.jsonl").write_text(original, encoding="utf-8")
        (self.mirror / "chain.tmp").write_text(json.dumps(chain[0], sort_keys=True) + "\n", encoding="utf-8")
        out = self._run_sync()
        self.assertIn("truncated", out)
        self.assertEqual((self.mirror / "chain.jsonl").read_text(encoding="utf-8"), original)

    def test_broken_link_or_divergent_tmp_keeps_local_chain(self):
        chain = _make_chain(2)
        original = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain)
        (self.mirror / "chain.jsonl").write_text(original, encoding="utf-8")

        divergent = _make_chain(3)
        divergent[0]["state"] = "f" * 64
        for i in range(1, len(divergent)):
            divergent[i]["previous"] = hashlib.sha256(
                json.dumps(divergent[i - 1], sort_keys=True).encode()
            ).hexdigest()
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in divergent),
            encoding="utf-8",
        )
        out = self._run_sync()
        self.assertIn("diverges", out)
        self.assertEqual((self.mirror / "chain.jsonl").read_text(encoding="utf-8"), original)

        bad_link = _make_chain(3)
        bad_link[2]["previous"] = "0" * 64
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in bad_link),
            encoding="utf-8",
        )
        self._run_sync()
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def test_verifies_mirrored_release_weights_in_script(self):
        text = FOLLOW_SH.read_text(encoding="utf-8")
        self.assertIn("simple/ovl.py verify --run", text)
        self.assertIn("--weights", text)
        self.assertIn("base-model.pt", text)
        self.assertIn("conversation-model.pt", text)

    def test_shell_syntax_on_posix(self):
        bash = shutil.which("bash")
        if os.name == "nt" or not bash:
            self.skipTest("POSIX bash required")
        res = subprocess.run([bash, "-n", str(FOLLOW_SH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
