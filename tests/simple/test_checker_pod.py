"""Tests for simple/checker_pod.sh summary and anchor timestamp checks."""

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
CHECKER_POD = ROOT / "simple" / "checker_pod.sh"


def _extract_report_script():
    text = CHECKER_POD.read_text(encoding="utf-8")
    m = re.search(
        r'python3 - "\$WORK/hf/\$RUN_PATH" "\$WORK/pub/\$RUN_PATH" "\$GPU" "\$REV" "\$VERIFY_RC" "\$BEFORE_LOCAL" "\$BEFORE_VERIF" <<\'PY\'\r?\n(.*?)\r?\nPY',
        text,
        re.DOTALL,
    )
    if not m:
        raise AssertionError("could not locate embedded verification block in simple/checker_pod.sh")
    return m.group(1)


class CheckerPodTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.pub_dir = self.root / "pub"
        self.run_dir.mkdir()
        self.pub_dir.mkdir()

        e0 = {"index": 0, "kind": "initial", "state": "a" * 64, "model": "b" * 64, "previous": None}
        h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
        e1 = {"index": 1, "kind": "final", "state": "c" * 64, "model": "d" * 64, "previous": h0}
        self.chain = [e0, e1]
        (self.run_dir / "chain.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in self.chain),
            encoding="utf-8",
        )
        head = hashlib.sha256(json.dumps(e1, sort_keys=True).encode()).hexdigest()
        (self.pub_dir / "anchor.json").write_text(
            json.dumps({"chain_entries": 2, "chain_head_sha256": head}),
            encoding="utf-8",
        )
        (self.pub_dir / "anchor.digicert.tsr").write_bytes(b"digi")
        (self.pub_dir / "anchor.freetsa.tsr").write_bytes(b"free")
        self.ca_file = self.root / "ca.crt"
        self.ca_file.write_text("ca", encoding="utf-8")

        self.pass_record = {
            "result": "PASS",
            "chain_head": e1["state"],
            "environment": {"torch": "2.8.0+cu128"},
            "checks": [{"segment": [0, 1], "match": True}],
        }
        self.script = _extract_report_script()

    def tearDown(self):
        self.tmp.cleanup()

    def _exec_report(self, verify_rc, before_local, before_verif, digi_ok=True, free_ok=True, free_fetch_ok=True):
        argv = [
            "checker_pod.py",
            str(self.run_dir),
            str(self.pub_dir),
            "NVIDIA GeForce RTX 5090, 595.91.07",
            "96dc282a9803616c",
            str(verify_rc),
            str(before_local),
            str(before_verif),
        ]

        orig_exists = os.path.exists

        def fake_exists(path):
            if path == "/etc/ssl/certs/ca-certificates.crt":
                return True
            return orig_exists(path)

        def fake_run(cmd, **kwargs):
            tsr = cmd[cmd.index("-in") + 1]
            ok = digi_ok if tsr.endswith("anchor.digicert.tsr") else free_ok
            return subprocess.CompletedProcess(
                cmd, 0 if ok else 1, stdout="Verification: OK\n" if ok else "Verification: FAILED\n", stderr=""
            )

        def fake_urlopen(url, timeout=30):
            if not free_fetch_ok:
                raise OSError("network error")
            resp = mock.MagicMock()
            resp.read.return_value = b"cert-bytes"
            return resp

        buf = io.StringIO()
        code = 0
        ns = {"__name__": "__main__"}
        with mock.patch.object(sys, "argv", argv), \
                mock.patch("os.path.exists", side_effect=fake_exists), \
                mock.patch("shutil.which", return_value="openssl"), \
                mock.patch("subprocess.run", side_effect=fake_run), \
                mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), \
                contextlib.redirect_stdout(buf):
            try:
                exec(compile(self.script, str(CHECKER_POD), "exec"), ns)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
                if isinstance(exc.code, str):
                    buf.write(exc.code)
        return code, buf.getvalue()

    def test_stale_local_verifications_record_rejected(self):
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        code, out = self._exec_report(verify_rc=1, before_local=1, before_verif=0)
        self.assertNotEqual(code, 0)
        self.assertIn("OVL check FAIL", out)
        self.assertNotIn("OVL check PASS", out)

    def test_nonzero_verify_rc_prevents_pass_line(self):
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        code, out = self._exec_report(verify_rc=1, before_local=0, before_verif=0)
        self.assertEqual(code, 1)
        self.assertIn("OVL check FAIL:", out)
        self.assertNotIn("OVL check PASS:", out)

    def test_freetsa_failure_causes_fail(self):
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        code, out = self._exec_report(verify_rc=0, before_local=0, before_verif=0, digi_ok=True, free_ok=False)
        self.assertEqual(code, 1)
        self.assertIn("anchor: FreeTSA timestamp FAILED", out)
        self.assertIn("OVL check FAIL:", out)

        code2, out2 = self._exec_report(verify_rc=0, before_local=0, before_verif=0, digi_ok=True, free_fetch_ok=False)
        self.assertEqual(code2, 1)
        self.assertIn("OVL check FAIL:", out2)

    def test_pass_when_fresh_record_and_both_timestamps_ok(self):
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        code, out = self._exec_report(verify_rc=0, before_local=0, before_verif=0, digi_ok=True, free_ok=True)
        self.assertEqual(code, 0)
        self.assertIn("anchor: DigiCert timestamp OK", out)
        self.assertIn("anchor: FreeTSA timestamp OK", out)
        self.assertIn("OVL check PASS: segment 0 MATCH | anchor MATCH, timestamp OK", out)

    def test_shell_syntax_on_posix(self):
        bash = shutil.which("bash")
        if os.name == "nt" or not bash:
            self.skipTest("POSIX bash required")
        res = subprocess.run([bash, "-n", str(CHECKER_POD)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
