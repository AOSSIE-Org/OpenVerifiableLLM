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
HWMAP_CHECK = ROOT / "simple" / "hwmap_check.sh"
POD_LOCK = ROOT / "requirements" / "pod.lock"


def _find_posix_bash():
    if os.name != "nt":
        return shutil.which("bash"), None
    git_usr_bin = Path(r"C:\Program Files\Git\usr\bin")
    bash = git_usr_bin / "bash.exe"
    return (str(bash), str(git_usr_bin)) if bash.is_file() else (None, None)


def _write_stub(bin_dir, name, body):
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + body.lstrip("\n"), encoding="utf-8", newline="\n")
    path.chmod(0o755)


def _extract_before_counts_script():
    text = CHECKER_POD.read_text(encoding="utf-8")
    m = re.search(
        r'BEFORE_COUNTS=\$\(python3 - "\$WORK/hf/\$RUN_PATH" <<\'PY\'\r?\n(.*?)\r?\nPY',
        text,
        re.DOTALL,
    )
    if not m:
        raise AssertionError("could not locate BEFORE_COUNTS block in simple/checker_pod.sh")
    return m.group(1)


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

        # Step counts as training writes them, so segment 0 is a training segment.
        e0 = {"index": 0, "kind": "initial", "control": {"global_step": 0}, "state": "a" * 64, "model": "b" * 64,
              "previous": None}
        h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
        e1 = {"index": 1, "kind": "final", "control": {"global_step": 10}, "state": "c" * 64, "model": "d" * 64,
              "previous": h0}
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
        self.before_script = _extract_before_counts_script()
        self.script = _extract_report_script()

    def tearDown(self):
        self.tmp.cleanup()

    def _exec_before_counts(self):
        buf = io.StringIO()
        ns = {"__name__": "__main__"}
        with mock.patch.object(sys, "argv", ["before_counts.py", str(self.run_dir)]), contextlib.redirect_stdout(buf):
            exec(compile(self.before_script, str(CHECKER_POD), "exec"), ns)
        return tuple(int(x) for x in buf.getvalue().split())

    def _exec_report(self, verify_rc, before_local, before_verif, digi_ok=True, free_ok=True, free_fetch_ok=True,
                     failed_exit_prints_ok=False):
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
                cmd, 0 if ok else 1,
                stdout="Verification: OK\n" if ok or failed_exit_prints_ok else "Verification: FAILED\n", stderr=""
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

    def test_openssl_nonzero_exit_fails_even_with_the_ok_line(self):
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        for failing in ("digi_ok", "free_ok"):
            with self.subTest(failing):
                code, out = self._exec_report(verify_rc=0, before_local=0, before_verif=0,
                                              failed_exit_prints_ok=True, **{failing: False})
                self.assertEqual(code, 1)
                self.assertIn("timestamp FAILED", out)
                self.assertIn("OVL check FAIL:", out)

    def test_pass_when_fresh_record_and_both_timestamps_ok(self):
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        code, out = self._exec_report(verify_rc=0, before_local=0, before_verif=0, digi_ok=True, free_ok=True)
        self.assertEqual(code, 0)
        self.assertIn("anchor: DigiCert timestamp OK", out)
        self.assertIn("anchor: FreeTSA timestamp OK", out)
        self.assertIn("OVL check PASS: training segment 0 MATCH | anchor MATCH, timestamp OK", out)

    def test_result_line_names_training_and_no_update_segments(self):
        # Entries 1 -> 2 keep the same global_step (a transition), like segments 31, 33 and 35 of the release.
        self._check_result_line([0, 10, 10, 20])

    def test_step_going_down_is_named_as_no_update(self):
        # Only a later step trains, as in simple/segments.py.
        self._check_result_line([0, 10, 5, 20])

    def test_result_line_says_zero_training_updates_and_names_unclassified(self):
        # A fork with only its transition left replays no training update; a segment whose end
        # entry has no step count is named as unclassified, not as training.
        out = self._check_result_line([0, 10, 10, None], checks=[[1, 2]], expect=None)
        self.assertIn("OVL check PASS: 0 training updates replayed; no-update segment 1 MATCH | anchor MATCH", out)
        out = self._check_result_line([0, 10, 10, None], checks=[[1, 2], [2, 3]], expect=None)
        # An unclassified segment may have trained, so the line makes no claim of zero then.
        self.assertIn("OVL check PASS: no-update segment 1 MATCH; unclassified segment 2 MATCH | anchor MATCH", out)

    def test_result_line_counts_random_draws_when_the_record_has_them(self):
        out = self._check_result_line([0, 10, 10, 20], record_extra={
            "random": {"requested": 3, "drawn": [2], "no_update": [1], "chosen": []}}, expect=None)
        self.assertIn("OVL check PASS: training segment 2 MATCH; no-update segment 1 MATCH | 1 of 3 random draws"
                      " | anchor MATCH", out)

    def _check_result_line(self, steps, checks=([1, 2], [2, 3]), expect="classified", record_extra=None):
        chain, prev = [], None
        for i, step in enumerate(steps):
            control = {} if step is None else {"global_step": step}
            e = {"index": i, "kind": "progress", "control": control, "state": f"{i:064x}",
                 "model": "b" * 64, "previous": prev}
            prev = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()
            chain.append(e)
        (self.run_dir / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain),
                                                  encoding="utf-8")
        (self.pub_dir / "anchor.json").write_text(json.dumps({"chain_entries": len(chain), "chain_head_sha256": prev}),
                                                  encoding="utf-8")
        record = {**self.pass_record, "chain_head": chain[-1]["state"],
                  "checks": [{"segment": list(c), "match": True} for c in checks], **(record_extra or {})}
        (self.run_dir / "local-verifications.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        code, out = self._exec_report(verify_rc=0, before_local=0, before_verif=0)
        self.assertEqual(code, 0)
        if expect is None:
            return out
        self.assertIn("OVL check PASS: training segment 2 MATCH; no-update segment 1 MATCH | anchor MATCH", out)

        # The pod line groups segments by the same rule as simple/segments.py.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
        import segments
        self.assertEqual(segments.update_segments(chain), ([0, 2], [1], []))

    def _run_checker_pod_shell(self, stub_verify_body, pre_existing_records=1, pre_existing_verif=None):
        bash, extra_bin = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")

        work = self.root / "pod_work"
        run_path = "release/simple-run"
        hf_run = work / "hf" / run_path
        pub_run = work / "pub" / run_path
        (pub_run / "code" / "simple").mkdir(parents=True)
        hf_run.mkdir(parents=True)

        (hf_run / "chain.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in self.chain),
            encoding="utf-8",
        )
        if isinstance(pre_existing_records, str):
            (hf_run / "local-verifications.jsonl").write_text(pre_existing_records, encoding="utf-8")
        elif isinstance(pre_existing_records, list):
            (hf_run / "local-verifications.jsonl").write_text(
                "".join(json.dumps(rec) + "\n" for rec in pre_existing_records),
                encoding="utf-8",
            )
        elif pre_existing_records:
            (hf_run / "local-verifications.jsonl").write_text(
                "".join(json.dumps(self.pass_record) + "\n" for _ in range(pre_existing_records)),
                encoding="utf-8",
            )
        if pre_existing_verif:
            (hf_run / "verifications.jsonl").write_text(
                "".join(json.dumps(rec) + "\n" for rec in pre_existing_verif),
                encoding="utf-8",
            )
        (pub_run / "anchor.json").write_bytes((self.pub_dir / "anchor.json").read_bytes())
        (pub_run / "anchor.digicert.tsr").write_bytes(b"digi")
        (pub_run / "anchor.freetsa.tsr").write_bytes(b"free")
        (pub_run / "code" / "simple" / "fetch.sh").write_text(
            "URL=https://huggingface.co/datasets/repo/resolve/main/f\n",
            encoding="utf-8",
            newline="\n",
        )
        (pub_run / "code" / "simple" / "verify_segment.sh").write_text(
            "#!/bin/sh\n" + stub_verify_body.lstrip("\n"),
            encoding="utf-8",
            newline="\n",
        )
        (pub_run / "code" / "simple" / "stamp.py").write_text(
            "from pathlib import Path\n"
            "def freetsa_certs(d):\n"
            "    ca, tsa = Path(d) / 'cacert.pem', Path(d) / 'tsa.crt'\n"
            "    ca.write_text('ca'); tsa.write_text('tsa')\n"
            "    return ca, tsa\n",
            encoding="utf-8",
            newline="\n",
        )

        stub_bin = self.root / "pod_bin"
        stub_bin.mkdir(exist_ok=True)
        _write_stub(stub_bin, "nvidia-smi", 'echo "NVIDIA GeForce RTX 5090, 595.91.07"\n')
        _write_stub(stub_bin, "curl", 'touch pod.lock\n')
        for cmd in ("sha256sum", "pip", "apt-get"):
            _write_stub(stub_bin, cmd, "exit 0\n")
        _write_stub(stub_bin, "openssl", 'echo "Verification: OK"\nexit 0\n')
        _write_stub(
            stub_bin,
            "python3",
            """
if [ "${1:-}" = "-" ] && [ "$#" -eq 4 ]; then
  exit 0
fi
exec "$REAL_PYTHON" "$@"
""",
        )

        env = os.environ.copy()
        path_parts = [str(stub_bin)]
        if extra_bin:
            path_parts.append(extra_bin)
        path_parts.append(env.get("PATH", ""))
        env["PATH"] = os.pathsep.join(path_parts)
        env["WORK"] = work.as_posix()
        env["RUN_PATH"] = run_path
        env["REAL_PYTHON"] = sys.executable

        return work, subprocess.run([bash, str(CHECKER_POD)], env=env, capture_output=True, text=True, timeout=30)

    def test_uses_stamp_freetsa_certs_helper_when_present(self):
        code_dir = self.root / "repo_cwd" / "code" / "simple"
        code_dir.mkdir(parents=True)
        ca_pem = self.root / "helper_ca.pem"
        tsa_crt = self.root / "helper_tsa.crt"
        ca_pem.write_text("helper-ca", encoding="utf-8")
        tsa_crt.write_text("helper-tsa", encoding="utf-8")
        (code_dir / "stamp.py").write_text(
            "from pathlib import Path\n"
            f"def freetsa_certs(d):\n    return Path({str(ca_pem)!r}), Path({str(tsa_crt)!r})\n",
            encoding="utf-8",
        )
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(self.pass_record) + "\n", encoding="utf-8"
        )
        old_cwd = os.getcwd()
        try:
            os.chdir(self.root / "repo_cwd")
            code, out = self._exec_report(
                verify_rc=0, before_local=0, before_verif=0, digi_ok=True, free_ok=True, free_fetch_ok=False
            )
        finally:
            os.chdir(old_cwd)
            sys.modules.pop("stamp", None)
        self.assertEqual(code, 0)
        self.assertIn("anchor: FreeTSA timestamp OK", out)
        self.assertIn("OVL check PASS", out)

    def test_shell_fails_when_stub_verify_segment_fails_with_stale_pass(self):
        work, res = self._run_checker_pod_shell(
            'echo "simulated failure before recording"\nexit 1\n',
            pre_existing_records=1,
        )
        self.assertEqual(res.returncode, 1)
        combined = res.stdout + res.stderr
        self.assertIn("OVL check FAIL: verify_segment exited 1 with no new result recorded", combined)
        self.assertNotIn("OVL check PASS", combined)
        self.assertIn("simulated failure before recording", (work / "verify.log").read_text(encoding="utf-8"))

    def test_shell_passes_pipeline_status_through_tee_and_exits_nonzero(self):
        line = json.dumps(self.pass_record)
        _, res = self._run_checker_pod_shell(
            f'printf \'%s\\n\' \'{line}\' >> "$WORK/hf/$RUN_PATH/local-verifications.jsonl"\nexit 2\n',
            pre_existing_records=0,
        )
        self.assertEqual(res.returncode, 1)
        combined = res.stdout + res.stderr
        self.assertIn("OVL check FAIL:", combined)
        self.assertNotIn("OVL check PASS:", combined)

    def test_both_report_files_exist_only_verifications_grows(self):
        stale_pass = self.pass_record
        stale_fail = {**self.pass_record, "result": "FAIL", "checks": [{"segment": [0, 1], "match": False}]}
        new_fail = {**self.pass_record, "result": "FAIL", "checks": [{"segment": [1, 2], "match": False}]}
        new_pass = {**self.pass_record, "result": "PASS", "checks": [{"segment": [2, 3], "match": True}]}

        # No trailing newline on stale local-verifications.jsonl must still count as 1 record before and after.
        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(stale_pass), encoding="utf-8"
        )
        (self.run_dir / "verifications.jsonl").write_text(
            json.dumps(stale_pass) + "\n", encoding="utf-8"
        )
        before_local, before_verif = self._exec_before_counts()
        self.assertEqual((before_local, before_verif), (1, 1))
        (self.run_dir / "verifications.jsonl").write_text(
            json.dumps(stale_pass) + "\n" + json.dumps(new_fail) + "\n", encoding="utf-8"
        )
        code, out = self._exec_report(
            verify_rc=0, before_local=before_local, before_verif=before_verif, digi_ok=True, free_ok=True
        )
        self.assertEqual(code, 1)
        self.assertIn("OVL check FAIL: unclassified segment 1 MISMATCH", out)  # entry 2 is not in this chain
        self.assertNotIn("segment 0", out)

        (self.run_dir / "local-verifications.jsonl").write_text(
            json.dumps(stale_fail) + "\n", encoding="utf-8"
        )
        (self.run_dir / "verifications.jsonl").write_text(
            json.dumps(stale_fail) + "\n", encoding="utf-8"
        )
        before_local2, before_verif2 = self._exec_before_counts()
        self.assertEqual((before_local2, before_verif2), (1, 1))
        (self.run_dir / "verifications.jsonl").write_text(
            json.dumps(stale_fail) + "\n" + json.dumps(new_pass) + "\n", encoding="utf-8"
        )
        code_ok, out_ok = self._exec_report(
            verify_rc=0, before_local=before_local2, before_verif=before_verif2, digi_ok=True, free_ok=True
        )
        self.assertEqual(code_ok, 0)
        self.assertIn("OVL check PASS: unclassified segment 2 MATCH", out_ok)  # entry 3 is not in this chain
        self.assertNotIn("segment 0", out_ok)

    def test_shell_both_report_files_exist_only_verifications_grows(self):
        new_fail = json.dumps({**self.pass_record, "result": "FAIL", "checks": [{"segment": [1, 2], "match": False}]})
        # Omit final newline on stale local PASS so wc -l would report 0 while Python counts 1.
        _, res = self._run_checker_pod_shell(
            f'printf \'%s\\n\' \'{new_fail}\' >> "$WORK/hf/$RUN_PATH/verifications.jsonl"\nexit 0\n',
            pre_existing_records=json.dumps(self.pass_record),
            pre_existing_verif=[self.pass_record],
        )
        self.assertEqual(res.returncode, 1)
        self.assertIn("OVL check FAIL: unclassified segment 1 MISMATCH", res.stdout)  # entry 2 is not in this chain
        self.assertNotIn("segment 0", res.stdout)
        self.assertNotIn("OVL check PASS", res.stdout)

    def test_pod_lock_url_pinned_and_hash_matches(self):
        expected_sha = hashlib.sha256(POD_LOCK.read_bytes()).hexdigest()
        expected_url = (
            "https://raw.githubusercontent.com/AOSSIE-Org/OpenVerifiableLLM/"
            "$POD_LOCK_COMMIT/requirements/pod.lock"
        )
        seen = {}
        for script in (CHECKER_POD, HWMAP_CHECK):
            text = script.read_text(encoding="utf-8")
            m_commit = re.search(r"^POD_LOCK_COMMIT=([0-9a-f]{40})$", text, re.MULTILINE)
            self.assertIsNotNone(m_commit, f"{script.name} must pin POD_LOCK_COMMIT to a 40-hex commit SHA")
            m_sha = re.search(r"^POD_LOCK_SHA256=([0-9a-f]{64})$", text, re.MULTILINE)
            self.assertIsNotNone(m_sha, f"{script.name} must define POD_LOCK_SHA256")
            self.assertEqual(
                m_sha.group(1),
                expected_sha,
                f"{script.name} POD_LOCK_SHA256 out of sync with requirements/pod.lock",
            )
            curl_urls = re.findall(r'^curl\b.*-o\s+pod\.lock\s+"?(\S+?)"?\s*$', text, re.MULTILINE)
            self.assertEqual(
                curl_urls,
                [expected_url],
                f"{script.name} must fetch pod.lock from $POD_LOCK_COMMIT",
            )
            seen[script.name] = (m_commit.group(1), m_sha.group(1))
        self.assertEqual(seen[CHECKER_POD.name], seen[HWMAP_CHECK.name])

    def test_shell_syntax_on_posix(self):
        bash, _ = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")
        for script in (CHECKER_POD, HWMAP_CHECK):
            res = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"{script.name}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
