"""Unit tests for simple/check_line.py."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import check_line  # noqa: E402


class CheckLineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / "run"
        self.run_dir.mkdir(parents=True)

        e0 = {"index": 0, "kind": "initial", "state": "1234567890abcdef" * 4, "model": "a" * 64, "previous": None}
        h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
        e1 = {"index": 1, "kind": "progress", "state": "2345678901abcdef" * 4, "model": "b" * 64, "previous": h0}
        h1 = hashlib.sha256(json.dumps(e1, sort_keys=True).encode()).hexdigest()
        e2 = {"index": 2, "kind": "final", "state": "934d681c99e50000" * 4, "model": "c" * 64, "previous": h1}
        self.chain = [e0, e1, e2]
        (self.run_dir / "chain.jsonl").write_text(
            "\n".join(json.dumps(e, sort_keys=True) for e in self.chain) + "\n",
            encoding="utf-8",
        )

        head_sha = hashlib.sha256(json.dumps(self.chain[-1], sort_keys=True).encode()).hexdigest()
        self.anchor = {
            "chain_entries": 3,
            "chain_head_sha256": head_sha,
            "revision": "96dc282a",
        }
        (self.run_dir / "anchor.json").write_text(
            json.dumps(self.anchor, indent=2),
            encoding="utf-8",
        )

        self.sample_line = (
            "OVL check PASS: segment 1 MATCH | anchor MATCH, timestamp OK | "
            "NVIDIA GeForce RTX 5090, 595.91.07 | torch 2.8.0+cu128 | "
            "final state 934d681c99e5 | release 96dc282a | 2026-10-21"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_single_segment_line(self):
        parsed = check_line.parse_check_line(self.sample_line)
        self.assertEqual(parsed["result"], "PASS")
        self.assertEqual(parsed["segments"], [(1, "MATCH")])
        self.assertEqual(parsed["anchor_status"], "MATCH")
        self.assertEqual(parsed["gpu"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(parsed["driver"], "595.91.07")
        self.assertEqual(parsed["torch"], "2.8.0+cu128")
        self.assertEqual(parsed["final_state"], "934d681c99e5")
        self.assertEqual(parsed["release"], "96dc282a")
        self.assertEqual(parsed["date"], "2026-10-21")

    def test_parse_multi_segment_line(self):
        line = (
            "OVL check PASS: segment 0 MATCH, segment 1 MATCH | anchor MATCH, timestamp OK | "
            "NVIDIA GeForce RTX 5090, 595.91.07 | torch 2.8.0+cu128 | "
            "final state 934d681c99e5 | release 96dc282a | 2026-10-21"
        )
        parsed = check_line.parse_check_line(line)
        self.assertEqual(parsed["segments"], [(0, "MATCH"), (1, "MATCH")])

    def test_parse_invalid_line_prefix(self):
        with self.assertRaises(ValueError):
            check_line.parse_check_line("Invalid check output")

    def test_parse_insufficient_sections(self):
        with self.assertRaises(ValueError):
            check_line.parse_check_line("OVL check PASS: segment 0 MATCH | anchor MATCH")

    def test_validate_check_success(self):
        parsed = check_line.parse_check_line(self.sample_line)
        valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
        self.assertTrue(valid)
        self.assertEqual(msg, "OK")

    def test_validate_check_fails_on_fail_result(self):
        line = self.sample_line.replace("OVL check PASS", "OVL check FAIL")
        parsed = check_line.parse_check_line(line)
        valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
        self.assertFalse(valid)
        self.assertIn("non-PASS", msg)

    def test_validate_check_fails_on_segment_mismatch(self):
        line = self.sample_line.replace("segment 1 MATCH", "segment 1 MISMATCH")
        parsed = check_line.parse_check_line(line)
        valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
        self.assertFalse(valid)
        self.assertIn("non-MATCH", msg)

    def test_validate_check_fails_on_out_of_bounds_segment(self):
        line = self.sample_line.replace("segment 1 MATCH", "segment 99 MATCH")
        parsed = check_line.parse_check_line(line)
        valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
        self.assertFalse(valid)
        self.assertIn("out of bounds", msg)

    def test_validate_check_fails_on_state_digest_mismatch(self):
        line = self.sample_line.replace("final state 934d681c99e5", "final state 000000000000")
        parsed = check_line.parse_check_line(line)
        valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
        self.assertFalse(valid)
        self.assertIn("does not match chain head state", msg)

    def test_validate_check_fails_on_anchor_mismatch(self):
        bad_anchor = dict(self.anchor, chain_head_sha256="f" * 64)
        parsed = check_line.parse_check_line(self.sample_line)
        valid, msg = check_line.validate_check(parsed, self.chain, bad_anchor)
        self.assertFalse(valid)
        self.assertIn("differs from anchor", msg)

    def test_validate_check_fails_on_anchor_or_timestamp_status_mismatch(self):
        bad_lines = [
            self.sample_line.replace("anchor MATCH, timestamp OK", "anchor MISMATCH, timestamp OK"),
            self.sample_line.replace("anchor MATCH, timestamp OK", "anchor MATCH, timestamp FAILED"),
            self.sample_line.replace("anchor MATCH, timestamp OK", "anchor MATCH, timestamp NOT CHECKED"),
            self.sample_line.replace(
                "anchor MATCH, timestamp OK",
                "anchor MATCH, DigiCert timestamp OK, FreeTSA timestamp FAILED",
            ),
        ]
        for line in bad_lines:
            with self.subTest(line=line):
                parsed = check_line.parse_check_line(line)
                valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
                self.assertFalse(valid)
                self.assertTrue("Anchor status" in msg or "Timestamp status" in msg)

    def test_validate_check_requires_usable_final_state_and_release(self):
        for bad_line, pattern in (
            (self.sample_line.replace("final state 934d681c99e5", "final state missing"), "final state"),
            (self.sample_line.replace("final state 934d681c99e5", "final state 934d"), "final state"),
            (self.sample_line.replace("release 96dc282a", "release unknown"), "release"),
            (self.sample_line.replace("release 96dc282a", "release 96dc"), "release"),
        ):
            with self.subTest(bad_line=bad_line):
                parsed = check_line.parse_check_line(bad_line)
                valid, msg = check_line.validate_check(parsed, self.chain, self.anchor)
                self.assertFalse(valid)
                self.assertIn(pattern, msg.lower())

    def test_to_canonical_record(self):
        parsed = check_line.parse_check_line(self.sample_line)
        rec = check_line.to_canonical_record(parsed, 1, "community-checker-1", self.sample_line)
        expected = {
            "checker": "community-checker-1",
            "code": "ovl.py 96dc282a",
            "driver": "595.91.07",
            "gpu": "NVIDIA GeForce RTX 5090",
            "line_sha256": check_line.hashlib.sha256(self.sample_line.encode("utf-8")).hexdigest(),
            "replay_verified": False,
            "result": "MATCH",
            "segment": 1,
            "source": "reported_line",
        }
        self.assertEqual(rec, expected)

    def test_identifiers_reject_trailing_junk(self):
        for value in ("934d681c99e5", "96dc282a"):
            line = self.sample_line.replace(value, value + "zzzz")
            parsed = check_line.parse_check_line(line)
            self.assertFalse(check_line.validate_check(parsed, self.chain, self.anchor)[0])

    def test_missing_anchor_blocks_append(self):
        (self.run_dir / "anchor.json").unlink()
        cmd = [sys.executable, str(ROOT / "simple" / "check_line.py"),
               "--run", str(self.run_dir), "--line", self.sample_line,
               "--checker", "audit-pod-1", "--append"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("anchor.json", result.stderr)
        self.assertFalse((self.run_dir / "reported-verifications.jsonl").exists())

    def test_cli_refuses_to_append_without_usable_release_or_timestamp_ok(self):
        for bad_line in (
            self.sample_line.replace("release 96dc282a", "release unknown"),
            self.sample_line.replace("final state 934d681c99e5", "final state none"),
            self.sample_line.replace("timestamp OK", "timestamp FAILED"),
        ):
            cmd = [
                sys.executable,
                str(ROOT / "simple" / "check_line.py"),
                "--run",
                str(self.run_dir),
                "--line",
                bad_line,
                "--checker",
                "audit-pod-1",
                "--append",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse((self.run_dir / "reported-verifications.jsonl").exists())
            self.assertFalse((self.run_dir / "verifications.jsonl").exists())

    def test_cli_execution_with_json_and_append(self):
        cmd = [
            sys.executable,
            str(ROOT / "simple" / "check_line.py"),
            "--run",
            str(self.run_dir),
            "--line",
            self.sample_line,
            "--checker",
            "audit-pod-1",
            "--json",
            "--append",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        records = json.loads(res.stdout)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["checker"], "audit-pod-1")
        self.assertEqual(records[0]["segment"], 1)

        reported_file = self.run_dir / "reported-verifications.jsonl"
        self.assertTrue(reported_file.is_file())
        self.assertFalse((self.run_dir / "verifications.jsonl").exists())
        appended_lines = [json.loads(line) for line in reported_file.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(appended_lines), 1)
        self.assertEqual(appended_lines[0]["result"], "MATCH")
        self.assertEqual(appended_lines[0]["source"], "reported_line")
        self.assertFalse(appended_lines[0]["replay_verified"])

    def test_repeated_ingestion_does_not_inflate_coverage(self):
        cmd = [
            sys.executable,
            str(ROOT / "simple" / "check_line.py"),
            "--run",
            str(self.run_dir),
            "--line",
            self.sample_line,
            "--checker",
            "audit-pod-1",
            "--append",
        ]
        res1 = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("replay unverified", res1.stdout)
        res2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertIn("Skipped 1 duplicate check record(s)", res2.stderr)

        res_alias = subprocess.run(
            [
                sys.executable,
                str(ROOT / "simple" / "check_line.py"),
                "--run",
                str(self.run_dir),
                "--line",
                self.sample_line,
                "--checker",
                "audit-pod-2",
                "--append",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Skipped 1 duplicate check record(s)", res_alias.stderr)

        dup_file = Path(self.tmp.name) / "reports.txt"
        dup_file.write_text(self.sample_line + "\n" + self.sample_line + "\n", encoding="utf-8")
        res3 = subprocess.run(
            [
                sys.executable,
                str(ROOT / "simple" / "check_line.py"),
                "--run",
                str(self.run_dir),
                "--file",
                str(dup_file),
                "--checker",
                "audit-pod-1",
                "--append",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Skipped 2 duplicate check record(s)", res3.stderr)

        reported_file = self.run_dir / "reported-verifications.jsonl"
        self.assertFalse((self.run_dir / "verifications.jsonl").exists())
        appended_lines = [json.loads(line) for line in reported_file.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(appended_lines), 1)
        self.assertEqual(appended_lines[0]["source"], "reported_line")
        self.assertFalse(appended_lines[0]["replay_verified"])

    def test_pasted_line_does_not_alter_published_verifications_or_coverage(self):
        published_file = self.run_dir / "verifications.jsonl"
        published_row = {
            "checker": "project second pod",
            "code": "ovl.py 96dc282a",
            "driver": "595.91.07",
            "gpu": "NVIDIA GeForce RTX 5090",
            "result": "MATCH",
            "segment": 1,
        }
        original_text = json.dumps(published_row, sort_keys=True) + "\n"
        published_file.write_text(original_text, encoding="utf-8")

        seg0_line = self.sample_line.replace("segment 1 MATCH", "segment 0 MATCH")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "simple" / "check_line.py"),
                "--run",
                str(self.run_dir),
                "--line",
                seg0_line,
                "--checker",
                "project second pod",
                "--append",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertEqual(published_file.read_text(encoding="utf-8"), original_text)

        reported_rows = [
            json.loads(line)
            for line in (self.run_dir / "reported-verifications.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(reported_rows), 1)
        self.assertEqual(reported_rows[0]["segment"], 0)
        self.assertEqual(reported_rows[0]["source"], "reported_line")
        self.assertFalse(reported_rows[0]["replay_verified"])

        checkers = json.loads((ROOT / "frontend" / "src" / "data" / "checkers.json").read_text(encoding="utf-8"))
        self.assertEqual(checkers["project second pod"], "project")
        raw_checks = [json.loads(line) for line in published_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        coverage = {}
        for seg in range(len(self.chain) - 1):
            seg_rows = [c for c in raw_checks if c["segment"] == seg and checkers[c["checker"]] == "project"]
            coverage[seg] = (
                None if not seg_rows else ("MATCH" if all(c["result"] == "MATCH" for c in seg_rows) else "MISMATCH")
            )
        self.assertIsNone(coverage[0])
        self.assertEqual(coverage[1], "MATCH")


if __name__ == "__main__":
    unittest.main()
