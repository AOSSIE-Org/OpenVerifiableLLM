"""Command-line behavior of simple/check_release_hashes.py: exit status and message."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "simple" / "check_release_hashes.py"
FILES = ["base-model.pt", "conversation-model.pt", "chain.jsonl", "recipe.json"]


class ReleaseHashesCommandLine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.release = Path(tmp.name)
        for name in FILES:
            (self.release / name).write_bytes(name.encode())
        self.write_list(FILES + ["ckpt-00000.pt"])

    def write_list(self, names=None, raw=None):
        data = raw if raw is not None else "".join(
            f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in names).encode()
        (self.release / "release-hashes.txt").write_bytes(data)
        (self.release / "anchor.json").write_text(json.dumps({"release_hashes_sha256": hashlib.sha256(data).hexdigest()}))

    def check(self):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.release)], capture_output=True, text=True)

    def assert_clean_failure(self, result, text):
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(text, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_no_argument_prints_usage_without_traceback(self):
        result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
        self.assert_clean_failure(result, "usage:")

    def test_honest_release_passes(self):
        result = self.check()
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

    def test_changed_file_fails_with_message(self):
        (self.release / "recipe.json").write_bytes(b"changed")
        self.assert_clean_failure(self.check(), "recipe.json differs from release-hashes.txt")

    def test_missing_download_fails_without_traceback(self):
        (self.release / "base-model.pt").unlink()
        self.assert_clean_failure(self.check(), "base-model.pt")

    def test_list_that_does_not_match_the_anchor_fails(self):
        self.write_list(FILES)
        (self.release / "release-hashes.txt").write_bytes((self.release / "release-hashes.txt").read_bytes() + b"\n")
        self.assert_clean_failure(self.check(), "does not match anchor.json")

    def test_malformed_list_line_fails_without_traceback(self):
        self.write_list(raw=b"not-a-valid-line\n")
        result = self.check()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_anchor_fails_without_traceback(self):
        (self.release / "anchor.json").unlink()
        self.assert_clean_failure(self.check(), "anchor.json")

    def test_anchor_that_is_not_json_fails_without_traceback(self):
        (self.release / "anchor.json").write_text("not json")
        result = self.check()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)

    def test_hash_list_that_is_not_utf8_fails_without_traceback(self):
        self.write_list(raw=b"\xff\xfe not utf-8\n")
        result = self.check()
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)
