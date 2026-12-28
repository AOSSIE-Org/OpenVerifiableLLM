"""Offline fixtures for the laptop release check."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
from check_release_hashes import check_hashes  # noqa: E402


class ReleaseHashes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.files = ["base-model.pt", "conversation-model.pt", "chain.jsonl", "recipe.json"]
        for name in self.files:
            (self.run / name).write_bytes(name.encode())
        self.manifest = self.run / "release-hashes.txt"
        self.write_list(self.files + ["ckpt-00000.pt"])

    def write_list(self, names):
        data = "".join(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in names).encode()
        self.write_raw(data)

    def write_raw(self, data):
        self.manifest.write_bytes(data)
        (self.run / "anchor.json").write_text(json.dumps({"release_hashes_sha256": hashlib.sha256(data).hexdigest()}))

    def test_checkpoints_are_optional(self):
        check_hashes(self.run)

    def test_missing_download(self):
        (self.run / "base-model.pt").unlink()
        with self.assertRaises(FileNotFoundError):
            check_hashes(self.run)

    def test_incomplete_list(self):
        self.write_list(self.files[:-1])
        with self.assertRaisesRegex(ValueError, "missing.*recipe.json"):
            check_hashes(self.run)

    def test_changed_file(self):
        (self.run / "recipe.json").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "recipe.json differs"):
            check_hashes(self.run)

    def test_replaced_list_and_file(self):
        (self.run / "recipe.json").write_bytes(b"changed")
        self.manifest.write_bytes(self.manifest.read_bytes().replace(
            hashlib.sha256(b"recipe.json").hexdigest().encode(), hashlib.sha256(b"changed").hexdigest().encode()))
        with self.assertRaisesRegex(ValueError, "does not match anchor"):
            check_hashes(self.run)

    def test_unexpected_path_or_duplicate(self):
        for name in ("../recipe.json", "recipe.json"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unexpected or duplicate"):
                self.write_list(self.files + [name])
                check_hashes(self.run)

    def test_blank_or_malformed_lines_report_line_number(self):
        valid = "".join(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in self.files)
        cases = [
            ("blank", valid + "\n", "malformed line 5"),
            ("whitespace", valid + "   \n", "malformed line 5"),
            ("missing_name", valid + f"{'a' * 64}\n", "malformed line 5"),
            ("missing_name_after_star", valid + f"{'a' * 64}  *\n", "malformed line 5"),
            ("single_token", "not-a-valid-line\n", "malformed line 1"),
        ]
        for label, text, pattern in cases:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, pattern):
                self.write_raw(text.encode())
                check_hashes(self.run)

    def test_invalid_digest_format_reports_line_number(self):
        valid = "".join(f"{hashlib.sha256(n.encode()).hexdigest()}  {n}\n" for n in self.files)
        upper_base = hashlib.sha256(b"base-model.pt").hexdigest().upper()
        cases = [
            ("uppercase", valid + f"{'A' * 64}  ckpt-00000.pt\n", "invalid sha256 digest on line 5"),
            ("too_short", valid + f"{'a' * 63}  ckpt-00000.pt\n", "invalid sha256 digest on line 5"),
            ("too_long", valid + f"{'a' * 65}  ckpt-00000.pt\n", "invalid sha256 digest on line 5"),
            ("non_hex", valid + f"{'g' * 64}  ckpt-00000.pt\n", "invalid sha256 digest on line 5"),
            ("uppercase_on_required", f"{upper_base}  base-model.pt\n", "invalid sha256 digest on line 1"),
        ]
        for label, text, pattern in cases:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, pattern):
                self.write_raw(text.encode())
                check_hashes(self.run)

    def test_duplicate_checkpoint_entry_reports_line_number(self):
        for second in ("ckpt-00000.pt", "*ckpt-00000.pt"):
            with self.subTest(second=second), self.assertRaisesRegex(
                ValueError, r"duplicate checkpoint entry on line 6.*ckpt-00000\.pt"
            ):
                self.write_list(self.files + ["ckpt-00000.pt", second])
                check_hashes(self.run)
