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
