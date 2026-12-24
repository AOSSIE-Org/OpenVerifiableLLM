"""CPU-only checks of check_prep in simple/fetch.sh on a tiny fake prepared folder (no download)."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from shell_helpers import bash, stub_env, write_stub

FETCH = Path(__file__).resolve().parents[2] / "simple" / "fetch.sh"


def make_prep(root):
    """Write a prepared folder whose stream.json files list the sha256 of each stream file."""
    for phase in ("wikipedia", "conversation"):
        (root / phase).mkdir(parents=True)
        files = []
        for name, data in (("tokens.u16", b"\x01\x00\x02\x00"), ("mask.u8", b"\x00\x01")):
            (root / phase / name).write_bytes(data)
            files.append({"path": name, "sha256": hashlib.sha256(data).hexdigest()})
        (root / phase / "stream.json").write_text(json.dumps({"files": files}), encoding="utf-8")


def run_check_prep(prep, tmp, **env):
    """Source fetch.sh and run check_prep PREP. Stubs on PATH stand in for aria2c and python3."""
    bin_dir = Path(tmp) / "bin"
    bin_dir.mkdir(exist_ok=True)
    write_stub(bin_dir, "aria2c", "exit 0\n")
    write_stub(bin_dir, "python3", 'exec "$REAL_PYTHON" "$@"\n')
    env = stub_env(bin_dir, **env)
    script = f'source "{FETCH.as_posix()}"; check_prep "{prep.as_posix()}"'
    return subprocess.run([bash(), "-c", script], env=env, capture_output=True, text=True)


class CheckPrepTests(unittest.TestCase):
    def test_honest_prep_passes_and_is_marked_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            prep = Path(tmp) / "prep"
            make_prep(prep)
            r = run_check_prep(prep, tmp)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((prep / ".verified").exists())

    def test_tampered_file_fails_even_with_python_optimizations(self):
        for optimize in ("", "1", "2"):
            with self.subTest(PYTHONOPTIMIZE=optimize), tempfile.TemporaryDirectory() as tmp:
                prep = Path(tmp) / "prep"
                make_prep(prep)
                (prep / "conversation" / "mask.u8").write_bytes(b"\x01\x01")
                env = {"PYTHONOPTIMIZE": optimize} if optimize else {}
                r = run_check_prep(prep, tmp, **env)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("hash mismatch: conversation/mask.u8", r.stderr)
                self.assertFalse((prep / ".verified").exists())


if __name__ == "__main__":
    unittest.main()
