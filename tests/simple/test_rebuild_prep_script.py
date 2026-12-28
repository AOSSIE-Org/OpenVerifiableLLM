"""rebuild_prep.sh's OS guard, with a stand-in for uname: no network, no download."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "simple" / "rebuild_prep.sh"
BASH = "/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")


@unittest.skipIf(sys.platform == "win32" or not BASH, "needs bash")
class RebuildPrepOsGuard(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()

    def run_script(self, system):
        uname = self.bin / "uname"
        uname.write_text(f"#!/bin/sh\necho {system}\n")
        uname.chmod(0o755)
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}"}
        return subprocess.run([BASH, str(SCRIPT)], env=env, capture_output=True, text=True)

    def test_rejects_windows_and_macos_before_fetching(self):
        for system in ("MINGW64_NT-10.0", "MSYS_NT-10.0", "Darwin"):
            with self.subTest(system=system):
                result = self.run_script(system)
                self.assertEqual(result.returncode, 1)
                self.assertIn("requires Linux", result.stderr)
                self.assertIn("WSL", result.stderr)
                self.assertIn(system, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_os_guard_is_before_fetch_source(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertLess(text.index("uname -s"), text.index("source simple/fetch.sh"))
