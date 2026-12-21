"""check_release.sh's install step, with stand-ins for python3 and uname: no network, no install."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "simple" / "check_release.sh"
# On macOS /bin/bash is always 3.2, even when a newer bash comes first on PATH.
BASH = "/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")

# Logs its arguments. `-m venv DIR` puts a copy in DIR; installing torch fails while $FAKE_FAIL is
# set; the download step (`python - ...`) exits 7, which ends the script right after the install.
FAKE_PYTHON = """#!/bin/sh
echo "$*" >> "$FAKE_LOG"
case "$*" in
  "-m venv "*) mkdir -p "$3/bin"; cp "$0" "$3/bin/python" ;;
  *" torch") [ -z "$FAKE_FAIL" ] || exit 9 ;;
  "- "*) exit 7 ;;
esac
"""


@unittest.skipIf(sys.platform == "win32" or not BASH, "needs bash")
class CheckReleaseInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        self.fake("python3", FAKE_PYTHON)
        self.fake("openssl", "#!/bin/sh\n")

    def fake(self, name, text):
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def run_script(self, system, fail=""):
        """Run the script as if on `system`; returns (exit code, stderr, the pip install lines)."""
        self.fake("uname", f"#!/bin/sh\necho {system}\n")
        log = self.dir / "log"
        log.write_text("")
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(log), "FAKE_FAIL": fail}
        env.pop("OVL_PYTHON", None)
        r = subprocess.run([BASH, str(SCRIPT), str(self.dir / "work")], env=env, capture_output=True, text=True)
        return r.returncode, r.stderr, [x for x in log.read_text().splitlines() if x.startswith("-m pip install")]

    def test_macos_installs_torch_without_an_index(self):
        # Fails on macOS's bash 3.2 if the empty TORCH_INDEX is expanded unguarded.
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertIn("-m pip install -q torch", pip)

    def test_linux_installs_cpu_only_torch(self):
        code, err, pip = self.run_script("Linux")
        self.assertEqual(code, 7, err)
        self.assertIn("-m pip install -q --index-url https://download.pytorch.org/whl/cpu torch", pip)

    def test_interrupted_install_is_redone_and_a_finished_one_is_kept(self):
        self.assertEqual(self.run_script("Darwin", fail="1")[0], 9)
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertIn("-m pip install -q numpy huggingface_hub", pip)
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertEqual(pip, [])

    def test_missing_python_is_rebuilt_and_a_failed_rebuild_is_retried(self):
        self.assertEqual(self.run_script("Darwin")[0], 7)
        (self.dir / "work" / "venv" / "bin" / "python").unlink()
        self.assertEqual(self.run_script("Darwin", fail="1")[0], 9)
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertIn("-m pip install -q numpy huggingface_hub", pip)
