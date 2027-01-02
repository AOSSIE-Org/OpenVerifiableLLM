"""CPU-only checks of simple/fetch.sh: check_prep on a tiny fake prepared folder, and finding aria2c."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

FETCH = Path(__file__).resolve().parents[2] / "simple" / "fetch.sh"
BASH = shutil.which("bash")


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
    stubs = {"aria2c": "exit 0", "python3": f'exec "{Path(sys.executable).as_posix()}" "$@"'}
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, **env, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
    script = f'source "{FETCH.as_posix()}"; check_prep "{prep.as_posix()}"'
    return subprocess.run([BASH, "-c", script], env=env, capture_output=True, text=True)



def bash_can_run_fixture(stub_name="python3", shebang="/usr/bin/env bash"):
    """Probe the capability check_prep needs: Bash running a stub from a temp bin dir."""
    with tempfile.TemporaryDirectory() as tmp:
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        stub = bin_dir / stub_name
        stub.write_text(f"#!{shebang}\nprintf '%s' \"$1\" > \"$2\"\n", encoding="utf-8")
        stub.chmod(0o755)
        sentinel = str(Path(tmp) / "probe path.txt")
        out = Path(tmp) / "probe out.txt"
        env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
        cmd = [BASH, "-c", f'{stub_name} "$1" "$2"', "check-prep-probe", sentinel, str(out)]
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
        except subprocess.TimeoutExpired:
            return False, f"bash {BASH!r} probe timed out: command {cmd!r}"
        except OSError as e:
            return False, f"bash {BASH!r} could not start probe command {cmd!r}: {e}"
        got = out.read_text(encoding='utf-8') if out.exists() else None
        if r.returncode != 0 or got != sentinel:
            return False, (
                f"bash {BASH!r} cannot run fixture stub: command {cmd!r} "
                f"returned {r.returncode}, stub wrote {got!r} (expected {sentinel!r}), stdout {r.stdout!r}, "
                f"stderr {r.stderr.strip()!r}"
            )
        return True, ""

class CheckPrepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not BASH:
            raise unittest.SkipTest("bash not found on PATH")
        ok, reason = bash_can_run_fixture()
        if not ok:
            raise unittest.SkipTest(reason)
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


class Aria2Tests(unittest.TestCase):
    """PATH holds only the stubs, so the machine's own aria2c and apt-get are never used."""
    @classmethod
    def setUpClass(cls):
        if not BASH:
            raise unittest.SkipTest("bash not found on PATH")
        ok, reason = bash_can_run_fixture("apt-get", Path(BASH).as_posix())
        if not ok:
            raise unittest.SkipTest(reason)

    def source_fetch(self, tmp, **stubs):
        for name, body in stubs.items():
            stub = Path(tmp) / name
            stub.write_text(f"#!{Path(BASH).as_posix()}\n{body}\n", encoding="utf-8")
            stub.chmod(0o755)
        script = f'PATH="{Path(tmp).as_posix()}"; set -euo pipefail; source "{FETCH.as_posix()}"; echo sourced'
        return subprocess.run([BASH, "-c", script], capture_output=True, text=True)

    def test_without_aria2c_or_apt_get_it_says_what_to_install_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.source_fetch(tmp)
            self.assertEqual(r.returncode, 1)
            self.assertIn("install aria2", r.stderr)
            self.assertNotIn("command not found", r.stderr)
            self.assertNotIn("sourced", r.stdout)

    def test_without_aria2c_apt_get_still_installs_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = self.source_fetch(tmp, **{"apt-get": 'echo "apt-get $*" >&2'})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stderr.splitlines(), ["apt-get update -qq", "apt-get install -y -qq aria2"])
            self.assertEqual(r.stdout, "sourced\n")


if __name__ == "__main__":
    unittest.main()
