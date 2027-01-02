import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REBUILD_PREP = ROOT / "simple" / "rebuild_prep.sh"


def find_posix_bash():
    if os.name != "nt":
        return shutil.which("bash")
    git_usr_bin = Path(r"C:\Program Files\Git\usr\bin")
    bash = git_usr_bin / "bash.exe"
    return str(bash) if bash.is_file() else None


@unittest.skipUnless(find_posix_bash(), "needs bash")
class RebuildPrepPathTests(unittest.TestCase):
    def _run_script(self, work_env):
        bash = find_posix_bash()
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        launcher = root / "launcher"
        launcher.mkdir()
        checkout = root / "checkout"
        (checkout / "simple").mkdir(parents=True)
        shutil.copy2(REBUILD_PREP, checkout / "simple" / "rebuild_prep.sh")
        (checkout / "simple" / "fetch.sh").write_text(
            "fetch() { :; }\n",
            encoding="utf-8",
        )

        bin_dir = root / "bin"
        bin_dir.mkdir()

        def write_stub(name, body):
            path = bin_dir / name
            path.write_text("#!/bin/sh\n" + body.lstrip("\n"), encoding="utf-8")
            path.chmod(0o755)

        write_stub("git", """
if [ "$1" = "-C" ]; then exit 0; fi
for arg in "$@"; do dest="$arg"; done
mkdir -p "$dest"
""")
        write_stub("pip", "exit 0\n")
        write_stub("uv", """
if [ "$1" = "python" ]; then exit 0; fi
if [ "$1" = "venv" ]; then
  for arg in "$@"; do dest="$arg"; done
  mkdir -p "$dest/bin"
  cat > "$dest/bin/python" <<'PY'
#!/bin/sh
printf '%s|%s\n' "$PWD" "$WORK" > "$OBSERVE"
exit 0
PY
  chmod +x "$dest/bin/python"
fi
""")

        observe = root / "observed.txt"
        env = os.environ.copy()
        path_parts = [str(bin_dir)]
        if os.name == "nt":
            path_parts.append(r"C:\Program Files\Git\usr\bin")
        path_parts.append(env["PATH"])
        env["PATH"] = os.pathsep.join(path_parts)
        env["WORK"] = work_env
        env["OBSERVE"] = str(observe)

        expected = subprocess.run(
            [bash, "-c", 'mkdir -p "$WORK" && cd "$WORK" && pwd'],
            cwd=launcher,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if expected.returncode != 0:
            tmp.cleanup()
            raise AssertionError(expected.stderr)

        result = subprocess.run(
            [bash, str(checkout / "simple" / "rebuild_prep.sh")],
            cwd=launcher,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return tmp, result, observe, expected.stdout.strip()

    @staticmethod
    def _normalize_path(path):
        return os.path.normcase(os.path.normpath(path.replace("\\", "/")))

    def test_relative_work_is_resolved_from_launch_directory(self):
        tmp, result, observe, expected = self._run_script("./run")
        try:
            self.assertEqual(result.returncode, 0, result.stderr)
            pwd, work = observe.read_text(encoding="utf-8").strip().split("|", 1)
            self.assertNotEqual(pwd, "")
            self.assertEqual(self._normalize_path(work), self._normalize_path(expected))
        finally:
            tmp.cleanup()

    def test_absolute_work_remains_absolute(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            absolute = Path(tmp.name) / "absolute-run"
            outer, result, observe, expected = self._run_script(str(absolute).replace("\\", "/"))
            try:
                self.assertEqual(result.returncode, 0, result.stderr)
                _, work = observe.read_text(encoding="utf-8").strip().split("|", 1)
                self.assertEqual(self._normalize_path(work), self._normalize_path(expected))
            finally:
                outer.cleanup()
        finally:
            tmp.cleanup()


if __name__ == "__main__":
    unittest.main()
