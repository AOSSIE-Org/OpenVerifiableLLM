"""Tests for simple/rebuild_prep.sh WORK path normalization."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REBUILD_PREP = ROOT / "simple" / "rebuild_prep.sh"
FETCH_SH = ROOT / "simple" / "fetch.sh"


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


class RebuildPrepTests(unittest.TestCase):
    def _run_rebuild_prep_shell(self, work_env, work_dir, extra_env=None):
        bash, extra_bin = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            (repo / "simple").mkdir(parents=True)
            shutil.copy2(REBUILD_PREP, repo / "simple" / "rebuild_prep.sh")
            shutil.copy2(FETCH_SH, repo / "simple" / "fetch.sh")

            stub_bin = root / "bin"
            stub_bin.mkdir()
            _write_stub(stub_bin, "aria2c", "exit 0\n")
            _write_stub(stub_bin, "pip", "exit 0\n")
            _write_stub(
                stub_bin,
                "git",
                """
if [ "${1:-}" = "clone" ]; then
  dest=""
  for arg in "$@"; do
    dest="$arg"
  done
  mkdir -p "$dest"
  exit 0
fi
exit 0
""",
            )
            _write_stub(
                stub_bin,
                "uv",
                """
if [ "${1:-}" = "venv" ]; then
  venv=""
  for arg in "$@"; do
    venv="$arg"
  done
  mkdir -p "$venv/bin"
  cat > "$venv/bin/python" <<'PYEOF'
#!/bin/sh
printf '%s\n' "$PWD" > "$ARGS_LOG"
printf '%s\n' "$@" >> "$ARGS_LOG"
echo '{"match": true}'
PYEOF
  chmod +x "$venv/bin/python"
fi
exit 0
""",
            )

            args_log = root / "python_args.log"
            env = os.environ.copy()
            path_parts = [str(stub_bin)]
            if extra_bin:
                path_parts.append(extra_bin)
            path_parts.append(env.get("PATH", ""))
            env["PATH"] = os.pathsep.join(path_parts)
            env["WORK"] = work_env
            env["ARGS_LOG"] = str(args_log)
            if extra_env:
                env.update(extra_env)

            res = subprocess.run(
                [bash, "simple/rebuild_prep.sh"],
                cwd=str(repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

            resolved_work = (repo / work_dir).resolve() if not Path(work_dir).is_absolute() else Path(work_dir).resolve()
            result_file = resolved_work / "rebuild-result.json"
            result_exists = result_file.is_file()
            result_text = result_file.read_text(encoding="utf-8") if result_exists else ""
            args_lines = args_log.read_text(encoding="utf-8").splitlines() if args_log.is_file() else []
            nested_work_exists = (resolved_work / "prep-src" / work_dir).exists() if not Path(work_dir).is_absolute() else False

            return res, resolved_work, result_exists, result_text, args_lines, nested_work_exists

    def test_relative_work_path_resolves_consistently(self):
        res, resolved_work, result_exists, result_text, args_lines, nested_work_exists = (
            self._run_rebuild_prep_shell("./run", "run")
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertTrue(result_exists)
        self.assertEqual(json.loads(result_text), {"match": True})
        self.assertFalse(nested_work_exists)
        self.assertEqual(Path(args_lines[0]).resolve(), (resolved_work / "prep-src").resolve())
        self.assertIn(str(resolved_work / "prep-out"), args_lines)

    def test_bare_relative_work_with_cdpath(self):
        res, resolved_work, result_exists, result_text, args_lines, nested_work_exists = (
            self._run_rebuild_prep_shell("run", "run", extra_env={"CDPATH": "."})
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertTrue(result_exists)
        self.assertEqual(json.loads(result_text), {"match": True})
        self.assertFalse(nested_work_exists)
        self.assertEqual(Path(args_lines[0]).resolve(), (resolved_work / "prep-src").resolve())
        self.assertIn(str(resolved_work / "prep-out"), args_lines)

    def test_absolute_work_path_works(self):
        with tempfile.TemporaryDirectory() as abs_tmp:
            abs_work = (Path(abs_tmp) / "abs_run").resolve()
            res, resolved_work, result_exists, result_text, args_lines, _ = (
                self._run_rebuild_prep_shell(str(abs_work), str(abs_work))
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue(result_exists)
            self.assertEqual(json.loads(result_text), {"match": True})
            self.assertEqual(Path(args_lines[0]).resolve(), (resolved_work / "prep-src").resolve())
            self.assertIn(str(resolved_work / "prep-out"), args_lines)

    def test_shell_syntax_on_posix(self):
        bash, _ = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")
        res = subprocess.run([bash, "-n", str(REBUILD_PREP)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
