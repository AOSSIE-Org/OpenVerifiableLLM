"""Run the shell integration tests with local stubs on Unix and Git Bash."""
import os
from pathlib import Path
import shutil
import sys
import unittest


def bash():
    if os.name == "nt":
        exe = Path(r"C:\Program Files\Git\usr\bin\bash.exe")
        if exe.is_file():
            return str(exe)
    elif exe := shutil.which("bash"):
        return exe
    raise unittest.SkipTest("POSIX bash required")


def stub_env(bin_dir, **values):
    paths = [str(bin_dir)]
    if os.name == "nt":
        paths.append(str(Path(bash()).parent))
    paths.append(os.environ.get("PATH", ""))
    return {**os.environ, **values, "PATH": os.pathsep.join(paths), "REAL_PYTHON": sys.executable}


def write_stub(bin_dir, name, body):
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + body.lstrip("\n"), encoding="utf-8", newline="\n")
    path.chmod(0o755)
