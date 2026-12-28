import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FAKE_ARIA2C = """#!/bin/sh
while [ $# -gt 0 ]; do case $1 in -d) d=$2; shift;; -o) o=$2; shift;; http*) u=$1;; esac; shift; done
mkdir -p "$d"; echo "$u" > "$d/$o"
"""


@pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash"), reason="needs a POSIX shell"
)
def test_fetch_honors_rev_for_cached_release_files(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "aria2c").write_text(FAKE_ARIA2C)
    (bin_dir / "aria2c").chmod(0o755)
    release, prepared = (
        "release/simple-run/chain.jsonl",
        "prepared/abc/preparation.json",
    )

    # A copy with no recorded revision, and a marker from an earlier check_prep.
    (tmp_path / "hf" / release).parent.mkdir(parents=True)
    (tmp_path / "hf" / release).write_text("unknown revision")
    verified = tmp_path / "hf" / "prepared" / "abc" / ".verified"
    verified.parent.mkdir(parents=True)
    verified.touch()

    def fetch(rev):
        env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "WORK": str(tmp_path),
            "REV": rev,
        }
        subprocess.run(
            ["bash", "-c", f"source simple/fetch.sh; fetch {release} {prepared}"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        return [(tmp_path / "hf" / f).read_text() for f in (release, prepared)]

    assert all("/resolve/main/" in url for url in fetch(""))
    # fetch wrote into prepared/abc, so it must be hashed again
    assert not verified.exists()
    verified.touch()
    changed, kept = fetch("1111111")
    # nothing under prepared/abc was written
    assert verified.exists()
    assert "/resolve/1111111/" in changed
    assert "/resolve/main/" in kept
    assert "/resolve/main/" in fetch("")[0]
