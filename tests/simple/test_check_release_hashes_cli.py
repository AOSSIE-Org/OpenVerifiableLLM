
"""CLI tests for the laptop release check."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "simple"
    / "check_release_hashes.py"
)


def run_script(run_dir):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(run_dir)],
        capture_output=True,
        text=True,
        cwd=SCRIPT.parents[1],
        env=os.environ.copy(),
    )


def create_valid_release(run_dir):
    files = [
        "base-model.pt",
        "conversation-model.pt",
        "chain.jsonl",
        "recipe.json",
    ]

    hash_lines = []

    for name in files:
        content = name.encode()
        (run_dir / name).write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        hash_lines.append(f"{digest}  {name}")

    data = ("\n".join(hash_lines) + "\n").encode()
    (run_dir / "release-hashes.txt").write_bytes(data)

    anchor = {
        "release_hashes_sha256": hashlib.sha256(data).hexdigest()
    }
    (run_dir / "anchor.json").write_text(json.dumps(anchor))


def test_valid_release(tmp_path):
    create_valid_release(tmp_path)

    result = run_script(tmp_path)

    assert result.returncode == 0
    assert result.stdout == ""
    assert result.stderr == ""

def test_changed_file(tmp_path):
    create_valid_release(tmp_path)

    (tmp_path / "recipe.json").write_bytes(b"changed")

    result = run_script(tmp_path)

    assert result.returncode != 0

    output = result.stdout + result.stderr

    assert "recipe.json differs" in output
    assert "Traceback" not in output

def test_missing_download(tmp_path):
    create_valid_release(tmp_path)

    (tmp_path / "base-model.pt").unlink()

    result = run_script(tmp_path)

    assert result.returncode != 0

    output = result.stdout + result.stderr

    assert "base-model.pt" in output
    assert "Traceback" not in output


def test_modified_hash_list(tmp_path):
    create_valid_release(tmp_path)

    manifest = tmp_path / "release-hashes.txt"

    # Hash list ko modify karna
    manifest.write_text("modified hash list")

    result = run_script(tmp_path)

    assert result.returncode != 0

    output = result.stdout + result.stderr

    assert "does not match anchor.json" in output
    assert "Traceback" not in output


def test_malformed_hash_list(tmp_path):
    create_valid_release(tmp_path)

    manifest = tmp_path / "release-hashes.txt"
    data = b"invalid-line\n"
    manifest.write_bytes(data)

    anchor = {
        "release_hashes_sha256": hashlib.sha256(data).hexdigest()
    }
    (tmp_path / "anchor.json").write_text(json.dumps(anchor))

    result = run_script(tmp_path)

    assert result.returncode != 0

    output = result.stdout + result.stderr

    assert output.strip()
    assert "Traceback" not in output


def test_missing_anchor(tmp_path):
    create_valid_release(tmp_path)

    (tmp_path / "anchor.json").unlink()

    result = run_script(tmp_path)

    assert result.returncode != 0

    output = result.stdout + result.stderr

    assert "anchor.json" in output
    assert "Traceback" not in output
