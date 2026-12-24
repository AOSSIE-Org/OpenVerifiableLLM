"""Neither export script replaces an existing file."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
import export_common  # noqa: E402

SCRIPTS = ["export_safetensors.py", "export_gguf.py"]


def run_export(script, run, out):
    args = [sys.executable, str(ROOT / "simple" / script), "--run", str(run), "--out", str(out)]
    if script == "export_gguf.py":
        args += ["--tokenizer", str(run / "tokenizer.json")]
    return subprocess.run(args, capture_output=True, text=True)


def make_inputs(run):
    """Just enough for the scripts to reach the check on --out."""
    for name in ("chain.jsonl", "recipe.json", "tokenizer.json", "conversation-model.pt", "earlier-export"):
        (run / name).write_bytes(f"original {name}".encode())


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("target", ["chain.jsonl", "earlier-export"])
def test_refuses_an_existing_file(tmp_path, script, target):
    pytest.importorskip("gguf" if script == "export_gguf.py" else "safetensors")
    make_inputs(tmp_path)
    r = run_export(script, tmp_path, tmp_path / target)
    assert r.returncode != 0 and "already exists" in r.stderr
    assert (tmp_path / target).read_bytes() == f"original {target}".encode()


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("make_link", [os.symlink, os.link], ids=["symlink", "hardlink"])
def test_refuses_a_link_to_a_record(tmp_path, script, make_link):
    pytest.importorskip("gguf" if script == "export_gguf.py" else "safetensors")
    make_inputs(tmp_path)
    out = tmp_path / "export"
    try:
        make_link(tmp_path / "chain.jsonl", out)
    except OSError:
        pytest.skip("links are not available here")
    r = run_export(script, tmp_path, out)
    assert r.returncode != 0 and "already exists" in r.stderr
    assert (tmp_path / "chain.jsonl").read_bytes() == b"original chain.jsonl"


def no_hard_links(*args):
    raise OSError("hard links are not supported")


def test_publish(tmp_path):
    tmp, out = tmp_path / "tmp", tmp_path / "out"
    tmp.write_bytes(b"export")
    export_common.publish(tmp, out)
    assert out.read_bytes() == b"export" and not tmp.exists()
    tmp.write_bytes(b"later export")
    with pytest.raises(FileExistsError):
        export_common.publish(tmp, out)
    assert out.read_bytes() == b"export"


def test_publish_without_hard_links_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(export_common.os, "link", no_hard_links)
    tmp, out = tmp_path / "tmp", tmp_path / "out"
    tmp.write_bytes(b"export")
    with pytest.raises(OSError, match="hard links"):
        export_common.publish(tmp, out)
    assert not os.path.lexists(out)


def test_publish_succeeds_when_the_temporary_file_stays(tmp_path, monkeypatch, capsys):
    def cannot_unlink(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", cannot_unlink)
    tmp, out = tmp_path / "tmp", tmp_path / "out"
    tmp.write_bytes(b"export")
    export_common.publish(tmp, out)
    assert out.read_bytes() == b"export"
    assert "could not remove temporary file" in capsys.readouterr().err
