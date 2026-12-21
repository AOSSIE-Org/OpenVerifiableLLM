"""Tests for simple/follow.sh chain mirroring and weights verification."""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
FOLLOW_SH = ROOT / "simple" / "follow.sh"
PREP_ID = "8de1d60065b1e8e084c31c202e47367f28c8b89f11b4e895873f775bc0f7ba68"
PREP_FILES = (
    "preparation.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer-manifest.json",
    "wikipedia/stream.json",
    "wikipedia/documents.jsonl",
    "wikipedia/tokens.u16",
    "wikipedia/mask.u8",
    "conversation/stream.json",
    "conversation/documents.jsonl",
    "conversation/tokens.u16",
    "conversation/mask.u8",
)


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


def _extract_chain_sync_script():
    text = FOLLOW_SH.read_text(encoding="utf-8")
    m = re.search(
        r'python3 - "\$MIRROR" <<\'PY\'\r?\n(.*?)\r?\nPY',
        text,
        re.DOTALL,
    )
    if not m:
        raise AssertionError("could not locate chain sync block in simple/follow.sh")
    return m.group(1)


def _make_chain(n):
    chain = []
    for i in range(n):
        prev = hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest() if chain else None
        chain.append({
            "index": i,
            "kind": "initial" if i == 0 else "final" if i == n - 1 else "progress",
            "control": {"phase": "wikipedia", "cursor": i * 10},
            "state": f"{i:064x}",
            "model": f"{i + 1:064x}",
            "previous": prev,
        })
    return chain


class FollowScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.mirror = Path(self.tmp.name)
        self.script = _extract_chain_sync_script()

    def tearDown(self):
        self.tmp.cleanup()

    def _run_sync(self):
        buf = io.StringIO()
        ns = {"__name__": "__main__"}
        with mock.patch.object(sys, "argv", ["sync.py", str(self.mirror)]), contextlib.redirect_stdout(buf):
            exec(compile(self.script, str(FOLLOW_SH), "exec"), ns)
        return buf.getvalue()

    def test_extends_valid_chain_and_ignores_partial_trailing_line(self):
        chain = _make_chain(3)
        (self.mirror / "chain.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain[:2]),
            encoding="utf-8",
        )
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain) + '{"index": 3',
            encoding="utf-8",
        )
        self._run_sync()
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def test_truncated_tmp_does_not_overwrite_longer_local_chain(self):
        chain = _make_chain(3)
        original = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain)
        (self.mirror / "chain.jsonl").write_text(original, encoding="utf-8")
        (self.mirror / "chain.tmp").write_text(json.dumps(chain[0], sort_keys=True) + "\n", encoding="utf-8")
        out = self._run_sync()
        self.assertIn("truncated", out)
        self.assertEqual((self.mirror / "chain.jsonl").read_text(encoding="utf-8"), original)

    def test_broken_link_or_divergent_tmp_keeps_local_chain(self):
        chain = _make_chain(2)
        original = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain)
        (self.mirror / "chain.jsonl").write_text(original, encoding="utf-8")

        divergent = _make_chain(3)
        divergent[0]["state"] = "f" * 64
        for i in range(1, len(divergent)):
            divergent[i]["previous"] = hashlib.sha256(
                json.dumps(divergent[i - 1], sort_keys=True).encode()
            ).hexdigest()
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in divergent),
            encoding="utf-8",
        )
        out = self._run_sync()
        self.assertIn("diverges", out)
        self.assertEqual((self.mirror / "chain.jsonl").read_text(encoding="utf-8"), original)

        bad_link = _make_chain(3)
        bad_link[2]["previous"] = "0" * 64
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in bad_link),
            encoding="utf-8",
        )
        self._run_sync()
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def test_missing_previous_key_leaves_no_chain_and_next_valid_sync_succeeds(self):
        chain = _make_chain(2)
        bad_first = {k: v for k, v in chain[0].items() if k != "previous"}
        (self.mirror / "chain.tmp").write_text(json.dumps(bad_first, sort_keys=True) + "\n", encoding="utf-8")
        self._run_sync()
        self.assertFalse((self.mirror / "chain.jsonl").exists())

        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain),
            encoding="utf-8",
        )
        self._run_sync()
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def test_verifies_mirrored_release_weights_in_script(self):
        text = FOLLOW_SH.read_text(encoding="utf-8")
        self.assertIn("simple/ovl.py verify --run", text)
        self.assertIn("--weights", text)
        self.assertIn("base-model.pt", text)
        self.assertIn("conversation-model.pt", text)

    def test_final_chain_missing_model_exits_nonzero_and_keeps_verified_mirror(self):
        bash, extra_bin = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")

        work = Path(self.tmp.name) / "work"
        prep = work / "hf" / "prepared" / PREP_ID
        for rel in PREP_FILES:
            p = prep / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
        (prep / ".verified").write_text("", encoding="utf-8")

        mirror = work / "mirror"
        mirror.mkdir(parents=True, exist_ok=True)
        (mirror / "ckpt-00000.pt").write_bytes(b"ckpt0")
        (mirror / "base-model.pt").write_bytes(b"verified-base")
        # conversation-model.pt is intentionally absent to simulate a failed download.

        chain = _make_chain(2)
        remote_chain = work / "remote_chain.jsonl"
        chain_text = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain)
        remote_chain.write_text(chain_text, encoding="utf-8")

        stub_bin = work / "bin"
        stub_bin.mkdir()
        for cmd in ("aria2c", "rsync", "pip"):
            _write_stub(stub_bin, cmd, "exit 0\n")
        _write_stub(stub_bin, "sleep", 'echo "unexpected sleep $*" >&2; exit 99\n')
        _write_stub(stub_bin, "nvidia-smi", 'echo "MockGPU, 24576 MiB, 550.0"\n')
        _write_stub(stub_bin, "ssh", f'cat "{remote_chain.as_posix()}"\n')
        _write_stub(
            stub_bin,
            "python3",
            'exec "$REAL_PYTHON" "$@"\n',
        )
        _write_stub(
            stub_bin,
            "python",
            """
case "$*" in
  *"--segment 0"*)
    echo "segment 0->1 (wikipedia): MATCH"
    exit 0
    ;;
  *"--weights "*)
    echo "weights MATCH"
    exit 0
    ;;
esac
exec "$REAL_PYTHON" "$@"
""",
        )

        env = os.environ.copy()
        path_parts = [str(stub_bin)]
        if extra_bin:
            path_parts.append(extra_bin)
        path_parts.append(env.get("PATH", ""))
        env["PATH"] = os.pathsep.join(path_parts)
        env["WORK"] = work.as_posix()
        env["TRAIN"] = "user@host"
        env["REAL_PYTHON"] = sys.executable

        res = subprocess.run([bash, str(FOLLOW_SH)], env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(res.returncode, 0)
        combined = res.stdout + res.stderr + (work / "follow.log").read_text(encoding="utf-8")
        self.assertIn("conversation-model.pt", combined)
        self.assertEqual((mirror / "chain.jsonl").read_text(encoding="utf-8"), chain_text)
        self.assertEqual((mirror / "base-model.pt").read_bytes(), b"verified-base")

    def test_shell_syntax_on_posix(self):
        bash, _ = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")
        res = subprocess.run([bash, "-n", str(FOLLOW_SH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
