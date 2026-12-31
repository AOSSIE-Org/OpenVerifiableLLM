"""Tests for simple/follow.sh chain mirroring and weights verification."""

import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from shell_helpers import bash, stub_env, write_stub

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
        self.mirror = Path(self.tmp.name) / "mirror"
        self.mirror.mkdir()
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
        with self.assertRaisesRegex(SystemExit, "diverges") as raised:
            self._run_sync()
        for head in (chain[-1], divergent[-1]):
            self.assertIn(hashlib.sha256(json.dumps(head, sort_keys=True).encode()).hexdigest(), str(raised.exception))
        self.assertEqual((self.mirror / "chain.jsonl").read_text(encoding="utf-8"), original)

        bad_link = _make_chain(2) + [{"index": 2}]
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

    def test_corrupt_local_chain_backed_up_and_repaired_from_valid_remote(self):
        chain = _make_chain(2)
        (self.mirror / "chain.jsonl").write_text('{"index": 0', encoding="utf-8")
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain),
            encoding="utf-8",
        )
        out = self._run_sync()
        self.assertIn("chain.jsonl.corrupt", out)
        self.assertEqual((self.mirror / "chain.jsonl.corrupt").read_text(encoding="utf-8"), '{"index": 0')
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def test_corrupt_chain_interrupted_between_replacements_recovers_on_restart(self):
        chain = _make_chain(2)
        corrupt_text = '{"index": 0'
        (self.mirror / "chain.jsonl").write_text(corrupt_text, encoding="utf-8")
        (self.mirror / "chain.tmp").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain) + '{"index": 2',
            encoding="utf-8",
        )

        verdicts = self.mirror.parent / "segments.txt"
        verdicts.write_text("0 MATCH\n")
        real_replace = os.replace
        calls = []

        def interrupt_on_second_replace(src, dst):
            calls.append((Path(src).name, Path(dst).name))
            if len(calls) == 1:
                return real_replace(src, dst)
            raise RuntimeError("interrupted before installing chain.jsonl")

        with mock.patch("os.replace", side_effect=interrupt_on_second_replace):
            with self.assertRaisesRegex(RuntimeError, "interrupted before installing chain.jsonl"):
                self._run_sync()

        self.assertEqual(calls, [("chain.jsonl", "chain.jsonl.corrupt"), ("chain.part", "chain.jsonl")])
        self.assertEqual(verdicts.read_text(), "")
        self.assertFalse((self.mirror / "chain.jsonl").exists())
        self.assertEqual((self.mirror / "chain.jsonl.corrupt").read_text(encoding="utf-8"), corrupt_text)
        self.assertTrue((self.mirror / "chain.part").is_file())

        self._run_sync()
        self.assertEqual((self.mirror / "chain.jsonl.corrupt").read_text(encoding="utf-8"), corrupt_text)
        after = [json.loads(l) for l in (self.mirror / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(after, chain)

    def _prepare_shell_workspace(self, work, chain, rsync_script="exit 0\n"):
        prep = work / "hf" / "prepared" / PREP_ID
        for rel in PREP_FILES:
            p = prep / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("{}", encoding="utf-8")
        (prep / ".verified").write_text("", encoding="utf-8")

        mirror = work / "mirror"
        mirror.mkdir(parents=True, exist_ok=True)
        for k in range(len(chain) - 1):
            (mirror / f"ckpt-{k:05d}.pt").write_bytes(f"ckpt{k}".encode())

        remote_chain = work / "remote_chain.jsonl"
        chain_text = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain)
        remote_chain.write_text(chain_text, encoding="utf-8")

        stub_bin = work / "bin"
        stub_bin.mkdir(parents=True, exist_ok=True)
        for cmd in ("aria2c", "pip"):
            write_stub(stub_bin, cmd, "exit 0\n")
        write_stub(stub_bin, "rsync", rsync_script)
        write_stub(stub_bin, "sleep", 'echo "unexpected sleep $*" >&2; exit 99\n')
        write_stub(stub_bin, "nvidia-smi", 'echo "MockGPU, 24576 MiB, 550.0"\n')
        write_stub(stub_bin, "ssh", f'cat "{remote_chain.as_posix()}"\n')
        write_stub(stub_bin, "python3", 'exec "$REAL_PYTHON" "$@"\n')
        write_stub(
            stub_bin,
            "python",
            """
case "$*" in
  *"--segment "*)
    seg=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "--segment" ]; then seg="$arg"; break; fi
      prev="$arg"
    done
    echo "segment $seg->$((seg + 1)) (wikipedia): MATCH"
    exit 0
    ;;
  *"--weights "*)
    w=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "--weights" ]; then w="$arg"; break; fi
      prev="$arg"
    done
    content=$(cat "$w")
    case "$content" in
      log-error) echo "weights $w: MATCH chain entry 1"; echo "Permission denied" >&2; exit 1 ;;
      valid-base) echo "weights $w: MATCH chain entry 1"; exit 0 ;;
      valid-final) echo "weights $w: MATCH chain entry 2"; exit 0 ;;
      *) echo "weights $w: NOT in the chain"; exit 1 ;;
    esac
    ;;
esac
exec "$REAL_PYTHON" "$@"
""",
        )
        return mirror, stub_bin, chain_text

    def _run_follow_shell(self, work, stub_bin):
        env = stub_env(stub_bin, WORK=work.as_posix(), TRAIN="user@host")
        return subprocess.run([bash(), str(FOLLOW_SH)], env=env, capture_output=True, text=True, timeout=30)

    def _make_release_chain(self):
        chain = _make_chain(3)
        chain[1]["kind"] = "base"
        chain[2]["previous"] = hashlib.sha256(json.dumps(chain[1], sort_keys=True).encode()).hexdigest()
        return chain

    def test_verifies_mirrored_release_weights_in_script(self):
        text = FOLLOW_SH.read_text(encoding="utf-8")
        self.assertIn("simple/ovl.py verify --run", text)
        self.assertIn("--weights", text)
        self.assertIn("base-model.pt", text)
        self.assertIn("conversation-model.pt", text)

    def test_final_chain_missing_model_exits_nonzero_and_keeps_verified_mirror(self):

        work = Path(self.tmp.name) / "work"
        chain = self._make_release_chain()
        mirror, stub_bin, chain_text = self._prepare_shell_workspace(work, chain)
        (mirror / "base-model.pt").write_bytes(b"valid-base")
        # conversation-model.pt is intentionally absent to simulate a failed download.

        res = self._run_follow_shell(work, stub_bin)
        self.assertNotEqual(res.returncode, 0)
        combined = res.stdout + res.stderr + (work / "follow.log").read_text(encoding="utf-8")
        self.assertIn("conversation-model.pt", combined)
        self.assertEqual((mirror / "chain.jsonl").read_text(encoding="utf-8"), chain_text)
        self.assertEqual((mirror / "base-model.pt").read_bytes(), b"valid-base")

    def test_final_chain_all_valid_weights_exits_zero(self):

        work = Path(self.tmp.name) / "work_ok"
        chain = self._make_release_chain()
        mirror, stub_bin, _ = self._prepare_shell_workspace(work, chain)
        (mirror / "base-model.pt").write_bytes(b"valid-base")
        (mirror / "conversation-model.pt").write_bytes(b"valid-final")

        res = self._run_follow_shell(work, stub_bin)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("2 MATCH, 0 MISMATCH", res.stdout)

    def test_operational_failure_preserves_verified_weights(self):
        work = Path(self.tmp.name) / "write_failure"
        mirror, stubs, _ = self._prepare_shell_workspace(work, self._make_release_chain())
        base = mirror / "base-model.pt"
        base.write_bytes(b"log-error")
        (mirror / "conversation-model.pt").write_bytes(b"valid-final")
        result = self._run_follow_shell(work, stubs)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("keeping mirrored weights", result.stderr)
        self.assertEqual(base.read_bytes(), b"log-error")

    def test_corrupt_chain_quarantines_checkpoints_even_without_replacement(self):
        (self.mirror / "chain.jsonl").write_text("broken")
        (self.mirror / "chain.tmp").write_text("")
        checkpoint = self.mirror / "ckpt-00000.pt"
        checkpoint.write_bytes(b"old")
        self._run_sync()
        self.assertFalse(checkpoint.exists())
        self.assertEqual(next(self.mirror.glob("quarantine-*/ckpt-00000.pt")).read_bytes(), b"old")

    def test_final_chain_rejects_wrong_phase_and_recovers_after_tampered_model(self):

        # Case 1: base weights copied to conversation-model.pt must fail phase binding and move aside.
        work_swap = Path(self.tmp.name) / "work_swap"
        chain = self._make_release_chain()
        mirror_swap, stub_swap, chain_text = self._prepare_shell_workspace(work_swap, chain)
        (mirror_swap / "base-model.pt").write_bytes(b"valid-base")
        (mirror_swap / "conversation-model.pt").write_bytes(b"valid-base")

        res_swap = self._run_follow_shell(work_swap, stub_swap)
        self.assertNotEqual(res_swap.returncode, 0)
        combined_swap = res_swap.stdout + res_swap.stderr + (work_swap / "follow.log").read_text(encoding="utf-8")
        self.assertIn("expected final", combined_swap)
        self.assertFalse((mirror_swap / "conversation-model.pt").exists())
        self.assertTrue((mirror_swap / "conversation-model.pt.rejected").is_file())
        self.assertEqual((mirror_swap / "base-model.pt").read_bytes(), b"valid-base")
        self.assertEqual((mirror_swap / "chain.jsonl").read_text(encoding="utf-8"), chain_text)

        # Case 2: tampered/partial weights fail and get moved aside, then a re-run fetches valid weights and exits 0.
        work_tamper = Path(self.tmp.name) / "work_tamper"
        good_conv = work_tamper / "remote_conversation.pt"
        rsync_sync = f"""
mirror="{(work_tamper / 'mirror').as_posix()}"
if [ ! -f "$mirror/conversation-model.pt" ] && [ -f "$mirror/conversation-model.pt.rejected" ]; then
  cp "{good_conv.as_posix()}" "$mirror/conversation-model.pt"
fi
"""
        mirror_t, stub_t, _ = self._prepare_shell_workspace(work_tamper, chain, rsync_script=rsync_sync)
        good_conv.write_bytes(b"valid-final")
        (mirror_t / "base-model.pt").write_bytes(b"valid-base")
        (mirror_t / "conversation-model.pt").write_bytes(b"tampered-partial")

        res_first = self._run_follow_shell(work_tamper, stub_t)
        self.assertNotEqual(res_first.returncode, 0)
        self.assertFalse((mirror_t / "conversation-model.pt").exists())
        self.assertTrue((mirror_t / "conversation-model.pt.rejected").is_file())

        res_retry = self._run_follow_shell(work_tamper, stub_t)
        self.assertEqual(res_retry.returncode, 0, res_retry.stderr + res_retry.stdout)
        self.assertEqual((mirror_t / "conversation-model.pt").read_bytes(), b"valid-final")

    def test_shell_restart_after_corrupt_chain_interruption_ignores_incomplete_trailing_line(self):

        work = Path(self.tmp.name) / "work_restart"
        chain = self._make_release_chain()
        mirror, stub_bin, chain_text = self._prepare_shell_workspace(work, chain)
        write_stub(stub_bin, "rsync", """
touch "$WORK/mirror/ckpt-00000.pt" "$WORK/mirror/ckpt-00001.pt"
printf valid-base > "$WORK/mirror/base-model.pt"
printf valid-final > "$WORK/mirror/conversation-model.pt"
""")

        corrupt_text = '{"index": 0'
        poll1_remote = "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain[:2]) + '{"index": 2, "kind": "final"'
        (mirror / "chain.jsonl").write_text(corrupt_text, encoding="utf-8")
        (mirror / "chain.tmp").write_text(poll1_remote, encoding="utf-8")

        real_replace = os.replace
        calls = []

        def interrupt_on_second_replace(src, dst):
            calls.append((Path(src).name, Path(dst).name))
            if len(calls) == 1:
                return real_replace(src, dst)
            raise RuntimeError("interrupted before installing chain.jsonl")

        with mock.patch("os.replace", side_effect=interrupt_on_second_replace), \
             mock.patch.object(sys, "argv", ["sync.py", str(mirror)]), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "interrupted before installing chain.jsonl"):
                exec(compile(self.script, str(FOLLOW_SH), "exec"), {"__name__": "__main__"})

        self.assertFalse((mirror / "chain.jsonl").exists())
        self.assertEqual((mirror / "chain.jsonl.corrupt").read_text(encoding="utf-8"), corrupt_text)
        (mirror / "chain.part").write_text('{"index": 99', encoding="utf-8")

        remote_chain = work / "remote_chain.jsonl"
        remote_chain.write_text(poll1_remote, encoding="utf-8")
        slept_flag = work / "slept"
        full_remote = work / "full_remote_chain.jsonl"
        full_remote.write_text(chain_text + '{"index": 3, "kind": "progress"', encoding="utf-8")
        write_stub(
            stub_bin,
            "sleep",
            f"""
if [ -f "{slept_flag.as_posix()}" ]; then
  echo "unexpected second sleep $*" >&2
  exit 99
fi
touch "{slept_flag.as_posix()}"
cp "{full_remote.as_posix()}" "{remote_chain.as_posix()}"
exit 0
""",
        )

        res = self._run_follow_shell(work, stub_bin)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertTrue(slept_flag.is_file())
        self.assertEqual((mirror / "chain.jsonl.corrupt").read_text(encoding="utf-8"), corrupt_text)
        self.assertEqual((mirror / "chain.jsonl").read_text(encoding="utf-8"), chain_text)
        self.assertEqual((work / "segments.txt").read_text(encoding="utf-8").splitlines(), ["0 MATCH", "1 MATCH"])
        self.assertIn("all 2 segments checked: 2 MATCH, 0 MISMATCH", res.stdout)
        self.assertNotIn("segment 2->3", res.stdout + (work / "follow.log").read_text(encoding="utf-8"))

    def test_shell_syntax_on_posix(self):
        res = subprocess.run([bash(), "-n", str(FOLLOW_SH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
