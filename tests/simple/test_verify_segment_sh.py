"""Tests for simple/verify_segment.sh selector and pre-fetch validation."""

import contextlib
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
VERIFY_SH = ROOT / "simple" / "verify_segment.sh"
# The selector imports simple/segments.py; the script runs from the repository root, these tests may not.
sys.path.insert(0, str(ROOT / "simple"))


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


def _extract_python_blocks():
    text = VERIFY_SH.read_text(encoding="utf-8")
    blocks = re.findall(r'<<\'PY\'\r?\n(.*?)\r?\nPY', text, re.DOTALL)
    if len(blocks) < 3:
        raise AssertionError("expected three Python blocks in simple/verify_segment.sh")
    return blocks[0], blocks[1], blocks[2]


def _exec_block(code, argv):
    buf = io.StringIO()
    ns = {"__name__": "__main__"}
    with mock.patch.object(sys, "argv", ["verify_segment.py", *argv]), contextlib.redirect_stdout(buf):
        try:
            exec(compile(code, str(VERIFY_SH), "exec"), ns)
            return 0, buf.getvalue()
        except SystemExit as exc:
            msg = exc.code if isinstance(exc.code, str) else ""
            rc = exc.code if isinstance(exc.code, int) else 1
            return rc, msg


class VerifySegmentScriptTests(unittest.TestCase):
    def setUp(self):
        self.precheck, self.selector, self.checkpoints = _extract_python_blocks()
        self.tmp = tempfile.TemporaryDirectory()
        self.chain_path = Path(self.tmp.name) / "chain.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_precheck_rejects_invalid_k_and_segments(self):
        for segs, k in (
            ("", "0"),
            ("", "-2"),
            ("", "abc"),
            ("", "\u00b2"),
            ("", "\u0660"),
            ("   ", "1"),
            ("-1", "1"),
            ("1 foo", "1"),
            ("\u00b2", "1"),
            ("0 \u00b2", "1"),
        ):
            rc, msg = _exec_block(self.precheck, [segs, k])
            self.assertNotEqual(rc, 0, f"expected failure for segs={segs!r}, k={k!r}")
            self.assertTrue(msg)

        for segs, k in (("", "1"), ("", "3"), ("0 2", "1")):
            rc, _ = _exec_block(self.precheck, [segs, k])
            self.assertEqual(rc, 0)

    def _run_verify_sh(self, chain_text, **extra_env):
        bash, extra_bin = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")
        work = Path(self.tmp.name) / "work"
        work.mkdir(exist_ok=True)
        test_chain = work / "remote-chain.jsonl"
        test_chain.write_text(chain_text, encoding="utf-8")
        fetch_log = work / "fetched.log"
        fetch_log.unlink(missing_ok=True)

        stub_bin = work / "bin"
        stub_bin.mkdir(exist_ok=True)
        _write_stub(stub_bin, "pip", "exit 0\n")
        _write_stub(stub_bin, "apt-get", "exit 0\n")
        _write_stub(
            stub_bin,
            "aria2c",
            """
dir="" out="" url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -d) dir="$2"; shift 2 ;;
    -o) out="$2"; shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
printf '%s\\n' "$url" >> "$FETCH_LOG"
if [ "$out" = "chain.jsonl" ]; then
  mkdir -p "$dir"
  cp "$TEST_CHAIN" "$dir/$out"
fi
""",
        )
        _write_stub(
            stub_bin,
            "python",
            """
if [ "${1:-}" = "-" ]; then
  exec "$REAL_PYTHON" "$@"
fi
printf 'ovl %s\\n' "$*" >> "$FETCH_LOG"
exit 0
""",
        )

        env = os.environ.copy()
        path_parts = [str(stub_bin)]
        if extra_bin:
            path_parts.append(extra_bin)
        path_parts.append(env.get("PATH", ""))
        env["PATH"] = os.pathsep.join(path_parts)
        env["WORK"] = work.as_posix()
        env["FETCH_LOG"] = fetch_log.as_posix()
        env["TEST_CHAIN"] = test_chain.as_posix()
        env["REAL_PYTHON"] = sys.executable
        env.pop("SEGMENTS", None)
        env.pop("K", None)
        env["OVL_DEVICE"] = "cpu"
        env.update(extra_env)

        res = subprocess.run([bash, str(VERIFY_SH)], env=env, capture_output=True, text=True, timeout=30)
        fetched = fetch_log.read_text(encoding="utf-8").splitlines() if fetch_log.exists() else []
        return res, fetched

    def test_selector_deduplicates_segments_and_rejects_blank_lines(self):
        entries = [{"index": i, "control": {"global_step": 10 * i}} for i in range(4)]
        self.chain_path.write_text(
            "\n".join(json.dumps(e) for e in entries) + "\n",
            encoding="utf-8",
        )
        rc, out = _exec_block(self.selector, [str(self.chain_path), "2 0 2", "1"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), "0 2")

        rc_rand, out_rand = _exec_block(self.selector, [str(self.chain_path), "", "5"])
        self.assertEqual(rc_rand, 0)
        self.assertEqual(out_rand.strip(), "0 1 2")

        self.chain_path.write_text(
            "\n".join(json.dumps(e) for e in entries) + "\n\n",
            encoding="utf-8",
        )
        rc_blank, msg_blank = _exec_block(self.selector, [str(self.chain_path), "0", "1"])
        self.assertNotEqual(rc_blank, 0)
        self.assertIn("could not be parsed", msg_blank)

    def test_selector_draws_training_segments_and_adds_ones_without_an_update(self):
        # Entries 1->2 and 3->4 keep the same global_step (a phase or epoch transition).
        steps = [0, 10, 10, 20, 20, 30]
        entries = [{"index": i, "control": {"global_step": s}} for i, s in enumerate(steps)]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        seen = set()
        for _ in range(40):
            rc, out = _exec_block(self.selector, [str(self.chain_path), "", "1"])
            self.assertEqual(rc, 0)
            picked = [int(x) for x in out.split()]
            self.assertEqual(picked, sorted(picked))
            self.assertTrue({1, 3} <= set(picked))
            drawn = set(picked) - {1, 3}
            self.assertEqual(len(drawn), 1)
            self.assertTrue(drawn <= {0, 2, 4})
            seen |= drawn
        self.assertEqual(seen, {0, 2, 4})

        rc_all, out_all = _exec_block(self.selector, [str(self.chain_path), "", "9"])
        self.assertEqual(rc_all, 0)
        self.assertEqual(out_all.strip(), "0 1 2 3 4")

        # Chosen segments are taken as given, including ones without an update.
        rc_chosen, out_chosen = _exec_block(self.selector, [str(self.chain_path), "3", "1"])
        self.assertEqual(rc_chosen, 0)
        self.assertEqual(out_chosen.strip(), "3")

    def test_selector_rejects_out_of_range_and_short_chain(self):
        entries = [{"index": i} for i in range(3)]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

        rc, msg = _exec_block(self.selector, [str(self.chain_path), "2", "1"])
        self.assertNotEqual(rc, 0)
        self.assertIn("out of range", msg)

        self.chain_path.write_text(json.dumps({"index": 0}) + "\n", encoding="utf-8")
        rc_short, msg_short = _exec_block(self.selector, [str(self.chain_path), "", "1"])
        self.assertNotEqual(rc_short, 0)
        self.assertIn("need at least 2", msg_short)

    def test_out_of_range_segment_fetches_only_chain_and_stops(self):
        chain_text = "\n".join(json.dumps({"index": i}) for i in range(3)) + "\n"
        res, fetched = self._run_verify_sh(chain_text, SEGMENTS="99")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("out of range", res.stderr)
        self.assertEqual(len(fetched), 1)
        self.assertTrue(fetched[0].endswith("/release/simple-run/chain.jsonl"))

    def test_blank_line_in_chain_fetches_only_chain_and_stops(self):
        chain_text = "\n".join(json.dumps({"index": i}) for i in range(3)) + "\n\n"
        res, fetched = self._run_verify_sh(chain_text, SEGMENTS="0")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("could not be parsed", res.stderr)
        self.assertEqual(len(fetched), 1)
        self.assertTrue(fetched[0].endswith("/release/simple-run/chain.jsonl"))

    def test_invalid_k_or_segments_fetches_nothing(self):
        chain_text = "\n".join(json.dumps({"index": i}) for i in range(3)) + "\n"
        for env_args, needle in (
            ({"K": "0"}, "positive integer"),
            ({"K": "\u00b2"}, "positive integer"),
            ({"SEGMENTS": "\u00b2"}, "non-negative integers"),
        ):
            with self.subTest(env=env_args):
                res, fetched = self._run_verify_sh(chain_text, **env_args)
                self.assertNotEqual(res.returncode, 0)
                self.assertNotIn("Traceback", res.stderr)
                self.assertIn(needle, res.stderr)
                self.assertEqual(fetched, [])

    def test_fetches_chain_before_prepared_data(self):
        text = VERIFY_SH.read_text(encoding="utf-8")
        self.assertLess(text.index('fetch "$RUN_PATH/chain.jsonl"'), text.index("$PREP_FILES"))

    def _fork_chain(self, forks=(31,), length=39):
        # A fork entry keeps the global_step of the boundary it was made from.
        steps = [10 * i - 10 * sum(f <= i for f in forks) for i in range(length)]
        entries = [{"index": i, "kind": "fork" if i in forks else "progress", "control": {"global_step": s}}
                   for i, s in enumerate(steps)]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    def test_fork_selector_picks_from_fork_point_on(self):
        self._fork_chain()
        rc, out = _exec_block(self.selector, [str(self.chain_path), "", "10"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), "30 31 32 33 34 35 36 37")

    def test_fork_selector_refuses_a_chain_with_two_fork_entries(self):
        self._fork_chain(forks=(20, 31))
        rc, msg = _exec_block(self.selector, [str(self.chain_path), "", "1"])
        self.assertNotEqual(rc, 0)
        self.assertIn("the chain has 2 fork entries (20, 31)", msg)

    def test_fork_with_only_its_transition_left_draws_nothing(self):
        # Forked at the last boundary: only the fork segment, which runs no update, is its own.
        self._fork_chain(forks=(38,))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc, out = _exec_block(self.selector, [str(self.chain_path), "", "1"])
        self.assertEqual((rc, out.strip()), (0, "37"))
        self.assertIn("random draws: 0 of 1 requested: no segment that trains is left to draw", err.getvalue())
        self.assertIn("not counted as draws: 37", err.getvalue())

    def test_selector_reports_draws_apart_from_no_update_segments(self):
        steps = [0, 10, 10, 20, 20, 30]
        entries = [{"index": i, "control": {"global_step": s}} for i, s in enumerate(steps)]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        err = io.StringIO()
        with mock.patch("secrets.randbelow", return_value=1), contextlib.redirect_stderr(err):
            rc, out = _exec_block(self.selector, [str(self.chain_path), "", "1"])
        self.assertEqual((rc, out.strip()), (0, "1 2 3"))  # one draw (2) and the two boundary checks (1, 3)
        self.assertEqual(err.getvalue().splitlines(), [
            "random draws: 1 of 1 requested, from the segments that train: segment 2",
            "no-update segments replayed on every random check, not counted as draws: 1, 3"])

    def test_selector_writes_its_pick_for_verify_selection(self):
        steps = [0, 10, 10, 20]
        entries = [{"index": i, "control": {"global_step": s}} for i, s in enumerate(steps)]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        target = Path(self.tmp.name) / "selection.json"
        with mock.patch("secrets.randbelow", return_value=0), contextlib.redirect_stderr(io.StringIO()):
            rc, out = _exec_block(self.selector, [str(self.chain_path), "", "1", str(target)])
        self.assertEqual((rc, out.strip()), (0, "0 1"))
        self.assertEqual(json.loads(target.read_text()), {"requested": 1, "drawn": [0], "no_update": [1], "chosen": []})
        # Chosen segments make no random pick, so nothing is written.
        target.unlink()
        self.assertEqual(_exec_block(self.selector, [str(self.chain_path), "2", "1", str(target)]), (0, "2\n"))
        self.assertFalse(target.exists())

    def test_script_passes_the_pick_to_verify_only_for_a_random_check(self):
        text = VERIFY_SH.read_text(encoding="utf-8")
        self.assertIn('if [ -z "${SEGMENTS:-}" ]; then SELECTION_ARGS=(--selection "$SELECTION"); fi', text)
        self.assertIn('${SELECTION_ARGS[@]+"${SELECTION_ARGS[@]}"}', text)

    def test_selector_refuses_a_random_check_over_an_unclassified_segment(self):
        # One valid update (segment 0) and one missing counter (entry 2): the draw must not land on
        # segment 1, and the check must not skip it, so the selector stops. Chosen segments still run.
        for bad in ({}, {"global_step": None}, {"global_step": True}, {"global_step": 20.0}):
            with self.subTest(bad=bad):
                entries = [{"index": 0, "control": {"global_step": 0}}, {"index": 1, "control": {"global_step": 10}},
                           {"index": 2, "control": bad}]
                self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
                rc, msg = _exec_block(self.selector, [str(self.chain_path), "", "1"])
                self.assertNotEqual(rc, 0)
                self.assertIn("segment 1 is unclassified: entry 2 has no integer control.global_step", msg)
                self.assertEqual(_exec_block(self.selector, [str(self.chain_path), "1", "1"]), (0, "1\n"))

    def test_fork_checkpoints_include_fork_entry_and_deduplicate(self):
        entries = [
            {"index": i, "kind": "fork", "fork": {"from_entry": 30, "documents": []}}
            if i == 31
            else {"index": i, "kind": "progress"}
            for i in range(39)
        ]
        self.chain_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
        run = "release/unlearning-3i-atlas"

        rc, out = _exec_block(self.checkpoints, [str(self.chain_path), run, "30"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines(), [f"{run}/ckpt-00030.pt", f"{run}/ckpt-00031.pt"])

        rc, out = _exec_block(self.checkpoints, [str(self.chain_path), run, "32"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines(), [f"{run}/ckpt-00032.pt"])

        rc, out = _exec_block(self.checkpoints, [str(self.chain_path), run, "30", "31"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines(), [f"{run}/ckpt-00030.pt", f"{run}/ckpt-00031.pt"])

    def test_no_gpu_stops_before_any_fetch(self):
        chain_text = "\n".join(json.dumps({"index": i}) for i in range(3)) + "\n"
        res, fetched = self._run_verify_sh(chain_text, SEGMENTS="0", OVL_DEVICE="", CUDA_VISIBLE_DEVICES="")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("needs an NVIDIA GPU", res.stderr)
        self.assertEqual(fetched, [])

    def test_shell_syntax_on_posix(self):
        bash, _ = _find_posix_bash()
        if not bash:
            self.skipTest("POSIX bash required")
        res = subprocess.run([bash, "-n", str(VERIFY_SH)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
