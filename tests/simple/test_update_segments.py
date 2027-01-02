"""Random segment checks pick from segments that train and always replay the ones without an update."""
import argparse
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
_spec = importlib.util.spec_from_file_location("ovl_update_segments", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovl)
import segments  # noqa: E402

# The released run from entry 30 on: base -> transition -> epoch -> transition -> epoch ->
# transition -> final, where each transition keeps the global_step of the entry before it.
RELEASE_TAIL_STEPS = [542400, 560177, 560177, 560324, 560324, 560471, 560471, 560618]


def chain_with_steps(steps):
    return [{"index": i, "kind": "progress", "control": {"global_step": s}, "state": f"{i:064x}", "model": "m"}
            for i, s in enumerate(steps)]


class UpdateSegmentsTests(unittest.TestCase):
    def test_transitions_have_no_update(self):
        self.assertEqual(segments.update_segments(chain_with_steps(RELEASE_TAIL_STEPS)), ([0, 2, 4, 6], [1, 3, 5]))

    def test_released_run_shape(self):
        # 31 segments of Wikipedia training, then the conversation tail: 37 segments, 3 without an update.
        steps = [i * 18080 for i in range(31)] + [560177] + RELEASE_TAIL_STEPS[2:]
        training, still = segments.update_segments(chain_with_steps(steps))
        self.assertEqual((len(training), still), (34, [31, 33, 35]))

    def test_step_going_down_is_replayed_every_time(self):
        # Only a later step trains; one that goes down is put with the segments always replayed.
        self.assertEqual(segments.update_segments(chain_with_steps([0, 10, 5, 7])), ([0, 2], [1]))
        with mock.patch.object(segments.secrets, "randbelow", return_value=0):
            self.assertEqual(segments.random_segments(chain_with_steps([0, 10, 5, 7]), 1), [0, 1])

    def test_unreadable_steps_count_as_training(self):
        chain = [{"index": 0}, {"index": 1, "control": {}}, {"index": 2, "control": {"global_step": True}},
                 {"index": 3, "control": {"global_step": 5}}, {"index": 4, "control": {"global_step": 5.0}}]
        self.assertEqual(segments.update_segments(chain), ([0, 1, 2, 3], []))

    def test_fork_entry_has_no_update(self):
        # cmd_fork copies the boundary's control into the fork entry, so its global_step is unchanged.
        chain = chain_with_steps([0, 10, 10, 20])
        chain[2]["kind"] = "fork"
        self.assertEqual(segments.update_segments(chain), ([0, 2], [1]))

    def test_random_segments(self):
        chain = chain_with_steps(RELEASE_TAIL_STEPS)
        for pick, expected in ((0, 0), (1, 2), (2, 4), (3, 6)):
            with self.subTest(pick=pick), mock.patch.object(segments.secrets, "randbelow", return_value=pick):
                self.assertEqual(segments.random_segments(chain, 1), sorted({expected, 1, 3, 5}))
        self.assertEqual(segments.random_segments(chain, 10), list(range(7)))  # capped by the training segments
        with mock.patch.object(segments.secrets, "randbelow", return_value=0):  # chosen segments aren't drawn again
            self.assertEqual(segments.random_segments(chain, 1, [0, 0]), [0, 1, 2, 3, 5])

    def test_ovl_uses_the_shared_rule(self):
        self.assertIs(ovl.update_segments, segments.update_segments)
        self.assertIs(ovl.random_segments, segments.random_segments)


class ForkRuleTests(unittest.TestCase):
    """One fork rule for ovl.py verify (#451) and verify_segment.sh (#515)."""

    @staticmethod
    def fork_chain(forks, length=8):
        chain = chain_with_steps([10 * i - 10 * sum(f <= i for f in forks) for i in range(length)])
        for f in forks:
            chain[f]["kind"] = "fork"
        return chain

    def test_no_fork_starts_at_0(self):
        self.assertEqual(segments.first_own_segment(chain_with_steps(RELEASE_TAIL_STEPS)), 0)

    def test_one_fork_starts_at_the_segment_ending_at_it(self):
        chain = self.fork_chain([4])
        self.assertEqual(segments.first_own_segment(chain), 3)
        self.assertEqual(ovl.first_own_segment(chain), 3)
        with mock.patch.object(segments.secrets, "randbelow", return_value=0):
            self.assertEqual(segments.random_segments(chain, 10), [3, 4, 5, 6])

    def test_entry_0_is_never_a_fork_point(self):
        chain = chain_with_steps([0, 10, 20])
        chain[0]["kind"] = "fork"
        self.assertEqual(segments.first_own_segment(chain), 0)

    def test_two_fork_entries_are_refused_by_both_paths(self):
        # `ovl.py fork` only forks an unforked boundary, so a real record has one fork entry at most;
        # with two, neither the first (#451) nor the last (#515) is safe to guess.
        chain = self.fork_chain([2, 5])
        with self.assertRaisesRegex(ValueError, r"the chain has 2 fork entries \(2, 5\)"):
            segments.first_own_segment(chain)
        with self.assertRaises(ValueError):
            segments.random_segments(chain, 1)
        with self.assertRaisesRegex(SystemExit, "2 fork entries"):
            ovl.first_own_segment(chain)

    def test_ovl_uses_the_shared_rule(self):
        self.assertIs(ovl.shared, segments)


class VerifySelectionTests(unittest.TestCase):
    """cmd_verify with verify_segment mocked: which segments replay, and how they are reported."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.write_chain(chain_with_steps(RELEASE_TAIL_STEPS))

    @staticmethod
    def read_chain(run):
        return [json.loads(line) for line in (Path(run) / "chain.jsonl").read_text().splitlines()]

    def write_chain(self, chain):
        chain[0]["kind"] = "initial"
        (self.run / "chain.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, random_count, segment=None, picks=(0,), bad=(3,), init_ok=False, codes=None):
        seen, reports = [], []

        def fake_verify(data, run, chain, k):
            seen.append(k)
            return k not in bad  # by default segment 3 (a transition) mismatches, to see it reported

        a = argparse.Namespace(run=str(self.run), data=str(self.run / "data"), weights=None, segment=segment,
                               random=random_count, all=False, anchor=None, no_anchor=True)
        draws = iter(picks)
        out = io.StringIO()
        with mock.patch.object(ovl, "read_chain", side_effect=self.read_chain), \
                mock.patch.object(ovl, "check_recipe_and_data"), \
                mock.patch.object(ovl, "check_anchor", return_value=None), \
                mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
                mock.patch.object(ovl, "model_digest", return_value="m"), \
                mock.patch.object(ovl, "state_digest", return_value=f"{0:064x}" if init_ok else "s"), \
                mock.patch.object(ovl, "initial_control", return_value={"global_step": RELEASE_TAIL_STEPS[0]}
                                  if init_ok else {}), \
                mock.patch.object(ovl, "verify_segment", side_effect=fake_verify), \
                mock.patch.object(ovl, "_write_verification_report", side_effect=lambda run, chain, r: reports.append(r)), \
                mock.patch.object(segments.secrets, "randbelow", side_effect=lambda n: next(draws) % n), \
                redirect_stdout(out):
            try:
                ovl.cmd_verify(a)
                code = 0
            except SystemExit as exit_:
                code = exit_.code  # without init_ok the fake entries don't match the initialization
        if codes is not None:
            codes.append(code)
        return seen, reports[-1], out.getvalue()

    def test_random_pick_is_a_training_segment_and_still_segments_are_added(self):
        for pick, expected in ((0, 0), (1, 2), (2, 4), (3, 6)):
            with self.subTest(pick=pick):
                self.assertEqual(self.verify(1, picks=(pick,))[0], sorted({expected, 1, 3, 5}))

    def test_random_count_is_capped_by_the_training_segments(self):
        self.assertEqual(self.verify(10, picks=(0,) * 10)[0], [0, 1, 2, 3, 4, 5, 6])

    def test_chosen_segments_are_not_drawn_again(self):
        self.assertEqual(self.verify(1, segment=[0], picks=(0,))[0], [0, 1, 2, 3, 5])

    def test_without_random_only_chosen_segments_replay(self):
        self.assertEqual(self.verify(0, segment=[4])[0], [4])

    def test_report_names_both_groups(self):
        _, report, out = self.verify(1, picks=(2,))
        checks = [c for c in report["checks"] if "segment" in c]
        self.assertEqual([(c["segment"][0], c["updates"]) for c in checks],
                         [(1, False), (3, False), (4, True), (5, False)])
        self.assertIn("training segment 4 MATCH; no-update segments 1 MATCH, 3 MISMATCH, 5 MATCH", out)

    def test_all_match_passes_with_exit_code_0(self):
        codes = []
        _, report, out = self.verify(1, picks=(2,), bad=(), init_ok=True, codes=codes)
        self.assertEqual((report["result"], codes), ("PASS", [0]))
        self.assertIn("initialization: MATCH", out)

    def test_no_update_mismatch_fails_with_exit_code_1(self):
        codes = []
        _, report, out = self.verify(1, picks=(2,), bad=(3,), init_ok=True, codes=codes)
        self.assertEqual((report["result"], codes), ("FAIL", [1]))
        self.assertIn("no-update segments 1 MATCH, 3 MISMATCH, 5 MATCH", out)

    def test_summary_without_still_segments(self):
        self.assertEqual(ovl.segment_summary([{"segment": [0, 1], "match": True},
                                              {"segment": [2, 3], "updates": True, "match": False}]),
                         "training segments 0 MATCH, 2 MISMATCH")


    def test_two_fork_entries_stop_verify(self):
        self.write_chain(ForkRuleTests.fork_chain([2, 5]))
        codes = []
        seen, _, _ = self.verify_stopped(codes)
        self.assertEqual(seen, [])
        self.assertIn("the chain has 2 fork entries (2, 5)", codes[0])

    def verify_stopped(self, codes):
        with mock.patch.object(ovl, "read_chain", side_effect=self.read_chain), \
                mock.patch.object(ovl, "verify_segment") as replay, mock.patch.object(ovl, "check_recipe_and_data"), \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as stop:
                ovl.cmd_verify(argparse.Namespace(run=str(self.run), data="d", weights=None, segment=None,
                                                  random=1, all=False, anchor=None, no_anchor=True))
        codes.append(stop.exception.code)
        return [c.args[3] for c in replay.call_args_list], None, None


if __name__ == "__main__":
    unittest.main()
