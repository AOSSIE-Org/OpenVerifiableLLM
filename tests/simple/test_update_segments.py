"""Random segment checks draw from segments that train, always replay the ones without an update,
report the two apart, refuse unclassified segments, and share one fork rule with verify_segment.sh."""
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

# The released run from entry 30 on: progress -> base -> transition -> epoch -> transition ->
# epoch -> transition -> final, where each transition keeps the global_step of the entry before it.
RELEASE_TAIL_STEPS = [542400, 560177, 560177, 560324, 560324, 560471, 560471, 560618]


def chain_with_steps(steps):
    return [{"index": i, "kind": "progress", "control": {"global_step": s}, "state": f"{i:064x}", "model": "m"}
            for i, s in enumerate(steps)]


class UpdateSegmentsTests(unittest.TestCase):
    def test_transitions_have_no_update(self):
        self.assertEqual(segments.update_segments(chain_with_steps(RELEASE_TAIL_STEPS)), ([0, 2, 4, 6], [1, 3, 5], []))

    def test_released_run_shape(self):
        # 31 segments of Wikipedia training, then the conversation tail: 37 segments, 3 without an update.
        steps = [i * 18080 for i in range(31)] + [560177] + RELEASE_TAIL_STEPS[2:]
        training, still, unclassified = segments.update_segments(chain_with_steps(steps))
        self.assertEqual((len(training), still, unclassified), (34, [31, 33, 35], []))

    def test_step_going_down_is_replayed_every_time(self):
        # Only a later step trains; one that goes down is put with the segments always replayed.
        self.assertEqual(segments.update_segments(chain_with_steps([0, 10, 5, 7])), ([0, 2], [1], []))
        with mock.patch.object(segments.secrets, "randbelow", return_value=0):
            self.assertEqual(segments.random_segments(chain_with_steps([0, 10, 5, 7]), 1), [0, 1])

    def test_unreadable_steps_are_unclassified(self):
        # Missing, null, boolean and float steps are not counted as training (or as no update).
        chain = [{"index": 0}, {"index": 1, "control": {}}, {"index": 2, "control": {"global_step": True}},
                 {"index": 3, "control": {"global_step": 5}}, {"index": 4, "control": {"global_step": 5.0}},
                 {"index": 5, "control": {"global_step": 6}}, {"index": 6, "control": {"global_step": None}}]
        self.assertEqual(segments.update_segments(chain), ([], [], [0, 1, 2, 3, 4, 5]))
        self.assertEqual([segments.updates(chain, k) for k in range(6)], [None] * 6)

    def test_one_draw_never_lands_on_a_missing_counter(self):
        # One valid update (segment 0) and one missing counter (entry 2, so segment 1): the single
        # draw must not be spent on segment 1, and segment 1 must not drop out of the check, so a
        # random check refuses the record instead of guessing.
        for bad in ({}, {"global_step": True}):
            with self.subTest(bad=bad):
                chain = chain_with_steps([0, 10, 0])
                chain[2]["control"] = bad
                self.assertEqual(segments.update_segments(chain), ([0], [], [1]))
                with self.assertRaisesRegex(ValueError, "segment 1 is unclassified: entry 2 has no integer"):
                    segments.random_selection(chain, 1)
                with self.assertRaises(ValueError):
                    segments.random_segments(chain, 1)

    def test_fork_entry_has_no_update(self):
        # cmd_fork copies the boundary's control into the fork entry, so its global_step is unchanged.
        chain = chain_with_steps([0, 10, 10, 20])
        chain[2]["kind"] = "fork"
        self.assertEqual(segments.update_segments(chain), ([0, 2], [1], []))

    def test_random_segments(self):
        chain = chain_with_steps(RELEASE_TAIL_STEPS)
        for pick, expected in ((0, 0), (1, 2), (2, 4), (3, 6)):
            with self.subTest(pick=pick), mock.patch.object(segments.secrets, "randbelow", return_value=pick):
                self.assertEqual(segments.random_segments(chain, 1), sorted({expected, 1, 3, 5}))
        self.assertEqual(segments.random_segments(chain, 10), list(range(7)))  # capped by the training segments
        with mock.patch.object(segments.secrets, "randbelow", return_value=0):  # chosen segments aren't drawn again
            self.assertEqual(segments.random_segments(chain, 1, [0, 0]), [0, 1, 2, 3, 5])

    def test_draws_are_kept_apart_from_no_update_segments(self):
        chain = chain_with_steps(RELEASE_TAIL_STEPS)
        with mock.patch.object(segments.secrets, "randbelow", return_value=2):
            selection = segments.random_selection(chain, 1)
        self.assertEqual(selection, {"requested": 1, "drawn": [4], "no_update": [1, 3, 5], "chosen": []})
        self.assertEqual(segments.draw_lines(selection), [
            "random draws: 1 of 1 requested, from the segments that train: segment 4",
            "no-update segments replayed on every random check, not counted as draws: 1, 3, 5"])
        # A chosen segment without an update is listed once, as chosen.
        with mock.patch.object(segments.secrets, "randbelow", return_value=0):
            self.assertEqual(segments.random_selection(chain, 2, [3]),
                             {"requested": 2, "drawn": [0, 2], "no_update": [1, 5], "chosen": [3]})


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
            self.assertEqual(segments.random_selection(chain, 10),
                             {"requested": 10, "drawn": [4, 5, 6], "no_update": [3], "chosen": []})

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
            segments.random_selection(chain, 1)
        with self.assertRaisesRegex(SystemExit, "2 fork entries"):
            ovl.first_own_segment(chain)

    def test_ovl_uses_the_shared_rule(self):
        self.assertIs(ovl.segments, segments)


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
        self.assertEqual(ovl.segment_summary([{"segment": [0, 1], "updates": True, "match": True},
                                              {"segment": [2, 3], "updates": True, "match": False}]),
                         "training segments 0 MATCH, 2 MISMATCH")

    def test_summary_names_unclassified_and_says_zero_only_when_it_is_known(self):
        self.assertEqual(ovl.segment_summary([{"segment": [1, 2], "updates": None, "match": True},
                                              {"segment": [3, 4], "updates": False, "match": True}]),
                         "no-update segment 3 MATCH; unclassified segment 1 MATCH")
        self.assertEqual(ovl.segment_summary([{"segment": [3, 4], "updates": False, "match": True}]),
                         "0 training updates replayed; no-update segment 3 MATCH")

    def test_one_training_draw_is_named_and_boundary_checks_are_listed_apart(self):
        _, report, out = self.verify(1, picks=(2,), bad=())
        self.assertEqual(report["random"], {"requested": 1, "drawn": [4], "no_update": [1, 3, 5], "chosen": []})
        self.assertIn("random draws: 1 of 1 requested, from the segments that train: segment 4\n"
                      "no-update segments replayed on every random check, not counted as draws: 1, 3, 5\n", out)
        self.assertIn("training segment 4 MATCH; no-update segments 1 MATCH, 3 MATCH, 5 MATCH", out)

    def test_one_draw_with_a_missing_counter_stops_before_any_replay(self):
        # One valid update (segment 0) and one missing counter (entry 2).
        for bad in ({}, {"global_step": True}):
            with self.subTest(bad=bad):
                chain = chain_with_steps([0, 10, 0])
                chain[2]["control"] = bad
                self.write_chain(chain)
                codes = []
                with mock.patch.object(ovl, "read_chain", side_effect=self.read_chain), \
                        mock.patch.object(ovl, "_write_verification_report") as write, \
                        mock.patch.object(ovl, "verify_segment") as replay, \
                        mock.patch.object(ovl, "fresh") as fresh, \
                        mock.patch.object(ovl, "check_recipe_and_data"), redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as stop:
                        ovl.cmd_verify(argparse.Namespace(run=str(self.run), data="d", weights=None, segment=None,
                                                          random=1, all=False, anchor=None, no_anchor=True))
                    codes.append(stop.exception.code)
                self.assertIn("--random: segment 1 is unclassified: entry 2 has no integer control.global_step",
                              codes[0])
                self.assertFalse(replay.called or fresh.called or write.called)

    def test_chosen_unclassified_segment_is_replayed_and_reported(self):
        chain = chain_with_steps([0, 10, 0])
        chain[2]["control"] = {}
        self.write_chain(chain)
        seen, report, out = self.verify(0, segment=[0, 1], bad=())
        self.assertEqual(seen, [0, 1])
        self.assertEqual([c["updates"] for c in report["checks"] if "segment" in c], [True, None])
        self.assertIn("training segment 0 MATCH; unclassified segment 1 MATCH", out)

    def test_fork_with_only_its_transition_left_replays_zero_training_updates(self):
        chain = ForkRuleTests.fork_chain([7])  # forked at the last boundary: segment 6 is its only own one
        self.write_chain(chain)
        seen, report, out = self.verify(1, bad=())
        self.assertEqual(seen, [6])
        self.assertEqual(report["random"], {"requested": 1, "drawn": [], "no_update": [6], "chosen": []})
        self.assertIn("random draws: 0 of 1 requested: no segment that trains is left to draw", out)
        self.assertIn("0 training updates replayed; no-update segment 6 MATCH", out)

    def test_all_with_random_replays_every_segment_without_draw_lines(self):
        seen_all = self.verify_all_random()
        self.assertEqual(seen_all[0], list(range(7)))
        self.assertNotIn("random draws", seen_all[2])
        self.assertNotIn("random", seen_all[1])

    def verify_all_random(self):
        with mock.patch.object(ovl, "read_chain", side_effect=self.read_chain), \
                mock.patch.object(ovl, "check_recipe_and_data"), mock.patch.object(ovl, "check_anchor", return_value=None), \
                mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
                mock.patch.object(ovl, "verify_segment", side_effect=lambda d, r, c, k: True) as replay, \
                mock.patch.object(ovl, "_write_verification_report", side_effect=lambda run, chain, r: reports.append(r)), \
                redirect_stdout(io.StringIO()) as out:
            reports = []
            try:
                ovl.cmd_verify(argparse.Namespace(run=str(self.run), data="d", weights=None, segment=None, random=2,
                                                  all=True, anchor=None, no_anchor=True))
            except SystemExit:
                pass  # the fake entries don't match the initialization
        return [c.args[3] for c in replay.call_args_list], reports[-1], out.getvalue()

    def selection_file(self, selection):
        path = self.run / "selection.json"
        path.write_text(json.dumps(selection), encoding="utf-8")
        return str(path)

    def verify_selection(self, segment, selection, random_count=0):
        a = argparse.Namespace(run=str(self.run), data="d", weights=None, segment=segment, random=random_count,
                               all=False, anchor=None, no_anchor=True, selection=self.selection_file(selection))
        reports, out, code = [], io.StringIO(), 0
        with mock.patch.object(ovl, "read_chain", side_effect=self.read_chain), \
                mock.patch.object(ovl, "check_recipe_and_data"), mock.patch.object(ovl, "check_anchor", return_value=None), \
                mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
                mock.patch.object(ovl, "verify_segment", side_effect=lambda d, r, c, k: True) as replay, \
                mock.patch.object(ovl, "_write_verification_report", side_effect=lambda run, chain, r: reports.append(r)), \
                redirect_stdout(out):
            try:
                ovl.cmd_verify(a)
            except SystemExit as stop:
                code = stop.code
        return [c.args[3] for c in replay.call_args_list], reports, out.getvalue(), code

    def test_selection_from_the_shell_is_checked_and_kept_in_the_report(self):
        pick = {"requested": 1, "drawn": [4], "no_update": [1, 3, 5], "chosen": []}
        seen, reports, out, _ = self.verify_selection([1, 3, 4, 5], pick)
        self.assertEqual((seen, reports[-1]["random"]), ([1, 3, 4, 5], pick))
        self.assertIn("random draws: 1 of 1 requested, from the segments that train: segment 4", out)

    def test_selection_that_breaks_the_rule_is_refused_before_any_replay(self):
        cases = [
            ([1, 3, 5], {"requested": 1, "drawn": [3], "no_update": [1, 5], "chosen": []}),  # a transition as a draw
            ([1, 3, 4, 5], {"requested": 2, "drawn": [4], "no_update": [1, 3, 5], "chosen": []}),  # one draw short
            ([1, 4, 5], {"requested": 1, "drawn": [4], "no_update": [1, 5], "chosen": []}),  # a transition left out
            ([1, 3, 4, 5, 6], {"requested": 1, "drawn": [4], "no_update": [1, 3, 5], "chosen": []}),  # not --segment
            ([4], {"requested": True, "drawn": [4], "no_update": [], "chosen": []}),  # not a count
            ([4], ["not", "a", "selection"]),
        ]
        for segment, pick in cases:
            with self.subTest(pick=pick):
                seen, reports, _, code = self.verify_selection(segment, pick)
                self.assertEqual((seen, reports), ([], []))
                self.assertIn("--selection", str(code))
        seen, _, _, code = self.verify_selection([4], {"requested": 1, "drawn": [4], "no_update": [], "chosen": []}, 1)
        self.assertIn("goes with --segment only", str(code))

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
