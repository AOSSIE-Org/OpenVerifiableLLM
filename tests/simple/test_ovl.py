"""CPU-only checks of simple/ovl.py using tiny fake chains (no prepared data, no GPU)."""
import argparse
from collections import defaultdict
import hashlib
import io
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import errno
import unittest
from pathlib import Path
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
_spec = importlib.util.spec_from_file_location("ovl_simple", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovl)

from model import TinyGPT  # noqa: E402


def link(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def fake_chain(models):
    """One entry per (kind, state_dict); hash-linked exactly as cmd_train writes them."""
    chain, ctl = [], ovl.initial_control()
    for i, (kind, sd) in enumerate(models):
        chain.append({"index": i, "kind": kind, "control": {**ctl, "global_step": i},
                      "state": f"{i:064x}", "model": ovl.model_digest(sd),
                      "previous": link(chain[-1]) if chain else None, "time": 0})
    return chain


def write_chain(run, chain):
    (Path(run) / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain))


def tiny_state(seed):
    torch.manual_seed(seed)
    return {"w": torch.randn(4, 4), "b": torch.randn(4)}


class ChatSeedValidationTests(unittest.TestCase):
    def chat_args(self, seed):
        return argparse.Namespace(
            temperature=0.8,
            tokens=1,
            seed=seed,
            run="unused-run",
            tokenizer="missing-tokenizer.json",
        )

    def test_rejects_seed_above_supported_range(self):
        with self.assertRaisesRegex(SystemExit, "--seed must be between"):
            ovl.cmd_chat(self.chat_args(1 << 64))

    def test_rejects_seed_below_supported_range(self):
        with self.assertRaisesRegex(SystemExit, "--seed must be between"):
            ovl.cmd_chat(self.chat_args(-(1 << 63) - 1))

    def test_accepts_minimum_supported_seed(self):
        with self.assertRaisesRegex(SystemExit, "tokenizer .* not found"):
            ovl.cmd_chat(self.chat_args(-(1 << 63)))

    def test_accepts_maximum_supported_seed(self):
        with self.assertRaisesRegex(SystemExit, "tokenizer .* not found"):
            ovl.cmd_chat(self.chat_args((1 << 64) - 1))


class ChainLinkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.chain = fake_chain([("initial", tiny_state(0)), ("progress", tiny_state(1)),
                                 ("base", tiny_state(2)), ("final", tiny_state(3))])

    def tearDown(self):
        self.tmp.cleanup()

    def test_intact_chain_reads(self):
        write_chain(self.run, self.chain)
        self.assertEqual(ovl.read_chain(self.run), self.chain)

    def test_non_integer_indexes_are_reported_with_their_line_number(self):
        for bad in (0.0, False, True, "0"):
            with self.subTest(index=bad):
                chain = fake_chain([("initial", tiny_state(0)), ("progress", tiny_state(1))])
                chain[0]["index"] = bad
                write_chain(self.run, chain)
                with self.assertRaisesRegex(
                    SystemExit,
                    r"chain\.jsonl: line 1 index must be an integer",
                ):
                    ovl.read_chain(self.run)

    def test_tampered_entry_breaks_the_next_link(self):
        self.chain[1]["state"] = "f" * 64
        write_chain(self.run, self.chain)
        with self.assertRaisesRegex(SystemExit, "chain link broken at entry 2"):
            ovl.read_chain(self.run)

    def test_reordered_entries_fail(self):
        self.chain[1], self.chain[2] = self.chain[2], self.chain[1]
        write_chain(self.run, self.chain)
        with self.assertRaisesRegex(SystemExit, "chain link broken at entry 1"):
            ovl.read_chain(self.run)

    def test_dropped_entry_fails(self):
        del self.chain[1]
        write_chain(self.run, self.chain)
        with self.assertRaisesRegex(SystemExit, "chain link broken at entry 1"):
            ovl.read_chain(self.run)

    def test_relinked_entry_with_wrong_index_fails(self):
        self.chain[1]["index"] = 5
        for i in range(2, len(self.chain)):
            self.chain[i]["previous"] = link(self.chain[i - 1])
        write_chain(self.run, self.chain)
        with self.assertRaisesRegex(SystemExit, "chain link broken at entry 1"):
            ovl.read_chain(self.run)

    def test_empty_chain_file_is_reported(self):
        (self.run / "chain.jsonl").write_text("")
        with self.assertRaisesRegex(SystemExit, "chain.jsonl has no chain entries"):
            ovl.read_chain(self.run)

    def test_chain_path_that_is_directory_is_reported(self):
        (self.run / "chain.jsonl").mkdir()
        with self.assertRaisesRegex(SystemExit, r"chain\.jsonl not found"):
            ovl.read_chain(self.run)
    def test_cut_off_last_line_is_reported_with_its_line_number(self):
        write_chain(self.run, self.chain[:2])
        with (self.run / "chain.jsonl").open("a") as f:
            f.write('{"index": 2, "kind": "ba')
        with self.assertRaisesRegex(SystemExit, r"chain\.jsonl: line 3 is not valid JSON"):
            ovl.read_chain(self.run)

    def test_blank_line_is_reported_with_its_line_number(self):
        write_chain(self.run, self.chain[:2])
        with (self.run / "chain.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(SystemExit, r"chain\.jsonl: line 3 is not valid JSON"):
            ovl.read_chain(self.run)

    def test_chain_with_utf8_metadata_reads(self):
        self.chain[0]["comment"] = "Wikipedia: Café / 日本語 / 🚀"
        for i in range(1, len(self.chain)):
            self.chain[i]["previous"] = link(self.chain[i - 1])
        (Path(self.run) / "chain.jsonl").write_bytes(
            "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in self.chain).encode("utf-8")
        )
        self.assertEqual(ovl.read_chain(self.run), self.chain)

    def test_line_that_is_not_a_json_object_is_reported_with_its_line_number(self):
        for bad in ("null", "5", "[]", '"text"'):
            with self.subTest(line=bad):
                write_chain(self.run, self.chain[:1])
                with (self.run / "chain.jsonl").open("a") as f:
                    f.write(bad + "\n")
                with self.assertRaisesRegex(SystemExit, r"chain\.jsonl: line 2 is not a chain entry"):
                    ovl.read_chain(self.run)

    def test_entry_missing_index_or_previous_is_reported_with_its_line_number(self):
        for missing in ("index", "previous"):
            with self.subTest(missing=missing):
                write_chain(self.run, self.chain[:1])
                broken = {k: v for k, v in self.chain[1].items() if k != missing}
                with (self.run / "chain.jsonl").open("a") as f:
                    f.write(json.dumps(broken, sort_keys=True) + "\n")
                with self.assertRaisesRegex(SystemExit, r"chain\.jsonl: line 2 is not a chain entry"):
                    ovl.read_chain(self.run)


class LearningRateTests(unittest.TestCase):
    def test_depends_only_on_step_and_phase(self):
        a = {"phase": "wikipedia", "global_step": 1234, "phase_step": 1234, "cursor": 0, "epoch": 0}
        b = {"phase": "wikipedia", "global_step": 1234, "phase_step": 7, "cursor": 99, "epoch": 3,
             "pos": [5, 6], "exclude": {"wikipedia": [[1, 2]]}}
        self.assertEqual(ovl.learning_rate(a), ovl.learning_rate(b))

    def test_schedule_shape(self):
        s = ovl.RECIPE["schedule"]
        peak, floor, warm, n = float(s["peak"]), float(s["floor"]), s["warmup"], s["wikipedia_updates"]
        lr = lambda k: ovl.learning_rate({"phase": "wikipedia", "global_step": k})  # noqa: E731
        self.assertEqual(lr(0), peak / warm)
        self.assertEqual(lr(warm - 1), peak)
        self.assertAlmostEqual(lr(warm), peak)
        self.assertAlmostEqual(lr(n), floor)
        self.assertAlmostEqual(lr(10 * n), floor)
        self.assertTrue(all(lr(k) >= lr(k + 997) for k in range(warm, n, 50021)))
        self.assertEqual(ovl.learning_rate({"phase": "conversation", "global_step": 5}), float(s["conversation"]))


class CoverageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = TinyGPT(vocab_size=16, embed_dim=8, num_heads=2, num_layers=1, max_seq_len=4,
                             dropout=0, attn_impl="manual")
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3)

    def batch(self, ids):
        ids = torch.tensor([ids])
        return {"inputs": torch.ones_like(ids), "targets": torch.ones_like(ids),
                "mask": ids >= 0, "target_ids": ids}

    def ctl(self, cursor, exclude=None):
        c = {"phase": "wikipedia", "global_step": 0, "cursor": cursor}
        if exclude is not None:
            c["exclude"] = {"wikipedia": exclude}
        return c

    def test_contiguous_batch_advances_cursor(self):
        _, cursor, _ = ovl.step(self.model, self.opt, self.batch([10, 11, 12, 13]), self.ctl(10))
        self.assertEqual(cursor, 14)

    def test_gap_without_fork_fails(self):
        with self.assertRaisesRegex(SystemExit, "coverage error"):
            ovl.step(self.model, self.opt, self.batch([10, 11, 15, 16]), self.ctl(10))

    def test_repeat_and_reorder_fail(self):
        for ids in ([10, 10, 11, 12], [11, 10, 12, 13], [9, 10, 11, 12]):
            with self.assertRaisesRegex(SystemExit, "coverage error"):
                ovl.step(self.model, self.opt, self.batch(ids), self.ctl(10))

    def test_gap_allowed_exactly_at_excluded_range(self):
        _, cursor, _ = ovl.step(self.model, self.opt, self.batch([10, 11, 15, 16]), self.ctl(10, [[12, 3]]))
        self.assertEqual(cursor, 17)

    def test_excluded_range_at_cursor_is_skipped(self):
        _, cursor, _ = ovl.step(self.model, self.opt, self.batch([13, 14, 15, 16]), self.ctl(10, [[10, 3]]))
        self.assertEqual(cursor, 17)

    def test_gap_of_wrong_size_or_place_fails(self):
        for ids, exclude in (([10, 11, 16, 17], [[12, 3]]),   # gap larger than the excluded range
                             ([10, 11, 14, 15], [[12, 3]]),   # gap smaller than the excluded range
                             ([10, 13, 14, 15], [[12, 3]])):  # gap not where the range is
            with self.assertRaisesRegex(SystemExit, "coverage error"):
                ovl.step(self.model, self.opt, self.batch(ids), self.ctl(10, exclude))

    def test_middle_duplicate_fails(self):
        with self.assertRaisesRegex(SystemExit, "coverage error"):
            ovl.step(self.model, self.opt, self.batch([10, 11, 11, 13]), self.ctl(10))

    def test_middle_reorder_fails(self):
        with self.assertRaisesRegex(SystemExit, "coverage error"):
            ovl.step(self.model, self.opt, self.batch([10, 12, 11, 13]), self.ctl(10))

    def test_wrong_excluded_middle_range_fails(self):
        # 12 is excluded but trained, while 11 (not excluded) is skipped; endpoints still match.
        with self.assertRaisesRegex(SystemExit, "coverage error"):
            ovl.step(self.model, self.opt, self.batch([10, 12, 13, 14]), self.ctl(10, [[12, 1]]))

    def test_exclusion_only_applies_to_its_phase(self):
        c = {"phase": "conversation", "global_step": 0, "cursor": 10, "exclude": {"wikipedia": [[12, 3]]}}
        with self.assertRaisesRegex(SystemExit, "coverage error"):
            ovl.step(self.model, self.opt, self.batch([10, 11, 15, 16]), c)

    def test_empty_batch_coverage_fails(self):
        empty = torch.zeros((1, 0), dtype=torch.int64)
        b = {
            "inputs": empty,
            "targets": empty,
            "mask": torch.zeros((1, 0), dtype=torch.bool),
            "target_ids": empty,
        }
        with self.assertRaisesRegex(SystemExit, "coverage error"):
            ovl.step(self.model, self.opt, b, self.ctl(10))

    def test_vectorized_coverage_advances_cursor_over_large_span(self):
        span = list(range(1000, 2048))
        ids = torch.tensor(span, dtype=torch.int64).view(-1, 4)
        b = {"inputs": torch.ones_like(ids), "targets": torch.ones_like(ids),
             "mask": ids >= 0, "target_ids": ids}
        _, cursor, _ = ovl.step(self.model, self.opt, b, self.ctl(1000))
        self.assertEqual(cursor, 2048)


class WeightsMatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.states = [tiny_state(i) for i in range(4)]
        write_chain(self.run, fake_chain(list(zip(("initial", "progress", "base", "final"), self.states, strict=True))))

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, sd):
        path = self.run / "weights.pt"
        torch.save(sd, path)
        a = argparse.Namespace(run=str(self.run), data=None, weights=str(path), segment=None, random=0, all=False, anchor=None,
                               no_anchor=True)
        ovl.cmd_verify(a)
        return json.loads((self.run / "local-verifications.jsonl").read_text().splitlines()[-1])

    def test_final_and_base_weights_match_their_entries(self):
        self.assertEqual(self.verify(self.states[3])["checks"][0]["chain_entry"], 3)
        self.assertEqual(self.verify(self.states[2])["checks"][0]["chain_entry"], 2)

    def test_progress_weights_are_not_a_released_model(self):
        with self.assertRaises(SystemExit):
            self.verify(self.states[1])

    def test_other_saved_objects_are_not_a_state_dict(self):
        for obj in ({"control": {}, "model": self.states[3], "opt": {}}, {}, [torch.zeros(1)]):
            with self.assertRaisesRegex(SystemExit, "is not a model state dict"):
                self.verify(obj)

    def test_base_weights_match_although_transition_repeats_them(self):
        # The phase change records the base model's digest again, so the last match is the transition.
        kinds = ("initial", "progress", "base", "transition", "final")
        states = [self.states[0], self.states[1], self.states[2], self.states[2], self.states[3]]
        write_chain(self.run, fake_chain(list(zip(kinds, states, strict=True))))
        report = self.verify(self.states[2])
        self.assertEqual(report["result"], "PASS")
        self.assertEqual(report["checks"][0]["chain_entry"], 2)

    def test_recipe_mismatch_fails_before_any_replay(self):
        chain = [json.loads(l) for l in (self.run / "chain.jsonl").read_text().splitlines()]
        chain[0]["recipe"] = "0" * 64
        for i in range(1, len(chain)):
            chain[i]["previous"] = hashlib.sha256(json.dumps(chain[i - 1], sort_keys=True).encode()).hexdigest()
        write_chain(self.run, chain)
        a = argparse.Namespace(run=str(self.run), data=str(self.run / "no-data"), weights=None, segment=[0], random=0,
                               all=False, anchor=None, no_anchor=True)
        with self.assertRaisesRegex(SystemExit, "RECIPE differs"):
            ovl.cmd_verify(a)

    def test_matching_recipe_goes_on_to_the_data_check(self):
        chain = [json.loads(l) for l in (self.run / "chain.jsonl").read_text().splitlines()]
        chain[0]["recipe"] = hashlib.sha256(json.dumps(ovl.RECIPE, sort_keys=True).encode()).hexdigest()
        chain[0]["data"] = {"wikipedia": "0" * 64, "conversation": "0" * 64}
        for i in range(1, len(chain)):
            chain[i]["previous"] = hashlib.sha256(json.dumps(chain[i - 1], sort_keys=True).encode()).hexdigest()
        write_chain(self.run, chain)
        for phase in ("wikipedia", "conversation"):
            (self.run / "data" / phase).mkdir(parents=True)
            (self.run / "data" / phase / "stream.json").write_text("{}")
        a = argparse.Namespace(run=str(self.run), data=str(self.run / "data"), weights=None, segment=[0], random=0,
                               all=False, anchor=None, no_anchor=True)
        with self.assertRaisesRegex(SystemExit, "prepared data differs"):  # past the recipe check
            ovl.cmd_verify(a)

    def test_unknown_or_modified_weights_fail(self):
        sd = {k: v.clone() for k, v in self.states[3].items()}
        sd["b"][0] += 1e-6
        with self.assertRaises(SystemExit):
            self.verify(sd)
        report = json.loads((self.run / "local-verifications.jsonl").read_text().splitlines()[-1])
        self.assertEqual(report["result"], "FAIL")
        self.assertIsNone(report["checks"][0]["chain_entry"])

    def test_bad_segment_or_random_fails_before_any_check(self):
        chain = ovl.read_chain(self.run)  # 4 entries, so segments 0..2
        for n, segment, random, error in ((4, [3], 0, r"valid segments are 0\.\.2"), (4, [-1], 0, "--segment out of range"),
                                          (1, [0], 0, "this chain has no segments"), (4, [0], -1, "--random must not")):
            write_chain(self.run, chain[:n])
            a = argparse.Namespace(run=str(self.run), data=str(self.run / "no-data"), weights=None, segment=segment,
                                   random=random, all=False, anchor=None, no_anchor=True)
            with self.assertRaisesRegex(SystemExit, error):
                ovl.cmd_verify(a)

    def test_weights_are_hashed_once_across_chain_entries(self):
        with mock.patch.object(ovl, "model_digest", wraps=ovl.model_digest) as digest_mock:
            report = self.verify(self.states[3])
            self.assertEqual(digest_mock.call_count, 1)
            self.assertEqual(report["result"], "PASS")
            self.assertEqual(report["checks"][0]["chain_entry"], 3)

            digest_mock.reset_mock()
            tampered = {k: v.clone() for k, v in self.states[3].items()}
            tampered["w"][0, 0] += 1e-6
            with self.assertRaises(SystemExit):
                self.verify(tampered)
            self.assertEqual(digest_mock.call_count, 1)
            fail_report = json.loads((self.run / "local-verifications.jsonl").read_text().splitlines()[-1])
            self.assertEqual(fail_report["result"], "FAIL")
            self.assertIsNone(fail_report["checks"][0]["chain_entry"])


class VerifySegmentSelectionTests(unittest.TestCase):
    """A segment named more than once in `--segment` is replayed and counted once (#399)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.chain = fake_chain([(k, tiny_state(i)) for i, k in enumerate(("initial", "progress", "base", "final"))])
        write_chain(self.run, self.chain)

    def tearDown(self):
        self.tmp.cleanup()

    def verify(self, segment, random=0, match=True):
        """Run cmd_verify with the replay stubbed out; return (replayed segments, stdout, report)."""
        a = argparse.Namespace(run=str(self.run), data=str(self.run / "data"), weights=None, segment=segment,
                               random=random, all=False, anchor=None, no_anchor=True)
        with mock.patch.object(ovl, "check_recipe_and_data"), \
             mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
             mock.patch.object(ovl, "model_digest", return_value=self.chain[0]["model"]), \
             mock.patch.object(ovl, "state_digest", return_value=self.chain[0]["state"]), \
             mock.patch.object(ovl, "verify_segment", return_value=match) as replay, \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            if match:
                ovl.cmd_verify(a)  # a passing check must not exit
            else:
                with self.assertRaises(SystemExit) as exit_:
                    ovl.cmd_verify(a)
                self.assertEqual(exit_.exception.code, 1)
        report = json.loads((self.run / "local-verifications.jsonl").read_text().splitlines()[-1])
        return [c.args[3] for c in replay.call_args_list], out.getvalue(), report

    def test_repeated_segment_is_replayed_and_counted_once(self):
        replayed, out, report = self.verify([0, 0, 0])
        self.assertEqual(replayed, [0])
        self.assertIn("segment 0 given 3 times; checking it once", out)
        self.assertIn("verify PASS: 2 checks; 1 of 3 segments", out)
        self.assertEqual([c["segment"] for c in report["checks"] if "segment" in c], [[0, 1]])

    def test_distinct_segments_are_replayed_once_each_in_order(self):
        replayed, out, _ = self.verify([2, 0, 2])
        self.assertEqual(replayed, [0, 2])
        self.assertIn("2 of 3 segments", out)
        self.assertNotIn("segment 0 given", out)

    def test_random_picks_do_not_repeat_a_named_segment(self):
        replayed, out, _ = self.verify([0, 0], random=2)
        self.assertEqual(replayed, [0, 1, 2])
        self.assertIn("3 of 3 segments", out)

    def test_mixed_repeated_indices_and_random_draw_count_each_replay_once(self):
        # #399: repeated explicit indices alongside a random draw, in the console and the report.
        kinds = ("initial", "progress", "progress", "progress", "progress", "final")
        self.chain = fake_chain([(k, tiny_state(i)) for i, k in enumerate(kinds)])  # 5 segments
        write_chain(self.run, self.chain)
        replayed, out, report = self.verify([1, 1, 3, 3], random=1)
        self.assertEqual(len(replayed), 3, f"expected segments 1, 3 and one random draw, got {replayed}")
        self.assertEqual(len(set(replayed)), len(replayed), f"a segment was replayed twice: {replayed}")
        self.assertLessEqual({1, 3}, set(replayed))
        self.assertEqual(replayed, sorted(replayed))
        self.assertIn("segment 1 given 2 times; checking it once", out)
        self.assertIn("segment 3 given 2 times; checking it once", out)
        self.assertIn("3 of 5 segments", out)
        self.assertEqual([c["segment"] for c in report["checks"] if "segment" in c],
                         [[k, k + 1] for k in replayed])

    def test_fork_with_repeated_local_id_and_random_draw_opens_only_its_own(self):
        # #399 + #451: a fork, one repeated local ID and a random draw. Each selected ID is
        # replayed once, and no inherited segment is opened.
        kinds = ("initial", "progress", "progress", "fork", "progress", "progress", "final")
        self.chain = fake_chain([(k, tiny_state(i)) for i, k in enumerate(kinds)])
        write_chain(self.run, self.chain)
        first = ovl.first_own_segment(self.chain)
        self.assertEqual(first, 2)  # segments 0 and 1 belong to the source run
        replayed, out, report = self.verify([3, 3], random=1)
        self.assertEqual(len(replayed), 2, f"expected segment 3 and one random draw, got {replayed}")
        self.assertEqual(len(set(replayed)), len(replayed), f"a segment was replayed twice: {replayed}")
        self.assertIn(3, replayed)
        self.assertTrue(all(k >= first for k in replayed), f"an inherited segment was opened: {replayed}")
        self.assertEqual(replayed, sorted(replayed))
        self.assertIn("segment 3 given 2 times; checking it once", out)
        self.assertIn("2 of 4 replayable here (2..5), 0..1 need the source run", out)
        self.assertEqual([c["segment"] for c in report["checks"] if "segment" in c],
                         [[k, k + 1] for k in replayed])

    def test_fork_random_draw_cannot_reach_an_inherited_segment(self):
        # A draw larger than the pool takes every replayable segment, so this pins the pool's
        # bounds exactly rather than relying on which index the draw happens to pick.
        kinds = ("initial", "progress", "progress", "fork", "progress", "progress", "final")
        self.chain = fake_chain([(k, tiny_state(i)) for i, k in enumerate(kinds)])
        write_chain(self.run, self.chain)
        replayed, out, _ = self.verify([3, 3], random=99)
        self.assertEqual(replayed, [2, 3, 4, 5])  # never 0 or 1
        self.assertIn("segment 3 given 2 times; checking it once", out)
        self.assertIn("4 of 4 replayable here (2..5), 0..1 need the source run", out)

    def test_fork_rejects_an_inherited_segment_even_when_repeated(self):
        kinds = ("initial", "progress", "progress", "fork", "progress", "progress", "final")
        self.chain = fake_chain([(k, tiny_state(i)) for i, k in enumerate(kinds)])
        write_chain(self.run, self.chain)
        a = argparse.Namespace(run=str(self.run), data=str(self.run / "data"), weights=None,
                               segment=[1, 1], random=0, all=False, anchor=None, no_anchor=True)
        with mock.patch.object(ovl, "require_gpu"), self.assertRaises(SystemExit) as exit_:
            ovl.cmd_verify(a)
        self.assertIn("the fork has no checkpoints for them", str(exit_.exception))

    def test_repeated_segment_that_mismatches_still_fails(self):
        replayed, out, report = self.verify([1, 1], match=False)
        self.assertEqual(replayed, [1])
        self.assertIn("verify FAIL", out)
        self.assertEqual(report["result"], "FAIL")


class TrainResumeTests(unittest.TestCase):
    """Resuming `train` must use the recipe and prepared data that entry 0 recorded."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.run.mkdir()
        self.data = self.prepared("data", "{}")
        chain = fake_chain([("initial", tiny_state(0)), ("progress", tiny_state(1))])
        chain[0]["recipe"] = hashlib.sha256(json.dumps(ovl.RECIPE, sort_keys=True).encode()).hexdigest()
        chain[0]["data"] = {p: hashlib.sha256(b"{}").hexdigest() for p in ("wikipedia", "conversation")}
        self.write(chain)

    def tearDown(self):
        self.tmp.cleanup()

    def prepared(self, name, stream):
        for phase in ("wikipedia", "conversation"):
            (Path(self.tmp.name) / name / phase).mkdir(parents=True)
            (Path(self.tmp.name) / name / phase / "stream.json").write_text(stream)
        return Path(self.tmp.name) / name

    def write(self, chain):
        for i in range(1, len(chain)):
            chain[i]["previous"] = link(chain[i - 1])
        write_chain(self.run, chain)

    def resume(self, data):
        a = argparse.Namespace(data=str(data), out=str(self.run))
        with mock.patch.object(ovl, "load_checkpoint", side_effect=RuntimeError("checkpoint loaded")) as load:
            try:
                ovl.cmd_train(a)
            finally:
                self.loaded = load.called

    def test_other_prepared_data_stops_before_loading_the_checkpoint(self):
        with self.assertRaisesRegex(SystemExit, "prepared data differs"):
            self.resume(self.prepared("other", '{"targets": 1}'))
        self.assertFalse(self.loaded)

    def test_other_recipe_stops_before_loading_the_checkpoint(self):
        chain = [json.loads(line) for line in (self.run / "chain.jsonl").read_text().splitlines()]
        chain[0]["recipe"] = "0" * 64
        self.write(chain)
        with self.assertRaisesRegex(SystemExit, "RECIPE differs"):
            self.resume(self.data)
        self.assertFalse(self.loaded)

    def test_same_recipe_and_data_go_on_to_the_checkpoint(self):
        with self.assertRaisesRegex(RuntimeError, "checkpoint loaded"):
            self.resume(self.data)
        self.assertTrue(self.loaded)

    def test_resume_separates_appended_entry_when_trailing_newline_is_missing(self):
        chain_file = self.run / "chain.jsonl"
        body = chain_file.read_bytes().rstrip(b"\r\n")

        def invoke_progress_boundary(_data, _model, o, on_boundary, *_rest):
            on_boundary("progress", ovl.initial_control(), o)

        fake_model = mock.Mock()
        fake_model.state_dict.return_value = {}
        fake_opt = mock.Mock()
        fake_opt.state_dict.return_value = {}
        args = argparse.Namespace(data=str(self.data), out=str(self.run))

        for linesep in ("\n", "\r\n"):
            newline = linesep.encode("utf-8")
            for terminator in (b"", b"\n", b"\r\n", b"\r"):
                with self.subTest(linesep=linesep, terminator=terminator):
                    prefix = body + terminator
                    chain_file.write_bytes(prefix)
                    with mock.patch.object(ovl.os, "linesep", linesep), \
                         mock.patch.object(ovl, "fresh", return_value=(fake_model, fake_opt)), \
                         mock.patch.object(ovl, "load_checkpoint", return_value=fake_opt), \
                         mock.patch.object(ovl, "state_digest", return_value="2" * 64), \
                         mock.patch.object(ovl, "model_digest", return_value="3" * 64), \
                         mock.patch.object(ovl, "_atomic_torch_save"), \
                         mock.patch.object(ovl, "run_phases", side_effect=invoke_progress_boundary):
                        ovl._run_train(args, self.run)
                    raw = chain_file.read_bytes()
                    appended = raw[len(prefix):]
                    self.assertTrue(raw.startswith(prefix))
                    self.assertTrue(raw.endswith(newline))
                    if terminator == b"\r":
                        self.assertTrue(appended.startswith(b"\n{"))
                    elif terminator == b"":
                        self.assertTrue(appended.startswith(newline + b"{"))
                    else:
                        self.assertTrue(appended.startswith(b"{"))
                    self.assertEqual(len(raw.splitlines()), 3)
                    entries = ovl.read_chain(self.run)
                    self.assertEqual(len(entries), 3)
                    self.assertEqual(entries[2]["index"], 2)


class NextTargetAndExclusionTests(unittest.TestCase):
    def test_excluded_sorts_and_filters_by_phase(self):
        ctl = {"phase": "wikipedia", "exclude": {"wikipedia": [[50, 10], [10, 5]], "conversation": [[5, 2]]}}
        self.assertEqual(ovl.excluded(ctl), [(10, 5), (50, 10)])

        ctl_conv = {"phase": "conversation", "exclude": {"wikipedia": [[10, 5]]}}
        self.assertEqual(ovl.excluded(ctl_conv), [])

        self.assertEqual(ovl.excluded({"phase": "wikipedia"}), [])

    def test_next_target_empty_ranges(self):
        self.assertEqual(ovl.next_target(10, []), 10)

    def test_next_target_cursor_before_and_after_range(self):
        ranges = [(10, 5)]
        self.assertEqual(ovl.next_target(5, ranges), 5)
        self.assertEqual(ovl.next_target(9, ranges), 9)
        self.assertEqual(ovl.next_target(15, ranges), 15)
        self.assertEqual(ovl.next_target(20, ranges), 20)

    def test_next_target_cursor_inside_range(self):
        ranges = [(10, 5)]
        self.assertEqual(ovl.next_target(11, ranges), 15)
        self.assertEqual(ovl.next_target(14, ranges), 15)

    def test_next_target_boundaries_exact_s_and_exact_end(self):
        ranges = [(10, 5)]
        self.assertEqual(ovl.next_target(10, ranges), 15)
        self.assertEqual(ovl.next_target(15, ranges), 15)

    def test_next_target_back_to_back_contiguous_ranges(self):
        ranges = [(10, 5), (15, 7)]
        self.assertEqual(ovl.next_target(10, ranges), 22)
        self.assertEqual(ovl.next_target(12, ranges), 22)
        self.assertEqual(ovl.next_target(15, ranges), 22)
        self.assertEqual(ovl.next_target(22, ranges), 22)

    def test_next_target_multiple_spaced_ranges(self):
        ranges = [(10, 5), (30, 10)]
        self.assertEqual(ovl.next_target(10, ranges), 15)
        self.assertEqual(ovl.next_target(12, ranges), 15)
        self.assertEqual(ovl.next_target(20, ranges), 20)
        self.assertEqual(ovl.next_target(30, ranges), 40)
        self.assertEqual(ovl.next_target(35, ranges), 40)
        self.assertEqual(ovl.next_target(40, ranges), 40)

    def test_next_target_overlapping_ranges(self):
        ranges = [(10, 8), (14, 6)]
        self.assertEqual(ovl.next_target(10, ranges), 20)
        self.assertEqual(ovl.next_target(15, ranges), 20)


class BenchTests(unittest.TestCase):
    def test_stream_exhausted_before_51_updates_exits(self):
        for count in (0, 10, 50):
            with self.subTest(count=count):
                batches = [(torch.zeros(1), None) for _ in range(count)]
                with mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
                     mock.patch.object(ovl, "step", return_value=(torch.tensor(1.0), [0, 0], None)), \
                     mock.patch.object(ovl, "prefetch", return_value=iter(batches)):
                    a = argparse.Namespace(data="unused", seconds=60)
                    msg = rf"^stream ended after {count} updates; need at least 51 to time after 50 warm-up steps$"
                    with self.assertRaisesRegex(SystemExit, msg):
                        ovl.cmd_bench(a)

    def test_stream_with_at_least_51_updates_succeeds(self):
        batches = [(torch.zeros(1), None) for _ in range(52)]
        with mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
             mock.patch.object(ovl, "step", return_value=(torch.tensor(1.23), [0, 0], None)), \
             mock.patch.object(ovl, "prefetch", return_value=iter(batches)), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            a = argparse.Namespace(data="unused", seconds=60)
            ovl.cmd_bench(a)
            report = json.loads(out.getvalue())
            self.assertEqual(report["updates_timed"], 2)
            self.assertAlmostEqual(report["loss"], 1.23, places=2)
            self.assertIn("ms_per_update", report)

    def test_zero_seconds_times_one_update_after_warmup(self):
        batches = [(torch.zeros(1), None) for _ in range(52)]
        with mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())), \
             mock.patch.object(ovl, "step", return_value=(torch.tensor(1.23), [0, 0], None)), \
             mock.patch.object(ovl, "prefetch", return_value=iter(batches)), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            a = argparse.Namespace(data="unused", seconds=0)
            ovl.cmd_bench(a)
            report = json.loads(out.getvalue())
            self.assertEqual(report["updates_timed"], 1)

    def test_negative_seconds_is_rejected_before_running(self):
        with mock.patch.object(ovl, "require_gpu") as req, mock.patch.object(ovl, "fresh") as fresh:
            a = argparse.Namespace(data="unused", seconds=-1)
            with self.assertRaisesRegex(SystemExit, "--seconds must be non-negative"):
                ovl.cmd_bench(a)
        req.assert_not_called()
        fresh.assert_not_called()


class ForkBoundaryTests(unittest.TestCase):
    TINY_RECIPE = {
        **ovl.RECIPE,
        "context": 4,
        "batch_size": 2,
        "model": {"attn_impl": "manual", "dropout": 0, "embed_dim": 8,
                  "max_seq_len": 4, "num_heads": 2, "num_layers": 1, "vocab_size": 16},
    }

    def setUp(self):
        self._recipe_patch = mock.patch.object(ovl, "RECIPE", self.TINY_RECIPE)
        self._recipe_patch.start()
        self.addCleanup(self._recipe_patch.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        model, opt = ovl.fresh()
        self.model_state = model.state_dict()
        self.opt_state = opt.state_dict()
        ctl0 = ovl.initial_control()
        ctl1 = {**ctl0, "global_step": 1}
        state = ovl.state_digest(model, opt)
        model_hash = ovl.model_digest(self.model_state)
        self.chain = [
            {"index": 0, "kind": "initial", "control": ctl0, "state": state, "model": model_hash,
             "previous": None, "time": 0,
             "recipe": hashlib.sha256(json.dumps(self.TINY_RECIPE, sort_keys=True).encode()).hexdigest(),
             "data": {p: hashlib.sha256(b"{}").hexdigest() for p in ("wikipedia", "conversation")}},
            {"index": 1, "kind": "progress", "control": ctl1, "state": state, "model": model_hash,
             "previous": None, "time": 0},
        ]
        self.chain[1]["previous"] = link(self.chain[0])
        write_chain(self.run, self.chain)
        (self.run / "recipe.json").write_text("{}")
        self.data = self.root / "data"
        for phase in ("wikipedia", "conversation"):
            (self.data / phase).mkdir(parents=True)
            (self.data / phase / "stream.json").write_text("{}")
        doc = {"identity": ["wikipedia", "42"], "target_start": 10, "targets": 3}
        index = self.data / "wikipedia" / "documents.jsonl"
        index.write_text(json.dumps(doc) + "\n")
        manifest = self.data / "wikipedia" / "stream.json"
        manifest.write_text(json.dumps({"files": [{"path": "documents.jsonl",
            "sha256": hashlib.sha256(index.read_bytes()).hexdigest()}]}))
        self.chain[0]["data"] = {p: hashlib.sha256((self.data / p / "stream.json").read_bytes()).hexdigest()
                                 for p in ("wikipedia", "conversation")}
        self.chain[1]["previous"] = link(self.chain[0])
        write_chain(self.run, self.chain)
        for k in range(2):
            torch.save({"control": self.chain[k]["control"], "model": self.model_state, "opt": self.opt_state},
                       self.run / f"ckpt-{k:05d}.pt")

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, k):
        return argparse.Namespace(run=str(self.run), out=str(self.root / f"fork-{k}"), at=k,
                                  data=str(self.data), exclude_page=["42"])

    def test_out_of_range_boundaries_fail_before_creating_output(self):
        for k in (-100, -2, -1, 2, 100):
            with self.subTest(k=k):
                a = self.args(k)
                with self.assertRaisesRegex(SystemExit, r"--at.*range.*0.*1"):
                    ovl.cmd_fork(a)
                self.assertFalse(Path(a.out).exists())

    def test_first_and_last_boundaries_preserve_prefix_and_checkpoint(self):
        for k in (0, 1):
            with self.subTest(k=k):
                a = self.args(k)
                ovl.cmd_fork(a)
                out = Path(a.out)
                fork = ovl.read_chain(out)
                self.assertEqual(fork[:k + 1], self.chain[:k + 1])
                self.assertEqual(fork[-1]["fork"]["from_entry"], k)
                self.assertEqual(fork[-1]["control"]["exclude"], {"wikipedia": [[10, 3]]})
                self.assertEqual((out / f"ckpt-{k:05d}.pt").read_bytes(),
                                 (self.run / f"ckpt-{k:05d}.pt").read_bytes())

    def test_existing_output_fails_without_changing_first_fork(self):
        args = self.args(0)
        ovl.cmd_fork(args)
        out = Path(args.out)
        before = {path.relative_to(out): path.read_bytes() for path in out.rglob("*") if path.is_file()}

        with self.assertRaisesRegex(SystemExit, "fork output directory .* already exists"):
            ovl.cmd_fork(args)

        after = {path.relative_to(out): path.read_bytes() for path in out.rglob("*") if path.is_file()}
        self.assertEqual(after, before)

    def test_valid_index_still_requires_unforked_wikipedia_boundary(self):
        for change in ({"phase": "conversation"}, {"exclude": {"wikipedia": []}}):
            with self.subTest(change=change):
                self.chain[0]["control"] = {**ovl.initial_control(), **change}
                self.chain[1]["previous"] = link(self.chain[0])
                write_chain(self.run, self.chain)
                with self.assertRaisesRegex(SystemExit, "unforked Wikipedia boundary"):
                    ovl.cmd_fork(self.args(0))
                self.assertFalse(Path(self.args(0).out).exists())

    def test_missing_checkpoint_fails_before_creating_output(self):
        (self.run / "ckpt-00000.pt").unlink()
        with self.assertRaisesRegex(SystemExit, "checkpoint.*not found"):
            ovl.cmd_fork(self.args(0))
        self.assertFalse(Path(self.args(0).out).exists())

    def verify_fork(self, segment=None, random=0, all_=False):
        """Run verify on a fork made at entry 1; return the segments it replayed."""
        a = self.args(1)
        if not Path(a.out).exists():
            ovl.cmd_fork(a)
        v = argparse.Namespace(run=a.out, data=str(self.data), weights=None, segment=segment, random=random,
                               all=all_, anchor=None, no_anchor=True)
        # The initialization check runs for real: setUp builds entry 0 with fresh() under TINY_RECIPE.
        with mock.patch.object(ovl, "check_recipe_and_data"), \
                mock.patch.object(ovl, "verify_segment", return_value=True) as replay:
            ovl.cmd_verify(v)
        return [c.args[3] for c in replay.call_args_list]

    def test_verify_fork_checks_only_its_own_segments(self):
        # Entries 0..1 are the source run's; the fork holds ckpt-00001 and ckpt-00002, not ckpt-00000.
        with mock.patch("builtins.print") as out:
            self.assertEqual(self.verify_fork(all_=True), [1])
            self.assertEqual(self.verify_fork(random=5), [1])
        self.assertEqual(sum("WARNING: segments 0..0 are the source run's" in str(c) for c in out.mock_calls), 2)
        # The summary keeps the chain's segment numbers and says when every segment the fork holds is checked.
        self.assertIn("1 of 2 segments; 1 of 1 replayable here (1..1), 0..0 need the source run", str(out.mock_calls))
        self.assertEqual(self.verify_fork(segment=[1]), [1])
        with self.assertRaisesRegex(SystemExit, r"^segments 0\.\.0 are the source run's"):
            self.verify_fork(segment=[0, 1])
        # More random segments than the fork holds: it checks all it holds, and the summary says so.
        with mock.patch("builtins.print") as out:
            self.assertEqual(self.verify_fork(random=5), [1])
        self.assertIn("1 of 2 segments; 1 of 1 replayable here (1..1), 0..0 need the source run", str(out.mock_calls))

    def test_an_inherited_segment_stops_before_the_data_check_and_initialization(self):
        a = self.args(1)
        ovl.cmd_fork(a)
        v = argparse.Namespace(run=a.out, data=str(self.data), weights=None, segment=[0], random=0,
                               all=False, anchor=None, no_anchor=True)
        with mock.patch.object(ovl, "check_recipe_and_data") as data, mock.patch.object(ovl, "fresh") as init:
            with self.assertRaisesRegex(SystemExit, r"^segments 0\.\.0 are the source run's"):
                ovl.cmd_verify(v)
        data.assert_not_called()
        init.assert_not_called()

    def test_an_edited_from_entry_does_not_change_what_verify_replays(self):
        self.verify_fork(segment=[1])
        out = self.args(1).out
        fork = ovl.read_chain(out)
        fork[-1]["fork"]["from_entry"] = 99
        write_chain(out, fork)
        self.assertEqual(self.verify_fork(all_=True), [1])

    def test_missing_recipe_fails_before_creating_output(self):
        (self.run / "recipe.json").unlink()
        with self.assertRaisesRegex(SystemExit, "recipe.*not found"):
            ovl.cmd_fork(self.args(0))
        self.assertFalse(Path(self.args(0).out).exists())

    def test_other_prepared_data_fails_before_creating_output(self):
        (self.data / "wikipedia" / "stream.json").write_text('{"targets": 1}')
        with self.assertRaisesRegex(SystemExit, "prepared data differs"):
            ovl.cmd_fork(self.args(0))
        self.assertFalse(Path(self.args(0).out).exists())

    def test_other_recipe_fails_before_creating_output(self):
        self.chain[0]["recipe"] = "0" * 64
        self.chain[1]["previous"] = link(self.chain[0])
        write_chain(self.run, self.chain)
        with self.assertRaisesRegex(SystemExit, "RECIPE differs"):
            ovl.cmd_fork(self.args(0))
        self.assertFalse(Path(self.args(0).out).exists())

    def test_corrupt_incomplete_or_mismatched_source_checkpoint_fails_before_creating_output(self):
        tampered = {k: (v + 1.0 if k == "transformer.wte.weight" else v) for k, v in self.model_state.items()}
        wte = self.model_state["transformer.wte.weight"]
        altered_opt = {
            **self.opt_state,
            "state": {0: {"step": torch.tensor(1.0), "exp_avg": torch.ones_like(wte), "exp_avg_sq": torch.zeros_like(wte)}},
        }
        cases = [
            ("non-dict", ["not", "a", "dict"], "malformed"),
            ("missing model and opt", {"control": self.chain[0]["control"]}, "malformed"),
            ("missing opt", {"control": self.chain[0]["control"], "model": self.model_state}, "malformed"),
            ("bad opt structure", {"control": self.chain[0]["control"],
                                   "model": self.model_state, "opt": {"state": {}, "param_groups": []}}, "malformed"),
            ("control mismatch", {"control": {**self.chain[0]["control"], "cursor": 999},
                                  "model": self.model_state, "opt": self.opt_state}, "control differs"),
            ("weights mismatch", {"control": self.chain[0]["control"],
                                  "model": tampered, "opt": self.opt_state}, "weights differ"),
            ("opt state mismatch", {"control": self.chain[0]["control"],
                                    "model": self.model_state, "opt": altered_opt}, "state differs"),
        ]
        for label, payload, pattern in cases:
            with self.subTest(label=label):
                torch.save(payload, self.run / "ckpt-00000.pt")
                with self.assertRaisesRegex(SystemExit, pattern):
                    ovl.cmd_fork(self.args(0))
                self.assertFalse(Path(self.args(0).out).exists())

    def test_verify_segment_fork_validates_source_checkpoint(self):
        fork_ctl = {**self.chain[0]["control"], "exclude": {"wikipedia": [[10, 3]]}}
        e0 = self.chain[0]
        e1 = {
            "index": 1, "kind": "fork", "control": fork_ctl,
            "state": e0["state"], "model": e0["model"],
            "previous": link(e0), "time": 0,
        }
        vrun = self.root / "vfork"
        vrun.mkdir()
        write_chain(vrun, [e0, e1])
        torch.save({"control": e0["control"], "model": self.model_state, "opt": self.opt_state}, vrun / "ckpt-00000.pt")
        torch.save({"control": fork_ctl, "model": self.model_state, "opt": self.opt_state}, vrun / "ckpt-00001.pt")

        self.assertTrue(ovl.verify_segment(str(self.data), str(vrun), [e0, e1], 0))

        torch.save({"control": e0["control"], "model": self.model_state}, vrun / "ckpt-00000.pt")
        with self.assertRaisesRegex(SystemExit, "malformed"):
            ovl.verify_segment(str(self.data), str(vrun), [e0, e1], 0)

        tampered = {k: (v + 1.0 if k == "transformer.wte.weight" else v) for k, v in self.model_state.items()}
        torch.save({"control": e0["control"], "model": tampered, "opt": self.opt_state}, vrun / "ckpt-00000.pt")
        with self.assertRaisesRegex(SystemExit, "checkpoint 0 weights differ"):
            ovl.verify_segment(str(self.data), str(vrun), [e0, e1], 0)

    def test_valid_checkpoint_from_wrong_boundary_rejected_by_fork_and_replay(self):
        step_model, step_opt = ovl.fresh()
        step_opt.zero_grad()
        x = torch.zeros((1, 4), dtype=torch.long)
        step_model(x)[0].sum().backward()
        step_opt.step()
        ctl1 = {**self.chain[0]["control"], "global_step": 1, "cursor": 4}
        e1_step = {
            "index": 1,
            "kind": "progress",
            "control": ctl1,
            "state": ovl.state_digest(step_model, step_opt),
            "model": ovl.model_digest(step_model.state_dict()),
            "previous": link(self.chain[0]),
            "time": 0,
        }
        step_chain = [self.chain[0], e1_step]
        write_chain(self.run, step_chain)
        torch.save(
            {"control": ctl1, "model": step_model.state_dict(), "opt": step_opt.state_dict()},
            self.run / "ckpt-00001.pt",
        )

        ovl._verify_checkpoint(self.run / "ckpt-00000.pt", step_chain[0], ovl.fresh()[0], map_location="cpu")
        ovl._verify_checkpoint(self.run / "ckpt-00001.pt", step_chain[1], ovl.fresh()[0], map_location="cpu")

        ckpt0_bytes = (self.run / "ckpt-00000.pt").read_bytes()
        shutil.copyfile(self.run / "ckpt-00001.pt", self.run / "ckpt-00000.pt")
        a0 = self.args(0)
        with self.assertRaisesRegex(SystemExit, "checkpoint 0 control differs from the chain"):
            ovl.cmd_fork(a0)
        self.assertFalse(Path(a0.out).exists())

        with self.assertRaisesRegex(SystemExit, "checkpoint 0 control differs from the chain"):
            ovl.verify_segment(str(self.data), str(self.run), step_chain, 0)

        vargs = argparse.Namespace(
            run=str(self.run), data=str(self.data), weights=None,
            segment=[0], random=None, all=False, anchor=None, no_anchor=True, no_timestamps=False,
        )
        with self.assertRaisesRegex(SystemExit, "checkpoint 0 control differs from the chain"):
            ovl.cmd_verify(vargs)
        self.assertFalse((self.run / "local-verifications.jsonl").exists())

        (self.run / "ckpt-00000.pt").write_bytes(ckpt0_bytes)
        shutil.copyfile(self.run / "ckpt-00000.pt", self.run / "ckpt-00001.pt")
        a1 = self.args(1)
        with self.assertRaisesRegex(SystemExit, "checkpoint 1 control differs from the chain"):
            ovl.cmd_fork(a1)
        self.assertFalse(Path(a1.out).exists())

        fork_ctl = {**self.chain[0]["control"], "exclude": {"wikipedia": [[10, 3]]}}
        e0 = self.chain[0]
        e1_fork = {
            "index": 1, "kind": "fork", "control": fork_ctl,
            "state": e0["state"], "model": e0["model"],
            "previous": link(e0), "time": 0,
        }
        vrun = self.root / "vfork_wrong_boundary"
        vrun.mkdir()
        write_chain(vrun, [e0, e1_fork])
        (vrun / "ckpt-00000.pt").write_bytes(ckpt0_bytes)
        torch.save({"control": fork_ctl, "model": self.model_state, "opt": self.opt_state}, vrun / "ckpt-00001.pt")
        ovl.load_checkpoint(vrun, e1_fork, ovl.fresh()[0])

        shutil.copyfile(vrun / "ckpt-00001.pt", vrun / "ckpt-00000.pt")
        with self.assertRaisesRegex(SystemExit, "checkpoint 0 control differs from the chain"):
            ovl.verify_segment(str(self.data), str(vrun), [e0, e1_fork], 0)
        vfork_args = argparse.Namespace(
            run=str(vrun), data=str(self.data), weights=None,
            segment=[0], random=None, all=False, anchor=None, no_anchor=True, no_timestamps=False,
        )
        with self.assertRaisesRegex(SystemExit, "checkpoint 0 control differs from the chain"):
            ovl.cmd_verify(vfork_args)


    def test_fork_preserves_inherited_receipts_and_stamps_new_entry(self):
        source_timestamps = self.run / "timestamps"
        source_timestamps.mkdir()
        expected = {}

        for i in range(2):
            for name in ovl.stamp.TSA:
                filename = f"entry-{i:05d}.{name}.tsr"
                payload = f"original-{i}-{name}".encode()
                (source_timestamps / filename).write_bytes(payload)
                expected[filename] = payload

        def fake_stamp_entry(run, entry):
            self.assertEqual(entry["index"], 2)
            target_dir = Path(run) / "timestamps"
            target_dir.mkdir(exist_ok=True)
            for name in ovl.stamp.TSA:
                filename = f"entry-00002.{name}.tsr"
                (target_dir / filename).write_bytes(f"new-{name}".encode())

        with mock.patch.object(ovl, "TIMESTAMP", True), \
             mock.patch.object(ovl.stamp, "stamp_entry",
                               side_effect=fake_stamp_entry) as stamp_entry:
            ovl.cmd_fork(self.args(1))

        stamp_entry.assert_called_once()
        output_timestamps = self.root / "fork-1" / "timestamps"

        for filename, payload in expected.items():
            self.assertEqual((output_timestamps / filename).read_bytes(), payload)

        for name in ovl.stamp.TSA:
            self.assertTrue((output_timestamps / f"entry-00002.{name}.tsr").is_file())

    def test_fork_does_not_copy_missing_source_timestamps(self):
        args = self.args(1)

        with mock.patch.object(ovl, "TIMESTAMP", True), \
             mock.patch.object(ovl.stamp, "stamp_entry") as stamp_entry:
            ovl.cmd_fork(args)

        stamp_entry.assert_called_once()
        self.assertEqual(stamp_entry.call_args.args[1]["index"], 2)
        self.assertFalse((Path(args.out) / "timestamps").exists())

class ForkExclusionVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.data = self.root / "data"
        self.model, self.opt = ovl.fresh()
        self.state = ovl.state_digest(self.model, self.opt)
        self.model_hash = ovl.model_digest(self.model.state_dict())

    def tearDown(self):
        self.tmp.cleanup()

    def verify_fork(self, base_ctl, excl):
        e0 = {
            "index": 0, "kind": "initial", "control": base_ctl,
            "state": self.state, "model": self.model_hash,
            "previous": None, "time": 0,
        }
        fork_ctl = {**base_ctl, "exclude": excl}
        e1 = {
            "index": 1, "kind": "fork", "control": fork_ctl,
            "state": self.state, "model": self.model_hash,
            "previous": link(e0), "time": 0,
        }
        chain = [e0, e1]
        write_chain(self.run_dir, chain)
        torch.save(
            {"control": base_ctl, "model": self.model.state_dict(), "opt": self.opt.state_dict()},
            self.run_dir / "ckpt-00000.pt",
        )
        torch.save(
            {"control": fork_ctl, "model": self.model.state_dict(), "opt": self.opt.state_dict()},
            self.run_dir / "ckpt-00001.pt",
        )
        return ovl.verify_segment(str(self.data), str(self.run_dir), chain, 0)

    def test_valid_range_starting_at_cursor_matches(self):
        base_ctl = {**ovl.initial_control(), "cursor": 100}
        self.assertTrue(self.verify_fork(base_ctl, {"wikipedia": [[100, 5]]}))

    def test_rejects_empty_wrong_phase_non_positive_or_malformed_exclusions(self):
        wiki_ctl = {**ovl.initial_control(), "cursor": 100}
        conv_ctl = {**ovl.initial_control(), "phase": "conversation", "cursor": 100}
        cases = [
            ("empty mapping", wiki_ctl, {}),
            ("empty range list", wiki_ctl, {"wikipedia": []}),
            ("zero length", wiki_ctl, {"wikipedia": [[100, 0]]}),
            ("negative length", wiki_ctl, {"wikipedia": [[100, -5]]}),
            ("start before cursor", wiki_ctl, {"wikipedia": [[99, 5]]}),
            ("wrong phase key", wiki_ctl, {"conversation": [[100, 5]]}),
            ("extra phase key", wiki_ctl, {"wikipedia": [[100, 5]], "conversation": [[0, 100]]}),
            ("non-wikipedia base phase", conv_ctl, {"wikipedia": [[100, 5]]}),
            ("bool in range", wiki_ctl, {"wikipedia": [[True, 5]]}),
            ("short range", wiki_ctl, {"wikipedia": [[100]]}),
            ("long range", wiki_ctl, {"wikipedia": [[100, 5, 1]]}),
        ]
        for label, base_ctl, excl in cases:
            with self.subTest(label=label, excl=excl):
                self.assertFalse(self.verify_fork(base_ctl, excl))


class VerifySoundnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.data = self.root / "data"
        data_hashes = {}
        for phase in ("wikipedia", "conversation"):
            (self.data / phase).mkdir(parents=True)
            (self.data / phase / "stream.json").write_text("{}")
            data_hashes[phase] = hashlib.sha256(b"{}").hexdigest()
        self.model, self.opt = ovl.fresh()
        self.base_entry = {
            "index": 0,
            "kind": "initial",
            "control": ovl.initial_control(),
            "state": ovl.state_digest(self.model, self.opt),
            "model": ovl.model_digest(self.model.state_dict()),
            "previous": None,
            "time": 0,
            "recipe": hashlib.sha256(json.dumps(ovl.RECIPE, sort_keys=True).encode()).hexdigest(),
            "data": data_hashes,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_verify_accepts_matching_initial_entry(self):
        write_chain(self.run_dir, [self.base_entry])
        a = argparse.Namespace(
            run=str(self.run_dir), data=str(self.data), weights=None,
            segment=None, random=0, all=False, anchor=None, no_anchor=True,
        )
        ovl.cmd_verify(a)
        report = json.loads((self.run_dir / "local-verifications.jsonl").read_text().splitlines()[-1])
        self.assertTrue(report["checks"][0]["initialization"])
        self.assertEqual(report["result"], "PASS")

    def test_verify_rejects_forged_initial_kind_control_or_model(self):
        forgeries = [
            {"kind": "final"},
            {"model": "0" * 64},
            {"control": {**ovl.initial_control(), "phase": "conversation", "epoch": 2}},
            {"control": {**ovl.initial_control(), "exclude": {"wikipedia": [[0, 100]]}}},
        ]
        for patch in forgeries:
            with self.subTest(patch=patch):
                chain = [{**self.base_entry, **patch}]
                write_chain(self.run_dir, chain)
                a = argparse.Namespace(
                    run=str(self.run_dir), data=str(self.data), weights=None,
                    segment=None, random=0, all=False, anchor=None, no_anchor=True,
                )
                with self.assertRaises(SystemExit) as cm:
                    ovl.cmd_verify(a)
                self.assertEqual(cm.exception.code, 1)
                report = json.loads((self.run_dir / "local-verifications.jsonl").read_text().splitlines()[-1])
                self.assertFalse(report["checks"][0]["initialization"])
                self.assertEqual(report["result"], "FAIL")


class TrainLockTests(unittest.TestCase):
    @unittest.skipUnless(ovl.fcntl, "requires POSIX fcntl locking")
    def test_second_train_exits_when_folder_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            with (out / ".train.lock").open("a+") as held:
                ovl.fcntl.flock(held.fileno(), ovl.fcntl.LOCK_EX | ovl.fcntl.LOCK_NB)
                try:
                    args = argparse.Namespace(data="fake_data", out=str(out))
                    with self.assertRaisesRegex(SystemExit, f"another train is using {out}"):
                        ovl.cmd_train(args)
                    self.assertFalse((out / "recipe.json").exists())
                    self.assertFalse((out / "chain.jsonl").exists())
                finally:
                    ovl.fcntl.flock(held.fileno(), ovl.fcntl.LOCK_UN)

    @unittest.skipUnless(ovl.fcntl, "requires POSIX fcntl locking")
    def test_non_contention_flock_error_is_reraised(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = argparse.Namespace(data="fake_data", out=str(out))
            with mock.patch.object(ovl.fcntl, "flock", side_effect=OSError(errno.ENOLCK, "no locks")):
                with self.assertRaises(OSError) as cm:
                    ovl.cmd_train(args)
            self.assertEqual(cm.exception.errno, errno.ENOLCK)
            self.assertFalse((out / "recipe.json").exists())

    @unittest.skipUnless(ovl.fcntl, "requires POSIX fcntl locking")
    def test_second_train_allowed_after_first_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = argparse.Namespace(data="fake_data", out=str(out))
            with mock.patch.object(ovl, "run_phases", return_value=None), \
                 mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())):
                ovl.cmd_train(args)
                ovl.cmd_train(args)
            self.assertTrue((out / "recipe.json").exists())

    def test_windows_fallback_runs_without_locking(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = argparse.Namespace(data="fake_data", out=str(out))
            with mock.patch.object(ovl, "fcntl", None), \
                 mock.patch.object(ovl, "run_phases", return_value=None), \
                 mock.patch.object(ovl, "fresh", return_value=(mock.MagicMock(), mock.MagicMock())):
                ovl.cmd_train(args)
            # Without fcntl, .train.lock is only a marker file; no exclusion is enforced on Windows.
            self.assertTrue((out / ".train.lock").exists())
            self.assertTrue((out / "recipe.json").exists())


class AtomicSaveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.run.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_atomic_torch_save_preserves_target_and_cleans_tmp_on_error(self):
        for filename, tmp_name in (("conversation-model.pt", None), ("ckpt-00000.pt", "ckpt.tmp")):
            with self.subTest(filename=filename, tmp_name=tmp_name):
                target = self.run / filename
                target.write_bytes(b"intact")
                tmp = target.with_name(tmp_name or f"{filename}.tmp")

                def partial_save(_obj, path):
                    Path(path).write_bytes(b"partial")
                    raise OSError("disk full")

                with mock.patch.object(ovl.torch, "save", side_effect=partial_save):
                    with self.assertRaises(OSError):
                        ovl._atomic_torch_save({"a": 1}, target, tmp_name=tmp_name)
                self.assertEqual(target.read_bytes(), b"intact")
                self.assertFalse(tmp.exists())

    def test_atomic_write_text_preserves_target_and_cleans_tmp_on_error(self):
        target = self.run / "recipe.json"
        target.write_bytes(b"intact")
        tmp = target.with_name("recipe.json.tmp")
        with mock.patch.object(ovl.os, "replace", side_effect=OSError("rename failed")):
            with self.assertRaises(OSError):
                ovl._atomic_write_text(target, '{"new": true}')
        self.assertEqual(target.read_bytes(), b"intact")
        self.assertFalse(tmp.exists())

    def test_boundary_interrupted_model_save_preserves_target_and_chain(self):
        tiny_recipe = {
            **ovl.RECIPE,
            "context": 4,
            "batch_size": 2,
            "model": {"attn_impl": "manual", "dropout": 0, "embed_dim": 8,
                      "max_seq_len": 4, "num_heads": 2, "num_layers": 1, "vocab_size": 16},
        }
        with mock.patch.object(ovl, "RECIPE", tiny_recipe):
            model, opt = ovl.fresh()
        model_file = self.run / "conversation-model.pt"
        model_file.write_bytes(b"intact")
        model_tmp = model_file.with_name("conversation-model.pt.tmp")
        real_save = ovl.torch.save

        def fail_on_model_save(obj, path, *args, **kwargs):
            p = Path(path)
            if p == model_tmp:
                p.write_bytes(b"partial")
                raise OSError("interrupted")
            return real_save(obj, path, *args, **kwargs)

        def invoke_final_boundary(_data, _model, o, on_boundary, *_rest):
            on_boundary("final", ovl.initial_control(), o)

        args = argparse.Namespace(data=str(self.run), out=str(self.run))
        with mock.patch.object(ovl, "RECIPE", tiny_recipe), \
             mock.patch.object(ovl, "fresh", return_value=(model, opt)), \
             mock.patch.object(ovl, "run_phases", side_effect=invoke_final_boundary), \
             mock.patch.object(ovl.torch, "save", side_effect=fail_on_model_save):
            with self.assertRaises(OSError):
                ovl._run_train(args, self.run)

        self.assertEqual(model_file.read_bytes(), b"intact")
        self.assertFalse(model_tmp.exists())
        self.assertFalse((self.run / "chain.jsonl").exists())
        self.assertTrue((self.run / "ckpt-00000.pt").is_file())


class OptimizerStateReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        recipe = {**ovl.RECIPE, "context": 4, "batch_size": 2, "boundary_every": 1, "conversation_epochs": 2,
                  "schedule": {**ovl.RECIPE["schedule"], "warmup": 1, "wikipedia_updates": 2},
                  "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1,
                            "max_seq_len": 4, "dropout": 0, "attn_impl": "manual"}}
        patch = mock.patch.object(ovl, "RECIPE", recipe)
        patch.start()
        self.addCleanup(patch.stop)
        for phase, updates in (("wikipedia", 2), ("conversation", 1)):
            d = self.data / phase
            d.mkdir(parents=True)
            n = updates * recipe["batch_size"] * recipe["context"]
            np.full(n, 5, dtype="<u2").tofile(d / "tokens.u16")
            np.ones(n, dtype="u1").tofile(d / "mask.u8")
            (d / "documents.jsonl").write_text(json.dumps({"tokens": n, "offset": 0, "target_start": 0,
                                                           "targets": n}) + "\n")
            (d / "stream.json").write_text(json.dumps({"targets": n}))

    def tearDown(self):
        self.tmp.cleanup()

    def _checkpoint_snapshot(self, run_dir):
        entries = ovl.read_chain(run_dir)
        chain = [(e["kind"], e["control"], e["state"], e["model"]) for e in entries]
        ckpt_path = run_dir / f"ckpt-{entries[-1]['index']:05d}.pt"
        self.assertTrue(ckpt_path.is_file())
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = {k: v.clone() for k, v in ckpt["model"].items()}
        opt_state = {
            pid: {sk: sv.clone() if torch.is_tensor(sv) else sv for sk, sv in sdict.items()}
            for pid, sdict in ckpt["opt"]["state"].items()
        }
        groups = [
            {gk: list(gv) if isinstance(gv, list) else gv for gk, gv in g.items()}
            for g in ckpt["opt"]["param_groups"]
        ]
        return model, opt_state, groups, ckpt["control"], chain

    def _assert_snapshots_equal(self, a, b):
        (m1, s1, g1, c1, ch1), (m2, s2, g2, c2, ch2) = a, b
        self.assertEqual(ch1, ch2)
        self.assertEqual(m1.keys(), m2.keys())
        for k in m1:
            self.assertTrue(torch.equal(m1[k], m2[k]))
        self.assertEqual(s1.keys(), s2.keys())
        for pid in s1:
            self.assertEqual(s1[pid].keys(), s2[pid].keys())
            for sk in s1[pid]:
                v1, v2 = s1[pid][sk], s2[pid][sk]
                if torch.is_tensor(v1):
                    self.assertTrue(torch.equal(v1, v2))
                else:
                    self.assertEqual(v1, v2)
        self.assertEqual(g1, g2)
        self.assertEqual(c1, c2)
        self.assertEqual(ch1, ch2)

    def test_wikipedia_optimizer_state_released_on_phase_transition(self):
        out = self.root / "run"
        real_fresh = ovl.fresh
        seen = {}

        def tracked_fresh():
            model, opt = real_fresh()
            seen["wiki_opt"] = opt
            return model, opt

        with mock.patch.object(ovl, "fresh", tracked_fresh):
            ovl.cmd_train(argparse.Namespace(data=str(self.data), out=str(out)))

        self.assertEqual(len(seen["wiki_opt"].state), 0)
        chain = ovl.read_chain(out)
        self.assertEqual(
            [e["kind"] for e in chain],
            ["initial", "progress", "base", "transition", "epoch", "transition", "final"],
        )
        for k in range(len(chain) - 1):
            self.assertTrue(ovl.verify_segment(str(self.data), out, chain, k))

        tampered = [dict(e) for e in chain]
        tampered[3]["state"] = "0" * 64
        self.assertFalse(ovl.verify_segment(str(self.data), out, tampered, 2))

    def test_boundary_checkpoints_and_digests_match_baseline_without_clear(self):
        real_run = ovl.run_phases

        class NoClearState(defaultdict):
            def clear(self):
                pass

        def run_until(data, model, opt, on_boundary, stop_index, clear_state, start=None, start_kind=None, **kwargs):
            seen = {"n": -1}

            def wrapped(kind, ctl, o):
                on_boundary(kind, ctl, o)
                seen["n"] += 1
                return ovl.STOP if seen["n"] == stop_index else None

            if not clear_state:
                preserved = NoClearState(dict, opt.state)
                opt.state = preserved
            return real_run(data, model, opt, wrapped, start, start_kind, **kwargs)

        for stop_index in range(7):
            with self.subTest(stop_index=stop_index):
                base_dir = self.root / f"base_{stop_index}"
                new_dir = self.root / f"new_{stop_index}"
                with mock.patch.object(
                    ovl, "run_phases", lambda d, m, o, cb, start=None, start_kind=None, *, i=stop_index, **kwargs: run_until(d, m, o, cb, i, False, start, start_kind, **kwargs)
                ):
                    ovl.cmd_train(argparse.Namespace(data=str(self.data), out=str(base_dir)))
                with mock.patch.object(
                    ovl, "run_phases", lambda d, m, o, cb, start=None, start_kind=None, *, i=stop_index, **kwargs: run_until(d, m, o, cb, i, True, start, start_kind, **kwargs)
                ):
                    ovl.cmd_train(argparse.Namespace(data=str(self.data), out=str(new_dir)))
                self.assertEqual(len(ovl.read_chain(base_dir)), stop_index + 1)
                self.assertEqual(len(ovl.read_chain(new_dir)), stop_index + 1)
                self._assert_snapshots_equal(
                    self._checkpoint_snapshot(base_dir),
                    self._checkpoint_snapshot(new_dir),
                )

    def test_stop_at_base_boundary_preserves_wikipedia_optimizer_state(self):
        model, opt = ovl.fresh()
        ctl = ovl.run_phases(str(self.data), model, opt, lambda kind, c, o: ovl.STOP if kind == "base" else None)
        self.assertEqual(ctl["phase"], "wikipedia")
        self.assertGreater(len(opt.state), 0)

    def test_resume_before_at_and_after_transition_matches_uninterrupted_run(self):
        full = self.root / "full"
        ovl.cmd_train(argparse.Namespace(data=str(self.data), out=str(full)))
        full_chain = [(e["kind"], e["control"], e["state"], e["model"]) for e in ovl.read_chain(full)]

        for stop_kind in ("progress", "transition", "epoch"):
            with self.subTest(stop_kind=stop_kind):
                resumed = self.root / f"resumed_{stop_kind}"
                real_run = ovl.run_phases

                def stop_once(data, model, opt, on_boundary, start=None, start_kind=None, *, target=stop_kind, orig=real_run, **kwargs):
                    def wrapped(kind, ctl, o):
                        on_boundary(kind, ctl, o)
                        return ovl.STOP if kind == target else None

                    return orig(data, model, opt, wrapped, start, start_kind, **kwargs)

                with mock.patch.object(ovl, "run_phases", stop_once):
                    ovl.cmd_train(argparse.Namespace(data=str(self.data), out=str(resumed)))
                self.assertEqual(ovl.read_chain(resumed)[-1]["kind"], stop_kind)
                ovl.cmd_train(argparse.Namespace(data=str(self.data), out=str(resumed)))

                resumed_chain = [(e["kind"], e["control"], e["state"], e["model"]) for e in ovl.read_chain(resumed)]
                self.assertEqual(resumed_chain, full_chain)


if __name__ == "__main__":
    unittest.main()
