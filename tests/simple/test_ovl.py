"""CPU-only checks of simple/ovl.py using tiny fake chains (no prepared data, no GPU)."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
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



class ForkBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.chain = fake_chain([("initial", tiny_state(0)), ("progress", tiny_state(1))])
        write_chain(self.run, self.chain)
        (self.run / "recipe.json").write_text("{}")
        self.data = self.root / "data"
        (self.data / "wikipedia").mkdir(parents=True)
        doc = {"identity": ["wikipedia", "42"], "target_start": 10, "targets": 3}
        (self.data / "wikipedia" / "documents.jsonl").write_text(json.dumps(doc) + "\n")
        for k in range(2):
            torch.save({"control": self.chain[k]["control"]}, self.run / f"ckpt-{k:05d}.pt")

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

    def test_missing_recipe_fails_before_creating_output(self):
        (self.run / "recipe.json").unlink()
        with self.assertRaisesRegex(SystemExit, "recipe.*not found"):
            ovl.cmd_fork(self.args(0))
        self.assertFalse(Path(self.args(0).out).exists())


class ForkBaseCheckpointTests(unittest.TestCase):
    """Forking when all remaining Wikipedia documents are excluded must still emit base-model.pt."""

    TINY_RECIPE = {
        "batch_size": 1,
        "boundary_every": 1,
        "context": 4,
        "init": "normal-0.02-tied-v1",
        "seed": 1234,
        "weight_decay": "0.01",
        "conversation_epochs": 1,
        "schedule": {"peak": "0.0006", "floor": "0.00006", "warmup": 1, "wikipedia_updates": 2,
                     "conversation": "0.0001"},
        "model": {"attn_impl": "manual", "dropout": 0, "embed_dim": 8, "max_seq_len": 4,
                  "num_heads": 2, "num_layers": 1, "vocab_size": 16},
    }

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prep = self.root / "prep"
        for phase, docs in [("wikipedia", [("1", [1, 2, 3, 4]), ("2", [5, 6, 7, 8])]),
                            ("conversation", [("c1", [1, 2, 3, 4])])]:
            d = self.prep / phase
            d.mkdir(parents=True)
            toks = np.array([t for _, ts in docs for t in ts], dtype="<u2")
            mask = np.ones_like(toks, dtype="u1")
            toks.tofile(d / "tokens.u16")
            mask.tofile(d / "mask.u8")
            off, tgt = 0, 0
            lines = []
            for pid, ts in docs:
                lines.append(json.dumps({"identity": [phase, pid], "offset": off, "tokens": len(ts),
                                         "target_start": tgt, "targets": len(ts)}))
                off += len(ts)
                tgt += len(ts)
            (d / "documents.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (d / "stream.json").write_text(json.dumps({"targets": tgt}), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fork_excluding_all_remaining_wikipedia_saves_base_and_verifies(self):
        with mock.patch.dict(ovl.RECIPE, self.TINY_RECIPE):
            orig = self.root / "orig"
            ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(orig)))
            fork = self.root / "fork"
            ovl.cmd_fork(argparse.Namespace(run=str(orig), data=str(self.prep), at=1,
                                            exclude_page=["2"], out=str(fork)))
            ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(fork)))

            chain = ovl.read_chain(fork)
            self.assertEqual([e["kind"] for e in chain],
                             ["initial", "progress", "fork", "base", "transition", "final"])
            self.assertTrue((fork / "base-model.pt").is_file())
            self.assertTrue((fork / "conversation-model.pt").is_file())

            fork_entry, base_entry = chain[2], chain[3]
            self.assertEqual(base_entry["control"], fork_entry["control"])
            self.assertEqual(base_entry["state"], fork_entry["state"])
            self.assertEqual(base_entry["model"], fork_entry["model"])

            for k in range(1, len(chain) - 1):
                with self.subTest(segment=k):
                    self.assertTrue(ovl.verify_segment(str(self.prep), str(fork), chain, k))

    def test_resume_from_saved_base_does_not_duplicate_base_boundary(self):
        with mock.patch.dict(ovl.RECIPE, self.TINY_RECIPE):
            orig = self.root / "orig"
            ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(orig)))
            fork = self.root / "fork"
            ovl.cmd_fork(argparse.Namespace(run=str(orig), data=str(self.prep), at=1,
                                            exclude_page=["2"], out=str(fork)))

            def stop_at_transition(data, model, opt, on_boundary, start=None, start_kind=None):
                def wrapped(kind, ctl, o):
                    if kind == "transition":
                        return ovl.STOP
                    return on_boundary(kind, ctl, o)
                return real_run_phases(data, model, opt, wrapped, start, start_kind)

            real_run_phases = ovl.run_phases
            with mock.patch.object(ovl, "run_phases", stop_at_transition):
                ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(fork)))

            mid_chain = ovl.read_chain(fork)
            self.assertEqual([e["kind"] for e in mid_chain], ["initial", "progress", "fork", "base"])

            ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(fork)))
            chain = ovl.read_chain(fork)
            self.assertEqual([e["kind"] for e in chain],
                             ["initial", "progress", "fork", "base", "transition", "final"])
            for k in range(1, len(chain) - 1):
                with self.subTest(segment=k):
                    self.assertTrue(ovl.verify_segment(str(self.prep), str(fork), chain, k))


    def test_fork_at_initial_excluding_all_wikipedia_saves_base_and_verifies(self):
        with mock.patch.dict(ovl.RECIPE, self.TINY_RECIPE):
            orig = self.root / "orig"
            ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(orig)))
            fork = self.root / "fork0"
            ovl.cmd_fork(argparse.Namespace(run=str(orig), data=str(self.prep), at=0,
                                            exclude_page=["1", "2"], out=str(fork)))
            ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(fork)))

            chain = ovl.read_chain(fork)
            self.assertEqual([e["kind"] for e in chain],
                             ["initial", "fork", "base", "transition", "final"])
            self.assertTrue((fork / "base-model.pt").is_file())
            self.assertTrue((fork / "conversation-model.pt").is_file())
            for k in range(len(chain) - 1):
                with self.subTest(segment=k):
                    self.assertTrue(ovl.verify_segment(str(self.prep), str(fork), chain, k))


if __name__ == "__main__":
    unittest.main()
