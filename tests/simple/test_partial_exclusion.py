"""Forks that remove windows inside a document: the loaders, `fork --exclude-ranges`, and a tiny
model trained through such a fork on CPU and then verified."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

import numpy as np  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import WordLevel  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
_spec = importlib.util.spec_from_file_location("ovl_partial", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovl)

RECIPE = {**ovl.RECIPE, "context": 4, "batch_size": 2, "boundary_every": 3, "conversation_epochs": 1,
          "schedule": {**ovl.RECIPE["schedule"], "warmup": 2, "wikipedia_updates": 12},
          "model": {"vocab_size": 16, "embed_dim": 8, "num_heads": 2, "num_layers": 1, "max_seq_len": 4,
                    "dropout": 0, "attn_impl": "manual"}}
LENGTHS = {"wikipedia": [9, 12, 5, 14, 3, 11, 8, 13], "conversation": [7, 6, 9]}


def prepare(root):
    rng = np.random.default_rng(3)
    for phase, lengths in LENGTHS.items():
        d = root / phase
        d.mkdir(parents=True)
        rows, tokens, mask = [], [], []
        for i, n in enumerate(lengths):
            m = np.ones(n, dtype=np.uint8) if phase == "wikipedia" else (rng.random(n) < 0.6).astype(np.uint8)
            rows.append({"identity": ["src", str(100 + i), "1"], "offset": len(tokens),
                         "target_start": int(sum(mask)), "targets": int(m.sum()), "tokens": n})
            tokens += rng.integers(6, 16, n).tolist()
            mask += m.tolist()
        (d / "documents.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        np.array(tokens, dtype="<u2").tofile(d / "tokens.u16")
        np.array(mask, dtype=np.uint8).tofile(d / "mask.u8")
        (d / "stream.json").write_text(json.dumps({"targets": int(sum(mask))}))
    return root


def windows(data, skip=(), loader="fast_batches"):
    """Every window the loader yields, as (inputs, target ids) tuples."""
    out = []
    for b, _ in getattr(ovl, loader)(Path(data) / "wikipedia", [0, 0], skip):
        for x, ids in zip(b["inputs"].tolist(), b["target_ids"].tolist(), strict=True):
            out.append((tuple(x), tuple(ids)))
    return out


def row(data, page):
    for line in (Path(data) / "wikipedia" / "documents.jsonl").read_text().splitlines():
        if json.loads(line)["identity"][1] == str(page):
            return json.loads(line)


def row_offset(data, page):
    """Where a page's row starts in documents.jsonl: the first number of a loader position."""
    offset = 0
    for line in (Path(data) / "wikipedia" / "documents.jsonl").read_bytes().splitlines(keepends=True):
        if json.loads(line)["identity"][1] == str(page):
            return offset
        offset += len(line)


class PartialExclusionTests(unittest.TestCase):
    def setUp(self):
        self.recipe = mock.patch.object(ovl, "RECIPE", RECIPE)
        self.recipe.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prep = prepare(self.root / "prep")

    def tearDown(self):
        self.recipe.stop()
        self.tmp.cleanup()

    def test_a_window_inside_a_range_is_dropped_and_the_next_one_starts_from_bos(self):
        d = row(self.prep, 103)  # 14 targets: windows of 4, 4, 4, 2
        cut = (d["target_start"] + 4, 4)
        for loader in ("fast_batches", "stream_batches"):
            with self.subTest(loader=loader):
                full = windows(self.prep, (), loader)
                want = [w for w in full if w[1][0] != cut[0]]
                i = next(j for j, w in enumerate(want) if w[1][0] == cut[0] + 4)
                want[i] = ((ovl.BOS,) + want[i][0][1:], want[i][1])
                self.assertEqual(len(want), len(full) - 1)
                self.assertEqual(windows(self.prep, ovl.merged([list(cut)]), loader), want)

    def test_a_whole_document_range_is_the_document_left_out(self):
        d = row(self.prep, 105)
        without = self.root / "without"
        shutil.copytree(self.prep, without)
        lines = (self.prep / "wikipedia" / "documents.jsonl").read_text().splitlines(keepends=True)
        (without / "wikipedia" / "documents.jsonl").write_text("".join(x for x in lines if json.loads(x) != d))
        for loader in ("fast_batches", "stream_batches"):
            with self.subTest(loader=loader):
                self.assertEqual(windows(self.prep, ovl.merged([[d["target_start"], d["targets"]]]), loader),
                                 windows(without, (), loader))

    def train(self, out):
        ovl.cmd_train(argparse.Namespace(data=str(self.prep), out=str(out)))
        return ovl.read_chain(out)

    def fork(self, at, ranges=None, pages=(), name="fork"):
        spec = None
        if ranges is not None:
            spec = self.root / f"{name}.json"
            spec.write_text(json.dumps(ranges if isinstance(ranges, dict) else {"ranges": ranges}))
        a = argparse.Namespace(run=str(self.root / "run"), data=str(self.prep), at=at, exclude_page=list(pages),
                               exclude_ranges=str(spec) if spec else None, out=str(self.root / name))
        ovl.cmd_fork(a)
        return Path(a.out), spec

    def test_fork_refuses_ranges_it_cant_train(self):
        chain = self.train(self.root / "run")
        cursor = chain[1]["control"]["cursor"]
        d = row(self.prep, 105)
        total = sum(LENGTHS["wikipedia"])
        for ranges, error in (({"other": []}, "needs"),
                              ([[d["target_start"], 0]], "count > 0"),
                              ([[d["target_start"], True]], "integers"),
                              ([[cursor - 1, 1]], "not yet trained"),
                              ([[total - 2, 4]], "not yet trained"),
                              ([[d["target_start"] + 1, 4]], "cuts the training window"),
                              ([[d["target_start"], 8], [d["target_start"] + 4, 4]], "overlap")):
            with self.subTest(ranges=ranges):
                with self.assertRaisesRegex(SystemExit, error):
                    self.fork(1, ranges, name="bad")
                self.assertFalse((self.root / "bad").exists())

    def test_train_through_a_ranged_fork_and_verify_it(self):
        chain = self.train(self.root / "run")
        k = 1
        self.assertEqual(chain[k]["kind"], "progress")
        mid, whole = row(self.prep, 105), row(self.prep, 106)
        ranges = [[mid["target_start"] + 4, 4]]
        fork, spec = self.fork(k, ranges, pages=["106"])
        entry = ovl.read_chain(fork)[k + 1]
        self.assertEqual(entry["fork"]["ranges_file_sha256"], hashlib.sha256(spec.read_bytes()).hexdigest())
        self.assertEqual(entry["fork"]["documents"], [whole["identity"]])
        removed = sorted(ranges + [[whole["target_start"], whole["targets"]]])
        self.assertEqual(entry["control"]["exclude"], {"wikipedia": removed})

        trained, step = [], ovl.step

        def record(model, opt, b, ctl):
            if ctl["phase"] == "wikipedia":
                trained.extend(b["target_ids"][b["mask"]].tolist())
            return step(model, opt, b, ctl)
        with mock.patch.object(ovl, "step", record):
            got = self.train(fork)
        self.assertEqual(got[-1]["kind"], "final")
        gone = {t for s, n in removed for t in range(s, s + n)}
        start = chain[k]["control"]["cursor"]
        self.assertEqual(trained, [t for t in range(start, sum(LENGTHS["wikipedia"])) if t not in gone])
        for j in range(k, len(got) - 1):
            with self.subTest(segment=j):
                self.assertTrue(ovl.verify_segment(str(self.prep), fork, got, j))

    def test_resuming_at_any_saved_position_gives_the_same_batches(self):
        # A batch can end just before the removed window, so a run can resume on it. The window after
        # it must still start from BOS, as it does when the loader passes the removed window itself.
        d = row(self.prep, 103)  # 14 targets: windows of 4, 4, 4, 2
        skip = ovl.merged([[d["target_start"] + 8, 4]])
        for load in (ovl.fast_batches, ovl.stream_batches):
            with self.subTest(loader=load.__name__):
                def batches(pos, load=load):
                    return [(b["inputs"].tolist(), b["target_ids"].tolist(), list(after))
                            for b, after in load(self.prep / "wikipedia", pos, skip)]
                full = batches([0, 0])
                self.assertIn([row_offset(self.prep, 103), 8], [after for _, _, after in full])
                for i, (_, _, after) in enumerate(full):
                    self.assertEqual(batches(after), full[i + 1:])

    def test_ranges_that_remove_the_rest_of_wikipedia_still_record_the_base(self):
        # As for pages since #456: with no Wikipedia update left, the fork records its base right away.
        chain = self.train(self.root / "run")
        k, total = 1, sum(LENGTHS["wikipedia"])
        cursor = chain[k]["control"]["cursor"]
        for name, ranges in (("one range", [[cursor, total - cursor]]),
                             ("split inside a document", [[cursor, 4], [cursor + 4, total - cursor - 4]])):
            with self.subTest(name):
                fork, _ = self.fork(k, ranges, name=name.replace(" ", "-"))
                got = self.train(fork)
                self.assertEqual([e["kind"] for e in got[k + 1:k + 4]], ["fork", "base", "transition"])
                self.assertEqual(got[k + 2]["control"]["global_step"], chain[k]["control"]["global_step"])
                self.assertTrue((fork / "base-model.pt").is_file())
                for j in range(k, len(got) - 1):
                    self.assertTrue(ovl.verify_segment(str(self.prep), fork, got, j))

    def test_a_filter_file_with_its_own_fields_is_read_for_its_ranges(self):
        # The topic filter in #316 writes "ranges" next to fields of its own.
        self.train(self.root / "run")
        d = row(self.prep, 105)
        spec = {"filter_name": "topic_near_duplicate_filter", "version": "1.0.0", "filter_code_sha256": "0" * 64,
                "ranges": [[d["target_start"] + 4, 4]], "sample_miss_rate": None}
        fork, path = self.fork(1, spec, name="topic")
        entry = ovl.read_chain(fork)[2]
        self.assertEqual(entry["control"]["exclude"], {"wikipedia": spec["ranges"]})
        self.assertEqual(entry["fork"]["ranges_file_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_the_base_follows_the_last_kept_window_when_the_excluded_one_ends_wikipedia(self):
        chain = self.train(self.root / "run")
        d, step = row(self.prep, 107), ovl.step  # the last document: 13 targets, windows of 4, 4, 4, 1
        # The last window only, then the last two (fork refuses a range that cuts a window).
        for start, length in ((12, 1), (8, 5)):
            with self.subTest(range=(start, length)):
                seen = []

                def record(model, opt, b, ctl, seen=seen):
                    seen.append((ctl["phase"], ctl["global_step"], ctl["cursor"]))
                    return step(model, opt, b, ctl)
                fork, _ = self.fork(1, [[d["target_start"] + start, length]], name=f"fork-{start}")
                with mock.patch.object(ovl, "step", record):
                    got = self.train(fork)
                bases = [e for e in got if e["kind"] == "base"]
                updates = sum(phase == "wikipedia" for phase, _, _ in seen)
                self.assertEqual(len(bases), 1)
                self.assertEqual(bases[0]["control"]["cursor"], d["target_start"] + start)
                self.assertEqual(bases[0]["control"]["global_step"], chain[1]["control"]["global_step"] + updates)
                # The first conversation update starts from the base: the next global step, at cursor 0.
                first = next(s for s in seen if s[0] == "conversation")
                self.assertEqual(first, ("conversation", bases[0]["control"]["global_step"], 0))
                for j in range(1, len(got) - 1):
                    self.assertTrue(ovl.verify_segment(str(self.prep), fork, got, j))

    def test_loo_eval_refuses_ranges_that_are_not_whole_documents(self):
        # loo_eval.py scores whole removed documents, and since #416 it refuses any other range. A range
        # inside one document would otherwise match no document, and a range over two would put the
        # second in the control pool.
        stream = self.prep / "wikipedia" / "stream.json"  # loo_eval.py hashes these files against stream.json
        files = [{"path": n, "sha256": hashlib.sha256((self.prep / "wikipedia" / n).read_bytes()).hexdigest()}
                 for n in ("documents.jsonl", "tokens.u16", "mask.u8")]
        stream.write_text(json.dumps({**json.loads(stream.read_text()), "files": files}))
        self.train(self.root / "run")
        (self.prep / "tokenizer").mkdir()
        Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(self.prep / "tokenizer" / "tokenizer.json"))
        spec = importlib.util.spec_from_file_location("loo_partial", ROOT / "simple" / "loo_eval.py")
        loo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loo)
        a, b = row(self.prep, 105), row(self.prep, 106)
        cut, span = a["target_start"] + 4, a["targets"] + b["targets"]
        for name, ranges, error in (
                ("cut", [[cut, 4]], f"excludes a range at {cut}, but no document in wikipedia/documents.jsonl starts there"),
                ("span", [[a["target_start"], span]],
                 rf"excludes \[{a['target_start']}, {span}\], but the document at {a['target_start']} has {a['targets']} targets")):
            with self.subTest(name):
                fork, _ = self.fork(1, ranges, name=name)
                self.train(fork)
                argv = ["loo_eval.py", "--data", str(self.prep), "--original", str(self.root / "run"),
                        "--fork", str(fork)]
                # The runs were trained with this test's RECIPE.
                with (mock.patch.object(sys, "argv", argv), mock.patch.object(loo.ovl, "RECIPE", RECIPE),
                      self.assertRaisesRegex(SystemExit, f"^fork run: fork entry 2 {error}$")):
                    loo.main()


if __name__ == "__main__":
    unittest.main()
