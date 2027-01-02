"""Unit tests for near-duplicate and topic-level information leakage analysis."""

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer, models

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import near_duplicates as nd  # noqa: E402
import ovl  # noqa: E402
from data import OFFSET  # noqa: E402


class NearDuplicatesSubsequenceTests(unittest.TestCase):
    def test_empty_or_oversized_subsequence(self):
        arr = np.array([1, 2, 3], dtype=np.uint16)
        self.assertEqual(
            nd.find_token_subsequences(arr, np.array([], dtype=np.uint16)), []
        )
        self.assertEqual(
            nd.find_token_subsequences(
                arr, np.array([1, 2, 3, 4], dtype=np.uint16)
            ),
            [],
        )

    def test_single_token_subsequence(self):
        arr = np.array([10, 20, 10, 30, 10], dtype=np.uint16)
        self.assertEqual(
            nd.find_token_subsequences(arr, np.array([10], dtype=np.uint16)),
            [0, 2, 4],
        )

    def test_multi_token_subsequence(self):
        arr = np.array([1, 2, 3, 4, 1, 2, 3, 5, 1, 2], dtype=np.uint16)
        sub = np.array([1, 2, 3], dtype=np.uint16)
        self.assertEqual(nd.find_token_subsequences(arr, sub), [0, 4])

    def test_overlapping_pattern(self):
        arr = np.array([1, 1, 1, 1], dtype=np.uint16)
        sub = np.array([1, 1], dtype=np.uint16)
        self.assertEqual(nd.find_token_subsequences(arr, sub), [0, 1, 2])


class EntityPatternTests(unittest.TestCase):
    def setUp(self):
        vocab = {
            "<pad>": 0,
            "3I/ATLAS": 1,
            " 3I/ATLAS": 2,
            "comet": 3,
            "interstellar": 4,
        }
        self.tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))

    def test_build_entity_patterns_adds_offset(self):
        patterns = nd.build_entity_patterns(self.tok, "3I/ATLAS")
        self.assertTrue(len(patterns) >= 1)
        # All tokens must be shifted by data.OFFSET
        for p in patterns:
            self.assertTrue((p["tokens"] >= OFFSET).all())

    def test_build_entity_patterns_no_hardcoded_aliases(self):
        patterns = nd.build_entity_patterns(self.tok, "3I/ATLAS")
        texts = [p["text"] for p in patterns]
        # Must not contain any hardcoded aliases or unmentioned objects
        self.assertNotIn("3I/Borisov", texts)
        self.assertNotIn("C/2019 Q4", texts)
        self.assertNotIn("comet ATLAS", texts)

    def test_build_entity_patterns_with_explicit_aliases(self):
        patterns = nd.build_entity_patterns(
            self.tok, "3I/ATLAS", extra_aliases=["comet"]
        )
        texts = [p["text"] for p in patterns]
        self.assertTrue(any("comet" in t.lower() for t in texts))


class ScanEntityMentionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.wiki_dir = Path(self.tmp.name) / "wikipedia"
        self.wiki_dir.mkdir(parents=True)

        # 3 documents matching real schema: [source_sha256, page_id, revision_id]
        # Doc 1: Page ID 101 (Primary, to be excluded)
        # Doc 2: Page ID 102 (Mentions 3I/ATLAS at token offset 5)
        # Doc 3: Page ID 103 (Control document)
        docs = [
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "101",
                    "1372000001",
                ],
                "offset": 0,
                "tokens": 10,
                "target_start": 0,
                "targets": 10,
            },
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "102",
                    "1372000002",
                ],
                "offset": 10,
                "tokens": 20,
                "target_start": 10,
                "targets": 20,
            },
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "103",
                    "1372000003",
                ],
                "offset": 30,
                "tokens": 15,
                "target_start": 30,
                "targets": 15,
            },
        ]
        with (self.wiki_dir / "documents.jsonl").open(
            "w", encoding="utf-8"
        ) as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")

        # Stream arrays: total 45 tokens
        # Both the primary and secondary pages mention the entity.
        tokens = np.zeros(45, dtype=np.uint16)
        tokens[5:7] = [99, 100]
        tokens[15:17] = [99, 100]
        tokens.tofile(self.wiki_dir / "tokens.u16")

        mask = np.ones(45, dtype=np.uint8)
        mask.tofile(self.wiki_dir / "mask.u8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_scan_finds_secondary_mentions_and_excludes_primary(self):
        patterns = [
            {"text": "3I/ATLAS", "tokens": np.array([99, 100], dtype=np.uint16)}
        ]
        unfiltered = nd.scan_entity_mentions(self.tmp.name, patterns, ctx=10)
        self.assertEqual([w["page_id"] for w in unfiltered], ["101", "102"])
        results = nd.scan_entity_mentions(
            self.tmp.name,
            patterns,
            excluded_pages=["101"],
            ctx=10,
        )
        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertEqual(res["page_id"], "102")
        self.assertEqual(res["window_idx"], 0)
        self.assertEqual(res["window_start"], 10)
        self.assertEqual(res["mention_span"], (5, 7))

    def test_scan_finds_mentions_crossing_chunk_boundary(self):
        # Insert a 2-token pattern [99, 100] across boundary: at doc offset 9 (global 19)
        tokens = np.zeros(45, dtype=np.uint16)
        tokens[19:21] = [99, 100]
        tokens.tofile(self.wiki_dir / "tokens.u16")

        patterns = [
            {"text": "3I/ATLAS", "tokens": np.array([99, 100], dtype=np.uint16)}
        ]
        results = nd.scan_entity_mentions(
            self.tmp.name,
            patterns,
            excluded_pages=["101"],
            ctx=10,
        )
        # Should emit both window 0 (idx 9..10) and window 1 (idx 0..1)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["window_idx"], 0)
        self.assertEqual(results[0]["mention_span"], (9, 10))
        self.assertEqual(results[1]["window_idx"], 1)
        self.assertEqual(results[1]["mention_span"], (0, 1))

    def test_masked_window_ranges_match_training_loaders(self):
        # Page 102 has eight targets in its first window and ten in its second.
        docs_path = self.wiki_dir / "documents.jsonl"
        docs = [json.loads(line) for line in docs_path.read_text().splitlines()]
        docs[1]["targets"] = 18
        docs[2]["target_start"] = 28
        docs_path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
        mask = np.ones(45, dtype=np.uint8)
        mask[10:12] = 0
        mask.tofile(self.wiki_dir / "mask.u8")
        tokens = np.zeros(45, dtype=np.uint16)
        tokens[19:21] = [99, 100]  # One mention spanning both windows.
        tokens.tofile(self.wiki_dir / "tokens.u16")
        patterns = [{"text": "comet", "tokens": np.array([99, 100], dtype=np.uint16)}]

        with patch.dict(ovl.RECIPE, context=10, batch_size=1):
            for loader in (ovl.stream_batches, ovl.fast_batches):
                batches = list(loader(self.wiki_dir, [0, 0]))
                ids = [b["target_ids"][b["mask"]].tolist() for b, _ in batches[1:3]]
                self.assertEqual(ids, [list(range(10, 18)), list(range(18, 28))])

        for scan in (nd.scan_entity_mentions, nd.scan_entity_mentions_reference):
            with self.subTest(scanner=scan.__name__):
                windows = scan(self.tmp.name, patterns, ctx=10)
                self.assertEqual(
                    [(w["target_start"], w["target_len"]) for w in windows],
                    [(10, 8), (18, 10)],
                )
                spec = nd.make_topic_filter_spec("comet", patterns, windows[1:])
                self.assertEqual(spec["ranges"], [[18, 10]])

    def test_deduplicate_windows_preserves_multiple_spans(self):
        w1 = {
            "window_start": 10,
            "window_len": 10,
            "mention_span": (2, 4),
            "pattern": "a",
        }
        w2 = {
            "window_start": 10,
            "window_len": 10,
            "mention_span": (6, 8),
            "pattern": "b",
        }
        deduped = nd.deduplicate_windows([w1, w2])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["mention_spans"], [(2, 4), (6, 8)])
        self.assertEqual(deduped[0]["patterns"], ["a", "b"])

    def test_chunked_scanner_matches_reference_across_boundaries(self):
        # Cross-document boundary tokens at 9..10 (doc 101 ends at 10, doc 102 starts at 10)
        # plus valid matches inside doc 102 and doc 103, and boundary crossing inside doc 102
        tokens = np.zeros(45, dtype=np.uint16)
        tokens[9:11] = [99, 100]  # crosses doc boundary; must be ignored
        tokens[11:13] = [99, 100]  # inside doc 102 win 0
        tokens[19:21] = [99, 100]  # crosses ctx=10 boundary inside doc 102
        tokens[33:35] = [55, 56]  # inside doc 103
        tokens.tofile(self.wiki_dir / "tokens.u16")

        patterns_t = [
            {"text": "3I/ATLAS", "tokens": np.array([99, 100], dtype=np.uint16)}
        ]
        patterns_c = [
            {"text": "2I/Borisov", "tokens": np.array([55, 56], dtype=np.uint16)}
        ]
        ref_t = nd.scan_entity_mentions_reference(
            self.tmp.name, patterns_t, excluded_pages=["101"], ctx=10
        )
        ref_c = nd.scan_entity_mentions_reference(
            self.tmp.name, patterns_c, excluded_pages=["101"], ctx=10
        )
        # Even when scanning without exclusions, cross-document [9:11] must not match
        ref_all = nd.scan_entity_mentions_reference(
            self.tmp.name, patterns_t, excluded_pages=[], ctx=10
        )

        for chunk_size in (1, 5, 7, 45):
            self.assertEqual(
                nd.scan_entity_mentions(
                    self.tmp.name,
                    patterns_t,
                    excluded_pages=["101"],
                    ctx=10,
                    chunk_size=chunk_size,
                ),
                ref_t,
            )
            self.assertEqual(
                nd.scan_entity_mentions(
                    self.tmp.name,
                    patterns_t,
                    excluded_pages=[],
                    ctx=10,
                    chunk_size=chunk_size,
                ),
                ref_all,
            )
            grouped = nd.scan_pattern_groups(
                self.tmp.name,
                {"target": patterns_t, "ctrl": patterns_c},
                excluded_pages=["101"],
                ctx=10,
                chunk_size=chunk_size,
            )
            self.assertEqual(grouped["target"], ref_t)
            self.assertEqual(grouped["ctrl"], ref_c)


class PassageLossAndAttributionTests(unittest.TestCase):
    def setUp(self):
        vocab = {"<pad>": 0, "token": 1, "atlas": 2}
        self.tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))

        # Tiny model recipe on CPU
        recipe = {
            **ovl.RECIPE["model"],
            "embed_dim": 32,
            "num_layers": 1,
            "num_heads": 2,
        }
        self.model_orig = ovl.TinyGPT(**recipe).to("cpu").eval()
        self.model_fork = ovl.TinyGPT(**recipe).to("cpu").eval()

        self.tok_stream = np.full(20, OFFSET + 1, dtype=np.uint16)
        self.tok_stream[5:7] = OFFSET + 2
        self.mask_stream = np.ones(20, dtype=np.uint8)

    def test_eval_passage_loss_returns_token_attributions(self):
        self.mask_stream[6] = 0
        win = {
            "window_start": 0,
            "window_len": 20,
            "window_idx": 0,
            "mention_span": (5, 7),
        }
        res = nd.eval_passage_loss_and_tokens(
            self.model_orig,
            self.model_fork,
            self.tok_stream,
            self.mask_stream,
            win,
            tokenizer=self.tok,
        )
        self.assertIsNotNone(res)
        self.assertIn("window_loss_orig", res)
        self.assertIn("window_loss_fork", res)
        self.assertIn("token_attributions", res)
        # The displayed context stops five tokens after the mention.
        attrs = res["token_attributions"]
        self.assertEqual(len(attrs), 12)
        self.assertEqual([i for i, t in enumerate(attrs) if t["is_mention"]], [5, 6])
        self.assertEqual([t["token_text"] for t in attrs[5:7]], ["atlas", "atlas"])
        self.assertEqual([i for i, t in enumerate(attrs) if not t["is_target"]], [6])
        # Both tokens are displayed, but only the unmasked one contributes.
        self.assertAlmostEqual(res["mention_delta"], attrs[5]["delta"], places=4)


class BootstrapSignificanceTests(unittest.TestCase):
    def test_bootstrap_significance_with_clear_signal(self):
        target_deltas = [0.25, 0.30, 0.28, 0.32, 0.27]
        control_deltas = [0.01, 0.02, -0.01, 0.00, 0.03]
        target_pages = ["t1", "t1", "t2", "t2", "t3"]
        control_pages = ["c1", "c2", "c3", "c3", "c4"]
        stats = nd.compute_bootstrap_significance(
            target_deltas,
            control_deltas,
            n_resamples=500,
            seed=42,
            target_page_ids=target_pages,
            control_page_ids=control_pages,
        )
        self.assertGreater(stats["net_unlearning"], 0.2)
        self.assertTrue(stats["statistically_significant"])
        self.assertLess(stats["p_value"], 0.05)
        self.assertGreater(stats["ci_95"][0], 0.15)
        self.assertEqual(stats["bootstrap_unit"], "document")
        self.assertEqual(stats["seed"], 42)
        self.assertEqual(stats["n_target_windows"], 5)
        self.assertEqual(stats["n_target_documents"], 3)
        self.assertEqual(stats["n_control_windows"], 5)
        self.assertEqual(stats["n_control_documents"], 4)

        # Reproducible for the same seed
        stats_repeat = nd.compute_bootstrap_significance(
            target_deltas,
            control_deltas,
            n_resamples=500,
            seed=42,
            target_page_ids=target_pages,
            control_page_ids=control_pages,
        )
        self.assertEqual(stats, stats_repeat)

    def test_document_cluster_bootstrap_widens_interval_when_windows_repeat(self):
        # 20 identical windows in doc A (0.0) and 2 windows in doc B (0.5)
        target_deltas = [0.0] * 20 + [0.5, 0.5]
        target_pages = ["A"] * 20 + ["B", "B"]
        control_deltas = [0.0] * 10
        control_pages = [f"C{i}" for i in range(10)]

        doc_stats = nd.compute_bootstrap_significance(
            target_deltas,
            control_deltas,
            n_resamples=1000,
            seed=123,
            target_page_ids=target_pages,
            control_page_ids=control_pages,
        )
        win_stats = nd.compute_bootstrap_significance(
            target_deltas,
            control_deltas,
            n_resamples=1000,
            seed=123,
        )
        self.assertEqual(doc_stats["bootstrap_unit"], "document")
        self.assertEqual(win_stats["bootstrap_unit"], "window")
        self.assertEqual(doc_stats["n_target_documents"], 2)
        self.assertEqual(doc_stats["n_target_windows"], 22)
        doc_width = doc_stats["ci_95"][1] - doc_stats["ci_95"][0]
        win_width = win_stats["ci_95"][1] - win_stats["ci_95"][0]
        self.assertGreater(doc_width, win_width)

    def test_bootstrap_page_ids_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            nd.compute_bootstrap_significance(
                [0.1, 0.2], [0.0], target_page_ids=["d1"], control_page_ids=["c1"]
            )

    def test_bootstrap_significance_with_noise_only(self):
        target_deltas = [0.01, -0.01, 0.02, 0.00]
        control_deltas = [0.01, 0.00, -0.01, 0.02]
        stats = nd.compute_bootstrap_significance(
            target_deltas, control_deltas, n_resamples=500
        )
        self.assertFalse(stats["statistically_significant"])

    def test_bootstrap_empty_safety(self):
        stats = nd.compute_bootstrap_significance([], [0.1])
        self.assertEqual(stats, {"error": "no target deltas"})
        stats2 = nd.compute_bootstrap_significance([0.1], [])
        self.assertEqual(stats2, {"error": "no control deltas"})


class TopicFilterSpecTests(unittest.TestCase):
    def test_make_topic_filter_spec_creates_deterministic_sha_and_merges_ranges(
        self,
    ):
        patterns = [{"text": "3I/ATLAS"}]
        # Two overlapping windows [100, 64] and [140, 64] -> merge to [100, 104]
        # And one separate window [500, 128]
        windows = [
            {"target_start": 500, "target_len": 128},
            {"target_start": 100, "target_len": 64},
            {"target_start": 140, "target_len": 64},
        ]
        dummy_tok_hash = "a" * 64
        spec = nd.make_topic_filter_spec(
            "3I/ATLAS",
            patterns,
            windows,
            stream_targets=1000,
            tokenizer_sha256=dummy_tok_hash,
            aliases=["C/2025 N1"],
            primary_documents_excluded=["101"],
        )
        self.assertEqual(spec["filter_name"], "topic_near_duplicate_filter")
        self.assertEqual(spec["excluded_ranges_count"], 2)
        # Ranges must be sorted by start offset and non-overlapping
        self.assertEqual(spec["ranges"], [[100, 104], [500, 128]])
        self.assertEqual(len(spec["filter_code_sha256"]), 64)
        self.assertEqual(spec["tokenizer_sha256"], dummy_tok_hash)
        self.assertEqual(spec["aliases"], ["C/2025 N1"])
        self.assertEqual(spec["primary_documents_excluded"], ["101"])
        # No fake hand checks by default
        self.assertIsNone(spec["sample_miss_rate"])
        self.assertIsNone(spec["sample_file_sha256"])

        # Validation helper passes
        self.assertTrue(
            nd.validate_topic_filter_spec(spec, stream_targets=1000)
        )

    def test_topic_filter_spec_with_sample_check(self):
        patterns = [{"text": "3I/ATLAS"}]
        windows = [{"target_start": 100, "target_len": 50}]
        sample_data = {"checked": 25, "misses": 0, "false_positives": 0}
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
            json.dump(sample_data, f)
            sample_path = f.name
        try:
            expected_sample_sha = hashlib.sha256(
                Path(sample_path).read_bytes()
            ).hexdigest()
            spec = nd.make_topic_filter_spec(
                "3I/ATLAS",
                patterns,
                windows,
                sample_check_path=sample_path,
            )
            self.assertEqual(spec["sample_miss_rate"], sample_data)
            self.assertEqual(spec["sample_file_sha256"], expected_sample_sha)
            self.assertTrue(nd.validate_topic_filter_spec(spec))
        finally:
            Path(sample_path).unlink(missing_ok=True)

    def test_validate_topic_filter_spec_catches_invalid_ranges_and_hashes(self):
        patterns = [{"text": "3I/ATLAS"}]
        windows = [{"target_start": 100, "target_len": 50}]
        spec = nd.make_topic_filter_spec("3I/ATLAS", patterns, windows)

        # Mismatched code hash
        bad_code_spec = dict(spec)
        bad_code_spec["filter_code_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_code_spec)

        # Invalid tokenizer hash
        bad_tok_spec = dict(spec)
        bad_tok_spec["tokenizer_sha256"] = "invalid_short_hash"
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_tok_spec)

        bad_tok_spec["tokenizer_sha256"] = "z" * 64
        with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
            nd.validate_topic_filter_spec(bad_tok_spec)

        # Invalid sample_miss_rate (not dict or None)
        bad_sample_spec = dict(spec)
        bad_sample_spec["sample_miss_rate"] = 123
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_sample_spec)

        # Non-integer / fractional coordinates
        bad_spec_frac = dict(spec)
        bad_spec_frac["ranges"] = [[100.5, 50]]
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_spec_frac)

        bad_spec_bool = dict(spec)
        bad_spec_bool["ranges"] = [[True, 50]]
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_spec_bool)

        # Unsorted ranges
        bad_spec = dict(spec)
        bad_spec["ranges"] = [[200, 50], [100, 50]]
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_spec)

        # Overlapping ranges
        bad_spec2 = dict(spec)
        bad_spec2["ranges"] = [[100, 50], [120, 50]]
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_spec2)

        # Non-positive count
        bad_spec3 = dict(spec)
        bad_spec3["ranges"] = [[100, 0]]
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_spec3)

        # Exceeds stream targets
        bad_spec4 = dict(spec)
        bad_spec4["ranges"] = [[100, 50]]
        with self.assertRaises(ValueError):
            nd.validate_topic_filter_spec(bad_spec4, stream_targets=120)

    def test_spec_sha256_computes_hex(self):
        patterns = [{"text": "3I/ATLAS"}]
        windows = [{"target_start": 100, "target_len": 50}]
        spec = nd.make_topic_filter_spec("3I/ATLAS", patterns, windows)
        digest = nd.spec_sha256(spec)
        self.assertEqual(len(digest), 64)


class NearDuplicatesCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_dir = self.root / "data"
        self.orig_dir = self.root / "original"
        self.fork_dir = self.root / "fork"
        self.wiki_dir = self.data_dir / "wikipedia"
        self.tok_dir = self.data_dir / "tokenizer"

        self.wiki_dir.mkdir(parents=True)
        self.tok_dir.mkdir(parents=True)
        self.orig_dir.mkdir(parents=True)
        self.fork_dir.mkdir(parents=True)

        vocab = {
            "<pad>": 0,
            "3I/ATLAS": 1,
            " 3I/ATLAS": 2,
            "comet": 3,
            "interstellar": 4,
            "2I/Borisov": 5,
        }
        tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
        tokenizer.save(str(self.tok_dir / "tokenizer.json"))

        # Real documents schema
        docs = [
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "101",
                    "1372000001",
                ],
                "offset": 0,
                "tokens": 10,
                "target_start": 0,
                "targets": 10,
            },
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "102",
                    "1372000002",
                ],
                "offset": 10,
                "tokens": 20,
                "target_start": 10,
                "targets": 20,
            },
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "103",
                    "1372000003",
                ],
                "offset": 30,
                "tokens": 20,
                "target_start": 30,
                "targets": 20,
            },
        ]
        with (self.wiki_dir / "documents.jsonl").open(
            "w", encoding="utf-8"
        ) as f:
            for d in docs:
                f.write(json.dumps(d) + "\n")

        tokens = np.zeros(50, dtype=np.uint16)
        tokens[15] = 1 + OFFSET
        tokens[35] = 5 + OFFSET
        tokens.tofile(self.wiki_dir / "tokens.u16")

        mask = np.ones(50, dtype=np.uint8)
        mask.tofile(self.wiki_dir / "mask.u8")

        recipe = {
            **ovl.RECIPE,
            "model": {
                **ovl.RECIPE["model"],
                "embed_dim": 32,
                "num_layers": 1,
                "num_heads": 2,
            },
        }
        (self.orig_dir / "recipe.json").write_text(
            json.dumps(recipe), encoding="utf-8"
        )
        (self.fork_dir / "recipe.json").write_text(
            json.dumps(recipe), encoding="utf-8"
        )

        model = ovl.TinyGPT(**recipe["model"])
        torch.save(model.state_dict(), self.orig_dir / "base-model.pt")
        torch.save(model.state_dict(), self.fork_dir / "base-model.pt")

        self.identities = [d["identity"] for d in docs]
        self.write_fork()

    def write_fork(self, documents=None, ranges=None, cursor=0):
        """Commit the fixture index and relink even the intentionally inconsistent forks."""
        index = (self.wiki_dir / "documents.jsonl").read_bytes()
        stream = self.wiki_dir / "stream.json"
        stream.write_text(json.dumps({
            "targets": sum(json.loads(line)["targets"] for line in index.splitlines()),
            "files": [{"path": "documents.jsonl", "sha256": hashlib.sha256(index).hexdigest()}],
        }), encoding="utf-8")
        e0 = {
            "index": 0,
            "kind": "initial",
            "model": "model",
            "state": "state",
            "data": {"wikipedia": hashlib.sha256(stream.read_bytes()).hexdigest()},
            "control": {"phase": "wikipedia", "cursor": cursor},
            "previous": None,
        }
        h0 = hashlib.sha256(json.dumps(e0, sort_keys=True).encode()).hexdigest()
        e1 = {
            "index": 1,
            "kind": "fork",
            "model": e0["model"],
            "state": e0["state"],
            "control": {
                **e0["control"],
                "exclude": {"wikipedia": [[0, 10]] if ranges is None else ranges},
            },
            "fork": {
                "from_entry": 0,
                "documents": self.identities[:1] if documents is None else documents,
            },
            "previous": h0,
        }
        e2 = {
            "index": 2, "kind": "base", "state": "base-state", "model": "base-model",
            "control": {**e1["control"], "cursor": json.loads(stream.read_bytes())["targets"]},
            "previous": hashlib.sha256(json.dumps(e1, sort_keys=True).encode()).hexdigest(),
        }
        with (self.fork_dir / "chain.jsonl").open("w", encoding="utf-8") as f:
            for e in (e0, e1, e2):
                f.write(json.dumps(e) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def assert_rejected_before_scan(self, message):
        output = self.root / "filter.json"
        args = ["near_duplicates.py", "--data", str(self.data_dir),
                "--original", str(self.orig_dir), "--fork", str(self.fork_dir),
                "--out-filter", str(output)]
        with patch("sys.argv", args), patch.object(nd, "scan_pattern_groups") as scan:
            scan.side_effect = AssertionError("scanned before checking exclusions")
            with self.assertRaisesRegex(SystemExit, message):
                nd.main()
            scan.assert_not_called()
        self.assertFalse(output.exists())

    def test_relinked_fork_naming_another_page_fails_before_scan(self):
        self.write_fork(documents=[self.identities[1]])  # Page 102, range for page 101.
        self.assertEqual(len(ovl.read_chain(self.fork_dir)), 3)
        self.assert_rejected_before_scan("fork.documents")

    def test_inconsistent_exclusions_fail_before_scan(self):
        a, b, _ = self.identities
        for documents, ranges, message in (
            ([], [[0, 10]], "fork.documents"),
            ([a, b], [[0, 10]], "fork.documents"),
            ([a], [[0, 10], [10, 20]], "fork.documents"),
            ([a, a], [[0, 10], [10, 20]], "fork.documents"),
            ([a[:2] + ["wrong-revision"]], [[0, 10]], "fork.documents"),
            (["102"], [[0, 10]], "fork.documents"),
            ([a], [[0, 9]], "whole document"),
            ([a], [[1, 10]], "no matching document"),
            ([a, b], [[0, 10], [0, 10]], "more than once"),
        ):
            with self.subTest(documents=documents, ranges=ranges):
                self.write_fork(documents, ranges)
                self.assert_rejected_before_scan(message)

    def test_reordered_document_list_matches_ranges(self):
        a, _, c = self.identities
        self.write_fork([c, a], [[0, 10], [30, 20]])
        chain = ovl.read_chain(self.fork_dir)
        self.assertEqual(
            nd.resolve_excluded_pages(self.data_dir, chain[0], chain[1]), {"101", "103"}
        )

    def test_uncommitted_index_or_manifest_fails_before_scan(self):
        index = self.wiki_dir / "documents.jsonl"
        # Even a change outside the excluded rows invalidates the index.
        index.write_bytes(index.read_bytes().replace(b'"103"', b'"104"'))
        self.assert_rejected_before_scan("documents.jsonl sha256 mismatch")
        self.write_fork()
        stream = self.wiki_dir / "stream.json"
        stream.write_bytes(stream.read_bytes() + b" ")
        self.assert_rejected_before_scan("stream.json differs from entry 0")

    def test_cli_end_to_end_with_filter_output(self):
        filter_out = self.root / "topic_filter.json"
        args = [
            "near_duplicates.py",
            "--data",
            str(self.data_dir),
            "--original",
            str(self.orig_dir),
            "--fork",
            str(self.fork_dir),
            "--entity",
            "3I/ATLAS",
            "--alias",
            "comet",
            "--control-entities",
            "2I/Borisov",
            "--out-filter",
            str(filter_out),
        ]
        buf = io.StringIO()
        with patch("sys.argv", args), patch("sys.stdout", buf):
            nd.main()

        out_text = buf.getvalue()
        report = json.loads(out_text)
        self.assertEqual(report["entity"], "3I/ATLAS")
        self.assertEqual(report["aliases"], ["comet"])
        self.assertEqual(report["near_duplicate_mentions_found"], 1)
        self.assertEqual(report["near_duplicate_documents_found"], 1)
        self.assertIn("102", report["articles_with_mentions"])
        self.assertEqual(report["control_mentions_found"], 1)
        self.assertEqual(report["control_documents_found"], 1)
        self.assertEqual(
            report["control_counts_by_entity"],
            {"2I/Borisov": {"windows": 1, "documents": 1}},
        )
        self.assertEqual(report["control_articles_with_mentions"], ["103"])
        self.assertIn("statistics", report)
        self.assertEqual(report["statistics"]["bootstrap_unit"], "document")
        self.assertEqual(report["statistics"]["seed"], 1234)
        self.assertEqual(report["statistics"]["n_target_windows"], 1)
        self.assertEqual(report["statistics"]["n_target_documents"], 1)
        self.assertEqual(report["statistics"]["n_control_windows"], 1)
        self.assertEqual(report["statistics"]["n_control_documents"], 1)
        self.assertTrue(filter_out.is_file())
        filter_data = json.loads(filter_out.read_text(encoding="utf-8"))
        self.assertEqual(filter_data["target_entity"], "3I/ATLAS")
        self.assertEqual(filter_data["aliases"], ["comet"])
        self.assertEqual(len(filter_data["filter_code_sha256"]), 64)
        self.assertEqual(len(filter_data["tokenizer_sha256"]), 64)
        self.assertIsNone(filter_data["sample_miss_rate"])
        self.assertIsNone(filter_data["sample_file_sha256"])
        self.assertEqual(report["topic_filter_spec_sha256"], nd.spec_sha256(filter_out))
        self.assertEqual(filter_data["primary_documents_excluded"], ["101"])
        self.assertFalse(report["run_pair_verified"])
        self.assertFalse(report["controls_matched_for_rarity"])

    def test_fork_boundary_counts_windows_before_merging(self):
        self.write_fork(documents=[self.identities[2]], ranges=[[30, 20]], cursor=10)
        tokens = np.zeros(50, dtype=np.uint16)
        tokens[[5, 15]] = 1 + OFFSET
        tokens.tofile(self.wiki_dir / "tokens.u16")
        args = ["near_duplicates.py", "--data", str(self.data_dir),
                "--original", str(self.orig_dir), "--fork", str(self.fork_dir)]
        buf = io.StringIO()
        with patch("sys.argv", args), patch("sys.stdout", buf):
            nd.main()
        report = json.loads(buf.getvalue())
        self.assertEqual(report["topic_filter_ranges"], 1)
        self.assertEqual(report["fork_boundary"], {
            "cursor": 10,
            "earliest_target_start": 0,
            "windows_before_cursor": 1,
            "windows_at_or_after_cursor": 1,
        })

    def test_cli_rejects_mismatched_context(self):
        path = self.fork_dir / "recipe.json"
        recipe = json.loads(path.read_text(encoding="utf-8"))
        recipe["context"] = 5
        path.write_text(json.dumps(recipe), encoding="utf-8")
        args = ["near_duplicates.py", "--data", str(self.data_dir),
                "--original", str(self.orig_dir), "--fork", str(self.fork_dir)]
        with patch("sys.argv", args), self.assertRaises(SystemExit) as error:
            nd.main()
        self.assertEqual(error.exception.code, 2)

    def test_cli_skips_fully_masked_mention(self):
        mask = np.ones(50, dtype=np.uint8)
        mask[15] = 0
        mask.tofile(self.wiki_dir / "mask.u8")
        args = ["near_duplicates.py", "--data", str(self.data_dir),
                "--original", str(self.orig_dir), "--fork", str(self.fork_dir)]
        buf = io.StringIO()
        with patch("sys.argv", args), patch("sys.stdout", buf):
            nd.main()
        report = json.loads(buf.getvalue())
        self.assertEqual(report["near_duplicate_mentions_found"], 0)
        self.assertEqual(report["statistics"], {"error": "no target deltas"})

    def test_shared_control_window_counts_only_scored_entities(self):
        tokens = np.fromfile(self.wiki_dir / "tokens.u16", dtype=np.uint16)
        tokens[37] = 3 + OFFSET  # "comet" shares a window with Borisov at 35.
        tokens.tofile(self.wiki_dir / "tokens.u16")
        mask = np.ones(50, dtype=np.uint8)
        mask[37] = 0
        mask.tofile(self.wiki_dir / "mask.u8")
        path = self.wiki_dir / "documents.jsonl"
        docs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        docs[2]["targets"] = 19
        path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
        self.write_fork()

        args = ["near_duplicates.py", "--data", str(self.data_dir),
                "--original", str(self.orig_dir), "--fork", str(self.fork_dir),
                "--control-entities", "comet", "2I/Borisov"]
        buf = io.StringIO()
        with patch("sys.argv", args), patch("sys.stdout", buf):
            nd.main()
        report = json.loads(buf.getvalue())
        self.assertEqual(report["statistics"]["n_control_windows"], 1)
        self.assertEqual(report["control_counts_by_entity"], {
            "comet": {"windows": 0, "documents": 0},
            "2I/Borisov": {"windows": 1, "documents": 1},
        })

    def test_filter_omits_empty_window_and_counts_partial_tail(self):
        for directory in (self.orig_dir, self.fork_dir):
            path = directory / "recipe.json"
            recipe = json.loads(path.read_text(encoding="utf-8"))
            recipe["context"] = 8
            path.write_text(json.dumps(recipe), encoding="utf-8")
        # Page 102 has three windows with 0, 8 and 3 targets. Only the first
        # and last contain a match. The empty one must not affect fork timing.
        path = self.wiki_dir / "documents.jsonl"
        docs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        docs[1]["targets"] = 11
        docs[2]["target_start"] = 21
        path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
        mask = np.ones(50, dtype=np.uint8)
        mask[10:18] = 0
        mask[26] = 0
        mask.tofile(self.wiki_dir / "mask.u8")
        tokens = np.fromfile(self.wiki_dir / "tokens.u16", dtype=np.uint16)
        tokens[28] = 1 + OFFSET
        tokens.tofile(self.wiki_dir / "tokens.u16")
        self.write_fork()

        output = self.root / "filter.json"
        args = ["near_duplicates.py", "--data", str(self.data_dir),
                "--original", str(self.orig_dir), "--fork", str(self.fork_dir),
                "--out-filter", str(output)]
        buf = io.StringIO()
        with patch("sys.argv", args), patch("sys.stdout", buf):
            nd.main()
        report = json.loads(buf.getvalue())
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["ranges"], [[18, 3]])
        self.assertEqual(report["fork_boundary"]["earliest_target_start"], 18)
        self.assertEqual(report["fork_boundary"]["windows_at_or_after_cursor"], 1)

    def test_cli_end_to_end_with_sample_check(self):
        filter_out = self.root / "topic_filter_sample.json"
        sample_path = self.root / "hand_sample.json"
        sample_content = {
            "checked": 20,
            "misses": 0,
            "false_positives": 0,
        }
        sample_path.write_text(json.dumps(sample_content), encoding="utf-8")
        expected_sample_sha = hashlib.sha256(
            sample_path.read_bytes()
        ).hexdigest()

        args = [
            "near_duplicates.py",
            "--data",
            str(self.data_dir),
            "--original",
            str(self.orig_dir),
            "--fork",
            str(self.fork_dir),
            "--entity",
            "3I/ATLAS",
            "--sample-check",
            str(sample_path),
            "--out-filter",
            str(filter_out),
        ]
        buf = io.StringIO()
        with patch("sys.argv", args), patch("sys.stdout", buf):
            nd.main()

        filter_data = json.loads(filter_out.read_text(encoding="utf-8"))
        self.assertEqual(filter_data["sample_miss_rate"], sample_content)
        self.assertEqual(
            filter_data["sample_file_sha256"], expected_sample_sha
        )

    def test_cli_reports_distinct_documents_for_repeated_windows_and_reproducible_seed(
        self,
    ):
        # Place two separate mentions inside doc 102 (offsets 10..29) and two inside doc 103 (30..49)
        tokens = np.zeros(50, dtype=np.uint16)
        tokens[11] = 1 + OFFSET
        tokens[17] = 1 + OFFSET
        tokens[31] = 5 + OFFSET
        tokens[37] = 5 + OFFSET
        tokens.tofile(self.wiki_dir / "tokens.u16")

        args = [
            "near_duplicates.py",
            "--data",
            str(self.data_dir),
            "--original",
            str(self.orig_dir),
            "--fork",
            str(self.fork_dir),
            "--entity",
            "3I/ATLAS",
            "--control-entities",
            "2I/Borisov",
            "--seed",
            "99",
        ]
        reports = []
        for run in (self.orig_dir, self.fork_dir):
            path = run / "recipe.json"
            recipe = json.loads(path.read_text(encoding="utf-8"))
            recipe["context"] = 5
            path.write_text(json.dumps(recipe), encoding="utf-8")
        for _ in range(2):
            buf = io.StringIO()
            with patch("sys.argv", args), patch("sys.stdout", buf):
                nd.main()
            reports.append(json.loads(buf.getvalue()))
        self.assertEqual(reports[0]["statistics"], reports[1]["statistics"])
        r = reports[0]
        self.assertEqual(r["near_duplicate_mentions_found"], 2)
        self.assertEqual(r["near_duplicate_documents_found"], 1)
        self.assertEqual(r["articles_with_mentions"], ["102"])
        self.assertEqual(r["control_mentions_found"], 2)
        self.assertEqual(r["control_documents_found"], 1)
        self.assertEqual(r["control_articles_with_mentions"], ["103"])
        self.assertEqual(r["statistics"]["bootstrap_unit"], "document")
        self.assertEqual(r["statistics"]["seed"], 99)
        self.assertEqual(r["statistics"]["n_target_windows"], 2)
        self.assertEqual(r["statistics"]["n_target_documents"], 1)
        self.assertEqual(r["statistics"]["n_control_windows"], 2)
        self.assertEqual(r["statistics"]["n_control_documents"], 1)


class SharedDocumentBootstrapTests(unittest.TestCase):
    def test_shared_pages_are_paired_by_id_across_different_orders(self):
        # Every pair differs by one, even when a page contributes many windows.
        stats = nd.compute_bootstrap_significance(
            [1, 1, 101], [100, 0, 0],
            target_page_ids=["a", "a", "b"], control_page_ids=["b", "a", "a"],
        )
        self.assertEqual(stats["n_shared_documents"], 2)
        self.assertEqual(stats["ci_95"], [1, 1])
        # Only one of four possible within-page swaps keeps both differences positive.
        self.assertAlmostEqual(stats["p_value"], 0.25, delta=0.05)

    def test_shared_and_exclusive_pages_keep_all_windows(self):
        stats = nd.compute_bootstrap_significance(
            [9, 9, 0], [3, 0],
            target_page_ids=["a", "a", "b"], control_page_ids=["a", "c"],
        )
        self.assertEqual(stats["n_shared_documents"], 1)
        self.assertEqual(stats["ci_95"], [4.5, 4.5])
        self.assertAlmostEqual(stats["p_value"], 0.5, delta=0.05)

    def test_both_page_lists_are_required_for_document_sampling(self):
        for key in ("target_page_ids", "control_page_ids"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "both"):
                nd.compute_bootstrap_significance([1], [0], **{key: ["a"]})


if __name__ == "__main__":
    unittest.main()
