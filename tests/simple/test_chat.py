"""Tests for simple/ovl.py chat command."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

import torch  # noqa: E402
from tokenizers import Tokenizer, models  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import ovl  # noqa: E402
ovl.DEV = "cpu"


class ChatCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.tok_path = self.run / "tokenizer.json"
        Tokenizer(models.BPE()).save(str(self.tok_path))
        model = ovl.TinyGPT(**ovl.RECIPE["model"])
        torch.save(model.state_dict(), self.run / "conversation-model.pt")

    def tearDown(self):
        self.tmp.cleanup()

    def test_temperature_zero_uses_greedy_decoding(self):
        a = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt="Hello",
            model="conversation", tokens=1, temperature=0.0, seed=0,
        )
        vocab_size = ovl.RECIPE["model"]["vocab_size"]
        controlled_logits = torch.zeros(1, 10, vocab_size)
        target_token = 12
        controlled_logits[0, -1, target_token] = 99.0

        with mock.patch("torch.multinomial", side_effect=AssertionError("torch.multinomial must not be called when temperature=0")):
            with mock.patch.object(ovl.TinyGPT, "forward", return_value=controlled_logits):
                with mock.patch.object(Tokenizer, "decode", return_value="out") as mock_decode:
                    ovl.cmd_chat(a)
                    self.assertEqual(mock_decode.call_args[0][0], [target_token - ovl.OFFSET])

    def test_positive_temperatures_produce_valid_probabilities(self):
        controlled_logits = torch.zeros(1, 10, ovl.RECIPE["model"]["vocab_size"])
        controlled_logits[0, -1, 12] = 2.0
        controlled_logits[0, -1, 13] = 2.0
        controlled_logits[0, -1, 14] = 1.0
        probabilities_seen = []
        real_multinomial = torch.multinomial

        def capture_probabilities(probabilities, *args, **kwargs):
            probabilities_seen.append(probabilities.clone())
            return real_multinomial(probabilities, *args, **kwargs)

        for temperature in (5e-324, 1e-45, 1e-39, 1e-38, 1e-20, 0.8):
            a = argparse.Namespace(
                run=str(self.run), tokenizer=str(self.tok_path), prompt="Hello",
                model="conversation", tokens=1, temperature=temperature, seed=0,
            )
            with self.subTest(temperature=temperature), \
                 mock.patch.object(ovl.TinyGPT, "forward", return_value=controlled_logits), \
                 mock.patch("torch.multinomial", side_effect=capture_probabilities), \
                 contextlib.redirect_stdout(io.StringIO()):
                ovl.cmd_chat(a)

            probabilities = probabilities_seen[-1]
            self.assertTrue(torch.isfinite(probabilities).all())
            self.assertTrue((probabilities >= 0).all())
            torch.testing.assert_close(
                probabilities.sum(), torch.tensor(1.0, dtype=probabilities.dtype), atol=2e-5, rtol=0
            )
            if temperature < 1e-10:
                self.assertAlmostEqual(float(probabilities[12]), 0.5)
                self.assertAlmostEqual(float(probabilities[13]), 0.5)
                self.assertEqual(float(probabilities[14]), 0.0)
            else:
                expected = torch.softmax(controlled_logits[0, -1] / temperature, dim=-1)
                torch.testing.assert_close(probabilities, expected)

    def test_negative_or_non_finite_temperature_exits_cleanly(self):
        for temperature in (-0.5, float("nan"), float("inf")):
            a = argparse.Namespace(
                run=str(self.run), tokenizer=str(self.tok_path), prompt="Hello",
                model="conversation", tokens=5, temperature=temperature, seed=0,
            )
            with self.assertRaisesRegex(SystemExit, "--temperature must be non-negative"):
                ovl.cmd_chat(a)

    def test_non_positive_tokens_exits_cleanly(self):
        for bad_tokens in (0, -3):
            a = argparse.Namespace(
                run=str(self.run), tokenizer=str(self.tok_path), prompt="Hello",
                model="conversation", tokens=bad_tokens, temperature=0.8, seed=0,
            )
            with self.assertRaisesRegex(SystemExit, "--tokens must be positive"):
                ovl.cmd_chat(a)

    def test_uses_custom_run_recipe_json_and_context(self):
        custom_run = self.run / "custom"
        custom_run.mkdir()
        custom_cfg = {
            "attn_impl": "manual",
            "dropout": 0,
            "embed_dim": 16,
            "max_seq_len": 16,
            "num_heads": 2,
            "num_layers": 1,
            "vocab_size": 64,
        }
        (custom_run / "recipe.json").write_text(
            json.dumps({"context": 6, "model": custom_cfg}), encoding="utf-8"
        )
        custom_model = ovl.TinyGPT(**custom_cfg)
        torch.save(custom_model.state_dict(), custom_run / "base-model.pt")

        seen_shapes = []
        orig_forward = ovl.TinyGPT.forward

        def spy_forward(self_model, idx):
            seen_shapes.append(tuple(idx.shape))
            return orig_forward(self_model, idx)

        a = argparse.Namespace(
            run=str(custom_run), tokenizer=str(self.tok_path), prompt="Hello",
            model="base", tokens=8, temperature=0.0, seed=0,
        )
        with mock.patch.object(ovl.TinyGPT, "forward", spy_forward):
            with contextlib.redirect_stdout(io.StringIO()):
                ovl.cmd_chat(a)

        self.assertTrue(seen_shapes)
        self.assertTrue(all(shape[1] <= 6 for shape in seen_shapes))

    def test_missing_or_invalid_inputs_exit_cleanly(self):
        a_missing_tok = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.run / "missing.json"), prompt="Hello",
            model="conversation", tokens=5, temperature=0.8, seed=0,
        )
        with self.assertRaisesRegex(SystemExit, "tokenizer .* not found"):
            ovl.cmd_chat(a_missing_tok)

        a_missing_weights = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt="Hello",
            model="base", tokens=5, temperature=0.8, seed=0,
        )
        with self.assertRaisesRegex(SystemExit, "weights .* not found"):
            ovl.cmd_chat(a_missing_weights)

        bad_run = self.run / "bad_weights"
        bad_run.mkdir()
        torch.save(["not", "a", "dict"], bad_run / "conversation-model.pt")
        a_bad_pt = argparse.Namespace(
            run=str(bad_run), tokenizer=str(self.tok_path), prompt="Hello",
            model="conversation", tokens=5, temperature=0.8, seed=0,
        )
        with self.assertRaisesRegex(SystemExit, "not a state dict"):
            ovl.cmd_chat(a_bad_pt)

        recipe_path = bad_run / "recipe.json"
        recipe_path.write_text("{bad json", encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "not valid JSON"):
            ovl.cmd_chat(a_bad_pt)

        base_cfg = {"embed_dim": 16, "max_seq_len": 16, "num_layers": 1, "vocab_size": 64}
        for bad_model, pattern in (
            ({**base_cfg, "num_heads": 0}, "invalid num_heads"),
            ({**base_cfg, "num_heads": 3}, "divisible by num_heads"),
            ({**base_cfg, "embed_dim": 0, "num_heads": 2}, "invalid embed_dim"),
        ):
            recipe_path.write_text(json.dumps({"model": bad_model}), encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                ovl.cmd_chat(a_bad_pt)
            msg = str(cm.exception)
            self.assertIn(str(recipe_path), msg)
            self.assertRegex(msg, pattern)

    def test_context_exceeding_max_seq_len_exits_cleanly(self):
        small_run = self.run / "small_ctx"
        small_run.mkdir()
        small_cfg = {
            "attn_impl": "manual",
            "dropout": 0,
            "embed_dim": 16,
            "max_seq_len": 4,
            "num_heads": 2,
            "num_layers": 1,
            "vocab_size": 64,
        }
        torch.save(ovl.TinyGPT(**small_cfg).state_dict(), small_run / "base-model.pt")
        a = argparse.Namespace(
            run=str(small_run), tokenizer=str(self.tok_path), prompt="Hello",
            model="base", tokens=2, temperature=0.0, seed=0,
        )

        (small_run / "recipe.json").write_text(
            json.dumps({"context": 5, "model": small_cfg}), encoding="utf-8"
        )
        with self.assertRaisesRegex(SystemExit, "exceeds model max_seq_len"):
            ovl.cmd_chat(a)

        (small_run / "recipe.json").write_text(
            json.dumps({"context": 4, "model": small_cfg}), encoding="utf-8"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            ovl.cmd_chat(a)


if __name__ == "__main__":
    unittest.main()
