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
        Tokenizer(models.BPE(
            vocab={c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456")},
            merges=[],
        )).save(str(self.tok_path))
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
        controlled_logits = torch.full((1, 10, vocab_size), -1e9)
        controlled_logits[0, -1, ovl.OFFSET:ovl.OFFSET + 10] = 0.0
        target_token = 12
        controlled_logits[0, -1, target_token] = 99.0

        with mock.patch("torch.multinomial", side_effect=AssertionError("torch.multinomial must not be called when temperature=0")):
            with mock.patch.object(ovl.TinyGPT, "forward", return_value=controlled_logits):
                with mock.patch.object(Tokenizer, "decode", return_value="out") as mock_decode:
                    ovl.cmd_chat(a)
                    self.assertEqual(mock_decode.call_args[0][0], [target_token - ovl.OFFSET])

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
            ({**base_cfg, "num_heads": 2, "vocab_size": -1}, "invalid vocab_size"),
            ({**base_cfg, "num_heads": 2, "vocab_size": 0}, "invalid vocab_size"),
            ({**base_cfg, "num_heads": 2, "vocab_size": 4}, "invalid vocab_size"),
            ({**base_cfg, "num_heads": 2, "vocab_size": True}, "invalid vocab_size"),
            ({**base_cfg, "num_heads": 2, "vocab_size": "64"}, "invalid vocab_size"),
            ({k: v for k, v in base_cfg.items() if k != "vocab_size"} | {"num_heads": 2}, "invalid vocab_size"),
            ({**base_cfg, "num_heads": 2, "num_layers": 0}, "invalid num_layers"),
            ({**base_cfg, "num_heads": 2, "num_layers": True}, "invalid num_layers"),
            ({**base_cfg, "num_heads": 2, "num_layers": "1"}, "invalid num_layers"),
            ({**base_cfg, "num_heads": 2, "dropout": 1.0}, "invalid dropout"),
            ({**base_cfg, "num_heads": 2, "dropout": True}, "invalid dropout"),
            ({**base_cfg, "num_heads": 2, "dropout": "0.1"}, "invalid dropout"),
            ({**base_cfg, "num_heads": 2, "dropout": 10**400}, "invalid dropout"),
        ):
            recipe_path.write_text(json.dumps({"model": bad_model}), encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                ovl.cmd_chat(a_bad_pt)
            msg = str(cm.exception)
            self.assertIn(str(recipe_path), msg)
            self.assertNotIn("tokenizer", msg)
            self.assertRegex(msg, pattern)

        recipe_path.write_text(json.dumps({"model": {**base_cfg, "num_heads": 2}}), encoding="utf-8")
        with mock.patch.object(ovl.TinyGPT, "to", side_effect=RuntimeError("CUDA out of memory")):
            with self.assertRaises(SystemExit) as cm:
                ovl.cmd_chat(a_bad_pt)
            msg = str(cm.exception)
            self.assertIn("could not initialize model on", msg)
            self.assertNotIn("invalid model configuration", msg)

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

    def test_interactive_chat_handles_multiple_turns_and_exit(self):
        a = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt=None,
            interactive=True, model="conversation", tokens=1, temperature=0.0, seed=0,
        )
        vocab_size = ovl.RECIPE["model"]["vocab_size"]
        controlled_logits = torch.full((1, 10, vocab_size), -1e9)
        controlled_logits[0, -1, ovl.OFFSET:ovl.OFFSET + 10] = 0.0
        controlled_logits[0, -1, 12] = 99.0

        def fake_encode(text, add_special_tokens=False):
            return argparse.Namespace(ids=[10] if text == "Hello" else [20])

        with mock.patch("builtins.input", side_effect=["   ", "Hello", "World", "/exit"]), \
             mock.patch.object(Tokenizer, "encode", side_effect=fake_encode), \
             mock.patch.object(ovl.TinyGPT, "forward", return_value=controlled_logits) as mock_fwd, \
             mock.patch.object(Tokenizer, "decode", side_effect=["first", "second"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ovl.cmd_chat(a)
        self.assertEqual(mock_fwd.call_count, 2)
        self.assertEqual(
            [c.args[0].tolist() for c in mock_fwd.call_args_list],
            [
                [[ovl.BOS, ovl.USER, 10 + ovl.OFFSET, ovl.EOS, ovl.ASSISTANT]],
                [[ovl.BOS, ovl.USER, 20 + ovl.OFFSET, ovl.EOS, ovl.ASSISTANT]],
            ],
        )
        self.assertEqual(buf.getvalue().splitlines(), ["first", "second"])

        with mock.patch("builtins.input", side_effect=["   ", "Hello", "", "World", EOFError()]), \
             mock.patch.object(ovl, "TinyGPT", wraps=ovl.TinyGPT) as mock_model, \
             mock.patch.object(ovl.TinyGPT, "forward", return_value=controlled_logits), \
             mock.patch.object(Tokenizer, "decode", side_effect=["first", "second"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ovl.cmd_chat(a)
        self.assertEqual(mock_model.call_count, 1)
        self.assertEqual(buf.getvalue().splitlines(), ["first", "second", ""])

    def test_interactive_chat_reuses_generator_across_turns(self):
        a = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt=None,
            interactive=True, model="conversation", tokens=1, temperature=0.8, seed=42,
        )
        vocab_size = ovl.RECIPE["model"]["vocab_size"]
        controlled_logits = torch.full((1, 10, vocab_size), -1e9)
        controlled_logits[0, -1, ovl.OFFSET:ovl.OFFSET + 10] = 0.0

        with mock.patch("builtins.input", side_effect=["Hello", "World", "/exit"]), \
             mock.patch.object(ovl.TinyGPT, "forward", return_value=controlled_logits), \
             mock.patch("torch.multinomial", wraps=torch.multinomial) as mock_multinomial, \
             mock.patch.object(Tokenizer, "decode", side_effect=["first", "second"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ovl.cmd_chat(a)
        self.assertEqual(mock_multinomial.call_count, 2)
        g0 = mock_multinomial.call_args_list[0].kwargs["generator"]
        g1 = mock_multinomial.call_args_list[1].kwargs["generator"]
        self.assertIs(g0, g1)
        expected = torch.Generator(device="cpu").manual_seed(42)
        torch.multinomial(torch.softmax(controlled_logits[0, -1] / 0.8, -1), 1, generator=expected)
        torch.multinomial(torch.softmax(controlled_logits[0, -1] / 0.8, -1), 1, generator=expected)
        self.assertTrue(torch.equal(g1.get_state(), expected.get_state()))

    def test_missing_prompt_requires_interactive_flag(self):
        a = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt=None,
            model="conversation", tokens=1, temperature=0.0, seed=0,
        )
        with self.assertRaisesRegex(SystemExit, "prompt is required unless --interactive is set"):
            ovl.cmd_chat(a)


class ChatTokenCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.tok_path = self.run / "tokenizer.json"
        self.cfg = dict(vocab_size=7, embed_dim=8, num_heads=2, num_layers=1,
                        max_seq_len=8, dropout=0, attn_impl="manual")
        (self.run / "recipe.json").write_text(
            json.dumps({"model": self.cfg, "context": 8}), encoding="utf-8")
        self.tok = Tokenizer(models.BPE(vocab={"a": 0, "b": 1}, merges=[]))
        self.args = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt="a",
            model="base", tokens=3, temperature=0.0, seed=0,
        )
        self.save_model(ovl.OFFSET + 1)

    def save_model(self, selected):
        model = ovl.TinyGPT(**self.cfg)
        # A real transformer with constant final activations and one winning
        # tied embedding row. No mocked logits or tokenizer decoding.
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.transformer["ln_f"].bias[:2] = torch.tensor([1., -1.])
            model.transformer["wte"].weight[selected, :2] = torch.tensor([1., -1.])
        model.lm_head.weight = model.transformer["wte"].weight
        torch.save(model.state_dict(), self.run / "base-model.pt")

    def chat(self):
        self.tok.save(str(self.tok_path))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ovl.cmd_chat(self.args)
        return output.getvalue()

    def test_missing_generated_token_exits(self):
        self.tok = Tokenizer(models.BPE(vocab={"a": 0}, merges=[]))
        with self.assertRaisesRegex(SystemExit, r"generated model token ID 6.*tokenizer ID 1"):
            self.chat()

    def test_interactive_second_turn_rejects_unknown_generated_token(self):
        Tokenizer(models.BPE(vocab={"a": 0}, merges=[])).save(str(self.tok_path))
        model = ovl.TinyGPT(**self.cfg)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.transformer["ln_f"].weight[2] = 10.0
            model.transformer["ln_f"].bias[0] = 1.0
            model.transformer["wpe"].weight[2, 2] = 10.0
            model.transformer["wpe"].weight[2, 3] = -10.0
            model.transformer["wte"].weight[ovl.OFFSET, 0] = 1.0
            model.transformer["wte"].weight[ovl.OFFSET + 1, 2] = 1.0
        model.lm_head.weight = model.transformer["wte"].weight
        torch.save(model.state_dict(), self.run / "base-model.pt")
        a = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt=None,
            interactive=True, model="base", tokens=1, temperature=0.0, seed=0,
        )
        buf = io.StringIO()
        with mock.patch("builtins.input", side_effect=["a", "a a", "/exit"]), \
             contextlib.redirect_stdout(buf):
            with self.assertRaisesRegex(SystemExit, r"generated model token ID 6.*tokenizer ID 1"):
                ovl.cmd_chat(a)
        self.assertEqual(buf.getvalue().splitlines(), ["a"])

    def test_out_of_range_encoded_input_exits(self):
        self.tok = Tokenizer(models.BPE(vocab={"a": 0, "b": 1, "c": 2}, merges=[]))
        self.args.prompt = "c"
        with self.assertRaisesRegex(SystemExit, r"input model token ID 7.*embedding vocabulary.*7"):
            self.chat()

    def test_out_of_range_added_token_exits(self):
        self.tok.add_tokens(["extra"])
        self.args.prompt = "extra"
        self.assertEqual(self.tok.encode("extra").ids, [2])
        with self.assertRaisesRegex(SystemExit, r"input model token ID 7.*embedding vocabulary.*7"):
            self.chat()

    def test_matched_inference(self):
        self.assertEqual(self.chat(), "b b b\n")

    def test_unused_embedding_entries_are_allowed(self):
        self.tok = Tokenizer(models.BPE(vocab={"a": 0}, merges=[]))
        self.save_model(ovl.OFFSET)
        self.assertEqual(self.chat(), "a a a\n")

    def test_eos_stops_after_one_forward(self):
        self.save_model(ovl.EOS)
        calls = []
        original = ovl.TinyGPT.forward

        def forward(model, idx):
            calls.append(idx.tolist())
            return original(model, idx)

        with mock.patch.object(ovl.TinyGPT, "forward", forward):
            self.assertEqual(self.chat(), "\n")
        self.assertEqual(len(calls), 1)

    def test_other_controls_remain_hidden_and_do_not_stop_generation(self):
        calls = []
        original = ovl.TinyGPT.forward

        def forward(model, idx):
            calls.append(idx.tolist())
            return original(model, idx)

        for token in (ovl.PAD, ovl.BOS, ovl.USER, ovl.ASSISTANT):
            with self.subTest(token=token):
                self.save_model(token)
                calls.clear()
                with mock.patch.object(ovl.TinyGPT, "forward", forward):
                    self.assertEqual(self.chat(), "\n")
                self.assertEqual(len(calls), self.args.tokens)
                self.assertEqual(calls[-1][0][-1], token)

    def test_tokenizer_special_entry_keeps_existing_decode_behavior(self):
        self.tok.add_special_tokens(["b"])
        self.assertEqual(self.chat(), "\n")


if __name__ == "__main__":
    unittest.main()
