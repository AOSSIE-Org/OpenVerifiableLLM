"""Regression tests for the ``<|bos|>`` prefix (guards #477, fixed in #478).

Every conversation training example began with ``<|bos|>`` (see ``data.py`` /
``loo_eval.doc_loss``: ``prev = BOS if start == 0``). #477 found that three
inference/eval/export paths dropped it and fed ``[<|user|>, ...]``, running the
released model off-distribution. #478 fixed all three but added no test, so a
future refactor can silently reintroduce the bug.

These tests assert the exact token-id prefix the model actually receives (not
the rendered text), so a missing *or* duplicated BOS is caught:

* ``ovl.cmd_chat``            -> ``[BOS, USER, ...]`` for the conversation model
* ``loo_eval.complete``       -> ``[BOS, USER, ...]`` for the chat path
* ``export_gguf`` / Modelfile -> exactly one ``<|bos|>`` before the first turn
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

import torch  # noqa: E402
from tokenizers import Tokenizer, models  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import ovl  # noqa: E402
import loo_eval  # noqa: E402

ovl.DEV = "cpu"

# Control token ids, from data.py: PAD, BOS, EOS, USER, ASSISTANT, OFFSET.
PAD, BOS, EOS, USER, ASSISTANT, OFFSET = 0, 1, 2, 3, 4, 5

TINY = {"attn_impl": "manual", "dropout": 0, "embed_dim": 16, "max_seq_len": 16,
        "num_heads": 2, "num_layers": 1, "vocab_size": 64}


def _record_forward(seen):
    """Spy that records the token ids of every batch fed to the model."""
    orig = ovl.TinyGPT.forward

    def spy(self_model, idx):
        seen.append(idx[0].tolist())
        return orig(self_model, idx)

    return mock.patch.object(ovl.TinyGPT, "forward", spy)


def _leading_bos(ids):
    """Number of BOS tokens at the very front of ``ids``."""
    count = 0
    for tok in ids:
        if tok != BOS:
            break
        count += 1
    return count


class ChatPrefixTests(unittest.TestCase):
    """ovl.cmd_chat must feed [BOS, USER, ...] for the conversation model."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        self.tok_path = self.run / "tokenizer.json"
        # #494 makes cmd_chat exit when a generated id has no tokenizer entry,
        # so give the tokenizer a vocabulary covering every text id the model
        # can emit: a generated model id ``nxt`` decodes tokenizer id
        # ``nxt - OFFSET`` and ``nxt < vocab_size``, so cover ids
        # ``0 .. vocab_size - OFFSET - 1``.
        vocab = {f"t{i}": i for i in range(TINY["vocab_size"] - OFFSET)}
        Tokenizer(models.BPE(vocab=vocab, merges=[])).save(str(self.tok_path))
        (self.run / "recipe.json").write_text(
            json.dumps({"context": 8, "model": TINY}), encoding="utf-8")
        # Seed the weights so generation is deterministic (greedy over fixed
        # weights) instead of a random id that could trip the #494 guard.
        for name in ("conversation-model.pt", "base-model.pt"):
            torch.manual_seed(0)
            torch.save(ovl.TinyGPT(**TINY).state_dict(), self.run / name)

    def tearDown(self):
        self.tmp.cleanup()

    def _first_input(self, model):
        a = argparse.Namespace(
            run=str(self.run), tokenizer=str(self.tok_path), prompt="hi there",
            model=model, tokens=1, temperature=0.0, seed=0)
        seen = []
        with _record_forward(seen), contextlib.redirect_stdout(io.StringIO()):
            ovl.cmd_chat(a)
        self.assertTrue(seen, "model.forward was never called")
        return seen[0]

    def test_conversation_prompt_starts_with_bos_then_user(self):
        self.assertEqual(self._first_input("conversation")[:2], [BOS, USER])

    def test_base_prompt_starts_with_exactly_one_bos(self):
        # exactly one leading BOS: catches a missing BOS and a doubled one.
        self.assertEqual(_leading_bos(self._first_input("base")), 1)


class LooEvalPrefixTests(unittest.TestCase):
    """loo_eval.complete must build the same [BOS, USER, ...] chat prefix."""

    def _first_input(self, chat):
        seen = []
        model = ovl.TinyGPT(**TINY)
        tok = Tokenizer(models.BPE())
        with _record_forward(seen):
            loo_eval.complete(model, tok, "hi there", chat, tokens=1)
        self.assertTrue(seen, "model.forward was never called")
        return seen[0]

    def test_chat_completion_starts_with_bos_then_user(self):
        self.assertEqual(self._first_input(chat=True)[:2], [BOS, USER])

    def test_non_chat_completion_starts_with_exactly_one_bos(self):
        self.assertEqual(_leading_bos(self._first_input(chat=False)), 1)


class ExportBosContractTests(unittest.TestCase):
    """The Ollama Modelfile must emit exactly one BOS.

    The GGUF chat template is checked on the exported artifact in
    ``ExportBosBehaviourTests`` rather than by reading the exporter source,
    which would couple the test to how ``CHAT_TEMPLATE`` is spelled.
    """

    def test_modelfile_template_starts_with_bos(self):
        text = (ROOT / "simple" / "Modelfile").read_text(encoding="utf-8")
        templates = [l for l in text.splitlines()
                     if l.strip().startswith("TEMPLATE")]
        self.assertTrue(templates, "Modelfile has no TEMPLATE line")
        for template in templates:
            self.assertIn('"""<|bos|>', template)
            self.assertEqual(template.count("<|bos|>"), 1)


class ExportBosBehaviourTests(unittest.TestCase):
    """Behavioural check on the written GGUF: one BOS, never two."""

    def setUp(self):
        try:
            import gguf  # noqa: F401
        except ImportError:
            self.skipTest("gguf not installed")
        import subprocess
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)
        cfg = {**TINY, "vocab_size": 5 + 4}
        torch.manual_seed(0)
        m = ovl.TinyGPT(**cfg)
        m.lm_head.weight = m.transformer["wte"].weight
        for name in ("conversation-model.pt", "base-model.pt"):
            torch.save(m.state_dict(), self.run / name)
        (self.run / "recipe.json").write_text(
            json.dumps({"model": cfg}), encoding="utf-8")
        tok = {"model": {"type": "BPE",
                         "vocab": {"a": 0, "b": 1, "ab": 2, "Ga": 3},
                         "merges": [["a", "b"]]}}
        self.tok_path = self.run / "tokenizer.json"
        self.tok_path.write_text(json.dumps(tok), encoding="utf-8")
        self.subprocess = subprocess

    def tearDown(self):
        self.tmp.cleanup()

    def _export(self, model):
        out = self.run / f"{model}.gguf"
        self.subprocess.run(
            [sys.executable, str(ROOT / "simple" / "export_gguf.py"),
             "--run", str(self.run), "--model", model,
             "--tokenizer", str(self.tok_path), "--out", str(out)], check=True)
        import gguf
        return gguf.GGUFReader(out)

    def _field_bool(self, reader, key):
        field = reader.fields[key]
        return bool(field.parts[field.data[0]][0])

    def _field_str(self, reader, key):
        field = reader.fields[key]
        return bytes(field.parts[field.data[-1]]).decode("utf-8")

    def _field_int(self, reader, key):
        field = reader.fields[key]
        return int(field.parts[field.data[-1]][0])

    def test_conversation_has_template_bos_and_no_auto_bos(self):
        r = self._export("conversation")
        # BOS comes from the chat template, so auto-prepend must be off,
        # otherwise every turn would carry two <|bos|> tokens.
        self.assertFalse(self._field_bool(r, "tokenizer.ggml.add_bos_token"))
        self.assertEqual(self._field_int(r, "tokenizer.ggml.bos_token_id"), BOS)
        # Inspect the template the exporter actually wrote, not the source
        # constant, and require exactly one leading BOS placeholder so a
        # doubled template (e.g. CHAT_TEMPLATE + CHAT_TEMPLATE) is rejected.
        self.assertIn("tokenizer.chat_template", r.fields)
        template = self._field_str(r, "tokenizer.chat_template")
        self.assertTrue(template.startswith("{{ bos_token }}"), template[:48])
        self.assertEqual(template.count("{{ bos_token }}"), 1)

    def test_base_auto_prepends_bos(self):
        r = self._export("base")
        self.assertTrue(self._field_bool(r, "tokenizer.ggml.add_bos_token"))
        self.assertEqual(self._field_int(r, "tokenizer.ggml.bos_token_id"), BOS)


if __name__ == "__main__":
    unittest.main()
