"""`verify --weights` must reject a weights file whose tensors were reshaped (CPU only, tiny model).

model_digest hashes each tensor's name, dtype, element count and bytes, but not its shape, so a tensor
reshaped to the same element count has the same digest as the released one. Such a file is not the
released model (it does not even load into it). When entry 0 records this ovl.py's RECIPE, as the
release does, load_weights checks each of the model's tensors against the shape that RECIPE builds.
When it can't (entry 0 records no recipe, or another one), verify says so with a WARNING and
"shapes_checked": false in its report, instead of a PASS that looks like the shapes were checked (#549).
"""
import argparse
import hashlib
import importlib.util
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
from safetensors.torch import save_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
_spec = importlib.util.spec_from_file_location("ovl_simple_weights_shape", ROOT / "simple" / "ovl.py")
ovl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovl)

TINY = {"attn_impl": "manual", "dropout": 0, "embed_dim": 8, "max_seq_len": 8,
        "num_heads": 2, "num_layers": 1, "vocab_size": 16}
ATTN = "transformer.h.0.attn.c_attn.weight"


def link(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


class WeightsShapeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        patch = mock.patch.dict(ovl.RECIPE["model"], TINY)
        patch.start()
        self.addCleanup(patch.stop)
        torch.manual_seed(0)
        model = ovl.TinyGPT(**TINY)
        model.lm_head.weight = model.transformer["wte"].weight  # tied, as in training
        self.honest = {k: v.clone() for k, v in model.state_dict().items()}
        first = {"index": 0, "kind": "initial", "control": {}, "state": "0" * 64, "model": "0" * 64,
                 "previous": None, "time": 0, "recipe": ovl.recipe_digest()}
        final = {"index": 1, "kind": "final", "control": {}, "state": "1" * 64,
                 "model": ovl.model_digest(self.honest), "previous": link(first), "time": 0}
        (self.run / "chain.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(final) + "\n")

    def reshaped(self, name, shape):
        sd = dict(self.honest)
        sd[name] = sd[name].reshape(shape)  # same bytes in the same order, only the shape differs
        self.assertEqual(ovl.model_digest(sd), ovl.model_digest(self.honest))  # the gap this guards
        return sd

    def verify(self, weights):
        a = argparse.Namespace(run=str(self.run), data=None, segment=None, random=0, all=False,
                               weights=str(weights), anchor=None, no_anchor=True, no_timestamps=True)
        ovl.cmd_verify(a)
        return json.loads((self.run / "local-verifications.jsonl").read_text().splitlines()[-1])

    def test_honest_weights_still_match(self):
        torch.save(self.honest, self.run / "model.pt")
        report = self.verify(self.run / "model.pt")
        self.assertEqual(report["result"], "PASS")
        self.assertEqual(report["checks"], [{"weights": str(self.run / "model.pt"), "chain_entry": 1, "match": True,
                                             "shapes_checked": True}])

    def test_honest_safetensors_still_match(self):
        save_file(self.honest, str(self.run / "model.safetensors"))
        self.assertEqual(self.verify(self.run / "model.safetensors")["result"], "PASS")

    def test_reshaped_matrix_is_rejected(self):
        rows, cols = self.honest[ATTN].shape
        torch.save(self.reshaped(ATTN, (cols, rows)), self.run / "model.pt")
        with self.assertRaisesRegex(SystemExit, rf"{ATTN} has shape \({cols}, {rows}\), but the model's .* is \({rows}, {cols}\)"):
            self.verify(self.run / "model.pt")
        self.assertFalse((self.run / "local-verifications.jsonl").exists())  # no PASS was recorded

    def test_flattened_tensor_is_rejected(self):
        name = "transformer.wte.weight"
        torch.save(self.reshaped(name, (-1,)), self.run / "model.pt")
        with self.assertRaisesRegex(SystemExit, rf"{name} has shape \({self.honest[name].numel()},\)"):
            self.verify(self.run / "model.pt")

    def test_reshaped_safetensors_is_rejected(self):
        rows, cols = self.honest[ATTN].shape
        save_file(self.reshaped(ATTN, (cols, rows)), str(self.run / "model.safetensors"))
        with self.assertRaisesRegex(SystemExit, f"{ATTN} has shape"):
            self.verify(self.run / "model.safetensors")

    def test_a_run_with_another_recipe_is_left_to_the_digest(self):
        # Its shapes are not this RECIPE's, so only the digest applies, as before.
        chain = [json.loads(line) for line in (self.run / "chain.jsonl").read_text().splitlines()]
        smaller = {"w": torch.randn(3, 5)}
        torch.save(smaller, self.run / "small.pt")
        chain[0]["recipe"] = "f" * 64
        self.assertEqual(set(ovl.load_weights(self.run / "small.pt", chain)), {"w"})
        rows, cols = self.honest[ATTN].shape
        torch.save(self.reshaped(ATTN, (cols, rows)), self.run / "model.pt")
        self.assertIn(ATTN, ovl.load_weights(self.run / "model.pt", chain))  # not this RECIPE: digest only

    def test_names_outside_the_model_are_left_to_the_digest(self):
        # Shapes are only compared for the model's own tensors; other names already change the digest.
        sd = {"linear.weight": torch.randn(4, 4)}
        torch.save(sd, self.run / "other.pt")
        chain = [{"recipe": ovl.recipe_digest()}]  # entry 0 records this RECIPE, so the shape check runs
        self.assertEqual(set(ovl.load_weights(self.run / "other.pt", chain)), {"linear.weight"})

    def run_with_recipe(self, recipe):
        """Rewrite entry 0 (and the link to it) to record another recipe, or none when recipe is None."""
        first, final = [json.loads(line) for line in (self.run / "chain.jsonl").read_text().splitlines()]
        first.pop("recipe")
        if recipe is not None:
            first["recipe"] = recipe
        final["previous"] = link(first)
        (self.run / "chain.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(final) + "\n")

    def verify_skipped(self, weights, reason):
        # The verdict is still the digest's, but it says the shapes were not checked, on screen and in the report.
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            report = self.verify(weights)
        self.assertIn(f"WARNING: {weights}: tensor shapes not checked ({reason})", out.getvalue())
        self.assertFalse(report["checks"][0]["shapes_checked"])
        return report

    def test_missing_recipe_warns_that_shapes_were_not_checked(self):
        self.run_with_recipe(None)
        rows, cols = self.honest[ATTN].shape
        torch.save(self.reshaped(ATTN, (cols, rows)), self.run / "model.pt")
        report = self.verify_skipped(self.run / "model.pt", "entry 0 records no recipe")
        self.assertEqual(report["result"], "PASS")  # only the digest applies, as before, but now it is visible

    def test_different_recipe_warns_that_shapes_were_not_checked(self):
        self.run_with_recipe("f" * 64)
        torch.save(self.honest, self.run / "model.pt")
        report = self.verify_skipped(self.run / "model.pt",
                                     "entry 0 records a different recipe from this ovl.py's RECIPE")
        self.assertEqual(report["result"], "PASS")

    def test_checked_shapes_print_no_warning(self):
        torch.save(self.honest, self.run / "model.pt")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.verify(self.run / "model.pt")
        self.assertNotIn("shapes not checked", out.getvalue())


if __name__ == "__main__":
    unittest.main()
