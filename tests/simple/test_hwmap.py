"""Unit tests for simple/hwmap.py."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("OVL_DEVICE", "cpu")
os.environ.setdefault("OVL_TIMESTAMP", "0")
os.environ.setdefault("OVL_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import hwmap  # noqa: E402
import ovl  # noqa: E402

TINY_RECIPE = {
    "batch_size": 2,
    "boundary_every": 2,
    "context": 4,
    "init": "normal-0.02-tied-v1",
    "seed": 1234,
    "weight_decay": "0.01",
    "conversation_epochs": 1,
    "schedule": {
        "peak": "0.0006",
        "floor": "0.00006",
        "warmup": 2,
        "wikipedia_updates": 4,
        "conversation": "0.0001",
    },
    "model": {
        "attn_impl": "manual",
        "dropout": 0,
        "embed_dim": 8,
        "max_seq_len": 4,
        "num_heads": 2,
        "num_layers": 1,
        "vocab_size": 16,
    },
}


def _make_synthetic_prep(prep_dir):
    for phase, n_tokens in (("wikipedia", 16), ("conversation", 8)):
        phase_dir = prep_dir / phase
        phase_dir.mkdir(parents=True, exist_ok=True)
        tokens = np.full(n_tokens, 6, dtype="<u2")
        mask = np.ones(n_tokens, dtype=np.uint8)
        tokens.tofile(phase_dir / "tokens.u16")
        mask.tofile(phase_dir / "mask.u8")
        doc = {
            "identity": [phase, 0],
            "tokens": n_tokens,
            "offset": 0,
            "target_start": 0,
            "targets": n_tokens,
        }
        (phase_dir / "documents.jsonl").write_text(
            json.dumps(doc) + "\n", encoding="utf-8"
        )
        (phase_dir / "stream.json").write_text(
            json.dumps({"targets": n_tokens}), encoding="utf-8"
        )


def _link_chain(chain):
    for i in range(1, len(chain)):
        prev_bytes = json.dumps(chain[i - 1], sort_keys=True).encode()
        chain[i]["previous"] = hashlib.sha256(prev_bytes).hexdigest()


class TestHwmap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        self.prep_dir = self.root / "prep"
        self.run_dir = self.root / "run"
        _make_synthetic_prep(self.prep_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _train_tiny_run(self):
        with mock.patch.object(ovl, "RECIPE", TINY_RECIPE), \
                mock.patch.object(ovl, "DEV", "cpu"), \
                mock.patch.object(ovl, "TIMESTAMP", False), \
                mock.patch.object(ovl, "stages", return_value=[("wikipedia", 0), ("conversation", 0)]):
            with contextlib.redirect_stdout(io.StringIO()):
                ovl.cmd_train(argparse.Namespace(data=str(self.prep_dir), out=str(self.run_dir)))

    def test_resolve_device_cpu_and_invalid(self):
        self.assertEqual(hwmap.resolve_device("cpu"), "cpu")
        with mock.patch.dict(os.environ, {"OVL_DEVICE": "cpu"}):
            self.assertEqual(hwmap.resolve_device("auto"), "cpu")
        with self.assertRaises(SystemExit):
            hwmap.resolve_device("tpu")

    def test_hardware_info_cpu(self):
        info = hwmap.hardware_info("cpu")
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["driver"], "none")
        self.assertTrue(info["software"].startswith("torch "))
        self.assertTrue(info["hardware"].endswith("CPU"))

    def test_probe_segment_match_and_out_jsonl(self):
        self._train_tiny_run()
        out_jsonl = self.root / "hardware-map.jsonl"

        with mock.patch.object(ovl, "RECIPE", TINY_RECIPE), \
                mock.patch.object(ovl, "stages", return_value=[("wikipedia", 0), ("conversation", 0)]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                hwmap.main(
                    [
                        "--data",
                        str(self.prep_dir),
                        "--run",
                        str(self.run_dir),
                        "--segment",
                        "0",
                        "--device",
                        "cpu",
                        "--note",
                        "unit test probe",
                        "--out",
                        str(out_jsonl),
                        "--json",
                    ]
                )

        record = json.loads(buf.getvalue().strip())
        self.assertEqual(record["segment"], 0)
        self.assertEqual(record["result"], "MATCH")
        self.assertEqual(record["note"], "unit test probe")
        self.assertEqual(record["expected_state"], record["actual_state"])
        self.assertEqual(record["expected_model"], record["actual_model"])
        self.assertTrue(out_jsonl.is_file())

        rows = hwmap.validate_hardware_map(out_jsonl)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["result"], "MATCH")

    def test_probe_mismatch_with_weight_diff_and_strict_mode(self):
        self._train_tiny_run()
        chain_path = self.run_dir / "chain.jsonl"
        chain = [
            json.loads(line)
            for line in chain_path.read_text(encoding="utf-8").splitlines()
        ]
        chain[1]["state"] = "0" * 64
        _link_chain(chain)
        chain_path.write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in chain),
            encoding="utf-8",
        )

        end_ckpt = self.run_dir / "ckpt-00001.pt"
        ck = torch.load(end_ckpt, map_location="cpu", weights_only=True)
        for k in ck["model"]:
            ck["model"][k] = ck["model"][k] + 0.01
            break
        torch.save(ck, end_ckpt)

        with mock.patch.object(ovl, "RECIPE", TINY_RECIPE), \
                mock.patch.object(ovl, "stages", return_value=[("wikipedia", 0), ("conversation", 0)]):
            rec = hwmap.run_probe(
                self.prep_dir, self.run_dir, segment=0, device="cpu"
            )
            self.assertEqual(rec["result"], "MISMATCH")
            self.assertIn("weight_diff", rec)
            self.assertGreater(rec["weight_diff"]["max_abs_diff"], 0.0)

            with self.assertRaises(SystemExit) as cm:
                with contextlib.redirect_stdout(io.StringIO()):
                    hwmap.main(
                        [
                            "--data",
                            str(self.prep_dir),
                            "--run",
                            str(self.run_dir),
                            "--segment",
                            "0",
                            "--device",
                            "cpu",
                            "--strict",
                        ]
                    )
            self.assertEqual(cm.exception.code, 1)

    def test_validate_hardware_map_accepts_all_and_rejects_invalid(self):
        good_file = self.root / "good.jsonl"
        rows = [
            {
                "segment": 32,
                "result": "MATCH",
                "hardware": "NVIDIA GeForce RTX 5090",
                "driver": "595.91.07",
                "software": "torch 2.8.0+cu128",
                "note": "control",
            },
            {
                "segment": "all 37",
                "result": "MISMATCH",
                "hardware": "x86_64 CPU",
                "driver": "none",
                "software": "torch 2.14.0+cpu",
            },
        ]
        good_file.write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        parsed = hwmap.validate_hardware_map(good_file)
        self.assertEqual(len(parsed), 2)

        bad_cases = [
            "",
            "{invalid json\n",
            json.dumps({"segment": True, "result": "MATCH", "hardware": "x", "driver": "none", "software": "t"}) + "\n",
            json.dumps({"segment": 0, "result": "PASS", "hardware": "x", "driver": "none", "software": "t"}) + "\n",
            json.dumps({"segment": 0, "result": "MATCH", "hardware": "", "driver": "none", "software": "t"}) + "\n",
        ]
        for idx, content in enumerate(bad_cases):
            bad_file = self.root / f"bad-{idx}.jsonl"
            bad_file.write_text(content, encoding="utf-8")
            with self.assertRaises(SystemExit):
                hwmap.validate_hardware_map(bad_file)

    def test_cli_check_subprocess(self):
        map_file = self.root / "map.jsonl"
        map_file.write_text(
            json.dumps(
                {
                    "segment": 0,
                    "result": "MATCH",
                    "hardware": "x86_64 CPU",
                    "driver": "none",
                    "software": "torch 2.14.0+cpu",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [sys.executable, str(ROOT / "simple" / "hwmap.py"), "--check", str(map_file)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("hardware-map PASS: 1 probe entry(ies) validated", res.stdout)

    def test_probe_and_verify_segment_agree_on_tiny_fork(self):
        fork_prep = self.root / "fork_prep"
        wiki_dir = fork_prep / "wikipedia"
        conv_dir = fork_prep / "conversation"
        wiki_dir.mkdir(parents=True)
        conv_dir.mkdir(parents=True)

        wiki_tokens = np.full(16, 6, dtype="<u2")
        wiki_mask = np.ones(16, dtype=np.uint8)
        wiki_tokens.tofile(wiki_dir / "tokens.u16")
        wiki_mask.tofile(wiki_dir / "mask.u8")
        wiki_docs = [
            {"identity": ["wikipedia", "10"], "tokens": 8, "offset": 0, "target_start": 0, "targets": 8},
            {"identity": ["wikipedia", "20"], "tokens": 8, "offset": 8, "target_start": 8, "targets": 8},
        ]
        (wiki_dir / "documents.jsonl").write_text(
            "".join(json.dumps(d) + "\n" for d in wiki_docs), encoding="utf-8"
        )
        (wiki_dir / "stream.json").write_text(json.dumps({"targets": 16}), encoding="utf-8")

        conv_tokens = np.full(8, 6, dtype="<u2")
        conv_mask = np.ones(8, dtype=np.uint8)
        conv_tokens.tofile(conv_dir / "tokens.u16")
        conv_mask.tofile(conv_dir / "mask.u8")
        (conv_dir / "documents.jsonl").write_text(
            json.dumps({"identity": ["conversation", "1"], "tokens": 8, "offset": 0, "target_start": 0, "targets": 8})
            + "\n",
            encoding="utf-8",
        )
        (conv_dir / "stream.json").write_text(json.dumps({"targets": 8}), encoding="utf-8")

        fork_recipe = {**TINY_RECIPE, "boundary_every": 1}
        orig_dir = self.root / "orig_run"
        fork_dir = self.root / "fork_run"

        with mock.patch.object(ovl, "RECIPE", fork_recipe), \
                mock.patch.object(ovl, "DEV", "cpu"), \
                mock.patch.object(ovl, "TIMESTAMP", False), \
                mock.patch.object(ovl, "stages", return_value=[("wikipedia", 0), ("conversation", 0)]):
            with contextlib.redirect_stdout(io.StringIO()):
                ovl.cmd_train(argparse.Namespace(data=str(fork_prep), out=str(orig_dir)))
                ovl.cmd_fork(
                    argparse.Namespace(
                        run=str(orig_dir),
                        data=str(fork_prep),
                        out=str(fork_dir),
                        at=1,
                        exclude_page=["20"],
                    )
                )
                ovl.cmd_train(argparse.Namespace(data=str(fork_prep), out=str(fork_dir)))

            chain = ovl.read_chain(fork_dir)
            fork_idx = next(e["index"] for e in chain if e["kind"] == "fork")
            for k in range(fork_idx - 1, len(chain) - 1):
                with contextlib.redirect_stdout(io.StringIO()):
                    verified = ovl.verify_segment(str(fork_prep), str(fork_dir), chain, k)
                probe = hwmap.run_probe(fork_prep, fork_dir, segment=k, device="cpu")
                self.assertTrue(verified, f"verify_segment failed on fork segment {k}")
                self.assertEqual(probe["result"], "MATCH", f"run_probe failed on fork segment {k}")

            bad_chain = [dict(e) for e in chain]
            bad_chain[fork_idx] = {
                **bad_chain[fork_idx],
                "control": {**bad_chain[fork_idx]["control"], "exclude": {"wikipedia": [[0, 8]]}},
            }
            _link_chain(bad_chain)
            (fork_dir / "chain.jsonl").write_text(
                "".join(json.dumps(e, sort_keys=True) + "\n" for e in bad_chain),
                encoding="utf-8",
            )
            bad_ckpt = torch.load(fork_dir / f"ckpt-{fork_idx:05d}.pt", map_location="cpu", weights_only=True)
            bad_ckpt["control"] = bad_chain[fork_idx]["control"]
            torch.save(bad_ckpt, fork_dir / f"ckpt-{fork_idx:05d}.pt")

            with contextlib.redirect_stdout(io.StringIO()):
                verified_bad = ovl.verify_segment(str(fork_prep), str(fork_dir), bad_chain, fork_idx - 1)
            probe_bad = hwmap.run_probe(fork_prep, fork_dir, segment=fork_idx - 1, device="cpu")
            self.assertFalse(verified_bad)
            self.assertEqual(probe_bad["result"], "MISMATCH")


if __name__ == "__main__":
    unittest.main()
