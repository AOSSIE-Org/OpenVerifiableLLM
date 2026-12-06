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


if __name__ == "__main__":
    unittest.main()
