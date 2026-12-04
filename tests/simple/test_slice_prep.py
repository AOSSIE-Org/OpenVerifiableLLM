"""Unit tests for simple/slice_prep.py."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "simple"))
import slice_prep as sp  # noqa: E402


class TestSlicePrep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        self.data_dir = self.root / "data"
        self.run_dir = self.root / "run"
        self.out_dir = self.root / "slices"
        self.wiki_dir = self.data_dir / "wikipedia"
        self.wiki_dir.mkdir(parents=True)
        self.run_dir.mkdir(parents=True)
        self.out_dir.mkdir(parents=True)

        doc1 = json.dumps({"identity": ["hash", "1"], "tokens": 1000, "offset": 0, "target_start": 0, "targets": 1000}) + "\n"
        doc2 = json.dumps({"identity": ["hash", "2"], "tokens": 1500, "offset": 1000, "target_start": 1000, "targets": 1500}) + "\n"
        doc3 = json.dumps({"identity": ["hash", "3"], "tokens": 2000, "offset": 2500, "target_start": 2500, "targets": 2000}) + "\n"

        self.docs_file = self.wiki_dir / "documents.jsonl"
        self.docs_file.write_text(doc1 + doc2 + doc3, encoding="utf-8")
        self.doc1_len = len(doc1.encode("utf-8"))
        self.doc2_len = len(doc2.encode("utf-8"))
        self.doc3_len = len(doc3.encode("utf-8"))

        total_tokens = 4500
        tokens_bytes = b"".join((i % 256).to_bytes(2, "little") for i in range(total_tokens))
        self.tokens_file = self.wiki_dir / "tokens.u16"
        self.tokens_file.write_bytes(tokens_bytes)

        mask_bytes = b"\x01" * total_tokens
        self.mask_file = self.wiki_dir / "mask.u8"
        self.mask_file.write_bytes(mask_bytes)

        stream_manifest = {"tokens": total_tokens, "targets": total_tokens}
        self.stream_file = self.wiki_dir / "stream.json"
        self.stream_bytes = json.dumps(stream_manifest).encode()
        self.stream_file.write_bytes(self.stream_bytes)
        self.stream_hash = hashlib.sha256(self.stream_bytes).hexdigest()

        self.chain = [
            {
                "index": 0,
                "kind": "initial",
                "control": {
                    "phase": "wikipedia",
                    "epoch": 0,
                    "global_step": 0,
                    "phase_step": 0,
                    "cursor": 0,
                    "pos": [0, 0],
                    "batches": "batch_hash_0",
                },
                "data": {"wikipedia": self.stream_hash},
                "state": "state_hash_0",
                "previous": None,
            },
            {
                "index": 1,
                "kind": "progress",
                "control": {
                    "phase": "wikipedia",
                    "epoch": 0,
                    "global_step": 100,
                    "phase_step": 100,
                    "cursor": 1000,
                    "pos": [self.doc1_len, 0],
                    "batches": "batch_hash_1",
                },
                "state": "state_hash_1",
                "previous": None,
            },
            {
                "index": 2,
                "kind": "progress",
                "control": {
                    "phase": "wikipedia",
                    "epoch": 0,
                    "global_step": 200,
                    "phase_step": 200,
                    "cursor": 2500,
                    "pos": [self.doc1_len + self.doc2_len, 0],
                    "batches": "batch_hash_2",
                },
                "state": "state_hash_2",
                "previous": None,
            },
        ]

        for i in range(1, len(self.chain)):
            prev_bytes = json.dumps(self.chain[i - 1], sort_keys=True).encode()
            self.chain[i]["previous"] = hashlib.sha256(prev_bytes).hexdigest()

        chain_file = self.run_dir / "chain.jsonl"
        chain_file.write_text("".join(json.dumps(e) + "\n" for e in self.chain), encoding="utf-8")

        head_sha = hashlib.sha256(json.dumps(self.chain[-1], sort_keys=True).encode()).hexdigest()
        anchor = {"chain_entries": len(self.chain), "chain_head_sha256": head_sha}
        (self.run_dir / "anchor.json").write_text(json.dumps(anchor), encoding="utf-8")
        (self.run_dir / "anchor.digicert.tsr").write_bytes(b"digicert-tsr-stub")
        (self.run_dir / "anchor.freetsa.tsr").write_bytes(b"freetsa-tsr-stub")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_resolve_data_paths(self):
        paths1 = sp.resolve_data_paths(self.data_dir)
        self.assertTrue(paths1["tokens"].is_file())
        self.assertTrue(paths1["documents"].is_file())

        paths2 = sp.resolve_data_paths(self.wiki_dir)
        self.assertTrue(paths2["tokens"].is_file())

    def test_extract_segment_slice_success(self):
        paths = sp.resolve_data_paths(self.data_dir)
        manifest = sp.extract_segment_slice(paths, self.chain, 0, self.out_dir)

        self.assertEqual(manifest["segment"], [0, 1])
        self.assertEqual(manifest["token_range"], [0, 1000])
        self.assertEqual(manifest["token_count"], 1000)
        self.assertEqual(manifest["doc_byte_range"], [0, self.doc1_len])

        doc_slice = self.out_dir / "segment-0-1-documents.jsonl"
        tok_slice = self.out_dir / "segment-0-1-tokens.u16"
        mask_slice = self.out_dir / "segment-0-1-mask.u8"
        manifest_file = self.out_dir / "segment-0-1-manifest.json"

        self.assertTrue(doc_slice.is_file())
        self.assertTrue(tok_slice.is_file())
        self.assertTrue(mask_slice.is_file())
        self.assertTrue(manifest_file.is_file())

        self.assertEqual(doc_slice.stat().st_size, self.doc1_len)
        self.assertEqual(tok_slice.stat().st_size, 2000)
        self.assertEqual(mask_slice.stat().st_size, 1000)

        expected_tokens = b"".join((i % 256).to_bytes(2, "little") for i in range(1000))
        self.assertEqual(tok_slice.read_bytes(), expected_tokens)

    def test_verify_slice_manifest_success(self):
        paths = sp.resolve_data_paths(self.data_dir)
        manifest = sp.extract_segment_slice(paths, self.chain, 0, self.out_dir)
        ok, msg = sp.verify_slice_manifest(manifest, self.out_dir, self.chain)
        self.assertTrue(ok)
        self.assertIn("verified", msg)

    def test_verify_slice_manifest_detects_token_tampering(self):
        paths = sp.resolve_data_paths(self.data_dir)
        manifest = sp.extract_segment_slice(paths, self.chain, 0, self.out_dir)
        tok_slice = self.out_dir / "segment-0-1-tokens.u16"
        data = bytearray(tok_slice.read_bytes())
        data[0] ^= 0xFF
        tok_slice.write_bytes(data)

        ok, msg = sp.verify_slice_manifest(manifest, self.out_dir, self.chain)
        self.assertFalse(ok)
        self.assertIn("differs from expected", msg)

    def test_verify_slice_manifest_detects_state_mismatch(self):
        paths = sp.resolve_data_paths(self.data_dir)
        manifest = sp.extract_segment_slice(paths, self.chain, 0, self.out_dir)
        manifest["chain_commitments"]["start_state"] = "wrong_state"

        ok, msg = sp.verify_slice_manifest(manifest, self.out_dir, self.chain)
        self.assertFalse(ok)
        self.assertIn("start state differs", msg)

    def test_extract_segment_slice_fails_out_of_bounds(self):
        paths = sp.resolve_data_paths(self.data_dir)
        with self.assertRaises(SystemExit):
            sp.extract_segment_slice(paths, self.chain, 2, self.out_dir)

    def test_cli_extract_and_verify(self):
        manifest_path = self.out_dir / "segment-1-2-manifest.json"
        cmd_extract = [
            sys.executable,
            str(ROOT / "simple" / "slice_prep.py"),
            "--data",
            str(self.data_dir),
            "--run",
            str(self.run_dir),
            "--segment",
            "1",
            "--out",
            str(self.out_dir),
        ]
        subprocess.run(cmd_extract, capture_output=True, text=True, check=True)
        self.assertTrue(manifest_path.is_file())
        self.assertTrue((self.out_dir / "segment-1-2-documents.jsonl").is_file())
        self.assertTrue((self.out_dir / "segment-1-2-tokens.u16").is_file())
        self.assertTrue((self.out_dir / "segment-1-2-mask.u8").is_file())
        self.assertTrue((self.out_dir / "chain.jsonl").is_file())
        stream_copy = self.out_dir / "source" / "wikipedia-stream.json"
        self.assertTrue(stream_copy.is_file())
        self.assertEqual(hashlib.sha256(stream_copy.read_bytes()).hexdigest(), self.stream_hash)
        self.assertTrue((self.out_dir / "release" / "simple-run" / "anchor.json").is_file())
        self.assertTrue((self.out_dir / "release" / "simple-run" / "anchor.digicert.tsr").is_file())
        self.assertTrue((self.out_dir / "release" / "simple-run" / "anchor.freetsa.tsr").is_file())

        cmd_verify = [
            sys.executable,
            str(ROOT / "simple" / "slice_prep.py"),
            "--run",
            str(self.run_dir),
            "--verify",
            str(manifest_path),
        ]
        res = subprocess.run(cmd_verify, capture_output=True, text=True, check=True)
        self.assertIn("slice PASS: segment 1->2 slice verified", res.stdout)


if __name__ == "__main__":
    unittest.main()
