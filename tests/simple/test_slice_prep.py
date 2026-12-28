"""Unit and #375 interoperability tests for simple/slice_prep.py."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("OVL_DEVICE", "cpu")
os.environ.setdefault("OVL_TIMESTAMP", "0")
os.environ.setdefault("OVL_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
SEGMENT_SLICE = ROOT / "simple" / "segment_slice.py"
sys.path.insert(0, str(ROOT / "simple"))
import ovl  # noqa: E402
import slice_prep as sp  # noqa: E402

DOCUMENT_COUNT = 33
DOC_TOKENS = 512
CONTEXT, BATCH_SIZE = 512, 32


def _make_batch_inputs(windows, tok, mask):
    cols = np.arange(CONTEXT, dtype=np.int64)
    a, n, base, prev = (np.array(c, dtype=np.int64) for c in zip(*windows, strict=True))
    inside = cols < n[:, None]
    idx = np.where(inside, a[:, None] + cols, a[:, None])
    y = np.where(inside, tok[idx].astype(np.int64), ovl.PAD)
    x = np.empty_like(y)
    x[:, 0] = prev
    x[:, 1:] = y[:, :-1]
    x = np.where(inside, x, ovl.PAD)
    return np.ascontiguousarray(x)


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

        self.docs_rows = []
        offset = 0
        for i in range(DOCUMENT_COUNT):
            line = json.dumps(
                {
                    "identity": ["hash", str(i + 1)],
                    "tokens": DOC_TOKENS,
                    "offset": offset,
                    "target_start": offset,
                    "targets": DOC_TOKENS,
                },
                separators=(",", ":"),
            ) + "\n"
            self.docs_rows.append(line)
            offset += DOC_TOKENS

        self.docs_file = self.wiki_dir / "documents.jsonl"
        self.docs_file.write_text("".join(self.docs_rows), encoding="utf-8", newline="\n")
        self.doc_byte_offsets = []
        pos = 0
        for row in self.docs_rows:
            self.doc_byte_offsets.append(pos)
            pos += len(row.encode("utf-8"))
        self.total_doc_bytes = pos

        total_tokens = DOCUMENT_COUNT * DOC_TOKENS
        tokens_arr = np.tile(
            np.append(np.full(DOC_TOKENS - 1, 11, dtype="<u2"), np.array([ovl.EOS], dtype="<u2")),
            DOCUMENT_COUNT,
        )
        self.tokens_file = self.wiki_dir / "tokens.u16"
        tokens_arr.tofile(self.tokens_file)

        mask_arr = np.ones(total_tokens, dtype=np.uint8)
        self.mask_file = self.wiki_dir / "mask.u8"
        mask_arr.tofile(self.mask_file)

        doc_sha = hashlib.sha256(self.docs_file.read_bytes()).hexdigest()
        stream_manifest = {
            "files": [{"path": "documents.jsonl", "bytes": self.total_doc_bytes, "sha256": doc_sha}],
            "tokens": total_tokens,
            "targets": total_tokens,
        }
        self.stream_file = self.wiki_dir / "stream.json"
        self.stream_bytes = json.dumps(stream_manifest).encode("utf-8")
        self.stream_file.write_bytes(self.stream_bytes)
        self.stream_hash = hashlib.sha256(self.stream_bytes).hexdigest()

        init_batches = ovl.initial_control()["batches"]
        b0 = self._compute_batch_hash(init_batches, tokens_arr, mask_arr, 0, 32 * DOC_TOKENS)
        b1 = self._compute_batch_hash(b0, tokens_arr, mask_arr, 32 * DOC_TOKENS, total_tokens)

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
                    "batches": init_batches,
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
                    "global_step": 1,
                    "phase_step": 1,
                    "cursor": 32 * DOC_TOKENS,
                    "pos": [self.doc_byte_offsets[32], 0],
                    "batches": b0,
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
                    "global_step": 2,
                    "phase_step": 2,
                    "cursor": total_tokens,
                    "pos": [self.total_doc_bytes, 0],
                    "batches": b1,
                },
                "state": "state_hash_2",
                "previous": None,
            },
        ]

        for i in range(1, len(self.chain)):
            prev_bytes = json.dumps(self.chain[i - 1], sort_keys=True).encode()
            self.chain[i]["previous"] = hashlib.sha256(prev_bytes).hexdigest()

        chain_file = self.run_dir / "chain.jsonl"
        chain_file.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in self.chain), encoding="utf-8")

        head_sha = hashlib.sha256(json.dumps(self.chain[-1], sort_keys=True).encode()).hexdigest()
        anchor = {"chain_entries": len(self.chain), "chain_head_sha256": head_sha}
        (self.run_dir / "anchor.json").write_text(json.dumps(anchor), encoding="utf-8")
        (self.run_dir / "anchor.digicert.tsr").write_bytes(b"digicert-tsr-stub")
        (self.run_dir / "anchor.freetsa.tsr").write_bytes(b"freetsa-tsr-stub")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _compute_batch_hash(start_hash, tokens_arr, mask_arr, start_idx, end_idx):
        windows = [
            (pos, DOC_TOKENS, pos, ovl.BOS)
            for pos in range(start_idx, end_idx, DOC_TOKENS)
        ]
        running = start_hash
        for i in range(0, len(windows), BATCH_SIZE):
            inputs = _make_batch_inputs(windows[i:i + BATCH_SIZE], tokens_arr, mask_arr)
            bh = hashlib.sha256(inputs.tobytes(order="C")).digest()
            running = hashlib.sha256(bytes.fromhex(running) + bh).hexdigest()
        return running

    def test_resolve_data_paths(self):
        paths1 = sp.resolve_data_paths(self.data_dir)
        self.assertTrue(paths1["tokens"].is_file())
        self.assertTrue(paths1["documents"].is_file())

        paths2 = sp.resolve_data_paths(self.wiki_dir)
        self.assertTrue(paths2["tokens"].is_file())

    def _write_two_batch_merged_chain(self):
        merged_chain = [self.chain[0], self.chain[2]]
        merged_chain[1] = {
            **merged_chain[1],
            "index": 1,
            "previous": hashlib.sha256(json.dumps(merged_chain[0], sort_keys=True).encode()).hexdigest(),
        }
        (self.run_dir / "chain.jsonl").write_text(
            "".join(json.dumps(e, sort_keys=True) + "\n" for e in merged_chain), encoding="utf-8"
        )
        (self.run_dir / "anchor.json").write_text(
            json.dumps({
                "chain_entries": 2,
                "chain_head_sha256": hashlib.sha256(json.dumps(merged_chain[-1], sort_keys=True).encode()).hexdigest(),
            }),
            encoding="utf-8",
        )
        return merged_chain

    def test_extract_uses_shared_375_layout_and_reconstructs_first_and_last_batches(self):
        merged_chain = self._write_two_batch_merged_chain()

        paths = sp.resolve_data_paths(self.data_dir)
        info = sp.extract_segment_slice(paths, merged_chain, 0, self.out_dir)
        sp.stage_shared_files(paths, self.run_dir, self.out_dir)

        self.assertFalse((self.out_dir / "segment-0-1-manifest.json").exists())
        self.assertEqual(info["token_count"], DOCUMENT_COUNT * DOC_TOKENS)

        ovl_prep = self.root / "ovl_from_slice"
        ovl_wiki = ovl_prep / "wikipedia"
        ovl_wiki.mkdir(parents=True)
        shutil.copy2(self.out_dir / "segment-0-1-documents.jsonl", ovl_wiki / "documents.jsonl")
        shutil.copy2(self.out_dir / "segment-0-1-tokens.u16", ovl_wiki / "tokens.u16")
        shutil.copy2(self.out_dir / "segment-0-1-mask.u8", ovl_wiki / "mask.u8")
        shutil.copy2(self.out_dir / "source" / "wikipedia-stream.json", ovl_wiki / "stream.json")

        recipe = {**ovl.RECIPE, "context": CONTEXT, "batch_size": BATCH_SIZE}
        with mock.patch.object(ovl, "RECIPE", recipe), mock.patch.object(ovl, "DEV", "cpu"):
            batches = list(ovl.fast_batches(ovl_wiki, [0, 0]))
        self.assertEqual(len(batches), 2)
        self.assertEqual(batches[0][0]["inputs"].shape, (32, CONTEXT))
        self.assertEqual(batches[1][0]["inputs"].shape, (1, CONTEXT))

        running = merged_chain[0]["control"]["batches"]
        for batch, _ in batches:
            bh = hashlib.sha256(batch["inputs"].numpy().tobytes()).digest()
            running = hashlib.sha256(bytes.fromhex(running) + bh).hexdigest()
        self.assertEqual(running, merged_chain[1]["control"]["batches"])

    def test_rejects_mid_document_boundary_and_unsupported_phases(self):
        split_data = self.root / "split_data"
        split_wiki = split_data / "wikipedia"
        split_wiki.mkdir(parents=True)
        doc_line = json.dumps({"identity": ["h", "1"], "tokens": 1024, "offset": 0, "target_start": 0, "targets": 1024}) + "\n"
        (split_wiki / "documents.jsonl").write_text(doc_line, encoding="utf-8", newline="\n")
        tok_arr = np.tile(np.array([11], dtype="<u2"), 1024)
        tok_arr[-1] = ovl.EOS
        tok_arr.tofile(split_wiki / "tokens.u16")
        np.ones(1024, dtype=np.uint8).tofile(split_wiki / "mask.u8")
        doc_sha = hashlib.sha256((split_wiki / "documents.jsonl").read_bytes()).hexdigest()
        stream_bytes = json.dumps({"files": [{"path": "documents.jsonl", "bytes": len(doc_line.encode()), "sha256": doc_sha}]}).encode()
        (split_wiki / "stream.json").write_bytes(stream_bytes)

        recipe = {**ovl.RECIPE, "context": 512, "batch_size": 1}
        with mock.patch.object(ovl, "RECIPE", recipe), mock.patch.object(ovl, "DEV", "cpu"):
            pos_after_first = list(ovl.fast_batches(split_wiki, [0, 0]))[0][1]
        self.assertEqual(pos_after_first, [0, 512])

        mid_chain = [
            {
                "index": 0, "kind": "initial",
                "control": {"phase": "wikipedia", "cursor": 0, "pos": [0, 0], "global_step": 0, "batches": "0" * 64},
                "data": {"wikipedia": hashlib.sha256(stream_bytes).hexdigest()},
                "previous": None,
            },
            {
                "index": 1, "kind": "progress",
                "control": {"phase": "wikipedia", "cursor": 512, "pos": pos_after_first, "global_step": 1, "batches": "1" * 64},
                "previous": None,
            },
            {
                "index": 2, "kind": "progress",
                "control": {"phase": "wikipedia", "cursor": 1024, "pos": [len(doc_line.encode()), 0], "global_step": 2, "batches": "2" * 64},
                "previous": None,
            },
        ]
        paths = sp.resolve_data_paths(split_data)
        bad_out = self.root / "bad_out"
        for bad_seg in (0, 1):
            with self.subTest(segment=bad_seg):
                with self.assertRaisesRegex(SystemExit, "mid-document boundary"):
                    sp.extract_segment_slice(paths, mid_chain, bad_seg, bad_out)
                self.assertFalse(bad_out.exists())

        conv_chain = [
            {**self.chain[0], "control": {**self.chain[0]["control"], "phase": "conversation"}},
            {**self.chain[1], "control": {**self.chain[1]["control"], "phase": "conversation"}},
        ]
        with self.assertRaisesRegex(SystemExit, "Unsupported phase"):
            sp.extract_segment_slice(sp.resolve_data_paths(self.data_dir), conv_chain, 0, bad_out)
        self.assertFalse(bad_out.exists())

    def test_rejects_non_object_document_row_of_same_byte_length(self):
        row0 = self.docs_rows[0]
        row0_len = len(row0.encode("utf-8"))
        pad = row0_len - len('[""]\n')
        array_row = '["' + ("x" * pad) + '"]\n'
        self.assertEqual(len(array_row.encode("utf-8")), row0_len)

        self.docs_file.write_text(array_row + "".join(self.docs_rows[1:]), encoding="utf-8", newline="\n")
        paths = sp.resolve_data_paths(self.data_dir)
        bad_out = self.root / "array_row_out"
        with self.assertRaisesRegex(SystemExit, "Document row 1 is not a JSON object"):
            sp.extract_segment_slice(paths, self.chain, 0, bad_out)
        self.assertFalse(bad_out.exists())

    def test_cli_rejects_empty_selection_and_stale_output(self):
        cmd = [sys.executable, str(ROOT / "simple" / "slice_prep.py"),
               "--data", str(self.data_dir), "--run", str(self.run_dir),
               "--out", str(self.out_dir), "--segment"]
        for value in ("", " , ", "1,"):
            result = subprocess.run(cmd + [value], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--segment requires", result.stderr)
        stale = self.out_dir / "release" / "simple-run" / "anchor.json"
        stale.parent.mkdir(parents=True)
        stale.write_text("old")
        (self.run_dir / "anchor.json").unlink()
        result = subprocess.run(cmd + ["1"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("empty directory", result.stderr)
        self.assertEqual(stale.read_text(), "old")
        self.assertFalse((self.out_dir / "chain.jsonl").exists())

    def test_cli_extract_shared_375_layout(self):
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
        res = subprocess.run(cmd_extract, capture_output=True, text=True, check=True)
        self.assertIn("Extracted segment 1->2", res.stdout)
        self.assertFalse((self.out_dir / "segment-1-2-manifest.json").exists())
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

    @unittest.skipUnless(SEGMENT_SLICE.is_file(), "requires simple/segment_slice.py (#375)")
    def test_extracted_slice_verifies_directly_with_segment_slice_validator(self):
        merged_chain = self._write_two_batch_merged_chain()
        source_anchor_bytes = (self.run_dir / "anchor.json").read_bytes()
        evidence_dir = self.root / "independent_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        evidence_path = evidence_dir / "evidence.json"
        evidence_path.write_text(
            json.dumps({"sourceHashes": {"release/simple-run/anchor.json": hashlib.sha256(source_anchor_bytes).hexdigest()}}),
            encoding="utf-8",
        )

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "simple" / "slice_prep.py"),
                "--data", str(self.data_dir),
                "--run", str(self.run_dir),
                "--segment", "0",
                "--out", str(self.out_dir),
            ],
            capture_output=True, text=True, check=True,
        )
        cmd_verify = [
            sys.executable,
            str(SEGMENT_SLICE),
            "--start", "0",
            "--end", "1",
            "--data", str(self.out_dir),
            "--evidence", str(evidence_path),
            "--no-timestamps",
        ]
        res = subprocess.run(cmd_verify, capture_output=True, text=True, check=True)
        expected_hash = merged_chain[1]["control"]["batches"]
        self.assertIn("REAL SEGMENT CPU REPLAY: PASS", res.stdout)
        self.assertIn("Documents: 33", res.stdout)
        self.assertIn("Batches reproduced: 2", res.stdout)
        self.assertIn(f"Computed batches hash: {expected_hash}", res.stdout)
        self.assertIn(f"Expected batches hash: {expected_hash}", res.stdout)

        extracted_anchor = self.out_dir / "release" / "simple-run" / "anchor.json"
        tampered = json.loads(extracted_anchor.read_text(encoding="utf-8"))
        tampered["chain_head_sha256"] = ("0" if tampered["chain_head_sha256"][0] != "0" else "1") + tampered["chain_head_sha256"][1:]
        extracted_anchor.write_text(json.dumps(tampered), encoding="utf-8")

        res_tampered = subprocess.run(cmd_verify, capture_output=True, text=True)
        self.assertNotEqual(res_tampered.returncode, 0)
        self.assertIn("Release anchor SHA-256 does not match the trusted published digest.", res_tampered.stderr)


if __name__ == "__main__":
    unittest.main()
