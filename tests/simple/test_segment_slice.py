"""Tests for CPU-based prepared segment slice verification."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "simple" / "segment_slice.py"
PYTHON = sys.executable

sys.path.insert(0, str(ROOT / "simple"))
import segment_slice  # noqa: E402 - simple is added to sys.path for this test

DOCUMENT_COUNT = 33
TOKENS_PER_DOCUMENT = 2


class SegmentSliceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name)
        self.evidence_tmp = tempfile.TemporaryDirectory()
        self.evidence = Path(self.evidence_tmp.name) / "evidence.json"
        (self.data / "source").mkdir()

        self._build_fixture()

    def tearDown(self):
        self.tmp.cleanup()
        self.evidence_tmp.cleanup()

    def _build_fixture(self):
        """Build a small valid 30 -> 31 Wikipedia segment."""

        docs = b"".join(
            (
                json.dumps(
                    {
                        "tokens": 2,
                        "targets": 2,
                        "offset": i * 2,
                        "target_start": i * 2,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            ).encode()
            for i in range(DOCUMENT_COUNT)
        )

        (self.data / "segment-30-31-documents.jsonl").write_bytes(docs)

        # Each document has one normal token followed by EOS.
        tokens = np.tile(
            np.array([11, 2], dtype="<u2"),
            DOCUMENT_COUNT,
        )
        tokens.tofile(self.data / "segment-30-31-tokens.u16")

        mask = np.ones(DOCUMENT_COUNT * 2, dtype=np.uint8)
        mask.tofile(self.data / "segment-30-31-mask.u8")

        # Independently calculate the expected hash for each batch.
        initial_batches = '0' * 64
        running_batches = initial_batches

        for offset in range(0, DOCUMENT_COUNT, 32):
            batch_size = min(32, DOCUMENT_COUNT - offset)

            inputs = np.zeros((batch_size, 512), dtype=np.int64)
            inputs[:, 0] = 1  # BOS
            inputs[:, 1] = 11

            batch_hash = hashlib.sha256(inputs.tobytes(order='C')).digest()
            running_batches = hashlib.sha256(
                bytes.fromhex(running_batches) + batch_hash
            ).hexdigest()

        final_batches = running_batches

        start_control = {
            "phase": "wikipedia",
            "pos": [0, 0],
            "cursor": 0,
            "batches": initial_batches,
            "global_step": 0,
        }

        end_control = {
            "phase": "wikipedia",
            "pos": [len(docs), 0],
            "cursor": DOCUMENT_COUNT * TOKENS_PER_DOCUMENT,
            "batches": final_batches,
            "global_step": 2,
        }

        stream = {"files": [{"bytes": 1_000_000}]}
        stream_bytes = json.dumps(stream).encode("utf-8")
        stream_path = self.data / "source" / "wikipedia-stream.json"
        stream_path.write_bytes(stream_bytes)

        chain = []

        for i in range(32):
            previous = (
                hashlib.sha256(
                    json.dumps(chain[-1], sort_keys=True).encode()
                ).hexdigest()
                if chain
                else None
            )

            entry = {
                "index": i,
                "previous": previous,
            }

            if i == 0:
                entry["data"] = {
                    "wikipedia": hashlib.sha256(stream_bytes).hexdigest(),
                }

            if i == 30:
                entry["control"] = start_control
            elif i == 31:
                entry["control"] = end_control
            else:
                entry["kind"] = "test"

            chain.append(entry)

        chain_path = self.data / "chain.jsonl"
        chain_path.write_text(
            "".join(json.dumps(entry) + "\n" for entry in chain),
            encoding="utf-8",
        )

        release_dir = self.data / "release" / "simple-run"
        release_dir.mkdir(parents=True)
        chain_head = hashlib.sha256(
            json.dumps(chain[-1], sort_keys=True).encode()
        ).hexdigest()
        anchor = {
            "chain_entries": len(chain),
            "chain_head_sha256": chain_head,
        }
        anchor_path = release_dir / "anchor.json"
        anchor_path.write_text(
            json.dumps(anchor),
            encoding="utf-8",
        )
        evidence = {
            "sourceHashes": {
                "release/simple-run/anchor.json": hashlib.sha256(
                    anchor_path.read_bytes()
                ).hexdigest()
            }
        }
        self.evidence.write_text(json.dumps(evidence), encoding="utf-8")

    def _refresh_fixture_trust(self):
        stream_path = self.data / "source" / "wikipedia-stream.json"
        chain_path = self.data / "chain.jsonl"
        anchor_path = self.data / "release" / "simple-run" / "anchor.json"
        stream_hash = hashlib.sha256(stream_path.read_bytes()).hexdigest()
        chain = [json.loads(line) for line in chain_path.read_text(encoding="utf-8").splitlines()]
        chain[0]["data"]["wikipedia"] = stream_hash
        for index, entry in enumerate(chain):
            entry["previous"] = hashlib.sha256(json.dumps(chain[index - 1], sort_keys=True).encode()).hexdigest() if index else None
        chain_path.write_text("".join(json.dumps(entry) + "\n" for entry in chain), encoding="utf-8")
        anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
        anchor["chain_entries"] = len(chain)
        anchor["chain_head_sha256"] = hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest()
        anchor_path.write_text(json.dumps(anchor), encoding="utf-8")
        evidence = {"sourceHashes": {"release/simple-run/anchor.json": hashlib.sha256(anchor_path.read_bytes()).hexdigest()}}
        self.evidence.write_text(json.dumps(evidence), encoding="utf-8")

    def _run(self):
        return subprocess.run(
            [
                PYTHON,
                str(SCRIPT),
                "--start",
                "30",
                "--end",
                "31",
                "--data",
                str(self.data),
                "--evidence",
                str(self.evidence),
                "--no-timestamps",
            ],
            capture_output=True,
            text=True,
            env=dict(os.environ),
            cwd=ROOT,
        )

    def _run_timestamp_verification(self, missing=None, side_effect=None):
        chain = [json.loads(line) for line in (self.data / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        anchor_path = self.data / "release" / "simple-run" / "anchor.json"
        for name in segment_slice.release_verification.stamp.TSA:
            proof = anchor_path.with_name(f"{anchor_path.stem}.{name}.tsr")
            if name != missing:
                proof.write_bytes(b"mock timestamp proof")
        trusted_digest = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        with mock.patch.object(segment_slice.release_verification.stamp, "system_ca", return_value="mock-system-ca.pem"):
            with mock.patch.object(segment_slice.release_verification.stamp, "freetsa_certs", return_value=(Path("mock-ca.pem"), Path("mock-tsa.crt"))):
                with mock.patch.object(segment_slice.release_verification.stamp, "verify_reply", return_value=(True, "test-time"), side_effect=side_effect) as verify:
                    segment_slice.verify_release_anchor(chain, anchor_path, trusted_digest, verify_timestamps=True)
                    return verify

    def test_slice_supplied_freetsa_certs_are_ignored(self):
        chain = [json.loads(line) for line in (self.data / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        anchor_path = self.data / "release" / "simple-run" / "anchor.json"
        for name in segment_slice.release_verification.stamp.TSA:
            anchor_path.with_name(f"{anchor_path.stem}.{name}.tsr").write_bytes(b"mock timestamp proof")
        trusted_digest = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        local_certs = anchor_path.parent / "freetsa-certs"
        local_certs.mkdir(exist_ok=True)
        (local_certs / "cacert.pem").write_text("untrusted CA", encoding="utf-8")
        (local_certs / "tsa.crt").write_text("untrusted TSA", encoding="utf-8")
        try:
            with mock.patch.object(segment_slice.release_verification.stamp, "system_ca", return_value="mock-system-ca.pem"):
                with mock.patch.object(segment_slice.release_verification.stamp, "freetsa_certs", return_value=(Path("trusted-ca.pem"), Path("trusted-tsa.crt"))) as fetch:
                    with mock.patch.object(segment_slice.release_verification.stamp, "verify_reply", return_value=(True, "test-time")) as verify:
                        segment_slice.verify_release_anchor(chain, anchor_path, trusted_digest, verify_timestamps=True)
                        fetch.assert_called_once()
                        freetsa_call = next(call for call in verify.call_args_list if call.args[1] == "freetsa")
                        self.assertEqual(freetsa_call.args[3], (Path("trusted-ca.pem"), Path("trusted-tsa.crt")))
        finally:
            (local_certs / "cacert.pem").unlink(missing_ok=True)
            (local_certs / "tsa.crt").unlink(missing_ok=True)
            local_certs.rmdir()

    def test_release_timestamps_valid(self):
        with mock.patch("builtins.print") as printed:
            verify = self._run_timestamp_verification()

        self.assertEqual(verify.call_count, len(segment_slice.release_verification.stamp.TSA))

        printed_lines = [
            args[0] for args, _ in printed.call_args_list
            if args
        ]
        self.assertIn(
            "RELEASE ANCHOR VERIFICATION: PASS",
            printed_lines,
        )
        self.assertIn(
            "RELEASE TIMESTAMP VERIFICATION: PASS",
            printed_lines,
        )

    def test_invalid_release_timestamp_fails(self):
        with self.assertRaisesRegex(RuntimeError, "does not verify"):
            self._run_timestamp_verification(side_effect=[(True, "test-time"), (False, "test-time")])

    def test_missing_release_timestamp_fails(self):
        missing = next(iter(segment_slice.release_verification.stamp.TSA))
        with self.assertRaisesRegex(RuntimeError, "Missing release timestamp proof"):
            self._run_timestamp_verification(missing=missing)

    def test_certifi_ca_fallback(self):
        chain = [json.loads(line) for line in (self.data / "chain.jsonl").read_text(encoding="utf-8").splitlines()]
        anchor_path = self.data / "release" / "simple-run" / "anchor.json"
        for name in segment_slice.release_verification.stamp.TSA:
            anchor_path.with_name(f"{anchor_path.stem}.{name}.tsr").write_bytes(b"mock timestamp proof")
        trusted_digest = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        fake_certifi = mock.Mock()
        fake_certifi.where.return_value = "mock-certifi.pem"
        def verify_with_certifi(*args):
            system_ca = segment_slice.release_verification.stamp.system_ca
            self.assertIs(system_ca, fake_certifi.where)
            self.assertEqual(system_ca(), "mock-certifi.pem")
            return True, "test-time"
        with mock.patch.dict(sys.modules, {"certifi": fake_certifi}):
            with mock.patch.object(segment_slice.release_verification.stamp, "system_ca", return_value=None) as system_ca:
                with mock.patch.object(segment_slice.release_verification.stamp, "freetsa_certs", return_value=(Path("mock-ca.pem"), Path("mock-tsa.crt"))):
                    with mock.patch.object(segment_slice.release_verification.stamp, "verify_reply", side_effect=verify_with_certifi):
                        segment_slice.verify_release_anchor(chain, anchor_path, trusted_digest, verify_timestamps=True)
                        self.assertIs(segment_slice.release_verification.stamp.system_ca, system_ca)
                        self.assertIsNone(segment_slice.release_verification.stamp.system_ca())
                        self.assertEqual(fake_certifi.where.call_count, len(segment_slice.release_verification.stamp.TSA))

    def test_certifi_ca_restored_when_timestamp_verification_fails(self):
        chain = [
            json.loads(line)
            for line in (self.data / "chain.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        anchor_path = self.data / "release" / "simple-run" / "anchor.json"

        for name in segment_slice.release_verification.stamp.TSA:
            anchor_path.with_name(
                f"{anchor_path.stem}.{name}.tsr"
            ).write_bytes(b"mock timestamp proof")

        trusted_digest = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        fake_certifi = mock.Mock()
        fake_certifi.where.return_value = "mock-certifi.pem"

        with mock.patch.dict(sys.modules, {"certifi": fake_certifi}):
            with mock.patch.object(
                segment_slice.release_verification.stamp,
                "system_ca",
                return_value=None,
            ) as system_ca:
                with mock.patch.object(
                    segment_slice.release_verification.stamp,
                    "freetsa_certs",
                    return_value=(
                        Path("mock-ca.pem"),
                        Path("mock-tsa.crt"),
                    ),
                ):
                    with mock.patch.object(
                        segment_slice.release_verification.stamp,
                        "verify_reply",
                        return_value=(False, "test-time"),
                    ):
                        with self.assertRaisesRegex(
                            RuntimeError, "does not verify"
                        ):
                            segment_slice.verify_release_anchor(
                                chain,
                                anchor_path,
                                trusted_digest,
                                verify_timestamps=True,
                            )

                        self.assertIs(
                            segment_slice.release_verification.stamp.system_ca,
                            system_ca,
                        )

    def test_nonzero_cursor_with_multi_window_document(self):
        documents = [
            {
                "tokens": 600,
                "targets": 600,
                "offset": 5,
                "target_start": 5,
            },
            {
                "tokens": 2,
                "targets": 2,
                "offset": 605,
                "target_start": 605,
            },
        ]

        docs_bytes = b"".join(
            (json.dumps(row, separators=(",", ":")) + "\n").encode()
            for row in documents
        )
        (self.data / "segment-30-31-documents.jsonl").write_bytes(docs_bytes)

        tokens = np.full(602, 11, dtype="<u2")
        tokens[599] = segment_slice.EOS
        tokens[601] = segment_slice.EOS
        tokens.tofile(self.data / "segment-30-31-tokens.u16")

        mask = np.ones(602, dtype=np.uint8)
        mask.tofile(self.data / "segment-30-31-mask.u8")

        # Three windows: two from the first document and one from the second.
        windows = [
            (0, 512, 5, segment_slice.BOS),
            (512, 88, 517, int(tokens[511])),
            (600, 2, 605, segment_slice.BOS),
        ]

        inputs, _ = segment_slice.make_inputs(windows, tokens, mask)
        running = "0" * 64

        batch_hash = hashlib.sha256(inputs.tobytes(order="C")).digest()
        running = hashlib.sha256(
            bytes.fromhex(running) + batch_hash
        ).hexdigest()

        chain_path = self.data / "chain.jsonl"
        chain = [
            json.loads(line)
            for line in chain_path.read_text(encoding="utf-8").splitlines()
        ]

        chain[30]["control"].update({
            "pos": [0, 0],
            "cursor": 5,
            "batches": "0" * 64,
            "global_step": 0,
        })
        chain[31]["control"].update({
            "pos": [len(docs_bytes), 0],
            "cursor": 607,
            "batches": running,
            "global_step": 1,
        })

        chain_path.write_text(
            "".join(json.dumps(entry) + "\n" for entry in chain),
            encoding="utf-8",
        )
        self._refresh_fixture_trust()

        result = self._run()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SEGMENT INPUTS MATCH CHAIN BATCH HASH (no training replayed): PASS", result.stdout)
        self.assertIn("Targets covered: 602", result.stdout)
        self.assertIn("Batches reproduced: 1", result.stdout)
        self.assertIn("Final cursor: 607 (expected 607)", result.stdout)

    def test_mid_document_boundary_fails(self):
        chain_path = self.data / "chain.jsonl"
        chain = [
            json.loads(line)
            for line in chain_path.read_text(encoding="utf-8").splitlines()
        ]

        # A nonzero window means the endpoint is inside a document.
        chain[31]["control"]["pos"][1] = 1

        chain_path.write_text(
            "".join(json.dumps(entry) + "\n" for entry in chain),
            encoding="utf-8",
        )

        # Refresh the chain hash, anchor, and evidence so the fixture
        # remains trusted and reaches the boundary validation check.
        self._refresh_fixture_trust()

        result = self._run()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "Expected document-window boundary positions.",
            result.stderr,
        )
        self.assertNotIn("SEGMENT INPUTS MATCH CHAIN BATCH HASH (no training replayed): PASS", result.stdout)

    def test_non_object_chain_entry_fails_cleanly(self):
        path = self.data / "chain.jsonl"
        original = path.read_bytes()
        lines = original.splitlines()
        lines[5] = b"[]"
        path.write_bytes(b"\n".join(lines) + b"\n")
        try:
            result = self._run()
        finally:
            path.write_bytes(original)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid chain entry at line 6", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_non_object_document_row_fails_cleanly(self):
        path = self.data / "segment-30-31-documents.jsonl"
        original = path.read_bytes()
        lines = original.splitlines(keepends=True)
        lines[0] = b"[]" + b" " * (len(lines[0]) - 3) + b"\n"
        path.write_bytes(b"".join(lines))
        try:
            result = self._run()
        finally:
            path.write_bytes(original)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid document row 0", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_malformed_document_json_fails_cleanly(self):
        path = self.data / "segment-30-31-documents.jsonl"
        original = path.read_bytes()
        lines = original.splitlines(keepends=True)
        lines[0] = b"{" + b" " * (len(lines[0]) - 2) + b"\n"
        path.write_bytes(b"".join(lines))
        try:
            result = self._run()
        finally:
            path.write_bytes(original)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid document row 0: malformed JSON", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_invalid_manifest_bytes_fails_cleanly(self):
        path = self.data / "source" / "wikipedia-stream.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["files"][0]["bytes"] = "not-an-integer"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self._refresh_fixture_trust()
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("manifest files entry 0 bytes", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_invalid_boundary_cursor_fails_cleanly(self):
        path = self.data / "chain.jsonl"
        chain = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        chain[30]["control"]["cursor"] = "invalid"
        path.write_text("".join(json.dumps(entry) + "\n" for entry in chain), encoding="utf-8")
        self._refresh_fixture_trust()
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("start control cursor", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_valid_segment_passes(self):
        result = self._run()

        self.assertEqual(
            result.returncode,
            0,
            f"stdout: {result.stdout}\nstderr: {result.stderr}",
        )
        self.assertIn("SEGMENT INPUTS MATCH CHAIN BATCH HASH (no training replayed): PASS", result.stdout)
        self.assertIn("Batches reproduced: 2", result.stdout)
        self.assertIn("RELEASE ANCHOR VERIFICATION: PASS", result.stdout)
        self.assertIn(
            "RELEASE TIMESTAMP VERIFICATION: SKIPPED (--no-timestamps)",
            result.stdout,
        )
        self.assertIn("BOUNDARY-BATCH REPRODUCTION: PASS", result.stdout)

    def test_manifest_tampering_fails(self):
        path = self.data / "source" / "wikipedia-stream.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")

        try:
            result = self._run()
        finally:
            path.write_bytes(original)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("manifest hash does not match", result.stderr)

    def test_token_corruption_fails(self):
        path = self.data / "segment-30-31-tokens.u16"
        original = path.read_bytes()

        corrupted = bytearray(original)
        corrupted[0] ^= 1
        path.write_bytes(corrupted)

        try:
            result = self._run()
        finally:
            path.write_bytes(original)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ROLLING BATCH HASH DOES NOT MATCH", result.stderr)

    def test_mask_corruption_fails(self):
        path = self.data / "segment-30-31-mask.u8"
        original = path.read_bytes()

        corrupted = bytearray(original)
        corrupted[0] = 2
        path.write_bytes(corrupted)

        try:
            result = self._run()
        finally:
            path.write_bytes(original)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Non-binary mask", result.stderr)

    def test_chain_tampering_fails(self):
        path = self.data / "chain.jsonl"
        original = path.read_bytes()
        lines = original.splitlines()

        entry = json.loads(lines[30])
        entry["control"]["cursor"] += 1
        lines[30] = json.dumps(entry).encode()
        path.write_bytes(b"\n".join(lines) + b"\n")

        try:
            result = self._run()
        finally:
            path.write_bytes(original)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Chain link broken at entry 31", result.stderr)

    def test_rehashed_chain_tampering_fails_release_anchor(self):
        path = self.data / "chain.jsonl"
        chain = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

        # Repair the internal links after changing an entry.
        # The independently published anchor must still reject the new head.
        chain[30]["control"]["cursor"] += 1
        for index in range(31, len(chain)):
            chain[index]["previous"] = hashlib.sha256(
                json.dumps(chain[index - 1], sort_keys=True).encode()
            ).hexdigest()

        path.write_text(
            "".join(json.dumps(entry) + "\n" for entry in chain),
            encoding="utf-8",
        )

        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "Chain head differs from the published release anchor",
            result.stderr,
        )

    def test_coordinated_chain_and_anchor_tampering_fails_trusted_digest(self):
        chain_path = self.data / "chain.jsonl"
        chain = [
            json.loads(line)
            for line in chain_path.read_text(encoding="utf-8").splitlines()
        ]

        # Rebuild a self-consistent chain after changing an entry.
        chain[30]["control"]["cursor"] += 1
        for index in range(31, len(chain)):
            chain[index]["previous"] = hashlib.sha256(
                json.dumps(chain[index - 1], sort_keys=True).encode()
            ).hexdigest()

        chain_path.write_text(
            "".join(json.dumps(entry) + "\n" for entry in chain),
            encoding="utf-8",
        )

        # Replace the anchor too, but leave the independently stored evidence
        # digest untouched. The verifier must reject the replacement anchor.
        anchor_path = self.data / "release" / "simple-run" / "anchor.json"
        replacement_anchor = {
            "chain_entries": len(chain),
            "chain_head_sha256": hashlib.sha256(
                json.dumps(chain[-1], sort_keys=True).encode()
            ).hexdigest(),
        }
        anchor_path.write_text(
            json.dumps(replacement_anchor),
            encoding="utf-8",
        )

        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "Release anchor SHA-256 does not match the trusted published digest.",
            result.stderr,
        )

    def test_missing_token_file_fails(self):
        path = self.data / "segment-30-31-tokens.u16"
        path.unlink()

        result = self._run()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing required file", result.stderr)

    def test_invalid_boundary_fails(self):
        result = subprocess.run(
            [
                PYTHON,
                str(SCRIPT),
                "--start",
                "30",
                "--end",
                "32",
                "--data",
                str(self.data),
            ],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must immediately follow", result.stderr)


if __name__ == "__main__":
    unittest.main()
