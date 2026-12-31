"""Unit tests for simple/proof.py.

Verifies article lookup, segment intersection, fork exclusion proofs,
and cryptographic data binding against real schema fixtures matching
release/simple-run/chain.jsonl and published prepared Wikipedia streams.
"""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

# Add repo root to path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "simple"))
import proof as mp  # noqa: E402


def link(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


class TestMembershipProof(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        self.data_dir = self.root / "data"
        self.run_dir = self.root / "run"
        self.wiki_dir = self.data_dir / "wikipedia"
        self.wiki_dir.mkdir(parents=True)
        self.run_dir.mkdir(parents=True)

        # Real documents.jsonl schema: identity is [source_sha256, page_id, revision_id]
        self.docs = [
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "12",
                    "1372193622",
                ],
                "offset": 0,
                "target_start": 0,
                "targets": 9037,
                "tokens": 9037,
            },
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "39",
                    "1368916291",
                ],
                "offset": 9037,
                "target_start": 9037,
                "targets": 5721,
                "tokens": 5721,
            },
            {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "9999",
                    "1371999999",
                ],
                "offset": 14758,
                "target_start": 274560000,
                "targets": 2000,
                "tokens": 2000,
            },
        ]
        doc_lines = [json.dumps(d) for d in self.docs]
        doc_content = "\n".join(doc_lines) + "\n"
        doc_path = self.wiki_dir / "documents.jsonl"
        doc_path.write_text(doc_content, encoding="utf-8")
        doc_hash = hashlib.sha256(doc_path.read_bytes()).hexdigest()

        # Real stream.json schema with files table containing bytes, path, and sha256
        stream_data = {
            "documents": len(self.docs),
            "files": [
                {
                    "bytes": len(doc_content.encode("utf-8")),
                    "path": "documents.jsonl",
                    "sha256": doc_hash,
                }
            ],
            "phase": "wikipedia",
            "schema": "ovl.stream.v1",
            "targets": 7118121139,
            "tokens": 7118121139,
        }
        stream_bytes = json.dumps(stream_data).encode("utf-8")
        (self.wiki_dir / "stream.json").write_bytes(stream_bytes)
        self.stream_hash = hashlib.sha256(stream_bytes).hexdigest()

        # Real chain entries copied from release/simple-run/chain.jsonl cursors
        self.chain = [
            {
                "control": {
                    "batches": "10ea13010a13668c8bf9e2884e16bdbd16f8933d9bf4d09eda0c47459133eddb",
                    "cursor": 0,
                    "epoch": 0,
                    "global_step": 0,
                    "phase": "wikipedia",
                    "phase_step": 0,
                    "pos": [0, 0],
                },
                "data": {
                    "conversation": "e179de793decc82e8cecfbfabd7d449d1caf145a988c4c881a9a041dcda36b7f",
                    "wikipedia": self.stream_hash,
                },
                "environment": {
                    "cublas_workspace": ":4096:8",
                    "cuda": "12.8",
                    "cudnn": 91002,
                    "gpu": "NVIDIA GeForce RTX 5090",
                    "torch": "2.8.0+cu128",
                },
                "index": 0,
                "kind": "initial",
                "model": "2b167bcb407f94ac3f1dead8f316ea180823a1cb40489b8a1ff974bf2bcd959d",
                "previous": None,
                "recipe": "d0d9fc61c46b0f0e0b63e336579e7443860141452d881b1e7297ad46439f9fc5",
                "state": "64041a4736bd76b64b149c2a784950a312fb19ed641c7eb87e7300c171d002fc",
                "time": 1792422250.861772,
            },
            {
                "control": {
                    "batches": "e3f19a5269c4824fb1615d433b678fa54a6fc23ea99fd82c3e83f3f400f66809",
                    "cursor": 274561003,
                    "epoch": 0,
                    "global_step": 18080,
                    "phase": "wikipedia",
                    "phase_step": 18080,
                    "pos": [14363834, 3072],
                },
                "index": 1,
                "kind": "progress",
                "model": "c32f02fac9e87d0c4279aa39a0fa06b5cc06d5b141d5ff29503cb8431c4ca180",
                "previous": None,
                "state": "ef5090325fcf3c392503406ac2f7e6bd99118d267c38fbe4b624df41b48eca8f",
                "time": 1792424215.6430938,
            },
            {
                "control": {
                    "batches": "d5b199348b8d97e5a30ee2ea1a9bc465fd5dc0220a1a4297b4fa0716abdc84dc",
                    "cursor": 547313827,
                    "epoch": 0,
                    "global_step": 36160,
                    "phase": "wikipedia",
                    "phase_step": 36160,
                    "pos": [28727668, 3072],
                },
                "index": 2,
                "kind": "progress",
                "model": "f626d56d900693a129d2b2fe8e9ee20268ec3540a08e16999787ff9e28f11075",
                "previous": None,
                "state": "85efce6bb412cf30a2f1abef232ecdf6cead51d7c040d9b50db12fc4591ee899",
                "time": 1792426180.123456,
            },
        ]
        for i in range(1, len(self.chain)):
            self.chain[i]["previous"] = hashlib.sha256(
                json.dumps(self.chain[i - 1], sort_keys=True).encode()
            ).hexdigest()

        (self.run_dir / "chain.jsonl").write_text(
            "\n".join(json.dumps(e, sort_keys=True) for e in self.chain) + "\n",
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_find_article_by_page_id(self):
        doc = mp.find_article(self.data_dir, "12")
        self.assertIsNotNone(doc)
        self.assertEqual(doc["identity"][1], "12")
        self.assertEqual(doc["target_start"], 0)

    def test_find_article_by_int_page_id(self):
        doc = mp.find_article(self.data_dir, 12)
        self.assertIsNotNone(doc)
        self.assertEqual(doc["identity"][1], "12")

    def test_find_article_not_found(self):
        doc = mp.find_article(self.data_dir, "99999999")
        self.assertIsNone(doc)

    def test_verify_data_commitment(self):
        bound, stream_hash = mp.verify_data_commitment(self.data_dir, self.chain[0])
        self.assertTrue(bound)
        self.assertEqual(stream_hash, self.stream_hash)

    def test_verify_data_commitment_tampered_stream(self):
        (self.wiki_dir / "stream.json").write_bytes(b'{"tampered": true}')
        bound, msg = mp.verify_data_commitment(self.data_dir, self.chain[0])
        self.assertFalse(bound)

    def test_verify_data_commitment_tampered_documents(self):
        with (self.wiki_dir / "documents.jsonl").open("a", encoding="utf-8") as f:
            f.write("{}\n")
        bound, msg = mp.verify_data_commitment(self.data_dir, self.chain[0])
        self.assertFalse(bound)

    def test_verify_data_commitment_missing_wikipedia_hash(self):
        tampered_entry = dict(self.chain[0])
        tampered_entry["data"] = {}
        bound, msg = mp.verify_data_commitment(self.data_dir, tampered_entry)
        self.assertFalse(bound)
        self.assertIn("no wikipedia data commitment", msg)

    def test_verify_data_commitment_not_initial_kind(self):
        tampered_entry = dict(self.chain[0])
        tampered_entry["kind"] = "progress"
        bound, msg = mp.verify_data_commitment(self.data_dir, tampered_entry)
        self.assertFalse(bound)
        self.assertIn("not 'initial'", msg)

    def test_read_chain_broken_link(self):
        lines = (self.run_dir / "chain.jsonl").read_text(encoding="utf-8").splitlines()
        entry = json.loads(lines[1])
        entry["previous"] = "0" * 64
        lines[1] = json.dumps(entry, sort_keys=True)
        (self.run_dir / "chain.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        with self.assertRaises(SystemExit):
            mp.read_chain(self.run_dir)

    def test_membership_fork_exclusion_fork_entry_last(self):
        # Fork entry is the last entry in the chain
        fork_chain = [
            self.chain[0],
            {
                "index": 1,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 274560000,
                    "exclude": {"wikipedia": [[274560000, 2000]]},
                },
                "state": "state_fork",
                "previous": "prev_hash",
            },
        ]
        doc = mp.find_article(self.data_dir, "9999")
        proof = mp.build_membership_proof(doc, fork_chain, True, self.stream_hash)

        self.assertEqual(proof["membership_status"], "excluded")
        self.assertEqual(proof["segments"], [])
        self.assertEqual(proof["segment_details"], [])
        self.assertIn("exclusion_proof", proof)
        self.assertEqual(proof["exclusion_proof"]["at_boundary"], 1)

    def test_membership_fork_exclusion_continued_training(self):
        # Fork was created at boundary 1, and subsequent entries retain exclude control
        fork_chain = [
            self.chain[0],
            {
                "index": 1,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 274560000,
                    "exclude": {"wikipedia": [[274560000, 2000]]},
                },
                "state": "state_fork",
                "previous": "prev_hash_1",
            },
            {
                "index": 2,
                "kind": "progress",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 547313827,
                    "exclude": {"wikipedia": [[274560000, 2000]]},
                },
                "state": "state_progress",
                "previous": "prev_hash_2",
            },
        ]
        doc = mp.find_article(self.data_dir, "9999")
        proof = mp.build_membership_proof(doc, fork_chain, True, self.stream_hash)

        self.assertEqual(proof["membership_status"], "excluded")
        self.assertEqual(proof["segments"], [])
        self.assertEqual(proof["segment_details"], [])
        self.assertIn("exclusion_proof", proof)
        # Boundary should point to the initial fork entry (1), not the later progress entry (2)
        self.assertEqual(proof["exclusion_proof"]["at_boundary"], 1)
        self.assertEqual(
            proof["exclusion_proof"]["excluded_range"], [274560000, 274562000]
        )

    def test_membership_exclusion_after_the_article_was_trained_is_rejected(self):
        # Article 12 is trained in segment 0. `fork` refuses to exclude a document it has
        # already trained on, and `verify` rejects such a fork entry, so it must not be
        # reported as "excluded" (which would also hide the segment that trained on it)
        late_fork_chain = [
            self.chain[0],
            self.chain[1],
            {
                "index": 2,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 274561003,
                    "exclude": {"wikipedia": [[0, 9037]]},
                },
                "state": "state_fork",
                "previous": "prev_hash_2",
            },
        ]
        doc = mp.find_article(self.data_dir, "12")
        with self.assertRaises(SystemExit) as ctx:
            mp.build_membership_proof(doc, late_fork_chain, True, self.stream_hash)
        self.assertIn("already past the start", str(ctx.exception))

    def test_membership_exclusion_without_a_cursor_is_rejected(self):
        # A fork entry always records its cursor. Without one the chain cannot place the
        # exclusion before training, so a missing cursor must not be read as 0 and accepted
        no_cursor_chain = [
            self.chain[0],
            {
                "index": 1,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "exclude": {"wikipedia": [[0, 9037]]},
                },
                "state": "state_fork",
                "previous": "prev_hash_1",
            },
        ]
        doc = mp.find_article(self.data_dir, "12")
        with self.assertRaises(SystemExit) as ctx:
            mp.build_membership_proof(doc, no_cursor_chain, True, self.stream_hash)
        self.assertIn("chain entry 1", str(ctx.exception))
        self.assertIn("has no cursor", str(ctx.exception))

    def test_membership_exclusion_with_a_non_integer_cursor_is_rejected(self):
        doc = mp.find_article(self.data_dir, "39")
        for cursor in ("9037", True, False, 9037.0):
            with self.subTest(cursor=cursor):
                bad_chain = [
                    self.chain[0],
                    {
                        "index": 1,
                        "kind": "fork",
                        "control": {
                            "phase": "wikipedia",
                            "cursor": cursor,
                            "exclude": {"wikipedia": [[9037, 5721]]},
                        },
                        "state": "state_fork",
                        "previous": "prev_hash_1",
                    },
                ]
                with self.assertRaises(SystemExit) as ctx:
                    mp.build_membership_proof(doc, bad_chain, True, self.stream_hash)
                self.assertIn("chain entry 1", str(ctx.exception))
                self.assertIn("is not an integer", str(ctx.exception))

    def test_membership_exclusion_proof_is_unchanged_after_the_cursor_advances(self):
        # Later entries carry the exclusion with a cursor past its start. That is valid, and
        # the proof must still come from the fork entry
        exclude = {"wikipedia": [[9037, 5721]]}
        fork_chain = [
            self.chain[0],
            {
                "index": 1,
                "kind": "fork",
                "control": {"phase": "wikipedia", "cursor": 9037, "exclude": exclude},
                "state": "state_fork",
                "previous": "prev_hash_1",
            },
        ]
        later = {
            "index": 2,
            "kind": "progress",
            "control": {"phase": "wikipedia", "cursor": 274561003, "exclude": exclude},
            "state": "state_progress",
            "previous": "prev_hash_2",
        }
        doc = mp.find_article(self.data_dir, "39")
        at_fork = mp.build_membership_proof(doc, fork_chain, True, self.stream_hash)
        advanced = mp.build_membership_proof(
            doc, fork_chain + [later], True, self.stream_hash
        )
        self.assertEqual(at_fork["membership_status"], "excluded")
        self.assertEqual(advanced, at_fork)

    def test_membership_exclusion_behind_an_earlier_cursor_is_rejected(self):
        # The fork entry claims a cursor of 0, but an earlier entry had already trained
        # past the start of the range, so its own cursor cannot be trusted alone
        rewound_chain = [
            self.chain[0],
            self.chain[1],
            {
                "index": 2,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 0,
                    "exclude": {"wikipedia": [[0, 9037]]},
                },
                "state": "state_fork",
                "previous": "prev_hash_2",
            },
        ]
        doc = mp.find_article(self.data_dir, "12")
        with self.assertRaises(SystemExit) as ctx:
            mp.build_membership_proof(doc, rewound_chain, True, self.stream_hash)
        self.assertIn("chain entry 2", str(ctx.exception))
        self.assertIn("chain entry 1 had already reached", str(ctx.exception))

    def test_membership_exclusion_starting_at_the_fork_cursor_is_accepted(self):
        # The excluded range starts exactly where the fork entry's cursor is: not reached yet
        fork_chain = [
            self.chain[0],
            {
                "index": 1,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 9037,
                    "exclude": {"wikipedia": [[9037, 5721]]},
                },
                "state": "state_fork",
                "previous": "prev_hash_1",
            },
        ]
        doc = mp.find_article(self.data_dir, "39")
        proof = mp.build_membership_proof(doc, fork_chain, True, self.stream_hash)
        self.assertEqual(proof["membership_status"], "excluded")
        self.assertEqual(proof["exclusion_proof"]["at_boundary"], 1)

    def test_membership_trained_single_segment(self):
        doc = mp.find_article(self.data_dir, "12")
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        self.assertEqual(proof["membership_status"], "trained")
        self.assertEqual(proof["segments"], [0])
        self.assertEqual(
            proof["segment_details"][0]["article_overlap_targets"], [0, 9037]
        )
        self.assertEqual(proof["article"]["page_id"], "12")
        self.assertNotIn("exclusion_proof", proof)

    def test_membership_trained_cross_segment(self):
        doc = mp.find_article(self.data_dir, "9999")
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        self.assertEqual(proof["membership_status"], "trained")
        self.assertEqual(proof["segments"], [0, 1])
        self.assertEqual(
            [s["article_overlap_targets"] for s in proof["segment_details"]],
            [[274560000, 274561003], [274561003, 274562000]],
        )
        self.assertNotIn("exclusion_proof", proof)

    def test_membership_unreached_boundary_touch(self):
        doc = {
            "identity": [
                "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                "8888",
                "1371888888",
            ],
            "target_start": 600000000,
            "targets": 1000,
        }
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        self.assertEqual(proof["membership_status"], "unreached")
        self.assertEqual(proof["segments"], [])

    def test_build_membership_proof_missing_target_fields(self):
        base_doc = {
            "identity": [
                "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                "12",
                "1372193622",
            ],
            "target_start": 0,
            "targets": 100,
        }
        for missing_key in ("target_start", "targets"):
            bad_doc = dict(base_doc)
            del bad_doc[missing_key]
            with self.assertRaises(ValueError):
                mp.build_membership_proof(bad_doc, self.chain, True, self.stream_hash)

    def test_build_membership_proof_invalid_target_field_types_and_negative(self):
        invalid_cases = [
            {"target_start": True, "targets": 100},
            {"target_start": False, "targets": 100},
            {"target_start": 0, "targets": True},
            {"target_start": 0, "targets": False},
            {"target_start": "0", "targets": 100},
            {"target_start": 0, "targets": "100"},
            {"target_start": None, "targets": 100},
            {"target_start": 0, "targets": None},
            {"target_start": 1.5, "targets": 100},
            {"target_start": 0, "targets": 1.5},
            {"target_start": -1, "targets": 100},
            {"target_start": 0, "targets": -1},
        ]
        for overrides in invalid_cases:
            bad_doc = {
                "identity": [
                    "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                    "12",
                    "1372193622",
                ],
                **overrides,
            }
            with self.assertRaises(ValueError):
                mp.build_membership_proof(bad_doc, self.chain, True, self.stream_hash)
        
    def test_build_membership_proof_zero_targets_allowed(self):
        doc = {
            "identity": [
                "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                "12",
                "1372193622",
            ],
            "target_start": 0,
            "targets": 0,
        }
        proof_obj = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        self.assertEqual(proof_obj["article"]["targets"]["start"], 0)
        self.assertEqual(proof_obj["article"]["targets"]["count"], 0)
        self.assertEqual(proof_obj["article"]["targets"]["end"], 0)

    def test_main_malformed_row_exits_nonzero(self):
        bad_doc = {
            "identity": [
                "859cf6cc1d13007d165025247cacaf463ff8a4ad700b19e476f7626e24169116",
                "12",
                "1372193622",
            ],
            "target_start": -1,
            "targets": 100,
        }
        bad_docs = self.wiki_dir / "documents.jsonl"
        bad_content = json.dumps(bad_doc) + "\n"
        bad_docs.write_text(bad_content, encoding="utf-8")
        bad_bytes = bad_docs.read_bytes()

        stream_path = self.wiki_dir / "stream.json"
        stream_data = json.loads(stream_path.read_text(encoding="utf-8"))
        stream_data["documents"] = 1
        stream_data["files"][0]["bytes"] = len(bad_bytes)
        stream_data["files"][0]["sha256"] = hashlib.sha256(bad_bytes).hexdigest()
        stream_bytes = json.dumps(stream_data).encode("utf-8")
        stream_path.write_bytes(stream_bytes)

        chain_entry_0 = dict(self.chain[0])
        chain_entry_0["data"] = {
            **chain_entry_0["data"],
            "wikipedia": hashlib.sha256(stream_bytes).hexdigest(),
        }
        chain_lines = [json.dumps(chain_entry_0, sort_keys=True)]
        prev_entry = chain_entry_0
        for i in range(1, len(self.chain)):
            entry = dict(self.chain[i])
            entry["previous"] = hashlib.sha256(
                json.dumps(prev_entry, sort_keys=True).encode()
            ).hexdigest()
            chain_lines.append(json.dumps(entry, sort_keys=True))
            prev_entry = entry
        (self.run_dir / "chain.jsonl").write_text(
            "\n".join(chain_lines) + "\n", encoding="utf-8"
        )

        argv = [
            "proof.py",
            "--run",
            str(self.run_dir),
            "--data",
            str(self.data_dir),
            "--article",
            "12",
            "--no-anchor",  # this run has no anchor.json; the row check is what's tested
        ]
        with mock.patch("sys.argv", argv), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                mp.main()

        self.assertNotEqual(ctx.exception.code, 0)
        self.assertIn("invalid proof input", str(ctx.exception.code))
        self.assertIn("target_start", str(ctx.exception.code))

    # main() must tie the chain to its anchor, as `ovl.py verify` does (#397).

    def write_anchor(self, chain):
        (self.run_dir / "anchor.json").write_text(
            json.dumps({"chain_entries": len(chain), "chain_head_sha256": link(chain[-1])}),
            encoding="utf-8",
        )

    def run_main(self, *extra):
        argv = ["proof.py", "--data", str(self.data_dir), "--run", str(self.run_dir),
                "--article", "12", *extra]
        out, err = StringIO(), StringIO()
        with mock.patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err):
            mp.main()
        return json.loads(out.getvalue()), err.getvalue()

    def test_main_anchored_chain_passes(self):
        self.write_anchor(self.chain)
        proof, err = self.run_main("--no-timestamps")
        self.assertEqual(proof["membership_status"], "trained")
        self.assertEqual(proof["anchor"]["chain_entries"], 3)
        self.assertEqual(proof["anchor"]["chain_head_sha256"], link(self.chain[-1]))
        self.assertIsNone(proof["anchor"]["timestamps"])
        self.assertIn("chain head MATCH (3 entries)", err)

    def test_main_rewritten_chain_fails(self):
        # Anchor the honest chain, then rewrite entry 0 to exclude page 12 and recompute every link.
        # read_chain() and the data commitment both still pass; only the anchor can catch this.
        self.write_anchor(self.chain)
        forged = json.loads(json.dumps(self.chain))
        forged[0]["control"]["exclude"] = {"wikipedia": [[0, 9037]]}
        for i in range(1, len(forged)):
            forged[i]["previous"] = link(forged[i - 1])
        (self.run_dir / "chain.jsonl").write_text(
            "\n".join(json.dumps(e, sort_keys=True) for e in forged) + "\n", encoding="utf-8"
        )
        mp.read_chain(self.run_dir)  # the links alone don't show the rewrite
        with self.assertRaisesRegex(SystemExit, "chain head differs"):
            self.run_main("--no-timestamps")

    def test_main_missing_anchor_fails_closed(self):
        with self.assertRaisesRegex(SystemExit, "not found.*--no-anchor"):
            self.run_main("--no-timestamps")

    def test_main_no_anchor_opt_out_warns(self):
        proof, err = self.run_main("--no-anchor")
        self.assertEqual(proof["membership_status"], "trained")
        self.assertIsNone(proof["anchor"])
        self.assertIn("WARNING: --no-anchor", err)

    def test_main_no_anchor_still_checks_existing_anchor(self):
        # --no-anchor only allows a run without anchor.json; it must not skip a mismatching one.
        self.write_anchor(self.chain[:2])
        with self.assertRaisesRegex(SystemExit, "chain head differs"):
            self.run_main("--no-anchor", "--no-timestamps")
        self.write_anchor(self.chain)
        proof, err = self.run_main("--no-anchor", "--no-timestamps")
        self.assertEqual(proof["anchor"]["chain_entries"], 3)
        self.assertNotIn("WARNING: --no-anchor", err)

    def test_main_verify_cmd_uses_the_same_anchor(self):
        self.write_anchor(self.chain)
        with mock.patch("ovl.check_anchor_timestamps", return_value={"freetsa": "t"}):
            proof, _ = self.run_main()
        self.assertTrue(proof["segment_details"][0]["verify_cmd"].endswith(f"--segment {proof['segments'][0]}"))
        proof, _ = self.run_main("--no-timestamps")
        self.assertTrue(proof["segment_details"][0]["verify_cmd"].endswith(
            f"--segment {proof['segments'][0]} --no-timestamps"))
        os.rename(self.run_dir / "anchor.json", self.root / "other anchor.json")
        proof, _ = self.run_main("--anchor", str(self.root / "other anchor.json"), "--no-timestamps")
        self.assertTrue(proof["segment_details"][0]["verify_cmd"].endswith(
            f"--anchor='{self.root / 'other anchor.json'}' --no-timestamps"))
        proof, _ = self.run_main("--no-anchor")
        self.assertTrue(proof["segment_details"][0]["verify_cmd"].endswith("--no-anchor"))

    def test_main_verify_cmd_missing_anchor_has_no_timestamp_flag(self):
        # No anchor.json: the proof and its verify commands carry --no-anchor alone, as there is
        # nothing to timestamp, and the proof records "anchor": null.
        proof, _ = self.run_main("--no-anchor", "--no-timestamps")
        self.assertIsNone(proof["anchor"])
        self.assertTrue(proof["segment_details"][0]["verify_cmd"].endswith(
            f"--segment {proof['segments'][0]} --no-anchor"))

    def test_main_verify_cmd_parses_as_the_same_verify_options(self):
        # Each generated command must be accepted by `ovl.py verify` with the proof's own choices.
        import ovl
        anchor_path = self.root / "other anchor.json"
        cases = [((), True, None, False, False),
                 (("--no-timestamps",), True, None, False, True),
                 (("--anchor", str(anchor_path)), "move", str(anchor_path), False, False),
                 (("--anchor", str(anchor_path), "--no-timestamps"), "move", str(anchor_path), False, True),
                 (("--no-anchor",), False, None, True, False),
                 (("--no-anchor", "--no-timestamps"), False, None, True, False)]
        for flags, anchored, want_anchor, want_no_anchor, want_no_ts in cases:
            with self.subTest(flags=flags):
                for f in (self.run_dir / "anchor.json", anchor_path):
                    f.unlink(missing_ok=True)
                if anchored:
                    self.write_anchor(self.chain)
                if anchored == "move":
                    os.rename(self.run_dir / "anchor.json", anchor_path)
                with mock.patch("ovl.check_anchor_timestamps", return_value={"freetsa": "t"}):
                    proof, _ = self.run_main(*flags)
                argv = shlex.split(proof["segment_details"][0]["verify_cmd"])[2:]  # drop "python ovl.py"
                with mock.patch.object(sys, "argv", ["ovl.py", *argv]), \
                        mock.patch.object(ovl, "cmd_verify") as verify:
                    ovl.main()
                seen = vars(verify.call_args.args[0])
                self.assertEqual((seen["anchor"], seen["no_anchor"], seen["no_timestamps"]),
                                 (want_anchor, want_no_anchor, want_no_ts))

    def test_main_verify_cmd_keeps_dash_prefixed_anchor(self):
        # "--anchor -custom.json" would be rejected by verify's parser; "--anchor=-custom.json" is not.
        self.write_anchor(self.chain)
        os.rename(self.run_dir / "anchor.json", self.root / "-custom.json")
        cwd = os.getcwd()
        os.chdir(self.root)
        try:
            proof, _ = self.run_main("--anchor=-custom.json", "--no-timestamps")
        finally:
            os.chdir(cwd)
        self.assertIn(" --anchor=-custom.json ", proof["segment_details"][0]["verify_cmd"])

    def test_main_explicit_anchor_path(self):
        self.write_anchor(self.chain[:2])  # anchor of an older head: must not match
        os.rename(self.run_dir / "anchor.json", self.root / "other-anchor.json")
        with self.assertRaisesRegex(SystemExit, "chain head differs"):
            self.run_main("--anchor", str(self.root / "other-anchor.json"), "--no-timestamps")

    def test_main_anchor_and_no_anchor_are_exclusive(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as e:
            self.run_main("--anchor", "a.json", "--no-anchor")
        self.assertEqual(e.exception.code, 2)

    def test_main_checks_timestamps_by_default(self):
        self.write_anchor(self.chain)
        with mock.patch("ovl.check_anchor_timestamps", return_value={"freetsa": "t"}) as ts:
            proof, _ = self.run_main()
        ts.assert_called_once()
        self.assertEqual(proof["anchor"]["timestamps"], {"freetsa": "t"})

    def test_main_failed_timestamps_fail(self):
        self.write_anchor(self.chain)
        with mock.patch("ovl.check_anchor_timestamps", side_effect=SystemExit("timestamp does not verify")):
            with self.assertRaisesRegex(SystemExit, "does not verify"):
                self.run_main()

    def test_find_articles_batch(self):
        found = mp.find_articles(self.data_dir, {"12", "39", "nonexistent"})
        self.assertEqual(set(found.keys()), {"12", "39"})
        self.assertEqual(found["12"]["identity"][1], "12")
        self.assertEqual(found["39"]["identity"][1], "39")

    def test_verify_proof_trained_success(self):
        doc = mp.find_article(self.data_dir, "12")
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        ok, msg = mp.verify_proof(proof, self.chain)
        self.assertTrue(ok)
        self.assertIn("chain links and segment entries", msg)

    def test_rejects_changed_anchor_and_malformed_exclusions(self):
        proof = mp.build_membership_proof(self.docs[0], self.chain, True, self.stream_hash)
        anchor = {"chain_entries": len(self.chain), "chain_head_sha256": link(self.chain[-1])}
        proof["anchor"] = dict(anchor, chain_head_sha256="0" * 64)
        self.assertFalse(mp.verify_proof(proof, self.chain, anchor)[0])
        proof["anchor"] = anchor
        self.assertTrue(mp.verify_proof(proof, self.chain, anchor)[0])
        for ranges in (None, [[1]], [[True, 2]], [[0, -1]]):
            chain = json.loads(json.dumps(self.chain))
            chain[-1]["control"]["exclude"] = {"wikipedia": ranges}
            with self.assertRaisesRegex(SystemExit, "malformed exclusion"):
                mp._exclusion_proof(chain, 0, 1)

    def test_missing_commitments_cannot_verify(self):
        proof = mp.build_membership_proof(self.docs[0], self.chain, True, self.stream_hash)
        for anchor in ({}, {"chain_entries": len(self.chain)}, {"chain_head_sha256": link(self.chain[-1])}):
            self.assertFalse(mp.verify_proof(proof, self.chain, anchor)[0])
        proof["data_provenance"].pop("stream_genesis_hash")
        self.chain[0]["data"].pop("wikipedia")
        self.assertFalse(mp.verify_proof(proof, self.chain)[0])

    def test_cli_rejects_empty_or_malformed_requests(self):
        path = self.root / "bad.json"
        args = ["proof.py", "--run", str(self.run_dir), "--no-anchor", "--data", str(self.data_dir)]
        for payload, flags in [
            ([], ["--verify", str(path)]),
            ({"article": None}, ["--verify", str(path)]),
            ({}, ["--verify", str(path), "--out", str(path)]),
            ({}, ["--article", " , "]),
        ]:
            path.write_text(json.dumps(payload))
            with mock.patch.object(sys, "argv", args + flags), self.assertRaises(SystemExit) as error:
                mp.main()
            self.assertNotEqual(error.exception.code, 0)

    def test_exclusion_cannot_originate_at_progress_entry(self):
        chain = self._get_fork_chain()
        chain[1]["kind"] = "progress"
        with self.assertRaisesRegex(SystemExit, "fork"):
            mp._exclusion_proof(chain, 274560000, 274560001)

    def test_verify_proof_with_anchor_success(self):
        doc = mp.find_article(self.data_dir, "12")
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        head_sha = hashlib.sha256(json.dumps(self.chain[-1], sort_keys=True).encode()).hexdigest()
        anchor = {"chain_entries": len(self.chain), "chain_head_sha256": head_sha}
        ok, msg = mp.verify_proof(proof, self.chain, anchor)
        self.assertTrue(ok)
        self.assertIn("chain links and segment entries", msg)

    def test_verify_proof_fails_on_state_digest_mismatch(self):
        doc = mp.find_article(self.data_dir, "12")
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        proof["segment_details"][0]["boundary_start_state"] = "0" * 64
        ok, msg = mp.verify_proof(proof, self.chain)
        self.assertFalse(ok)
        self.assertIn("start state differs", msg)

    def test_verify_proof_fails_on_genesis_hash_mismatch(self):
        doc = mp.find_article(self.data_dir, "12")
        proof = mp.build_membership_proof(doc, self.chain, True, self.stream_hash)
        proof["data_provenance"]["stream_genesis_hash"] = "0" * 64
        ok, msg = mp.verify_proof(proof, self.chain)
        self.assertFalse(ok)
        self.assertIn("differs from chain genesis", msg)

    def _get_fork_chain(self):
        return [
            self.chain[0],
            {
                "index": 1,
                "kind": "fork",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 274560000,
                    "exclude": {"wikipedia": [[274560000, 2000]]},
                },
                "state": "state_fork",
                "previous": "prev_hash_1",
            },
            {
                "index": 2,
                "kind": "progress",
                "control": {
                    "phase": "wikipedia",
                    "cursor": 547313827,
                    "exclude": {"wikipedia": [[274560000, 2000]]},
                },
                "state": "state_progress",
                "previous": "prev_hash_2",
            },
        ]

    def test_verify_proof_excluded_success(self):
        doc = mp.find_article(self.data_dir, "9999")
        fork_chain = self._get_fork_chain()
        proof = mp.build_membership_proof(doc, fork_chain, True, self.stream_hash)
        self.assertEqual(proof["membership_status"], "excluded")
        ok, msg = mp.verify_proof(proof, fork_chain)
        self.assertTrue(ok)
        self.assertIn("chain links and segment entries", msg)

    def test_verify_proof_fails_on_exclusion_range_mismatch(self):
        doc = mp.find_article(self.data_dir, "9999")
        fork_chain = self._get_fork_chain()
        proof = mp.build_membership_proof(doc, fork_chain, True, self.stream_hash)
        proof["exclusion_proof"]["excluded_range"] = [0, 100]
        ok, msg = mp.verify_proof(proof, fork_chain)
        self.assertFalse(ok)
        self.assertIn("not recorded in chain entry", msg)

    def test_cli_batch_and_verify_offline(self):
        proofs_path = self.run_dir / "proofs.json"
        cmd_gen = [
            sys.executable,
            str(ROOT / "simple" / "proof.py"),
            "--data",
            str(self.data_dir),
            "--run",
            str(self.run_dir),
            "--article",
            "12,39",
            "--no-anchor",
            "--out",
            str(proofs_path),
        ]
        subprocess.run(cmd_gen, capture_output=True, text=True, check=True)
        self.assertTrue(proofs_path.is_file())
        proofs = json.loads(proofs_path.read_text(encoding="utf-8"))
        self.assertEqual(len(proofs), 2)
        self.assertEqual(proofs[0]["article"]["page_id"], "12")
        self.assertEqual(proofs[1]["article"]["page_id"], "39")

        cmd_verify = [
            sys.executable,
            str(ROOT / "simple" / "proof.py"),
            "--run",
            str(self.run_dir),
            "--no-anchor",
            "--verify",
            str(proofs_path),
        ]
        res_v = subprocess.run(cmd_verify, capture_output=True, text=True, check=True)
        self.assertNotIn("proof PASS", res_v.stdout)
        self.assertIn("supplied chain only (--no-anchor)", res_v.stdout)
        self.assertIn("page_id->targets unchecked without --data", res_v.stdout)
        self.assertEqual(res_v.stdout.count("checked chain links and segment entries"), 2)


class BatchLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "data"
        self.wiki_dir = self.data_dir / "wikipedia"
        self.wiki_dir.mkdir(parents=True)
        self.docs = [
            {"identity": ["h1", "12", "r1"], "target_start": 0, "targets": 100},
            {"identity": ["h2", "39", "r2"], "target_start": 100, "targets": 200},
            {"identity": ["h3", "99", "r3"], "target_start": 300, "targets": 150},
        ]
        (self.wiki_dir / "documents.jsonl").write_text(
            "\n".join(json.dumps(d) for d in self.docs) + "\n", encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_article_args_and_find_articles_single_pass(self):
        ids = mp.parse_article_args(["12, 39", "12", "99"])
        self.assertEqual(ids, ["12", "39", "99"])
        found = mp.find_articles(self.data_dir, set(ids) | {"missing"})
        self.assertEqual(set(found.keys()), {"12", "39", "99"})
        self.assertEqual(found["39"]["target_start"], 100)


class OfflineProofVerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_dir = self.root / "data"
        self.run_dir = self.root / "run"
        self.wiki_dir = self.data_dir / "wikipedia"
        self.wiki_dir.mkdir(parents=True)
        self.run_dir.mkdir(parents=True)

        self.docs = [
            {"identity": ["a" * 64, "12", "101"], "offset": 0, "target_start": 0, "targets": 9037, "tokens": 9037},
            {"identity": ["b" * 64, "39", "102"], "offset": 9037, "target_start": 9037, "targets": 5721, "tokens": 5721},
            {"identity": ["c" * 64, "555", "103"], "offset": 274560500, "target_start": 274560500, "targets": 272754000, "tokens": 272754000},
        ]
        doc_bytes = ("\n".join(json.dumps(d) for d in self.docs) + "\n").encode("utf-8")
        (self.wiki_dir / "documents.jsonl").write_bytes(doc_bytes)
        doc_hash = hashlib.sha256(doc_bytes).hexdigest()
        stream_bytes = json.dumps({
            "documents": len(self.docs),
            "files": [{"bytes": len(doc_bytes), "path": "documents.jsonl", "sha256": doc_hash}],
            "phase": "wikipedia",
        }).encode("utf-8")
        (self.wiki_dir / "stream.json").write_bytes(stream_bytes)
        self.stream_hash = hashlib.sha256(stream_bytes).hexdigest()

        cursors = [0, 274561003, 547313827, 800000000]
        self.chain = []
        for idx, cursor in enumerate(cursors):
            entry = {
                "index": idx,
                "kind": "initial" if idx == 0 else "progress",
                "control": {"phase": "wikipedia", "cursor": cursor},
                "state": f"{idx + 1:064x}",
                "model": f"{idx + 10:064x}",
                "previous": link(self.chain[-1]) if idx else None,
            }
            if idx == 0:
                entry["data"] = {"wikipedia": self.stream_hash}
            self.chain.append(entry)
        (self.run_dir / "chain.jsonl").write_text(
            "\n".join(json.dumps(e, sort_keys=True) for e in self.chain) + "\n", encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_article_spanning_two_boundaries_requires_complete_segment_list(self):
        doc_span = self.docs[2]
        proof = mp.build_membership_proof(doc_span, self.chain, True, self.stream_hash)
        self.assertEqual(proof["segments"], [0, 1, 2])
        self.assertEqual(
            [s["article_overlap_targets"] for s in proof["segment_details"]],
            [[274560500, 274561003], [274561003, 547313827], [547313827, 547314500]],
        )

        docs_map = {str(d["identity"][1]): d for d in self.docs}
        ok, _ = mp.verify_proof(proof, self.chain, docs=docs_map)
        self.assertTrue(ok)

        for drop_idx in (0, 1, 2):
            with self.subTest(dropped=drop_idx):
                incomplete = json.loads(json.dumps(proof))
                incomplete["segment_details"].pop(drop_idx)
                ok_bad, msg = mp.verify_proof(incomplete, self.chain, docs=docs_map)
                self.assertFalse(ok_bad)
                self.assertIn("segment_details length", msg)

                also_dropped = json.loads(json.dumps(incomplete))
                also_dropped["segments"].pop(drop_idx)
                ok_bad2, msg2 = mp.verify_proof(also_dropped, self.chain, docs=docs_map)
                self.assertFalse(ok_bad2)
                self.assertIn("do not match expected chain segments", msg2)

    def test_rejects_false_unreached_and_late_exclusion(self):
        forged_unreached = {
            "article": {"page_id": "12", "targets": {"start": 0, "end": 9037, "count": 9037}},
            "membership_status": "unreached",
            "data_provenance": {"bound_to_chain": True, "stream_genesis_hash": self.stream_hash},
            "segments": [],
            "segment_details": [],
        }
        ok, msg = mp.verify_proof(forged_unreached, self.chain)
        self.assertFalse(ok)
        self.assertIn("overlaps segments", msg)

        late_chain = [dict(e) for e in self.chain]
        late_chain[2] = {
            **late_chain[2],
            "kind": "fork",
            "control": {"phase": "wikipedia", "cursor": 547313827, "exclude": {"wikipedia": [[0, 9037]]}},
        }
        forged_excl = {
            "article": {"page_id": "12", "targets": {"start": 0, "end": 9037, "count": 9037}},
            "membership_status": "excluded",
            "data_provenance": {"bound_to_chain": True, "stream_genesis_hash": self.stream_hash},
            "segments": [],
            "segment_details": [],
            "exclusion_proof": {"at_boundary": 2, "excluded_range": [0, 9037], "fork_entry_state": late_chain[2]["state"]},
        }
        ok_excl, msg_excl = mp.verify_proof(forged_excl, late_chain)
        self.assertFalse(ok_excl)
        self.assertIn("already past the start", msg_excl)

    def test_data_binding_rejects_swapped_page_id_and_cli_reports_trust_scope(self):
        proof = mp.build_membership_proof(self.docs[0], self.chain, True, self.stream_hash)
        swapped = json.loads(json.dumps(proof))
        swapped["article"]["page_id"] = "39"

        ok_no_docs, _ = mp.verify_proof(swapped, self.chain)
        self.assertTrue(ok_no_docs)

        docs_map = {str(d["identity"][1]): d for d in self.docs}
        ok_with_docs, msg = mp.verify_proof(swapped, self.chain, docs=docs_map)
        self.assertFalse(ok_with_docs)
        self.assertIn("differs from documents.jsonl", msg)

        proof_path = self.root / "proof.json"
        proof_path.write_text(json.dumps(proof), encoding="utf-8")

        res_unanchored = subprocess.run(
            [sys.executable, str(ROOT / "simple" / "proof.py"),
             "--run", str(self.run_dir), "--no-anchor", "--verify", str(proof_path)],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("supplied chain only (--no-anchor)", res_unanchored.stdout)
        self.assertIn("page_id->targets unchecked without --data", res_unanchored.stdout)

        anchor_path = self.run_dir / "anchor.json"
        anchor_path.write_text(json.dumps({
            "chain_entries": len(self.chain),
            "chain_head_sha256": link(self.chain[-1]),
        }), encoding="utf-8")

        res_anchored = subprocess.run(
            [sys.executable, str(ROOT / "simple" / "proof.py"),
             "--run", str(self.run_dir), "--data", str(self.data_dir),
             "--no-timestamps", "--verify", str(proof_path)],
            capture_output=True, text=True, check=True,
        )
        self.assertIn(f"release anchor {anchor_path}", res_anchored.stdout)
        self.assertIn("page_id bound to --data", res_anchored.stdout)


if __name__ == "__main__":
    unittest.main()
