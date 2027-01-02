"""Tests for simple/checks.py: signed, countable segment checks.

An honest result must be accepted and counted, and every way of faking or aiming a result must be
rejected: an edited verdict, another checker's key, a segment the checker wasn't assigned, another
round or chain, a second result from the same checker, a made-up beacon.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import checks  # noqa: E402

ROUND = 1000
SIG = "ab" * 48  # a quicknet signature is 48 bytes; any bytes do for the sha256 rule
BEACON = {"round": ROUND, "randomness": hashlib.sha256(bytes.fromhex(SIG)).hexdigest(), "signature": SIG}
HAS_SSH = shutil.which("ssh-keygen") is not None


def link(entry):
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()


def write_chain(run, segments=5, salt="0"):
    run.mkdir(parents=True, exist_ok=True)
    chain, previous = [], None
    for i in range(segments + 1):
        e = {"index": i, "kind": "initial" if i == 0 else "segment", "state": f"{salt}{i}".ljust(64, "0"),
             "model": "m" * 64, "previous": previous}
        chain.append(e)
        previous = link(e)
    (run / "chain.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in chain))
    return chain


def write_report(run, chain, segments, match=True, anchor=True, timestamps=True):
    checks_ = []
    if anchor:
        checks_.append({"anchor": str(run / "anchor.json"), "match": True,
                        "timestamps": {"digicert": "t", "freetsa": "t"} if timestamps else None})
    checks_.append({"initialization": True})
    checks_ += [{"segment": [k, k + 1], "match": match} for k in segments]
    report = {"time": 1.0, "environment": {"gpu": "NVIDIA GeForce RTX 5090"}, "chain_head": chain[-1]["state"],
              "checks": checks_, "result": "PASS" if match else "FAIL"}
    with (run / "local-verifications.jsonl").open("a") as f:
        f.write(json.dumps(report, sort_keys=True) + "\n")


def run_checks(*args):
    res = subprocess.run([sys.executable, str(ROOT / "simple" / "checks.py"), *map(str, args)],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "simple")})
    return res.returncode, res.stdout + res.stderr


class AssignmentTests(unittest.TestCase):
    def test_deterministic_distinct_and_in_range(self):
        a = checks.assignment("h" * 64, "alice", BEACON["randomness"], 37, 5)
        self.assertEqual(a, checks.assignment("h" * 64, "alice", BEACON["randomness"], 37, 5))
        self.assertEqual(len(set(a)), 5)
        self.assertTrue(all(0 <= k < 37 for k in a))
        self.assertEqual(a, sorted(a))

    def test_depends_on_checker_beacon_and_chain(self):
        base = checks.assignment("h" * 64, "alice", BEACON["randomness"], 1000, 3)
        self.assertNotEqual(base, checks.assignment("h" * 64, "bob", BEACON["randomness"], 1000, 3))
        self.assertNotEqual(base, checks.assignment("h" * 64, "alice", "0" * 64, 1000, 3))
        self.assertNotEqual(base, checks.assignment("g" * 64, "alice", BEACON["randomness"], 1000, 3))

    def test_formula_is_pinned(self):
        # The assignment is a protocol: checkers and validators must compute the same segments, so
        # an optimisation must not change a single value. Recompute the documented formula directly.
        head, rand, want, i = "h" * 64, BEACON["randomness"], [], 0
        while len(want) < 3:
            k = int.from_bytes(hashlib.sha256("\0".join(["ovl-check/1", head, "alice", rand, str(i)]).encode()).digest(),
                               "big") % 37
            want += [k] if k not in want else []
            i += 1
        self.assertEqual(checks.assignment(head, "alice", rand, 37, 3), sorted(want))

    def test_count_is_capped_at_the_number_of_segments(self):
        self.assertEqual(checks.assignment("h" * 64, "alice", BEACON["randomness"], 4, 10), [0, 1, 2, 3])

    def test_covers_segments_roughly_uniformly(self):
        hits = [0] * 10
        for i in range(2000):
            hits[checks.assignment("h" * 64, f"user{i}", BEACON["randomness"], 10)[0]] += 1
        self.assertTrue(all(150 < h < 250 for h in hits), hits)


class BeaconTests(unittest.TestCase):
    def test_accepts_the_real_quicknet_round_1000(self):
        # Served by https://api.drand.sh/<QUICKNET>/public/1000: randomness is sha256(signature).
        real = {"round": 1000,
                "randomness": "fe290beca10872ef2fb164d2aa4442de4566183ec51c56ff3cd603d930e54fdd",
                "signature": "b44679b9a59af2ec876b1a6b1ad52ea9b1615fc3982b19576350f93447cb1125"
                             "e342b73a8dd2bacbe47e4b6b63ed5e39"}
        self.assertEqual(checks.parse_beacon(real, 1000)["randomness"], real["randomness"])

    def test_accepts_a_consistent_reply(self):
        b = checks.parse_beacon(BEACON, ROUND)
        self.assertEqual((b["round"], b["chain_hash"]), (ROUND, checks.QUICKNET))

    def test_rejects_made_up_randomness(self):
        with self.assertRaisesRegex(checks.Rejected, "sha256"):
            checks.parse_beacon({**BEACON, "randomness": "0" * 64}, ROUND)

    def test_rejects_another_round_and_bad_types(self):
        for bad in ({**BEACON, "round": ROUND + 1}, {**BEACON, "round": True}, {**BEACON, "randomness": 5},
                    {**BEACON, "signature": "zz"}, [BEACON]):
            with self.subTest(bad=bad), self.assertRaises(checks.Rejected):
                checks.parse_beacon(bad, ROUND)


class LoginTests(unittest.TestCase):
    def test_logins(self):
        self.assertEqual(checks.checker_login("RounakKumarAgarwal"), "rounakkumaragarwal")
        for bad in ("", "-a", "a-", "a--b", "a b", "a" * 40, "../x", 7, None):
            with self.subTest(bad=bad), self.assertRaises(checks.Rejected):
                checks.checker_login(bad)


@unittest.skipUnless(HAS_SSH, "ssh-keygen not installed")
class SignValidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.run = self.tmp / "run"
        self.chain = write_chain(self.run)
        self.beacon = self.tmp / "beacon.json"
        self.beacon.write_text(json.dumps(BEACON))
        self.signers = self.tmp / "allowed_signers"
        self.keys = {}
        for login in ("alice", "bob", "carol"):
            key = self.tmp / f"{login}_key"
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
            self.keys[login] = key
        self.signers.write_text("".join(
            f'{login} namespaces="{checks.NAMESPACE}" {Path(str(k) + ".pub").read_text()}' for login, k in self.keys.items()))

    def assigned(self, login, count=1):
        return checks.assignment(link(self.chain[-1]), login, BEACON["randomness"], len(self.chain) - 1, count)

    def sign(self, login, out, key=None, **report):
        write_report(self.run, self.chain, self.assigned(login), **report)
        return run_checks("sign", "--run", self.run, "--checker", login, "--round", ROUND, "--beacon", self.beacon,
                          "--key", key or self.keys[login], "--out", out)

    def validate(self, *results, rnd=ROUND, beacon=None):
        return run_checks("validate", "--run", self.run, "--round", rnd, "--beacon", beacon or self.beacon,
                          "--allowed-signers", self.signers, *results)

    def test_assign_prints_the_assignment(self):
        rc, out = run_checks("assign", "--run", self.run, "--checker", "Alice", "--round", ROUND, "--beacon", self.beacon)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.split(), [str(k) for k in self.assigned("alice")])

    def test_non_positive_count_or_round_is_refused(self):
        for args in (("--count", 0), ("--count", -2), ("--round", 0)):
            with self.subTest(args=args):
                base = {"--round": ROUND, "--count": 1}
                base[args[0]] = args[1]
                rc, out = run_checks("assign", "--run", self.run, "--checker", "alice", "--beacon", self.beacon,
                                     *[x for kv in base.items() for x in kv])
                self.assertEqual(rc, 2, out)
                self.assertIn("must be a positive integer", out)

    def test_honest_results_are_accepted_and_counted(self):
        a, b = self.tmp / "a.json", self.tmp / "b.json"
        self.assertEqual(self.sign("alice", a)[0], 0)
        self.assertEqual(self.sign("bob", b)[0], 0)
        rc, out = self.validate(a, b)
        self.assertEqual(rc, 0, out)
        self.assertIn("2 accepted from 2 checkers, 0 rejected", out)

    def test_signed_mismatch_is_accepted_and_reported(self):
        a = self.tmp / "a.json"
        self.assertEqual(self.sign("alice", a, match=False)[0], 0)
        rc, out = self.validate(a)
        self.assertEqual(rc, 2, out)
        self.assertIn("MISMATCH reported by: alice", out)

    def test_edited_verdict_is_rejected(self):
        a = self.tmp / "a.json"
        self.sign("alice", a, match=False)
        record = json.loads(a.read_text())
        record["segments"][0]["match"] = True
        a.write_text(json.dumps(record))
        rc, out = self.validate(a)
        self.assertEqual(rc, 1, out)
        self.assertIn("signature does not verify", out)

    def test_result_signed_with_another_checkers_key_is_rejected(self):
        a = self.tmp / "a.json"
        self.assertEqual(self.sign("alice", a, key=self.keys["bob"])[0], 0)  # signing can't tell
        rc, out = self.validate(a)
        self.assertEqual(rc, 1, out)
        self.assertIn("signature does not verify for alice", out)

    def test_unlisted_checker_is_rejected(self):
        a = self.tmp / "a.json"
        self.sign("alice", a)
        self.signers.write_text(self.signers.read_text().replace("alice ", "mallory "))
        rc, out = self.validate(a)
        self.assertEqual(rc, 1, out)

    def test_a_segment_the_checker_was_not_assigned_is_rejected(self):
        a = self.tmp / "a.json"
        self.sign("alice", a)
        record = json.loads(a.read_text())
        other = next(k for k in range(len(self.chain) - 1) if k not in self.assigned("alice"))
        record["segments"] = [{"segment": other, "match": True}]
        a.write_text(json.dumps(record))
        rc, out = self.validate(a)
        self.assertEqual(rc, 1, out)
        self.assertIn("was assigned", out)

    def test_sign_refuses_without_a_report_for_the_assigned_segments(self):
        other = next(k for k in range(len(self.chain) - 1) if k not in self.assigned("alice"))
        write_report(self.run, self.chain, [other])
        rc, out = run_checks("sign", "--run", self.run, "--checker", "alice", "--round", ROUND, "--beacon", self.beacon,
                             "--key", self.keys["alice"], "--out", self.tmp / "a.json")
        self.assertEqual(rc, 1, out)
        self.assertIn("recomputed exactly", out)
        self.assertFalse((self.tmp / "a.json").exists())

    def test_sign_refuses_a_report_without_the_anchor_or_its_timestamps(self):
        for kwargs, msg in (({"anchor": False}, "no anchor check"), ({"timestamps": False}, "--no-timestamps")):
            with self.subTest(kwargs=kwargs):
                (self.run / "local-verifications.jsonl").unlink(missing_ok=True)
                rc, out = self.sign("alice", self.tmp / "a.json", **kwargs)
                self.assertEqual(rc, 1, out)
                self.assertIn(msg, out)

    def test_another_round_is_rejected(self):
        a = self.tmp / "a.json"
        self.sign("alice", a)
        sig = "cd" * 48
        other = self.tmp / "other.json"
        other.write_text(json.dumps({"round": ROUND + 1, "signature": sig,
                                     "randomness": hashlib.sha256(bytes.fromhex(sig)).hexdigest()}))
        rc, out = self.validate(a, rnd=ROUND + 1, beacon=other)
        self.assertEqual(rc, 1, out)
        self.assertIn("not drand quicknet round", out)

    def test_another_chain_is_rejected(self):
        a = self.tmp / "a.json"
        self.sign("alice", a)
        write_chain(self.run, salt="9")
        rc, out = self.validate(a)
        self.assertEqual(rc, 1, out)
        self.assertIn("different chain head", out)

    def test_second_result_from_the_same_checker_is_rejected(self):
        a, a2 = self.tmp / "a.json", self.tmp / "a2.json"
        self.sign("alice", a)
        self.sign("alice", a2)
        rc, out = self.validate(a, a2)
        self.assertEqual(rc, 1, out)
        self.assertIn("already has a result", out)
        self.assertIn("1 accepted from 1 checkers, 1 rejected", out)

    def test_extra_or_missing_fields_are_rejected(self):
        a = self.tmp / "a.json"
        self.sign("alice", a)
        record = json.loads(a.read_text())
        for bad in ({**record, "note": "x"}, {k: v for k, v in record.items() if k != "beacon"}):
            with self.subTest(keys=sorted(bad)):
                a.write_text(json.dumps(bad))
                rc, out = self.validate(a)
                self.assertEqual(rc, 1, out)
                self.assertIn("wrong fields", out)

    def test_malformed_files_are_rejected_without_stopping_the_batch(self):
        # A bad file must give REJECT and let the later files still be checked and counted.
        good = self.tmp / "good.json"
        self.sign("alice", good)
        record = json.loads(good.read_text())
        non_ascii = self.tmp / "non_ascii.json"
        non_ascii.write_text(json.dumps({**record, "signature": record["signature"] + "\u00e9"}), encoding="utf-8")
        deep = self.tmp / "deep.json"
        deep.write_text("[" * 200000 + "]" * 200000)
        rc, out = self.validate(non_ascii, deep, good)
        self.assertEqual(rc, 1, out)
        self.assertNotIn("Traceback", out)
        self.assertRegex(out, r"REJECT .*non_ascii\.json: signature is not an SSH signature")
        self.assertRegex(out, r"REJECT .*deep\.json: unreadable")
        self.assertRegex(out, r"ACCEPT .*good\.json")
        self.assertIn("1 accepted from 1 checkers, 2 rejected", out)

    def test_sign_does_not_overwrite_an_existing_file(self):
        a = self.tmp / "a.json"
        a.write_text("keep")
        rc, out = self.sign("alice", a)
        self.assertEqual(rc, 1, out)
        self.assertEqual(a.read_text(), "keep")


class ChainTests(unittest.TestCase):
    def test_broken_link_stops(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            chain = write_chain(run)
            chain[2]["state"] = "x" * 64
            (run / "chain.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
            with self.assertRaisesRegex(checks.Rejected, "broken at entry 3"):
                checks.read_chain(run)


if __name__ == "__main__":
    unittest.main()
