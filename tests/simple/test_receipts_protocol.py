"""Offline CPU tests for Item 6 M2-M3 check receipt registration, scheduling, verification, and ledger reporting."""
import base64
import calendar
import collections
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import beacon  # noqa: E402
import receipt  # noqa: E402
import receipts_report  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"
ROUNDS = json.loads((FIX / "drand_quicknet_rounds.json").read_text(encoding="utf-8"))
SIG = {int(r): v["signature"] for r, v in ROUNDS["rounds"].items()}
MAIN_TIME = calendar.timegm((2026, 10, 20, 14, 38, 43))
FORK_TIME = calendar.timegm((2026, 10, 31, 14, 28, 0))
REG_TIME = "2026-11-09T08:30:00Z"
REPO = "https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/302#issuecomment-"
PULL = "https://github.com/AOSSIE-Org/OpenVerifiableLLM/pull/"
SCHEMA_REPORT_KEYS = {"source", "release", "segments", "keys", "rejected", "independent_match_segments",
                      "disputes", "independent_match_draws", "p_detect_one_forged"}
SCHEMA_KEY_KEYS = {"key_fp", "handle_claim", "independent", "registered", "R0", "k", "m", "checks"}
SCHEMA_CHECK_KEYS = {"j", "round", "status", "segments", "url"}


def resign(env, key, change):
    body = json.loads(base64.b64decode(env["payload"]))
    change(body)
    return receipt.seal(key, env["payloadType"], body)


class World:
    """In-memory mirror of GitHub registration PRs, issue comments, keys, and local-verifications."""

    def __init__(self, tmp, anchor=FIX / "simple-run-anchor.json", anchor_time=MAIN_TIME):
        self.tmp, self.anchor, self.anchor_time = Path(tmp), Path(anchor), anchor_time
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.release = receipt.release_of(self.anchor)
        self.posts, self.n = {}, 0
        self.rounds_file = self.tmp / "rounds.json"
        self.rounds_file.write_text(json.dumps({str(k): v for k, v in SIG.items()}), encoding="utf-8")
        self.posts_file = self.tmp / "posts.json"
        self.save()

    def save(self):
        self.posts_file.write_text(json.dumps(self.posts), encoding="utf-8")

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = receipt.main([str(x) for x in args])
        return code, out.getvalue(), err.getvalue()

    def common(self):
        return ("--anchor", self.anchor, "--anchor-time", self.anchor_time,
                "--posts", self.posts_file, "--rounds", self.rounds_file)

    def key(self, name):
        p = self.tmp / f"{name}.key"
        code, _, err = self.cli("keygen", "--out", p, "--allow-in-repo")
        assert code == 0, err
        return p, receipt.load_key(p)

    def merge(self, env, when=REG_TIME, files=None, base="main", merged=True, content=None):
        self.n += 1
        url = f"{PULL}{self.n}"
        name = f"checkers/{env['signatures'][0]['keyid']}.json" if isinstance(env, dict) and env.get("signatures") else "checkers/bad.json"
        self.posts[url] = {"merged": merged, "merged_at": when, "base_ref": base,
                           "files": [{"filename": name, "status": "added"}] if files is None else files,
                           "content": json.dumps(env) if content is None else content}
        self.save()
        return url

    def registration_envelope(self, keypath, k=1, m=3):
        code, out, err = self.cli("register", "--key", keypath, "--k", k, "--m", m, "--anchor", self.anchor, "--anchor-time", self.anchor_time)
        assert code == 0, err
        return json.loads(out)

    def register(self, keypath, k=1, m=3, when=REG_TIME):
        return self.merge(self.registration_envelope(keypath, k, m), when)

    def post(self, env, when, issue="302", edited=None):
        self.n += 1
        url = f"https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/{issue}#issuecomment-{self.n}"
        self.posts[url] = {"created_at": when, "updated_at": edited or when,
                           "issue_url": f"https://api.github.com/repos/AOSSIE-Org/OpenVerifiableLLM/issues/{issue}",
                           "body": f"check result\n\n```json\n{json.dumps(env)}\n```\n"}
        self.save()
        return url

    def report(self, segs, match=True):
        self.n += 1
        p = self.tmp / f"rep-{self.n}.json"
        line = {"result": "PASS" if match else "FAIL", "chain_head": self.release["chain_head_sha256"],
                "time": calendar.timegm((2026, 11, 9, 8, 59, 0)),
                "environment": {"gpu": "NVIDIA GeForce RTX 5090", "torch": "2.10.0"},
                "checks": [{"initialization": True}] + [{"segment": [s, s + 1], "match": match} for s in segs]}
        p.write_text(json.dumps(line) + "\n", encoding="utf-8")
        return p

    def derive(self, reg, j):
        code, out, err = self.cli("derive", "--registration", reg, "--j", j, "--quiet", *self.common())
        assert code == 0, err
        return [int(x) for x in out.split()]

    def outcome(self, reg, keypath, j, previous=None, match=True, when="2026-11-09T09:00:00Z", abandon=False):
        prev = ["--previous", previous] if previous else []
        with mock.patch("time.time", return_value=float(calendar.timegm((2026, 11, 9, 8, 59, 30)))):
            if abandon:
                code, out, err = self.cli("abandon", "--registration", reg, "--j", j, "--key", keypath,
                                          "--reason", "pod out of memory", *prev, *self.common())
            else:
                rep = self.report(self.derive(reg, j), match)
                code, out, err = self.cli("sign", "--registration", reg, "--j", j, "--key", keypath,
                                          "--report", rep, *prev, *self.common())
        assert code == 0, err
        return self.post(json.loads(out), when), json.loads(out)

    def verify(self, url):
        return self.cli("verify", url, *self.common())


class TestBeaconIntegration(unittest.TestCase):
    def test_recorded_rounds_verify_and_round_anchor_vectors(self):
        for r, v in ROUNDS["rounds"].items():
            rand, _ = beacon.verify_round(int(r), v["signature"])
            self.assertEqual(rand.hex(), v["randomness"])
        self.assertEqual(beacon.next_round(MAIN_TIME), 33234587)
        # Fork anchor time is the exact start of round 33,551,172 -> first round after it is 33,551,173
        self.assertEqual(beacon.round_time(33551172), FORK_TIME)
        self.assertEqual(beacon.round_at(FORK_TIME), 33551172)
        self.assertEqual(beacon.next_round(FORK_TIME), 33551173)
        self.assertEqual(receipt.gentime("Oct 20 14:38:43 2026 GMT"), MAIN_TIME)
        self.assertEqual(receipt.gentime("Oct 31 14:28:00.5 2026 GMT"), FORK_TIME + 1)
        with self.assertRaises(receipt.Invalid):
            receipt.gentime("?")


class TestSelection(unittest.TestCase):
    def test_known_answer_and_chi_square_uniformity(self):
        seed = receipt.seed_for(bytes(32), "00" * 32, "11" * 32, 1)
        self.assertEqual(receipt.select(seed, 37, 1), receipt.select(seed, 37, 1))
        three = receipt.select(seed, 37, 3)
        self.assertEqual(len(set(three)), 3)
        self.assertTrue(all(0 <= s < 37 for s in three))
        self.assertNotEqual(receipt.seed_for(bytes(32), "00" * 32, "11" * 32, 2), seed)
        n, t = 37, 37000
        counts = collections.Counter(receipt.select(receipt.seed_for(bytes(32), "00" * 32, f"{i:064x}", 1), n, 1)[0]
                                     for i in range(t))
        chi2 = sum((counts[s] - t / n) ** 2 / (t / n) for s in range(n))
        self.assertLess(chi2, 59.0)


class TestReceiptsProtocol(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.w = World(self._tmp.name)
        self.keypath, self.key = self.w.key("a")
        self.reg = self.w.register(self.keypath)

    def tearDown(self):
        self._tmp.cleanup()

    def assertFails(self, url, text):
        code, out, err = self.w.verify(url)
        self.assertEqual(code, 1, out)
        self.assertIn(text, err)

    def test_schedule_and_honest_sequence(self):
        code, out, _ = self.w.cli("schedule", "--registration", self.reg, *self.w.common())
        s = json.loads(out)
        self.assertEqual(s["R0"], ROUNDS["R0"])
        self.assertEqual([v["round"] for v in s["rounds"].values()], [ROUNDS["R0"] + j for j in (1, 2, 3)])
        u1, _ = self.w.outcome(self.reg, self.keypath, 1)
        u2, _ = self.w.outcome(self.reg, self.keypath, 2, previous=u1, match=False)
        for url, kind in ((u1, "MATCH"), (u2, "MISMATCH")):
            code, out, err = self.w.verify(url)
            self.assertEqual(code, 0, err)
            res = json.loads(out)
            self.assertEqual({r["outcome"] for r in res["results"]}, {kind})
            self.assertEqual(res["verdict"], "VALID")

    def test_registration_before_anchor_fails_on_main_and_fork(self):
        for anchor, t_iso, name in ((FIX / "simple-run-anchor.json", "2026-10-20T14:38:43Z", MAIN_TIME),
                                    (FIX / "fork-anchor.json", "2026-10-31T14:28:00Z", FORK_TIME)):
            w = World(self.w.tmp / f"sub-{name}", anchor=anchor, anchor_time=name)
            kp, _ = w.key("k")
            reg = w.register(kp, when=t_iso)  # equal to anchor time, not strictly after
            code, _, err = w.cli("schedule", "--registration", reg, *w.common())
            self.assertEqual(code, 1)
            self.assertIn("not after the anchor time", err)

    def test_registration_checks_single_file_key_time_source_and_registry(self):
        env = self.w.registration_envelope(self.keypath)
        for files in ([], [{"filename": "simple/ovl.py", "status": "modified"}],
                      [{"filename": "checkers/" + "0" * 64 + ".json", "status": "added"}],
                      [{"filename": "keys/a.json", "status": "added"}]):
            code, _, err = self.w.cli("schedule", "--registration", self.w.merge(env, REG_TIME, files=files), *self.w.common())
            self.assertEqual(code, 1)
            self.assertRegex(err, "checkers/|not the key_fp")
        # Git author date time_source rejected in receipt
        _, o1 = self.w.outcome(self.reg, self.keypath, 1)
        def bad_src(b):
            b["predicate"]["challenge"]["registration"]["time_source"] = "git.commit.author_date"
        self.assertFails(self.w.post(resign(o1, self.key, bad_src), "2026-11-09T09:01:00Z"), "does not match the published registration")

    def test_live_reader_rejects_deleted_or_edited_registration_without_404(self):
        name = f"checkers/{'a' * 64}.json"
        api = "https://api.github.com/repos/AOSSIE-Org/OpenVerifiableLLM"
        for status in ("removed", "modified"):
            replies = {f"{api}/pulls/8": {"merged": True, "merged_at": REG_TIME, "base": {"ref": "main"}, "merge_commit_sha": "def"},
                       f"{api}/pulls/8/files?per_page=100&page=1": [{"filename": name, "status": status}]}
            with self.subTest(status=status), mock.patch.object(receipt.Posts, "_get", side_effect=lambda u, raw=False, r=replies: r[u]):
                with self.assertRaisesRegex(receipt.Invalid, "must add exactly one file"):
                    receipt.Posts().registration(PULL + "8")

    def test_round_R0_timing_forged_beacon_and_segment_checks(self):
        _, env = self.w.outcome(self.reg, self.keypath, 1)
        for r in (ROUNDS["R0"], ROUNDS["R0"] + 2):
            def move(b, r=r):
                b["predicate"]["challenge"]["round"] = r
                b["predicate"]["challenge"]["signature"] = SIG[r]
            self.assertFails(self.w.post(resign(env, self.key, move), "2026-11-09T09:01:00Z"), "R0 + j")
        def shift(b): b["predicate"]["challenge"]["R0"] -= 1
        self.assertFails(self.w.post(resign(env, self.key, shift), "2026-11-09T09:01:00Z"), "R0 + j")
        def forge(b):
            s = bytearray.fromhex(b["predicate"]["challenge"]["signature"]); s[-1] ^= 1
            b["predicate"]["challenge"]["signature"] = bytes(s).hex()
        bad_url = self.w.post(resign(env, self.key, forge), "2026-11-09T09:01:00Z")
        self.assertFails(bad_url, "differs from the recorded round")
        with self.assertRaisesRegex(receipt.Invalid, "drand round|not verified"):
            receipt.verify(bad_url, receipt.Posts(self.w.posts), self.w.release, MAIN_TIME, rounds=None)
        early = receipt.iso(beacon.round_time(ROUNDS["R0"] + 1) - 1)
        self.assertFails(self.w.post(env, early), "before its drand round")
        def alter_seg(b):
            s = b["predicate"]["results"][0]["segment"][0]
            b["predicate"]["results"][0]["segment"] = [(s + 1) % 37, (s + 1) % 37 + 1]
        self.assertFails(self.w.post(resign(env, self.key, alter_seg), "2026-11-09T09:01:00Z"), "drawn segments")

    def test_gaps_previous_hash_abandoned_edited_and_comment_rules(self):
        u1, _ = self.w.outcome(self.reg, self.keypath, 1)
        code, _, err = self.w.cli("abandon", "--registration", self.reg, "--j", 2, "--key", self.keypath, "--reason", "x", *self.w.common())
        self.assertIn("needs the URL of outcome 1", err)
        code, _, err = self.w.cli("abandon", "--registration", self.reg, "--j", 3, "--key", self.keypath, "--reason", "x", "--previous", u1, *self.w.common())
        self.assertIn("is not outcome 2", err)
        for j in (4, 0):
            code, _, err = self.w.cli("derive", "--registration", self.reg, "--j", j, *self.w.common())
            self.assertIn("outside 1..m", err)
        u2, env2 = self.w.outcome(self.reg, self.keypath, 2, previous=u1, abandon=True)
        code, out, err = self.w.verify(u2)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["results"][0]["segment"][0], self.w.derive(self.reg, 2)[0])
        def bad_prev(b): b["predicate"]["challenge"]["previous_outcome"]["sha256"] = "0" * 64
        self.assertFails(self.w.post(resign(env2, self.key, bad_prev), "2026-11-09T09:02:00Z"), "previous_outcome")
        _, env1 = self.w.outcome(self.reg, self.keypath, 1)
        self.assertFails(self.w.post(env1, "2026-11-09T09:01:00Z", edited="2026-11-09T10:00:00Z"), "edited")
        w2 = World(self._tmp.name)
        kp2, k2 = w2.key("c")
        r2 = w2.register(kp2, k=2, m=1)
        _, mix_env = w2.outcome(r2, kp2, 1)
        def mix(b): b["predicate"]["results"][1]["outcome"] = "ABANDONED"
        self.assertIn("mixed", w2.verify(w2.post(resign(mix_env, k2, mix), "2026-11-09T09:01:00Z"))[2])


class TestReport(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.w = World(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_report(self, independent=(), now=None):
        rounds = {str(k): v for k, v in SIG.items()}
        return receipts_report.report(list(self.w.posts), receipt.Posts(self.w.posts), self.w.release, self.w.anchor_time,
                                      set(independent), now or calendar.timegm((2026, 11, 9, 12, 0, 0)),
                                      72 * 3600, lambda r: SIG[r], rounds=rounds)

    def test_gap_missing_abandoned_duplicate_re_reg_dispute_and_schema(self):
        a, _ = self.w.key("a")
        b, _ = self.w.key("b")
        fa = receipt.fingerprint(receipt.public_hex(receipt.load_key(a)))
        fb = receipt.fingerprint(receipt.public_hex(receipt.load_key(b)))
        ra = self.w.register(a, m=3)
        rb = self.w.register(b, m=3, when="2026-11-09T08:30:01Z")
        a1, _ = self.w.outcome(ra, a, 1)
        self.w.outcome(ra, a, 2, previous=a1, abandon=True)
        self.w.outcome(ra, a, 2, previous=a1)  # duplicate j=2
        self.w.outcome(rb, b, 1)
        out = self.run_report(independent={fa})
        self.assertEqual(set(out), SCHEMA_REPORT_KEYS)
        for k in out["keys"]:
            self.assertEqual(set(k), SCHEMA_KEY_KEYS)
            self.assertTrue(all(set(c) == SCHEMA_CHECK_KEYS for c in k["checks"]))
        seq = {k["key_fp"]: [c["status"] for c in k["checks"]] for k in out["keys"]}
        self.assertEqual(seq[fa], ["MATCH", "ABANDONED", "PENDING"])
        self.assertEqual(seq[fb], ["MATCH", "PENDING", "PENDING"])
        self.assertEqual(len([r for r in out["rejected"] if "second outcome" in r["reason"]]), 1)
        self.assertEqual(out["independent_match_draws"], 1)
        late = self.run_report(independent={fa}, now=calendar.timegm((2026, 11, 13, 12, 0, 0)))
        checks = {k["key_fp"]: k["checks"] for k in late["keys"]}
        self.assertEqual([c["status"] for c in checks[fb]], ["MATCH", "MISSING", "MISSING"])
        self.assertEqual(checks[fb][1]["segments"], self.w.derive(rb, 2))
        self.assertEqual(round(late["p_detect_one_forged"], 4), round(1 / 37, 4))

        # Re-registration after deleting file cannot reset schedule, and dispute detects MATCH+MISMATCH
        name = self.w.posts[ra]["files"][0]["filename"]
        env = json.loads(self.w.posts[ra]["content"])
        self.w.merge(env, "2026-11-09T08:30:03Z", files=[{"filename": name, "status": "removed"}])
        re_reg = self.w.merge(env, "2026-11-09T08:30:06Z")
        late_out, _ = self.w.outcome(re_reg, a, 1, when="2026-11-09T09:00:00Z")
        rep2 = self.run_report(now=calendar.timegm((2026, 11, 13, 12, 0, 0)))
        reasons = {r["url"]: r["reason"] for r in rep2["rejected"]}
        self.assertIn("already registered", reasons[re_reg])
        self.assertIn("doesn't count", reasons[late_out])

        # Dispute case across full coverage keys
        c, _ = self.w.key("c"); d, _ = self.w.key("d")
        rc, rd = self.w.register(c, k=37, m=1), self.w.register(d, k=37, m=1)
        self.w.outcome(rc, c, 1, match=True)
        self.w.outcome(rd, d, 1, match=False)
        disp = self.run_report()
        self.assertEqual(disp["disputes"], list(range(37)))

    def test_anchor_release_rfc3161_timestamp_verification(self):
        import stamp
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            anc = tmp / "anchor.json"
            anc.write_text((FIX / "simple-run-anchor.json").read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(receipt.Invalid, "no system CA|not found"):
                receipt.anchor_release(anc)
            for name in stamp.TSA:
                (tmp / f"anchor.{name}.tsr").write_bytes(b"tsr")
            with mock.patch.object(stamp, "system_ca", return_value="/dummy/ca.pem"), \
                 mock.patch.object(stamp, "freetsa_certs", return_value=(anc, anc)), \
                 mock.patch.object(stamp, "verify_reply", side_effect=[
                     (True, "Oct 20 14:38:42 2026 GMT"),
                     (True, "Oct 20 14:38:43 2026 GMT"),
                 ]):
                _, t = receipt.anchor_release(anc)
                self.assertEqual(t, MAIN_TIME)
            with mock.patch.object(stamp, "system_ca", return_value="/dummy/ca.pem"), \
                 mock.patch.object(stamp, "freetsa_certs", return_value=(anc, anc)), \
                 mock.patch.object(stamp, "verify_reply", return_value=(False, "?")):
                with self.assertRaisesRegex(receipt.Invalid, "does not cover"):
                    receipt.anchor_release(anc)


if __name__ == "__main__":
    unittest.main()
