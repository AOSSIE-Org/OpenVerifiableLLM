"""Checker campaign summary: bound arithmetic, class separation, disputes, follow-ups, and fail-closed inputs."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simple"))
import campaign  # noqa: E402

N = 37


def fp(c):
    return c * 64


def key(f, statuses, k=1, segs=None, independent=False):
    checks = []
    for j, st in enumerate(statuses, 1):
        s = None if st in ("MISSING", "PENDING") else (segs[j - 1] if segs else list(range(j % (N - k + 1), j % (N - k + 1) + k)))
        checks.append({"j": j, "round": 1000 + j, "status": st, "segments": s,
                       "url": None if s is None else f"https://example/{f[:4]}/{j}"})
    return {"key_fp": f, "handle_claim": "someone", "independent": independent, "registered": "2026-11-09T08:30:00Z",
            "R0": 1000, "k": k, "m": len(statuses), "checks": checks}


def report(keys, disputes=(), n=N, source="github", rejected=()):
    return {"source": source, "release": {"chain_entries": n + 1}, "segments": n, "keys": keys,
            "rejected": list(rejected), "independent_match_segments": [], "disputes": list(disputes),
            "independent_match_draws": 0, "p_detect_one_forged": 0.0}


class TestBound(unittest.TestCase):
    def test_ten_single_segment_draws_of_37(self):
        b = campaign.bound(N, [1] * 10, 0.05)
        self.assertEqual((b["f_max"], b["f_max_fraction"]), (9, 0.2432))
        self.assertAlmostEqual(b["continuous_fraction"], 0.2589, places=4)

    def test_f_max_is_the_last_f_above_alpha(self):
        self.assertGreater(campaign.miss(N, 9, [1] * 10), 0.05)
        self.assertLessEqual(campaign.miss(N, 10, [1] * 10), 0.05)

    def test_detect_one_forged_and_exact_hypergeometric(self):
        self.assertAlmostEqual(campaign.p_detect(N, [1] * 100), 0.9354, places=4)
        self.assertEqual(campaign.miss(N, 2, [3]), campaign.Fraction(35 * 34 * 33, 37 * 36 * 35))
        self.assertEqual(campaign.miss(N, 35, [3]), 0)
        b = campaign.bound(N, [], 0.05)
        self.assertEqual((b["f_max"], b["continuous_fraction"], b["p_detect_one_forged"]), (N, 1.0, 0.0))
        self.assertEqual(campaign.f_max(N, [N], 0.05), 0)

    def test_alpha_edges(self):
        F = campaign.Fraction
        self.assertEqual(campaign.f_max(N, [1], F(27, 37)), 9)
        self.assertEqual(campaign.f_max(N, [1], F(27, 37) - F(1, 10**9)), 10)
        self.assertEqual(campaign.f_max(N, [1], F(27, 37) + F(1, 10**9)), 9)
        self.assertEqual(campaign.f_max(N, [1], 1e-12), N - 1)
        for bad in (0, 1, -0.1, 1.5, float("nan"), True):
            with self.assertRaises(campaign.Invalid):
                campaign.campaign(report([]), {}, bad)


class TestCampaign(unittest.TestCase):
    def test_only_independent_checks_count_for_headline(self):
        rep = report([key(fp("a"), ["MATCH"] * 10), key(fp("b"), ["MATCH"] * 5), key(fp("c"), ["MATCH"] * 5)])
        out = campaign.campaign(rep, {fp("a"): "independent", fp("b"): "contributor", fp("c"): "project"})
        self.assertEqual((out["status"], out["bound_independent"]["checks"], out["bound_independent"]["f_max"]), ("CLEAN", 10, 9))
        self.assertEqual(out["bound_all_classes"]["checks"], 20)
        self.assertIn("at most 9 of 37 segments (24.3%) forged at 95% confidence", out["headline"])

    def test_report_flag_author_rejection_and_disputes(self):
        rep = report([key(fp("a"), ["MATCH"] * 3, independent=True)])
        out = campaign.campaign(rep, {fp("a"): "contributor"})
        self.assertEqual(out["bound_independent"]["checks"], 0)
        self.assertTrue(any("classes file says contributor" in x for x in out["notes"]))
        with self.assertRaisesRegex(campaign.Invalid, "release author"):
            campaign.campaign(rep, {fp("a"): "independent"}, authors=[fp("a")])
        disp = campaign.campaign(report([key(fp("a"), ["MATCH", "MISMATCH", "MATCH"])]), {fp("a"): "independent"})
        self.assertEqual((disp["status"], len(disp["disputes"]), disp["bound_independent"]["checks"]), ("DISPUTED", 1, 2))
        self.assertTrue(campaign.render(disp).startswith("campaign status: DISPUTED"))

    def test_follow_ups_dropouts_covered_and_unclassified(self):
        rep = report([key(fp("a"), ["MATCH"] * 10 + ["ABANDONED", "MISSING", "PENDING"]),
                      key(fp("b"), ["MATCH", "WRONG_STACK", "ERROR+MATCH"]),
                      key(fp("d"), ["MATCH"], segs=[[5]])])
        out = campaign.campaign(rep, {fp("a"): "independent", fp("b"): "contributor"})
        b = out["bound_independent"]
        self.assertEqual((b["f_max"], b["dropped"]), (9, 2))
        self.assertEqual(b["dropped_by_status"], {"abandoned": 1, "missing": 1, "incomplete": 0})
        self.assertEqual(out["unclassified"], [fp("d")])
        self.assertEqual([f["status"] for f in out["follow_up"]], ["ABANDONED", "MISSING", "WRONG_STACK", "ERROR+MATCH"])
        self.assertIn("unclassified keys", campaign.render(out))


class TestFailClosed(unittest.TestCase):
    def bad(self, rep, classes=None, msg=""):
        with self.assertRaisesRegex(campaign.Invalid, msg):
            campaign.campaign(rep, classes or {})

    def test_rejects_bad_report_key_check_and_classes(self):
        good = report([key(fp("a"), ["MATCH", "MATCH"])])
        for change in ({"schema": "v9"}, {"keys": None}, {"segments": 0}, {"segments": True}, {"source": "x"}, {"disputes": [37]}):
            self.bad(good | change)
        missing = dict(good); del missing["disputes"]
        self.bad(missing, msg="unknown report schema")
        def broken(fn):
            r = copy.deepcopy(good); fn(r["keys"][0]); return r
        self.bad(broken(lambda k: k.update(extra=1)), msg="key entry")
        self.bad(broken(lambda k: k.update(key_fp="A" * 64)), msg="bad key_fp")
        self.bad(broken(lambda k: k.update(m=3)))
        self.bad(broken(lambda k: k["checks"][1].update(j=1)), msg="check schema")
        self.bad(broken(lambda k: k["checks"][0].update(status="MISMATCH+MATCH")))
        self.bad(broken(lambda k: k["checks"][0].update(segments=None)), msg="without its segments")
        self.bad(report([key(fp("a"), ["MATCH"]), key(fp("a"), ["MATCH"])]), msg="listed twice")
        self.bad(report([]), ["independent"], msg="JSON object")
        self.bad(report([]), {fp("a"): "friend"}, msg="class")


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, rep_text, classes_text, *args):
        (self.tmp / "r.json").write_text(rep_text)
        (self.tmp / "c.json").write_text(classes_text)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = campaign.main([str(self.tmp / "r.json"), "--classes", str(self.tmp / "c.json"), *args])
        return code, out.getvalue(), err.getvalue()

    def test_cli_duplicate_keys_disputed_json_and_errors(self):
        dup = '{"%s": "contributor", "%s": "independent"}' % (fp("a"), fp("a"))
        self.assertEqual(self.run_cli(json.dumps(report([])), dup)[0], 1)
        rep = report([key(fp("a"), ["MATCH"] * 10)])
        code, out, _ = self.run_cli(json.dumps(rep), json.dumps({fp("a"): "independent"}), "--json")
        self.assertEqual((code, json.loads(out)["bound_independent"]["f_max"]), (0, 9))
        rep["keys"][0]["checks"][0]["status"] = "MISMATCH"
        code2, out2, _ = self.run_cli(json.dumps(rep), json.dumps({fp("a"): "independent"}))
        self.assertEqual(code2, 2)
        self.assertIn("DISPUTED", out2)


if __name__ == "__main__":
    unittest.main()
