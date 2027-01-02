"""Unit tests for simple/stamp.py."""
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable
sys.path.insert(0, str(ROOT / "simple"))
import stamp  # noqa: E402


class StampMainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_stamp(self, args):
        cmd = [PYTHON, str(ROOT / "simple" / "stamp.py"), str(self.run)] + args
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode, res.stdout, res.stderr

    def test_missing_chain_file_fails(self):
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("not found", err)

    def test_empty_chain_fails_closed(self):
        (self.run / "chain.jsonl").write_text("")
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("has no chain entries", err)

    def test_whitespace_only_chain_fails_closed(self):
        (self.run / "chain.jsonl").write_text("   \n\n  \n")
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("has no chain entries", err)

    def test_malformed_json_fails_with_line_number(self):
        valid = json.dumps({"index": 0, "kind": "initial", "previous": None})
        (self.run / "chain.jsonl").write_text(f"{valid}\n{{bad json\n")
        code, out, err = self._run_stamp(["--check"])
        self.assertNotEqual(code, 0)
        self.assertIn("line 2 is not valid JSON", err)

    def test_broken_chain_link_fails_before_any_check(self):
        e0 = {"index": 0, "kind": "initial", "previous": None}
        for entries, broken in (([e0, {"index": 1, "kind": "progress", "previous": "f" * 64}], 1),
                                ([{**e0, "index": 1}], 0)):
            (self.run / "chain.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
            code, out, err = self._run_stamp(["--check"])
            self.assertNotEqual(code, 0)
            self.assertIn(f"chain link broken at entry {broken}", err)

    def test_line_that_is_not_a_chain_entry_fails_with_line_number(self):
        # Entry 0 without previous must not pass as previous: null.
        e0 = {"index": 0, "kind": "initial", "previous": None}
        for entries in ([{"index": 0, "kind": "initial"}], [{"kind": "initial", "previous": None}], [5],
                        [e0, {"index": 1, "kind": "progress"}]):
            (self.run / "chain.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
            code, out, err = self._run_stamp(["--check"])
            self.assertNotEqual(code, 0)
            self.assertIn(f"line {len(entries)} is not a chain entry", err)

    def test_an_index_that_is_not_an_integer_stops_before_any_timestamp_request(self):
        for first, second, broken in ((0, 1, None), (False, 1, 0), (0, True, 1), (0, 1.0, 1), (0, "1", 1)):
            e0 = {"index": first, "kind": "initial", "previous": None}
            chain = [e0, {"index": second, "kind": "progress", "previous": stamp.entry_hash(e0)}]
            (self.run / "chain.jsonl").write_text("".join(json.dumps(e) + "\n" for e in chain))
            for args in ([], ["--check"]):
                with (self.subTest(index=(first, second), args=args), mock.patch("time.sleep"), mock.patch("builtins.print"),
                      mock.patch("urllib.request.urlopen", side_effect=OSError("no network in tests")) as ask,
                      mock.patch.object(sys, "argv", ["stamp.py", str(self.run), *args])):
                    if broken is None:  # a sound chain does ask, so the check below would notice a request
                        if args:  # --check fetches the FreeTSA certificates first, and that request fails
                            with contextlib.suppress(OSError):
                                stamp.main()
                        else:  # every request fails, so stamping ends by listing what is missing (#458)
                            with self.assertRaisesRegex(SystemExit, "^missing timestamps: entry 0 freetsa, entry 0 digicert, "
                                                        "entry 1 freetsa, entry 1 digicert$"):
                                stamp.main()
                        ask.assert_called()
                        continue
                    with self.assertRaisesRegex(SystemExit, f"chain link broken at entry {broken}$"):
                        stamp.main()
                    ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
