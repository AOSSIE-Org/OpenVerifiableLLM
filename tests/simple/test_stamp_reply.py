"""stamp.py on damaged timestamp replies (#500)."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "simple"))
import stamp  # noqa: E402


def tlv(tag, body):
    size = len(body)
    return bytes([tag]) + (bytes([size]) if size < 128 else b"\x82" + size.to_bytes(2, "big")) + body


TOKEN = tlv(0x30, b"token")


def response(status, text=b"", token=TOKEN):
    info = tlv(0x02, bytes([status])) + (tlv(0x30, tlv(0x0c, text)) if text else b"")
    return tlv(0x30, tlv(0x30, info) + token)


GOOD = response(0)


class GrantedTests(unittest.TestCase):
    def test_accepts_both_granted_statuses_and_long_lengths(self):
        for reply in (GOOD, response(1), response(1, text=b"x" * 200), response(0, token=tlv(0x30, b"t" * 5000))):
            self.assertIs(stamp.granted(reply), True, reply[:16])

    def test_refuses_other_statuses(self):
        for status in range(2, 6):
            self.assertIs(stamp.granted(response(status)), False, status)

    def test_refuses_every_cut_off_reply(self):
        for reply in (GOOD, response(1, text=b"x" * 200)):
            for size in range(len(reply)):
                self.assertIs(stamp.granted(reply[:size]), False, size)

    def test_refuses_malformed_replies(self):
        for reply in (b"\xff\x00\x30\x03\x02\x01\x00", b"\xff" + GOOD[1:], GOOD + b"\x00", response(0, token=b""),
                      response(0, token=TOKEN + b"\x00"), b"<html>503</html>"):
            self.assertIs(stamp.granted(reply), False, reply)


class StampEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        for patch in (mock.patch.dict(stamp.TSA, {"freetsa": "https://tsa.invalid"}, clear=True),
                      mock.patch.object(stamp.time, "sleep"), mock.patch("builtins.print")):
            patch.start()
            self.addCleanup(patch.stop)

    def files(self):
        return {p.name: p.read_bytes() for p in (self.run_dir / "timestamps").iterdir()}

    def stamp(self, *replies):
        with mock.patch.object(stamp.urllib.request, "urlopen") as ask:
            ask.return_value.read.side_effect = replies
            stamp.stamp_entry(self.run_dir, {"index": 0})
        return ask.call_count

    def test_a_malformed_reply_is_retried_and_never_saved(self):
        self.assertEqual(self.stamp(GOOD[:-1], GOOD), 2)
        self.assertEqual(self.files(), {"entry-00000.freetsa.tsr": GOOD})

    def test_nothing_is_saved_when_every_reply_is_malformed(self):
        self.assertEqual(self.stamp(b"", GOOD[:-1], response(0, token=b"")), 3)
        self.assertEqual(self.files(), {})


if __name__ == "__main__":
    unittest.main()
