"""segment_data.py: the bytes one segment reads give the loader exactly the batches the full data gives."""
import functools
import hashlib
import http.server
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

os.environ["OVL_DEVICE"] = "cpu"
os.environ["OVL_TIMESTAMP"] = "0"

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simple")]
import ovl  # noqa: E402
import segment_data as sd  # noqa: E402

CHUNK = 64


def prepare(root):
    """Two small phases with the published layout; documents of 0 to 30 tokens, context 8."""
    rng = random.Random(7)
    for phase, docs in (("wikipedia", 40), ("conversation", 12)):
        d = root / phase
        d.mkdir(parents=True)
        rows, tokens, mask, target = [], [], [], 0
        for i in range(docs):
            n = rng.choice([0, 3, 8, 13, 30])
            m = [1] * n if phase == "wikipedia" else [rng.randint(0, 1) for _ in range(n)]
            rows.append({"identity": [phase, str(i)], "offset": len(tokens), "target_start": target,
                         "targets": sum(m), "tokens": n})
            tokens += [rng.randrange(6, 1000) for _ in range(n)]
            mask += m
            target += sum(m)
        (d / "documents.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        np.array(tokens, dtype="<u2").tofile(d / "tokens.u16")
        np.array(mask, dtype=np.uint8).tofile(d / "mask.u8")
        files = [{"path": f, "bytes": (d / f).stat().st_size,
                  "sha256": hashlib.sha256((d / f).read_bytes()).hexdigest()}
                 for f in ("documents.jsonl", "mask.u8", "tokens.u16")]
        (d / "stream.json").write_text(json.dumps({"files": files, "targets": target}))
    return root


def boundaries(data, phase, every):
    """(position, batches since the last one) every `every` batches, and at the end."""
    out, n = [], 0
    for _, after in ovl.fast_batches(data / phase, [0, 0]):
        n += 1
        if n == every:
            out.append((after, n))
            n = 0
    if n:
        out.append((after, n))
    return out


class SegmentDataTests(unittest.TestCase):
    def setUp(self):
        self.recipe = mock.patch.dict(ovl.RECIPE, {"context": 8, "batch_size": 3})
        self.recipe.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.prep = prepare(self.root / "prep")
        self.man = sd.manifest(self.prep, CHUNK)
        data = {p: hashlib.sha256((self.prep / p / "stream.json").read_bytes()).hexdigest() for p in sd.PHASES}
        self.chain, self.steps = [], []

        def add(kind, phase, epoch, pos, steps):
            self.chain.append({"index": len(self.chain), "kind": kind,
                               "control": {"phase": phase, "epoch": epoch, "pos": pos}})
            self.steps.append(steps)
        add("initial", "wikipedia", 0, [0, 0], 0)
        wiki = boundaries(self.prep, "wikipedia", 4)
        for i, (pos, n) in enumerate(wiki):
            add("base" if i == len(wiki) - 1 else "progress", "wikipedia", 0, pos, n)
        add("transition", "conversation", 0, [0, 0], 0)
        for pos, n in boundaries(self.prep, "conversation", 2):
            add("progress", "conversation", 0, pos, n)
        add("fork", "conversation", 0, pos, 0)
        self.chain[0]["data"] = data

    def tearDown(self):
        self.recipe.stop()
        self.tmp.cleanup()

    def assertSameBatches(self, k, out):
        ctl, n = self.chain[k]["control"], self.steps[k + 1]
        full = list(itertools.islice(ovl.fast_batches(self.prep / ctl["phase"], ctl["pos"]), n))
        part = list(ovl.fast_batches(Path(out) / ctl["phase"], ctl["pos"]))[:n]  # verify's loader also reads ahead
        self.assertEqual(len(full), n)
        self.assertEqual([a for _, a in part], [a for _, a in full])
        for (x, _), (y, _) in zip(part, full, strict=True):
            for name in x:
                self.assertTrue(torch.equal(x[name], y[name]), name)

    def test_every_segment_gets_the_full_data_batches_from_fewer_bytes(self):
        self.assertTrue(any(c["control"]["pos"][1] for c in self.chain), "a boundary should fall inside a document")
        total = sum(f["bytes"] for p in self.man["phases"].values() for f in p["files"].values())
        for k in range(len(self.chain) - 1):
            with self.subTest(segment=k):
                out = self.root / f"slice-{k}"
                fetched = sd.fetch(self.chain, self.man, k, str(self.prep), out)
                self.assertLess(fetched, total)
                if self.chain[k + 1]["kind"] == "fork":  # verify checks a fork entry without data
                    self.assertEqual(fetched, 0)
                else:
                    self.assertSameBatches(k, out)
        for k in (-1, len(self.chain) - 1):
            with self.subTest(segment=k), self.assertRaisesRegex(sd.Invalid, "out of range"):
                sd.fetch(self.chain, self.man, k, str(self.prep), self.root / "none")

    def test_a_changed_chunk_is_refused(self):
        bad = self.root / "bad"
        shutil.copytree(self.prep, bad)
        tok = bytearray((bad / "wikipedia" / "tokens.u16").read_bytes())
        tok[CHUNK + 1] ^= 1
        (bad / "wikipedia" / "tokens.u16").write_bytes(bytes(tok))
        with self.assertRaisesRegex(sd.Invalid, "tokens.u16: chunk 1 differs"):
            for k in range(len(self.chain) - 1):
                sd.fetch(self.chain, self.man, k, str(bad), self.root / f"bad-{k}")
        stream = bad / "wikipedia" / "stream.json"
        stream.write_bytes(stream.read_bytes() + b" ")
        with self.assertRaisesRegex(sd.Invalid, "not the one chain entry 0 records"):
            sd.fetch(self.chain, self.man, 0, str(bad), self.root / "bad-stream")

    def test_the_manifest_must_belong_to_the_chain_and_its_stream_files(self):
        other = json.loads(json.dumps(self.man))
        other["phases"]["conversation"]["stream_json_sha256"] = "0" * 64
        with self.assertRaisesRegex(sd.Invalid, "conversation/stream.json or the manifest"):
            sd.fetch(self.chain, other, 0, str(self.prep), self.root / "x")
        other = json.loads(json.dumps(self.man))
        other["phases"]["wikipedia"]["files"]["mask.u8"]["bytes"] += 1
        with self.assertRaisesRegex(sd.Invalid, "wikipedia files are not the ones"):
            sd.fetch(self.chain, other, 0, str(self.prep), self.root / "y")
        other = json.loads(json.dumps(self.man))
        other["phases"]["wikipedia"]["files"]["tokens.u16"]["chunks"] = []
        with self.assertRaisesRegex(sd.Invalid, "differs from the manifest"):
            sd.fetch(self.chain, other, 0, str(self.prep), self.root / "w")
        with self.assertRaisesRegex(sd.Invalid, "not a segment-data manifest"):
            sd.fetch(self.chain, {**self.man, "schema": "x"}, 0, str(self.prep), self.root / "w")
        for chunk in (0, -64, 63, 64.0, True):  # checks nothing, divides by zero, or splits a token
            other = {**self.man, "chunk_bytes": chunk}
            with self.subTest(chunk=chunk), self.assertRaisesRegex(sd.Invalid, "positive even number"):
                sd.fetch(self.chain, other, 0, str(self.prep), self.root / "z")
            with self.subTest(chunk=chunk), self.assertRaisesRegex(sd.Invalid, "positive even number"):
                sd.manifest(self.prep, chunk)
        (self.prep / "conversation" / "mask.u8").write_bytes(b"\1")
        with self.assertRaisesRegex(sd.Invalid, "conversation/mask.u8 is not the file"):
            sd.manifest(self.prep, CHUNK)

    def test_out_must_not_be_the_local_source(self):
        before = {p: p.read_bytes() for p in self.prep.rglob("*") if p.is_file()}
        k = next(k for k in range(len(self.chain) - 1) if self.chain[k + 1]["kind"] == "progress")
        aliases = [str(self.prep), str(self.prep / "wikipedia" / "..")]
        link = self.root / "link"
        try:
            link.symlink_to(self.prep, target_is_directory=True)
            aliases.append(str(link))
        except OSError:  # Windows without the symlink privilege
            pass
        for out in aliases:
            with self.subTest(out=out), self.assertRaisesRegex(sd.Invalid, "--out is the --source directory"):
                sd.fetch(self.chain, self.man, k, str(self.prep), out)
        self.assertEqual({p: p.read_bytes() for p in self.prep.rglob("*") if p.is_file()}, before)

    def test_manifest_check_recomputes_it(self):
        path = self.root / "manifest.json"
        self.assertEqual(sd.main(["manifest", "--data", str(self.prep), "--out", str(path), "--chunk-bytes", "64"]), 0)
        self.assertEqual(sd.main(["manifest", "--data", str(self.prep), "--check", str(path)]), 0)
        man = json.loads(path.read_text())
        man["phases"]["wikipedia"]["files"]["tokens.u16"]["chunks"][0] = "0" * 64
        for bad in (json.dumps(man), "[]", "{"):
            path.write_text(bad)
            self.assertEqual(sd.main(["manifest", "--data", str(self.prep), "--check", str(path)]), 1)

    def test_http_byte_ranges(self):
        for ranges in (True, False):
            with self.subTest(ranges=ranges):
                server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Ranged, directory=str(self.prep)))
                server.ranges = ranges
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    url, k = f"http://127.0.0.1:{server.server_address[1]}", 2
                    out = self.root / f"http-{ranges}"
                    if ranges:
                        sd.fetch(self.chain, self.man, k, url, out)
                        self.assertSameBatches(k, out)
                    else:
                        with self.assertRaisesRegex(sd.Invalid, "ignored the byte range"):
                            sd.fetch(self.chain, self.man, k, url, out)
                finally:
                    server.shutdown()
                    server.server_close()


class Ranged(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        data = Path(self.translate_path(self.path)).read_bytes()
        rng = self.headers.get("Range")
        if rng and self.server.ranges:
            a, b = map(int, rng.removeprefix("bytes=").split("-"))
            code, data = 206, data[a:b + 1]
        else:
            code = 200
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    unittest.main()
