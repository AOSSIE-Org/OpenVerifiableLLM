"""Only the prepared data one segment reads, fetched by byte range and checked chunk by chunk.

A Wikipedia segment of the release reads 3-4% of the prepared data (720-890 MB of 22 GB), a
conversation segment 5 MB. `fetch` downloads just those bytes, from the published files or a local
copy, and checks every chunk against a manifest of chunk hashes before writing it. The result has the
prepared data's layout, with zeros where nothing is read, and `ovl.py verify` runs on it unchanged.

  python simple/segment_data.py manifest --data PREP --out MANIFEST.json     # from the full data
  python simple/segment_data.py manifest --data PREP --check MANIFEST.json   # anyone can redo it
  python simple/segment_data.py fetch --run RUN --manifest MANIFEST.json --segment K \\
        --source PREP_OR_URL --out SLICE
  python simple/ovl.py verify --data SLICE --run RUN --segment K

The manifest is bound to the release: each phase's stream.json must hash to the value in chain
entry 0, and the manifest's file sizes and SHA-256 must equal the ones stream.json lists. What it
can't prove on its own is that its chunk hashes come from those files: only the full files show
that. `manifest --check` does it on any CPU, so one check of the full data, by you or by anyone you
trust, covers every segment check that uses this manifest.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import sys
import urllib.request

SCHEMA = "ovllm.segment-data-manifest/v0"
PHASES = ("wikipedia", "conversation")
FILES = ("documents.jsonl", "tokens.u16", "mask.u8")
CHUNK = 1 << 24  # 16 MiB


class Invalid(Exception):
    pass


def sha(b):
    return hashlib.sha256(b).hexdigest()


def chunk_size(n):
    """A chunk is a positive, even number of bytes, so a written tokens.u16 always holds whole tokens."""
    if type(n) is not int or n <= 0 or n % 2:
        raise Invalid(f"chunk size must be a positive even number of bytes, not {n!r}")
    return n


def manifest(data, chunk=CHUNK):
    """Chunk hashes of every prepared stream file, checked against each phase's stream.json."""
    chunk_size(chunk)
    data, phases = Path(data), {}
    for phase in PHASES:
        stream = (data / phase / "stream.json").read_bytes()
        listed = {f["path"]: f for f in json.loads(stream)["files"]}
        files = {}
        for name in FILES:
            whole, chunks = hashlib.sha256(), []
            with open(data / phase / name, "rb") as f:
                while block := f.read(chunk):
                    whole.update(block)
                    chunks.append(sha(block))
            size = (data / phase / name).stat().st_size
            if listed.get(name, {}).get("sha256") != whole.hexdigest() or listed[name].get("bytes") != size:
                raise Invalid(f"{phase}/{name} is not the file its stream.json lists")
            files[name] = {"bytes": size, "sha256": whole.hexdigest(), "chunks": chunks}
        phases[phase] = {"stream_json_sha256": sha(stream), "files": files}
    return {"schema": SCHEMA, "chunk_bytes": chunk, "phases": phases}


class Source:
    """A local prepared-data directory, or the URL of one (HTTP byte ranges)."""

    def __init__(self, where):
        self.where, self.url = where.rstrip("/"), bool(re.match(r"https?://", where))

    def read(self, rel, start=0, end=None):
        if not self.url:
            with open(Path(self.where) / rel, "rb") as f:
                f.seek(start)
                return f.read() if end is None else f.read(end - start)
        req = urllib.request.Request(f"{self.where}/{rel}")
        if end is not None:
            req.add_header("Range", f"bytes={start}-{end - 1}")
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                if end is not None and r.status != 206:
                    raise Invalid(f"{rel}: the server ignored the byte range")
                return r.read()
        except http.client.HTTPException as e:  # not an OSError, for example when the connection drops
            raise OSError(f"{rel}: {e!r}") from e


class Slice:
    def __init__(self, man, source, out):
        self.man, self.source, self.out, self.fetched, self.done = man, source, Path(out), 0, set()

    def chunks(self, phase, name, start, end, keep=True):
        """Fetch, check and write every chunk that overlaps bytes [start, end); return those bytes."""
        info, size = self.man["phases"][phase]["files"][name], self.man["chunk_bytes"]
        if not 0 <= start <= end <= info["bytes"]:
            raise Invalid(f"{phase}/{name}: bytes {start}..{end} are outside the file")
        path, got, first = self.out / phase / name, bytearray(), start // size
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "r+b" if path.exists() else "wb") as f:
            for i in range(first, -(-end // size)):
                lo, hi = i * size, min((i + 1) * size, info["bytes"])
                if (phase, name, i) in self.done:  # checked already: read it back
                    f.seek(lo)
                    block = f.read(hi - lo)
                else:
                    block = self.source.read(f"{phase}/{name}", lo, hi)
                    if i >= len(info["chunks"]) or sha(block) != info["chunks"][i]:
                        raise Invalid(f"{phase}/{name}: chunk {i} differs from the manifest")
                    f.seek(lo)
                    f.write(block)
                    self.done.add((phase, name, i))
                    self.fetched += len(block)
                if keep:
                    got += block
        return bytes(got[start - first * size:end - first * size])


def segment_rows(chain, k, docs_bytes):
    """The positions, [row byte, window start], where segment k -> k+1 starts and stops reading its
    phase's documents.jsonl. A segment ending at a transition reads its phase to the end."""
    here, there = chain[k]["control"], chain[k + 1]["control"]
    same = (there["phase"], there["epoch"]) == (here["phase"], here["epoch"])
    return here["pos"], there["pos"] if same else [docs_bytes, 0]


def fetch(chain, man, k, source, out):
    """Write the prepared data segment k reads into out; return bytes fetched."""
    if man.get("schema") != SCHEMA or set(man.get("phases", {})) != set(PHASES):
        raise Invalid("not a segment-data manifest")
    chunk_size(man.get("chunk_bytes"))
    if not 0 <= k < len(chain) - 1:
        raise Invalid(f"segment {k} out of range: this chain has {len(chain) - 1} segments")
    s = Slice(man, Source(source), out)
    if not s.source.url and Path(out).resolve() == Path(source).resolve():  # resolve() follows symlinks
        raise Invalid("--out is the --source directory: fetching into it would cut its documents.jsonl")
    for phase in PHASES:  # verify reads both stream.json files: their hashes are in entry 0
        stream = s.source.read(f"{phase}/stream.json")
        if sha(stream) != chain[0]["data"][phase] or man["phases"][phase]["stream_json_sha256"] != chain[0]["data"][phase]:
            raise Invalid(f"{phase}/stream.json or the manifest is not the one chain entry 0 records")
        listed = {f["path"]: (f["bytes"], f["sha256"]) for f in json.loads(stream)["files"]}
        if any(listed.get(n) != (v["bytes"], v["sha256"]) for n, v in man["phases"][phase]["files"].items()):
            raise Invalid(f"the manifest's {phase} files are not the ones stream.json lists")
        (s.out / phase).mkdir(parents=True, exist_ok=True)
        (s.out / phase / "stream.json").write_bytes(stream)
    if chain[k + 1]["kind"] == "fork":  # a fork entry is checked without data
        return s.fetched
    phase = chain[k]["control"]["phase"]
    docs_size = man["phases"][phase]["files"]["documents.jsonl"]["bytes"]
    (start, _), end = segment_rows(chain, k, docs_size)
    text, at = s.chunks(phase, "documents.jsonl", start, end[0]), end[0]
    while end[1]:  # the segment stops inside the row at end[0]: read that row to its end
        cut = text.find(b"\n", end[0] - start)
        if cut >= 0:
            text = text[:cut + 1]
            break
        if at == docs_size:
            raise Invalid(f"{phase}/documents.jsonl ends inside a row")
        nxt = min((at // man["chunk_bytes"] + 1) * man["chunk_bytes"], docs_size)
        text += s.chunks(phase, "documents.jsonl", at, nxt)
        at = nxt
    rows = [json.loads(line) for line in text.splitlines()]
    with open(s.out / phase / "documents.jsonl", "r+b") as f:
        f.truncate(start + len(text))  # the loader stops at the last row the segment needs
    spans = [(r["offset"], r["offset"] + r["tokens"]) for r in rows if r["tokens"]]
    lo, hi = (min(a for a, _ in spans), max(b for _, b in spans)) if spans else (0, 0)
    s.chunks(phase, "tokens.u16", 2 * lo, 2 * hi, keep=False)
    s.chunks(phase, "mask.u8", lo, hi, keep=False)
    for name, unit in (("tokens.u16", 2), ("mask.u8", 1)):  # numpy can't map an empty file
        path = s.out / phase / name
        if not path.exists() or path.stat().st_size == 0:
            path.write_bytes(b"\0" * unit)
    return s.fetched


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest", help="chunk hashes of the full prepared data")
    m.add_argument("--data", required=True)
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--check", metavar="MANIFEST", help="recompute it and compare")
    m.add_argument("--chunk-bytes", type=int, default=CHUNK)
    f = sub.add_parser("fetch", help="the data one segment reads")
    f.add_argument("--run", required=True)
    f.add_argument("--manifest", required=True)
    f.add_argument("--segment", type=int, required=True)
    f.add_argument("--source", required=True, help="prepared-data directory or URL")
    f.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        if a.cmd == "manifest":
            if a.check:
                want = Path(a.check).read_bytes()
                got = manifest(a.data, json.loads(want)["chunk_bytes"])
                if got != json.loads(want):
                    raise Invalid(f"{a.check} differs from the chunk hashes of {a.data}")
                print(f"manifest OK: sha256 {sha(want)}")
                return 0
            text = json.dumps(manifest(a.data, a.chunk_bytes), indent=1, sort_keys=True) + "\n"
            Path(a.out).write_text(text, encoding="utf-8")
            print(f"wrote {a.out}: sha256 {sha(text.encode())}")
            return 0
        import ovl
        chain = ovl.read_chain(a.run)
        raw = Path(a.manifest).read_bytes()
        n = fetch(chain, json.loads(raw), a.segment, a.source, a.out)
        total = sum(v["bytes"] for ph in json.loads(raw)["phases"].values() for v in ph["files"].values())
        print(f"segment {a.segment}: fetched {n:,} of {total:,} bytes, every chunk checked against "
              f"manifest {sha(raw)[:16]}")
        return 0
    except (Invalid, OSError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    except (ValueError, LookupError, TypeError, AttributeError) as e:
        print(f"FAIL: malformed manifest, chain or stream.json ({type(e).__name__}: {e})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
