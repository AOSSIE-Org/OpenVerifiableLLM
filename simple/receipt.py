"""Signed check receipts with drand-selected segments (in-toto Statement v1 in DSSE).

Supports both local offline receipts (M1) and registered drand-scheduled receipts posted to
GitHub (M2):
  1. keygen    generate an Ed25519 keypair (~/.ovl/checker.key and ~/.ovl/checker.key.pub)
  2. register  sign a registration binding a key to one release anchor, k, and m
  3. schedule  derive R0 = next_round(merged_at) and rounds R0+1..R0+m for a merged registration PR
  4. derive    recompute assigned segment(s) for check j (via --registration or offline --round/--signature)
  5. sign      sign a local-verifications.jsonl check result into a DSSE receipt
     abandon   sign an ABANDONED notice for check j with its drawn segments
  6. verify    fail-closed verification of a local receipt file or GitHub issue comment URL

See docs/design/check-receipts.md.
"""
import argparse
import base64
import calendar
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beacon  # noqa: E402

REGISTRATION_TYPE = "application/vnd.ovllm.checker-registration.v0+json"
REGISTRATION_SCHEMA = "ovllm.checker-registration/v0"
STATEMENT_TYPE = "application/vnd.in-toto+json"
RECEIPT_SCHEMA = "ovllm.check-receipt/v0"
PREDICATE_TYPE = "https://github.com/AOSSIE-Org/OpenVerifiableLLM/check-receipt/v0"
SELECTION = "ovllm-select-v0"
BEACON_CHAIN_HASH = beacon.CHAIN_HASH
REPORTABLE_OUTCOMES = ("MATCH", "MISMATCH", "WRONG_STACK", "ERROR")
OUTCOMES = (*REPORTABLE_OUTCOMES, "ABANDONED")
MAX_M = 64
TIME_SOURCE = "github.pull_request.merged_at"
REGISTRY = "AOSSIE-Org/OpenVerifiableLLM"
REGISTRY_BRANCH = "main"
HEX64 = re.compile(r"[0-9a-f]{64}")
COMMENT_URL = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+)/issues/(\d+)#issuecomment-(\d+)$")
PULL_URL = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)$")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


class Invalid(Exception):
    """Raised when a receipt, registration, or key fails validation."""


def _is_hex64(s):
    return isinstance(s, str) and bool(HEX64.fullmatch(s))


def _check_bounds(rnd, j, m, k, n):
    if not (type(j) is int and type(m) is int and type(k) is int and type(rnd) is int):
        raise Invalid("round, j, m, k must be integers")
    if not 1 <= rnd < 2**64:
        raise Invalid(f"invalid round {rnd!r}")
    if not (1 <= k <= n and 1 <= m <= MAX_M and 1 <= j <= m):
        raise Invalid(f"invalid bounds: k={k} (1..{n}), m={m} (1..{MAX_M}), j={j} (1..{m})")


def _read_json(path, label):
    try:
        return json.loads(Path(path).read_bytes())
    except OSError as e:
        raise Invalid(f"cannot read {label} {path}: {e.strerror}") from None
    except ValueError as e:
        raise Invalid(f"{label} {path} is not valid JSON: {e}") from None


def iso(unix_t):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(unix_t))


def parse_iso(s):
    try:
        return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))
    except (TypeError, ValueError):
        raise Invalid(f"bad timestamp {s!r}") from None


def gentime(text):
    """Unix time from openssl's 'Oct 20 14:38:43 2026 GMT' (fractional seconds rounded up)."""
    m = re.fullmatch(r"(\w{3}) +(\d+) (\d\d):(\d\d):(\d\d)(?:\.\d+)? (\d{4}) GMT", (text or "").strip())
    if not m or m[1] not in MONTHS:
        raise Invalid(f"unreadable timestamp time {text!r}")
    t = calendar.timegm((int(m[6]), MONTHS.index(m[1]) + 1, int(m[2]), int(m[3]), int(m[4]), int(m[5])))
    return t + 1 if "." in text else t


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def envelope_id(env):
    return hashlib.sha256(canonical(env)).hexdigest()


def _pae(payload_type, payload):
    t = payload_type.encode("utf-8")
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def load_key(path):
    """Load a raw 32-byte Ed25519 private seed."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    try:
        raw = Path(path).expanduser().read_bytes()
    except OSError as e:
        raise Invalid(f"cannot read key {path}: {e.strerror}") from None
    if len(raw) != 32:
        raise Invalid(f"{path} is not a raw 32-byte Ed25519 key (length={len(raw)})")
    return Ed25519PrivateKey.from_private_bytes(raw)


def public_hex(key):
    return key.public_key().public_bytes_raw().hex()


def fingerprint(public_key_hex):
    """SHA-256 hex fingerprint of a 32-byte raw Ed25519 public key."""
    if not isinstance(public_key_hex, str):
        raise Invalid("public_key must be hex")
    try:
        raw = bytes.fromhex(public_key_hex)
    except ValueError:
        raise Invalid("public_key must be valid hex") from None
    if len(raw) != 32:
        raise Invalid("public_key must be 32 bytes")
    return hashlib.sha256(raw).hexdigest()


def seal(key, payload_type, body):
    """Produce a DSSE envelope with a single Ed25519 signature."""
    payload = canonical(body)
    return {
        "payloadType": payload_type,
        "payload": base64.b64encode(payload).decode("ascii"),
        "signatures": [{
            "keyid": fingerprint(public_hex(key)),
            "sig": base64.b64encode(key.sign(_pae(payload_type, payload))).decode("ascii"),
        }],
    }


def _decode_payload(env):
    if not isinstance(env, dict) or not isinstance(env.get("payload"), str):
        raise Invalid("envelope has no payload field")
    try:
        body = json.loads(base64.b64decode(env["payload"], validate=True))
    except Exception as e:
        raise Invalid(f"cannot decode envelope payload: {e}") from None
    if not isinstance(body, dict):
        raise Invalid("payload is not a JSON object")
    return body


def open_envelope(env, payload_type, public_key_hex):
    """Verify a single-signature DSSE envelope and return its decoded payload dict."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if not isinstance(env, dict) or set(env) != {"payloadType", "payload", "signatures"}:
        raise Invalid("not a DSSE envelope (missing required top-level fields)")
    if env["payloadType"] != payload_type:
        raise Invalid(f"payloadType is {env['payloadType']!r}, expected {payload_type!r}")
    sigs = env.get("signatures")
    if not isinstance(sigs, list) or len(sigs) != 1 or not isinstance(sigs[0], dict) or set(sigs[0]) != {"keyid", "sig"}:
        raise Invalid("expected exactly one signature entry with keyid and sig")
    want_keyid = fingerprint(public_key_hex)
    if sigs[0]["keyid"] != want_keyid:
        raise Invalid(f"signature keyid {sigs[0]['keyid']!r} does not match key fingerprint {want_keyid!r}")
    if not isinstance(env["payload"], str) or not isinstance(sigs[0]["sig"], str):
        raise Invalid("envelope payload and sig must be base64 strings")
    try:
        payload = base64.b64decode(env["payload"], validate=True)
        sig = base64.b64decode(sigs[0]["sig"], validate=True)
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex)).verify(sig, _pae(payload_type, payload))
    except (InvalidSignature, ValueError, TypeError) as e:
        raise Invalid(f"signature verification failed: {e or 'invalid signature'}") from None
    return _decode_payload(env)


def _parse_sig(signature_hex):
    if not isinstance(signature_hex, str):
        raise Invalid("drand signature must be a hex string")
    try:
        raw = bytes.fromhex(signature_hex.strip())
    except ValueError:
        raise Invalid(f"signature {signature_hex!r} is not valid hex") from None
    if len(raw) != 48:
        raise Invalid(f"signature length is {len(raw)} bytes, expected 48-byte BLS12-381 G1 signature")
    return raw.hex(), hashlib.sha256(raw).digest()


def parse_randomness(signature_hex):
    return _parse_sig(signature_hex)[1]


def seed_for(randomness, chain_head_hex, key_fp_hex, j):
    """Derive the deterministic seed for check j."""
    if not _is_hex64(chain_head_hex):
        raise Invalid(f"invalid chain_head_sha256 {chain_head_hex!r}")
    if not _is_hex64(key_fp_hex):
        raise Invalid(f"invalid key_fp {key_fp_hex!r}")
    if type(j) is not int or j < 1:
        raise Invalid(f"invalid check index j={j!r}")
    return hashlib.sha256(b"OVLLM-check-seed-v0" + randomness + bytes.fromhex(chain_head_hex) + bytes.fromhex(key_fp_hex) + j.to_bytes(8, "big")).digest()


def select(seed, n, k):
    """Pick k distinct segments out of n by rejection-sampled Fisher-Yates shuffle."""
    if not 1 <= k <= n:
        raise Invalid(f"cannot pick k={k} segments from n={n}")
    pool, ctr, out = list(range(n)), 0, []
    for _ in range(k):
        limit = (1 << 64) - ((1 << 64) % len(pool))
        while True:
            x = int.from_bytes(hashlib.sha256(b"OVLLM-check-select-v0" + seed + ctr.to_bytes(4, "big")).digest()[:8], "big")
            ctr += 1
            if x < limit:
                out.append(pool.pop(x % len(pool)))
                break
    return sorted(out)


def release_of(anchor_path):
    """Load release metadata and compute anchor_sha256."""
    path = Path(anchor_path)
    try:
        data = path.read_bytes()
        a = json.loads(data)
    except OSError as e:
        raise Invalid(f"cannot read anchor {path}: {e.strerror}") from None
    except ValueError:
        raise Invalid(f"anchor {path} is not valid JSON") from None
    if not isinstance(a, dict) or not {"chain_entries", "chain_head_sha256"} <= a.keys():
        raise Invalid(f"{path} is missing required anchor fields (chain_entries, chain_head_sha256)")
    if type(a["chain_entries"]) is not int or a["chain_entries"] < 2:
        raise Invalid(f"{path} has invalid chain_entries {a['chain_entries']!r}")
    if not _is_hex64(a["chain_head_sha256"]):
        raise Invalid(f"{path} has invalid chain_head_sha256 {a['chain_head_sha256']!r}")
    return {
        "dataset": a.get("dataset"),
        "run_path": a.get("path"),
        "anchor_sha256": hashlib.sha256(data).hexdigest(),
        "chain_entries": a["chain_entries"],
        "chain_head_sha256": a["chain_head_sha256"],
    }


def anchor_release(anchor_path, anchor_time=None):
    """Load release metadata and verify both RFC 3161 timestamps over anchor bytes (unless anchor_time is given)."""
    path = Path(anchor_path)
    release = release_of(path)
    if anchor_time is not None:
        if type(anchor_time) is not int or anchor_time < 0:
            raise Invalid(f"invalid anchor_time {anchor_time!r}")
        return release, anchor_time
    import stamp
    if not stamp.system_ca():
        raise Invalid("no system CA bundle found for anchor DigiCert timestamp check; pass --anchor-time offline")
    data = path.read_bytes()
    times = []
    with tempfile.TemporaryDirectory() as d:
        snapshot = Path(d) / "anchor.json"
        snapshot.write_bytes(data)
        try:
            certs = stamp.freetsa_certs(d)
        except OSError as e:
            raise Invalid(f"could not fetch FreeTSA certificates ({e})") from None
        for name in stamp.TSA:
            tsr = path.with_name(f"{path.stem}.{name}.tsr")
            if not tsr.exists() or tsr.stat().st_size == 0:
                raise Invalid(f"timestamp {tsr} not found")
            try:
                ok, when = stamp.verify_reply(tsr, name, ["-data", str(snapshot)], certs)
            except FileNotFoundError:
                raise Invalid("openssl not found; needed to verify anchor timestamps") from None
            if not ok:
                raise Invalid(f"timestamp {tsr} does not cover {path}")
            times.append(gentime(when))
    return release, max(times)


def extract(body, where):
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)\n```", body, re.S) or [body]
    found = []
    for b in blocks:
        try:
            obj = json.loads(b)
        except ValueError:
            continue
        if isinstance(obj, dict) and "payloadType" in obj:
            found.append(obj)
    if len(found) != 1:
        raise Invalid(f"{where}: expected exactly one DSSE envelope, found {len(found)}")
    return found[0]


class Posts:
    """Reads public checker posts from one GitHub repository or an offline --posts JSON mirror."""

    def __init__(self, mirror=None, fetch=None, registry=REGISTRY):
        self.mirror, self.fetch, self.registry = mirror, fetch or self._api, registry

    @staticmethod
    def _get(url, raw=False):
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json"})
        if os.environ.get("GITHUB_TOKEN"):
            req.add_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")
        with urllib.request.urlopen(req, timeout=30) as f:
            data = f.read()
        return data.decode() if raw else json.loads(data)

    @classmethod
    def _api(cls, url):
        api = "https://api.github.com/repos"
        if m := COMMENT_URL.match(url):
            return cls._get(f"{api}/{m[1]}/{m[2]}/issues/comments/{m[4]}")
        m = PULL_URL.match(url)
        pr = cls._get(f"{api}/{m[1]}/{m[2]}/pulls/{m[3]}")
        files, page = [], 1
        while True:
            batch = cls._get(f"{api}/{m[1]}/{m[2]}/pulls/{m[3]}/files?per_page=100&page={page}")
            files += [{"filename": f["filename"], "status": f["status"]} for f in batch]
            if len(batch) < 100:
                break
            page += 1
        out = {"merged": pr.get("merged"), "merged_at": pr.get("merged_at"),
               "base_ref": pr.get("base", {}).get("ref"), "files": files, "content": None}
        if pr.get("merged") and len(files) == 1 and files[0]["status"] == "added" and files[0]["filename"].startswith("checkers/"):
            out["content"] = cls._get(f"{api}/{m[1]}/{m[2]}/contents/{files[0]['filename']}?ref={pr['merge_commit_sha']}", raw=True)
        return out

    def _read(self, url):
        if self.mirror is not None:
            if url not in self.mirror:
                raise Invalid(f"{url} is not in the posts mirror")
            return self.mirror[url]
        try:
            return self.fetch(url)
        except Exception as e:
            raise Invalid(f"could not read {url}: {e}") from None

    def _in_registry(self, m, url):
        if f"{m[1]}/{m[2]}".lower() != self.registry.lower():
            raise Invalid(f"{url} is not in {self.registry}")

    def get(self, url):
        """Return (envelope, created_unix) of an unedited issue comment in the pinned registry."""
        m = COMMENT_URL.match(url or "")
        if not m:
            raise Invalid(f"{url!r} is not a GitHub issue comment URL")
        self._in_registry(m, url)
        c = self._read(url)
        if not isinstance(c, dict):
            raise Invalid(f"{url}: malformed issue comment response")
        if "issue_url" in c and not str(c["issue_url"]).endswith(f"/repos/{m[1]}/{m[2]}/issues/{m[3]}"):
            raise Invalid(f"{url}: comment belongs to another issue")
        created = parse_iso(c.get("created_at"))
        if c.get("updated_at", c.get("created_at")) != c.get("created_at"):
            raise Invalid(f"{url} was edited after it was posted; post a new comment instead")
        return extract(c.get("body") or "", url), created

    def registration(self, url):
        """Return (envelope, merged_at_unix) of a merged single-file checkers/<key_fp>.json PR into main."""
        m = PULL_URL.match(url or "")
        if not m:
            raise Invalid(f"{url!r} is not a GitHub pull request URL; registrations are merged pull requests")
        self._in_registry(m, url)
        pr = self._read(url)
        if not isinstance(pr, dict) or pr.get("merged") is not True or not pr.get("merged_at"):
            raise Invalid(f"{url} is not merged")
        if pr.get("base_ref") != REGISTRY_BRANCH:
            raise Invalid(f"{url} was merged into {pr.get('base_ref')!r}, not {REGISTRY_BRANCH}")
        files = pr.get("files") or []
        if not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], dict) \
                or files[0].get("status") != "added" or not re.fullmatch(r"checkers/[0-9a-f]{64}\.json", str(files[0].get("filename"))):
            raise Invalid(f"{url} must add exactly one file, checkers/<key_fp>.json, and change nothing else")
        try:
            env = json.loads(pr.get("content") or "")
        except ValueError:
            raise Invalid(f"{url}: the registration file is not JSON") from None
        sigs = env.get("signatures") if isinstance(env, dict) else None
        if not isinstance(sigs, list) or len(sigs) != 1 or not isinstance(sigs[0], dict):
            raise Invalid(f"{url}: the registration file is not one single-signature DSSE envelope")
        if sigs[0].get("keyid") != files[0]["filename"][len("checkers/"):-len(".json")]:
            raise Invalid(f"{url}: the file name is not the key_fp of the one key that signed it")
        return env, parse_iso(pr["merged_at"])


class Registration:
    """Verified checker registration bound to a release anchor and drand schedule."""

    def __init__(self, url, posts, release, anchor_time):
        self.url = url
        env, self.time = posts.registration(url)
        pk = _decode_payload(env).get("public_key")
        if not _is_hex64(pk):
            raise Invalid("registration has no valid 32-byte public_key")
        body = open_envelope(env, REGISTRATION_TYPE, pk)
        want = {"_type", "key_fp", "public_key", "release", "k", "m", "beacon", "handle_claim"}
        if set(body) != want or body["_type"] != REGISTRATION_SCHEMA:
            raise Invalid("registration does not match format v0")
        if body["key_fp"] != fingerprint(pk):
            raise Invalid("registration key_fp is not SHA-256 of its public key")
        if body["release"] != release:
            raise Invalid("registration is for a different release anchor")
        if body["beacon"] != {"network": "drand/quicknet", "chain_hash": beacon.CHAIN_HASH}:
            raise Invalid("registration names a different beacon")
        n = release["chain_entries"] - 1
        for f, hi in (("k", n), ("m", MAX_M)):
            if type(body[f]) is not int or not 1 <= body[f] <= hi:
                raise Invalid(f"registration {f} must be an integer in 1..{hi}")
        if not self.time > anchor_time:
            raise Invalid(f"registration merged {iso(self.time)}, not after the anchor time {iso(anchor_time)}")
        self.body, self.sha256, self.release, self.n = body, envelope_id(env), release, n
        self.key_fp, self.public_key, self.k, self.m = body["key_fp"], pk, body["k"], body["m"]
        self.R0 = beacon.next_round(self.time)

    def round(self, j):
        if type(j) is not int or not 1 <= j <= self.m:
            raise Invalid(f"j={j!r} is outside 1..m={self.m}")
        return self.R0 + j

    def segments(self, j, signature_hex, require_bls=False):
        r = self.round(j)
        try:
            rand, _ = beacon.verify_round(r, signature_hex, require_bls=require_bls)
        except (ValueError, RuntimeError) as e:
            raise Invalid(f"drand round {r}: {e}") from None
        return select(seed_for(rand, self.release["chain_head_sha256"], self.key_fp, j), self.n, self.k)

    def ref(self):
        return {"url": self.url, "sha256": self.sha256, "time_source": TIME_SOURCE, "time": iso(self.time)}


def make_statement(release, challenge, results, checker_info, extra=None):
    """Construct an in-toto Statement v1 for an ovllm check receipt."""
    predicate = {"schema": RECEIPT_SCHEMA, "release": release, "challenge": challenge, "results": results, "checker": checker_info}
    if extra:
        predicate.update(extra)
    return {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {"name": "anchor.json", "digest": {"sha256": release["anchor_sha256"]}},
            {"name": "chain-head", "digest": {"sha256": release["chain_head_sha256"]}},
        ],
        "predicateType": PREDICATE_TYPE,
        "predicate": predicate,
    }


def _report_results(anchor_path, release, report_line, segments, outcome_override):
    ap = Path(anchor_path)
    heads = {release["chain_head_sha256"]}
    final_state = _read_json(ap, "anchor").get("final_state")
    if _is_hex64(final_state):
        heads.add(final_state)
    elif (ap.parent / "chain.jsonl").is_file():
        lines = [l for l in (ap.parent / "chain.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            last = json.loads(lines[-1])
            if hashlib.sha256(json.dumps(last, sort_keys=True).encode()).hexdigest() == release["chain_head_sha256"] and _is_hex64(last.get("state")):
                heads.add(last["state"])
    try:
        report = json.loads(report_line)
    except ValueError:
        raise Invalid("report line is not valid JSON") from None
    if not isinstance(report, dict):
        raise Invalid("report line must be a JSON object")
    if not isinstance(report.get("chain_head"), str) or report["chain_head"] not in heads:
        raise Invalid("report chain_head is missing or does not match release anchor")
    rep_result = report.get("result")
    if rep_result not in (None, "PASS", "FAIL"):
        raise Invalid(f"invalid report result {rep_result!r}")
    checks = report.get("checks", [])
    if not isinstance(checks, list):
        raise Invalid("report checks field must be a list")
    got = {}
    for c in checks:
        if not isinstance(c, dict):
            raise Invalid("malformed check entry in report")
        if "segment" in c:
            seg = c["segment"]
            if not (isinstance(seg, list) and len(seg) == 2 and type(seg[0]) is int and type(seg[1]) is int):
                raise Invalid(f"malformed report segment entry {seg!r}")
            if type(c.get("match")) is not bool:
                raise Invalid(f"report segment {seg} must have boolean match, got {c.get('match')!r}")
            got[(seg[0], seg[1])] = c["match"]
        elif c.get("match", c.get("initialization", True)) is not True:
            raise Invalid(f"report has failing check: {c}")
    if set(got) != {(s, s + 1) for s in segments}:
        raise Invalid(f"report checked segments {sorted(s for s, _ in got)}, but drawn segments are {segments}")
    results = [{"segment": [s, s + 1], "outcome": outcome_override or ("MATCH" if got[(s, s + 1)] else "MISMATCH")} for s in segments]
    if rep_result == "FAIL" and all(r["outcome"] == "MATCH" for r in results):
        raise Invalid("cannot sign MATCH outcome from a report with result='FAIL'")
    return results, report


def previous_ref(reg, j, url, posts):
    """Outcome j-1 by the same key under the same registration (no gaps allowed)."""
    if j == 1:
        if url:
            raise Invalid("check 1 has no previous outcome")
        return None
    if not url:
        raise Invalid(f"check {j} needs the URL of outcome {j - 1} (no gaps are allowed)")
    env, _ = posts.get(url)
    p = open_envelope(env, STATEMENT_TYPE, reg.public_key).get("predicate", {})
    ch = p.get("challenge", {}) if isinstance(p, dict) else {}
    if ch.get("j") != j - 1 or not isinstance(ch.get("registration"), dict) or ch["registration"].get("sha256") != reg.sha256:
        raise Invalid(f"{url} is not outcome {j - 1} of this registration")
    return {"url": url, "sha256": envelope_id(env)}


def keygen(out_path, allow_in_repo=False):
    """Generate an Ed25519 keypair and save as raw 32-byte seed and public key."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    out = Path(out_path).expanduser()
    pub = out.with_name(out.name + ".pub")
    if out.exists() or pub.exists():
        raise Invalid(f"{out if out.exists() else pub} already exists; refusing to overwrite")
    if not allow_in_repo:
        cur = out.resolve().parent
        while cur != cur.parent:
            if (cur / ".git").exists():
                raise Invalid(f"{out} is inside git repo at {cur}; use --allow-in-repo to override")
            cur = cur.parent
    out.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    raw_public = key.public_key().public_bytes_raw()
    fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(key.private_bytes_raw())
        pub.write_bytes(raw_public)
    except OSError as e:
        out.unlink(missing_ok=True)
        raise Invalid(f"failed writing keypair: {e}") from None
    pk_hex = raw_public.hex()
    return {"key_fp": fingerprint(pk_hex), "public_key": pk_hex}


def sign_receipt(key, anchor_path, round_num, signature_hex, segments=None, outcome=None,
                 j=1, m=1, k=1, code_commit="", stack=None, report_path=None):
    """Construct and sign a standalone M1 DSSE check receipt."""
    release = release_of(anchor_path)
    n = release["chain_entries"] - 1
    _check_bounds(round_num, j, m, k, n)
    if outcome is not None and outcome not in OUTCOMES:
        raise Invalid(f"unknown outcome {outcome!r}, expected one of {OUTCOMES}")
    pk_hex = public_hex(key)
    key_fp = fingerprint(pk_hex)
    sig_hex, rand_bytes = _parse_sig(signature_hex)
    derived = select(seed_for(rand_bytes, release["chain_head_sha256"], key_fp, j), n, k)
    if segments is None:
        segments = derived
    else:
        segs = [segments] if type(segments) is int else segments
        if not isinstance(segs, (list, tuple)) or not all(type(s) is int for s in segs):
            raise Invalid("segments must be an integer or list of integers")
        segments = sorted(segs)
        if segments != derived:
            raise Invalid(f"specified segments {segments} do not match derived segments {derived}")
    extra = {"code": {"repo": "AOSSIE-Org/OpenVerifiableLLM", "commit": code_commit}, "stack": stack or {},
             "finished": iso(time.time())}
    if report_path:
        try:
            lines = [l for l in Path(report_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        except (OSError, UnicodeDecodeError) as e:
            raise Invalid(f"cannot read report {report_path}: {e}") from None
        if not lines:
            raise Invalid(f"report {report_path} is empty")
        results, report = _report_results(anchor_path, release, lines[-1], segments, outcome)
        extra["stack"] = report.get("environment", extra["stack"])
        extra["local_report_sha256"] = hashlib.sha256(lines[-1].encode("utf-8")).hexdigest()
        t = report.get("time", time.time())
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise Invalid(f"invalid report timestamp {t!r}")
        try:
            extra["started"] = iso(t)
        except (TypeError, ValueError, OSError):
            raise Invalid(f"invalid report timestamp {t!r}") from None
    elif outcome is not None:
        results = [{"segment": [s, s + 1], "outcome": outcome} for s in segments]
    else:
        raise Invalid("must provide --report or an explicit --outcome")
    challenge = {"beacon_chain_hash": BEACON_CHAIN_HASH, "round": round_num, "signature": sig_hex,
                 "selection": SELECTION, "j": j, "m": m, "k": k, "previous_outcome": None}
    return seal(key, STATEMENT_TYPE, make_statement(release, challenge, results, {"key_fp": key_fp, "public_key": pk_hex}, extra))


def load_rounds(rounds_path):
    """Load a verified {round: signature_hex} mapping from JSON (supports beacon.py output)."""
    data = _read_json(rounds_path, "rounds file")
    if isinstance(data, dict) and "round" in data and "signature" in data and "rounds" not in data:
        data = [data]
    if isinstance(data, list):
        data = {str(x["round"]): x["signature"] for x in data if isinstance(x, dict) and "round" in x and "signature" in x}
    if isinstance(data, dict) and isinstance(data.get("rounds"), dict):
        data = data["rounds"]
    if not isinstance(data, dict):
        raise Invalid(f"rounds file {rounds_path} must be a JSON object")
    out = {}
    for k, v in data.items():
        sig = v.get("signature") if isinstance(v, dict) else v
        if isinstance(sig, str):
            out[str(k)] = "".join(sig.split()).lower()
    return out


def verify_receipt(envelope, anchor_path, rounds=None, allow_unverified_beacon=False):
    """Verify a standalone M1 check receipt envelope against an anchor file."""
    claimed = _decode_payload(envelope)
    p = claimed.get("predicate")
    checker = p.get("checker") if isinstance(p, dict) else None
    pk_hex = checker.get("public_key") if isinstance(checker, dict) else None
    if not _is_hex64(pk_hex):
        raise Invalid("receipt checker has no valid 32-byte public_key hex")

    st = open_envelope(envelope, STATEMENT_TYPE, pk_hex)
    if st.get("_type") != "https://in-toto.io/Statement/v1":
        raise Invalid(f"statement _type is {st.get('_type')!r}, expected in-toto Statement/v1")
    if st.get("predicateType") != PREDICATE_TYPE:
        raise Invalid(f"predicateType is {st.get('predicateType')!r}, expected {PREDICATE_TYPE!r}")
    pred = st.get("predicate")
    if not isinstance(pred, dict) or pred.get("schema") != RECEIPT_SCHEMA:
        raise Invalid("predicate schema is not ovllm.check-receipt/v0")
    release = release_of(anchor_path)
    if pred.get("release") != release:
        raise Invalid("receipt release metadata does not match the anchor file")
    expected_subjects = [{"name": "anchor.json", "digest": {"sha256": release["anchor_sha256"]}},
                         {"name": "chain-head", "digest": {"sha256": release["chain_head_sha256"]}}]
    if st.get("subject") != expected_subjects:
        raise Invalid(f"receipt subjects {st.get('subject')} do not match release digests {expected_subjects}")

    key_fp = fingerprint(pk_hex)
    if not isinstance(pred.get("checker"), dict) or pred["checker"].get("key_fp") != key_fp:
        raise Invalid("checker key_fp does not match public key fingerprint")
    ch = pred.get("challenge")
    if not isinstance(ch, dict):
        raise Invalid("challenge is not a JSON object")
    for field in ("round", "signature", "selection", "j", "m", "k"):
        if field not in ch:
            raise Invalid(f"challenge is missing required field {field!r}")
    if ch["selection"] != SELECTION:
        raise Invalid(f"selection algorithm is {ch['selection']!r}, expected {SELECTION!r}")
    if ch.get("beacon_chain_hash") != BEACON_CHAIN_HASH:
        raise Invalid(f"beacon_chain_hash is {ch.get('beacon_chain_hash')!r}, expected {BEACON_CHAIN_HASH!r}")

    n = release["chain_entries"] - 1
    j, m, k, rnd = ch["j"], ch["m"], ch["k"], ch["round"]
    _check_bounds(rnd, j, m, k, n)
    sig_norm, rand_bytes = _parse_sig(ch["signature"])
    beacon_verified = False
    if rounds is not None:
        if not isinstance(rounds, dict):
            raise Invalid("rounds must be a mapping of round -> signature hex")
        if str(rnd) in rounds:
            expected_sig = rounds[str(rnd)]
            if not isinstance(expected_sig, str) or "".join(expected_sig.split()).lower() != sig_norm:
                raise Invalid(f"drand signature for round {rnd} does not match verified beacon")
            beacon_verified = True
    if not beacon_verified and not allow_unverified_beacon:
        raise Invalid(f"beacon round {rnd} is not verified (supply --rounds or --allow-unverified-beacon)")

    expected_segments = select(seed_for(rand_bytes, release["chain_head_sha256"], key_fp, j), n, k)
    res = pred.get("results")
    if not isinstance(res, list) or len(res) != k:
        raise Invalid(f"receipt must report exactly k={k} results, got {len(res) if isinstance(res, list) else res}")
    reported = []
    for r in res:
        if not isinstance(r, dict) or "segment" not in r or "outcome" not in r:
            raise Invalid("malformed check result entry")
        seg = r["segment"]
        if not (isinstance(seg, list) and len(seg) == 2 and type(seg[0]) is int and type(seg[1]) is int and seg[1] == seg[0] + 1):
            raise Invalid(f"segment {seg} is not a valid [s, s+1] interval")
        reported.append(seg[0])
        if r["outcome"] not in OUTCOMES:
            raise Invalid(f"unknown outcome {r['outcome']!r}, expected one of {OUTCOMES}")
    if sorted(reported) != expected_segments:
        raise Invalid(f"reported segments {reported} do not match derived segments {expected_segments} for round {rnd}")

    return {"verdict": "VALID" if beacon_verified else "WELL_FORMED", "beacon_verified": beacon_verified,
            "envelope_id": envelope_id(envelope), "checker_key_fp": key_fp,
            "round": rnd, "j": j, "m": m, "segments": reported, "results": res}


def verify(url, posts, release, anchor_time, rounds=None, require_bls=False, allow_unverified_beacon=False):
    """Verify one published M2 receipt comment URL end-to-end against its registration, anchor, and drand."""
    env, posted = posts.get(url)
    claimed = _decode_payload(env)
    p0 = claimed.get("predicate")
    ch0 = p0.get("challenge") if isinstance(p0, dict) else None
    if not isinstance(ch0, dict) or not isinstance(ch0.get("registration"), dict):
        raise Invalid("not a check receipt")
    reg = Registration(ch0["registration"].get("url"), posts, release, anchor_time)
    st = open_envelope(env, STATEMENT_TYPE, reg.public_key)
    p = st.get("predicate")
    if st.get("_type") != "https://in-toto.io/Statement/v1" or st.get("predicateType") != PREDICATE_TYPE \
            or not isinstance(p, dict) or p.get("schema") != RECEIPT_SCHEMA:
        raise Invalid("not an ovllm check receipt v0")
    subjects = [{"name": "anchor.json", "digest": {"sha256": release["anchor_sha256"]}},
                {"name": "chain-head", "digest": {"sha256": release["chain_head_sha256"]}}]
    if st.get("subject") != subjects or p.get("release") != release:
        raise Invalid("receipt is bound to a different release")
    ch = p.get("challenge", {})
    if p.get("checker") != {"key_fp": reg.key_fp}:
        raise Invalid("receipt's checker is not the registered key")
    if ch.get("registration") != reg.ref():
        raise Invalid("receipt's registration reference does not match the published registration")
    j = ch.get("j")
    if ch.get("m") != reg.m or ch.get("k") != reg.k or ch.get("selection") != SELECTION \
            or ch.get("beacon_chain_hash") != beacon.CHAIN_HASH:
        raise Invalid("receipt's k, m, selection or beacon differ from the registration")
    if ch.get("R0") != reg.R0 or ch.get("round") != reg.round(j):
        raise Invalid(f"round must be R0 + j = {reg.R0} + {j}")
    prev = ch.get("previous_outcome")
    if previous_ref(reg, j, prev.get("url") if isinstance(prev, dict) else None, posts) != prev:
        raise Invalid(f"previous_outcome does not match the published outcome {j - 1}")

    sig_norm, _ = _parse_sig(ch.get("signature"))
    rounds_verified = False
    if rounds is not None and str(reg.round(j)) in rounds:
        if "".join(str(rounds[str(reg.round(j))]).split()).lower() != sig_norm:
            raise Invalid("drand signature differs from the recorded round")
        rounds_verified = True
    try:
        rand, bls_ok = beacon.verify_round(reg.round(j), sig_norm, require_bls=require_bls)
    except (ValueError, RuntimeError) as e:
        raise Invalid(f"drand round {reg.round(j)}: {e}") from None
    beacon_verified = rounds_verified or bls_ok
    if not beacon_verified and not allow_unverified_beacon:
        raise Invalid(f"beacon round {reg.round(j)} is not verified (supply --rounds, install py_ecc, or pass --allow-unverified-beacon)")

    segments = select(seed_for(rand, release["chain_head_sha256"], reg.key_fp, j), reg.n, reg.k)
    if not posted > beacon.round_time(reg.round(j)):
        raise Invalid("receipt was posted before its drand round existed")
    res = p.get("results")
    if not isinstance(res, list) or [r.get("segment") for r in res if isinstance(r, dict)] != [[s, s + 1] for s in segments]:
        raise Invalid(f"results must cover exactly the drawn segments {segments}")
    kinds = {r.get("outcome") for r in res}
    if not (kinds <= set(REPORTABLE_OUTCOMES) or kinds == {"ABANDONED"}):
        raise Invalid(f"unknown or mixed outcomes {sorted(map(str, kinds))}")
    return p | {"_posted": posted, "_url": url, "_key_fp": reg.key_fp, "_registration": reg.url,
                "_verdict": "VALID" if beacon_verified else "WELL_FORMED", "_beacon_verified": beacon_verified}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sk = sub.add_parser("keygen", help="Generate an Ed25519 keypair")
    sk.add_argument("--out", required=True); sk.add_argument("--allow-in-repo", action="store_true")

    sr = sub.add_parser("register", help="Sign a checker registration JSON for checkers/<key_fp>.json")
    sr.add_argument("--key", required=True); sr.add_argument("--k", type=int, default=1); sr.add_argument("--m", type=int, default=1)
    sr.add_argument("--handle", help="optional GitHub/Discord handle (claim only, not proof of independence)")

    ss = sub.add_parser("schedule", help="Show drand rounds R0+1..R0+m for a merged registration PR")
    ss.add_argument("--registration", required=True)

    for cmd in ("derive", "sign", "abandon"):
        s = sub.add_parser(cmd)
        s.add_argument("--registration"); s.add_argument("--round", type=int); s.add_argument("--signature")
        s.add_argument("--j", type=int, default=1 if cmd != "abandon" else None, required=(cmd == "abandon"))
        s.add_argument("--k", type=int, default=1)
        if cmd == "derive":
            s.add_argument("--key-fp"); s.add_argument("--quiet", action="store_true")
        else:
            s.add_argument("--key", required=True); s.add_argument("--previous"); s.add_argument("--out")
        if cmd == "sign":
            s.add_argument("--segment", type=int, nargs="+"); s.add_argument("--outcome", choices=OUTCOMES)
            s.add_argument("--report"); s.add_argument("--m", type=int, default=1); s.add_argument("--code-commit", default="")
        if cmd == "abandon":
            s.add_argument("--reason", required=True)

    sv = sub.add_parser("verify", help="Verify a local receipt JSON file or GitHub comment URL")
    sv.add_argument("target", help="Receipt JSON path or GitHub issue comment URL")

    for name, s in sub.choices.items():
        if name != "keygen":
            s.add_argument("--anchor", required=True, help="Release anchor.json")
            s.add_argument("--anchor-time", type=int, help="Skip RFC 3161 .tsr check and use this unix timestamp")
            s.add_argument("--posts", help="JSON mirror of GitHub PR/comment posts")
            s.add_argument("--registry", default=REGISTRY)
            s.add_argument("--rounds", help="JSON {round: signature} of verified drand rounds")
            s.add_argument("--require-bls", action="store_true", help="Require py_ecc BLS verification")
            s.add_argument("--allow-unverified-beacon", action="store_true")
    return p


def _get_sig(r, rounds, rounds_path):
    if rounds is not None:
        if str(r) not in rounds:
            raise Invalid(f"drand round {r} is not in {rounds_path}")
        return rounds[str(r)]
    try:
        return beacon.fetch_round(r)["signature"]
    except (OSError, ValueError) as e:
        raise Invalid(str(e)) from None


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "keygen":
            print(json.dumps(keygen(a.out, a.allow_in_repo), indent=2))
            return 0
        if a.anchor_time is not None:
            print("WARNING: --anchor-time: the anchor's RFC 3161 timestamps are not checked", file=sys.stderr)

        # Standalone M1 local modes (no --registration and target isn't a URL)
        if a.cmd == "verify" and not a.target.startswith(("http://", "https://")):
            if not Path(a.target).exists():
                raise Invalid(f"receipt file {a.target} not found")
            env = _read_json(a.target, "receipt")
            rounds = load_rounds(a.rounds) if a.rounds else None
            print(json.dumps(verify_receipt(env, a.anchor, rounds=rounds, allow_unverified_beacon=a.allow_unverified_beacon), indent=2))
            return 0
        if a.cmd == "derive" and not a.registration:
            if not (a.round and a.signature and a.key_fp):
                raise Invalid("derive requires --registration OR (--round, --signature, and --key-fp)")
            rel = release_of(a.anchor)
            _check_bounds(a.round, a.j, 1, a.k, rel["chain_entries"] - 1)
            segs = select(seed_for(parse_randomness(a.signature), rel["chain_head_sha256"], a.key_fp, a.j), rel["chain_entries"] - 1, a.k)
            print(" ".join(map(str, segs)) if a.quiet else json.dumps({"j": a.j, "round": a.round, "segments": segs}, indent=2))
            return 0
        if a.cmd == "sign" and not a.registration:
            if not (a.round and a.signature):
                raise Invalid("sign requires --registration OR (--round and --signature)")
            data = json.dumps(sign_receipt(load_key(a.key), a.anchor, a.round, a.signature, a.segment, a.outcome,
                                           a.j, a.m, a.k, a.code_commit, report_path=a.report), indent=2)
            if a.out:
                try: Path(a.out).write_text(data, encoding="utf-8")
                except OSError as e: raise Invalid(f"cannot write receipt {a.out}: {e}") from None
            else:
                print(data)
            return 0

        # M2 GitHub registration / anchor timestamp protocol modes
        release, anchor_time = anchor_release(a.anchor, a.anchor_time)
        if a.cmd == "register":
            key = load_key(a.key)
            n = release["chain_entries"] - 1
            if type(a.k) is not int or type(a.m) is not int or not (1 <= a.k <= n and 1 <= a.m <= MAX_M):
                raise Invalid(f"k must be in 1..{n} and m in 1..{MAX_M}")
            pk = public_hex(key)
            body = {"_type": REGISTRATION_SCHEMA, "key_fp": fingerprint(pk), "public_key": pk, "release": release,
                    "k": a.k, "m": a.m, "beacon": {"network": "drand/quicknet", "chain_hash": beacon.CHAIN_HASH}, "handle_claim": a.handle}
            print(json.dumps(seal(key, REGISTRATION_TYPE, body), indent=1))
            print(f"save this as checkers/{body['key_fp']}.json and open a pull request that adds only that file", file=sys.stderr)
            return 0

        if a.posts:
            print("WARNING: --posts: verifying against a mirror file, not GitHub; the result is only as trustworthy as whoever wrote the mirror",
                  file=sys.stderr)
        posts = Posts(_read_json(a.posts, "posts mirror") if a.posts else None, registry=a.registry)
        rounds = load_rounds(a.rounds) if a.rounds else None

        if a.cmd == "verify":
            out = verify(a.target, posts, release, anchor_time, rounds, require_bls=a.require_bls,
                         allow_unverified_beacon=a.allow_unverified_beacon)
            print(json.dumps({"verdict": out["_verdict"], "beacon_verified": out["_beacon_verified"],
                              "source": "mirror" if a.posts else "github", "key_fp": out["_key_fp"],
                              "j": out["challenge"]["j"], "m": out["challenge"]["m"], "round": out["challenge"]["round"],
                              "results": out["results"], "first_registration": "not checked here; run receipts_report.py"}))
            return 0

        reg = Registration(a.registration, posts, release, anchor_time)
        if a.cmd == "schedule":
            print(json.dumps({"key_fp": reg.key_fp, "registered": iso(reg.time), "R0": reg.R0, "k": reg.k, "m": reg.m,
                              "rounds": {j: {"round": reg.round(j), "available": iso(beacon.round_time(reg.round(j)))}
                                         for j in range(1, reg.m + 1)}}))
            return 0

        r = reg.round(a.j)
        if time.time() < beacon.round_time(r):
            raise Invalid(f"round {r} starts at {iso(beacon.round_time(r))}; it doesn't exist yet")
        sig = _get_sig(r, rounds, a.rounds)
        segments = reg.segments(a.j, sig, require_bls=a.require_bls)
        if a.cmd == "derive":
            print(" ".join(map(str, segments)) if a.quiet else json.dumps({"j": a.j, "round": r, "segments": segments}))
            return 0

        key = load_key(a.key)
        if public_hex(key) != reg.public_key:
            raise Invalid("this key is not the registered key")
        prev = previous_ref(reg, a.j, a.previous, posts)
        if a.cmd == "abandon":
            results = [{"segment": [s, s + 1], "outcome": "ABANDONED"} for s in segments]
            extra = {"reason": a.reason, "finished": iso(time.time())}
        else:
            if not a.report:
                raise Invalid("sign --registration requires --report")
            if a.outcome is not None and a.outcome not in ("WRONG_STACK", "ERROR"):
                raise Invalid("sign --registration only allows --outcome WRONG_STACK or ERROR (MATCH/MISMATCH come from --report)")
            try:
                lines = [l for l in Path(a.report).read_text(encoding="utf-8").splitlines() if l.strip()]
            except (OSError, UnicodeDecodeError) as e:
                raise Invalid(f"cannot read report {a.report}: {e}") from None
            if not lines:
                raise Invalid(f"report {a.report} is empty")
            results, report = _report_results(a.anchor, release, lines[-1], segments, a.outcome)
            t = report.get("time", 0)
            if isinstance(t, bool) or not isinstance(t, (int, float)):
                raise Invalid(f"invalid report timestamp {t!r}")
            extra = {"code": {"repo": "AOSSIE-Org/OpenVerifiableLLM", "commit": a.code_commit},
                     "stack": report.get("environment"), "final_state_digest": report.get("chain_head"),
                     "local_report_sha256": hashlib.sha256(lines[-1].encode("utf-8")).hexdigest(),
                     "started": iso(t), "finished": iso(time.time())}
        ch = {"registration": reg.ref(), "R0": reg.R0, "j": a.j, "m": reg.m, "round": r,
              "previous_outcome": prev, "beacon_chain_hash": beacon.CHAIN_HASH,
              "signature": sig, "selection": SELECTION, "k": reg.k}
        out_json = json.dumps(seal(key, STATEMENT_TYPE, make_statement(release, ch, results, {"key_fp": reg.key_fp}, extra)), indent=1)
        if a.out:
            try: Path(a.out).write_text(out_json, encoding="utf-8")
            except OSError as e: raise Invalid(f"cannot write receipt {a.out}: {e}") from None
        else:
            print(out_json)
        return 0
    except Invalid as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
