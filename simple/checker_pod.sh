#!/usr/bin/env bash
# One-click independent check of the published run, for a fresh RTX 5090 pod
# (image runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404, at least 60 GB container disk).
# It downloads the release's own code from Hugging Face at a pinned revision, runs
# verify_segment.sh on random segments (K, default 1), and prints one result line to paste.
# Everything checked (record, checkpoints, data) comes from that same revision, and the
# result is PASS only if the record matches the release's timestamped anchor.
#   curl -fsSL https://raw.githubusercontent.com/AOSSIE-Org/OpenVerifiableLLM/<commit>/simple/checker_pod.sh | bash
set -uo pipefail
export WORK=${WORK:-/workspace} PIP_BREAK_SYSTEM_PACKAGES=1
REPO=AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence
REV=${REV:-96dc282a9803616c6b30bb31bfc3a0b91a7191e6}
RUN_PATH=${RUN_PATH:-release/simple-run}
GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)
echo "GPU: $GPU"
case "$GPU" in *"RTX 5090"*) ;; *) echo "WARNING: the run was trained on an RTX 5090; other GPU types are expected to MISMATCH";; esac
mkdir -p "$WORK" && cd "$WORK"
# Hash-pinned install on top of the image (which has torch and numpy). The lock is fetched from
# GitHub and must have this exact SHA-256 (requirements/pod.lock; pod.in lists the packages).
POD_LOCK_COMMIT=06bf3d5cd906afcf6c4353ee2b9548df12e73cbe
POD_LOCK_SHA256=026ab3c377855e32bdfa81b48a561f67cb77afa81fa6bfef4211ec4ca6a01f2c
curl -fsSL -o pod.lock "https://raw.githubusercontent.com/AOSSIE-Org/OpenVerifiableLLM/$POD_LOCK_COMMIT/requirements/pod.lock"
echo "$POD_LOCK_SHA256  pod.lock" | sha256sum -c --quiet - || { echo "pod.lock does not match the pinned hash" >&2; exit 1; }
pip install -q --require-hashes -r pod.lock || { echo "OVL check FAIL: pod.lock install failed"; exit 1; }
python3 - "$REPO" "$REV" "$RUN_PATH" <<'PY' || { echo "OVL check FAIL: snapshot download failed"; exit 1; }
import sys
from huggingface_hub import snapshot_download
repo, rev, path = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", revision=rev, token=False, local_dir="pub",
                  allow_patterns=[f"{path}/code/**", "release/simple-run/code/**",
                                  f"{path}/anchor.json", f"{path}/anchor.*.tsr"])
PY
CODE=pub/$RUN_PATH; [ -d "$CODE/code" ] || CODE=pub/release/simple-run
# The release's fetch.sh downloads from the moving `main` branch. Point it at the pinned
# revision, so the record, checkpoints and data checked are the ones this line attests.
sed -i.bak "s|/resolve/main/|/resolve/$REV/|" "$CODE/code/simple/fetch.sh"
rm -f "$CODE/code/simple/fetch.sh.bak"
grep -q "/resolve/$REV/" "$CODE/code/simple/fetch.sh" || { echo "OVL check FAIL: could not pin downloads to $REV"; exit 1; }
cd "$CODE"
BEFORE_COUNTS=$(python3 - "$WORK/hf/$RUN_PATH" <<'PY'
import sys
from pathlib import Path
d = Path(sys.argv[1])
counts = []
for name in ("local-verifications.jsonl", "verifications.jsonl"):
    p = d / name
    counts.append(str(len([l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]) if p.is_file() else 0))
print(" ".join(counts))
PY
) || { echo "OVL check FAIL: could not inspect existing verification records"; exit 1; }
read -r BEFORE_LOCAL BEFORE_VERIF <<<"$BEFORE_COUNTS"
RUN_PATH=$RUN_PATH bash code/simple/verify_segment.sh 2>&1 | tee "$WORK/verify.log"
VERIFY_RC=${PIPESTATUS[0]}
# The anchor's timestamp check needs openssl and the system CA certificates.
command -v openssl >/dev/null && [ -f /etc/ssl/certs/ca-certificates.crt ] || { apt-get update -qq && apt-get install -y -qq openssl ca-certificates; } >/dev/null
python3 - "$WORK/hf/$RUN_PATH" "$WORK/pub/$RUN_PATH" "$GPU" "$REV" "$VERIFY_RC" "$BEFORE_LOCAL" "$BEFORE_VERIF" <<'PY'
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

run, pub, gpu, rev = sys.argv[1:5]
verify_rc, before_local, before_verif = (int(x) for x in sys.argv[5:8])

def read_new_record(run_dir, prev_local, prev_verif):
    for name, prev in (("local-verifications.jsonl", prev_local), ("verifications.jsonl", prev_verif)):
        path = Path(run_dir) / name
        if path.is_file():
            lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(lines) > prev:
                return json.loads(lines[-1])
    return None

try:
    r = read_new_record(run, before_local, before_verif)
except (OSError, json.JSONDecodeError) as err:
    sys.exit(f"\nOVL check FAIL: could not read verification record ({err})")
if r is None:
    sys.exit(f"\nOVL check FAIL: verify_segment exited {verify_rc} with no new result recorded; see the log above")

# The checked record must be the one the release anchored and timestamped.
with open(f"{run}/chain.jsonl", encoding="utf-8") as fh:
    chain = [json.loads(l) for l in fh.read().splitlines()]
head = hashlib.sha256(json.dumps(chain[-1], sort_keys=True).encode()).hexdigest()
try:
    with open(f"{pub}/anchor.json", encoding="utf-8") as fh:
        anchor = json.load(fh)
    anchored = (len(chain), head) == (anchor["chain_entries"], anchor["chain_head_sha256"])
except (OSError, KeyError, ValueError):
    anchored = False
print(f"\nanchor: chain head {head[:16]}… {'MATCH' if anchored else 'MISMATCH or missing'} ({len(chain)} entries)")

ca = next((p for p in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt") if os.path.exists(p)), None)
openssl = shutil.which("openssl")

def verify_tsr(tsr_path, trust_args):
    v = subprocess.run(
        ["openssl", "ts", "-verify", "-in", tsr_path, "-data", f"{pub}/anchor.json", *trust_args],
        capture_output=True, text=True,
    )
    # Both are required: a nonzero exit is a failure even if the output has the OK line (as in stamp.py).
    ok = v.returncode == 0 and "Verification: OK" in v.stdout
    return ok, ("timestamp OK" if ok else "timestamp FAILED")

digi_tsr = f"{pub}/anchor.digicert.tsr"
if openssl and ca and os.path.exists(digi_tsr):
    digi_ok, digi_msg = verify_tsr(digi_tsr, ["-CAfile", ca])
else:
    digi_ok, digi_msg = False, "timestamp NOT CHECKED (no openssl, CA bundle or .tsr)"
print(f"anchor: DigiCert {digi_msg}")

# Use simple/stamp.py's shared certificate fetcher when present so FreeTSA cert/fingerprint checks (#462) live in one place.
def fetch_freetsa_certs(cert_dir):
    stamp_path = Path.cwd() / "code" / "simple" / "stamp.py"
    if stamp_path.is_file():
        import importlib.util
        spec = importlib.util.spec_from_file_location("_release_stamp", stamp_path)
        if spec and spec.loader:
            release_stamp = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(release_stamp)
            if hasattr(release_stamp, "freetsa_certs"):
                return release_stamp.freetsa_certs(cert_dir)
    ca_pem = Path(cert_dir) / "cacert.pem"
    tsa_crt = Path(cert_dir) / "tsa.crt"
    for url, dest in (
        ("https://freetsa.org/files/cacert.pem", ca_pem),
        ("https://freetsa.org/files/tsa.crt", tsa_crt),
    ):
        dest.write_bytes(urllib.request.urlopen(url, timeout=30).read())
    return ca_pem, tsa_crt


free_tsr = f"{pub}/anchor.freetsa.tsr"
if openssl and os.path.exists(free_tsr):
    try:
        with tempfile.TemporaryDirectory() as d:
            ca_pem, tsa_crt = fetch_freetsa_certs(d)
            free_ok, free_msg = verify_tsr(free_tsr, ["-CAfile", str(ca_pem), "-untrusted", str(tsa_crt)])
    except (OSError, ValueError):
        free_ok, free_msg = False, "timestamp NOT CHECKED (FreeTSA cert fetch failed)"
else:
    free_ok, free_msg = False, "timestamp NOT CHECKED (no openssl or .tsr)"
print(f"anchor: FreeTSA {free_msg}")

stamped = digi_ok and free_ok
stamp = "timestamp OK" if stamped else f"DigiCert {digi_msg}, FreeTSA {free_msg}"

segs = [c for c in r.get("checks", []) if "segment" in c]
result = "PASS" if verify_rc == 0 and r.get("result") == "PASS" and segs and anchored and stamped else "FAIL"
torch_ver = r.get("environment", {}).get("torch", "unknown")

# Name the segments that train (end entry has a later global_step) apart from those without an
# update (a transition or a fork entry) and any whose step counts can't be read (unclassified),
# so a reader can count the training updates replayed; with none (and no unclassified segment,
# which may have trained), the line says so. Same rule as
# simple/segments.py, read from the chain because the release's own code may predate it.
def step(i):
    control = chain[i].get("control") if 0 <= i < len(chain) and isinstance(chain[i], dict) else None
    value = control.get("global_step") if isinstance(control, dict) else None
    return value if type(value) is int else None

def updates(k):
    a, b = step(k), step(k + 1)
    return None if a is None or b is None else b > a

def part(label, cs):
    return f"{label}{'s' if len(cs) > 1 else ''} " + ", ".join(
        f"{c['segment'][0]} {'MATCH' if c['match'] else 'MISMATCH'}" for c in cs)

training = [c for c in segs if updates(c["segment"][0]) is True]
unclassified = [c for c in segs if updates(c["segment"][0]) is None]
groups = [part("training segment", training)] if training else [] if unclassified else ["0 training updates replayed"]
groups += [part(label, cs) for label, cs in (
    ("no-update segment", [c for c in segs if updates(c["segment"][0]) is False]),
    ("unclassified segment", unclassified)) if cs]
# A record from a verify that kept its random pick says how many draws were asked for and made.
pick = r.get("random") if isinstance(r.get("random"), dict) else None
draws = f" | {len(pick.get('drawn', []))} of {pick.get('requested')} random draws" if pick else ""
print("\n===== paste this line =====")
print(f"OVL check {result}: " + "; ".join(groups) + draws
      + f" | anchor {'MATCH' if anchored else 'MISMATCH'}, {stamp} | {gpu} | torch {torch_ver}"
      + f" | final state {r['chain_head'][:12]} | release {rev[:8]} | {time.strftime('%Y-%m-%d', time.gmtime())}")
print("============================\nDone. Terminate this pod now so it stops billing.")
sys.exit(0 if result == "PASS" else 1)
PY
