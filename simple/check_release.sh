#!/usr/bin/env bash
# The consistency check of the released model in one command, on any computer, no GPU.
#
#   git clone --depth 1 https://github.com/AOSSIE-Org/OpenVerifiableLLM
#   bash OpenVerifiableLLM/simple/check_release.sh            # works in ./ovl-check
#
# It makes a Python environment (CPU-only PyTorch; every package pinned by sha256 in
# requirements/check.lock), downloads the release without its
# checkpoints, checks the four required files against the anchored hash list, then runs
# `ovl.py verify`: the record's hash chain, its two timestamps, and the released weights.
# Takes about 2 minutes. Needs Python 3.12 or newer, git, openssl and network access. Set OVL_PYTHON to use an existing
# Python that already has torch, numpy and huggingface_hub, and skip the install.
# It recomputes no training: that needs an RTX 5090 (docs/verify.md).
set -euo pipefail

WORK=${1:-ovl-check}
RUN_PATH=${RUN_PATH:-release/simple-run}
REPO=AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
fail() { echo "OVL release check FAIL: $*" >&2; exit 1; }

venv_python() {
  if [ -x "$1/bin/python" ]; then
    printf '%s\n' "$1/bin/python"
  elif [ -x "$1/Scripts/python.exe" ]; then
    printf '%s\n' "$1/Scripts/python.exe"
  fi
}

command -v openssl >/dev/null || fail "openssl not found; it checks the record's timestamps"
if [ -n "${OVL_PYTHON:-}" ]; then
  PY=$OVL_PYTHON
else
  BASE=$(command -v python3 || command -v python) || fail "Python 3.12 or newer not found"
  "$BASE" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || fail "needs Python 3.12 or newer, found $("$BASE" -V)"
  PY=$(venv_python "$WORK/venv")
  # Every package is pinned by version and sha256 in requirements/check.lock (check.in lists them).
  # The marker holds the lock's hash and is written last. An install that stopped halfway, or one
  # made from another lock, is redone, not skipped.
  LOCK=$CODE/requirements/check.lock
  LOCK_ID=$("$BASE" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$LOCK") \
    || fail "$LOCK not found; run this script from a checkout of the repository"
  [ -n "$LOCK_ID" ] || fail "could not hash $LOCK"
  if [ -z "$PY" ] || [ "$(cat "$WORK/venv/.ovl-installed" 2>/dev/null)" != "$LOCK_ID" ]; then
    echo "== Python environment in $WORK/venv"
    rm -f "$WORK/venv/.ovl-installed"
    "$BASE" -m venv "$WORK/venv"
    PY=$(venv_python "$WORK/venv")
    [ -n "$PY" ] || fail "venv created in $WORK/venv, but no Python interpreter was found"
    # CPU-only PyTorch: the lock takes it from the PyTorch CPU index, except on macOS (PyPI).
    "$PY" -m pip install -q --require-hashes -r "$CODE/requirements/check.lock" || fail "could not install requirements/check.lock; set OVL_PYTHON to use your own environment"
    printf '%s\n' "$LOCK_ID" > "$WORK/venv/.ovl-installed"
  fi
fi
# python.org's Python on macOS has no CA certificates until its "Install Certificates" step is run, and
# verify downloads the FreeTSA certificates over https. Use the system's bundle when Python finds none.
# The default file or directory may exist and hold no certificate, so try to load one. In a directory
# OpenSSL finds a certificate only by its subject hash, in a file such as 01234567.0.
if [ -z "${SSL_CERT_FILE:-}${SSL_CERT_DIR:-}" ] && [ -f /etc/ssl/cert.pem ] && "$PY" -c 'import ssl, subprocess, sys
from pathlib import Path
def usable(path):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        context.load_verify_locations(path)
    except OSError:
        return False
    return context.cert_store_stats()["x509_ca"] > 0
def named_by_hash(path):
    r = subprocess.run(["openssl", "x509", "-noout", "-hash", "-in", path], capture_output=True, text=True)
    return r.stdout.strip() == path.stem
p = ssl.get_default_verify_paths()
sys.exit(bool(p.cafile and usable(p.cafile)) or
         any(usable(f) and named_by_hash(f) for f in Path(p.capath or "/nonexistent").glob("[0-9a-f]*.0")))'; then
  export SSL_CERT_FILE=/etc/ssl/cert.pem
fi

echo "== Downloading $RUN_PATH (without checkpoints)"
"$PY" - "$REPO" "$RUN_PATH" "$WORK" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, path, out = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", revision="96dc282a9803616c6b30bb31bfc3a0b91a7191e6",
                  allow_patterns=[f"{path}/{name}" for name in (
                      "anchor.json", "anchor.digicert.tsr", "anchor.freetsa.tsr", "release-hashes.txt",
                      "base-model.pt", "conversation-model.pt", "chain.jsonl", "recipe.json")], local_dir=out)
PY
RUN=$WORK/$RUN_PATH

echo "== Checking the hash list against the anchor and the files against the list"
"$PY" "$CODE/simple/check_release_hashes.py" "$RUN" || fail "release hash check failed"

echo "== Checking the record and the released weights"
OVL_DEVICE=cpu "$PY" "$CODE/simple/ovl.py" verify --run "$RUN" --weights "$RUN/conversation-model.pt" \
  || fail "verify did not pass (see above)"
echo "OVL release check PASS: the released model matches its timestamped training record."
