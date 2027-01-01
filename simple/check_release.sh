#!/usr/bin/env bash
# The consistency check of the released model in one command, on any computer, no GPU.
#
#   git clone --depth 1 https://github.com/AOSSIE-Org/OpenVerifiableLLM
#   bash OpenVerifiableLLM/simple/check_release.sh            # works in ./ovl-check
#
# It makes a Python environment (CPU-only PyTorch), downloads the release without its
# checkpoints, checks the four required files against the anchored hash list, then runs
# `ovl.py verify`: the record's hash chain, its two timestamps, and the released weights.
# Takes about 2 minutes. Needs Python 3.12 or newer, git, openssl and network access. Set OVL_PYTHON to use an existing
# Python that already has torch, numpy and huggingface_hub, and skip the install.
# It recomputes no training: that needs an RTX 5090 (docs/verify.md).
set -euo pipefail

WORK=${1:-ovl-check}
RUN_PATH=${RUN_PATH:-release/simple-run}
# The dataset commit to download. The exclusion fork was anchored later, at ede900b8 (docs/verify.md).
REV=${REV:-96dc282a9803616c6b30bb31bfc3a0b91a7191e6}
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
  # The marker is written last, so an install that stopped halfway is redone, not skipped.
  if [ -z "$PY" ] || [ ! -f "$WORK/venv/.ovl-installed" ]; then
    echo "== Python environment in $WORK/venv"
    rm -f "$WORK/venv/.ovl-installed"
    "$BASE" -m venv "$WORK/venv"
    PY=$(venv_python "$WORK/venv")
    [ -n "$PY" ] || fail "venv created in $WORK/venv, but no Python interpreter was found"
    "$PY" -m pip install -q --upgrade pip
    # On Linux the default PyTorch download includes CUDA (several GB); this check needs only the CPU.
    [ "$(uname -s)" = Linux ] && TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu) || TORCH_INDEX=()
    # macOS has bash 3.2, where "${TORCH_INDEX[@]}" alone is an unbound variable when the array is empty.
    "$PY" -m pip install -q ${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"} torch
    "$PY" -m pip install -q numpy huggingface_hub
    touch "$WORK/venv/.ovl-installed"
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

echo "== Downloading $RUN_PATH at $REV (without checkpoints)"
"$PY" - "$REPO" "$RUN_PATH" "$WORK" "$REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, path, out, rev = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", revision=rev,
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
