#!/usr/bin/env bash
# Check part of a published OpenVerifiableLLM training run on your own GPU (same GPU type
# and software as recorded in chain.jsonl entry 0). Each run picks fresh random segments that
# train, plus every segment without a training update (about a second each, after its
# checkpoint download), so many independent checkers together cover the whole run.
#   bash simple/verify_segment.sh                 # 1 random segment (~10-20 min)
#   K=3 bash simple/verify_segment.sh             # 3 random segments
#   SEGMENTS="7 8" bash simple/verify_segment.sh  # chosen segments
#   REV=<dataset commit> bash simple/verify_segment.sh   # check a fixed release, not `main`
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:-/workspace}
PREP_ID=8de1d60065b1e8e084c31c202e47367f28c8b89f11b4e895873f775bc0f7ba68
RUN_PATH=${RUN_PATH:-release/simple-run}   # where the run is published in $REPO
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
python - "${SEGMENTS:-}" "${K:-1}" <<'PY'
import sys
segs_raw, k_raw = sys.argv[1:]
if segs_raw != "":
    parts = segs_raw.split()
    if not parts or any(not (p.isascii() and p.isdigit()) for p in parts):
        sys.exit(f"SEGMENTS must be non-empty non-negative integers, got {segs_raw!r}")
else:
    if not (k_raw.isascii() and k_raw.isdigit()) or int(k_raw) <= 0:
        sys.exit(f"K must be a positive integer, got {k_raw!r}")
PY
source simple/fetch.sh
# Hash-pinned on top of the image (which has torch and numpy): see requirements/pod.in.
pip install --break-system-packages -q --require-hashes -r requirements/pod.lock
# Stop before the large downloads if this machine cannot recompute a segment.
python - <<'GPU'
import sys
sys.path.insert(0, "simple")
from ovl import require_gpu
require_gpu("Recomputing a segment")
GPU
fetch "$RUN_PATH/chain.jsonl"
RUN=$WORK/hf/$RUN_PATH
SELECTION=$WORK/random-selection.json
PICK=$(python - "$RUN/chain.jsonl" "${SEGMENTS:-}" "${K:-1}" "$SELECTION" <<'PY'
import json, sys
chain_path, segs_raw, k_raw = sys.argv[1:4]
selection_path = sys.argv[4] if len(sys.argv) > 4 else None
try:
    with open(chain_path, encoding="utf-8") as fh:
        entries = [json.loads(line) for line in fh.read().splitlines()]
except (OSError, json.JSONDecodeError) as err:
    sys.exit(f"{chain_path} could not be parsed: {err}")
n = len(entries) - 1
if n <= 0:
    sys.exit(f"{chain_path} has {len(entries)} entries; need at least 2 to verify a segment")
if segs_raw != "":
    chosen = []
    for p in segs_raw.split():
        idx = int(p)
        if not (0 <= idx < n):
            sys.exit(f"segment {idx} out of range 0..{n - 1}")
        if idx not in chosen:
            chosen.append(idx)
    print(*sorted(chosen))
else:
    # Draws come from segments that train, from the fork point on, and every segment without an
    # update in that range is replayed too; the draw lines keep the two apart (on stderr, so the
    # pick stays the only output). The rule lives in simple/segments.py, which
    # `ovl.py verify --random` also uses. A record with an unclassified segment or more than one
    # fork entry stops here.
    sys.path.insert(0, "simple")
    import segments
    try:
        selection = segments.random_selection(entries, int(k_raw))
    except ValueError as err:
        sys.exit(f"random check: {err}")
    for line in segments.draw_lines(selection):
        print(line, file=sys.stderr)
    if selection_path:  # ovl.py verify --selection checks it and keeps it in the report
        with open(selection_path, "w", encoding="utf-8") as fh:
            json.dump(selection, fh)
    print(*sorted(selection["drawn"] + selection["no_update"]))
PY
)
read -r -a PICK_ARR <<< "$PICK"
# Only the checkpoints at the start of the chosen segments are needed; a fork entry also loads ckpt-(k+1).
CKPT_LIST=$(python - "$RUN/chain.jsonl" "$RUN_PATH" "${PICK_ARR[@]}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as fh:
    entries = [json.loads(line) for line in fh.read().splitlines()]
run = sys.argv[2]
need = set()
for k in map(int, sys.argv[3:]):
    need.add(k)
    if k + 1 < len(entries) and entries[k + 1].get("kind") == "fork":
        need.add(k + 1)
for i in sorted(need):
    print(f"{run}/ckpt-{i:05d}.pt")
PY
)
CKPTS=()
while IFS= read -r ckpt; do
  [ -n "$ckpt" ] && CKPTS+=("$ckpt")
done <<< "$CKPT_LIST"
fetch $(for f in $PREP_FILES; do echo "prepared/$PREP_ID/$f"; done) "$RUN_PATH/recipe.json" "$RUN_PATH/anchor.json" \
  "$RUN_PATH/anchor.digicert.tsr" "$RUN_PATH/anchor.freetsa.tsr" \
  "${CKPTS[@]}"
check_prep "$WORK/hf/prepared/$PREP_ID"
# verify checks the anchor's two timestamps with openssl against the system CA certificates.
command -v openssl >/dev/null && [ -f /etc/ssl/certs/ca-certificates.crt ] || { apt-get update -qq && apt-get install -y -qq openssl ca-certificates; } >/dev/null
# --anchor makes a missing or different anchor.json fail instead of being skipped.
# A random pick also passes --selection, so the report keeps its draws apart from the added checks.
SELECTION_ARGS=()
if [ -z "${SEGMENTS:-}" ]; then SELECTION_ARGS=(--selection "$SELECTION"); fi
python simple/ovl.py verify --data "$WORK/hf/prepared/$PREP_ID" --run "$RUN" --anchor "$RUN/anchor.json" \
  --segment "${PICK_ARR[@]}" ${SELECTION_ARGS[@]+"${SELECTION_ARGS[@]}"}
