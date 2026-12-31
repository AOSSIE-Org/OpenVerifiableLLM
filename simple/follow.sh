#!/usr/bin/env bash
# Run on a second GPU pod while training runs on the first. It keeps an off-pod copy of the
# run (every checkpoint and the chain) and recomputes each segment as soon as its closing
# boundary exists, so by the end of training every segment has been checked on a different
# machine. Use the same GPU type and image as training.
#   TRAIN=root@HOST TRAIN_PORT=PORT bash simple/follow.sh
# Needs SSH access to the training pod with the default SSH key. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:-/workspace}
PREP_ID=8de1d60065b1e8e084c31c202e47367f28c8b89f11b4e895873f775bc0f7ba68
PREP=$WORK/hf/prepared/$PREP_ID
MIRROR=$WORK/mirror
REMOTE_RUN=${REMOTE_RUN:-/workspace/run}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
source simple/fetch.sh
command -v rsync >/dev/null || { apt-get update -qq && apt-get install -y -qq rsync; } >/dev/null
# Hash-pinned on top of the image (which has torch and numpy): see requirements/pod.in.
pip install --break-system-packages -q --require-hashes -r requirements/pod.lock
fetch $(for f in $PREP_FILES; do echo "prepared/$PREP_ID/$f"; done)
check_prep "$PREP"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee "$WORK/follower-gpu.txt"
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -p ${TRAIN_PORT:-22}"
mkdir -p "$MIRROR"
touch "$WORK/segments.txt"   # one line per checked segment: k MATCH|MISMATCH

while true; do
  # Checkpoints are renamed into place before their chain entry is written, so a listed
  # ckpt-*.pt is complete. Copy the chain to a temporary file and keep only whole lines.
  rsync -a --ignore-existing -e "$SSH" --include 'ckpt-[0-9]*.pt' --include 'recipe.json' \
    --include '*-model.pt' --exclude '*' "$TRAIN:$REMOTE_RUN/" "$MIRROR/" || { sleep 60; continue; }
  if $SSH "${TRAIN}" cat "$REMOTE_RUN/chain.jsonl" > "$MIRROR/chain.tmp" 2>/dev/null; then
    python3 - "$MIRROR" <<'PY'
import hashlib, json, os, sys, tempfile
from pathlib import Path

d = Path(sys.argv[1])


def read_prefix(path, stop_on_bad):
    entries, raw_lines = [], []
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            try:
                entry = json.loads(raw)
            except ValueError as err:
                if stop_on_bad:
                    break
                raise ValueError(f"invalid JSON ({err.msg})") from err
            want = hashlib.sha256(json.dumps(entries[-1], sort_keys=True).encode()).hexdigest() if entries else None
            if (
                not isinstance(entry, dict)
                or not {"index", "previous"} <= entry.keys()
                or isinstance(entry["index"], bool)
                or entry["index"] != len(entries)
                or entry["previous"] != want
            ):
                if stop_on_bad:
                    break
                raise ValueError(f"invalid entry at index {len(entries)}")
            entries.append(entry)
            raw_lines.append(raw if raw.endswith("\n") else raw + "\n")
    return entries, raw_lines


good, raw_good = read_prefix(d / "chain.tmp", stop_on_bad=True)

chain_path = d / "chain.jsonl"
existing = []
if chain_path.is_file():
    try:
        existing, _ = read_prefix(chain_path, stop_on_bad=False)
    except (OSError, ValueError) as err:
        corrupt_path = d / "chain.jsonl.corrupt"
        (d.parent / "segments.txt").write_text("", encoding="utf-8")
        quarantine = Path(tempfile.mkdtemp(prefix="quarantine-", dir=d))
        for pattern in ("ckpt-[0-9]*.pt", "*-model.pt", "recipe.json"):
            for artifact in d.glob(pattern):
                artifact.rename(quarantine / artifact.name)
        os.replace(chain_path, corrupt_path)
        existing = []
        print(f"local chain.jsonl invalid ({err}), moved to {corrupt_path.name}", flush=True)

if good and len(good) >= len(existing) and good[:len(existing)] == existing:
    part = d / "chain.part"
    with part.open("w", encoding="utf-8") as fh:
        fh.writelines(raw_good)
    os.replace(part, chain_path)
elif existing and len(good) < len(existing) and good == existing[:len(good)]:
    print(f"chain.tmp truncated ({len(good)} < {len(existing)}), keeping local chain.jsonl", flush=True)
elif existing:
    local = hashlib.sha256(json.dumps(existing[-1], sort_keys=True).encode()).hexdigest()
    remote = hashlib.sha256(json.dumps(good[-1], sort_keys=True).encode()).hexdigest()
    sys.exit(f"chain.tmp diverges from local chain.jsonl: local head {local}, remote head {remote}")
PY
  fi
  [ -f "$MIRROR/chain.jsonl" ] || { sleep 60; continue; }
  n=$(wc -l < "$MIRROR/chain.jsonl")
  for ((k = 0; k < n - 1; k++)); do
    grep -q "^$k " "$WORK/segments.txt" && continue
    [ -f "$MIRROR/$(printf 'ckpt-%05d.pt' "$k")" ] || continue
    # Record only the verifier's verdict; a crash (missing package, OOM) is retried next round.
    out=$(python simple/ovl.py verify --data "$PREP" --run "$MIRROR" --segment "$k" --no-anchor 2>&1 | tee -a "$WORK/follow.log" || true)
    if grep -q "^segment $k->$((k + 1)) .*: MATCH" <<<"$out"; then
      echo "$k MATCH" >> "$WORK/segments.txt"
    elif grep -q "^segment $k->$((k + 1)) .*: MISMATCH" <<<"$out"; then
      echo "$k MISMATCH" >> "$WORK/segments.txt"
    else
      echo "segment $k: verifier error, retrying later" | tee -a "$WORK/follow.log"
    fi
  done
  is_final=$(python3 -c 'import json,sys; lines=[l for l in open(sys.argv[1],encoding="utf-8") if l.strip()]; print("1" if lines and json.loads(lines[-1]).get("kind")=="final" else "0")' "$MIRROR/chain.jsonl")
  if [ "$is_final" = "1" ] && [ "$n" -ge 2 ] && [ "$(wc -l < "$WORK/segments.txt")" -ge $((n - 1)) ]; then
    weights_fail=0
    for spec in "base-model.pt:base" "conversation-model.pt:final"; do
      w="$MIRROR/${spec%%:*}"
      want_kind="${spec#*:}"
      if [ ! -f "$w" ]; then
        echo "missing mirrored weights: $w" | tee -a "$WORK/follow.log" >&2
        weights_fail=1
        continue
      fi
      if ! wout=$(python simple/ovl.py verify --run "$MIRROR" --weights "$w" --no-anchor 2>&1); then
        printf '%s\n' "$wout" | tee -a "$WORK/follow.log"
        case "$wout" in
          *"weights $w: NOT in the chain"*|*"not a released model (expected base or final)"*|\
          *"$w is not a model state dict"*|*"UnpicklingError:"*|*"PytorchStreamReader failed reading zip archive"*)
            echo "rejected mirrored weights (verify failed): $w -> $w.rejected" | tee -a "$WORK/follow.log" >&2
            mv -f "$w" "$w.rejected" ;;
          *)
            echo "verifier failed, keeping mirrored weights: $w" | tee -a "$WORK/follow.log" >&2 ;;
        esac
        weights_fail=1
        continue
      fi
      printf '%s\n' "$wout" | tee -a "$WORK/follow.log"
      if python3 - "$MIRROR/chain.jsonl" "$want_kind" "$wout" <<'PY'
import json, re, sys
chain_path, want_kind, out = sys.argv[1:4]
m = re.search(r"MATCH chain entry (\d+)", out)
if not m:
    sys.exit(1)
idx = int(m.group(1))
with open(chain_path, encoding="utf-8") as fh:
    chain = [json.loads(l) for l in fh if l.strip()]
if not (0 <= idx < len(chain)):
    sys.exit(1)
matched = chain[idx]
ok = matched.get("kind") == want_kind or any(
    e.get("kind") == want_kind and e.get("model") == matched.get("model")
    for e in chain
)
sys.exit(0 if ok else 2)
PY
      then
        continue
      elif [ "$?" -eq 2 ]; then
        echo "rejected mirrored weights (expected $want_kind): $w -> $w.rejected" | tee -a "$WORK/follow.log" >&2
        mv -f "$w" "$w.rejected"
        weights_fail=1
      else
        echo "cannot determine weight phase, keeping $w" | tee -a "$WORK/follow.log" >&2
        weights_fail=1
      fi
    done
    matches=$(grep -c " MATCH$" "$WORK/segments.txt" || true)
    mismatches=$(grep -c " MISMATCH$" "$WORK/segments.txt" || true)
    echo "all $((n - 1)) segments checked: $matches MATCH, $mismatches MISMATCH"
    [ "$mismatches" -eq 0 ] && [ "$weights_fail" -eq 0 ] || exit 1
    break
  fi
  sleep 120
done
