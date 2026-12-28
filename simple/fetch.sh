# Sourced by run_full.sh and verify_segment.sh. fetch PATH... downloads files from the public
# dataset repo into $WORK/hf/PATH with 16 parallel ranges per file (a single HF connection
# stalls at a few MB/s on the 7-14 GB streams). Files already complete are skipped.
# Set REV to a dataset commit to check a fixed release instead of the moving `main` branch.
# Release files are downloaded again when REV differs from the revision they came from.
# A release file with no recorded revision could be from any, so it is downloaded again.
# prepared/, raw/ and source-commitments/ are named by their content ID, so they are reused.
# Writing a prepared/ file removes .verified, so check_prep hashes that folder again.
REPO=AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence
command -v aria2c >/dev/null || { apt-get update -qq && apt-get install -y -qq aria2; } >/dev/null
fetch() {
  local f rev=${REV:-main} have id
  for f in "$@"; do
    case $f in
      prepared/*|raw/*|source-commitments/*) ;;
      *)
        have=
        [ -f "$WORK/hf/$f.rev" ] && have=$(cat "$WORK/hf/$f.rev")
        if [ "$have" != "$rev" ]; then rm -f "$WORK/hf/$f" "$WORK/hf/$f.aria2"; fi
        mkdir -p "$WORK/hf/$(dirname "$f")"
        echo "$rev" > "$WORK/hf/$f.rev" ;;
    esac
    if [ -f "$WORK/hf/$f" ] && [ ! -f "$WORK/hf/$f.aria2" ]; then continue; fi
    case $f in prepared/*) id=${f#prepared/}; rm -f "$WORK/hf/prepared/${id%%/*}/.verified" ;; esac
    aria2c -q -x16 -s16 -k64M --max-tries=0 --retry-wait=3 --file-allocation=none \
      -d "$WORK/hf/$(dirname "$f")" -o "$(basename "$f")" \
      "https://huggingface.co/datasets/$REPO/resolve/$rev/$f"
  done
}
PREP_FILES="preparation.json tokenizer/tokenizer.json tokenizer/tokenizer-manifest.json"
for phase in wikipedia conversation; do
  PREP_FILES="$PREP_FILES $phase/stream.json $phase/documents.jsonl $phase/tokens.u16 $phase/mask.u8"
done
# check_prep DIR: every prepared stream file matches the sha256 in its stream.json.
check_prep() {
  [ -f "$1/.verified" ] && return
  python3 - "$1" <<'PY' || return 1
import hashlib, json, sys
from pathlib import Path
prep = Path(sys.argv[1])
for phase in ("wikipedia", "conversation"):
    for f in json.loads((prep / phase / "stream.json").read_text())["files"]:
        h = hashlib.sha256()
        with open(prep / phase / f["path"], "rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
        # Not an assert: python -O and PYTHONOPTIMIZE strip asserts, and .verified would be written.
        if h.hexdigest() != f["sha256"]:
            sys.exit(f"hash mismatch: {phase}/{f['path']}")
        print("ok", phase, f["path"], flush=True)
PY
  touch "$1/.verified"
}
