"""Check the published release's non-checkpoint files before ovl.py verifies its timestamps."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


def check_hashes(run):
    anchor = json.loads((run / "anchor.json").read_bytes())
    data = (run / "release-hashes.txt").read_bytes()
    if not isinstance(anchor, dict) or hashlib.sha256(data).hexdigest() != anchor.get("release_hashes_sha256"):
        raise ValueError("release-hashes.txt does not match anchor.json")

    required = {"base-model.pt", "conversation-model.pt", "chain.jsonl", "recipe.json"}
    seen_checkpoints = set()
    for lineno, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"malformed line {lineno} in release-hashes.txt")
        digest, name = parts
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid sha256 digest on line {lineno} in release-hashes.txt")
        name = name.removeprefix("*")
        if not name:
            raise ValueError(f"malformed line {lineno} in release-hashes.txt")
        if re.fullmatch(r"ckpt-[0-9]{5}\.pt", name):
            if name in seen_checkpoints:
                raise ValueError(f"duplicate checkpoint entry on line {lineno} in release-hashes.txt: {name}")
            seen_checkpoints.add(name)
            continue  # intentionally excluded from the laptop download
        if name not in required:
            raise ValueError(f"unexpected or duplicate file in release-hashes.txt: {name}")
        required.remove(name)
        with (run / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"{name} differs from release-hashes.txt")
    if required:
        raise ValueError(f"missing from release-hashes.txt: {', '.join(sorted(required))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="path to the released run directory")
    args = parser.parse_args()
    try:
        check_hashes(args.run)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
