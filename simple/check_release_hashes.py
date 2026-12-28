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
    for line in data.decode("utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*")
        if re.fullmatch(r"ckpt-[0-9]{5}\.pt", name):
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
