import hashlib
import json
import sys
from pathlib import Path


def check_tokenizer(tokenizer):
    tokenizer = Path(tokenizer).absolute()  # not resolve(): a symlinked file must stay inside PREP
    if not tokenizer.is_file():
        sys.exit(f"tokenizer {tokenizer} not found")
    actual = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    prep = tokenizer.parent.parent
    for phase in ("wikipedia", "conversation"):
        stream = prep / phase / "stream.json"
        try:
            expected = json.loads(stream.read_text(encoding="utf-8"))["tokenizer_sha256"]
        except (OSError, ValueError, KeyError, TypeError) as err:
            sys.exit(f"tokenizer check: cannot read tokenizer_sha256 from {stream} ({err!r})")
        if actual != expected:
            sys.exit(f"tokenizer check: {tokenizer} differs from tokenizer_sha256 in {phase}/stream.json")
