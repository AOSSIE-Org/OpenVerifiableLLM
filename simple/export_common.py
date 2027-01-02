"""Shared by export_gguf.py and export_safetensors.py: an export never replaces an existing file."""
import os
import sys


def temp_path(out):
    """Where an export is written before it is published, next to `out`."""
    return out.with_name(f".{out.name}.{os.getpid()}.tmp")


def refuse_existing(parser, out):
    """Stop if anything is already at `out`, including a link that points nowhere."""
    if os.path.lexists(out):
        parser.error(f"--out {out} already exists; choose a new file name")


def discard(tmp):
    """Remove a temporary file if it can be; failing to must not change how the export ended."""
    try:
        tmp.unlink(missing_ok=True)
    except OSError as exc:
        print(f"warning: could not remove temporary file {tmp}: {exc}", file=sys.stderr)


def publish(tmp, out):
    """Give the finished file `tmp` the name `out`; raise FileExistsError if `out` is taken by now.

    A hard link does this in one step, so `out` is never seen half-written. Where the file system
    has no hard links the export fails and `out` is not created.
    """
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise
    except OSError as exc:
        raise OSError(f"the file system of {out} needs to support hard links: {exc}") from exc
    discard(tmp)
