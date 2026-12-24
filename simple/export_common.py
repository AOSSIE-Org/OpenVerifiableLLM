"""Shared by export_gguf.py and export_safetensors.py: an export never replaces an existing file."""
import os
import shutil


def temp_path(out):
    """Where an export is written before it is published, next to `out`."""
    return out.with_name(f".{out.name}.{os.getpid()}.tmp")


def refuse_existing(parser, out):
    """Stop if anything is already at `out`, including a link that points nowhere."""
    if os.path.lexists(out):
        parser.error(f"--out {out} already exists; choose a new file name")


def publish(tmp, out):
    """Give the finished file `tmp` the name `out`; raise FileExistsError if `out` is taken by now.

    A hard link does this in one step. Where the file system has no hard links, `out` is created
    exclusively and the bytes are copied into it.
    """
    try:
        os.link(tmp, out)
    except FileExistsError:
        raise
    except OSError:
        with open(tmp, "rb") as src, open(out, "xb") as dst:
            try:
                shutil.copyfileobj(src, dst)
            except BaseException:
                os.unlink(out)  # this call created it, so no earlier file is lost
                raise
    os.unlink(tmp)
