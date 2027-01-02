"""Exercise run_full.sh's release-hash publication without a GPU or network."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PREP_ID = "8de1d60065b1e8e084c31c202e47367f28c8b89f11b4e895873f775bc0f7ba68"
BASH = shutil.which("bash")

sys.path.insert(0, str(ROOT / "simple"))
from check_release_hashes import check_hashes  # noqa: E402


@unittest.skipIf(sys.platform == "win32" or not BASH, "needs bash")
class RunFullReleaseHashes(unittest.TestCase):
    def test_release_hashes_are_in_run_directory_with_bare_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            run = work / "run"
            run.mkdir()
            prep = work / "hf" / "prepared" / PREP_ID
            prep.mkdir(parents=True)
            (prep / ".verified").touch()
            (work / "bench.json").write_text("{}\n", encoding="utf-8")

            entries = (
                {"index": 0, "kind": "initial"},
                {"index": 1, "kind": "base"},
                {"index": 2, "kind": "final"},
            )
            (run / "chain.jsonl").write_text(
                "".join(f"{json.dumps(entry)}\n" for entry in entries),
                encoding="utf-8",
            )
            expected = {
                "base-model.pt",
                "conversation-model.pt",
                "chain.jsonl",
                "recipe.json",
                "ckpt-00000.pt",
                "ckpt-00001.pt",
            }
            for name in expected - {"chain.jsonl"}:
                (run / name).write_bytes(name.encode())

            stub_bin = work / "bin"
            stub_bin.mkdir()
            self.write_stub(stub_bin, "pip", "exit 0\n")
            self.write_stub(stub_bin, "nvidia-smi", "echo 'Stub GPU, 1 MiB, driver'\n")
            # fetch.sh checks for aria2c while being sourced and installs it if missing.
            self.write_stub(stub_bin, "aria2c", "exit 0\n")
            # Only `python -c` (the conversation segment list) runs for real; the chain check,
            # training, verification and chat are no-ops, so the script reaches the hash step.
            self.write_stub(
                stub_bin,
                "python",
                'if [ "$1" = "-c" ]; then\n  exec "$REAL_PYTHON" "$@"\nfi\nexit 0\n',
            )

            env = os.environ.copy()
            env["PATH"] = os.pathsep.join((str(stub_bin), env.get("PATH", "")))
            env["WORK"] = str(work)
            env["REAL_PYTHON"] = sys.executable
            result = subprocess.run(
                [BASH, "simple/run_full.sh"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            manifest = run / "release-hashes.txt"
            self.assertTrue(manifest.is_file())
            names = []
            for line in manifest.read_text(encoding="utf-8").splitlines():
                _, name = line.split(maxsplit=1)
                self.assertNotIn("/", name)
                names.append(name)
            self.assertEqual(set(names), expected)
            self.assertEqual(len(names), len(expected))
            self.assertFalse((work / "release-hashes.txt").exists())

            data = manifest.read_bytes()
            (run / "anchor.json").write_text(
                json.dumps({"release_hashes_sha256": hashlib.sha256(data).hexdigest()}),
                encoding="utf-8",
            )
            check_hashes(run)

    @staticmethod
    def write_stub(directory, name, body):
        stub = directory / name
        stub.write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
        stub.chmod(0o755)


if __name__ == "__main__":
    unittest.main()
