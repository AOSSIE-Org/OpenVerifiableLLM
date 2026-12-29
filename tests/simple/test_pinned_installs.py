"""Every package that a script or a workflow installs is pinned, so a new unpinned install fails CI.

A release check is only as good as the code it runs. A script that installs "the latest" of a
package runs whatever is published under that name on that day.
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((ROOT / "simple").glob("*.sh"))
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))


def code_lines(path):
    """(line number, text) of each line that is not a comment."""
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.lstrip().startswith("#"):
            yield n, line


class PinnedInstalls(unittest.TestCase):
    def test_pip_installs_only_from_a_hash_lock(self):
        found = 0
        for path in SCRIPTS + WORKFLOWS:
            for n, line in code_lines(path):
                if not re.search(r"\bpip3? install\b", line) or "uv pip" in line:
                    continue
                found += 1
                where = f"{path.relative_to(ROOT)}:{n}: {line.strip()}"
                self.assertIn("--require-hashes", line, where)
                lock = re.search(r"-r\s+\"?(\S*?/)?(?P<name>[\w.-]+\.lock)\b", line)
                self.assertIsNotNone(lock, f"{where}\nmust install from a .lock file")
                self.assertTrue((ROOT / "requirements" / lock["name"]).is_file(), where)
        self.assertGreaterEqual(found, 6)  # the scan itself still finds the known installs

    def test_uv_installs_only_from_a_lock(self):
        for path in SCRIPTS + WORKFLOWS:
            for n, line in code_lines(path):
                if re.search(r"\buv pip (install|sync)\b", line):
                    self.assertRegex(line, r"\.lock\b", f"{path.relative_to(ROOT)}:{n}: {line.strip()}")

    def test_no_script_is_piped_from_the_network_into_a_shell(self):
        for path in SCRIPTS + WORKFLOWS:
            for n, line in code_lines(path):
                self.assertNotRegex(line, r"\b(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba|z|da)?sh\b",
                                    f"{path.relative_to(ROOT)}:{n}")

    def test_every_lock_entry_has_a_hash(self):
        locks = sorted((ROOT / "requirements").glob("*.lock"))
        self.assertGreaterEqual(len(locks), 5)
        for lock in locks:
            entries = re.split(r"\n(?=[A-Za-z0-9])", lock.read_text(encoding="utf-8"))
            for entry in entries:
                if re.match(r"[A-Za-z0-9][\w.-]*==", entry):
                    self.assertIn("--hash=sha256:", entry, f"{lock.name}: {entry.splitlines()[0]}")

    def test_workflow_actions_are_pinned_to_a_commit(self):
        found = 0
        for path in WORKFLOWS:
            for n, line in code_lines(path):
                uses = re.search(r"\buses:\s*(\S+)", line)
                if uses and not uses[1].startswith("./"):
                    found += 1
                    self.assertRegex(uses[1], r"@[0-9a-f]{40}$", f"{path.name}:{n}: {uses[1]}")
        self.assertGreater(found, 10)


if __name__ == "__main__":
    unittest.main()
