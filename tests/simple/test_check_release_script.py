"""check_release.sh's install step, with stand-ins for python3 and uname: no network, no install."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "simple" / "check_release.sh"
LOCK = SCRIPT.parents[1] / "requirements" / "check.lock"
INSTALL = f"-m pip install -q --require-hashes -r {LOCK}"
# On macOS /bin/bash is always 3.2, even when a newer bash comes first on PATH.
BASH = "/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")

# Logs its arguments. `-m venv DIR` puts a copy in DIR (using bin/python by default or
# Scripts/python.exe when FAKE_VENV_LAYOUT=windows); the install from check.lock fails while
# $FAKE_FAIL is set; the lock is hashed by the real Python; the download step (`python - ...`) exits 7, which ends the script right after the install.
# The CA check (`python -c "import ssl..."`) runs in the real Python, with $FAKE_CAFILE and $FAKE_CAPATH
# as its default certificate file and directory.
FAKE_PYTHON = """#!/bin/sh
echo "CALL:$0" >> "$FAKE_LOG"
echo "$*" >> "$FAKE_LOG"
case "$*" in
  "-m venv "*)
    if [ "${FAKE_VENV_LAYOUT:-unix}" = "windows" ]; then
      mkdir -p "$3/Scripts"; cp "$0" "$3/Scripts/python.exe"
    else
      mkdir -p "$3/bin"; cp "$0" "$3/bin/python"
    fi
    ;;
  "-c import hashlib"*) exec "$REAL_PYTHON" "$@" ;;
  *"check.lock") [ -z "$FAKE_FAIL" ] || exit 9 ;;
  "-c import ssl"*) SSL_CERT_FILE=$FAKE_CAFILE SSL_CERT_DIR=$FAKE_CAPATH exec "$REAL_PYTHON" "$@" ;;
  "- "*) echo "SSL_CERT_FILE=$SSL_CERT_FILE" >> "$FAKE_LOG"; exit 7 ;;
esac
"""


@unittest.skipIf(sys.platform == "win32" or not BASH, "needs bash")
class CheckReleaseInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        self.fake("python3", FAKE_PYTHON)
        self.fake("openssl", "#!/bin/sh\n")

    def fake(self, name, text):
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def run_script(self, system, fail="", **extra):
        """Run the script as if on `system`; returns (exit code, stderr, the pip install lines)."""
        self.fake("uname", f"#!/bin/sh\necho {system}\n")
        log = self.dir / "log"
        log.write_text("")
        env = {**os.environ, "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "FAKE_LOG": str(log), "FAKE_FAIL": fail,
               "REAL_PYTHON": sys.executable, "FAKE_CAFILE": "/nonexistent", "FAKE_CAPATH": "/nonexistent"}
        for name in ("OVL_PYTHON", "SSL_CERT_FILE", "SSL_CERT_DIR"):
            env.pop(name, None)
        env.update(extra)
        r = subprocess.run([BASH, str(SCRIPT), str(self.dir / "work")], env=env, capture_output=True, text=True)
        return r.returncode, r.stderr, [x for x in log.read_text().splitlines() if x.startswith("-m pip install")]

    def logged_calls(self):
        return [x.removeprefix("CALL:") for x in (self.dir / "log").read_text().splitlines() if x.startswith("CALL:")]

    def test_the_only_install_is_the_hash_lock(self):
        # One pip call on every system, and it takes nothing that check.lock does not pin by sha256.
        for system in ("Darwin", "Linux", "MINGW64_NT-10.0-26100"):
            with self.subTest(system):
                shutil.rmtree(self.dir / "work", ignore_errors=True)
                code, err, pip = self.run_script(system)
                self.assertEqual(code, 7, err)
                self.assertEqual(pip, [INSTALL])

    def test_an_environment_from_another_lock_is_installed_again(self):
        self.assertEqual(self.run_script("Linux")[0], 7)
        marker = self.dir / "work" / "venv" / ".ovl-installed"
        self.assertEqual(marker.read_text().strip(), hashlib.sha256(LOCK.read_bytes()).hexdigest())
        for old in ("", "0" * 64 + "\n"):  # the marker of the unpinned install was empty
            marker.write_text(old)
            code, err, pip = self.run_script("Linux")
            self.assertEqual(code, 7, err)
            self.assertEqual(pip, [INSTALL])

    def test_a_failed_install_stops_the_script_with_no_marker(self):
        code, err, _ = self.run_script("Linux", fail="1")
        self.assertEqual(code, 1, err)
        self.assertIn("could not install requirements/check.lock", err)
        self.assertFalse((self.dir / "work" / "venv" / ".ovl-installed").exists())

    def test_interrupted_install_is_redone_and_a_finished_one_is_kept(self):
        self.assertEqual(self.run_script("Darwin", fail="1")[0], 1)
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertEqual(pip, [INSTALL])
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertEqual(pip, [])

    def test_missing_python_is_rebuilt_and_a_failed_rebuild_is_retried(self):
        self.assertEqual(self.run_script("Darwin")[0], 7)
        (self.dir / "work" / "venv" / "bin" / "python").unlink()
        self.assertEqual(self.run_script("Darwin", fail="1")[0], 1)
        code, err, pip = self.run_script("Darwin")
        self.assertEqual(code, 7, err)
        self.assertEqual(pip, [INSTALL])

    def test_windows_venv_reuse_and_interrupted_retry(self):
        win_python = self.dir / "work" / "venv" / "Scripts" / "python.exe"
        unix_python = self.dir / "work" / "venv" / "bin" / "python"
        marker = self.dir / "work" / "venv" / ".ovl-installed"

        # Fresh creation with interrupted install (no .ovl-installed written).
        code, err, pip = self.run_script("MINGW64_NT-10.0-26100", fail="1", FAKE_VENV_LAYOUT="windows")
        self.assertEqual(code, 1, err)
        self.assertFalse(unix_python.exists())
        self.assertTrue(win_python.is_file())
        self.assertFalse(marker.exists())
        self.assertIn(str(win_python), self.logged_calls())

        # Retry succeeds using Scripts/python.exe and writes the completion marker.
        code, err, pip = self.run_script("MINGW64_NT-10.0-26100", FAKE_VENV_LAYOUT="windows")
        self.assertEqual(code, 7, err)
        self.assertFalse(unix_python.exists())
        self.assertEqual(pip, [INSTALL])
        self.assertTrue(marker.is_file())
        self.assertIn(str(win_python), self.logged_calls())

        # Second invocation with completed install reuses Scripts/python.exe without reinstalling.
        code, err, pip = self.run_script("MINGW64_NT-10.0-26100", FAKE_VENV_LAYOUT="windows")
        self.assertEqual(code, 7, err)
        self.assertFalse(unix_python.exists())
        self.assertEqual(pip, [])
        self.assertIn(str(win_python), self.logged_calls())

        # Removing .ovl-installed (even with Scripts/python.exe intact) forces a retry.
        marker.unlink()
        code, err, pip = self.run_script("MINGW64_NT-10.0-26100", FAKE_VENV_LAYOUT="windows")
        self.assertEqual(code, 7, err)
        self.assertFalse(unix_python.exists())
        self.assertEqual(pip, [INSTALL])
        self.assertIn(str(win_python), self.logged_calls())

    def cert_file(self, **extra):
        """The SSL_CERT_FILE that the download step and everything after it gets."""
        code, err, _ = self.run_script("Darwin", **extra)
        self.assertEqual(code, 7, err)
        return (self.dir / "log").read_text().splitlines()[-1].removeprefix("SSL_CERT_FILE=")

    @unittest.skipUnless(os.path.isfile("/etc/ssl/cert.pem") and shutil.which("openssl"),
                         "needs /etc/ssl/cert.pem and openssl")
    def test_system_certificates_are_used_only_when_python_has_none(self):
        system = "/etc/ssl/cert.pem"
        bundle = Path(system).read_text()
        end = "-----END CERTIFICATE-----"
        ca = bundle[bundle.index("-----BEGIN CERTIFICATE-----"):bundle.index(end) + len(end)] + "\n"
        good, bad, certs = self.dir / "good.pem", self.dir / "bad.pem", self.dir / "certs"
        good.write_text(ca)
        bad.write_text("not a certificate\n")
        certs.mkdir()
        openssl = shutil.which("openssl")
        self.fake("openssl", f'#!/bin/sh\nexec "{openssl}" "$@"\n')
        name = subprocess.run([openssl, "x509", "-noout", "-hash", "-in", str(good)],
                              capture_output=True, text=True, check=True).stdout.strip()
        wrong = "01234567" if name != "01234567" else "89abcdef"

        self.assertEqual(self.cert_file(), system)
        self.assertEqual(self.cert_file(FAKE_CAFILE=str(good)), "")
        self.assertEqual(self.cert_file(FAKE_CAFILE=str(bad)), system)
        # A directory counts only if it holds a certificate named by its own subject hash.
        self.assertEqual(self.cert_file(FAKE_CAPATH=str(certs)), system)
        (certs / "README").write_text(ca)
        (certs / f"{wrong}.0").write_text(ca)
        (certs / f"{name}.0").write_text("not a certificate\n")
        self.assertEqual(self.cert_file(FAKE_CAPATH=str(certs)), system)
        (certs / f"{name}.0").write_text(ca)
        self.assertEqual(self.cert_file(FAKE_CAPATH=str(certs)), "")
        # The user's own setting always wins.
        self.assertEqual(self.cert_file(SSL_CERT_FILE="/mine.pem"), "/mine.pem")
        self.assertEqual(self.cert_file(SSL_CERT_DIR="/mine"), "")
