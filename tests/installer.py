"""Exercise the actual installer, launcher, signature checks and updater without a network."""
import fcntl
import io
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import time

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "tools"))
import release
import install


def run(*args, fail=None):
    result = sp.run(args, cwd=base, capture_output=True, text=True, timeout=15)
    if fail:
        assert result.returncode and fail in result.stderr, result
    else:
        assert not result.returncode, result
    return result.stdout


def state():
    return receipt.read_text()


def package(number, fail_build=False):
    script = files / "velashot"
    script.write_text('''#!/bin/sh
set -eu
if [ "$1" = build ]; then
    [ "$2" = copper_relay ] || exit 3
    exit %d
fi
test "$VELA" = "$VELASHOT_ROOT/compiler/vela"
cat "$VELASHOT_ROOT/film.vel"
echo "$2" > "$3"
''' % (1 if fail_build else 0))
    script.chmod(0o755)
    (files / "film.vel").write_text(number)
    release.build_feed(files, feed, number, secret)
    return feed / install.archive_name(number)


with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:
    base = Path(tmp).resolve()
    feed, files, prefix = base / "feed", base / "files", base / "a prefix"
    entry, home = prefix / "bin/velashot", prefix / "lib/velashot"
    receipt = home / "install.json"
    files.mkdir()
    shutil.copy2(root / "install.py", files)
    (files / "compiler/packages/vela/src").mkdir(parents=True)
    (files / "compiler/packages/vela/src/vela.h").touch()
    (files / "compiler/vela").touch()
    secret, public = base / "private.pem", base / "public.pem"
    run(install.OPENSSL, "genrsa", "-out", secret, "2048")
    run(install.OPENSSL, "rsa", "-in", secret, "-pubout", "-out", public)
    setup = [root / "velashot", "install", "--prefix", prefix, "--key", public, "--source"]
    first = package("1.2.0")
    manifest, signature = feed / "release.json", feed / "release.sig"
    original, proof = manifest.read_bytes(), signature.read_bytes()
    run(*setup, "http://example.invalid", fail="HTTPS")
    manifest.write_bytes(original + b" ")
    run(*setup, feed, fail="signature")
    assert not entry.exists() and not home.exists()
    manifest.write_bytes(original)
    run(*setup, feed, "--no-auto")
    run(*setup, feed, fail="exists")
    assert "updates off" in run(entry, "version")
    run(entry, "version", "extra", fail="usage:")
    run(entry, "init", "--invalid", fail="usage:")
    assert not (base / "--invalid").exists()
    assert "up to date" in run(entry, "update", "--check")
    run(entry, "rollback", fail="no previous")
    assert run(entry, "frame", "a b", "my file") == "1.2.0"
    assert (base / "my file").read_text() == "a b\n"
    run(entry, "init", "project")
    (base / "project/film.vel").write_text("mine")
    run(entry, "init", "project", fail="exists")
    run(root / "velashot", "update", fail="source tree")

    second = package("1.10.0")
    assert "1.10.0 is available" in run(entry, "update", "--check")
    before = state()
    data = second.read_bytes()
    second.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    run(entry, "update", fail="checksum")
    second.write_bytes(data)
    with (home / "update.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(entry, "update", fail="another update")
    assert state() == before
    run(entry, "update")
    assert "1.10.0" in run(entry, "version")
    second.unlink()
    package("1.10.0", fail_build=True)
    run(entry, "update", fail="without a new version")
    manifest.write_bytes(original)
    signature.write_bytes(proof)
    run(entry, "update", fail="older release")
    before = state()
    package("1.11.0", fail_build=True)
    run(entry, "update", fail="non-zero")
    assert state() == before and len(list((home / "versions").iterdir())) == 2

    package("1.12.0")
    run(entry, "update", "--auto", "on")
    assert run(entry, "frame", "x", "file") == "1.10.0"
    assert not (home / "update.log").exists()
    expired = json.loads(state())
    expired["checked"] = 0
    receipt.write_text(json.dumps(expired))
    assert run(entry, "frame", "x", "file") == "1.10.0"
    for _ in range(100):
        if json.loads(state())["current"]["version"] == "1.12.0":
            break
        time.sleep(0.05)
    assert "1.12.0" in run(entry, "version"), (home / "update.log").read_text()
    run(entry, "rollback")
    assert "1.10.0, automatic updates off" in run(entry, "version")
    assert (base / "project/film.vel").read_text() == "mine"

    for bad in ("../escape", "/absolute", "sub/../escape", "symlink"):
        with tarfile.open(first, "w:gz") as archive:
            part = tarfile.TarInfo(bad)
            if bad == "symlink":
                part.type, part.linkname = tarfile.SYMTYPE, "../outside"
            archive.addfile(part, io.BytesIO())
        try:
            install.unpack(first, base / "new")
        except ValueError as error:
            assert "invalid archive entry" in str(error)
        else:
            raise AssertionError(bad)
    print("signed install, daily and manual updates, rollback, bad payloads and shared access")
