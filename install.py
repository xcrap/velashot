#!/usr/bin/python3 -I
"""Install signed macOS releases. The same file handles updates inside each release."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlsplit


TARGET = "macos-arm64"
OPENSSL = "/usr/bin/openssl"
LIMIT = 128 * 1024 * 1024
DAY = 86400
# This small entry point is the only file shared between releases. One receipt
# selects both the engine and its updater, even during concurrent launches.
ENTRY = '''#!/usr/bin/python3 -I
import json, runpy, sys
from pathlib import Path
home = Path(__file__).resolve().parents[1] / "lib/velashot"
try:
    state = json.loads((home / "install.json").read_text())
    root = home / "versions" / state["current"]["folder"]
    runpy.run_path(str(root / "install.py"))["launch"](home, state, root, sys.argv[1:])
except (OSError, KeyError, ValueError) as error:
    sys.exit("velashot: " + str(error))
'''


def require(ok, message):
    if not ok:
        raise ValueError(message)


def version(text):
    require(isinstance(text, str) and re.fullmatch(r"(?:0|[1-9][0-9]{0,8})(?:\.(?:0|[1-9][0-9]{0,8})){2}", text),
            "expected a release version like 1.2.3")
    return tuple(map(int, text.split(".")))


def archive_name(number):
    return f"velashot-{number}-{TARGET}.tar.gz"


def fetch(source, path, limit):
    if source.startswith("https://"):
        sp.run(["/usr/bin/curl", "-q", "--fail", "--silent", "--show-error", "--location",
                "--proto", "=https", "--proto-redir", "=https", "--max-time", "120",
                "--max-filesize", str(limit), "--output", path, source + "/" + path.name], check=True)
    else:
        local = Path(source) / path.name
        require(local.is_file() and local.stat().st_size <= limit, f"missing or oversized {path.name}")
        shutil.copyfile(local, path)
    require(0 < path.stat().st_size <= limit, f"bad size for {path.name}")


def manifest(state, temp):
    doc, sig, key = (temp / x for x in ("release.json", "release.sig", "public.pem"))
    key.write_text(state["key"])
    fetch(state["source"], doc, 16384)
    fetch(state["source"], sig, 8192)
    verified = sp.run([OPENSSL, "dgst", "-sha256", "-verify", key, "-signature", sig, doc],
                      stdout=sp.DEVNULL)
    require(verified.returncode == 0, "release signature does not match the installed public key")
    data = json.loads(doc.read_text())
    require(isinstance(data, dict) and data.get("target") == TARGET, "wrong release platform")
    number = version(data["version"])
    require(type(data["bytes"]) is int and 0 < data["bytes"] <= LIMIT, "invalid archive size")
    require(isinstance(data["sha256"], str) and re.fullmatch("[a-f0-9]{64}", data["sha256"]),
            "invalid release checksum")
    # Keep the high-water mark on rollback. An older feed must not undo an update.
    if "latest" in state:
        old = state["latest"]
        require(number >= version(old["version"]), "refusing an older release")
        require(data["version"] != old["version"] or data["sha256"] == old["sha256"],
                "the published archive changed without a new version")
    return data


def unpack(path, root):
    total = 0
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            parts = member.name.split("/")
            require(member.isfile() and all(x not in ("", ".", "..") for x in parts),
                    f"invalid archive entry {member.name!r}")
            total += member.size
            require(0 <= member.size and total <= 4 * LIMIT, "oversized release")
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream, target.open("xb") as out:
                shutil.copyfileobj(stream, out)
            target.chmod(0o755 if member.mode & 0o100 else 0o644)


def runtime(root):
    return dict(os.environ, VELA=str(root / "compiler/vela"), VELASHOT_ROOT=str(root))


def save(home, state):
    # The lock covers writers. Readers always see one complete, tested release.
    path = home / "install.json.new"
    path.write_text(json.dumps(state, indent=2) + "\n")
    path.replace(home / "install.json")


def apply(home, state, check=False):
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        temp = Path(tmp)
        data = manifest(state, temp)
        number = data["version"]
        current = state.get("current", {})
        if current.get("version") == number:
            print(f"Velashot {number} is up to date.")
            return
        if check:
            print(f"Velashot {number} is available.")
            return
        archive = temp / archive_name(number)
        fetch(state["source"], archive, data["bytes"])
        require(archive.stat().st_size == data["bytes"] and
                hashlib.sha256(archive.read_bytes()).hexdigest() == data["sha256"],
                "release archive does not match its signed checksum")
        # Give each installation its permanent path before compiling. Builds cache
        # absolute paths. Failed builds cannot change the active release.
        root = Path(tempfile.mkdtemp(prefix=number + "-", dir=home / "versions"))
        try:
            unpack(archive, root)
            for name in ("install.py", "velashot", "compiler/vela", "compiler/packages/vela/src/vela.h"):
                require((root / name).is_file(), f"incomplete release, missing {name}")
            sp.run([root / "velashot", "build", "copper_relay"], env=runtime(root), cwd=root,
                   stdin=sp.DEVNULL, stdout=sp.DEVNULL, check=True, timeout=300)
            state.update(previous=current, current={"version": number, "folder": root.name},
                         latest=data, checked=time.time())
            save(home, state)
        except Exception:
            shutil.rmtree(root)
            raise
        print(f"Installed Velashot {number}.")


def install():
    parser = argparse.ArgumentParser(description="Install a signed Velashot release for this account.")
    parser.add_argument("--source", required=True, help="HTTPS release directory or local folder")
    parser.add_argument("--key", required=True, type=Path, help="publisher's trusted public PEM file")
    parser.add_argument("--prefix", type=Path, default=Path.home() / ".local")
    parser.add_argument("--no-auto", action="store_true", help="manual updates only")
    args = parser.parse_args()
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "requires Apple Silicon macOS")
    source = args.source
    url = urlsplit(source)
    if url.scheme:
        require(source.startswith("https://") and url.hostname and not url.username and
                not url.password and not url.query and not url.fragment,
                "use an HTTPS release directory without credentials, queries or fragments")
        source = source.rstrip("/")
    else:
        source = str(Path(source).resolve(strict=True))
    key = args.key.read_text()
    require(re.fullmatch(r"-----BEGIN PUBLIC KEY-----\s+[A-Za-z0-9+/=\s]+-----END PUBLIC KEY-----\s*", key),
            "expected one public PEM key")
    state = dict(source=source, key=key, auto=not args.no_auto)
    prefix = args.prefix.resolve()
    home, entry = prefix / "lib/velashot", prefix / "bin/velashot"
    require(not os.path.lexists(entry), f"{entry} exists. Run velashot update or use another prefix")
    entry.parent.mkdir(parents=True, exist_ok=True)
    home.mkdir(mode=0o700, parents=True)
    try:
        (home / "versions").mkdir()
        apply(home, state)
        wrapper = home / "launcher"
        wrapper.write_text(ENTRY)
        wrapper.chmod(0o755)
        os.link(wrapper, entry)  # Atomic, and never overwrites an existing command.
        wrapper.unlink()
    except Exception:
        shutil.rmtree(home)
        raise
    print(f"Run {entry} list")
    if state["auto"]:
        print("Daily automatic updates enabled. Run velashot update --auto off to disable.")


def due(state):
    return state["auto"] and time.time() - state["checked"] >= DAY


def manage(home, args):
    parser = argparse.ArgumentParser(prog="velashot " + args[0])
    if args[0] == "update":
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--check", action="store_true", help="check for updates without installing")
        group.add_argument("--auto", choices=["on", "off"], help="enable or disable daily updates")
        group.add_argument("--scheduled", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(args[1:])
    with (home / "update.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if getattr(options, "scheduled", False):
                return
            raise ValueError("another update is running")
        state = json.loads((home / "install.json").read_text())
        if args[0] == "rollback":
            require(state["previous"], "no previous release")
            state["current"], state["previous"] = state["previous"], state["current"]
            require((home / "versions" / state["current"]["folder"] / "install.py").is_file(),
                    "previous release is missing")
            state["auto"] = False
            save(home, state)
            print("Rolled back to Velashot " + state["current"]["version"] + ". Automatic updates paused.")
        elif options.auto:
            state["auto"] = options.auto == "on"
            save(home, state)
            print("Automatic updates " + options.auto + ".")
        else:
            if options.scheduled:
                if not due(state):
                    return
                state["checked"] = time.time()  # Limit retries even when offline.
                save(home, state)
            apply(home, state, options.check)


def launch(home, state, root, args):
    command = args[0] if args else ""
    if command in ("init", "version", "rollback", "update") and args[1:] in (["--help"], ["-h"]):
        os.execve(root / "velashot", ["velashot", *args], runtime(root))
    if command == "init":
        parser = argparse.ArgumentParser(prog="velashot init")
        parser.add_argument("folder", type=Path, metavar="DIR")
        dest = parser.parse_args(args[1:]).folder.resolve()
        require(home not in dest.parents, "choose a project outside the installation")
        shutil.copytree(root, dest, ignore=shutil.ignore_patterns(
            ".build", "target", "mac.a", "mac.a.stamp", "__pycache__", "node_modules"))
        print(f"Project created in {dest}. Run ./velashot list in that folder.")
        return
    if command == "version":
        require(len(args) == 1, "usage: velashot version")
        print("Velashot " + state["current"]["version"] + ", automatic updates " +
              ("on" if state["auto"] else "off"))
        return
    if command in ("update", "rollback"):
        try:
            manage(home, args)
        except (sp.SubprocessError, tarfile.TarError, EOFError) as error:
            sys.exit("velashot: " + str(error))
        return
    if due(state):
        try:
            with (home / "update.log").open("w") as log:
                sp.Popen([home.parents[1] / "bin/velashot", "update", "--scheduled"],
                         stdin=sp.DEVNULL, stdout=log,
                         stderr=sp.STDOUT, start_new_session=True, cwd=home)
        except OSError as error:
            print(f"velashot: cannot start automatic update: {error}", file=sys.stderr)
    os.execve(root / "velashot", ["velashot", *args], runtime(root))


if __name__ == "__main__":
    try:
        install()
    except (OSError, ValueError, KeyError, sp.SubprocessError, tarfile.TarError, EOFError) as error:
        sys.exit("velashot install: " + str(error))
