#!/usr/bin/env python3
"""Build a signed Apple Silicon release from local Git objects. Never publishes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from install import LIMIT, OPENSSL, TARGET, archive_name, require, version


PIN = "b79c94c54eda233a4d210d2919b6ad81de41c09b"
# The MIT notices were added after the compiler revision used by Velashot.
NOTICES = "a5981049648f71aa3daadc04534a73f43ad59b8a"


def git(repo, *args):
    return sp.check_output(["git", "-C", repo, *args])


def export(repo, revision, dest, *paths):
    dest.mkdir(parents=True, exist_ok=True)
    data = git(repo, "archive", "--format=tar", revision, *paths)
    sp.run(["/usr/bin/tar", "-xf", "-", "-C", dest], input=data, check=True)


def compiler(repo, stage, dest):
    # Take the exact compiler, its embedded standard libraries and the three
    # submodules used by the driver. Leave the developer's checkout untouched.
    export(repo, PIN, stage, "vela", "docs/primer.md", "packages/vela", "packages/vela-json")
    dest.mkdir()
    (dest / "LICENSE").write_bytes(git(repo, "show", NOTICES + ":LICENSE"))
    for package in ("vela-http", "vela-ui", "vela-sqlite"):
        path = "packages/" + package
        def revision(commit):
            return git(repo, "ls-tree", commit, path).decode().split()[2]
        export(repo / path, revision(PIN), stage / path)
        (dest / ("LICENSE." + package)).write_bytes(git(repo / path, "show", revision(NOTICES) + ":LICENSE"))
    # Don't bake the builder's CPU extensions into the deployed runtime.
    script = stage / "vela"
    script.write_text(script.read_text().replace("-mcpu=native", "-mcpu=apple-m1"))
    env = dict(os.environ, VELA_STAGE="0", MACOSX_DEPLOYMENT_TARGET="13.0")
    sp.run([script, "check", "copper_relay.vel"], cwd=dest.parent, env=env, check=True)
    shutil.copy2(stage / ".build/vela", dest / "vela")
    header = Path("packages/vela/src/vela.h")
    (dest / header.parent).mkdir(parents=True)
    shutil.copy2(stage / header, dest / header)
    (dest / "revision").write_text(PIN + "\n")


def build_feed(payload, directory, number, key):
    """Write all three local files before replacing the feed's signed manifest."""
    version(number)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / archive_name(number)
    require(not target.exists(), f"{target} already exists. Use a new version")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        temp = Path(tmp)
        archive = temp / target.name
        size = 0
        with tarfile.open(archive, "w:gz", compresslevel=6) as out:
            for path in sorted(payload.rglob("*")):
                require(not path.is_symlink(), f"unexpected symlink {path}")
                if path.is_dir():
                    continue
                require(path.is_file(), f"unexpected file type {path}")
                info = tarfile.TarInfo(path.relative_to(payload).as_posix())
                info.size = path.stat().st_size
                size += info.size
                info.mode = 0o755 if path.stat().st_mode & 0o100 else 0o644
                with path.open("rb") as stream:
                    out.addfile(info, stream)
        require(archive.stat().st_size <= LIMIT and size <= 4 * LIMIT, "oversized release")
        data = dict(version=number, target=TARGET, bytes=archive.stat().st_size,
                    sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        doc, sig = temp / "release.json", temp / "release.sig"
        doc.write_text(json.dumps(data, indent=2) + "\n")
        sp.run([OPENSSL, "dgst", "-sha256", "-sign", key, "-out", sig, doc], check=True)
        os.link(archive, target)
        sig.replace(directory / sig.name)
        doc.replace(directory / doc.name)
    print(f"Wrote {target}, release.json and release.sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="release number such as 1.2.3")
    parser.add_argument("--out", type=Path, required=True, help="directory for the signed feed")
    parser.add_argument("--key", type=Path, required=True, help="private signing key outside the repo")
    parser.add_argument("--vela-repo", type=Path, default=ROOT.parent / "vela")
    parser.add_argument("--staged", action="store_true", help="package the Git index instead of HEAD")
    args = parser.parse_args()
    require(platform.system() == "Darwin" and platform.machine() == "arm64", "requires Apple Silicon macOS")
    version(args.version)
    key = args.key.resolve(strict=True)
    require(ROOT not in key.parents and args.out.resolve() not in key.parents,
            "keep the signing key outside the repo and release directory")
    tree = git(ROOT, "write-tree").decode().strip() if args.staged else "HEAD"
    with tempfile.TemporaryDirectory() as tmp:
        payload = Path(tmp) / "velashot"
        export(ROOT, tree, payload)
        for path in ("install.py", "tools/performance/vendor/three.cjs", "tools/performance/vendor/validator.cjs"):
            require((payload / path).is_file(), f"missing release input {path}")
        compiler(args.vela_repo.resolve(), Path(tmp) / "vela", payload / "compiler")
        build_feed(payload, args.out, args.version, key)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sp.SubprocessError) as error:
        sys.exit("velashot release: " + str(error))
