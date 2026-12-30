"""Run the suite on a hosted Mac with Metal compute but no ray tracing."""
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile


# The two film tests launch 3D scenes with --gpu in addition to their CPU cases.
NEED_RAYS = {"gpu", "gpuwide", "gpuillumination", "filmsession", "filmswitch"}


def note(level, text):
    escaped = text.replace("%", "%25").replace("\n", "%0A").replace("\r", "%0D")
    print(f"::{level}::{escaped}", flush=True)


def check(root, names, run):
    passed = re.findall(r"^ok[ \t]+(\w+)[ \t]*$", run.stdout, re.M)
    failed = sorted(set(names) - set(passed))
    problems, optional = [], set()
    if run.returncode or sorted(passed) != names or re.search(r"^FAIL\b", run.stdout, re.M):
        problems.append(f"Test command returned {run.returncode}. Missing or failed tests: {failed}")
        for block in re.split(r"(?m)^(?=ok[ \t]|FAIL\b)", run.stdout):
            if block.startswith("FAIL"):
                note("error", block[:2200])
    for name in set(passed):
        files = ["out.txt", "err.txt"]
        if (root / "tests" / (name + ".py")).exists():
            files.append("check.txt")
        for filename in files:
            path = root / ".build/test" / name / filename
            if not path.is_file():
                problems.append(f"Missing {name}/{filename}")
                continue
            text = path.read_text(errors="replace")
            if name.startswith("gpu") and re.search(r"\b(skipped|not checked)\b", text, re.I):
                problems.append(f"Unexpected skip in {name}/{filename}: {text[:300]}")
            elif re.search(r"^(skipped|not checked)\b", text, re.I | re.M):
                optional.add(name)
    if problems:
        note("error", "\n".join(problems)[:4000])
        raise SystemExit(1)
    if optional:
        note("warning", "Optional checks reported skips in " + ", ".join(sorted(optional)))
    note("notice", f"{len(passed)} of {len(names)} selected tests returned ok. No GPU skips.")


def main():
    if shutil.disk_usage(".").free < 25 * 1024**3:
        raise SystemExit("Need at least 25 GiB free")
    root = Path(tempfile.mkdtemp(dir=os.environ["RUNNER_TEMP"])).resolve()
    sp.run(["git", "checkout-index", "-a", f"--prefix={root}/"], check=True)
    available = {p.stem for p in (root / "tests").glob("*.vel")}
    if not NEED_RAYS < available:
        raise SystemExit("Unexpected test manifest")
    names = sorted(available - NEED_RAYS)
    note("warning", "Ray tracing is unavailable. Deferred to the physical Mac: " + ", ".join(sorted(NEED_RAYS)))
    run = sp.run(["./velashot", "test", *names], cwd=root, stdout=sp.PIPE, stderr=sp.STDOUT,
                 text=True, errors="replace")
    print(run.stdout, flush=True)
    check(root, names, run)


if __name__ == "__main__":
    main()
