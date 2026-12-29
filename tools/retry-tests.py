"""Find complete passing batches from the preceding local full Mac test attempt."""
import os
from pathlib import Path
import re
import subprocess as sp
import sys


# These files drive the checks. Changes in any package, tool used by the
# renderer, native source or shader require a fresh suite.
RUNNERS = {"mac-check", "Velashot.command", "HANDOFF.md", ".github/workflows/mac.yml",
           "tools/check.sh", "tools/check-mac.sh", "tools/mac-summary.py",
           "tools/bench2d.py", "tools/retry-tests.py"}


def reusable(logs, tree, tests):
    previous = logs / "previous"
    old = max((p for p in logs.parent.glob("logs_mac_*/all.txt") if p.parent != logs),
              default=None, key=lambda p: p.stat().st_mtime_ns)
    if old is None or old.read_text().splitlines() != tests or not previous.is_dir():
        return set()
    index = old.parent / "index"
    if not index.is_file() or (old.parent / "reused.txt").exists():
        return set()
    changes = sp.check_output(
        ["git", "diff", "--cached", "--no-renames", "--name-only", "-z", tree, "--"],
        cwd=logs.parents[2], env=dict(os.environ, GIT_INDEX_FILE=str(index)), text=True)
    changed = set(changes.split("\0")) - RUNNERS - {""}
    affected = {name for name in tests if {f"tests/{name}.vel", f"tests/{name}.py"} & changed}
    if changed - {f"tests/{name}.{ext}" for name in affected for ext in ("vel", "py")}:
        return set()

    start = old.stat().st_mtime_ns
    used = set()
    for i in range(0, len(tests), 6):
        group = tests[i:i + 6]
        log = old.parent / (group[0] + ".log")
        if affected.intersection(group) or not log.is_file():
            continue
        # The launcher emits one ok line per passing test, in any order.
        lines = log.read_text(errors="replace").splitlines()
        passed = [m[1] for line in lines if (m := re.fullmatch(r"ok[ \t]+(\w+)[ \t]*", line))]
        if len(lines) != len(group) or sorted(passed) != group:
            continue
        end = log.stat().st_mtime_ns
        for name in group:
            stage = previous / ".build/test" / name
            sample = stage / f"check_{name}.vel"
            if not sample.is_file() or sample.read_bytes() != Path(f"tests/{name}.vel").read_bytes():
                break
            outputs = [stage / "out.txt", stage / "err.txt"]
            if Path(f"tests/{name}.py").exists():
                outputs.append(stage / "check.txt")
            if not all(p.is_file() and start <= p.stat().st_mtime_ns <= end for p in outputs):
                break
        else:
            used.update(group)
    return used


if __name__ == "__main__":
    logs = Path(sys.argv[1])
    tests = (logs / "all.txt").read_text().splitlines()
    try:
        used = reusable(logs, sys.argv[2], tests)
    except (OSError, UnicodeError, sp.CalledProcessError):
        used = set()
    if not used or len(used) == len(tests):
        print("No incomplete run with reusable batches. Running the full suite.")
        used = set()
    else:
        print(f"Resume: {len(used)} unchanged tests verified, {len(tests) - len(used)} to run")
        (logs / "reused.txt").write_text("".join(name + "\n" for name in sorted(used)))
    (logs / "todo.txt").write_text("".join(name + "\n" for name in tests if name not in used))
