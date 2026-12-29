"""Run both paths in one process on a Mac with Metal."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
out = (stage / "out.txt").read_text()
if out.startswith("skipped: "):
    print(out.strip())
    sys.exit(0)
assert out == "gpuink ok\n", out
p = subprocess.run([stage / "run", os.environ["VELASHOT_ROOT"], "--gpu"],
                   capture_output=True, text=True, timeout=40)
assert p.returncode == 0 and p.stdout == out, (p.stdout, p.stderr)
assert "--gpu:" not in p.stderr, p.stderr
