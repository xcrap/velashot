"""Run CPU and Metal stamp comparisons in the same process with --gpu."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
root = os.environ["VELASHOT_ROOT"]
out = (stage / "out.txt").read_text()
if out.startswith("skipped: "):
    print(out.strip())
    sys.exit(0)

assert out == "stamps ready\n", out
p = subprocess.run([stage / "run", root, "--gpu"], capture_output=True,
                   text=True, timeout=20)
assert p.returncode == 0 and p.stdout == "gpustamp ok\n", (p.stdout, p.stderr)
assert "--gpu:" not in p.stderr, p.stderr
