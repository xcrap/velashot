"""Run codec comparisons and an unguarded GPU failure in separate processes."""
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

assert out == "codec ready\n", out


def run(*args):
    p = subprocess.run([stage / "run", root, *args, "--gpu"], capture_output=True,
                       text=True, timeout=20)
    assert p.returncode == 0, (args, p.stdout, p.stderr)
    return p


picture = run()
assert picture.stdout == "gpucodec ok\n" and not picture.stderr, picture
fallback = run("fallback")
assert fallback.stdout == "fallback ok\n", fallback
assert fallback.stderr.count("--gpu:") == 1 and "a stamp" in fallback.stderr, fallback
