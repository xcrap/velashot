"""Use separate processes for GPU comparisons and a simulated GPU failure."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
status = (stage / "out.txt").read_text()
if status.startswith("skipped: "):
    print(status.strip())
    sys.exit(0)
assert status == "ready\n", status


def run(*args):
    result = subprocess.run([stage / "run", os.environ["VELASHOT_ROOT"], *args, "--gpu"],
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result


picture = run()
assert picture.stdout == "gpucloth ok\n" and not picture.stderr, picture
fallback = run("fallback")
assert fallback.stdout == "fallback ok\n", fallback
assert fallback.stderr.count("--gpu:") == 1 and "surface grid" in fallback.stderr, fallback
