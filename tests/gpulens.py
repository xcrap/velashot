"""Check CPU fallback before requiring Metal for the card comparisons."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])


def run(*args, **changes):
    p = subprocess.run([stage / "run", os.environ["VELASHOT_ROOT"], *args],
                       env={**os.environ, **changes}, text=True,
                       capture_output=True, timeout=60)
    assert p.returncode == 0, (args, p.stdout, p.stderr)
    return p


cpu = run("switch")
assert cpu.stdout.startswith("switch ") and not cpu.stderr, cpu
disabled = run("switch", "--gpu", VELASHOT_NO_GPU="1")
assert disabled.stdout == cpu.stdout, disabled
assert disabled.stderr.count("VELASHOT_NO_GPU turns the GPU off") == 1, disabled

status = (stage / "out.txt").read_text()
if status.startswith("skipped: "):
    print(status.strip())
    sys.exit(0)
assert status == "ready\n", status
picture = run("--gpu")
assert picture.stdout == "gpulens ok\n" and not picture.stderr, picture
fallback = run("fallback", "--gpu")
assert fallback.stdout == "fallback ok\n", fallback
assert fallback.stderr.count("--gpu:") == 1 and "a lens card" in fallback.stderr, fallback
