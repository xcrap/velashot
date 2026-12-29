"""Run every CPU/GPU pair with the actual GPU switch."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
root = os.environ["VELASHOT_ROOT"]


def run(*args, **changes):
    p = subprocess.run([stage / "run", root, *args], env={**os.environ, **changes},
                       capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, (args, p.stdout, p.stderr)
    return p


cpu = run("switch")
assert cpu.stdout.startswith("switch ") and not cpu.stderr, cpu
fallback = run("switch", "--gpu", VELASHOT_NO_GPU="1")
assert fallback.stdout == cpu.stdout, fallback
assert fallback.stderr.count("VELASHOT_NO_GPU turns the GPU off") == 1, fallback
out = (stage / "out.txt").read_text()
if out.startswith("skipped: "):
    print(out.strip())
    sys.exit(0)
assert out == "ready\n", out
p = run("--gpu")
assert p.stdout == "gpueffect ok\n", (p.stdout, p.stderr)
assert "--gpu:" not in p.stderr, p.stderr
