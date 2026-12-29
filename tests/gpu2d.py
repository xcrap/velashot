"""Use a fresh worker for the deliberate failure at the end of the frame."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
out = (stage / "out.txt").read_text()
if out.startswith("skipped: "):
    print(out.strip())
    sys.exit(0)
assert out == "ready\n", out
for mode in ("stage", "picture", "quantized", "replay"):
    p = subprocess.run([stage / "run", os.environ["VELASHOT_ROOT"], mode, "--gpu"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, (mode, p.stdout, p.stderr)
    prefix = "failed after codec\n" if mode == "replay" else ""
    assert p.stdout == prefix + "gpu2d ok\n", p
    assert p.stderr.count("--gpu:") == int(mode == "replay"), p
