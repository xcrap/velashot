from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
if not (stage / "out.txt").read_text().startswith("skipped"):
    run = subprocess.run([stage / "run", stage, "--gpu"], capture_output=True, text=True)
    print(run.stdout, end="")
    assert run.returncode == 0 and run.stdout.endswith("gpuillumination ok\n"), run.stdout + run.stderr
    assert "--gpu:" not in run.stderr, run.stderr
