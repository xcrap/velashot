# A machine without a GPU gets a reason, not a picture.
import os, subprocess, sys

stage = sys.argv[1]
run = subprocess.run([stage + "/run"], env={**os.environ, "VELASHOT_NO_GPU": "1"}, capture_output=True, text=True)
assert run.returncode == 0, run.stderr
assert run.stdout.startswith("skipped: VELASHOT_NO_GPU"), run.stdout

if not open(stage + "/out.txt").read().startswith("skipped"):
    for mode, line in (("called", "next\n"), ("quiet", "")):
        run = subprocess.run([stage + "/run", stage, "stop", mode], input=line, capture_output=True, text=True)
        assert run.returncode == 0 and run.stdout.endswith("stop ok\n"), mode + ": " + run.stdout + run.stderr
