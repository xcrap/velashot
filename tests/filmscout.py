"""--scout leaves the solvers of fire and smoke out, and a picture has them as before."""
import hashlib
import json
import os
import subprocess
import sys

stage = os.path.abspath(sys.argv[1])
run = os.path.join(stage, "run")


def film(*more):
    got = subprocess.run([run, *more], cwd=stage, capture_output=True, text=True, timeout=30)
    assert got.returncode == 0, (more, got.stderr)
    return got


got = film("--scout")
assert "fire left out" in got.stderr and "smoke left out" in got.stderr, got.stderr
flame, = json.loads(got.stdout)["subjects"]
assert flame["subject"] == "Flame" and flame["frames"] == flame["in_frame"] == 10, flame

# The bytes of this picture come from the solvers before --scout could leave them out.
BEFORE = "db49700bc85f4454aeb994bf2e0159f726da6ffd3e8b4e89898014f66f2ec9b8"
got = film("--still", "f.ppm", "--at", "f2", "--size", "64x48")
assert "fire solved" in got.stderr and "smoke solved" in got.stderr, got.stderr
data = open(os.path.join(stage, "f.ppm"), "rb").read()
assert len(set(data[13:])) > 40, "the picture is empty"
assert hashlib.sha256(data).hexdigest() == BEFORE, hashlib.sha256(data).hexdigest()
print("scout leaves the solvers out")
