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

# Keep the original plume half byte-exact. The right half uses the
# spectral soot model introduced with the new fire controls.
PLUME = "29e12d5c9c3552aae58186a7b2541e3b95878e416d629908798a29530fe565bd"
SPECTRAL = "f5f63d38c1a409c04aa45bb0515e0348bf096aed77bca2b35f371c0ec43dd354"
got = film("--still", "f.ppm", "--at", "f2", "--size", "64x48")
assert "fire solved" in got.stderr and "smoke solved" in got.stderr, got.stderr
data = open(os.path.join(stage, "f.ppm"), "rb").read()
assert len(set(data[13:])) > 40, "the picture is empty"
left = b"".join(data[13+y*192:13+y*192+96] for y in range(48))
assert hashlib.sha256(left).hexdigest() == PLUME
assert hashlib.sha256(data).hexdigest() == SPECTRAL, hashlib.sha256(data).hexdigest()
print("scout leaves the solvers out")
