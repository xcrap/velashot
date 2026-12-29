"""`verify` checks the 3D scenes of a film: tests/verifyscenefilm.vel is good until frame 7."""
import os
import subprocess
import sys

stage = sys.argv[1]


def film(*flags):
    done = subprocess.run([os.path.join(stage, "run"), *flags, "--size", "64x36", "--jobs", "2"], cwd=stage, capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


status, said = film("--lint")
assert status == 0 and "12 frames are clean" in said, said
for fault, words in (("1", "frame 7: singular Scene3D transform (object 1: det="), ("2", "frame 7: invalid Scene3D air settings")):
    status, said = film("--lint", "--set", "fault=" + fault)
    assert status == 1 and words in said and "frame 6" not in said and "are clean" not in said, (status, said)
# Only --lint checks for flat things. Bad air stops every picture, in the words of traceplan.
status, said = film("--still", "late.png", "--at", "f8", "--set", "fault=1")
assert status == 0 and "Scene3D" not in said, (status, said)
status, said = film("--still", "late.png", "--at", "f8", "--set", "fault=2")
assert status == 1 and "airLobeG" in said and "Scene3D" not in said, (status, said)
print("ok")
