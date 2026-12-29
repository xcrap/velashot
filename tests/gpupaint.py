"""Each deliberate GPU failure needs its own process."""
import os
from pathlib import Path
import subprocess
import sys

stage = Path(sys.argv[1])
root = os.environ["VELASHOT_ROOT"]


def run(*args, **more):
    p = subprocess.run([stage / "run", root, *args], env={**os.environ, **more},
                       capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, (args, p.stdout, p.stderr)
    return p


disabled = run(VELASHOT_NO_GPU="1")
assert disabled.stdout.startswith("skipped: VELASHOT_NO_GPU"), disabled
cpu = run("picture")
assert cpu.stdout == "picture ok\n", cpu
out = (stage / "out.txt").read_text()
if out.startswith("skipped: "):
    print(out.strip())
    sys.exit(0)
assert out == "gpupaint ok\n", out
for flags in ([], ["--transparent"]):
    picture = run("picture", "--gpu", *flags)
    assert picture.stdout == "picture ok\n", picture
replay = run("replay", "--gpu")
assert replay.stdout.splitlines() == ["failed during finish", "replay ok"], replay
assert replay.stderr.count("--gpu:") == 1, replay
exposure = run("exposure", "--gpu")
assert exposure.stdout == "exposure ok\n", exposure
assert exposure.stderr.count("--gpu:") == 1, exposure
movie = run("movie", "--gpu")
# Each pair of identical frames goes through the finish just once.
assert movie.stdout.splitlines() == ["finish 1", "finish 2", "finish 3", "movie ok"], movie
assert movie.stderr.count("--gpu:") == 1, movie
guest = run("guest", "--gpu")
assert guest.stdout == "guest ok\n", guest
