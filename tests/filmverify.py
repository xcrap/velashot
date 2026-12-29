"""--render checks the layout, the 3D scenes and the sound first: tests/filmverify.vel."""
import json
import os
import shutil
import subprocess
import sys

stage = os.path.abspath(sys.argv[1])
box = os.path.join(stage, "box")
os.makedirs(box)
out = os.path.join(box, "out.mp4")


def film(*flags, code=0, **more):
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ, TMPDIR=box, **more)
    got = subprocess.run([os.path.join(stage, "run"), *flags, "--size", "320x180", "--jobs", "3"], cwd=box, env=env, capture_output=True, text=True, timeout=60)
    assert got.returncode == code, (flags, got.returncode, got.stdout[-800:], got.stderr[-1500:])
    # The records of the check are gone, and a stopped render leaves no movie.
    left = [n for n in os.listdir(box) if "velashot" in n]
    assert not left, (flags, left)
    assert os.path.exists(out) == (code == 0 and "--render" in flags), flags
    return got


def hashes(got):
    return [line for line in got.stderr.splitlines() if not line.startswith("verify: ")]


# A clean film: the check changes no frame.
good = film("--render", out, "--frame-hashes")
assert "verify: 30 frames are clean, checked in " in good.stderr, good.stderr
bare = film("--render", out, "--frame-hashes", "--no-verify")
assert "verify" not in bare.stderr and hashes(bare) == hashes(good) and len(hashes(bare)) >= 30, bare.stderr
for flags in (["--preset", "previs"], ["--previs"]):
    got = film("--render", out, *flags, "--set", "dim=1")
    assert "verify" not in got.stderr, got.stderr

# A line that nobody can read.
for flags in ([], ["--resume"], ["--gpu"], ["--no-audio"], ["--draft"], ["--from", "f10"]):
    got = film("--render", out, "--set", "dim=1", *flags, code=1)
    assert "pre-render verify failed: FAILED (" in got.stderr and "[contrast_low]" in got.stderr and "--no-verify" in got.stderr, (flags, got.stderr)
    first = "frame 10 " if "--draft" in flags else "frame 20 "
    assert "first: " + first in got.stderr, (flags, got.stderr)
    assert "./velashot verify run with the same flags shows every finding" in got.stderr, got.stderr
# A movie from before is still there, whole.
with open(out, "wb") as f:
    f.write(b"an old movie")
got = subprocess.run([os.path.join(stage, "run"), "--render", out, "--set", "dim=1", "--size", "320x180"], cwd=box, env=dict(os.environ, TMPDIR=box), capture_output=True, text=True, timeout=60)
with open(out, "rb") as f:
    assert got.returncode == 1 and f.read() == b"an old movie" and os.listdir(box) == ["out.mp4"], (got, os.listdir(box))
# Only the frames of the render count, and pictures are never checked.
got = film("--render", out, "--set", "dim=1", "--to", "f20")
assert "verify: 20 frames are clean" in got.stderr, got.stderr
got = film("--render", out, "--set", "dim=1", "--from", "f24")
assert "verify: 6 frames are clean" in got.stderr, got.stderr
got = film("--still", "s.png", "--at", "f21", "--set", "dim=1")
assert "verify" not in got.stderr, got.stderr
film("--render", out, "--set", "dim=1", "--no-verify")

# A 3D scene with an object without a size.
for gpu in ([], ["--gpu"]):
    got = film("--render", out, "--set", "flat=1", *gpu, code=1)
    assert "frame 7: singular Scene3D transform (object 1: det=" in got.stderr and "pre-render verify failed" in got.stderr, got.stderr

# Nobody paints a scene that is only checked, whichever package draws it. --lint looks at
# its pixels with a few samples, and says so.
small = ("--from", "f0", "--to", "f2", "--no-audio")
for by in "123":
    got = film("--lint", "--no-pixels", "--set", "by=" + by, *small)
    assert got.stdout.startswith("CLEAN (2 frames") and "painted" not in got.stderr, (by, got)
    got = film("--dump-layout", "f0", "--set", "by=" + by, VELASHOT_SCENE=os.path.join(stage, "layout"))
    assert "painted" not in got.stderr, (by, got)
    assert not os.path.exists(os.path.join(stage, "own")), by
for by in "123":
    got = film("--lint", "--set", "by=" + by, *small)
    assert "painted" in got.stderr and "3D scenes were checked with 4 samples" in got.stdout, (by, got)
got = film("--lint", *small)
assert "4 samples" not in got.stdout, got
got = film("--lint", "--set", "by=1", "--spp", "2", *small)
assert "4 samples" not in got.stdout, got
got = json.loads(film("--lint", "--json", "--set", "by=1", *small).stdout)
assert got["samples_3d"] == 4 and len(got["warnings"]) == 2, got
got = json.loads(film("--lint", "--json", *small).stdout)
assert "samples_3d" not in got and len(got["warnings"]) == 1, got

# Sound that clips, which --no-audio leaves out.
got = film("--render", out, "--set", "loud=4", code=1)
assert "pre-render verify failed: FAILED (" in got.stderr and "audio=1" in got.stderr and "dBTP=" in got.stderr, got.stderr
got = film("--render", out, "--set", "loud=4", "--no-audio")
assert "verify: 30 frames are clean" in got.stderr, got.stderr

# The same check alone, for a farm.
got = film("--lint", "--no-pixels")
assert got.stdout.startswith("CLEAN (30 frames, 0 findings, ") and got.stdout.count("\n") == 1, got.stdout
got = film("--lint", "--no-pixels", "--set", "dim=1", "--from", "f20", "--to", "f22", code=1)
assert got.stdout.startswith("FAILED (") and "across 2 frames" in got.stdout, got.stdout
got = film("--lint", "--no-pixels", "--json", "--set", "loud=4", code=1)
report = json.loads(got.stdout)
assert report["clean"] is False and report["findings"]["audio"] == 1 and report["pixels"] is None and report["frames"] == 30, report
got = film("--no-pixels", code=1)
assert "--no-pixels requires --lint" in got.stderr, got.stderr

# The launcher leaves the names of the packages beside a film. Without a stage or a scene
# of tracewide among them nothing is drawn for the check, and only the sound is left.
parts = os.path.join(stage, ".run.parts")
with open(parts, "w") as f:
    f.write("0  /x/packages/canvas/canvas.vel\n")
got = film("--render", out, "--set", "dim=1")
assert "verify: 30 frames are clean" in got.stderr, got.stderr
got = film("--render", out, "--set", "loud=4", code=1)
assert "audio=1" in got.stderr, got.stderr
got = film("--render", out, "--no-audio")
assert "verify" not in got.stderr, got.stderr
got = film("--lint", "--no-pixels", "--no-audio")
assert got.stdout.startswith("nothing to check"), got.stdout
os.remove(parts)

# The tool with the rules has to be built after a change to it, and a line says so. Here
# that fails, and nothing is rendered unchecked.
fake = os.path.join(stage, "fake")
os.makedirs(os.path.join(fake, "tools"))
for name in ("run.sh", "lint.vel"):
    shutil.copy(os.path.join(os.environ["VELASHOT_ROOT"], "tools", name), os.path.join(fake, "tools", name))
got = film("--render", out, code=1, VELASHOT_ROOT=fake, VELA=os.path.join(fake, "none"))
lines = got.stderr.splitlines()
assert lines[0].startswith("verify: building the tool lint") and "no Vela compiler" in lines[1] and "--no-verify goes without it" in lines[2], got.stderr

# A film far from its project says how to go on.
got = film("--render", out, code=1, VELASHOT_ROOT=box)
assert "needs tools/run.sh in " in got.stderr and "--no-verify" in got.stderr, got.stderr
print("filmverify ok")
