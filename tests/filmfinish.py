"""Runs tests/filmfinish.vel as a film and reads its numbers back from the pictures."""
import os
import subprocess
import sys

stage = sys.argv[1]
run = os.path.join(stage, "run")


def go(*args):
    p = subprocess.run([run, *args], cwd=stage, capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, p.stderr
    return p


def pixel(*args):
    """Word 7, film.jobs() and Shot.jobs, from the first pixel of a still."""
    go("--still", "one.ppm", "--size", "16x16", *args)
    rgb = open(os.path.join(stage, "one.ppm"), "rb").read()[-16 * 16 * 3:][:3]
    linear = [c / 255 / 12.92 if c <= 10 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    return [round(v * 64) for v in linear]


assert pixel("--at", "f0", "--jobs", "7") == [1, 7, 7]
assert pixel("--at", "f25", "--jobs", "1") == [3, 1, 1]
# Several taps are averaged, and the mark is not.
assert pixel("--at", "f25", "--jobs", "4", "--samples", "5") == [3, 4, 4]


def hashes(*args):
    out = go("--render", "clip.mov", "--frame-hashes", *args).stderr
    return [line.split()[-1] for line in out.splitlines() if line.startswith("frame-sha256")]


# A still picture is held, unless its mark changes.
for more in ([], ["--transparent"]):
    held = hashes("--size", "32x32", "--jobs", "4", *more)
    assert len(held) == 60 and all((h == "repeat") == (i % 10 > 0) for i, h in enumerate(held)), held
    assert len(set(held)) == 7, held

# The number of processes changes neither a still nor a movie.
stills, movies = set(), set()
for jobs in ("1", "4", "10"):
    go("--still", "g.png", "--size", "640x360", "--set", "grade=1", "--jobs", jobs)
    stills.add(open(os.path.join(stage, "g.png"), "rb").read())
    movies.add(tuple(hashes("--size", "640x360", "--set", "grade=1", "--jobs", jobs, "--to", "f3")))
assert len(stills) == 1 and len(movies) == 1
print("finish ok")
