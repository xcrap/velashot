"""Compares the pictures `sample` finds in the movies of tests/projectjoin.vel with the times
ffprobe reads from them."""
import json
import os
import subprocess
import sys
from fractions import Fraction

stage = sys.argv[1]


def times(name):
    said = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=time_base:frame=pts",
                           "-of", "json", os.path.join(stage, "join", name)], check=True, capture_output=True, text=True).stdout
    said = json.loads(said)
    base = Fraction(said["streams"][0]["time_base"])
    return [frame["pts"] * base for frame in said["frames"]]


count = 0
runs = 0
for line in open(os.path.join(stage, "out.txt"), encoding="utf-8"):
    if not line.startswith("movie "):
        continue
    _, name, rate, clock, first, seconds, rest = line.rstrip("\n").split(" ", 6)
    columns, end = json.JSONDecoder().raw_decode(rest)
    rows = json.loads(rest[end:])
    starts, first, rate = times(name), int(first), Fraction(rate)
    slack = Fraction(1, 1000) if name == "whole.mp4" else 0
    where = first + 5
    shown = Fraction(int(starts[where] * 10**9), 10**9) if clock == "pictures" else where / rate
    assert Fraction(seconds) == shown, (name, clock, seconds, shown)
    for frame, row in enumerate(rows):
        row = dict(zip(columns, row))
        assert row["frame"] == frame and row["status"] == "ok"
        want = first + frame
        if clock == "time":
            want = max(i for i, start in enumerate(starts) if start <= (first + frame) / rate + slack)
        assert row["picture"] == want, (name, clock, row, want)
        assert abs(row["pts_ns"] - starts[want] * 10**9) < 1, (name, clock, row, starts[want])
        count += 1
    runs += 1
assert runs == 6 and count == 135, (runs, count)
print(count, "pictures agree with ffprobe")
