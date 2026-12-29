"""Compares the timeline of a movie with a changing rate with the packets ffprobe lists."""
import bisect, json, os, subprocess, sys
stage = sys.argv[1]
said = dict(line.rstrip("\n").split(" ", 1) for line in open(os.path.join(stage, "out.txt")))
path = os.path.join(stage, "media", "vary.mov")
raw = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base:packet=pts,duration", "-of", "json", path], check=True, capture_output=True).stdout)
top, bottom = map(int, raw["streams"][0]["time_base"].split("/"))
pts = [p["pts"] for p in raw["packets"]]
want = [(p - pts[0]) * top * 10**9 // bottom for p in pts]
starts = [int(x) for x in said["starts"].split()]
assert len(starts) == 36 and all(abs(a - b) <= 1 for a, b in zip(starts, want)), (starts, want)
end = (pts[-1] + raw["packets"][-1]["duration"] - pts[0]) * top * 10**9 // bottom
# The file gives the length of its track in whole milliseconds, rounded up, and Apple's
# frameworks use that. ffprobe adds up the packets.
assert 0 <= int(said["length"]) - end < 10**6, (said["length"], end)
timing = json.loads(said["timing"])
assert timing["count"] == 36 and timing["first_duration_change"] == 24, timing
assert abs(timing["max_duration_ns"] - 2 * timing["min_duration_ns"]) <= 2, timing
shown = [int(x) for x in said["shown"].split()]
assert shown == [bisect.bisect_right(want, f * 10**9 // 24) - 1 for f in range(46)], shown
pin = json.loads(said["pins"])["t"]
assert pin == {"kept": 1, "pictures": [22, 23, 24, 24, 25, 25]}, pin
assert int(said["samples"]) == -(-end * 24 // 10**9), said["samples"]
print("the timeline agrees with ffprobe")
