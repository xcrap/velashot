"""Checks the summary of a project and the reply of `project probe` against ffprobe."""
import json, os, subprocess, sys
stage = sys.argv[1]
said = {}
for line in open(os.path.join(stage, "out.txt")):
    word, rest = line.split(" ", 1)
    said[word] = json.loads(rest)
base = os.path.realpath(os.path.join(stage, "media"))


def stream(name, entries):
    raw = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=" + entries, "-of", "json", os.path.join(base, name)], check=True, capture_output=True).stdout
    return json.loads(raw)["streams"][0]


media = {m["id"]: m for m in said["summary"]["media"]}
assert set(media) == set("abvswe"), media
for name, file in (("a", "clip.mp4"), ("b", "thirty.mov"), ("v", "vary.mov")):
    f = stream(file, "width,height,nb_frames,avg_frame_rate")
    m = media[name]
    assert (m["width"], m["height"], m["path"]) == (f["width"], f["height"], os.path.join(base, file)), m
    top, bottom = map(int, m["rate"].split("/")) if "/" in m["rate"] else (int(m["rate"]), 1)
    a, b = map(int, f["avg_frame_rate"].split("/"))
    assert top * b == a * bottom, (m["rate"], f)
assert media["a"]["audio"] and not media["b"]["audio"] and media["s"]["still"] and media["e"]["frames"] == 4
assert (media["w"]["video"], media["w"]["audio"], media["w"]["seconds"]) == (False, True, "3"), media["w"]
rows = said["sources"]["sources"]
# A child project has no path of its own in the reply, as upstream.
assert [os.path.basename(r.get("path", "")) for r in rows] == ["clip.mp4", "vary.mov", "take.mkv", "still.png", "tone.wav", ""], rows
clip, vary, take, still, tone, nested = rows
assert "timing_hint" not in clip and clip["display_size"] == [64, 48], clip
assert vary["timing_hint"].startswith("Average and nominal rates differ.") and vary["display_size"] == [85, 48], vary
assert take["timing_hint"].startswith("For Metal, use project conform --grid RATE"), take
assert still["display_size"] == [80, 60] and "display_size" not in tone, (still, tone)
assert nested["timing_hint"].startswith("Live Metal composition") and nested["display_size"] == [64, 48], nested
vary, nested = said["pictures"]["sources"]
assert vary["pictures"]["count"] == int(stream("vary.mov", "nb_frames")["nb_frames"]) == 36, vary
assert nested["pictures"] == {"count": 20, "duration_ns": 666666666, "min_duration_ns": 33333333, "max_duration_ns": 33333334, "first_duration_change": None, "selection": "Hold the latest child frame start at or before source time. Inspect comp_frame."}, nested
print("facts agree with ffprobe")
