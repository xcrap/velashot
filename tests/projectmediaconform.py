"""Compares conformed movies with their recordings: times, pictures and samples."""
import json, os, subprocess, sys
stage = sys.argv[1]
said = {}
for line in open(os.path.join(stage, "out.txt")):
    name, rest = line.split(" ", 1)
    said[name] = json.loads(rest)


def run(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def packets(name):
    raw = json.loads(run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=time_base:packet=pts,duration", "-of", "json", os.path.join(stage, "media", name)))
    return raw["streams"][0]["time_base"], [p["pts"] for p in raw["packets"]], raw["packets"][-1]["duration"]


def pixels(name):
    # In the ten bits of the movie, so that only ProRes itself can differ.
    raw = run("ffmpeg", "-v", "error", "-nostdin", "-i", os.path.join(stage, "media", name), "-fps_mode", "passthrough", "-pix_fmt", "yuv422p10le", "-f", "rawvideo", "-")
    size = 64 * 48 * 4
    return [raw[i:i + size] for i in range(0, len(raw), size)]


def sound(name):
    return run("ffmpeg", "-v", "error", "-nostdin", "-i", os.path.join(stage, "media", name), "-map", "0:a", "-c:a", "pcm_s24le", "-f", "md5", "-")


keys = "ok out pictures clock original_pts_tag source_end_ms duration_ns time_base project_rate project_frames distinct_pictures one_to_one rotation_ccw direct_pin_geometry audio warnings note".split()
for r in said.values():
    assert list(r) == keys, list(r)
s, g = said["steady"], said["gap"]
assert (s["pictures"], s["clock"], s["time_base"], s["project_rate"], s["project_frames"], s["one_to_one"]) == (90, "30", "1/30", "30", 90, True), s
assert packets("steady.mov") == ("1/30", list(range(90)), 1)
assert (s["duration_ns"], s["source_end_ms"], s["warnings"]) == (3 * 10**9, 3000, []), s
a = s["audio"]
assert (a["rate"], a["channels"], a["delay_samples"], a["decoded_samples"]) == (48000, 1, 0, 144000), a
assert sound("steady.mkv") == sound("steady.mov")
assert (g["pictures"], g["clock"], g["time_base"], g["audio"], g["one_to_one"]) == (89, "preserve", "1/1000", None, False), g
assert g["warnings"] == ["sampling_not_one_to_one"], g
base, want, _ = packets("gap.mkv")
assert packets("gap.mov")[:2] == (base, want) and len(want) == 89, want
t = said["turned"]
assert t["rotation_ccw"] == 90 and not t["direct_pin_geometry"] and t["warnings"] == ["rotate_tracking_coordinates"], t
assert t["audio"]["first_ms"] == 250 and t["audio"]["delay_samples"] == 12000, t
side = json.loads(run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream_side_data=rotation", "-of", "json", os.path.join(stage, "media", "turned.mov")))
assert side["streams"][0]["side_data_list"][0]["rotation"] == 90, side
for name in ("steady", "gap"):
    one, two = pixels(name + ".mkv"), pixels(name + ".mov")
    assert len(one) == len(two)
    for i, (x, y) in enumerate(zip(one, two)):
        off = sum(abs(int.from_bytes(x[k:k + 2], "little") - int.from_bytes(y[k:k + 2], "little")) for k in range(0, len(x), 2)) / (len(x) / 2)
        assert off < 12, (name, i, off)
print("conformed movies agree with their sources")
