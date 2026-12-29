"""Compares the records of projectmediaprobe with what ffprobe says about the same files."""
import json, os, subprocess, sys
from fractions import Fraction
stage = sys.argv[1]
rows = [json.loads(line) for line in open(os.path.join(stage, "out.txt"))]
seen = {row["id"]: row for row in rows}
want = "turned.png laced.png photo.jpg side.jpg warm.cube beauty.exr ntsc.mp4 longsound.mkv late.mkv alpha.mov turned.mp4 tone.wav".split()
assert [row["id"] for row in rows] == want, [row["id"] for row in rows]


def ask(name, *more):
    path = os.path.join(stage, "media", name)
    return json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", *more, path], check=True, capture_output=True).stdout)


# Every movie: the fields that ffprobe has as well, and one picture count by decoding.
for name in want:
    if name.rsplit(".", 1)[1] in ("cube", "exr"):
        continue
    row, j, said = seen[name], seen[name]["json"], ask(name)
    v = next((s for s in said["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in said["streams"] if s["codec_type"] == "audio"), {})
    assert row["video"] == bool(v) and row["audio"] == bool(a), name
    assert j["video_codec"] == v.get("codec_name") and j["audio_codec"] == a.get("codec_name"), name
    if row["still"]:
        shown = (v["width"], v["height"]) if j["orientation"] < 5 else (v["height"], v["width"])
        assert (row["width"], row["height"]) == shown, name
        continue
    assert (row["width"], row["height"]) == (v.get("width", 0), v.get("height", 0)), name
    assert j["rate"] == v.get("avg_frame_rate", "0/1") and j["nominal_rate"] == v.get("r_frame_rate", "0/1"), name
    assert j["sample_rate"] == int(a.get("sample_rate", 0)), name
    assert j["pixel_format"] == v.get("pix_fmt"), name
    assert row["format_name"] == said["format"]["format_name"], name
    assert j["duration"] == "%.12f" % float(Fraction(j["seconds"])), name
    if v:
        count = int(ask(name, "-select_streams", "v:0", "-count_frames")["streams"][0]["nb_read_frames"])
        assert Fraction(j["seconds"]) * Fraction(j["rate"]) == count, (name, j["seconds"], count)
    else:
        assert abs(Fraction(j["seconds"]) - Fraction(a["duration"])) < Fraction(1, 1000000), name

assert seen["turned.png"]["json"]["orientation"] == 6 and seen["side.jpg"]["json"]["orientation"] == 8
assert (seen["side.jpg"]["width"], seen["side.jpg"]["height"]) == (40, 64)
assert seen["ntsc.mp4"]["seconds"] == "1001/500", seen["ntsc.mp4"]["seconds"]
assert seen["ntsc.mp4"]["frames"] == 60
# The sound of these two is twice as long as their pictures.
assert seen["longsound.mkv"]["seconds"] == "1" and seen["longsound.mkv"]["frames"] is None
assert seen["late.mkv"]["seconds"] == "1" and seen["late.mkv"]["video_start"] == "1/2", seen["late.mkv"]
assert seen["alpha.mov"]["json"]["alpha_capable"] and (seen["alpha.mov"]["sar_num"], seen["alpha.mov"]["sar_den"]) == (4, 3)
assert not seen["ntsc.mp4"]["json"]["alpha_capable"]
side = next(d["rotation"] for d in ask("turned.mp4")["streams"][0]["side_data_list"] if "rotation" in d)
assert abs(side) == 90 and seen["turned.mp4"]["rotation"] == side
assert seen["tone.wav"]["seconds"] == "2" and seen["tone.wav"]["rate"] == "0/1"
assert seen["warm.cube"]["is_lut"] and seen["warm.cube"]["json"]["lut_edge"] == 2
exr = seen["beauty.exr"]
assert (exr["width"], exr["height"], exr["json"]["exr_compression"], exr["json"]["exr_pixel_type"]) == (6, 4, "zip", "half"), exr
assert exr["json"]["alpha_capable"] and exr["still"]

# The members of `json` keep upstream's order, because a manifest prints them.
movie = "path video audio pixel_format alpha_capable width height sample_aspect_ratio duration seconds rate nominal_rate frames video_codec audio_codec video_bitrate_bps sample_rate rotation".split()
still = "path still video audio width height rotation orientation duration seconds frames rate nominal_rate video_codec audio_codec sample_rate".split()
assert list(seen["ntsc.mp4"]["json"]) == movie, list(seen["ntsc.mp4"]["json"])
assert list(seen["tone.wav"]["json"]) == [k for k in movie if k != "sample_aspect_ratio"]
assert list(seen["photo.jpg"]["json"]) == still
print("probed records agree with ffprobe")
