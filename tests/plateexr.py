"""Checks the records of three EXR sequences against what the sources asked for."""
import json, os, sys
stage = sys.argv[1]
base = os.path.realpath(os.path.join(stage, "seq"))
pattern, manifest, files = [json.loads(line) for line in open(os.path.join(stage, "out.txt"))]
order = "type exr_sequence still video audio video_codec pixel_format alpha_capable rotation orientation width height frames frame_origin layer pattern files manifest camera events rate nominal_rate seconds duration path frame_paths exr_compression exr_tagged exr_pixel_type".split()
names = [os.path.join(base, "beauty_%04d.exr" % n) for n in (998, 999, 1000)]
for row in (pattern, manifest, files):
    assert list(row["json"]) == order, list(row["json"])
    assert (row["width"], row["height"], row["still"], row["video"]) == (6, 4, False, True), row
    assert row["json"]["exr_compression"] == "zip" and row["json"]["exr_pixel_type"] == "half"
j = pattern["json"]
assert j["frame_paths"] == names and j["frame_origin"] == 998 and j["files"] is None and j["events"] is None
assert (j["rate"], j["seconds"], j["duration"]) == ("30000/1001", "1001/10000", "0.100100000000"), j
j = manifest["json"]
assert j["frame_paths"] == names and j["manifest"] == os.path.join(base, "take.json") and j["camera"] == os.path.join(base, "camera.json")
assert (j["rate"], j["seconds"]) == ("0/1", "0"), j
assert [e["id"] for e in j["events"]] == ["c", "a", "z", "b"], j["events"]
assert j["events"][1] == {"id": "a", "kind": "hit", "picture": 1, "sub_frame_ppm": 0, "sample_offset": 4, "tags": ["x"]}
j = files["json"]
assert j["files"] == j["frame_paths"] == [names[2], names[0]] and j["pattern"] is None
assert (j["rate"], j["seconds"]) == ("24", "1/12"), j
print("sequences agree")
