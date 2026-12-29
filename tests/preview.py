# The files that the preview test left behind, and the window of a whole film.
import json, os, struct, subprocess, sys, zlib

stage = sys.argv[1]
def path(name): return os.path.join(stage, name)

def picture(name):
    data = open(path(name), "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", name
    return struct.unpack(">II", data[16:24])

review = json.load(open(path("review_3_001.json"), encoding="utf8"))
assert review["title"] == "Ball" and review["frame"] == 3 and review["t_ns"] == 100000000
assert review["orbit"] == {"yaw": 20.0, "elevation": 0.0, "distance": 1.1765, "lift": 0.0}
part = review["selected_part"]
assert part["material"] == 1 and part["albedo"] == [0.5, 0.5, 0.5] and part["roughness"] == 0.4
assert abs(part["distance"] - (4 / 0.85 - 0.5)) < 0.002, part
assert abs(part["world_pos"][0] - 0.1710) < 0.001 and abs(part["world_pos"][2] - 0.4698) < 0.001, part
pin, stroke = review["annotations"]
assert pin == {"kind": "pin", "id": 1, "u": 0.5, "v": 0.5, "label": "No\U0001f600\""}
assert stroke["kind"] == "stroke" and len(stroke["points"]) == 11
assert review["note"] == pin["label"]
assert open(path("review_3_001.txt"), encoding="utf8").read() == (
    'In Ball (f3, yaw +20\u00b0, elev +0\u00b0, dist 1.18\u00d7), material 1 (world [0.17, 0.50, 0.47]): '
    'No\U0001f600" [1 pin, 1 stroke; see review_3_001.png]')
assert picture("review_3_001.png") == (240, 136) and picture("still_f3.png") == (240, 136)
assert picture("window.png") == (1008, 384)

# The film runner opens the same window off screen and stops its workers.
run = subprocess.run([path("run"), "--preview-shot", path("shot.png"), "--at", "f7", "--size", "320x180", "--set", "red=0.75", "--jobs", "3"],
                     capture_output=True, text=True, timeout=15)
assert run.returncode == 0, run.stderr
assert picture("shot.png") == ((320 + 264) * 2, (180 + 56) * 2)
# A film whose setup fails must end with an error and not hang.
bad = subprocess.run([path("run"), "--preview-shot", path("bad.png"), "--at", "f99"], capture_output=True, text=True, timeout=15)
assert bad.returncode == 1 and "past the last frame" in bad.stderr, bad.stderr
print("preview files ok")
