"""Hold a conversation with `project preview` and compare what it draws."""
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib

stage = sys.argv[1]
root = os.path.abspath(stage + "/../../..")
program = [stage + "/run", root]
work = stage + "/files"
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)


def ask(words, lines=None, status=0):
    r = subprocess.run(program + words, input=lines, capture_output=True, text=True, timeout=60)
    assert r.returncode == status, (words, r.returncode, r.stdout, r.stderr)
    return [json.loads(l) for l in r.stdout.splitlines()]


def rgba(path):
    d = open(path, "rb").read()
    at, body = 8, b""
    while at < len(d):
        n, kind = struct.unpack(">I4s", d[at:at + 8])
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", d[at + 8:at + 18])
        if kind == b"IDAT":
            body += d[at + 8:at + 8 + n]
        at += 12 + n
    c = {2: 3, 6: 4}[color]
    raw, rows, last = zlib.decompress(body), [], bytes(w * c)
    for y in range(h):
        f, line = raw[y * (w * c + 1)], bytearray(raw[y * (w * c + 1) + 1:(y + 1) * (w * c + 1)])
        for i in range(w * c):
            a = line[i - c] if i >= c else 0
            b = last[i]
            q = last[i - c] if i >= c else 0
            p = a + b - q
            near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - q), 2, q))[2]
            line[i] = (line[i] + (0, a, b, (a + b) // 2, near)[f]) & 255
        rows.append(bytes(line))
        last = line
    return w, h, c, rows


def write(name, doc):
    with open(work + "/" + name, "w") as f:
        json.dump(doc, f)
    return work + "/" + name


def solid(color, size, frames=12):
    return {"version": 1, "rate": "60", "size": size, "media": {"bg": {"type": "solid", "color": color}},
            "clips": [{"id": "c1", "src": "bg", "at": 0, "in": 0, "duration": frames, "track": 0, "rect": [8, 4, 32, 16]}]}


# One conversation about a project that has everything the painter draws by itself.
look = work + "/strokes.json"
shutil.copy(root + "/tests/projects/strokes.json", look)
before = open(look).read()
start = ask(["fingerprint", look])[0]["revision"]
# Render into an offscreen AppKit window via the live preview worker.
window = work + "/timeline.png"
assert ask(["preview", look, "--window-shot", window, "--at", "f12", "--gpu"]) == []
with open(window, "rb") as f:
    header = f.read(24)
assert header[:8] == b"\x89PNG\r\n\x1a\n"
width, height = struct.unpack(">II", header[16:24])
assert width >= 1190 and height >= 780 and os.stat(window).st_size > 10000
assert open(look).read() == before
# Exercise the project adjustment kernel above its Metal dispatch threshold.
grade = json.load(open(root + "/tests/projects/grain.json"))
grade["size"] = [448, 256]
grade["clips"][1].update(opacity=0.67, effects=[{"type": "invert"}])
grading = write("grading.json", grade)
images = []
for engine in ([], ["--gpu"]):
    out = work + ("/adjusted-gpu.bgra" if engine else "/adjusted.bgra")
    r = subprocess.run(program + ["preview", grading, *engine],
                       input=json.dumps({"at": 0, "out": out}) + "\n",
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and json.loads(r.stdout)["ok"], r
    assert not r.stderr or "no Metal GPU" in r.stderr or "VELASHOT_NO_GPU" in r.stderr, r
    images.append(open(out, "rb").read())
assert len(images[0]) == len(images[1]) == 448 * 256 * 4
assert max(abs(a - b) for a, b in zip(*images)) <= 1
exported = ask(["render", grading, "--gpu", "--to", "f3", "-o", work + "/gpu-cut.mp4"])[0]
assert exported["engine"] == "metal" and exported["frames"] == 3
bad = ask(["render", grading, "--gpu", "--engine", "ffmpeg", "-o", work + "/conflict.mp4"], status=2)[0]
assert not bad["ok"] and bad["field"] == "gpu"

says = [
    {"at": "@look", "out": work + "/whole.bgra"},
    {"at": 12, "out": work + "/part.bgra", "crop": [20, 20, 200, 100]},
    {"at": 12, "out": work + "/look.png"},
    {"at": 12, "out": work + "/look.jpg"},
    {"at": 12},
    {"at": 12, "inspect": True},
    {"at": 12, "scopes": {"roi": [0, 0, 100, 100]}, "base": start},
    {"at": 12, "out": work + "/look.png"},
    {"at": 24},
    {"at": 1, "out": look, "replace": True},
    {"at": 1, "frames": 25, "out": work + "/p.mp4"},
    {"at": 1, "frames": 4, "out": work + "/p.png"},
    {"at": 1, "crf": 3},
    {"at": 1, "ops": [{"op": "remove", "id": "nobody"}]},
    {"at": 2, "ops": [{"op": "remove", "id": "wave"}], "out": work + "/less.png"},
    {"at": 2, "base": start},
    {"at": 2, "ops": [{"op": "remove", "id": "drawn"}], "out": work + "/look.png"},
    {"at": 2, "inspect": True},
    {"at": 0, "frames": 6, "crf": 5, "out": work + "/piece.mp4"},
    {"save": work + "/next.json"},
    {"save": look, "replace": True},
    {"save": work + "/next.txt"},
]
got = ask(["preview", look, "--max-edge", "100", "--base", start], "".join(json.dumps(s) + "\n" for s in says) + "[1,2")
assert len(got) == len(says) + 1
assert [g["ok"] for g in got] == [True] * 7 + [False] * 7 + [True, False, False, True, True, True, False, False, False]
for g in got:
    assert "elapsed_ms" in g and list(g)[-2:] == ["revision", "elapsed_ms"]
assert all(g["revision"] == start for g in got[:14])
whole, part = open(work + "/whole.bgra", "rb").read(), open(work + "/part.bgra", "rb").read()
assert len(whole) == 480 * 270 * 4 and got[0]["size"] == [480, 270] and got[0]["at"] == 12
assert got[1]["crop"] == [20, 20, 200, 100] and got[1]["size"] == [200, 100]
assert part == b"".join(whole[(y * 480 + 20) * 4:(y * 480 + 220) * 4] for y in range(20, 120))
w, h, c, rows = rgba(work + "/look.png")
assert (w, h, c) == (480, 270, 4)
flat = b"".join(rows)
assert flat[0::4] == whole[2::4] and flat[1::4] == whole[1::4] and flat[2::4] == whole[0::4] and set(flat[3::4]) == {255}
# The same picture as `still`.
ask(["still", look, "--at", "12", "-o", work + "/still.png"])
w, h, c, rows = rgba(work + "/still.png")
still = b"".join(rows)
assert c == 3 and all(still[k::3] == flat[k::4] for k in range(3))
assert got[3]["format"] == "jpeg" and got[3]["size"] == [100, 56] and open(work + "/look.jpg", "rb").read(2) == b"\xff\xd8"
assert got[4]["temporary"] is True and got[4]["format"] == "bgra" and not os.path.exists(got[4]["out"])
assert [r["id"] for r in got[5]["active"]][:2] == ["bg", "wave"] and "out" not in got[5]
assert got[6]["scopes"]["n"] == 10000 and got[6]["scopes"]["roi"] == [0, 0, 100, 100]
assert got[7]["code"] == "exists" and got[8]["message"] == "outside [0,24)"
assert got[9]["field"] == "out" and got[10]["message"] == "expected 1..23" and got[11]["message"] == "expected .mp4"
assert got[12]["message"] == "use with frames" and got[13]["code"] == "failed"
assert open(look).read() == before
# An edit counts from then on, but not one whose picture could not be written.
assert got[14]["base"] == start and got[14]["changes"]["removed"] == ["wave"] and got[14]["revision"] != start
assert got[15]["code"] == "stale_revision" and got[16]["code"] == "exists"
assert got[16]["revision"] == got[14]["revision"] == got[17]["revision"]
assert [r["id"] for r in got[17]["active"]] == ["bg", "drawn", "outlined", "faint"]
assert got[18]["format"] == "hevc" and got[18]["frames"] == 6
r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", work + "/piece.mp4"], capture_output=True, text=True)
assert r.stdout.strip() == "hevc,480,270,yuv420p10le,60/1,6", r.stdout
assert got[19]["saved_revision"] == got[18]["revision"] == ask(["fingerprint", work + "/next.json"])[0]["revision"]
assert got[20]["field"] == "out" and got[21]["message"] == "expected .json"
# Undoing gives the first project back.
undo = got[14]["undo"]
r = ask(["preview", work + "/next.json"], json.dumps({"ops": undo}) + "\n")
assert r[0]["revision"] == start

# Reload is transactional. A rejected request leaves the edited session open.
requests = [
    {"ops": [{"op": "remove", "id": "wave"}]},
    {"reload": True}, {"reload": True, "base": start, "force": True},
    {"reload": False}, {"reload": True, "force": 1},
    {"reload": True, "force": True}, {"at": 12},
    {"ops": [{"op": "remove", "id": "wave"}]},
    {"save": work + "/saved-edit.json"}, {"reload": True},
]
rows = ask(["preview", look], "".join(json.dumps(s) + "\n" for s in requests))
assert rows[0]["ok"] and rows[0]["revision"] != start
assert rows[1]["code"] == "unsaved_changes"
assert all(not x["ok"] and x["revision"] == rows[0]["revision"] for x in rows[1:5])
assert rows[5]["reloaded"] and rows[5]["revision"] == rows[6]["revision"] == start
assert rows[8]["ok"] and rows[9]["reloaded"] and rows[9]["revision"] == start

# A background that is not there, and one that is only for the proof.
p = write("part.json", solid("#ff000080", [64, 32]))
one = json.dumps({"at": 0, "out": work + "/clear.bgra"}) + "\n" + json.dumps({"at": 0, "out": work + "/clear.jpg"}) + "\n"
got = ask(["preview", p, "--transparent"], one)
d = open(work + "/clear.bgra", "rb").read()
assert got[0]["alpha"] == "straight" and d[:4] == bytes(4) and d[(10 * 64 + 20) * 4:(10 * 64 + 20) * 4 + 4] == bytes([0, 0, 255, 128])
assert got[1]["message"] == "JPEG has no alpha; use PNG or BGRA with --transparent"
got = ask(["preview", p, "--proof-bg", "#204060"], json.dumps({"at": 0, "out": work + "/proof.bgra"}) + "\n")
assert got[0]["proof_bg"] == "#204060" and open(work + "/proof.bgra", "rb").read(4) == bytes([0x60, 0x40, 0x20, 255])

# A file that changes while the preview is open.
write("child.json", solid("#ff0000", [64, 32]))
p = write("parent.json", {"version": 1, "rate": "60", "size": [64, 32], "media": {"c": {"type": "comp", "path": "child.json"}},
                          "clips": [{"id": "p", "src": "c", "at": 0, "in": 0, "duration": 12, "track": 0}]})
s = subprocess.Popen(program + ["preview", p], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def tell(req):
    s.stdin.write(json.dumps(req) + "\n")
    s.stdin.flush()
    return json.loads(s.stdout.readline())


def color(n):
    r = tell({"at": n, "out": work + "/live.bgra", "replace": True})
    assert r["ok"], r
    return list(open(work + "/live.bgra", "rb").read()[(10 * 64 + 20) * 4:][:3])


assert color(0) == [0, 0, 255] and color(1) == [0, 0, 255]
write("child.json", solid("#00ff00", [64, 32]))
assert color(1) == [0, 255, 0]
r = tell({"at": 0})
temp = r["out"]
assert os.path.getsize(temp) == 64 * 32 * 4
write("child.json", {"version": 1})
r = tell({"at": 0})
assert not r["ok"]
write("child.json", solid("#0000ff", [64, 32]))
assert color(2) == [255, 0, 0]
s.stdin.close()
assert s.wait(20) == 0 and not os.path.exists(os.path.dirname(temp))
r = subprocess.run(program + ["preview", work + "/child.json", "--max-edge", "1"], capture_output=True, text=True, input="")
assert r.returncode == 2 and json.loads(r.stdout)["field"] == "max-edge"
