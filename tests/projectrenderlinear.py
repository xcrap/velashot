"""Run still, render, scopes, validate and preview with `--engine linear` and check what they
say and write. The numbers of the shadow catcher are those of Bloodshot's
src/host/tests/linear_interop_tests.blood; those of the cache are too."""
import hashlib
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
os.makedirs(work + "/seq")
W, H = 64, 32


def run(words, lines=None, status=0):
    r = subprocess.run(program + words, input=lines, capture_output=True, text=True, timeout=60)
    assert r.returncode == status, (words, r.returncode, r.stdout, r.stderr)
    return [json.loads(l) for l in r.stdout.splitlines()]


def refused(words, code, field, message):
    r = run(words, status=2)[0]
    assert (r["code"], r["field"], r["message"]) == (code, field, message), r


def exr(name, channels):
    """An uncompressed HALF file with one color. `channels` is {name: value}."""
    names = sorted(channels)

    def entry(key, kind, data):
        return key.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data

    listed = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", 1, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<4i", 0, 0, W - 1, H - 1)
    head = struct.pack("<ii", 20000630, 2)
    head += entry("channels", "chlist", listed) + entry("compression", "compression", b"\0")
    head += entry("dataWindow", "box2i", box) + entry("displayWindow", "box2i", box)
    head += entry("chromaticities", "chromaticities", struct.pack("<8f", .64, .33, .3, .6, .15, .06, .3127, .329))
    head += entry("lineOrder", "lineOrder", b"\0") + entry("pixelAspectRatio", "float", struct.pack("<f", 1))
    head += entry("screenWindowCenter", "v2f", struct.pack("<2f", 0, 0)) + entry("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0"
    row = b"".join(struct.pack("<e", channels[n]) * W for n in names)
    first = len(head) + 8 * H
    size = 8 + len(row)
    body = b"".join(struct.pack("<ii", y, len(row)) + row for y in range(H))
    with open(work + "/" + name, "wb") as f:
        f.write(head + b"".join(struct.pack("<Q", first + y * size) for y in range(H)) + body)


def rgba(name, r, g, b, a):
    exr(name, {"R": r, "G": g, "B": b, "A": a})


def pixels(path):
    """All pixels of an uncompressed HALF file as (r, g, b, a), and the raw rows."""
    d = open(path, "rb").read()
    at, names, box = 8, [], None
    while d[at]:
        end = d.index(b"\0", at)
        key = d[at:end].decode()
        kind = d.index(b"\0", end + 1)
        n = struct.unpack("<i", d[kind + 1:kind + 5])[0]
        body = d[kind + 5:kind + 5 + n]
        if key == "channels":
            k = 0
            while body[k]:
                e = body.index(b"\0", k)
                names.append(body[k:e].decode())
                assert struct.unpack("<i", body[e + 1:e + 5])[0] == 1
                k = e + 17
        if key == "compression":
            assert body == b"\0"
        if key == "dataWindow":
            box = struct.unpack("<4i", body)
        at = kind + 5 + n
    w, h = box[2] - box[0] + 1, box[3] - box[1] + 1
    first = struct.unpack("<Q", d[at + 1:at + 9])[0]
    out = []
    for y in range(h):
        row = d[first + y * (8 + len(names) * w * 2) + 8:][:len(names) * w * 2]
        part = {n: struct.unpack("<%de" % w, row[i * w * 2:(i + 1) * w * 2]) for i, n in enumerate(names)}
        out += list(zip(part["R"], part["G"], part["B"], part.get("A", (1.0,) * w)))
    return w, h, out


def near(a, b, off):
    assert len(a) == len(b) and all(abs(x - y) <= off for x, y in zip(a, b)), (a, b)


def project(name, media, clips, more=None):
    doc = {"version": 1, "size": [W, H], "rate": "24", "media": media, "clips": clips}
    doc.update(more or {})
    with open(work + "/" + name, "w") as f:
        json.dump(doc, f)
    return work + "/" + name


def clip(name, src, track, **more):
    return {"id": name, "src": src, "at": 0, "in": 0, "duration": 4, "track": track, **more}


def png(path):
    """The first pixel, the depth and the chunks of a PNG whose first row has no filter work."""
    d = open(path, "rb").read()
    at, kinds, body = 8, [], b""
    while at < len(d):
        n, kind = struct.unpack(">I4s", d[at:at + 8])
        kinds.append(kind.decode())
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", d[at + 8:at + 18])
        if kind == b"IDAT":
            body += d[at + 8:at + 8 + n]
        at += 12 + n
    raw = zlib.decompress(body)
    c = {2: 3, 6: 4}[color]
    assert depth == 16 and raw[0] in (0, 1, 2, 3)
    return w, h, struct.unpack(">%dH" % c, raw[1:1 + 2 * c]), kinds


def code(x):
    x = min(max(x, 0.0), 1.0)
    return 4.5 * x if x < 0.018053968510807 else 1.099296826809442 * x ** 0.45 - 0.099296826809442


rgba("plate.exr", 0.8, 0.6, 0.4, 1)
rgba("beauty.exr", 0.2, 0.4, 0.6, 0.5)
for i in range(4):
    exr("seq/passes_%04d.exr" % i, {"R": .5, "G": .5, "B": .5, "A": 1, "shadow_mult.R": .5, "shadow_mult.G": .5, "shadow_mult.B": .5,
                                    "shadow_mult.A": 1, "indirect_add.R": .1, "indirect_add.G": .05, "indirect_add.B": 0, "indirect_add.A": 0})
    rgba("seq/beauty_%04d.exr" % i, 0.1 + 0.2 * i, 0.25, 4.0, 1)
passes = {"type": "exr_sequence", "pattern": "seq/passes_%04d.exr", "count": 4}
media = {"plate": "plate.exr", "beauty": "beauty.exr", "shadow": {**passes, "layer": "shadow_mult"}, "light": {**passes, "layer": "indirect_add"}}
stack = [clip("a", "plate", 0), clip("b", "shadow", 1, blend="multiply"), clip("c", "light", 2, blend="add"), clip("d", "beauty", 3)]
take = {"take": {"type": "exr_sequence", "pattern": "seq/beauty_%04d.exr", "count": 4}}

# A still as an EXR file: signed light with associated alpha.
look = project("stack.json", media, stack)
revision = run(["fingerprint", look])[0]["revision"]
r = run(["still", look, "--at", "1", "--engine", "linear", "-o", work + "/still.exr", "--hash"])[0]
assert list(r) == ["ok", "revision", "out", "range", "frames", "size", "rate", "codec", "engine", "transparent", "elapsed_ms", "bytes",
                   "working_space", "working_format", "output_alpha", "output_range", "clips_to_unit_range", "sha256"], list(r)
assert (r["codec"], r["engine"], r["working_space"], r["working_format"], r["output_alpha"], r["output_range"], r["clips_to_unit_range"]) == (
    "exr", "linear", "lin_rec709_scene", "rgba16f", "associated", "signed_half", False)
assert r["sha256"] == hashlib.sha256(open(work + "/still.exr", "rb").read()).hexdigest() and r["revision"] == revision
w, h, got = pixels(work + "/still.exr")
assert (w, h) == (W, H) and len(set(got)) == 1
near(got[0], (0.45, 0.575, 0.7, 1), 0.002)

# A multi-layer Metal dispatch must keep signed linear pixels and succeed
# without silently dropping into the compatibility path on a working GPU.
dest = work + "/metal.exr"
r = subprocess.run(program + ["still", look, "--at", "1", "--engine", "linear", "--gpu", "-o", dest],
                   capture_output=True, text=True, timeout=30)
assert r.returncode == 0 and pixels(dest)[2] == got, r
assert not r.stderr or "no Metal GPU" in r.stderr or "VELASHOT_NO_GPU" in r.stderr, r

# The same as a proof picture on a display.
r = run(["still", look, "--at", "1", "--engine", "linear", "-o", work + "/proof.png", "--progress"])[0]
assert (r["codec"], r["output_alpha"], r["output_range"], r["clips_to_unit_range"]) == ("png", "straight", "display_rec709", True)
assert list(r)[-2:] == ["scopes", "display"] and "audio" not in r
w, h, first, kinds = png(work + "/proof.png")
assert (w, h) == (W, H) and first[3] == 65535
near([v / 65535 for v in first[:3]], [code(v) for v in (0.45, 0.575, 0.7)], 0.001)
again = run(["scopes", look, "--at", "1", "--engine", "linear", "--display"])[0]
assert again["scopes"] == r["scopes"] and again["display"] == r["display"] and list(again) == ["ok", "at", "revision", "scopes", "display"]
alone = run(["scopes", look, "--at", "1", "--engine", "linear", "--histogram", "--roi", "0", "0", "8", "8"])[0]
assert list(alone) == ["ok", "at", "revision", "scopes"] and alone["scopes"]["roi"] == [0, 0, 8, 8]

# What is refused, and that it leaves nothing behind.
before = sorted(os.listdir(work))
out = ["--engine", "linear", "-o", work + "/none.png"]
refused(["still", look, "--at", "1", *out, "--quality", "3"], "invalid", "engine", "linear requires EXR, a PNG proof or ProRes 4444, without draft, quality, bitrate or proof background")
refused(["still", look, "--at", "1", "--engine", "linear", "-o", work + "/none.jpg"], "invalid", "out", "still output must end in .exr or .png")
refused(["still", look, "--at", "1", "-o", work + "/none.exr"], "invalid", "out", "still output must end in .png")
refused(["render", look, "--codec", "hevc", "--engine", "linear", "-o", work + "/none.mp4"], "invalid", "codec", "linear exports require --codec exr for a signed sequence or prores for a display movie")
refused(["render", look, "--codec", "exr", "-o", work + "/none"], "invalid", "codec", "EXR export requires --engine linear")
refused(["render", look, "--codec", "exr", "--engine", "linear", "--replace", "-o", work + "/none"], "invalid", "replace", "EXR sequences require a new output directory")
refused(["render", look, "--codec", "exr", "--engine", "linear", "--frame-hashes", "-o", work + "/none"], "invalid", "frame-hashes", "use --hash for an EXR sequence; frame hashes cover a movie")
r = run(["still", look, "--at", "1", "--engine", "linear", "--replace", "-o", work + "/plate.exr"], status=2)[0]
assert r["field"] == "out"
rgba("seq/bad_0000.exr", 0.5, 0.5, 0.5, 1.5)
bad = project("bad.json", {"b": {"type": "exr_sequence", "pattern": "seq/bad_%04d.exr", "count": 1}}, [clip("a", "b", 0, duration=1)])
for name in "none.png", "none.exr":
    refused(["still", bad, "--at", "0", "--engine", "linear", "-o", work + "/" + name], "metal_render", "render", "linear plate contains nonfinite pixels or invalid alpha")
assert sorted(os.listdir(work)) == sorted(before + ["bad.json"])

# A movie: ProRes 4444 with the hash of every frame.
move = project("move.json", take, [clip("t", "take", 0)], {"optical_glow": {"strength": 0.25, "radius": 4}})
r = run(["render", move, "--engine", "linear", "-o", work + "/move.mov", "--frame-hashes"])[0]
assert (r["codec"], r["frames"], r["audio"], r["draft"], r["output_range"]) == ("prores", 4, False, False, "display_rec709")
assert r["optical_glow"]["strength"] == 0.25 and r["frame_hashes"]["format"] == "rgba16f" and len(set(r["frame_hashes"]["sha256"])) == 4
marks = r["frame_hashes"]["sha256"]
accelerated = run(["render", move, "--engine", "linear", "--gpu", "-o", work + "/gpu.mov", "--frame-hashes"])[0]
assert accelerated["frame_hashes"]["sha256"] == marks
window = work + "/linear-window.png"
assert run(["preview", look, "--engine", "linear", "--gpu", "--at", "1", "--window-shot", window]) == []
assert open(window, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
s = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,profile,pix_fmt,width,height,r_frame_rate,color_transfer,nb_read_frames", "-of", "csv=p=0", work + "/move.mov"], capture_output=True, text=True)
assert s.stdout.strip().startswith("prores,4444,64,32,yuva444p1") and s.stdout.strip().endswith("bt709,24/1,4"), s.stdout

# A folder of EXR files.
r = run(["render", look, "--engine", "linear", "--codec", "exr", "--from", "1", "--to", "3", "-o", work + "/folder", "--hash"])[0]
assert r["ok"] and list(r)[0] == "ok" and r["codec"] == "exr" and r["out"] == work + "/folder"
assert sorted(os.listdir(work + "/folder")) == ["frame-0000000001.exr", "frame-0000000002.exr", "manifest.json"]
near(pixels(work + "/folder/frame-0000000002.exr")[2][77], (0.45, 0.575, 0.7, 1), 0.002)
refused(["render", look, "--engine", "linear", "--codec", "exr", "-o", work + "/folder", "--no-audio"], "exists", "out", run(["render", look, "--engine", "linear", "--codec", "exr", "-o", work + "/folder"], status=2)[0]["message"])

# Whether it can be rendered at all.
r = run(["validate", look, "--engine", "linear"])[0]
assert r["preflight"] == {"video_sources": 0, "image_sources": 4, "custom_fonts": 0, "peak_layers": 4, "peak_triangles": 0}
turned = project("turned.json", media, [clip("a", "plate", 0, rect=[0, 0, 32, 32])])
r = run(["validate", turned, "--engine", "linear"], status=2)[0]
assert not r["ok"]


# ---- preview ----

def talk(path, words, *says):
    r = run(["preview", path, "--engine", "linear", *words], "".join(json.dumps(s) + "\n" for s in says))
    assert len(r) == len(says), r
    return r


got = talk(move, [],
           {"at": 1, "out": work + "/one.exr"}, {"at": 1, "out": work + "/one.bgra"}, {"at": 1, "out": work + "/part.bgra", "crop": [8, 8, 16, 8]},
           {"at": 1, "out": work + "/part.exr", "crop": [8, 8, 16, 8]}, {"at": 1, "out": work + "/one.png"}, {"at": 1, "out": work + "/one.jpg"},
           {"at": 1, "scopes": {"histogram": False}}, {"at": 1, "frames": 2, "out": work + "/one.mp4"}, {"at": 1},
           {"at": 1, "out": work + "/seq/beauty_0001.exr", "replace": True}, {"at": 1, "out": work + "/one.tif"})
assert [g["ok"] for g in got] == [True, True, True, False, True, True, True, False, True, False, False], got
assert list(got[0]) == ["ok", "at", "format", "size", "frame_hash", "cache_stats", "out", "revision", "elapsed_ms"], list(got[0])
assert got[0]["format"] == "exr" and got[0]["size"] == [W, H] and "alpha" not in got[0]
# The hash is that of the movie, and the glow is in it.
assert {g["frame_hash"] for g in got if g["ok"] and "frame_hash" in g} == {marks[1]}
assert got[3]["message"] == "an EXR preview writes the full canvas" and got[7]["field"] == "frames" and got[9]["field"] == "out"
assert got[10]["message"] == "expected .jpg, .jpeg, .png, .bgra, .exr"
assert list(got[8])[2:7] == ["format", "size", "out", "temporary", "frame_hash"] and got[6]["scopes"]["encoding"] == "rec709_rgb_full_8"
near(pixels(work + "/one.exr")[2][0], (0.3, 0.25, 4 + 0.25 * 0, 1), 1.1)
whole, part = open(work + "/one.bgra", "rb").read(), open(work + "/part.bgra", "rb").read()
assert len(whole) == W * H * 4 and part == b"".join(whole[(y * W + 8) * 4:(y * W + 24) * 4] for y in range(8, 16))
light = pixels(work + "/one.exr")[2][0]
assert all(abs(whole[2 - k] - 255 * code(light[k])) <= 0.51 for k in range(3)) and whole[3] == 255, (list(whole[:4]), light)

# With a clear background the EXR file is associated and everything else is not.
half = project("half.json", {"beauty": "beauty.exr"}, [clip("a", "beauty", 0)])
got = talk(half, ["--transparent"], {"at": 0, "out": work + "/half.exr"}, {"at": 0, "out": work + "/half.bgra"}, {"at": 0, "out": work + "/half.jpg"})
assert got[0]["alpha"] == "associated" and got[1]["alpha"] == "straight" and got[2]["message"] == "JPEG has no alpha; use PNG or BGRA with --transparent"
near(pixels(work + "/half.exr")[2][5], (0.2, 0.4, 0.6, 0.5), 0.0005)
b = open(work + "/half.bgra", "rb").read(4)
assert b[3] == 128 and all(abs(b[2 - k] - 255 * code(v)) <= 1 for k, v in enumerate((0.4, 0.8, 1.2)))

# Request the same transparent plate through the real preview command. A missing
# Metal device must leave it renderable and must explain why on stderr.
for disabled in (False, True):
    dest = work + ("/fallback.bgra" if disabled else "/gpu.bgra")
    env = dict(os.environ, VELASHOT_NO_GPU="1") if disabled else os.environ
    r = subprocess.run(program + ["preview", half, "--engine", "linear", "--transparent", "--gpu"],
                       input=json.dumps({"at": 0, "out": dest}) + "\n", env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and json.loads(r.stdout)["frame_hash"] == got[1]["frame_hash"], r
    if disabled:
        assert "--gpu: linear preview" in r.stderr and "VELASHOT_NO_GPU" in r.stderr, r
    elif r.stderr:
        assert "no Metal GPU" in r.stderr or "VELASHOT_NO_GPU" in r.stderr, r
    raw = open(dest, "rb").read()
    assert len(raw) == W * H * 4 and max(abs(x - y) for x, y in zip(raw, b * (W * H))) <= 1

# The cache: four misses, four hits, then one file that changed and one that is broken.
plain = project("plain.json", take, [clip("t", "take", 0)])
s = subprocess.Popen(program + ["preview", plain, "--engine", "linear"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def ask(n, **more):
    s.stdin.write(json.dumps({"at": n, **more}) + "\n")
    s.stdin.flush()
    return json.loads(s.stdout.readline())


def counts(g):
    c = g["cache_stats"]
    return c["hits"], c["misses"], c["dirty_reloads"]


cold = [ask(n) for n in range(4)]
assert counts(cold[3]) == (0, 4, 0) and cold[3]["cache_stats"]["resident_frames"] == 4 and cold[3]["cache_stats"]["evictions"] == 0
warm = [ask(n) for n in range(4)]
assert counts(warm[3]) == (4, 4, 0) and [g["frame_hash"] for g in warm] == [g["frame_hash"] for g in cold]
rgba("seq/beauty_0001.exr", 0.9, 0.9, 0.9, 1)
third = [ask(n)["frame_hash"] for n in range(4)]
assert third[1] != cold[1]["frame_hash"] and [third[n] for n in (0, 2, 3)] == [cold[n]["frame_hash"] for n in (0, 2, 3)]
kept = open(work + "/seq/beauty_0002.exr", "rb").read()
with open(work + "/seq/beauty_0002.exr", "wb") as f:
    f.write(b"\xab" * 64)
r = ask(2)
assert not r["ok"] and r["message"], r
r = ask(0)
assert r["ok"] and r["frame_hash"] == cold[0]["frame_hash"] and counts(r)[2] == 1, r
with open(work + "/seq/beauty_0002.exr", "wb") as f:
    f.write(kept)
assert ask(2)["frame_hash"] == cold[2]["frame_hash"]
# An edit is an edit here too.
r = ask(0, ops=[{"op": "set", "id": "t", "fields": {"opacity": 0.5}}])
assert r["ok"] and r["frame_hash"] != cold[0]["frame_hash"], r
s.stdin.close()
assert s.wait(20) == 0
