"""What Bloodshot's src/host/tests/linear_interop_tests.blood checks and no other test does:
passes of one file as HALF and FLOAT, outputs that fail and leave nothing, a camera movie that
is read backwards, and pixels that are not square."""
import json, os, shutil, struct, subprocess, sys

stage = os.path.realpath(sys.argv[1])
work = os.path.join(stage, "files")
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
W, H = 64, 64


def at(name):
    return os.path.join(work, name)


def run(*words, lines=None, status=0):
    r = subprocess.run([os.path.join(stage, "run"), stage, *words], input=lines, cwd=work, capture_output=True, text=True, timeout=60)
    assert r.returncode == status, (words, r.returncode, r.stdout, r.stderr)
    said = [json.loads(line) for line in r.stdout.splitlines()]
    return said if lines else said[0]


def exr(name, channels):
    """An uncompressed file with one color. `channels` is {name: (value, "e" or "f")}."""
    names = sorted(channels)

    def entry(key, kind, data):
        return key.encode() + b"\0" + kind.encode() + b"\0" + struct.pack("<i", len(data)) + data

    listed = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", {"e": 1, "f": 2}[channels[n][1]], 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<4i", 0, 0, W - 1, H - 1)
    head = struct.pack("<ii", 20000630, 2) + entry("channels", "chlist", listed) + entry("compression", "compression", b"\0")
    head += entry("dataWindow", "box2i", box) + entry("displayWindow", "box2i", box) + entry("lineOrder", "lineOrder", b"\0")
    head += entry("pixelAspectRatio", "float", struct.pack("<f", 1)) + entry("screenWindowCenter", "v2f", struct.pack("<2f", 0, 0))
    head += entry("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0"
    row = b"".join(struct.pack("<" + channels[n][1], channels[n][0]) * W for n in names)
    first = len(head) + 8 * H
    with open(at(name), "wb") as f:
        f.write(head + b"".join(struct.pack("<Q", first + y * (8 + len(row))) for y in range(H)))
        f.write(b"".join(struct.pack("<ii", y, len(row)) + row for y in range(H)))


def last(name):
    """The last pixel of a file that our writer made: a line has all of A, then B, G and R."""
    data = open(at(name), "rb").read()
    a, b, g, r = (struct.unpack("<e", data[len(data) - k * 2 * W - 2 :][:2])[0] for k in (3, 2, 1, 0))
    return r, g, b, a


def close(got, want):
    assert all(abs(u - v) < 0.002 for u, v in zip(got, want)), (got, want)


def project(name, media, *clips):
    clips = [{"id": "c%d" % i, "at": 0, "in": 0, "duration": 12, "track": i, **c} for i, c in enumerate(clips)]
    json.dump({"version": 1, "rate": "24", "size": [W, H], "media": media, "clips": clips}, open(at(name), "w"))


# "probe and decode 16f HALF, 32f FLOAT, and named multi-layer passes"
passes = {}
for name, values in {"beauty": (0.2, 0.4, 0.6, 0.5), "shadow_mult": (0.5, 0.5, 0.5), "indirect_add": (0.1, 0.05, 0.0), "matte": (0, 0, 0, 0.25)}.items():
    for channel, value in zip("RGBA", values):
        passes[name + "." + channel] = (value, "f" if name == "indirect_add" else "e")
exr("passes.exr", passes)
exr("float.exr", {"R": (0.125, "f"), "G": (0.25, "f"), "B": (0.5, "f"), "A": (1.0, "f")})
os.makedirs(at("take"))
shutil.copyfile(at("passes.exr"), at("take/f_0000.exr"))
takes = {name: {"type": "exr_sequence", "pattern": "take/f_%04d.exr", "layer": name, "count": 1} for name in ("beauty", "shadow_mult", "indirect_add", "matte", "nope")}
one = {"duration": 1}


def still(name, media, *clips, **more):
    project(name + ".json", media, *clips)
    return run("still", name + ".json", "--engine", "linear", "--transparent", "--at", "0", "-o", name + ".exr", **more)


still("float_out", {"x": "float.exr"}, {"src": "x", **one})
close(last("float_out.exr"), (0.125, 0.25, 0.5, 1))
still("beauty_out", {"x": takes["beauty"]}, {"src": "x", **one})
close(last("beauty_out.exr"), (0.2, 0.4, 0.6, 0.5))
# float.exr * shadow_mult + indirect_add, then a quarter of it through the matte.
still("all_out", {"f": "float.exr", **takes, "nope": "float.exr"}, {"src": "f", **one}, {"src": "shadow_mult", "blend": "multiply", **one}, {"src": "indirect_add", "blend": "add", **one}, {"src": "matte", "blend": "matte", **one})
close(last("all_out.exr"), (0.1625 / 4, 0.175 / 4, 0.25 / 4, 0.25))
# A pass that the file does not carry is an error, and no other pass takes its place.
said = still("nope", {"x": takes["nope"]}, {"src": "x", **one}, status=2)
assert "nope" in said["message"] and not os.path.exists(at("nope.exr")), said

# "failed bind, sequence open, and movie output roll back cleanly": nothing is left, and the
# next try with a good name works.
os.makedirs(at("full"))
open(at("full/keep"), "w").write("mine")
project("long.json", {"x": "float.exr"}, {"src": "x", "duration": 10001})
for words in (["-o", "float.exr/out.mov"], ["-o", "float.exr/out", "--codec", "exr"], ["-o", "full", "--codec", "exr"], ["--from", "5", "--to", "5", "-o", "out", "--codec", "exr"]):
    before = sorted(os.listdir(work))
    said = run("render", "float_out.json", "--engine", "linear", *words, status=2)
    assert not said["ok"] and said["message"] and sorted(os.listdir(work)) == before and os.listdir(at("full")) == ["keep"], (words, said)
said = run("render", "long.json", "--engine", "linear", "--codec", "exr", "-o", "out", status=2)
assert "10000" in said["message"] and not os.path.exists(at("out")), said
said = run("still", "float_out.json", "--engine", "linear", "--at", "0", "-o", "float.exr/out.exr", "--hash", status=2)
assert "sha256" not in said, said
run("render", "float_out.json", "--engine", "linear", "--codec", "exr", "-o", "out")
close(last("out/frame-0000000000.exr"), (0.125, 0.25, 0.5, 1))


# "10-bit Rec.709 HEVC with B-frames decodes cleanly in reverse after mid-drain seek"
def camera(name, source):
    words = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", source, "-c:v", "libx265", "-pix_fmt", "yuv420p10le"]
    words += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    # macOS reads HEVC only under the name hvc1. Without it ffmpeg writes hev1.
    words += ["-tag:v", "hvc1", "-x265-params", "log-level=error:bframes=4:colorprim=bt709:transfer=bt709:colormatrix=bt709", at(name)]
    subprocess.run(words, check=True, timeout=60)


camera("clip.mp4", "testsrc2=size=64x64:rate=24:duration=0.5")
kinds = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=pict_type", "-of", "csv=p=0", at("clip.mp4")], capture_output=True, text=True, timeout=60).stdout
assert "B" in kinds, kinds
project("clip.json", {"x": "clip.mp4"}, {"src": "x"})
order = [*range(12), *range(11, -1, -1), 10, 0]
got = run("preview", "clip.json", "--engine", "linear", lines="".join('{"at":%d}\n' % n for n in order))
assert all(g["ok"] for g in got), got[0]
marks = [g["frame_hash"] for g in got]
assert len(set(marks[:12])) == 12 and all(m == marks[n] for m, n in zip(marks, order)), marks
project("back.json", {"x": "clip.mp4"}, {"src": "x", "in": 11, "speed": "-1", "audio": False})
for name, want in (("clip", marks[:12]), ("back", marks[11::-1])):
    said = run("render", name + ".json", "--engine", "linear", "-o", name + ".mov", "--frame-hashes")
    assert said["frame_hashes"]["sha256"] == want, (name, said, marks)

# "non-square SAR HEVC plate is rejected with a pixel aspect ratio message", at both sizes
camera("wide.mp4", "testsrc2=size=64x64:rate=24:duration=0.5,setsar=2/1")
for W in (64, 128):
    project("wide.json", {"x": "wide.mp4"}, {"src": "x"})
    said = run("validate", "wide.json", "--engine", "linear", status=2)
    assert "pixel aspect ratio" in said["message"] and "SAR 1:1" in said["message"] and "2:1" in said["message"], said
print("ok")
