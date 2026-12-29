"""Reads the films of the linear engine again and computes their pictures from the sources."""
import hashlib, json, os, struct, subprocess, sys
stage = sys.argv[1]
root = os.path.join(os.path.realpath(stage), "films")
movie, still, three, clear = [json.loads(line) for line in open(os.path.join(stage, "out.txt"))]
W, H = 64, 32


def at(name):
    return os.path.join(root, name)


def run(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


# The pictures as the test makes them, and what the film shows at frame n: the picture n + 1,
# and at frames 2 and 3 a veil over it with half the opacity.
def source(n, a):
    return [(half(x / 32 * a), half((y / 32 - 0.25) * a), n * 0.25 * a, a) for y in range(H) for x in range(W)]


veil = source(3, 0.5)


def frame(n):
    under = source(n + 1, 1.0)
    if n not in (2, 3):
        return under
    return [tuple(half(v * 0.5 + u * (1 - 0.25)) for u, v in zip(below, above)) for below, above in zip(under, veil)]


def digest(pixels):
    return hashlib.sha256(b"".join(struct.pack("<4e", *p) for p in pixels)).hexdigest()


def exr(path):
    data = open(path, "rb").read()
    line = 8 + 8 * W
    data = data[len(data) - H * line:]
    out = []
    for y in range(H):
        row = data[y * line:(y + 1) * line]
        assert struct.unpack("<ii", row[:8]) == (y, 8 * W)
        a, b, g, r = [struct.unpack("<%de" % W, row[8 + k * 2 * W:8 + (k + 1) * 2 * W]) for k in range(4)]
        out += zip(r, g, b, a)
    return out


def close(got, want):
    # The engine rounds once more after each layer, so the last digit may differ.
    return all(abs(u - v) <= max(abs(v), 2 ** -14) * 2 ** -9 for p, q in zip(got, want) for u, v in zip(p, q))


# ---- a folder of EXR files, and the hashes of the movie ----
for name, reply in (("three", three), ("clear", clear)):
    assert (reply["range"], reply["frames"], reply["engine"], reply["codec"]) == ([1, 6], 5, "linear", "exr"), reply
    assert reply["transparent"] == (name == "clear") and "stream_renders" not in reply
    for n in range(1, 6):
        assert close(exr(at("%s/frame-%010d.exr" % (name, n))), frame(n)), (name, n)
want = [digest(exr(at("three/frame-%010d.exr" % n))) for n in range(1, 6)]
assert movie == {"frame_hashes": {"start": 1, "format": "rgba16f", "alpha": "opaque", "sha256": want}}, movie
assert want[0] == digest(frame(1)) and len(set(want)) == 5
assert still == {"frame_hashes": {"start": 2, "format": "rgba16f", "alpha": "associated", "sha256": [digest(exr(at("one.exr")))]}}, still
assert open(at("one.exr"), "rb").read() == open(at("clear/frame-0000000002.exr"), "rb").read()


# ---- the movie ----
def curve(x):
    x = min(max(x, 0), 1)
    return 4.5 * x if x < 0.0180539685 else 1.099296827 * x ** 0.45 - 0.099296827


def codes(p):
    r, g, b = [curve(v / p[3]) if p[3] * 65535 > 0.5 else 0 for v in p[:3]]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return [4096 + 56064 * y, 32768 + 57344 * (b - y) / 1.8556, 32768 + 57344 * (r - y) / 1.5748, p[3] * 65535]


show = "codec_name,profile,width,height,r_frame_rate,color_range,color_space,color_transfer,color_primaries,nb_read_frames,channels"
said = json.loads(run("ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=" + show, "-show_entries", "format=duration", "-of", "json", at("m3.mov")))
picture, sound = said["streams"]
assert (picture["codec_name"], picture["profile"], picture["width"], picture["height"]) == ("prores", "4444", W, H), picture
assert (picture["r_frame_rate"], picture["nb_read_frames"]) == ("30000/1001", "5"), picture
assert {picture["color_" + k] for k in ("space", "transfer", "primaries")} == {"bt709"}, picture
assert abs(float(said["format"]["duration"]) - 5 * 1001 / 30000) < 0.002, said
silent = json.loads(run("ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", at("clear.mov")))
assert [s["codec_type"] for s in silent["streams"]] == ["video"], silent


def decoded(path, count):
    raw = run("ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-pix_fmt", "yuva444p16le", "-f", "rawvideo", "-")
    planes = struct.unpack("<%dH" % (len(raw) // 2), raw)
    assert len(planes) == count * 4 * W * H, len(planes)
    return [[planes[(4 * n + k) * W * H:(4 * n + k + 1) * W * H] for k in range(4)] for n in range(count)]


worst = 0
for jobs in (1, 3):
    for n, planes in enumerate(decoded(at("m%d.mov" % jobs), 5), 1):
        wanted = [codes(p) for p in frame(n)]
        for k in range(4):
            off = [abs(got - want[k]) for got, want in zip(planes[k], wanted)]
            worst = max(worst, sum(off) / len(off))
            assert sum(off) / len(off) < 150, ("plane", k, "of frame", n, "is off by", sum(off) / len(off))
# Only the veil, on nothing: at first there is no picture at all.
empty, veiled = decoded(at("clear.mov"), 2)
assert [set(plane) for plane in empty] == [{4096}, {32768}, {32768}, {0}], "a frame without a picture"
assert set(veiled[3]) <= set(range(16380, 16390)), sorted(set(veiled[3]))
wanted = [codes(tuple(v / 2 for v in p)) for p in veil]
for k in range(3):
    off = [abs(got - want[k]) for got, want in zip(veiled[k], wanted)]
    assert sum(off) / len(off) < 150, ("plane", k, "of the veil is off by", sum(off) / len(off))
assert sound["channels"] == 2, sound
raw = [run("ffmpeg", "-v", "error", "-i", at("m%d.mov" % jobs), "-map", "0:v", "-f", "md5", "-") for jobs in (1, 3)]
assert raw[0] == raw[1], "the number of processes changes the pictures"
print("ok, the worst plane is off by %.0f of 65535 on average" % worst)
