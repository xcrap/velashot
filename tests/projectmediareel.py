"""Compares decoded pictures and sound with ffmpeg."""
import array, json, os, subprocess, sys
stage = sys.argv[1]
lines = [line.split() for line in open(os.path.join(stage, "out.txt"))]
base = os.path.join(stage, "media")


def decode(name, *args):
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", os.path.join(base, name), *args, "-"], check=True, capture_output=True).stdout


def reds(name, width, height):
    """The red at pixel 100, 50 in eight bits, from the luma and chroma that ffmpeg decodes.

    The Rec. 709 formula is applied here, because ffmpeg's own conversion rounds to eight bits
    first. x264 writes a chroma that is not quite gray, so luma alone is not enough.
    """
    raw = decode(name, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "yuv444p10le")
    plane = width * height * 2
    at = (50 * width + 100) * 2
    word = lambda i: int.from_bytes(raw[i:i + 2], "little")
    out = []
    for i in range(0, len(raw), 3 * plane):
        luma, chroma = word(i + at), word(i + 2 * plane + at)
        out.append(int(((luma - 64) / 876 + 1.5748 * (chroma - 512) / 896) * 255 + 0.5))
    return out


def close(got, want, most, name):
    assert len(got) == len(want) and all(abs(a - b) <= most for a, b in zip(got, want)), (name, got, want)


level = {w[1]: list(map(int, w[2:])) for w in lines if w[0] == "levels"}
gray, vary = reds("gray.mov", 640, 360), reds("vary.mp4", 640, 360)
assert len(gray) == 48 and len(vary) == 36 and len(set(gray)) == 48 and len(set(vary)) == 36
close(level["gray"], gray, 1, "gray")
close(level["vary"], vary, 1, "vary")
close(level["take"], gray[:24], 1, "take")
# A small copy may differ by one more, but stays far from the pictures beside it.
close(level["small-gray"], gray, 1, "small-gray")
close(level["small-vary"], vary, 2, "small-vary")
assert level["again-gray"] == level["small-gray"]
clip = {int(w[1]): list(map(int, w[2:])) for w in lines if w[0] == "clip"}
assert clip[0] == [-1, -1] + list(range(5, 25)) + [-1, -1], clip[0]
assert clip[1] == [-1, 30, 28, 26, 24, 22, 20, -1], clip[1]
assert clip[2] == [20, 21, 22, 23, 24, 24, 25, 25, 26, 26], clip[2]
assert clip[3] == [-1, 0, 0, 0, -1] and clip[4] == [0, 1, 2], clip
raw = decode("turned.mp4", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray")
assert len(raw) == 180 * 320
want = (raw[40 * 180 + 90] < 128, raw[280 * 180 + 90] < 128)
turned = next(w for w in lines if w[0] == "turned")
assert (int(turned[1]) < 128, int(turned[2]) < 128) == want and want[0] != want[1], (turned, want)
sounds = [w for w in lines if w[0] == "sound"]
assert len(sounds) == 10
ramp = lambda n: (n - 600000) / 700000 if 0 <= n < 1200000 else 0.0
for w in sounds:
    # The pictures of late.mov start half a second into the file.
    first = int(w[2]) + (24000 if w[1] == "late" else 0)
    for part in w[3:]:
        i, left, right = part.split(":")
        n = first + int(i)
        assert abs(float(left) - ramp(n)) < 1e-6 and abs(float(right) + ramp(n)) < 1e-6, (w[:3], part, ramp(n))
said = {w[0]: json.loads("".join(w[1:])) for w in lines if w[0] in ("select", "starts")}
assert said["select"] == [20, 24, 26], said["select"]
assert len(said["starts"]) == 36 and said["starts"][0] == 0 and said["starts"][24] == 10**9, said["starts"]
print("pictures and sound agree with ffmpeg")
