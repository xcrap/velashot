# Files that png.encode does not make: profiles, depths, palettes, transparency,
# orientation, JPEG and HEIC. The expected numbers are worked out here.
import os, struct, subprocess, sys, zlib

stage = sys.argv[1]
P3 = "/System/Library/ColorSync/Profiles/Display P3.icc"

def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

def png(name, w, h, bits, kind, rows, before=(), after=()):
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, kind, 0, 0, 0))
    data += b"".join(chunk(*c) for c in before)
    data += chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows)))
    data += b"".join(chunk(*c) for c in after) + chunk(b"IEND", b"")
    path = os.path.join(stage, name)
    open(path, "wb").write(data)
    return path

def dump(path, use, channels=""):
    run = subprocess.run([stage + "/run", "dump", path, use, channels], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    if lines[0].startswith("error"): return lines[0], None
    return [int(x) for x in lines[0].split()[1:]], [float(x) for x in lines[1].split()]

def near(got, want, limit, what):
    assert len(got) == len(want), (what, len(got), len(want))
    off = max(abs(a - b) for a, b in zip(got, want))
    assert off <= limit, (what, off, got[:8], want[:8])

def linear(x): return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
def coded(x):
    x = min(max(x, 0), 1)
    return x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
def p3_to_srgb(rgb):
    r, g, b = map(linear, rgb)
    m = ((1.2249401, -0.2249401, 0), (-0.0420569, 1.0420569, 0), (-0.0196376, -0.0786361, 1.0982735))
    return [coded(a * r + b_ * g + c * b) for a, b_, c in m]

# 16 bits without a tag: sRGB numbers, not converted.
deep = [0, 1, 257, 30000, 65535, 40000]
path = png("deep.png", 2, 1, 16, 2, [struct.pack(">6H", *deep)])
for use, space in (("photo", 1), ("color", 1), ("data", 0)):
    head, got = dump(path, use)
    assert head == [2, 1, 3, 16, space], head
    near(got, [x / 65535 for x in deep], 1e-9, "16 bits " + use)

# Transparency keeps the color below it, down to alpha 0.
rgba = [200, 100, 50, 0, 10, 20, 30, 1, 255, 0, 128, 128]
path = png("alpha.png", 3, 1, 8, 6, [bytes(rgba)])
for use in ("photo", "color", "data"):
    head, got = dump(path, use)
    assert head[2] == 4, head
    near(got, [x / 255 for x in rgba], 1e-9, "alpha " + use)
near(dump(path, "data", "2")[1], [200 / 255, 0, 10 / 255, 1 / 255, 1, 128 / 255], 1e-9, "red and alpha")

# Gray stays one channel as data and fills three as color.
gray = [0, 64, 128, 255]
path = png("gray.png", 4, 1, 8, 0, [bytes(gray)])
head, got = dump(path, "data")
assert head[2] == 1, head
near(got, [x / 255 for x in gray], 1e-9, "gray data")
for use in ("photo", "color"):
    head, got = dump(path, use)
    assert head[2] == 3, head
    near(got, [x / 255 for x in gray for _ in range(3)], 1e-9, "gray " + use)
path = png("graya.png", 2, 1, 8, 4, [bytes([90, 40, 7, 0])])
head, got = dump(path, "data")
assert head[2] == 2, head
near(got, [90 / 255, 40 / 255, 7 / 255, 0], 1e-9, "gray with alpha")

# A palette.
path = png("palette.png", 4, 1, 2, 3, [bytes([0b00011011])], [(b"PLTE", bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 8, 7]))])
near(dump(path, "color", "3")[1], [x / 255 for x in (255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 8, 7)], 1e-9, "palette")

# Display P3 converts for a photo and stays for a model.
colors = [[1, 0.2, 0.2], [0.5, 0.5, 0.5], [0.2, 0.6, 0.4], [0.8, 0.7, 0.1]]
flat = [round(x * 255) for c in colors for x in c]
path = png("p3.png", 4, 1, 8, 2, [bytes(flat)], [(b"iCCP", b"p3\0\0" + zlib.compress(open(P3, "rb").read()))])
want = [x for i in range(4) for x in p3_to_srgb([v / 255 for v in flat[i * 3:i * 3 + 3]])]
near(dump(path, "photo")[1], want, 1.5 / 255, "P3 photo")
near(dump(path, "color")[1], [x / 255 for x in flat], 1e-9, "P3 color map")
near(dump(path, "data")[1], [x / 255 for x in flat], 1e-9, "P3 data map")

# A normal map with a gamma of 1 stays as it is, and a photo converts.
flat = [128, 128, 255, 20, 60, 200]
path = png("gamma.png", 2, 1, 8, 2, [bytes(flat)], [(b"gAMA", struct.pack(">I", 100000))])
near(dump(path, "data")[1], [x / 255 for x in flat], 1e-9, "linear data")
near(dump(path, "photo")[1], [coded(x / 255) for x in flat], 1.5 / 255, "linear photo")

# Orientation 1 to 8 on a 3 by 2 picture, with eXIf before and after the pixels.
def exif(n): return b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01" + struct.pack(">HH", n, 0) + b"\0\0\0\0"
cells = [[10, 20, 30], [40, 50, 60]]
turned = {1: cells, 2: [r[::-1] for r in cells], 3: [r[::-1] for r in cells[::-1]], 4: cells[::-1]}
flip = [list(c) for c in zip(*cells)]
turned.update({5: flip, 6: [r[::-1] for r in flip], 7: [r[::-1] for r in flip[::-1]], 8: flip[::-1]})
rows = [bytes(x for v in r for x in (v, v, v)) for r in cells]
for n, want in turned.items():
    for where in ("before", "after"):
        path = png("turn.png", 3, 2, 8, 2, rows, **{where: [(b"eXIf", exif(n))]})
        head, got = dump(path, "photo", "1")
        assert head[:2] == [len(want[0]), len(want)], (n, where, head)
        near(got, [x / 255 for r in want for x in r], 1e-9, "orientation %d %s" % (n, where))
        assert dump(path, "color")[0][:2] == [3, 2]

# JPEG and HEIC, flat areas of 32 pixels. sips is part of macOS.
quad = [[200, 40, 40], [40, 160, 60], [50, 70, 210], [230, 220, 90]]
rows = [bytes(x for q in (0, 1) for _ in range(32) for x in quad[(y // 32) * 2 + q]) for y in range(64)]
source = png("quad.png", 64, 64, 8, 2, rows, [(b"sRGB", b"\0")])
def spots(path, use="photo"):
    head, got = dump(path, use, "3")
    assert got is not None, head
    w, h = head[:2]
    return head, [[got[((h // 4 + r * h // 2) * w + w // 4 + c * w // 2) * 3 + k] * 255 for k in range(3)] for r in (0, 1) for c in (0, 1)]
for kind in ("jpeg", "heic"):
    path = os.path.join(stage, "quad." + kind)
    subprocess.run(["sips", "-s", "format", kind, "-s", "formatOptions", "best", source, "--out", path], check=True, capture_output=True)
    head, got = spots(path)
    assert head[:4] == [64, 64, 3, 8], (kind, head)
    near([x for q in got for x in q], [x for q in quad for x in q], 4, kind)
    data = open(path, "rb").read()
    open(path + ".cut", "wb").write(data[: len(data) * 2 // 3])
    assert dump(path + ".cut", "photo")[0].startswith("error"), kind + " cut short"
# A camera's JPEG on its side, and what sips makes of it as HEIC.
data = open(os.path.join(stage, "quad.jpeg"), "rb").read()
tag = b"Exif\0\0" + exif(6)
side = os.path.join(stage, "side.jpg")
open(side, "wb").write(data[:2] + b"\xff\xe1" + struct.pack(">H", len(tag) + 2) + tag + data[2:])
want = [quad[2], quad[0], quad[3], quad[1]]
near([x for q in spots(side)[1] for x in q], [x for q in want for x in q], 4, "turned jpeg")
near([x for q in spots(side, "color")[1] for x in q], [x for q in quad for x in q], 4, "jpeg color map")
heic = os.path.join(stage, "side.heic")
subprocess.run(["sips", "-s", "format", "heic", side, "--out", heic], check=True, capture_output=True)
near([x for q in spots(heic)[1] for x in q], [x for q in want for x in q], 6, "turned heic")

# Refusals.
gif = os.path.join(stage, "quad.gif")
subprocess.run(["sips", "-s", "format", "gif", source, "--out", gif], check=True, capture_output=True)
assert "expected a PNG" in dump(gif, "photo")[0]
broken = bytearray(open(source, "rb").read())
at = broken.index(b"IDAT") + 12
broken[at:at + 20] = b"\0" * 20
path = os.path.join(stage, "broken.png")
open(path, "wb").write(broken)
print(dump(path, "photo")[0])
print("picture files ok")
