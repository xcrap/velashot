# The windows of tests/casesviewer.vel: green with the good picture, and no
# bright green pixel with a broken file or one that is not there.
import os, struct, sys, zlib

stage = sys.argv[1]

def pixels(name):
    data = open(os.path.join(stage, name), "rb").read()
    at, raw = 8, b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"IHDR": width, height, depth, color = struct.unpack(">IIBB", data[at + 8:at + 18])
        if kind == b"IDAT": raw += data[at + 8:at + 8 + size]
        at += size + 12
    raw, n, last = zlib.decompress(raw), {2: 3, 6: 4}[color], None
    assert depth == 8
    stride = width * n
    for y in range(height):
        kind, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - n] if i >= n else 0
            b = last[i] if last else 0
            c = last[i - n] if last and i >= n else 0
            if kind == 1: line[i] = (line[i] + a) & 255
            elif kind == 2: line[i] = (line[i] + b) & 255
            elif kind == 3: line[i] = (line[i] + (a + b) // 2) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        yield line, n
        last = line

def bright(name):
    return sum(1 for line, n in pixels(name) for i in range(0, len(line), n) if line[i + 1] > 200 and line[i] < 40 and line[i + 2] < 40)

assert bright("good.window.png") > 5000, bright("good.window.png")
for name in ["bad.png", "bad.mp4", "missing.mp4"]:
    assert bright(name + ".window.png") == 0, (name, bright(name + ".window.png"))
print("casesviewer windows ok")
