# Windows of a film that is compared with a picture and with its own movie.
import os, struct, subprocess, sys, zlib

stage = sys.argv[1]
def path(name): return os.path.join(stage, name)

def pixels(name):
    data = open(path(name), "rb").read()
    at, raw = 8, b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if kind == b"IHDR": width, height, depth, color = struct.unpack(">IIBB", data[at + 8:at + 18])
        if kind == b"IDAT": raw += data[at + 8:at + 8 + size]
        at += size + 12
    raw, n, last, rows = zlib.decompress(raw), {2: 3, 6: 4}[color], None, []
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
        rows.append(bytes(line))
        last = line
    return lambda x, y: tuple(rows[y][x * n:x * n + 3])

def run(*args):
    done = subprocess.run([path("run"), *args], capture_output=True, text=True, timeout=30, cwd=stage)
    assert done.returncode == 0, (args, done.stderr)
    return done

# The bracket of the box: a light blue corner above and left of the ball.
at = pixels("box.png")
blue = [(x, y) for y in range(20, 250) for x in range(20, 460) if at(x, y)[2] > 215 and at(x, y)[0] < 150]
assert blue, "no box around the ball"
left, right = min(x for x, _ in blue), max(x for x, _ in blue)
top, bottom = min(y for _, y in blue), max(y for _, y in blue)
# The front of the box is 3.5 away, half a unit to each side.
half = 0.5 / 3.5 / (0.12 / 0.35) * 136
assert abs(left - (240 - half)) < 4 and abs(right - (240 + half)) < 4, (left, right, half)
assert top < 136 - 0.4 * half and bottom > 136 + 0.4 * half, (top, bottom, half)

# A green picture to compare with.
def chunk(kind, data): return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
row = b"\0" + bytes([20, 200, 40]) * 320
open(path("green.png"), "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 320, 180, 8, 2, 0, 0, 0))
    + chunk(b"sRGB", b"\0") + chunk(b"IDAT", zlib.compress(row * 180)) + chunk(b"IEND", b""))
run("--preview-shot", "split.png", "--at", "f7", "--size", "320x180", "--compare", "green.png", "--jobs", "2")
at = pixels("split.png")
ink = lambda p, want: max(abs(a - b) for a, b in zip(p, want)) <= 2
assert ink(at(500, 100), (20, 200, 40)), at(500, 100)
assert not ink(at(100, 100), (20, 200, 40)), at(100, 100)
# The divider stands in the middle.
assert min(at(320, 60)) > 200, at(320, 60)

# The film's own movie shows the same picture at the same time.
run("--render", "own.mov", "--no-verify", "--size", "320x180", "--format", "prores4444", "--jobs", "2")
run("--preview-shot", "own.png", "--at", "f12", "--size", "320x180", "--compare", "own.mov", "--jobs", "2")
at = pixels("own.png")
for x in (340, 420, 600):
    assert max(abs(a - b) for a, b in zip(at(x, 60), at(640 - x, 60))) <= 4, (x, at(x, 60), at(640 - x, 60))
bad = subprocess.run([path("run"), "--preview-shot", "no.png", "--compare", "missing.png"], capture_output=True, text=True, timeout=15, cwd=stage)
assert bad.returncode == 1 and "file not found" in bad.stderr, bad.stderr
print("preview windows ok")
