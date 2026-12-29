"""Look at the pages of tests/measuresheetcli.vel."""
import struct
import sys
import zlib

root = sys.argv[1] + "/s/"


def png(name):
    d = open(root + name, "rb").read()
    at, body, head = 8, b"", None
    while at < len(d):
        n, kind = struct.unpack(">I4s", d[at:at + 8])
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", d[at + 8:at + 21])
        if kind == b"IDAT":
            body += d[at + 8:at + 8 + n]
        at += 12 + n
    w, h, depth, kind = head[:4]
    assert (depth, kind) == (8, 2), name
    raw, rows, last = zlib.decompress(body), [], bytes(w * 3)
    for y in range(h):
        f, line = raw[y * (w * 3 + 1)], bytearray(raw[y * (w * 3 + 1) + 1:(y + 1) * (w * 3 + 1)])
        for i in range(w * 3):
            a = line[i - 3] if i >= 3 else 0
            b = last[i]
            q = last[i - 3] if i >= 3 else 0
            p = a + b - q
            near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - q), 2, q))[2]
            line[i] = (line[i] + (0, a, b, (a + b) // 2, near)[f]) & 255
        rows.append(bytes(line))
        last = line
    return w, h, lambda x, y: tuple(rows[y][x * 3:x * 3 + 3])


RED, GREEN, BLUE, YELLOW = (200, 40, 40), (40, 200, 40), (40, 40, 200), (220, 200, 40)
BACK = (16, 16, 22)

w, h, at = png("one.png")
assert (w, h) == (44, 50)
for i, want in enumerate((RED, GREEN, BLUE, YELLOW)):
    x, y = i % 2 * 24, i // 2 * 27
    assert all(at(x + u, y + 13 + v) == want for u in range(20) for v in range(10)), i
    bar = {at(x + u, y + v) for u in range(20) for v in range(13)}
    assert bar == {(24, 24, 32), (232, 236, 244)}, bar
assert at(21, 20) == BACK and at(5, 24) == BACK

w, h, at = png("two.png")
assert (w, h) == (42, 34)
assert [at(i % 2 * 22, i // 2 * 12) for i in range(6)] == [(240,) * 3, RED, GREEN, BLUE, YELLOW, BACK]

w, h, at = png("new/three.png")
assert (w, h) == (40, 15) and at(0, 0) == RED and at(20, 0) == BLUE

# 330 wide tiles of 40x30, with the 60x20 picture in the middle of its tile.
w, h, at = png("four.png")
assert (w, h) == (330 * 3 + 8, 248 + 20)
tall = [y for y in range(20, 268) if at(334 + 165, y) == (90, 100, 110)]
assert tall == list(range(20 + 69, 20 + 69 + 110)), (tall[0], len(tall))
assert at(334 + 165, 30) == BACK

w, h, at = png("strip.png")
assert [at(i * 4, 0)[0] for i in range(4)] == [10, 20, 30, 40]


def numbers(name, count, cols):
    w, h, at = png(name)
    assert (w, h) == (cols * 4, (count + cols - 1) // cols * 4), (name, w, h)
    out = []
    for i in range(count):
        r, g, b = at(i % cols * 4 + 1, i // cols * 4 + 1)
        assert b == 77
        out.append(r + g * 256)
    return out


even = lambda n, total: [(k * (total - 1) + (n - 1) // 2) // (n - 1) for k in range(n)]
assert numbers("c1.png", 1, 1) == [0]
for n in (101, 200, 300, 400):
    assert numbers("c%d.png" % n, n, 20) == even(n, 400), n
assert numbers("c500.png", 400, 20) == list(range(400))
assert numbers("list.png", 111, 20) == [399, 10, 11, 12, 2] + [i * 3 for i in range(105)] + [10]
assert numbers("every.png", 5, 4) == [0, 90, 180, 270, 360]
assert numbers("mov.png", 3, 3) == [0, 6, 11]
same = [open(root + n + ".png", "rb").read() for n in ("mov", "frag", "mkv")]
assert same[0] == same[1] == same[2]
print("the pages agree")
