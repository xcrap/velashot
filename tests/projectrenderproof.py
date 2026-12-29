"""Read the PNG files of tests/projectrenderproof.vel back."""
import struct
import sys
import zlib

root = sys.argv[1] + "/files/"


def png(path):
    d = open(root + path, "rb").read()
    assert d[:8] == b"\x89PNG\r\n\x1a\n"
    at, body = 8, b""
    while at < len(d):
        n, kind = struct.unpack(">I4s", d[at:at + 8])
        part = d[at + 8:at + 8 + n]
        assert zlib.crc32(kind + part) == struct.unpack(">I", d[at + 8 + n:at + 12 + n])[0]
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", part[:10])
        if kind == b"IDAT":
            body += part
        at += 12 + n
    assert kind == b"IEND" and (depth, color) == (8, 6)
    raw = zlib.decompress(body)
    s = w * 4 + 1
    assert len(raw) == s * h and all(raw[y * s] == 0 for y in range(h))
    return w, h, [raw[y * s + 1:(y + 1) * s] for y in range(h)]


w, h, rows = png("one.png")
assert (w, h) == (2, 2)
assert rows[0] == bytes([32, 16, 0, 48, 96, 80, 64, 112])
w, h, rows = png("six.png")
assert (w, h) == (400, 140)
src = open(root + "six.bgra", "rb").read()
for i in range(8):
    for y in range(70):
        got = rows[i // 4 * 70 + y][i % 4 * 400:(i % 4 + 1) * 400]
        if i >= 6:
            assert got == bytes(400)
            continue
        want = src[(i * 70 + y) * 400:(i * 70 + y + 1) * 400]
        assert got[0::4] == want[2::4] and got[1::4] == want[1::4] and got[2::4] == want[0::4] and got[3::4] == want[3::4]
icc = open(root + "own.icc", "rb").read()
assert struct.unpack(">I", icc[:4])[0] == len(icc) and icc[36:40] == b"acsp"
assert "Velashot Rec.709".encode("utf-16-be") in icc
