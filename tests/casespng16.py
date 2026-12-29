"""Decode the PNG files of tests/casespng16.vel. The limits are those of Bloodshot's
src/host/tests/deep_png16_tests.blood."""
import os
import struct
import subprocess
import sys
import zlib

os.chdir(sys.argv[1])


def decode(name):
    data = open(name, 'rb').read()
    assert data[:8] == b'\x89PNG\r\n\x1a\n', name
    at, idat = 8, b''
    while at < len(data):
        n, tag = struct.unpack('>I4s', data[at:at + 8])
        body = data[at + 8:at + 8 + n]
        assert zlib.crc32(tag + body) == struct.unpack('>I', data[at + 8 + n:at + 12 + n])[0], (name, tag)
        if tag == b'IHDR':
            w, h, bits, kind = struct.unpack('>IIBB', body[:10])
        if tag == b'IDAT':
            idat += body
        at += 12 + n
    bpp = {2: 3, 6: 4}[kind] * bits // 8
    raw, stride = zlib.decompress(idat), w * bpp
    assert len(raw) == (stride + 1) * h, name
    before, out, used = bytearray(stride), b'', set()
    for y in range(h):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        used.add(f)
        for x in range(stride):
            a, b, c = (line[x - bpp] if x >= bpp else 0), before[x], (before[x - bpp] if x >= bpp else 0)
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            line[x] = (line[x] + [0, a, b, (a + b) // 2, a if pa <= pb and pa <= pc else b if pb <= pc else c][f]) & 255
        before = line
        out += bytes(line)
    return w, h, bits, kind, out, used


used = set()
for w, h in ((1, 1), (1, 5), (2, 3), (3, 4), (17, 9)):
    name = 'pattern-%dx%d' % (w, h)
    got = decode(name + '.png')
    assert got[:4] == (w, h, 16, 6), (name, got[:4])
    assert got[4] == open(name + '.raw', 'rb').read(), name + ' lost something'
    used |= got[5]
assert used == {0, 1, 2, 4}, used

w, h, bits, kind, pixels, _ = decode('gradient16.png')
assert (w, h, bits, kind) == (1024, 64, 16, 6)
samples = struct.unpack('>%dH' % (len(pixels) // 2), pixels)
levels = set(samples[::4])
fine = [v for v in levels if v % 257]
assert len(levels) > 512 and len(fine) > 256, (len(levels), len(fine))
assert set(samples[3::4]) == {65535}
w, h, bits, kind, pixels, _ = decode('gradient8.png')
assert bits == 8 and len(set(pixels[::3])) <= 256
print('%d levels of red, %d of them between those of 8 bits' % (len(levels), len(fine)))

w, h, bits, kind, pixels, _ = decode('half16.png')
r, g, b, a = struct.unpack('>4H', pixels[(8 * 16 + 8) * 8:(8 * 16 + 9) * 8])
assert 32000 < a < 33500 and min(r, g, b) > 65000, (r, g, b, a)

for what, word in (('short', 'do not match'), ('zero', 'side')):
    done = subprocess.run(['./run', '.', what], capture_output=True, text=True)
    assert done.returncode == 1 and word in done.stderr, (what, done)
print('ok')
