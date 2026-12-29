"""Read the files of tests/exr.vel with an independent decoder on zlib."""
import os
import struct
import sys
import zlib

stage = sys.argv[1]


def read(path):
    b = open(path, 'rb').read()
    assert struct.unpack('<II', b[:8]) == (20000630, 2), path
    at, head = 8, {}
    while b[at]:
        name = b[at:b.index(0, at)].decode()
        at += len(name) + 1
        kind = b[at:b.index(0, at)].decode()
        at += len(kind) + 1
        size = struct.unpack('<I', b[at:at + 4])[0]
        head[name] = (kind, b[at + 4:at + 4 + size])
        at += 4 + size
    at += 1
    x0, y0, x1, y1 = struct.unpack('<4i', head['dataWindow'][1])
    w, h = x1 + 1, y1 + 1
    names, kinds, c, i = [], [], head['channels'][1], 0
    while c[i]:
        end = c.index(0, i)
        names.append(c[i:end].decode())
        kinds.append(struct.unpack('<I', c[end + 1:end + 5])[0])
        i = end + 17
    assert names == list('ABGR') and len(set(kinds)) == 1
    want = struct.pack('<8f', .64, .33, .30, .60, .15, .06, .3127, .3290)
    assert head['chromaticities'][1] == want and head['colorInteropID'] == ('string', b'lin_rec709_scene')
    packing = head['compression'][1][0]
    lines = 16 if packing == 3 else 1
    sample = 2 * kinds[0]
    count = (h + lines - 1) // lines
    offsets = struct.unpack('<%dQ' % count, b[at:at + 8 * count])
    assert offsets[0] == at + 8 * count
    rows = []
    for k, start in enumerate(offsets):
        y, size = struct.unpack('<iI', b[start:start + 8])
        assert y == k * lines
        body = b[start + 8:start + 8 + size]
        assert start + 8 + size == (offsets[k + 1] if k + 1 < count else len(b))
        full = min(lines, h - y) * w * 4 * sample
        if size < full:
            delta = bytearray(zlib.decompress(body))
            assert len(delta) == full
            for i in range(1, full):
                delta[i] = (delta[i - 1] + delta[i] - 128) & 255
            raw = bytearray(full)
            raw[0::2] = delta[:full // 2]
            raw[1::2] = delta[full // 2:]
            body = bytes(raw)
        assert len(body) == full
        rows += [struct.unpack('<%d%s' % (w * 4, 'e' if sample == 2 else 'f'), body[r * w * 4 * sample:(r + 1) * w * 4 * sample]) for r in range(full // (w * 4 * sample))]
    return w, h, packing, rows


for kind in (1, 2):
    first = None
    for i, packing in enumerate((0, 2, 3)):
        path = os.path.join(stage, 'ours%d%d.exr' % (kind, i))
        w, h, got, rows = read(path)
        assert (w, h, got, len(rows)) == (64, 48, packing, 48), path
        first = first or rows
        assert rows == first, path
    for y in range(48):
        for x in range(64):
            assert abs(rows[y][x] - (((y * 64 + x) * 4 + 3) % 11) / 10) < 1e-3
            assert -0.11 < rows[y][3 * 64 + x] - ((y * 64 + x) * 4 % 977) / 300 < -0.089
