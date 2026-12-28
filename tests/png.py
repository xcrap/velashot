"""Decode what tests/png.vel wrote using only zlib, struct and the PNG rules."""
import struct, sys, zlib

stage = sys.argv[1] + "/"
read = lambda name: open(stage + name, "rb").read()


def inflate(data, wbits):
    d = zlib.decompressobj(wbits)
    out = d.decompress(data) + d.flush()
    # eof means the final block ended and, for zlib data, Adler-32 matched.
    assert d.eof and not d.unused_data, "stream does not end cleanly"
    return out


def chunks(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, found = 8, []
    while at < len(data):
        n, tag = struct.unpack_from(">I4s", data, at)
        body = data[at + 8:at + 8 + n]
        assert len(body) == n
        crc, = struct.unpack_from(">I", data, at + 8 + n)
        assert crc == zlib.crc32(tag + body), (tag, "CRC")
        found.append((tag, body))
        at += 12 + n
    assert at == len(data)
    return found


def unfilter(raw, width, height):
    n = width * 3
    assert len(raw) == (n + 1) * height
    above, rows, kinds = bytes(n), [], [0] * 5
    for y in range(height):
        kind = raw[y * (n + 1)]
        line = bytearray(raw[y * (n + 1) + 1:(y + 1) * (n + 1)])
        kinds[kind] += 1
        if kind == 2 and not any(line):
            line = above
        elif kind:
            for i in range(n):
                a = line[i - 3] if i > 2 else 0
                b = above[i]
                c = above[i - 3] if i > 2 else 0
                if kind == 1:
                    guess = a
                elif kind == 2:
                    guess = b
                elif kind == 3:
                    guess = (a + b) // 2
                else:
                    p = a + b - c
                    guess = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
                line[i] = (line[i] + guess) & 255
        above = bytes(line)
        rows.append(above)
    return b"".join(rows), kinds


def main():
    streams, images = {}, {}
    for line in open(stage + "out.txt"):
        kind, name, *size = line.split()
        if kind == "stream":
            data, want = read(name + ".deflate"), read(name + ".raw")
            assert inflate(data, -15) == want, name
            assert len(data) <= len(zlib.compress(want, 6)) * 1.05 + 16, (name, len(data))
            streams[name] = (len(data), len(want), data[0] >> 1 & 3)
            continue
        width, height = map(int, size)
        data = read(name + ".png")
        found = chunks(data)
        assert [tag for tag, _ in found] == [b"IHDR", b"IDAT", b"IEND"], name
        assert found[0][1] == struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0), name
        assert found[2][1] == b""
        raw = inflate(found[1][1], 15)
        pixels, kinds = unfilter(raw, width, height)
        assert pixels == read(name + ".rgb"), name
        images[name] = (len(data), len(raw), kinds, found[1][1][2] >> 1 & 3)
        zlib6 = len(zlib.compress(raw, 6))
        print(name, len(data), "bytes, zlib level 6", zlib6, "filters", kinds)
        assert len(found[1][1]) <= zlib6 * 1.1 + 16, (name, len(data), zlib6)
    assert len(streams) == 13 + 3 + 7 + 4 + 1 + 6 + 1 and len(images) == 8

    # Incompressible data stays stored, tiny data uses fixed codes and the rest
    # brings its own codes.
    assert streams["random"][0] <= 200_000 + 7 * 7 + 8 and streams["random"][2] == 0
    assert streams["short3"][2] == 1 and streams["few"][2] == 2
    assert streams["zeros"][0] < 200
    # Copies inside the window are found, those past it cannot be.
    size = lambda gap: streams[f"far{gap}"][0] - gap
    assert size(32767) < 60 and size(32769) > 290 and size(32770) > 290
    assert images["flat"][0] < 10_000
    assert images["gradient"][0] < 5_000
    assert images["noise"][0] < 257 * 131 * 3 * 1.001 + 200
    assert all(images["noise"][2]), "every filter type should appear in noise"
    assert images["woven"][2][3] >= 85, images["woven"][2]
    assert sum(k > 0 for k in images["mixed"][2]) >= 3, images["mixed"][2]


main()
