"""The proofs of tests/projectlinearproof.vel from upstream's definitions.

Source: src/project/render/linear_proof.blood. Every code of every picture is computed
here again and compared with the PNG and with the numbers in the answer.
"""
import json
import math
import struct
import sys
import zlib

root = sys.argv[1] + "/files/"
A, B = 1.099296826809442, 0.018053968510807
seen = 0


def code(x):
    x = min(1.0, max(0.0, x))
    # Python rounds a tie to the even number, as upstream does.
    return round((x * 4.5 if x < B else x ** 0.45 * A + (1 - A)) * 65535)


def codes(p, clear):
    r, g, b, a = p
    if not clear:
        return code(r), code(g), code(b), 65535
    n = round(a * 65535)
    return (code(r / a), code(g / a), code(b / a), n) if n else (0, 0, 0, 0)


def png(name):
    d = open(root + name + ".png", "rb").read()
    assert d[:8] == b"\x89PNG\r\n\x1a\n"
    at, parts = 8, []
    while at < len(d):
        n, kind = struct.unpack(">I4s", d[at:at + 8])
        body = d[at + 8:at + 8 + n]
        assert zlib.crc32(kind + body) == struct.unpack(">I", d[at + 8 + n:at + 12 + n])[0]
        parts.append((kind, body))
        at += 12 + n
    assert [k for k, _ in parts] == [b"IHDR", b"cICP", b"iCCP", b"IDAT", b"IEND"]
    w, h, *form = struct.unpack(">IIBBBBB", parts[0][1])
    assert form == [16, 6, 0, 0, 0] and parts[1][1] == bytes([1, 1, 0, 1])
    assert parts[2][1][:9] == b"Rec.709\0\0"
    icc = zlib.decompress(parts[2][1][9:])
    assert struct.unpack(">I", icc[:4])[0] == len(icc) and icc[36:40] == b"acsp" and icc[16:20] == b"RGB "
    raw = zlib.decompress(parts[3][1])
    s = w * 8 + 1
    assert len(raw) == s * h and not any(raw[::s])
    values = []
    for y in range(h):
        values += struct.unpack(">%dH" % (w * 4), raw[y * s + 1:(y + 1) * s])
    return w, h, list(zip(values[0::4], values[1::4], values[2::4], values[3::4]))


def level(v):
    return {"min": min(v), "max": max(v), "mean": round(sum(v) / len(v), 6)}


for line in open(sys.argv[1] + "/out.txt"):
    name, width, kind, options, got = line.rstrip("\n").split("\t")
    width, options, clear = int(width), json.loads(options), kind == "clear"
    answer = json.loads(got)
    assert list(answer) == ["scopes", "display"]
    got = answer["display"]
    d = open(root + name, "rb").read()
    v = struct.unpack("<%de" % (len(d) // 2), d)
    pixels = list(zip(v[0::4], v[1::4], v[2::4], v[3::4]))
    height = len(pixels) // width
    x, y, w, h = options.get("roi", [0, 0, width, height])
    part = [p for r in range(y, y + h) for p in pixels[r * width + x:r * width + x + w]]
    out = [codes(p, clear) for p in part]
    if "roi" not in options:
        a, b, file = png(name)
        assert (a, b) == (width, height)
        assert file == out, "every code of " + name
    red, green, blue, alpha = zip(*out)
    bright = [round((b * 722 + r * 2126 + g * 7152) / 10000) for r, g, b, _ in out]
    n = len(out)
    three = [level(c) for c in (red, green, blue)]
    want = {
        "roi": [x, y, w, h], "n": n, "encoding": "rec709_rgb_full_16", "transfer": "bt709",
        "rgb": {k: [c[k] for c in three] for k in ("min", "max", "mean")},
        "y_prime": level(bright),
        "endpoints": {"any_zero": sum(0 in p[:3] for p in out), "any_max": sum(65535 in p[:3] for p in out),
                      "black": sum(p[:3] == (0, 0, 0) for p in out),
                      "white": sum(p[:3] == (65535, 65535, 65535) for p in out)},
        "alpha": dict(level(alpha), zero=sum(a == 0 for a in alpha), opaque=sum(a == 65535 for a in alpha),
                      partial=sum(0 < a < 65535 for a in alpha),
                      discarded_light=sum(q[3] == 0 and any(p[:3]) for p, q in zip(part, out)))}
    if options.get("histogram"):
        want["histogram_bin_width"] = 256
        bins = {k: [0] * 256 for k in "rgby"}
        for k, c in zip("rgby", (red, green, blue, bright)):
            for i in c:
                bins[k][i // 256] += 1
        want["histogram"] = bins
    assert list(got) == list(want), "the order of the names"
    for key in want:
        assert got[key] == want[key], (name, options, key, got[key], want[key])
    signed = answer["scopes"]
    assert signed["roi"] == [x, y, w, h] and signed["alpha"] == ("associated" if clear else "opaque")
    assert math.isclose(signed["rgb"]["mean"][1], math.fsum(p[1] for p in part) / n, abs_tol=1e-9)
    if clear:
        assert want["alpha"]["zero"] and want["alpha"]["opaque"] and want["alpha"]["discarded_light"]
        assert want["alpha"]["discarded_light"] < want["alpha"]["zero"]
    seen += 1
assert seen == 6
