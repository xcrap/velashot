"""The lens and the order of develop in tests/gradefilm.vel, from upstream's formulas.

Sources: develop() in src/linux/negative.c, with a plain bilinear read for every
tap, and cinema_resolve in src/mac/shaders/cinema.metal.inc for the sensor, the
titles and the grain.
"""
import math
import struct
import sys

M = 0xFFFFFFFF
sat = lambda x: max(0.0, min(1.0, x))
mix = lambda a, b, t: a + (b - a) * t
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
encode = lambda x: x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def smooth(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def plate(w, h):
    return [[((x * 7 + y * 3) % 11 / 10, (x + y * 5) % 7 / 9 - 0.1, (x * x + y) % 13 / 8) for x in range(w)] for y in range(h)]


def read(p, x, y):
    h, w = len(p), len(p[0])
    x, y = max(0, min(w - 1, x)), max(0, min(h - 1, y))
    i, j = int(x), int(y)
    n, m = min(i + 1, w - 1), min(j + 1, h - 1)
    return [mix(mix(a, b, x - i), mix(c, d, x - i), y - j) for a, b, c, d in zip(p[j][i], p[j][n], p[m][i], p[m][n])]


def lens(p, haze, mtf, corner, ca, stock, k1, mx, my, key):
    h, w = len(p), len(p[0])
    aspect, over = w / h, 1 / (1 - k1) if k1 < 0 else 1
    out = []
    for y in range(h):
        for x in range(w):
            u, v = (x + 0.5) / w, (y + 0.5) / h
            dx, dy = (u - 0.5) * aspect, v - 0.5
            r2 = (dx * dx + dy * dy) * 4 / (1 + aspect * aspect)
            k = (1 - k1 * r2) * over
            sx, sy = (0.5 + (u - 0.5) * k) * w + mx - 0.5, (0.5 + dy * k) * h + my - 0.5
            at = lambda a, b: read(p, sx + a, sy + b)
            center = c = at(0, 0)
            if haze:
                d = min(0.76, 0.51 * h / 1080)
                four = [at(a, b) for a in (-d, d) for b in (-d, d)]
                c = [mix(a, sum(q) / 4, haze) for a, q in zip(c, zip(*four))]
            sigma = mtf + corner * r2
            if sigma > 0.01:
                step = max(1, 0.85 * sigma)
                w1 = math.exp(-0.5 * (step / sigma) ** 2)
                if w1 >= 1e-5:
                    t = sat((sigma - 1.8) / 0.8)
                    ring = [(w1, 1, 0), (w1 * w1 if w1 * w1 >= 1e-5 else 0, 1, 1), (w1 ** 4 * t * t * (3 - 2 * t), 2, 0)]
                    total, acc = 1, list(c)
                    for k2, a, b in ring:
                        for s, r in (((a, b), (-a, b), (a, -b), (-a, -b)) if b else ((a, 0), (-a, 0), (0, a), (0, -a))):
                            if k2:
                                acc = [m + k2 * n for m, n in zip(acc, at(s * step, r * step))]
                                total += k2
                    c = [m / total for m in acc]
            if ca:
                t = smooth(0.88, 1, math.sqrt(r2))
                k = ca / max(1e-6, math.hypot(dx, dy))
                a, b = k * mix(dx * r2, -dy * t, stock), k * mix(dy * r2, dx * t, stock)
                c = [max(0, c[0] + at(-a, -b)[0] - center[0]), c[1], max(0, c[2] + at(a, b)[2] - center[2])]
            if key:
                d = (((u - 0.3) * aspect) ** 2 + (v - 0.6) ** 2) / 0.25
                c = [m + n * key * math.exp(-d) * (1 - sat(m)) for m, n in zip(c, (1, 0, 0.4))]
            out += c
    return out


def hash32(x):
    x &= M
    x ^= x >> 16
    x = x * 0x7FEB352D & M
    x ^= x >> 15
    x = x * 0x846CA68B & M
    return x ^ x >> 16


noise = lambda x, y, s: (hash32(x + hash32(y + s)) >> 8) / 16777216
mul = lambda m, v: [sum(m[c][r] * v[c] for c in range(3)) for r in range(3)]


def agx(c, slope):
    ins = [[0.84247906, 0.04232824, 0.04237565], [0.0784336, 0.87846864, 0.0784336], [0.07922375, 0.07916613, 0.87914297]]
    out = [[1.196879, -0.05289685, -0.05297164], [-0.09802088, 1.151903, -0.09804345], [-0.09902974, -0.09896118, 1.151074]]
    poly = [-0.00232, 0.1191, 0.4298, -6.868, 31.96, -40.14, 15.5]
    enc = [sat((math.log2(max(v, 1e-7)) + 12.47393) / 16.5) for v in mul(ins, c)]
    enc = [sat((v - 10 / 16.5) * slope + 10 / 16.5) for v in enc]
    return [sat(v) ** 2.2 for v in mul(out, [sum(k * v ** n for n, k in enumerate(poly)) for v in enc])]


def develop(p):
    h, w = len(p), len(p[0])
    aspect, seed = w / h, 77
    edge = 1 / math.sqrt(1 - 0.4) - 1
    sway = lambda a, b: ((hash32(seed ^ a) >> 8) + (hash32(seed ^ b) >> 8)) / 16777216 - 1
    flicker = 1 + 0.05 * sway(0x3C6EF372, 0xBB67AE85)
    s = hash32(seed)
    out = []
    for y in range(h):
        for x in range(w):
            u, v = ((x + 0.5) / w - 0.5) * aspect, (y + 0.5) / h - 0.5
            r2 = (u * u + v * v) * 4 / (1 + aspect * aspect)
            c = [k / (1 + edge * r2) ** 2 * 2 ** 0.7 for k in p[y][x]]
            c = [mix(k, k / math.sqrt(1 + max(k, 0) ** 2 / 16), 0.6) * flicker for k in c]
            top, low = max(max(c), 0), max(min(c), 0)
            chroma = (top - low) / top if top > 1e-5 else 0
            k = max(0.35, 1 - 0.3 * chroma ** 2 / (1 + max(top - 1.5, 0) * 0.25) * 0.72)
            c = agx([m * k for m in c], 1.2)
            if y < 9:
                c = [0.5 + m * 0.5 for m in c]
            c = [encode(sat(m)) for m in c]
            l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            fine = noise(x, y, s) + noise(x, y, s ^ 0x9E3779B9) - 1
            clump = sum(noise(x + i, y + j, s ^ 0x85EBCA6B) for i in (0, 1) for j in (0, 1))
            k = 0.03 * (fine * 0.75 + (clump * 0.5 - 1) * 1.05) * (1 - l * l) * (0.4 + 0.6 * smooth(0, 0.2, l))
            out += [decode(sat(m + k)) for m in c]
    return out


LENS = {
    "split": (0, 0, 0, 2.5, 0, 0, 0, 0, 0), "haze": (0.4, 0, 0, 1.5, 0.3, 0, 0, 0, 0.5), "soft": (0, 0.4, 0.6, 0, 0, 0, 0, 0, 0),
    "bent": (0.3, 0.7, 0.2, 2.5, 0.6, -0.2, 0.4, -1.3, 0.8), "wide": (0, 1, 2, 1, 0, 0.15, 0, 0, 0),
    "tall": (0.6, 0.9, 0, 0, 0, 0.05, 0.3, 0.2, 0),
}
seen = set()
for line in open(sys.argv[1] + "/out.txt"):
    name, w, h, *words = line.split()
    got = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
    seen.add(name)
    p = plate(int(w), int(h))
    want = develop(p) if name == "develop" else lens(p, *LENS[name])
    assert len(got) == len(want), name
    worst = max(abs(a - b) for a, b in zip(got, want))
    print("gradefilm %-8s off by at most %.1e" % (name, worst))
    # The tone and sRGB tables, and a table of 1024 radii for the sharpness. An
    # 8-bit code is 0.0039.
    assert worst < 4e-5, name
assert seen == set(LENS) | {"develop"}
