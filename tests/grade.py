"""Grade tests/grade.vel's plate from upstream's formulas and compare every channel.

Sources: src/linux/negative.c (glow, develop), src/linux/trace/print.h (agx) and
src/linux/optics.h (cinema_post_run).
"""
import math
import struct
import sys

clamp = lambda x, lo, hi: max(lo, min(hi, x))
sat = lambda x: clamp(x, 0.0, 1.0)


def decode(x):
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def encode(x):
    return x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def field(p, x, y):
    """Bilinear read at pixel-index coordinates, clamped to the edge."""
    h, w = len(p), len(p[0])
    x, y = clamp(x, 0, w - 1), clamp(y, 0, h - 1)
    i, j = int(x), int(y)
    a, b = x - i, y - j
    i1, j1 = min(i + 1, w - 1), min(j + 1, h - 1)
    return [
        (p[j][i][c] * (1 - a) + p[j][i1][c] * a) * (1 - b) + (p[j1][i][c] * (1 - a) + p[j1][i1][c] * a) * b
        for c in range(3)
    ]


def gaussian(p, sigma):
    h, w, r = len(p), len(p[0]), math.ceil(3 * sigma)
    k = [math.exp(-0.5 * (j / sigma) ** 2) for j in range(-r, r + 1)]
    k = [v / sum(k) for v in k]
    pick = lambda n, i: clamp(i, 0, n - 1)
    mid = [[[sum(k[j + r] * p[y][pick(w, x + j)][c] for j in range(-r, r + 1)) for c in range(3)]
            for x in range(w)] for y in range(h)]
    return [[[sum(k[j + r] * mid[pick(h, y + j)][x][c] for j in range(-r, r + 1)) for c in range(3)]
             for x in range(w)] for y in range(h)]


def gain(m, th, k):
    return max(clamp(m - th + k, 0, 2 * k) ** 2 / (4 * k + 1e-5), m - th) / max(1e-5, m)


def glow(light, sigma):
    sigma = clamp(sigma / 4, 0.8, 64)
    core = gaussian(light, sigma)
    return core, gaussian(core, sigma * 1.7320508)


def cinema(p, contrast, threshold, intensity, radius, vignette):
    h, w = len(p), len(p[0])
    k = max(1e-4, threshold * 0.08)
    th = threshold + k
    light = []
    for j in range((h + 3) // 4):
        light.append([])
        for i in range((w + 3) // 4):
            total = [0.0] * 3
            for t in range(4):
                c = field(p, 4 * i + 0.5 + 2 * (t & 1), 4 * j + 0.5 + (t & 2))
                total = [a + v * gain(max(c), th, k) / 4 for a, v in zip(total, c)]
            light[-1].append(total)
    core, tail = glow(light, radius * 0.5 * h / 1080)
    aspect, falloff = w / h, 1 / math.sqrt(1 - vignette) - 1
    inset = [[0.84247906, 0.0784336, 0.07922375], [0.04232824, 0.87846864, 0.07916613], [0.04237565, 0.0784336, 0.87914297]]
    outset = [[1.196879, -0.09802088, -0.09902974], [-0.05289685, 1.151903, -0.09896118], [-0.05297164, -0.09804345, 1.151074]]
    mul = lambda m, v: [sum(a * b for a, b in zip(row, v)) for row in m]
    out = []
    for y in range(h):
        for x in range(w):
            a, b = (x + 0.5) / 4 - 0.5, (y + 0.5) / 4 - 0.5
            c = [v + intensity * (0.55 * n + 0.45 * f) for v, n, f in zip(p[y][x], field(core, a, b), field(tail, a, b))]
            dx, dy = ((x + 0.5) / w - 0.5) * aspect, (y + 0.5) / h - 0.5
            c = [v / (1 + falloff * (dx * dx + dy * dy) * 4 / (1 + aspect * aspect)) ** 2 for v in c]
            z = [sat((math.log2(max(v, 1e-7)) + 12.47393) / 16.5) for v in mul(inset, c)]
            z = [sat((v - 10 / 16.5) * contrast + 10 / 16.5) for v in z]
            z = [15.5 * v**6 - 40.14 * v**5 + 31.96 * v**4 - 6.868 * v**3 + 0.4298 * v**2 + 0.1191 * v - 0.00232 for v in z]
            out += [sat(v) ** 2.2 for v in mul(outset, z)]
    return out


def hash32(x):
    x &= 0xFFFFFFFF
    x = (x ^ x >> 16) * 0x7FEB352D & 0xFFFFFFFF
    x = (x ^ x >> 15) * 0x846CA68B & 0xFFFFFFFF
    return x ^ x >> 16


def noise(x, y, seed):
    return (hash32(x + hash32(y + seed)) >> 8) / 2**24


def dark(p):
    h, w = len(p), len(p[0])
    p = [[[sat(v) for v in px] for px in row] for row in p]
    th = decode(0.62)
    k = th / 2
    light = [[[sum(p[y][x][c] * gain(max(p[y][x]), th, k) / 16
                   for y in range(4 * j, min(h, 4 * j + 4)) for x in range(4 * i, min(w, 4 * i + 4)))
               for c in range(3)] for i in range((w + 3) // 4)] for j in range((h + 3) // 4)]
    core, tail = glow(light, 30 * 0.5 * h / 1080)
    aspect, falloff = w / h, 1 / math.sqrt(1 - 0.22) - 1
    out = []
    for y in range(h):
        for x in range(w):
            u, v = (x + 0.5) / w, (y + 0.5) / h
            dx, dy = (u - 0.5) * aspect, v - 0.5
            r2 = (dx * dx + dy * dy) * 4 / (1 + aspect * aspect)
            off = 0.4 * h / 1080 * r2 / max(1e-6, math.hypot(dx, dy))
            c = [field(p, x - dx * off, y - dy * off)[0], p[y][x][1], field(p, x + dx * off, y + dy * off)[2]]
            pool = math.exp(-(dx * dx + (v - 0.38) ** 2) / 0.85**2)
            c = [a + decode(s / 255) * pool * (1 - a) for a, s in zip(c, (20, 24, 32))]
            n, f = field(core, (x + 0.5) / 4 - 0.5, (y + 0.5) / 4 - 0.5), field(tail, (x + 0.5) / 4 - 0.5, (y + 0.5) / 4 - 0.5)
            stain = (0.55 * f[0] + 0.35 * f[1] + 0.1 * f[2]) * 0.04
            c = [a + (0.55 * s + 0.45 * t) * 0.12 + stain * q for a, s, t, q in zip(c, n, f, (1, 0.26, 0.08))]
            c = [encode(a / (1 + falloff * r2) ** 2) for a in c]
            fine = noise(x, y, 0) + noise(x, y, 0x9E3779B9) - 1
            clump = sum(noise(x + i, y + j, 0x85EBCA6B) for i in (0, 1) for j in (0, 1))
            l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
            s = sat(l / 0.2)
            g = (fine * 0.75 + (clump / 2 - 1) * 1.05) * 0.012 * (1 - l * l) * (0.4 + 0.6 * s * s * (3 - 2 * s))
            out += [decode(sat(a + g)) for a in c]
    return out


def main():
    rows = {"source": [], "cinema": [], "dark": []}
    for line in open(sys.argv[1] + "/out.txt"):
        name, *words = line.split()
        rows[name] += [struct.unpack("<d", struct.pack("<Q", int(w)))[0] for w in words]
    w, h, flat = 43, 26, rows["source"]
    plate = [[flat[(y * w + x) * 3:(y * w + x) * 3 + 3] for x in range(w)] for y in range(h)]
    for name, want in (("cinema", cinema(plate, 1.03, 1.45, 0.4, 96.0, 0.16)), ("dark", dark(plate))):
        got = rows[name]
        if len(got) != len(want):
            raise SystemExit(f"{name}: {len(got)} channels, expected {len(want)}")
        worst = max(range(len(want)), key=lambda i: abs(got[i] - want[i]))
        # The sRGB knee differs by 3e-8 between IEC's cutoffs and packages/color.
        if abs(got[worst] - want[worst]) > 1e-6:
            raise SystemExit(f"{name}: channel {worst} is {got[worst]}, expected {want[worst]}")
        print(name, "matches within", abs(got[worst] - want[worst]))


main()
