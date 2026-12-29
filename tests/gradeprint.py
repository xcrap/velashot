"""The print optics of tests/gradeprint.vel from the formulas of src/linux/print_optics.h."""
import math
import struct
import sys

exp = math.exp
mix = lambda a, b, t: a + (b - a) * t
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def mirror(i, n):
    i %= 2 * n
    return i if i < n else 2 * n - 1 - i


def dark(p, x, y):
    """Bilinear, zero outside."""
    h, w = len(p), len(p[0])
    i, j = math.floor(x), math.floor(y)
    if i < -1 or j < -1 or i >= w or j >= h:
        return 0.0
    at = lambda i, j: p[j][i] if 0 <= i < w and 0 <= j < h else 0.0
    return mix(mix(at(i, j), at(i + 1, j), x - i), mix(at(i, j + 1), at(i + 1, j + 1), x - i), y - j)


def split(c):
    return [[[p[k] for p in row] for row in c] for k in range(3)]


def prism(c, reach):
    h, w = len(c), len(c[0])
    planes = split(c)
    waves = [430 + i * 240 / 7 for i in range(8)]
    reply = [[exp(-0.5 * ((n - m) / s) ** 2) for n in waves] for m, s in ((615, 38), (540, 32), (455, 28))]
    t = [2 * (1 / n ** 2 - 1 / 670 ** 2) / (1 / 430 ** 2 - 1 / 670 ** 2) - 1 for n in waves]
    out = []
    for y in range(h):
        row = []
        for x in range(w):
            fx, fy = (2 * x + 1 - w) / math.hypot(w, h), (2 * y + 1 - h) / math.hypot(w, h)
            dx, dy = fx * (fx * fx + fy * fy) * reach, fy * (fx * fx + fy * fy) * reach
            u = min(min(x - 1, w - x - 2) / max(abs(dx) * 1.25, 1e-6), min(y - 1, h - y - 2) / max(abs(dy) * 1.25, 1e-6))
            u = max(0, min(1, u))
            u = u * u * (3 - 2 * u)
            row.append([sum(r * dark(p, x + s * dx * u, y + s * dy * u) for r, s in zip(rs, t)) / sum(rs)
                        for rs, p in zip(reply, planes)])
        out.append(row)
    return out


def highlights(c, threshold):
    return [[[v * max(max(p) - threshold, 0) / max(max(p), 1e-6) for v in p] for p in row] for row in c]


def halve(row):
    """Binomial of nine over the exact overlap of the cells, as in the point spread test."""
    n = len(row)
    m = (n + 1) // 2
    pick = lambda i: row[mirror(i, n)]
    if n % 2 == 0:
        return [sum(math.comb(9, i) / 512 * pick(2 * j - 4 + i) for i in range(10)) for j in range(m)]
    return [sum(math.comb(8, i) * k / (256 * n) * pick(2 * j - 5 + i + o)
                for i in range(9) for o, k in enumerate((j, m, m - 1 - j))) for j in range(m)]


turn = lambda q: [list(r) for r in zip(*q)]


def halation(c, amount, raw):
    h, w = len(c), len(c[0])
    p = [[0.55 * r + 0.35 * g + 0.1 * b for r, g, b in row] for row in highlights(c, raw if raw > 1 else decode(raw))]
    out = [[[0.0] * 3 for _ in row] for row in c]
    level = 0
    for size, tint in ((1.5, (1, 0.46, 0.12, 0.55)), (9, (1, 0.28, 0.065, 0.3)), (26, (1, 0.095, 0.032, 0.15))):
        sigma = size * h / 1080
        want = min(8, math.floor(math.log2(max(1, sigma / 2))))
        while level < want:
            p = turn([halve(r) for r in turn([halve(r) for r in p])])
            level += 1
        var = sigma ** 2 - 11 / 12 * (4 ** level - 1)
        q = p
        if var > 0:
            s = math.sqrt(var) / 2 ** level
            r = max(1, min(24, math.ceil(3 * s)))
            k = [exp(-(i * i) / (2 * s * s)) for i in range(-r, r + 1)]
            blur = lambda row: [sum(k[i + r] * row[mirror(x + i, len(row))] for i in range(-r, r + 1)) / sum(k) for x in range(len(row))]
            q = turn([blur(r2) for r2 in turn([blur(r2) for r2 in p])])
        lh, lw = len(q), len(q[0])
        for y in range(h):
            v = (y + 0.5) * lh / h - 0.5
            j = math.floor(v)
            for x in range(w):
                u = (x + 0.5) * lw / w - 0.5
                i = math.floor(u)
                at = lambda a, b: q[mirror(b, lh)][mirror(a, lw)]
                light = mix(mix(at(i, j), at(i + 1, j), u - i), mix(at(i, j + 1), at(i + 1, j + 1), u - i), v - j)
                for n in range(3):
                    out[y][x][n] += amount * tint[n] * tint[3] * light
    return out


def rays(c, glare, blades, angle, threshold):
    h, w = len(c), len(c[0])
    axes = 1 if blades < 3 else blades if blades % 2 else blades // 2
    radius = max(4, (94 if blades < 3 else 32) * h / 1080)
    out = [[[0.0] * 3 for _ in row] for row in c]
    for ch, src in enumerate(split(highlights(c, threshold))):
        for n in range(axes):
            t = (angle / 180 + n / axes) * math.pi
            p, d = src, 1
            while True:
                r = exp(-d / radius * 550 / (620, 550, 460)[ch])
                k = {0: 1 + r * r + r ** 4, 1: r * (1 + r * r), 2: r * r}
                total = k[0] + 2 * (k[1] + k[2])
                p = [[sum(k[abs(m)] * dark(p, x + m * d * math.cos(t), y + m * d * math.sin(t)) for m in range(-2, 3)) / total
                      for x in range(w)] for y in range(h)]
                d *= 3
                if d >= 4 * radius:
                    break
            for y in range(h):
                for x in range(w):
                    out[y][x][ch] += glare / axes * p[y][x]
    return out


got = {}
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    got[name] = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
grid = lambda v, w: [[v[(y * w + x) * 3:(y * w + x) * 3 + 3] for x in range(w)] for y in range(len(v) // w // 3)]
odd, even = grid(got.pop("source-odd"), 45), grid(got.pop("source-even"), 64)
total = lambda *q: [[[sum(v) for v in zip(*ps)] for ps in zip(*rows)] for rows in zip(*q)]
bent = prism(odd, 5)
WANT = {
    "prism-odd": bent,
    "all-odd": total(bent, halation(bent, 0.8, 0.7), rays(bent, 0.6, 5, 17, 3)),
    "depths-even": total(even, halation(even, 0.8, 0.7)),
    "rays-odd": total(odd, rays(odd, 1, 6, 17, 3)),
}
for name, want in WANT.items():
    want = [v for row in want for p in row for v in p]
    have = got.pop(name)
    assert len(have) == len(want), name
    worst = max(abs(a - b) for a, b in zip(have, want))
    print("gradeprint %-12s peak %8.3f, off by at most %.1e" % (name, max(want), worst))
    # The prism skips layers a wavelength exposes by less than 1e-5.
    assert worst < (5e-5 if "prism" in name or "all" in name else 1e-9), name
assert not got
