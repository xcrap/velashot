"""The flares of tests/gradeaperture.vel from upstream's formulas in src/linux/aperture.c.

Every tap is a plain bilinear read and every exponential is exact; the Vela
version works on the lit span of a row and reads exponentials from a table.
"""
import math
import struct
import sys

AXES = ((0.956305, 0.292372), (0.224951, 0.974370), (-0.731354, 0.681998), (1, 0))
exp = math.exp
sat = lambda x: max(0.0, min(1.0, x))
mix = lambda a, b, t: a + (b - a) * t
M = 0xFFFFFFFF


def smooth(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def hash32(x):
    x &= M
    x ^= x >> 16
    x = x * 0x7FEB352D & M
    x ^= x >> 15
    x = x * 0x846CA68B & M
    return x ^ x >> 16


sway = lambda seed, a, b: ((hash32(seed ^ a) >> 8) + (hash32(seed ^ b) >> 8)) / 16777216 - 1


def read(p, x, y, dark):
    h, w = len(p), len(p[0])
    if not dark:
        x, y = max(0, min(w - 1, x)), max(0, min(h - 1, y))
    i, j = math.floor(x), math.floor(y)
    a, b = x - i, y - j

    def at(i, j):
        if 0 <= i < w and 0 <= j < h:
            return p[j][i]
        return 0 if dark else p[max(0, min(h - 1, j))][max(0, min(w - 1, i))]
    return mix(mix(at(i, j), at(i + 1, j), a), mix(at(i, j + 1), at(i + 1, j + 1), a), b)


def plate(w, h, count):
    c = [[[0.2, 3.9, 0.15] for _ in range(w)] for _ in range(h)]
    if count == 1:
        for i in range(2):
            c[h // 3][w // 4 + i] = [90, 70, 40]
        return c
    for i in range(count):
        c[(i * 23 + 2) % h][(i * 37 + 5) % w][i % 3] = 5 + 3 * i
    return c


def flare(c, stars=None, star=0.5, stretch=0, veil=0, coat=0, stock=0, k1=0, weave=0, seed=0):
    h, w = len(c), len(c[0])
    hw, hh = (w + 1) // 2, (h + 1) // 2
    energy = [[0.0] * hw for _ in range(hh)]
    lights = []
    for y in range(h):
        for x in range(w):
            r, g, b = c[y][x]
            m = max(r, g, b)
            a = stars[y][x] if stars else max(m - 4, 0) * smooth(4, 10, m)
            k = stars[y][x] if stars else max(0, r * 0.38 + g * 0.52 + b * 0.1 - 4)
            energy[y // 2][x // 2] += a / 4
            if k > 0:
                lights.append((x + 0.5 - w / 2, y + 0.5 - h / 2, k))
    radius = max(4, 42 * hh / 540)
    if stars:
        d = radius * 0.4
        while d > 0.5:
            energy = [[sum((2 - abs(i)) * (2 - abs(j)) * read(energy, x + d * i, y + d * j, True) for i in (-1, 0, 1)
                           for j in (-1, 0, 1)) / 16 for x in range(hw)] for y in range(hh)]
            d /= 2
    planes = []
    for n, (ax, ay) in enumerate(AXES):
        p = energy
        d = 1
        while d < 4 * radius:
            f = exp(-d / (radius * ((2 + stretch) if n == 3 else 1)))
            p = [[sum(v * read(p, x + m * d * ax, y + m * d * ay, True) for m, v in ((0, 1), (1, f), (-1, f), (2, f * f), (-2, f * f)))
                  / (1 + 2 * f * (1 + f)) for x in range(hw)] for y in range(hh)]
            d *= 3
        planes.append(p)
    scale = 1080 / h
    total = sum(k for _, _, k in lights)
    cx, cy = sum(x * k for x, _, k in lights) / total, sum(y * k for _, y, k in lights) / total
    var = max(0, sum((x * x + y * y) * k for x, y, k in lights) / total - cx * cx - cy * cy)
    pitch = scale * scale if stars else 1
    seen, flux, rms = total * pitch, total * scale * scale, math.sqrt(var) * scale
    point = exp(-var * pitch / 83) * seen / (seen + mix(27, 2.6, stock))
    bundle = stock * (1 - point) * exp(-flux / 31000)

    def core(x, y):
        dx, dy = (x - cx) * scale, (y - cy) * scale
        r = math.hypot(dx, dy)
        out = [a * 132 / (1 + 0.044 * r * r) * exp(-0.017 * r) + b * 0.48 * exp(-0.013 * r)
               for a, b in zip((1, 0.67, 0.34), (1, 0.41, 0.16))]
        wide = 1.26 + 0.003 * r
        edge = wide / math.hypot(wide, 0.016 * r) if stars else 1
        for ch, (tint, k, side) in enumerate(((1, 0.9, 0.0159), (0.71, 1, 0.0137), (0.48, 1.1225, 0.0118))):
            for ax, ay in AXES[:3]:
                across = dy * ax - dx * ay
                line = 1 / (1 + (across * edge / wide * k) ** 2)
                line += stock * 0.27 * exp(-((abs(across) - r * side) * edge / (0.83 + 0.0014 * r)) ** 2)
                out[ch] += tint * line * edge * 4.4 * exp(-r * (0.015 - 0.003 * stock))
        wide = 1 + 0.0019 * r
        cyl = wide / math.hypot(wide, 0.055 * dx) if stars else 1
        long = stretch * cyl
        for ch, (lean, a, b, c2) in enumerate(((-0.0026, 0.43, 1, 1), (0, 0.67, 0.4, 0.51), (0.0026, 0.95, 0.09, 0.25))):
            out[ch] += stock * a * long * exp(-abs(dx) * 0.0038) / (1 + ((dy + lean * dx) * cyl / wide) ** 2)
            out[ch] += stock * b * 0.21 * exp(-r * 0.0087)
            out[ch] += c2 * long * 0.56 * exp(-abs(dx) * 0.0056) / (1 + (dy * cyl / (1.3 + 0.002 * r)) ** 2)
        for along, size, tint in ((-0.72, 900, (0.028, 0.058, 0.052)), (-1.36, 3364, (0.014, 0.004, 0.002)), (0.38, 64, (0.028, 0.008, 0.004))):
            q = ((x - along * cx) ** 2 + (y - along * cy) ** 2) * scale * scale / size
            out = [v + (1 - stock) * t * exp(-min(q, 700)) for v, t in zip(out, tint)]
        return out

    def pupil(x, y, ax, ay, radius, soft):
        x, y = x / radius, y / radius
        off, outer = math.hypot(x - 0.21 * ax, y - 0.21 * ay), 1.1 + soft
        n = 0.09 * (x * ax + y * ay)
        r = math.hypot(x + ax * n, y + ay * n)
        cover = 1 - smooth(0.64, 1 + soft, r)
        return (1 - smooth(0.73, outer, off)) * (cover * (0.44 + 0.18 * r) + 0.36 * exp(-min(700, ((r - 0.92) / soft) ** 2)))

    def coating(x, y):
        u, v = cx * scale, cy * scale
        x, y = x * scale, y * scale
        n = max(1, math.hypot(u, v))
        r = math.hypot(x - u, y - v)
        wash = veil * (0.88 * exp(-r / (158 + 0.51 * rms)) + 0.2 * exp(-r / 586)) * (0.53 + 0.47 * smooth(50, 15000, flux))
        out = [wash * t for t in (1, 0.49, 0.19)]
        compact = 1 / (1 + 0.014 * rms)
        a, b = 0.16 * rms, 0.09 + 0.23 * (1 - compact)
        for k, size, soft, tint in ((0.78, 34 + a, b, (0.043, 0.51, 0.69)), (0.86, 51 + a, b + 0.12, (0.081, 0.14, 0.53)),
                                    (1.51, 92 + a, b + 0.39, (0.45, 0.15, 0.036)), (0.27, 16 + 0.52 * a, b + 0.17, (0.61, 0.071, 0.025)),
                                    (-0.39, 7 + 0.26 * a, b + 0.16, (0.94, 0.52, 0.16)), (2.01, 28 + a, b + 0.16, (0.09, 0.35, 0.21))):
            g = coat * (0.52 + 0.92 * compact) * pupil(x + k * u, y + k * v, u / n, v / n, size, soft)
            out = [v2 + g * t for v2, t in zip(out, tint)]
        return [v2 * flux / (flux + 1.3) for v2 in out]

    over = 1 / (1 - k1) if k1 < 0 else 1
    amount = weave * w / 1920 if seed else 0
    mx, my = sway(seed, 0xA511E9B3, 0x63D83595) * amount, sway(seed, 0xD1B54A35, 0x94D049BB) * amount
    aspect = w / h
    out = []
    for j in range(h):
        for i in range(w):
            u, v = (i + 0.5) / w - 0.5, (j + 0.5) / h - 0.5
            k = (1 - k1 * ((u * aspect) ** 2 + v * v) * 4 / (1 + aspect * aspect)) * over
            u, v = u * k + mx / w, v * k + my / h
            taps = [read(p, (u + 0.5) * hw - 0.5, (v + 0.5) * hh - 0.5, False) for p in planes]
            a, d = sum(taps[:3]), taps[3]
            c = [a * 0.11 * s + d * 0.083 * stretch * t + bundle * (a * 1.09 * b + d * e) for s, t, b, e in
                 ((1, 1, 1, 0.37), (0.64, 0.44, 0.77, 0.64), (0.33, 0.19, 0.53, 0.96))]
            if point >= 1e-4:
                c = [p + point * q for p, q in zip(c, core(u * w, v * h))]
            c = [p * star for p in c]
            if veil or coat:
                c = [p + q for p, q in zip(c, coating(u * w, v * h))]
            out += c
    return out


glass = dict(stretch=3.5, veil=0.3, coat=0.4)
night = [[0] * 96 for _ in range(54)]
night[20][30], night[40][77] = 12, 3
CASES = {
    "point": (plate(96, 54, 1), {}),
    "streak": (plate(61, 37, 1), glass),
    "print": (plate(96, 54, 1), dict(glass, stock=0.7)),
    "field": (plate(61, 37, 9), dict(glass, stock=0.7)),
    "bent": (plate(96, 54, 1), dict(glass, stock=0.7, k1=0.12, weave=4, seed=77)),
    "pinched": (plate(61, 37, 9), dict(glass, stock=0.7, k1=-0.2, weave=4, seed=78)),
    "stars": (plate(96, 54, 1), dict(glass, stock=0.7, k1=-0.2, stars=night)),
}
seen = set()
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    got = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
    c, look = CASES[name]
    want = flare(c, **look)
    seen.add(name)
    assert len(got) == len(want), name
    worst = max(abs(a - b) / max(b, 0.01) for a, b in zip(got, want))
    print("gradeaperture %-8s peak %8.3f, off by at most %.1e of the light" % (name, max(want), worst))
    assert worst < 1e-5, name
assert seen == set(CASES)
