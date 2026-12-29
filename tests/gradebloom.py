"""Glow the plates of tests/gradebloom.vel from upstream's formulas and compare every channel.

Sources: src/linux/bloom.c and bloom.h, glow() in src/linux/negative.c, and
glow_down_row and cinema_post_run in src/linux/optics.h. Every tap is a plain
bilinear read here, where the Vela version folds taps into fixed kernels.
"""
import math
import struct
import sys

clamp = lambda x, lo, hi: max(lo, min(hi, x))
sat = lambda x: clamp(x, 0.0, 1.0)
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
at = lambda p, x, y: p[clamp(y, 0, len(p) - 1)][clamp(x, 0, len(p[0]) - 1)]


def smooth(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def field(p, x, y):
    x, y = clamp(x, 0, len(p[0]) - 1), clamp(y, 0, len(p) - 1)
    i, j = int(x), int(y)
    a, b = x - i, y - j
    quad = zip(at(p, i, j), at(p, i + 1, j), at(p, i, j + 1), at(p, i + 1, j + 1))
    return [(q * (1 - a) + r * a) * (1 - b) + (s * (1 - a) + t * a) * b for q, r, s, t in quad]


def total(*terms):
    """Sum of (weight, pixel)."""
    return [sum(w * p[c] for w, p in terms) for c in range(len(terms[0][1]))]


def knees(look, linear):
    th = look["threshold"]
    hdr = linear and th > 1
    t = th if hdr else decode(sat(th))
    k = max(1e-4, t * (0.08 if hdr else 0.5))
    t += k if hdr else 0
    raw = look.get("red_threshold", 0)
    if not raw:
        return t, k, None, None
    if not linear:
        base = decode(sat(raw))
        return t, k, max(base, 1e-6), max(base / 2, 1e-4)
    base = decode(raw) if raw <= 1 else raw
    u = smooth(0.65, 1.25, raw)
    kr = max(base * (0.5 - 0.42 * u), 1e-4)
    return t, k, base + kr * u, kr


def excess(m, t, k, slack):
    return max(clamp(m - t + k, 0, 2 * k) ** 2 / (4 * k + slack), m - t)


def pyramid(p, look, linear):
    t, k, tr, kr = knees(look, linear)
    h, w = len(p), len(p[0])

    def texel(x, y):
        light, red = [0.0] * 3, [0.0] * 3
        for j in range(4):
            c = at(p, 2 * x + j % 2, 2 * y + j // 2)
            m = max(c)
            lift = (1 if linear else 1 + 2 * m * m) / max(m, 1e-5) / 4
            light = [a + v * lift * excess(m, t, k, 0) for a, v in zip(light, c)]
            red = [a + v * lift * (excess(m, tr, kr, 0) if tr else excess(m, t, k, 0)) for a, v in zip(red, c)]
        return light + [red[0] * 0.65 + red[1] * 0.27 + red[2] * 0.08]

    stack = [[[texel(x, y) for x in range((w + 1) // 2)] for y in range((h + 1) // 2)]]
    depth = lambda s: clamp(math.log2(max(2, s)), 1, 6)
    spread = look.get("spread", 0)
    light_depth = depth(look["sigma"])
    red_depth = depth(look["sigma"] * (1 + 3 * spread)) if spread else light_depth
    while len(stack) - 1 < max(light_depth, red_depth) and (len(stack[-1]) > 1 or len(stack[-1][0]) > 1):
        q = stack[-1]
        h, w = len(q), len(q[0])
        dh, dw = (h + 1) // 2, (w + 1) // 2
        row = []
        for j in range(dh):
            y = (j + 0.5) * h / dh - 0.5
            line = []
            for i in range(dw):
                x = (i + 0.5) * w / dw - 0.5
                line.append(total((0.5, field(q, x, y)), *[(0.125, field(q, x + a, y + b)) for a in (-1, 1) for b in (-1, 1)]))
            row.append(line)
        stack.append(row)
    s = look.get("stretch", 0)
    for i in range(len(stack) - 2, -1, -1):
        q, d = stack[i + 1], stack[i]
        h, w, dh, dw = len(q), len(q[0]), len(d), len(d[0])
        kl = sat(light_depth - i) * 0.71
        kr2 = sat(red_depth - i) * (0.94 + 0.035 * spread)
        for j in range(dh):
            y = (j + 0.5) * h / dh - 0.5
            for n in range(dw):
                x = (n + 0.5) * w / dw - 0.5
                v = total(*[(2 / 12, field(q, x + a, y + b)) for a in (-0.5, 0.5) for b in (-0.5, 0.5)],
                          *[(1 / 12, field(q, x + a, y + b)) for a, b in ((-1, 0), (1, 0), (0, -1), (0, 1))])
                if s:
                    reach = 0.65 + 0.25 * s
                    wing = total(*[((5 - u) / 20, field(q, x + e * u * reach, y)) for u in (1, 2, 3, 4) for e in (-1, 1)])
                    v = [a + (b - a) * s / (s + 2) for a, b in zip(v[:3], wing)] + v[3:]
                d[j][n] = [a + (b - a) * (kr2 if c == 3 else kl) for c, (a, b) in enumerate(zip(d[j][n], v))]
    stock = look.get("stock", 0) if linear else 0
    spread = spread if linear else 0
    stain = [1] + [a + (b - a) * stock + (e - a - (b - a) * stock) * spread * 0.55
                   for a, b, e in ((0.095, 0.025, 0.14), (0.035, 0.009, 0.028))]
    if tr:
        stock = 0
    return [[[v[c] * look["bloom"] + stain[c] * look["red"] * (v[3] + (v[0] - v[3]) * 0.7 * stock) for c in range(3)]
             for v in row] for row in stack[0]]


def gaussian(p, sigma):
    r = math.ceil(3 * sigma)
    k = [math.exp(-0.5 * (j / sigma) ** 2) for j in range(-r, r + 1)]
    k = [v / sum(k) for v in k]
    turn = lambda q: [list(row) for row in zip(*q)]
    pass1 = lambda q: [[total(*[(k[j + r], row[clamp(x + j, 0, len(row) - 1)]) for j in range(-r, r + 1)])
                        for x in range(len(row))] for row in q]
    return turn(pass1(turn(pass1(p))))


def gaussians(p, look, linear):
    t, k, tr, kr = knees(look, linear)
    h, w = len(p), len(p[0])

    def texel(x, y):
        if linear:
            taps = [field(p, 4 * x + 0.5 + 2 * (n % 2), 4 * y + 0.5 + 2 * (n // 2)) for n in range(4)]
        else:
            taps = [p[y * 4 + j][x * 4 + i] for j in range(4) for i in range(4) if y * 4 + j < h and x * 4 + i < w]
        out = [0.0] * 4
        for c in taps:
            scale = (0.25 if linear else 0.0625) / max(max(c), 1e-5)
            light = excess(max(c), t, k, 1e-5) * scale
            red = excess(max(c), tr, kr, 1e-5) * scale if tr else 0
            out = [a + v for a, v in zip(out, [c[0] * light, c[1] * light, c[2] * light,
                                              (c[0] * 0.55 + c[1] * 0.35 + c[2] * 0.1) * red])]
        return out

    core = [[texel(x, y) for x in range((w + 3) // 4)] for y in range((h + 3) // 4)]
    sigma = clamp(look["sigma"] / 4, 0.8, 64)
    core = gaussian(core, sigma)
    tail = gaussian(core, min(128, sigma * 1.7320508 * (1 + look.get("spread", 0))))
    out = []
    for a, b in zip(core, tail):
        row = []
        for u, v in zip(a, b):
            red = v[3] if tr else v[0] * 0.55 + v[1] * 0.35 + v[2] * 0.1
            row.append([(u[c] * 0.55 + v[c] * 0.45) * look["bloom"] + (1, 0.26, 0.08)[c] * red * look["red"] for c in range(3)])
        out.append(row)
    return out


def veil(p, fraction, beta, core):
    """The point spread as a chain of binomial halvings with exact cell overlap."""
    row9 = [math.comb(8, k) for k in range(9)]

    def mirror(i, n):
        a = (-1 - i if i < 0 else i) % (2 * n)
        return a if a < n else 2 * n - 1 - a

    def halve(row):
        n = len(row)
        m = (n + 1) // 2
        pick = lambda i: row[mirror(i, n)]
        if n % 2 == 0:
            return [total(*[(math.comb(9, i) / 512, pick(2 * j - 4 + i)) for i in range(10)]) for j in range(m)]
        return [total(*[(row9[i] * k / (256 * n), pick(2 * j - 5 + i + o))
                        for i in range(9) for o, k in enumerate((j, m, m - 1 - j)) if k]) for j in range(m)]

    def double(row, n):
        m = len(row)
        def cell(q):
            if n % 2 == 0 or q % 2 == 0:
                return row[q // 2]
            f = (q // 2 + 1) / m
            return total((1 - f, row[q // 2]), (f, row[q // 2 + 1]))
        cells = [cell(q) for q in range(n)]
        return [total(*[(row9[i] / 256, cells[mirror(j - 4 + i, n)]) for i in range(9)]) for j in range(n)]

    turn = lambda q: [list(r) for r in zip(*q)]
    both = lambda q, f: turn([f(r) for r in turn([f(r) for r in q])])
    alpha = 4 * len(p) / 1080
    chain, mass = [p], []
    while len(chain) <= 9 and max(len(chain[-1]), len(chain[-1][0])) > 1:
        a = alpha ** 2 / (3 * (4 ** len(chain) - 1))
        mass.append(a ** (beta - 1) * math.exp(-a))
        chain.append(both(chain[-1], halve))
    mass = [v * (1 - core) / sum(mass) for v in mass]
    mass[0] += core
    up, tail = chain[-1], mass[-1]
    mix = lambda a, b, k: [[[u + (v - u) * k for u, v in zip(c, d)] for c, d in zip(r, s)] for r, s in zip(a, b)]
    for i in range(len(mass) - 1, -1, -1):
        base = chain[i]
        wide = turn([double(r, len(base)) for r in turn(up)])
        wide = [double(r, len(base[0])) for r in wide]
        if i == 0:
            return mix(base, wide, fraction)
        up = mix(base, wide, tail / (tail + mass[i - 1]))
        tail += mass[i - 1]


KODAK = dict(threshold=2.2, sigma=7, bloom=0.018, red=0.032, red_threshold=2.4, spread=0.28)
NEON = dict(threshold=0.64, sigma=26, bloom=0.72, red=0.07, stretch=3.5)
FILM = dict(threshold=2.2, sigma=12, bloom=0.03, red=0.1, stock=0.12)
DARK = dict(threshold=0.62, sigma=15, bloom=0.12, red=0.04)
SPREAD = dict(DARK, red_threshold=0.8, spread=0.5)
CASES = {
    "kodak-odd": (pyramid, KODAK, True), "kodak-even": (pyramid, KODAK, True), "neon-odd": (pyramid, NEON, False),
    "neon-even": (pyramid, NEON, False), "film-even": (pyramid, FILM, True), "dark-odd": (gaussians, DARK, False),
    "dark-linear-odd": (gaussians, DARK, True), "spread-odd": (gaussians, SPREAD, False),
    "spread-linear-even": (gaussians, SPREAD, True),
}
planes = {}
for line in open(sys.argv[1] + "/out.txt"):
    name, w, h, *words = line.split()
    v = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
    w, h = int(w), int(h)
    assert len(v) == w * h * 3, name
    planes[name] = [[v[(y * w + x) * 3:(y * w + x) * 3 + 3] for x in range(w)] for y in range(h)]


def compare(name, want):
    got = planes.pop(name)
    assert (len(got), len(got[0])) == (len(want), len(want[0])), name
    pairs = [(a, b) for r, s in zip(got, want) for c, d in zip(r, s) for a, b in zip(c, d)]
    peak, worst = max(b for _, b in pairs), max(abs(a - b) for a, b in pairs)
    print("gradebloom %-26s peak %8.4f, off by at most %.1e" % (name, peak, worst))
    assert worst < 1e-9 * max(1, peak), name


odd, even = planes.pop("source-odd"), planes.pop("source-even")
for name, (make, look, linear) in CASES.items():
    source = odd if name.endswith("odd") else even
    if not linear:
        source = [[[sat(v) for v in c] for c in r] for r in source]
    light = make(source, look, linear)
    step = 2 if make is pyramid else 4
    compare(name, light)
    compare("added-" + name, [[[a + b for a, b in zip(c, field(light, (x + 0.5) / step - 0.5, (y + 0.5) / step - 0.5))]
                               for x, c in enumerate(r)] for y, r in enumerate(source)])
compare("veil-odd", veil(odd, 0.3, 1.4, 0.2))
compare("veil-even", veil(even, 1.0, 2.5, 0.0))
assert not planes
