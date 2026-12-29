"""Print tests/stamp.vel's pictures from upstream's formulas and compare every channel.

Source: shader_stamp_pass in src/linux/stamps.c and src/linux/stamps_internal.h,
one pixel at a time and without the tables of the Vela version. Single precision
is kept only in the hash, whose low bits decide which cells print.
"""
import math
import struct
import sys

M = 0xFFFFFFFF
one = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
sat = lambda x: max(0.0, min(1.0, x))
clamp = lambda x, a, b: max(a, min(b, x))
mix = lambda a, b, t: a + (b - a) * t
fract = lambda x: x - math.floor(x)
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
encode = lambda x: x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
gauss = lambda d, s: math.exp(-0.5 * (d / max(s, 1e-3)) ** 2)
K = [one(k) for k in (123.34, 456.21, 45.32)]


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def cell(x, y, seen={}):
    if (x, y) not in seen:
        p, q = (one(fract(one(v * k))) for v, k in ((x, K[0]), (y, K[1])))
        v = one(q * one(q + K[2]) + one(p * one(p + K[2])))
        seen[x, y] = fract(one(one(p + v) * one(q + v)))
    return seen[x, y]


def noise(x, y):
    i, j = math.floor(x), math.floor(y)
    u, v = ((3 - 2 * t) * t * t for t in (x - i, y - j))
    return mix(mix(cell(i, j), cell(i + 1, j), u), mix(cell(i, j + 1), cell(i + 1, j + 1), u), v)


def fbm(x, y, n):
    total = 0
    for i in range(n):
        total += 0.5 ** (i + 1) * noise(x, y)
        x, y = (0.8 * x - 0.6 * y) * 2.03 + 11.7, (0.6 * x + 0.8 * y) * 2.03 + 11.7
    return total


ign = lambda x, y: fract(52.9829189 * fract(0.06711056 * x + 0.00583715 * y))


def pcg(v):
    s = (v * 747796405 + 2891336453) & M
    w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737 & M
    return w >> 22 ^ w


tpdf = lambda x, y: ign(x, y) - (pcg((pcg(x) + y) & M) >> 8) / 16777216
expose = lambda c, e: [1 - (1 - sat(a)) * math.exp(-b) for a, b in zip(c, e)]


def caustic(x, y, seed, t):
    x, y = x / 30 + seed * 3.1, y / 14 + seed * 1.7
    a = math.sin(x * 2.1 - t * 1.1 + fbm(x - t * 0.35, y, 4) * 3.6)
    b = math.sin(y * 2.8 + t * 0.85 + fbm(x * 1.2, y * 1.2 + t * 0.25, 4) * 3)
    return sat(0.5 + 0.5 * a * b) ** 1.3


INKS = {0: ((0, 0, 0), (1, 42 / 255, 42 / 255), (1, 0.56, 0.48)),
        1: ((10 / 255,) * 3, (220 / 255, 31 / 255, 58 / 255), (244 / 255, 104 / 255, 118 / 255))}


def bar(px, c, a, rect, frac, e, seed, hatch, muted, k0, k1, wake, ink, time, alpha):
    x, y = px[0] - rect[0], px[1] - rect[1] - rect[3] / 2
    half, edge, t = rect[3] / 2, rect[2] - 1, time * 0.8
    if abs(y) > half or not 0 <= x <= edge:
        return c, a, 0
    end = max(3, clamp(frac, 0.006, 1) * edge)
    paper, dry, wet = INKS[ink]
    cut = ign(px[2] // 2, px[3] // 2)
    if x <= end:
        u = sat(x / max(end, 1))
        lit = sat((0.44 + 0.6 * caustic(x, y, seed, t + e * 1.4) + step(0.68, 1, u) * (0.28 + e * 0.42) + e * 0.36) * alpha)
        ink = [mix(p, q, step(0.55, 1, u) * e * 0.65) for p, q in zip(dry, wet)] if lit >= cut else paper
        return [decode(mix(v, 0.2 * alpha, muted)) for v in ink], 1, 0
    long = wake * edge - end
    if ink and long > 0.5 and x <= end + long:
        wet = (1 - (x - end) / long) ** 1.5 * step(0, 26, long)
        if wet * (0.36 + 0.62 * caustic(x, y, seed, t)) * alpha > cut:
            c, a = [decode(v) for v in dry], 1
    show = hatch * alpha * (1 - muted)
    if show < 0.004:
        return c, a, 0
    col = 0.18 * show if (x + y) % 6 < 1.1 and not k0 <= x <= k1 else 0
    if abs(abs(y) - (half - 0.4)) < 0.55 or x >= edge - 0.8:
        col = 0.22 * show
    return [max(v, decode(col)) for v in c], 1, 0


def edge_of_drop(x, y):
    r1 = 0.376
    r2, h, x, y = r1 * 0.1266, r1 * 1.487, abs(x), y + r1 * 0.3068
    b = (r1 - r2) / h
    a = math.sqrt(1 - b * b)
    k = -b * x + a * y
    return math.hypot(x, y) - r1 if k < 0 else math.hypot(x, y - h) - r2 if k > a * h else a * x + b * y - r1


def drop(px, c, a, rect, solid, heat, t, alpha):
    size = rect[3] / 0.98272
    x, y = (px[0] - rect[0] - rect[2] / 2) / size, (rect[1] + rect[3] / 2 - px[1]) / size
    if abs(x) > 0.5 or abs(y) > 0.5:
        return c, a, 0
    d = edge_of_drop(x, y)
    paper, ink, _ = INKS[1]
    if solid:
        cover = sat(0.5 - d * size * 2 / 1.5) * alpha
    else:
        if d > 0.004:
            return c, a, 0
        cover = 1 - step(-0.004, 0.004, d)
        k = 3.6 + d * 4
        x, y = x * k, y * k
        w = math.sin(x * 2.6 + t * 1.1 + fbm(x + t * 0.25, y + t * 0.25, 5) * 4.2)
        w *= math.sin(y * 3.1 - t * 0.9 + fbm(x * 1.3 - t * 0.2, y * 1.3 - t * 0.2, 5) * 3.8)
        lit = sat(0.38 + 0.68 * sat(0.5 + 0.5 * w) ** 1.4 + step(-0.04, 0, d) * 0.65 + heat) * alpha
        ink = ink if lit >= ign(px[2] // 2, px[3] // 2) else paper
    if cover <= 0:
        return c, a, 0
    return [decode(mix(encode(sat(p)), q, cover)) for p, q in zip(c, ink)], a + (1 - a) * cover, 0


def card_edge(x, y, hx, hy, r):
    r = min(r * 1.2, hx, hy)
    qx, qy = abs(x) - hx + r, abs(y) - hy + r
    return (max(qx, 0) ** 2.6 + max(qy, 0) ** 2.6) ** (1 / 2.6) + min(max(qx, qy), 0) - r


def surface(px, c, a, rect, radius, lift, rim, grain, seed, style, tint, alpha, under):
    hx, hy = rect[2] / 2, rect[3] / 2
    x, y = px[0] - rect[0] - hx, px[1] - rect[1] - hy
    sd = lambda dx, dy: card_edge(x + dx, y + dy, hx, hy, radius)
    if abs(x) > hx + 4 + 52 * lift or y < -hy - 4 - 30 * lift or y > hy + 4 + 52 * lift:
        return c, a, 0
    gx, gy = (sd(0.25, 0) - sd(-0.25, 0)) * 2, (sd(0, 0.25) - sd(0, -0.25)) * 2
    gl = max(math.hypot(gx, gy), 1e-4)
    d = sd(0, 0) / gl
    cover, shade = sat(0.5 - d * 2), 0
    if lift > 0.001:
        blur = lambda d, s: 1 / (1 + math.exp(1.702 * d / max(s, 0.01)))
        amb = 0.3 * blur(sd(0, -1.5 * lift), 3 * lift + 0.5)
        key = 0.42 * blur(card_edge(x, y - 11 * lift, max(hx - 3, 0), max(hy - 3, 0), max(radius - 3, 0)), 13 * lift + 0.5)
        shade = amb + key * (1 - amb)
    if cover <= 0 and shade < 0.003:
        return c, a, 0
    v = step(0, 1, sat(y / max(rect[3], 1) + 0.5))
    fill, body = 1, [1, 1, 1]
    if style == 0:
        fill = mix(0.03, 0.01, v)
    elif style == 1:
        body = [mix(p, q, v) for p, q in zip((0.00857, 0.00913, 0.01096), (0.00335, 0.00335, 0.00402))]
    else:
        # At two pixels a point the fine streaks have no weight.
        streak = noise(x * 0.021 + seed * 7.3, y * 2.3 + seed * 3.1) - 0.5
        body = [mix(p, q, v) * (1 + 0.28 * 0.65 * streak) for p, q in zip((0.007, 0.0075, 0.00972), (0.00368, 0.00402, 0.00518))]
    n = math.hypot(0.14, 1)
    face = (-0.14 * gx - gy) / n / gl
    lit, back, di = sat(face), sat(-face), max(-d, 0)
    bevel = 1 - step(0, 9, di)
    light = rim * (1.25 if style == 0 else 1) * ((1 - step(0.15, 1.15, di)) * (0.03 + 0.25 * lit ** 1.6 + 0.012 * back) + bevel ** 2 * 0.016 * lit)
    C = [(b * t * fill + light) * cover * alpha for b, t in zip(body, tint)]
    A = (cover * fill + shade * (1 - cover)) * alpha
    if under:
        return [p + (1 - a) * q for p, q in zip(c, C)], a + (1 - a) * A, grain
    return [q + (1 - A) * p for p, q in zip(c, C)], A + (1 - A) * a, grain


def beam(px, c, a, rect, head, e, glow, core, needle, seed, tint, t, alpha):
    half, reach, head = rect[3] / 2, max(2 * needle, 48), head * rect[2]
    x, dy = px[0] - rect[0], px[1] - rect[1] - half
    ady, out, dx = abs(dy), max(-x, x - rect[2], 0), x - head
    if ady >= half or out >= reach or dx > max(80 * core, 6.5 * needle):
        return c, a, 0
    tint = [v * glow for v in tint]
    top = max(tint)
    warm = sat((tint[0] - tint[2]) / top)
    white = [mix(mix(1, v / top, 0.3), w, warm) for v, w in zip(tint, (1, 0.85, 0.62))]
    lum, wave = min(top, 1), lambda v: math.sin(2 * math.pi * v[0] + v[1])
    ax = clamp(x, 0, head)
    d, along = math.hypot(x - ax, dy), ax / head
    body = (0.08 + 0.92 * along ** 1.4) * (1 + 0.05 * wave((x / 41 - t, seed * 2.4)) + 0.03 * wave((x / 13 - t * 1.6, seed * 5.1)))
    w = 2.5 * lum ** 0.3 * body * gauss(d, core * (0.95 + 0.45 * along))
    cap = math.exp(-max(dx, 0) / (8 * core))
    sheath = body * (7.5 * math.exp(-d / (core * (1.6 + 1.6 * along))) + cap * (0.82 * math.exp(-d / (5 * core)) + 0.13 * math.exp(-d / (30 * core))))
    hn = needle * (0.55 + 0.45 * e) * (1 + 0.025 * wave((t * 2.2, seed)))
    w += 430 * e * lum ** 2.85 * gauss(dy, 0.272 * hn) * gauss(dx, 0.5 * core)
    v = ady / hn
    flare = 2.7 * (1 - step(0.8, 1.15, v)) * gauss(dx, 3.3 * core * (1 - 0.6 * min(v * v, 1)))
    flare += step(0.7, 0.95, v) * math.exp(-max(ady - 0.85 * hn, 0) / (0.3 * needle)) * gauss(dx, 4 * core)
    flare += 0.07 * math.exp(-ady / (1.6 * needle)) * gauss(dx, 1.5 * core) + 1.4 * gauss(math.hypot(dx, dy), 0.11 * needle)
    flare += 0.2 * gauss(dy, 0.6 * core) * math.exp(-abs(dx) / (0.5 * needle))
    grow = 0.8 + 0.2 * e
    ember = 0.24 * math.exp(-0.5 * ((dx / (0.42 * needle * grow)) ** 2 + (dy / (0.78 * needle * grow)) ** 2))
    ember += 0.36 * math.exp(-0.5 * (((dx + 0.45 * needle) / (0.23 * needle)) ** 2 + (dy / (0.6 * needle * grow)) ** 2))
    k = e * lum * lum
    E = [p * w + q * sheath + (q + warm * top * h) * k * flare + (q + warm * top * m) * k * ember
         for p, q, h, m in zip(white, tint, (0, 0.13, 0.07), (0, 0.21, 0.09))]
    k = alpha * (1 - step(0.72 * half, half, ady)) * (1 - step(0.5 * reach, reach, out))
    E = [v * k for v in E]
    return (expose(c, E), a, 1) if max(E) >= 2e-4 else (c, a, 0)


def hatch(px, c, a, rect, show, pitch, line, fill, lead, k0, k1, ink, alpha):
    x, y, show = px[0] - rect[0], px[1] - rect[1], show * rect[2]
    cover = sat(x * 2 + 0.5) * sat((show - x) * 2 + 0.5) * sat(y * 2 + 0.5) * sat((rect[3] - y) * 2 + 0.5)
    if cover <= 0:
        return c, a, 0
    period = pitch * 1.41421356
    mark = sat((0.5 * line - abs((x + y) % period - 0.5 * period) * 0.70710678) * 2 + 0.5)
    mark *= 1 - step(k0 - 5, k0, x) * (1 - step(k1, k1 + 5, x))
    k = alpha * cover * (1 + lead * math.exp((x - show) / 28)) * max(mark, sat((line - y) * 2 + 0.5) * 1.25, fill)
    E = [v * k for v in ink]
    return (expose(c, E), a, 1) if max(E) >= 2e-4 else (c, a, 0)


RED = (1.0, 0.005, 0.008)
B, D, S = (3.3, 4.2, 54, 11), (4, 3, 26, 34), (14, 10, 41, 25)
CASES = {
    "bar": lambda plate: [(bar, B, 0.45, 0.8, 5, 0.9, 0, 34, 42, 0.7, 1, 1.7, 0.9)],
    "mute": lambda plate: [(bar, B, 0.7, 0.3, 2, 0.6, 0.35, -1, -1, 0, 0, 0.4, 0.8)],
    "drop": lambda plate: [(drop, D, False, 0.2, 2.3, 0.85)],
    "solid": lambda plate: [(drop, D, True, 0, 0, 0.7)],
    "cards": lambda plate: [(surface, S, 9, 0.6, 1.2, 0, 3, 2, (1, 2, 0.5), 0.8, False),
                            (surface, (24, 20, 40, 25), 5, 0, 0.7, 0, 0, 0, (1, 0.8, 0.6), 1, False),
                            (surface, (4, 30, 30, 17), 2, 1, 1, 0, 0, 1, (1, 1, 1), 0.9, plate)],
    "grain": lambda plate: [(surface, S, 9, 0.6, 1.2, 0.7, 3, 1, (4, 4, 4), 1, False)],
    "beam": lambda plate: [(beam, (12, 3, 60, 40), 0.6, 1.4, 0.9, 0.7, 9, 2, RED, 0.37, 0.8)],
    "hatch": lambda plate: [(hatch, (5.2, 4.1, 50, 21), 0.8, 5, 0.9, 0.06, 1.5, 15, 24, (0.6, 0.2, 0.3), 0.9)],
}


def draw(name, w, h, plate):
    out = []
    for y in range(h):
        for x in range(w):
            a = (x + y) % 5 / 4 if plate else 1
            c = [a * (0.02 + 0.5 * x / w), a * (0.05 + 0.3 * y / h), a * 0.1]
            for shader, *rest in CASES[name](plate):
                c, a, grain = shader(((x + 0.5) / 2, (y + 0.5) / 2, x, y), c, a, *rest)
                if grain:
                    code = [encode(sat(v)) * 255 for v in c]
                    c = [decode((v + grain * tpdf(x, y) * sat(min(v, 255 - v))) / 255) for v in code]
            out += c + [a] if plate else c
    return out


seen = set()
for line in open(sys.argv[1] + "/out.txt"):
    name, w, h, n, *words = line.split()
    got = [struct.unpack("<d", struct.pack("<Q", int(v)))[0] for v in words]
    want = draw(name.split("-")[0], int(w), int(h), n == "4")
    assert len(got) == len(want), name
    worst = max(abs(a - b) for a, b in zip(got, want))
    seen.add(name)
    print("stamp %-12s off by at most %.1e" % (name, worst))
    # The dither is taken along the slope of the sRGB curve: an 8-bit code is 0.0039.
    assert worst < (3e-5 if name.split("-")[0] in ("beam", "hatch", "grain") else 1e-9), name
assert seen == {k + t for k in CASES for t in ("", "-plate")}
