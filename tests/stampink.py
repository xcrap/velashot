"""tests/stampink.vel's pictures from upstream's formulas, one pixel at a time.

Sources: src/linux/water.h and INK_TRAIL_MSL in src/shading/stamps/shader_registry.blood.
"""
import math
import struct
import sys

M = 0xFFFFFFFF
sat = lambda x: max(0.0, min(1.0, x))
mix = lambda a, b, t: a + (b - a) * t
fract = lambda x: x - math.floor(x)
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
encode = lambda x: x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def cloth():
    state, out = 0x9E3779B9, []
    ease = lambda t: t ** 3 * (t * (t * 6 - 15) + 10)
    for c in range(4):
        grid = []
        for i in range(64):
            state = state + 0x6D2B79F5 & M
            t = (state ^ state >> 15) * (1 | state) & M
            t ^= t + ((t ^ t >> 7) * (61 | t) & M) & M
            grid.append((t ^ t >> 14) / 2 ** 32)
        at = lambda i, j: grid[(j % 8) * 8 + i % 8]
        out.append([[math.floor(mix(mix(at(x // 16, y // 16), at(x // 16 + 1, y // 16), ease(x / 16 % 1)),
                                    mix(at(x // 16, y // 16 + 1), at(x // 16 + 1, y // 16 + 1), ease(x / 16 % 1)), ease(y / 16 % 1)) * 255 + 0.5) / 255
                     for x in range(128)] for y in range(128)])
    return out


CLOTH = cloth()


def tex(u, v, c):
    x, y = fract(u) * 128 - 0.5, fract(v) * 128 - 0.5
    i, j = math.floor(x), math.floor(y)
    p = lambda a, b: CLOTH[c][b % 128][a % 128]
    return mix(mix(p(i, j), p(i + 1, j), x - i), mix(p(i, j + 1), p(i + 1, j + 1), x - i), y - j)


fbm = lambda u, v: tex(u, v, 0) * 0.5 + tex(u * 2.07 + 0.31, v * 2.07 + 0.67, 1) * 0.3 + tex(u * 4.13 + 0.83, v * 4.13 + 0.19, 2) * 0.2


def water(gx, gy, k, rect, w, ground, beats, t, phase):
    emerge, dropx, dropy, wine, boost, stir, zoom, period = w
    px, py = ((gx + 0.5) / k - rect[0]) / zoom, ((gy + 0.5) / k - rect[1]) / zoom
    view = min(rect[2], rect[3]) / zoom
    turn = fract(t / period) * 2 * math.pi if period else 0

    def drift(vx, vy, angle):
        if not period:
            return t * vx, t * vy
        r = math.hypot(vx, vy) * period / (2 * math.pi)
        return r * math.cos(turn + angle), r * math.sin(turn + angle)

    cx, cy = px / 900, py / 900
    wx, wy = (tex(cx * 2.4, cy * 2.4, 0) - 0.5) * 3.8, (tex(cx * 2.4 + 0.5, cy * 2.4 + 0.5, 1) - 0.5) * 3.8
    ox = oy = raw = 0
    for i, x, y, age, power in beats:
        u = age / 2.5
        dx, dy = px - x, py - y
        dist = math.hypot(dx, dy)
        dx, dy = dx / max(dist, 1), dy / max(dist, 1)
        ax, ay = drift(0, 0.018, 2.5 + i * 0.7)
        warp = (fbm(cx * 0.85 + i * 0.19 + ax, cy * 0.85 + ay) - 0.5) * 92
        off = (dist + warp - (0.015 + 0.66 * (1 - (1 - u) ** 2)) * 900) / ((0.09 + 0.18 * u) * 900)
        m = math.exp(-off * off) * (1 - u) ** 1.35 * step(0, 0.08, u) * power
        ox, oy, raw = ox + (dx * 54 - dy * warp * 0.24) * m, oy + (dy * 54 + dx * warp * 0.24) * m, raw + m
    swell = (1 - math.exp(-raw * 1.15)) * boost
    sx, sy = (px - ox + wx) / 900, (py - oy + wy) / 900
    late = sat((tex(cx * 0.3 + 0.17, cy * 0.3 + 0.53, 3) * 0.75 + tex(cx * 0.7 + 0.6, cy * 0.7 + 0.2, 0) * 0.25 - 0.25) / 0.5)
    come = step(late * 0.6, late * 0.6 + 0.4, emerge)

    def seen(f, x, y, d):
        a, b = drift(*d)
        return f(x + a, y + b)

    fx = seen(fbm, sx * 0.45, sy * 0.45, (0.011, 0, 0)) - 0.5
    fy = seen(fbm, sx * 0.45 + 0.5, sy * 0.45 + 0.9, (0, -0.009, 1.9)) - 0.5
    ux, uy = sx * 0.3, sy * 0.16
    m = seen(lambda u, v: tex(u, v, 0), ux + fx * 0.16, uy + fy * 0.16, (0.0009, -0.0013, 0.7)) * 0.66
    m += seen(lambda u, v: tex(u, v, 1), ux * 2.07 + fx * 0.22 + 0.31, uy * 2.07 + fy * 0.22 + 0.67, (0, -0.0021, 3.1)) * 0.26
    m += tex(ux * 4.13 + fx * 0.2 + 0.83, uy * 4.13 + fy * 0.2 + 0.19, 2) * 0.08
    m += 0.17 * math.exp(-((px - dropx - 150) / 520) ** 2 - ((py - dropy - 190) / 430) ** 2)
    body = 0.8 + 0.2 * seen(fbm, sx * 1.1 + fx * 0.4, sy * 1.1 + fy * 0.4, (0, 0.004, 4.4))
    silt = 0.035 + 0.085 * step(0.35, 0.8, seen(fbm, sx * 0.35 + fx * 0.6, sy * 0.35 + fy * 0.6, (-0.003, 0.002, 5.2)))
    dens = (step(0.45, 0.75, m) * body + silt) * come ** 0.7
    near = math.exp(-((px - dropx) ** 2 + (py - dropy) ** 2) / (0.11 * 900 * 900))
    dens = sat(dens * (0.62 + 0.58 * near + 0.34 * sat(math.hypot(ox, oy) * 0.5 / (0.025 * view)) + 0.2 * stir * near + 0.68 * swell))
    g = fract(52.9829189 * fract(0.06711056 * (gx + 0.5 + phase * 5.588238) + 0.00583715 * (gy + 0.5 + phase * 5.588238)))
    out = []
    for b, tint, warm in zip(map(encode, ground), (28, 7, 11), (28, 4, 8)):
        v = mix(b, b + (tint / 255 - b) * wine, dens) + warm / 255 * swell * step(0.05, 0.48, dens)
        out.append(decode(sat(v + (g - 0.5) / 255 * step(0, 0.04, dens))))
    return out


def trail(gx, gy, k, rect, p, width, cool, ink, seed, t, alpha, was):
    x, y = (gx + 0.5) / k - rect[0], (gy + 0.5) / k - rect[1]
    if not (0 <= x <= rect[2] and 0 <= y <= rect[3]):
        return was
    best = min((math.hypot(x - (mix(mix(p[0], p[2], u), mix(p[2], p[4], u), u)), y - mix(mix(p[1], p[3], u), mix(p[3], p[5], u), u)), u)
               for u in [i / 24 for i in range(25)])
    if best[0] > width / 2:
        return was
    h = fract(math.sin((math.floor((x + t * 2) / 3) + seed) * 127.1 + (math.floor((y + t * 1.3) / 3) + seed) * 311.7) * 43758.5453)
    a = alpha * (1 - step(width * 0.175, width / 2, best[0])) * (0.55 + 0.45 * h) * (0.35 + 0.65 * (1 - best[1]) ** cool)
    return [decode(mix(encode(c), i / 255, a)) for c, i in zip(was, ink)] if a > 0.004 else was


BEATS = [(0, 480, 270, 0.45, 1), (4, 200, 400, 1.2, 0.85)]
seen = set()
for line in open(sys.argv[1] + "/out.txt"):
    name, w, h, n, *words = line.split()
    w, h, want = int(w), int(h), []
    for y in range(h):
        for x in range(w):
            if name == "wide":
                got = water(x, y, 0.1, (0, 0, 960, 540), (0.7, 400, 200, 1.4, 1.2, 0.25, 1, 0), [decode(10 / 255)] * 3, BEATS, 12.5, 0)
                want += [mix(a, b, 0.9) for a, b in zip((0.1, 0.2, 0.3), got)]
            elif name == "tight":
                a = (x + y * 2) % 5 / 4
                got = water(x, y, 2, (-400.3, -200.2, 1000, 600), (1, 300, 150, 1, 1, 0, 1.5, 5), (0.01, 0.02, 0.05), BEATS, 1.3, 3)
                want += [a * f + (1 - a) * b for f, b in zip((1, 0.8, 0.6), got)] + [1]
            else:
                want += trail(x, y, 2, (2, 1, 36, 28), (2, 20, 16, 2, 40, 26), 9, 1.5, (220, 31, 58), 7, 0.8, 0.9, [0.05, 0.1, 0.2])
    got = [struct.unpack("<d", struct.pack("<Q", int(v)))[0] for v in words]
    assert len(got) == len(want), name
    worst = max(abs(a - b) for a, b in zip(got, want))
    seen.add(name)
    print("stampink %-6s off by at most %.1e" % (name, worst))
    # `color` joins the two parts of the sRGB curve at another digit.
    assert worst < 1e-8, name
assert seen == {"wide", "tight", "trail"}
