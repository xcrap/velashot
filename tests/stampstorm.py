"""tests/stampstorm.vel's pictures from the kernels in src/shading/stamps/shader_storm.blood.

Every pixel asks every layer and limb, as upstream does.
"""
import math
import struct
import sys

M, exp, floor = 0xFFFFFFFF, math.exp, math.floor
sat = lambda x: max(0.0, min(1.0, x))
clamp = lambda x, a, b: max(a, min(b, x))
fract = lambda x: x - floor(x)
mix = lambda a, b, t: a + (b - a) * t
blend = lambda a, b, t: [mix(p, q, t) for p, q in zip(a, b)]
on = lambda edge, x: 1.0 if x >= edge else 0.0
rgb = lambda *c: [v / 255 for v in c]
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
encode = lambda x: x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
ign = lambda x, y: fract(52.9829189 * fract(0.06711056 * x + 0.00583715 * y))
RED, WET = rgb(220, 31, 58), rgb(244, 104, 118)


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def wang(x):
    x = ((x ^ 61) ^ x >> 16) * 9 & M
    x = (x ^ x >> 4) * 668265261 & M
    return x ^ x >> 15


part = lambda x: (x >> 8) / 2 ** 24
u01 = lambda x: part(wang(x))


def rain(gx, gy, k, rect, p, t, alpha):
    inten = clamp(p[0], 0, 1.5) * alpha
    x, y = (gx + 0.5) / k - rect[0], (gy + 0.5) / k - rect[1]
    ig = ign(floor((gx + 0.5) / k), floor((gy + 0.5) / k))
    ig2 = fract(ig + 0.6180339)
    n = math.hypot(p[1], 1)
    fx, fy = p[1] / n, 1 / n
    along, across = x * fx + y * fy, x * fy - y * fx
    light = [0.0] * 3
    layers = [(7.2, 92, 560, 20, 0.36, clamp(inten * 0.88, 0, 0.82)), (14.5, 148, 920, 34, 0.46, clamp(inten * 0.76, 0, 0.72)),
              (27, 224, 1360, 50, 0.58, clamp((inten - 0.05) * 0.68, 0, 0.62))]
    for i, (cw, rh, vel, length, hw, spawn) in enumerate(layers):
        if spawn <= 0.002:
            continue
        cid = floor(across / cw)
        ch = wang((cid & M) * 73856093 & M ^ (int(p[4] * 131) + 17 + i * 19349663 & M))
        s = along - t * p[2] * vel * (0.82 + 0.36 * part(ch)) + u01(ch ^ 0x9E3779B9) * rh
        rid = floor(s / rh)
        ls = s - rid * rh
        dh = wang(ch ^ (rid & M) * 83492791 & M)
        if part(dh) >= spawn:
            continue
        size = length * (0.76 + 0.54 * u01(dh ^ 0x27D4EB2F))
        d = abs(across - (cid + 0.18 + 0.64 * u01(dh ^ 0x517CC1B7)) * cw)
        if ls > size + 0.8 or d > hw + 0.45:
            continue
        head = step(size - 2.4, size - 0.5, ls) * (1 - step(size - 0.1, size + 0.6, ls))
        cov = sat(ls / max(size, 1)) ** 1.85 * (0.36 + 0.64 * sat(inten))
        if i == 0:
            col, cov = blend([0.285, 0.028, 0.074], RED, on(ig2, p[3] * 1.15)), cov * 0.82 + p[3] * 0.28
        elif i == 1:
            col, cov = blend(RED, WET, head * 0.55), cov * 0.94 + p[3] * 0.32
        else:
            col, cov = blend(RED, WET, head * 0.82), cov * 1.08 + 0.06 + p[3] * 0.35
        lit = max(on(ig + 0.004, cov), (head if i else head * 0.55) * on(0.08, inten))
        col = blend(col, rgb(245, 238, 228), head * on(ig2 + 0.02, p[3] * 1.25))
        a = (1 - step(hw - 0.25, hw + 0.35, d)) * lit * sat((spawn - part(dh)) * 7.5)
        if a > 0.004:
            light = [1 - (1 - l) * (1 - c * a) for l, c in zip(light, col)]
    return light


def zig(t, seed):
    i = floor(t)
    a, b = (u01((n * 1973 + 9277) & M ^ seed) * 2 - 1 for n in (i, i + 1))
    return mix(a, b, t - i)


jag = lambda v, s: 0.5 * zig(v * 5, s ^ 0x13579BDF) + 0.27 * zig(v * 13, s ^ 0x2468ACE1) + 0.15 * zig(v * 31, s ^ 0x9E3779B9) + 0.08 * zig(v * 67, s ^ 0x85EBCA6B)


def segment(p, a, b):
    ax, ay, bx, by = p[0] - a[0], p[1] - a[1], b[0] - a[0], b[1] - a[1]
    h = sat((ax * bx + ay * by) / max(bx * bx + by * by, 1e-5))
    return math.hypot(ax - bx * h, ay - by * h)


def bolt(gx, gy, k, rect, p, t, alpha):
    fl = clamp(p[1], 0, 1.5) * alpha
    x, y, w, h = (gx + 0.5) / k - rect[0], (gy + 0.5) / k - rect[1], rect[2], rect[3]
    ox, age, seed, sp = p[0], p[2], int(p[3] * 977) + 53, p[4]
    ig = ign(floor((gx + 0.5) / k), floor((gy + 0.5) / k))
    v = y / h
    back = fl * exp(-math.hypot(x / w - ox, (v - 0.22) * 0.85) / 0.65)
    light = [a * back * 0.92 + b * 0.55 * on(ig + 0.01, back * back * 0.2) for a, b in zip((0.155, 0.015, 0.04), (0.275, 0.026, 0.07))]
    x0 = ox * w
    if abs(x - x0) > 260 * sp:
        return light
    stem = lambda q: x0 + jag(q, seed) * 54 * sp * (0.08 + 0.92 * step(0, 0.34, sat(q)))

    def fork(q, f, a, sl, amp, s):
        d = max(q - f, 0)
        return a + d * sl + jag(d * 1.45, s) * amp * sat(d * 5.5)

    r = lambda n: u01(seed ^ n)
    end = (0.91 + 0.08 * r(0x11)) * sat(0.45 + age / 0.07)
    side = 1 if seed & 1 else -1
    f0, f1, f2 = 0.14 + 0.07 * r(0x22), 0.3 + 0.09 * r(0x55), 0.52 + 0.09 * r(0x88)
    e1 = min(end, f1 + 0.38 + 0.14 * r(0x66))
    s1 = -side * (155 + 65 * r(0x77)) * sp
    limbs = [(f0, min(end, f0 + 0.3 + 0.12 * r(0x33)), stem(f0), side * (135 + 55 * r(0x44)) * sp, 28 * sp, 0.76, seed ^ 0xA1),
             (f1, e1, stem(f1), s1, 34 * sp, 0.84, seed ^ 0xB2),
             (f2, min(end, f2 + 0.24 + 0.11 * r(0x99)), stem(f2), side * (125 + 50 * r(0xAA)) * sp, 24 * sp, 0.7, seed ^ 0xC3),
             (f1 + 0.13, min(e1 - 0.03, f1 + 0.32), fork(f1 + 0.13, f1, stem(f1), s1, 34 * sp, seed ^ 0xB2), -side * 235 * sp, 16 * sp, 0.56, seed ^ 0xD4)]

    def reach(curve, lo, hi):
        ends = [[(curve(q / h), q) for q in (clamp(y + n * 1.1 + o, lo * h, hi * h) for o in (-0.55, 0.55))] for n in (-1, 0, 1)]
        return min(segment((x, y), a, b) for a, b in ends) * k

    best, cor, weight = 1e6, 0.0, 0.0
    if v <= end + 0.01:
        weight = sat((end - v) / 0.06)
        best = reach(stem, 0, end) - (0.72 + 0.32 * min(fl, 1)) * (0.45 + 0.55 * weight)
        e = max(best, 0) / (k * 0.5)
        cor = weight * (0.85 * exp(-e / 3.4) + 0.5 * exp(-e / 13))
    for f, to, a, sl, amp, bw, s in limbs:
        if v < f - 0.006 or v > to + 0.008 or to <= f + 0.02:
            continue
        tap = sat((to - v) / 0.07) * bw
        d = reach(lambda q: fork(q, f, a, sl, amp, s), f, to) - (0.62 + 0.26 * min(fl, 1)) * tap
        if d < best:
            best, weight = d, max(weight, tap)
        e = max(d, 0) / (k * 0.5)
        cor = max(cor, tap * (0.78 * exp(-e / 2.8) + 0.42 * exp(-e / 10.5)))
    cor *= min(fl, 1.2)
    plasma = on(ig + 0.004, cor * 0.92) * on(0, best)
    fleck = plasma * on(fract(ig + 0.417) + 0.01, cor * cor * 0.85)
    core = (1 - step(-0.42, 0.48, best)) * on(0.02, weight) * on(fract(ig + 0.23), min(fl * 2.4, 1))
    heat, bone = 1 - step(0.36, 0.72, age), rgb(248, 242, 234)
    col = blend(blend(RED, blend(WET, bone, 0.45), fleck), blend(RED, blend(WET, bone, step(0.15, 0.65, heat)), step(0, 0.45, heat)), core)
    return [1 - (1 - l) * (1 - c * max(core, plasma)) for l, c in zip(light, col)]


SHOTS = {"rain": (rain, 1, (11.3, 7.6, 170, 101.5), (1.1, 0.31, 1.2, 0.4, 12), 3.7, 0.9, (0.02, 0.05, 0.3)),
         "drizzle": (rain, 1.5, (0, 0, 100, 66), (0.5, -0.4, 0.7, 0, 3), 0, 1, (0, 0, 0)),
         "bolt": (bolt, 0.5, (5, 3, 340, 210), (0.45, 1.2, 0.2, 4, 1.2), 0, 0.9, (0.02, 0.05, 0.3)),
         "late": (bolt, 2, (0, 0, 90, 55), (0.6, 0.8, 0.55, 3, 0.3), 0, 1, (0.01, 0.01, 0.01))}
seen = set()
for row in open(sys.argv[1] + "/out.txt"):
    name, w, h, n, *words = row.split()
    w, h, n = int(w), int(h), int(n)
    kind, k, rect, params, t, alpha, ground = SHOTS[name]
    got = [struct.unpack("<d", struct.pack("<Q", int(v)))[0] for v in words]
    assert len(got) == w * h * n
    worst, lit = 0, 0
    for y in range(h):
        for x in range(w):
            px, py = (x + 0.5) / k - rect[0], (y + 0.5) / k - rect[1]
            want = list(ground)
            if 0 <= px <= rect[2] and 0 <= py <= rect[3]:
                light = kind(x, y, k, rect, params, t, alpha)
                if max(light) > (0.002 if kind is bolt else 0):
                    lit += 1
                    want = [decode(1 - (1 - encode(d)) * (1 - sat(l))) for d, l in zip(ground, light)]
            at = (y * w + x) * n
            worst = max([worst] + [abs(a - b) for a, b in zip(got[at:at + 3], want)])
            assert n == 3 or got[at + 3] == 1
    seen.add(name)
    print("stampstorm %-7s off by at most %.1e over %d pixels" % (name, worst, lit))
    # The flash goes to sRGB and back by table.
    assert worst < (3e-6 if kind is bolt else 1e-8) and lit > 100, name
assert seen == set(SHOTS)
