"""Work out the effects of tests/effect.vel again from the text of Bloodshot's reference
kernels (src/linux/layer.c, layer_blur.h and fx_*.h), one pixel at a time: no tables, no
skipped rows and no shared rows."""
import math
import os
import struct
import sys

M32 = 0xFFFFFFFF
HX, HY, HZ = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D
CLEAR = [0.0] * 4
Y709 = (0.2126, 0.7152, 0.0722)


def unit(x):
    return min(1.0, max(0.0, x))


def hold(x, low, high):
    return max(low, min(high, x))


def smooth(d, width):
    if not width:
        return float(d > 0)
    x = unit(d / width)
    return x * x * (3 - 2 * x)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class Plane:
    def __init__(self, words):
        d = struct.unpack(f"<{len(words)}d", struct.pack(f"<{len(words)}Q", *words))
        self.w, self.h, self.lanes = words[0], words[1], 4 if words[4] == 4 else 3
        self.wide, self.tall = d[2], d[3]
        n = self.lanes
        self.v = [list(d[8 + i * n:8 + i * n + n]) + [1.0] * (4 - n) for i in range(self.w * self.h)]

    def at(self, x, y):
        return self.v[y * self.w + x] if 0 <= x < self.w and 0 <= y < self.h else CLEAR

    def held(self, x, y):
        return self.v[hold(y, 0, self.h - 1) * self.w + hold(x, 0, self.w - 1)]

    def bilinear(self, x, y):
        if not (-1 < x < self.w and -1 < y < self.h):
            return CLEAR
        i, j = math.floor(x), math.floor(y)
        a, b = x - i, y - j
        parts = (self.at(i, j), self.at(i + 1, j), self.at(i, j + 1), self.at(i + 1, j + 1))
        k = ((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b)
        return [sum(w * c[l] for w, c in zip(k, parts)) for l in range(4)]


def each(s, f):
    return [f(s.v[y * s.w + x], x, y) for y in range(s.h) for x in range(s.w)]


# ---- keys and color ------------------------------------------------------

def chromaticity(c, alpha):
    d = max(1e-12, sum(c), alpha / 255)
    return [(c[0] - c[1]) / d, (c[1] - c[2]) / d, (c[2] - c[0]) / d]


def key(s, p):
    chroma = p[0] == 3

    def one(c, x, y):
        a = c[3]
        c = [min(a, max(0, v)) for v in c[:3]]
        if chroma:
            screen = chromaticity(p[1:4], 1)
            d = [u - v for u, v in zip(chromaticity(c, a), screen)]
            keep = 1 - p[7] * (1 - smooth(unit(math.sqrt(dot(d, d) / 6)) - p[4], p[5]))
            axis = [screen[0] - screen[2], screen[1] - screen[0], screen[2] - screen[1]]
            size = max(1e-6, math.sqrt(dot(axis, axis)))
            axis = [v / size for v in axis]
            side = [(axis[1] - axis[2]) / 3, (axis[2] - axis[0]) / 3, (axis[0] - axis[1]) / 3]
            excess = dot(c, axis) - abs(dot(c, side))
            if excess > 0 and p[6]:
                clean = [v - excess * (k - dot(axis, Y709)) for v, k in zip(c, axis)]
                l, fit = dot(c, Y709), 1
                for v in clean:
                    if v < 0:
                        fit = min(fit, l / (l - v))
                    if v > a:
                        fit = min(fit, (a - l) / (v - l))
                c = [v + (l + (k - l) * fit - v) * p[6] * p[7] for v, k in zip(c, clean)]
            show = p[8]
        else:
            l = unit(dot(c, Y709) / max(a, 1e-12))
            keep = 1 - p[4] * (1 - smooth(abs(l - p[1]) - p[2], p[3]))
            show = p[5]
        c = [v * keep for v in c] + [a * keep]
        return [c[3]] * 3 + [1.0] if show else c

    return each(s, one)


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def power(x, e):
    return math.copysign(abs(x) ** e, x)


def grade(s, p, mix):
    a, b, d = (.448977469, .521954013, .029068517), (.053526386, .92418549, .022288124), (.019618184, .080424489, .899957327)
    white = p[1:4]

    def one(c, x, y):
        if not c[3]:
            return CLEAR
        v = [hold(k / c[3], -65504, 65504) for k in c[:3]]
        if white[0] == white[1] == white[2]:
            v = [k * white[0] for k in v]
        else:
            parts = [(cross(b, d), dot(v, a) * dot(white, a)), (cross(d, a), dot(v, b) * dot(white, b)), (cross(a, b), dot(v, d) * dot(white, d))]
            v = [sum(m[i] * k for m, k in parts) / dot(a, cross(b, d)) for i in range(3)]
        v = [power(k * (p[10 + i] - p[4 + i]) + p[4 + i], 1 / p[7 + i]) for i, k in enumerate(v)]
        v = [k * p[13] + (1 - p[13]) * p[14] for k in v]
        if p[15] != 1:
            q = [power(dot(v, m), 1 / 3) for m in ((.41222147, .53633254, .05144599), (.2119035, .68069955, .10739696), (.08830246, .28171884, .6299787))]
            l = dot(q, (.21045426, .79361779, -.00407205))
            q = [(l + (k - l) * p[15]) ** 3 for k in q]
            v = [dot(q, m) for m in ((4.07674166, -3.30771159, .23096993), (-1.268438, 2.6097574, -.3413194), (-.00419609, -.70341861, 1.7076147))]
        return [k * (1 - mix) + mix * hold(n, -65504, 65504) * c[3] for k, n in zip(c, v)] + [c[3]]

    return each(s, one)


def secondary(s, p, mix):
    center, turn, gain = math.remainder(p[1], 360), math.remainder(p[10], 360) / 60, 2 ** p[12]
    if not (p[14] or turn or p[11] != 1 or p[12]):
        return s.v

    def fall(d, width, least):
        return 1 - smooth(d, width) if width else float(d <= least)

    def one(c, x, y):
        if c[3] <= 0:
            return CLEAR
        base, l = min(0, *c[:3]), dot(c, Y709)
        v = [math.sqrt(k - base) for k in c[:3]]
        hi, lo = max(v), min(v)
        span, mask, h, sat = hi - lo, 0, 0, 0
        if span > hi * 1e-6 and l > 0:
            sat = unit(span / (hi + lo))
            h = (v[1] - v[2]) / span if hi == v[0] else 2 + (v[2] - v[0]) / span if hi == v[1] else 4 + (v[0] - v[1]) / span
            d = abs(math.remainder(60 * h - center, 360))
            mask = fall(d - p[2], p[3], 1e-4) * fall(p[4] - sat, min(p[4], p[6]), 1e-6) * fall(sat - p[5], p[6], 1e-6)
            ev = math.log2(max(1e-20, l / (.18 * c[3])))
            if p[7] > -24:
                mask *= fall(p[7] - ev, p[9], 1e-5)
            if p[8] < 24:
                mask *= fall(ev - p[8], p[9], 1e-5)
        if p[13]:
            mask = 1 - mask
        if p[14]:
            return [mask * c[3]] * 3 + [c[3]]
        wet = c[:3]
        if sat > 0 and (turn or p[11] != 1):
            v = []
            for shift in (0, 2 / 3, 1 / 3):
                t = (h + turn) / 6 + shift
                t -= math.floor(t)
                v.append((1 + unit(sat * p[11]) * (2 * unit(abs(6 * t - 3) - 1) - 1)) ** 2)
            wet = [base + k * (l - base) / dot(v, Y709) for k in v]
        m = mask * mix
        return [k * (1 - m) + m * hold(n * gain, -65504 * c[3], 65504 * c[3]) for k, n in zip(c, wet)] + [c[3]]

    return each(s, one)


def encode(x):
    a = abs(x)
    return math.copysign(12.92 * a if a <= .00313066844 else 1.055 * a ** (1 / 2.4) - .055, x)


def decode(x):
    a = abs(x)
    return math.copysign(a / 12.92 if a <= .040448236 else ((a + .055) / 1.055) ** 2.4, x)


def lookup(s, p, words, cube):
    n = words[0]

    def one(c, x, y):
        if c[3] <= 0:
            return CLEAR
        v = [hold(k / c[3], -65504, 65504) for k in c[:3]]
        if p[3]:
            v = [encode(k) for k in v]
        at, f = 0, []
        for k in range(3):
            t = unit((v[k] - cube[3 + k]) / (cube[6 + k] - cube[3 + k])) * (n - 1)
            cell = min(int(t), n - 2)
            at += cell * n ** k
            f.append(t - cell)
        color = lambda i: cube[16 + 3 * i:19 + 3 * i]
        to = [k * (1 - max(f)) for k in color(at)]
        order = sorted(range(3), key=lambda k: -f[k])
        for i, k in enumerate(order):
            at += n ** k
            share = f[k] - (f[order[i + 1]] if i < 2 else 0)
            to = [u + share * t for u, t in zip(to, color(at))]
        v = [u * (1 - p[2]) + t * p[2] for u, t in zip(v, to)]
        if p[3]:
            v = [decode(k) for k in v]
        return [hold(k, -65504, 65504) * c[3] for k in v] + [c[3]]

    return each(s, one)


# ---- noise and grain -----------------------------------------------------

def pcg(n):
    v = (n * 747796405 + 2891336453) & M32
    u = ((v ^ (v >> ((v >> 28) + 4))) * 277803737) & M32
    return (u >> 22) ^ u


def fbm(p, seed, count):
    total = weight = 0
    for o in range(count):
        q = [k * 2 ** o for k in p]
        cell = [math.floor(k) for k in q]
        t = [(k - c) ** 3 * ((k - c) * ((k - c) * 6 - 15) + 10) for k, c in zip(q, cell)]
        v = 0
        for corner in range(8):
            bits = (corner & 1, corner >> 1 & 1, corner >> 2)
            h = sum((c + b) * k for c, b, k in zip(cell, bits, (HX, HY, HZ))) & M32
            knot = (pcg(seed ^ h) >> 8) / 2 ** 23 - 1
            v += knot * math.prod(k if b else 1 - k for k, b in zip(t, bits))
        total += v / 2 ** o
        weight += 1 / 2 ** o
    return total / weight


def turbulence(s, p):
    seed, count = int(p[4]) | int(p[5]) << 16, int(p[6])

    def one(c, x, y):
        pos = ((x + .5) / p[1], (y + .5) / p[2], p[3])
        if p[0] == 6:
            grey = unit(.5 + .5 * fbm(pos, seed, count))
            return [k * (1 - p[7]) + grey * p[7] * c[3] for k in c[:3]] + [c[3]]
        px = x + (p[7] * fbm(pos, seed, count) if p[7] else 0)
        py = y + (p[8] * fbm(pos, seed ^ 0x68BC21EB, count) if p[8] else 0)
        if not p[9]:
            px, py = hold(px, 0, s.w - 1), hold(py, 0, s.h - 1)
        return s.bilinear(px, py)

    return each(s, one)


def emulsion(x, y, seed):
    def grains(h):
        a, b = pcg(seed ^ h & M32), pcg(seed ^ 0x6C8E9CF5 ^ h & M32)
        return [((a >> 10 * k & 1023) - (b >> 10 * k & 1023)) * .00239208097 for k in range(3)]

    i, j = math.floor(x), math.floor(y)
    h = i * HX + j * HY
    x, y = x - i, y - j
    corners = [((1 - x) * (1 - y), grains(h)), (x * (1 - y), grains(h + HX)), ((1 - x) * y, grains(h + HY)), (x * y, grains(h + HY + HX))]
    size = math.sqrt((1 - 2 * x * (1 - x)) * (1 - 2 * y * (1 - y)))
    return [sum(k * g[l] for k, g in corners) / size for l in range(3)]


def grain(s, p):
    seed = (int(p[9]) | int(p[10]) << 16) ^ (int(p[11]) | int(p[12]) << 16)

    def one(c, x, y):
        if c[3] <= 0:
            return CLEAR
        v = [k / c[3] for k in c[:3]]
        if min(v) < 0 or max(v) > 1 or max(min(k, 1 - k) for k in v) <= 0:
            return c
        i, j = (x + .5) / p[4], (y + .5) / p[4]
        n = [math.sqrt(1 - p[5]) * k for k in emulsion(.92387953 * i - .38268343 * j, .92387953 * j + .38268343 * i, seed)]
        if p[5]:
            wide = emulsion((.79335334 * i + .60876143 * j) / 2.4, (.79335334 * j - .60876143 * i) / 2.4, seed ^ 0xB5297A4D)
            n = [k + math.sqrt(p[5]) * m for k, m in zip(n, wide)]
        l = max(v)
        t = l / (l + .18)
        w = math.sqrt(l / .18) * (1 - p[8] + p[8] * 4 * t * (1 - t))
        w *= (1 - p[6] * (1 - smooth(l, .18))) * (1 - p[7] * smooth(l - .18, .82))
        dye = (n[1], -(.2126 * n[1] + .0722 * n[2]) / .7152, n[2])
        out = []
        for k, d in zip(v, dye):
            room = min(k, 1 - k)
            out.append((k + hold((p[2] * n[0] + p[3] * d) * p[1] * w, -room, room)) * c[3])
        return out + [c[3]]

    return each(s, one)


# ---- windows -------------------------------------------------------------

def box_distance(x, y, w, h, r):
    x, y = abs(x) - w + r, abs(y) - h + r
    return math.hypot(max(0, x), max(0, y)) + min(0, max(x, y)) - r


def ellipse_distance(x, y, a, b):
    """The nearest point of the outline, by a dense search and then a golden one."""
    x, y = abs(x), abs(y)
    f = lambda t: math.hypot(x - a * math.cos(t), y - b * math.sin(t))
    k = min(range(65), key=lambda i: f(i * math.pi / 128))
    low, high = max(0, k - 1) * math.pi / 128, min(64, k + 1) * math.pi / 128
    for _ in range(60):
        u, v = low + (high - low) * .382, low + (high - low) * .618
        if f(u) < f(v):
            high = v
        else:
            low = u
    return math.copysign(f((low + high) / 2), (x / a) ** 2 + (y / b) ** 2 - 1)


def mask(s, p):
    turn = math.radians(p[6])
    inner, outer = max(.5, p[9]), max(.5, p[10])

    def one(c, x, y):
        cut = 0
        if p[4] and p[5]:
            i, j = x + .5 - p[2], y + .5 - p[3]
            u, v = i * math.cos(turn) + j * math.sin(turn), j * math.cos(turn) - i * math.sin(turn)
            d = (box_distance(u, v, p[4], p[5], p[7]) if p[1] else ellipse_distance(u, v, p[4], p[5])) - p[8]
            w = inner if d < 0 else outer
            cut = smooth(w - d, 2 * w)
        k = p[12] * (1 - cut if p[11] else cut)
        return [v * k for v in c]

    return each(s, one)


def cover_box(x, y, w, h, r):
    """The area of a pixel inside a rounded box, by slices."""
    x0, x1, y0, y1 = max(-w, x - .5), min(w, x + .5), max(-h, y - .5), min(h, y + .5)
    if x1 <= x0 or y1 <= y0:
        return 0
    if not r or abs(x) + .5 <= w - r or abs(y) + .5 <= h - r:
        return (x1 - x0) * (y1 - y0)
    n, total = 400, 0
    for i in range(n):
        at = y0 + (i + .5) * (y1 - y0) / n
        up = max(0, abs(at) - h + r)
        reach = w - r + math.sqrt(max(0, r * r - up * up))
        total += max(0, min(x1, reach) - max(x0, -reach))
    return total * (y1 - y0) / n


def frame(s, p):
    if p[3] <= 0:
        return [CLEAR] * len(s.v)
    w, h = p[3] / 2, p[4] / 2

    def one(c, x, y):
        i, j = x + .5 - p[1] - w, y + .5 - p[2] - h
        area, ink = cover_box(i, j, w, h, p[5]), 0
        if area and p[6] and p[10]:
            ink = max(0, area - cover_box(i, j, w - p[6], h - p[6], max(0, p[5] - p[6]))) * p[10]
        c = [v * (area - ink) + k * ink for v, k in zip(c, p[7:10] + [1])]
        if p[11] and c[3] < 1:
            i, j = i - p[12], j - p[13]
            span = max(1, p[14])
            k = smooth(span - box_distance(i, j, w, h, p[5]), 2 * span)
            if p[14] < 1:
                k = p[14] * k + (1 - p[14]) * cover_box(i, j, w, h, p[5])
            c[3] += (1 - c[3]) * p[11] * k
        return c

    return each(s, one)


# ---- neighborhoods -------------------------------------------------------

def streak(s, p):
    """The mean along the line: Simpson's rule between crossings of pixel centers, which
    is exact for a product of two straight pieces."""
    turn = math.radians(p[2])
    dx, dy = math.cos(turn), math.sin(turn)
    begin, end = -.5 * p[1] * (1 + p[3]), .5 * p[1] * (1 - p[3])
    cuts = [begin, end]
    for k in (dx, dy):
        if abs(k) > 1e-12:
            cuts += [i / k for i in range(-170, 171) if begin < i / k < end]
    cuts.sort()
    taps = {}
    for a, b in zip(cuts, cuts[1:]):
        m = (a + b) / 2
        i, j = math.floor(dx * m), math.floor(dy * m)
        for t, k in ((a, 1), (m, 4), (b, 1)):
            f, g = dx * t - i, dy * t - j
            for u, v, q in ((0, 0, (1 - f) * (1 - g)), (1, 0, f * (1 - g)), (0, 1, (1 - f) * g), (1, 1, f * g)):
                taps[i + u, j + v] = taps.get((i + u, j + v), 0) + q * k / 6 * (b - a) / p[1]
    look = s.at if p[4] else s.held
    return each(s, lambda c, x, y: [sum(k * look(x + i, y + j)[l] for (i, j), k in taps.items()) for l in range(4)])


def cover(c, alpha, donor):
    if c[3] == alpha:
        return c
    if alpha <= 0:
        return CLEAR
    if alpha < c[3]:
        return [v * alpha / c[3] for v in c[:3]] + [alpha]
    k = (alpha - c[3]) / max(donor[3], 1e-20)
    return [v + d * k for v, d in zip(c[:3], donor)] + [alpha]


def around(reach):
    n = math.ceil(reach)
    taps = [(i * i + j * j, j, i) for j in range(-n, n + 1) for i in range(-n, n + 1) if 0 < i * i + j * j <= n * n]
    return sorted(taps)


def choke(s, amount):
    r, sign = abs(amount), 1 if amount < 0 else -1
    base = math.floor(r)
    taps = around(r)

    def one(c, x, y):
        a = b = c
        for d, j, i in taps:
            v = s.held(x + i, y + j)
            if sign * v[3] > sign * b[3]:
                b = v
                if d <= base * base:
                    a = v
        return [u * (1 - r + base) + v * (r - base) for u, v in zip(cover(c, a[3], a), cover(c, b[3], b))]

    return each(s, one)


def feather(s, amount, protect):
    sigma = .5 * max(1, amount)
    tail = math.exp(-4.5)
    taps = [(i, j, max(0, math.exp(-.5 * d / sigma ** 2) - tail) / (1 - tail)) for d, j, i in around(3 * sigma)]

    def one(c, x, y):
        delta, mass, donor = 0, 1, CLEAR
        for i, j, k in taps:
            v = s.held(x + i, y + j)
            gap = v[3] - c[3]
            k *= (1 - protect * gap * gap) ** 2
            mass += k
            delta += gap * k
            if gap > 0:
                donor = [a + b * k for a, b in zip(donor, v)]
        return cover(c, unit(c[3] + unit(amount) * delta / mass), donor)

    return each(s, one)


def cleanup(s, p):
    if p[1]:
        s.v = choke(s, p[1])
    if p[2]:
        s.v = feather(s, p[2], p[3])
    return s.v


def shadow(s, p):
    pad = math.ceil(1.5 * p[1]) + math.ceil(p[2]) + 1
    big = Plane.__new__(Plane)
    big.w, big.h = s.w + 2 * pad, s.h + 2 * pad
    big.v = [[0, 0, 0, s.at(x - pad, y - pad)[3]] for y in range(big.h) for x in range(big.w)]
    if p[2]:
        big.v = choke(big, -p[2])
    sigma = p[1] / 2
    if sigma:
        n = math.ceil(3 * sigma)
        k = [math.exp(-.5 * (i / sigma) ** 2) for i in range(-n, n + 1)]
        k = [v / sum(k) for v in k]
        for step in (1, big.w):
            old = [c[3] for c in big.v]
            for y in range(big.h):
                for x in range(big.w):
                    at, m = y * big.w + x, x if step == 1 else y
                    top = big.w if step == 1 else big.h
                    v = sum(k[i + n] * old[at + i * step] for i in range(max(-n, -m), min(n, top - 1 - m) + 1))
                    big.v[at] = [0, 0, 0, v]

    def one(c, x, y):
        c = CLEAR if p[9] else c
        a = big.bilinear(pad + x - p[3], pad + y - p[4])[3] * p[8]
        return [v + k * a * (1 - c[3]) for v, k in zip(c, p[5:8] + [1])]

    return each(s, one)


def glow(s, p, mix):
    def bright(c):
        d, k = min(c[3], max(c[:3])) - c[3] * p[1], c[3] * p[2]
        t = hold(d + k, 0, 2 * k)
        return max(d, t * t / max(4 * k, 1e-20))

    octaves = .5 * math.log2(1 + p[7] ** 2 / 4)
    tint = [v * p[6] for v in p[3:6] + [max(p[3:6])]]
    pad = [min(n // 24, 3) for n in (s.w, s.h)]
    levels, weights = [(s.w, s.h, [bright(c) for c in s.v])], []
    x = y = row = 0
    size = (s.w, s.h)
    while len(weights) < 8 and len(weights) < octaves:
        size = [(n + 1) // 2 for n in size]
        cols, lines = size[0] + 2 * pad[0], size[1] + 2 * pad[1]
        if x + cols > s.w:
            x, y, row = 0, y + row, 0
        if y + lines > s.h:
            break
        w, h, fine = levels[-1]
        k = 1 if weights else 2
        out = []
        for j in range(lines):
            for i in range(cols):
                total = 0
                for m, a in enumerate((1, 6, 15, 20, 15, 6, 1)):
                    r = 2 * j - k * pad[1] + m - 3
                    if 0 <= r < h:
                        for n, b in enumerate((1, 6, 15, 20, 15, 6, 1)):
                            q = 2 * i - k * pad[0] + n - 3
                            if 0 <= q < w:
                                total += a * b * fine[r * w + q]
                out.append(total / 4096)
        levels.append((cols, lines, out))
        weights.append(2 ** ((1 - 2 * p[8]) * len(weights)) * min(1, octaves - len(weights)))
        x, row = x + cols, max(row, lines)
        if size == [1, 1]:
            break

    def expand(level, x, y):
        w, h, v = level
        total = 0
        for j, a in enumerate(((6, 20, 6, 0), (1, 15, 15, 1))[y & 1]):
            for i, b in enumerate(((6, 20, 6, 0), (1, 15, 15, 1))[x & 1]):
                q, r = x // 2 - 1 + i, y // 2 - 1 + j
                if 0 <= q < w and 0 <= r < h:
                    total += a * b * v[r * w + q]
        return total / 1024

    total = weights[-1]
    light = levels[-1]
    for n in range(len(weights) - 1, 0, -1):
        w, h, v = levels[n]
        total += weights[n - 1]
        k = (total - weights[n - 1]) / total
        light = (w, h, [v[y * w + x] * (1 - k) + k * expand(light, x + pad[0], y + pad[1]) for y in range(h) for x in range(w)])

    def one(c, x, y):
        v = expand(light, x + 2 * pad[0], y + 2 * pad[1]) * min(p[9], 16) * min(1, octaves)
        k = (v / (1 + v)) ** p[10] if v > 0 else 0
        held = [hold(u, 0, c[3]) for u in c[:3]] + [c[3]]
        return [u * (1 - mix) + mix * (m + (1 - m) * t * k) for u, m, t in zip(c, held, tint)]

    return each(s, one)


def project(s, p):
    x0, y0, x1, y1 = max(0, p[10]), max(0, p[11]), min(s.w, p[12]), min(s.h, p[13])
    u, v, w = ([p[k], p[k + 3], p[k + 6]] for k in (1, 2, 3))
    edges = [[a - x0 * b for a, b in zip(u, w)], [a - y0 * b for a, b in zip(v, w)],
             [x1 * b - a for a, b in zip(u, w)], [y1 * b - a for a, b in zip(v, w)]]
    if p[14]:
        edges.append([-w[0], -w[1], p[14] - w[2]])
    for e in edges:
        n = math.hypot(e[0], e[1])
        e[:] = [k / n for k in e] if n else [0, 0, 1 if e[2] >= 0 else -1]

    def one(c, x, y):
        q = (x + .5, y + .5, 1)
        z = dot(w, q)
        if not (z > 0 and x1 > x0 and y1 > y0):
            return CLEAR
        k = math.prod(unit(dot(e, q) + .5) for e in edges)
        i, j = dot(u, q) / z, dot(v, q) / z
        a = [(u[m] - w[m] * i) / z for m in (0, 1)]
        b = [(v[m] - w[m] * j) / z for m in (0, 1)]
        four = max(a[0] ** 2 + b[0] ** 2, a[1] ** 2 + b[1] ** 2) > 4
        out = CLEAR
        for g, h in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)) if four else ((0, 0),):
            sx = max(min(x0 + .5, (x0 + x1) / 2), min(x1 - .5, i + a[0] * g + a[1] * h))
            sy = max(min(y0 + .5, (y0 + y1) / 2), min(y1 - .5, j + b[0] * g + b[1] * h))
            out = [m + n * k / (4 if four else 1) for m, n in zip(out, s.bilinear(sx - .5, sy - .5))]
        return out

    return each(s, one)


def wrap(s, p, back, m):
    radius, edge = p[2], p[3]
    strength = p[1] * unit(radius) if edge else 0
    if not strength and not p[6]:
        return s.v
    slope, reach = 2 ** (-2 * p[4]), math.ceil(max(radius, edge))

    def kernel(r):
        k = [max(0, 1 - (abs(i) / (1 + r)) ** 2) ** 2 for i in range(-reach, reach + 1)]
        return [v / sum(k) for v in k]

    wide, near = kernel(radius), kernel(edge)
    pt = s.wide / s.w
    px = back.w / back.wide
    donor, alpha = [], []
    for c, (x, y) in zip(s.v, ((x, y) for y in range(s.h) for x in range(s.w))):
        a = unit(c[3])
        i, j = (x + .5) * pt, (y + .5) * pt
        d = back.bilinear((m[0] * i + m[2] * j + m[4]) * px - .5, (m[1] * i + m[3] * j + m[5]) * px - .5) if a < 1 else CLEAR
        donor.append([(1 - a) * v for v in d] + [1 - a])
        alpha.append([a])

    def blur(v, k):
        for step in (1, s.w):
            out = []
            for y in range(s.h):
                for x in range(s.w):
                    total = [0] * len(v[0])
                    for i, q in zip(range(-reach, reach + 1), k):
                        at = y * s.w + hold(x + i, 0, s.w - 1) if step == 1 else hold(y + i, 0, s.h - 1) * s.w + x
                        total = [a + q * b for a, b in zip(total, v[at])]
                    out.append(total)
            v = out
        return v

    light, near = blur(donor, wide), blur(alpha, near)

    def one(c, x, y):
        if c[3] <= 0:
            return c
        v = light[y * s.w + x]
        e = unit(2 * (c[3] - near[y * s.w + x][0]))
        e = e if e >= 4e-6 else 0
        gain = strength * e / (e + (1 - e) * slope) / max(1 / 32, v[4], v[3])
        if p[6]:
            return [c[3] * gain * v[3]] * 3 + [c[3]]
        delta = [c[3] * v[k] - c[k] * v[3] for k in range(3)]
        return [c[k] + gain * (max(0, d) if p[5] else d) for k, d in enumerate(delta)] + [c[3]]

    return each(s, one)


def once(f):
    seen = {}

    def one(q):
        if q not in seen:
            seen[q] = f(q)
        return seen[q]

    return one


def fabric(s, p, bank):
    """Cloth and folded sheets, from the text of src/mac/shaders/fx_surface.metal.inc."""
    tag = bank[int(p[1])]
    header = {-1: 8, -2: 1, -3: 8}[tag]
    starts = [int(p[1]), int(p[2])]
    cols, rows = int(bank[starts[0] + header]), int(bank[starts[0] + header + 1])
    n, fold, t = cols * rows, tag <= -2, p[3]
    lerp = lambda a, b, k: a + (b - a) * k
    word = lambda i: lerp(bank[starts[0] + header + 2 + i], bank[starts[1] + header + 2 + i], t)
    snap = lambda c, l: (math.floor(c * 256 + .5) / 256 + .5) * (1 + p[12]) + p[13 + l]
    raw = [(word(2 * k), word(2 * k + 1)) for k in range(n)]
    a = b = 0
    if not fold:
        tl, tr, bl, br = raw[0], raw[cols - 1], raw[-cols], raw[-1]
        d, e = [tr[l] - br[l] for l in (0, 1)], [bl[l] - br[l] for l in (0, 1)]
        r = [tl[l] - tr[l] - bl[l] + br[l] for l in (0, 1)]
        det = d[0] * e[1] - d[1] * e[0]
        a, b = (r[0] * e[1] - r[1] * e[0]) / det, (d[0] * r[1] - d[1] * r[0]) / det
    grid = []
    for k, q in enumerate(raw):
        u, v = k % cols / (cols - 1), k // cols / (rows - 1)
        z = 1 / (1 + a * u + b * v)
        grid.append((snap(q[0], 0), snap(q[1], 1), u * z, v * z, z, word(2 * n + k) if fold else 0))
    faces = []
    for y in range(rows - 1):
        for x in range(cols - 1):
            k = y * cols + x
            faces += [(grid[k], grid[k + 1], grid[k + cols + 1]), (grid[k], grid[k + cols + 1], grid[k + cols])]
    cloth = header == 8
    if cloth:
        axis, fine = int(bank[starts[0] + 1]), int(bank[starts[0] + 7])
        deform, shade, shine, hide, relief = bank[starts[0] + 2:starts[0] + 7]
        base = [i + header + 2 + (3 if fold else 2) * n for i in starts]
        kind, strength, size = int(p[8]), p[9], p[11]
        turn = math.radians(p[10])
        light = (math.cos(turn), math.sin(turn))

    def cross(f):
        a, b, c = f
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def mixed(f, x, y):
        a, b, c = f
        d = cross(f)
        wb = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / d
        wc = ((y - a[1]) * (b[0] - a[0]) - (x - a[0]) * (b[1] - a[1])) / d
        return 1 - wb - wc, wb, wc

    def grid4(get, m, uv):
        x, y = unit(uv[0]) * (m - 1), unit(uv[1]) * (m - 1)
        i, j = min(int(x), m - 2), min(int(y), m - 2)
        return lerp(lerp(get(i, j), get(i + 1, j), x - i), lerp(get(i, j + 1), get(i + 1, j + 1), x - i), y - j)

    def detail(uv, l):
        return lerp(*(grid4(lambda i, j: bank[o + 6 * (j * axis + i) + l], axis, uv) for o in base), t)

    def dense(uv, bright):
        def get(o):
            def one(i, j):
                pair = int(bank[o + 6 * axis * axis + j * fine + i])
                return ((pair >> 16) / 192) ** 2 if bright else ((pair & 65535) - 16384) / 32768
            return one
        return lerp(*(grid4(get(o), fine, uv) for o in base), t)

    def tap(x, y):
        x0 = hold(p[4] - .5 + min(.5, p[6] / 2), 0, s.w - 1)
        y0 = hold(p[5] - .5 + min(.5, p[7] / 2), 0, s.h - 1)
        return s.bilinear(hold(x, x0, hold(p[4] + p[6] - 1, x0, s.w - 1)), hold(y, y0, hold(p[5] + p[7] - 1, y0, s.h - 1)))

    spot = lambda u, v: (p[4] - .5 + u * p[6], p[5] - .5 + v * p[7])

    def paint(f, px, py):
        """One pixel; f gives values anywhere, and derivatives are differences in its 2 x 2 block."""
        @once
        def h(q):
            k = mixed(f, q[0] + .5, q[1] + .5)
            return [sum(m * c[l] for m, c in zip(k, f)) for l in (2, 3, 4)]
        ox, oy = px & ~1, py & ~1
        ddx = lambda g: g((ox + 1, py)) - g((ox, py))
        ddy = lambda g: g((px, oy + 1)) - g((px, oy))
        deep = lambda q: max(h(q)[2], 1 / 4096)
        uv = once(lambda q: (h(q)[0] / deep(q), h(q)[1] / deep(q)))
        here = (px, py)
        shift = lambda q, l: detail(uv(q), l) / 32768 * deform if cloth else 0
        z, (u, v) = deep(here), uv(here)
        x, y = spot(u + shift(here, 0), v + shift(here, 1))
        slope = []
        for dd in (ddx, ddy):
            g = [dd(lambda q, l=l: h(q)[l]) for l in range(3)]
            slope.append([((g[l] - (u, v)[l] * g[2]) / z + dd(lambda q: shift(q, l))) * p[6 + l] for l in (0, 1)])
        k = smooth(max(dot(g, g) for g in slope) - 4, 1.0625)
        ink = [c * (1 - k) for c in tap(x, y)]
        for i, j in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):
            far = tap(x + i * slope[0][0] + j * slope[1][0], y + i * slope[0][1] + j * slope[1][1])
            ink = [m + c * k / 4 for m, c in zip(ink, far)]
        if not cloth:
            return ink
        wide = max(math.hypot(*(dd(lambda q, l=l: uv(q)[l]) for l in (0, 1))) for dd in (ddx, ddy)) * (fine - 1)
        coarse = detail((u, v), 2) / 4096
        lit = lerp(dense((u, v), True), coarse, smooth(wide - .65, .85))

        @once
        def sheen(q):
            g = max(math.hypot(*(dd(lambda w, l=l: uv(w)[l]) for l in (0, 1))) for dd in (
                lambda g: g(((q[0] & ~1) + 1, q[1])) - g((q[0] & ~1, q[1])), lambda g: g((q[0], (q[1] & ~1) + 1)) - g((q[0], q[1] & ~1))))
            c = detail(uv(q), 2) / 4096
            m = lerp(dense(uv(q), True), c, smooth(g * (fine - 1) - .65, .85))
            return detail(uv(q), 3) / 4096 * min(1, m / max(c, .001)), g * (fine - 1)

        shiny = sheen(here)[0]
        gain = lerp(1, lit, shade)
        alpha = ink[3]
        out = [c * gain + alpha * shine * shiny for c in ink[:3]]
        if kind and strength:
            long = max(p[6], p[7])
            st = once(lambda q: tuple(uv(q)[l] + shift(q, l) for l in (0, 1)))
            paper = lambda q: tuple((st(q)[l] - .5) * p[6 + l] / long for l in (0, 1))
            radius = max(.85, long * size * .0037)

            @once
            def lip(q):
                i, j = spot(*st(q))
                rim = tap(i - radius, j)[3] - tap(i + radius, j)[3], tap(i, j - radius)[3] - tap(i, j + radius)[3]
                return hold(dot(light, rim), -1, 1)

            def wave(g):
                return math.cos(2 * math.pi * g(here)) * (1 - smooth(max(abs(ddx(g)), abs(ddy(g))) - .26, .24))

            field = lambda w: lerp(detail(w, 2) / 4096, detail(w, 5) / 32768 * (axis - 1) / 2, relief)
            height = lambda w: detail(w, 5) / 32768 * (axis - 1) / 2

            @once
            def bent(q):
                w, total = uv(q), 0
                for l in (0, 1):
                    def fall(g, m):
                        lo, hi = list(w), list(w)
                        lo[l] -= 1 / (m - 1)
                        hi[l] += 1 / (m - 1)
                        return g(lo) - g(hi)
                    part = fall(field, axis)
                    part += relief * (1 - smooth(sheen(q)[1] - .65, .85)) * ((fine - 1) / 2 * fall(lambda c: dense(c, False), fine) - fall(height, axis))
                    total += light[l] * part
                return total

            edge, up = lip(here), max(lip(here), 0)
            body = alpha * unit(gain)
            tint = [math.sqrt(unit(c / max(alpha, .001))) for c in ink[:3]]
            if kind == 1:
                warp, weft = wave(lambda q: paper(q)[0] * 263 / size), wave(lambda q: (paper(q)[1] + paper(q)[0] * .08) * 251 / size)
                color = [c * gain * (.96 + .072 * (warp + weft) + .05 * edge) + body * (.004 + .018 * shiny) for c in ink[:3]]
            elif kind == 2:
                cross_ = lambda q: 119 / size * (.81 * paper(q)[1] - .586 * paper(q)[0]) + 2.1 * math.sin(15 * st(q)[0]) + 1.7 * math.sin(13 * st(q)[1])
                run = lambda q: 119 / size * (.81 * paper(q)[0] + .586 * paper(q)[1])
                angle = .63 + .28 * math.sin(10 * st(here)[1]) + .12 * math.sin(18 * st(here)[0])
                ridge = wave(cross_)
                join = wave(lambda q: run(q) / 6 + .22 * math.cos(math.pi * cross_(q)))
                twist = wave(lambda q: 2 * cross_(q) + .43 * run(q))
                glint = unit(1 - abs(math.cos(angle) * light[0] + math.sin(angle) * light[1])) ** 2
                fibers = .92 + .35 * ridge + .085 * twist - .16 * max(join, 0) ** 6
                color = [c * gain * fibers * (1 + .68 * edge)
                         + lerp(1, m, .55) * body * ((.082 + .14 * glint) * (.48 + .46 * ridge) + .32 * up + .1 * shiny) for c, m in zip(ink, tint)]
            else:
                over = lambda q: dot(light, paper(q))
                side = lambda q: light[0] * paper(q)[1] - light[1] * paper(q)[0]
                at = lambda q: over(q) + .105 * math.tanh(1.25 * bent(q)) + .04 * sheen(q)[0] + .09 * math.sin(7 * side(q)) + .035 * lip(q)
                if kind == 3:
                    gloss = math.exp(-84 * (at(here) - .11) ** 2)
                    color = [c * gain * (1.01 + .26 * edge) + body * (.012 + .125 * gloss + .135 * shiny + .3 * up) for c in ink[:3]]
                else:
                    bar, strip = .5 + .5 * wave(lambda q: at(q) * 2.35 + .18), .5 + .5 * wave(lambda q: at(q) * 4.1 - .16)
                    brush = wave(lambda q: (over(q) + .07 * side(q)) * 218 / size)
                    shown = (.19 + .98 * bar + .61 * strip ** 2 + .036 * brush) * (.86 + .38 * edge)
                    color = [m * body * shown + body * (.025 + .21 * strip ** 5 + .32 * up + .22 * shiny) for m in tint]
            color = [c + alpha * shine * shiny for c in color]
            peak = max(color)
            over_ = max(peak - .64 * alpha, 0)
            color = [c * (1 - over_ ** 2 / max(peak * (.35 * alpha + over_), 1e-12)) for c in color]
            out = [lerp(c, d, strength) for c, d in zip(out, color)]
        seen = lerp(1, detail((u, v), 4) / 4096, hide)
        return [c * seen for c in out + [alpha]]

    def one(c, x, y):
        top, best = None, 0
        for f in faces:
            if cross(f) and min(mixed(f, x + .5 + 1e-9, y + .5 + 1e-10)) >= 0:
                z = sum(m * c[5] for m, c in zip(mixed(f, x + .5, y + .5), f))
                if z >= best - 1e-9:
                    top, best = f, z
        return paint(top, x, y) if top and cross(top) > 0 else CLEAR

    return each(s, one)


def surface(s, p, bank):
    if bank[int(p[1])] < 0:
        return fabric(s, p, bank)
    first, second = int(p[1]), int(p[2])
    cols, rows = int(bank[first]), int(bank[first + 1])
    pt = []
    for k in range(cols * rows):
        pt.append([(1 - p[3]) * bank[first + 2 + 2 * k + l] + p[3] * bank[second + 2 + 2 * k + l] for l in (0, 1)])
    tl, tr, bl, br = pt[0], pt[cols - 1], pt[-cols], pt[-1]
    # 1 + a u + b v is the depth: the four corners fix it as a plane seen in perspective.
    d, e = [tr[l] - br[l] for l in (0, 1)], [bl[l] - br[l] for l in (0, 1)]
    r = [tl[l] - tr[l] - bl[l] + br[l] for l in (0, 1)]
    det = d[0] * e[1] - d[1] * e[0]
    a, b = (r[0] * e[1] - r[1] * e[0]) / det, (d[0] * r[1] - d[1] * r[0]) / det
    grid = []
    for k, q in enumerate(pt):
        u, v = k % cols / (cols - 1), k // cols / (rows - 1)
        z = 1 / (1 + a * u + b * v)
        at = [(math.floor(c * 256 + .5) / 256 + .5) * (1 + p[12]) + p[13 + l] for l, c in enumerate(q)]
        grid.append((*at, u * z, v * z, z))

    def weights(f, x, y):
        a, b, c = f
        det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        wb = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / det
        wc = ((y - a[1]) * (b[0] - a[0]) - (x - a[0]) * (b[1] - a[1])) / det
        return 1 - wb - wc, wb, wc

    def place(f, x, y):
        k = weights(f, x, y)
        u, v, q = (sum(m * n[l] for m, n in zip(k, f)) for l in (2, 3, 4))
        return p[4] - .5 + u / q * p[6], p[5] - .5 + v / q * p[7]

    def tap(x, y):
        x0 = hold(p[4] - .5 + min(.5, p[6] / 2), 0, s.w - 1)
        y0 = hold(p[5] - .5 + min(.5, p[7] / 2), 0, s.h - 1)
        return s.bilinear(hold(x, x0, hold(p[4] + p[6] - 1, x0, s.w - 1)), hold(y, y0, hold(p[5] + p[7] - 1, y0, s.h - 1)))

    faces = []
    for y in range(rows - 1):
        for x in range(cols - 1):
            k = y * cols + x
            faces += [(grid[k], grid[k + 1], grid[k + cols + 1]), (grid[k], grid[k + cols + 1], grid[k + cols])]

    def one(c, x, y):
        out = CLEAR
        for f in faces:
            if min(weights(f, x + .5 + 1e-9, y + .5 + 1e-10)) < 0:
                continue
            i, j = place(f, x + .5, y + .5)
            step = 1e-4
            du = [(m - n) / (2 * step) for m, n in zip(place(f, x + .5 + step, y + .5), place(f, x + .5 - step, y + .5))]
            dv = [(m - n) / (2 * step) for m, n in zip(place(f, x + .5, y + .5 + step), place(f, x + .5, y + .5 - step))]
            k = smooth(max(dot(du, du), dot(dv, dv)) - 4, 1.0625)
            out = [v * (1 - k) for v in tap(i, j)]
            for g, h in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):
                t = tap(i + g * du[0] + h * dv[0], j + g * du[1] + h * dv[1])
                out = [m + n * k / 4 for m, n in zip(out, t)]
        return out

    return each(s, one)


NAMES = {3: "chroma key", 4: "luma key", 5: "grade", 6: "noise", 7: "displace", 8: "project", 9: "cleanup", 10: "glow", 11: "mask", 12: "streak",
         13: "frame", 14: "drop shadow", 15: "lut", 16: "grain", 17: "light wrap", 18: "surface grid", 19: "secondary"}
# Power tables, sums of slices, ten bit weights in the grain and a fitted blur.
LIMITS = {5: 3e-6, 10: 1e-6, 13: 5e-4, 14: 5e-4, 15: 3e-6, 16: 1e-3}


def main():
    raw = open(os.path.join(sys.argv[1], "cases.bin"), "rb").read()
    words = struct.unpack(f"<{len(raw) // 8}Q", raw)
    at, blocks = 0, []
    while at < len(words):
        blocks.append(words[at + 1:at + 1 + words[at]])
        at += 1 + words[at]
    seen = {}
    for i in range(0, len(blocks), 4):
        real = lambda b: struct.unpack(f"<{len(b)}d", struct.pack(f"<{len(b)}Q", *b))
        r = list(real(blocks[i]))
        p, mix, pose = r[:16], r[16], r[17:]
        before, after, extra = Plane(blocks[i + 1]), Plane(blocks[i + 2]), blocks[i + 3]
        tag = int(p[0])
        start = [list(c) for c in before.v]
        if tag in (3, 4):
            want = key(before, p)
        elif tag in (5, 19):
            want = (grade if tag == 5 else secondary)(before, p, mix)
        elif tag == 10:
            want = glow(before, p, mix)
        elif tag == 15:
            want = lookup(before, p, extra, real(extra))
        elif tag == 17:
            want = wrap(before, p, Plane(extra), pose)
        elif tag == 18:
            want = surface(before, p, real(extra))
        else:
            want = {6: turbulence, 7: turbulence, 8: project, 9: cleanup, 11: mask, 12: streak, 13: frame, 14: shadow, 16: grain}[tag](before, p)
        worst, where, moved = 0, 0, 0
        for k, (a, b, c) in enumerate(zip(after.v, want, start)):
            d = max(abs(u - v) for u, v in zip(a, b))
            if d > worst:
                worst, where = d, k
            moved = max(moved, max(abs(u - v) for u, v in zip(a, c)))
        seen[tag] = seen.get(tag, 0) + 1
        name = f"{NAMES[tag]} {seen[tag]}"
        if "-v" in sys.argv:
            print(name, worst, moved)
        elif worst > LIMITS.get(tag, 1e-9):
            sys.exit(f"{name} is off by {worst} at {where % before.w}, {where // before.w}: {after.v[where]} and not {want[where]}")
        if moved < 0.01:
            sys.exit(f"{name} changed nothing")
    if len(seen) != len(NAMES):
        sys.exit(f"only {sorted(seen)} ran")


main()
