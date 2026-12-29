"""Work out the lens cards and flat cuts of tests/layer.vel again from the text of
Bloodshot's src/mac/lens_cards_mac.m and lens_cards_msl_cards.metal.inc. Every texel comes
straight from its definition when a film pixel asks for it."""
import math
import os
import struct
import sys
from functools import lru_cache

PAD, LEVELS, DISCS = 160, 7, 6


def unit(x):
    return min(1.0, max(0.0, x))


def mix(a, b, u):
    return a + (b - a) * u


def decode(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


class Picture:
    def __init__(self, words):
        d = struct.unpack(f"<{len(words)}d", struct.pack(f"<{len(words)}Q", *words))
        self.w, self.h, n = words[0], words[1], 4 if words[4] == 4 else 3
        self.lanes = n
        self.v = [d[8 + i * n:8 + i * n + n] for i in range(self.w * self.h)]

    def straight(self, x, y):
        r, g, b, a = self.v[y * self.w + x]
        return ((r / a, g / a, b / a) if a else (0.0, 0.0, 0.0)), a


def screen_light(x):
    return 0.0046 + x * (0.85 + 2.25 * x * x)


def over(dst, rgb, a, energy):
    light = [0.0046 + x * (0.85 * mix(0.052, 1, a) + 2.25 * x * x * a * a * a) for x in rgb]
    return [d * (1 - a) + s * a for d, s in zip(dst, [v * energy for v in light] + [1.0])]


def edge_distance(p, e, radius):
    d = [abs(p[i]) - e[i] + radius for i in (0, 1)]
    return math.hypot(max(d[0], 0), max(d[1], 0)) + min(0, max(d)) - radius


def pupil(r):
    taps, total = [], 0.0
    for y in range(-r, r):
        row = [0.0] * (2 * r)
        for i in range(32):
            half = math.sqrt(r * r - (y + (i + 0.5) / 32) ** 2)
            for x in range(-r, r):
                row[x + r] += max(0.0, min(x + 1, half) - max(x, -half))
        for x in range(-r, r, 2):
            a, b = row[x + r], row[x + 1 + r]
            if a + b:
                taps.append((x + 0.5 + b / (a + b), y + 0.5, a + b))
                total += a + b
    return [(x, y, w / total) for x, y, w in taps]


PUPILS = pupil(4), pupil(8)


class Card:
    def __init__(self, k, base, lights):
        self.k, self.base, self.lights = k, base, lights
        m = 1 << LEVELS
        self.W = (base.w + 2 * PAD + m - 1) // m * m
        self.H = (base.h + 2 * PAD + m - 1) // m * m
        self.pin = [v if v >= 0 else 0.5 * n for v, n in zip(k[:2], (base.w, base.h))]
        self.sharp = lru_cache(None)(self.sharp)
        self.disc = lru_cache(None)(self.disc)

    def develop(self, px, py):
        x, y = px - PAD, py - PAD
        if not (0 <= x < self.base.w and 0 <= y < self.base.h):
            return [0.0] * 4
        _, _, mw, mh, radius, bevel, shadow, alpha, feather, one, two = self.k[:11]
        rgb, a = self.base.straight(x, y)
        m, c = a * alpha, [0.0] * 4
        rgb = [screen_light(v) for v in rgb]
        if mw > 0 and mh > 0:
            loc = x + 0.5 - self.pin[0], y + 0.5 - self.pin[1]
            e = mw / 2, mh / 2
            sd = edge_distance(loc, e, radius)
            m *= unit(0.5 - sd)
            key = unit(0.5 - (loc[0] / e[0] * 0.21 + loc[1] / e[1] * 0.32))
            rim = 2 ** (-abs(sd + 0.57) * 1.72) * bevel
            tint = [mix(p, q, key) for p, q in zip((0.85, 0.83, 1), (0.8, 1, 0.96))]
            rgb = [v + rim * (0.15 + 0.85 * key) * t for v, t in zip(rgb, tint)]
            dst = max(0.0, edge_distance((loc[0] - 1, loc[1] - 27), e, radius))
            c[3] = shadow * math.exp(-dst * (0.018 + 0.000094 * dst))
        c = [v * m + u * (1 - m) for v, u in zip(rgb + [1.0], c)]
        dry = c
        for light, energy in zip(self.lights, (one, two)):
            if energy > 0:
                c = over(c, *light.straight(x, y), energy)
        if feather > 0:
            t = unit(min(x + 0.5, y + 0.5, self.base.w - x - 0.5, self.base.h - y - 0.5) / feather)
            c = [mix(p, q, t * t * (3 - 2 * t)) for p, q in zip(dry, c)]
        return c

    def tap(self, read, level, x, y):
        """A bilinear sample with zeros outside, in texels of the level."""
        x, y = x - 0.5, y - 0.5
        i, j = math.floor(x), math.floor(y)
        out = [0.0] * 4
        for q, fy in ((j, 1 - (y - j)), (j + 1, y - j)):
            for p, fx in ((i, 1 - (x - i)), (i + 1, x - i)):
                if fx * fy and 0 <= p < self.W >> level and 0 <= q < self.H >> level:
                    t = read(level, p, q)
                    for l in range(4):
                        out[l] += t[l] * fx * fy
        return out

    def sharp(self, level, x, y):
        if not level:
            return self.develop(x, y)
        u, v, out = 2 * x + 1, 2 * y + 1, [0.0] * 4
        for dx, dy, w in ((0, 0, 0.76), (1.35, 0, 0.06), (-1.35, 0, 0.06), (0, 1.35, 0.06), (0, -1.35, 0.06)):
            t = self.tap(self.sharp, level - 1, u + dx, v + dy)
            out = [a + b * w for a, b in zip(out, t)]
        return out

    def disc(self, level, x, y):
        out = [0.0] * 4
        step = 2 if level else 1
        for dx, dy, w in PUPILS[1 if level else 0]:
            t = self.tap(self.sharp, max(level - 1, 0), (x + 0.5) * step + dx, (y + 0.5) * step + dy)
            out = [a + b * w for a, b in zip(out, t)]
        return out

    def between(self, read, most, uv, lod):
        lod = min(max(lod, 0.0), most - 1)
        i = int(lod)
        a = self.tap(read, i, uv[0] / 2 ** i, uv[1] / 2 ** i)
        if lod == i:
            return a
        b = self.tap(read, i + 1, uv[0] / 2 ** (i + 1), uv[1] / 2 ** (i + 1))
        return [mix(p, q, lod - i) for p, q in zip(a, b)]

    def area(self, uv, dx, dy):
        """EXT_texture_filter_anisotropic with 16 samples."""
        a, b = math.hypot(*dx), math.hypot(*dy)
        long, short, way = (b, a, dy) if b > a else (a, b, dx)
        if long <= 1:
            return self.tap(self.sharp, 0, *uv)
        n = min(16, math.ceil(long / short)) if short else 16
        out = [0.0] * 4
        for i in range(1, n + 1):
            u = i / (n + 1) - 0.5
            t = self.between(self.sharp, LEVELS, (uv[0] + way[0] * u, uv[1] + way[1] * u), math.log2(long / n))
            out = [p + q / n for p, q in zip(out, t)]
        return out


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def photograph(card, film, k):
    focal, focus, aperture, fringe, x, y, z, scale, yaw, pitch, roll, swing, alpha, exposure, focused = k[11:26]
    (sy, cy), (sp, cp), (sr, cr) = [(math.sin(math.radians(a)), math.cos(math.radians(a))) for a in (yaw, pitch, roll)]
    a = [v * scale for v in (cy * cr, cy * sr, -sy / focal)]
    b = [v * scale for v in (sy * sp * cr - cp * sr, sy * sp * sr + cp * cr, cy * sp / focal)]
    c = [v * z for v in (x - 960, y - 540, 1)]
    det = sum(p * q for p, q in zip(a, cross(b, c)))
    inv = [[v / det for v in row] for row in (cross(b, c), cross(c, a), cross(a, b))]
    px = 1080 / film.h
    out = []
    for py in range(film.h):
        for qx in range(film.w):
            under = film.v[py * film.w + qx]
            out.append(list(under))
            at = (qx + 0.5 - film.w / 2) * px, (py + 0.5 - film.h / 2) * px, 1.0
            h = [sum(p * q for p, q in zip(row, at)) for row in inv]
            if h[2] <= 0:
                continue
            q = h[0] / h[2], h[1] / h[2]
            uv = q[0] + card.pin[0] + PAD, q[1] + card.pin[1] + PAD
            if not (0 < uv[0] < card.W and 0 < uv[1] < card.H):
                continue
            dx, dy = [[(inv[r][i] - q[r] * inv[2][i]) * px / h[2] for r in (0, 1)] for i in (0, 1)]
            depth = mix(h[2], 1 / z, unit(swing))
            radius = min(128.0, abs(depth - 1 / focus) * aperture / px * math.sqrt(abs(dx[0] * dy[1] - dx[1] * dy[0])))
            t = [0.0] * 4
            if radius < 4:
                f = max(1.0, 1.12 * radius / max(0.001, math.hypot(*dx)))
                t = card.area(uv, [v * f for v in dx], [v * f for v in dy])
            if radius > 1:
                read, most = (card.sharp, LEVELS) if focused else (card.disc, DISCS)
                lod = math.log2(0.25 * max(4.0, radius))
                blur = card.between(read, most, uv, lod)
                if fringe > 0:
                    blur[0] = card.between(read, most, uv, lod + math.log2(1 + fringe))[0]
                    blur[2] = card.between(read, most, uv, lod + math.log2(1 - fringe))[2]
                t = [mix(p, q, unit((radius - 1) / 3)) for p, q in zip(t, blur)]
            t = [v * unit(alpha) for v in t]
            if t[3] > 0:
                out[-1] = [u * (1 - t[3]) + v * exposure for u, v in zip(under[:3], t)] + [u * (1 - t[3]) + t[3] for u in under[3:]]
    return out


def sinc(p):
    t = math.pi * p
    return 1.0 if abs(t) < 0.0001 else math.sin(t) / t


def scanline(read, n, at, step, mask):
    out, total = [0.0] * 4, 0.0
    for i in range(math.ceil(at - 3 * step), math.floor(at + 3 * step) + 1):
        w = sinc((i - at) / step) * sinc((i - at) / step / 3)
        total += w
        if not mask or 0 <= i < n:
            out = [a + b * w for a, b in zip(out, read(min(max(i, 0), n - 1)))]
    return [v / total for v in out]


def cut(k, src, w, h):
    x, y, width, size, grey, opacity = k
    step = src.w / (size * h) if size > 0 else width * src.w / w
    ox, oy = x * src.w - 0.5 * w * step, y * src.h - 0.5 * h * step
    matte = decode(grey) if size > 0 else 0.0

    @lru_cache(None)
    def across(px, row):
        return scanline(lambda i: src.v[row * src.w + i], src.w, ox + (px + 0.5) * step - 0.5, step, size > 0)

    out = []
    for py in range(h):
        for px in range(w):
            t = scanline(lambda j: across(px, j), src.h, oy + (py + 0.5) * step - 0.5, step, size > 0)
            out.append([unit(v * opacity + matte * (1 - t[3] * opacity)) for v in t[:3]])
    return out


def main():
    data = open(os.path.join(sys.argv[1], "cases.bin"), "rb").read()
    words = struct.unpack(f"<{len(data) // 8}Q", data)
    at, case, worst = 0, 0, 0.0

    def take():
        nonlocal at
        n = words[at]
        at += n + 1
        return words[at - n:at]

    def doubles(a):
        return struct.unpack(f"<{len(a)}d", struct.pack(f"<{len(a)}Q", *a))

    def compare(name, got, want):
        nonlocal worst
        changed = 0
        for i, (p, q) in enumerate(zip(got.v, want)):
            for a, b in zip(p, q):
                worst = max(worst, abs(a - b))
                if not abs(a - b) <= 1e-9:
                    sys.exit(f"case {case}, {name}: pixel {i % got.w}, {i // got.w} is {p}, not {q}")
            changed += p != want[0]
        if not changed:
            sys.exit(f"case {case}, {name}: nothing is drawn")

    while at < len(words):
        kind = words[at]
        at += 1
        k = doubles(take())
        if kind == 1:
            base, one, two, canvas, before, plate = [Picture(take()) for _ in range(6)]
            card = Card(k, base, (one, two))
            blank = Picture(struct.unpack("<8Q", struct.pack("<8Q", canvas.w, canvas.h, 0, 0, 0, 0, 0, 0)) + struct.unpack(f"<{canvas.w * canvas.h * 3}Q", struct.pack(f"<{canvas.w * canvas.h * 3}d", *[0.2, 0.3, 0.1] * canvas.w * canvas.h)))
            compare("canvas", canvas, photograph(card, blank, k))
            compare("plate", plate, photograph(card, before, k))
        else:
            src, film = Picture(take()), Picture(take())
            compare("cut", film, cut(k, src, film.w, film.h))
        case += 1
    if case != 10:
        sys.exit(f"{case} cases")
    if len(sys.argv) > 2:
        print(worst)


main()
