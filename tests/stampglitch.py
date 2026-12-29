"""tests/stampglitch.vel's pictures from CODEC_CRUNCH_MSL in src/shading/stamps/shader_glitch.blood.

Every pixel works out its own blocks, as upstream does. Levels are steps, so a few
pixels may land on the other side of one: they are counted.
"""
import math
import struct
import sys

M, floor, exp = 0xFFFFFFFF, math.floor, math.exp
sat = lambda x: max(0.0, min(1.0, x))
clamp = lambda x, a, b: max(a, min(b, x))
mix = lambda a, b, t: a + (b - a) * t
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
luma = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
W, H = 240, 160
BG = (8 / 255, 8 / 255, 10 / 255)


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def h32(x):
    x = (x ^ x >> 16) * 0x7FEB352D & M
    x = (x ^ x >> 15) * 0x846CA68B & M
    return x ^ x >> 16


u01 = lambda h: (h >> 8) / 2 ** 24
h2 = lambda x, y, s: h32(x * 0x1F123BB5 & M ^ h32(y * 0x05491333 & M ^ s))


def scene(x, y):
    if 104 <= x < 136 and 56 <= y < 104:
        return (220 / 255, 31 / 255, 58 / 255)
    return (242 / 255, 239 / 255, 233 / 255) if 56 <= x < 64 or 176 <= x < 184 else BG


SRC = [[scene(x, y) for x in range(W)] for y in range(H)]


def pixel(gx, gy, p, alpha, cover):
    crunch, mosh, tear, chroma, starve, invert, crt, b, seed = p
    pin = lambda x, y: (clamp(int(x), 0, W - 1), clamp(int(y), 0, H - 1))

    def read(x, y):
        i, j = pin(x, y)
        return SRC[j][i]

    veil = lambda x, y: cover(*pin(x, y))
    orig, s = SRC[gy][gx], max(H / 1080, 0.25)
    key = h32(floor(seed * 131) + 0x27D4EB2D & M)
    qx, qy, dv, boost, white, die = gx + 0.5, gy + 0.5, 0, 1, 0, 1
    if crt > 0.001:
        un, vn = qx / W - 0.5, qy / H - 0.5
        vs = mix(1, 0.007, 1 - (1 - sat(crt / 0.42)) ** 3)
        ch = sat((crt - 0.38) / 0.48)
        hs = mix(1, 0.0045, ch * ch * (3 - 2 * ch))
        die = 1 - step(0.84, 0.995, crt)
        du, dv = un / hs, vn / vs
        if abs(dv) > 0.5 or abs(du) > 0.5:
            dy, dx = max(abs(vn) - 0.5 * vs, 0) * H, max(abs(un) - 0.5 * hs, 0) * W
            d = math.sqrt(dx * dx + dy * dy * 1.15) / max(s, 0.5)
            core, red = exp(-d * 0.42) * sat(crt * 3.5) * die, exp(-d * 0.11) * sat(crt * 2.6) * die
            glow = [g + r * 0.66 * red + w * 1.55 * core for g, r, w in zip(BG, (0.86, 0.12, 0.23), (1, 0.98, 0.95))]
            return [mix(o, sat(g), alpha) for o, g in zip(orig, glow)], 1
        qx, qy = clamp((du + 0.5) * W, 0.5, W - 0.5), clamp((dv + 0.5) * H, 0.5, H - 0.5)
        boost, white = (1 + 3.4 * sat(crt * 2.8)) * die, step(0.1, 0.34, crt) * die
    ref = qy / s
    band = int(max(floor((ref + 18 * math.sin(ref * 0.017 + (key & 1023) * 0.031)) / (max(b / s, 12) * 1.8)), 0))
    row = floor(qy / b)
    hc, hm, hf = h2(band, 11, key), h2(row, 29, key), h2(floor(ref / 6), 47, key)
    slip, hit = 0, 0
    if tear > 0.001:
        if u01(hc) < sat(tear * 0.38):
            slip += floor((1 if hc & 1 else -1) * (32 + 190 * u01(h32(hc)) ** 1.3) * (0.35 + 0.65 * sat(tear)) * s / 4) * 4
            hit = 0.85
        if u01(hm) < sat(tear * 0.3):
            slip += floor((1 if hm & 1 else -1) * (20 + 130 * u01(h32(hm))) * sat(tear) * s / 4) * 4
            hit = max(hit, 0.95)
        if crunch < 0.45 and u01(hf) < sat(tear * 0.18):
            slip += (1 if hf & 1 else -1) * (18 + 82 * u01(h32(hf))) * sat(tear) * s
            hit = 1
    sx, sy = qx + slip, qy
    moshed = smeared = False
    own = h2(floor(sx / b) + 4096, floor(sy / b) + 4096, key ^ 0x33CC33CC)
    if mosh > 0.001:
        hp = h2(floor(sx / (b * 2)) + 4096, floor(sy / b) + 4096, key ^ 0x55AA55AA)
        if u01(hp) < sat(mosh * 0.46):
            a, d = u01(h32(hp)) * 6.2831853, (28 + 168 * u01(h32(hp ^ 99)) ** 0.9) * (0.4 + 0.6 * sat(mosh)) * s
            sx, sy = sx + floor(math.cos(a) * d * 1.35), sy + floor(math.sin(a) * d * 0.7)
            moshed, smeared = True, u01(h32(hp ^ 0x7711)) < 0.3
        elif u01(own) < sat(mosh * 0.36):
            sx += floor((u01(h32(own)) * 2 - 1) * (24 + 118 * sat(mosh)) * s)
            sy += floor((u01(h32(own ^ 17)) * 2 - 1) * (16 + 68 * sat(mosh)) * s)
            moshed, smeared = True, u01(h32(own ^ 0x9922)) < 0.24
        if smeared:
            sy = floor(sy / b) * b + 0.5
    odd = int(qy) & 1
    if (hit > 0.5 or starve > 0.35) and crunch < 0.55:
        sx += (1 if odd else -1) * (4 + 12 * sat(starve)) * hit * s
    rgb = read(sx, sy)
    a = max(cover(gx, gy), veil(sx, sy))
    busy = luma(rgb)
    if crunch > 0.001:
        cs = sat(crunch)
        hb = h2(floor(sx / (b * 2)) + 4096, floor(sy / (b * 2)) + 4096, key ^ 0x12345678)
        size = b * 2 if u01(hb) < 0.38 * cs else max(floor(b * 0.5), 6) if u01(hb) > 0.78 else b
        bx, by = floor(sx / size) * size, floor(sy / size) * size
        spots = [(bx + size * u, by + size * v) for u, v in ((0.5, 0.5), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8))]
        ys = [luma(read(*q)) for q in spots]
        a = max([a] + [veil(*q) for q in spots])
        top, avg = max(ys), 0.28 * ys[0] + 0.18 * sum(ys[1:])
        busy = max(busy, top)
        tile = max(floor(size * mix(0.25, 0.5, cs)), 4)
        tx, ty = floor(sx / tile) * tile, floor(sy / tile) * tile
        t0, t1, t2 = (read(tx + tile * u, ty + tile * u) for u in (0.5, 0.25, 0.75))
        ytile = max(luma(t0), max(luma(t1), luma(t2)) * 0.88)
        dc = avg if top < 0.15 else mix(avg, top, 0.56)
        raw = dc if u01(h32(hb ^ 0x9911)) < 0.38 * cs else mix(ytile, dc, 0.3 * cs)
        yq = raw * 0.42 + 0.018 if top < 0.135 else raw
        if top >= 0.135:
            cell = max(floor(4 * s), 2)
            chk = 1 if (floor(sx / cell) ^ floor(sy / cell)) & 1 else -1
            n = mix(16, 4, sat(crunch * 0.85 + starve * 0.3))
            yq = floor(sat(yq + chk * sat((top - min(ys) - 0.1) * 2.2) * 0.13 * cs) * n + 0.5) / n
            if sx - bx < 1.2 or sy - by < 1.2:
                yq = clamp(yq + (-0.15 if yq > 0.35 else 0.11) * cs, 0.031, 1)
        cx, cy = floor(sx / (b * 3)) * b * 3, floor(sy / (b * 2)) * b * 2
        red = blue = 0
        for j in range(3):
            for i in range(3):
                k = read(cx + b * 3 * (0.18 + 0.32 * i), cy + b * 2 * (0.2 + 0.3 * j))
                if k[0] - luma(k) > red:
                    red, blue = k[0] - luma(k), k[2] - luma(k)
        cr, cb = (t0[0] - luma(t0), t0[2] - luma(t0)) if t0[0] - luma(t0) > red else (red * 0.92, blue * 0.92)
        busy = max(busy, red * 1.5)
        n, gate = mix(12, 3, cs), step(0.08, 0.24, top + red * 0.85)
        cr, cb = floor(cr * n + 0.5) / n * gate, floor(cb * n + 0.5) / n * gate
        y = max(yq, max(cr - 0.08, 0) * 0.3 * cs * gate)
        rgb = [mix(v, sat(w), sat(crunch * 1.15)) for v, w in zip(rgb, (y + cr * 1.22, y - 0.509 * cr - 0.194 * cb, y + cb))]
    if chroma > 0.001:
        d = (3 + 16 * sat(chroma)) * (1 + 1.15 * hit + (0.45 if moshed else 0)) * s * (1 if row + (key & 7) & 1 else -1)
        n = max(floor(b * 0.25), 3) if crunch > 0.3 else 1
        rx, bx = floor((sx + d) / n) * n + 0.5, floor((sx - d * 0.9) / n) * n + 0.5
        pr, pb, k = read(rx, sy), read(bx, sy), sat(chroma * 0.85)
        a = max(a, veil(rx, sy), veil(bx, sy))
        rgb = [mix(rgb[0], max(rgb[0], pr[0] * 0.88), k), mix(rgb[1], max(rgb[1], 0.22 * max(pr[1], pb[1])), k * 0.5), mix(rgb[2], max(rgb[2], pb[2] * 0.86), k)]
    if starve > 0.001:
        if odd and (hit > 0.4 or smeared):
            rgb = [v * (1 - 0.48 * sat(starve)) for v in rgb]
        if busy > 0.1 and u01(h32(own ^ 0x13579BDF)) < sat(starve * 0.85):
            n = mix(7, 2.5, sat(starve))
            rgb = [floor(sat(v) * n + 0.5) / n for v in rgb]
        he = h32(own ^ 0xDEADBEEF)
        if starve > 0.3 and busy > 0.15 and u01(he) < sat((starve - 0.3) * 0.22):
            sm = read(sx, floor(sy / b) * b + 0.5)
            if sm[0] > sm[1] + 0.16 or he & 1:
                rgb = (0.863, 0.122, 0.227) if luma(sm) > 0.12 or busy > 0.3 else (0.18, 0.03, 0.06)
            else:
                rgb = (0.96, 0.952, 0.935) if luma(sm) > 0.18 else (0.031, 0.031, 0.039)
    if invert >= 0.88 or invert > 0.001 and u01(h2(band, 83, key)) < clamp(invert * 0.2 + hit * invert * 0.1, 0, 0.22):
        k = sat((rgb[0] - max(rgb[1:])) * 1.75)
        rgb = [sat(mix(w - v, r, k)) for v, w, r in zip(rgb, (0.965, 0.958, 0.942), (0.863, 0.075, 0.195))]
    if crt > 0.001:
        col = [sum(v) * 0.45 for v in zip(*(read(qx, H * f) for f in (0.2, 0.35, 0.5, 0.65, 0.8)))]
        core = exp(-dv * dv * 6.5)
        rgb = [(v + c * step(0.06, 0.3, crt)) * boost + r * white * 0.45 * (1 - core) for v, c, r in zip(rgb, col, (0.92, 0.16, 0.26))]
        rgb = [mix(g, sat(mix(v, w, sat(white * (0.72 + 0.36 * core)))), die) for v, w, g in zip(rgb, (1, 0.98, 0.96), BG)]
    return [mix(o, sat(v), alpha) for o, v in zip(orig, rgb)], a


SHOTS = {"hit": ((0.85, 0.75, 0.9, 0.85, 0.5, 0, 0, 16, 19), 1), "tube": ((0.4, 0, 0.3, 0.4, 0, 0, 0.35, 16, 5), 1),
         "late": ((0, 0, 0, 0, 0, 0, 0.7, 16, 1), 0.8), "torn": ((0, 1.2, 1.4, 1.1, 1.3, 0.7, 0, 11, 33.3), 0.9),
         "big": ((1.4, 0.5, 0.2, 0, 0.9, 0.95, 0, 24, 8), 1)}
shots = {}
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    shots.setdefault(name, []).extend(words)
for name, words in shots.items():
    n = len(words) // (W * H)
    got = struct.unpack("<%dd" % len(words), struct.pack("<%dQ" % len(words), *map(int, words)))
    assert len(got) == W * H * n
    cover = (lambda x, y: (x // 9 + y // 7) % 5 / 4) if n == 4 else (lambda x, y: 1)
    worst, strays, looked = 0, 0, 0
    for y in range(H):
        for x in range((y * 3) % 7, W, 7):
            looked += 1
            if name != "torn" or 20 <= x < 201 and 10 <= y < 143:
                rgb, a = pixel(x, y, *SHOTS[name], cover)
            else:
                rgb, a = SRC[y][x], cover(x, y)
            at = (y * W + x) * n
            off = max(abs(g - w) for g, w in zip(got[at:at + n], [decode(v) for v in rgb] + [a]))
            if off > 1e-5:
                strays += 1
            else:
                worst = max(worst, off)
    print("stampglitch %-4s off by at most %.1e, but for %d of %d pixels" % (name, worst, strays, looked))
    assert strays <= 2, name
assert set(shots) == set(SHOTS)
