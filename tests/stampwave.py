"""tests/stampwave.vel's pictures from the kernels in src/shading/stamps/shader_wave.blood."""
import math
import struct
import sys

M, exp, floor = 0xFFFFFFFF, math.exp, math.floor
sat = lambda x: max(0.0, min(1.0, x))
clamp = lambda x, a, b: max(a, min(b, x))
fract = lambda x: x - floor(x)
mix = lambda a, b, t: a + (b - a) * t
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
encode = lambda x: x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
W, H = 90, 60


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def wang(x):
    x = ((x ^ 61) ^ x >> 16) * 9 & M
    x = (x ^ x >> 4) * 668265261 & M
    return x ^ x >> 15


u01 = lambda h: (h >> 8) / 2 ** 24
scene = [[[((x // 5 * 7 + y // 4 * 3 + c * 2) % 11) / 10 for c in range(4)] for x in range(W)] for y in range(H)]
CODED = [[[encode(v) for v in p[:3]] for p in row] for row in scene]


def bilinear(src, x, y, c, x0, y0, x1, y1):
    x, y = clamp(x, x0, x1), clamp(y, y0, y1)
    i, j = int(x), int(y)
    a, b = min(i + 1, x1), min(j + 1, y1)
    return mix(mix(src[j][i][c], src[j][a][c], x - i), mix(src[b][i][c], src[b][a][c], x - i), y - j)


def frosted(gx, gy, k, rect, wave, glass, tint, t, alpha):
    ox, oy, radius, bw, strength, refract, disp, blur = wave
    ts, speckle, lm, corner, seed = glass
    strength *= alpha
    rx, ry, w, h = rect
    pk = max(k * 0.5, 0.8)
    lx, ly = (gx + 0.5) / k - rx, (gy + 0.5) / k - ry
    if not (0 <= lx <= w and 0 <= ly <= h):
        return None
    rc = corner * min(w, h)

    def sd(x, y):
        qx, qy = abs(x - w / 2) - (w / 2 - rc), abs(y - h / 2) - (h / 2 - rc)
        return math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - rc

    card, inside, cover = corner > 0, 1e5, 1
    if card:
        d = sd(lx, ly) * k
        if d > 0.5:
            return None
        cover, inside = step(0, 1, (d - 0.5) / -1.5), max(-d, 0)
    span = max(w, h)
    dx, dy = (lx / w - ox) * w / span, (ly / h - oy) * h / span
    dist = math.hypot(dx, dy)
    ux, uy = (dx / dist, dy / dist) if dist > 1e-5 else (1, 0)
    d = dist - radius
    u = d / bw
    amt = clamp((exp(-u * u) + 0.14 * exp(-((d + 1.48 * bw) / (bw * 0.72)) ** 2) * step(0.04, 0.18, radius)) * strength, 0, 1.5)
    wide = exp(-(d / (bw * 1.55)) ** 2) * strength
    rim = (1 - step(4 * k, 26 * k, inside)) * (0.76 * exp(-inside / (8 * k)) + 0.24 * exp(-inside / (17 * k))) if card else 0
    if amt <= 0.0012 and rim * wide * ts <= 0.0012:
        return None
    curve = math.sin(clamp(u, -1.5707963, 1.5707963))
    base = curve * amt * refract * pk
    prism = (0.1 * refract + 0.14 * blur) * disp * amt * pk
    frost = blur * amt * pk
    ig = fract(52.9829189 * fract(0.06711056 * gx + 0.00583715 * gy))
    ig2 = fract(ig + 0.6180339)
    box = floor(rx * k), floor(ry * k), min(math.ceil((rx + w) * k), W) - 1, min(math.ceil((ry + h) * k), H) - 1
    reach = abs(base) * (1 + 0.42 * disp) + prism
    ra, ta = 1.05 * frost, 0.78 * frost
    if frost < 0.25:
        taps = [(0, 0, 1)]
    else:
        reach += (1.12 * ra + 1.15 * ta) * (1 + 0.08 * disp)
        taps = [(a * ra + (ig - 0.5) * 0.24 * ra, b * ta + (ig2 - 0.5) * 0.3 * ta, wa * wb)
                for a, wa in zip((-1, -0.6667, -0.3333, 0, 0.3333, 0.6667, 1), (0.055, 0.125, 0.2, 0.24, 0.2, 0.125, 0.055))
                for b, wb in zip((-1, -0.5, 0, 0.5, 1), (0.09, 0.24, 0.34, 0.24, 0.09))]
    held = card and inside <= reach + 2

    def sample(x, y, c):
        if held:
            sx, sy = x / k - rx - w / 2, y / k - ry - h / 2
            qx, qy = abs(sx) - (w / 2 - rc), abs(sy) - (h / 2 - rc)
            far = math.hypot(max(qx, 0), max(qy, 0))
            gap = (far + min(max(qx, qy), 0) - rc) * k
            if gap > -1.5:
                n = (max(qx, 0) / far, max(qy, 0) / far) if far > 1e-4 else (1, 0) if qx > qy else (0, 1)
                x -= math.copysign(n[0], sx) * (gap + 1.5)
                y -= math.copysign(n[1], sy) * (gap + 1.5)
        return bilinear(CODED, x - 0.5, y - 0.5, c, *box)

    rgb = []
    for c, shift, f in zip(range(3), (base * (1 + 0.42 * disp) + prism, base, base * (1 - 0.42 * disp) - prism), (1 + 0.08 * disp, 1, 1 - 0.08 * disp)):
        rgb.append(sum(wt * sample(gx + 0.5 - ux * shift + (ux * a - uy * b) * f, gy + 0.5 - uy * shift + (uy * a + ux * b) * f, c) for a, b, wt in taps))
    tint = [encode(v) for v in tint]
    pure = clamp((max(tint) - min(tint)) / max(tint) * 1.35, 0, 0.92)
    phase = math.atan2(dy, dx) * 0.15915494 + 0.26 * u + 0.09 * seed
    irid = [sat(0.68 + 0.32 * math.cos(2 * math.pi * (phase + o))) for o in (0, 0.33, 0.67)]
    col = [mix(i, mix(c, i, 0.1), pure) for i, c in zip(irid, tint)]
    scale = mix(0.54, 0.92, pure)
    glow = clamp(rim * wide * ts * 0.62 * scale + amt * ts * 0.24 * scale, 0, 0.85)
    ridge = 0.4 + 0.6 * min(ts, 1)
    shade, glint = sat(curve) * amt * 0.038 * ridge, exp(-u * u * 3.5) * amt * 0.028 * ridge
    bezel = exp(-inside / (2 * k)) * wide * 0.2 * min(ts + 0.25, 1) if card else 0
    warm = (1, 0.97, 0.98)
    light = [sat((v * (1 - shade) + glint) * mix(1, 0.32 + 0.68 * c, glow)) for v, c in zip(rgb, col)]
    dark = [1 - (1 - v) * (1 - clamp(c * glow * 0.7 + s * (glint * 1.3 + bezel), 0, 0.9)) for v, c, s in zip(rgb, col, warm)]
    out = [mix(a, b, lm) for a, b in zip(dark, light)]
    env = sat(amt * 1.12 + rim * wide * 0.68) * speckle
    if env > 0.008:
        best = 0
        for s, cell in enumerate((19, 31)):
            i, j = floor(lx / cell), floor(ly / cell)
            hh = wang(i * 73856093 & M ^ j * 19349663 & M ^ (int(seed * 313) + 29 + s * 83492791 & M))
            if u01(hh) > 0.22:
                continue
            r = lambda n: u01(wang(hh ^ n))
            d_px = math.hypot(lx - i * cell - 2.6 - (cell - 5.2) * r(0x517CC1B7), ly - j * cell - 2.6 - (cell - 5.2) * r(0x27D4EB2F)) * k
            dot = (0.46 + 0.56 * r(0x9E3779B9)) * pk * 1.15
            if d_px <= dot + 0.7:
                tw = 0.48 + 0.52 * (0.5 + 0.5 * math.sin(t * (4.4 + 3.6 * r(0x13579BDF)) + r(0x2468ACE1) * 6.2831853))
                best = max(best, (1 - step(dot - 0.48, dot + 0.52, d_px)) * tw)
        if best > 0.004:
            m = clamp(best * env * mix(0.84, 0.62, lm), 0, 0.9)
            out = [mix(o, mix(mix(c, s, 0.7), mix(g, 0.16 * c, 0.35), lm), m) for o, c, s, g in zip(out, col, warm, (0.12, 0.13, 0.15))]
    return [decode(sat(mix(o, sat(v), cover) + (ig - 0.5) * 0.75 / 255)) for o, v in zip(CODED[gy][gx], out)] + scene[gy][gx][3:]


def bend(gx, gy, k, rect, wave, alpha):
    ox, oy, radius, bw, strength, refract, disp, _ = wave
    rx, ry, w, h = [v * k for v in rect]
    if not (floor(rx) <= gx < math.ceil(rx + w) and floor(ry) <= gy < math.ceil(ry + h)):
        return None
    vx, vy = gx + 0.5 - rx - w * ox, gy + 0.5 - ry - h * oy
    r = math.hypot(vx, vy)
    d = (r / max(w, h) - radius) / bw
    if abs(d) > 3 or r == 0:
        return None
    crest = strength * alpha * exp(-d * d)
    ux, uy = [v / r * refract * k * 0.5 * crest for v in (vx, vy)]
    s = math.sin(d * 1.85)
    pick = lambda c, off: bilinear(scene, gx - ux * (s + off), gy - uy * (s + off), c, 0, 0, W - 1, H - 1)
    return [v * (1 + 0.08 * crest) for v in (pick(0, disp * 0.14), pick(1, 0), pick(2, -disp * 0.14))] + [pick(3, 0)]


seen = set()
for row in open(sys.argv[1] + "/out.txt"):
    name, n, *words = row.split()
    n = int(n)
    got = [struct.unpack("<d", struct.pack("<Q", int(v)))[0] for v in words]
    assert len(got) == W * H * n
    worst, hit = 0, 0
    for y in range(H):
        for x in range(W):
            if name == "card":
                made = frosted(x, y, 1.5, (3.3, 2.1, 52, 34), (0.3, 0.6, 0.35, 0.2, 1.1, 9, 1.2, 6), (1.1, 1.2, 0.6, 0.2, 4), (0.8, 0.1, 0.2), 2.5, 0.9)
            elif name == "open":
                made = frosted(x, y, 2, (0, 0, 45, 30), (0.5, 0.5, 0.2, 0.1, 0.7, 14, 0, 0), (0.5, 0, 0, 0, 2), (decode(0.96), decode(0.95), 1), 1, 1)
            else:
                made = bend(x, y, 2, (4, 3, 38, 25), (0.4, 0.7, 0.3, 0.12, 1.3, 11, 1.8, 0), 0.8)
            hit += made is not None
            at = (y * W + x) * n
            worst = max([worst] + [abs(a - b) for a, b in zip(got[at:at + n], made or scene[y][x])])
    seen.add(name)
    print("stampwave %-4s off by at most %.1e over %d pixels" % (name, worst, hit))
    assert worst < (1e-12 if name == "bend" else 5e-6) and hit > 500, name
assert len(seen) == 3
