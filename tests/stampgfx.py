"""tests/stampgfx.vel's pictures from the kernels in src/shading/stamps/shader_gfx.blood."""
import math
import struct
import sys

M, exp = 0xFFFFFFFF, math.exp
sat = lambda x: max(0.0, min(1.0, x))
mix = lambda a, b, t: a + (b - a) * t
fract = lambda x: x - math.floor(x)
line = lambda d, w: sat(d + 0.5 + 0.5 * w) - sat(d + 0.5 - 0.5 * w)
axis = lambda x, y, a: (x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a))
W, H, K = 70, 50, 2
RECT = (1.3, 0.8, 32, 23.5)
SX, SY = RECT[2] * K, RECT[3] * K
TINT = (0.9, 0.3, 0.1)


def step(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def stir(x):
    x = (x ^ x >> 16) * 0x7FEB352D & M
    x = (x ^ x >> 15) * 0x846CA68B & M
    return x ^ x >> 16


part = lambda h: (h >> 8) / 2 ** 24
edge = lambda x, y, sx, sy, a: 1 - step(a, 1, max(abs(x) / sx, abs(y) / sy) * 2)


def orb(x, y, *_):
    glow, squash, angle, metal, rim = 0.8, 0.6, 0.7, 0.4, 1.3
    radius = max(0.5, min(SX, SY) * 0.318)
    s = 2 ** (squash * 0.52)
    ax, ay = s * radius, radius / s
    q = axis(x, y, angle)
    q = q[0] / ax, q[1] / ay
    rho = math.hypot(*q)
    sd = (rho - 1) * max(rho, 0.001) / max(math.hypot(q[0] / ax, q[1] / ay), 1e-6)
    body = sat(0.5 - sd)
    shadow = 0.62 * exp(-((x / radius - 0.1) / 0.79) ** 2 - ((y / radius - 0.96) / 0.15) ** 2)
    rimmed = edge(x, y, SX, SY, 0.91)
    light = [t * 0.1 * exp(-max(sd, 0) * 8 / radius) * (1 - body) * rimmed for t in TINT]
    if body > 0:
        nx, ny = axis(*q, -angle)
        nz = math.sqrt(sat(1 - q[0] ** 2 - q[1] ** 2))
        lam = sat(-0.48 * nx - 0.72 * ny + 0.5 * nz)
        fres = (1 - nz) ** 2.4 * rim
        pool = exp(-((nx - 0.24) * 1.65) ** 2 - ((ny - 0.57) * 3.1) ** 2) * (1 - metal)
        u, v = axis(nx + 0.36, ny + 0.54, -0.52)
        spec = exp(-(u * 3.4) ** 2 - (v * 7.9) ** 2)
        strip = exp(-((ny + 0.18 + 0.24 * nx) * 13) ** 2) * metal
        bounce = exp(-((rho - 0.86) * 19) ** 2) * sat(ny + 0.24 * nx)
        for i, t in enumerate(TINT):
            base = t * (0.042 + 0.64 * lam + 0.28 * nz * nz + 1.45 * pool)
            base += mix(1, t, metal * 0.77) * (1.8 * spec + 0.42 * strip + 0.34 * bounce)
            base += (t + 0.48) * fres * (0.56 + lam) + t * spec * 0.72
            light[i] += body * base
    gain = glow * 0.9
    return [v * gain for v in light], (body + (1 - body) * shadow * rimmed) * sat(gain)


def comet(x, y, gx, gy, sign=-1, e=1.4, taper=0.8, dither=0.5, glow=1.2, alpha=0.8, sx=SX, sy=SY):
    back = 0.4 * sx - sign * x
    age = sat(back / (0.9 * sx))
    radius = max(0.45, min(sy, sx * 0.52) * 0.087)
    width = radius * max(1 - age, 1e-5) ** taper
    d = math.hypot(min(back, 0), y)
    hot = exp(-(back ** 2 + y ** 2) / radius ** 2)
    fuzz = dither * (fract(52.9829189 * fract(0.06711056 * gx + 0.00583715 * gy)) - 0.5)
    ribbon = line(d + fuzz * min(width, 1), 2 * width)
    sheath = exp(-d / max(0.32, 1.05 * width)) * (1 + fuzz * 0.35)
    core = exp(-(d / max(0.35, width * 0.36)) ** 2)
    k = e * alpha * exp(-3.5 * age) * (1 - step(0.78, 1, age)) * edge(x, y, sx, sy, 0.8)
    return [k * (t * (ribbon * 0.66 + sheath * 0.54 * glow) + mix(t, 1, 0.32) * core * 0.68 + hot * 0.84) for t in TINT], 0


def aimed(x, y, gx, gy):
    x, y = x * 0.6 + y * 0.8, y * 0.6 - x * 0.8
    if abs(x) > 26 or abs(y) > 14:
        return None
    return comet(x, y, gx, gy, 1, 1.4, 1.5, 0, 0.7, 1, 52, 28)


def shock(x, y, *_):
    t, thick, split, sparks, zoom = 0.3, 1.1, 0.7, 0.8, 1.5
    scale, extent, r = K * zoom, min(SX, SY) / 2, math.hypot(x, y)
    radius = extent * (0.07 + 0.8 * t)
    d, w = r - radius, thick * scale
    light = [line(d + s * split * scale, w) * (c + 0.24) * 1.32 for s, c in zip((-1, 0, 1), TINT)]
    light = [v + c * (0.21 * exp(-abs(d) / max(w * 3.2, 1)) + 0.27 * exp(-7 * t - 3 * r / extent)) for v, c in zip(light, TINT)]
    if r > 1:
        lane = (math.atan2(y, x) * 0.159154943 + 0.5) * 192
        who = math.floor(lane) % 192 + struct.unpack("<I", struct.pack("<f", 7.0))[0] & M
        v = part(stir(who ^ 0x949A6535))
        across = (fract(lane) - mix(0.18, 0.82, part(stir(who ^ 0x3165B21D)))) * 0.032724924 * r
        head = radius + (v - 0.31) * extent * (0.08 + 0.48 * t)
        age = (head - r) / max(1, extent * (0.015 + 0.092 * v))
        spark = line(across, (0.38 + v) * scale) * sat(head - r + 0.5) * sat(1 - age) ** 2
        light = [v + (c + 0.51) * spark * sat((sparks - part(stir(who))) * 24) for v, c in zip(light, TINT)]
    k = step(0, 0.025, t) * (1 - t) ** 2 * (1 + 2.5 * t) * (1 - step(0.9, 1, r / extent)) * 0.9
    return [v * k for v in light], 0


def flare(x, y, *_):
    power, stretch, core, count, tilt, zoom = 1.3, 0.8, 1.4, 2.6, 0.2, 1.2
    qx, qy = map(abs, axis(x, y, tilt))
    radius = max(0.5, core * K * zoom)
    u, v = qx / (0.5 * SX * stretch), qy / radius
    total = line(qy, 0.31 * radius) + 0.45 * exp(-1.38 * v)
    for i in range(math.ceil(count)):
        total += sat(count - i) * line(qy - (0.73 + 0.63 * i) * radius, 0.14 * radius) * 0.31 / (1 + i) * exp(-u * i)
    d = math.hypot(qx, qy) / radius
    a = total * exp(-3.7 * u) * (1 - step(0.72, 1, u)) + 0.38 * exp(-0.51 * d)
    glint = line(min(map(abs, axis(x, y, tilt + 0.68))), 0.27 * radius) * exp(-0.33 * d) + 1.8 * exp(-d * d)
    k = power * 0.7 * edge(x, y, SX, SY, 0.81)
    return [k * (t * a + mix(t, 1, 0.85) * glint) for t in TINT], 0


seen = set()
for row in open(sys.argv[1] + "/out.txt"):
    name, n, *words = row.split()
    got = [struct.unpack("<d", struct.pack("<Q", int(v)))[0] for v in words]
    want = []
    for gy in range(H):
        for gx in range(W):
            a = (gy * W + gx) % 4 / 3 if n == "4" else 1
            c = [a * 0.1, a * 0.2, a * 0.1 * 3]
            x, y = gx + 0.5 - RECT[0] * K - SX / 2, gy + 0.5 - RECT[1] * K - SY / 2
            made = {"orb": orb, "comet": comet, "aimed": aimed, "shock": shock, "flare": flare}[name](x, y, gx, gy) if abs(x) <= SX / 2 and abs(y) <= SY / 2 else None
            if made and (made[1] > 0 or max(made[0]) >= 1e-4):
                c, a = [p * (1 - made[1]) + q for p, q in zip(c, made[0])], mix(a, 1, made[1])
            want += c + [a] if n == "4" else c
    assert len(got) == len(want), name
    worst = max(abs(a - b) for a, b in zip(got, want))
    seen.add(name)
    print("stampgfx %-5s off by at most %.1e" % (name, worst))
    assert worst < 1e-9, name
assert len(seen) == 5
