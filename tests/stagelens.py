"""Films the small frame of stagelens.vel again, straight from the shaders of
Bloodshot's mac/lens_mac.m."""
import array
import math
import sys

W, H = 64, 36
stage = sys.argv[1]
DARK = (0.0030353, 0.0030353, 0.0036765)


def load(name):
    a = array.array("d")
    with open(f"{stage}/{name}.bin", "rb") as f:
        a.frombytes(f.read())
    assert len(a) == W * H * 3
    return a


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


src, got = load("plain"), load("filmed")
pitch, yaw, roll = (math.radians(d) for d in (-13.0, 12.0, -7.5))
zoom, fu, fv, su, sv, f, band, slope, vig, sheen = 0.9, 0.7, 0.7, 0.7, 0.7, 1.9, 0.065, 2.8, 0.28, 0.5
bokeh = min(300.0 * H / 1080.0, 96.0)
asp = W / H


def times(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


rx = [[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]]
ry = [[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]]
rz = [[math.cos(roll), -math.sin(roll), 0], [math.sin(roll), math.cos(roll), 0], [0, 0, 1]]
m = times(rz, times(ry, rx))
U, V, N = ([m[i][j] for i in range(3)] for j in range(3))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def texel(x, y):
    x, y = int(clamp(x, 0, W - 1)), int(clamp(y, 0, H - 1))
    o = (y * W + x) * 3
    return src[o:o + 3]


def keys(t):
    return (((-0.5 * t + 1) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1, ((-1.5 * t + 2) * t + 0.5) * t, (0.5 * t - 0.5) * t * t)


def catmull(px, py):
    x, y = math.floor(px - 0.5), math.floor(py - 0.5)
    kx, ky = keys(px - 0.5 - x), keys(py - 0.5 - y)
    out = [0.0] * 3
    for j in range(4):
        for i in range(4):
            c = texel(x + i - 1, y + j - 1)
            for k in range(3):
                out[k] += c[k] * kx[i] * ky[j]
    return [max(v, 0.0) for v in out]


mid = []
for y in range(H):
    for x in range(W):
        d = [((x + 0.5) / W - su) * asp, (y + 0.5) / H - sv, f]
        dn = dot(d, N)
        t = f * N[2] / dn
        r = [d[0] * t, d[1] * t, d[2] * t - f]
        a, b = dot(r, U), dot(r, V)
        px, py = (fu + a / (asp * zoom)) * W, (fv + b / zoom) * H
        coc = clamp((abs(r[2]) - band) * slope) * bokeh
        edge = clamp(min(px, W - px, py, H - py) * zoom / max(t, 0.05) + 0.5)
        col = list(DARK)
        if edge > 0:
            c = catmull(px, py)
            s = (a * 0.62 + b * 0.78 + 0.18) / 0.34
            col = [DARK[k] + (c[k] - DARK[k]) * edge + sheen * 0.16 * math.exp(-s * s) * edge for k in range(3)]
        mid.append(col + [coc])

mips = [(W, H, mid)]
while len(mips) < 7:
    w, h, a = mips[-1]
    w2, h2 = max(w // 2, 1), max(h // 2, 1)
    o = []
    for y in range(h2):
        for x in range(w2):
            q = [a[min(y * 2 + j, h - 1) * w + min(x * 2 + i, w - 1)] for j in range(2) for i in range(2)]
            o.append([sum(v[k] for v in q) / 4 for k in range(4)])
    mips.append((w2, h2, o))


def bilinear(level, u, v):
    w, h, a = mips[level]
    x, y = u * w - 0.5, v * h - 0.5
    i, j = math.floor(x), math.floor(y)
    fx, fy = x - i, y - j
    out = [0.0] * 4
    for q, ky in ((j, 1 - fy), (j + 1, fy)):
        for p, kx in ((i, 1 - fx), (i + 1, fx)):
            t = a[int(clamp(q, 0, h - 1)) * w + int(clamp(p, 0, w - 1))]
            for k in range(4):
                out[k] += t[k] * kx * ky
    return out


golden = math.pi * (3 - math.sqrt(5))
worst = {"exact": 0.0, "wide": 0.0}
counts = {"exact": 0, "wide": 0}
for y in range(H):
    for x in range(W):
        c0 = mid[y * W + x]
        R = c0[3]
        col = c0[:3]
        if R >= 0.5:
            spacing = R * 0.2215567
            lod = 0.0 if spacing <= 1 else clamp(math.log2(spacing), 0, 6)
            total = 1.0
            for i in range(64):
                d = math.sqrt((i + 0.5) / 64)
                u = (x + 0.5 + R * d * math.cos(i * golden)) / W
                v = (y + 0.5 + R * d * math.sin(i * golden)) / H
                low = int(lod)
                a, b = bilinear(low, u, v), bilinear(min(low + 1, 6), u, v)
                s = [p + (q - p) * (lod - low) for p, q in zip(a, b)]
                t = clamp((s[3] - R * d + 1) / 2)
                k = t * t * (3 - 2 * t)
                col = [p + q * k for p, q in zip(col, s)]
                total += k
            col = [v / total for v in col]
        q = math.hypot(((x + 0.5) / W - 0.5) * asp, (y + 0.5) / H - 0.5) / (math.hypot(asp, 1) / 2)
        t = clamp((q - 0.3) / 0.78)
        k = t * t * (3 - 2 * t)
        o = (y * W + x) * 3
        kind = "wide" if R >= 6 else "exact"
        counts[kind] += 1
        for i in range(3):
            worst[kind] = max(worst[kind], abs(col[i] * (1 - vig * k * k) - got[o + i]))
print(worst, counts)
assert worst["exact"] < 1e-9, "the lens strays from the shader"
assert worst["wide"] < 0.05, "a wide blur strays from the shader"
assert min(counts.values()) > 200
