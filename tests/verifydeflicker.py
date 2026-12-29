"""Filter the small clip again from the definition: no ring, no tables, direct box blurs."""
import math
import sys
from pathlib import Path

stage = Path(sys.argv[1])
W, H, N = 40, 30, 6
data = (stage / "in.rgb").read_bytes()
size = W * H * 3
dec = lambda v: v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
lin = [dec(i / 255) for i in range(256)]


def enc(v):
    v = min(max(v, 0), 1)
    s = v * 12.92 if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
    return math.floor(s * 255 + 0.5)


def box(p, w, h, r):
    c = lambda v, n: min(max(v, 0), n - 1)
    return [sum(p[c(y + j, h) * w + c(x + i, w)] for j in range(-r, r + 1) for i in range(-r, r + 1)) / (2 * r + 1) ** 2
            for y in range(h) for x in range(w)]


def radii(sigma, limit):
    w = int(math.sqrt(4 * sigma ** 2 + 1))
    w -= w % 2 == 0
    m = min(max(math.floor((12 * sigma ** 2 - 3 * w * w - 12 * w - 9) / (-4 * w - 4) + 0.5), 0), 3)
    return [min((w - 1) // 2 + (i >= m), limit) for i in range(3)]


def run(area, feather, strength, blend, gain, guard, radius=2, sigma=5.0, cut=4):
    x0, y0, x1, y1 = area or (0, 0, W, H)
    pad = math.ceil(sigma * 3)
    gx, gy = max(x0 - pad, 0), max(y0 - pad, 0)
    gw, gh = min(x1 + pad, W) - gx, min(y1 + pad, H) - gy
    scale, s = 1, sigma
    while scale < 16 and s >= 4 and gw // (scale * 2) >= 2 and gh // (scale * 2) >= 2:
        scale, s = scale * 2, s / 2
    cw, ch = -(-gw // scale), -(-gh // scale)
    frames = [[lin[v] for v in data[t * size:(t + 1) * size]] for t in range(N)]
    copies = []
    for f in frames:
        planes = []
        for c in range(3):
            p = []
            for y in range(ch):
                for x in range(cw):
                    cells = [f[(j * W + i) * 3 + c] for j in range(gy + y * scale, min(gy + (y + 1) * scale, gy + gh))
                             for i in range(gx + x * scale, min(gx + (x + 1) * scale, gx + gw))]
                    p.append(sum(cells) / len(cells))
            for r in radii(s, max(cw, ch)):
                p = box(p, cw, ch, r)
            planes.append(p)
        copies.append(planes)

    def trust(d):
        l = 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2]
        k = max(abs(l), *(abs(v - l) for v in d))
        u = min(max((k - guard) / guard, 0), 1)
        return 1 - u * u * (3 - 2 * u)

    def sample(p, u, v):
        u, v = min(max(u, 0), cw - 1), min(max(v, 0), ch - 1)
        i, j = int(u), int(v)
        a, b = u - i, v - j
        i1, j1 = min(i + 1, cw - 1), min(j + 1, ch - 1)
        return (p[j * cw + i] * (1 - a) + p[j * cw + i1] * a) * (1 - b) + (p[j1 * cw + i] * (1 - a) + p[j1 * cw + i1] * a) * b

    def patch(f, x, y):
        cells = [(j * W + i) * 3 for j in range(max(y - 1, 0), min(y + 2, H)) for i in range(max(x - 1, 0), min(x + 2, W))]
        return [sum(f[k + c] for k in cells) / len(cells) for c in range(3)]

    out = bytearray(data)
    for t in range(N):
        near = [f for f in range(max(t - radius, 0), min(t + radius + 1, N)) if (f < cut) == (t < cut)]
        weight = {f: math.exp(-0.5 * ((f - t) / max(radius / 2, 0.85)) ** 2) for f in near}
        calm = [[], [], []]
        for i in range(cw * ch):
            w = {f: weight[f] * (trust([copies[f][c][i] - copies[t][c][i] for c in range(3)]) if guard and f != t else 1) for f in near}
            for c in range(3):
                calm[c].append(sum(w[f] * copies[f][c][i] for f in near) / sum(w.values()))
        for y in range(y0, y1):
            for x in range(x0, x1):
                amount = 1
                if area and feather:
                    u = min((min(x - x0, x1 - 1 - x, y - y0, y1 - 1 - y) + 0.5) / feather, 1)
                    amount = u * u * (3 - 2 * u)
                k = (y * W + x) * 3
                own = patch(frames[t], x, y) if guard else None
                w = {f: weight[f] * (trust([a - b for a, b in zip(patch(frames[f], x, y), own)]) if guard and f != t else 1) for f in near}
                for c in range(3):
                    at = (x - gx + 0.5) / scale - 0.5, (y - gy + 0.5) / scale - 0.5
                    ratio = sample(calm[c], *at) / max(sample(copies[t][c], *at), 1e-4)
                    v = frames[t][k + c] * (1 + (min(max(ratio, 1 / gain), gain) - 1) * strength * amount)
                    m = sum(w[f] * frames[f][k + c] for f in near) / sum(w.values())
                    out[t * size + k + c] = enc(v + (m - v) * blend * amount)
    return out


for name, want in (("plain", run((3, 2, 37, 27), 6, 0.9, 0.2, 1.8, 0)), ("guarded", run(None, 0, 1.0, 0.3, 3.0, 0.03))):
    got = (stage / (name + ".rgb")).read_bytes()
    assert want != data and len(got) == len(want)
    off = sum(p != q for p, q in zip(got, want))
    assert off == 0, (name, off)
print("both clips agree in every byte")
