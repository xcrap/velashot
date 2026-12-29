"""Works out what each painter should give, pixel by pixel, from the shaders of
Bloodshot's pkg/ui, by brute force."""
import array
import math
import sys

W, H = 64, 48
stage = sys.argv[1]
RED, BLUE, GREEN = (0.8, 0.1, 0.2), (0.1, 0.3, 0.9), (0.2, 0.9, 0.1)


def load(name):
    a = array.array("d")
    with open(f"{stage}/{name}.raw", "rb") as f:
        a.frombytes(f.read())
    assert len(a) == W * H * 4, name
    return a


def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def compare(name, want, tolerance):
    got = load(name)
    worst, at, total = 0.0, None, 0.0
    for y in range(H):
        for x in range(W):
            w = want(x, y)
            total += w[3]
            for k in range(4):
                e = abs(got[(y * W + x) * 4 + k] - w[k])
                if e > worst:
                    worst, at = e, (x, y, k, got[(y * W + x) * 4 + k], w[k])
    assert total > 20, f"{name} is empty"
    assert worst <= tolerance, f"{name}: off by {worst} at {at}"
    print(f"{name}: {worst:.2e}")


def overlap(a0, a1, b0, b1):
    return max(min(a1, b1) - max(a0, b0), 0.0)


def ink(c, a, k):
    return (c[0] * a * k, c[1] * a * k, c[2] * a * k, a * k)


def bordered(fill, fa, edge, ba, full, inside):
    ring = clamp(full - inside)
    hold = full - ring * ba
    return tuple(edge[i] * ba * ring + fill[i] * fa * hold for i in range(3)) + (ba * ring + fa * hold,)


def sdf(px, py, hw, hh, r, p=2.0):
    qx, qy = abs(px) - hw + r, abs(py) - hh + r
    if qx > 0 and qy > 0:
        return (qx ** p + qy ** p) ** (1 / p) - r
    return max(qx, qy) - r


def box(x0, y0, w, h, r, bw, fill, fa, edge, ba, squircle=False):
    p = 2.0
    if squircle:
        u = clamp((r / (min(w, h) / 2) - 0.55) / 0.4)
        p = 2.7 + (2.0 - 2.7) * u * u * (3 - 2 * u)

    def want(x, y):
        px, py = x + 0.5 - x0 - w / 2, y + 0.5 - y0 - h / 2
        if r > 0 and abs(px) > w / 2 - r and abs(py) > h / 2 - r:
            d = sdf(px, py, w / 2, h / 2, r, p)
            full, inside = clamp(0.5 - d), clamp(0.5 - d - bw)
        else:
            full = overlap(x, x + 1, x0, x0 + w) * overlap(y, y + 1, y0, y0 + h)
            inside = overlap(x, x + 1, x0 + bw, x0 + w - bw) * overlap(y, y + 1, y0 + bw, y0 + h - bw)
        return bordered(fill, fa, edge, ba, full, inside)

    return want


compare("sharp", box(10.3, 8.6, 30.45, 20.2, 0, 2.25, RED, 0.7, BLUE, 0.5), 1e-9)
compare("round", box(10.3, 8.6, 30.45, 26.2, 8.0, 1.5, RED, 0.7, BLUE, 0.5), 1e-9)
compare("squircle", box(7, 6, 48, 36, 13.0, 1.0, RED, 1.0, BLUE, 0.8, True), 5e-4)


def shade(x0, y0, w, h, r, blur, dy, alpha):
    s = blur / 2
    k = 1 / (math.sqrt(2) * s)

    def want(x, y):
        px, py = x + 0.5 - x0 - w / 2, y + 0.5 - y0 - h / 2 - dy
        hw, hh = w / 2, h / 2
        if r == 0:
            a = 0.25 * (math.erf((hw - px) * k) + math.erf((hw + px) * k)) * (math.erf((hh - py) * k) + math.erf((hh + py) * k))
        else:
            qx, qy = abs(px) - hw + r, abs(py) - hh + r
            d = math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - r
            base = 0.5 * (1 - math.erf(d * k))
            arc = base * 2 / 3 + (0.5 * (1 - math.erf((d + 3 * s * s / (2 * r)) * k))) / 3
            if qx > 0 and qy > 0:
                t = 1.0
            elif qy > 0:
                t = clamp(0.5 + qx * 0.5 / s)
            elif qx > 0:
                t = clamp(0.5 + qy * 0.5 / s)
            else:
                t = 0.0
            a = base + (arc - base) * t
        a = clamp(a) * alpha
        return (0, 0, 0, a if a > 0.0005 else 0)

    return want


compare("shadow", shade(18, 12, 28, 20, 7.0, 10.0, 3.0, 0.6), 6e-4)
compare("square", shade(18, 12, 28, 20, 0.0, 9.0, 2.0, 0.5), 6e-4)


def under(x, y):
    s = shade(12, 8, 40, 30, 6.0, 6.0, 2.0, 0.6)(x, y)[3]
    b = box(12, 8, 40, 30, 6.0, 0, RED, 1.0, BLUE, 0, True)(x, y)
    return tuple(b[k] for k in range(3)) + (b[3] + s * (1 - b[3]),)


compare("under", under, 1e-3)


def slope(x, y):
    u = clamp((x + 0.5 - 6.5) / 40)
    full = clamp(0.5 - sdf(x + 0.5 - 26.5, y + 0.5 - 20, 20, 15, 6))
    a = tuple(v * 0.9 for v in RED) + (0.9,)
    b = tuple(v * 0.2 for v in BLUE) + (0.2,)
    return tuple((p + (q - p) * u) * full for p, q in zip(a, b))


compare("slope", slope, 1e-9)


def pool(x, y):
    d2 = ((x + 0.5 - 29) / 25) ** 2 + ((y + 0.5 - 22) / 18) ** 2
    if d2 >= 1:
        return (0, 0, 0, 0)
    k = 0.5 / 0.45 ** 2
    f = (math.exp(-k * d2) - math.exp(-k)) / (1 - math.exp(-k)) * (1 - d2)
    return ink(RED, 0.8, f) if f * 0.8 > 0.0005 else (0, 0, 0, 0)


compare("pool", pool, 5e-4)


# A stroke by many samples along its length.
def curve(points, half, s0, s1, color, alpha, dash=None, butt=False):
    n = 6000  # a sample every hundredth of a pixel, worth 0.015 of coverage
    raw = [points(i / n) for i in range(n + 1)]
    length = [0.0]
    for a, b in zip(raw, raw[1:]):
        length.append(length[-1] + math.dist(a, b))
    total = length[-1]
    if butt:
        kept = list(zip(raw, length))
    else:
        kept = [(p, l) for p, l in zip(raw, length) if s0 * total <= l <= s1 * total]

    def want(x, y):
        px, py = x + 0.5, y + 0.5
        best, along, where = 1e9, 0.0, None
        for (qx, qy), l in kept:
            d = (qx - px) ** 2 + (qy - py) ** 2
            if d < best:
                best, along, where = d, l, (qx, qy)
        d = math.sqrt(best)
        k = clamp((half + 0.375 - d) / 0.75)
        if butt:
            for end, other in ((0, 1), (-1, -2)):
                if where == raw[end]:
                    dx, dy = raw[end][0] - raw[other][0], raw[end][1] - raw[other][1]
                    if (px - raw[end][0]) * dx + (py - raw[end][1]) * dy > 0:
                        k = 0
        if dash and (along / dash[0]) % 1 > dash[1]:
            k = 0
        return ink(color, alpha, k) if k * alpha > 0.0005 else (0, 0, 0, 0)

    return want


def straight(t):
    return (8 + 44 * t, 9 + 28.5 * t)


def bend(t):
    u = 1 - t
    return (u * u * 6 + 2 * u * t * 20 + t * t * 58, u * u * 40 - 2 * u * t * 10 + t * t * 34)


compare("line", curve(straight, 2.5, 0.1, 0.8, RED, 0.9), 0.015)
compare("cut", curve(straight, 3.0, 0, 1, RED, 0.9, butt=True), 0.015)
compare("bend", curve(bend, 1.5, 0.2, 0.85, BLUE, 1.0), 0.015)


# At a dash the sampled length may fall on the other side of the edge.
def check_dashes():
    got, want = load("dashed"), curve(bend, 1.5, 0, 1, BLUE, 1.0, (9.0, 0.6), True)
    bad = sum(abs(got[(y * W + x) * 4 + 3] - want(x, y)[3]) > 0.02 for y in range(H) for x in range(W))
    assert bad <= 3, f"dashed: {bad} pixels differ"
    print(f"dashed: {bad} pixels at a dash end")


check_dashes()
compare("arc", curve(lambda t: (32 + 15 * math.cos(-0.6 + 3.5 * t), 24 + 15 * math.sin(-0.6 + 3.5 * t)), 2.0, 0, 1, BLUE, 0.6), 0.015)


def three(x, y):
    a, b, c = (6, 5), (56, 14), (22, 44)
    p = (x + 0.5, y + 0.5)

    def side(q, r, s):
        return (r[0] - q[0]) * (s[1] - q[1]) - (r[1] - q[1]) * (s[0] - q[0])

    area = side(a, b, c)
    d = min(side(a, b, p) / math.dist(a, b), side(b, c, p) / math.dist(b, c), side(c, a, p) / math.dist(c, a))
    k = clamp(0.5 + d)
    if k <= 0.0005:
        return (0, 0, 0, 0)
    wa, wc = max(side(b, c, p) / area, 0), max(side(a, b, p) / area, 0)
    wb = max(1 - wa - wc, 0)
    n = wa + wb + wc
    inks = [tuple(v * m for v in t) + (m,) for t, m in ((RED, 1.0), (BLUE, 0.5), (GREEN, 1.0))]
    return tuple((inks[0][i] * wa + inks[1][i] * wb + inks[2][i] * wc) / n * k for i in range(4))


compare("three", three, 1e-9)


def photo(x, y):
    if not (7 <= x < 57 and 6 <= y < 42):
        return (0, 0, 0, 0)

    def texel(i, j):
        n = j * 5 + i
        a = (n % 4 + 1) * 0.25
        return ((n % 5) * 0.2 * a, (n % 3) * 0.4 * a, (n % 7) * 0.15 * a, a)

    u, v = clamp((x - 6.5) / 10 - 0.5, 0, 4), clamp((y - 5.5) / 12 - 0.5, 0, 2)
    i, j = int(u), int(v)
    f, g = u - i, v - j
    i1, j1 = min(i + 1, 4), min(j + 1, 2)
    return tuple(0.75 * ((texel(i, j)[k] * (1 - f) + texel(i1, j)[k] * f) * (1 - g) + (texel(i, j1)[k] * (1 - f) + texel(i1, j1)[k] * f) * g) for k in range(4))


compare("photo", photo, 3e-5)
compare("inside", box(10.5, 9, 36, 28, 9.0, 0, RED, 1.0, BLUE, 0), 1e-9)


def nested(x, y):
    """The part of a pixel in both boxes: rounded corners by distance, sides by area."""
    a, lx, ly, hx, hy = 1.0, x, y, x + 1, y + 1
    for x0, y0, w, h, r in ((8.25, 7.5, 48.0, 34.0, 11.0), (12.6, 7.5, 60.0, 25.2, 6.0)):
        px, py = x + 0.5 - x0 - w / 2, y + 0.5 - y0 - h / 2
        if abs(px) > w / 2 - r and abs(py) > h / 2 - r:
            a = min(a, clamp(0.5 - sdf(px, py, w / 2, h / 2, r)))
        if not (abs(px) > w / 2 - r and abs(py) > h / 2 - r):
            lx, ly, hx, hy = max(lx, x0), max(ly, y0), min(hx, x0 + w), min(hy, y0 + h)
        elif overlap(x, x + 1, x0, x0 + w) * overlap(y, y + 1, y0, y0 + h) == 0:
            a = 0.0
    a *= max(hx - lx, 0) * max(hy - ly, 0)
    return ink(RED, 1.0, a)


compare("nested", nested, 1e-9)
