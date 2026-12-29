"""SSIM and color distances again, from their definitions."""
import sys
from math import atan2, cos, degrees, exp, hypot, radians, sin, sqrt
from pathlib import Path

stage = Path(sys.argv[1])


def pixels(name):
    d = (stage / name).read_bytes()
    return [tuple(d[i:i + 3]) for i in range(0, len(d), 3)]


def ssim(a, b, w):
    h = len(a) // w
    y = lambda p: 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    a, b = list(map(y, a)), list(map(y, b))

    def one(places, weight):
        s = sum(weight)
        mx = sum(k * a[i] for i, k in zip(places, weight)) / s
        my = sum(k * b[i] for i, k in zip(places, weight)) / s
        vx = sum(k * (a[i] - mx) ** 2 for i, k in zip(places, weight)) / s
        vy = sum(k * (b[i] - my) ** 2 for i, k in zip(places, weight)) / s
        c = sum(k * (a[i] - mx) * (b[i] - my) for i, k in zip(places, weight)) / s
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        return (2 * mx * my + c1) * (2 * c + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))

    if w < 11 or h < 11:
        return one(range(w * h), [1.0] * (w * h))
    weight = [exp(-((i - 5) ** 2 + (j - 5) ** 2) / (2 * 1.5 ** 2)) for j in range(11) for i in range(11)]
    v = [one([(r + j) * w + c + i for j in range(11) for i in range(11)], weight) for r in range(h - 10) for c in range(w - 10)]
    return sum(v) / len(v)


def lab(p):
    r, g, b = [c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in p]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def de00(p, q):
    (l1, a1, b1), (l2, a2, b2) = p, q
    cm = (hypot(a1, b1) + hypot(a2, b2)) / 2
    g = 0.5 * (1 - sqrt(cm ** 7 / (cm ** 7 + 25 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    c1, c2 = hypot(a1, b1), hypot(a2, b2)
    h1 = degrees(atan2(b1, a1)) % 360 if c1 else 0
    h2 = degrees(atan2(b2, a2)) % 360 if c2 else 0
    dh = 0 if c1 * c2 == 0 else (h2 - h1 + 180) % 360 - 180
    if c1 * c2 == 0:
        hm = h1 + h2
    elif abs(h1 - h2) <= 180:
        hm = (h1 + h2) / 2
    else:
        hm = (h1 + h2 + (360 if h1 + h2 < 360 else -360)) / 2
    dH = 2 * sqrt(c1 * c2) * sin(radians(dh / 2))
    lm, cm = (l1 + l2) / 2, (c1 + c2) / 2
    t = 1 - .17 * cos(radians(hm - 30)) + .24 * cos(radians(2 * hm)) + .32 * cos(radians(3 * hm + 6)) - .2 * cos(radians(4 * hm - 63))
    rt = -sin(radians(60 * exp(-((hm - 275) / 25) ** 2))) * 2 * sqrt(cm ** 7 / (cm ** 7 + 25 ** 7))
    dl = (l2 - l1) / (1 + .015 * (lm - 50) ** 2 / sqrt(20 + (lm - 50) ** 2))
    dc = (c2 - c1) / (1 + .045 * cm)
    dH /= 1 + .015 * cm * t
    return sqrt(dl ** 2 + dc ** 2 + dH ** 2 + rt * dc * dH)


def percentile(v, q):
    v = sorted(v)
    at = q * (len(v) - 1)
    i = int(at)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (at - i)


worst = 0.0
for line in (stage / "out.txt").read_text().splitlines():
    name, *got = line.split()
    a, b, w = (pixels("a.rgb"), pixels("b.rgb"), 47) if name == "large" else (pixels("c.rgb"), pixels("d.rgb"), 8)
    d76 = [sqrt(sum((x - y) ** 2 for x, y in zip(lab(p), lab(q)))) for p, q in zip(a, b)]
    d00 = [de00(lab(p), lab(q)) if p != q else 0.0 for p, q in zip(a, b)]
    want = [ssim(a, b, w), sum(d76) / len(a), percentile(d76, .95), sum(d00) / len(a), percentile(d00, .95), max(d00)]
    for g, x in zip(map(float, got), want):
        worst = max(worst, abs(g - x))
        assert abs(g - x) < 1e-8, "%s: got %r, expected %r" % (name, g, x)
print("largest difference", worst)
