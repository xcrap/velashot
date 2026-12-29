"""Develop tests/gradetone.vel's plate from upstream's formulas and compare every channel.

Sources: src/linux/negative.c (develop), src/linux/trace/print.h and src/gpu/color_transfer_abi.h.
Curves come from the published AgX definition, not from the Vela tables.
"""
import colorsys
import math
import struct
import sys

sat = lambda x: min(1.0, max(0.0, x))
mul = lambda m, v: [sum(m[c][r] * v[c] for c in range(3)) for r in range(3)]
lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def smooth(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def legacy(c, slope):
    ins = [[0.84247906, 0.04232824, 0.04237565], [0.0784336, 0.87846864, 0.0784336], [0.07922375, 0.07916613, 0.87914297]]
    out = [[1.196879, -0.05289685, -0.05297164], [-0.09802088, 1.151903, -0.09804345], [-0.09902974, -0.09896118, 1.151074]]
    poly = [-0.00232, 0.1191, 0.4298, -6.868, 31.96, -40.14, 15.5]
    enc = [sat((math.log2(max(v, 1e-7)) + 12.47393) / 16.5) for v in mul(ins, c)]
    enc = [sat((v - 10 / 16.5) * slope + 10 / 16.5) for v in enc]
    return [sat(v) ** 2.2 for v in mul(out, [sum(k * v ** n for n, k in enumerate(poly)) for v in enc])]


def ocio(c, slope):
    ins = [[0.544812996, 0.140415538, 0.088811903], [0.373796137, 0.754143246, 0.178885106], [0.081390866, 0.105441215, 0.732302991]]
    out = [[1.964894029, -0.299309079, -0.164356444], [-0.856007909, 1.326391892, -0.238207402], [-0.10888612, -0.027082813, 1.402563846]]
    weights = [0.210351141, 0.64979777, 0.139851089]

    def curve(v):
        x = (math.log2(max(v, 1e-10)) + 10 - math.log2(0.18)) / 16.5
        x = (x - 10 / 16.5) * slope + 10 / 16.5
        s = 0.7151982862790444 if x >= 10 / 16.5 else -0.5656756066543746
        t = max(0.0, 2.4 * (x - 10 / 16.5) / s)
        return max(0.0, s * t / (1 + t ** 1.5) ** (2 / 3) + 0.18 ** (1 / 2.4)) ** 2.4

    log = mul(ins, [max(0.0, v) for v in c])
    y = [curve(v) for v in log]
    if max(y) - min(y) > 1e-12:
        # The standard library's HSV stands in for upstream's own hue code.
        before, (after, s, v) = colorsys.rgb_to_hsv(*log)[0], colorsys.rgb_to_hsv(*y)
        turn = (after - before + 0.5) % 1 - 0.5
        y = colorsys.hsv_to_rgb((before + 0.4 * turn) % 1, s, v)
    y = mul(out, y)
    low = min(y)
    if low < 0:
        dot = lambda c: sum(a * b for a, b in zip(c, weights))
        blend = lambda v, k: k + (v - k) * sat(v ** 0.08 if v > 0 else 0)
        base = dot(y)
        base = blend(base, 2 * base - low)
        y = [v - low for v in y]
        mine = blend(dot(y), 2 * dot(y))
        if mine > base:
            y = [v * base / mine for v in y]
    return [sat(v) for v in y]


def release(c):
    y = lum(c)
    c = [(y + (v - y) * (1.04 + 0.1 * (1 - y))) * (0.86 + 0.18 * smooth(0.024, 0.405, y)) for v in c]
    red, toe = sat(2.7 * (c[0] - max(c[1:]))), math.exp(-13 * y)
    c = [v * (1 + (k - 1) * red) for v, k in zip(c, (1.05, 0.78, 0.86))]
    c = [sat(v * (1 + (k - 1) * toe) + a * toe) for v, k, a in zip(c, (0.83, 0.965, 1.12), (0.00118, 0.00171, 0.0037))]
    return [v * (1 + (k - 1) * smooth(0.47, 0.995, y)) for v, k in zip(c, (1, 0.976, 0.903))]


def dye(c, amount):
    high, low = max(max(c), 0), max(min(c), 0)
    chroma = (high - low) / high if high > 1e-5 else 0
    k = max(0.35, 1 - amount * chroma ** 2 / (1 + max(high - 1.5, 0) * 0.25) * 0.72)
    return [v * k for v in c]


def chemistry(c, warm, lift, shadow):
    if warm:
        y = lum(c)
        k = smooth(0.02, 0.38, y) * (1 - 0.25 * smooth(0.82, 1, y))
        gains = (0.14, 0.03, -0.17) if warm > 0 else (0.14, -0.025, -0.13)
        c = [sat(v * (1 + g * warm * k)) for v, g in zip(c, gains)]
    if lift:
        toe = math.exp(-16 * lum(c))
        tint = (0.28, 0.14, -0.42) if shadow >= 0 else (0.36, -0.10, -0.34)
        tint = [max(0.25, 1 + t * shadow) for t in tint]
        base = lift / 12.92 if lift <= 0.04045 else ((lift + 0.055) / 1.055) ** 2.4
        c = [sat(v * (1 + (t - 1) * toe * 0.45) + t * base * toe) for v, t in zip(c, tint)]
    return c


#        view, contrast, vignette, dye, print, warmth, lift, shadow
LOOKS = {
    "legacy": (legacy, 1.2, 0.3, 0, 0.6, 0, 0, 0),
    "kodak_5219_35mm": (ocio, 1.07, 0.12, 0.20, 0, 0.10, 0.018, 0.16),
    "kodak_2383_cool": (ocio, 1.11, 0.12, 0.22, 0, -0.26, 0.016, -0.48),
    "film_35mm": (ocio, 1.06, 0.14, 0, 0.12, 0, 0, 0),
    "super16_grain": (ocio, 1.05, 0.20, 0.26, 0, 0.08, 0.025, 0.26),
}
W, H = 37, 23


def develop(c, i, view, contrast, vignette, amount, stock, warm, lift, shadow):
    x, y = ((i % W + 0.5) / W - 0.5) * W / H, (i // W + 0.5) / H - 0.5
    r2 = (x * x + y * y) * 4 / (1 + (W / H) ** 2)
    c = [v * 1.01 / (1 + (1 / math.sqrt(1 - vignette) - 1) * r2) ** 2 for v in c]
    c = view(dye(c, amount) if amount else c, contrast)
    c = [a + (b - a) * stock for a, b in zip(c, release(c))]
    return chemistry(c, warm, lift, shadow)


def encode(x):
    return 255 * (x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055)


planes = {}
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    v = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
    planes[name] = [v[i:i + 3] for i in range(0, len(v), 3)]
source = planes.pop("source")
assert set(planes) == set(LOOKS)
for name, got in planes.items():
    worst = max(abs(encode(a) - encode(b)) for i, c in enumerate(source)
                for a, b in zip(got[i], develop(c, i, *LOOKS[name])))
    print("gradetone %-16s off by at most %.4f of an 8-bit code" % (name, worst))
    assert worst < 0.02
