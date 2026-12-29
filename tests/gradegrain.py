"""Grain and tooth of tests/gradegrain.vel against upstream's noise formulas.

Sources: qnoise, cloud, grain_rgb, lattice and tooth in src/linux/optics.h, and
the weights at the end of cinema_resolve in src/mac/shaders/cinema.metal.inc.
"""
import math
import struct
import sys

M = 0xFFFFFFFF
sat = lambda x: max(0.0, min(1.0, x))
decode = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
encode = lambda x: x * 12.92 if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
mix = lambda a, b, t: a + (b - a) * t


def smooth(a, b, x):
    t = sat((x - a) / (b - a))
    return t * t * (3 - 2 * t)


def hash32(x):
    x &= M
    x ^= x >> 16
    x = x * 0x7FEB352D & M
    x ^= x >> 15
    x = x * 0x846CA68B & M
    return x ^ x >> 16


noise = lambda x, y, s: (hash32(x + hash32(y + s)) >> 8) / 16777216


def qnoise(u, v, s):
    i, j = math.floor(u), math.floor(v)
    f = lambda t: t * t * t * (t * (t * 6 - 15) + 10)
    x, y = f(u - i), f(v - j)
    i += 1048576
    j += 1048576
    a = mix(noise(i, j, s), noise(i + 1, j, s), x)
    b = mix(noise(i, j + 1, s), noise(i + 1, j + 1, s), x)
    return (mix(a, b, y) - 0.5) / math.sqrt((1 - 2 * x * (1 - x)) * (1 - 2 * y * (1 - y)))


def cloud(x, y, s):
    a, b = noise(17, 53, s) * 256, noise(97, 131, s) * 256
    return 1.3077 * (qnoise(0.9238795 * x + 0.3826834 * y + a, -0.3826834 * x + 0.9238795 * y + b, s)
                     + 0.55 * qnoise((0.7986355 * x - 0.601815 * y) * 0.52 + b + 31.7,
                                     (0.601815 * x + 0.7986355 * y) * 0.52 + a + 19.3, s ^ 0x9E3779B9))


def dyes(x, y, w, size, chroma, seed):
    cell = max(max(size, 1) * w / 1920, 0.75)
    s = hash32(seed ^ 0x243F6A88)
    u, v = (x + 0.5) / cell, (y + 0.5) / cell
    base = cloud(u, v, s)
    if chroma <= 0:
        return [base] * 3
    norm = 1 / math.sqrt(max(1 - 2 * chroma * (1 - chroma), 0.25))
    salts = ((17.3, 5.1, 0x85EBCA6B, 1.06), (3.7, 29.9, 0xC2B2AE35, 0.92), (41.1, 13.7, 0x27D4EB2F, 1.12))
    return [mix(base, cloud(u + a, v + b, s ^ salt), chroma) * norm * mix(1, k, chroma) for a, b, salt, k in salts]


def silver(x, y, seed):
    s = hash32(seed)
    t = s ^ 0x85EBCA6B
    fine = noise(x, y, s) + noise(x, y, s ^ 0x9E3779B9) - 1
    clump = sum(noise(x + i, y + j, t) for i in (0, 1) for j in (0, 1))
    return fine * 0.75 + (clump * 0.5 - 1) * 1.05


def lattice(u, v, s):
    i, j = math.floor(u), math.floor(v)
    x, y = smooth(0, 1, u - i), smooth(0, 1, v - j)
    i += 8192
    j += 8192
    return mix(mix(noise(i, j, s), noise(i + 1, j, s), x), mix(noise(i, j + 1, s), noise(i + 1, j + 1, s), x), y)


def tooth(u, v, seed):
    total = 0
    for ch, k in enumerate((0.2126, 0.7152, 0.0722)):
        s = hash32(seed * 3 + ch + 1)
        total += k * (lattice(u, v, s) + 0.5 * lattice(2 * u + 7.31, 2 * v + 7.31, s ^ 0x68E31DA4)) / 1.5
    return 0.5 + (total - 0.5) * 0.7


def finish(c, x, y, w, h, seed, grain=0, size=0, chroma=0, stock=0, worn=0):
    e = [encode(sat(v)) for v in c]
    if worn:
        u, v = (x + 0.5) * 459 / h, (y + 0.5) * 459 / h
        k = 1 - 0.24 * worn * (1 - sat(4 * tooth(u, v, 4) - 1.1))
        lift = 0.025 * worn * sat(2.6 - 4 * tooth(u, v, 9))
        e = [v * k + lift * (1 - v * k) for v in e]
    if grain:
        l = 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2]
        if size or chroma:
            k = smooth(0, 0.14, l) * (0.2 + 0.8 * (1 - smooth(0.45, 1, l))) * (1 - l ** 4)
            e = [v + n * grain * k for v, n in zip(e, dyes(x, y, w, size, chroma, seed))]
        else:
            k = mix((1 - l * l) * (0.4 + 0.6 * smooth(0, 0.2, l)), math.sqrt(sat(4 * l * (1 - l))) * smooth(0.015, 0.19, l), stock)
            n = silver(x, y, seed)
            e = [v + n * grain * k for v in e]
    return [decode(sat(v)) for v in e]


CASES = {
    "silver": (48, 27, 7, dict(grain=0.08)),
    "stock": (48, 27, M, dict(grain=0.008, stock=0.12)),
    "neutral": (1920, 3, 11, dict(grain=0.08, size=6)),
    "dye": (1920, 3, 11, dict(grain=0.08, size=6, chroma=0.8)),
    "single": (48, 27, 12, dict(grain=0.08, size=6, chroma=1)),
    "tooth": (48, 27, 3, dict(worn=1)),
}
seen = set()
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    got = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
    seen.add(name)
    if name == "paper":
        want = [tooth((x + 0.5) * 17, (y + 0.5) * 17, 4) for y in range(27) for x in range(48)]
        slack = 1e-12
    else:
        w, h, seed, look = CASES[name]
        want = []
        for y in range(h):
            for x in range(w):
                u = x / (w - 1)
                want += finish((u * u * 1.1, u * y / h, u * 0.6), x, y, w, h, seed, **look)
        # The sRGB tables and the 8192 steps of a dye cell. One code of 8 bits is 0.0039.
        slack = 4e-5
    assert len(got) == len(want), name
    worst = max(abs(a - b) for a, b in zip(got, want))
    print("gradegrain %-8s %6d values, off by at most %.1e" % (name, len(got), worst))
    assert worst < slack, name
assert seen == set(CASES) | {"paper"}
