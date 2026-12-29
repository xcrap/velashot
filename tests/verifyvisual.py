"""Work out the contrasts of tests/verifyvisual.vel again, from sRGB numbers and WCAG 2.1."""
import math
import re
import sys

out = open(sys.argv[1] + "/out.txt").read().splitlines()


def linear(v):
    c = v / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def light(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def ratio(a, b):
    a, b = light(a), light(b)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def ink(*rgb):
    return [linear(v) for v in rgb]


def pool(c, light_rgb, u, v, radius):
    aspect = 16.0 / 9.0
    k = math.exp(-(((u - 0.5) * aspect) ** 2 + (v - 0.5) ** 2) / radius ** 2)
    return [min(1.0, a + p * k * (1.0 - a)) for a, p in zip(c, light_rgb)]


def told(name):
    line = [l for l in out if l.startswith(name + " ")][0]
    x, y, w, h = map(float, re.search(r"run at \(([\d.]+), ([\d.]+)\) ([\d.]+)x([\d.]+)", line).groups())
    return (x + w / 2) / 960.0, (y + h / 2) / 540.0, float(re.search(r"contrast ([\d.]+) <", line).group(1))


ground = ink(15, 18, 22)
u, v, got = told("washed")
key = ink(150, 150, 160)
want = ratio(pool(ink(130, 130, 136), key, u, v, 1.2), pool(ground, key, u, v, 1.2))
assert abs(got - want) < 1e-4, ("washed", got, want)
_, _, got = told("pale")
want = ratio(ink(226, 240, 245), ink(252, 238, 10))
assert abs(got - want) < 1e-4, ("pale", got, want)
_, _, got = told("faint")
want = ratio(ink(90, 90, 90), ground)
assert abs(got - want) < 1e-4, ("faint", got, want)
_, _, got = told("plate")
want = ratio(ink(22, 16, 16), ground)
assert abs(got - want) < 1e-4, ("plate", got, want)
print("contrasts agree")
