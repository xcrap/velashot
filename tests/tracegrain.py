"""The grain, stone, knit and weaves of packages/tracegrain against the formulas of Bloodshot's
src/linux/trace/surface.c and surface_detail.h, worked out here a second time."""
import os
import sys
from math import cos, floor, hypot, pi, sin, sqrt

M = 0xFFFFFFFF
TAU = 2 * pi
BASE, ROUGH = (0.8, 0.6, 0.4), 0.4


def hash32(k):
    k &= M
    k ^= k >> 16
    k = k * 0x7FEB352D & M
    k ^= k >> 15
    k = k * 0x846CA68B & M
    return k ^ k >> 16


def uniform(k):
    return ((hash32(k) >> 9) + 0.5) * 2.0**-23


def sat(x):
    return min(1.0, max(0.0, x))


def smooth(a, b, t):
    t = sat((t - a) / (b - a))
    return t * t * (3 - 2 * t)


def lerp(x, y, t):
    return x + (y - x) * t


def relief(p):
    """The slope and the height of the noise: a cube of eight dice."""
    cell = [floor(x) for x in p]
    f = [x - c for x, c in zip(p, cell)]
    u = [x * x * (3 - 2 * x) for x in f]
    du = [6 * x * (1 - x) for x in f]
    k = cell[0] + 379 * cell[1] + 104729 * cell[2]
    q = {(x, y, z): uniform(k + x + 379 * y + 104729 * z) for x in (0, 1) for y in (0, 1) for z in (0, 1)}

    def blend(weights):
        return sum(v * weights[0][x] * weights[1][y] * weights[2][z] for (x, y, z), v in q.items())

    plain = [(1 - x, x) for x in u]
    slope = [blend([(-du[i], du[i]) if i == axis else plain[i] for i in range(3)]) for axis in range(3)]
    return slope, blend(plain) - 0.5


def height(*p):
    return relief(p)[1]


def scaled(base, k):
    return [c * k for c in base]


def agate(x, y, z, width, strength):
    warp = 0.51 * (height(2.31 * z, 2.31 * x, 2.31 * y) + 0.5)
    fold = height(1.63 * x + warp, 1.63 * y + warp, 1.63 * z + warp) + 0.5
    u = 0.39 * x + 0.71 * y - 0.331 * z + 0.37 * fold + 0.067 * (height(4.19 * x, 4.19 * y, 4.19 * z) + 0.5)
    vein = sin(7.83 * u + 2.7 * fold)
    silk = (1 - smooth(0.008, 0.041, width)) * sat(0.5 + 0.5 * cos(29.7 * u + vein)) ** 12 if width < 0.041 else 0
    shade = max(0.12, 1 + strength * (0.269 * vein + 0.67 * (fold - 0.5) + 0.49 * silk))
    return scaled(BASE, shade) + [sat(ROUGH + 0.036 * strength * (fold - 0.5))]


def knit(x, y, z, wale, course, ax, ay, bx, by, strength):
    du, dv = hypot(ax, bx), hypot(ay, by)
    fu, fv = 1 - smooth(0.17, 0.63, du), 1 - smooth(0.17, 0.63, dv)
    su, sv = 1 - smooth(1.2, 7, du), 1 - smooth(1.2, 7, dv)
    line, soft = max(su, sv), 0.5 * (su + sv)
    mixed = su * sv * height(0.23 * wale, 0.054 * course, 0.2)
    mixed += su * (1 - sv) * height(0.23 * wale, 0.008 * course, 1.7) + sv * (1 - su) * height(0.008 * wale, 0.054 * course, 3.1)
    fleck = height(0.37 * x, 0.37 * y, 0.37 * z)
    wide = height(0.0035 * wale, 0.0007 * course, 5.3) * (1 - smooth(140, 700, du)) + height(0.0007 * wale, 0.0035 * course, 7.9) * (1 - smooth(140, 700, dv))
    shade = max(0.2, (1 + strength * (0.42 * mixed + 0.25 * soft * fleck + (1 - line) * 0.18 * wide)) * (1 - sat(strength) * 0.08 * (1 - 0.5 * (fu + fv))))
    rough = sat(ROUGH + strength * (0.093 * mixed + 0.055 * soft * fleck + (1 - line) * 0.04 * wide))
    loop = TAU * course + 0.98 * fu * cos(TAU * wale)
    shade *= max(0.25, 1 + strength * (0.13 * fu * cos(TAU * wale) + 0.12 * fv * cos(loop)))
    bump = [strength * 0.17 * fu * sin(TAU * wale) * (1 - 0.63 * fv * sin(loop)), strength * 0.114 * fv * sin(loop), 0.0]
    spread = min(strength, 2) ** 2 * (0.09 * (1 - fu * fu) + 0.05 * (1 - fv * fv))
    return bump + scaled(BASE, shade) + [sqrt(sat(rough * rough + spread))]


# amp_u, amp_v, twist, crevice, heather, slub, warp_frac, bvar, warp_t, weft_t of each weave.
WEAVES = {
    9: (0.28, 0.28, 0.08, 0.18, 0.07, 0.04, 0.5, (0.10, 0.10), (1, 1, 1), (0.94, 0.94, 0.94)),
    10: (0.30, 0.26, 0.10, 0.16, 0.09, 0.05, 0.5, (0.11, 0.09), (1, 0.99, 0.98), (0.86, 0.87, 0.89)),
    11: (0.12, 0.18, 0.03, 0.08, 0.025, 0.015, 0.8, (0.035, 0.045), (1, 1, 1), (0.93, 0.93, 0.94)),
    12: (0.24, 0.36, 0.14, 0.24, 0.12, 0.16, 0.15, (0.14, 0.18), (0.82, 0.80, 0.77), (1, 0.99, 0.97)),
}


def weave(mode, u, v, scale, ax, ay, bx, by, strength):
    mode = int(mode)
    amp_u, amp_v, twist, crevice, heather, slub, share, spread, warp, weft = WEAVES[mode]
    kilim, tall = mode == 12, 3.5 if mode == 12 else 1.0
    du, dv = hypot(ax, bx), hypot(ay, by) * tall
    x, y = u * scale, v * scale * tall
    if kilim:
        y += slub * (1 - smooth(2, 12, du)) * height(0.19 * x, 0.07 * floor(y), 2.3)
    ix, iy = floor(x), floor(y)
    fx, fy = x - ix - 0.5, y - iy - 0.5
    up = {9: (ix + iy) % 2 == 0, 10: (ix + iy) % 4 < 2, 11: (ix + 2 * iy) % 5 < 4, 12: False}[mode]
    length = {9: 1, 10: 2, 11: 4 if up else 1, 12: 1}[mode]
    fu, fv = 1 - smooth(0.18, 0.65, du), 1 - smooth(0.18, 0.65, dv)
    near = fu * fv
    su, sv = sin(pi * fx) if fu > 0 else 0, sin(pi * fy) if fv > 0 else 0
    au, av = cos(pi * fx), cos(pi * fy)
    fine = (1 - smooth(0.06, 0.22, du)) * (1 - smooth(0.06, 0.22, dv)) * twist
    across = sin(TAU * (2.5 * fx - 1.5 * fy)) * fine
    if kilim:
        bundle = 1 + slub * 0.6 * height(0.31 * ix, 0.04 * y, 4.1)
        rib = 1 if (ix + iy) % 2 == 0 else -1
        cx, cy = amp_u * 1.1 * rib * su * bundle + 1.4 * across, amp_v * 1.15 * sv * bundle - 0.85 * across
        crown = av * (0.35 + 0.65 * (0.5 + 0.5 * rib * au))
    elif up:
        along = sin(TAU * (2.5 * fy + 1.5 * fx)) * fine
        cx, cy = amp_u * 1.1 * su + 0.85 * along, amp_v * 0.48 / length * sv + 1.4 * along
        crown = au * (0.55 + 0.45 * av)
    else:
        cx, cy = amp_u * 0.48 / length * su + 1.4 * across, amp_v * 1.1 * sv - 0.85 * across
        crown = av * (0.55 + 0.45 * au)
    rib_u, rib_v = su * amp_u * 0.55 * (0.35 if kilim else 1), sv * amp_v * 0.55 * (1.15 if kilim else 1)
    bump = [strength * lerp(rib_u, cx, near) * fu, strength * lerp(rib_v, cy, near) * fv, 0.0]
    occ = lerp(1 - crevice * 0.45, 1 - crevice * (1 - crown), near)
    thread = lambda a, b: (hash32(a + 379 * b + 104729 * mode) >> 8) * 2.0**-24 - 0.5
    hu, hv = thread(ix, 17) * (1 - smooth(0.6, 3, du)), thread(29, iy) * (1 - smooth(0.6, 3, dv))
    own = (hu if up else hv) * near + (1 - near) * 0.5 * (hu + hv)
    a, b = 1 - smooth(25, 120, du), 1 - smooth(25, 120, dv)
    mu = height(0.012 * x, 0.002 * y, 6.1) * a + height(0.0025 * x, 0.0005 * y, 11.3) * (1 - smooth(140, 700, du)) * (1 - a)
    mv = height(0.002 * x, 0.012 * y, 8.7) * b + height(0.0005 * x, 0.0025 * y, 13.7) * (1 - smooth(140, 700, dv)) * (1 - b)
    # Only where single threads fade.
    broad = (mu + mv) * heather + mv * slub * 1.4 if near < 1 else 0
    mean = [lerp(f, w, share) for f, w in zip(weft, warp)]
    cell = mean if kilim else (warp if up else weft)
    light = min(1, max(0.25, 1 - 0.5 * heather + heather * own + (1 - near) * 0.65 * broad))
    st = sat(strength)
    color = [c * lerp(1, lerp(m, o, near) * occ * light, st) for c, m, o in zip(BASE, mean, cell)]
    rough = sat(ROUGH + st * (0.04 * own + 0.03 * (1 - occ) + (1 - near) * 0.06 * broad))
    more = min(strength, 2) ** 2 * (spread[0] * (1 - fu * fu) + spread[1] * (1 - fv * fv))
    return bump + color + [sqrt(sat(rough * rough + more))]


# stretch, freq and amplitude of a grain.
GRAINS = [((1, 1, 1), 18, 0.17), ((1, 3, 1), 76, 0.081), ((1, 1, 1), 58, 0.036), ((1, 1, 1), 28, 0.24), ((3, 0.35, 3), 9, 0.58), ((1, 1, 1), 6, 0.44)]


def grain(kind, strength, scale, metal, x, y, z, width, wear, raw):
    stretch, freq, amplitude = GRAINS[int(kind)]
    if kind == 0 and metal > 0.5:
        stretch = (0.4, 6, 1)
    roll = width * abs(scale) * freq
    p = [a * b * freq for a, b in zip(stretch, (x, y, z))]
    slope, level = [0, 0, 0], 0
    for octave, share, low, high in ((1, 1, 0.4, 1.5), (3.81, 0.47, 0.1, 0.35)):
        if roll < high:
            s, v = relief([c * octave for c in p])
            k = share * (1 - smooth(low, high, roll))
            slope, level = [a + b * k for a, b in zip(slope, s)], level + v * k
    t = level * strength
    if raw:
        slope = [a * b for a, b in zip(slope, stretch)]
    else:
        slope[2] = 0
    out = [c * amplitude * strength * 0.5 for c in slope]
    return out + scaled(BASE, max(0.1, 1 + amplitude * t)) + [sat(ROUGH + 0.19 * t + wear * sat(0.2 + level))]


def noise(*p):
    slope, level = relief(p)
    return slope + [level]


KINDS = {"relief": noise, "agate": agate, "knit": knit, "weave": weave, "grain": grain}
seen, worst = {}, 0.0
for line in open(os.path.join(sys.argv[1], "out.txt")):
    asked, equals, given = line.partition(" = ")
    if not equals:
        continue
    name, *words = asked.split()
    want, got = KINDS[name](*map(float, words)), [float(w) for w in given.split()]
    assert len(want) == len(got), line
    for a, b in zip(want, got):
        assert abs(a - b) < 1e-9, (line, want)
        worst = max(worst, abs(a - b))
    seen[name] = seen.get(name, 0) + 1
assert seen == {"relief": 60, "agate": 60, "knit": 80, "weave": 320, "grain": 240}, seen
print("ok, at most %.1e apart" % worst)
