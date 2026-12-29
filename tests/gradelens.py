"""The lens passes of tests/gradelens.vel from upstream's formulas.

Sources: bloodshot_lens_apply_bgra_slice in src/linux/optics.h, and
src/linux/linear_optical.c, whose filters are built here as plain matrices.
"""
import math
import struct
import sys

sat = lambda x: max(0.0, min(1.0, x))
mix = lambda a, b, t: a + (b - a) * t


def plate(w, h):
    c = [[[(x // 2 + y // 2) % 2 * 0.8, y / h * 0.4, x / w * 0.6 - 0.1] for x in range(w)] for y in range(h)]
    c[h // 3][w // 2] = [12, 11, 10]
    return c


def read(p, x, y, dark):
    h, w = len(p), len(p[0])
    if not dark:
        x, y = max(0, min(w - 1, x)), max(0, min(h - 1, y))
    i, j = math.floor(x), math.floor(y)

    def at(i, j):
        if dark and not (0 <= i < w and 0 <= j < h):
            return (0, 0, 0)
        return p[min(j, h - 1)][min(i, w - 1)]
    quad = zip(at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1))
    return [mix(mix(a, b, x - i), mix(c, d, x - i), y - j) for a, b, c, d in quad]


def film(c, pitch, yaw, roll, zoom, bokeh, band, slope, vignette, sheen, at=0.7, focal=1.9):
    h, w = len(c), len(c[0])
    rad = lambda v: (math.cos(math.radians(v)), math.sin(math.radians(v)))
    (cx, sx), (cy, sy), (cz, sz) = rad(pitch), rad(yaw), rad(roll)
    u = (cz * cy, sz * cy, -sy)
    v = (cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx)
    n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
    dot = lambda a, b: sum(p * q for p, q in zip(a, b))
    warp, blur = [], []
    for y in range(h):
        warp.append([])
        blur.append([])
        for x in range(w):
            ray = ((x + 0.5 - w * at) / h, (y + 0.5 - h * at) / h, focal)
            t = focal * n[2] / max(1e-5, dot(ray, n))
            hit = (ray[0] * t, ray[1] * t, ray[2] * t - focal)
            a, b = dot(hit, u), dot(hit, v)
            px, py = w * at + h * a / zoom - 0.5, h * at + h * b / zoom - 0.5
            p = read(c, px, py, True) if -1 < px < w and -1 < py < h else [0, 0, 0]
            q = (a * 0.62 + b * 0.78 + 0.18) / 0.34
            warp[-1].append([k + sheen * math.exp(-min(q * q, 700)) for k in p])
            blur[-1].append(min(96, bokeh * h / 1080) * sat((abs(hit[2]) - band) * slope))
    out = []
    for y in range(h):
        for x in range(w):
            p, r = warp[y][x], blur[y][x]
            if r > 0.5:
                taps = [read(warp, x + math.sqrt((j + 0.5) / 64) * math.cos(j * 2.399963) * r,
                             y + math.sqrt((j + 0.5) / 64) * math.sin(j * 2.399963) * r, False) for j in range(64)]
                p = [sum(k) / 64 for k in zip(*taps)]
            a, b = (x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5
            out += [k * (1 - vignette * 2 * (a * a + b * b)) for k in p]
    return out


def up(n):
    """The clamped reconstruction from half as many samples: [5 10 1] / 16 and [1 10 5] / 16."""
    m = (n + 1) // 2
    rows = []
    for x in range(n):
        row = [0.0] * m
        for k, v in zip((-1, 0, 1), (1, 10, 5) if x % 2 else (5, 10, 1)):
            row[max(0, min(m - 1, x // 2 + k))] += v / 16
        rows.append(row)
    return rows


turn = lambda q: [list(r) for r in zip(*q)]
apply = lambda m, v: [[sum(k * p[c] for k, p in zip(row, v) if k) for c in range(len(v[0]))] for row in m]


def both(p, across, down):
    p = [apply(across, row) for row in p]
    return turn([apply(down, col) for col in turn(p)])


def scatter(c, strength, radius, threshold, knee, tint):
    h, w = len(c), len(c[0])

    def donor(p):
        p = [max(0, v) for v in p]
        y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
        d = y - threshold
        if not threshold:
            return p
        if d <= -knee:
            return [0, 0, 0]
        return [v * min(1, ((d + knee) ** 2 / (4 * knee) if d < knee else d) / y) for v in p]
    limit, n = 0, max(w, h)
    while n > 1 and limit < 10:
        n, limit = (n + 1) // 2, limit + 1
    part = [0.0] * 12
    for j, share in enumerate((0.5, 0.375, 0.125)):
        target, v = radius ** 2 / 4 * 4 ** j, 0
        for i in range(1, limit + 1):
            step = 4 * v + 2.5
            if step >= target or i == limit:
                t = min(1, (target - v) / (step - v))
                part[i - 1] += share * (1 - t)
                part[i] += share * t
                count = i
                break
            v = step
    dry = [[donor(p) for p in row] for row in c]
    levels = [[[p + [1.0] for p in row] for row in dry]]
    # Reduce by the transpose of the reconstruction, a quarter of its weight.
    for _ in range(count):
        q = levels[-1]
        half = lambda n: [[v / 2 for v in row] for row in turn(up(n))]
        levels.append(both(q, half(len(q[0])), half(len(q))))
    tail, wide = 0, None
    for i in range(count, 0, -1):
        q = [[[v / p[3] for v in p[:3]] for p in row] for row in levels[i]]
        if wide:
            grown = both(wide, up(len(q[0])), up(len(q)))
            k = tail / (tail + part[i])
            q = [[[mix(a, b, k) for a, b in zip(p, g)] for p, g in zip(r, s)] for r, s in zip(q, grown)]
        tail += part[i]
        wide = q
    wet = both(wide, up(w), up(h))
    return [v + strength * tail * t * (b - a) for y in range(h) for x in range(w)
            for v, a, b, t in zip(c[y][x], dry[y][x], wet[y][x], tint)]


MACRO = dict(pitch=-13, yaw=12, roll=-7.5, zoom=1.1, bokeh=96, band=0.065, slope=2.8, vignette=0.28, sheen=0.045)
GLOWS = ((0.4, 3, 0.5, 0.25, (1, 0.8, 0.5)), (1, 40, 0, 0, (1, 1, 1)), (0.7, 0.8, 2, 0, (1, 0, 0.2)))
WANT = {"macro": film(plate(64, 36), **MACRO), "steep": film(plate(45, 27), **dict(MACRO, pitch=65, bokeh=26))}
for i, glow in enumerate(GLOWS):
    WANT["glow%d" % i] = scatter(plate(64, 36), *glow)
    WANT["odd%d" % i] = scatter(plate(45, 27), *glow)
for line in open(sys.argv[1] + "/out.txt"):
    name, *words = line.split()
    got = [struct.unpack("<d", struct.pack("<Q", int(n)))[0] for n in words]
    want = WANT.pop(name)
    assert len(got) == len(want), name
    worst = max(abs(a - b) for a, b in zip(got, want))
    print("gradelens %-6s peak %7.3f, off by at most %.1e" % (name, max(want), worst))
    assert worst < 1e-9, name
    if name in ("glow1", "odd1"):
        w, h = (64, 36) if name == "glow1" else (45, 27)
        source = plate(w, h)
        for k in range(3):
            assert abs(sum(got[k::3]) - sum(p[k] for r in source for p in r)) < 1e-9 * len(got), "the glow keeps all light"
assert not WANT
