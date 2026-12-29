"""The glow of tests/projecthostoptical.vel from upstream's formulas.

Source: src/linux/linear_optical.c. Its filters are built here as plain matrices, and
the format "e" of struct rounds to a HALF.
"""
import struct
import sys

root = sys.argv[1] + "/files/"


def up(n):
    """From half as many samples: [5 10 1] / 16 and [1 10 5] / 16, the border repeated."""
    m = (n + 1) // 2
    rows = []
    for x in range(n):
        row = [0.0] * m
        for k, v in zip((-1, 0, 1), (1, 10, 5) if x % 2 else (5, 10, 1)):
            row[max(0, min(m - 1, x // 2 + k))] += v / 16
        rows.append(row)
    return rows


turn = lambda q: [list(r) for r in zip(*q)]


def apply(m, v):
    wide = range(len(v[0]))
    return [[sum(k * p[c] for k, p in row if k) for c in wide] for row in ([(k, p) for k, p in zip(r, v) if k] for r in m)]


def both(p, across, down):
    p = [apply(across, row) for row in p]
    return turn([apply(down, col) for col in turn(p)])


def donor(p, threshold, knee):
    p = [max(0.0, v) for v in p]
    if not threshold:
        return p
    y = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    d = y - threshold
    if d <= -knee:
        return [0.0] * 3
    return [v * min(1, ((d + knee) ** 2 / (4 * knee) if d < knee else d) / y) for v in p]


def glow(c, strength, radius, threshold, knee, tint):
    h, w = len(c), len(c[0])
    limit, n = 0, max(w, h)
    while n > 1 and limit < 10:
        n, limit = (n + 1) // 2, limit + 1
    part = [0.0] * 12
    count = 0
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
    dry = [[donor(p, threshold, knee) for p in row] for row in c]
    levels = [[[p + [1.0] for p in row] for row in dry]]
    for _ in range(count):
        q = levels[-1]
        half = lambda n: [[v / 2 for v in row] for row in turn(up(n))]
        levels.append(both(q, half(len(q[0])), half(len(q))))
    tail, wide = 0.0, None
    for i in range(count, 0, -1):
        q = [[[v / p[3] for v in p[:3]] for p in row] for row in levels[i]]
        if wide:
            grown = both(wide, up(len(q[0])), up(len(q)))
            k = tail / (tail + part[i])
            q = [[[a + (b - a) * k for a, b in zip(p, g)] for p, g in zip(r, s)] for r, s in zip(q, grown)]
        tail += part[i]
        wide = q
    wet = both(wide, up(w), up(h))
    out = []
    for y in range(h):
        for x in range(w):
            for k in range(3):
                f, a, b = strength * tail * tint[k], dry[y][x][k], wet[y][x][k]
                out.append(c[y][x][k] + f * (b - a) if f > 0 else c[y][x][k])
    return out


def load(name):
    d = open(root + name, "rb").read()
    return struct.unpack("<%de" % (len(d) // 2), d)


CASES = ((64, 0.5, 6, 1.25, 0.25, (1, 0.8, 0.5)), (45, 1, 40, 0, 0, (1, 1, 0)), (3, 0.7, 0.8, 0.2, 0, (0.2, 0, 1)))
for i, (w, *g) in enumerate(CASES):
    source, got = load("source%d" % i), load("glow%d" % i)
    assert got[3::4] == source[3::4], "the alpha stays"
    c = [[list(source[(y * w + x) * 4:][:3]) for x in range(w)] for y in range(len(source) // 4 // w)]
    want = glow(c, *g)
    have = [v for j, v in enumerate(got) if j % 4 < 3]
    want = struct.unpack("<%de" % len(want), struct.pack("<%de" % len(want), *want))
    assert len(want) == len(have) and list(want) == have, "glow %d" % i
    moved = sum(a != b for a, b in zip(have, (v for r in c for p in r for v in p)))
    assert moved > 30, ("too little glows", i, moved)
