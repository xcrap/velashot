"""Signed distances again: projections on planes and edges, and the solid angle for the side."""
import math
import sys
from pathlib import Path

sub = lambda a, b: [x - y for x, y in zip(a, b)]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def edge(p, a, b):
    d = sub(b, a)
    t = max(0.0, min(1.0, dot(sub(p, a), d) / dot(d, d)))
    return math.dist(p, [x + t * y for x, y in zip(a, d)])


def distance(p, tri):
    a, b, c = tri
    n = cross(sub(b, a), sub(c, a))
    h = dot(sub(p, a), n) / dot(n, n)
    q = [x - h * y for x, y in zip(p, n)]
    inside = all(dot(cross(sub(v, u), sub(q, u)), n) >= 0 for u, v in ((a, b), (b, c), (c, a)))
    if inside:
        return math.dist(p, q)
    return min(edge(p, a, b), edge(p, b, c), edge(p, c, a))


def angle(p, tri):
    a, b, c = (sub(v, p) for v in tri)
    la, lb, lc = (math.sqrt(dot(v, v)) for v in (a, b, c))
    return 2 * math.atan2(dot(a, cross(b, c)), la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb)


tris, points = {}, []
for line in (Path(sys.argv[1]) / "out.txt").read_text().splitlines():
    k, *v = line.split()
    if k[0] == "t":
        v = list(map(float, v))
        tris.setdefault(k[1], []).append([v[0:3], v[3:6], v[6:9]])
    elif k[0] == "p":
        points.append((k[1], list(map(float, v))))
worst, inside = 0.0, 0
for k, v in points:
    p, got = v[:3], v[3]
    want = min(distance(p, t) for t in tris[k])
    if abs(sum(angle(p, t) for t in tris[k])) > 2 * math.pi:
        want, inside = -want, inside + 1
    worst = max(worst, abs(got - want))
assert len(points) == 120 and 10 < inside < 110, (len(points), inside)
assert worst < 1e-9, worst
print("largest difference", worst, "inside", inside)
