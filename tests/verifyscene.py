"""Moving transforms again: the volume at 20,001 times between the two poses."""
import sys
from pathlib import Path


def det(m):
    a, b, c, d, e, f, g, h, i = m
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


kept = torn = 0
for line in (Path(sys.argv[1]) / "out.txt").read_text().splitlines():
    word, *v = line.split()
    if word != "way":
        continue
    said, v = v[0] == "1", list(map(float, v[1:]))
    a, b = v[0::2], v[1::2]
    # A cubic through four values is the volume at every time.
    p = [det([x + (y - x) * t / 3 for x, y in zip(a, b)]) for t in range(4)]
    k0 = p[0]
    k1 = (-11 * p[0] + 18 * p[1] - 9 * p[2] + 2 * p[3]) / 2
    k2 = (18 * p[0] - 45 * p[1] + 36 * p[2] - 9 * p[3]) / 2
    k3 = (-9 * p[0] + 27 * p[1] - 27 * p[2] + 9 * p[3]) / 2
    values = [k0 + t * (k1 + t * (k2 + t * k3)) for t in (i / 20000 for i in range(20001))]
    want = min(values) > 0 or max(values) < 0
    assert want == said, (said, min(values), max(values))
    kept, torn = kept + want, torn + (not want)
assert kept > 50 and torn > 50, (kept, torn)
print("kept", kept, "torn", torn)
