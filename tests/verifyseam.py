"""Measure the seam of two noisy pictures again."""
import math
import sys
from pathlib import Path

stage = Path(sys.argv[1])
W, H = 37, 23
a, b = ((stage / n).read_bytes() for n in ("a.rgb", "b.rgb"))
got = {l.split()[0]: list(map(float, l.split()[1:])) for l in (stage / "out.txt").read_text().splitlines()}
d = [q - p for p, q in zip(a, b)]


def blurred(r):
    total = 0
    for c in range(3):
        rows = [[sum(d[(y * W + min(max(x + k, 0), W - 1)) * 3 + c] for k in range(-r, r + 1)) for x in range(W)] for y in range(H)]
        total += sum(abs(sum(rows[min(max(y + k, 0), H - 1)][x] for k in range(-r, r + 1))) for y in range(H) for x in range(W))
    return total / len(d) / (2 * r + 1) ** 2


mse = sum(x * x for x in d) / len(d)
want = [sum(map(abs, d)) / len(d), max(map(abs, d)), 10 * math.log10(255 ** 2 / mse), blurred(1), blurred(6)]
worst = 0
for name, scale in (("bytes", 1), ("linear", 1 / 255)):
    for i, (x, y) in enumerate(zip(got[name], want)):
        y = y if i == 2 else y * scale
        worst = max(worst, abs(x - y) / y)
        assert abs(x - y) <= 1e-11 * y, (name, i, x, y)
print("largest relative difference", worst)
