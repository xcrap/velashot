"""Measure shimmer and change of six noisy frames in a loop again."""
import json
import math
import sys
from pathlib import Path

stage = Path(sys.argv[1])
lines = (stage / "out.txt").read_text().splitlines()
json.loads(next(l for l in lines if l.startswith("{")))
got = list(map(float, next(l for l in lines if l.startswith("noise")).split()[1:]))
W, H, N = 37, 21, 6
raw = (stage / "noise.rgb").read_bytes()
f = [raw[i * W * H * 3:(i + 1) * W * H * 3] for i in range(N)]
pairs = [(f[i], f[(i + 1) % N]) for i in range(N)]
triples = [(i, f[i - 1], f[i], f[(i + 1) % N]) for i in range(N)]
mae = [sum(abs(p - q) for p, q in zip(a, b)) / len(a) for a, b in pairs]
mse = [sum((p - q) ** 2 for p, q in zip(a, b)) / len(a) for a, b in pairs]
db = [10 * math.log10(255 ** 2 / x) for x in (sum(mse) / N, max(mse))]
shimmer = [(sum(abs(q - (p + r) / 2) for p, q, r in zip(a, b, c)) / len(a), i) for i, a, b, c in triples]
per = sorted(sum(abs(2 * b[k + j] - a[k + j] - c[k + j]) for j in range(3)) / 6 for _, a, b, c in triples for k in range(0, len(a), 3))
top = max(shimmer)
want = {0: 6, 8: 6, 18: sum(mae) / N, 20: max(mae), 21: db[0], 22: db[1], 23: sum(s for s, _ in shimmer) / N,
        24: per[len(per) - len(per) // 100 - 1], 25: top[0], 26: top[1], 28: 8, 29: 8, 34: 3}
tiles = []
for ty in range(8):
    for tx in range(8):
        x0, x1, y0, y1 = tx * W // 8, (tx + 1) * W // 8, ty * H // 8, (ty + 1) * H // 8
        at = [(y * W + x) * 3 + c for y in range(y0, y1) for x in range(x0, x1) for c in range(3)]
        tiles.append(max((sum(abs(2 * b[k] - a[k] - c[k]) for k in at) / (2 * len(at)), -i, x0, y0) for i, a, b, c in triples))
tiles.sort(key=lambda t: (-t[0], -t[1], t[3], t[2]))
for i in range(3):
    s, frame, x, y = tiles[i]
    want.update({35 + i * 7: x, 36 + i * 7: y, 39 + i * 7: -frame, 40 + i * 7: s})
worst = max(abs(got[k] - v) for k, v in want.items())
assert worst < 1e-9, {k: (got[k], v) for k, v in want.items() if abs(got[k] - v) > 1e-9}
print("largest difference", worst)
