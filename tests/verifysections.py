"""Measure the octave bands and the notes of noise again."""
import cmath
import json
import math
import sys
from pathlib import Path

lines = (Path(sys.argv[1]) / "out.txt").read_text().splitlines()
stem, bad = (json.loads(l) for l in lines if l.startswith("{"))
assert stem["report"]["name"] == 'bass "low"' and len(stem["report"]["octave_db"]) == 10 and bad["rms_dbfs"] is None
got = {l.split()[0]: list(map(float, l.split()[1:])) for l in lines if l[0] in "bc"}


def fft(x):
    if len(x) == 1:
        return x
    a, b = fft(x[::2]), fft(x[1::2])
    n = len(x)
    t = [cmath.exp(-2j * math.pi * k / n) * b[k] for k in range(n // 2)]
    return [p + q for p, q in zip(a, t)] + [p - q for p, q in zip(a, t)]


seed, x = 5, []
for i in range(40000):
    seed = seed * 1103515245 + 12345 & 0x7FFFFFFF
    x.append((seed >> 16) / 32768 - 0.45)


def power(n):
    w = [0.5 - 0.5 * math.cos(2 * math.pi * i / n) for i in range(n)]
    out, count = [0] * (n // 2 + 1), 0
    for start in range(0, 20000 - n + 1, n // 2):
        for c in (0, 1):
            for k, v in enumerate(fft([x[2 * (start + i) + c] * w[i] for i in range(n)])[:n // 2 + 1]):
                out[k] += abs(v) ** 2 * (1 if k in (0, n // 2) else 2)
        count += 1
    return [v / (2 * n * sum(q * q for q in w) * count) for v in out]


p = power(8192)
worst = 0
for b in range(10):
    c = 1000 * 2 ** (b - 5) * 8192 / 48000
    low, high = c / math.sqrt(2), c * math.sqrt(2)
    s = sum(v * max(0, min(k + 0.5, high) - max(k - 0.5, low)) for k, v in enumerate(p))
    worst = max(worst, abs(got["bands"][b] - 10 * math.log10(s)))
notes = [0] * 12
for k, v in enumerate(power(16384)):
    hz = k * 48000 / 16384
    if 55 <= hz <= 4200:
        notes[round(69 + 12 * math.log2(hz / 440)) % 12] += v
worst = max([worst] + [abs(g - v / sum(notes)) for g, v in zip(got["chroma"], notes)])
assert worst < 1e-7, worst
print("largest difference", worst)
