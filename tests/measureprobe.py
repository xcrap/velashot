"""Count the noisy pictures again."""
import json
import sys
from colorsys import rgb_to_hsv
from math import atan2, cos, degrees, floor, fsum, isclose, radians, sin, sqrt
from pathlib import Path

stage = Path(sys.argv[1])
got = [json.loads(l) for l in (stage / "out.txt").read_text().splitlines() if l]
d = (stage / "noise.rgb").read_bytes()
w = 61
box = [d[(y * w + x) * 3:(y * w + x) * 3 + 3] for y in range(5, 40) for x in range(3, 55)]
light = [tuple(v / 170 - .1 for v in p) for p in box]


def rank(v, q):
    pos = q * (len(v) - 1)
    lo = floor(pos)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (pos - lo)


for report, pix, scale, top, low, tol in ((got[0], box, 255, 255, 0, 5.1e-4), (got[1], light, 1, 1, 0, 5.1e-6)):
    n = len(pix)
    for name, v in (("r", [p[0] for p in pix]), ("g", [p[1] for p in pix]), ("b", [p[2] for p in pix]),
                    ("luma", [.2126 * p[0] + .7152 * p[1] + .0722 * p[2] for p in pix])):
        v = sorted(v)
        mean = fsum(v) / n
        want = dict(count=n, min=v[0], max=v[-1], mean=mean, std=sqrt(fsum((x - mean) ** 2 for x in v) / n),
                    p10=rank(v, .1), p50=rank(v, .5), p90=rank(v, .9), p99=rank(v, .99))
        for k, x in want.items():
            assert isclose(report[name][k], x, abs_tol=tol), (name, k, report[name][k], x)
    for k, f in (("low", lambda p: min(p) <= low), ("high", lambda p: max(p) >= top), ("black", lambda p: max(p) <= low), ("white", lambda p: min(p) >= top)):
        assert isclose(report[f"clipped_{k}_pct"], 100 * sum(map(f, pix)) / n, abs_tol=5.1e-4), k
    hsv = [(h * 360, s, v) for h, s, v in (rgb_to_hsv(*(max(x, 0) for x in p)) for p in pix)]
    assert isclose(report["hue"]["mean_saturation"], fsum(s for _, s, _ in hsv) / n, abs_tol=5.1e-5)
    hot = [(h, s * min(v / scale, 1)) for h, s, v in hsv if s >= .12]
    assert isclose(report["hue"]["chromatic_pct"], 100 * len(hot) / n, abs_tol=5.1e-3)
    bins = [0] * 36
    for h, s in hot:
        bins[int(h // 10) % 36] += s
    peak = max(range(36), key=lambda i: bins[i - 1] + 2 * bins[i] + bins[(i + 1) % 36])
    near = [(h, s) for h, s in hot if (h - 10 * peak + 15) % 360 < 40]
    a = degrees(atan2(fsum(s * sin(radians(h)) for h, s in near), fsum(s * cos(radians(h)) for h, s in near))) % 360
    assert isclose(report["hue"]["dominant_deg"], a, abs_tol=.051), (report["hue"], a)
print("ok")
