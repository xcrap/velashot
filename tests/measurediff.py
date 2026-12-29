"""Measure two pictures again, in bytes and in linear light."""
import json
import sys
from math import fsum, isclose, log10, sqrt
from pathlib import Path

stage = Path(sys.argv[1])
got = [json.loads(l) for l in (stage / "out.txt").read_text().splitlines() if l]
raw = [(stage / n).read_bytes() for n in ("a.rgba", "b.rgba")]
w, h = 57, 41
decode = lambda v: v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
luma = lambda p: .2126 * p[0] + .7152 * p[1] + .0722 * p[2]
bytes_ = [[d[i:i + 4] for i in range(0, len(d), 4)] for d in raw]
light = [[tuple(decode(v / 255) for v in p[:3]) + (p[3] / 255,) for p in q] for q in bytes_]
for report, (a, b), eps, peak in ((got[0], bytes_, 12, 255), (got[1], light, .01, 1)):
    gaps = [[abs(x - y) for x, y in zip(p, q)] for p, q in zip(a, b)]
    hit = [i for i, g in enumerate(gaps) if max(g) > eps]
    xs, ys = [i % w for i in hit], [i // w for i in hit]
    mse = fsum(v * v for g in gaps for v in g[:3]) / (w * h * 3)
    tiles = {}
    for i, g in enumerate(gaps):
        tiles.setdefault((i // w * 8 // h, i % w * 8 // w), []).append(sum(g[:3]) / 3)
    worst = max(tiles, key=lambda k: (fsum(tiles[k]) / len(tiles[k]), -k[0], -k[1]))
    ma, mb = (fsum(map(luma, p)) / (w * h) for p in (a, b))
    want = {"changed_pixels": len(hit), "mae": fsum(v for g in gaps for v in g[:3]) / (w * h * 3), "rmse": sqrt(mse),
            "psnr_db": 10 * log10(peak ** 2 / mse), "max_diff": max(map(max, gaps)), "bias_pct": (ma - mb) / mb * 100}
    for k, v in want.items():
        assert isclose(report[k], v, abs_tol=.0051 if k == "psnr_db" else 5.1e-5 if k == "bias_pct" else 5.1e-7), (k, report[k], v)
    assert report["bbox"] == dict(x=min(xs), y=min(ys), w=max(xs) - min(xs) + 1, h=max(ys) - min(ys) + 1)
    t = report["worst_tile"]
    assert (t["x"], t["y"]) == (worst[1] * w // 8, worst[0] * h // 8), (t, worst)
    assert isclose(t["mae"], fsum(tiles[worst]) / len(tiles[worst]), abs_tol=5.1e-7)
print("ok")
