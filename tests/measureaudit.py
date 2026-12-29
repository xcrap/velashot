"""The audit again, from the definitions in upstream's measure_audit.blood."""
import json
import sys
from math import ceil, floor
from pathlib import Path

stage = Path(sys.argv[1])
W, H = 128, 72
load = lambda n: [tuple((stage / n).read_bytes()[i:i + 3]) for i in range(0, W * H * 3, 3)]
a, b = load("a.rgb"), load("b.rgb")
words, table = (stage / "out.txt").read_text().split("\n", 1)
r = json.loads(words)
luma = lambda p: 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
half = lambda v: floor(v + 0.5)


def near(name, got, want):
    assert abs(got - want) <= 0.0501, "%s: got %r, expected %r" % (name, got, want)


for region, box in zip(r["regions"], [(floor(.4 * W), floor(.3 * H), ceil(.6 * W), ceil(.7 * H)), (0, 0, 20, 72)]):
    seen = {}
    for side, p in (("ref", a), ("ren", b)):
        v = sorted(half(luma(p[y * W + x])) for y in range(box[1], box[3]) for x in range(box[0], box[2]))
        at = lambda q: v[(len(v) - 1) * q // 100]
        want = dict(pixels=len(v), p10=at(10), p50=at(50), p90=at(90), p99=at(99), spread99_50=at(99) - at(50),
                    clip_hi_px=sum(x >= 200 for x in v), clip_lo_px=sum(x <= 8 for x in v))
        seen[side] = want
        for k, x in want.items():
            near(region["name"] + " " + k, region[side][k], x)
    assert region["warn_clip_hi"] == (seen["ren"]["clip_hi_px"] > max(4 * seen["ref"]["clip_hi_px"], 10))
    s = seen["ren"]["spread99_50"]
    assert region["warn_speckle"] == (s > 65 and s > seen["ref"]["spread99_50"] + 15)
assert r["regions"][1]["name"] == 'sky "left"'


def edge(p, y, right):
    pad = W // 20
    xs = range(W - 1 - pad, W // 2, -1) if right else range(pad, W // 2)
    behind = p[y * W + xs[0]]
    return next((x for x in xs if any(abs(p[y * W + x][c] - behind[c]) > 22 for c in range(3))), -1)


rows = r["silhouette"]
assert [q["y"] for q in rows] == list(range(0, 71, half(0.1 * H)))
for q in rows:
    e = [edge(p, q["y"], s) for p in (a, b) for s in (False, True)]
    assert [q["ref_lx"], q["ref_rx"], q["ren_lx"], q["ren_rx"]] == e, (q, e)
    d = [e[2] - e[0] if min(e[0], e[2]) >= 0 else 0, e[3] - e[1] if min(e[1], e[3]) >= 0 else 0]
    assert [q["dx_left"], q["dx_right"]] == d
    lost = (e[0] < 0) != (e[2] < 0) or (e[1] < 0) != (e[3] < 0)
    assert q["outlier"] == (lost or max(map(abs, d)) > 3)
assert any(q["ref_lx"] > 0 for q in rows), "the outline must be found"
for i, q in enumerate(r["bands"]):
    y = half((0.08 + 0.84 * i / 4) * (H - 1))
    assert q["y"] == y
    for k, p, x0 in (("ref_left", a, 8), ("ren_left", b, 8), ("ref_right", a, W - 16), ("ren_right", b, W - 16)):
        near(k, q[k], sum(luma(p[y * W + x]) for x in range(x0, x0 + 8)) / 8)
assert "WARN_CLIP_HI WARN_SPECKLE" in table and "BG_BANDS (y: L ref/ren, R ref/ren): " in table
print("measured again")
