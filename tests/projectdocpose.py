"""The corners packages/projectdocpose wrote, worked out again in double precision."""
import json, math, os, sys

def under(m, t, rect):
    x, y, w, h = rect
    ax, ay = t.get("anchor_x", x + w / 2), t.get("anchor_y", y + h / 2)
    r = math.radians(t.get("rotation", 0))
    sx, sy = t.get("scale_x", 1), t.get("scale_y", 1)
    a, b = math.cos(r) * sx, -math.sin(r) * sy
    c, d = math.sin(r) * sx, math.cos(r) * sy
    e = ax + t.get("tx", 0) - a * ax - b * ay
    f = ay + t.get("ty", 0) - c * ax - d * ay
    (p, q, u), (s, v, z) = m
    return (p * a + q * c, p * b + q * d, p * e + q * f + u), (s * a + v * c, s * b + v * d, s * e + v * f + z)

rows = open(os.path.join(sys.argv[1], "poses.txt"), encoding="utf-8").read().splitlines()
assert len(rows) == 40
worst = 0
for row in rows:
    clip, groups, pose = map(json.loads, row.split("\t"))
    m = (1, 0, 0), (0, 1, 0)
    if "parent" in clip:
        m = under(m, groups[clip["parent"]]["transform"], (0, 0, 640, 360))
        assert pose["parents"] == [clip["parent"]]
    m = under(m, clip["transform"], clip["rect"])
    x, y, w, h = clip["rect"]
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    for (px, py), got in zip(corners, pose["corners"]):
        want = [r[0] * px + r[1] * py + r[2] for r in m]
        worst = max(worst, abs(want[0] - got[0]), abs(want[1] - got[1]))
assert worst < 0.002, worst
print("40 poses agree with Python")
