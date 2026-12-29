"""Project the corners of what tests/verifylens.vel found out of the frame, with a pinhole
camera written from upstream's description of the lens."""
import math
import re
import sys

out = open(sys.argv[1] + "/out.txt").read().splitlines()
W, H = 960.0, 540.0


def project(x, y, yaw, zoom, fu, su, focal=1.9):
    aspect = W / H
    a = (x / W - fu) * aspect * zoom
    b = (y / H - 0.5) * zoom
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    # Turned about the upright axis: a positive yaw brings the right side closer.
    px, py, pz = a * c, b, focal - a * s
    return (su + px * focal / pz / aspect) * W, (0.5 + py * focal / pz) * H


def box(x, y, w, h, lens):
    corners = [project(p, q, *lens) for p in (x, x + w) for q in (y, y + h)]
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def told(name):
    line = [l for l in out if l.startswith(name + " ")][0]
    return [float(v) for v in re.search(r"screen=\(([^)]*)\)", line).group(1).split(",")]


tilt = (24.0, 1.45, 0.88, 0.96)
for name, rect, lens in (
    ("box", (820, 260, 100, 24), tilt),
    ("picture", (820, 260, 100, 24), tilt),
    ("stamp", (820, 260, 100, 24), tilt),
    ("near", (0.36 * W, 0.45 * H, 0.28 * W, 0.1 * H), (0.0, 4.0, 0.5, 0.5)),
):
    got, want = told(name), box(*rect, lens)
    assert all(abs(g - w) < 1e-3 for g, w in zip(got, want)), (name, got, want)
print("corners agree")
