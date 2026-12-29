"""Follows every point of the planned artwork to the canvas and compares it with the SVG."""
import json
import sys
from math import cos, hypot, pi, sin

stage = sys.argv[1]
lines = [l for l in open(stage + "/out.txt", encoding="utf-8").read().splitlines() if l.startswith("{")]


def points(commands):
    return [(row[i], row[i + 1]) for row in commands for i in range(1, len(row), 2)]


def canvas(plan):
    """Clip id -> the points of its path on the canvas, through the rect and the groups."""
    groups = {op["id"]: op["group"] for op in plan["ops"] if op["op"] == "group"}
    sources = {op["id"]: op["source"] for op in plan["ops"] if op["op"] == "generate"}
    out = {}
    for op in plan["ops"]:
        if op["op"] != "add":
            continue
        clip = op["clip"]
        source = sources[clip["src"]]
        x, y, w, h = clip["rect"]
        bw, bh = source["viewbox"]
        fit = min(w / bw, h / bh)
        ps = [complex(x + (w - bw * fit) / 2 + px * fit, y + (h - bh * fit) / 2 + py * fit) for px, py in points(source["commands"])]
        parent = clip["parent"]
        while parent:
            t = groups[parent]["transform"]
            a = t["scale_x"] * complex(cos(t["rotation"] * pi / 180), sin(t["rotation"] * pi / 180))
            ps = [p * a + complex(t["tx"], t["ty"]) for p in ps]
            parent = groups[parent].get("parent")
        out[clip["id"]] = ps
    return out


def close(a, b):
    assert abs(a - b) < 1e-9, (a, b)


for line, scale, ox, oy in ((lines[0], 3, 20, 30), (lines[1], 1, 0, 0)):
    plan = json.loads(line)
    assert (plan["paths"], plan["groups"], plan["track"]) == (3, 4, 1)
    art = canvas(plan)
    # The circle turns a quarter about its own center, which moves by (10, 5).
    center = complex(30 * scale + ox, 25 * scale + oy)
    ring = art["svg.p001"]
    ends = [ring[0]] + ring[3::3]
    for p in ends:
        close(abs(p - center), 8 * scale)
    # It starts at the top of the box, now on the right.
    close(ends[0], center + 8 * scale)
    # Eight cubics leave a circle by at most 5 millionths of its radius.
    worst = 0
    for i in range(8):
        p = [ring[0] if i == 0 else ring[i * 3]] + ring[i * 3 + 1:i * 3 + 4]
        for k in range(101):
            t = k / 100
            s = 1 - t
            q = p[0] * s**3 + 3 * p[1] * s * s * t + 3 * p[2] * s * t * t + p[3] * t**3
            worst = max(worst, abs(abs(q - center) / (8 * scale) - 1))
    assert worst < 5e-6, worst
    corner = art["svg.p002"]
    for p, (x, y) in zip(corner, ((50, 10), (70, 10), (70, 30))):
        close(p, complex(x * scale + ox, y * scale + oy))
    box = art["svg.p003"]
    assert abs(min(p.real for p in box) - (70 * scale + ox)) < 1e-9 and abs(max(p.imag for p in box) - (47 * scale + oy)) < 1e-9
    source = {op["id"]: op["source"] for op in plan["ops"] if op["op"] == "generate"}
    assert source["svg.p001.path"]["fill"] == "#ff8800" and "stroke" not in source["svg.p001.path"]
    assert source["svg.p002.path"]["stroke"] == "#FFFFFF" and "fill" not in source["svg.p002.path"]
    assert [c[0] for c in source["svg.p002.path"]["commands"]] == ["M", "L", "L"]
first = json.loads(lines[0])
assert (first["start"], first["end"], first["scale"], first["offset"]) == (10, 70, 3.0, [20.0, 30.0])
assert '"scale":1,"offset":[0,0]' in lines[1]
print("artwork lands within 1e-9 pixels, circle error", "%.2g" % worst)
