"""Take the sheets apart: panels, colors and letters."""
import sys
from math import floor
from pathlib import Path

stage = Path(sys.argv[1])
width = dict(l.split() for l in (stage / "out.txt").read_text().splitlines())


def load(name, channels=3):
    d = (stage / name).read_bytes()
    w = int(width.get(name.split(".")[0], 320))
    p = [tuple(d[i:i + channels]) for i in range(0, len(d), channels)]
    return [p[i:i + w] for i in range(0, len(p), w)]


byte = lambda v: min(max(floor(v + 0.5), 0), 255)
luma = lambda p: 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
a, b, sheet, heat, crops, lights = [load(n + ".rgb") for n in ("a", "b", "sheet", "heat", "crops", "lights")]
assert (len(sheet[0]), len(sheet)) == (320 * 4 + 6, 246)
tenth = {320 * k // 10 for k in range(1, 10)}
rows = {200 * k // 10 for k in range(1, 10)}
for y in range(200):
    for x in range(320):
        p, q = a[y][x], b[y][x]
        want = (byte(abs(q[0] - p[0]) * 6), byte(abs(q[1] - p[1]) * 6), byte(abs(q[2] - p[2]) * 6))
        got = sheet[46 + y][966 + x]
        assert got in (want, (255, 196, 64)), (x, y, got, want)
        if x not in tenth and y not in rows:
            assert sheet[46 + y][x] == p and sheet[46 + y][322 + x] == q
            assert sheet[46 + y][644 + x] == (byte(luma(q)), byte(luma(p)), byte(luma(p)))
        elif (x in tenth) != (y in rows):
            s = 90 if x == 160 or y == 100 else 52
            assert sheet[46 + y][x] == tuple((u * (255 - s) + v * s + 127) // 255 for u, v in zip(p, (220, 230, 255)))
        d = (luma(q) - luma(p)) * 4 / 255
        t = min(abs(d), 1)
        want = ((11 + 244 * t ** .7, 11 + 145 * t * (1 - .35 * t), 16 + 20 * t * t) if d >= 0
                else (11 + 35 * t * t, 11 + 140 * t, 16 + 239 * t ** .7))
        assert heat[24 + y][x] == tuple(map(byte, want)), (x, y)
assert any(p == (255, 196, 64) for row in sheet[46:] for p in row[966:]), "the worst tile has a frame"

# "REF" in the label row.
want = ["####. ##### #####", "#...# #.... #....", "#...# #.... #....", "####. ####. ####.", "#.#.. #.... #....", "#..#. #.... #....", "#...# ##### #...."]
got = ["".join("#" if sheet[34 + r][6 + c] == (168, 174, 192) else "." for c in range(17)) for r in range(7)]
assert [w.replace(" ", ".") for w in want] == got, "\n".join(got)

# The first crop is 40 x 20 at four times its size, so its pixels stay sharp.
assert len(crops) == 2 * 184 - 2 and len(crops[0]) == 484
for y in range(80):
    for x in range(160):
        assert crops[22 + 40 + y][x] == a[70 + y // 4][110 + x // 4]
        assert crops[22 + 40 + y][162 + x] == b[70 + y // 4][110 + x // 4]
assert crops[23][0] == (14, 14, 20)

back = int(width["backdrop"])
back = (back >> 16, back >> 8 & 255, back & 255)
front = lambda p: any(abs(u - v) > 60 for u, v in zip(p, back))
colors = {(True, True): (240, 244, 250, 200), (True, False): (40, 225, 245, 230), (False, True): (250, 75, 75, 230), (False, False): (0, 0, 0, 0)}
seen = set()
for ra, rb, rm in zip(a, b, load("mask.rgba", 4)):
    for p, q, m in zip(ra, rb, rm):
        seen.add((front(p), front(q)))
        assert m == colors[front(p), front(q)]
assert len(seen) == 4
assert any(p == (80, 240, 255) for row in lights for p in row), "the highlight has a cross"
print("all panels agree")
