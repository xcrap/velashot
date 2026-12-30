"""Measure the pictures of tests/measure.vel again, one pixel at a time, from
the definitions in upstream's verify/measure."""
import sys
from math import ceil, exp, floor, log10, sqrt
from pathlib import Path

stage = Path(sys.argv[1])
W, H = 97, 61


def load(name, w, h):
    data = (stage / name).read_bytes()
    assert len(data) == w * h * 3, name
    return [[tuple(data[(y * w + x) * 3:(y * w + x) * 3 + 3]) for x in range(w)] for y in range(h)]


a, b = load("a.rgb", W, H), load("b.rgb", W, H)
parts, key = {"": []}, ""
for line in (stage / "out.txt").read_text().split("\n"):
    if line and line[0].isalpha():
        key = line
        parts[key] = []
    elif line:
        parts[key].append(float(line.split()[1]))
r = parts[""]
FIELDS = """Width Height RenderWidth RenderHeight Resized Backdrop
 Mae MaeR MaeG MaeB Rmse Psnr MaxError P50 P90 P95 P99 BiasR BiasG BiasB
 Sharp SharpRender SharpRatio SubjectSharp SubjectSharpRender SubjectSharpRatio
 Iou Dice Precision Recall AreaPx AreaRender AreaRatio SubjectMae BackdropMae
 X0 Y0 X1 Y1 RenderX0 RenderY0 RenderX1 RenderY1
 CenterX CenterY RenderCenterX RenderCenterY Dx Dy DxShare DyShare LeftDx RightDx TopDy BottomDy
 Aligned AlignDx AlignDy AlignMae AlignDrop PatchesPassed PatchTolerance
 White Clipped Black Fireflies WhiteRender ClippedRender BlackRender FirefliesRender
 CompassAt TilesAt Tiles PatchesAt Patches ProfileAt Profile""".split()
f = dict(zip(FIELDS, r))
worst = 0.0


def near(name, got, want, slack=1e-9):
    global worst
    worst = max(worst, abs(got - want))
    assert abs(got - want) <= slack, "%s: got %r, expected %r" % (name, got, want)


pixels = [(x, y) for y in range(H) for x in range(W)]
luma = lambda p: 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
errors = sorted(abs(b[y][x][c] - a[y][x][c]) for x, y in pixels for c in range(3))
n = len(pixels)
near("mae", f["Mae"], sum(errors) / (3 * n))
near("rmse", f["Rmse"], sqrt(sum(e * e for e in errors) / (3 * n)))
near("psnr", f["Psnr"], 20 * log10(255 / f["Rmse"]))
near("max", f["MaxError"], errors[-1])
for p in (50, 90, 95, 99):
    near("p%d" % p, f["P%d" % p], errors[(3 * n - 1) * p // 100])
for c, k in enumerate("RGB"):
    near("bias " + k, f["Bias" + k], sum(b[y][x][c] - a[y][x][c] for x, y in pixels) / n)

ring = [(x, y) for x, y in pixels if x < 2 or y < 2 or x + 2 >= W or y + 2 >= H]
median = lambda c: sorted(a[y][x][c] for x, y in ring)[(len(ring) - 1) // 2]
bg = [median(c) for c in range(3)]
near("backdrop", f["Backdrop"], bg[0] * 65536 + bg[1] * 256 + bg[2])
front = lambda p: any(abs(p[c] - bg[c]) > 18 for c in range(3))
ma = {(x, y) for x, y in pixels if front(a[y][x])}
mb = {(x, y) for x, y in pixels if front(b[y][x])}
near("iou", f["Iou"], len(ma & mb) / len(ma | mb))
near("dice", f["Dice"], 2 * len(ma & mb) / (len(ma) + len(mb)))
near("precision", f["Precision"], len(ma & mb) / len(mb))
near("recall", f["Recall"], len(ma & mb) / len(ma))
near("center", f["CenterX"], sum(x for x, _ in ma) / len(ma))
near("center", f["RenderCenterY"], sum(y for _, y in mb) / len(mb))
part = lambda m: sum(abs(b[y][x][c] - a[y][x][c]) for x, y in m for c in range(3)) / (3 * len(m))
near("subject", f["SubjectMae"], part(ma | mb))
near("backdrop error", f["BackdropMae"], part(set(pixels) - (ma | mb)))

G = [0.001937, 0.017817, 0.086944, 0.224810, 0.336984, 0.224810, 0.086944, 0.017817, 0.001937]
clamp = lambda i, m: min(max(i, 0), m)


def detail(p):
    y = [[luma(q) for q in row] for row in p]
    t = [[sum(G[k] * y[j][clamp(i + k - 4, W - 1)] for k in range(9)) for i in range(W)] for j in range(H)]
    return [[y[j][i] - sum(G[k] * t[clamp(j + k - 4, H - 1)][i] for k in range(9)) for i in range(W)] for j in range(H)]


da, db = detail(a), detail(b)
rms = lambda d, m: sqrt(sum(d[y][x] ** 2 for x, y in m) / len(m))
near("sharp", f["Sharp"], rms(da, pixels))
near("sharp", f["SharpRender"], rms(db, pixels))
near("subject sharp", f["SubjectSharp"], rms(da, ma | mb))


def flies(p):
    count = 0
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            box = sorted(luma(p[y + j][x + i]) for j in (-1, 0, 1) for i in (-1, 0, 1))
            c = luma(p[y][x])
            count += c - box[4] > 60 and c - box[7] > 30
    return count


assert flies(a) > 3 and flies(b) > 3, "the pictures need fireflies"
near("fireflies", f["Fireflies"], flies(a))
near("fireflies", f["FirefliesRender"], flies(b))
near("white", f["White"], sum(p == (255, 255, 255) for row in a for p in row))
near("clipped", f["ClippedRender"], sum(max(p) >= 252 for row in b for p in row))

shifts = []
for dy in range(-5, 6):
    for dx in range(-5, 6):
        s = [abs(a[y + dy][x + dx][c] - b[y][x][c]) for x, y in pixels if 0 <= x + dx < W and 0 <= y + dy < H for c in range(3)]
        shifts.append((sum(s) / len(s), dy, dx))
error, dy, dx = min(shifts)
assert dx == 3, "the best shift is the one of the scene"
near("align", f["AlignDx"], dx)
near("align", f["AlignDy"], dy)
near("aligned", f["AlignMae"], error)

for k, (ux, uy) in enumerate([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]):
    d = 1.0 if ux == 0 or uy == 0 else sqrt(0.5)
    for side, m in enumerate((ma, mb)):
        s, far = 1, 0
        while True:
            x, y = f["CenterX"] + ux * d * s, f["CenterY"] + uy * d * s
            if x < 0 or y < 0 or x >= W or y >= H:
                break
            if (int(x), int(y)) in m:
                far = s
            s += 1
        near("compass", r[int(f["CompassAt"]) + 2 * k + side], far)

tiles = []
for ty in range(5):
    for tx in range(8):
        x0, x1, y0, y1 = tx * W // 8, (tx + 1) * W // 8, ty * H // 5, (ty + 1) * H // 5
        e = [abs(b[y][x][c] - a[y][x][c]) for y in range(y0, y1) for x in range(x0, x1) for c in range(3)]
        tiles.append((sum(e) / len(e), tx, ty, max(e)))
tiles.sort(key=lambda t: -t[0])
at = int(f["TilesAt"])
for i in range(6):
    t = r[at + i * 11:]
    near("tile", t[6], tiles[i][0])
    assert (t[0], t[1], t[7]) == (tiles[i][1], tiles[i][2], tiles[i][3]), "tile order"

p = r[int(f["PatchesAt"]):]
x0, y0, x1, y1 = floor(0.3 * W), floor(0.2 * H), ceil(0.8 * W), ceil(0.9 * H)
assert p[:4] == [x0, y0, x1, y1], "patch corners"
box = [(x, y) for y in range(y0, y1) for x in range(x0, x1)]
for side, pic in enumerate((a, b)):
    v = [pic[y][x] for x, y in box]
    mean = [sum(q[c] for q in v) / len(v) for c in range(3)]
    for c in range(3):
        near("patch mean", p[4 + 3 * side + c], mean[c])
    spread = sum(q[c] ** 2 for q in v for c in range(3)) / (3 * len(v)) - sum(m * m for m in mean) / 3
    near("patch spread", p[15 + side], sqrt(spread))
    near("patch saturation", p[18 + side], sum((max(q) - min(q)) / max(q) for q in v) / len(v))
    near("patch luma", p[20 + side], sum(map(luma, v)) / len(v))
    near("patch sharp", p[22 + side], rms((da, db)[side], box))


def bilinear(p, w, h, x, y, c):
    i, j = floor(x), floor(y)
    q = lambda u, v: p[clamp(v, h - 1)][clamp(u, w - 1)][c]
    fx, fy = x - i, y - j
    return (q(i, j) * (1 - fx) + q(i + 1, j) * fx) * (1 - fy) + (q(i, j + 1) * (1 - fx) + q(i + 1, j + 1) * fx) * fy


at = int(f["ProfileAt"])
for i in range(7):
    s = r[at + i * 9:]
    x, y = 3.5 + 86.5 * i / 6, 2.25 + 52.75 * i / 6
    for c in range(3):
        near("profile", s[3 + c], bilinear(a, W, H, x, y, c))
        near("profile", s[6 + c], bilinear(b, W, H, x, y, c))

def area(x, y, w, h, c):
    def decode(v):
        v /= 255
        return v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
    def taps(i, src, dst):
        left, right = i * src / dst, (i + 1) * src / dst
        for j in range(floor(left), -floor(-right)):
            yield j, (min(right, j + 1) - max(left, j)) / (right - left)
    linear = sum(decode(a[j][i][c]) * u * v for j, v in taps(y, H, h) for i, u in taps(x, W, w))
    return 255 * (12.92 * linear if linear <= .0031308 else 1.055 * linear ** (1 / 2.4) - .055)


for name, w, h in (("small.rgb", 40, 29), ("large.rgb", 150, 100)):
    p = load(name, w, h)
    for y in range(h):
        for x in range(w):
            for c in range(3):
                v = area(x, y, w, h, c) if w < W else bilinear(a, W, H, (x + 0.5) * W / w - 0.5, (y + 0.5) * H / h - 0.5, c)
                assert abs(p[y][x][c] - v) <= 0.5 + 1e-9, name

q = parts["relight"]
union = [(a[y][x], b[y][x], x, y) for y in range(H) for x in range(W) if front(a[y][x]) or front(b[y][x])]
near("relight pixels", q[4], len(union))
near("relight error", q[5], sum(abs(s[c] - t[c]) for s, t, _, _ in union for c in range(3)) / (3 * len(union)))
near("frozen", q[7], sum(all(abs(s[c] - t[c]) < 4 for c in range(3)) for s, t, _, _ in union) / len(union))
half = lambda v: floor(v + 0.5)
for side in (0, 1):
    v = sorted(half(luma(u[side])) for u in union)
    t = v[(len(v) - 1) * 95 // 100]
    if v.count(t) * 5 > len(v) and t < v[-1]:
        t += 1
    hot = [(u[2], u[3]) for u in union if half(luma(u[side])) >= t]
    near("highlight x", q[8 + 2 * side], sum(x for x, _ in hot) / len(hot))
    near("highlight y", q[9 + 2 * side], sum(y for _, y in hot) / len(hot))
print("largest difference", worst)
