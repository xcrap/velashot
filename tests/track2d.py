"""Repeat upstream's pyramid, corners and Lucas-Kanade in Python with its f32 steps
and compare them with packages/track2d, which works in f64.

Written from src/stage/tracking/{pyramid,corners,klt}.blood, without the Vela code.
The frames are those of `listing` in tests/track2d.vel.
"""
import math, struct, sys

M = 0xFFFFFFFFFFFFFFFF
pack = struct.Struct("<f")
double = lambda s: struct.unpack("<d", struct.pack("<Q", int(s)))[0]


def r(x):
    """Round to f32."""
    return pack.unpack(pack.pack(x))[0]


def splitmix(x):
    z = (x + 0x9E3779B97F4A7C15) & M
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & M
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & M
    return z ^ (z >> 31)


CELLS = [splitmix(i) % 200 + 20 for i in range(64 * 64)]
W, H = 112, 96


def tiles(dx, dy, edge):
    out = []
    for y in range(H):
        for x in range(W):
            u, v = 10 * x + dx, 10 * y + dy
            i, a, b = v // 60 * 64 + u // 60, u % 60, v % 60
            if x >= edge:
                i += 2000
            top = CELLS[i] * (60 - a) + CELLS[i + 1] * a
            low = CELLS[i + 64] * (60 - a) + CELLS[i + 65] * a
            out.append((top * (60 - b) + low * b) // 3600)
    return out


def pyramid(base):
    levels = [(W, H, base)]
    for _ in range(2):
        w, h, p = levels[-1]
        dw, dh = (w + 1) // 2, (h + 1) // 2
        out = []
        for y in range(dh):
            for x in range(dw):
                total = 0
                for j, m in enumerate((1, 4, 6, 4, 1)):
                    row = min(max(2 * y + j - 2, 0), h - 1) * w
                    for i, n in enumerate((1, 4, 6, 4, 1)):
                        total += m * n * p[row + min(max(2 * x + i - 2, 0), w - 1)]
                out.append((total + 128) >> 8)
        levels.append((dw, dh, out))
    return levels


def corners(p, spacing=8, quality=r(0.01), border=7, budget=40):
    score = [0.0] * (W * H)
    for y in range(2, H - 2):
        for x in range(2, W - 2):
            xx = xy = yy = 0
            for j in (-1, 0, 1):
                for i in (-1, 0, 1):
                    at = (y + j) * W + x + i
                    gx, gy = p[at + 1] - p[at - 1], p[at + W] - p[at - W]
                    xx, xy, yy = xx + gx * gx, xy + gx * gy, yy + gy * gy
            d = xx - yy
            inner = r(r(d * d) + r(r(4.0 * xy) * xy))
            score[y * W + x] = r(0.5 * r(r(xx + yy) - r(math.sqrt(inner))))
    peaks = []
    for y in range(border, H - border):
        for x in range(border, W - border):
            at = y * W + x
            v = score[at]
            before = [score[at - W - 1], score[at - W], score[at - W + 1], score[at - 1]]
            after = [score[at + W - 1], score[at + W], score[at + W + 1], score[at + 1]]
            if v > 0 and all(v > s for s in before) and all(v >= s for s in after):
                peaks.append((-v, at))
    peaks.sort()
    taken = []
    for v, at in peaks:
        if -v < r(-peaks[0][0] * quality) or len(taken) == budget:
            break
        x, y = at % W, at // W
        if all((x - i) ** 2 + (y - j) ** 2 >= spacing**2 for i, j in taken):
            taken.append((x, y))
    return taken


def weights(x, y):
    fx, fy = r(x - int(x)), r(y - int(y))
    gx, gy = r(1.0 - fx), r(1.0 - fy)
    return r(gx * gy), r(fx * gy), r(gx * fy), r(fx * fy)


def patch(p, w, at, n, f):
    out = []
    for y in range(n):
        for x in range(n):
            i = at + y * w + x
            s = r(r(p[i] * f[0]) + r(p[i + 1] * f[1]))
            out.append(r(r(s + r(p[i + w] * f[2])) + r(p[i + w + 1] * f[3])))
    return out


def inside(x, y, w, h, radius):
    return x >= radius and y >= radius and x < w - radius - 1 and y < h - radius - 1


def settle(a, b, px, py, x, y):
    w, h, src = a
    dst = b[2]
    if not inside(px, py, w, h, 6):
        return None
    tile = patch(src, w, (int(py) - 6) * w + int(px) - 6, 13, weights(px, py))
    xx = xy = yy = total = squares = 0.0
    sites = []
    for j in range(1, 12):
        for i in range(1, 12):
            at = j * 13 + i
            g = tile[at]
            gx, gy = r(r(tile[at + 1] - tile[at - 1]) * 0.5), r(r(tile[at + 13] - tile[at - 13]) * 0.5)
            sites.append((g, gx, gy))
            xx, xy, yy = r(xx + r(gx * gx)), r(xy + r(gx * gy)), r(yy + r(gy * gy))
            total, squares = r(total + g), r(squares + r(g * g))
    det, trace = r(r(xx * yy) - r(xy * xy)), r(xx + yy)
    if det <= r(60.0 * trace) or det <= r(r(r(0.0001) * trace) * trace):
        return None
    for step in range(20):
        if not inside(x, y, w, h, 5):
            return None
        seen = patch(dst, w, (int(y) - 5) * w + int(x) - 5, 11, weights(x, y))
        bx = by = error = 0.0
        for (g, gx, gy), s in zip(sites, seen):
            t = r(g - s)
            bx, by, error = r(bx + r(t * gx)), r(by + r(t * gy)), r(error + r(t * t))
        dx = r(r(r(yy * bx) - r(xy * by)) / det)
        dy = r(r(r(xx * by) - r(xy * bx)) / det)
        x, y = x + dx, y + dy
        delta = r(r(dx * dx) + r(dy * dy))
        if delta < r(0.000004) or step == 19:
            most = r(r(r(0.6) * r(squares - r(r(total * total) / 121.0))) + 1936.0)
            if delta > r(0.04) or error > most or not inside(x, y, w, h, 5):
                return None
            return x, y
    return None


def follow(a, b, x, y):
    q = (x, y)
    for level in (2, 1, 0):
        k = float(1 << level)
        found = settle(a[level], b[level], x / k, y / k, q[0] / k, q[1] / k)
        if found:
            q = found[0] * k, found[1] * k
        elif level == 0:
            return None
    return q


def main():
    lines = [line.split() for line in open(sys.argv[1] + "/out.txt")]
    a, b = pyramid(tiles(0, 0, W)), pyramid(tiles(23, 16, 76))
    total = 0
    for byte in [W, 0, H, 0, 3] + [0] * 11 + b[0][2] + b[1][2] + b[2][2]:
        total = (total * 31 + byte) & M
    got = next(line for line in lines if line[0] == "pyramid")
    assert int(got[1]) == total, "the pyramids differ"

    points = [line[1:] for line in lines if line[0] == "point"]
    assert [(int(p[0]), int(p[1])) for p in points] == corners(a[0][2]), "the corners differ"
    worst, kept, off = 0.0, 0, 0.0
    for px, py, ok, mx, my in points:
        x, y = float(px), float(py)
        q = follow(a, b, x, y)
        back = q and follow(b, a, *q)
        good = bool(back) and (x - back[0]) ** 2 + (y - back[1]) ** 2 <= 0.75**2
        assert good == (ok == "1"), f"point {px}, {py} holds in only one of the two"
        if good:
            kept += 1
            worst = max(worst, abs(double(mx) - q[0]), abs(double(my) - q[1]))
            off = max(off, math.hypot(double(mx) - x + 2.3, double(my) - y + 1.6))
    print(f"{len(points)} corners, {kept} matches, f32 differs by {worst:.2e} px, motion error {off:.3f} px")
    assert len(points) == 40 and 15 <= kept <= 35
    assert worst < 1.0e-4, worst


main()
