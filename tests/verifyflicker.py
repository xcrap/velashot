"""Search the motion of a small noisy pair again, one block at a time."""
import statistics
import sys
from pathlib import Path

stage = Path(sys.argv[1])
W, H = 45, 34
a, b = ((stage / n).read_bytes() for n in ("a.rgb", "b.rgb"))
got = {l.split()[0]: list(map(float, l.split()[1:])) for l in (stage / "out.txt").read_text().splitlines()}


def luma(p):
    return [(0.2126 * p[i] + 0.7152 * p[i + 1] + 0.0722 * p[i + 2]) / 255 for i in range(0, len(p), 3)]


def smaller(p, w, h):
    nw, nh = max(w // 2, 1), max(h // 2, 1)
    return [(p[2 * y * w + 2 * x] + p[2 * y * w + 2 * x + 1] + p[(2 * y + 1) * w + 2 * x] + p[(2 * y + 1) * w + 2 * x + 1]) / 4
            for y in range(nh) for x in range(nw)], nw, nh


def clamp(v, n):
    return min(max(v, 0), n - 1)


def match(p, q, w, h, r, coarse):
    bw, bh = (w + 7) // 8, (h + 7) // 8
    out = {}
    for by in range(bh):
        for bx in range(bw):
            px, py = (0, 0)
            if coarse:
                cw, ch = 1 + max(k[0] for k in coarse), 1 + max(k[1] for k in coarse)
                px, py = (2 * v for v in coarse[min(bx // 2, cw - 1), min(by // 2, ch - 1)])
            best = None
            for dy in range(py - r, py + r + 1):
                for dx in range(px - r, px + r + 1):
                    cost = sum(abs(q[y * w + x] - p[clamp(y - dy, h) * w + clamp(x - dx, w)])
                               for y in range(by * 8, min(by * 8 + 8, h)) for x in range(bx * 8, min(bx * 8 + 8, w)))
                    cost += 1e-5 * (abs(dx) + abs(dy))
                    if best is None or cost < best[0] - 1e-12:
                        best = cost, dx, dy
            out[bx, by] = best[1:]
    return out


def blur(p, r):
    return [sum(p[clamp(y + j, H) * W + clamp(x + i, W)] for j in range(-r, r + 1) for i in range(-r, r + 1)) / (2 * r + 1) ** 2
            for y in range(H) for x in range(W)]


p, q = luma(a), luma(b)
p1, w1, h1 = smaller(p, W, H)
q1, _, _ = smaller(q, W, H)
p2, w2, h2 = smaller(p1, w1, h1)
q2, _, _ = smaller(q1, w1, h1)
flow = match(p, q, W, H, 2, match(p1, q1, w1, h1, 2, match(p2, q2, w2, h2, 4, None)))
rest = []
for y in range(H):
    for x in range(W):
        dx, dy = flow[x // 8, y // 8]
        rest.append(q[y * W + x] - p[clamp(y - dy, H) * W + clamp(x - dx, W)])
want = [statistics.pstdev(v) for v in ([y - x for x, y in zip(p, q)], rest, blur(rest, 1), blur(rest, 4))]
worst = max(abs(x - y) for x, y in zip(got["pair"], want))
assert worst < 1e-12, (got["pair"], want)
assert want[1] < want[0] / 2

top, dl, dc, n = 0, 0, 0, 0
for gy in range(7):
    for gx in range(9):
        cells = [(y * W + x) * 3 for y in range(gy * H // 7, (gy + 1) * H // 7) for x in range(gx * W // 9, (gx + 1) * W // 9)]
        m, c = ([sum(v[i + k] for i in cells) / len(cells) / 255 for k in range(3)] for v in (a, b))
        weigh = (0.2126, 0.7152, 0.0722)
        l = abs(sum(k * (y - x) for k, x, y in zip(weigh, m, c)))
        d = sum(abs(y - x) for x, y in zip(m, c)) / 3
        top, dl, dc = max(top, max(l, d) / 0.01), max(dl, l), max(dc, d)
        n += max(l, d) / 0.01 >= 3 and max(l, d) >= 0.04
assert all(abs(x - y) < 1e-9 for x, y in zip(got["pops"], (top, dl, dc, n))), (got["pops"], top, dl, dc, n)
print("largest difference", worst, "| pops", n)
