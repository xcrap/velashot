"""Work out the glows of tests/reveal.vel again, pixel by pixel, from the text of
src/mac/fx_glow_mac.m: no separable filters, no skipped rows, one texel at a time."""
import math
import os
import sys

TAPS = [1, 6, 15, 20, 15, 6, 1]


def read(path, w, h):
    v = [float(x) for x in open(path).read().split()]
    assert len(v) == w * h * 4, (path, len(v))
    return [[v[(y * w + x) * 4:(y * w + x) * 4 + 4] for x in range(w)] for y in range(h)]


def glow(img, w, h, threshold, knee, radius, decay, intensity, falloff, tint, strength):
    def bright(c):
        d = min(c[3], max(c[:3])) - c[3] * threshold
        k = c[3] * knee
        s = min(max(d + k, 0), 2 * k)
        return max(d, s * s / max(4 * k, 1e-20))

    octaves = 0.5 * math.log2(1 + 0.25 * radius * radius)
    pad = (min(w // 24, 3), min(h // 24, 3))
    ratio, energy = 2 ** (1 - 2 * decay), 1.0
    sizes, weights = [], []
    x = y = row = 0
    grid = (w, h)
    while len(sizes) < 8 and len(sizes) < octaves:
        grid = ((grid[0] + 1) // 2, (grid[1] + 1) // 2)
        size = (grid[0] + 2 * pad[0], grid[1] + 2 * pad[1])
        if x + size[0] > w:
            x, y, row = 0, y + row, 0
        if y + size[1] > h:
            break
        weights.append(energy * min(1, octaves - len(sizes)))
        sizes.append(size)
        energy *= ratio
        x += size[0]
        row = max(row, size[1])
        if grid == (1, 1):
            break
    src, shift = [[max(bright(c), 0) for c in r] for r in img], (2 * pad[0], 2 * pad[1])
    levels = []
    for size in sizes:
        sh, sw = len(src), len(src[0])
        out = []
        for qy in range(size[1]):
            line = []
            for qx in range(size[0]):
                total = 0.0
                for j in range(7):
                    py = 2 * qy - shift[1] - 3 + j
                    if 0 <= py < sh:
                        for i in range(7):
                            px = 2 * qx - shift[0] - 3 + i
                            if 0 <= px < sw:
                                total += TAPS[i] * TAPS[j] * src[py][px]
                line.append(total / 4096)
            out.append(line)
        levels.append(out)
        src, shift = out, pad

    def expand(level, qx, qy):
        fx = [1, 15, 15, 1] if qx & 1 else [6, 20, 6]
        fy = [1, 15, 15, 1] if qy & 1 else [6, 20, 6]
        total = 0.0
        for j, b in enumerate(fy):
            py = qy // 2 - 1 + j
            if 0 <= py < len(level):
                for i, a in enumerate(fx):
                    px = qx // 2 - 1 + i
                    if 0 <= px < len(level[0]):
                        total += a * b * level[py][px]
        return total / 1024

    total = weights[-1]
    for i in range(len(levels) - 1, 0, -1):
        share = total / (total + weights[i - 1])
        total += weights[i - 1]
        fine = levels[i - 1]
        levels[i - 1] = [[v + (expand(levels[i], x + pad[0], y + pad[1]) - v) * share for x, v in enumerate(r)] for y, r in enumerate(fine)]
    ink = [t * strength for t in tint] + [max(tint) * strength]
    gain = min(intensity, 16) * min(1, octaves)
    out = []
    for y in range(h):
        line = []
        for x in range(w):
            c = img[y][x]
            c = [min(max(v, 0), c[3]) for v in c[:3]] + [c[3]]
            light = gain * expand(levels[0], x + 2 * pad[0], y + 2 * pad[1])
            k = (light / (1 + light)) ** falloff if light > 0 else 0
            line.append([v + (1 - v) * g * k for v, g in zip(c, ink)])
        out.append(line)
    return out, len(sizes)


def main():
    stage = sys.argv[1]
    cases = [
        (97, 61, (0.18, 0.12, 7.0, 0.66, 0.9, 0.75)),
        (160, 61, (0.55, 0.2, 48.0, 0.4, 2.0, 1.3)),
        (97, 30, (0.0, 0.0, 92.0, 0.0, 16.0, 1.0)),
    ]
    for i, (w, h, g) in enumerate(cases):
        before = read(os.path.join(stage, f"glow{i}.in"), w, h)
        got = read(os.path.join(stage, f"glow{i}.out"), w, h)
        want, levels = glow(before, w, h, *g, (0.98, 0.3, 0.01), 0.8)
        worst = max(abs(a - b) for r, s in zip(got, want) for c, d in zip(r, s) for a, b in zip(c, d))
        lit = max(abs(a - b) for r, s in zip(got, before) for c, d in zip(r, s) for a, b in zip(c, d))
        if worst > 1e-9:
            sys.exit(f"glow {i} is off by {worst}")
        if lit < 0.02 or levels < 1:
            sys.exit(f"glow {i} lit nothing")


main()
