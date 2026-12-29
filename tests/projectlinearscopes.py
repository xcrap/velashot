"""The scopes of tests/projectlinearscopes.vel from upstream's definitions.

Source: src/project/render/linear_scopes.blood. Its means come from strips of 65536
pixels that are added up first, so the last digits match only in that order.
"""
import json
import math
import struct
import sys

root = sys.argv[1] + "/files/"
seen = 0


def load(name):
    d = open(root + name, "rb").read()
    v = struct.unpack("<%de" % (len(d) // 2), d)
    return list(zip(v[0::4], v[1::4], v[2::4]))


def luma(p):
    return p[2] * 722 + (p[0] * 2126 + p[1] * 7152)


def counts(values, white, low, high):
    bins = [0] * 256
    for v in values:
        bins[int(max(0, min(255, (v - low * white) / ((high - low) * white / 256))))] += 1
    return bins


for line in open(sys.argv[1] + "/out.txt"):
    name, width, options, got = line.rstrip("\n").split("\t")
    width, options, got = int(width), json.loads(options), json.loads(got)
    pixels = load(name)
    height = len(pixels) // width
    x, y, w, h = options.get("roi", [0, 0, width, height])
    strips, top = [], 0
    while top < height:
        rows = range(max(top, y), min(top + min(height, 65536 // width), height, y + h))
        if len(rows):
            strips.append([p for r in rows for p in pixels[r * width + x:r * width + x + w]])
        top += min(height, 65536 // width)
    part = [p for s in strips for p in s]
    n = len(part)
    assert n == w * h
    channels = [[p[k] for p in part] for k in range(3)]
    level = [luma(p) for p in part]

    def mean(f, white):
        total = 0.0
        for s in strips:
            run = 0.0
            for p in s:
                run += f(p)
            total += run
        # The exact sum is an independent check on the order above.
        assert abs(total - math.fsum(f(p) for p in part)) <= 1e-9 * white * n
        return total / (white * n)

    peak = max(max(c) for c in channels)
    first, channel = min((c.index(peak), k) for k, c in enumerate(channels) if peak in c)
    want = {
        "roi": [x, y, w, h], "n": n, "domain": "lin_rec709_scene", "encoding": "rgba16f",
        "alpha": "associated" if name == "c" else "opaque",
        "rgb": {"min": [min(c) for c in channels], "max": [max(c) for c in channels],
                "mean": [mean(lambda p: p[k], 1.0) for k in range(3)],
                "below_zero": [sum(v < 0 for v in c) for c in channels],
                "above_one": [sum(v > 1 for v in c) for c in channels]},
        "y": {"min": min(level) / 10000, "max": max(level) / 10000, "mean": mean(luma, 10000.0),
              "below_zero": sum(v < 0 for v in level), "above_one": sum(v > 10000 for v in level)},
        "negative_pixels": sum(min(p) < 0 for p in part), "highlight_pixels": sum(max(p) > 1 for p in part),
        "peak": peak, "peak_channel": "rgb"[channel], "peak_xy": [x + first % w, y + first // w]}
    if options.get("histogram"):
        low, high = min([0] + [min(c) for c in channels]), max(1, peak)
        want["histogram_range"] = [low, high]
        want["histogram"] = {"y": counts(level, 10000, low, high)}
        want["histogram"].update({k: counts(c, 1, low, high) for k, c in zip("rgb", channels)})
        assert all(sum(b) == n for b in got["histogram"].values())
    assert list(got) == list(want), "the order of the names"
    for key in want:
        assert got[key] == want[key], (name, options, key, got[key], want[key])
    seen += 1
assert seen == 6
