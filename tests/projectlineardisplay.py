"""The display bytes of tests/projectlineardisplay.vel from upstream's formulas.

Source: bs_linux_linear_to_bgra8 in src/linux/linear_seq.c, in double precision.
"""
import math
from pathlib import Path
import subprocess
import struct
import sys

root = sys.argv[1] + "/files/"
seen = 0


def code(x):
    x = 0.0 if x <= 0 else 1.0 if x >= 1 else 4.5 * x if x < 0.0180539685 else 1.0992968268 * x ** 0.45 - 0.0992968268
    return int(x * 255 + 0.5)


for line in open(sys.argv[1] + "/out.txt"):
    name, kind, *n, file = line.split()
    width, x, y, w, h, tow, toh = map(int, n)
    d = open(root + name, "rb").read()
    v = struct.unpack("<%de" % (len(d) // 2), d)
    pixel = lambda i, j: v[(j * width + i) * 4:(j * width + i) * 4 + 4]
    got = open(root + file, "rb").read()
    assert len(got) == tow * toh * 4
    clip = lambda i, low, n: max(low, min(low + n - 1, i))
    want = bytearray()
    for j in range(toh):
        py = (j + 0.5) * h / toh + y - 0.5
        fy = math.floor(py)
        for i in range(tow):
            px = (i + 0.5) * w / tow + x - 0.5
            fx = math.floor(px)
            tx, ty = px - fx, py - fy
            quad = [pixel(clip(a, x, w), clip(b, y, h)) for b in (fy, fy + 1) for a in (fx, fx + 1)]
            r, g, b, a = [(p * (1 - tx) + q * tx) * (1 - ty) + (s * (1 - tx) + t * tx) * ty for p, q, s, t in zip(*quad)]
            if kind == "opaque":
                a = 1.0
            elif a > 0:
                r, g, b = r / a, g / a, b / a
            else:
                r = g = b = 0.0
            want += bytes([code(b), code(g), code(r), int(min(1.0, max(0.0, a)) * 255 + 0.5)])
    assert bytes(want) == got, (line, sum(a != b for a, b in zip(want, got)))
    seen += 1
assert seen == 7

# Compare the Metal path against the CPU files without replacing them.
stage = Path(sys.argv[1]).resolve()
run = subprocess.run([stage / "run", stage.parents[2], "--gpu"], capture_output=True, text=True, timeout=20)
assert run.returncode == 0, run
if not run.stdout.startswith("skipped: "):
    assert run.stdout == "GPU previews ok\n", run
    assert run.stderr == "--gpu: linear preview stays on the CPU: signed linear preview needs double precision\n", run
print(run.stdout.strip())
