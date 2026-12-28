"""Compare packages/num with the C library through Python's math module."""
import math, struct, sys

f = lambda s: struct.unpack("<d", struct.pack("<Q", int(s)))[0]
seen = 0
for line in open(sys.argv[1] + "/out.txt"):
    name, x, y = line.split()
    x, y, want = f(x), f(y), None
    want = getattr(math, name)(x)
    scale = max(abs(want), 1e-300 if name == "exp" else 1e-3)
    assert abs(y - want) <= 4e-15 * scale, (name, x, y, want)
    seen += 1
assert seen == 3600, seen
