"""Compare packages/num with the C library through Python's math module."""
import math, struct, sys

f = lambda s: struct.unpack("<d", struct.pack("<Q", int(s)))[0]
MASK = (1 << 64) - 1


def mix64(x):
    """Blood's std.hash.mix64, from std/hash_fast.blood."""
    a = (x ^ (x >> 33)) * 18397679294719823053 & MASK
    b = (a ^ (a >> 33)) * 14181476777654086739 & MASK
    return b ^ (b >> 33)


seen = mixed = 0
for line in open(sys.argv[1] + "/out.txt"):
    name, x, y = line.split()
    if name == "mix":
        assert mix64(int(x)) == int(y), (x, y)
        mixed += 1
        continue
    x, y, want = f(x), f(y), None
    want = getattr(math, name)(x)
    scale = max(abs(want), 1e-300 if name == "exp" else 1e-3)
    assert abs(y - want) <= 4e-15 * scale, (name, x, y, want)
    seen += 1
assert seen == 3600 and mixed == 40, (seen, mixed)
