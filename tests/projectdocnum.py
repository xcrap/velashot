"""Compare packages/projectdocnum with Python's repr and float."""
import os, struct, sys

n = 0
for line in open(os.path.join(sys.argv[1], "numbers.txt")):
    bits, text = line.split()
    x = struct.unpack("<d", struct.pack("<Q", int(bits)))[0]
    assert repr(x) == text, (bits, text, repr(x))
    n += 1
assert n > 50000, n
print(n, "floats agree with Python")
