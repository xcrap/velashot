"""Compare packages/decimal with Python's repr and float, bit for bit."""
import os, struct, sys


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


stage = sys.argv[1]
count = small = 0
for line in open(os.path.join(stage, "written.txt")):
    word, text = line.split()
    x = struct.unpack("<d", struct.pack("<Q", int(word)))[0]
    assert repr(x) == text, (word, text, repr(x))
    count += 1
    small += 0 < abs(x) < 2.2250738585072014e-308
assert count == 200000 and small > 20000, (count, small)
more = 0
for line in open(os.path.join(stage, "read.txt")):
    word, text = line.split()
    assert bits(float(text)) == int(word), (word, text, bits(float(text)))
    more += 1
assert more == 60000, more
print(count, "doubles written and", more, "texts read as Python does")
