"""Check packages/color against the IEC 61966-2-1 formula, other transfer curves
in Python's math, and Python's own number parser."""
import math, struct, sys

number = lambda s: struct.unpack("<d", struct.pack("<Q", int(s)))[0]


def decode(byte):
    s = byte / 255
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def rec709(x):
    a, b = 1.099296826809442, 0.018053968510807
    return 4.5 * x if x < b else a * x ** 0.45 - (a - 1)


def rec709_back(x):
    a, b = 1.099296826809442, 0.018053968510807
    return x / 4.5 if x < 4.5 * b else ((x + a - 1) / a) ** (1 / 0.45)


def pq(x):
    p = x ** 0.1593017578125
    return ((0.8359375 + 18.8515625 * p) / (1 + 18.6875 * p)) ** 78.84375


def pq_back(x):
    p = x ** (1 / 78.84375)
    d = 18.8515625 - 18.6875 * p
    return (max(0, p - 0.8359375) / d) ** (1 / 0.1593017578125) if d > 0 else 3.4028234663852886e38


def hlg(x):
    return math.sqrt(3 * x) if x <= 1 / 12 else 0.17883277 * math.log(12 * x - 0.28466892) + 0.559910729529562


def hlg_back(x):
    return x * x / 3 if x <= 0.5 else (math.exp((x - 0.559910729529562) / 0.17883277) + 0.28466892) / 12


def encode(x):
    return 12.92 * x if x <= 0.00313066844250063 else 1.055 * x ** (1 / 2.4) - 0.055


curves = [
    (float, float), (encode, lambda s: s / 12.92 if s <= 0.04044823627710819 else ((s + 0.055) / 1.055) ** 2.4),
    (rec709, rec709_back), (lambda x: x ** (1 / 2.2), lambda x: x ** 2.2),
    (lambda x: x ** (1 / 2.4), lambda x: x ** 2.4), (pq, pq_back), (hlg, hlg_back),
]
lines = [line.split() for line in open(sys.argv[1] + "/out.txt")]
seen = 0
for row in lines:
    if row[0] == "transfer":
        x, signal, linear = map(number, row[2:])
        for got, curve in zip((signal, linear), curves[int(row[1])]):
            want = min(curve(x), 3.4028234663852886e38)
            # A power of 1 / 0.159 near black loses digits in both programs.
            assert abs(got - want) <= 1e-12 * abs(want) + 1e-15, (row[1], x, got, want)
        seen += 1
    if row[0] == "number":
        want = float(row[1])
        want = 0.0 if abs(want) < 1e-50 else want
        assert abs(number(row[2]) - want) <= 2.3e-16 * abs(want), row
        seen += 1
assert seen == 7 * 40 + 14, seen
rows = [row for row in lines if row[0].isdigit()]
assert len(rows) == 256, len(rows)
for row in rows:
    assert len(row) == 4, row
    i = int(row[0])
    for got, byte in zip(row[1:], (i, 255 - i, i ^ 85)):
        assert abs(number(got) - decode(byte)) <= 1e-14 * decode(byte), (i, byte, number(got))
