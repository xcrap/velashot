"""Check the byte decoder in packages/color against the IEC 61966-2-1 formula."""
import struct, sys

number = lambda s: struct.unpack("<d", struct.pack("<Q", int(s)))[0]


def decode(byte):
    s = byte / 255
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


rows = [line.split() for line in open(sys.argv[1] + "/out.txt")]
assert len(rows) == 256, len(rows)
for row in rows:
    assert len(row) == 4, row
    i = int(row[0])
    for got, byte in zip(row[1:], (i, 255 - i, i ^ 85)):
        assert abs(number(got) - decode(byte)) <= 1e-14 * decode(byte), (i, byte, number(got))
