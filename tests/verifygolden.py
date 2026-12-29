"""Read a golden line with Python's own base64, zlib and SHA-256."""
import base64
import hashlib
import statistics
import sys
import zlib
from pathlib import Path

stage = Path(sys.argv[1])
rgba = (stage / "still.rgba").read_bytes()
name, digest, packed = (stage / "out.txt").read_text().split()
assert name == "noise" and digest == hashlib.sha256(rgba).hexdigest()
tiles = zlib.decompress(base64.b64decode(packed))
assert len(tiles) == 4608
for i in range(0, 576, 7):
    x, y = i % 32 * 30, i // 32 * 30
    for c in range(4):
        v = [rgba[((y + j) * 960 + x + k) * 4 + c] for j in range(30) for k in range(30)]
        assert tiles[i * 8 + c] == int(sum(v) / 900 + 0.5)
        assert tiles[i * 8 + 4 + c] == int(statistics.pstdev(v) + 0.5)
print("tiles, digest and line agree")
