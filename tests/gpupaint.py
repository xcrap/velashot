"""Each deliberate GPU failure needs its own process."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

stage = Path(sys.argv[1])
root = os.environ["VELASHOT_ROOT"]


def run(*args, **more):
    p = subprocess.run([stage / "run", root, *args], env={**os.environ, **more},
                       capture_output=True, text=True, timeout=20)
    assert p.returncode == 0, (args, p.stdout, p.stderr)
    return p


disabled = run(VELASHOT_NO_GPU="1")
assert disabled.stdout.startswith("skipped: VELASHOT_NO_GPU"), disabled
cpu = run("picture")
assert cpu.stdout == "picture ok\n", cpu
out = (stage / "out.txt").read_text()
if out.startswith("skipped: "):
    print(out.strip())
    sys.exit(0)
assert out == "gpupaint ok\n", out
for flags in ([], ["--transparent"]):
    picture = run("picture", "--gpu", *flags)
    assert picture.stdout == "picture ok\n", picture
replay = run("replay", "--gpu")
assert replay.stdout.splitlines() == ["failed during finish", "replay ok"], replay
assert replay.stderr.count("--gpu:") == 1, replay
exposure = run("exposure", "--gpu")
assert exposure.stdout == "exposure ok\n", exposure
assert exposure.stderr.count("--gpu:") == 1, exposure
movie = run("movie", "--gpu")
# Each pair of identical frames goes through the finish just once.
assert movie.stdout.splitlines() == ["finish 1", "finish 2", "finish 3", "movie ok"], movie
assert movie.stderr.count("--gpu:") == 1, movie
guest = run("guest", "--gpu")
assert guest.stdout == "guest ok\n", guest


# Verify the stream, checksums and all channels independently of ImageIO.
import struct
import zlib


def unpack(name):
    data = (stage / name).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    for kind in (b"IHDR", b"sRGB", b"IDAT", b"IEND"):
        n = struct.unpack_from(">I", data, pos)[0]
        block = data[pos+4:pos+8+n]
        assert block[:4] == kind
        assert zlib.crc32(block) == struct.unpack_from(">I", data, pos+8+n)[0]
        if kind == b"IHDR":
            assert struct.unpack(">IIBBBBB", block[4:]) == (803, 509, 8, 2, 0, 0, 0)
        if kind == b"IDAT":
            rows = zlib.decompress(block[4:])
        pos += 12 + n
    assert pos == len(data)
    stride = 803 * 3 + 1
    assert len(rows) == stride * 509 and not any(rows[::stride])
    return b"".join(rows[j+1:j+stride] for j in range(0, len(rows), stride))


assert unpack("queued.png") == (stage / "reference.rgb").read_bytes()
assert unpack("blank.png") == bytes(803 * 509 * 3)


# An archive miss, a warm launch, a damaged entry and disabled/unusable
# storage must all run the same GPU picture checks.
with tempfile.TemporaryDirectory(dir=stage) as cache:
    env = dict(VELASHOT_METAL_CACHE=cache, VELASHOT_ARCHIVE_LOG="1")
    if "VELASHOT_NO_CACHE" not in os.environ and "BLOODSHOT_NO_CACHE" not in os.environ:
        cold = run("picture", "--gpu", **env)
        entries = list(Path(cache).rglob("*.metalarc"))
        assert "Metal archive miss " in cold.stderr and entries, cold
        warm = run("picture", "--gpu", **env)
        assert "Metal archive hit " in warm.stderr and "miss " not in warm.stderr, warm
        entries[0].write_bytes(b"damaged")
        fixed = run("picture", "--gpu", **env)
        assert "Metal archive miss " in fixed.stderr and entries[0].stat().st_size > 7, fixed
        disabled = run("picture", "--gpu", **env, VELASHOT_NO_CACHE="1")
        assert "Metal archive " not in disabled.stderr
    blocked = Path(cache) / "not-a-directory"
    blocked.write_text("unchanged")
    run("picture", "--gpu", VELASHOT_METAL_CACHE=str(blocked))
    assert blocked.read_text() == "unchanged"
