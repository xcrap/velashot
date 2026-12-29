"""Check the pictures that tests/capture.vel leaves behind."""
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib

stage = sys.argv[1]


def png(name):
    """Width, height, channels, top value and rows of one PNG."""
    data = open(os.path.join(stage, name), 'rb').read()
    assert data[:8] == b'\x89PNG\r\n\x1a\n', name
    at, idat = 8, b''
    while at < len(data):
        n, tag = struct.unpack('>I4s', data[at:at + 8])
        body = data[at + 8:at + 8 + n]
        assert zlib.crc32(tag + body) == struct.unpack('>I', data[at + 8 + n:at + 12 + n])[0], (name, tag)
        if tag == b'IHDR':
            w, h, bits, kind = struct.unpack('>IIBB', body[:10])
        if tag == b'IDAT':
            idat += body
        at += 12 + n
    channels = {2: 3, 6: 4}[kind]
    bpp = channels * bits // 8
    raw = zlib.decompress(idat)
    stride = w * bpp
    assert len(raw) == (stride + 1) * h, name
    before, rows = bytearray(stride), []
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = before[x]
            c = before[x - bpp] if x >= bpp else 0
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            guess = [0, a, b, (a + b) // 2, a if pa <= pb and pa <= pc else b if pb <= pc else c][f]
            line[x] = (line[x] + guess) & 255
        before = line
        rows.append(struct.unpack('>%dH' % (w * channels), bytes(line)) if bits == 16 else tuple(line))
    return w, h, channels, (1 << bits) - 1, rows


def code(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def pixel(p, x, y):
    return p[4][y][x * p[2]:(x + 1) * p[2]]


assert sorted(os.listdir(os.path.join(stage, 'beats'))) == [
    '00_intro.png', '01_intro_mid.png', '02_body_main.png', '03_body_main_mid.png', '04_outro.png', '05_outro_mid.png']

# The disc at frame 10 lies around x = 160 + 600 / 3 = 360 points, and y = 270.
flat, clear, deep, clear16 = png('flat.png'), png('clear.png'), png('deep.png'), png('clear16.png')
assert flat[:4] == (96, 54, 3, 255) and clear[:4] == (96, 54, 4, 255)
assert deep[:4] == clear16[:4] == (96, 54, 4, 65535)
ink, back = (0.9, 0.3, 0.1), (0.1, 0.1, 0.12)
for p in (clear, clear16):
    top = p[3]
    inside, outside = pixel(p, 36, 27), pixel(p, 80, 5)
    assert outside == (0, 0, 0, 0), outside
    assert abs(inside[3] - top / 2) <= 1, inside
    assert all(abs(inside[k] - top * code(ink[k])) <= 1 for k in range(3)), inside
    # Straight color stays the same at the edge of the disc, where alpha falls.
    edges = [q for q in (pixel(p, x, y) for y in range(54) for x in range(96)) if 0.02 * top < q[3] < 0.45 * top]
    assert edges and all(abs(q[0] - top * code(ink[0])) <= 1 for q in edges), edges
for y in range(54):
    for x in range(96):
        a, b = pixel(flat, x, y), pixel(deep, x, y)
        assert b[3] == 65535 and all(abs(a[k] * 257 - b[k]) <= 140 for k in range(3)), (x, y, a, b)
mixed = pixel(deep, 36, 27)
assert all(abs(mixed[k] - 65535 * code((ink[k] + back[k]) / 2)) <= 3 for k in range(3)), mixed

# Yaw moves the eye, distance and focus move the plane in focus, and the pupil
# scales the lens.
w, h, _, _, rows = sheet = png('views/f9.png')
assert (w, h) == (96, 36)
want = [(0.0, 0.5, 0.25), (0.5, 0.5, 0.25), (1.0, 0.5, 0.25), (0.5, 0.25, 0.25), (0.5, 5.5 / 8, 0.125), (0.5, 0.5, 0.25)]
for i, light in enumerate(want):
    got = pixel(sheet, i % 3 * 32 + 16, i // 3 * 18 + 9)
    assert all(abs(got[k] - 255 * code(light[k])) <= 1 for k in range(3)), (i, got, light)

# Tiles of 448 points and their frames, at two pixels a point.
strip = png('strip.png')
assert strip[:2] == (2 * (64 + 3 * 448 + 2 * 18), 2 * (64 + 56 + 2 * (252 + 34) + 18)), strip[:2]
for i in range(6):
    s = min((2 * i + 1) * 60 // 12 / 30, 1)
    x, y = 2 * (32 + i % 3 * 466), 2 * (88 + i // 3 * 304)
    spot = pixel(strip, x + int((160 + s * 600) / 960 * 896), y + 252)
    assert abs(spot[0] - 255 * code(0.5)) <= 2 and spot[2] < 100, (i, spot)
wide = struct.unpack('>I', open(os.path.join(stage, 'part.png'), 'rb').read(20)[16:])[0]
assert wide == 2 * (64 + 4 * 448 + 3 * 18), wide

# Frames of a movie inside a film, against the frames that made that movie.
for name in ('f3', 'f29', 'f8'):
    a, b = png('copies/%s.png' % name), png('sources/%s.png' % name)
    off = [abs(p - q) for r, s in zip(a[4], b[4]) for p, q in zip(r, s)]
    assert sum(off) / len(off) < 1.2 and max(off) < 24, (name, sum(off) / len(off), max(off))

# Stop a movie once it has kept some frames, then finish it. The result is the
# movie of a run that nobody stopped, and half of a movie does not stay behind.
line = ['./run', '--size', '1920x1080', '--jobs', '2', '--no-audio', '--format', 'prores422', '--render']
subprocess.check_call(line + ['whole.mov'], cwd=stage, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
job = subprocess.Popen(line + ['part.mov', '--resume'], cwd=stage, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
kept, until = os.path.join(stage, 'part.mov.resume'), time.time() + 10
while time.time() < until and not (os.path.isdir(kept) and sum(f.endswith('.raw') for f in os.listdir(kept)) >= 4):
    time.sleep(0.002)
job.terminate()
assert job.wait(5) != 0, 'the movie was ready before it could be stopped'
time.sleep(0.3)
frames = sum(f.endswith('.raw') for f in os.listdir(kept))
assert 4 <= frames < 60 and not os.path.exists(os.path.join(stage, 'part.mov')), frames
subprocess.check_call(line + ['part.mov', '--resume'], cwd=stage, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
assert not [f for f in os.listdir(stage) if f.startswith('part.mov.')], os.listdir(stage)


def timeless(name):
    """The bytes of a movie without the times at which it was made."""
    data = bytearray(open(os.path.join(stage, name), 'rb').read())
    for tag in (b'mvhd', b'tkhd', b'mdhd'):
        at = data.rfind(tag)
        assert at > 0 and data[at + 4] == 0, (name, tag)
        data[at + 8:at + 16] = bytes(8)
    return data


assert timeless('whole.mov') == timeless('part.mov')

if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
    print('skipped: ffmpeg is not installed')
    sys.exit(0)


def frames(name, form, size):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', os.path.join(stage, name), '-f', 'rawvideo', '-pix_fmt', form, '-'])
    assert len(raw) % size == 0
    return [raw[i:i + size] for i in range(0, len(raw), size)]


info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', os.path.join(stage, 'alpha.mov')]))
assert info['streams'][0]['pix_fmt'].startswith('yuva444p'), info
alpha = frames('alpha.mov', 'rgba', 96 * 54 * 4)
assert len(alpha) == 6 and alpha[0][(27 * 96 + 16) * 4 + 3] in (127, 128) and alpha[0][(5 * 96 + 80) * 4 + 3] == 0
size = 96 * 54 * 3 // 2
one, two = frames('part1.mp4', 'yuv420p', size), frames('part2.mp4', 'yuv420p', size)
assert len(one) == len(two) == 30 and len(frames('whole.mp4', 'yuv420p', size)) == 15
source, copy = frames('clip.mov', 'rgb24', 96 * 54 * 3), frames('copy.mov', 'rgb24', 96 * 54 * 3)
assert len(source) == len(copy) == 60
for f in (0, 1, 7, 29, 59):
    off = [abs(p - q) for p, q in zip(source[f], copy[f])]
    assert sum(off) / len(off) < 1.2, (f, sum(off) / len(off))

# Parameters: BLOODSHOT_PARAMS, then --params-json, then --set.
run = os.path.join(stage, 'run')
def values(*more, setting=""):
    got = subprocess.run([run, "--params", "--json", *more], env=dict(os.environ, BLOODSHOT_PARAMS=setting),
                         capture_output=True, text=True, timeout=15)
    if got.returncode: return got.stderr
    return {p["name"]: p["value"] for p in json.loads(got.stdout)}
assert values()["cut"] == 1000
assert values(setting='{"cut": 500, "clip": 1}')["cut"] == 500
both = values("--params-json", '{"cut": 600}', setting='{"cut": 500, "clip": 1}')
assert both["cut"] == 600 and both["clip"] == 1, both
listed = os.path.join(stage, "params.json")
open(listed, "w").write('{"cut": 700, "scene": 1}')
last = values("--set", "cut=+20ms", "--params-json", listed)
assert last["cut"] == 720 and last["scene"] == 1, last
for wrong, why in [('{"cut": 9000}', "cut"), ('{"nope": 1}', "nope"), ("missing.json", "missing.json"), ("", "--params-json"), ('{"cut"', "JSON")]:
    said = values("--params-json", wrong)
    assert isinstance(said, str) and why in said, (wrong, said)

# --pick leaves the scene of one frame for packages/capturepick.
def pick(at, *more, scene=os.path.join(stage, "scene")):
    if os.path.exists(scene): os.remove(scene)
    got = subprocess.run([run, "--pick", at, "--size", "64x36", *more], env=dict(os.environ, VELASHOT_SCENE=scene),
                         capture_output=True, text=True, timeout=15)
    return got, os.path.exists(scene)
got, kept = pick("20,10", "--set", "scene=1")
assert got.returncode == 0 and kept, got.stderr
head = struct.unpack("<7Q", open(os.path.join(stage, "scene"), "rb").read(56))
assert head[3:] == (20, 10, 64, 36), head
for at, more, why in [("20,10", [], "needs a film with a 3D scene"), ("64,0", [], "exceeds frame bounds (64x36 px)"),
                      ("5", [], "expected x,y"), ("5,", [], "expected x,y"), ("5,5", ["--at", "f999999"], "past the last frame")]:
    got, kept = pick(at, *more)
    assert got.returncode == 1 and why in got.stderr and not kept, (at, got.stderr)
print("params and pick ok")

# --scout follows the subjects of the scene.
def scout(*more):
    return subprocess.run([run, "--scout", *more], capture_output=True, text=True, timeout=15)
got = json.loads(scout("--set", "scene=1", "--from", "f2", "--to", "f12").stdout)
assert [got[k] for k in ("from", "to", "width", "height")] == [2, 12, 1920, 1080], got
post, = got["subjects"]
assert post["subject"] == "Post" and post["frames"] == post["in_frame"] == 10 and post["behind_eye"] is False, post
# One scene unit is 0.05 / 0.024 / 4 frame heights here.
unit = 0.05 / 0.024 / 4
assert abs(post["peak_step_px"] - 0.005 * unit * 1080) < 1e-3, post
assert abs(post["bounds_uv"][3] - (0.5 + 0.5 * unit)) < 1e-5 and abs(post["bounds_uv"][1] - (0.5 - 0.5 * unit)) < 1e-5, post
got = scout("--set", "clip=0")
assert got.returncode == 1 and "no film.subject marks" in got.stderr, got
print("scout ok")

# --around takes the action that starts at `cut`, which lasts 300 ms at 30 frames a second.
hashes = lambda *more: subprocess.run([run, "--render", os.path.join(stage, "around.mov"), "--size", "64x36", "--frame-hashes", *more], capture_output=True, text=True, timeout=15)
for more, first, last in [([], 30, 38), (["--pad", "0.1s"], 27, 41), (["--pad", "f3", "--to", "f33"], 27, 32), (["--set", "cut=1900"], 57, 59)]:
    got = hashes("--around", "cut", *more)
    numbers = [int(l.split()[1]) for l in got.stderr.splitlines() if l.startswith("frame-sha256")]
    assert got.returncode == 0 and numbers == list(range(first, last + 1)), (more, got.stderr)
for more, why in [(["--around", "clip"], "no timed action named"), (["--around", "cut", "--pad", "-10ms"], "--pad expects"),
                  (["--pad", "1s"], "--pad requires --around"), (["--around", "cut", "--beat", "Intro"], "choose either"),
                  (["--around", "cut", "--from", "1.5s"], "empty frame range")]:
    got = hashes(*more)
    assert got.returncode == 1 and why in got.stderr, (more, got.stderr)
got = subprocess.run([run, "--still", "x.png", "--around", "cut"], cwd=stage, capture_output=True, text=True, timeout=15)
assert got.returncode == 1 and "--around requires --render or --strip" in got.stderr, got
assert {p["name"]: p.get("duration_ms") for p in json.loads(subprocess.check_output([run, "--params", "--json"]))} == {"cut": 300, "clip": None, "scene": None}
print("around ok")
