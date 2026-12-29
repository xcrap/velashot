"""An exposure stays on its side of a cut: the cases of Bloodshot's src/host/tests/
capture_tests.blood, src/host/capture/shutter.blood and src/core/shot_window.blood.
tests/casesshutter.vel is the film."""
import os
import struct
import subprocess
import sys
import zlib

os.chdir(sys.argv[1])
small = ['--size', '64x64', '--jobs', '1', '--no-dither']
fixed = ['--samples', '8', '--shutter-kernel', 'box']
auto = ['--samples', 'auto', '--shutter-kernel', 'box']
wrong = []


def film(*args):
    done = subprocess.run(['./run', *args, *small], capture_output=True, text=True, timeout=20)
    return done.returncode, done.stderr.strip()


def picture(name):
    """Width and the red, green and blue rows of a PNG with 8 bits."""
    data = open(name, 'rb').read()
    at, idat = 8, b''
    while at < len(data):
        n, tag = struct.unpack('>I4s', data[at:at + 8])
        if tag == b'IHDR':
            w, h, bits, kind = struct.unpack('>IIBB', data[at + 8:at + 18])
        if tag == b'IDAT':
            idat += data[at + 8:at + 8 + n]
        at += 12 + n
    assert (bits, kind) == (8, 2), (name, bits, kind)
    raw, stride = zlib.decompress(idat), w * 3
    before, rows = bytearray(stride), []
    for y in range(h):
        f, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a, b, c = (line[x - 3] if x > 2 else 0), before[x], (before[x - 3] if x > 2 else 0)
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            line[x] = (line[x] + [0, a, b, (a + b) // 2, a if pa <= pb and pa <= pc else b if pb <= pc else c][f]) & 255
        before = line
        rows.append(bytes(line))
    return w, rows


def shows(name, want, what):
    """Every pixel of the picture has the color `want`, as upstream allows it."""
    w, rows = picture(name)
    seen = {row[i:i + 3] for row in rows for i in range(0, len(row), 3)}
    for p in seen:
        if any((v < 253) if t else (v > 2) for v, t in zip(p, want)):
            wrong.append('%s: %s' % (what, sorted(tuple(q) for q in seen)[:4]))
            return


RED, BLUE, YELLOW, CYAN = (1, 0, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1)


def cropped(at, how, want, what, *more):
    status, said = film('--crop', '16,40,8,8@' + at, '--out', 'crop.png', *how, *more)
    if status:
        wrong.append('%s: %s' % (what, said))
    else:
        shows('crop.png', want, what)


# "shuttered render_crop centers fixed and auto exposures on crop.t_ns across a cut". The cut
# is at 105 ms, and frame 6 is at 100 ms, so 106 ms lies between two frames.
cropped('106ms', fixed, RED, 'eight taps at 106 ms, after a cut at 105 ms')
cropped('104ms', fixed, BLUE, 'eight taps at 104 ms, before it')
cropped('106ms', auto, YELLOW, 'automatic taps at 106 ms, where nothing moves any more')
# Upstream measures how far a layer moves, even outside the picture. We measure the pixels, so
# the bar is slow enough here to be inside at 106 ms.
cropped('106ms', auto, RED, 'automatic taps at 106 ms, where the bar starts to move', '--set', 'after=1', '--set', 'speed=400')

# "Frame-aligned parity: render_crop at frame_to_ns(6) matches SceneReader.read_bgra(6)"
film('--crop', '0,0,64,64@f6', '--out', 'crop.png', *fixed)
film('--still', 'still.png', '--at', 'f6', *fixed)
if picture('crop.png') != picture('still.png'):
    wrong.append('a crop of the whole frame is not the still')

# The delivered frames on both sides of a cut. At 60 fps a frame opens 4.17 ms before its time
# and closes 4.17 ms after it, so frame 6 reaches over a cut at 100 ms or 97 ms, and frame 5
# over one at 86 ms.
for cut, frame, want in ((100, 6, RED), (100, 5, BLUE), (97, 6, RED), (86, 5, BLUE), (86, 6, RED), (103, 6, BLUE), (103, 7, RED)):
    film('--still', 'cut.png', '--at', 'f%d' % frame, '--set', 'cut=%d' % cut, '--set', 'speed=0', *fixed)
    w, rows = picture('cut.png')
    p = tuple(rows[60][90:93])
    if any((v < 253) if t else (v > 2) for v, t in zip(p, want)):
        wrong.append('frame %d with a cut at %d ms shows both shots: %s' % (frame, cut, p))

# "Auto defaults, static ... stay at 1 tap, fast 2D ramps up" and "Zero shutter angle stays at
# 1 tap": green says that there was one exposure.
for args, green, what in ((['--set', 'speed=0'], True, 'nothing moves'), (['--set', 'speed=2400'], False, 'the bar moves fast'),
                          (['--set', 'speed=2400', '--shutter-deg', '0'], True, 'the shutter has no angle')):
    film('--still', 'auto.png', '--at', 'f1', '--set', 'cut=900', '--samples', 'auto', *args)
    w, rows = picture('auto.png')
    # Without an angle the painter gets a shutter of zero, so green cannot tell: the bar can.
    if '--shutter-deg' in args:
        bar = {bytes(rows[4][x * 3:x * 3 + 3]) for x in range(64)}
        ok = bar <= {b'\xff\xff\xff', b'\0\0\xff'}
    else:
        ok = (rows[60][91] >= 253) == green
    if not ok:
        wrong.append('automatic taps when %s: %s' % (what, tuple(rows[60][90:93])))

# "render_crop rejects empty and overflowing bounds before opening a window"
most = 2 ** 64 - 1
if os.path.exists('none.png'):
    os.remove('none.png')
for x, y, w, h in ((0, 0, 0, 4), (0, 0, 4, 0), (64, 0, 1, 4), (0, 64, 4, 1), (60, 0, 5, 4), (0, 60, 4, 5), (1, 0, most, 4), (0, 1, 4, most), (most, most, most, most)):
    status, said = film('--crop', '%d,%d,%d,%d@f0' % (x, y, w, h), '--out', 'none.png')
    if status != 1 or os.path.exists('none.png') or not said:
        wrong.append('a crop of %d,%d,%d,%d: %s %s' % (x, y, w, h, status, said))

if wrong:
    print('%d cases fail:' % len(wrong))
    for line in wrong:
        print(' -', line)
    sys.exit(1)
print('all cases hold')
