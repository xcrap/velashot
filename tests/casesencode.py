"""A movie without loss holds the pictures that the stills hold: tests/casesencode.vel makes both."""
import os
import subprocess
import sys

os.chdir(sys.argv[1])
if 'movies' not in open('out.txt').read():
    print('ffmpeg is not installed, so there is no movie to look at')
    sys.exit(0)
wrong = []
for name, pixels, kind, step in (('lossless.rgb16.mov', 'rgb48le', '.rgb48', 2), ('lossless.rgb.mov', 'rgb24', '.rgb', 1)):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', name, '-f', 'rawvideo', '-pix_fmt', pixels, '-'])
    still = b''.join(open('still%d%s' % (f, kind), 'rb').read() for f in range(3))
    assert len(raw) == len(still), (name, len(raw), len(still))
    a = [int.from_bytes(raw[i:i + step], 'little') for i in range(0, len(raw), step)]
    b = [int.from_bytes(still[i:i + step], 'little') for i in range(0, len(still), step)]
    off = [abs(x - y) for x, y in zip(a, b)]
    line = '%s: %d of %d values differ from the stills, by %d at most' % (name, sum(d > 0 for d in off), len(off), max(off))
    print(line)
    if max(off):
        wrong.append(line)
for name in ('flat.rgb.mov', 'flat.gif'):
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', name, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    for f, ink in enumerate((0xDC143C, 0x808080, 0xF5F2EA, 0xF5F2EA)):
        part = raw[f * 3072:(f + 1) * 3072]
        found = {part[i:i + 3].hex() for i in range(0, 3072, 3)}
        if found != {'%06x' % ink}:
            wrong.append(name)
            print('%s: #%06x became %s' % (name, ink, sorted(found)))
if wrong:
    sys.exit(1)
