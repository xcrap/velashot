"""The movies of tests/casesoptics.vel: one without loss, and HEVC and AV1 with 10 bits."""
import array
import os
import subprocess
import sys

os.chdir(sys.argv[1])
if 'movies' not in open('out.txt').read():
    print('ffmpeg is not installed, so there is no movie to look at')
    sys.exit(0)


def read(name, pixels):
    return subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-i', name, '-f', 'rawvideo', '-pix_fmt', pixels, '-'], timeout=60)


assert read('left.rgb16.mov', 'rgb48le') == open('ramp.rgb48', 'rb').read() * 2
for name in ('ramp.hevc10.mp4', 'ramp.av1.mp4'):
    y = array.array('H', read(name, 'yuv420p10le')[:2 * 4096 * 128])
    steps = len({v for v in y if 64 <= v <= 940})
    print(name, steps, 'steps come out')
    assert steps > 800, (name, steps)
