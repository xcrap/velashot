"""The workers of film.movie must deliver every frame once and in order, and print nothing twice."""
import os
import shutil
import subprocess
import sys

with open(os.path.join(sys.argv[1], 'out.txt')) as out:
    assert out.read().count('before the workers') == 1, 'a worker prints the text of its parent again'
path = os.path.join(sys.argv[1], 'counted.mp4')
assert os.path.getsize(path) > 0
assert [n for n in os.listdir(sys.argv[1]) if n.startswith('counted.mp4')] == ['counted.mp4'], 'temporary files stay behind'
if not shutil.which('ffmpeg'):
    print('skipped: ffmpeg is not installed')
    sys.exit(0)
raw = subprocess.check_output([
    'ffmpeg', '-v', 'error', '-i', path, '-vf', 'scale=in_color_matrix=bt709:in_range=tv', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'])
size = 64 * 48
assert len(raw) == 36 * size, len(raw) / size
for f in range(36):
    light = 0.05 + 0.03 * ((f + 4) // 2)
    want = 255 * (1.055 * light ** (1 / 2.4) - 0.055)
    got = sum(raw[f * size:(f + 1) * size]) / size
    assert abs(got - want) < 2, (f, got, want)
