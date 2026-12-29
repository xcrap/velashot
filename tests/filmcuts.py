"""The exposure of a frame stays in its shot in stills, movies, strips, sessions and the
preview, and a cut changes neither the number of frames nor the length of the sound."""
import json
import os
import subprocess
import sys

os.chdir(sys.argv[1])
SIZE = ['--size', '32x32', '--jobs', '2', '--no-dither', '--shutter-deg', '360', '--no-verify']
os.makedirs('cuts', exist_ok=True)


def film(*args, text=None):
    done = subprocess.run(['./run', *args, *SIZE], input=text, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, (args, done.stdout[-400:], done.stderr[-400:])
    return done.stdout


def gray(path, scale=''):
    """All pixels of a picture or movie as bytes, a picture after the other."""
    done = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, *(['-vf', scale] if scale else []), '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout


WHITE, BLACK = b'\xff' * 1024, b'\x00' * 1024
# The exposures are 100 ms long. That of f5, from 450 to 550 ms, reaches over a cut at 460
# ms, and that of f4 over one at 430 ms.
wanted = [WHITE] * 5 + [BLACK] * 5

for cut in ('460ms', '430ms'):
    film('--render', 'cuts/movie.rgb.mov', '--set', 'cut=' + cut)
    got = gray('cuts/movie.rgb.mov')
    assert len(got) == 10 * 1024, len(got)
    assert [got[i * 1024:(i + 1) * 1024] for i in range(10)] == wanted, (cut, [got[i * 1024] for i in range(10)])

every = ','.join('f%d' % i for i in range(10))
film('--stills', 'cuts/stills', '--at', every)
assert [gray('cuts/stills/f%d.png' % i) for i in range(10)] == wanted
for match in ([], ['--match-render']):
    film('--still', 'cuts/one.png', '--at', '490ms', *match)
    assert gray('cuts/one.png') == (WHITE if match else BLACK), match
film('--stills', 'cuts/auto', '--at', 'f4,f5', '--samples', 'auto')
assert [gray('cuts/auto/f%d.png' % i) for i in (4, 5)] == [WHITE, BLACK]

# With its cut elsewhere the same frame is another one, and a session follows its values.
lines = [
    {'cmd': 'render', 'out': 'cuts/s1.png', 'at': '400ms'},
    {'cmd': 'set', 'name': 'cut', 'value': '430ms'},
    {'cmd': 'render', 'out': 'cuts/s2.png', 'at': '400ms'},
    {'cmd': 'set', 'name': 'cut', 'value': '390ms'},
    {'cmd': 'render', 'out': 'cuts/s3.png', 'at': '400ms'},
    {'cmd': 'quit'},
]
said = [json.loads(x) for x in film('--session', text=''.join(json.dumps(x) + '\n' for x in lines)).splitlines()]
assert all(x['ok'] for x in said), said
assert [gray('cuts/s%d.png' % i) for i in (1, 2, 3)] == [WHITE, WHITE, BLACK]

# A strip and the window show the frames with things around them. Only the middle counts.
film('--strip', 'cuts/strip.png', '--from', 'f4', '--to', 'f6')
strip = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', 'cuts/strip.png'], capture_output=True, text=True, timeout=60).stdout
wide, high = (int(x) for x in strip.strip().split(','))
levels = set(gray('cuts/strip.png', 'crop=%d:8:0:%d' % (wide, high // 2)))
assert {0, 255} <= levels and not any(60 < v < 250 for v in levels), sorted(levels)
for at, level in (('f4', 255), ('f5', 0)):
    film('--preview-shot', 'cuts/window.png', '--at', at)
    assert set(gray('cuts/window.png', 'crop=20:20:22:22')) == {level}, at

# Frames and sound do not depend on where the cut is.
for cut in ('460ms', '990ms'):
    film('--render', 'cuts/%s.mov' % cut, '--format', 'prores422', '--set', 'cut=' + cut, '--audio-out', 'cuts/%s.wav' % cut)
sizes = [os.path.getsize('cuts/%s.wav' % cut) for cut in ('460ms', '990ms')]
assert sizes[0] == sizes[1] == 48000 * 4 + 44, sizes
for cut in ('460ms', '990ms'):
    said = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', 'cuts/%s.mov' % cut], capture_output=True, text=True, timeout=60).stdout
    assert said.strip().strip(',') == '10', said
