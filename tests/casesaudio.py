"""The sound of a movie is that of --audio-out, whole and in part, and matches the shape of
the clip computed here."""
import array
import math
import os
import subprocess
import sys
import wave

os.chdir(sys.argv[1])
# The tone is louder than the check before a render allows.
SIZE = ['--size', '32x32', '--jobs', '1', '--no-verify']


def film(*args):
    done = subprocess.run(['./run', *args, *SIZE], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, (args, done.stdout[-400:], done.stderr[-400:])


def samples(path):
    with wave.open(path) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (48000, 2, 2), f.getparams()
        return array.array('h', f.readframes(f.getnframes()))


def inside(movie, name):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', movie, '-vn', '-c:a', 'pcm_s16le', name], check=True, timeout=60)
    return samples(name)


film('--render', 'full.rgb.mov', '--audio-out', 'mix.wav')
mix = samples('mix.wav')
assert len(mix) == 19200 * 2, len(mix)
full = inside('full.rgb.mov', 'full.wav')
assert full == mix, (len(full), len(mix), max(abs(a - b) for a, b in zip(full, mix)))

# 100 to 300 ms. A dither that starts again may move a sample by one or two steps.
film('--render', 'part.rgb.mov', '--from', '100ms', '--to', '300ms')
part = inside('part.rgb.mov', 'part.wav')
assert len(part) == 9600 * 2, len(part)
worst = max(abs(a - b) for a, b in zip(part, mix[4800 * 2:]))
assert worst / 32768 < 2e-4, worst


def gain(f):
    """The fades of 80 ms and the dip of -18 dB with its step to -12 dB."""
    t = f / 48.0
    keys = [(100, 0.0), (200, -18.0), (200, -12.0), (300, 0.0)]
    db = 0.0 if t < 100 or t >= 300 else (-18.0 * (t - 100) / 100 if t < 200 else -12.0 * (300 - t) / 100)
    # A fade is half a wave of the cosine. The last frame of a fade out is silent.
    share = min(1.0, f / 3840, (19199 - f) / 3840)
    return 10 ** (db / 20) * (0.5 - 0.5 * math.cos(math.pi * share))


for f in range(19200):
    want = 0.5 * math.sin(2 * math.pi * 440 * (f + 2400) / 48000) * gain(f)
    assert abs(mix[f * 2] / 32768 - want) < 1e-4, (f, mix[f * 2] / 32768, want)

# A clip that starts after the end of its file is silence, so the file holds the dither of one
# step and nothing else. No other file stays behind.
film('--render', 'empty.rgb.mov', '--set', 'empty=1')
assert max(abs(x) for x in inside('empty.rgb.mov', 'empty.wav')) <= 1
left = [name for name in os.listdir('.') if 'velashot-' in name or name.endswith('.mix.wav')]
assert not left, left
print('casesaudio ok, largest difference of a part:', worst)
