"""Run tests/mediacopy.vel as a film: it copies sound into movies and answers this
program. The numbers are those of Bloodshot's tests/audio_copy_tests.blood."""
import json
import os
import shutil
import struct
import subprocess
import sys

os.chdir(sys.argv[1])


def talk(args, lines):
    done = subprocess.run(['./run'] + args, input=''.join(lines), capture_output=True, text=True, timeout=15)
    return done.returncode, [json.loads(x) for x in done.stdout.splitlines()], done.stderr


def ask(frame, *sets):
    return json.dumps({'frame': frame, 'sets': list(sets)}) + '\n'


# One request at a time, because the file belongs to the last answer.
film = subprocess.Popen(['./run', '--take-source', '32x18', 'take.bgra'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def frame(line):
    film.stdin.write(line)
    film.stdin.flush()
    return json.loads(film.stdout.readline())


def code(x):
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055


def shows(red, green):
    data = open('take.bgra', 'rb').read()
    assert len(data) == 32 * 18 * 4
    b, g, r, a = data[-4:]
    assert a == 255 and abs(r - 255 * code(red)) <= 1 and abs(g - 255 * code(green)) <= 1 and abs(b - 255 * code(0.1)) <= 1, data[-4:]


a = frame(ask(3))
assert (a['frame'], a['frames'], a['fps'], a['samples'], a['degrees'], a['rebuilt']) == (3, 20, 10, 1, 180, True), a
assert a['params'][0]['name'] == 'red' and a['params'][0]['value'] == 0.25, a
shows(0.25, 0.2)
assert frame(ask(4))['rebuilt'] is False
shows(0.25, 0)
a = frame(ask(5, 'red=0.75'))
assert a['rebuilt'] is True and a['params'][0]['value'] == 0.75
shows(0.75, 0.2)
# A request that does not fit gets an answer, and the next one starts from the
# defaults again.
assert 'blue' in frame(ask(5, 'blue=1'))['error']
assert 'outside [0,20)' in frame(ask(20))['error']
assert frame(ask(4))['params'][0]['value'] == 0.25
shows(0.25, 0)
film.stdin.close()
assert film.wait(5) == 0
assert talk(['--take-source', '32x18', 'take.bgra'], ['{"frame":1,"sets":[]}'])[0] != 0
assert talk(['--take-source', '32x18', 'take.bgra'], ['{"frame":1,"sets":["' + 'x' * 70000 + '"]}\n'])[0] != 0
assert talk(['--take-source', '32x18', 'take.bgra'], ['hello\n'])[0] != 0
assert talk(['--take-source', '32x18'], [])[0] != 0

if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
    print('skipped: ffmpeg is not installed')
    sys.exit(0)


def out(*args):
    return subprocess.check_output(args)


def tone(name, seconds, codec, expr='0.37*sin(2*PI*440*t)+0.13*cos(2*PI*131*t)|0.29*sin(2*PI*554*t)'):
    out('ffmpeg', '-nostdin', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'aevalsrc=%s:d=%s:s=48000' % (expr, seconds), '-c:a', codec, name)


def raw(name, form):
    return out('ffmpeg', '-v', 'error', '-i', name, '-map', '0:a:0', '-f', form, '-c:a', 'pcm_' + form, '-')


def about(name, stream, what):
    return out('ffprobe', '-v', 'error', '-select_streams', stream, '-count_packets', '-show_entries', 'stream=' + what, '-of', 'csv=p=0', name).decode().strip()


def film(name, sound, *more):
    done = subprocess.run(['./run', '--render', name, '--size', '64x64', '--no-verify', '--audio-copy', sound] + list(more), capture_output=True, text=True, timeout=20)
    assert not [f for f in os.listdir('.') if '.velashot-' in f], os.listdir('.')
    return done.returncode, done.stderr


for name, seconds in (('short.m4a', 0.25), ('equal.m4a', 2), ('long.m4a', 5)):
    tone(name, seconds, 'aac')
tone('bracket.wav', 4, 'pcm_s24le', '|'.join(['0.05*sin(2*PI*330*t)*(lt(t\\,0.5)+gte(t\\,1.5))'] * 2))
tone('tone24.wav', 4, 'pcm_s24le')
tone('tone16.wav', 4, 'pcm_s16le')
tone('one24.wav', 1, 'pcm_s24le')
tone('song.opus', 1, 'libopus')

for name in ('short', 'equal'):
    status, said = film(name + '.mp4', name + '.m4a')
    assert status == 0 and 'boundary' not in said, said
    assert about(name + '.mp4', 'v:0', 'codec_name,nb_read_packets') == 'h264,20'
    assert about(name + '.mp4', 'a:0', 'codec_name,nb_read_packets') == about(name + '.m4a', 'a:0', 'codec_name,nb_read_packets')
    assert raw(name + '.mp4', 's16le') == raw(name + '.m4a', 's16le')
status, said = film('long.mp4', 'long.m4a', '--from', 'f5', '--to', 'f15')
assert status == 0 and 'aac stream copy stops on a packet boundary' in said, said
assert about('long.mp4', 'v:0', 'nb_read_packets') == '10'
assert 1.001 < float(about('long.mp4', 'a:0', 'duration')) <= 1.2

# Uncompressed sound is cut at the sample, and the tone after the cut stays out.
status, said = film('slice.mp4', 'bracket.wav', '--from', 'f5', '--to', 'f15')
# GitHub's virtual Mac can print this one video driver line during a successful cut.
hosted_mac = sys.platform == 'darwin' and os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
scaler = 'IOServiceMatchingfailed for: AppleM2ScalerParavirtDriver'
assert status == 0 and (said == '' or hosted_mac and said in (scaler, scaler + '\n')), said
silent = raw('slice.mp4', 's24le')
assert len(silent) == 288000 and not any(silent), len(silent)
for bits in (24, 16):
    form, size = 's%dle' % bits, bits // 8 * 2
    assert film('cut.mp4', 'tone%d.wav' % bits, '--from', 'f5', '--to', 'f15')[0] == 0
    assert raw('cut.mp4', form) == raw('tone%d.wav' % bits, form)[24000 * size:72000 * size], bits
assert film('tail.mp4', 'one24.wav', '--from', 'f5')[0] == 0
assert raw('tail.mp4', 's24le') == raw('one24.wav', 's24le')[24000 * 6:] and about('tail.mp4', 'v:0', 'nb_read_packets') == '15'
assert film('song.webm', 'song.opus', '--to', 'f3', '--backend', 'ffmpeg')[0] == 0
assert about('song.webm', 'a:0', 'codec_name') == 'opus' and about('song.webm', 'v:0', 'nb_read_packets') == '3'

for name, sound, more, why in (
        ('no.mp4', 'short.m4a', ['--from', 'f10'], 'no audio remains'), ('no.mp4', 'slice.mp4', ['--no-audio'], '--no-audio'),
        ('no.mp4', 'short.m4a', ['--audio-out', 'x.wav'], '--audio-out'), ('no.gif', 'short.m4a', [], 'GIF'),
        ('no.mp4', 'missing.m4a', [], 'not found'), ('no.mp4', 'take.bgra', [], '')):
    status, said = film(name, sound, *more)
    assert status != 0 and why in said and not os.path.exists(name), (name, said)
assert subprocess.run(['./run', '--audio-copy', 'short.m4a'], capture_output=True).returncode != 0
subprocess.check_call(['./run', '--render', 'silent.mp4', '--size', '64x64', '--to', 'f3'], stdout=subprocess.DEVNULL)
assert 'no audio stream' in film('no.mp4', 'silent.mp4')[1]
