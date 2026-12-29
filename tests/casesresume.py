"""The cases of Bloodshot's tests about --resume: src/host/tests/render_resume_tests.blood,
render_resume_mix_tests, render_resume_params_tests, render_resume_stage_tests and
render_resume_env_tests. tests/casesresume.vel is the film. Every number is upstream's."""
import json
import os
import shutil
import subprocess
import sys

stage = sys.argv[1]
os.chdir(stage)
# The check before a render would call the painter too. tests/filmverify.py has it with --resume.
small = ['--size', '64x64', '--jobs', '1', '--no-dither', '--no-verify']
wrong = []


def check(ok, what):
    if not ok:
        wrong.append(what)


def film(*args, setting=None, stop=None):
    """Runs the film. Returns its status, its messages and the exposures that it painted."""
    shutil.rmtree('drawn', ignore_errors=True)
    os.makedirs('drawn')
    if stop is not None:
        open('stop', 'w').write(str(stop))
    elif os.path.exists('stop'):
        os.remove('stop')
    env = dict(os.environ)
    if setting:
        env['BLOODSHOT_PARAMS'] = setting
    done = subprocess.run(['./run', *args, *small], env=env, capture_output=True, text=True, timeout=20)
    return done.returncode, done.stderr, sorted(os.listdir('drawn'), key=lambda s: tuple(map(int, s.split('-'))))


def frames(drawn):
    return sorted({int(name.split('-')[0]) for name in drawn})


def read(path):
    return open(path, 'rb').read()


def timeless(path):
    """The bytes of a movie without the times at which it was made."""
    data = bytearray(read(path))
    for tag in (b'mvhd', b'tkhd', b'mdhd'):
        at = data.find(tag)
        while at >= 0:
            data[at + 8:at + 16] = bytes(8)
            at = data.find(tag, at + 8)
    return data


def write(path, data=b''):
    open(path, 'wb').write(data)


def left(out):
    """What a finished movie leaves beside itself."""
    return [f for f in os.listdir('.') if f.startswith(out + '.')]


def hashes(said):
    return [line for line in said.splitlines() if line.startswith('frame-sha256 ')]


def expand(lines):
    out, last = [], ''
    for line in lines:
        head, frame, mark = line.split()
        last = last if mark == 'repeat' else mark
        out.append((int(frame), last))
    return out


# ---- render_resume_tests, render_resume_stage_tests ----

# ProRes, because the Mac's H.264 is not the same bytes twice.
movie = ['--samples', '2', '--frame-hashes', '--format', 'prores422']
status, said, drawn = film('--render', 'direct.mov', *movie)
fresh = hashes(said)
check(status == 0 and len(fresh) == 8 and len(drawn) == 16, 'a movie of 8 frames with 2 taps: %s' % said)
for f in (1, 2, 6, 7):
    check(fresh[f] == 'frame-sha256 %d repeat' % f, 'a held frame says "repeat": ' + fresh[f])
status, said, drawn = film('--render', 'fresh.mov', '--resume', *movie)
check(status == 0 and hashes(said) == fresh and timeless('fresh.mov') == timeless('direct.mov'), '--resume from nothing makes the same movie')
check(left('fresh.mov') == [], 'a finished movie leaves nothing: %s' % left('fresh.mov'))

# Stopped in the middle of a hold, in the middle of the motion, and after the last frame.
for name, stop in (('hold.mov', 2), ('move.mov', 4)):
    status, said, drawn = film('--render', name, '--resume', *movie, stop=stop)
    kept = sorted(f for f in os.listdir(name + '.resume') if f.endswith('.raw'))
    check(status != 0 and len(kept) == stop and not os.path.exists(name), 'a stop at frame %d keeps those before it: %s' % (stop, kept))
    write(name + '.resume/%06d.raw.tmp' % stop, b'partial')
    # What macOS leaves beside half a movie, and a file with another name that has to stay.
    half = read(name + '.resume/movie.txt').decode()
    write(half + '.sb-74d08597-oQMVFm', b'half')
    write('other.' + half + '.sb-1', b'mine')
    status, said, drawn = film('--render', name, '--resume', *movie)
    check(read('other.' + half + '.sb-1') == b'mine', 'a file with another name stays')
    check(status == 0 and frames(drawn) == list(range(stop, 8)), 'only the missing frames are painted: %s' % drawn)
    check(hashes(said) == fresh, 'the hashes after a stop at frame %d: %s' % (stop, hashes(said)))
    check(timeless(name) == timeless('direct.mov'), 'the movie after a stop at frame %d' % stop)
    check(left(name) == [], 'nothing stays after a stop at frame %d: %s' % (stop, left(name)))

# All frames are there and the movie is not: ffmpeg is a program that stops at once.
os.makedirs('broken', exist_ok=True)
write('broken/ffmpeg', b"#!/bin/sh\ncat > /dev/null\necho \"Unknown encoder 'no_such_codec_bloodshot'\" >&2\nexit 1\n")
os.chmod('broken/ffmpeg', 0o755)
path = os.environ['PATH']
os.environ['PATH'] = os.path.abspath('broken') + ':' + path
status, said, drawn = film('--render', 'all.mov', '--resume', '--backend', 'ffmpeg', *movie)
os.environ['PATH'] = path
check(status != 0 and 'no_such_codec_bloodshot' in said and not os.path.exists('all.mov'), 'the words of ffmpeg reach the user: ' + said)
check(frames(drawn) == list(range(8)) and len([f for f in os.listdir('all.mov.resume') if f.endswith('.raw')]) == 8, 'a broken encoder keeps the frames')
check(left('all.mov') == ['all.mov.resume'], 'a broken encoder leaves only the frames: %s' % left('all.mov'))
if shutil.which('ffmpeg'):
    status, said, drawn = film('--render', 'all.mov', '--resume', '--backend', 'ffmpeg', *movie)
    check(status == 0 and drawn == [], 'no frame is painted twice: %s %s' % (said, drawn))
    check([h.split()[2] == 'repeat' for h in hashes(said)] == [h.split()[2] == 'repeat' for h in fresh], 'holds in kept frames: %s' % hashes(said))

# "replaces stale .tmp and corrupt PNG": a frame that is cut short or damaged is painted again.
for name, spoil in (('short.mov', lambda d: d[:11]), ('bits.mov', lambda d: d[:42] + bytes([d[42] ^ 1]) + d[43:]), ('zeros.mov', lambda d: bytes(len(d)))):
    film('--render', name, '--resume', *movie, stop=5)
    path = name + '.resume/000003.raw'
    write(path, spoil(read(path)))
    status, said, drawn = film('--render', name, '--resume', *movie)
    check(status == 0 and frames(drawn) == [3, 5, 6, 7], '%s: a damaged frame is painted again: %s %s' % (name, frames(drawn), said))
    check(status == 0 and timeless(name) == timeless('direct.mov'), '%s: the movie shows no damage' % name)

# "rejects mismatched settings, corrupt metadata". The kept frames stay as they are.
film('--render', 'out.mov', '--resume', *movie, stop=3)
before = {f: read('out.mov.resume/' + f) for f in os.listdir('out.mov.resume')}
for what, more in (('width', ['--size', '128x64']), ('height', ['--size', '64x96']), ('fps', ['--fps', '20']), ('start_frame', ['--from', 'f2']),
                   ('end_frame', ['--to', 'f7']), ('taps', ['--samples', '4']), ('shutter_deg', ['--shutter-deg', '90']), ('kernel', ['--shutter-kernel', 'box']),
                   ('shutter_ranges', ['--shutter-range', '1..3:4']), ('trace_detail', ['--trace-detail', '2']), ('spp', ['--spp', '4']),
                   ('params', ['--set', 'key_x=4']), ('params', ['--set', 'count=7'])):
    args = ['--render', 'out.mov', '--resume', *more] + (movie[2:] if '--samples' in more else movie)
    if '--size' in more:
        shutil.rmtree('drawn', ignore_errors=True)
        os.makedirs('drawn')
        if os.path.exists('stop'):
            os.remove('stop')
        done = subprocess.run(['./run', *args, *small[2:]], capture_output=True, text=True, timeout=20)
        status, said, drawn = done.returncode, done.stderr, os.listdir('drawn')
    else:
        status, said, drawn = film(*args)
    check(status != 0 and drawn == [] and not os.path.exists('out.mov'), 'another %s is refused: %s' % (what, said))
    check('--resume' in said and 'other settings' in said, 'the reason for another %s: %s' % (what, said))
    after = {f: read('out.mov.resume/' + f) for f in os.listdir('out.mov.resume')} if os.path.isdir('out.mov.resume') else {}
    check(after == before, 'the frames stay when another %s is refused' % what)
write('out.mov.resume/settings.txt', b'{not-json')
check(film('--render', 'out.mov', '--resume', *movie)[0] != 0, 'a damaged stamp is refused')

# Frames without a stamp come from nobody.
os.makedirs('orphan.mov.resume')
write('orphan.mov.resume/000000.raw', before['000000.raw'])
status, said, drawn = film('--render', 'orphan.mov', '--resume', *movie)
check(status != 0 and drawn == [] and '000000.raw' in said and 'settings' in said, 'a frame without a stamp is refused: ' + said)
check(os.listdir('orphan.mov.resume') == ['000000.raw'] and not os.path.exists('orphan.mov'), 'the frame without a stamp stays')

# "--shutter-range drives per-frame taps in render and resume": 1 + 4 + 4 + 1 exposures.
ranged = ['--samples', '1', '--to', 'f4', '--shutter-range', '1..3:4']
status, said, drawn = film('--render', 'taps.mp4', *ranged)
check(status == 0 and len(drawn) == 10, 'a schedule of taps: %s' % drawn)
film('--render', 'later.mp4', '--resume', *ranged, stop=2)
status, said, drawn = film('--render', 'later.mp4', '--resume', '--samples', '1', '--to', 'f4', '--shutter-range', '1..3:2')
check(status != 0 and drawn == [], 'another schedule is refused: ' + said)
status, said, drawn = film('--render', 'later.mp4', '--resume', *ranged)
check(status == 0 and len(drawn) == 5 and frames(drawn) == [2, 3], 'the same schedule goes on: %s %s' % (drawn, said))
# An equal schedule in other words.
film('--render', 'words.mp4', '--resume', '--samples', '1', '--shutter-range', '2..6:4', '--shutter-range', '6..8:8', stop=3)
status, said, drawn = film('--render', 'words.mp4', '--resume', '--samples', '1', '--shutter-range', '6..8:8,2..4:4,4..6:4')
check(status == 0 and frames(drawn) == [3, 4, 5, 6, 7], 'an equal schedule in another order goes on: ' + said)

# "resume preserves transparent alpha frame hashes across hold and move"
alpha = ['--set', 'patch=1', '--transparent', '--frame-hashes', '--samples', '1', '--to', 'f4']
status, said, drawn = film('--render', 'direct.mov', *alpha)
clear = hashes(said)
check(status == 0 and [h.split()[2] == 'repeat' for h in clear] == [False, True, True, False], 'holds with alpha: %s %s' % (clear, said))
film('--render', 'alpha.mov', '--resume', *alpha, stop=2)
solid = [x for x in alpha if x != '--transparent']
status, said, drawn = film('--render', 'alpha.mov', '--resume', *solid)
if status == 0:
    film('--render', 'solid.mov', *solid)
    wrong.append('a movie without alpha takes the frames of one with alpha. It is right: %s' % (timeless('alpha.mov') == timeless('solid.mov')))
    film('--render', 'alpha.mov', '--resume', *alpha, stop=2)
status, said, drawn = film('--render', 'alpha.mov', '--resume', *alpha)
check(status == 0 and hashes(said) == clear and frames(drawn) == [2, 3], 'alpha after a stop: %s' % said)

# ---- render_resume_mix_tests ----

still = ['--samples', '1']
stamp = '.resume.txt'
status, said, drawn = film('--stills', 'batch', '--at', 'f0,f1', '--set', 'key_x=4', '--resume', '--json', *still)
check(status == 0 and os.path.exists('batch/' + stamp), 'stills with a stamp: ' + said)
first, second = read('batch/f0.png'), read('batch/f1.png')
status, said, drawn = film('--stills', 'batch', '--at', 'f999', '--set', 'key_x=-4', *still)
check(status != 0 and os.path.exists('batch/' + stamp), 'a run with a wrong time leaves the stamp')
status, said, drawn = film('--stills', 'batch', '--at', 'f0', '--set', 'key_x=-4', *still)
check(status == 0 and not os.path.exists('batch/' + stamp), 'stills without --resume take the stamp away')
other = read('batch/f0.png')
check(other != first and read('batch/f1.png') == second, 'the new still, and the old one beside it')
status, said, drawn = film('--stills', 'batch', '--at', 'f0,f1', '--set', 'key_x=4', '--resume', '--json', *still)
check(status != 0 and drawn == [] and 'f0.png' in said and 'settings' in said, 'a still without a stamp is refused: ' + said)
check(not os.path.exists('batch/' + stamp) and read('batch/f0.png') == other and read('batch/f1.png') == second, 'nothing changes then')

film('--stills', 'plain', '--at', 'f0', '--set', 'key_x=-4', *still)
kept = read('plain/f0.png')
for spec in ('f0,f1', 'f1'):
    status, said, drawn = film('--stills', 'plain', '--at', spec, '--set', 'key_x=4', '--resume', '--json', *still)
    check(status != 0 and drawn == [] and 'f0.png' in said, 'a still from a run without --resume is refused for %s: %s' % (spec, said))
    check(sorted(os.listdir('plain')) == ['f0.png'] and read('plain/f0.png') == kept, 'and nothing changes')

os.makedirs('mixed')
for name, data in (('notes.txt', b'keep'), ('reference.png', b'ref'), ('f.png', b'no-digits'), ('f0_ref.png', b'suffix'), ('f0.png.tmp', b'partial')):
    write('mixed/' + name, data)
status, said, drawn = film('--stills', 'mixed', '--at', 'f0', '--set', 'key_x=4', '--resume', *still)
check(status == 0 and os.path.exists('mixed/' + stamp) and os.path.exists('mixed/f0.png') and read('mixed/notes.txt') == b'keep', 'other files do not stop --resume: ' + said)
check(film('--still', 'mixed/other.png', '--at', 'f0', '--set', 'key_x=-4', *still)[0] == 0 and os.path.exists('mixed/' + stamp), 'a still with another name leaves the stamp')
check(film('--still', 'mixed/f0.png', '--at', 'f999', '--match-render', '--set', 'key_x=-4', *still)[0] != 0 and os.path.exists('mixed/' + stamp), 'a still that fails leaves the stamp')
check(film('--still', 'mixed/f0.png', '--at', 'f0', '--set', 'key_x=-4', *still)[0] == 0 and not os.path.exists('mixed/' + stamp), 'a still over a frame of the batch takes the stamp away')
status, said, drawn = film('--stills', 'mixed', '--at', 'f0', '--set', 'key_x=4', '--resume', *still)
check(status != 0 and drawn == [] and not os.path.exists('mixed/' + stamp), 'and the batch does not go on')

os.makedirs('neg')
magic = bytes([0x76, 0x2F, 0x31, 1]) + bytes(12)
write('neg/f0.exr', magic)
status, said, drawn = film('--stills', 'neg', '--at', 'f0', '--negative', '--resume', *still)
check(status != 0 and drawn == [] and 'f0.exr' in said, 'an EXR without a stamp is refused: ' + said)
check(os.listdir('neg') == ['f0.exr'] and read('neg/f0.exr') == magic, 'and stays')

# "drop orphaned EXR when PNG is missing", and a still of 8 bits is none of 16.
film('--stills', 'pair', '--at', 'f0', '--negative', '--resume', *still)
picture, light = read('pair/f0.png'), read('pair/f0.exr')
os.remove('pair/f0.png')
write('pair/f0.exr', magic)
status, said, drawn = film('--stills', 'pair', '--at', 'f0', '--negative', '--resume', *still)
check(status == 0 and frames(drawn) == [0] and read('pair/f0.png') == picture and read('pair/f0.exr') == light, 'a picture and its light belong together: %s' % said)
write('pair/f0.png', picture[:-4])
status, said, drawn = film('--stills', 'pair', '--at', 'f0', '--negative', '--resume', *still)
check(status == 0 and frames(drawn) == [0] and read('pair/f0.png') == picture, 'a still that is cut short is painted again')
for more, what in ((['--fps', '20'], 'fps'), (['--transparent'], 'transparent'), (['--deep'], 'deep'), (['--shutter-range', '2..6:4'], 'shutter_ranges')):
    status, said, drawn = film('--stills', 'pair', '--at', 'f0', '--negative', '--resume', *still, *more)
    check(status != 0 and drawn == [] and read('pair/f0.png') == picture, 'stills with another %s are refused: %s' % (what, said))
film('--stills', 'deep', '--at', 'f0', '--deep', '--resume', *still)
deep = read('deep/f0.png')
check(film('--stills', 'deep', '--at', 'f0', '--deep', '--resume', *still)[2] == [], 'a still of 16 bits counts')
write('deep/f0.png', picture)
status, said, drawn = film('--stills', 'deep', '--at', 'f0', '--deep', '--resume', *still)
check(status == 0 and read('deep/f0.png') == deep, 'a still of 8 bits does not count as one of 16')
status, said, drawn = film('--resume', '--lint')
check(status != 0 and '--resume' in said and '--render or --stills' in said, '--resume alone: ' + said)

# ---- render_resume_params_tests ----

take = ['--stills', 'take', '--resume', *still]
check(film(*take, '--at', 'f0', '--set', 'key_x=-4', '--set', 'glaze=0.4', '--json')[0] == 0, 'the first take')
one, mark = read('take/f0.png'), read('take/' + stamp)
status, said, drawn = film(*take, '--at', 'f0,f1', '--set', 'key_x=4', '--set', 'glaze=0.4', '--json')
check(status != 0 and drawn == [] and read('take/f0.png') == one and read('take/' + stamp) == mark and not os.path.exists('take/f1.png'), 'another parameter is refused')
status, said, drawn = film(*take, '--at', 'f0,f1', '--set', 'glaze=0.4', '--set', 'key_x=-4', '--set', 'cut=100ms', '--set', 'cut=+20ms')
check(status == 0 and frames(drawn) == [1] and read('take/f0.png') == one, 'the same values in other words go on: %s %s' % (said, drawn))
status, said, drawn = film(*take, '--at', 'f0,f1,f2', '--params-json', '{"glaze":0.4,"key_x":-4.0}')
check(status == 0 and frames(drawn) == [2], 'the same values as JSON go on: %s %s' % (said, drawn))
usual = ['--stills', 'usual', '--resume', *still]
film(*usual, '--at', 'f0')
status, said, drawn = film(*usual, '--at', 'f0,f1', '--set', 'key_x=-0.0')
check(status == 0 and frames(drawn) == [1], 'minus zero is zero: %s %s' % (said, drawn))
check(film(*usual, '--at', 'f0,f2', '--set', 'key_x=4')[0] != 0 and not os.path.exists('usual/f2.png'), 'a changed default is refused')
check(film(*usual, '--at', 'f0,f2', setting='{"count":7}')[0] != 0 and not os.path.exists('usual/f2.png'), 'BLOODSHOT_PARAMS counts')
write('params.json', b'{"key_x":-2,"count":1}')
listed = ['--stills', 'listed', '--resume', '--params-json', 'params.json', *still]
check(film(*listed, '--at', 'f0')[0] == 0, 'parameters from a file')
write('params.json', b'{"key_x":-2,"count":2}')
check(film(*listed, '--at', 'f0,f1')[0] != 0 and not os.path.exists('listed/f1.png'), 'a changed file of parameters is refused')
film('--render', 'p.mp4', '--resume', '--set', 'key_x=-4', *still, stop=2)
for more in (['--set', 'key_x=4'], []):
    status, said, drawn = film('--render', 'p.mp4', '--resume', *still, *more)
    check(status != 0 and drawn == [] and not os.path.exists('p.mp4'), 'a movie with other parameters is refused: %s' % more)
status, said, drawn = film('--render', 'p.mp4', '--resume', '--params-json', '{"key_x":-4}', *still)
check(status == 0 and frames(drawn) == [2, 3, 4, 5, 6, 7], 'a movie with the same parameters goes on: %s %s' % (said, drawn))

if wrong:
    print('%d cases fail:' % len(wrong))
    for w in wrong:
        print(' -', w.strip().replace('\n', ' / ')[:400])
    sys.exit(1)
print('all cases hold')
