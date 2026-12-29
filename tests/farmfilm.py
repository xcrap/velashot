"""A real film on the farm: the frames are those of a normal render, whoever dies halfway,
and the film needs nothing but its own files."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys

from farmkit import Farm, frame, pixels, processes, read, together, until, write

f = Farm(sys.argv[1], 'farm')
FRAMES = 12
LOOK = ['--size', '192x108', '--spp', '4']
film = write(f.path('repo/ball'), read(f.run), 0o755)
root = f.path('repo')
write(os.path.join(root, 'fonts/Anton.ttf'), read(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fonts/Anton.ttf')))
write(os.path.join(root, 'ball.vel'), read(os.path.join(f.stage, 'check_farmfilm.vel')))
# The tools `pick` and `lint`, which the farm and the film start on this Mac.
write(os.path.join(f.stage, 'tools/run.sh'), '#!/bin/sh\nexec "%s" "$@"\n' % f.run, 0o755)


def alone(where, *args):
    """The film as the other Macs run it: in a folder with nothing but its own files."""
    done = subprocess.run([film, *args, '--no-audio', *LOOK], cwd=where, capture_output=True, text=True, timeout=60, env={'PATH': '/usr/bin:/bin', 'TMPDIR': f.temp, 'HOME': where})
    assert done.returncode == 0, done.stderr[-800:]
    return done.stdout


# ---- a normal render, in a folder that has only the font ----
empty = f.path('empty')
write(os.path.join(empty, 'fonts/Anton.ttf'), read(os.path.join(root, 'fonts/Anton.ttf')))
want = f.path('normal')
alone(empty, '--stills', want, '--at', ','.join('f%d' % n for n in range(FRAMES)))
want = [read(os.path.join(want, 'f%d.png' % n)) for n in range(FRAMES)]
assert len(set(want)) == FRAMES and os.listdir(empty) == ['fonts']
wide, high, rows = pixels(os.path.join(f.path('normal'), 'f0.png'))
assert (wide, high) == (192, 108) and len(set(rows)) > 100
linked = subprocess.run(['/usr/bin/otool', '-L', film], capture_output=True, text=True).stdout.splitlines()[1:]
assert linked and all(x.strip().startswith(('/usr/lib/', '/System/Library/')) for x in linked), linked


def same(out):
    for n in range(FRAMES):
        assert read(frame(out, n)) == want[n], (out, n)


base = ['--binary', film, '--root', root, '--auto-assets', '--extra-args', ' '.join(LOOK)]


def shared(name):
    """A farm of three workers on this Mac, and the arguments for all frames."""
    f = Farm(sys.argv[1], name)
    three = f.fleet(*({'host': 'local', 'name': x} for x in ('one', 'two', 'three')))
    return f, ['--frames', '0..%d' % (FRAMES - 1), '--fleet', three, '--batch-size', '2']


def whole():
    f, frames = shared('whole')
    # ---- three workers, and the movie ----
    movie = f.path('ball.mp4')
    done, err = f.go(*base, *frames, '--out', f.path('three'), '--mux', movie, '--fps', '24')
    assert done['ok'] and [w['frames'] for w in done['workers']] == [4, 4, 4] and done['retries'] == 0
    assert len(re.findall(r'verify: CLEAN \(12 frames, 0 findings, \d+ ms\)', err)) == 1, err
    same(f.path('three'))
    assert b'ftypisom' in read(movie)[:16] or b'ftyp' in read(movie)[:12]
    if shutil.which('ffprobe'):
        said = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'stream=codec_name,width,height,r_frame_rate,nb_read_frames', '-of', 'json', movie], capture_output=True, text=True).stdout
        assert json.loads(said)['streams'] == [{'codec_name': 'h264', 'width': 192, 'height': 108, 'r_frame_rate': '24/1', 'nb_read_frames': str(FRAMES)}], said


def film_dies():
    f, frames = shared('film-dies')
    # ---- the film of one worker dies halfway ----
    job = f.start(*base, *frames, '--env', 'PAUSE=1', '--out', f.path('died'))
    found = until(lambda: processes(f.temp, '/w1/stage/bin/ball'))
    os.kill([a for a, b in found if b not in [x for x, y in found]][0], signal.SIGKILL)
    done, err = f.finish(job, 0)
    assert done['ok'] and done['retries'] == 1 and '[two] batch #' in err and '(retrying)' in err, err
    same(f.path('died'))


def worker_dies():
    f, frames = shared('worker-dies')
    # ---- a whole worker is stopped halfway, with its film ----
    job = f.start(*base, *frames, '--env', 'PAUSE=1', '--out', f.path('stopped'))
    until(lambda: processes(f.temp, '/w2/stage/bin/ball'))
    lane = f.worker(2)
    os.kill(lane, signal.SIGKILL)
    done, err = f.finish(job, 0)
    assert done['ok'] and done['workers'][2]['status'] == 'failed' and '[three] the worker process ended unexpectedly' in err, err
    same(f.path('stopped'))
    assert processes(f.temp) == []


def elsewhere():
    f = Farm(sys.argv[1], 'elsewhere')
    # ---- the oldest macOS for the film is the one that the launcher asks the linker for ----
    plan, err = f.go(*base, '--frames', '0', '--worker', 'local', '--dry-run', '--out', f.path('never'))
    assert plan['macos_needed'] == os.environ.get('MACOSX_DEPLOYMENT_TARGET', '13.0'), plan['macos_needed']

    # ---- one Mac that is not this one, and what goes over there ----
    done, err = f.go(*base, '--frames', '3,7', '--worker', 'mac-01.example', '--out', f.path('there'))
    assert [read(frame(f.path('there'), n)) == want[n] for n in (3, 7)] == [True, True]
    w = done['workers'][0]
    assert (w['cas_uploaded_blobs'], w['staged']) == (2, True), done
    assert len(os.listdir(os.path.join(f.hosts, 'mac-01.example/home/.cache/velashot/cas'))) == 2

    # ---- the check before the start stops the farm: the film has only 24 frames ----
    out, err = f.go(*base, '--frames', '20..24', '--worker', 'local', '--out', f.path('late'), code=1)
    assert out == '' and 'farm: error: pre-render verify failed: ' in err and os.listdir(f.path('late')) == [], err

    # ---- without its font the film fails, and says why ----
    done, err = f.go(*base[:4], *base[5:], '--frames', '0', '--worker', 'local', '--retries', '0', '--out', f.path('nofont'), code=1)
    assert 'fonts/Anton.ttf' in done['errors'][0]['error'] and 'auto-assets' in err, err


def layers():
    f = Farm(sys.argv[1], 'layers')
    # ---- the layers of the 3D scene: the same files as from a normal render ----
    alone(empty, '--stills', f.path('normal'), '--at', 'f3,f7,f8', '--aov', 'albedo,depth')
    two = f.fleet({'host': 'local'}, {'host': 'mac-01.example'})
    done, err = f.go(*base, '--frames', '3,7,8', '--fleet', two, '--batch-size', '1', '--aov', 'depth', '--aov', 'albedo', '--out', f.path('out'), env={'BLOODSHOT_AOV_DIR': f.path('elsewhere')})
    assert done['rendered_frames'] == 3 and not os.path.exists(f.path('elsewhere')), done
    seen = set()
    for n in (3, 7, 8):
        assert read(frame(f.path('out'), n)) == want[n], n
        for name in ('albedo', 'depth'):
            data = read(f.path('out/frame_%06d_%s.exr' % (n, name)))
            assert data == read(f.path('normal/f%d_%s.exr' % (n, name))) and data[:4] == b'\x76\x2f\x31\x01', (n, name)
            seen.add(data)
    assert len(seen) == 6

    # ---- a layer that the scene cannot give ----
    done, err = f.go(*base, '--frames', '3', '--worker', 'local', '--retries', '0', '--aov', 'albedo,sky', '--out', f.path('none'), code=1)
    assert 'frame 3 has no sky layer' in done['errors'][0]['error'] and os.listdir(f.path('none')) == ['manifest.json'], done


def singles():
    f = Farm(sys.argv[1], 'singles')
    # ---- one still, a crop and what a pixel shows ----
    f.go(*base, '--still', 'f5', '--worker', 'local', '--out', f.path('one'))
    assert read(f.path('one/still.png')) == want[5]
    f.go(*base, '--crop', '40,20,64,48@f5', '--worker', 'local', '--out', f.path('one'))
    wide, high, rows = pixels(f.path('one/crop.png'))
    assert (wide, high) == (64, 48), (wide, high)
    f.go(*base, '--still', 'f5', '--format', 'exr', '--worker', 'local', '--out', f.path('one'))
    f.go(*base, '--frames', '5', '--negative', '--worker', 'mac-01.example', '--out', f.path('light'))
    exr = read(frame(f.path('light'), 5, 'exr'))
    assert exr[:4] == b'\x76\x2f\x31\x01' and len(exr) > 1000 and read(f.path('one/still.exr')) == exr
    assert read(frame(f.path('light'), 5)) == want[5]


def picking():
    f = Farm(sys.argv[1], 'picking')
    # ---- the flags that the farm gives a film are flags of films ----
    said = alone(empty, '--help')
    for flag in '--stills --still --crop --pick --at --out --no-audio --negative --set --params-json --aov --lint --no-pixels --from --to'.split():
        assert re.search(r'(^|\s)%s\b' % flag, said), flag

    answers = []
    for who in ('local', 'mac-01.example'):
        f.go(*base, '--pick', '96,54@f5', '--worker', who, '--out', f.path('pick ' + who))
        answers.append(read(f.path('pick ' + who, 'pick.json')))
    assert answers[0] == answers[1] and answers[0].startswith(b'pick (96, 54) of 192x108: HIT instance=0 material=1 '), answers
    f.go(*base, '--pick', '96,54@f5', '--pass', '--json', '--worker', 'local', '--out', f.path('pick local'))
    assert json.loads(read(f.path('pick local/pick.json')))['hit'] is True


together(whole, film_dies, worker_dies, elsewhere, layers, singles, picking)
print('farmfilm ok')
