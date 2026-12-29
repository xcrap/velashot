"""The render farm with workers on this Mac and a film that is a short script."""
import os
import re
import shutil
import signal
import sys
import time

from farmkit import Farm, frame, processes, read, until, write

f = Farm(sys.argv[1], 'farm run')
out = f.path('out')
log = f.path('log')


def local(name, **env):
    return {'host': 'local', 'name': name, 'env': {'WHO': name, 'LOG': log, **env}}


def fresh():
    if os.path.exists(log):
        os.remove(log)


def who(name=None):
    """Which frames each worker rendered, in order."""
    got = {}
    for line in f.log(log):
        at = line['args'][line['args'].index('--at') + 1]
        got.setdefault(line['who'], []).extend(int(x[1:]) for x in at.split(','))
    return got if name is None else got.get(name, [])


# ---- the help and mistakes ----
text, _ = f.go('--help')
assert text.startswith('usage: velashot farm --binary PATH (--frames SPEC | --still AT | --crop SPEC | --pick SPEC) --out DIR'), text
for flag in '--fleet --mux --fps --crf --audio --asset-dir --manifest --auto-assets --exec-prefix --remote-cache --cas-max-gb --no-cas --schedule --batch-size --resume --keep-remote --remote-root --stage-timeout-s --no-preflight --min-disk-gib --ssh-key --strict-host-key --dry-run'.split():
    assert flag in text, flag
plain = write(f.path('plain'), '#!/bin/sh\n')
os.chmod(plain, 0o644)
common = ['--binary', f.film, '--frames', '0', '--worker', 'local', '--out', out]
f.refuse('the following arguments are required: --binary, --frames, --out')
f.refuse('--binary is not executable: ' + plain, '--binary', plain, *common[2:])
f.refuse('--binary not found or not a file: nowhere', '--binary', 'nowhere', *common[2:])
f.refuse('pass only one of --frames, --still, --crop, or --pick', *common, '--still', 'f1')
f.refuse('--schedule queue requires --batch-size N (N >= 1)', *common, '--schedule', 'queue')
f.refuse("argument --schedule: invalid choice: 'fair' (choose from 'weighted', 'queue')", *common, '--schedule', 'fair')
f.refuse("argument --format: invalid choice: 'jpg' (choose from 'png', 'exr', 'both')", *common, '--format=jpg')
f.refuse('--mux requires --fps (e.g. --fps 24)', *common, '--mux', f.path('a.mp4'))
f.refuse('--audio requires --mux', *common, '--audio', 'a.wav')
f.refuse('--mux requires PNG outputs', *common, '--mux', 'a.mp4', '--fps', '24', '--format', 'exr')
f.refuse('--mux is only supported with --frames', *common[:2], '--still', 'f1', *common[4:], '--mux', 'a.mp4', '--fps', '24')
f.refuse('--crf must be in 0..51', *common, '--crf', '99')
f.refuse("argument --crf: invalid int value: 'x'", *common, '--crf', 'x')
f.refuse('--retries must be >= 0', *common, '--retries', '-1')
f.refuse('--timeout-s must be > 0', *common, '--timeout-s', '0')
f.refuse('argument --out: expected one argument', '--out')
f.refuse('argument --resume: ignored explicit argument', *common, '--resume=1')
f.refuse('unrecognized arguments: --fast', *common, '--fast')
f.refuse("unknown --aov layer 'shine' (expected albedo, normal, ", *common, '--aov', 'albedo,shine')
f.refuse('--aov is only supported with --frames', *common[:2], '--still', 'f1', *common[4:], '--aov', 'albedo')
f.refuse("--extra-args may not pass '--aov'", *common, '--extra-args', '--aov depth')
f.refuse("invalid --oidn-lib 'lib.dylib' (expected the full path", *common, '--oidn-lib', 'lib.dylib')
f.refuse('--audio file not found', *common, '--mux', f.path('a.mp4'), '--fps', '24', '--audio', 'nowhere.wav')
f.refuse('--root is not a directory', *common, '--root', f.path('nowhere'))
f.refuse('--mux and --binary are the same file', *common, '--mux', f.film, '--fps', '24')
assert not os.path.exists(out)

# ---- the plan alone: no process, no folder, no secret ----
plan, _ = f.go('--binary', f.film, '--frames', '0..19', '--worker', 'render@mac-01.example:3', '--worker', 'render@mac-02.example:1', '--out', out,
               '--extra-args', '--size 96x54', '--env', 'SECRET_TOKEN=do-not-print', '--dry-run')
assert plan['dry_run'] is True and plan['requested_frames'] == 20 and plan['env_keys'] == ['SECRET_TOKEN']
assert [w['assigned_frames'] for w in plan['workers']] == [15, 5]
assert plan['workers'][1]['batches'] == [{'batch_id': 1, 'count': 5, 'range': 'f15..f19'}]
assert 'do-not-print' not in str(plan) and "SECRET_TOKEN='<redacted>'" in plan['workers'][0]['commands'][0]
assert not os.path.exists(out) and not os.path.exists(os.path.join(f.hosts, 'calls'))
plan, _ = f.go('--binary', f.film, '--frames', '0..9', '--worker', 'render@mac-01.example:2', '--worker', 'local', '--schedule', 'queue', '--batch-size', '4',
               '--mux', f.path('out.mp4'), '--fps', '24000/1001', '--out', out, '--dry-run')
assert [b['count'] for b in plan['queue_batches']] == [4, 4, 2] and plan['mux']['fps'] == '24000/1001'
assert plan['workers'][0]['batches'] == 'dynamic' and plan['workers'][1]['remote_root'] is None

# ---- one worker, its assets, --resume and what is left behind ----
root = f.path('repo')
write(os.path.join(root, 'assets/props/mesh.bin'), 'mesh')
base = ['--binary', f.film, '--frames', 'f0..f6:2', '--worker', 'local', '--root', root, '--asset', 'assets/props/mesh.bin', '--env', 'ASSET=assets/props/mesh.bin', '--env', 'LOG=' + log, '--out', out]
done, err = f.go(*base, '--env', 'VALUE=a,b,c')
assert done['ok'] is True and done['rendered_frames'] == 4 and done['skipped_frames'] == 0 and done['workers'][0]['status'] == 'ok'
assert re.search(r'\[local\] batch 1/1 \(f0\.\.f6:2\): \d+\.\ds \(\d+\.\d\d fps\)', err), err
for n in (0, 2, 4, 6):
    assert b'frame=%d,' % n in read(frame(out, n))
lines = f.log(log)
assert len(lines) == 1 and lines[0]['value'] == 'a,b,c'
assert lines[0]['cwd'].endswith('/work') and not os.path.exists(os.path.dirname(lines[0]['cwd']))
write(frame(out, 2), 'bad')
done, _ = f.go(*base, '--env', 'VALUE=a,b,c', '--resume')
assert done['ok'] and done['skipped_frames'] == 3 and done['rendered_frames'] == 1
assert [x['args'][x['args'].index('--at') + 1] for x in f.log(log)] == ['f0,f2,f4,f6', 'f2'] and b'frame=2,' in read(frame(out, 2))
done, _ = f.go('--binary', f.film, '--frames', 'f0..f6:2', '--worker', 'local', '--resume', '--out', out)
assert done['skipped_frames'] == 4 and done['rendered_frames'] == 0 and len(f.log(log)) == 2

# ---- a fast and a slow worker ----
fresh()
fleet = f.fleet(local('fast', DELAY='0'), local('slow', DELAY='0.4'))
done, _ = f.go('--binary', f.film, '--frames', '0..13', '--fleet', fleet, '--schedule', 'queue', '--batch-size', '1', '--out', f.path('queue'))
assert done['ok'] and done['rendered_frames'] == 14 and done['failed_frames'] == 0
assert len(who('fast')) > len(who('slow')) and sorted(who('fast') + who('slow')) == list(range(14))

# ---- a worker that fails once ----
fresh()
fails = write(f.path('fails'), 'x\n')
fleet = f.fleet({**local('flaky', FAILS=fails), 'weight': 3}, local('steady'))
done, err = f.go('--binary', f.film, '--frames', '0..7', '--fleet', fleet, '--env', 'VALUE=1,2', '--out', f.path('failover'))
assert done['ok'] and done['retries'] == 1 and done['rendered_frames'] == 8, done
assert sorted(who('steady')) == list(range(8)) and who('flaky') == list(range(6))
assert '[flaky] batch #0 (f0..f5) failed: binary exited with code 1: simulated failure (retrying)' in err, err
assert {x['value'] for x in f.log(log)} == {'1,2'}

# ---- one worker that fails again and again ----
fresh()
write(fails, 'x\n' * 9)
done, err = f.go('--binary', f.film, '--frames', '0,1', '--fleet', f.fleet(local('solo', FAILS=fails)), '--retries', '1', '--out', f.path('exhaust'), code=1)
assert not done['ok'] and done['retries'] == 1 and done['failed_frames'] == 2 and len(f.log(log)) == 2
assert done['errors'] == [{'worker': 'solo', 'phase': 'render', 'batch_id': 0, 'error': 'binary exited with code 1: simulated failure'}] and '(permanent)' in err
assert sorted(os.listdir(f.path('exhaust'))) == ['manifest.json']

# ---- a film that does not write all, and one that takes too long ----
done, _ = f.go('--binary', f.film, '--frames', '0..2', '--worker', 'local', '--retries', '0', '--env', 'SKIP_FRAME=1', '--out', f.path('skips'), code=1)
assert done['errors'][0]['error'] == 'binary did not write expected output f1.png'
start = time.time()
done, _ = f.go('--binary', f.film, '--frames', '0..2', '--worker', 'local', '--retries', '0', '--timeout-s', '1', '--env', 'DELAY=30', '--out', f.path('late'), code=1)
assert done['errors'][0]['error'] == 'batch timed out after 1s' and time.time() - start < 10
assert processes(f.temp) == []

# ---- one still, one crop, and a still that was cut off ----
f.go('--binary', f.film, '--still', 'f12', '--set', 'EXPOSURE=1.0', '--worker', 'local', '--out', f.path('s'))
assert b'still=f12' in read(f.path('s/still.png'))
f.go('--binary', f.film, '--still', '1.5s', '--format', 'exr', '--worker', 'local', '--out', f.path('s'))
assert read(f.path('s/still.exr'))[:4] == b'\x76\x2f\x31\x01'
f.go('--binary', f.film, '--crop', '0,0,32,32@f1', '--worker', 'local', '--out', f.path('c'))
assert b'crop=0,0,32,32@f1' in read(f.path('c/crop.png'))
write(f.path('s/still.png'), read(f.path('s/still.png'))[:33])
done, _ = f.go('--binary', f.film, '--still', 'f12', '--set', 'EXPOSURE=1.0', '--resume', '--worker', 'local', '--out', f.path('s'))
assert done['rendered_frames'] == 1 and done['skipped_frames'] == 0

# ---- frames of another job, and a film that was built again ----
stale = f.path('stale')
base = ['--binary', f.film, '--frames', '0..3', '--batch-size', '2', '--worker', 'local', '--out', stale]
f.go(*base, '--extra-args', '--quality draft')
f.go(*base, '--extra-args', '--quality final', '--retries', '0', '--env', 'FAIL_FRAME=2', code=1)
done, _ = f.go(*base, '--extra-args', '--quality final', '--resume')
assert (done['skipped_frames'], done['rendered_frames']) == (2, 2)
for n in range(4):
    assert b'frame=%d,quality=final;' % n in read(frame(stale, n))
built = write(f.path('film2'), read(f.film) + b'# built again\n', 0o755)
done, _ = f.go('--binary', built, *base[2:], '--extra-args', '--quality final', '--resume')
assert (done['skipped_frames'], done['rendered_frames']) == (0, 4)
done, _ = f.go(*base, '--negative')
assert os.path.isfile(frame(stale, 3, 'exr')) and done['extra_args'] == ['--no-audio', '--negative']

# ---- layers of a frame: all of them, or the frame is not done ----
where = f.path('layers')
base = ['--binary', f.film, '--frames', '0..2', '--worker', 'local', '--retries', '0', '--out', where]
f.go(*base, '--aov', 'depth,albedo', '--aov', 'group3', '--env', 'SKIP_LAYER=group3', '--env', 'SKIP_FRAME=9', code=1)
assert os.listdir(where) == ['manifest.json']
done, _ = f.go(*base, '--aov', 'depth,albedo', '--aov', 'group3')
names = sorted(x for x in os.listdir(where) if x.endswith(('.png', '.exr')))
assert names == sorted('frame_%06d%s' % (n, e) for n in range(3) for e in ('.png', '_depth.exr', '_albedo.exr', '_group3.exr')), names
os.remove(os.path.join(where, 'frame_000001_albedo.exr'))
write(os.path.join(where, 'frame_000002_depth.exr'), 'cut off')
done, _ = f.go(*base, '--aov', 'depth,albedo', '--aov', 'group3', '--resume')
assert (done['skipped_frames'], done['rendered_frames']) == (1, 2) and sorted(x for x in os.listdir(where) if x.endswith(('.png', '.exr'))) == names

# ---- the settings of the farm's own environment: a film never puts its layers elsewhere ----
fresh()
f.refuse('--env may not set BLOODSHOT_AOV_DIR', *base, '--env', 'BLOODSHOT_AOV_DIR=/x')
own = {'BLOODSHOT_AOV_DIR': f.path('elsewhere'), 'BLOODSHOT_SPP': '3'}
done, err = f.go(*base, '--aov', 'depth', '--env', 'LOG=' + log, env=own)
line, = f.log(log)
assert line['settings'] == {'BLOODSHOT_AOV_DIR': '', 'BLOODSHOT_SPP': '3'} and 'the farm does not use BLOODSHOT_AOV_DIR' in err, (line, err)
# Frames with other switches are not taken for finished ones.
again = [*base, '--aov', 'depth', '--resume']
assert f.go(*again, '--env', 'BLOODSHOT_SPP=3')[0]['skipped_frames'] == 3
assert f.go(*again)[0]['skipped_frames'] == 0

# ---- the check before the start: once, for all frames between the first and the last ----
lints = f.path('lints')
where = f.path('checked')
three = f.fleet(local('one', PAUSE='0'), local('two', PAUSE='0'), local('three', PAUSE='0'))
base = ['--binary', f.film, '--root', root, '--fleet', three, '--out', where, '--env', 'LINTS=' + lints]
done, err = f.go(*base, '--frames', '8,2..4,3', '--extra-args', '--quality draft', '--set', "T=it's", '--aov', 'depth', '--env', 'WHAT=1')
assert done['rendered_frames'] == 4 and 'verify: CLEAN (4 frames, 0 findings, 1 ms)' in err, err
line, = f.log(lints)
assert line['args'] == ['--lint', '--no-pixels', '--from', 'f2', '--to', 'f9', '--quality', 'draft', '--no-audio', '--set', "T=it's"], line
assert os.path.realpath(line['cwd']) == os.path.realpath(root) and line['root'] == f.stage and line['temp'].startswith(f.temp + '/'), line
os.remove(lints)
bad = [*base, '--env', 'BAD=frame 3 [contrast_low]']
f.go(*base, '--frames', '8,2..4,3', '--extra-args', '--quality draft', '--set', "T=it's", '--aov', 'depth', '--env', 'WHAT=1', '--resume')
f.go(*bad, '--frames', '0', '--dry-run')
f.go(*bad, '--still', 'f1')
f.go(*bad, '--frames', '0', '--no-verify')
for flags in ('--no-verify', '--previs', '--preset previs', '--preset=previs'):
    f.go(*bad, '--frames', '0', '--extra-args=' + flags)
assert f.log(lints) == []
shutil.rmtree(where)
out, err = f.go(*bad, '--frames', '0..3', code=1)
assert out == '' and 'farm: error: pre-render verify failed: FAILED (4 frames)\nfirst: frame 3 [contrast_low]\n./velashot verify film with the same flags' in err and '--no-verify' in err, err
assert os.listdir(where) == [], os.listdir(where)
out, err = f.go(*base, '--frames', '0..3', '--env', "BROKEN=unknown option '--no-pixels'. Try --help", code=1)
assert 'the film is older than this check. Build it again, or use --no-verify' in err and os.listdir(where) == [], err
out, err = f.go(*base, '--frames', '0..3', '--timeout-s', '1', '--env', 'LINT_DELAY=30', code=1)
assert 'pre-render verify timed out after 1s' in err and processes(f.box) == [], err
os.remove(lints)
job = f.start(*base, '--frames', '0..3', '--env', 'LINT_DELAY=30')
until(lambda: f.log(lints))
os.kill(job.pid, signal.SIGTERM)
done, err = f.finish(job, 1)
assert done['errors'] == [{'phase': 'coordinator', 'error': 'interrupted by signal 15'}] and processes(f.box) == [], done

# ---- names that a shell would like ----
fresh()
odd = f.path("-out; touch 'pwned' \"$(touch pwned)\" `id`")
name = write(f.path("-film; $(touch pwned) 'x' \"y\""), read(f.film), 0o755)
mesh = "assets/-it's; $(touch pwned) \"a\".bin"
write(os.path.join(root, mesh), 'mesh')
value = "'; touch pwned; $(touch pwned) \"\\\n-x"
done, _ = f.go('--binary', name, '--frames', '0..1', '--fleet', f.fleet({**local("-w'; touch pwned", LOG=log, VALUE=value)}), '--root', root, '--asset', mesh, '--env', 'ASSET=' + mesh,
               '--set', 'T=' + value, '--out', odd)
assert done['ok'] and b'frame=1,' in read(frame(odd, 1)) and f.log(log)[0]['value'] == value and 'T=' + value in f.log(log)[0]['args']
assert not [p for p, d, n in os.walk(f.stage) if 'pwned' in n]

# ---- a movie, and one that fails and leaves the old one ----
movie = f.path('movie.mp4')
write(movie, 'good movie')
base = ['--binary', f.film, '--worker', 'local', '--out', f.path('m'), '--mux', movie, '--fps', '24']
f.go(*base[:4], '--out', f.path('m'), '--frames', '3', '--env', 'SIDE=32')
before = os.listdir(f.box)
done, err = f.go(*base, '--frames', '0..3', '--env', 'SIDE=64', '--exec-prefix', '/usr/bin/env SIDE=33', code=1)
assert done['errors'][0]['phase'] == 'mux' and done['rendered_frames'] == 4 and done['mux'] is None, done
assert read(movie) == b'good movie' and os.listdir(f.box) == before
done, err = f.go(*base, '--frames', '0..3', '--env', 'SIDE=64')
assert done['ok'] and done['mux'] == movie and 'muxed 4 frame(s) -> ' + movie in err
assert b'ftyp' in read(movie)[:12] and sorted(os.listdir(f.box)) == sorted(before)

# ---- a worker process that somebody kills ----
fresh()
fleet = f.fleet(local('one', PAUSE='0.15'), local('two', PAUSE='0.15'), local('three', PAUSE='0.15'))
job = f.start('--binary', f.film, '--frames', '0..11', '--fleet', fleet, '--batch-size', '2', '--out', f.path('killed'))
lane = f.worker(1)
until(lambda: who('two'))
os.kill(lane, signal.SIGKILL)
done, err = f.finish(job, 0)
assert done['ok'] and done['rendered_frames'] == 12 and done['retries'] == 0 and done['workers'][1]['status'] == 'failed', done
assert '[two] the worker process ended unexpectedly' in err and processes(f.temp) == []
for n in range(12):
    assert b'frame=%d,' % n in read(frame(f.path('killed'), n))

# ---- the user stops the farm ----
for number, group in ((signal.SIGTERM, False), (signal.SIGINT, True)):
    fresh()
    where = f.path('stopped%d' % number)
    job = f.start('--binary', f.film, '--frames', '0..11', '--fleet', fleet, '--batch-size', '2', '--env', 'DELAY=20', '--out', where, start_new_session=True)
    until(lambda: len(f.log(log)) == 3)
    start = time.time()
    (os.killpg if group else os.kill)(job.pid, number)
    done, err = f.finish(job, 1)
    assert time.time() - start < 8 and not done['ok'] and done['failed_frames'] == 12
    assert done['errors'] == [{'phase': 'coordinator', 'error': 'interrupted by signal %d' % number}], done['errors']
    assert 'signal %d received; stopping dispatch and cleaning up workers...' % number in err
    assert processes(f.temp) == [] and os.listdir(where) == ['manifest.json']

# ---- --keep-remote ----
done, err = f.go('--binary', f.film, '--frames', '0', '--worker', 'local', '--out', f.path('kept'), '--keep-remote', '--dry-run')
job = f.start('--binary', f.film, '--frames', '0', '--worker', 'local', '--out', f.path('kept'), '--keep-remote')
text, err = job.communicate(timeout=30)
kept = re.search(r'kept the local stages in (\S.*)', err).group(1)
assert job.returncode == 0 and os.path.isfile(os.path.join(kept, 'w0/stage/bin/film')) and kept.startswith(f.temp)
print('farmrun ok')
