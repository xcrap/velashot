"""What --temporal-merge asks of the painter, with the film of tests/filmmerge.vel."""
import json
import os
import subprocess
import sys

stage = sys.argv[1]
run = os.path.join(stage, 'run')
out = os.path.join(stage, 'merge')
plain = {k: v for k, v in os.environ.items() if not k.startswith(('BLOODSHOT_', 'VELASHOT_'))}
# --render has its check in the tools of the checkout.
plain['VELASHOT_ROOT'] = os.environ['VELASHOT_ROOT']
FRAME = 100_000_000


def film(*args, text=None, code=0, env=None):
    done = subprocess.run([run, '--size', '32x18', '--jobs', '4', *args], input=text, capture_output=True, text=True, cwd=stage, timeout=60,
                          env={**plain, 'VELASHOT_TEST_MERGE': '1', **(env or {})})
    assert done.returncode == code, (args, done.returncode, done.stdout[-500:], done.stderr[-500:])
    calls = []
    for line in done.stderr.splitlines():
        words = line.split()
        if words and words[0] in ('raw', 'merge', 'alone', 'flat'):
            n = [int(x) for x in words[1:]]
            calls.append({'kind': words[0], 'frame': n[0], 'ns': n[1], 'spp': n[2], 'jobs': n[3], 'width': n[4], 'pid': n[5], 'window': n[6:]})
    return calls, done


def windows(calls):
    return {c['frame']: [ns // FRAME for ns in c['window']] for c in calls if c['kind'] == 'merge'}


def read(folder, frames):
    return [open(os.path.join(folder, 'f%d.png' % f), 'rb').read() for f in frames]


every = ','.join('f%d' % f for f in range(10))
calls, _ = film('--stills', out + '0', '--at', every, '--temporal-merge', '0')
assert [c['kind'] for c in calls] == ['alone'] * 10 and len({c['pid'] for c in calls}) == 4
usual = read(out + '0', range(10))

# Two on each side, and the cut at frame 5 stops both. One process paints everything with
# all processors, and no frame twice but as itself.
calls, done = film('--stills', out + '2', '--at', every, '--temporal-merge', '2')
assert windows(calls) == {0: [0, 1, 2], 1: [0, 1, 2, 3], 2: [0, 1, 2, 3, 4], 3: [1, 2, 3, 4], 4: [2, 3, 4],
                          5: [5, 6, 7], 6: [5, 6, 7, 8], 7: [5, 6, 7, 8, 9], 8: [6, 7, 8, 9], 9: [7, 8, 9]}, windows(calls)
assert len({c['pid'] for c in calls}) == 1 and {c['jobs'] for c in calls} == {4}
raws = [c['frame'] for c in calls if c['kind'] == 'raw']
assert len(raws) == len(set(raws)), raws
assert 'note:' not in done.stdout, done.stdout
assert read(out + '2', range(10)) == usual

# A loop goes over the ends of the whole film, also for a part of it. The cut moves with
# its parameter.
calls, _ = film('--stills', out + '3', '--at', 'f0,f9', '--temporal-merge', '1', '--loop', '--set', 'cut=900')
assert windows(calls) == {0: [9, 0, 1], 9: [9, 0]}, windows(calls)
calls, _ = film('--stills', out + '4', '--at', 'f0', '--set', 'cut=0', '--loop', env={'BLOODSHOT_TEMPORAL_MERGE': '1'})
assert windows(calls) == {0: [0, 1]}, windows(calls)
calls, _ = film('--render', out + '.mov', '--format', 'prores422', '--from', 'f5', '--temporal-merge', '1', '--loop', '--no-audio', '--no-verify')
assert windows(calls) == {5: [5, 6], 6: [5, 6, 7], 7: [6, 7, 8], 8: [7, 8, 9], 9: [8, 9, 0]}, windows(calls)
assert len({c['pid'] for c in calls}) == 1

# Every tap of the shutter merges with the same moment of the other frames. The first of
# them lies before its frame.
calls, _ = film('--still', out + '.png', '--at', 'f2', '--samples', '2', '--shutter-deg', '180', '--temporal-merge', '1')
got = [c for c in calls if c['kind'] == 'merge']
assert len(got) == 2 and all(c['frame'] == 2 for c in got), got
for c, tap in zip(got, (187_500_000, 212_500_000)):
    assert c['ns'] == tap and c['window'] == [tap - FRAME, tap, tap + FRAME], c
assert [c['frame'] for c in calls if c['kind'] == 'raw'] == [1, 3, 1, 3], calls

# Twice the size, for all of them.
calls, _ = film('--still', out + '.png', '--at', 'f2', '--trace-detail', '2', '--temporal-merge', '1')
assert [c['width'] for c in calls] == [64] * 3, calls

# Without a 3D scene, one painting shows that there is nothing to merge.
calls, done = film('--stills', out + '5', '--at', 'f1,f2,f3', '--set', 'flat=1', '--temporal-merge', '2')
assert len(calls) == 6 and done.stdout.count('--temporal-merge changed nothing') == 1, (calls, done.stdout)
assert read(out + '5', (1, 2, 3)) == usual[1:4]

# A session merges too, and forgets when the film or its samples change.
ask = [{'cmd': 'render', 'at': 'f1', 'out': out + '.png'}, {'cmd': 'render', 'at': 'f2', 'out': out + '.png'},
       {'cmd': 'render', 'at': 'f2', 'out': out + '.png', 'spp': 3}, {'cmd': 'set', 'name': 'cut', 'value': 200}, {'cmd': 'render', 'at': 'f2', 'out': out + '.png', 'spp': 3},
       {'cmd': 'quit'}]
calls, done = film('--session', '--temporal-merge', '1', text=''.join(json.dumps(x) + '\n' for x in ask))
assert all(json.loads(x)['ok'] for x in done.stdout.splitlines()), done.stdout
seen = [(c['kind'], c['frame'], c['spp']) for c in calls]
assert seen == [('raw', 0, 0), ('raw', 2, 0), ('merge', 1, 0), ('raw', 3, 0), ('merge', 2, 0),
                ('raw', 1, 3), ('raw', 3, 3), ('merge', 2, 3), ('raw', 3, 3), ('merge', 2, 3)], seen

# Kept frames belong to one setting.
film('--stills', out + '6', '--at', 'f1', '--temporal-merge', '1', '--resume')
calls, _ = film('--stills', out + '6', '--at', 'f1', '--temporal-merge', '1', '--resume')
assert calls == []
_, done = film('--stills', out + '6', '--at', 'f1', '--temporal-merge', '2', '--resume', code=1)
_, done = film('--still', out + '.png', '--temporal-merge', '3', code=1)
assert 'temporal merge radius must be 0, 1 or 2' in done.stderr
print('filmmerge ok')
