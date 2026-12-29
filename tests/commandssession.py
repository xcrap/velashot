"""A whole session over standard input: every line gets one line of JSON back."""
import json
import os
import subprocess
import sys

stage = sys.argv[1]
lines = [
    {'cmd': 'params'},
    {'cmd': 'render', 'out': 'session/a.png', 'spp': 4},
    {'cmd': 'render', 'out': 'session/b.png'},
    {'cmd': 'render', 'out': 'session/c.png', 'at': '500ms'},
    {'cmd': 'set', 'name': 'tint', 'value': '#22cc33'},
    {'cmd': 'render', 'out': 'session/d.exr', 'at': '500ms', 'rect': [0, 0, 4, 4]},
    {'cmd': 'render', 'out': 'session/e.png', 'at': '1s'},
    {'cmd': 'nope'},
    {'cmd': 'quit'},
    {'cmd': 'params'},
]
text = ''.join(json.dumps(x) + '\n' for x in lines)
run = subprocess.run([os.path.join(stage, 'run'), 'serve'], input=text, capture_output=True, text=True, cwd=stage, timeout=60)
assert run.returncode == 0, run.stderr
out = [json.loads(x) for x in run.stdout.splitlines()]
assert len(out) == 9, run.stdout
assert len(out[0]['params']) == 12
first, still, moved, tinted, exr, late, unknown, bye = out[1:]
assert first['ok'] and first['mode'] == 'full' and not first['changed'] and first['bbox'] is None
assert not still['changed'] and still['out'] == 'session/b.png'
assert moved['changed'] and moved['changed_pixels'] == 2 and moved['bbox'] == [0, 0, 6, 1] and moved['frame'] == 5
assert tinted['ok']
assert exr['fallback_reason'] == 'exr_requires_full' and exr['changed_pixels'] == 24 * 16 - 1 and exr['traced_pct'] == 100
assert not late['ok'] and late['error'] == 'frame 10 is outside [0,10)'
assert unknown == {'ok': False, 'error': 'unknown cmd "nope"'}
assert bye == {'ok': True}
for name in ('a.png', 'b.png', 'c.png'):
    with open(os.path.join(stage, 'session', name), 'rb') as f:
        assert f.read(8) == b'\x89PNG\r\n\x1a\n'
with open(os.path.join(stage, 'session/d.exr'), 'rb') as f:
    assert f.read(4) == b'\x76\x2f\x31\x01'
assert sorted(os.listdir(os.path.join(stage, 'session'))) == ['a.png', 'b.png', 'c.png', 'd.exr'], 'temporary files stay behind'

# The end of the input ends a session too.
run = subprocess.run([os.path.join(stage, 'run'), 'serve'], input='{"cmd":"undo"}\n', capture_output=True, text=True, cwd=stage, timeout=60)
assert run.returncode == 0 and json.loads(run.stdout) == {'ok': False, 'error': 'nothing to undo'}, run.stdout
# A line that cannot be read gets an answer, and the session goes on. The last line needs no line feed.
text = b'x' * 70000 + b'\n\xff\xfe\n{"cmd":"undo"}\n{"cmd":"quit"}'
run = subprocess.run([os.path.join(stage, 'run'), 'serve'], input=text, capture_output=True, cwd=stage, timeout=60)
said = [json.loads(x) for x in run.stdout.splitlines()]
assert run.returncode == 0 and len(said) == 4, run.stdout[:300]
assert said[0] == {'ok': False, 'error': 'request line exceeds 65536 bytes'}, said
assert not said[1]['ok'] and said[2]['error'] == 'nothing to undo' and said[3] == {'ok': True}, said
