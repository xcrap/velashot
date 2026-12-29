"""The worker over standard input and output, and its exit statuses."""
import json
import os
import struct
import subprocess
import sys

stage = sys.argv[1]
run = os.path.join(stage, 'run')
folder = os.path.join(stage, 'worker', 'plain')
out = os.path.join(folder, 'frame.bgra')


def talk(lines, *args):
    text = ''.join((x if isinstance(x, str) else json.dumps(x)) + '\n' for x in lines)
    done = subprocess.run([run, '--view-worker', *args], input=text, capture_output=True, text=True, cwd=stage, timeout=60)
    return done, [json.loads(x) for x in done.stdout.splitlines()]


done, said = talk([
    {'op': 'info'},
    {'op': 'select', 'selected_part': 1},
    {'op': 'pick', 'u': 0.5, 'v': 0.5},
    {'op': 'render', 'frame': 999, 'w': 32, 'h': 18, 'sets': ['gloss=1'], 'accum': 'reset', 'target_spp': 64},
    {'op': 'pick', 'u': 0.5, 'v': 0.5},
    {'op': 'export_glb', 'path': 'a.glb'},
    {'op': 'export_glb', 'path': '/no/a.glb'},
    '', '{bad', '[1]', {'op': 5}, {'op': 'dance'},
    {'op': 'render', 'yaw': 'left'},
    {'op': 'render', 'distance': 0},
    {'op': 'render', 'spp': 2000},
    {'op': 'render', 'accum': 'more'},
    {'op': 'render', 'w': 33, 'h': 18},
    {'op': 'pick', 'u': 0.5, 'v': 0.5, 'w': 8},
    {'op': 'export_glb', 'path': ''},
    {'op': 'quit'},
    {'op': 'info'},
], '64x36', out)
assert done.returncode == 0, done.stderr
info, unready, nothing, frame, hit, glb, unwritten = said[:7]
assert info['title'] == 'Test "Film"' and info['has_3d'] and not info['progressive'] and info['part_count'] == 2, info
assert info['beats'] == [{'name': 'intro', 'frame': 0, 'at_ns': 0}, {'name': 'hit', 'frame': 30, 'at_ns': 500000000}]
assert unready == {'ok': False, 'error': 'select requires a rendered frame'}
assert nothing == {'ok': True, 'hit': False}
assert frame['frame'] == 59 and frame['bytes'] == 32 * 18 * 4 and frame['unsupported_sets'] == ['gloss=1'] and frame['accum_spp'] == 0, frame
assert abs(frame['camera']['eye'][2] - 4) < 1e-3 and abs(frame['camera']['target'][2]) < 1e-3, frame
assert hit['hit'] and hit['draw_index'] == 1 and hit['trans'] is None, hit
assert glb == {'ok': True, 'path': 'a.glb', 'nodes': 1, 'meshes': 2, 'tris': 3, 'materials': 4, 'textures': 5, 'bytes': 6}
assert not unwritten['ok']
want = [
    'empty request line', 'invalid request', 'expected object', "(field 'op'): expected string", 'unknown op "dance"',
    "(field 'yaw'): expected number", 'render distance must be positive', 'render spp must be in 0..=1024',
    'render accum must be "off", "reset", or "add" (got "more")', 'render w/h must be 0 or even integers in 16..=4096 (got 33x18)',
    'pick requires both w and h when specified', 'export_glb requires a non-empty path',
]
for part, got in zip(want, said[7:]):
    assert not got['ok'] and part in got['error'], (part, got)
assert said[-1] == {'ok': True} and len(said) == 7 + len(want) + 1
with open(out, 'rb') as f:
    data = f.read()
assert len(data) == 32 * 18 * 4
blue, green, red, alpha = struct.unpack_from('4B', data, (9 * 32 + 16) * 4)
assert red == 255 and alpha == 255
assert os.listdir(folder) == ['frame.bgra'], 'temporary files stay behind'

for args, part in (
    (['64x36'], 'expected --view-worker WxH OUT'),
    (['banana', out], "invalid --size 'banana'"),
    (['5000x64', out], "--view-worker size '5000x64' must be at most 4096x4096"),
):
    done, said = talk([], *args)
    assert done.returncode == 1 and part in done.stderr and not said, (args, done.stderr)

# A line that cannot be read gets an answer, and the worker goes on.
done, said = talk(['x' * 70000, {'op': 'select', 'selected_part': 1}, {'op': 'quit'}], '64x36', out)
assert [x['ok'] for x in said] == [False, False, True] and said[0]['error'] == 'request line exceeds 65536 bytes', said
