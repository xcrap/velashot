"""The flags of a film that other programs use, with the film of tests/captureflags.vel."""
import json
import os
import re
import struct
import subprocess
import sys
import zlib

stage = sys.argv[1]
run = os.path.join(stage, 'run')
out = os.path.join(stage, 'flags')
small = ['--size', '96x54', '--jobs', '4']
plain = {k: v for k, v in os.environ.items() if not k.startswith(('BLOODSHOT_', 'VELASHOT_'))}
# --render has its check in the tools of the checkout.
plain['VELASHOT_ROOT'] = os.environ['VELASHOT_ROOT']


def film(*args, text=None, code=0, env=None):
    done = subprocess.run([run, *args], input=text, capture_output=True, text=True, cwd=stage, timeout=60, env={**plain, **(env or {})})
    assert done.returncode == code, (args, done.returncode, done.stdout[-500:], done.stderr[-500:])
    return done


def talk(lines, *args, env=None):
    done = film(*args, text=''.join(json.dumps(x) + '\n' for x in lines), env=env)
    return [json.loads(x) for x in done.stdout.splitlines()], done.stderr


def pixels(path):
    """Rows of 8-bit red, green and blue."""
    with open(path, 'rb') as f:
        data = f.read()
    at, body = 8, b''
    while at < len(data):
        size, kind = struct.unpack_from('>I4s', data, at)
        if kind == b'IHDR':
            w, h, deep, colors = struct.unpack_from('>IIBB', data, at + 8)
        if kind == b'IDAT':
            body += data[at + 8:at + 8 + size]
        at += size + 12
    assert deep == 8 and colors == 2, path
    raw, rows, before = zlib.decompress(body), [], bytes(w * 3)
    for y in range(h):
        kind, line = raw[y * (w * 3 + 1)], bytearray(raw[y * (w * 3 + 1) + 1:(y + 1) * (w * 3 + 1)])
        for i in range(w * 3):
            a, b = line[i - 3] if i > 2 else 0, before[i]
            c = before[i - 3] if i > 2 else 0
            p = a + b - c
            near = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            line[i] = (line[i] + (0, a, b, (a + b) // 2, near)[kind]) & 255
        rows.append(bytes(line))
        before = line
    return rows


def same(a, b):
    with open(a, 'rb') as f, open(b, 'rb') as g:
        return f.read() == g.read()


# Layout size derives from the stage. An explicit size wins in either order.
for i, options in enumerate(([], ["--size", "96x54"])):
    dest = f"{out}/layout{i}.png"
    film("--still", dest, "--at", "f1", *options, "--layout-size")
    with open(dest, "rb") as f:
        assert struct.unpack_from(">II", f.read(24), 16) == ((96, 54) if i else (960, 540))


# ---- Times of stills: run_cli_stills of src/host/commands/cli.blood ----
film('--stills', f'{out}/plain', '--at', 'f1,f12,500ms', *small)
done = film('--stills', f'{out}/timed', '--at', 'f1,f12,500ms', '--json', '--match-render', *small)
doc = json.loads(done.stdout)
assert list(doc) == ['meshes', 'vertices', 'triangles', 'open_ns', 'elapsed_ns', 'pictures'], doc
assert [p['frame'] for p in doc['pictures']] == [1, 12, 10], doc
assert [p['t_ns'] for p in doc['pictures']] == [50000000, 600000000, 500000000]
assert all(p['read_ns'] > 0 and p['png_ns'] > 0 for p in doc['pictures'])
assert doc['meshes'] == 2 and doc['triangles'] > 500 and doc['vertices'] == 3 * doc['triangles'], doc
assert 0 < doc['open_ns'] < doc['elapsed_ns'] and max(p['read_ns'] + p['png_ns'] for p in doc['pictures']) < doc['elapsed_ns']
for name in ('f1.png', 'f10.png', 'f12.png'):
    assert same(f'{out}/plain/{name}', f'{out}/timed/{name}'), name
# A picture that is there already has no times.
film('--stills', f'{out}/again', '--at', 'f1', '--resume', *small)
doc = json.loads(film('--stills', f'{out}/again', '--at', 'f1,f2', '--resume', '--json', *small).stdout)
assert [p['frame'] for p in doc['pictures']] == [2], doc
# Settings that change the pixels end the promise of the folder.
film('--stills', f'{out}/again', '--at', 'f1', '--resume', '--trace-detail', '2', *small, code=1)

# ---- Folders of the output are made ----
film('--still', f'{out}/new/one/a.png', '--at', 'f12', *small)
film('--strip', f'{out}/new/two/a.png', '--frames', '2', *small)
film('--crop', '2,2,8,8@f1', '--out', f'{out}/new/three/a.png', *small)
assert same(f'{out}/new/one/a.png', f'{out}/plain/f12.png')

# ---- Finer pictures ----
flat = ['--set', 'flat=1', '--samples', '1']
film('--still', f'{out}/one.png', '--at', 'f3', *flat, *small)
film('--still', f'{out}/two.png', '--at', 'f3', '--trace-detail', '2', *flat, *small)
film('--still', f'{out}/env.png', '--at', 'f3', *flat, *small, env={'BLOODSHOT_TRACE_DETAIL': '2'})
film('--still', f'{out}/big.png', '--at', 'f3', *flat, '--size', '192x108')
assert same(f'{out}/two.png', f'{out}/env.png') and not same(f'{out}/one.png', f'{out}/two.png')
two, big = pixels(f'{out}/two.png'), pixels(f'{out}/big.png')


def light(v):
    v /= 255
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


for y in range(54):
    for x in range(96):
        mean = sum(light(big[y * 2 + j][(x * 2 + i) * 3]) for i in (0, 1) for j in (0, 1)) / 4
        assert abs(light(two[y][x * 3]) - mean) < 0.012, (x, y)
for flag, value, why in (
    ('--trace-detail', '3', '--trace-detail must be 1 or 2'), ('--trace-detail', '4294967297', '--trace-detail must be 1 or 2'),
    ('--temporal-merge', '3', 'temporal merge radius must be 0, 1 or 2'),
):
    assert why in film('--still', f'{out}/no.png', flag, value, code=1).stderr, (flag, value)
film('--still', f'{out}/zero.png', '--at', 'f3', '--trace-detail', '1', '--temporal-merge', '0', *flat, *small)
assert same(f'{out}/one.png', f'{out}/zero.png')
assert 'BLOODSHOT_TEMPORAL_MERGE' in film('--still', f'{out}/no.png', code=1, env={'BLOODSHOT_TEMPORAL_MERGE': 'x'}).stderr

# ---- Movies without noise ----


def frames(name, *more):
    done = film('--render', f'{out}/{name}.mp4', '--to', 'f3', '--frame-hashes', *flat, *small, *more)
    return re.findall(r'frame-sha256 \d+ (\w+)', done.stderr)


with_noise, without = frames('noise'), frames('clean', '--no-dither')
assert len(with_noise) == 3 and with_noise == frames('noise') and without == frames('clean', '--no-dither')
assert all(a != b for a, b in zip(with_noise, without))

# ---- A session: src/host/commands/session.blood ----
session = [
    {'cmd': 'params'},
    {'cmd': 'render', 'at': 'f1', 'out': f'{out}/session/a.png'},
    {'cmd': 'render', 'at': 'f1', 'out': f'{out}/session/b.png'},
    {'cmd': 'set', 'name': 'size', 'value': 0.9},
    {'cmd': 'set', 'name': 'size', 'value': 5},
    {'cmd': 'render', 'at': 'f1', 'out': f'{out}/session/c.png'},
    {'cmd': 'undo'},
    {'cmd': 'render', 'at': 'f1', 'out': f'{out}/session/d.exr'},
    {'cmd': 'undo'},
    {'cmd': 'render', 'at': 'f20', 'out': f'{out}/session/e.png'},
    {'cmd': 'render', 'at': '510ms', 'out': f'{out}/session/f.png', 'spp': 1},
    {'cmd': 'quit'},
    {'cmd': 'params'},
]
said, errors = talk(session, '--session', *small, '--set', 'size=0.4')
assert len(said) == 12, said
knob = said[0]['params'][0]
assert knob['name'] == 'size' and knob['value'] == 0.4 and knob['default'] == 0.5 and len(said[0]['params']) == 2, knob
first, again, grown, refused, bigger, undone, exr, nothing, outside, between, bye = said[1:]
assert first['ok'] and not first['changed'] and again['ok'] and not again['changed'] and again['frame'] == 1
assert grown['params'][0]['value'] == 0.9
assert not refused['ok'] and refused['valid'] == ['size', 'flat'], refused
assert bigger['changed'] and bigger['changed_pixels'] > 200, bigger
assert undone['params'][0]['value'] == 0.4 and exr['ok'] and exr['changed_pixels'] == bigger['changed_pixels'], exr
assert nothing == {'ok': False, 'error': 'nothing to undo'}
assert outside['error'] == 'frame 20 is outside [0,20)'
assert between['ok'] and between['frame'] == 10 and bye == {'ok': True}
assert errors.count('setup') == 3, 'the scene is built once for every change'
film('--still', f'{out}/session/want.png', '--at', 'f1', '--set', 'size=0.4', *small)
assert same(f'{out}/session/a.png', f'{out}/session/want.png') and same(f'{out}/session/a.png', f'{out}/session/b.png')
film('--still', f'{out}/session/want.png', '--at', 'f1', '--set', 'size=0.9', *small)
assert same(f'{out}/session/c.png', f'{out}/session/want.png')
with open(f'{out}/session/d.exr', 'rb') as f:
    assert f.read(4) == b'\x76\x2f\x31\x01'
done = film('--session', *small, text='\n' + 'x' * 70000 + '\n{"cmd":"undo"}')
assert [json.loads(x)['error'][:18] for x in done.stdout.splitlines()] == ['empty request line', 'request line excee', 'nothing to undo']

# ---- A viewer: src/host/worker/viewer_worker.blood ----
root = f'{out}/root'
os.makedirs(f'{root}/tools', exist_ok=True)
with open(f'{root}/tools/run.sh', 'w') as f:
    f.write(f'#!/bin/sh\nname=$1\nshift\n[ "$name" = glb ] && exec "{run}" glb "$@"\nexit 1\n')
os.chmod(f'{root}/tools/run.sh', 0o755)
frame = f'{out}/viewer/frame.bgra'
said, errors = talk([
    {'op': 'info'},
    {'op': 'pick', 'u': 0.5, 'v': 0.5},
    {'op': 'render', 'frame': 0, 'w': 96, 'h': 54},
    {'op': 'pick', 'u': 0.5, 'v': 0.5},
    {'op': 'select', 'selected_part': 1},
    {'op': 'render', 'frame': 99, 'yaw': 90, 'draft': True, 'w': 64, 'h': 36},
    {'op': 'export_glb', 'path': f'{out}/viewer/scene.glb', 'frame': 3},
    {'op': 'export_glb', 'path': ''},
    {'op': 'dance'},
    {'op': 'quit'},
    {'op': 'info'},
], '--view-worker', '96x54', frame, '--jobs', '4', '--set', 'size=0.4', env={'VELASHOT_ROOT': root})
assert len(said) == 10, said
info, early, still, hit, chosen, turned, glb, unnamed, unknown, bye = said
assert info['title'] == 'Flags "1"' and info['fps'] == 20 and info['total_frames'] == 20 and info['has_3d'] and info['spp'] == 2, info
assert info['beats'] == [{'name': 'hit', 'frame': 10, 'at_ns': 500000000}]
assert early == {'ok': True, 'hit': False}
assert still['ok'] and still['bytes'] == 96 * 54 * 4 and abs(still['camera']['eye'][2] - 4) < 1e-3, still
assert hit['hit'] and hit['draw_index'] == 1 and abs(hit['albedo'][0] - 0.75) < 1e-6 and abs(hit['max_y'] - 0.8) < 1e-3, hit
assert chosen == {'ok': True}
assert turned['frame'] == 19 and turned['w'] == 64 and abs(turned['camera']['eye'][0]) > 3, turned
assert glb['ok'] and glb['nodes'] == 2 and glb['materials'] == 2 and glb['bytes'] == os.path.getsize(f'{out}/viewer/scene.glb'), glb
assert 'non-empty path' in unnamed['error'] and unknown['error'] == 'unknown op "dance"' and bye == {'ok': True}
assert sorted(os.listdir(f'{out}/viewer')) == ['frame.bgra', 'scene.glb'], 'temporary files stay behind'
assert os.path.getsize(frame) == 64 * 36 * 4
assert 'at most 4096x4096' in film('--view-worker', '5000x64', frame, code=1).stderr

# ---- The scene as a file ----
scene = f'{out}/words'
done = film('--export-glb', f'{out}/b.glb', '--at', 'f3', '--set', 'size=0.4', env={'VELASHOT_SCENE': scene})
assert done.stdout == '' and os.path.getsize(scene) > 1000
line = film('glb', scene, '--export-glb', f'{out}/b.glb', '--at', 'f3').stdout
assert re.fullmatch(r'export-glb: wrote \S+/b\.glb at 00:00\.150 \(2 nodes, 2 meshes, \d+ tris, 2 materials, 0 textures, \d+ bytes\)\n', line), line
assert same(f'{out}/b.glb', f'{out}/viewer/scene.glb')
assert 'needs the launcher' in film('--export-glb', f'{out}/b.glb', code=1).stderr
os.remove(scene)
assert 'needs a film with a 3D scene' in film('--export-glb', f'{out}/b.glb', '--set', 'flat=1', code=1, env={'VELASHOT_SCENE': scene}).stderr
film('glb', '--help')
film('glb', '--wrong', code=2)
print('flags ok')
