"""Typed parameters through a whole film: the lists, --set, --params-json, sessions, the
viewer's list, --around and --resume, with the film of tests/filmtyped.vel."""
import json
import os
import struct
import subprocess
import sys
import zlib

stage = sys.argv[1]
run = os.path.join(stage, 'run')
plain = {k: v for k, v in os.environ.items() if not k.startswith(('BLOODSHOT_', 'VELASHOT_'))}
# --render has its check in the tools of the checkout.
plain['VELASHOT_ROOT'] = os.environ['VELASHOT_ROOT']
SIZE = ['--size', '64x8', '--jobs', '2']


def film(*args, text=None, code=0, env=None):
    done = subprocess.run([run, *args], input=text, capture_output=True, text=True, cwd=stage, timeout=60, env={**plain, **(env or {})})
    assert done.returncode == code, (args, done.returncode, done.stdout[-500:], done.stderr[-500:])
    return done.stdout if code == 0 else done.stderr


def row(path, y=0):
    """The pixels of a row of an 8-bit RGB PNG."""
    data = open(os.path.join(stage, path), 'rb').read()
    at, packed = 8, b''
    while at < len(data):
        size, kind = struct.unpack('>I4s', data[at:at + 8])
        if kind == b'IHDR':
            wide, high, depth, form = struct.unpack('>IIBB', data[at + 8:at + 18])
        if kind == b'IDAT':
            packed += data[at + 8:at + 8 + size]
        at += size + 12
    assert (depth, form) == (8, 2), path
    raw, step, last = zlib.decompress(packed), wide * 3, bytes(wide * 3)
    for line in range(y + 1):
        kind, now = raw[line * (step + 1)], bytearray(raw[line * (step + 1) + 1:(line + 1) * (step + 1)])
        for i in range(step):
            a, b = now[i - 3] if i > 2 else 0, last[i]
            c = last[i - 3] if i > 2 else 0
            near = min((abs(b - c), 0, a), (abs(a - c), 1, b), (abs(a + b - 2 * c), 2, c))[2]
            now[i] = (now[i] + [0, a, b, (a + b) // 2, near][kind]) & 255
        last = bytes(now)
    return [tuple(last[i:i + 3]) for i in range(0, step, 3)]


def shown(path):
    """What the film painted into the first row: the title, and the rest as numbers."""
    first = [p[0] for p in row(path)]
    return bytes(first[20:20 + first[19]]).decode(), first[:7]


# The list for people and the one for programs.
said = film('--params')
assert 'INK' in said and '#ff8000' in said and 'screen' in said and 'action CUT  200 ms' in said and 'beat turn' in said, said
listed = {p['name']: p for p in json.loads(film('--params', '--json'))}
assert list(listed) == ['CUT', 'gain', 'GAP', 'ROWS', 'BIG', 'INK', 'TITLE', 'MODE', 'AT']
assert listed['gain'] == {'name': 'gain', 'value': 1, 'min': 0, 'max': 2, 'help': 'Brightness'}
assert listed['CUT']['duration_ms'] == 200 and listed['INK']['domain'] == 'look' and listed['GAP']['unit'] == 'px', listed
changed = {p['name']: p for p in json.loads(film('--params', '--json', '--set', 'INK=#112233', '--set', 'TITLE=Grüße = 1', '--set', 'BIG=true', '--set', 'AT=[1,2,3]'))}
assert changed['INK']['value'] == '#112233' and changed['TITLE']['value'] == 'Grüße = 1' and changed['BIG']['value'] is True, changed
assert changed['AT']['value'] == [1, 2, 3], changed['AT']

# A picture has the values, also from the document and the environment.
film('--still', 'typed/a.png', '--at', 'f5', *SIZE)
assert row('typed/a.png', 4)[9] == (255, 128, 0)
assert shown('typed/a.png') == ('Hello, you', [140, 102, 172, 8, 0, 5, 255]), shown('typed/a.png')
doc = json.dumps({'TITLE': 'Bye', 'INK': '#00ff0080', 'MODE': 'screen', 'ROWS': -5, 'BIG': True, 'CUT': '600ms'})
film('--still', 'typed/b.png', '--at', 'f7', *SIZE, '--params-json', doc)
assert row('typed/b.png', 4)[9] == (0, 255, 0) and shown('typed/b.png') == ('Bye', [140, 102, 172, 0, 1, 6, 128]), shown('typed/b.png')
film('--still', 'typed/c.png', '--at', 'f7', '--match-render', *SIZE, env={'BLOODSHOT_PARAMS': doc})
assert row('typed/c.png') == row('typed/b.png')
for edit, words in (('INK=red', '#RRGGBB'), ('MODE=film', 'screen'), ('TITLE=x', '2'), ('AT=1', 'AT'), ('ROWS=1.5', 'ROWS'), ('INK:green=1', 'unknown parameter')):
    why = film('--still', 'typed/no.png', *SIZE, '--set', edit, code=1)
    assert words in why, (edit, why)
    assert not os.path.exists(os.path.join(stage, 'typed/no.png'))

# A session sets and takes back values of every kind.
lines = [
    {'cmd': 'set', 'name': 'TITLE', 'value': 'In a session'},
    {'cmd': 'set', 'name': 'INK', 'value': '#0000ff'},
    {'cmd': 'set', 'name': 'MODE', 'value': 'film'},
    {'cmd': 'render', 'out': 'typed/s1.png', 'at': '500ms'},
    {'cmd': 'undo'},
    {'cmd': 'render', 'out': 'typed/s2.png', 'at': '500ms'},
    {'cmd': 'params'},
    {'cmd': 'quit'},
]
out = [json.loads(x) for x in film('--session', *SIZE, '--set', 'BIG=true', text=''.join(json.dumps(x) + '\n' for x in lines)).splitlines()]
assert [x['ok'] for x in out] == [True, True, False, True, True, True, True, True], out
assert row('typed/s1.png', 4)[9] == (0, 0, 255) and shown('typed/s1.png')[0] == 'In a session' and shown('typed/s1.png')[1][4] == 1
assert row('typed/s2.png', 4)[9] == (255, 128, 0) and shown('typed/s2.png')[0] == 'In a session'
now = {p['name']: p['value'] for p in out[6]['params']}
assert now['TITLE'] == 'In a session' and now['INK'] == '#ff8000' and now['BIG'] is True, now

# The viewer fills a dictionary of its own from these rows.
about = json.loads(film('--describe'))
assert about['rows'][0][0] == 'CUT' and ['INK:blue', '0', '0', '4643176031446892544'] in about['rows'], about['rows'][:20]

# The part of the film around the action of a typed time.
film('--around', 'CUT', '--pad', '0ms', '--render', 'typed/part.mov', '--size', '64x16', '--no-audio')
said = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', os.path.join(stage, 'typed/part.mov')], capture_output=True, text=True, timeout=60)
assert said.stdout.strip().strip(',') == '2', said

# Kept frames belong to the values they were painted with.
film('--stills', 'typed/kept', '--at', 'f5,f6', '--resume', *SIZE)
film('--stills', 'typed/kept', '--at', 'f5,f6', '--resume', *SIZE)
why = film('--stills', 'typed/kept', '--at', 'f5,f6', '--resume', *SIZE, '--set', 'TITLE=Other words', code=1)
assert 'was made with another film or other settings' in why, why
assert shown('typed/kept/f5.png')[0] == 'Hello, you'
