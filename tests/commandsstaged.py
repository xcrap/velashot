"""The tools that run a film, on a real one: tests/commandsstaged.vel beside the real launcher."""
import json
import os
import shutil
import struct
import subprocess
import tempfile
import wave

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = dict(os.environ, VELA=os.path.abspath(os.environ.get('VELA') or os.path.join(root, '../vela/vela')))

with tempfile.TemporaryDirectory() as home:
    home = os.path.realpath(home)
    # The launcher works in the folder that it stands in, so what it builds stays there.
    # These are copies because Vela follows no link out of that folder.
    for name in ('tools', 'packages', 'native'):
        shutil.copytree(os.path.join(root, name), os.path.join(home, name))
    for name in ('velashot', 'host.link'):
        shutil.copy2(os.path.join(root, name), home)
    # The tools as this checkout has them. tools/run.sh builds one again if it is too old.
    os.makedirs(os.path.join(home, '.build/tools'))
    for name in ('layout', 'lint', 'state_diff', 'proof_slice', 'rolls'):
        subprocess.run([os.path.join(root, 'tools/run.sh'), name, '--help'], capture_output=True, timeout=300, env=env)
        for end in ('', '.sources'):
            shutil.copy2(os.path.join(root, '.build/tools', name + end), os.path.join(home, '.build/tools'))
    shutil.copy(os.path.join(root, 'tests/commandsstaged.vel'), os.path.join(home, 'staged.vel'))

    def run(*args, code=0):
        p = subprocess.run([os.path.join(home, 'velashot'), *args], capture_output=True, text=True, timeout=120, env=env, cwd=home)
        assert p.returncode == code, (args, p.returncode, p.stdout, p.stderr)
        return p.stdout

    # inspect: the film records its stage, and tools/layout.vel writes it as JSON.
    seen = json.loads(run('inspect', 'staged', 'f30'))
    assert (seen['title'], seen['frame'], seen['beat']) == ('Staged', 30, 'Card'), seen
    assert [(r['id'], r['text']) for r in seen['runs']] == [('8', 'Hello')], seen['runs']
    card = [b for b in seen['boxes'] if b['id'] == '7']
    assert len(card) == 1 and card[0]['rect'] == {'x': 200, 'y': 80, 'w': 200, 'h': 60}, seen['boxes']

    # state_diff: another reach moves the card and its word, and nothing else.
    diff = json.loads(run('state_diff', '--film', 'staged', '--at', 'f30', '--set', 'reach=2'))
    assert diff['ok'] and not diff['equal'] and list(diff['params']) == ['reach'], diff
    moved = {c['id']: c['fields']['rect.x'] for kind in ('boxes', 'runs') for c in diff[kind]['changed']}
    assert moved['7'] == [200, 300] and set(moved) == {'7', '8'}, moved
    assert [a['same_values'] for a in diff['boxes']['ambiguous']] == [True], diff['boxes']

    # A short name for a flag of the film. This one draws, and every call here links the film again.
    run('strip', 'staged', 'strip.png', '--frames', '4', '--size', '320x180')
    assert os.path.getsize(os.path.join(home, 'strip.png'))

    # proof_slice, and again against its own receipt.
    small = ('--size', '320x180', '--scale', '1', '--samples', '1')
    run('proof', '.build/staged', 'proof', '--at', '30,0', '--replay', '30', *small)
    first = json.load(open(os.path.join(home, 'proof.json')))
    assert first['replay_sha256'] == first['rgb_sha256']['30'] != first['rgb_sha256']['0'] and first['errors'] == [], first
    run('proof', '.build/staged', 'again', '--at', '30,0', '--against', 'proof.json', '--trace', *small)
    times = json.load(open(os.path.join(home, 'again.json')))['reader']['batch']
    assert times['elapsed_ns'] > 0 and [x['frame'] for x in times['pictures']] == [30, 0], times
    assert all(x['read_ns'] > 0 and x['png_ns'] > 0 for x in times['pictures']), times

    # rolls: two pieces of the film, joined with a score.
    os.mkdir(os.path.join(home, 'looks'))
    open(os.path.join(home, 'looks/warm.txt'), 'w').close()
    with open(os.path.join(home, 'plan.json'), 'w') as f:
        json.dump({'film': '.build/staged', 'assets': ['looks'], 'width': 320, 'height': 180, 'fps': 30, 'frames': 30,
                   'samples': 1, 'degrees': 180, 'cuts': [{'end': 12}, {'end': 30}]}, f)
    with wave.open(os.path.join(home, 'mix.wav'), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(b''.join(struct.pack('<hh', i % 200 * 40 - 4000, i % 200 * 40 - 4000) for i in range(48000)))
    run('rolls', 'shoot', 'plan.json', 'parts')
    run('rolls', 'finish', 'plan.json', 'parts', 'mix.wav', 'film.mp4')
    same = json.loads(run('rolls', 'inspect', 'film.mp4', 'film.mp4'))
    assert same == {'frames': 30, 'raster': [320, 180], 'suspect': []}, same
print('staged ok')
