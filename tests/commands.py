"""Arguments and exit statuses that only another program can see, and those of every tool."""
import os
import shutil
import subprocess
import sys
import tempfile

stage = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    p = subprocess.run(args, cwd=stage, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


code, out, err = run('./run', 'given', 'a', '', 'b c')
assert code == 0 and out.count(',') == 2, (code, out, err)
code, out, err = run('./run', 'stop')
assert code == 2 and out == '' and 'tool' in err and 'it broke' in err, (code, out, err)

# Every tool explains itself with status 0 and refuses an unknown option with status 2.
tools = os.path.join(root, 'tools')
names = sorted(x[:-4] for x in os.listdir(tools) if x.endswith('.vel'))
assert 'catalog' in names and 'track' in names, names
# `pick` and `layout` are the second half of `velashot run FILM --pick` and `--dump-layout`:
# they take a file that the film left and explain nothing.
for name in ('pick', 'layout'):
    if name in names:
        code, out, err = run(os.path.join(tools, 'run.sh'), name, '/no/scene')
        assert code == 1 and out == '' and '/no/scene' in err, (name, code, out, err)
# `golden` compares folders that `velashot golden FILM` fills first. The launcher explains it.
if 'golden' in names:
    code, out, err = run(os.path.join(tools, 'run.sh'), 'golden', '/no/folder')
    assert code == 1 and out == '' and 'golden: ' in err, ('golden', code, out, err)
for name in names:
    if name in ('pick', 'layout', 'golden'):
        continue
    code, out, err = run(os.path.join(tools, 'run.sh'), name, '--help')
    assert code == 0 and 'usage: velashot ' + name in out + err, (name, code, out[:200], err[:300])
    code, out, err = run(os.path.join(tools, 'run.sh'), name, '--no-such-option')
    assert code == 2 and (out or err), (name, code, out[:200], err[:300])
# The launcher lists each of them, except the ones that it starts itself for the flag of a
# film and the scenes that `velashot pictures` draws.
code, listed, err = run(os.path.join(root, 'velashot'), 'help')
for name in names:
    if name not in ('pick', 'layout', 'glb', 'lint', 'solids'):
        assert '\n  ' + name + ' ' in listed, name + ' has no line in velashot help'
# The three commands of tools/review.vel, with their own names.
for name in ('lab', 'diff', 'review'):
    code, out, err = run(os.path.join(tools, 'run.sh'), name, 'one.png', '--help')
    assert code == 0 and out.startswith('usage: velashot ' + name + ' '), (name, code, out, err)
code, out, err = run(os.path.join(tools, 'run.sh'), 'state-diff', '--help')
assert code == 0 and out.startswith('usage: velashot state_diff '), (code, out, err)
# A tool is built again when one of its files changed, also when the new file is older than
# the tool, as it is after `mv` or `cp -p`. Otherwise it starts at once.
with tempfile.TemporaryDirectory() as home:
    for name in ('native', 'tools'):
        shutil.copytree(os.path.join(root, name), os.path.join(home, name))
    shutil.copy2(os.path.join(root, 'host.link'), home)
    os.makedirs(os.path.join(home, 'packages/word'))
    word = os.path.join(home, 'packages/word/word.vel')
    env = dict(os.environ, VELA=os.path.abspath(os.environ.get('VELA') or os.path.join(root, '../vela/vela')))
    with open(os.path.join(home, 'tools/tiny.vel'), 'w') as f:
        f.write('import word\n\nfn main() {\n    print(word.said())\n}\n')
    built = []
    for said in ('first', 'first', 'other'):
        with open(word, 'w') as f:
            f.write('fn said() -> string { return "' + said + '" }\n')
        os.utime(word, (1000000000, 1000000000))
        p = subprocess.run([os.path.join(home, 'tools/run.sh'), 'tiny'], capture_output=True, text=True, timeout=120, env=env)
        assert p.returncode == 0 and p.stdout == said + '\n', (said, p.returncode, p.stdout, p.stderr)
        built.append(os.stat(os.path.join(home, '.build/tools/tiny')).st_ino)
    assert built[0] == built[1] != built[2], built
# The short commands for a film, with a launcher that only says what it was asked for.
with tempfile.TemporaryDirectory() as home:
    os.mkdir(os.path.join(home, 'tools'))
    for name in ('run.sh', 'film.sh'):
        shutil.copy(os.path.join(tools, name), os.path.join(home, 'tools'))
    launcher = os.path.join(home, 'velashot')
    with open(launcher, 'w') as f:
        f.write('#!/bin/sh\nprintf "<%s>" "$@"\nexit 7\n')
    os.chmod(launcher, 0o755)
    with open(os.path.join(home, 'demo.vel'), 'w') as f:
        f.write('// Demo. A cup\n// turns. It is silent.\nimport canvas\n')

    def short(*args):
        return run(os.path.join(home, 'tools/run.sh'), *args)

    base = os.path.realpath(home)
    for line, want in [
        ('params demo --set A=1', '--params --json --set A=1'),
        ('inspect demo f3 --set A=1', '--dump-layout f3 --json --set A=1'),
        ('frame demo 1.5s a.png --samples 1', '--still a.png --at 1.5s --samples 1'),
        ('strip demo a.png --cols 3', '--strip a.png --cols 3'),
        ('strip demo --cols 3', '--strip BASE/.build/demo_strip.png --cols 3'),
        ('beats demo', '--beats BASE/.build/demo_beats'),
        ('beats demo out --set A=1', '--beats out --set A=1'),
        ('verify demo', '--lint'),
        ('scout demo --beat One', '--scout --beat One'),
    ]:
        code, out, err = short(*line.split())
        want = '<run><demo>' + ''.join('<%s>' % x for x in want.replace('BASE', base).split())
        assert code == 7 and out.replace(home, base) == want, (line, code, out, err)
    code, out, err = short('strip', 'demo', 'a b.png')
    assert out == '<run><demo><--strip><a b.png>', out
    for name in 'list params inspect frame strip beats verify scout proof'.split():
        code, out, err = short(name, '--help')
        assert code == 0 and out.startswith('usage: velashot ' + name + ' ') and err == '', (name, code, out, err)
    for line in ('params', 'inspect demo', 'frame demo', 'frame demo f3', 'frame demo f3 --samples 1', 'strip', 'proof demo', 'list films'):
        code, out, err = short(*line.split())
        assert code == 2 and out == '' and err.startswith('usage: velashot '), (line, code, out, err)
    code, out, err = short('list')
    assert code == 0 and out == '  demo                    Demo. A cup turns.\n\n1 films. Name one: velashot render NAME out.mp4\n', out
    code, out, err = short('list', '--all')
    assert code == 2 and "unknown flag '--all'" in err, (code, err)
code, out, err = run(os.path.join(tools, 'run.sh'), 'no-such-tool')
assert code == 2 and 'no-such-tool' in err and 'velashot help' in err, (code, err)
assert run(os.path.join(root, 'velashot'), 'help', 'no-such-tool') == (2, '', err), 'help for nothing'
assert run(os.path.join(root, 'velashot'), 'help', 'shot') == run(os.path.join(tools, 'run.sh'), 'shot', '--help'), 'help for a tool'
# A tool of Bloodshot that has no source here yet says so, and does not pass for a typing error.
planned = 'measure qa probe sheet contact review rolls score_sync performance state_diff proof_slice pictures project'.split()
for name in planned:
    if name not in names:
        code, out, err = run(os.path.join(tools, 'run.sh'), name, '--help')
        assert code == 1 and out == '' and "'" + name + "' is not ported to Vela yet" in err, (name, code, out, err)
