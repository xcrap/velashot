"""Arguments and exit statuses that only another program can see, and those of every tool."""
import os
import subprocess
import sys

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
# `pick` is the second half of `velashot run FILM --pick`: it takes a scene file and no options.
if 'pick' in names:
    code, out, err = run(os.path.join(tools, 'run.sh'), 'pick', '/no/scene')
    assert code == 1 and '/no/scene' in err, ('pick', code, out, err)
# `golden` compares folders that `velashot golden FILM` fills first. The launcher explains it.
if 'golden' in names:
    code, out, err = run(os.path.join(tools, 'run.sh'), 'golden', '/no/folder')
    assert code == 1 and out == '' and 'golden: ' in err, ('golden', code, out, err)
for name in names:
    if name in ('pick', 'golden'):
        continue
    code, out, err = run(os.path.join(tools, 'run.sh'), name, '--help')
    assert code == 0 and 'usage: velashot ' + name in out + err, (name, code, out[:200], err[:300])
    code, out, err = run(os.path.join(tools, 'run.sh'), name, '--no-such-option')
    assert code == 2 and (out or err), (name, code, out[:200], err[:300])
# The three commands of tools/review.vel, with their own names.
for name in ('lab', 'diff', 'review'):
    code, out, err = run(os.path.join(tools, 'run.sh'), name, 'one.png', '--help')
    assert code == 0 and out.startswith('usage: velashot ' + name + ' '), (name, code, out, err)
code, out, err = run(os.path.join(tools, 'run.sh'), 'no-such-tool')
assert code == 2 and 'no-such-tool' in err, (code, err)
# A tool of Bloodshot that has no source here yet says so, and does not pass for a typing error.
planned = 'measure qa probe sheet contact review rolls score_sync performance state_diff proof_slice picture_check'.split()
for name in planned:
    if name not in names:
        code, out, err = run(os.path.join(tools, 'run.sh'), name, '--help')
        assert code == 1 and out == '' and "'" + name + "' is not ported to Vela yet" in err, (name, code, out, err)
